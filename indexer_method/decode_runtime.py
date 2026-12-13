"""SGLang B1 Decode adapter shared by H200 and GB200.

KV writes stay in SGLang. Only _get_topk_paged is replaced. Each Indexer owns
its workspaces; captured buffers and CPU TMA descriptors remain alive until
that Indexer is destroyed. No request IDs or sequence values select a graph.
"""
from collections import Counter, OrderedDict
from functools import wraps
from importlib.metadata import version
import inspect
import logging
from threading import get_ident

from .decode import DecodeSelector, width_limit

COUNTS = Counter()
logger = logging.getLogger(__name__)


def _signature(tensor):
    return (tensor.device.index, tensor.data_ptr(), tuple(tensor.shape),
            tuple(tensor.stride()), str(tensor.dtype))


class ServingState:
    def __init__(self, inputs, capability):
        self.op = DecodeSelector(*inputs)
        self.core = (self.op.scorer if capability == (9, 0)
                     else self.op.scorer.fused)
        self.bindings = OrderedDict()
        self.capture_refs = {}
        self._remember(inputs[:3], self.core.maps)

    def _remember(self, tensors, maps):
        key = tuple(_signature(t) for t in tensors)
        self.bindings[key] = (maps, tuple(tensors))
        self.bindings.move_to_end(key)
        while len(self.bindings) > 16:
            self.bindings.popitem(last=False)
        return key

    def rebind(self, inputs, *, capturing):
        q, cache, weights, lengths, pages, table, schedule = inputs
        key = tuple(_signature(t) for t in inputs[:3])
        if key not in self.bindings:
            # ext.bind allocates CPU descriptor storage, not CUDA workspace.
            maps = self.core.ext.bind(q, cache, weights)
            self._remember(inputs[:3], maps)
        else:
            maps = self.bindings[key][0]
            self.bindings.move_to_end(key)
        self.core.maps = maps
        self.core.q, self.core.cache, self.core.weights = q, cache, weights
        self.core.lengths, self.core.pages, self.core.schedule = lengths, pages, schedule
        # Collection must read this invocation's lengths, physical token map and
        # native schedule, including buffers later updated in-place by SGLang.
        self.op.lengths, self.op.token_table, self.op.schedule = lengths, table, schedule
        self.op.scorer.schedule = schedule
        if capturing:
            capture_key = tuple(_signature(t) for t in inputs)
            self.capture_refs.setdefault(capture_key, (tuple(inputs), maps))

    def run(self):
        return self.op()


def _trim_eager_states(states, limit=4):
    """Keep captured workspaces forever; bound the non-captured page-size cache."""
    disposable = [key for key, state in states.items() if not state.capture_refs]
    for key in disposable[:-limit]:
        del states[key]


def _fallback(reason):
    COUNTS['native/' + reason] += 1
    return None


def select(owner, batch, layer_id, query, weights, metadata):
    import torch
    if not batch.forward_mode.is_decode():
        return _fallback('not_decode')
    if (getattr(owner, 'dsa_enable_prefill_cp', False)
            or getattr(batch, 'attn_cp_metadata', None) is not None):
        return _fallback('context_parallel')
    if (owner.index_topk != 2048
            or getattr(metadata.topk_transform_method, 'name', None) != 'PAGED'
            or getattr(metadata, 'force_unfused_topk', False)):
        return _fallback('output_address_space')
    rows = sum(metadata.get_dsa_extend_len_cpu())
    if (rows != 1 or query.ndim != 3 or query.shape[0] < 1
            or tuple(query.shape[1:]) != (64, 128)):
        return _fallback('query_layout')
    if (query.dtype != torch.float8_e4m3fn
            or weights.shape != (query.shape[0], 64, 1)):
        return _fallback('query_dtype_or_weights')
    from sglang.srt.layers.attention.dsa.dsa_indexer import get_token_to_kv_pool
    pool = get_token_to_kv_pool()
    if pool.page_size != 64:
        return _fallback('page_size')
    lengths = metadata.get_seqlens_int32()
    pages = metadata.get_page_table_64()
    if lengths.shape != (1,) or pages.ndim != 2 or pages.shape[0] != 1:
        return _fallback('batch_not_one')
    capability = torch.cuda.get_device_capability(query.device)
    if capability not in ((9, 0), (10, 0)):
        return _fallback('architecture')
    width = pages.shape[1] * 64
    if not 2048 <= width <= width_limit(capability):
        return _fallback('capacity')
    # Do not branch on the runtime sequence length: during graph capture it
    # may be 1, while the same graph will later decode a 128K request.
    table = metadata.get_page_table_1()[:1, :width]
    q, w = query[:1].view(torch.uint8), weights[:1].squeeze(-1)
    cache = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
    typed = [(q, torch.uint8), (cache, torch.uint8), (w, torch.float32),
             (lengths, torch.int32), (pages, torch.int32), (table, torch.int32)]
    if (cache.ndim != 2 or cache.shape[1] != 8448 or table.shape != (1, width)
            or any(t.dtype != dtype or t.device != query.device or not t.is_contiguous()
                   for t, dtype in typed)):
        return _fallback('buffer_layout')
    sms = torch.cuda.get_device_properties(query.device).multi_processor_count
    if owner.sm_count != sms or not 32 <= sms <= 256:
        return _fallback('sm_schedule')
    schedule = getattr(metadata, 'paged_mqa_schedule_metadata', None)
    if schedule is None:
        import deep_gemm
        schedule = deep_gemm.get_paged_mqa_logits_metadata(lengths[:, None], 64, sms)
    if (schedule.shape != (sms + 1, 2) or schedule.dtype != torch.int32
            or schedule.device != query.device or not schedule.is_contiguous()):
        return _fallback('schedule_layout')
    inputs = (q, cache, w, lengths, pages, table, schedule)
    capturing = torch.cuda.is_current_stream_capturing()
    key = (query.device.index, get_ident(),
           torch.cuda.current_stream(query.device).cuda_stream, width)
    states = getattr(owner, '_liger_decode_states', None)
    if states is None:
        states = owner._liger_decode_states = OrderedDict()
    if key not in states:
        if capturing:
            raise RuntimeError('LIGER Decode workspace must be warmed on the capture stream before capture')
        states[key] = ServingState(inputs, capability)
    states.move_to_end(key)
    state = states[key]
    state.rebind(inputs, capturing=capturing)
    _trim_eager_states(states)
    result = state.run()
    COUNTS['optimized/capture' if capturing else 'optimized/eager'] += 1
    if not getattr(owner, '_liger_decode_reported', False):
        logger.warning('LIGER Decode active: layer=%s capability=%s capacity=%s capture=%s',
                       layer_id, capability, width, capturing)
        owner._liger_decode_reported = True
    # Never expose borrowed workspace to the rest of the model. Captured copy
    # nodes and padding retain SGLang's physical-ID and TP padded-row contract.
    if query.shape[0] == 1:
        return result.clone()
    output = torch.full((query.shape[0], 2048), -1, dtype=result.dtype, device=result.device)
    output[:1].copy_(result)
    return output


def install():
    """Install in each worker before model construction and Decode graph warmup."""
    if version('sglang') != '0.5.13.post1':
        raise RuntimeError('Decode adapter requires SGLang 0.5.13.post1')
    from sglang.srt.layers.attention.dsa import dsa_indexer
    cls = dsa_indexer.Indexer
    if getattr(cls, '_liger_decode_adapter', False):
        return
    original = cls._get_topk_paged
    expected = ['self', 'forward_batch', 'layer_id', 'q_fp8', 'weights', 'metadata']
    if list(inspect.signature(original).parameters) != expected:
        raise RuntimeError('Unexpected SGLang paged indexer API or preinstalled hook')

    @wraps(original)
    def paged(owner, forward_batch, layer_id, q_fp8, weights, metadata):
        result = select(owner, forward_batch, layer_id, q_fp8, weights, metadata)
        if result is None:
            return original(owner, forward_batch, layer_id, q_fp8, weights, metadata)
        return result

    cls._get_topk_paged = paged
    cls._liger_decode_adapter = True
