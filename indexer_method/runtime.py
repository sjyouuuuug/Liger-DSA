"""Opt-in current SGLang adapter. Eager B1 prefill; native decode/CP fallback."""
import functools
import inspect
from collections import Counter
from .contract import Shape,admit,active_request_profile

COUNTS=Counter()


def install(*,per_request=False,tail_alignment=256,_backend_factory=None,_backend_name="rb3"):
    from .tail import tail_count,native_tail
    tail_count(0,tail_alignment)
    import torch
    from importlib.metadata import version
    from sglang.srt.layers.attention.dsa import dsa_indexer
    from .backend import Backend
    cls=dsa_indexer.Indexer
    if getattr(cls,'_new_runtime_prefill_adapter',False):return
    if version('sglang')!='0.5.13.post1':raise RuntimeError('Adapter requires tested SGLang0.5.13.post1')
    original=cls._get_topk_ragged
    expected=['self','enable_dual_stream','forward_batch','layer_id','q_fp8','weights','metadata','topk_result']
    if list(inspect.signature(original).parameters)!=expected:raise RuntimeError('Unexpected ragged API or preinstalled hook')
    backend=(_backend_factory or Backend)()

    @functools.wraps(original)
    def ragged(owner,enable_dual_stream,forward_batch,layer_id,q_fp8,weights,metadata,topk_result=None):
        batch=forward_batch
        if per_request and active_request_profile(getattr(batch,'rids',None))!='ABC':
            COUNTS['native/profile']+=1
            return original(owner,enable_dual_stream,batch,layer_id,q_fp8,weights,metadata,topk_result)
        pool=dsa_indexer.get_token_to_kv_pool()
        ends=metadata.get_indexer_seq_len_cpu()
        extends=metadata.get_dsa_extend_len_cpu()
        rows=int(extends[0]) if len(extends)==1 else 0
        end=int(ends[0]) if len(ends)==1 else 0
        shape=Shape(batch.batch_size,rows,len(q_fp8),end,q_fp8.shape[1],q_fp8.shape[2],owner.index_topk,pool.page_size,
            batch.forward_mode.is_extend_without_speculative(),getattr(batch,'attn_cp_metadata',None) is not None or getattr(owner,'dsa_enable_prefill_cp',False),
            torch.cuda.is_current_stream_capturing(),metadata.topk_transform_method.name,not metadata.force_unfused_topk,
            q_fp8.dtype==torch.float8_e4m3fn,weights.dtype==torch.float32 and weights.ndim==3 and weights.shape[0]>=len(q_fp8) and tuple(weights.shape[1:])==(q_fp8.shape[1],1))
        accepted,reason=admit(shape)
        if not accepted:
            COUNTS['native/'+reason]+=1
            return original(owner,enable_dual_stream,batch,layer_id,q_fp8,weights,metadata,topk_result)
        count=tail_count(rows,tail_alignment)
        native_result=None
        if count:
            native_result=native_tail(original,owner,enable_dual_stream,batch,layer_id,q_fp8,weights,metadata,rows,count=count).clone()
        # Runtime errors in an admitted operation must surface, not silently retry.
        with owner._with_real_sm_count():
            output=backend(pool,layer_id,q_fp8,weights,metadata,rows,end)
        if native_result is not None:
            output[-count:].copy_(native_result)
            COUNTS['native/tail_blocks']+=1
            COUNTS['native/tail_queries']+=count
        if topk_result is None:
            topk_result=torch.full((len(q_fp8),owner.index_topk),-1,device=q_fp8.device,dtype=torch.int32)
        topk_result[:rows].copy_(output)
        COUNTS['optimized/'+_backend_name]+=1;COUNTS['optimized']+=1;COUNTS['optimized_queries']+=rows
        return topk_result

    cls._get_topk_ragged=ragged
    cls._new_runtime_prefill_adapter=True
