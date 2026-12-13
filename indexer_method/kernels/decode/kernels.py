"""H200 B1 fused FP8 scorer for the shared histogram selector."""
BITS=11
HEADS=64  # Frozen DeepSeek configuration; no process-global environment selection.
assert HEADS in (32,64)
assert BITS in (11,12)
RADIX=1<<BITS
from functools import lru_cache
from pathlib import Path


@lru_cache(None)
def extension():
    import hashlib
    import json
    import deep_gemm
    from torch.utils.cpp_extension import load
    here = Path(__file__).resolve().parent
    include = Path(deep_gemm.__file__).resolve().parent/'include'
    provenance = json.loads((here/'header_provenance.json').read_text())
    original = include/'deep_gemm/impls/sm90_fp8_paged_mqa_logits.cuh'
    assert hashlib.sha256(original.read_bytes()).hexdigest() == provenance['original_sha256']
    assert hashlib.sha256((here/'paged_hist.cuh').read_bytes()).hexdigest() == provenance['instrumented_sha256']
    return load(name=f'operator_refresh_fused11_h{HEADS}_v1',
                sources=[str(here/x) for x in ('binding.cpp', 'launch.cu', 'select.cu')],
                extra_include_paths=[str(include)], extra_cflags=['-O3'],
                extra_cuda_cflags=[f'-DHIST_BITS={BITS}', f'-DHEADS={HEADS}', '-O3', '--expt-relaxed-constexpr', '--expt-extended-lambda',
                                  '-lineinfo', '-Xptxas=-v', '-DTOPK_MIN_BLOCKS=2',
                                  '-DTOPK_VECTOR_HIST=1', '-DTOPK_VECTOR_COLLECT=1',
                                  '-gencode=arch=compute_90a,code=sm_90a'],
                extra_ldflags=['-ldl'], verbose=True)


class Scorer:
    def __init__(self, q, cache, weights, lengths, pages, schedule, fused):
        import torch
        assert q.shape == (1, HEADS, 128) and weights.shape == (1, HEADS)
        assert cache.ndim == 2 and cache.shape[1] == 8448
        assert lengths.shape == (1,) and pages.ndim == 2 and pages.shape[0] == 1
        assert torch.cuda.get_device_capability(q.device) == (9, 0)
        self.ext = extension()
        self.fused = bool(fused)
        self.q, self.cache, self.weights = q, cache, weights
        self.lengths, self.pages, self.schedule = lengths, pages, schedule
        self.width = pages.shape[1]*64
        assert 0 < self.width <= 131072
        self.sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        assert schedule.shape == (self.sms+1, 2)
        # Native SPLIT_KV256 stores can extend beyond the legal prefix / Page64
        # capacity. Own padded backing storage and expose only the logical width.
        self.storage = torch.empty((1, (self.width+255)//256*256), dtype=torch.float32, device=q.device)
        self.scores = self.storage[:, :self.width]
        self.hist = torch.empty((1, self.sms, RADIX), dtype=torch.int32, device=q.device)
        self.maps = self.ext.bind(q, cache, weights)
        self.resources = dict(zip(('threads', 'dynamic_shared', 'static_shared', 'registers', 'local_bytes', 'blocks_per_sm'),
                                  self.ext.resources(self.fused)))

    def score(self):
        self.ext.launch(self.maps, self.q, self.cache, self.weights, self.lengths,
                        self.pages, self.schedule, self.storage, self.hist, self.fused)
        return self.scores
