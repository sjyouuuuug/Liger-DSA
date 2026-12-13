"""Version-pinned SM100 native scorer with in-kernel histogram."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path


@lru_cache(None)
def extension():
    import deep_gemm
    from torch.utils.cpp_extension import load
    root=Path(__file__).resolve().parent
    include=Path(deep_gemm.__file__).resolve().parent/'include'
    provenance=json.loads((root/'header_provenance.json').read_text())
    original=include/provenance['original_header']
    for path,expected in [(original,provenance['original_sha256']),
                          (root/'paged_hist.cuh',provenance['instrumented_sha256'])]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise RuntimeError(f'Native SM100 header version mismatch: {path}; port against the installed header before running')
    return load(name='liger_sm100_native_decode_hist11_v1',
        sources=[str(root/n) for n in ('binding.cpp','launch.cu')],
        extra_include_paths=[str(include)],extra_cflags=['-O3','-std=c++20'],
        extra_cuda_cflags=['-O3','-std=c++20','-DHIST_BITS=11','-DHEADS=64',
            '--expt-relaxed-constexpr','--expt-extended-lambda',
            '-gencode=arch=compute_100a,code=sm_100a'],
        extra_ldflags=['-ldl'],verbose=True)


class NativeScorer:
    def __init__(self,q,cache,weights,lengths,pages,schedule,histogram,width,shards):
        import torch
        if torch.cuda.get_device_capability(q.device)!=(10,0):
            raise ValueError('Native fused decode requires SM100')
        self.ext=extension()
        self.q=q.view(torch.uint8).reshape(1,64,128)
        self.cache,self.weights,self.lengths=cache,weights,lengths
        self.pages,self.schedule,self.histogram=pages,schedule,histogram
        sms=torch.cuda.get_device_properties(q.device).multi_processor_count
        if shards!=sms or schedule.shape!=(sms+1,2):
            raise ValueError('Histogram/collector must use the same native per-SM schedule')
        self.storage=torch.empty((1,(width+255)//256*256),device=q.device,dtype=torch.float32)
        self.scores=self.storage[:,:width]
        self.maps=self.ext.bind(self.q,cache,weights)
        self.resources=dict(zip(('threads','dynamic_shared','static_shared','registers','local_bytes','blocks_per_sm'),self.ext.resources(True)))

    def __call__(self):
        self.ext.launch(self.maps,self.q,self.cache,self.weights,self.lengths,
            self.pages,self.schedule,self.storage,self.histogram,True)
        return self.scores
