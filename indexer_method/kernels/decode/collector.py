"""Compile the single shared collector source for SM100."""
from functools import lru_cache
from pathlib import Path

@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load
    root=Path(__file__).resolve().parent
    return load(name='liger_sm100_decode_collector256_v1',
        sources=[str(root/'collector_binding.cpp'),str(root/'select.cu')],
        extra_cuda_cflags=['-O3','-DHIST_BITS=11','-gencode=arch=compute_100,code=sm_100'])
