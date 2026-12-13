from functools import lru_cache
from pathlib import Path
from ..architecture import build_target
def extension():
    import torch
    return _extension(torch.cuda.get_device_capability())

@lru_cache(None)
def _extension(capability):
    prefix, arch_flag = build_target(capability)
    from torch.utils.cpp_extension import load
    d=Path(__file__).resolve().parent
    return load(name=prefix+'qk_affine_rb3_packed_scan_v2',sources=[str(d/n) for n in ('binding.cpp','scan.cu')],extra_cflags=['-O3'],extra_cuda_cflags=['-O3','--fmad=false','-ftz=false','-lineinfo',arch_flag],verbose=True)
