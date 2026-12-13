"""Native FP8 input to RB3; only identity transform and zero center supported."""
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
 p=Path(__file__).resolve().parent
 return load(name=prefix+'deepseek_rb3_fused_encode_v1',sources=[str(p/'binding.cpp'),str(p/'encode.cu')],extra_cflags=['-O3'],extra_cuda_cflags=['-O3','--fmad=false','-ftz=false',arch_flag],verbose=True)
def encode(raw,scales,slots,packed,factors,status):
 extension().encode(raw,scales,slots,packed,factors,status,8)
