from functools import lru_cache
from pathlib import Path
from ..architecture import build_target
VARIANTS=('vector_both',)
def extension(name):
    import torch
    return _extension(name, torch.cuda.get_device_capability())

@lru_cache(None)
def _extension(name, capability):
    prefix, arch_flag = build_target(capability)
    assert name in VARIANTS
    from torch.utils.cpp_extension import load
    here = Path(__file__).resolve().parent
    return load(name=prefix+'topk_vector_read_v1_' + name,
        sources=[str(here / 'binding.cpp'), str(here / 'kernel.cu')],
        extra_cflags=['-O3'], extra_cuda_cflags=[
            '-O3', '-lineinfo', '-Xptxas=-v', '-DTOPK_MIN_BLOCKS=2',
            '-DTOPK_VECTOR_HIST=' + str(int(name in ('vector_hist', 'vector_both'))),
            '-DTOPK_VECTOR_COLLECT=' + str(int(name in ('vector_collect', 'vector_both'))),
            arch_flag], verbose=True)
def transform(name, scores, lengths, table, cu, output, starts=None):
    import torch
    assert scores.dtype == torch.float32 and scores.ndim == 2 and scores.stride(1) == 1
    assert table.dtype == cu.dtype == lengths.dtype == output.dtype == torch.int32
    assert table.ndim == 2 and table.stride(1) == 1 and cu.shape == (len(table) + 1,)
    assert lengths.is_contiguous() and cu.is_contiguous() and output.is_contiguous()
    assert lengths.shape == (len(scores),) and output.shape == (len(scores), 2048)
    assert scores.device == lengths.device == table.device == cu.device == output.device
    if starts is not None:
        assert starts.device == scores.device and starts.dtype == torch.int32
        assert starts.is_contiguous() and starts.shape == lengths.shape
    with torch.cuda.device(scores.device):
        extension(name).transform(scores, lengths, output, table, cu, starts)
    return output
