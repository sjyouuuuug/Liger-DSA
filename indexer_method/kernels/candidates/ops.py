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
    root = Path(__file__).resolve().parent
    return load(name=prefix+'rb2_strict_prefix14_native_fine_v1',
                sources=[str(root / 'binding.cpp'), str(root / 'select.cu')],
                extra_cflags=['-O3'], extra_cuda_cflags=['-O3', '-lineinfo',
                '-Xptxas=-v', arch_flag], verbose=True)
class Candidates:
    """All above cutoff, then ascending logical IDs for equal prefix14 ties."""
    def __init__(self, batch, n, count, device):
        import torch
        assert 1 <= batch <= 32 and 1 <= count <= n <= 1048576
        blocks = (n + 255) // 256
        self.state = torch.empty(batch, 4, dtype=torch.int32, device=device)
        self.minor_counts = torch.empty(batch, blocks, 8, dtype=torch.int32, device=device)
        self.tie_offsets = torch.empty(batch, blocks, dtype=torch.int32, device=device)
        self.ids = torch.empty(batch, count, dtype=torch.int32, device=device)

    def __call__(self, prefixes, histogram, lengths):
        extension().select_candidates(prefixes, histogram, lengths, self.state,
                                      self.minor_counts, self.tie_offsets, self.ids)
        return self.ids
