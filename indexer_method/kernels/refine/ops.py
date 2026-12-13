from functools import lru_cache
from pathlib import Path
import hashlib,json
@lru_cache(None)
def extension(heads, sms):
    import deep_gemm
    from torch.utils.cpp_extension import load
    here = Path(__file__).resolve().parent
    include = Path(deep_gemm.__file__).resolve().parent / 'include'
    provenance = json.loads((here / 'header_provenance.json').read_text())
    assert hashlib.sha256((include / provenance['header']).read_bytes()).hexdigest() == provenance['sha256']
    return load(name=f'operator_refresh_fine_h{heads}_s{sms}_v1',
                sources=[str(here / name) for name in ('binding.cpp', 'launch.cu')],
                extra_include_paths=[str(include)], extra_cflags=['-O3'],
                extra_cuda_cflags=['-O3', '--expt-relaxed-constexpr', '--expt-extended-lambda',
                                  '-lineinfo', '-Xptxas=-v', f'-DHEADS={heads}', f'-DNUM_SMS={sms}',
                                  '-gencode=arch=compute_90a,code=sm_90a'],
                extra_ldflags=['-ldl'], verbose=True)
