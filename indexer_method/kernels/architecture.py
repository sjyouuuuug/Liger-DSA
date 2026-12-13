"""Compilation targets for shared CUDA sources; no GPU initialization at import."""
def build_target(capability):
    if capability == (9, 0):
        return '', '-gencode=arch=compute_90a,code=sm_90a'
    if capability == (10, 0):
        arch = ''.join(map(str, capability))
        return f'blackwell_{arch}_', f'-gencode=arch=compute_{arch},code=sm_{arch}'
    raise RuntimeError(f'Unsupported shared-kernel capability: {capability}')
