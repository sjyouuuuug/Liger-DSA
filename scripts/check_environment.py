"""Dependency and compiler admission. GPU imports require explicit --gpu."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = {
    'sglang': '0.5.13.post1', 'torch': '2.11.0', 'triton': '3.6.0',
    'sglang-kernel': '0.4.3', 'sgl-deep-gemm': '0.1.2',
    'flashinfer-python': '0.6.12', 'flashinfer-cubin': '0.6.12',
    'nvidia-cutlass-dsl': '4.5.2', 'apache-tvm-ffi': '0.1.9',
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hardware', required=True, choices=['h200', 'gb200'])
    parser.add_argument('--gpu', action='store_true', help='Run only on an allocated GPU worker')
    parser.add_argument('--metadata-only', action='store_true', help='Skip compiler and GPU checks')
    args = parser.parse_args()
    if args.gpu and args.metadata_only:
        parser.error('--gpu and --metadata-only are mutually exclusive')
    errors = []
    print(f'Python {platform.python_version()}, CPU {platform.machine()}, target {args.hardware}')
    if sys.version_info[:2] != (3, 11):
        errors.append('Recorded runtime requires Python 3.11')
    for name, expected in VERSIONS.items():
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            actual = 'missing'
        print(f'{name}: {actual}')
        if actual.split('+')[0] != expected:
            errors.append(f'{name}: expected {expected}, got {actual}')
    try:
        distribution = metadata.distribution('sgl-deep-gemm')
        include = Path(distribution.locate_file('deep_gemm/include'))
        if args.hardware == 'h200':
            fine = json.loads((ROOT/'indexer_method/kernels/refine/header_provenance.json').read_text())
            decode = json.loads((ROOT/'indexer_method/kernels/decode/header_provenance.json').read_text())
            expected_headers = {
                fine['header']: fine['sha256'],
                'deep_gemm/impls/sm90_fp8_paged_mqa_logits.cuh': decode['original_sha256'],
            }
        else:
            decode = json.loads((ROOT/'indexer_method/kernels/decode/sm100/header_provenance.json').read_text())
            expected_headers = {decode['original_header']: decode['original_sha256']}
        for name, expected in expected_headers.items():
            path = include / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                errors.append(f'DeepGEMM header mismatch: {name}')
    except metadata.PackageNotFoundError:
        errors.append('DeepGEMM headers unavailable')
    if not args.metadata_only:
        cuda_home = os.environ.get('CUDA_HOME')
        nvcc = str(Path(cuda_home)/'bin/nvcc') if cuda_home else shutil.which('nvcc')
        if not nvcc or not Path(nvcc).is_file():
            errors.append('CUDA compiler missing. Set CUDA_HOME to a CUDA development toolkit')
        else:
            proc = subprocess.run([nvcc, '--version'], capture_output=True, text=True)
            print(proc.stdout.strip())
            if proc.returncode:
                errors.append(proc.stderr.strip() or 'nvcc failed')
    if args.gpu and not errors:
        import torch
        if not torch.cuda.is_available():
            errors.append('CUDA device unavailable')
        else:
            name = torch.cuda.get_device_name()
            capability = torch.cuda.get_device_capability()
            print(f'GPU {name}, capability {capability}, PyTorch CUDA {torch.version.cuda}')
            expected = (9, 0) if args.hardware == 'h200' else (10, 0)
            if capability != expected or args.hardware.upper() not in name.upper():
                errors.append(f'Expected {args.hardware}, got {name} {capability}')
            from indexer_method.kernels.architecture import build_target
            assert build_target((10, 0))[1].endswith("code=sm_100")
            import deep_gemm
            for symbol in ('fp8_mqa_logits', 'fp8_paged_mqa_logits'):
                if not hasattr(deep_gemm, symbol):
                    errors.append(f'DeepGEMM missing {symbol}')
    for error in errors:
        print('ERROR:', error, file=sys.stderr)
    if errors:
        return 1
    print('Environment checks passed. Kernel correctness and speed require separate GPU experiments.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
