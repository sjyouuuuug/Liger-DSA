"""Check the clean distribution without importing Torch, CUDA or Triton."""
import hashlib
import json
from pathlib import Path
import sys


def verify(root):
    manifest = json.loads((root / 'RELEASE_MANIFEST.json').read_text())
    errors = []
    for name, expected in manifest['files'].items():
        path = root / name
        if not path.is_file():
            errors.append(f'Missing: {name}')
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append(f'Changed: {name}')
    # Detect leftover/accidentally added method variants as well as missing files.
    actual = {str(p.relative_to(root)) for p in (root / 'indexer_method').rglob('*')
              if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    expected = {n for n in manifest['files'] if n.startswith('indexer_method/')}
    errors.extend(f'Unexpected method file: {n}' for n in sorted(actual - expected))
    return errors


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    errors = verify(root)
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        raise SystemExit(1)
    print('Release file hashes verified. GPU execution is not part of this check.')
