"""Release integrity and fused-adapter regressions. No real Torch/CUDA import."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
METHOD = ROOT / 'indexer_method'
sys.path.insert(0, str(ROOT))


class ReleaseTests(unittest.TestCase):
    def test_file_manifest(self):
        from scripts.verify_release import verify
        self.assertEqual(verify(ROOT), [])

    def test_calibration_and_header_hashes(self):
        config = json.loads((METHOD / 'calibration.json').read_text())
        for entry in config.values():
            self.assertEqual(entry['candidate_count'], 8192)
            self.assertEqual(entry['effective_bits'], 3)
            if 'family' in entry:
                path = METHOD / 'calibration' / entry['family']
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entry['family_sha256'])
        for folder in ['kernels/decode', 'kernels/decode/sm100']:
            path = METHOD / folder
            record = json.loads((path / 'header_provenance.json').read_text())
            self.assertEqual(hashlib.sha256((path / 'paged_hist.cuh').read_bytes()).hexdigest(),
                             record['instrumented_sha256'])
        tables = json.loads((METHOD / 'tables.json').read_text())
        self.assertEqual(set(tables), {str(n) for n in range(61)})
        for entry in tables.values():
            self.assertEqual(sorted(entry['learned']), list(range(64)))

    def test_package_and_public_imports_do_not_initialize_gpu(self):
        code = """import sys
import indexer_method
assert set(indexer_method.__all__) == {'install', 'DecodeSelector'}
assert not {'torch', 'triton', 'deep_gemm', 'sglang'}.intersection(sys.modules)
"""
        subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, check=True)

    def test_local_imports_are_self_contained(self):
        for path in METHOD.rglob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                if not isinstance(node, ast.ImportFrom) or not node.level:
                    continue
                base = path.parent
                for _ in range(node.level - 1):
                    base = base.parent
                self.assertTrue(base == METHOD or METHOD in base.parents, str(path))
                target = base.joinpath(*(node.module or '').split('.'))
                self.assertTrue(target.is_dir() or target.with_suffix('.py').is_file(),
                                f'{path}: {node.module}')

    def test_sm100_fused_adapter_uses_native_schedule(self):
        class Tensor:
            def __init__(self, shape):
                self.shape = shape
                self.device = 'cuda:0'

            def view(self, *args):
                return self

        for sms in [132, 148, 152]:
            calls = []
            result = object()

            def native(*args):
                calls.append(args)
                return lambda: result

            torch = SimpleNamespace(float8_e4m3fn='fp8', int32='int32',
                empty=lambda shape, **kw: Tensor(shape),
                cuda=SimpleNamespace(get_device_properties=lambda _: SimpleNamespace(multi_processor_count=sms)))
            with patch.dict(sys.modules, {'torch': torch,
                    'indexer_method.kernels.decode.sm100.ops': SimpleNamespace(NativeScorer=native)}):
                spec = importlib.util.spec_from_file_location('indexer_method.kernels.decode.scorer_sm100',
                    METHOD / 'kernels/decode/scorer_sm100.py')
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                q, cache, weights = Tensor((1,64,128)), Tensor((2048,8448)), Tensor((1,64))
                lengths, pages, schedule = Tensor((1,)), Tensor((1,2048)), Tensor((sms+1,2))
                op = module.Scorer(q, cache, weights, lengths, pages, schedule)
                self.assertEqual(op.mode, 'native_fused')
                self.assertIs(op.schedule, schedule)
                self.assertEqual(op.hist.shape, (1,sms,2048))
                self.assertIs(calls[0][1], cache)
                self.assertIs(calls[0][5], schedule)
                self.assertIs(calls[0][6], op.hist)
                self.assertEqual(calls[0][-2:], (131072,sms))
                self.assertIs(op.score(), result)


if __name__ == '__main__':
    unittest.main()
