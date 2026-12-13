"""CPU-only port contract checks. Actual instruction correctness requires a GPU run."""
import ast
import importlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

class PortTests(unittest.TestCase):
    def test_compiler_targets_and_cache_are_per_architecture(self):
        for suffix,entry in [('coarse','extension'),('query_pack','prepare_extension'),
                             ('encode_fp8','extension'),('encode_transformed','extension')]:
            mod=importlib.import_module('indexer_method.kernels.'+suffix+'.ops')
            mod._extension.cache_clear()
            calls=[]
            def load(**kw):calls.append(kw);return object()
            current=[(9,0)]
            torch=SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda:current[0]))
            with patch.dict(sys.modules,{'torch':torch,'torch.utils.cpp_extension':SimpleNamespace(load=load)}):
                h=getattr(mod,entry)();self.assertIs(getattr(mod,entry)(),h)
                current[0]=(10,0);b=getattr(mod,entry)();self.assertIs(getattr(mod,entry)(),b)
                self.assertIsNot(h,b)
                self.assertEqual(len(calls),2)
                self.assertIn('code=sm_90a',calls[0]['extra_cuda_cflags'][-1])
                self.assertIn('code=sm_100',calls[1]['extra_cuda_cflags'][-1])
                self.assertEqual(calls[1]['name'],'blackwell_100_'+calls[0]['name'])
                self.assertEqual(calls[0]['sources'],calls[1]['sources'])
                self.assertEqual(calls[0]['extra_cuda_cflags'][:-1],calls[1]['extra_cuda_cflags'][:-1])
            mod._extension.cache_clear()

    def test_both_devices_install_same_backend_and_tail_contract(self):
        import indexer_method.prefill as prefill
        for capability in [(9,0),(10,0)]:
            calls=[]
            def activate(**kw):calls.append(kw);return 'installed'
            torch=SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda:capability))
            with patch.dict(sys.modules,{'torch':torch,'indexer_method.runtime':SimpleNamespace(install=activate)}):
                self.assertEqual(prefill.install(per_request=True,tail_alignment=256),'installed')
            self.assertEqual(calls,[dict(per_request=True,tail_alignment=256)])

    def test_sm100_never_constructs_hopper_refinement_extension(self):
        # Load only the class under test; all CUDA dependencies are mocked.
        tree=ast.parse((ROOT/'indexer_method/refine.py').read_text())
        tree.body=[n for n in tree.body if not isinstance(n,(ast.Import,ast.ImportFrom))]
        from collections import OrderedDict
        calls=[];scores=object();ends=object()
        def extension(*args):calls.append(args);return object()
        ns=dict(OrderedDict=OrderedDict,extension=extension,transform=lambda *args:None)
        exec(compile(tree,'refine.py','exec'),ns)
        class Tensor:
            shape=(512,64,128)
            def view(self,*args):return self
        for capability in [(9,0),(10,0)]:
            calls.clear()
            torch=SimpleNamespace(int32='int32',uint8='uint8',float8_e4m3fn='fp8',
                zeros=lambda *a,**k:object(),tensor=lambda *a,**k:object(),
                searchsorted=lambda *a,**k:ends,
                cuda=SimpleNamespace(get_device_capability=lambda _:capability,
                    get_device_properties=lambda _:SimpleNamespace(multi_processor_count=148)))
            dg=SimpleNamespace(fp8_mqa_logits=lambda *args,**kw:scores)
            with patch.dict(sys.modules,{'torch':torch,'deep_gemm':dg}):
                op=ns['Refine'](512,'cuda:0')
                if capability==(10,0):
                    self.assertEqual(calls,[])
                    self.assertEqual(op.score(None,Tensor(),None,Tensor(),None,None),(scores,ends))
                else:self.assertEqual(calls,[(64,148)])

    def test_no_fp4_prefill_path_left(self):
        for f in ['backend_fp4.py','pipeline_fp4.py','kernels/coarse/fp4.py','kernels/coarse/fp4_direct.py']:
            self.assertFalse((ROOT/'indexer_method'/f).exists())
        for p in (ROOT/'indexer_method').rglob('*.py'):
            self.assertNotIn('mm_fp4',p.read_text())
        scan=(ROOT/'indexer_method/kernels/coarse/scan.cuh').read_text()
        self.assertIn('mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32',scan)
        self.assertNotIn('wgmma',scan)

if __name__=='__main__':unittest.main()
