"""CPU-only unified dispatch/replay-contract tests with mocked device adapters."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('indexer_method.decode',ROOT/'indexer_method/decode.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)

class Tensor:
    def __init__(self,shape,dtype='int32'):
        shape=(shape,) if isinstance(shape,int) else shape
        self.shape=shape;self.ndim=len(shape);self.dtype=dtype;self.device='cuda:0';self.is_cuda=True
    def is_contiguous(self):return True

class UnifiedDecodeTests(unittest.TestCase):
    def test_shared_call_contract_on_both_devices(self):
        for capability in [(9,0),(10,0)]:
            calls=[]
            schedule=Tensor((149,2));scores=object()
            def collect(*args):calls.append(args)
            def scorer(*args):
                return SimpleNamespace(hist=Tensor((1,148,2048)),schedule=schedule,
                                       mode='native_fused',score=lambda:scores)
            ext=SimpleNamespace(select=collect)
            torch=SimpleNamespace(uint8='uint8',int32='int32',float32='float32',
                empty=lambda shape,**kw:Tensor(shape,kw['dtype']),
                cuda=SimpleNamespace(get_device_capability=lambda _:capability,
                    get_device_properties=lambda _:SimpleNamespace(multi_processor_count=148),
                    device=lambda _:nullcontext()))
            modules={'torch':torch,
                'indexer_method.kernels.decode.kernels':SimpleNamespace(Scorer=scorer,extension=lambda:ext),
                'indexer_method.kernels.decode.scorer_sm100':SimpleNamespace(Scorer=scorer),
                'indexer_method.kernels.decode.collector':SimpleNamespace(extension=lambda:ext)}
            width=131072 if capability==(9,0) else 262144
            inputs=[Tensor((1,64,128),'uint8'),Tensor((8,8448),'uint8'),
                    Tensor((1,64),'float32'),Tensor((1,)),Tensor((1,width//64)),Tensor((1,width)),schedule]
            with patch.dict(sys.modules,modules):
                op=mod.DecodeSelector(*inputs)
                output=op();self.assertIs(op(),output)
            self.assertEqual(len(calls),2)
            self.assertIs(calls[0][0],scores)
            self.assertIs(calls[0][4],schedule)
            self.assertIs(calls[0][-1],output)
            self.assertEqual(output.shape,(1,2048))
            self.assertEqual(op.scorer_mode,'native_fused')

    def test_device_limits_and_no_copied_implementations(self):
        self.assertEqual(mod.width_limit((9,0)),131072)
        self.assertEqual(mod.width_limit((10,0)),262144)
        with self.assertRaises(ValueError):mod.width_limit((8,0))
        self.assertFalse((ROOT/'indexer_method/blackwell').exists())
        for name in ['decode_extended.py','decode_select.cu','decode_binding.cpp']:
            self.assertFalse((ROOT/'experiments/07_scalability'/name).exists())
        for p in (ROOT/'indexer_method').rglob('*.py'):
            self.assertNotIn('indexer_method.blackwell',p.read_text())

if __name__=='__main__':unittest.main()
