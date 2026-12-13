from collections import OrderedDict
from .kernels.refine.ops import extension
from .kernels.topk.ops import transform
class Refine:
    def __init__(self,rows,device):
        import torch
        self.zero=torch.zeros(rows,device=device,dtype=torch.int32)
        self.cu=torch.tensor([0,rows],device=device,dtype=torch.int32)
        self.name='vector_both'
        self.maps=OrderedDict();self.workspaces=OrderedDict()
        capability=torch.cuda.get_device_capability(device)
        if capability not in ((9,0),(10,0)):
            raise RuntimeError(f'Unsupported FP8 refinement capability {capability}')
        self.native_sm100=capability==(10,0)
        # Never load/compile the Hopper WGMMA extension on SM100.
        self.ext=None if self.native_sm100 else extension(64,torch.cuda.get_device_properties(device).multi_processor_count)
        self.bind_count=0

    def score(self,logical,raw,scale,qb,weights,lengths):
        import torch
        assert qb.shape[1:]==(64,128)
        ends=torch.searchsorted(logical,lengths,out_int32=True)
        if self.native_sm100:
            import deep_gemm
            scores=deep_gemm.fp8_mqa_logits(qb.view(torch.float8_e4m3fn),
                (raw.view(torch.float8_e4m3fn),scale),weights,self.zero,ends,clean_logits=False)
            return scores,ends
        key=(qb.device.index,tuple((t.data_ptr(),tuple(t.shape),tuple(t.stride()),str(t.dtype)) for t in (qb,raw,scale,weights)))
        if key not in self.maps:
            assert not torch.cuda.is_current_stream_capturing(),'Warm all descriptors before capture'
            self.maps[key]=self.ext.bind(qb,raw,scale,weights,1);self.bind_count+=1
            while len(self.maps)>128:self.maps.popitem(last=False)
        self.maps.move_to_end(key)
        shape=(len(qb),len(raw),qb.device.index)
        if shape not in self.workspaces:
            assert not torch.cuda.is_current_stream_capturing(),'Warm score workspace before capture'
            self.workspaces[shape]=torch.empty(((len(qb)+3)//4*4,len(raw)+256),device=qb.device,dtype=torch.float32)
            while len(self.workspaces)>2:self.workspaces.popitem(last=False)
        self.workspaces.move_to_end(shape);storage=self.workspaces[shape]
        self.ext.launch(self.maps[key],qb,raw,scale,weights,self.zero,ends,storage,1)
        return storage[:len(qb),:len(raw)],ends

    def __call__(self, logical, physical_pool, raw, scale, qb, weights, lengths, output):
        scores, ends = self.score(logical, raw, scale, qb, weights, lengths)
        return transform(self.name, scores, ends, physical_pool.reshape(1, -1), self.cu, output)
