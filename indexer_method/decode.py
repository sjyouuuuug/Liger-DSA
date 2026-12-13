"""Shared prepared B1 decode selector for SM90 and SM100.

Only scoring/histogram production and compilation vary by architecture. Buffer
validation, Top-K collection, physical mapping and replay contract are shared.
"""

def width_limit(capability):
    if capability==(9,0):return 131072
    if capability==(10,0):return 262144
    raise ValueError(f'Unsupported decode capability: {capability}')


class DecodeSelector:
    def __init__(self,q,cache,weights,lengths,pages,token_table,schedule):
        import torch
        capability=torch.cuda.get_device_capability(q.device)
        limit=width_limit(capability)
        if pages.ndim!=2 or pages.shape[0]!=1:
            raise ValueError('pages must be INT32 [1,page_count]')
        width=pages.shape[1]*64
        specs=[(q,(1,64,128),torch.uint8),(weights,(1,64),torch.float32),
               (lengths,(1,),torch.int32),(pages,(1,width//64),torch.int32),
               (token_table,(1,width),torch.int32)]
        if any(t.shape!=shape or t.dtype!=dtype for t,shape,dtype in specs):
            raise ValueError('Invalid B1 Q/weights/lengths/pages/token table')
        if not 2048<=width<=limit or cache.ndim!=2 or cache.shape[1]!=8448:
            raise ValueError(f'Invalid cache or width; device supports 2048..{limit}')
        if cache.dtype!=torch.uint8 or schedule.dtype!=torch.int32:
            raise ValueError('cache/schedule must be uint8/int32')
        for tensor in (q,cache,weights,lengths,pages,token_table,schedule):
            if not tensor.is_cuda or tensor.device!=q.device or not tensor.is_contiguous():
                raise ValueError('Buffers must be contiguous on the same CUDA device')
        sms=torch.cuda.get_device_properties(q.device).multi_processor_count
        if schedule.shape!=(sms+1,2) or not 32<=sms<=256:
            raise ValueError('Expected native per-SM schedule and 32..256 SMs')
        if capability==(9,0):
            from .kernels.decode.kernels import Scorer,extension
            self.scorer=Scorer(q,cache,weights,lengths,pages,schedule,True)
            self.scorer_mode='native_fused'
            self.collect=extension().select
        else:
            from .kernels.decode.scorer_sm100 import Scorer
            from .kernels.decode.collector import extension
            self.scorer=Scorer(q,cache,weights,lengths,pages,schedule)
            self.scorer_mode=self.scorer.mode
            with torch.cuda.device(q.device):self.collect=extension().select
        self.lengths,self.token_table=lengths,token_table
        self.schedule=self.scorer.schedule
        self.hist=self.scorer.hist
        self.shards=self.hist.shape[1]
        self.width=width
        self.meta=torch.empty(2,device=q.device,dtype=torch.int32)
        self.offsets=torch.empty((self.shards,2),device=q.device,dtype=torch.int32)
        self.output=torch.empty((1,2048),device=q.device,dtype=torch.int32)

    def __call__(self):
        """Borrowed physical IDs; update bound input contents and schedule in place.

        Construct and warm outside Graph capture. Each invocation overwrites output.
        """
        scores=self.scorer.score()
        self.collect(scores,self.lengths,self.token_table,self.hist,self.schedule,
                     self.meta,self.offsets,self.output)
        return self.output
