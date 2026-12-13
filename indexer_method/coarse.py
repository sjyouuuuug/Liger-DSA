"""Learned G8 merge, affine Q4 preparation and packed RB3 scan."""
from .kernels.query_merge.ops import extension as merge_extension
from .kernels.query_pack.ops import prepare_extension
from .kernels.coarse.ops import extension as scan_extension

class Coarse:
    def __init__(self,rows,positions,capacity,device,center,transform,order,capture_scores=False):
        import torch
        assert rows>=1 and 1<=len(positions)<=32
        assert all(type(i) is int and 0<=i<rows for i in positions)
        assert capacity%64==0 and 64<=capacity<=1048576
        self.rows=rows;self.batch=len(positions);self.capacity=capacity
        self.indices=torch.tensor(positions,device=device,dtype=torch.int64)
        self.lengths=torch.empty(self.batch,device=device,dtype=torch.int32)
        self.packed=torch.empty(self.batch,16,16,device=device,dtype=torch.int32)
        self.meta=torch.empty(self.batch,16,2,device=device,dtype=torch.float32)
        self.merged_debug=torch.empty(self.batch,16,128,device=device,dtype=torch.float32)
        # The old scan validates this buffer but ignores it for signed groups.
        self.weights=torch.zeros(self.batch,64,device=device,dtype=torch.float32)
        self.scores=torch.empty((self.batch,capacity) if capture_scores else (0,),device=device,dtype=torch.float32)
        self.prefixes=torch.empty(self.batch,capacity,device=device,dtype=torch.uint16)
        self.histogram=torch.empty(self.batch,32,2048,device=device,dtype=torch.int32)
        self.capture_scores=capture_scores
        self.empty_dots=torch.empty(0,device=device,dtype=torch.int32)
        self.empty_terms=torch.empty(0,device=device)
        self.unused_weights=torch.zeros(self.batch,64,device=device)
        self.tiled=torch.empty(self.batch,16,16,device=device,dtype=torch.int32)
        self.center=center;self.inverse=torch.linalg.inv(transform)
        self.shifts=torch.arange(0,32,4,device=device,dtype=torch.int64)
        self.u=torch.empty_like(self.merged_debug)
        self.bias=torch.empty((self.batch,16),device=device)
        assert sorted(order)==list(range(64))
        self.order=torch.tensor(order,device=device,dtype=torch.int32)

    def prepare(self,q,w,lengths,debug=False):
        import torch
        merge_extension().merge(q,w,self.indices,self.order,self.merged_debug)
        torch.matmul(self.merged_debug,self.inverse,out=self.u)
        torch.matmul(self.merged_debug,self.center,out=self.bias)
        prepare_extension().pack(self.u,self.bias,lengths,self.indices,self.packed,self.tiled,self.meta,self.unused_weights,self.lengths,self.empty_terms)
        if debug:
            codes=((self.packed.long()[...,None]>>self.shifts)&15).flatten(-2)
            self.qcodes=torch.where(codes>=8,codes-16,codes).int()

    def scan(self,keys,factors,pages):
        scan_extension().scan(keys,factors,self.tiled,self.meta,self.unused_weights,pages,self.lengths,self.scores,self.prefixes,self.histogram,self.empty_dots,self.empty_terms,8,False,self.capture_scores)
        return self.prefixes

    def __call__(self,keys,factors,q,w,pages,lengths):
        self.prepare(q,w,lengths)
        return self.scan(keys,factors,pages)
