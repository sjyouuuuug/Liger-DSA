import triton
import triton.language as tl
@triton.jit
def _mark(Ids, Bitmap, N: tl.constexpr, COUNT: tl.constexpr,
          TOTAL: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    key = tl.load(Ids + i, i < TOTAL, other=0)
    tile = i // (8 * COUNT)
    tl.atomic_or(Bitmap + tile * N + key, 1, i < TOTAL)

@triton.jit
def _count(Bitmap, Counts, N: tl.constexpr, BLOCKS: tl.constexpr, B: tl.constexpr):
    block, tile = tl.program_id(0), tl.program_id(1)
    i = block * B + tl.arange(0, B)
    present = tl.load(Bitmap + tile * N + i, i < N, other=0)
    tl.store(Counts + tile * BLOCKS + block, tl.sum(present, 0))

@triton.jit
def _compact_fixed(Bitmap,Counts,Output,Sizes,N:tl.constexpr,CAP:tl.constexpr,
                   BLOCKS:tl.constexpr,CB:tl.constexpr,B:tl.constexpr):
    block,tile=tl.program_id(0),tl.program_id(1)
    blocks=tl.arange(0,CB)
    counts=tl.load(Counts+tile*BLOCKS+blocks,blocks<BLOCKS,other=0)
    offset=tl.sum(tl.where(blocks<block,counts,0),0)
    size=tl.sum(counts,0)
    if block==0:tl.store(Sizes+tile,size)
    i=block*B+tl.arange(0,B)
    present=tl.load(Bitmap+tile*N+i,i<N,other=0)
    position=offset+tl.cumsum(present,0)-1
    tl.store(Output+tile*CAP+position,i,(i<N)&(present!=0)&(position<CAP))
    # Filler indices >= size; emitted indices < size. Writes are disjoint even
    # when their CTAs run in arbitrary order. N >= CAP covers all filler slots.
    tl.store(Output+tile*CAP+i,N,(i<CAP)&(i>=size))

@triton.jit
def _gather_direct(Native, NativeF32, Pages, Slots, Logical, Sizes, Physical, Raw, Scale,
                   N: tl.constexpr, CAP: tl.constexpr, SS: tl.constexpr, B: tl.constexpr):
    block, tile = tl.program_id(0), tl.program_id(1)
    size = tl.load(Sizes + tile)
    row = block * B + tl.arange(0, B)
    logical = tl.load(Logical + tile * CAP + row, row < CAP, other=N)
    valid = (row < size) & (logical >= 0) & (logical < N)
    page = tl.load(Pages + logical // 64, valid, other=0)
    token = logical % 64
    physical = tl.load(Slots + logical * SS, valid, other=-1)
    tl.store(Physical + tile * CAP + row, physical, row < CAP)
    dim = tl.arange(0, 128)
    value = tl.load(Native + page[:, None] * 8448 + token[:, None] * 128 + dim[None, :],
                    valid[:, None], other=0)
    tl.store(Raw + (tile * CAP + row[:, None]) * 128 + dim[None, :], value, (row < CAP)[:, None])
    scale = tl.load(NativeF32 + page * 2112 + 2048 + token, valid, other=0.)
    tl.store(Scale + tile * CAP + row, scale, row < CAP)

class Pools:
    def __init__(self,anchors,n,device,count):
        import torch,triton
        assert 1<=anchors<=32 and n>=65536 and n%64==0
        assert 2048<=count<=16384 and count%64==0
        self.anchors,self.n,self.count=anchors,n,count
        self.tiles,self.cap=(anchors+7)//8,min(n,8*count)
        self.block=2048;self.blocks=triton.cdiv(n,self.block)
        self.bitmap=torch.empty(self.tiles,n,device=device,dtype=torch.int32)
        self.counts=torch.empty(self.tiles,self.blocks,device=device,dtype=torch.int32)
        self.logical=torch.empty(self.tiles,self.cap,device=device,dtype=torch.int32)
        self.sizes=torch.empty(self.tiles,device=device,dtype=torch.int32)
        self.raw=torch.empty(self.tiles,self.cap,128,device=device,dtype=torch.uint8)
        self.scale=torch.empty(self.tiles,self.cap,device=device)
        self.physical=torch.empty(self.tiles,self.cap,device=device,dtype=torch.int32)

    def __call__(self, ids, native, pages, slots):
        import torch
        assert ids.dtype == torch.int32 and ids.is_contiguous() and ids.shape == (self.anchors, self.count)
        assert native.dtype == torch.uint8 and native.is_contiguous() and native.shape[1] == 8448
        assert pages.dtype == torch.int32 and pages.is_contiguous() and pages.shape == (self.n // 64,)
        assert slots.dtype == torch.int32 and slots.ndim == 1 and slots.numel() >= self.n
        self.bitmap.zero_()
        _mark[(triton.cdiv(ids.numel(), 256),)](ids, self.bitmap, self.n, self.count, ids.numel(), 256)
        _count[(self.blocks, self.tiles)](self.bitmap, self.counts, self.n, self.blocks, self.block)
        _compact_fixed[(self.blocks, self.tiles)](self.bitmap, self.counts, self.logical, self.sizes,
            self.n, self.cap, self.blocks, triton.next_power_of_2(self.blocks), self.block)
        _gather_direct[(self.cap // 32, self.tiles)](native, native.view(torch.float32), pages, slots,
            self.logical, self.sizes, self.physical, self.raw, self.scale,
            self.n, self.cap, slots.stride(0), 32, num_warps=4)
        return self.logical, self.physical, self.raw, self.scale, self.sizes
