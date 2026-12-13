from .coarse import Coarse
from .pools import Pools
from .refine import Refine
from .kernels.candidates.ops import Candidates
def groups(rows, tile_rows, anchors):
    assert rows > 0 and tile_rows in [256, 512, 1024] and anchors in [4, 8, 16]
    tiles = [(lo, min(lo + tile_rows, rows)) for lo in range(0, rows, tile_rows)]
    result = []
    tiles_per_group=min(8,32//anchors)
    for first in range(0, len(tiles), tiles_per_group):
        parts, positions = [], []
        for lo, hi in tiles[first:first + tiles_per_group]:
            count = min(anchors, hi - lo)
            local = [0] if count == 1 else [round(i * (hi - lo - 1) / (count - 1)) for i in range(count)]
            begin = len(positions)
            positions.extend(lo + i for i in local)
            parts.append((lo, hi, begin, len(positions)))
        result.append((parts, positions))
    return result

class State:
    def __init__(self, rows, n, count, device, center, transform, order, *,
                 coarse_factory=Coarse, refine_factory=Refine):
        import torch
        assert 1 <= rows <= 8192 and n >= 65536 and n % 64 == 0 and count in (6144,8192)
        self.rows, self.n = rows, n
        self.plan = groups(rows, 512, 8)
        self.indices = [torch.tensor(pos, device=device, dtype=torch.int64) for _, pos in self.plan]
        self.coarse, self.candidates, self.pools, self.refine = {}, {}, {}, {}
        for parts, pos in self.plan:
            if len(pos) not in self.coarse:
                self.coarse[len(pos)] = coarse_factory(rows,pos,n,device,center,transform,order)
                self.candidates[len(pos)] = Candidates(len(pos), n, count, device)
                self.pools[len(pos)] = Pools(len(pos), n, device, count)
            for lo, hi, _, _ in parts:
                if hi - lo not in self.refine:
                    self.refine[hi - lo] = refine_factory(hi - lo, device)
        cursor = 0
        for parts, _ in self.plan:
            for lo, hi, _, _ in parts:
                assert lo == cursor and hi > lo
                cursor = hi
        assert cursor == rows

    def __call__(self, keys, factors, qb, weights, pages, lengths, native_pages, slots, audit=None):
        import torch
        assert qb.dtype == torch.uint8 and qb.shape[0] >= self.rows and qb.shape[1:] == (64, 128)
        assert weights.shape == (qb.shape[0], 64) and lengths.numel() == self.rows
        result = torch.empty((qb.shape[0], 2048), device=qb.device, dtype=torch.int32)
        if qb.shape[0] > self.rows:
            result[self.rows:].fill_(-1)
        pp = pages[:, :self.n // 64].contiguous()
        # The diagnostic inverse is never constructed during normal selection.
        if audit is not None:
            inverse = torch.full((native_pages.shape[0] * 64,), -1, device=qb.device, dtype=torch.int32)
            inverse[slots.long()] = torch.arange(slots.numel(), device=qb.device, dtype=torch.int32)
        for (parts, positions), indices in zip(self.plan, self.indices):
            batch = len(positions)
            coarse = self.coarse[batch]
            coarse.indices = indices
            prefix = coarse(keys, factors, qb[:self.rows], weights[:self.rows],
                            pp, lengths)
            ids = self.candidates[batch](prefix, coarse.histogram, coarse.lengths)
            logicals, physicals, raws, scales, sizes = self.pools[batch](ids, native_pages, pp[0], slots)
            for tile, (lo, hi, begin, end) in enumerate(parts):
                physical = self.refine[hi - lo](logicals[tile], physicals[tile], raws[tile], scales[tile],
                    qb[lo:hi], weights[lo:hi], lengths[lo:hi], result[lo:hi])
                if audit is not None:
                    logical = inverse[physical.long()]
                    audit(lo, hi, ids[begin:end], logicals[tile], sizes[tile],
                          raws[tile], scales[tile], logical, physical)
        return result

def state(rows,n,count,device,model,center,transform,order):
    assert model=="deepseek"
    return State(rows,n,count,device,center,transform,order)
