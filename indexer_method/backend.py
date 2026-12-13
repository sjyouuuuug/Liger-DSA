"""All61 learned G8 grouping adapter; full re-encoding is timed.
Unsampled layers use uncentered identity RB3, explicitly an unvalidated extension.
No persistent compressed KV mirror and no CPU offload.
"""
import os
from collections import OrderedDict
from threading import RLock,get_ident
from pathlib import Path
import hashlib,json

class Backend:
    def __init__(self):
        self.budget=int(os.environ.get("INDEXER_PREFILL_BUDGET", "8192"))
        assert self.budget in (6144,8192)
        self.layout="learned"
        self.tables=json.loads(Path(__file__).with_name("tables.json").read_text());self.orders={}
        assert set(self.tables)=={str(i) for i in range(61)}, "All61 grouping tables required"
        assert all(sorted(x[self.layout])==list(range(64)) for x in self.tables.values())
        self.lock=RLock();self.cache=OrderedDict();self.matrices={}
        self.config=json.loads(Path(__file__).with_name('calibration.json').read_text())

    def matrix(self,layer,device):
        import torch
        key=(layer,device.index)
        if key not in self.matrices:
            c=self.config.get(str(layer));transformed=c is not None and c['method']!='original_RB2/merged_q4'
            A=torch.eye(128,device=device)
            if transformed:
                path=Path(__file__).resolve().parent/'calibration'/c['family'];assert hashlib.sha256(path.read_bytes()).hexdigest()==c['family_sha256']
                alpha=str(float(c['method'].split('white_a')[1].split('_')[0]))
                A=torch.tensor(json.loads(path.read_text())['whitening_family'][alpha],device=device)
            self.matrices[key]=(A,torch.linalg.inv(A),transformed)
        return self.matrices[key]

    def __call__(self,pool,layer,q,w,metadata,rows,end):
        import torch
        from .selector import state
        from .refine import Refine
        from .kernels.encode_fp8.ops import encode
        from .kernels.encode_transformed.ops import Encoder
        assert q.shape[1:]==(64,128)
        capacity=max(65536,(end+63)//64*64)
        native=pool.get_index_k_with_scale_buffer(layer).view(-1,8448)
        pages=metadata.get_page_table_64()[:,:capacity//64].contiguous()
        if pages.shape[1]<capacity//64:pages=torch.nn.functional.pad(pages,(0,capacity//64-pages.shape[1]),value=0)
        slots=metadata.get_page_table_1()[0,:end].long().contiguous()
        raw,scale=pool.get_index_k_scale_buffer(layer,metadata.get_indexer_seq_len(),pages,end,end)
        raw=raw[:end].view(torch.uint8).contiguous();scale=scale.view(torch.float32).reshape(-1)[:end].contiguous()
        phys=native.shape[0]*64;stream=torch.cuda.current_stream(q.device)
        identity=(q.device.index,get_ident(),stream.cuda_stream,rows,capacity,phys)
        with self.lock:
            A,inverse,transformed=self.matrix(layer,q.device)
            if identity not in self.cache:
                center=torch.zeros(128,device=q.device)
                op=state(rows,capacity,self.budget,q.device,'deepseek',center,torch.eye(128,device=q.device),self.tables[str(layer)][self.layout])
                self.cache[identity]=(op,torch.zeros((phys,48),device=q.device,dtype=torch.uint8),torch.zeros(phys,device=q.device))
                while len(self.cache)>2:self.cache.popitem(last=False)
            self.cache.move_to_end(identity);op,packed,factors=self.cache[identity]
            status=torch.empty(end,device=q.device,dtype=torch.int32)
            center=torch.zeros(128,device=q.device)
            if transformed:
                k=raw.view(torch.float8_e4m3fn).float()*scale[:,None];center=k[:8192].mean(0)
                saved=torch.backends.cuda.matmul.allow_tf32
                try:
                    torch.backends.cuda.matmul.allow_tf32=True;z=(k-center)@A.T
                finally:torch.backends.cuda.matmul.allow_tf32=saved
                Encoder('float').encode_float(z,slots,packed,factors,status,torch.empty(0,device=q.device),False,False)
            else:encode(raw,scale,slots,packed,factors,status)
            key=(layer,q.device.index)
            if key not in self.orders:self.orders[key]=torch.tensor(self.tables[str(layer)][self.layout],device=q.device,dtype=torch.int32)
            for coarse in op.coarse.values():
                coarse.order.copy_(self.orders[key])
                coarse.center.copy_(center);coarse.inverse.copy_(inverse)
            lengths=metadata.get_seqlens_expanded()[:rows].contiguous()
            mapped=(pages[0,:,None]*64+torch.arange(64,device=q.device,dtype=torch.int32)).reshape(-1)
            return op(packed,factors,q[:rows].view(torch.uint8).contiguous(),w[:rows,:,0].contiguous(),pages,lengths,native,mapped).clone()
