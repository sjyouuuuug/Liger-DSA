"""Read-only B1 metadata view for Native scoring of final query rows."""
import copy,dataclasses
class TailMetadata:
 def __init__(self,base,rows,count):
  import torch
  assert 0<count<=rows and len(base.get_indexer_seq_len_cpu())==1
  self.base=base;self.lo=rows-count;self.hi=rows
  device=base.get_seqlens_expanded().device
  offsets=getattr(base.attn_metadata,'topk_indices_offset',None)
  changes=dict(cu_seqlens_q=torch.tensor([0,count],device=device,dtype=torch.int32),topk_indices_offset=None if offsets is None else offsets[self.lo:rows].contiguous())
  if dataclasses.is_dataclass(base.attn_metadata):
   self.attn_metadata=dataclasses.replace(base.attn_metadata,**changes)
  else:
   self.attn_metadata=copy.copy(base.attn_metadata)
   for name,value in changes.items():setattr(self.attn_metadata,name,value)

 def __getattr__(self,name):return getattr(self.base,name)
 def get_indexer_kvcache_range(self):return tuple(x[self.lo:self.hi].contiguous() for x in self.base.get_indexer_kvcache_range())
 def get_seqlens_expanded(self):return self.base.get_seqlens_expanded()[self.lo:self.hi].contiguous()
 def get_token_to_batch_idx(self):return self.base.get_token_to_batch_idx()[self.lo:self.hi].contiguous()
 def get_dsa_extend_len_cpu(self):return [self.hi-self.lo]
 def topk_transform(self,*args,**kwargs):
  from sglang.srt.layers.attention.dsa_backend import DSAIndexerMetadata
  return DSAIndexerMetadata.topk_transform(self,*args,**kwargs)
def native_tail(original,owner,dual,batch,layer,q,w,metadata,rows,count):
 assert batch.batch_size==1 and 0<rows<=len(q)
 count=min(count,rows);view=TailMetadata(metadata,rows,count)
 return original(owner,dual,batch,layer,q[rows-count:rows].contiguous(),w[rows-count:rows].contiguous(),view,None)


def tail_count(rows, alignment=256):
 """Rows in an incomplete query block; aligned chunks require no fallback."""
 if alignment not in (0,256):raise ValueError("alignment must be 0 or 256")
 if rows < 0:raise ValueError("rows must be nonnegative")
 return rows % alignment if alignment else 0
