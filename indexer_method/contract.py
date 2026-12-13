"""Pure CPU admission for the explicit new-runtime prefill adapter."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Shape:
    batch_size: int
    rows: int
    padded_rows: int
    end: int
    heads: int
    head_dim: int
    topk: int
    page_size: int
    ordinary_extend: bool
    context_parallel: bool
    capturing: bool
    transform: str
    fused_topk: bool
    fp8_query: bool
    float_weights: bool


def admit(s):
    if s.capturing:return False,'outer_graph_capture'
    if not s.ordinary_extend:return False,'not_ordinary_prefill'
    if s.context_parallel:return False,'context_parallel'
    if s.batch_size!=1:return False,'batch_not_one'
    if s.heads != 64 or s.head_dim!=128:return False,'query_layout'
    if s.topk!=2048 or s.page_size!=64:return False,'index_layout'
    if s.transform!='PAGED' or not s.fused_topk:return False,'output_address_space'
    if not s.fp8_query or not s.float_weights:return False,'dtype'
    if not (1<=s.rows<=8192 and s.padded_rows>=s.rows):return False,'query_count'
    if not (57344<=s.end<=131072 and s.end-s.rows>=2048):return False,'prefix_range'
    return True,'supported'


def request_profile(rids):
    if not isinstance(rids,(list,tuple)) or len(rids)!=1 or not isinstance(rids[0],str):return 'native'
    return 'ABC' if rids[0].startswith('abc-smoke-') else 'native'


# PCG has a cached ForwardBatch whose rids need not match the current request.
# Scope dispatch to the actual ModelRunner call, with thread/task isolation.
from contextlib import contextmanager
from contextvars import ContextVar
_REQUEST_PROFILE=ContextVar('indexer_request_profile',default=None)

@contextmanager
def request_context(rids):
    token=_REQUEST_PROFILE.set(request_profile(rids))
    try:yield
    finally:_REQUEST_PROFILE.reset(token)

def active_request_profile(rids):
    current=_REQUEST_PROFILE.get()
    return request_profile(rids) if current is None else current
