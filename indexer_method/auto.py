"""Opt-in hardware dispatch. Resolve the backend once at worker initialization."""
from importlib import import_module


def _backend(capability, stage):
    if capability in ((9,0),(10,0)):
        return import_module(f'indexer_method.{stage}')
    raise RuntimeError(f'Unsupported indexer device capability {capability}')


def install(*, per_request=False, tail_alignment=256):
    import torch
    backend = _backend(torch.cuda.get_device_capability(), 'prefill')
    return backend.install(per_request=per_request, tail_alignment=tail_alignment)


def DecodeSelector(q, cache, weights, lengths, pages, token_table, schedule):
    import torch
    backend = _backend(torch.cuda.get_device_capability(q.device), 'decode')
    return backend.DecodeSelector(q, cache, weights, lengths, pages, token_table, schedule)
