"""Install the shared RB3/Q4 prefill method on Hopper or Blackwell."""
def install(*,per_request=False,tail_alignment=256):
    from .runtime import install as activate
    import torch
    capability=torch.cuda.get_device_capability()
    if capability not in ((9,0),(10,0)):
        raise RuntimeError(f'Unsupported prefill capability {capability}')
    return activate(per_request=per_request,tail_alignment=tail_alignment)
