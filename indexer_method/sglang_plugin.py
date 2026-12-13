"""Opt-in SGLang plugin: install Prefill and Decode after device selection.

Importing/registering this module does not import Torch or initialize CUDA.
The existing kernels remain unchanged; serving adapters own buffer lifetimes.
"""
import logging
import os
from importlib.metadata import version

logger = logging.getLogger(__name__)
_registered = False
TARGET = 'sglang.srt.model_executor.model_runner.ModelRunner.initialize'


def _validate_runner(runner):
    args = runner.server_args
    required = {
        'max_running_requests': 1,
        'page_size': 64,
        'chunked_prefill_size': 8192,
    }
    for name, expected in required.items():
        if getattr(args, name, None) != expected:
            flag = '--' + name.replace('_', '-')
            suffix = '' if expected is True else f' {expected}'
            raise RuntimeError(f'LIGER serving requires {flag}{suffix}')
    # SGLang's k_cache_and_topk_result is a registered PCG split operation.
    # It invokes the ragged hook between captured pieces, with live metadata;
    # enabling PCG therefore does not capture the dynamic Prefill selector.
    if getattr(args, 'speculative_algorithm', None) is not None:
        raise RuntimeError('LIGER serving entry does not support speculative decoding/MTP')
    if (getattr(args, 'attn_cp_size', 1) != 1
            or getattr(args, 'enable_dsa_prefill_context_parallel', False)):
        raise RuntimeError('LIGER serving entry does not support context parallelism')
    context = getattr(args, 'context_length', None)
    if not isinstance(context, int) or not 57344 <= context <= 131072 or context % 64:
        raise RuntimeError('Set --context-length to a multiple of 64 between 57344 and 131072')
    if getattr(args, 'pp_size', 1) != 1 or getattr(args, 'dp_size', 1) != 1:
        raise RuntimeError('The initial LIGER serving plugin supports TP with PP1/DP1')
    config = runner.model_config.hf_config
    if ('DeepseekV32ForCausalLM' not in (getattr(config, 'architectures', None) or [])
            or getattr(config, 'index_n_heads', None) != 64
            or getattr(config, 'index_head_dim', None) != 128
            or getattr(config, 'num_hidden_layers', None) != 61):
        raise RuntimeError('Bundled LIGER parameters require DeepSeek-V3.2, H64/D128, 61 layers')
    if os.environ.get('INDEXER_PREFILL_BUDGET', '8192') != '8192':
        raise RuntimeError('The clean serving entry uses INDEXER_PREFILL_BUDGET=8192')
    if (getattr(args, 'kv_cache_dtype', None) == 'fp8_e4m3'
            and getattr(args, 'dsa_prefill_backend', None) == 'flashmla_sparse'):
        raise RuntimeError('FP8 KV + flashmla_sparse Prefill uses RAGGED IDs; LIGER requires PAGED IDs')


def _before_initialize(runner, *args, **kwargs):
    # This executes outside SGLang's best-effort plugin-loading exception handler:
    # an incompatible configuration must fail worker startup, not silently serve.
    if version('sglang') != '0.5.13.post1':
        raise RuntimeError('LIGER serving requires SGLang 0.5.13.post1')
    _validate_runner(runner)
    from sglang.srt.environ import envs
    if not envs.SGLANG_DSA_FUSE_TOPK.get():
        raise RuntimeError('LIGER Prefill requires SGLANG_DSA_FUSE_TOPK=1')
    from .prefill import install
    from .decode_runtime import install as install_decode
    install(per_request=False, tail_alignment=256)
    install_decode()
    logger.warning(
        'LIGER Prefill+Decode hooks installed: tp_rank=%s gpu_id=%s; '
        'Prefill=RB3/INT4 G8 anchors=8 candidates=8192 tail=256; '
        'Decode=FP8+fused-histogram. Unsupported calls use Native.',
        getattr(runner, 'tp_rank', '?'), getattr(runner, 'gpu_id', '?'),
    )


def register():
    """SGLang calls this entry point in the parent and spawned scheduler workers."""
    global _registered
    if os.environ.get('LIGER_ENABLE', '0') != '1' or _registered:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    HookRegistry.register(TARGET, _before_initialize, HookType.BEFORE)
    _registered = True
