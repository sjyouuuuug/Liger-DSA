"""CPU plugin registration and worker-startup contracts; no model/GPU imports."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indexer_method import sglang_plugin as plugin


def runner():
    args = SimpleNamespace(max_running_requests=1, page_size=64, chunked_prefill_size=8192,
        disable_piecewise_cuda_graph=True, context_length=131072, speculative_algorithm=None,
        attn_cp_size=1, enable_dsa_prefill_context_parallel=False, pp_size=1, dp_size=1)
    config = SimpleNamespace(architectures=['DeepseekV32ForCausalLM'], index_n_heads=64,
                             index_head_dim=128, num_hidden_layers=61)
    return SimpleNamespace(server_args=args, model_config=SimpleNamespace(hf_config=config),
                           tp_rank=3, gpu_id=3)


class PluginTests(unittest.TestCase):
    def test_default_disabled_and_idempotent_worker_registration(self):
        calls = []
        registry = SimpleNamespace(register=lambda *args: calls.append(args))
        hooks = SimpleNamespace(HookRegistry=registry, HookType=SimpleNamespace(BEFORE='before'))
        with patch.object(plugin, '_registered', False), patch.dict(os.environ, {}, clear=True):
            plugin.register()
            self.assertEqual(calls, [])
            with patch.dict(os.environ, LIGER_ENABLE='1'), patch.dict(sys.modules, {
                    'sglang.srt.plugins.hook_registry': hooks}):
                plugin.register()
                plugin.register()
            self.assertEqual(calls, [(plugin.TARGET, plugin._before_initialize, 'before')])

    def test_worker_installs_both_stages(self):
        calls = []
        def prefill(**kw): calls.append(('prefill', kw))
        def decode(): calls.append(('decode', {}))
        fake_envs = SimpleNamespace(SGLANG_DSA_FUSE_TOPK=SimpleNamespace(get=lambda: True))
        modules = {'indexer_method.prefill': SimpleNamespace(install=prefill),
                   'indexer_method.decode_runtime': SimpleNamespace(install=decode),
                   'sglang.srt.environ': SimpleNamespace(envs=fake_envs)}
        with patch.dict(os.environ, {}, clear=True), patch.dict(sys.modules, modules), \
                patch.object(plugin, 'version', return_value='0.5.13.post1'):
            self.assertIsNone(plugin._before_initialize(runner(), 123.0))
        self.assertEqual(calls, [('prefill', {'per_request': False, 'tail_alignment': 256}),
                                 ('decode', {})])

    def test_unsupported_serving_configs_fail_before_install(self):
        changes = [('max_running_requests', 4), ('page_size', 1),
                   ('chunked_prefill_size', 16384),
                   ('context_length', 262144), ('context_length', 131071),
                   ('attn_cp_size', 2), ('dp_size', 2), ('speculative_algorithm', 'EAGLE')]
        with patch.dict(os.environ, {}, clear=True):
            for key, value in changes:
                value_runner = runner()
                setattr(value_runner.server_args, key, value)
                with self.subTest(key=key), self.assertRaises(RuntimeError):
                    plugin._validate_runner(value_runner)
            value_runner = runner()
            value_runner.model_config.hf_config.index_n_heads = 32
            with self.assertRaises(RuntimeError): plugin._validate_runner(value_runner)
        with patch.object(plugin, 'version', return_value='0.6.0'):
            with self.assertRaisesRegex(RuntimeError, '0.5.13.post1'):
                plugin._before_initialize(runner())

    def test_piecewise_graph_and_eager_prefill_are_admitted(self):
        with patch.dict(os.environ, {}, clear=True):
            for disabled in (False, True):
                value_runner = runner()
                value_runner.server_args.disable_piecewise_cuda_graph = disabled
                plugin._validate_runner(value_runner)


if __name__ == '__main__':
    unittest.main()
