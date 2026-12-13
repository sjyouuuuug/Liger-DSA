"""CPU lifecycle tests for serving bindings, capture retention and TP padding."""
from collections import OrderedDict
import itertools
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indexer_method import decode_runtime as runtime

DEVICE = SimpleNamespace(index=0)
POINTERS = itertools.count(256, 256)


class Tensor:
    def __init__(self, shape, dtype='int32', *, ptr=None, parent=None, fill=None):
        self.shape = tuple(shape)
        self.ndim = len(shape)
        self.dtype, self.device = dtype, DEVICE
        self.ptr = next(POINTERS) if ptr is None else ptr
        self.parent, self.fill = parent, fill
        self.copies = []

    def data_ptr(self): return self.ptr
    def is_contiguous(self): return True
    def stride(self):
        strides = []
        size = 1
        for dim in reversed(self.shape):
            strides.insert(0, size)
            size *= dim
        return tuple(strides)

    def __getitem__(self, key):
        keys = key if isinstance(key, tuple) else (key,)
        shape, dim = [], 0
        for item in keys:
            if item is None:
                shape.append(1)
            else:
                if isinstance(item, slice): shape.append(len(range(self.shape[dim])[item]))
                dim += 1
        shape.extend(self.shape[dim:])
        return Tensor(shape, self.dtype, ptr=self.ptr, parent=self)

    def view(self, dtype): return Tensor(self.shape, dtype, ptr=self.ptr, parent=self)
    def squeeze(self, dim):
        shape = list(self.shape)
        del shape[dim]
        return Tensor(shape, self.dtype, ptr=self.ptr, parent=self)
    def clone(self): return Tensor(self.shape, self.dtype, parent=self)
    def copy_(self, source):
        self.copies.append(source)
        if self.parent is not None: self.parent.copies.append((self.shape, source))
        return self


def inputs(width=131072):
    return (Tensor((1,64,128), 'uint8'), Tensor((4096,8448), 'uint8'),
            Tensor((1,64), 'float32'), Tensor((1,)), Tensor((1,width//64)),
            Tensor((1,width)), Tensor((153,2)))


class RuntimeTests(unittest.TestCase):
    def setUp(self): runtime.COUNTS.clear()

    def test_paged_hook_routes_both_optimized_and_native_calls(self):
        native_calls = []
        class Indexer:
            def _get_topk_paged(self, forward_batch, layer_id, q_fp8, weights, metadata):
                native_calls.append((forward_batch, layer_id, q_fp8, weights, metadata))
                return 'native'
        modules = {'sglang.srt.layers.attention.dsa':
                   SimpleNamespace(dsa_indexer=SimpleNamespace(Indexer=Indexer))}
        with patch.dict(sys.modules, modules), patch.object(runtime, 'version', return_value='0.5.13.post1'):
            runtime.install()
            installed = Indexer._get_topk_paged
            runtime.install()
            self.assertIs(installed, Indexer._get_topk_paged)
            with patch.object(runtime, 'select', side_effect=['optimized', None]):
                self.assertEqual(Indexer()._get_topk_paged(1,2,3,4,5), 'optimized')
                self.assertEqual(Indexer()._get_topk_paged(1,2,3,4,5), 'native')
        self.assertEqual(native_calls, [(1,2,3,4,5)])

    def test_rebinding_and_capture_pins_on_both_architectures(self):
        for capability in [(9,0), (10,0)]:
            binds = []
            def bind(*args):
                maps = object()
                binds.append((maps, args))
                return maps
            core = SimpleNamespace(ext=SimpleNamespace(bind=bind), maps=object())
            scorer = core if capability == (9,0) else SimpleNamespace(fused=core)
            op = SimpleNamespace(scorer=scorer)
            with patch.object(runtime, 'DecodeSelector', return_value=op):
                state = runtime.ServingState(inputs(), capability)
            captured = inputs()
            state.rebind(captured, capturing=True)
            pinned_map = core.maps
            # Eviction of the regular descriptor LRU must not drop graph inputs.
            for _ in range(20): state.rebind(inputs(), capturing=False)
            self.assertEqual(len(state.bindings), 16)
            self.assertEqual(len(state.capture_refs), 1)
            pins, maps = next(iter(state.capture_refs.values()))
            self.assertEqual(pins, captured)
            self.assertIs(maps, pinned_map)
            current = inputs()
            state.rebind(current, capturing=False)
            bind_count = len(binds)
            state.rebind(current, capturing=False)
            self.assertEqual(len(binds), bind_count)
            self.assertIs(core.q, current[0])
            self.assertIs(core.cache, current[1])
            self.assertIs(core.weights, current[2])
            self.assertIs(core.lengths, current[3])
            self.assertIs(core.pages, current[4])
            self.assertIs(op.token_table, current[5])
            self.assertIs(core.schedule, current[6])
            self.assertIs(op.schedule, current[6])

    def test_captured_workspaces_survive_eager_cache_eviction(self):
        graph = SimpleNamespace(capture_refs={'graph': object()})
        states = OrderedDict([('graph', graph)])
        for n in range(8): states[n] = SimpleNamespace(capture_refs={})
        runtime._trim_eager_states(states)
        self.assertEqual(list(states), ['graph',4,5,6,7])
        self.assertIs(states['graph'], graph)

    def _environment(self, padded=1):
        q, cache, weights, lengths, pages, table, schedule = inputs()
        query = Tensor((padded,64,128), 'fp8')
        weights = Tensor((padded,64,1), 'float32')
        dynamic = SimpleNamespace(capture=False, table=table, schedule=schedule, rows=[1])
        metadata = SimpleNamespace(topk_transform_method=SimpleNamespace(name='PAGED'),
            force_unfused_topk=False, get_dsa_extend_len_cpu=lambda: dynamic.rows,
            get_seqlens_int32=lambda: lengths, get_page_table_64=lambda: pages,
            get_page_table_1=lambda: dynamic.table, paged_mqa_schedule_metadata=schedule)
        owner = SimpleNamespace(index_topk=2048, sm_count=152)
        batch = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: True))
        pool = SimpleNamespace(page_size=64, get_index_k_with_scale_buffer=lambda **kw: cache)
        torch = SimpleNamespace(float8_e4m3fn='fp8', uint8='uint8', int32='int32', float32='float32',
            full=lambda shape, fill, **kw: Tensor(shape, kw['dtype'], fill=fill),
            cuda=SimpleNamespace(get_device_capability=lambda _: (10,0),
                get_device_properties=lambda _: SimpleNamespace(multi_processor_count=152),
                is_current_stream_capturing=lambda: dynamic.capture,
                current_stream=lambda _: SimpleNamespace(cuda_stream=17)))
        modules = {'torch': torch, 'sglang.srt.layers.attention.dsa.dsa_indexer':
                   SimpleNamespace(get_token_to_kv_pool=lambda: pool)}
        states = []
        class State:
            def __init__(self, values, capability):
                self.capture_refs = {}
                self.output = Tensor((1,2048))
                self.binds = []
                states.append(self)
            def rebind(self, values, *, capturing):
                self.binds.append(values)
                if capturing: self.capture_refs['captured'] = values
            def run(self): return self.output
        return owner, batch, query, weights, metadata, dynamic, modules, State, states

    def test_live_metadata_and_graph_capture_reuse(self):
        owner, batch, q, w, meta, dynamic, modules, state_class, states = self._environment()
        with patch.dict(sys.modules, modules), patch.object(runtime, 'ServingState', state_class):
            first = runtime.select(owner, batch, 12, q, w, meta)
            dynamic.capture = True
            dynamic.table = Tensor((1,131072))
            meta.paged_mqa_schedule_metadata = Tensor((153,2))
            second = runtime.select(owner, batch, 12, q, w, meta)
        self.assertEqual(len(states), 1)
        self.assertIsNot(first, states[0].output)
        self.assertIsNot(second, first)
        self.assertEqual(states[0].binds[-1][5].data_ptr(), dynamic.table.data_ptr())
        self.assertIs(states[0].binds[-1][6], meta.paged_mqa_schedule_metadata)
        self.assertEqual(runtime.COUNTS['optimized/capture'], 1)

    def test_tp_padding_and_unsupported_batch(self):
        owner, batch, q, w, meta, dynamic, modules, state_class, states = self._environment(padded=8)
        with patch.dict(sys.modules, modules), patch.object(runtime, 'ServingState', state_class):
            out = runtime.select(owner, batch, 12, q, w, meta)
            self.assertEqual(out.shape, (8,2048))
            self.assertEqual(out.fill, -1)
            self.assertEqual(out.copies, [((1,2048), states[0].output)])
            dynamic.rows = [1,1]
            self.assertIsNone(runtime.select(owner, batch, 12, q, w, meta))
        self.assertEqual(len(states), 1)

    def test_unwarmed_capture_errors_and_runtime_errors_are_not_hidden(self):
        owner, batch, q, w, meta, dynamic, modules, state_class, states = self._environment()
        with patch.dict(sys.modules, modules), patch.object(runtime, 'ServingState', state_class):
            dynamic.capture = True
            with self.assertRaisesRegex(RuntimeError, 'warmed'):
                runtime.select(owner, batch, 12, q, w, meta)
            self.assertEqual(states, [])
            dynamic.capture = False
            with patch.object(runtime, 'ServingState', side_effect=RuntimeError('kernel failure')):
                with self.assertRaisesRegex(RuntimeError, 'kernel failure'):
                    runtime.select(owner, batch, 12, q, w, meta)


if __name__ == '__main__':
    unittest.main()
