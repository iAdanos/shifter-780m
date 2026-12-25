"""MTP graph layout and accepted-state replay contract without a GPU."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from flash_draft import FlashDraft, _DraftGraph


class Plan(_DraftGraph):
    def buffer(self, size):
        x = np.zeros(size, np.float32)
        return x.ctypes.data, x

    def weight(self, name, shape, expert=False):
        # Skip actual GGUF reads and multi-GiB expert allocations.
        typ = 0 if "norm" in name else 8
        return typ, 0x300000, int(np.prod(shape))


def fixture(fused):
    d = FlashDraft.__new__(FlashDraft)
    d.flat = True
    d.fused, d.length, d.context_limit = fused, 0, 2048
    d.hidden, d.p, d.nextn = 2560, "blk.48.", "blk.48.nextn."
    d.d2t = np.arange(65569, dtype=np.int64) + 10
    d.m = SimpleNamespace(cache={}, streams=4, eps=1e-6)
    d.m.norm = lambda x, name: x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True)+d.m.eps)
    lib = SimpleNamespace(fn_prompt=Mock(return_value=0), fn_graph_run=Mock(return_value=0),
                          fn_repack=Mock(), ggml_row_size=lambda typ, k: k//32*34,
                          fn_graph_buffer=lambda addr, *args: addr)
    scale = np.arange(1, 5, dtype=np.float32).repeat(2560)
    def rows(name, token=None, count=None):
        return scale if token is None else np.full((1,2560), token, np.float32)
    d.w = SimpleNamespace(lib=lib, rows=rows, address=lambda *args: (8, 0x200000, 2560),
                          token_rows=lambda ids: np.concatenate([rows("token_embd.weight", t) for t in ids]),
                          batch=Mock(side_effect=lambda name, x: x[:,2560:]))
    d.graph = Plan(d, SimpleNamespace(freqs=1e7**(-np.arange(32)/32)))
    return d


class DraftTest(unittest.TestCase):
    def test_short_head_restores_special_cyrillic_and_recent_ids(self):
        d = fixture(True)
        d.vocab = 248320
        d.w.lib.ggml_row_size = lambda typ,k: 8
        raw = SimpleNamespace(tensors={"output.weight":((2560,d.vocab),8,0)},
                              data=np.arange(d.vocab,dtype=np.int64).tobytes(), start=0)
        tokens = ["a"]*d.vocab
        tokens[61234] = chr(0xd0)+"a"
        original = d.graph.plan_ops.copy()
        with patch("flash_draft.Part",return_value=raw):
            for invalid in (-1, 200):
                with self.assertRaises(ValueError):
                    d.extended(None,tokens,invalid)
            compact = d.extended(None,tokens,4)
        compact.set_context([60000,61234,248044,60000,12])
        self.assertEqual(compact.base_rows, 4*((16<<20)//2720))
        self.assertIn(248044,compact.d2t)
        self.assertIn(61234,compact.d2t)
        self.assertEqual(compact.d2t[-1],60000)
        self.assertEqual(len(set(compact.d2t)),len(compact.d2t))
        self.assertEqual(compact.graph.plan_ops[-1,5],compact.head_view.ctypes.data+4*compact.base_rows)
        self.assertEqual(compact.graph.plan_ops[-1,7],len(compact.d2t)-compact.base_rows)
        ids = compact.d2t[compact.base_rows:]
        np.testing.assert_array_equal(compact.extra_rows[:len(ids)].view(np.int64).ravel(),ids)
        np.testing.assert_array_equal(d.graph.plan_ops,original)

    def test_dynamic_rows_reset_between_requests(self):
        d = fixture(True)
        d.vocab = len(d.d2t)+16
        # Use a small mocked row stride only after constructing the graph.
        d.w.lib.ggml_row_size = lambda typ,k: 8
        rows = np.arange(d.vocab,dtype=np.int64)
        raw = SimpleNamespace(tensors={"output.weight":((2560,d.vocab),8,0)},
                              data=rows.tobytes(),start=0)
        tokens = ["a"]*d.vocab
        tokens[1] = chr(0xd0)+"a"
        original = d.graph.plan_ops.copy()
        with patch("flash_draft.Part",return_value=raw):
            other = d.extended(None,tokens)
        other.set_context([5,4,5,1,11,7])
        self.assertEqual(other.d2t[-4:].tolist(),[1,7,5,4])
        self.assertEqual(other.extra_rows[:4].view(np.int64).ravel().tolist(),[1,7,5,4])
        self.assertEqual(other.graph.plan_ops[-1,7],4)
        self.assertEqual(len(other.graph.logits),len(d.d2t)+4)
        other.set_context([2])
        self.assertEqual(other.d2t[-2:].tolist(),[1,2])
        self.assertEqual(other.graph.plan_ops[-1,7],2)
        self.assertEqual(len(other.graph.logits),len(d.d2t)+2)
        np.testing.assert_array_equal(d.graph.plan_ops,original)

    def test_one_rms_per_token_before_splitting_streams(self):
        d = fixture(True)
        x = np.broadcast_to(np.array([[0,1,2,3],[4,2,1,0]], np.float32)[:,:,None], (2,4,2560))
        d._prepare(x, [1,2])
        flat = x.reshape(2,-1)
        ref = flat * d.w.rows(d.nextn+"hnorm.weight") / np.sqrt(
            np.mean(flat*flat,axis=1,keepdims=True)+d.m.eps)
        np.testing.assert_allclose(d.graph.inputs[:2,:,2560:].reshape(2,-1),ref,rtol=1e-6)

    def test_seed_plan(self):
        d = fixture(True)
        g = d.graph
        for ops in (g.plan_ops, g.seed_ops):
            self.assertEqual(ops[0,0], 12)
            self.assertEqual(ops[0,6:9].tolist(), [5120, 2560, 4])
            self.assertEqual(ops[1,0], 10)
            self.assertEqual(ops[2,0], 0)
            self.assertEqual(ops[0,5], ops[2,2])
            self.assertFalse(ops[1:][ops[1:,0]==12,8].any())
        self.assertEqual(g.seed_ops[-1,0], 14)
        self.assertEqual(g.seed_ops[-1,7], g.plan_ops[g.length_op-2,7])
        projections = g.seed_ops[g.seed_ops[:,0]==12]
        self.assertEqual(projections[:,7].tolist(), [2560, 320, 10240, 512, 512])
        self.assertEqual(g.seed_ops[-1,3], g.slot(15))
        self.assertGreaterEqual(g.slot(1)-g.slot(0), 32*12288*4)
        self.assertEqual(sum(call.args[-1] for call in d.w.lib.fn_repack.call_args_list), len(d.d2t))

    def test_inputs_replay_and_output_lifetime(self):
        old, new = fixture(False), fixture(True)
        g = new.graph
        prev = np.random.default_rng(42).standard_normal((34,4,2560), dtype=np.float32)
        old._prepare(prev[:2], [1,2])
        new._prepare(prev[:2], [1,2])
        np.testing.assert_array_equal(g.inputs[:2].reshape(8,5120), old.w.batch.call_args.args[1])
        new.w.batch.assert_not_called()
        legacy, _ = old.advance(prev[0], 1, 0)
        np.testing.assert_array_equal(legacy, g.inputs[0,:,2560:])
        old.w.lib.fn_repack.assert_not_called()
        new.seed(prev, range(1,35), 0)
        calls = new.w.lib.fn_prompt.call_args_list
        self.assertEqual([call.args[-1] for call in calls], [32,2])
        np.testing.assert_array_equal(g.params[:130].reshape(2,65)[:,0], [32,33])
        g.host[:10240] = 7
        g.logits[1] = 100
        out, token = new.advance(prev[-1], 35, 34)
        self.assertEqual(token, 11)
        self.assertEqual(new.length, 35)
        self.assertEqual(new.w.lib.fn_graph_run.call_count, 1)
        g.host[:] = 0
        np.testing.assert_array_equal(out, np.full((4,2560), 7))
        new.seed(prev[:3], [7,8,9], 29)
        self.assertEqual(new.length, 32)
        np.testing.assert_array_equal(g.params[:195].reshape(3,65)[:,0], [29,30,31])
        with self.assertRaises(ValueError):
            new.advance(prev[-1], 99, 33)


if __name__ == "__main__":
    unittest.main()
