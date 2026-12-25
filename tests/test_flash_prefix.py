"""Single-sequence prefix reuse without a GPU or a GGUF checkpoint."""
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from serve_flash import FlashModel, _fork_prompt
from serve_flash import FlashHandler


class Graph:
    """Model the graph's single live GDN state and copy-on-release contract."""
    def __init__(self):
        self.owner = lambda: None
        self.short_start = None
        self.feeds = []

    def release(self):
        m = self.owner()
        if m is not None:
            m.state["layer"] = self.total
        self.owner = lambda: None
        self.short_start = None

    def attach(self, m):
        if self.owner() is not m:
            self.release()
            self.owner = weakref.ref(m)
            self.total = m.state.get("layer", 0)


class Sequence:
    def __init__(self, weights):
        self.w = weights
        self.history = []
        self.cache = {"layer": np.zeros(128)}
        self.pools = {"layer": (np.zeros(1), np.zeros(128))}
        self.rings = {"ple": np.zeros(1)}
        self.state = {}

    def step(self, token):
        graph = self.w.graph
        graph.attach(self)
        pending, pooled = self.pools["layer"]
        pos = len(self.history)
        if graph.total != sum(self.history) or (pos and (
                pending[0] != self.history[-1] or self.rings["ple"][0] != self.history[-1]
                or pooled[pos-1] != graph.total or self.cache["layer"][pos-1] != graph.total)):
            raise AssertionError("snapshot state does not match history")
        graph.total += token
        self.history.append(token)
        self.rings["ple"][0] = pending[0] = token
        self.cache["layer"][pos] = pooled[pos] = graph.total
        return np.eye(1, 64, token+1)[0]

    def prefill(self, ids, progress):
        self.w.graph.feeds.append(ids)
        for token in ids:
            logits = self.step(token)
            progress(len(self.history))
        return logits


class PrefixTest(unittest.TestCase):
    def setUp(self):
        executor = patch("serve_flash.FlashNext", Sequence)
        executor.start()
        self.addCleanup(executor.stop)
        self.server = m = FlashModel.__new__(FlashModel)
        self.graph = Graph()
        m.weights = SimpleNamespace(graph=self.graph)
        m.lock, m.capacity, m.eos = threading.Lock(), 128, {63}
        m.cache_enabled, m._prefix = True, None
        m.tok = SimpleNamespace(decode=lambda ids, **kw: "".join(chr(64+i) for i in ids))

    def request(self, ids, *, ephemeral=False, **body):
        stats, events = {}, []
        chunks = list(self.server.run(ids, {"max_tokens": 3, **body}, stats_out=stats,
                                      ephemeral=ephemeral, on_progress=events.append))
        self.events = events
        self.answer = "".join(text for text, _ in chunks)
        return stats

    def test_exact_retry_and_generation_extension(self):
        self.request([1, 2])
        self.assertEqual(self.answer, "CDE")
        stats = self.request([1, 2])
        self.assertEqual(self.answer, "CDE")
        self.assertEqual(self.graph.feeds, [[1, 2]])
        self.assertEqual(self.events[-1]["percent"], 100)
        self.assertEqual(self.events[-1]["tok_s"], 0)
        self.assertEqual(FlashHandler.__new__(FlashHandler)._build_timings(stats)["prompt_n"], 0)
        # E has been sampled but was never fed to step().
        stats = self.request([1, 2, 3, 4, 5, 6])
        self.assertEqual(self.graph.feeds[-1], [5, 6])
        self.assertEqual(self.answer, "GHI")
        self.assertEqual([x["done"] for x in self.events], [1, 2])
        self.assertEqual((stats["prompt_tokens"], stats["cached_tokens"], stats["prefilled"]), (6, 4, 2))
        self.assertEqual(FlashHandler.__new__(FlashHandler)._build_timings(stats)["cache_n"], 4)

    def test_branch_from_prompt_and_reset_on_prefix_mismatch(self):
        self.request([1, 2])
        self.assertEqual(self.request([1, 2, 7])["cached_tokens"], 2)
        self.assertEqual(self.answer, "HIJ")
        self.assertEqual(self.request([1, 8])["cached_tokens"], 0)
        self.assertEqual(self.graph.feeds, [[1, 2], [7], [1, 8]])

    def test_scope_and_bypass(self):
        self.request([1], user="a")
        self.assertEqual(self.request([1], user="b")["cached_tokens"], 0)
        self.assertEqual(self.request([1], user="b", prompt_cache_key="other")["cached_tokens"], 0)
        self.assertEqual(self.request([1], cache_prompt=False)["cached_tokens"], 0)
        self.assertIsNone(self.server._prefix)
        self.server.cache_enabled = False
        self.request([1])
        self.assertIsNone(self.server._prefix)

    def test_ephemeral_does_not_replace_foreground(self):
        self.request([1, 2])
        self.assertEqual(self.request([9], ephemeral=True)["cached_tokens"], 0)
        self.assertEqual(self.request([1, 2, 3, 4, 5])["cached_tokens"], 4)

    def test_cancelled_and_failed_prefills_drop_cache(self):
        self.request([1, 2])
        stream = self.server.run([1, 2], {"max_tokens": 4}, stats_out={})
        next(stream)
        next(stream)
        stream.close()
        self.assertEqual(self.request([1, 2])["cached_tokens"], 0)
        with self.assertRaises(OSError):
            list(self.server.run([1, 2, 3, 4, 5], {}, stats_out={},
                                 on_progress=unittest.mock.Mock(side_effect=OSError)))
        self.assertIsNone(self.server._prefix)

    def test_fork_keeps_resident_prefix(self):
        m = Sequence(self.server.weights)
        m.prefill([1, 2], lambda _: None)
        self.graph.short_start = 0
        live = _fork_prompt(m)
        self.assertIs(self.graph.owner(), live)
        self.assertEqual(self.graph.short_start, 2)
        live.step(3)
        self.assertEqual(m.history, [1, 2])
        self.assertEqual(m.state["layer"], 3)
        self.assertEqual(self.graph.total, 6)

    def test_no_checkpoint_copy_before_first_token(self):
        with patch("serve_flash._fork_prompt") as fork:
            self.request([1], max_tokens=1)
            self.assertEqual(self.request([1], max_tokens=1)["cached_tokens"], 1)
            fork.assert_not_called()
        self.request([61])
        self.assertEqual(self.answer, chr(126))
        self.assertEqual(self.request([61, 62, 1])["cached_tokens"], 2)


if __name__ == "__main__":
    unittest.main()
