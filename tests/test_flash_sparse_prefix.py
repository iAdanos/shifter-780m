"""Exercise the sparse prefix lifecycle using real graph ownership and CPU arrays."""
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import serve_flash as service
from flash_graph import FlashGraph


class Model:
    """Stamp each append with a length and check the preceding KV and QSA rows."""

    def __init__(self, weights):
        self.w = weights
        self.context_limit = 18432
        self.state, self.cache, self.pools = {}, {}, {}
        self.rings = {"ple": np.zeros(3)}
        self.history = []
        self.draft_tail = np.zeros(1)

    def prefill(self, ids, progress=None):
        g = self.w.graph
        g.attach(self)
        start = len(self.history)
        if g.short_start is None:
            if start:
                g.short_cache["a"][0][:start] = self.cache["a"][:start]
                g.prompt.pool["a"][1][:start//4] = self.pools["a"][1][:start//4]
                for i in range(start-start%4, start):
                    g.short_cache["a"][1][i%8192] = self.pools["a"][0][i%4]
            g.short_start = start
        kv, raw = g.short_cache["a"]
        if start:
            np.testing.assert_equal(g.states["r"][0], start)
            np.testing.assert_equal(g.states["r"][1], start)
            np.testing.assert_equal(self.rings["ple"], start)
            np.testing.assert_equal(self.draft_tail.flat[0], start)
            np.testing.assert_array_equal(kv[:start,0,0,0], self.history)
            for i in range(start-start%4, start):
                np.testing.assert_equal(raw[i%8192,0], self.history[i])
            pool = g.prompt.pool["a"][1]
            np.testing.assert_array_equal(pool[:start//4,0], self.history[3:start:4])
        self.history.extend(ids)
        end = len(self.history)
        kv[start:end,0,0,0] = ids
        raw[np.arange(start, end)%8192,0] = ids
        g.prompt.pool["a"][1][start//4:end//4,0] = self.history[4*(start//4)+3:end:4]
        self.rings["ple"][:] = end
        self.draft_tail.flat[0] = end
        for arr in g.states["r"]:
            arr[:] = end
        if progress:
            progress(end)
        logits = np.zeros(128)
        logits[ids[-1]+1] = 1.
        return logits

    def step(self, token):
        return self.prefill([token])


def setup():
    g = FlashGraph.__new__(FlashGraph)
    g.gpu_limit = 18432
    g.short_limit = 2048
    g.short_start = None
    g.owner = lambda: None
    g.states = {"r": (np.zeros(1), np.zeros((2, 2, 2)).transpose(0, 2, 1))}
    g.short_cache = {"a": (np.zeros((g.gpu_limit, 2, 2, 256), np.float16),
                           np.zeros((8192, 128), np.float32))}
    g.prompt = SimpleNamespace(limit=8, pool={"a": (0, np.zeros((g.gpu_limit//4,128), np.float16))})
    server = service.FlashModel.__new__(service.FlashModel)
    server.weights = SimpleNamespace(graph=g)
    server.cache_enabled, server._prefix = True, None
    server.lock, server.capacity, server.eos = threading.Lock(), 18432, {63}
    server.tok = SimpleNamespace(decode=lambda ids, **kw: "x"*len(ids))
    return server


class SparseFork(unittest.TestCase):
    def test_owner_lifecycle(self):
        for tail in range(4):
            for action in ("rewind", "ephemeral", "cpu"):
                with self.subTest(tail=tail, action=action):
                    server = setup()
                    g = server.weights.graph
                    prompt = Model(server.weights)
                    prompt.prefill([11]*(8192+tail))
                    live = service._fork_prompt(prompt)
                    self.assertIs(g.owner(), live)
                    self.assertEqual(g.short_start, 0)
                    self.assertFalse(prompt.cache or prompt.pools)
                    live.prefill([42]*8192)
                    if action == "ephemeral":
                        other = Model(server.weights)
                        other.prefill([8]*3063)
                    if action == "cpu":
                        g.flush_attention(live)
                        if tail:
                            live.pools["a"][0][:tail] = 51
                    service._resume_prompt(live, prompt)
                    if action == "rewind":
                        self.assertFalse(prompt.cache or prompt.pools)
                        self.assertIs(g.owner(), prompt)
                    prompt.prefill([17]*5)
                    prompt.step(23)

    @patch.object(service, "FlashNext", Model)
    def test_repeated_fork_and_owner_loss(self):
        server = setup()
        def request(ids, ephemeral=False, expect=0):
            stats = {}
            list(server.run(ids, {"max_tokens": 3}, stats_out=stats, ephemeral=ephemeral))
            self.assertEqual(stats["cached_tokens"], expect)
        ids = [12]*8193
        request(ids)
        request(ids, expect=len(ids))
        request(ids+[13,14,15], expect=len(ids)+2)
        request([22]*4096, ephemeral=True)
        request(ids+[13,14,15,32], expect=len(ids)+3)
        request(ids+[13,14,15,32,1], expect=len(ids)+4)
        stream = server.run(ids+[13,14,15,32,1], {"max_tokens": 6}, stats_out={})
        next(stream)
        next(stream)
        stream.close()
        self.assertIsNone(server._prefix)
        request(ids)

    @patch.object(service, "FlashNext", Model)
    def test_eos_inside_verified_queue(self):
        server = setup()
        server.draft = SimpleNamespace(context_limit=2048, vocab=64, d2t=range(64))
        class FakeSpec:
            tried = copied = matched = tested = streak = pairs = wide = skipped = rebases = offset = 0
            def renew(self, width): pass
            def timings(self): return {}
            def __init__(self, draft, model, streams):
                self.model = model
            def advance(self, pending, *args, **kwargs):
                self.tokens = [63, 23, 24, 25]
                return [self.model.step(t) for t in (pending, 63, 23, 24)]
        ids = [1]*8195
        stats = {}
        with patch("flash_spec.Speculator", FakeSpec):
            list(server.run(ids, {"max_tokens": 32}, stats_out=stats))
        self.assertEqual(stats["completion_tokens"], 1)
        self.assertIs(server.weights.graph.owner(), server._prefix.prompt)
        list(server.run(ids+[10], {"max_tokens": 3}, stats_out=stats))
        self.assertEqual(stats["cached_tokens"], len(ids))


if __name__ == "__main__":
    unittest.main()
