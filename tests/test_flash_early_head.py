"""Partial vocabulary checks may only eliminate impossible greedy branches."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from flash_prompt import live_rows, head_views, PromptGraph
from flash_spec import Speculator


class EarlyHeadTest(unittest.TestCase):
    def test_proof_keeps_the_correction_row(self):
        for width in range(2,9):
            for used in range(1,width+1):
                with self.subTest(width=width,used=used):
                    logits = np.zeros((width,23),np.float32)
                    logits[np.arange(width),np.arange(width)+2] = 2.
                    if used<width:
                        # The pilot proves a miss but does not contain the winner.
                        logits[used-1,0] = 3.
                        logits[used-1,22] = 4.
                    draft = SimpleNamespace(context_limit=2048,confidence=1.,
                        advance=lambda h,t,p:(h,t+1),seed=lambda *args:None)
                    prompt = SimpleNamespace(limit=8,probe_tiles=2)
                    def prefill(m,tokens,verify,greedy):
                        self.assertTrue(verify and greedy)
                        m.history.extend(tokens)
                        host = np.full((width*23,),np.nan,np.float32)
                        views = head_views(host,[(0,8),(8,8),(16,7)],width)
                        views[0][:] = logits[:,:16].reshape(width,2,8)
                        n = prompt.live = live_rows(views[0],tokens)
                        self.assertEqual(n,used)
                        views[1][:n,0,:] = logits[:n,16:]
                        prompt.verified_tiles = views
                        prompt.saved_logits = (width-n)*7
                        return np.asarray(tokens).reshape(-1,1,1)
                    def commit(m,n):
                        self.assertEqual(n,used)
                        del m.history[1+n:]
                        for view in prompt.verified_tiles:
                            view.fill(-1)
                    prompt.prefill,prompt.commit = prefill,commit
                    graph = SimpleNamespace(attach=lambda m:None,prompt=prompt)
                    m = SimpleNamespace(history=[0], w=SimpleNamespace(graph=graph))
                    spec = Speculator(draft,m,np.zeros((1,1,1)))
                    got = spec.advance(1,width)
                    np.testing.assert_array_equal(got,logits[:used])
                    self.assertEqual(spec.tokens,logits[:used].argmax(axis=1).tolist())
                    self.assertEqual(spec.matched,used-1)
                    self.assertEqual(spec.first_misses,used==1)
                    self.assertEqual(spec.shortened,used<width)
                    self.assertEqual(spec.saved_logits,(width-used)*7)
                    # The GPU gives the correction ID even when it comes
                    # from the tail. Only the last row can enter the cache.
                    prompt.gpu_head = True
                    prompt.winners = spec.tokens.copy()
                    m.history = [0]
                    gpu = Speculator(draft,m,np.zeros((1,1,1)))
                    snapshots = gpu.advance(1,width,last_only=True)
                    self.assertEqual(snapshots[:-1],[None]*(used-1))
                    np.testing.assert_array_equal(snapshots[-1],logits[used-1])
                    self.assertEqual(gpu.tokens,spec.tokens)
                    self.assertEqual(gpu.timings()["mtp_gpu_head_n"],1)
                    # Intermediate tiles can be consumed without copying a
                    # single logit. The callback sees only the verified IDs.
                    for keep in (False, True):
                        m.history = [0]
                        decisions = []
                        def retain(ids):
                            decisions.append(ids.copy())
                            return keep
                        probe = Speculator(draft,m,np.zeros((1,1,1)))
                        rows = probe.advance(1,width,last_only=True,retain_last=retain)
                        self.assertEqual(decisions,[spec.tokens])
                        self.assertEqual(probe.tokens,spec.tokens)
                        if keep:
                            np.testing.assert_array_equal(rows[-1],logits[used-1])
                        else:
                            self.assertEqual(rows,[None]*used)

    def test_no_proof_for_ties_or_unseen_proposals(self):
        pilot = np.zeros((4,2,3))
        pilot[0,0,1] = 10
        self.assertEqual(live_rows(pilot,[1,6,5,4]),4)
        pilot[2,0,1] = 1
        self.assertEqual(live_rows(pilot,[1,6,5,4]),3)
        self.assertEqual(live_rows(pilot,[1,0,5,4]),1)

    def test_fuzz_preserves_greedy_winner(self):
        rng = np.random.default_rng(501)
        for width in range(2,9):
            for _ in range(160):
                scores = rng.integers(-2,3,size=(width,19))
                tokens = rng.integers(0,19,size=width).tolist()
                used = next((i+1 for i,tok in enumerate(tokens[1:]) if scores[i].argmax()!=tok),width)
                pilot = scores[:,:12].reshape(width,3,4)
                self.assertGreaterEqual(live_rows(pilot,tokens),used)

    def test_failed_flush_is_not_replayed(self):
        for throws in [False, True]:
            model = SimpleNamespace()
            calls = []
            def fail(*args):
                calls.append(args)
                if throws:
                    raise RuntimeError("submission failed")
                return 1
            g = PromptGraph.__new__(PromptGraph)
            g.graph = SimpleNamespace(owner=lambda:model,short_start=5)
            g.replay = np.zeros((2,14),np.uint64)
            g.lib = SimpleNamespace(fn_prompt=fail)
            g.pending = 3
            g.bank = 1
            with self.assertRaises(RuntimeError):
                g.drain()
            g.drain()
            self.assertEqual(len(calls),1)
            self.assertTrue(model._failed_verify)
            self.assertIsNone(g.graph.owner())
            self.assertIsNone(g.graph.short_start)

    def test_device_plan_keeps_dynamic_grid_and_stochastic_fallback(self):
        g = PromptGraph.__new__(PromptGraph)
        g.device_head = (501,502,2560,23,8,14)
        g.head = 503
        g.head_tiles = [(0,8),(8,8),(16,7)]
        g.head_control = np.zeros(10,np.uint32)
        g.probe_tiles = 1
        ops = np.zeros((4,14),np.uint64)
        ops[0,:2] = 23,16
        ops[1:,0] = 12
        ops[1:,4] = 99
        for width in [8,2,6,3,7,5,4]:
            ops[0,1] += 16
            reference = ops.copy()
            tokens = [42]+list(range(10,9+width))
            plan = g._device_plan(ops,tokens)
            np.testing.assert_array_equal(plan[:2],reference[:2])
            np.testing.assert_array_equal(plan[-1],[26,1,501,99,503,502,2560,23,8,14,0,0,0,0])
            np.testing.assert_array_equal(g.head_control[:width+1],[width,1,*tokens[1:]])
            np.testing.assert_array_equal(ops,reference)

    def test_irregular_head_never_builds_indirect_table(self):
        g = PromptGraph.__new__(PromptGraph)
        g.device_head = None
        for tile in [(2,8,2560,7),(2,14,1024,7),(2,14,2560,6)]:
            g._prepare_device_head(None,[(1,14,2560,8),tile],15)
            self.assertIsNone(g.device_head)
