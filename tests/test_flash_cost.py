"""Cross-check online decisions, timing outliers and streamed counter contracts."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from flash_spec import DraftPolicy, Speculator
from serve_flash import FlashHandler


class AdaptiveCostsTest(unittest.TestCase):
    def test_control_and_shadow(self):
        static, shadow, active = (DraftPolicy(False,cost_mode=m) for m in ("0","shadow","1"))
        self.assertIsNone(static.online)
        self.assertIsNone(DraftPolicy(False,True,cost_mode="1").online)
        with self.assertRaises(ValueError):
            DraftPolicy(False,cost_mode="bad")
        for model in (shadow, active):
            for _ in range(3):
                model.online.observe(32448,4,3,.041,.14)
            # Do not make decisions from a single cold tile.
            self.assertEqual(model.extend(3,4,.9,2.7,.60),static.extend(3,4,.9,2.7,.60))
            for _ in range(14):
                model.online.observe(32448,4,3,.048,.14)
                model.online.observe(32448,3,2,.032,.11)
            self.assertEqual(model.online.model,sorted(model.online.model))
        cases = [(w,8,.7,1+.7*(w-1),p/100) for w in range(1,8) for p in range(101)]
        baseline = [static.extend(*r) for r in cases]
        self.assertEqual([shadow.extend(*r) for r in cases],baseline)
        live = [active.extend(*r) for r in cases]
        self.assertNotEqual(live,baseline)
        self.assertEqual(shadow.online.disagreements,sum(a!=b for a,b in zip(baseline,live)))

    def test_outliers_and_new_regime(self):
        c = DraftPolicy(False,cost_mode="1").online
        for _ in range(5):
            c.observe(32448,4,3,.017,.123)
        before = c.model[:]
        for target in (4.,float("nan"),0.,.5):
            c.observe(32448,4,3,.02,target)
        self.assertEqual(c.model,before)
        self.assertEqual(c.outliers,4)
        c.observe(32448,4,3,.017,.123)
        for _ in range(3):
            c.observe(32448,4,3,.024,.185)
        self.assertEqual(c.resets,1)
        self.assertGreater(c.model[4],1.3*before[4])
        c.observe(65600,4,3,.02,.123)
        self.assertEqual(c.resets,2)
        self.assertAlmostEqual(c.scale,1.0)

    def test_greedy_feedback_and_lookup(self):
        def simulate(mode,lookup=False):
            def prefill(m,tokens,verify):
                m.history.extend(tokens)
                prompt.verified_tiles = [np.eye(16)[1+np.asarray(tokens),None,:]]
                return np.asarray(tokens).reshape(-1,1,1)
            draft = SimpleNamespace(context_limit=32, seed=lambda *a:None, confidence=.99,
                                    advance=lambda h,t,p:(h,t+1))
            prompt = SimpleNamespace(prefill=prefill,commit=lambda m,k:None,limit=8)
            m = SimpleNamespace(history=[0], w=SimpleNamespace(
                graph=SimpleNamespace(attach=lambda m:None,prompt=prompt)))
            spec = Speculator(draft,m,np.zeros((1,1,1)))
            spec.policy = DraftPolicy(False,cost_mode=mode)
            if lookup:
                spec.lookup=SimpleNamespace(find=lambda *a:[2,3,4], feedback=lambda used:None)
            spec.advance(1,4)
            self.assertEqual(spec.tokens,[2,3,4,5])
            return spec.timings()
        self.assertNotIn("mtp_cost_samples_n",simulate("0"))
        self.assertEqual(simulate("1",True)["mtp_cost_samples_n"],0)
        t=FlashHandler.__new__(FlashHandler)._build_timings(dict(completion_tokens=4,decode_s=.25,**simulate("shadow")))
        self.assertEqual(t["mtp_cost_samples_n"],1)
        self.assertEqual(t["mtp_cost_changes_n"],0)
        self.assertEqual(t["predicted_per_second"], 12.0)

    def test_native_rates_and_rounds(self):
        handler = FlashHandler.__new__(FlashHandler)
        stats = dict(prefilled=3, cached_tokens=7, prefill_s=.5, completion_tokens=1, decode_s=.1,
                     spec_drafted=5, spec_accepted=3, mtp_batch_4_n=1, mtp_batch_3_n=1, mtp_skipped_n=2)
        t = handler._build_timings(stats)
        self.assertEqual(t["prompt_per_second"], 6)
        self.assertEqual(t["predicted_per_second"], 0)
        self.assertEqual(t["cache_n"], 7)
        self.assertEqual((t["draft_n"],t["draft_n_accepted"],t["draft_rounds"]), (5,3,2))
        self.assertNotIn("draft_rounds", handler._build_timings({"mtp_skipped_n": 1}))

    def test_only_verified_positions_train_their_own_branch(self):
        for mode in ("1","shadow"):
            c = DraftPolicy(False,cost_mode=mode).online
            for _ in range(9):
                c.observe(32448,4,3,.016,.123)
                c.outcome(8,3,True)
            self.assertEqual(c.literal[2],[9,9])
            self.assertEqual(c.literal[3],[0,9])
            self.assertEqual(c.literal[4],[0,0])
            self.assertEqual(c.depth[2],[0,0])
            c.outcome(4,4,False)
            self.assertEqual(c.depth[3],[1,1])
            self.assertEqual(c.depth[4],[0,0])
            self.assertEqual(c.lookup_width(8),8 if mode=="shadow" else 4)
            self.assertEqual(c.disagreements,1)

    def test_literal_can_recover_and_zone_changes_before_draft(self):
        c = DraftPolicy(False,cost_mode="1").online
        for _ in range(16):
            c.observe(32448,4,3,.016,.123)
            c.outcome(8,2,True)
        self.assertEqual(c.lookup_width(8),2)
        for _ in range(16):
            c.outcome(2,2,True)
        self.assertGreater(c.lookup_width(8),2)
        c.enter(32768)
        self.assertIsNone(c.model)
        self.assertEqual(c.in_zone,0)
        self.assertEqual(c.lookup_width(8),8)
