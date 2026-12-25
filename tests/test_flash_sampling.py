"""CPU-only checks of Flash Next sampling and verification in target ID space."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from flash_sampling import Sampler


def original(row, temperature, top_k, top_p, rng):
    if not temperature:
        return int(row.argmax())
    order = np.argsort(-row)[:top_k or None]
    probs = np.exp((row[order].astype(float)-row[order[0]]) / temperature)
    probs /= probs.sum()
    probs[np.cumsum(probs)-probs >= top_p] = 0
    return int(rng.choice(order, p=probs/probs.sum()))


class Draw:
    """Control the rejection uniform and record the recovery distribution."""
    def __init__(self, u, size):
        self.u = u
        self.recovery = np.zeros(size)

    def random(self):
        return self.u

    def choice(self, ids, p):
        if np.isscalar(ids):
            ids = np.arange(ids)
        self.recovery[ids] = p
        return ids[p.argmax()]


class SamplingTest(unittest.TestCase):
    def test_seeded_direct_parity_and_independent_draft_draws(self):
        rng = np.random.default_rng(42)
        rows = rng.normal(size=(32, 127)).astype(np.float32)
        rows[1::4] = np.round(rows[1::4])
        rows[2::4] = 1
        rows[3::4, :7] = [9, 8, 7, 6, 5, 5, 5]
        for temp, k, p in ((0,0,1), (1,0,1), (0.7,1,1), (0.8,5,0.96),
                           (1,20,1), (0.9,126,0.7), (0.4,999,1)):
            with self.subTest(temp=temp, k=k, p=p):
                sample = Sampler(temp,k,p,123)
                ref = np.random.default_rng(123)
                for row in rows:
                    sample.propose(row, np.arange(len(row)))
                    self.assertEqual(sample(row), original(row,temp,k,p,ref))

    def test_greedy(self):
        sample = Sampler()
        token, q = sample.propose(np.array([2.,2.,1.]), [3,0,1])
        self.assertEqual(token, 3)
        self.assertEqual(sample.verify(np.array([2.,0.,1.,2.]),token,q), 0)
        self.assertEqual(sample.verify(np.array([2.,0.,1.,3.]),token,q), 3)

    def test_proposal_remaps_top_ten_and_survives_buffer_reuse(self):
        logits = np.linspace(-1,1,13)
        d2t = np.arange(13, dtype=np.int64)*13+4
        ids_ref = d2t[-1:2:-1].copy()
        probs = np.exp(logits[-1:2:-1]/0.7)
        probs /= probs.sum()
        s = Sampler(0.7,3,0.25,99)
        s2 = Sampler(0.7,3,0.25,99)
        for _ in range(10):
            token, (ids, q) = s.propose(logits,d2t)
            self.assertIn(token,ids_ref)
            s2(logits)
            self.assertEqual(token,s2.propose(logits,d2t)[0])
        logits[:] = 0
        d2t[:] = 0
        np.testing.assert_array_equal(ids,ids_ref)
        np.testing.assert_allclose(q,probs)

    def test_rejection_law(self):
        # Enumerate each draft outcome, force decisions on both sides of
        # p/q, and sum accepted and recovered mass over all proposals.
        for n,k,top_p in ((5,0,1), (5,3,0.7), (2048,1025,0.8)):
            with self.subTest(n=n, k=k, top_p=top_p):
                sample = Sampler(0.5,k,top_p,42)
                base = np.zeros(n)
                base[:5] = [0.09,0.4,0.06,0.3,0.15]
                row = np.full(n,-np.inf)
                row[:5] = np.log(base[:5])*0.5
                p = base.copy()
                if top_p < 1:
                    # Top 3 sum to .85, the first two take .7/.85.
                    # With k=1025 the whole vocabulary fits the k cut.
                    p[:] = 0
                    p[[1,3]] = [0.4,0.3]
                    if k > 5:
                        p[4] = 0.15
                    p /= p.sum()
                q_ids = np.array([3,4,0,1])
                q_values = np.array([0.05,0.35,0.4,0.2])
                q = np.zeros(n)
                q[q_ids] = q_values
                result = np.zeros(n)
                accepted = np.minimum(p,q)
                for token in q_ids:
                    rate = accepted[token]/q[token]
                    if rate > 0:
                        sample.rng = Draw(rate-1e-10,n)
                        self.assertEqual(sample.verify(row,token,(q_ids,q_values)),token)
                        result[token] += accepted[token]
                    if rate < 1:
                        sample.rng = Draw(rate+1e-10,n)
                        self.assertNotEqual(sample.verify(row,token,(q_ids,q_values)),token)
                        result += (q[token]-accepted[token])*sample.rng.recovery
                np.testing.assert_allclose(result,p,atol=1e-14)

    def test_disjoint_support_and_bad_candidate(self):
        sample = Sampler(1,1,1,123)
        token,q = sample.propose(np.zeros(2), [2,0])
        row = np.array([0.,1.,0.])
        self.assertEqual(sample.verify(row,token,q),1)
        with self.assertRaises(ValueError):
            sample.verify(row,1,q)


if __name__ == "__main__":
    unittest.main()
