"""Token sampling for a single Flash Next request, with optional MTP."""
import ctypes as C
import numpy as np


def _order(row, k):
    """Keep the original full argsort's tie order, including at the cutoff."""
    if 0 < k < len(row):
        # Include the runner-up to detect a tie even when k == 1.
        ids = np.argpartition(row, len(row)-k-1)[-k-1:]
        ids = ids[np.argsort(-row[ids])]
        scores = row[ids]
        if np.all(scores[1:] < scores[:-1]):
            return ids[:k]
    return np.argsort(-row)[:k or None]


class Sampler:
    """Use sampler(row) for direct and bonus tokens.

    propose() returns (token, q) with q = (target_ids, probabilities).
    Keep that pair for verify() even after the draft logit buffer is reused.
    Stop verification at the first differing ID. Decide whether to offer each
    proposal independently of its draw, e.g. using the logits before sampling.
    Rejection sampling preserves the target law but changes the seed's path.
    """
    def __init__(self, temperature=0, top_k=0, top_p=1, seed=None, lib=None):
        if not (0 < top_p <= 1 and top_k >= 0 and temperature >= 0):
            raise ValueError("Invalid sampling parameters")
        self.temperature, self.top_k, self.top_p = temperature, top_k, top_p
        seq = np.random.SeedSequence(seed)
        self.rng = np.random.default_rng(seq)
        self.draft_rng = np.random.default_rng(seq.spawn(1)[0])

        self.fast = getattr(lib,"fn_topk",None)
        if self.fast is not None:
            self.fast.argtypes = [C.c_void_p,C.c_int,C.c_int,C.c_void_p]
            self.fast.restype = C.c_bool

    def _order(self,row,k):
        if (self.fast is not None and 0<k<=128 and k<len(row) and
                row.dtype==np.float32 and row.ndim==1 and row.flags.c_contiguous):
            ids = np.empty(k,np.int32)
            if self.fast(row.ctypes.data,len(row),k,ids.ctypes.data):
                return ids
        return _order(row,k)

    def _target(self, row):
        order = self._order(row, self.top_k)
        probs = np.exp((row[order].astype(float)-row[order[0]]) / self.temperature)
        probs /= probs.sum()
        probs[np.cumsum(probs)-probs >= self.top_p] = 0
        return order, probs/probs.sum()

    def __call__(self, row):
        if not self.temperature:
            return int(row.argmax())
        ids, p = self._target(row)
        return int(self.rng.choice(ids, p=p))

    def propose(self, logits, d2t):
        """Draw from the draft top 10 with a separate RNG, mapping IDs once."""
        if not self.temperature:
            token = int(d2t[logits.argmax()])
            return token, (np.array([token]), np.ones(1))
        order = self._order(logits, 10)
        ids = np.asarray(d2t)[order]
        probs = np.exp((logits[order].astype(float)-logits[order[0]]) / self.temperature)
        probs /= probs.sum()
        return int(self.draft_rng.choice(ids, p=probs)), (ids, probs)

    def verify(self, row, token, q):
        """Accept with probability min(1, p[token]/q[token]), else sample (p-q)+."""
        if not self.temperature:
            return int(row.argmax())
        q_ids, q_probs = q
        qx = q_probs[q_ids == token].sum()
        if not qx > 0:
            raise ValueError("MTP candidate missing from its proposal distribution")

        if (not self.top_k or self.top_k >= len(row)) and self.top_p == 1:
            # Rejection sampling needs only probabilities, so skip sorting
            # entirely for an unrestricted target.
            ids = None
            p = np.exp((row.astype(float)-row.max()) / self.temperature)
            p /= p.sum()
            px = p[token]
        else:
            ids, p = self._target(row)
            px = p[ids == token].sum()
        if px >= qx or self.rng.random() < px / qx:
            return int(token)

        if ids is None:
            p[q_ids] -= q_probs
        elif len(ids) <= 1024:
            # Both supports are tiny. No vocabulary-sized scratch or lookup.
            i, j = np.nonzero(ids[:, None] == q_ids)
            p[i] -= q_probs[j]
        else:
            # Bound memory for top-p over a large vocabulary.
            dense = np.zeros(len(row), dtype=float)
            dense[ids] = p
            dense[q_ids] -= q_probs
            ids, p = None, dense
        np.maximum(p, 0, out=p)
        p /= p.sum()
        return int(self.rng.choice(len(p) if ids is None else ids, p=p))
