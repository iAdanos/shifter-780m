"""Check the rejection and sample-count contract independently of Vulkan."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from flash_spec import Speculator


class VerificationTest(unittest.TestCase):
    def test_partial_rollback_and_sampling(self):
        for used in range(1,9):
            with self.subTest(accepted=used-1):
                # Draft guesses 2..8. Target samples agree until the requested
                # mismatch. The last row always yields the next pending token.
                seen = []
                seeds = []
                def seed(h, ids, start):
                    seeds.append((len(h), list(ids), start))
                draft = SimpleNamespace(context_limit=2048, confidence=1.0, seed=seed,
                                        advance=lambda h,t,p: (h,t+1))
                def prefill(m,tokens,verify):
                    self.assertTrue(verify)
                    m.history.extend(tokens)
                    return np.array(tokens).reshape(-1,1,1)
                def commit(m,n):
                    self.assertEqual(n,used)
                    del m.history[1+n:]
                prompt = SimpleNamespace(prefill=prefill,commit=commit,limit=8)
                graph = SimpleNamespace(attach=lambda m:None,prompt=prompt)
                w = SimpleNamespace(graph=graph,batch=lambda name,h:h)
                model = SimpleNamespace(history=[0], w=w, mix_prompt=lambda name,h,inject:(h,None))
                spec = Speculator(draft,model,np.zeros((1,1,1)))
                def sample(row):
                    value = int(row.item())
                    seen.append(value)
                    return 42 if value==used else value+1
                result = spec.advance(1,8,sample)
                self.assertEqual(seen,list(range(1,used+1)))
                self.assertEqual(model.history,[0]+seen)
                self.assertEqual(len(result),used)
                self.assertEqual(spec.tokens,seen[1:]+[42])
                self.assertEqual((spec.tried,spec.matched),(7,used-1))
                self.assertEqual(seeds[-1],(used-1,seen[1:],1))
                self.assertEqual(spec.hidden.item(),used)

    def test_tiled_head_owns_only_sampled_rows(self):
        from flash_prompt import head_views
        for used in range(1,9):
            scores = np.arange(8*11,dtype=np.float32).reshape(8,11)
            host = np.concatenate([scores[:,i:i+4].ravel() for i in (0,4,8)])
            views = head_views(host,[(0,4),(4,4),(8,3)],8)
            self.assertEqual(len(views),2)
            self.assertTrue(all(np.shares_memory(v,host) for v in views))
            prompt = SimpleNamespace(verified_tiles=views,limit=8)
            def prefill(m,tokens,verify):
                m.history.extend(tokens)
                return np.array(tokens).reshape(-1,1,1)
            def commit(m,n):
                self.assertEqual(n,used)
                host.fill(-1)
                del m.history[1+n:]
            prompt.prefill,prompt.commit = prefill,commit
            graph = SimpleNamespace(attach=lambda m:None,prompt=prompt)
            m = SimpleNamespace(history=[0], w=SimpleNamespace(graph=graph))
            draft = SimpleNamespace(context_limit=2048,confidence=1.,seed=lambda *args:None,
                                    advance=lambda h,t,p:(h,t+1))
            spec = Speculator(draft,m,np.zeros((1,1,1)))
            samples = iter(list(range(2,used+1))+[42])
            rows = spec.advance(1,8,lambda row:next(samples))
            np.testing.assert_array_equal(rows,scores[:used])
            self.assertFalse(np.shares_memory(rows,host))

    def test_slide_draft_without_dropping_target_history(self):
        log = []
        draft = SimpleNamespace(context_limit=16, seed=lambda h,t,p:log.append((h.copy(),t,p)))
        history = list(range(8))
        tail = np.zeros((8,1,1))
        m = SimpleNamespace(history=history, draft_tail=tail,
                            w=SimpleNamespace(graph=SimpleNamespace(prompt=None)))
        spec = Speculator(draft,m,tail)
        spec.renew(8)
        self.assertEqual(len(log),1)
        history.extend(range(8,15))
        for i in history:
            tail[i%8] = i
        spec.matched = 3
        spec.renew(4)
        self.assertEqual(history, list(range(15)))
        self.assertEqual(spec.offset,7)
        self.assertEqual(spec.hidden.item(),14)
        self.assertEqual((spec.matched,spec.rebases),(3,1))
        np.testing.assert_array_equal(log[-1][0].ravel(),np.arange(7,14))
        self.assertEqual(log[-1][1:],(list(range(8,15)),0))

    def test_rejection_uses_only_observed_prefix(self):
        from flash_spec import DraftPolicy
        from flash_sampling import Sampler
        draft = SimpleNamespace(context_limit=16, confidence=.999,seed=lambda *a:None,
                                advance=lambda h,t,p:(h,t+1),
                                logits=np.array([0.,-2000.]), d2t=np.array([3,5]))
        def prefill(m,tokens,verify):
            self.assertTrue(verify)
            m.history.extend(tokens)
            scores = np.full((len(tokens),6),-2000.)
            scores[:,3] = 0
            scores[1,3] = -2000.
            scores[1,2] = 0
            prompt.verified_tiles = [scores[:,None,:]]
            return np.array(tokens).reshape(-1,1,1)
        def commit(m,n):
            del m.history[1+n:]
        prompt = SimpleNamespace(limit=8,prefill=prefill,commit=commit)
        g = SimpleNamespace(prompt=prompt, attach=lambda m:None)
        m = SimpleNamespace(history=[0], w=SimpleNamespace(graph=g))
        spec = Speculator(draft,m,np.zeros((1,1,1)))
        spec.policy = DraftPolicy(False,True)
        rows = spec.advance(1,8,Sampler(.7,3,.9,123),probabilistic=True)
        self.assertEqual(spec.tokens,[3,2])
        self.assertEqual(m.history,[0,1,3])
        self.assertEqual((len(rows),spec.matched,spec.tested,spec.tried),(2,1,2,7))
        self.assertEqual(sum(spec.policy.total),122)

    def test_literal_draft_seeds_pending_on_rejection(self):
        from flash_spec import SuffixDraft
        history = list(range(21))+list(range(11))
        logs = []
        draft = SimpleNamespace(context_limit=64,seed=lambda h,t,p:logs.append((h.copy(),t,p)))
        def prefill(m,tokens,verify):
            self.assertEqual(tokens,list(range(11,19)))
            m.history.extend(tokens)
            prompt.verified_tiles = [np.eye(32)[[12,13,28,15,16,17,18,19],None,:]]
            return np.array(tokens).reshape(-1,1,1)
        def commit(m,n):
            del m.history[len(history)+n:]
        prompt = SimpleNamespace(limit=8,prefill=prefill,commit=commit)
        g = SimpleNamespace(prompt=prompt, attach=lambda m:None)
        m = SimpleNamespace(history=history.copy(), w=SimpleNamespace(graph=g))
        spec = Speculator(draft,m,np.array([[[10]]]))
        spec.lookup = SuffixDraft()
        spec.advance(11,8)
        self.assertEqual(m.history,history+[11,12,13])
        self.assertEqual(spec.tokens,[12,13,28])
        self.assertEqual(spec.copied,2)
        np.testing.assert_array_equal(logs[-1][0].ravel(),[10,11,12])
        self.assertEqual(logs[-1][1:],([11,12,13],0))
        self.assertEqual(spec.lookup.find(m.history,28,4),[])
        self.assertEqual(SuffixDraft().find([71]*12,71,8),[71]*7)

    def test_greedy_confidence_floor_only_trims_later_proposals(self):
        from flash_spec import DraftPolicy
        def verify(floor, sample=None):
            draft = SimpleNamespace(context_limit=16, seed=lambda *a:None, confidence=.68,
                                    advance=lambda h,t,p:(h,t+1))
            def prefill(m,tokens,verify):
                m.history.extend(tokens)
                prompt.verified_tiles = [np.eye(12)[1+np.asarray(tokens),None,:]]
                return np.asarray(tokens).reshape(-1,1,1)
            prompt = SimpleNamespace(prefill=prefill,commit=lambda m,k:None,limit=8)
            m = SimpleNamespace(history=[0], w=SimpleNamespace(
                graph=SimpleNamespace(attach=lambda m:None,prompt=prompt)))
            spec = Speculator(draft,m,np.zeros((1,1,1)))
            spec.policy = DraftPolicy(False, greedy_floor=floor)
            spec.advance(1,8,sample=sample)
            self.assertEqual(m.history, list(range(len(spec.tokens)+1)))
            self.assertEqual(sum(spec.policy.total),120+len(spec.tokens)-1)
            return spec.tokens
        normal = verify(0.)
        self.assertGreater(len(normal),2)
        self.assertEqual(verify(.68),normal)
        self.assertEqual(verify(.75),[2,3])
        self.assertEqual(verify(.75,lambda row:int(row.argmax())),normal)
        for floor in (-1.,1.1,float("nan")):
            with self.assertRaises(ValueError):
                DraftPolicy(False,greedy_floor=floor)

    def test_skip_next_projection_when_even_a_sure_hit_would_not_help(self):
        from flash_spec import DraftPolicy
        draft = SimpleNamespace(context_limit=16,seed=lambda *a:None,confidence=.68,
                                advance=lambda h,t,p:(h,t+1))
        def prefill(m,tokens,verify):
            m.history.extend(tokens)
            prompt.verified_tiles = [np.eye(12)[1+np.asarray(tokens),None,:]]
            return np.asarray(tokens).reshape(-1,1,1)
        prompt = SimpleNamespace(prefill=prefill,commit=lambda m,k:None,limit=8)
        m = SimpleNamespace(history=[0], w=SimpleNamespace(
            graph=SimpleNamespace(attach=lambda m:None,prompt=prompt)))
        spec = Speculator(draft,m,np.zeros((1,1,1)))
        spec.policy = DraftPolicy(True)
        spec.advance(1,8)
        self.assertEqual(spec.pruned,1)
        self.assertEqual(spec.attempts,spec.tried)
        self.assertEqual(spec.tokens,list(range(2,len(m.history)+1)))
