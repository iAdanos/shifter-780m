"""Check the packed PLE gather and its overlap across reader boundaries."""
import ctypes as C
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from flash_next import FlashNext


class PLETest(unittest.TestCase):
    def test_hash_and_history(self):
        # Each synthetic row records its own index. Include uint64 overflow,
        # EOS masking, distinct per-head offsets and two partial chunks.
        rows = np.arange(16*53, dtype=np.float32)
        lib = SimpleNamespace(ggml_row_size=lambda typ, k: 4,
                              fn_rows=lambda typ, src, dst, n: C.memmove(dst, src, 4*n) and 0)
        m = FlashNext.__new__(FlashNext)
        m.w = SimpleNamespace(lib=lib, parts=[SimpleNamespace(data=rows)],
            desc={"per_layer_token_embd.weight": dict(dtype=0, shape=(1,len(rows)),part=0,offset=0)})
        mul = [2**63-13, -137, 131]
        m.meta = {"test.ple.layer_multipliers": mul, "test.ple.eos_token_id": 7,
                  "test.ple.head_vocab_sizes": list(range(37,53)),
                  "test.ple.head_offsets": [53*i for i in range(16)]}
        for prefix in ([],[11],[13,7],[12,3]):
            tokens = [int(i) for i in np.random.default_rng(42).integers(0,31,257)]
            result = m._ple_embeddings(tokens,prefix)
            expected = []
            seq = [7,7]+prefix
            for t in tokens:
                one = seq[-1]
                two = seq[-2] if one!=7 else 7
                pair = (t*mul[0]) ^ (one*mul[1])
                hashes = [pair, pair ^ (two*mul[2])]
                expected.append([53*i+((hashes[i//8] & (2**64-1)) % (37+i)) for i in range(16)])
                seq.append(t)
            np.testing.assert_array_equal(result,expected)
            split = [m._ple_embeddings(tokens[i:i+33],(prefix+tokens[:i])[-2:])
                     for i in range(0,len(tokens),33)]
            np.testing.assert_array_equal(result,np.concatenate(split))
            joined = np.empty_like(result)
            for i in range(0,len(tokens),33):
                m._ple_embeddings(tokens[i:i+33],(prefix+tokens[:i])[-2:],joined[i:i+33])
            np.testing.assert_array_equal(joined,result)
            for bad in (joined[:-1],joined[:,::-1],joined.astype(np.float64)):
                with self.assertRaises(ValueError):
                    m._ple_embeddings(tokens,prefix,bad)
            joined.flags.writeable = False
            with self.assertRaises(ValueError):
                m._ple_embeddings(tokens,prefix,joined)

    def test_verifier_windows_after_partial_commit(self):
        from flash_prompt import PromptGraph
        rng = np.random.default_rng(128)
        m = FlashNext.__new__(FlashNext)
        m.streams, m.eps = 4, 1e-6
        width, channels = 2560, 10240
        def rand(*shape):
            return rng.standard_normal(shape,dtype=np.float32)
        weights = {"ple_norm_"+kind+".weight":rand(channels) for kind in ("key","query","conv")}
        weights["ple_conv1d.weight"] = rand(channels,4)
        m.w = SimpleNamespace(rows=weights.__getitem__,
            desc={k:{"shape":v.shape} for k,v in weights.items()})
        g = PromptGraph.__new__(PromptGraph)
        g.graph = SimpleNamespace(states={})
        g.lib = SimpleNamespace(fn_prompt=lambda *args:0)
        g.replay = np.zeros((1,14),np.uint64)
        for n in range(1,9):
            original = rand(9,channels)
            x, keys, values = rand(n,4,width), rand(n,channels), rand(n,width)
            m.rings = {"ple":original.copy()}
            want, states = x.copy(), []
            for t in range(n):
                want[t] = m.ple("",want[t],keys[t],values[t])
                states.append(m.rings["ple"].copy())
            g.last = (n,False,True)
            g.ple_states = {}
            m.rings = {"ple":original.copy()}
            g.ple_states["ple"] = m.ple_verify("",x,keys,values)
            np.testing.assert_array_equal(x,want)
            np.testing.assert_array_equal(m.rings["ple"],states[-1])
            for keep in range(n,0,-1):
                m.history = list(range(n))
                g.commit(m,keep)
                np.testing.assert_array_equal(m.rings["ple"],states[keep-1])
                self.assertEqual(len(m.history),keep)
                self.assertFalse(np.shares_memory(m.rings["ple"],g.ple_states["ple"]))
        with self.assertRaises(ValueError):
            m.ple_verify("",rand(9,4,width),keys,values)

    def test_prefill_streams_and_partial_block(self):
        from concurrent.futures import ThreadPoolExecutor
        rng = np.random.default_rng(16)
        n,width = 257,128
        c = 4*width
        def rand(*shape):
            return rng.standard_normal(shape,dtype=np.float32)
        keys,values = rand(n,c),rand(n,width)
        weights = {"ple_norm_"+kind+".weight":rand(c) for kind in ("key","query","conv")}
        weights["ple_conv1d.weight"] = rand(c,4)
        m = FlashNext.__new__(FlashNext)
        m.streams,m.eps = 4,1e-6
        m.w = SimpleNamespace(rows=weights.__getitem__,
            desc={k:{"shape":v.shape} for k,v in weights.items()},
            parallel=lambda p,names,idx:(keys[idx],values[idx]))
        x,ring = rand(n,4,width),rand(9,c)
        m.rings = {"ple":ring.copy()}
        expected = np.stack([m.ple("",r,keys[i],values[i]) for i,r in enumerate(x)]).astype(x.dtype)
        state = m.rings["ple"].copy()
        with ThreadPoolExecutor(4) as pool:
            for workers in [None,pool]:
                m.rings = {"ple":ring.copy()}
                actual = m.ple_batch("",x.copy(),range(n),np.arange(n),pool=workers)
                np.testing.assert_array_equal(actual,expected)
                np.testing.assert_array_equal(m.rings["ple"],state)
