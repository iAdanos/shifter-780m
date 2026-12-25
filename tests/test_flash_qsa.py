import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from flash_next import FlashNext


class PoolTest(unittest.TestCase):
    def test_whole_blocks_and_causal_tail(self):
        m = FlashNext.__new__(FlashNext)
        m.context_limit, m.budget, m.pool_size = 32, 8, 4
        m.index_heads, m.index_dim, m.pools = 2, 2, {}
        m.rotation, m.theta = 0, 10000.
        m.norm = lambda x, _: x
        query = np.array([1., 0., 0., 1.])
        for pos in range(16):
            raw = [[1., -4.], [0., 0.], [0., 2.], [3., 1.]][pos//4]
            keep = m.select_blocks("layer", pos, query, raw)
            ids = np.arange(32)[keep].tolist()
            if pos < 11:
                self.assertEqual(ids, list(range(pos+1)))
            elif pos < 15:
                self.assertEqual(ids, [0,1,2,3] + list(range(8,pos+1)))
            else:
                self.assertEqual(ids, list(range(8,16)))


class GraphCacheTest(unittest.TestCase):
    def test_partial_pool_round_trip_past_ring_end(self):
        from types import SimpleNamespace
        from flash_graph import FlashGraph
        from flash_prompt import PromptGraph

        # Use a scalar marker per KV position but preserve the exact QSA
        # key and score shapes. No Vulkan instance or model is required.
        g = FlashGraph.__new__(FlashGraph)
        p = PromptGraph.__new__(PromptGraph)
        g.prompt, p.graph = p, g
        g.short_limit, g.gpu_limit = 2048, 262144
        raw = np.empty((8192,128),np.float32)
        kv = np.arange(g.gpu_limit, dtype=np.int32)
        pool = np.zeros((g.gpu_limit//4,128),np.float16)
        p.pool = {"layer":(None,pool)}
        p.limit = 4096
        g.short_cache = {"layer":(kv,raw)}
        for end in (8193, 16386, 32767, 65537, 131074, 262143):
            with self.subTest(end=end):
                base = end - end%4
                first = base % len(raw)
                tail = end % 4
                saved = np.arange(128*tail,dtype=np.float16).reshape(tail,128)
                raw[first:first+tail] = saved
                pool[base//4-1] = end//1024
                g.short_start = base
                m = SimpleNamespace(history=range(end),cache={"layer":np.zeros_like(kv)},
                                    pools={"layer":(np.zeros((4,128),np.float16),np.zeros_like(pool))})
                g.flush_attention(m)
                self.assertIsNone(g.short_start)
                np.testing.assert_array_equal(m.cache["layer"][base:end],kv[base:end])
                np.testing.assert_array_equal(m.pools["layer"][0][:tail],saved)
                raw.fill(-1)
                pool.fill(0)
                # Interrupt immediately after restoring the graph snapshot.
                class Restored(Exception):
                    pass
                p.plans, p.last = {}, None

                def after_restore(*args):
                    raise Restored
                p.plan = after_restore
                with self.assertRaises(Restored):
                    p.prefill(m,[1])
                self.assertEqual(g.short_start,end)
                self.assertEqual(pool[base//4-1,0],end//1024)
                np.testing.assert_array_equal(raw[first:first+tail],saved)

    def test_sparse_score_slices(self):
        from types import SimpleNamespace
        from flash_prompt import PromptGraph

        pos, raw, query, keep = 128, 4096, 8192, 16384
        ops = np.array([[14,26,pos,0,0,0,0,0,0,0,raw,0,0,0]],dtype=np.uint64)
        g = SimpleNamespace(sparse_segments=[(ops,"done","blk.0.")],slot=lambda i:i)
        p = PromptGraph.__new__(PromptGraph)
        p.graph, p.position, p.mapping = g, pos, {9:query}
        p.norms = {"blk.0.":(0,0)}
        p.pool = {"blk.0.":(1,None)}
        p.rot, p.dots, p.keep, p.slice_size = 3, 4, keep, 512
        for n in (1, 512, 513, 4000, 4096):
            p.plan(n,True,False)
            records = p.segments[0][0]
            slices = records[records[:,0]==23]
            self.assertEqual(len(slices),(n+511)//512)
            self.assertEqual(slices[:,11].sum(),n)
            np.testing.assert_array_equal(slices[:,2:],records[records[:,0]==24,2:])
            for i,rec in enumerate(slices):
                start = 512*i
                self.assertEqual(rec[11],min(512,n-start))
                self.assertEqual(rec[2],pos+260*start)
                self.assertEqual(rec[5],query+2048*start)
                self.assertEqual(rec[9],p.dots)
                self.assertEqual(rec[10],keep+2048*start)
