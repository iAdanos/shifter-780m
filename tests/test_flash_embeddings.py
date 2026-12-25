"""The packed gather must be identical to one row decode per token."""
import ctypes as C
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from flash_next import Weights


class EmbeddingTest(unittest.TestCase):
    def setUp(self):
        w = self.w = Weights.__new__(Weights)
        w.row_cache = {}
        w.desc = {"token_embd.weight":dict(shape=(32,71),dtype=1,part=0,offset=16)}
        data = np.arange(71*32+8,dtype=np.float16)
        w.parts = [SimpleNamespace(data=data.view(np.uint8))]
        def convert(typ,src,dst,n):
            x = np.ctypeslib.as_array((C.c_uint16*n).from_address(src)).view(np.float16)
            np.ctypeslib.as_array((C.c_float*n).from_address(dst))[:] = x
            return 0
        w.lib = SimpleNamespace(ggml_row_size=lambda typ,k:2*k,fn_rows=convert)

    def test_packed_rows(self):
        for ids in ([0], [70,0,70], np.arange(65,dtype=np.uint32), [4,6,0]*1000):
            expected = np.concatenate([self.w.rows("token_embd.weight",int(i),1) for i in ids])
            np.testing.assert_array_equal(self.w.token_rows(ids),expected)
        for bad in ([],[-1],[71],[3,71],[-1,4],[4.5,2],[[1],[2]]):
            with self.assertRaises((ValueError,TypeError)):
                self.w.token_rows(bad)

    def test_invalid_span(self):
        self.w.parts[0].data = self.w.parts[0].data[:-1]
        with self.assertRaises(ValueError):
            self.w.token_rows([0])
