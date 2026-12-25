"""Compare deferred and eager GDN commits on Vulkan without a checkpoint.

Run python3 tests/flash_commit_check.py BUILD
"""
import ctypes as C
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from flash_graph import FlashGraph
from flash_prompt import PromptGraph


def check(build):
    os.environ["SHIFTER_FN_FUSE_COMMIT"] = "1"
    lib = C.CDLL(str(build/"fn.so"))
    lib.fn_init.argtypes = lib.fn_graph_init.argtypes = [C.c_char_p]
    lib.fn_graph_buffer.argtypes = [C.c_void_p,C.c_size_t,C.POINTER(C.c_void_p),C.c_bool]
    lib.fn_graph_buffer.restype = C.c_uint64
    lib.fn_prompt.argtypes = [C.c_void_p,C.c_size_t,C.c_uint32]
    if lib.fn_init(str(build).encode()) or lib.fn_graph_init(str(build).encode()):
        raise RuntimeError("Cannot initialize Flash Next Vulkan pipelines")
    g = FlashGraph.__new__(FlashGraph)
    g.w = SimpleNamespace(lib=lib)
    rng = np.random.default_rng(42)
    state, s = g.buffer(48*128*128)
    shadow, ref = g.buffer(len(s))
    s[:] = ref[:] = rng.normal(0,.01,s.size)
    data, x = g.buffer(8*10240)
    bias, b = g.buffer(48)
    decay, d = g.buffer(48)
    alpha, a = g.buffer(8*48)
    beta, z = g.buffer(8*48)
    out, y = g.buffer(8*6144)
    control, ctl = g.buffer(2)
    span = PromptGraph.log_floats
    journal, log = g.buffer(2*span)
    single, oracle = g.buffer(span)
    b[:] = rng.normal(0,.1,b.size)
    d[:] = rng.uniform(-.2,-.01,d.size)

    def verify(addr,n,dest,ctrl):
        op = np.array([[19,1536,addr,data,bias,decay,n,alpha,beta,out,dest,ctrl,0,0]],np.uint64)
        if lib.fn_prompt(op.ctypes.data,1,n):
            raise RuntimeError("Verifier dispatch failed")

    def commit(addr,dest,n):
        op = np.array([[25,1536,addr,dest,n]+[0]*9],np.uint64)
        if lib.fn_prompt(op.ctypes.data,1,1):
            raise RuntimeError("Replay dispatch failed")

    pending = bank = 0
    cases = [(n,k) for n in range(2,9) for k in range(1,n+1)]
    rng.shuffle(cases)
    for n,keep in cases:
        for v in x,a,z:
            v[:] = rng.normal(0,.05,v.size)
        verify(shadow,n,single,0)
        expected = y[:6144*n].copy()
        bank ^= 1
        ctl.view(np.uint32)[:] = pending,bank
        verify(state,n,journal,control)
        np.testing.assert_array_equal(y[:6144*n],expected)
        np.testing.assert_array_equal(s,ref)
        np.testing.assert_array_equal(log[bank*span:bank*span+n*8240],oracle[:n*8240])
        commit(shadow,single,keep)
        pending = keep
    commit(state,journal+bank*span*4,pending)
    np.testing.assert_array_equal(s,ref)
    print("GDN paired logs, state and outputs exact:",len(cases))


if __name__=="__main__":
    check(Path(sys.argv[1]).resolve())
