"""Cross-check resident Vulkan decode against the tiled executor on the same weights."""
import sys
import time
import ctypes as C
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from flash_next import FlashNext,Weights
from flash_next_compare import logsoftmax

w = Weights(*sys.argv[1:3])
graph = w.graph
assert graph is not None, "Set SHIFTER_FN_GRAPH=1"
ids = list(map(int,Path(sys.argv[3]).read_text().splitlines()[0].split()))
for prefix in ([], ids, ids+ids):
    m = FlashNext(w)
    if prefix:
        m.prefill(prefix)
    w.lib.fn_profile_reset()
    start = time.perf_counter()
    actual = [m.step(token) for token in ids]
    elapsed = time.perf_counter()-start
    stats = (C.c_double*5)()
    w.lib.fn_profile_read(stats)
    print("decode",len(ids)/elapsed,"submits",stats[3]/len(ids),"GPU ms",stats[2]*1000/len(ids))
    graph.release()
    w.graph = None
    ref = FlashNext(w)
    if prefix:
        ref.prefill(prefix)
    for i,token in enumerate(ids):
        a,b = map(logsoftmax,(ref.step(token),actual[i]))
        kl = np.exp(a)@(a-b)
        print(i,a.argmax(),b.argmax(),kl)
        assert np.isfinite(kl) and kl < 0.003
    w.graph = graph

# Exercise the exact QSA transition with synthetic zero history. This does
# not replace an end-to-end retrieval test with natural text.
def at_boundary():
    m = FlashNext(w)
    m.history = [ids[0]]*2047
    for p in graph.short_cache:
        m.cache[p] = np.zeros((m.context_limit,2,2,256),np.float16)
        m.pools[p] = (np.zeros((4,128),np.float16),np.zeros((m.context_limit//4,128),np.float16))
    return m

m = at_boundary()
actual = [m.step(t) for t in ids[:6]]
graph.release()
assert graph.short_start is None
w.graph = None
ref = at_boundary()
for i,token in enumerate(ids[:6]):
    a,b = map(logsoftmax,(ref.step(token),actual[i]))
    kl = np.exp(a)@(a-b)
    print("boundary",2047+i,a.argmax(),b.argmax(),kl)
    assert np.isfinite(kl) and kl < 0.003
w.graph = graph

# Compare a nontrivial sparse tile against the CPU selector. Populate
# historical keys and values independently of the verification executor.
def sparse_prefix():
    rng = np.random.default_rng(374)
    m = FlashNext(w)
    pos = 3091
    m.history = [ids[0]]*pos
    for p in graph.short_cache:
        kv = rng.standard_normal((pos+16,2,2,256),dtype=np.float32).astype(np.float16)
        pooled = rng.standard_normal(((pos+16)//4,128),dtype=np.float32).astype(np.float16)
        m.cache[p] = kv
        m.pools[p] = (np.zeros((4,128),np.float16),pooled)
    return m

m = sparse_prefix()
actual = m.prefill(ids[:8], all_logits=True)
graph.release()
w.graph = None
ref = sparse_prefix()
for i,token in enumerate(ids[:8]):
    a,b = map(logsoftmax,(ref.step(token),actual[i]))
    kl = np.exp(a)@(a-b)
    print("sparse",3091+i,a.argmax(),b.argmax(),kl)
    assert np.isfinite(kl) and kl < 0.003
w.graph = graph
