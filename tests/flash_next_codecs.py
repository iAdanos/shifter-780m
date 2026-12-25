"""Check GGUF codecs against independent FP32 dot products."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from flash_next import Weights

weights = Weights(sys.argv[1],sys.argv[2])
rng = np.random.default_rng(42)
seen = set()
for name,descriptor in weights.desc.items():
    shape = descriptor["shape"]
    dtype = descriptor["dtype"]
    if len(shape)<2 or shape[0]%8 or dtype in seen:
        continue
    seen.add(dtype)
    # A nonzero starting row detects errors in on-disk stride calculations.
    rows = min(11,shape[1]-1)
    if rows < 1:
        continue
    ref = weights.rows(name,1,rows)
    typ,ptr,k = weights.address(name,1,rows)
    x = rng.standard_normal(k).astype(np.float32)
    y = np.empty(rows,np.float32)
    if weights.lib.fn_proj(typ,ptr,x.ctypes.data,y.ctypes.data,k,rows):
        raise RuntimeError(name)
    expected = ref@x
    np.testing.assert_allclose(y,expected,rtol=2e-4,atol=5e-5)
    print(dtype,name,float(np.max(abs(y-expected))))


from flash_sampling import Sampler
fast = Sampler(.7,32,.9,57,weights.lib)
ref = Sampler(.7,32,.9,57)
assert fast.fast is not None
for n in (33,128,513,65569,248320):
    row = rng.standard_normal(n).astype(np.float32)
    for k in (1,10,20,32,128):
        np.testing.assert_array_equal(fast._order(row,k),np.argsort(-row)[:k])
    assert fast(row)==ref(row)
    row[-1] = row[-2] = 100
    np.testing.assert_array_equal(fast._order(row,1),np.argsort(-row)[:1])
print("native top-k and tied cutoffs match")
