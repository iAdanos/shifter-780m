"""Measure lossless expert-major packing on real Flash-Next routing traces."""
import ctypes
import hashlib
import json
import mmap
from pathlib import Path
import statistics
import sys
import tempfile
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from flash_next import FlashNext, Weights

weights = Weights(sys.argv[1],sys.argv[2])
ids = list(map(int,Path(sys.argv[3]).read_text().splitlines()[0].split()))
layers = ("blk.0.","blk.16.","blk.40.")
trace = {layer:[] for layer in layers}
original = weights.routed
def capture(p,x,top):
    if p in trace:
        trace[p].extend(np.unique(top).tolist())
    return original(p,x,top)
weights.routed = capture
model = FlashNext(weights)
y = model.prefill(ids)
for _ in range(3):
    y = model.step(int(y.argmax()))

def slices(layer):
    parts = []
    for name in ("gate","up","down"):
        key = layer+"ffn_"+name+"_exps.weight"
        k,n,e = weights.desc[key]["shape"]
        typ,ptr,_ = weights.address(key,0,n*e)
        parts.append((ptr,weights.lib.ggml_row_size(typ,k)*n))
    return parts

def test_layout(layer):
    parts = slices(layer)
    stride = sum(size for _,size in parts)
    ids = trace[layer]
    active = sorted(set(ids))
    offsets = {expert:i*stride for i,expert in enumerate(active)}
    with tempfile.TemporaryFile(dir=".") as pack:
        for index in active:
            for ptr,n in parts:
                pack.write(ctypes.string_at(ptr+index*n,n))
        pack.flush()
        packed = mmap.mmap(pack.fileno(),0,access=mmap.ACCESS_COPY)
        base = ctypes.addressof(ctypes.c_char.from_buffer(packed))
        dst = ctypes.create_string_buffer(stride)
        dest = ctypes.addressof(dst)
        def transfer(index,combined):
            if combined:
                ctypes.memmove(dest,base+offsets[index],stride)
            else:
                target = dest
                for ptr,n in parts:
                    ctypes.memmove(target,ptr+index*n,n)
                    target += n
        for index in active:
            transfer(index,False)
            a = hashlib.sha256(dst).digest()
            transfer(index,True)
            assert hashlib.sha256(dst).digest()==a
        timings = [[],[]]
        for rep in range(8):
            for mode in ((0,1) if rep%2==0 else (1,0)):
                start = time.monotonic()
                for index in ids:
                    transfer(index,mode)
                timings[mode].append(time.monotonic()-start)
        packed.close()
    return dict(layer=layer,unique=len(active),copies=len(ids),bytes_tested=len(ids)*stride,
                packed_file_bytes=len(active)*stride,gguf_seconds=timings[0],
                packed_seconds=timings[1],paired_ratio=statistics.median(a/b for a,b in zip(*timings)))
sizes=sum(sum(n for _,n in slices(f"blk.{layer}."))*weights.desc[f"blk.{layer}.ffn_up_exps.weight"]["shape"][2]
          for layer in range(model.layers))
print(json.dumps(dict(full_sidecar_bytes=sizes,samples=[test_layout(layer) for layer in layers])))
