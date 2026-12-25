"""Repeat the oracle's token IDs without a sampler, draft, or prefix reuse."""
import ctypes as C,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from flash_next import FlashNext, Weights
w=Weights(sys.argv[1],sys.argv[2])
ids=list(map(int,Path(sys.argv[3]).read_text().splitlines()[0].split()))
for rep in range(4):
    model=FlashNext(w)
    start=time.perf_counter()
    model.prefill(ids)
    pp=time.perf_counter()-start
    w.lib.fn_profile_reset()
    start=time.perf_counter()
    for i in range(16):
        model.step(ids[(i-1)%len(ids)])
    tg=time.perf_counter()-start
    metrics=(C.c_double*5)()
    w.lib.fn_profile_read(metrics)
    print(json.dumps(dict(rep=rep,misses=getattr(w,"misses",0),pp=len(ids)/pp,tg=16/tg,stage_ms=metrics[0]*62.5,gpu_ms=metrics[2]*62.5,
                          other_ms=(tg-metrics[0]-metrics[2])*62.5,MB=metrics[4]/16e6,submits=metrics[3]/16)),flush=True)
