"""Warm fixed-token measurements using the pre-tokenized oracle files."""
import sys,time,os,json,ctypes
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from flash_next import FlashNext,Weights
from flash_next_compare import logsoftmax

w=Weights(sys.argv[1],sys.argv[2])
for case in sys.argv[3:]:
    root=Path(case)
    ids=list(map(int,(root/"oracle.log").read_text().splitlines()[0].split()))
    for rep in range(int(os.getenv("REPS",4))):
        m=FlashNext(w)
        w.lib.fn_profile_reset()
        start=time.perf_counter()
        y=m.prefill(ids)
        pp=time.perf_counter()-start
        metrics=(ctypes.c_double*5)()
        w.lib.fn_profile_read(metrics)
        ref=np.memmap(root/"oracle.bin",mode="r",dtype=np.float32)[-len(y):]
        a,b=logsoftmax(ref),logsoftmax(y)
        start=time.perf_counter()
        for i in range(16):
            m.step(ids[(i-1)%len(ids)])
        tg=time.perf_counter()-start
        print(json.dumps(dict(case=case,rep=rep,length=len(ids),pp=round(len(ids)/pp,3),tg=round(16/tg,3),
            top=int(y.argmax()),ref=int(ref.argmax()),kl=float(np.exp(a)@(a-b)),gpu_ms=round(metrics[2]*1000/len(ids),2),
            host_ms=round((pp-metrics[2])*1000/len(ids),2),submits=int(metrics[3]))),flush=True)
