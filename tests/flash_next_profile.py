"""Instrument a warmed 11-token prefill and three greedy decode steps."""
import ctypes
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from flash_next import FlashNext, Weights

if not os.environ.get("SHIFTER_FN_PROFILE"):
    raise SystemExit("Set SHIFTER_FN_PROFILE=1 before starting the process")
weights = Weights(sys.argv[1],sys.argv[2])
ids = list(map(int,Path(sys.argv[3]).read_text().splitlines()[0].split()))
FlashNext(weights).prefill(ids)
model = FlashNext(weights)
for phase in ("prefill","decode"):
    weights.lib.fn_profile_reset()
    start = time.monotonic()
    if phase == "prefill":
        logits = model.prefill(ids)
        tokens = len(ids)
    else:
        tokens = 3
        for _ in range(tokens):
            logits = model.step(int(logits.argmax()))
    total = time.monotonic()-start
    fields = (ctypes.c_double*5)()
    weights.lib.fn_profile_read(fields)
    experts = (ctypes.c_double*3)()
    weights.lib.fn_expert_profile(experts)
    print(json.dumps(dict(phase=phase,tokens=tokens,expert_bytes=int(experts[0]),expert_hits=int(experts[1]),expert_misses=int(experts[2]),total=total,staging=fields[0],
                          unpack=fields[1],dispatch_wait=fields[2],submissions=int(fields[3]),
                          staged_bytes=int(fields[4]),other=total-sum(fields[:3]))),flush=True)
