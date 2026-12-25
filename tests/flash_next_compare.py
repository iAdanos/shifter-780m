"""Run identical token IDs, measure warm prefill/decode, and compare full logits."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from flash_next import FlashNext, Weights


def logsoftmax(x):
    x = x.astype(np.float64) - np.max(x)
    return x - np.log(np.exp(x).sum())


def evaluate(weights, ids, oracle):
    model = FlashNext(weights)
    stats = []
    for pos,logits in enumerate(model.prefill(ids,all_logits=True)):
        a,b = logsoftmax(oracle[pos]),logsoftmax(logits)
        next_id = ids[pos+1] if pos+1<len(ids) else None
        stats.append(dict(top1_equal=bool(a.argmax()==b.argmax()),kl=float(np.exp(a)@(a-b)),
                          llama_nll=float(-a[next_id]) if next_id is not None else None,
                          shifter_nll=float(-b[next_id]) if next_id is not None else None))
    return stats


def speed(weights,ids):
    model = FlashNext(weights)
    start = time.monotonic()
    y = model.prefill(ids)
    pp = time.monotonic()-start
    sequence = [int(y.argmax())]
    start = time.monotonic()
    for _ in range(3):
        y = model.step(sequence[-1])
        sequence.append(int(y.argmax()))
    return dict(pp_seconds=pp,decode_seconds=time.monotonic()-start,greedy=sequence)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("index")
    ap.add_argument("build")
    ap.add_argument("oracle_log")
    ap.add_argument("oracle_logits")
    ap.add_argument("--repetitions",type=int,default=3)
    args = ap.parse_args()
    ids = list(map(int,Path(args.oracle_log).read_text().splitlines()[0].split()))
    weights = Weights(args.index,args.build)
    oracle = np.memmap(args.oracle_logits,dtype=np.float32,mode="r").reshape(len(ids),-1)
    print(json.dumps(dict(ids=ids,quality=evaluate(weights,ids,oracle))),flush=True)
    for rep in range(args.repetitions):
        print(json.dumps(speed(weights,ids)),flush=True)
