"""Compare greedy MTP with sequential decode on identical, fixed input IDs."""
import sys,time,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from flash_next import FlashNext,Weights
from flash_draft import FlashDraft
from flash_spec import Speculator

w=Weights(*sys.argv[1:3])
d=FlashDraft(w,sys.argv[3])
g=w.graph
def check_replay(tokens):
    # For all small tiles both paths use the same FP32 projections. Verify
    # defers GDN updates until commit. Compare every layer, including the
    # full-accept case where no rollback is needed.
    for n in range(2,9):
        if len(tokens)<n or g.prompt.limit<n:
            continue
        direct = FlashNext(w)
        g.attach(direct)
        g.prompt.prefill(direct,tokens[:n])
        g.release()
        verified = FlashNext(w)
        g.attach(verified)
        g.prompt.prefill(verified,tokens[:n],verify=True)
        for _,state in g.states.values():
            assert not state.any()
        g.prompt.commit(verified,n)
        g.release()
        for key in direct.state:
            np.testing.assert_array_equal(direct.state[key],verified.state[key])
        print("GDN replay",n,"exact")


if len(sys.argv)>4:
    check_replay(list(map(int,Path(sys.argv[4]).read_text().splitlines()[0].split())))

for case in sys.argv[4:]:
    ids=list(map(int,Path(case).read_text().splitlines()[0].split()))[:g.prompt.limit]
    for width in (1,4,8):
        m=FlashNext(w)
        y=m.prefill(ids)
        if width>1:
            h=g.prompt.host[:len(ids)*10240].reshape(-1,4,2560)
            spec=Speculator(d,m,h)
        out=[]
        start=time.perf_counter()
        while len(out)<64:
            tok=int(y.argmax())
            if width==1:
                out.append(tok)
                y=m.step(tok)
            else:
                logits=spec.advance(tok,width)
                out.extend(m.history[-len(logits):])
                y=logits[-1]
        elapsed=time.perf_counter()-start
        print(case,width,len(out)/elapsed, (spec.matched,spec.tried) if width>1 else "")
        if width==1:
            ref=out
        else:
            print("first difference",next((i for i,t in enumerate(ref) if out[i]!=t),None))
            assert ref==out[:len(ref)]
