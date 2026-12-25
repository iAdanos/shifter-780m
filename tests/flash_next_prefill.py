"""Check chunk boundaries, causal logits and the recurrent state used by decode."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from flash_next import FlashNext, Weights

weights = Weights(sys.argv[1], sys.argv[2])
ids = list(map(int,Path(sys.argv[3]).read_text().splitlines()[0].split()))
if len(ids) < 19:
    raise ValueError("Supply at least 19 tokens to exercise two tiles")
scalar, batched = FlashNext(weights), FlashNext(weights)
# Start the batch with an existing predecessor in PLE and recurrent state.
scalar.step(ids[0],head=False)
batched.step(ids[0],head=False)
got = batched.prefill(ids[1:-1],all_logits=True)
got.append(batched.step(ids[-1]))
largest = 0.0
for logits,token in zip(got,ids[1:]):
    expected = scalar.step(token)
    np.testing.assert_allclose(logits,expected,rtol=0,atol=2e-4)
    largest = max(largest,float(abs(logits-expected).max()))
print(json.dumps(dict(positions=len(got),max_logit_error=largest)))
