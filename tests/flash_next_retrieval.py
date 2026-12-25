"""Cross the 2048-token dense boundary using the checkpoint's own chat template."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve_flash import FlashModel

parser = argparse.ArgumentParser()
parser.add_argument("index")
parser.add_argument("build")
parser.add_argument("--capacity", type=int, default=262144)
parser.set_defaults(name="test")
model = FlashModel(parser.parse_args())
prompt = ("Remember: the special word is ORANGE.\n" + " A B C D E F G H." * 229
          + "\nWhat was the special word? Answer only with the word.")
body = dict(messages=[dict(role="user", content=prompt)], max_tokens=10)
ids = model.prepare_chat(body)[1]
assert len(ids) > 2048
stats = {}
answer = "".join(chunk for chunk, _ in model.run(ids, body, stats_out=stats))
print(answer, stats)
assert "ORANGE" in answer.upper()
