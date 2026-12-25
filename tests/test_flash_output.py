"""Incremental byte-level output must match decoding the entire prefix."""
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from serve_flash import _Output


class Bytes:
    def __init__(self):
        self.work = 0

    def decode(self, ids, **kwargs):
        self.work += len(ids)
        return bytes(ids).decode(errors="replace")


class OutputTest(unittest.TestCase):
    def compare(self, raw, stops):
        tok = Bytes()
        fast = _Output(tok, stops)
        fast.incremental = True
        slow = _Output(Bytes(), stops)
        ids = []
        chunks = []
        for b in raw:
            ids.append(b)
            chunk, stop = fast.push(ids)
            self.assertEqual((chunk, stop), slow.push(ids))
            self.assertEqual(fast.tail, slow.tail)
            chunks.append(chunk)
            if stop:
                break
        return "".join(chunks) + fast.tail, tok.work

    def test_split_unicode_and_stop(self):
        for stop in [" конец", "🚲", "юве", "XYZ", "<|end|>", "а🚲ю"]:
            a = "Проверка 🙂, \ufffd. "
            raw = (a + stop + "skip").encode()
            self.assertEqual(self.compare(raw, ["~~~~", stop])[0], a)
        for raw in [b"hi\xe2", b"\xe2\x82", b"\xc2A\xf0\x9f", b"\xff"]:
            self.assertEqual(self.compare(raw, [])[0],raw.decode(errors="replace"))

    def test_random_bytes(self):
        rng = random.Random(123)
        for i in range(25):
            self.compare(rng.randbytes(150), ["<eot>", "xки"])

    def test_work_is_linear_for_ascii(self):
        self.assertEqual(self.compare(b"a"*2048, ["end"]), ("a"*2048,2048))


if __name__ == "__main__":
    unittest.main()
