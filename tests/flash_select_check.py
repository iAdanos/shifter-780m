"""Verify and time Flash Next QSA with synthetic buffers and no checkpoint.

SHIFTER_FN_WMMA=1 python3 tests/flash_select_check.py BUILD [--batch N] [--reps 9]
"""
import argparse
import ctypes as C
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from flash_graph import FlashGraph


STRIDE, K = 65536, 512
INDEX, SELECT = 23, 24


class QSA(FlashGraph):
    """Use only the graph allocator and the prompt dispatch ABI."""

    def __init__(self, build, rows):
        lib = C.CDLL(str(build / "fn.so"))
        self.w = SimpleNamespace(lib=lib)
        lib.fn_init.argtypes = lib.fn_graph_init.argtypes = [C.c_char_p]
        lib.fn_graph_buffer.argtypes = [C.c_void_p, C.c_size_t, C.POINTER(C.c_void_p), C.c_bool]
        lib.fn_graph_buffer.restype = C.c_uint64
        lib.fn_prompt.argtypes = [C.c_void_p, C.c_size_t, C.c_uint32]
        path = str(build).encode()
        if lib.fn_init(path) or lib.fn_graph_init(path):
            raise RuntimeError("Cannot initialize Flash Next Vulkan pipelines")
        pos, data = self.buffer(rows * 65)
        self.pos = data.reshape(rows, 65)[:, 0]
        pool, data = self.buffer(STRIDE * 128 // 2)
        self.pool = data.view(np.float16).reshape(STRIDE, 128)
        query, data = self.buffer(rows * K)
        self.query = data.reshape(rows, 4, 128)
        scores, data = self.buffer(rows * STRIDE)
        self.scores = data.reshape(rows, STRIDE)
        keep, data = self.buffer(rows * K)
        self.keep = data.view(np.uint32).reshape(rows, K)
        self.args = [pos, 0, pool, query, 0, 0, 0, scores, keep]

    def command(self, op, rows, repeats=1):
        groups = (int(self.pos[:rows].max()) + 16) // 16 if op == INDEX else 1
        # Repeat within one submit, serializing writes like the real graph.
        ops = np.zeros((2 * repeats - 1, 14), dtype=np.uint64)
        ops[0::2, :12] = [op, groups, *self.args, rows]
        ops[1::2, 0] = 10
        prompt = self.w.lib.fn_prompt
        address = ops.ctypes.data

        def submit():
            if prompt(address, len(ops), rows):
                raise RuntimeError(f"fn_prompt failed for op {op} and {rows} rows")

        return submit


def check_selection(g, rng, sizes):
    rows = len(sizes)
    g.scores[:rows].fill(np.inf)  # Padding must never reach top-K.
    expected = []
    for i, n in enumerate(sizes):
        g.pos[i] = min(4 * n - 1 + i % 4, 4 * STRIDE - 1)
        x = g.scores[i, :n]
        x[:] = rng.random(n, dtype=np.float32)
        if i % 7 == 0:
            x.fill(0)
        elif i % 7 == 1:
            x.fill(1)
        elif i % 7 == 2:
            x[:] = rng.integers(0, 5, n)
        elif i % 7 == 3:
            x *= 1e-10
        elif i % 7 == 4:
            x *= 1e8
        elif i % 7 == 5:
            x[:] = rng.integers(0x3f800000, 0x3f800010, n, dtype=np.uint32).view(np.float32)
        expected.append(np.sort(np.argsort(-x, kind="stable")[:K]))
    g.keep[:rows].fill(0xffffffff)
    g.command(SELECT, rows)()
    np.testing.assert_array_equal(g.keep[:rows], expected)
    print(f"op 24 passed {rows} rows including 65536 blocks and exact ties", flush=True)


def check_index(g, rng):
    g.pool[:] = rng.standard_normal(g.pool.shape, dtype=np.float32)
    g.query[:] = rng.standard_normal(g.query.shape, dtype=np.float32)
    sizes = [513, 8191, 8192, 8193, 32768, 65535, STRIDE]
    keys = g.pool.astype(np.float32)
    for rows in (1, 7, 23):
        lengths = sorted((sizes * 4)[-rows:])
        g.pos[:rows] = 4 * np.array(lengths) - 1
        reference = []
        for i, n in enumerate(lengths):
            dots = keys[:n] @ g.query[i].T
            reference.append(np.maximum(dots, 0).sum(axis=1))
        actual = g.scores[:rows]
        actual.fill(np.nan)
        g.command(INDEX, rows)()
        for i, ref in enumerate(reference):
            np.testing.assert_allclose(actual[i, :len(ref)], ref, rtol=3e-5, atol=1e-4,
                                       err_msg=f"op 23 batch {rows} row {i}")
            if not np.isnan(actual[i, len(ref):]).all():
                raise AssertionError(f"op 23 wrote beyond row {i}'s complete blocks")
    print("op 23 passed single and batched scores", flush=True)


def benchmark(g, rows, reps):
    # Report synchronized wall time per dispatch. Amortize submit overhead
    # for decode, where an individual shader can take only a few microseconds.
    inner = 8 if rows == 1 else 1
    for n in (8192, 32768, STRIDE):
        g.pos[:rows] = 4 * n - 1
        for op in (INDEX, SELECT):
            submit = g.command(op, rows, inner)
            submit()
            samples = []
            for _ in range(reps):
                start = time.perf_counter_ns()
                submit()
                samples.append((time.perf_counter_ns() - start) / (1000 * inner))
            print(f"op={op} tokens={4*n} batch={rows} median_us={np.median(samples):.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--batch", type=int, help="timed rows (default runs both 1 and 8)")
    parser.add_argument("--reps", type=int, default=9)
    args = parser.parse_args()
    batches = (1, 8) if args.batch is None else (args.batch,)
    if not 1 <= max(batches) <= 512 or args.reps < 1:
        parser.error("--batch must be in [1,512] and --reps must be positive")
    sizes = [512, 513, 1023, 1024, 1025, 2049, 4095, 4096, 4097, 8191, 8192, 8193,
             16385, 32768, 65534, 65535] + [STRIDE] * 7
    g = QSA(args.build.resolve(), max(max(batches), len(sizes)))
    rng = np.random.default_rng(374)
    check_selection(g, rng, sizes)
    check_index(g, rng)
    for rows in batches:
        benchmark(g, rows, args.reps)


if __name__ == "__main__":
    main()
