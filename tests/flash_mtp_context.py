#!/usr/bin/env python3
"""Benchmark MTP on a common sequence and optional reference timings.

Inputs are a stream of little-endian int32 token IDs and a JSON suffix.
The output contains generated token IDs and text. Use synthetic data.
With --draft-alt, pass the full Q8_0 head first and the dv64k head second.
"""
import argparse
from copy import copy
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import serve_flash
from serve_flash import FlashHandler


LIMIT = 262144
MILESTONES = (32768, 65536, 131072, LIMIT)
RESERVE, STEPS = 320, 192


def status(*args):
    print(time.strftime("%T"), *args, flush=True)


class Checkpoint:
    """Keep the one resident sequence. Only its append-only arrays are shared."""

    def __init__(self, model):
        self.model = model
        self.n = len(model.history)
        g = model.w.graph
        # All branches start at complete QSA blocks. Any suffix writes land
        # after the checkpoint, including in the pooled index. No raw keys
        # from a partial four-token block need to survive a branch.
        if self.n % 4 or g.owner() is not model or g.short_start is None:
            raise RuntimeError("Expected a resident, block-aligned code prefix")
        self.start = g.short_start
        self.states = {p: (ring.copy(), state.copy(order="K"))
                       for p, (ring, state) in g.states.items()}
        self.rings = {p: ring.copy() for p, ring in model.rings.items()}
        self.tail = model.draft_tail.copy()

    def restore(self, server, logits):
        m = self.model
        g = m.w.graph
        if (g.owner() is not m or g.short_start != self.start or
                not self.n <= len(m.history) <= self.n + RESERVE):
            raise RuntimeError("Branch left its resident prefix")
        for p, (ring, state) in g.states.items():
            saved_ring, saved_state = self.states[p]
            ring[:] = saved_ring
            state[:] = saved_state
        for p, ring in self.rings.items():
            m.rings[p][:] = ring
        m.draft_tail[:] = self.tail
        del m.history[self.n:]
        # Each production request reseeds the draft from the restored tail.
        server._prefix = serve_flash._Prefix((None, None), m, logits, m, logits)


class Capture(serve_flash._Output):
    """Observe accepted IDs without changing the production decoder."""
    def push(self, ids):
        self.ids = ids
        return super().push(ids)


def request(server, variant, end, case, ids, cached, temperature, steps):
    checkpoint = None
    save_code = case == "code" and cached < len(ids)
    snapshot_s = 0.0
    capture = Capture(server.tok, [])
    capture.ids = []
    stats = {}
    body = dict(max_tokens=steps, temperature=temperature, top_k=32, top_p=.9,
                min_p=0., repeat_penalty=1., seed=57, speculative=True, speculative_sampling="probabilistic",
                cache_prompt=case != "warm")

    def fork(model):
        nonlocal checkpoint, snapshot_s
        # Keep one bounded branch for replaying several independent answers
        # and draft variants at exactly the same prefill boundary.
        if save_code:
            start = time.perf_counter()
            checkpoint = Checkpoint(model)
            snapshot_s = time.perf_counter() - start
        return model

    previous_n, previous_s = 0, 0.

    def progress(event):
        nonlocal previous_n, previous_s
        n, elapsed = event["done"], event["elapsed_s"]
        if n and (n - previous_n >= 4096 or n == event["total"]):
            status("CHUNK", variant, end, case, cached+n, "new", n-previous_n,
                   "pp", round((n-previous_n) / max(elapsed-previous_s, 1e-9), 2))
            previous_n, previous_s = n, elapsed

    status("START", variant, end, case, len(ids), "cached", cached)
    with patch.object(serve_flash, "_fork_prompt", fork), patch.object(serve_flash, "_Output", return_value=capture):
        start = time.perf_counter()
        chunks = list(server.run(ids, body, stats_out=stats, on_progress=progress))
        wall_s = time.perf_counter() - start
    if stats["cached_tokens"] != cached or stats["prefilled"] != len(ids)-cached:
        raise RuntimeError(f"Unexpected prefill length for {end} {case}")
    if len(capture.ids) != stats["completion_tokens"]:
        raise RuntimeError("Generated token count disagrees with production metrics")
    if save_code and checkpoint is None:
        # A first-token EOS leaves the original prompt intact, with no fork.
        checkpoint = Checkpoint(server._prefix.prompt)
    # Exclude only the measured benchmark checkpoint. Draft initialization,
    # proposal, target verification, sampling and detokenization stay timed.
    stats["decode_s"] -= snapshot_s
    tm = FlashHandler.__new__(FlashHandler)._build_timings(stats)
    event = dict(variant=variant, end=end, case=case, length=len(ids), temperature=temperature,
                 elapsed=wall_s-snapshot_s, wall_s=wall_s, snapshot_s=snapshot_s,
                 stop=chunks[-1][1], tokens=capture.ids,
                 content="".join(text for text, _ in chunks),
                 predicted_steps=max(0, len(capture.ids)-1), spec_str=stats["spec_str"], **tm)
    event.setdefault("draft_n", 0)
    event.setdefault("draft_n_accepted", 0)
    return event, checkpoint


def compare(event, ref):
    if event["length"] != ref["length"] or event["temperature"] != ref["temperature"]:
        raise ValueError("Reference case has different prompt length or temperature")
    # Both servers count the first token in usage. Only n-1 steps consume
    # decode time, and the two samplers need not draw the same token IDs.
    ref_steps = max(0, ref["predicted_n"]-1)
    if ref_steps and ref["predicted_ms"] > 0:
        rate = 1000*ref_steps/ref["predicted_ms"]
        event.update(ref_tg=rate, tg_ratio=event["predicted_per_second"]/rate)
    if event["temperature"] == 0:
        pairs = zip(event["tokens"], ref["tokens"])
        event["common_tokens"] = next((i for i, (a, b) in enumerate(pairs) if a != b),
                                      min(len(event["tokens"]), len(ref["tokens"])))


def run(server, ids, suffix, refs, output, drafts):
    def write(event):
        key = event["end"], event["case"]
        if key in refs and event["case"] != "warm":
            compare(event, refs[key])
        print(json.dumps(event, ensure_ascii=False), file=output, flush=True)
        fields = ("prompt_n", "prompt_per_second", "code_pp", "ref_code_pp",
                  "predicted_steps", "predicted_per_second", "ref_tg", "tg_ratio",
                  "draft_n_accepted", "draft_n", "common_tokens")
        status("DONE", event["variant"], *key, {k: round(event[k], 3) for k in fields if k in event})

    first = next(iter(drafts))
    for variant, draft in drafts.items():
        server.draft = draft
        warm, _ = request(server, variant, 0, "warm", ids[1000:1512], 0, 0., 32)
        write(warm)
        server._prefix = None
    total_ms = previous = 0
    ref_ms = 0.
    for end in MILESTONES:
        n = end-RESERVE
        prefix = ids[:n]
        server.draft = drafts[first]
        code, checkpoint = request(server, first, end, "code", prefix, previous, 0., STEPS)
        if checkpoint.n != n or checkpoint.model.history[:n] != prefix:
            raise RuntimeError("Code prefix changed during the branch")
        logits = server._prefix.prompt_logits.copy()
        total_ms += code["prompt_ms"]
        shared = dict(code_prompt_n=n, code_prompt_ms=total_ms, code_pp=1000*n/total_ms)
        ref = refs.get((end, "code"))
        if ref is None:
            ref_ms = None
        elif ref_ms is not None:
            ref_ms += ref["prompt_ms"]
            if ref_ms > 0:
                shared.update(ref_code_pp=1000*n/ref_ms, code_pp_ratio=ref_ms/total_ms)
        # Both drafts see the exact same target prefix and first-token logits.
        # Only the first variant processes new code. Keep the second one's
        # prompt_n at zero and report their shared cumulative rate separately.
        for variant, draft in drafts.items():
            server.draft = draft
            if variant != first:
                checkpoint.restore(server, logits)
                code, _ = request(server, variant, end, "code", prefix, n, 0., STEPS)
            code.update(shared, shared_prefill=variant != first)
            write(code)
            for case, temp in (("ru", 0.), ("sample", .7)):
                checkpoint.restore(server, logits)
                event, _ = request(server, variant, end, case, prefix+suffix, n, temp, STEPS)
                write(event)
        checkpoint.restore(server, logits)
        previous = n
        del checkpoint
    status("COMPLETE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "build", "draft", "out", "ids", "suffix"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--draft-alt", type=Path, help="second draft with the dv64k shortlist")
    parser.add_argument("--extend", action="store_true", help="also measure context-extended dv64, both norms")
    parser.add_argument("--variants", nargs="+", help="subset and order of full, dv64, extended, flat")
    parser.add_argument("--reference", type=Path, help="optional JSONL timings from a previous run")
    args = parser.parse_args()
    ids = np.fromfile(args.ids, dtype="<i4").tolist()
    suffix = json.loads(args.suffix.read_text())
    if (len(ids) != LIMIT or not isinstance(suffix, list) or not 0 < len(suffix) <= RESERVE - STEPS
            or not all(type(i) is int for i in suffix)):
        parser.error("Expected 262144 input tokens and 1 to 128 suffix token IDs")
    reference = args.reference
    refs = {}
    if reference is not None:
        for line in reference.read_text().splitlines():
            row = json.loads(line)
            refs[row["end"], row["case"]] = row
    if args.out.exists():
        parser.error(f"Select a new output file, {args.out} already exists")
    for flag in ("GRAPH", "PROMPT", "PREFIX_CACHE", "DRAFT_GRAPH"):
        os.environ.setdefault("SHIFTER_FN_"+flag, "1")
    os.environ.setdefault("SHIFTER_FN_GPU_LIMIT", str(LIMIT))
    server = serve_flash.FlashModel(SimpleNamespace(
        name="flash-mtp-context", capacity=LIMIT, index=args.index,
        build=args.build, draft=args.draft))
    vocab = len(server.weights.parts[0].meta["tokenizer.ggml.tokens"])
    if any(i < 0 or i >= vocab for i in ids + suffix):
        parser.error("Token ID outside model vocabulary")
    g = server.weights.graph
    if (not server.cache_enabled or g is None or g.prompt is None or
            g.prompt.limit < 4 or min(server.capacity, g.gpu_limit) < LIMIT):
        parser.error("Enable the resident 262144-token graph, prompt planner and prefix cache")
    if min(ids+suffix) < 0 or max(ids+suffix) >= server.draft.vocab:
        parser.error("Input token outside the Flash Next vocabulary")
    # FlashModel has already loaded the primary draft. Hold both GGUF mappings
    # and their private KV caches alive on the same Vulkan runner throughout.
    primary = "full" if len(server.draft.d2t) == server.draft.vocab else "dv64"
    drafts = {primary: server.draft}
    if args.draft_alt:
        from flash_draft import FlashDraft
        server.draft.flat = True
        if primary != "full":
            parser.error("Use the full Q8_0 draft with --draft and dv64k with --draft-alt")
        drafts["dv64"] = FlashDraft(server.weights, args.draft_alt)
        if len(drafts["dv64"].d2t) == drafts["dv64"].vocab:
            parser.error("--draft-alt must have a reduced output vocabulary")
        if args.extend:
            drafts["dv64"].flat = False
            tokens = server.weights.parts[0].meta["tokenizer.ggml.tokens"]
            drafts["extended"] = drafts["dv64"].extended(args.draft,tokens)
            drafts["flat"] = copy(drafts["extended"])
            drafts["flat"].flat = True
    elif args.extend:
        parser.error("--extend requires both the full and dv64k heads")
    if args.variants:
        if set(args.variants)-drafts.keys():
            parser.error("Variant unavailable for the selected draft paths")
        drafts = {name:drafts[name] for name in args.variants}
    with args.out.open("x", encoding="utf-8") as output:
        run(server, ids, suffix, refs, output, drafts)


if __name__ == "__main__":
    main()
