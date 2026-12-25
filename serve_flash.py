"""Loopback HTTP frontend for the single-sequence Flash Next Vulkan executor."""
import argparse
import ctypes
from copy import copy
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
import os
import sys
import threading
import time
import weakref
from types import SimpleNamespace
import numpy as np
from jinja2.sandbox import ImmutableSandboxedEnvironment
from shifter_serve.http_api import Handler
from shifter_serve.prompt import _load_tokenizer
from flash_next import FlashNext, Weights
from flash_sampling import Sampler


def invalid(message):
    raise ValueError(message)


class _Output:
    """Keep only the undecided suffix of a byte-level token stream."""
    def __init__(self, tok, stops):
        self.tok, self.stops = tok, stops
        self.keep = max((len(s)-1 for s in stops), default=0)
        self.start = self.sent = 0
        self.pending = self.tail = ""
        # Other decoders can depend on preceding whitespace or normalization.
        self.incremental = False
        if hasattr(tok, "decoder"):
            from tokenizers.decoders import ByteLevel
            self.incremental = isinstance(tok.decoder, ByteLevel)

    def push(self, ids):
        part = self.tok.decode(ids[self.start:] if self.start else ids, skip_special_tokens=False)
        text = self.pending + part
        end = min((text.index(s) for s in self.stops if s in text), default=len(text))
        if end < len(text):
            self.tail = text[self.sent:end]
            return "", True
        complete = len(text.rstrip("\ufffd"))
        safe = max(self.sent, complete - self.keep)
        chunk, self.tail = text[self.sent:safe], text[safe:]
        # A trailing replacement character may be an incomplete UTF-8 scalar.
        # Re-decode those IDs together until the boundary is unambiguous.
        if self.incremental and complete == len(text):
            self.start, self.pending, self.sent = len(ids), self.tail, 0
        else:
            self.sent = safe
        return chunk, False


@dataclass
class _Prefix:
    scope: tuple
    live: FlashNext
    live_logits: np.ndarray
    prompt: FlashNext
    prompt_logits: np.ndarray

    def match(self, ids, scope):
        if self.scope == scope:
            # Only complete recurrent states are resumable. Never truncate a
            # history to its common prefix while retaining the later GDN state.
            for model, logits in ((self.live, self.live_logits), (self.prompt, self.prompt_logits)):
                if len(model.history) <= len(ids) and ids[:len(model.history)] == model.history:
                    return model, logits
        return None, None


def _resume_prompt(live, prompt):
    # The live branch is being discarded. Restore the prompt's unfinished
    # QSA block even if the 8192-slot raw-key ring has wrapped since the fork.
    pending = getattr(prompt, "_prefix_raw", None)
    if pending is None:
        return
    g = prompt.w.graph
    if g.owner() is live and g.short_start is not None:
        for name, (ring, state) in g.states.items():
            ring[:] = prompt.rings[name]
            state[:] = prompt.state[name]
        for name, keys in pending.items():
            raw = g.short_cache[name][1]
            first = (len(prompt.history)-len(keys)) % len(raw)
            raw[first:first+len(keys)] = keys
        g.owner = weakref.ref(prompt)
    else:
        # A GPU owner switch (e.g. an ephemeral request) or CPU fallback
        # materialized the shared cache and pools using the live tail.
        for name, keys in pending.items():
            prompt.pools[name][0][:len(keys)] = keys
    del prompt._prefix_raw


def _fork_prompt(model):
    g = model.w.graph
    resident = g.owner() is model and g.short_start is not None
    sparse = resident and getattr(g, "prompt", None) is not None and len(model.history) > g.short_limit
    if not sparse:
        # The short path still needs pool_history() to close its dense prefix.
        g.release()
    live = copy(model)
    live.history = model.history.copy()
    if hasattr(model, "draft_tail"):
        live.draft_tail = model.draft_tail.copy()
    if sparse:
        # Keep cache and pools dictionaries shared. A later flush_attention()
        # must publish even newly allocated arrays to both branches. All KV
        # rows and complete QSA blocks preceding this boundary are immutable.
        live.state = {}
        live.rings = {name: ring.copy() for name, ring in model.rings.items()
                      if name not in g.states}
        for name, (ring, state) in g.states.items():
            model.rings[name] = ring.copy()
            model.state[name] = state.copy(order="K")
        model._prefix_raw = {}
        end = len(model.history)
        tail = end % 4
        if tail:
            for name, (_, raw) in g.short_cache.items():
                first = (end-tail) % len(raw)
                model._prefix_raw[name] = raw[first:first+tail].copy()
        # short_start is the earliest unsaved KV row. Advancing it here
        # would leave a hole on the next owner switch.
        g.owner = weakref.ref(live)
        return live
    live.cache = model.cache.copy()
    live.state = model.state.copy()
    live.rings = {name: ring.copy() for name, ring in model.rings.items()}
    live.pools = {name: (pending.copy(), pooled)
                  for name, (pending, pooled) in model.pools.items()}
    if resident:
        g.owner = weakref.ref(live)
        g.short_start = len(live.history)
    return live


class FlashHandler(Handler):
    """Use the native server's rates and add Flash Next verifier diagnostics."""
    def _build_timings(self, stats):
        timings = super()._build_timings(stats)
        for key, value in stats.items():
            if key.startswith(("mtp_", "vk_")) or key == "lookup_rounds":
                timings[key] = value
        # A skipped proposal takes a direct target step and adds no round.
        rounds = sum(stats.get(f"mtp_batch_{k}_n", 0) for k in range(2, 9))
        if rounds and timings.get("draft_n"):
            timings["draft_rounds"] = rounds
        return timings


class FlashModel:
    is_inkling = False
    preempt = False
    draft = None
    compaction_config = SimpleNamespace(report_effective_usage=False)

    def __init__(self, args):
        self.engine = self
        self.lock = threading.Lock()
        self.name = args.name
        self.weights = Weights(args.index, args.build)
        self.cache_enabled = self.weights.graph is not None and os.getenv("SHIFTER_FN_PREFIX_CACHE", "1") != "0"
        self._prefix = None
        if getattr(args, "draft", None):
            from flash_draft import FlashDraft
            if self.weights.graph is None or self.weights.graph.prompt is None:
                raise ValueError("MTP requires the Vulkan prompt graph")
            self.draft = FlashDraft(self.weights, args.draft)
        part = self.weights.parts[0]
        if getattr(args, "draft_extend", None):
            self.draft = self.draft.extended(args.draft_extend, part.meta["tokenizer.ggml.tokens"],
                                             getattr(args, "draft_head_tiles", 0))
        elif getattr(args, "draft_head_tiles", 0):
            raise ValueError("--draft-head-tiles requires --draft-extend")
        self.capacity = min(args.capacity, FlashNext(self.weights).context_limit)
        self.tok = _load_tokenizer(SimpleNamespace(meta=part.meta, table={}), part.path)
        self.eos = {part.meta["tokenizer.ggml.eos_token_id"], part.meta["tokenizer.ggml.padding_token_id"]}
        for tok in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
            if self.tok.encode(tok, add_special_tokens=False).ids != [part.meta["tokenizer.ggml.tokens"].index(tok)]:
                raise ValueError("GGUF tokenizer mismatch: " + tok)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = invalid
        self.template = env.from_string(part.meta["tokenizer.chat_template"])

    def begin_fg_wait(self): pass
    def end_fg_wait(self): pass
    def notify_turn_finished(self, *args): pass
    def compute_splits(self, *args, **kwargs): return (None,) * 4
    def chat_reasoning_budget(self, *args): return -1
    def template_kwargs(self, body, ephemeral=False):
        return {"enable_thinking": body.get("chat_template_kwargs", {}).get("enable_thinking", False)}

    def _count_text_tokens(self, text):
        return len(self.tok.encode(text, add_special_tokens=False).ids)

    def prepare_chat(self, body, **kwargs):
        if body.get("tools") or any(not isinstance(m["content"], str) for m in body["messages"]):
            raise ValueError("Flash Next supports text messages only")
        prompt = self.template.render(messages=body["messages"], add_generation_prompt=True,
                                      **self.template_kwargs(body))
        ids = self.tok.encode(prompt, add_special_tokens=False).ids
        if not 0 < len(ids) < self.capacity:
            raise ValueError(f"Expected a prompt shorter than {self.capacity} tokens")
        return prompt, ids, None, (None, None, None, 0)

    def run(self, ids, body, *, stats_out, on_progress=None, ephemeral=False, **kwargs):
        limit = min(int(body.get("max_completion_tokens") or body.get("max_tokens") or 256),
                    self.capacity - len(ids))
        if not ids or limit <= 0:
            raise ValueError("Invalid prompt or generation length")
        temperature = float(body.get("temperature", 0))
        top_p = float(body.get("top_p", 1))
        top_k = int(body.get("top_k", 0))
        sample = Sampler(temperature,top_k,top_p,body.get("seed"),getattr(self.weights,"lib",None))
        adaptive = os.getenv("SHIFTER_FN_MTP_ADAPTIVE") == "1"
        # Seeded requests retain direct target sampling by default. Exact
        # rejection sampling preserves the distribution but changes the draw.
        probabilistic = temperature>0 and body.get("speculative_sampling",
            "probabilistic" if adaptive and body.get("seed") is None else "greedy")=="probabilistic"
        stops = body.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        with self.lock:
            def gpu_counts(fn):
                stats = np.zeros(2, dtype=np.uint64)
                fn.argtypes = [ctypes.c_void_p]
                fn.restype = None
                fn(stats.ctypes.data)
                return stats
            replay = os.getenv("SHIFTER_FN_REPLAY") == "1"
            before = gpu_counts(self.weights.lib.fn_replay_stats) if replay else None
            routes = os.getenv("SHIFTER_FN_MOE_EXACT") == "1"
            route_before = gpu_counts(self.weights.lib.fn_route_stats) if routes else None
            start = time.monotonic()
            reuse = self.cache_enabled and not ephemeral and body.get("cache_prompt", True)
            scope = (body.get("user"), body.get("prompt_cache_key"))
            model = logits = None
            # Consume before mutating. Never publish partial state on errors.
            if not ephemeral:
                previous, self._prefix = self._prefix, None
                if reuse and previous is not None:
                    model, logits = previous.match(ids, scope)
                    if model is previous.prompt:
                        _resume_prompt(previous.live, model)
                del previous
            if model is None:
                model = FlashNext(self.weights)
                if self.draft and len(ids)<self.weights.graph.gpu_limit:
                    # Only the draft uses this bounded suffix. Target attention
                    # and recurrent state always see the full prompt.
                    model.draft_tail = np.empty((256,4,2560),np.float32)
            cached = len(model.history)
            total = len(ids) - cached
            label = "prefix" if cached else "none"

            def progress(position):
                done = position - cached
                elapsed = max(1e-6, time.monotonic() - start)
                print(f"prefill: {done}/{total} tokens, {done/elapsed:.2f} tok/s, cached={cached}", file=sys.stderr)
                if on_progress:
                    on_progress(dict(done=done, total=total, percent=100*done/total if total else 100.0,
                                     tok_s=done/elapsed, elapsed_s=elapsed, prompt_tokens=len(ids),
                                     cache=label, cached_tokens=cached, eta_s=(total-done)*elapsed/done if done else 0))
            if total:
                logits = model.prefill(ids[cached:], progress=progress)
            else:
                progress(cached)
            prompt, prompt_logits = model, logits
            mid = last = time.monotonic()
            out, output, finish = [], _Output(self.tok, stops), "length"
            queue = []
            spec = None
            use_mtp = (self.draft and limit>=16 and hasattr(model, "draft_tail")
                       and body.get("speculative", True) and self.weights.graph.prompt.limit>=4)
            def retain_last(winners):
                # Called synchronously before commit. An interior tile without
                # stops will be followed by another step, or the request will
                # be aborted and no live prefix published. Never cache a view.
                return reuse and (bool(stops) or i+len(winners) >= limit
                                  or any(t in self.eos for t in winners))

            for i in range(limit):
                if reuse and i == 1:
                    model = _fork_prompt(prompt)
                if i and not queue:
                    pos = len(model.history)
                    g = self.weights.graph
                    room = min(limit-i, g.gpu_limit-pos, g.prompt.limit) if use_mtp else 0
                    if use_mtp and pos<g.short_limit:
                        room = min(room, g.short_limit-pos)
                    if use_mtp and not adaptive and spec and spec.tried>=24 and spec.matched*5<spec.tried*2:
                        use_mtp = False
                    if use_mtp and room >= (2 if adaptive else 4):
                        if spec is None:
                            from flash_spec import Speculator, DraftPolicy, SuffixDraft
                            if hasattr(self.draft,"full_rows"):
                                self.draft.set_context(model.history)
                            size = len(model.draft_tail)
                            states = model.draft_tail[np.arange(max(0,pos-size),pos)%size]
                            spec = Speculator(self.draft,model,states)
                            if adaptive:
                                floor = float(os.getenv("SHIFTER_FN_MTP_GREEDY_FLOOR","0")) if not temperature else 0.
                                mode = os.getenv("SHIFTER_FN_MTP_COST","0") if not temperature else "0"
                                spec.policy = DraftPolicy(len(self.draft.d2t)==self.draft.vocab, probabilistic, floor, mode)
                            if os.getenv("SHIFTER_FN_MTP_LOOKUP") == "1":
                                spec.lookup = SuffixDraft()
                        width = (min(8,room) if adaptive else
                                 8 if room>=8 and spec.streak>=2 else 4)
                        spec.renew(width)
                        rows = spec.advance(out[-1], width, sample=sample if temperature else None, threshold=0.65,
                                            probabilistic=probabilistic, last_only=True,
                                            retain_last=retain_last)
                        queue.extend(zip(spec.tokens, rows))
                    else:
                        logits = model.step(out[-1])
                        if use_mtp and pos+1==g.short_limit and spec is not None:
                            # A single direct step can bridge the dense/sparse
                            # boundary. Seed the draft again on the next tile.
                            spec.renew(8, force=True)
                if queue:
                    token, logits = queue.pop(0)
                else:
                    token = sample(logits)
                if token in self.eos:
                    finish = "stop"
                    break
                out.append(token)
                chunk, stopped = output.push(out)
                if stopped:
                    finish = "stop"
                    break
                if chunk:
                    yield chunk, None
                if time.monotonic() - last >= 5:
                    last = time.monotonic()
                    print(f"decode: {len(out)} tokens, {max(0,len(out)-1)/(last-mid):.2f} tok/s", file=sys.stderr)
            if spec and getattr(self.weights.graph.prompt,"pending",0):
                # Finish the last tile before a prefix can be kept or forked.
                drain_start = time.monotonic()
                self.weights.graph.prompt.drain()
                spec.commit_s += time.monotonic()-drain_start
            if output.tail:
                yield output.tail, None
            elapsed = max(1e-6, time.monotonic()-mid)
            stats_out.update(prompt_tokens=len(ids), original_prompt_tokens=len(ids),
                             effective_prompt_tokens=len(ids), cached_tokens=cached, prefilled=total,
                             cache=label, completion_tokens=len(out), prefill_s=mid-start,
                             decode_s=elapsed, tok_s=max(0,len(out)-1)/elapsed, spec_str="")
            if spec:
                stats_out.update(spec.timings())
                stats_out.update(spec_drafted=spec.tried, spec_accepted=spec.matched,
                                 spec_str=(f", MTP {spec.matched}/{spec.tried}, tested {spec.tested}, "
                                           f"pairs {spec.pairs}, wide {spec.wide}, skipped {spec.skipped}, "
                                           f"copied {spec.copied}, rebases {spec.rebases}"))
            if replay:
                calls, hits = gpu_counts(self.weights.lib.fn_replay_stats) - before
                stats_out.update(vk_plan_calls=int(calls), vk_plan_hits=int(hits))
            if routes:
                short, exact = gpu_counts(self.weights.lib.fn_route_stats) - route_before
                stats_out.update(vk_moe_short=int(short), vk_moe_exact=int(exact))
            yield "", finish
            if reuse:
                # A stop string or EOS can interrupt an already verified tile.
                # Never save a later hidden state paired with earlier logits.
                if queue:
                    _resume_prompt(model, prompt)
                    model, logits = prompt, prompt_logits
                # history includes only tokens actually fed to step(), which
                # can exclude the last emitted token at the length limit.
                self._prefix = _Prefix(scope, model, logits, prompt, prompt_logits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft", help="Flash Next Q8 draft GGUF with d2t shortlist")
    parser.add_argument("--draft-extend", help="Matching full Q8 draft for Cyrillic and prompt IDs")
    parser.add_argument("--draft-head-tiles", type=int, default=0,
                        help="Base shortlist tiles for the extended draft (0 keeps the full shortlist)")
    parser.add_argument("--capacity", type=int, default=262144)
    for arg in ("name", "index", "build", "port"):
        parser.add_argument("--"+arg, required=True)
    args = parser.parse_args()
    if args.draft_extend and not args.draft:
        parser.error("--draft-extend requires --draft")
    if args.draft_head_tiles and not args.draft_extend:
        parser.error("--draft-head-tiles requires --draft-extend")
    FlashHandler.model = FlashModel(args)
    ThreadingHTTPServer(("127.0.0.1", int(args.port)), FlashHandler).serve_forever()
