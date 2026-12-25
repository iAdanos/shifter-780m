"""One-layer Flash Next MTP proposal model sharing the target's Vulkan runner."""
import ctypes as C
import os
from copy import copy
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from flash_graph import FlashGraph
from flash_next import FlashNext, Weights
from flash_next_weights import Part
from qwen4_ref import neox_rope

_SEED_BATCH = 32


class _DraftWeights(Weights):
    def __init__(self, target, path):
        # Weights.__init__ calls fn_init, which would free the target's graph.
        self.lib = target.lib
        self.graph = None
        self.row_cache = {}
        part = Part(path)
        self.parts = [part]
        self.desc = {name: dict(part=0, shape=list(shape), dtype=typ,
                                offset=part.start + offset)
                     for name, (shape, typ, offset) in part.tensors.items()}


class _DraftBlock(FlashNext):
    def select_blocks(self, p, pos, query, raw):
        # The entire prefix fits the QSA budget. Skipping the indexer also
        # makes overwrites safe, with no pending indexer pool to roll back.
        return slice(0, pos + 1)


class _DraftGraph(FlashGraph):
    """Keep weights and private KV resident, reusing the target pipelines."""
    def __init__(self, draft, target):
        self.w = draft.w
        self.prefix = draft.p
        self.gpu_limit = draft.context_limit
        self.freqs = target.freqs
        self.ops, self.short_cache = [], {}
        self.repack = draft.fused
        self.tile = _SEED_BATCH if draft.fused else 1
        self.res, self.host = self.buffer(self.tile*10240)
        self.scratch, self.view = self.buffer(self.tile*256*1024)
        self.position, self.params = self.buffer(self.tile*65)
        if draft.fused:
            lib = self.w.lib
            lib.fn_repack.argtypes = [C.c_void_p, C.c_uint32, C.c_uint32, C.c_uint32]
            lib.fn_repack.restype = None
            lib.fn_prompt.argtypes = [C.c_void_p, C.c_size_t, C.c_uint32]
            pos = np.arange(self.gpu_limit)[:, None]
            angles = pos*self.freqs
            self.rope = np.column_stack((pos, np.cos(angles), np.sin(angles))).astype(np.float32)
            emb, inputs = self.buffer(self.tile*4*5120)
            self.inputs = inputs.reshape(self.tile, 4, 5120)
            # Only EH projects four independent rows per token. All later
            # operations read its [token, stream, hidden] output as one row.
            self.dense("nextn.eh_proj", emb, self.res, 5120, 2560)
            self.ops[-1][2+6] = 4
            self.sync()
        self.mix("hc_attn")
        for i, (name, n) in enumerate((("attn_q", 12288), ("attn_k", 512), ("attn_v", 512)), 6):
            self.dense(name, self.x, self.slot(i), 2560, n)
        # short_attention also copies raw indexer keys. They are unused
        # below the QSA budget, so supply a zeroed slot and omit that GEMV.
        self.view[10*self.tile*16384:10*self.tile*16384+128] = 0
        self.short_attention(self.prefix)
        draft.m.cache[self.prefix] = self.short_cache[self.prefix][0]
        if draft.fused:
            self._plan_seed()
        self.dense("attn_output", self.slot(11), self.y, 6144, 2560)
        self.sync()
        self.emit(3, 80, self.res, self.scatter, self.y)
        self.sync()
        self.mix("hc_ffn")
        with ThreadPoolExecutor(max_workers=4) as self.loader:
            self.moe()
        self.mix("nextn.hc_head", inject=False)
        self._head(len(draft.d2t))
        self.plan_ops = np.array(self.ops, dtype=np.uint64)
        self.length_op, = np.flatnonzero(self.plan_ops[:, 0] == 15)

    def slot(self, i):
        return super().slot(i*self.tile)

    def _plan_seed(self):
        # Stop after op 14 has rotated and stored K/V. Skip the query and
        # scatter projections. Their outputs never contribute to these keys.
        ops = np.array(self.ops, dtype=np.uint64)
        store, = np.flatnonzero(ops[:, 0] == 14)
        ops = ops[:store+1]
        unused = (ops[:, 0] == 12) & np.isin(ops[:, 5], (self.slot(6), self.scatter))
        self.seed_ops = ops[~unused]
        # Op 1 still touches the unused scatter vector alongside SiLU.
        scatter = 3*self.tile*16384
        self.view[scatter:scatter+4*self.tile] = 0
        # Op 14 still reads Q and raw indexer K. Slot 15 is unused by
        # one-token decode with the enlarged stride and stays zero-filled.
        self.view[15*self.tile*16384:] = 0
        self.seed_ops[-1, 3] = self.seed_ops[-1, 11] = self.slot(15)

    def seed(self, start, count):
        self.params[:count*65] = self.rope[start:start+count].ravel()
        if self.w.lib.fn_prompt(self.seed_ops.ctypes.data, len(self.seed_ops), count):
            raise RuntimeError("MTP KV refresh failed")

    def _head(self, rows):
        # The Q8 shortlist is larger than a resident slab. Use the same
        # 16 MiB tiles as fn_dense, emitting them in the block's submission.
        typ, ptr, k = self.w.address("output.weight", 0, rows)
        if (typ, k) != (8, 2560):
            raise ValueError("MTP graph requires a Q8_0 output head")
        stride = self.w.lib.ggml_row_size(typ, k)
        tile = (16 << 20) // stride
        out, self.logits = self.buffer(rows)
        self.head_start, self.head_out = len(self.ops), out
        for i in range(0, rows, tile):
            n = min(tile, rows-i)
            addr = self.w.lib.fn_graph_buffer(ptr+i*stride, n*stride, None, False)
            if not addr:
                raise MemoryError("Cannot retain MTP output head")
            if self.repack:
                self.w.lib.fn_repack(ptr+i*stride, typ, k, n)
            self.emit(12, (n+3)//4, typ, addr, self.x, out+i*4, k, n)

    def forward(self, res, pos):
        if res is None:
            self.params[:65] = self.rope[pos]
        else:
            self.host[:] = res.ravel()
            self.params[0] = pos
            self.params[1:33] = np.cos(self.freqs*pos)
            self.params[33:] = np.sin(self.freqs*pos)
        self.plan_ops[self.length_op, 1] = 6*(pos+1)
        if self.w.lib.fn_graph_run(self.plan_ops.ctypes.data, len(self.plan_ops)):
            raise RuntimeError("MTP Vulkan graph failed")
        # Subsequent proposals overwrite this mapped buffer.
        return self.host[:10240].reshape(4, 2560).copy(), self.logits


class FlashDraft:
    """Positions refer to the previous hidden state, as in qwen4_mtp_kv.

    Seed with target streams[:-1], tokens[1:], 0. Advance from streams[-1]
    and the first generated token at position len(tokens)-1. Replaying a
    position replaces the old draft suffix with a new branch.
    """
    def __init__(self, w, path):
        m = self.m = _DraftBlock(w)
        m.w = self.w = _DraftWeights(w, path)
        self.p = f"blk.{m.layers}."
        self.nextn = self.p + "nextn."
        m.context_limit = self.context_limit = min(m.budget, 2048)
        self.length = 0
        self.hidden, self.vocab = self.w.desc["token_embd.weight"]["shape"]
        if [self.hidden, self.vocab] != w.desc["token_embd.weight"]["shape"]:
            raise ValueError("Incompatible MTP vocabulary or hidden size")
        part = self.w.parts[0]
        out = self.w.desc["output.weight"]["shape"]
        if "d2t" in self.w.desc:
            d = self.w.desc["d2t"]
            if d["dtype"] != 27 or out != [self.hidden, *d["shape"]] or len(out) != 2:
                raise ValueError("Invalid MTP shortlist")
            # GGML_TYPE_I64. qwen4exp uses absolute IDs for ggml_set_rows.
            ids = np.frombuffer(part.data, dtype="<i8", count=out[1], offset=d["offset"])
            if ids.min() < 0 or ids.max() >= self.vocab or np.unique(ids).size != ids.size:
                raise ValueError("Invalid MTP token mapping")
            self.d2t = ids
        elif out == [self.hidden, self.vocab]:
            self.d2t = np.arange(self.vocab)
        else:
            raise ValueError("Missing MTP token mapping")
        self.graph = None
        self.flat = os.getenv("SHIFTER_FN_DRAFT_FLAT")=="1"
        self.fused = os.getenv("SHIFTER_FN_DRAFT_FUSED") == "1"
        if self.fused or os.getenv("SHIFTER_FN_DRAFT_GRAPH") == "1":
            if w.graph is None:
                raise ValueError("MTP graph requires the target Vulkan graph")
            self.graph = _DraftGraph(self, w.graph)
        else:
            m.cache[self.p] = np.empty((self.context_limit, 2, m.kv_heads, m.head_dim), np.float16)

    def extended(self, full_path, tokens, head_tiles=0):
        """Share this draft's graph, adding Q8 rows from its full sidecar.

        Variants are for alternate requests on one runner, never concurrent.
        No generated IDs, sampled strings or changed weights go into a GGUF.
        """
        if not self.graph or len(self.d2t)>=self.vocab:
            raise ValueError("An existing graph with a draft shortlist is required")
        d = copy(self)
        g = d.graph = copy(self.graph)
        if not 0 <= head_tiles <= len(g.plan_ops)-g.head_start:
            raise ValueError("Invalid MTP head tile count")
        if head_tiles:
            # Reuse whole resident projections. Cutting a tile in the middle
            # would change its packed scale offsets. Keep the source graph
            # intact so the untrimmed draft can still run on the next request.
            g.plan_ops = g.plan_ops[:g.head_start+head_tiles]
            take = int(g.plan_ops[g.head_start:,7].sum())
            d.d2t = self.d2t[:take]
        full = Part(full_path)
        shape, typ, off = full.tensors["output.weight"]
        if (typ, *shape) != (8, self.hidden, self.vocab) or len(tokens)!=self.vocab:
            raise ValueError("Expected the matching full Q8_0 draft head")
        stride = self.w.lib.ggml_row_size(typ,self.hidden)
        d.full_rows = np.frombuffer(full.data,dtype=np.uint8,count=stride*self.vocab,
                                    offset=full.start+off).reshape(self.vocab,stride)
        d.full_part = full
        # Qwen's byte BPE keeps UTF-8 lead bytes D0..D3 unchanged.
        # These cover U+0400..04FF, including Cyrillic word fragments.
        d.base_ids = set(d.d2t.tolist())
        # Also restore the Qwen control IDs when the original shortlist's
        # tail has been dropped. These proposals never restrict the target.
        extra = [i for i,tok in enumerate(tokens)
                 if i not in d.base_ids and (any(c in tok for c in "ÐÑÒÓ")
                                              or (head_tiles and 248040 <= i < 248077))]
        d.base_ids.update(extra)
        d.fixed_ids = np.concatenate((d.d2t,np.asarray(extra,np.int64)))
        d.dynamic_cap = min(8192,self.vocab-len(d.fixed_ids))
        count = len(extra)+d.dynamic_cap
        d.base_rows = len(d.d2t)
        addr, raw = g.buffer(count*stride//4)
        d.extra_rows = raw.view(np.uint8).reshape(count,stride)
        d.extra_rows[:len(extra)] = d.full_rows[extra]
        out, d.head_view = g.buffer(d.base_rows+count)
        ops = np.zeros((len(g.plan_ops)+1,14),np.uint64)
        ops[:-1] = g.plan_ops
        ops[g.head_start:-1,5] = ops[g.head_start:-1,5]-np.uint64(g.head_out)+np.uint64(out)
        ops[-1,:8] = [12,0,8,addr,g.x,out+d.base_rows*4,self.hidden,0]
        d.all_ops = ops
        d.set_context([])
        return d

    def set_context(self, history):
        """Limit draft-only expansion to the most recent distinct prompt IDs."""
        extra = {}
        if self.dynamic_cap:
            for token in reversed(history):
                if token not in self.base_ids:
                    extra[token] = None
                    if len(extra)>=self.dynamic_cap:
                        break
        ids = np.fromiter(extra,np.int64)
        start = len(self.fixed_ids)-self.base_rows
        rows = start+len(ids)
        self.extra_rows[start:rows] = self.full_rows[ids]
        self.d2t = np.concatenate((self.fixed_ids,ids))
        self.graph.logits = self.head_view[:len(self.d2t)]
        self.all_ops[-1,1] = (rows+3)//4
        self.all_ops[-1,7] = rows
        self.graph.plan_ops = self.all_ops if rows else self.all_ops[:-1]

    def _check(self, start, count):
        if not 0 <= start <= self.length or start + count > self.context_limit:
            raise ValueError("MTP position outside initialized prefix or QSA budget")

    def _prepare(self, streams, ids):
        """Return projected streams or stage EH inputs for the fused graph."""
        m, n = self.m, len(ids)
        h = np.asarray(streams, np.float32).reshape(n, m.streams, self.hidden)
        e = self.w.token_rows(ids)
        # The full-width MTP head uses one RMS per token (llama.cpp #33778).
        # Keep separate stream norms available for comparison on Flash Next.
        x = self.graph.inputs[:n] if self.fused else np.empty((n, m.streams, 2*self.hidden), np.float32)
        x[:, :, :self.hidden] = m.norm(e, self.nextn+"enorm.weight")[:, None, :]
        scale = self.w.rows(self.nextn+"hnorm.weight").reshape(m.streams, self.hidden)
        x[:, :, self.hidden:] = h*scale / np.sqrt(np.mean(h*h, axis=(1,2) if self.flat else -1, keepdims=True) + m.eps)
        if self.fused:
            return None
        res = self.w.batch(self.nextn+"eh_proj.weight", x.reshape(n*m.streams, -1))
        return res.reshape(n, m.streams, self.hidden)

    def seed(self, prev_streams, ids, start):
        """Populate only attention K/V from verified target states."""
        self._check(start, len(ids))
        m, p = self.m, self.p
        if not len(ids):
            self.length = start
            return
        states = np.asarray(prev_streams, np.float32).reshape(len(ids), m.streams, self.hidden)
        for i in range(0, len(ids), _SEED_BATCH):
            batch = ids[i:i+_SEED_BATCH]
            res = self._prepare(states[i:i+len(batch)], batch)
            if self.fused:
                self.graph.seed(start+i, len(batch))
                continue
            x, _ = m.mix_prompt(p+"hc_attn", res)
            k, v = self.w.parallel(p, ("attn_k", "attn_v"), x)
            k = m.norm(k.reshape(len(x), m.kv_heads, m.head_dim), p+"attn_k_norm.weight")
            offset = start + i
            cache = m.cache[p][offset:offset+len(x)]
            cache[:, 1] = v.reshape(k.shape)
            for j, key in enumerate(k):
                cache[j, 0] = neox_rope(key, offset+j, m.rotation, m.theta)
        self.length = start + len(ids)

    def advance(self, prev_streams, next_id, pos):
        """Return unnormalized HC streams for chaining and a target token ID."""
        self._check(pos, 1)
        res = self._prepare(prev_streams, [next_id])
        if self.graph:
            res, logits = self.graph.forward(res, pos)
        else:
            res = res[0]
            logits = self._forward(res, pos)
        self.length = pos + 1
        self.logits = logits  # Valid until the next draft submission.
        best = int(logits.argmax())
        self.confidence = 1.0 / float(np.exp(logits-logits[best]).sum())
        return res, int(self.d2t[best])

    def _forward(self, res, pos):
        m, p = self.m, self.p
        x, scatter = m.mix(p+"hc_attn", res)
        q, k, v = self.w.parallel(p, ("attn_q", "attn_k", "attn_v"), x[None, :])
        y = m.attention_state(p, q[0], k[0], v[0], None, None, pos)
        res += scatter[:, None] * self.w.project(p+"attn_output.weight", y)
        x, scatter = m.mix(p+"hc_ffn", res)
        res += scatter[:, None] * m.moe(p, x[None, :])[0]
        x, _ = m.mix(self.nextn+"hc_head", res, False)
        return self.w.project("output.weight", x)
