"""Experimental single-sequence Flash-Next executor for the original split GGUF."""
import argparse
import os
import ctypes as C
from operator import index as token_index
import json
from functools import cached_property
from pathlib import Path
import time
import numpy as np
from flash_next_weights import Part
from qwen4_ref import sigmoid, silu, neox_rope


class Weights:
    def __init__(self, index, build):
        data = json.loads(Path(index).read_text())
        self.parts = [Part(path) for path in data["parts"]]
        self.desc = {}
        for number, part in enumerate(self.parts):
            if part.meta.get("split.no") != number or part.meta.get("split.count") != len(self.parts):
                raise ValueError(f"Incomplete or unordered checkpoint at {part.path}")
            for name,(shape,dtype,offset) in part.tensors.items():
                if name in self.desc:
                    raise ValueError(f"Duplicate tensor {name}")
                self.desc[name] = dict(part=number, shape=list(shape), dtype=dtype,
                                       offset=part.start + offset)
        if self.desc != data["tensors"]:
            raise ValueError("GGUF descriptors changed since the index was prepared")
        self.lib = C.CDLL(str(Path(build, "fn.so").resolve()))
        ptr = C.c_void_p
        self.row_cache = {}
        self.lib.fn_gdn.argtypes = [ptr]*7 + [C.c_int]
        self.lib.fn_proj.argtypes = [C.c_int, ptr, ptr, ptr, C.c_uint, C.c_uint]
        self.lib.fn_batch.argtypes = self.lib.fn_proj.argtypes + [C.c_uint]
        self.lib.fn_dense.argtypes = self.lib.fn_proj.argtypes
        self.lib.fn_parallel.argtypes = [ptr]*5 + [C.c_uint]*3
        self.lib.fn_routed.argtypes = [ptr]*5 + [C.c_uint]*4
        self.lib.fn_experts.argtypes = [C.c_int, ptr, ptr, ptr, ptr,
                                        C.c_uint, C.c_uint, C.c_uint, C.c_bool]
        self.lib.fn_rows.argtypes = [C.c_int, ptr, ptr, C.c_int64]
        self.lib.ggml_row_size.argtypes = [C.c_int, C.c_int64]
        self.lib.ggml_row_size.restype = C.c_size_t
        if self.lib.fn_init(str(Path(build).resolve()).encode()):
            raise RuntimeError("Vulkan initialization failed")
        self.graph = None
        if os.getenv("SHIFTER_FN_GRAPH") == "1":
            from flash_graph import FlashGraph
            self.graph = FlashGraph(FlashNext(self),build)

    def address(self, name, first, count):
        d = self.desc[name]
        k, *other = d["shape"]
        if first < 0 or first + count > int(np.prod(other)):
            raise ValueError(f"{name}: row range outside tensor")
        stride = self.lib.ggml_row_size(d["dtype"], k)
        data = self.parts[d["part"]].data
        offset = d["offset"] + first * stride
        if offset + count * stride > len(data):
            raise ValueError(f"{name}: truncated GGUF")
        return d["dtype"], C.addressof(C.c_char.from_buffer(data, offset)), k

    def rows(self, name, first=0, count=None):
        if name in self.row_cache and count is None and not first:
            return self.row_cache[name]
        shape = self.desc[name]["shape"]
        cache = not first and count is None and np.prod(shape) <= 65536
        count = int(np.prod(shape[1:])) if count is None else count
        typ, ptr, k = self.address(name, first, count)
        out = np.empty((count,k), np.float32)
        if self.lib.fn_rows(typ, ptr, out.ctypes.data, out.size):
            raise ValueError(f"{name}: unsupported GGUF type {typ}")
        if cache:
            out.flags.writeable = False
            self.row_cache[name] = out
        return out

    @cached_property
    def _token_table(self):
        desc = self.desc["token_embd.weight"]
        width, vocab = desc["shape"]
        typ = desc["dtype"]
        stride = self.lib.ggml_row_size(typ, width)
        if not stride:
            raise ValueError("Invalid token embedding stride")
        # A view over packed GGUF rows. The target and draft own different maps.
        table = np.frombuffer(self.parts[desc["part"]].data, dtype=f"V{stride}",
                              count=vocab, offset=desc["offset"])
        return table, typ, width

    def token_rows(self, tokens):
        """Gather packed input embeddings and convert the entire tile once."""
        table, typ, width = self._token_table
        n = len(tokens)
        if n == 1:
            token = token_index(tokens[0])
            if not 0 <= token < len(table):
                raise ValueError("Token outside embedding table")
            packed = table[token:token+1]
        else:
            ids = np.asarray(tokens)
            if (not n or ids.ndim != 1 or ids.dtype.kind not in "iu" or
                    ids.min() < 0 or ids.max() >= len(table)):
                raise ValueError("Invalid token embedding indices")
            packed = table[ids]
        out = np.empty((n,width),np.float32)
        if self.lib.fn_rows(typ,packed.ctypes.data,out.ctypes.data,out.size):
            raise ValueError(f"Unsupported token embedding type {typ}")
        return out

    def project(self, name, x, expert=0):
        shape = self.desc[name]["shape"]
        n = shape[1] if len(shape)>1 else 1
        typ, ptr, k = self.address(name, expert*n, n)
        x = np.ascontiguousarray(x.reshape(-1), np.float32)
        if x.size != k:
            raise ValueError(f"{name}: expected {k} inputs, got {x.size}")
        out = np.empty(n, np.float32)
        kernel = self.lib.fn_dense if len(shape) < 3 else self.lib.fn_proj
        if kernel(typ, ptr, x.ctypes.data, out.ctypes.data, k, n):
            raise RuntimeError(f"{name}: projection failed for GGUF type {typ}")
        return out

    def batch(self, name, inputs):
        k, *other = self.desc[name]["shape"]
        n = other[0] if other else 1
        x = np.ascontiguousarray(inputs.reshape(len(inputs),k),dtype=np.float32)
        typ, ptr, _ = self.address(name,0,n)
        out = np.empty((len(x),n),dtype=np.float32)
        if self.lib.fn_batch(typ,ptr,x.ctypes.data,out.ctypes.data,k,n,len(x)):
            raise RuntimeError(f"{name}: batched projection failed")
        return out

    def parallel(self, prefix, names, inputs):
        tensors = [prefix+name+".weight" for name in names]
        shapes = [self.desc[name]["shape"] for name in tensors]
        k = shapes[0][0]
        if any(shape[0]!=k for shape in shapes):
            raise ValueError(f"{prefix}: inconsistent projection widths")
        inputs = np.ascontiguousarray(inputs.reshape(len(inputs),k),dtype=np.float32)
        rows = [shape[1] if len(shape)>1 else 1 for shape in shapes]
        desc = [self.address(name,0,n) for name,n in zip(tensors,rows)]
        count = len(desc)
        types = (C.c_int32*count)(*(d[0] for d in desc))
        ptrs = (C.c_void_p*count)(*(d[1] for d in desc))
        sizes = (C.c_uint*count)(*rows)
        output = np.empty(len(inputs)*sum(rows),np.float32)
        rc = self.lib.fn_parallel(types,ptrs,sizes,inputs.ctypes.data,output.ctypes.data,
                                  k,len(inputs),count)
        if rc>0:
            return [self.batch(name,inputs) for name in tensors]
        if rc<0:
            raise RuntimeError(f"{prefix}: parallel Vulkan projections failed")
        parts = np.split(output,np.cumsum(rows[:-1])*len(inputs))
        return [part.reshape(len(inputs),n) for part,n in zip(parts,rows)]

    def routed(self, prefix, inputs, selected):
        selected = np.ascontiguousarray(selected,dtype=np.int32)
        inputs = np.ascontiguousarray(inputs,dtype=np.float32)
        tokens,used = selected.shape
        descriptors = []
        for component in ("gate","up","down"):
            name = prefix+"ffn_"+component+"_exps.weight"
            k,n,experts = self.desc[name]["shape"]
            if selected.min()<0 or selected.max()>=experts:
                raise ValueError(f"{name}: expert index outside tensor")
            descriptors.append(self.address(name,0,n*experts))
        h,f = descriptors[0][2],descriptors[2][2]
        if inputs.shape != (tokens,h):
            raise ValueError("Invalid routed inputs")
        types = (C.c_int32*3)(*(d[0] for d in descriptors))
        pointers = (C.c_void_p*3)(*(d[1] for d in descriptors))
        out = np.empty((tokens,used,h),np.float32)
        rc = self.lib.fn_routed(types,pointers,selected.ctypes.data,inputs.ctypes.data,
                                out.ctypes.data,h,f,used,tokens)
        if rc>0:
            for t,indices in enumerate(selected):
                gate = self.experts(prefix+"ffn_gate_exps.weight",inputs[t],indices)
                up = self.experts(prefix+"ffn_up_exps.weight",inputs[t],indices)
                out[t] = self.experts(prefix+"ffn_down_exps.weight",silu(gate)*up,indices)
        elif rc<0:
            raise RuntimeError(f"{prefix}: routed Vulkan dispatch failed")
        return out

    def experts(self, name, inputs, selected):
        k, n, experts = self.desc[name]["shape"]
        selected = np.ascontiguousarray(selected, dtype=np.int32)
        if selected.min() < 0 or selected.max() >= experts:
            raise ValueError(f"{name}: expert index outside tensor")
        inputs = np.ascontiguousarray(inputs, dtype=np.float32)
        broadcast = inputs.shape == (k,)
        if not broadcast and inputs.shape != (len(selected),k):
            raise ValueError(f"{name}: invalid expert inputs")
        typ, ptr, _ = self.address(name, 0, n*experts)
        out = np.empty((len(selected),n), np.float32)
        if self.lib.fn_experts(typ,ptr,selected.ctypes.data,inputs.ctypes.data,
                               out.ctypes.data,k,n,len(selected),broadcast):
            return np.stack([self.project(name,inputs if broadcast else inputs[i],int(index))
                             for i,index in enumerate(selected)])
        return out


class FlashNext:
    def __init__(self, weights):
        self.w = weights
        self.meta = weights.parts[0].meta
        self.history = []
        self.state = {}
        self.rings = {}
        self.cache = {}
        if self.meta["general.architecture"] != "qwen4exp":
            raise ValueError("Expected the qwen4exp architecture")
        cfg = {k.removeprefix("qwen4exp."):v for k,v in self.meta.items() if k.startswith("qwen4exp.")}
        self.eps = cfg["attention.layer_norm_rms_epsilon"]
        self.layers = cfg["block_count"]
        self.streams = cfg["hyper_connection.count"]
        self.key_heads = cfg["ssm.group_count"]
        self.value_heads = cfg["ssm.time_step_rank"]
        self.state_dim = cfg["ssm.state_size"]
        self.heads = cfg["attention.head_count"]
        self.kv_heads = cfg["attention.head_count_kv"]
        self.head_dim = cfg["attention.key_length"]
        self.rotation = cfg["rope.dimension_count"]
        self.theta = cfg["rope.freq_base"]
        self.interval = cfg["full_attention_interval"]
        self.top_experts = cfg["expert_used_count"]
        self.ple_layers = cfg["ple.layers"]
        self.context_limit = cfg["context_length"]
        self.budget = cfg["attention.indexer.top_k"]
        self.index_dim = cfg["attention.indexer.key_length"]
        self.index_heads = cfg["attention.indexer.head_count"]
        ratios = cfg["attention.compress_ratios"]
        self.pool_size, = set(ratios) - {0}
        if self.budget % self.pool_size or any(
                ratios[i] != (0 if (i+1) % self.interval else self.pool_size)
                for i in range(self.layers)):
            raise ValueError("Unsupported QSA pool geometry")
        self.pools = {}
        if (cfg["ple.ngram_size"], cfg["ple.heads_per_ngram"], cfg["ple.conv_kernel"],
            cfg["ssm.conv_kernel"]) != (3,8,4,4):
            raise ValueError("Unsupported PLE or recurrent convolution geometry")

    def norm(self, x, name):
        scale = self.w.rows(name).reshape(x.shape if self.w.desc[name]["shape"][0] == x.size else (-1,))
        return x * scale / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + self.eps)

    def mix(self, prefix, res, inject=True):
        x = self.norm(res, prefix+"_norm.weight")
        if inject:
            down,inj = self.w.parallel(prefix,("_down","_inject"),x[None,...])
            lo = silu(down[0]/self.streams)
            scatter = 2*sigmoid(inj[0]/self.streams)
        else:
            lo = silu(self.w.project(prefix+"_down.weight",x)/self.streams)
            scatter = None
        gate = self.w.project(prefix+"_up.weight",lo).reshape(res.shape)
        return np.mean(x*sigmoid(gate),axis=0), scatter

    @cached_property
    def _ple_table(self):
        # A view of packed rows, not a decoded copy of the 320M-row table.
        d = self.w.desc["per_layer_token_embd.weight"]
        width, count = d["shape"]
        stride = self.w.lib.ggml_row_size(d["dtype"], width)
        data = self.w.parts[d["part"]].data
        rows = np.frombuffer(data, dtype=f"V{stride}", count=count, offset=d["offset"])
        meta = {k.rsplit(".",1)[-1]:v for k,v in self.meta.items() if ".ple." in k}
        mul = np.array([int(m) % (1<<64) for m in meta["layer_multipliers"]], np.uint64)
        vocab = np.asarray(meta["head_vocab_sizes"], np.uint64).reshape(2,8)
        offsets = np.asarray(meta["head_offsets"], np.uint64).reshape(2,8)
        return rows, d["dtype"], width, meta["eos_token_id"], mul, vocab, offsets

    def _ple_embeddings(self, tokens, history, out=None):
        rows, typ, width, eos, mul, vocab, offsets = self._ple_table
        window = np.empty(len(tokens)+2, np.uint64)
        window[0] = history[-2] if len(history)>1 else eos
        window[1] = history[-1] if len(history) else eos
        window[2:] = tokens
        prev = window[1:-1]
        # Unsigned arithmetic implements the reference hash modulo 2**64.
        # An EOS in the preceding slot also masks the older predecessor.
        pair = (window[2:]*mul[0]) ^ (prev*mul[1])
        triple = pair ^ (np.where(prev==eos, eos, window[:-2])*mul[2])
        hashes = np.stack((pair,triple),axis=1)
        packed = rows[hashes[:,:,None] % vocab + offsets]
        shape = (len(tokens),16*width)
        if out is None:
            out = np.empty(shape,np.float32)
        elif (out.shape != shape or out.dtype != np.float32 or
              not out.flags.c_contiguous or not out.flags.writeable):
            raise ValueError("Invalid PLE embedding buffer")
        if self.w.lib.fn_rows(typ,packed.ctypes.data,out.ctypes.data,out.size):
            raise ValueError(f"Unsupported PLE GGUF type {typ}")
        return out

    def ple_embedding(self, token, history):
        return self._ple_embeddings([token],history)[0]

    def _ple_weights(self,p,width):
        scales = [self.w.rows(p+"ple_norm_"+kind+".weight").reshape(-1,width)
                  for kind in ("key","query","conv")]
        conv = np.ascontiguousarray(self.w.rows(p+"ple_conv1d.weight").T)
        return scales,conv.reshape(4,self.streams,width)

    def _ple_rows(self,res,keys,values,ring,weights,streams):
        # HC streams have independent normalizations and ring channels.
        # Only the previous three taps pass through FP32 storage. Preserve
        # the full precision of the current fourth tap and the residual sum.
        width = res.shape[-1]
        scales,conv = weights
        def norm(x,scale):
            return x*scale[streams] / np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+self.eps)
        for i in range(0,len(keys),16):
            r = res[i:i+16,streams]
            size = len(r)
            key = norm(keys[i:i+size,streams],scales[0])
            query = norm(r,scales[1])
            dots = (key*query).sum(axis=-1)/np.sqrt(width)
            gate = sigmoid(np.sign(dots)*np.sqrt(np.maximum(abs(dots),1e-6)))
            gated = gate[:,:,None]*values[i:i+size,None,:]
            current = norm(gated,scales[2])
            padded = np.empty((9+size,*r.shape[1:]),np.float32)
            padded[:9], padded[9:] = ring[:,streams],current
            u = conv[0,streams]*padded[:size]
            u += conv[1,streams]*padded[3:3+size]
            u += conv[2,streams]*padded[6:6+size]
            u = u + conv[3,streams]*current
            r[:] = r + gated + silu(u)
            ring[:,streams] = padded[-9:]

    def ple_batch(self, p, res, tokens, emb=None, pool=None):
        """Apply PLE in place, keeping the caller's history unchanged."""
        n = len(tokens)
        if not 1 <= n <= 4096 or res.shape[:2] != (n,self.streams):
            raise ValueError("Invalid PLE batch")
        if emb is None:
            emb = self._ple_embeddings(tokens,self.history)
        width = res.shape[-1]
        weights = self._ple_weights(p,width)
        ring = self.rings.setdefault(p+"ple",np.zeros((9,self.streams*width),np.float32))
        ring = ring.reshape(9,self.streams,width)
        # Vulkan work stays on the calling thread. Overlap the next
        # projection with the workers finishing independent HC streams.
        jobs = []
        try:
            for start in range(0,n,128):
                keys,values = self.w.parallel(p,("ple_key","ple_value"),emb[start:start+128])
                for job in jobs:
                    job.result()
                jobs.clear()
                block = res[start:start+len(keys)]
                args = block,keys.reshape(block.shape),values,ring,weights
                if pool is not None and len(block)>=64:
                    for h in range(self.streams):
                        jobs.append(pool.submit(self._ple_rows,*args,slice(h,h+1)))
                else:
                    self._ple_rows(*args,slice(None))
        finally:
            # Even on a GPU error no job may outlive its mapped buffer.
            if jobs:
                from concurrent.futures import wait
                wait(jobs)
                for job in jobs:
                    job.result()
        return res

    def ple_verify(self, p, res, keys, values):
        """Keep the original ring and one new row per verified token."""
        n = len(res)
        if not 1 <= n <= 8 or len(keys)!=n or len(values)!=n:
            raise ValueError("Invalid PLE verifier tile")
        channels = res[0].size
        window = np.empty((9+n,channels),np.float32)
        ring = self.rings.get(p+"ple")
        if ring is None:
            ring = self.rings[p+"ple"] = np.zeros((9,channels),np.float32)
        window[:9] = ring
        conv = np.ascontiguousarray(self.w.rows(p+"ple_conv1d.weight").T)
        for i in range(n):
            res[i] = self.ple(p,res[i],keys[i],values[i],window[i:i+10],conv)
        ring[:] = window[-9:]
        return window

    def ple(self, p, res, key, value, window=None, conv=None):
        key = self.norm(key.reshape(res.shape),p+"ple_norm_key.weight")
        query = self.norm(res,p+"ple_norm_query.weight")
        dots = (key*query).sum(axis=1)/np.sqrt(res.shape[1])
        gated = sigmoid(np.sign(dots)*np.sqrt(np.maximum(abs(dots),1e-6)))[:,None]*value
        norm = self.norm(gated,p+"ple_norm_conv.weight").ravel()
        if window is None:
            ring = self.rings.get(p+"ple")
            if ring is None:
                ring = self.rings[p+"ple"] = np.zeros((9,norm.size),np.float32)
            conv = self.w.rows(p+"ple_conv1d.weight").T
        else:
            ring = window[:9]
        u = conv[0]*ring[0]
        u += conv[1]*ring[3]
        u += conv[2]*ring[6]
        u = u + conv[3]*norm
        if window is None:
            ring[:-1] = ring[1:]
            ring[-1] = norm
        else:
            # Keep the unrounded fourth tap above. Past taps are always FP32.
            window[9] = norm
        return res + gated + silu(u).reshape(res.shape)

    def gdn_state(self,p,qkv,alpha,beta,z):
        ring = self.rings.setdefault(p,np.zeros((3,qkv.size),np.float32))
        conv = self.w.rows(p+"ssm_conv1d.weight").T
        activated = silu(np.sum(conv*np.vstack((ring,qkv)),axis=0))
        ring[:-1] = ring[1:]
        ring[-1] = qkv
        key_width = self.key_heads * self.state_dim
        q,k,v = np.split(activated,[key_width,2*key_width])
        q,k = (a.reshape(self.key_heads,self.state_dim) for a in (q,k))
        q,k = (np.tile(a/np.sqrt((a*a).sum(axis=1,keepdims=True)+self.eps),(self.value_heads//self.key_heads,1)) for a in (q,k))
        a = alpha+self.w.rows(p+"ssm_dt.bias").ravel()
        decay = np.exp(self.w.rows(p+"ssm_a").ravel()*np.logaddexp(0,a))
        beta = sigmoid(beta)
        if p not in self.state:
            self.state[p] = np.zeros((self.value_heads,self.state_dim,self.state_dim),np.float32)
        state = self.state[p]
        if self.state_dim == 128:
            y = np.empty((self.value_heads, 128), np.float32)
            args = [np.ascontiguousarray(t, dtype=np.float32) for t in (decay,beta,q,k,v)]
            if [a.size for a in args] != [self.value_heads]*2 + [y.size]*3:
                raise ValueError("Invalid recurrent projection shape")
            self.w.lib.fn_gdn(state.ctypes.data, *(a.ctypes.data for a in args), y.ctypes.data, self.value_heads)
            y = y / np.sqrt(self.state_dim)
            return self.norm(y,p+"ssm_norm.weight").ravel()*sigmoid(z)
        state *= decay[:,None,None]
        delta = (v.reshape(self.value_heads,self.state_dim)-np.einsum("hi,hij->hj",k,state))*beta[:,None]
        state += k[:,:,None]*delta[:,None,:]
        y = np.einsum("hi,hij->hj",q,state)/np.sqrt(self.state_dim)
        return self.norm(y,p+"ssm_norm.weight").ravel()*sigmoid(z)

    def select_blocks(self, p, pos, query, raw):
        # Fully visible blocks compete for the budget. The trailing partial
        # block always participates, even when the last full block was evicted.
        size = self.pool_size
        if p not in self.pools:
            self.pools[p] = (np.empty((size, self.index_dim), np.float16),
                             np.empty((self.context_limit//size, self.index_dim), np.float16))
        pending, pooled = self.pools[p]
        pending[pos % size] = raw
        full, tail = divmod(pos+1, size)
        if not tail:
            mean = pending.mean(axis=0, dtype=np.float32)
            key = self.norm(mean, p+"indexer.k_norm.weight")
            pooled[full-1] = neox_rope(key, pos+1-size, self.rotation, self.theta)
        count = self.budget // size
        if full <= count:
            return slice(0, pos+1)
        query = self.norm(query.reshape(self.index_heads, self.index_dim), p+"indexer.q_norm.weight")
        q = neox_rope(query, pos, self.rotation, self.theta)
        dots = pooled[:full].astype(np.float32) @ q.T
        scores = np.maximum(dots, 0).sum(axis=1)
        selected = np.sort(np.argpartition(-scores, count-1)[:count])
        cells = (selected[:,None]*size + np.arange(size)).ravel()
        return np.concatenate((cells, np.arange(full*size, pos+1)))

    def attention_state(self,p,q,k,v,iq,ik,pos):
        q,gate = q.reshape(self.heads,2,self.head_dim).transpose(1,0,2)
        k = k.reshape(self.kv_heads,self.head_dim)
        v = v.reshape(self.kv_heads,self.head_dim)
        q,k = (neox_rope(self.norm(a,p+"attn_"+name+"_norm.weight"),pos,self.rotation,self.theta)
               for a,name in ((q,"q"),(k,"k")))
        if p not in self.cache:
            self.cache[p] = np.empty((self.context_limit,2,self.kv_heads,self.head_dim),np.float16)
        cache = self.cache[p]
        cache[pos] = (k,v)
        keep = self.select_blocks(p,pos,iq,ik)
        keys,values = cache[keep].astype(np.float32).transpose(1,0,2,3)
        scores = np.einsum("ghd,tgd->ght",q.reshape(self.kv_heads,-1,self.head_dim),keys)/np.sqrt(self.head_dim)
        probs = np.exp(scores-scores.max(axis=-1,keepdims=True))
        probs /= probs.sum(axis=-1,keepdims=True)
        y = np.einsum("ght,tgd->ghd",probs,values).reshape(self.heads,self.head_dim)
        return (sigmoid(gate)*y).ravel()

    def causal_tile(self,p,start,q,k,v,iq,ik):
        # Before QSA eviction every query sees a dense causal prefix.
        # Rotate all positions at once and read the half-precision cache once.
        n = len(q)
        end = start+n
        q,gate = q.reshape(n,self.heads,2,self.head_dim).transpose(2,0,1,3)
        k = k.reshape(n,self.kv_heads,self.head_dim)
        v = v.reshape(k.shape)
        half = self.rotation//2
        angles = np.arange(start,end)[:,None,None]*self.w.graph.freqs
        c,s = np.cos(angles),np.sin(angles)
        def rotate(x,kind):
            y = self.norm(x,p+"attn_"+kind+"_norm.weight")
            a,b = y[...,:half],y[...,half:2*half]
            a[:],b[:] = a*c-b*s,a*s+b*c
            return y
        q,k = rotate(q,"q"),rotate(k,"k")
        if p not in self.cache:
            self.cache[p] = np.empty((self.context_limit,2,self.kv_heads,self.head_dim),np.float16)
        cache = self.cache[p]
        cache[start:end,0],cache[start:end,1] = k,v
        for i in range(n):
            self.select_blocks(p,start+i,iq[i],ik[i])
        keys,vals = cache[:end].astype(np.float32).transpose(1,2,0,3)
        groups = self.heads//self.kv_heads
        query = q.reshape(n,self.kv_heads,groups,self.head_dim).transpose(1,0,2,3)
        scores = query.reshape(self.kv_heads,n*groups,-1) @ keys.transpose(0,2,1)
        scores = scores.reshape(self.kv_heads,n,groups,end)/np.sqrt(self.head_dim)
        future = np.arange(end)[None,:] > np.arange(start,end)[:,None]
        scores = np.where(future[None,:,None,:],-np.inf,scores)
        probs = np.exp(scores-scores.max(axis=-1,keepdims=True))
        probs /= probs.sum(axis=-1,keepdims=True)
        y = probs.reshape(self.kv_heads,n*groups,end).astype(np.float32) @ vals
        y = y.reshape(self.kv_heads,n,groups,self.head_dim).transpose(1,0,2,3)
        return (y.reshape(gate.shape)*sigmoid(gate)).reshape(n,-1)

    def attention_block(self,p,x,start,recurrent):
        if recurrent:
            values = self.w.parallel(p,("attn_qkv","ssm_alpha","ssm_beta","attn_gate"),x)
            if self.w.graph is not None:
                mixed = self.w.graph.recurrent_batch(p,values)
                return self.w.batch(p+"ssm_out.weight",mixed)
            mixed = [self.gdn_state(p,*args) for args in zip(*values)]
            return self.w.batch(p+"ssm_out.weight",np.stack(mixed))
        values = self.w.parallel(p,("attn_q","attn_k","attn_v","indexer.q_proj","indexer.k_proj"),x)
        if self.w.graph is not None and start+len(x)<=self.budget:
            return self.w.batch(p+"attn_output.weight",self.causal_tile(p,start,*values))
        mixed = [self.attention_state(p,*args,start+t) for t,args in enumerate(zip(*values))]
        return self.w.batch(p+"attn_output.weight",np.stack(mixed))

    def moe(self,p,x):
        router,gate,up,shared_gate = self.w.parallel(p,("ffn_gate_inp","ffn_gate_shexp",
                                                       "ffn_up_shexp","ffn_gate_inp_shexp"),x)
        top = np.argsort(-router,axis=1,kind="stable")[:,:self.top_experts]
        scores = np.take_along_axis(router,top,axis=1)
        weights = np.exp(scores-scores.max(axis=1,keepdims=True))
        weights /= weights.sum(axis=1,keepdims=True)
        shared = self.w.batch(p+"ffn_down_shexp.weight",silu(gate)*up)
        out = sigmoid(shared_gate)*shared
        routed = self.w.routed(p,x,top)
        for i in range(self.top_experts):
            out += weights[:,i,None]*routed[:,i,:]
        return out

    def mix_prompt(self, prefix, res, inject=True):
        scale = self.w.rows(prefix+"_norm.weight").reshape(res.shape[1:])
        x = res*scale / np.sqrt(np.mean(res*res,axis=-1,keepdims=True)+self.eps)
        if inject:
            down,inj = self.w.parallel(prefix,("_down","_inject"),x)
            scatter = 2*sigmoid(inj/self.streams)
        else:
            down = self.w.batch(prefix+"_down.weight",x)
            scatter = None
        lo = silu(down/self.streams)
        gate = self.w.batch(prefix+"_up.weight",lo).reshape(res.shape)
        return np.mean(x*sigmoid(gate),axis=1), scatter

    def prefill(self, ids, all_logits=False, progress=None):
        if self.w.graph is not None:
            self.w.graph.attach(self)
        if not len(ids) or len(self.history)+len(ids)>self.context_limit:
            raise ValueError("Invalid prompt length for QSA")
        result = []
        prompt = self.w.graph.prompt if self.w.graph is not None else None
        if prompt is not None and len(self.history)<self.w.graph.gpu_limit:
            count = min(len(ids),self.w.graph.gpu_limit-len(self.history))
            offset = 0
            while offset<count:
                stop = min(count,offset+prompt.limit)
                if len(self.history)<self.budget:
                    stop = min(stop,offset+self.budget-len(self.history))
                tokens = ids[offset:stop]
                res = prompt.prefill(self,tokens)
                if progress:
                    progress(len(self.history))
                if all_logits:
                    for i in range(0,len(res),8):
                        h,_ = self.mix_prompt("output_hc",res[i:i+8],False)
                        result.extend(self.w.batch("output.weight",h))
                elif offset+len(tokens)==len(ids):
                    h,_ = self.mix("output_hc",res[-1],False)
                    result.append(self.w.project("output.weight",h))
                offset = stop
            ids = ids[count:]
            if not len(ids):
                return result if all_logits else result[-1]
        if self.w.graph is not None:
            self.w.graph.flush_attention(self)
        # Bound host intermediates and the activation tile independently of context.
        tile = 96 if self.w.graph is not None else 16
        for start in range(0,len(ids),tile):
            tokens = ids[start:start+tile]
            base = len(self.history)
            history = self.history + list(tokens)
            res = np.stack([np.tile(self.w.rows("token_embd.weight",token,1),(self.streams,1))
                            for token in tokens])
            for layer in range(self.layers):
                p = f"blk.{layer}."
                if layer in self.ple_layers:
                    emb = np.stack([self.ple_embedding(token,history[max(0,base+t-2):base+t])
                                    for t,token in enumerate(tokens)])
                    keys,values = self.w.parallel(p,("ple_key","ple_value"),emb)
                    res = np.stack([self.ple(p,r,k,v) for r,k,v in zip(res,keys,values)])
                x,s = self.mix_prompt(p+"hc_attn",res)
                y = self.attention_block(p,x,base,(layer+1)%self.interval)
                res += s[:,:,None]*y[:,None,:]
                x,s = self.mix_prompt(p+"hc_ffn",res)
                res += s[:,:,None]*self.moe(p,x)[:,None,:]
            self.history = history
            if progress:
                progress(len(self.history))
            if all_logits or start+len(tokens)==len(ids):
                for stream in (res if all_logits else res[-1:]):
                    h,_ = self.mix("output_hc",stream,False)
                    result.append(self.w.project("output.weight",h))
        return result if all_logits else result[-1]

    def step(self,token,head=True):
        if len(self.history)>=self.context_limit:
            raise ValueError("Flash Next context exhausted")
        if self.w.graph is not None:
            return self.w.graph.step(self,token,head)
        res = np.tile(self.w.rows("token_embd.weight",token,1),(self.streams,1))
        for layer in range(self.layers):
            p = f"blk.{layer}."
            if layer in self.ple_layers:
                emb = self.ple_embedding(token,self.history)
                key,value = self.w.parallel(p,("ple_key","ple_value"),emb[None,:])
                res = self.ple(p,res,key[0],value[0])
            x,s = self.mix(p+"hc_attn",res)
            y = self.attention_block(p,x[None,:],len(self.history),(layer+1)%self.interval)[0]
            res += s[:,None]*y
            x,s = self.mix(p+"hc_ffn",res)
            res += s[:,None]*self.moe(p,x[None,:])[0]
        self.history.append(token)
        if head:
            x,_ = self.mix("output_hc",res,False)
            return self.w.project("output.weight",x)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("index")
    ap.add_argument("build")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--ids", help="comma-separated input tokens")
    source.add_argument("--prompt", help="text to tokenize with --tokenizer")
    ap.add_argument("--tokenizer", help="path to the checkpoint tokenizer.json")
    ap.add_argument("--generate",type=int,default=0)
    ap.add_argument("--logits")
    args = ap.parse_args()
    tokenizer = None
    if args.prompt is not None:
        if not args.tokenizer:
            ap.error("--prompt requires --tokenizer")
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(args.tokenizer)
        ids = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    else:
        ids = list(map(int,args.ids.split(",")))
    model = FlashNext(Weights(args.index,args.build))
    if not ids or args.generate < 0 or len(ids) + args.generate > model.context_limit:
        ap.error("expected a nonempty sequence within the checkpoint context")
    generated = []
    logits_file = open(args.logits, "wb") if args.logits else None
    start = time.monotonic()
    prompt_logits = model.prefill(ids,all_logits=bool(logits_file))
    if logits_file:
        for logits in prompt_logits:
            logits.tofile(logits_file)
        y = prompt_logits[-1]
    else:
        y = prompt_logits
    print(json.dumps(dict(prompt_tokens=len(ids),next=int(y.argmax()),seconds=time.monotonic()-start)),flush=True)
    for i in range(args.generate):
        t = time.monotonic()
        token = int(y.argmax())
        generated.append(token)
        y = model.step(token)
        if not np.isfinite(y).all():
            raise ValueError("nonfinite logits")
        print(json.dumps(dict(position=len(ids)+i,token=token,next=int(y.argmax()),seconds=time.monotonic()-t)),flush=True)
        if logits_file:
            y.tofile(logits_file)
    if logits_file:
        logits_file.close()
    if tokenizer is not None:
        print(json.dumps({"completion":tokenizer.decode(generated)},ensure_ascii=False))
