"""Resident Flash Next decode graph for the 48-layer UD-Q2_K_XL."""
import ctypes as C
import sys
import os
import mmap
from concurrent.futures import ThreadPoolExecutor
import weakref
import numpy as np


class FlashGraph:
    repack = False  # The draft graph uses the original layout.

    def __init__(self, m, build):
        self.w = w = m.w
        if ((m.layers,m.streams,m.key_heads,m.value_heads,m.state_dim,m.interval,
             m.top_experts,m.ple_layers,m.heads,m.head_dim,m.kv_heads,m.index_heads,m.index_dim)
                != (48,4,16,48,128,4,10,(1,),24,256,2,4,128) or abs(m.eps-1e-6)>1e-12):
            raise ValueError("Unsupported Flash Next graph geometry")
        lib = w.lib
        ptr = C.c_void_p
        lib.fn_graph_buffer.argtypes = [ptr,C.c_size_t,C.POINTER(ptr),C.c_bool]
        lib.fn_graph_buffer.restype = C.c_uint64
        lib.fn_graph_run.argtypes = [ptr,C.c_size_t]
        self.repack = os.getenv("SHIFTER_FN_REPACK")=="1"
        if self.repack:
            lib.fn_repack.argtypes = [ptr,C.c_uint32,C.c_uint32,C.c_uint32]
            lib.fn_repack.restype = None
        if lib.fn_graph_init(str(build).encode()):
            raise RuntimeError("Cannot initialize Flash Next Vulkan graph")
        self.owner = lambda: None
        self.ops, self.segments, self.states = [], [], {}
        self.res, self.host = self.buffer(10240)
        self.scratch, self.view = self.buffer(256*1024)
        if (m.budget,m.rotation,m.theta,m.pool_size)!=(2048,64,10000000.,4):
            raise ValueError("Unsupported short attention geometry")
        self.short_limit = m.budget
        # Limit the resident KV cache when sharing memory on a smaller APU.
        # The QSA index covers 65,536 complete four-token blocks.
        self.gpu_limit = m.budget
        if os.getenv("SHIFTER_FN_PROMPT","1")=="1":
            cap = int(os.getenv("SHIFTER_FN_GPU_LIMIT","32768"))
            if not m.budget <= cap <= min(m.context_limit,262144) or cap%4:
                raise ValueError("Invalid Flash Next GPU context limit")
            self.gpu_limit = cap
        self.freqs = m.theta**(-np.arange(32,dtype=np.float64)/32.)
        self.position,self.params = self.buffer(65)
        self.short_cache = {}
        self.short_start = None
        self.batch_ops = {}
        self.batch_dev, self.batch_host = self.buffer(96*32768)
        # Fetch disjoint ranges directly into coherent Vulkan buffers. Avoid
        # walking 43 GiB of file-backed pages on the single Python thread.
        with ThreadPoolExecutor(max_workers=4) as self.loader:
            self.plan()
        self.output_pending = False
        self.output_ops = None
        self.output_plans = {}
        if os.getenv("SHIFTER_FN_FUSED_HEAD")=="1":
            self._plan_output()
        self.prompt = None
        if os.getenv("SHIFTER_FN_PROMPT","1")=="1":
            from flash_prompt import PromptGraph
            self.prompt = PromptGraph(self)
        ple = w.desc["per_layer_token_embd.weight"]
        if hasattr(mmap,"MADV_RANDOM"):
            w.parts[ple["part"]].data.madvise(mmap.MADV_RANDOM)

    def plan(self):
        for layer in range(48):
            self.prefix = f"blk.{layer}."
            if layer == 1:
                self.cut("ple")
            self.mix("hc_attn")
            if (layer+1)%4:
                self.gdn()
            else:
                self.attention()
            self.emit(3,80,self.res,self.scatter,self.y)
            self.sync()
            self.mix("hc_ffn")
            self.moe()
            if layer%8 == 7:
                print(f"Flash Next resident layers: {layer+1}/48",file=sys.stderr,flush=True)
        self.cut("done")
        self.sparse_segments = []
        self.short_segments = []
        self.length_ops = []
        self.ops = []
        for ops,kind,p in self.segments:
            self.ops.extend(ops.tolist())
            if kind=="attention":
                self.short_attention(p)
            else:
                plan = np.array(self.ops,dtype=np.uint64)
                self.sparse_segments.append((plan,kind,p))
                # Short attention only needs raw indexer K. Q is consumed
                # by the sparse scorer after the first 2048 tokens.
                plan = plan[~((plan[:,0]==12) & (plan[:,5]==self.slot(9)) &
                              (plan[:,6]==2560) & (plan[:,7]==512))]
                self.short_segments.append((plan,kind,p))
                self.length_ops.append(np.flatnonzero(plan[:,0]==15))
                self.ops = []

    def short_attention(self,p):
        self.prefix = p
        cache,kv = self.buffer(self.gpu_limit*512)
        # Retain unpooled keys only until their four-token block closes.
        # The 8192-slot ring also fits a full 4096-token tile plus its tail.
        raw_limit = min(self.gpu_limit,8192)
        raw,idx = self.buffer(raw_limit*128)
        self.short_cache[p] = kv.view(np.float16).reshape(self.gpu_limit,2,2,256),idx.reshape(raw_limit,128)
        q,k,v,_,ik,rot,scores = map(self.slot,range(6,13))
        self.sync()
        self.emit(14,26,self.position,q,k,self.fp("attn_q_norm.weight",256),
                  self.fp("attn_k_norm.weight",256),cache,v,rot,raw,ik)
        self.sync()
        self.emit(15,0,self.position,cache,rot,scores)
        self.sync()
        self.emit(16,24,self.position,scores,cache,q,rot)
        self.sync()

    def buffer(self,n):
        addr = C.c_void_p()
        dev = self.w.lib.fn_graph_buffer(None,4*n,C.byref(addr),False)
        if not dev:
            raise MemoryError("Flash Next GPU workspace")
        return dev, np.ctypeslib.as_array((C.c_float*n).from_address(addr.value))

    def weight(self,name,shape,expert=False):
        name = self.prefix+name
        desc = self.w.desc[name]
        if tuple(desc["shape"]) != shape:
            raise ValueError(f"{name}: expected {shape}, got {desc['shape']}")
        rows = int(np.prod(shape[1:]))
        typ,ptr,k = self.w.address(name,0,rows)
        size = self.w.lib.ggml_row_size(typ,k)*rows
        mapped = C.c_void_p()
        addr = self.w.lib.fn_graph_buffer(ptr,size,C.byref(mapped),expert)
        if not addr:
            raise MemoryError(name)
        if not expert and self.repack and typ in (8,14):
            self.w.lib.fn_repack(ptr,typ,k,rows)
        if expert:
            fd = self.w.parts[desc["part"]].file.fileno()
            def load(start):
                count = min(8<<20,size-start)
                dst = memoryview((C.c_ubyte*count).from_address(mapped.value+start)).cast("B")
                while dst:
                    got = os.preadv(fd,[dst],desc["offset"]+start)
                    if not got:
                        raise EOFError(name)
                    dst = dst[got:]
                    start += got
            list(self.loader.map(load,range(0,size,8<<20)))
        return typ,addr,size

    def fp(self,name,*shape):
        typ,addr,_ = self.weight(name,shape)
        if typ != 0:
            raise ValueError(name)
        return addr

    def emit(self,op,groups,*args):
        self.ops.append([op,groups,*args,*([0]*(12-len(args)))])

    def sync(self):
        self.emit(10,0)

    def cut(self,kind):
        self.segments.append((np.array(self.ops,dtype=np.uint64),kind,self.prefix))
        self.ops = []

    def dense(self,name,x,y,k,n):
        typ,addr,_ = self.weight(name+".weight",(k,n) if n>1 else (k,))
        if typ not in (0,8,14,20,30,42):
            raise ValueError(name)
        self.emit(12,(n+3)//4,typ,addr,x,y,k,n)

    def slot(self,i):
        return self.scratch+65536*i

    def mix(self,name,inject=True):
        norm,lo,gate,self.scatter,self.x,self.y = map(self.slot,range(6))
        self.emit(0,4,self.res,self.fp(name+"_norm.weight",10240),norm)
        self.sync()
        self.dense(name+"_down",norm,lo,10240,320)
        if inject:
            self.dense(name+"_inject",norm,self.scatter,10240,4)
        self.sync()
        # The final HC head needs only the SiLU result. Its unused scatter
        # output is confined to the same scratch slot as in a normal mixer.
        self.emit(1,3,lo,self.scatter)
        self.sync()
        self.dense(name+"_up",lo,gate,320,10240)
        self.sync()
        self.emit(2,20,norm,gate,self.x)
        self.sync()

    def _plan_output(self):
        # Use the exact tile boundaries of fn_dense so prefill and verification
        # share the resident head. Only one token's logits need extra storage.
        width,rows = self.w.desc["output.weight"]["shape"]
        typ,ptr,_ = self.w.address("output.weight",0,rows)
        if width!=2560 or typ not in (0,8,14,20,30,42):
            return
        stride = self.w.lib.ggml_row_size(typ,width)
        tile = (16<<20)//stride
        saved = self.prefix,self.ops
        self.prefix,self.ops = "",[]
        try:
            self.mix("output_hc",inject=False)
            out,self.output_logits = self.buffer(rows)
            for i in range(0,rows,tile):
                n = min(tile,rows-i)
                addr = self.w.lib.fn_graph_buffer(ptr+i*stride,n*stride,None,False)
                if not addr:
                    # Preserve the streaming projection path under memory pressure.
                    return
                if self.repack:
                    self.w.lib.fn_repack(ptr+i*stride,typ,width,n)
                self.emit(12,(n+3)//4,typ,addr,self.x,out+i*4,width,n)
            self.output_ops = np.array(self.ops,dtype=np.uint64)
        finally:
            self.prefix,self.ops = saved

    def with_output(self,ops,res):
        # Decode and one-token sparse prefill have different residual buffers.
        # Keep their normal plans intact for headless and batched calls.
        cached = self.output_plans.get(res)
        if cached is None or cached[0] is not ops:
            fused = np.concatenate((ops,self.output_ops))
            fused[len(ops),2] = res  # First appended op is HC norm.
            dynamic = np.flatnonzero((ops[:,0]==15) | (ops[:,0]==23))
            self.output_plans[res] = (ops,fused,dynamic)
        else:
            _,fused,dynamic = cached
            fused[dynamic,1] = ops[dynamic,1]
        self.output_pending = False
        return fused

    def gdn(self):
        q,a,b,z,v = map(self.slot,range(6,11))
        ring,r = self.buffer(30720)
        state,s = self.buffer(48*128*128)
        self.states[self.prefix] = r.reshape(3,-1),s.reshape(48,128,128).transpose(0,2,1)
        self.dense("attn_qkv",self.x,q,2560,10240)
        self.dense("ssm_alpha",self.x,a,2560,48)
        self.dense("ssm_beta",self.x,b,2560,48)
        self.dense("attn_gate",self.x,z,2560,6144)
        self.sync()
        self.emit(4,80,ring,self.fp("ssm_conv1d.weight",4,10240),q)
        self.sync()
        self.emit(5,32,q)
        self.sync()
        self.emit(6,1536,state,q,a,self.fp("ssm_dt.bias",48),self.fp("ssm_a",48),b,v)
        self.sync()
        self.emit(7,48,v,self.fp("ssm_norm.weight",128),z)
        self.sync()
        saved,self.ops = self.ops,[]
        self.emit(17,80,ring,self.fp("ssm_conv1d.weight",4,10240),self.batch_dev,0)
        self.sync()
        self.emit(18,0,self.batch_dev)
        self.sync()
        self.emit(19,1536,state,self.batch_dev,self.fp("ssm_dt.bias",48),self.fp("ssm_a",48),0)
        self.sync()
        self.emit(20,0,self.batch_dev,self.fp("ssm_norm.weight",128))
        self.batch_ops[self.prefix] = np.array(self.ops,dtype=np.uint64)
        self.ops = saved
        self.dense("ssm_out",v,self.y,6144,2560)
        self.sync()

    def attention(self):
        self.attn_shapes = (12288,512,512,512,128)
        for i,(name,n) in enumerate(zip(("attn_q","attn_k","attn_v","indexer.q_proj","indexer.k_proj"),self.attn_shapes)):
            self.dense(name,self.x,self.slot(6+i),2560,n)
        self.cut("attention")
        self.dense("attn_output",self.slot(11),self.y,6144,2560)
        self.sync()

    def moe(self):
        router,gate,up,sg,shared,prob,jobs,act,out = map(self.slot,range(6,15))
        self.dense("ffn_gate_inp",self.x,router,2560,512)
        self.dense("ffn_gate_shexp",self.x,gate,2560,640)
        self.dense("ffn_up_shexp",self.x,up,2560,640)
        self.dense("ffn_gate_inp_shexp",self.x,sg,2560,1)
        mats = []
        for part,k,n in (("gate",2560,640),("up",2560,640),("down",640,2560)):
            typ,addr,size = self.weight("ffn_"+part+"_exps.weight",(k,n,512),True)
            if typ not in (6,8,14,16,18,20,22,42):
                raise ValueError(part)
            mats.append((typ,addr,size//512,k,n))
        self.sync()
        self.emit(8,1,router,prob,jobs,*(m[1] for m in mats),*(m[2] for m in mats),self.x,act,out)
        self.emit(11,5,gate,up,640)
        self.sync()
        self.dense("ffn_down_shexp",gate,shared,640,2560)
        for j,(typ,addr,size,k,n) in enumerate(mats):
            if j==2:
                self.sync()
                self.emit(11,50,act,act+25600,6400)
                self.sync()
            self.emit(13,n//4,typ,jobs+j*240,k,n)
        self.sync()
        self.emit(9,20,sg,shared,prob,out,self.res,self.scatter)
        self.sync()

    def flush_attention(self,m):
        if self.short_start is None:
            return
        start,end = self.short_start,len(m.history)
        for p,(kv,raw) in self.short_cache.items():
            if p not in m.cache:
                m.cache[p] = np.empty((m.context_limit,2,2,256),np.float16)
            m.cache[p][start:end] = kv[start:end]
            if p not in m.pools:
                m.pools[p] = (np.empty((4,128),np.float16),np.empty((m.context_limit//4,128),np.float16))
            pending,pooled = m.pools[p]
            if end>self.short_limit:
                pooled[:end//4] = self.prompt.pool[p][1][:end//4]
            else:
                self.pool_history(m,p,pooled,end)
            k = end%4
            if k:
                first = (end-k)%len(raw)
                pending[:k] = raw[first:first+k]
        self.short_start = None

    def pool_history(self,m,p,pooled,end):
        raw = self.short_cache[p][1]
        first,tail = divmod(self.short_start or 0,4)
        complete = end//4
        if first:
            pooled[:first] = m.pools[p][1][:first]
        if tail:
            raw[4*first:4*first+tail] = m.pools[p][0][:tail]
        if complete==first:
            return
        mean = raw[4*first:4*complete].astype(np.float16).reshape(-1,4,128).mean(axis=1,dtype=np.float32)
        y = m.norm(mean,p+"indexer.k_norm.weight")
        angles = np.arange(first,complete)[:,None]*4*self.freqs
        a,b = y[:,:32],y[:,32:64]
        c,s = np.cos(angles),np.sin(angles)
        a[:],b[:] = a*c-b*s,a*s+b*c
        pooled[first:complete] = y

    def release(self):
        m = self.owner()
        if getattr(self.prompt,"pending",0):
            if m is None:
                self.prompt.pending = 0
            else:
                self.prompt.drain()
        if m is not None:
            self.flush_attention(m)
            for p,(ring,state) in self.states.items():
                m.rings[p] = ring.copy()
                m.state[p] = state.copy()
        self.owner = lambda: None
        self.short_start = None

    offsets = (0,10240,10288,10336,16480)

    def recurrent_batch(self,p,inputs):
        n = len(inputs[0])
        if not 1 <= n <= 96:
            raise ValueError("Invalid recurrent tile")
        host = self.batch_host.reshape(96,-1)[:n]
        for offset,values in zip(self.offsets,inputs):
            host[:,offset:offset+values.shape[1]] = values
        ops = self.batch_ops[p]
        ops[0,5] = ops[4,6] = n
        ops[2,1],ops[6,1] = 32*n,48*n
        if self.w.lib.fn_graph_run(ops.ctypes.data,len(ops)):
            raise RuntimeError("Recurrent prefill failed")
        return host[:,16480:16480+6144]

    def attach(self,m):
        if getattr(m,"_failed_verify",False):
            raise RuntimeError("Cannot reuse a failed verification state")
        if self.owner() is not m:
            self.release()
            for p,(ring,state) in self.states.items():
                ring[:] = m.rings.get(p,0)
                state[:] = m.state.get(p,0)
            self.owner = weakref.ref(m)

    def step(self,m,token,head):
        self.attach(m)
        if getattr(self.prompt,"pending",0):
            self.prompt.drain()
        fused = head and self.output_ops is not None
        if self.short_limit<=len(m.history)<self.gpu_limit:
            self.output_pending = fused
            try:
                res = self.prompt.prefill(m,[token])
                # Only use logits when the prompt planner appended the head.
                fused = fused and not self.output_pending
            finally:
                self.output_pending = False
            if fused:
                return self.output_logits.copy()
            if head:
                x,_ = m.mix("output_hc",res[0],False)
                return self.w.project("output.weight",x)
            return
        res = self.host.reshape(4,2560)
        res[:] = self.w.token_rows([token])
        pos = len(m.history)
        segments = self.segments
        if pos<self.short_limit:
            if self.short_start is None:
                if pos:
                    for p,(kv,_) in self.short_cache.items():
                        kv[:pos] = m.cache[p][:pos]
                self.short_start = pos
            self.params[0] = pos
            self.params[1:33] = np.cos(self.freqs*pos)
            self.params[33:] = np.sin(self.freqs*pos)
            segments = self.short_segments
            for (ops,_,_),indices in zip(segments,self.length_ops):
                ops[indices,1] = 6*(pos+1)
        else:
            self.flush_attention(m)
        for ops,kind,p in segments:
            if fused and kind=="done":
                ops = self.with_output(ops,self.res)
            if self.w.lib.fn_graph_run(ops.ctypes.data,len(ops)):
                raise RuntimeError("Flash Next Vulkan graph failed")
            if kind=="attention":
                args = [self.view[i*16384:i*16384+n] for i,n in enumerate(self.attn_shapes,6)]
                y = m.attention_state(p,*args,len(m.history))
                self.view[11*16384:11*16384+6144] = y
            elif kind=="ple":
                emb = m.ple_embedding(token,m.history)
                key,val = self.w.parallel(p,("ple_key","ple_value"),emb[None,:])
                res[:] = m.ple(p,res,key[0],val[0])
        if pos<self.short_limit and hasattr(m,"draft_tail"):
            m.draft_tail[pos%len(m.draft_tail)] = res
        m.history.append(token)
        if fused:
            # A caller may retain this token's logits in a prefix snapshot.
            return self.output_logits.copy()
        if head:
            x,_ = m.mix("output_hc",res,False)
            return self.w.project("output.weight",x)
