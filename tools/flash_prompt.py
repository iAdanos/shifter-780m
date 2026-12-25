"""Plan a token tile using the same weights and recurrent state as decode."""
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
import os
import numpy as np


def head_views(host, tiles, batch):
    """Group adjacent equal-width vocabulary tiles as [token, tile, column]."""
    views = []
    i = 0
    while i < len(tiles):
        start, size = tiles[i]
        j = i+1
        while j < len(tiles) and tiles[j][1]==size:
            j += 1
        end = start+(j-i)*size
        views.append(host[batch*start:batch*end].reshape(j-i,batch,size).swapaxes(0,1))
        i = j
    return views


def live_rows(pilot, tokens):
    """Prove a greedy mismatch from a subset of the vocabulary.

    pilot[t, tile, column] spans a contiguous prefix of the vocabulary.
    A higher score here suffices to rule out the proposed ID, even though
    the eventual winning token can be in a later tile. Keep the mismatch
    row itself for the full argmax. A tie need not trigger the fast path.
    """
    size = pilot.shape[2]
    for i, token in enumerate(tokens[1:]):
        if 0 <= token < pilot.shape[1]*size:
            score = pilot[i,token//size,token%size]
            if pilot[i].max() > score:
                return i+1
    return len(tokens)


class PromptGraph:
    pending = bank = control = 0
    log_floats = 8*(2048+6144+48)

    def __init__(self, graph):
        self.replay_enabled = os.getenv("SHIFTER_FN_REPLAY") == "1"
        self.graph = g = graph
        self.limit = min(4096,max(1,int(os.getenv("SHIFTER_FN_TILE","512"))))
        self.lib = g.w.lib
        self.lib.fn_prompt.argtypes = [C.c_void_p,C.c_size_t,C.c_uint32]
        self.lib.fn_tiled.argtypes = [C.c_bool]
        self.lib.fn_tiled(os.getenv("SHIFTER_FN_TILED","1")=="1")
        self.res,self.host = g.buffer(self.limit*10240)
        self.position,self.params = g.buffer(self.limit*65)
        # Scores span slots 12..15, routed output spans 14..15. Avoid a
        # single multi-GiB mapping when widening the token dimension.
        self.mapping = {}
        for first in range(0,16,4):
            addr,_ = g.buffer(self.limit*16384*4)
            self.mapping.update({g.slot(first+i):addr+65536*i*self.limit for i in range(4)})
        self.mapping.update({g.res:self.res,g.position:self.position})
        self.rot,table = g.buffer(g.gpu_limit*64)
        angles = np.arange(g.gpu_limit)[:,None]*g.freqs
        self.rot_host = table = table.reshape(-1,64)
        table[:,:32],table[:,32:] = np.cos(angles),np.sin(angles)
        self.pool = {}
        self.norms = {}
        for name in g.short_cache:
            dev,data = g.buffer(g.gpu_limit//4*64)
            self.pool[name] = dev,data.view(np.float16).reshape(-1,128)
            g.prefix = name
            self.norms[name] = (g.fp("indexer.q_norm.weight",128),g.fp("indexer.k_norm.weight",128))
        # Reuse a 128 MiB score buffer across independent query slices.
        self.slice_size = 512
        self.dots,_ = g.buffer(65536*min(self.limit,self.slice_size))
        self.keep,_ = g.buffer(512*self.limit)
        self.last = None
        self.saved = {}
        self.plans = {}
        self.verified_tiles = self.head = None
        self.head_views = {}
        self.probe_tiles = 0
        self.device_head = None
        if g.output_ops is not None and os.getenv("SHIFTER_FN_VERIFY_HEAD") == "1":
            # Each retained output tile produces [batch, rows]. Keep its
            # original layout until the last dispatch completes.
            self.head, self.head_host = g.buffer(8*g.w.desc["output.weight"]["shape"][1])
            self.head_tiles = []
            offset = 0
            projections = []
            for op,_,typ,addr,x,y,k,n,*_ in g.output_ops.tolist():
                if op==12 and x==g.x:
                    projections.append((addr,typ,k,n))
                    self.head_tiles.append((offset,n))
                    offset += n
            if offset != g.w.desc["output.weight"]["shape"][1]:
                raise ValueError("Incomplete verification output plan")
            probe = int(os.getenv("SHIFTER_FN_EARLY_HEAD","0"))
            if 0 < probe < len(self.head_tiles) and hasattr(self.lib,"fn_packed_tile"):
                check = self.lib.fn_packed_tile
                check.argtypes = [C.c_uint64,C.c_uint32,C.c_uint32,C.c_uint32]
                # All tiles must use the same dot product at every width.
                if all(check(addr,typ,k,n) for op,_,typ,addr,x,y,k,n,*_ in g.output_ops.tolist()
                       if op==12 and x==g.x):
                    self.probe_tiles = probe
                    if os.getenv("SHIFTER_FN_GPU_HEAD") == "1":
                        self._prepare_device_head(g,projections,offset)
        if os.getenv("SHIFTER_FN_FUSE_COMMIT") == "1":
            if not getattr(self.lib,"fn_commit_ready",lambda:False)():
                raise RuntimeError("Rebuild Flash Next with deferred GDN support")
            self.control, mapped = g.buffer(2)
            self.control_host = mapped.view(np.uint32)
        self.readers = ThreadPoolExecutor(max_workers=8)

    def _prepare_device_head(self,g,tiles,vocab):
        # The indirect tail shares a single packed format and row stride.
        # Irregular or streaming plans retain the regular verifier.
        _,typ,cols,rows = tiles[0]
        if (typ not in (8,14) or cols%512 or not 0<rows<=16384 or
                any(t!=typ or k!=cols or n!=min(rows,vocab-i*rows)
                    for i,(_,t,k,n) in enumerate(tiles))):
            return
        if not hasattr(self.lib,"fn_head_address"):
            raise RuntimeError("Rebuild Flash Next with GPU verifier support")
        resolve = self.lib.fn_head_address
        resolve.argtypes = [C.c_uint64,C.c_uint32,C.c_uint32,C.c_uint32]
        resolve.restype = C.c_uint64
        addresses = [resolve(*tile) for tile in tiles]
        if not all(addresses):
            return
        table,mapped = g.buffer(2*len(tiles))
        mapped.view(np.uint64)[:] = addresses
        control,mapped = g.buffer(18+8*256)
        self.head_control = mapped.view(np.uint32)
        self.device_head = (table,control,cols,vocab,rows,typ)

    def _device_plan(self,ops,tokens):
        count = self.probe_tiles
        cut = len(ops)-len(self.head_tiles)+count
        # The original plan also serves stochastic requests. Copy the
        # current sparse grid and position fields without modifying it.
        plan = ops[:cut+1].copy()
        table,control,cols,vocab,rows,typ = self.device_head
        plan[-1] = (26,1,table,ops[cut,4],self.head,control,cols,vocab,rows,typ,0,0,0,0)
        self.head_control[:len(tokens)+1] = [len(tokens),count,*tokens[1:]]
        return plan

    def checkpoints(self):
        # Save the small convolution rings, but only the rank-one GDN
        # updates, never a full 108 MiB state for each speculative token.
        if self.saved:
            return
        for p,(ring,state) in self.graph.states.items():
            r,rview = self.graph.buffer(7*ring.size)
            s,_ = self.graph.buffer(self.log_floats*(2 if self.control else 1))
            self.saved[p] = (r,s,rview.reshape(7,*ring.shape))

    def drain(self):
        if not self.pending:
            return
        replay = self.replay
        if self.bank:
            replay = replay.copy()
            replay[:,3] += self.log_floats*4
        replay[:,4] = self.pending
        self.pending = 0
        try:
            if self.lib.fn_prompt(replay.ctypes.data,len(replay),1):
                raise RuntimeError("Vulkan GDN commit failed")
        except BaseException:
            self.invalidate(self.graph.owner())
            raise

    def invalidate(self,model):
        self.pending = 0
        self.graph.owner = lambda: None
        self.graph.short_start = None
        if model is not None:
            model._failed_verify = True

    def commit(self,model,accepted,defer=False):
        if not self.last[2] or not 1<=accepted<=self.last[0]:
            raise ValueError("Invalid pending verifier state")
        self.pending = accepted
        if not (defer and self.control):
            self.drain()
        if accepted==self.last[0]:
            return
        # KV is append-only. The next tile overwrites any rejected suffix.
        del model.history[accepted-self.last[0]:]
        for p,(ring,state) in self.graph.states.items():
            ring[:] = self.saved[p][2][accepted-1]
        for p,window in self.ple_states.items():
            model.rings[p][:] = window[accepted:accepted+9]

    def plan(self,batch,sparse,verify):
        g = self.graph
        segments = []
        replay = []
        ops = []
        def emit(op,groups,*args):
            ops.append([op,groups,*args,*([0]*(12-len(args)))])
        def cut(kind,p):
            arr = np.array(ops,dtype=np.uint64)
            segments.append((arr,np.flatnonzero(arr[:,0]==15),kind,p))
            ops.clear()
        layers = 0
        for records,kind,p in (g.sparse_segments if sparse else g.short_segments):
            for i,(op,groups,*a) in enumerate(records.tolist()):
                # Only patch exact base addresses. Job-table offsets and
                # gated activation offsets below depend on the batch size.
                a = [self.mapping.get(x,x) for x in a]
                if op==4:
                    emit(17,80,*a[:3],batch,self.saved[f"blk.{layers}."][0] if verify else 0)
                elif op==5:
                    emit(18,32*batch,a[0])
                elif op==6:
                    state,q,alpha,bias,decay,beta,y = a[:7]
                    log = self.saved[f"blk.{layers}."][1] if verify else 0
                    emit(19,1536,state,q,bias,decay,batch,alpha,beta,y,log,self.control if verify else 0)
                    if verify:
                        replay.append([25,1536,state,log]+[0]*10)
                elif op==7:
                    emit(20,48*batch,*a[:3])
                elif op==8:
                    emit(8,1,*a)
                    emit(10,0)
                    types = [int(x[2]) for x in records[i+1:i+11] if x[0]==13]
                    assert len(types)==3
                    supported = [(16,18,22),(16,18,22),(6,20,42)]
                    mask = sum(1<<(16+j) for j,t in enumerate(types) if t in supported[j])
                    if mask == 7<<16:
                        mask |= 1<<19
                    emit(21,1,a[2],mask+batch*10,0,*a[3:])
                elif op==14 and sparse:
                    emit(op,groups,*a)
                    name = f"blk.{layers}."
                    args = (self.position,a[8],self.pool[name][0],self.mapping[g.slot(9)],
                            *self.norms[name],self.rot,self.dots,self.keep)
                    emit(10,0)
                    emit(22,5,*args)
                    for start in range(0,batch,self.slice_size):
                        q = list(args)
                        q[0] += start*65*4
                        q[3] += start*512*4
                        q[8] += start*512*4
                        for tag in (23,24):
                            emit(10,0)
                            emit(tag,1,*q,min(self.slice_size,batch-start))
                elif op in (15,16) and sparse:
                    a[4 if op==15 else 5]=self.keep
                    emit(op,groups,*a)
                elif op==11:
                    if a[2]==6400:
                        a[1] = a[0]+25600*batch
                    emit(11,groups*batch,a[0],a[1],a[2]*batch)
                elif op==13:
                    job = (int(records[i,3])-g.slot(12))//240
                    assert job in (0,1,2)
                    emit(13,groups,a[0],job,a[2],a[3])
                else:
                    emit(op,groups,*a)
                if op==9:
                    layers += 1
                    # Bound individual submissions on a power-limited APU.
                    # The next layer reads the same resident residual.
                    if batch>8 and layers%(2 if batch>2048 else 4)==0 and layers<48:
                        emit(10,0)
                        cut("continue",p)
            if verify and kind=="done" and self.head is not None:
                # Append the HC mixer and the vocabulary tiles in the same
                # submission. Only the tile outputs need batch-sized offsets.
                offset = 0
                for op,groups,*args in g.output_ops.tolist():
                    if op==12 and args[2]==g.x:
                        args[3] = self.head+4*batch*offset
                        offset += args[5]
                    emit(op,groups,*(self.mapping.get(x,x) for x in args))
            cut(kind,p)
        if verify:
            self.replay = np.array(replay,dtype=np.uint64)
        self.segments = segments
        self.last = (batch,sparse,verify)

    def prefill(self,model,tokens,verify=False,greedy=False):
        if not (verify and self.control):
            return self._prefill(model,tokens,verify,greedy)
        try:
            return self._prefill(model,tokens,verify,greedy)
        except BaseException:
            # A failed layered submission may already have consumed part
            # of the preceding log. Discard the owner, never replay it twice.
            self.invalidate(model)
            raise

    def _prefill(self,model,tokens,verify,greedy):
        g = self.graph
        n = len(tokens)
        base = len(model.history)
        if not (1<=n<=self.limit and base+n<=g.gpu_limit):
            raise ValueError("Invalid GPU prompt length")
        if base<g.short_limit<base+n:
            raise ValueError("Split the prompt at the sparse attention boundary")
        if g.short_start is None:
            if base:
                for p,(kv,_) in g.short_cache.items():
                    kv[:base] = model.cache[p][:base]
                    if base>=g.short_limit:
                        self.pool[p][1][:base//4] = model.pools[p][1][:base//4]
                    k = base%4
                    if k:
                        raw = g.short_cache[p][1]
                        first = (base-k)%len(raw)
                        raw[first:first+k] = model.pools[p][0][:k]
            g.short_start = base
        elif base==g.short_limit:
            for p,(_,pooled) in self.pool.items():
                g.pool_history(model,p,pooled,base)
        sparse = base>=g.short_limit
        if verify:
            if n>8:
                raise ValueError("Verification supports up to eight tokens")
            self.checkpoints()
            self.ple_states = {}
        key = (n,sparse,verify)
        if key in self.plans:
            self.segments,self.last = self.plans[key],key
        elif key!=self.last:
            self.plan(*key)
            if n<=8:
                self.plans[key] = self.segments
        # The 320M-row n-gram table is demand paged. Fault disjoint
        # slices concurrently while the first transformer layer runs.
        reads = []
        if n>=128:
            # Each worker decodes directly into a disjoint row range. Keep
            # this allocation local until every future has completed.
            emb = np.empty((n,16*model._ple_table[2]),np.float32)
            history = model.history[-2:] + list(tokens)
            shift = min(base,2)
            step = (n+7)//8
            for i in range(0,n,step):
                prev = history[max(0,shift+i-2):shift+i]
                reads.append(self.readers.submit(model._ple_embeddings,tokens[i:i+step],prev,emb[i:i+step]))
        elif 1<n<16:
            # A verifier tile shares both predecessors. Fetch its n-grams
            # while layer zero runs, before committing any speculative state.
            reads.append(self.readers.submit(model._ple_embeddings, list(tokens), model.history[-2:]))
        pos = np.arange(base,base+n)
        params = self.params[:n*65].reshape(n,65)
        params[:,0] = pos
        params[:,1:] = self.rot_host[base:base+n]
        res = self.host[:n*10240].reshape(n,4,2560)
        res[:] = g.w.token_rows(tokens)[:,None,:]
        if verify and self.control:
            # One coherent control block keeps cached command buffers valid
            # across different accept lengths, widths and alternating logs.
            self.bank ^= 1
            self.control_host[:] = self.pending,self.bank
            self.pending = 0
        else:
            self.drain()
        self.live = n
        self.saved_logits = 0
        self.gpu_head = False
        self.winners = None
        for ops,idx,kind,p in self.segments:
            ops[idx,1] = 6*min(base+n,2051)
            if sparse:
                # Every scorer bounds-checks against the mapped position.
                # Round a small verifier grid up to the next 256 tokens so
                # successive verification rounds can share command buffers.
                grid = (base+n+15)//16
                if n <= 8 and self.replay_enabled:
                    grid = (grid+15) & ~15
                ops[ops[:,0]==23,1] = grid
            if kind=="done" and g.output_pending:
                ops = g.with_output(ops,self.res)
            tail = None
            if (verify and greedy and kind=="done" and self.head is not None
                    and 0 < self.probe_tiles < len(self.head_tiles) and n >= 2):
                count = self.probe_tiles
                size = self.head_tiles[0][1]
                end = size*count
                if self.device_head is not None and n<=8:
                    ops = self._device_plan(ops,tokens)
                    self.gpu_head = True
                elif any(0 <= t < end for t in tokens[1:]):
                    # Leave the HC mixer and a few full vocabulary tiles in
                    # the original graph. Other tiles have independent
                    # destinations and share the same resident HC output.
                    cut = len(ops)-len(self.head_tiles)+count
                    tail, ops = ops[cut:], ops[:cut]
            if self.lib.fn_prompt(ops.ctypes.data,len(ops),n):
                raise RuntimeError("Vulkan prefill failed")
            if self.gpu_head:
                self.live = int(self.head_control[0])
                if not 1 <= self.live <= n:
                    raise RuntimeError("Invalid GPU verifier width")
                used = int(self.head_control[9])
                if not 1 <= used <= self.live:
                    raise RuntimeError("Invalid GPU acceptance count")
                self.winners = self.head_control[10:10+used].tolist()
                self.saved_logits = (n-self.live)*(self.device_head[3]-end)
            elif tail is not None:
                pilot = self.head_host[:n*end].reshape(count,n,size).swapaxes(0,1)
                self.live = live_rows(pilot,tokens)
                # The destination of each tile still has the original stride.
                # Only its first live rows will ever be sampled or committed.
                if self.lib.fn_prompt(tail.ctypes.data,len(tail),self.live):
                    raise RuntimeError("Vulkan verifier head failed")
                self.saved_logits = (n-self.live)*(self.head_tiles[-1][0]+self.head_tiles[-1][1]-end)
            if kind=="ple":
                if n>=16 and not verify:
                    for read in reads:
                        read.result()
                    model.ple_batch(p,res,tokens,emb if reads else None,pool=self.readers)
                    continue
                emb = reads[0].result() if reads else model._ple_embeddings(tokens,model.history)
                # At most 15 rows here, within the 128-row workspace.
                keys,values = g.w.parallel(p,("ple_key","ple_value"),emb)
                if verify:
                    self.ple_states[p+"ple"] = model.ple_verify(p,res,keys,values)
                else:
                    for i,(key,value) in enumerate(zip(keys,values)):
                        res[i] = model.ple(p,res[i],key,value)
        self.verified_tiles = None
        if verify and self.head is not None:
            # The output head always uses equal-size tiles plus a possible
            # short tail. Views remain valid until the next GPU submission.
            if n not in self.head_views:
                self.head_views[n] = head_views(self.head_host,self.head_tiles,n)
            self.verified_tiles = self.head_views[n]
        if not verify and hasattr(model,"draft_tail"):
            last = min(len(model.draft_tail),n)
            model.draft_tail[pos[-last:]%len(model.draft_tail)] = res[-last:]
        model.history.extend(tokens)
        return res
