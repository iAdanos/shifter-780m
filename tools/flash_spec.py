"""Single-sequence MTP. Only the target may authorize a token."""
from bisect import bisect
from time import perf_counter
import numpy as np


def copy_head_row(row,tiles,i):
    # Own the snapshot before commit or the next tile reuses GPU memory.
    offset = 0
    for tile in tiles:
        view = tile[i]
        row[offset:offset+view.size].reshape(view.shape)[:] = view
        offset += view.size


class Speculator:
    def __init__(self, draft, model, streams):
        self.fused_commits = 0
        self.draft = draft
        self.model = model
        self.prompt = model.w.graph.prompt
        if not 0 < len(streams) <= min(len(model.history),draft.context_limit):
            raise ValueError("Draft initialization requires a prompt suffix")
        self.offset = len(model.history)-len(streams)
        self.hidden = streams[-1].copy()
        t = perf_counter()
        draft.seed(streams[:-1], model.history[self.offset+1:], 0)
        self.seed_s = perf_counter()-t
        self.draft_s = self.verify_s = self.commit_s = 0.
        self.tiles = [0]*9
        self.tried = self.matched = self.streak = 0
        self.wide = self.skipped = self.pairs = self.rebases = 0
        self.tested = 0
        self.attempts = self.pruned = 0
        self.policy = self.lookup = None
        self.copied = 0
        self.first_misses = self.shortened = self.saved_logits = self.gpu_heads = 0

    def renew(self, width, force=False):
        # The target keeps full history. Only the single-layer draft uses
        # a dense suffix, rebased before crossing its own QSA boundary.
        m, d = self.model, self.draft
        end = len(m.history)
        if not force and end-self.offset+width <= d.context_limit:
            return
        n = min(len(m.draft_tail),end,d.context_limit-width)
        if n<1:
            raise ValueError("Draft cache too small for verifier")
        self.offset = end-n
        streams = m.draft_tail[np.arange(self.offset,end)%len(m.draft_tail)]
        self.hidden = streams[-1].copy()
        t = perf_counter()
        d.seed(streams[:-1], m.history[self.offset+1:], 0)
        self.seed_s += perf_counter()-t
        self.rebases += 1

    def advance(self, pending, width=4, sample=None, threshold=0, probabilistic=False, last_only=False,
                retain_last=None):
        begin = perf_counter()
        m, d = self.model, self.draft
        base = len(m.history)-self.offset
        if not 2 <= width <= min(8,self.prompt.limit,d.context_limit-base):
            raise ValueError("Invalid speculative batch")
        proposed = [pending]
        prev = self.hidden
        policy = self.policy
        online = policy.online if policy and sample is None and not probabilistic else None
        if online:
            online.enter(base+self.offset)
        initial_attempts = self.attempts
        reliable = True
        qs, observed = [], []
        reach, expected = 1., 1.
        # A long literal continuation can bypass all proposal projections.
        # The target verifies it with the same rollback as a neural proposal.
        copied = self.lookup.find(m.history,pending,width) if self.lookup else []
        if copied:
            if online:
                copied = copied[:online.lookup_width(len(copied)+1)-1]
            proposed.extend(copied)
            width = len(proposed)
            probabilistic = False
        for i in range(0 if copied else width-1):
            # extend() is monotone in p. If even a certain next match
            # could not pay for a larger tile, skip the entire draft graph.
            if policy and i and not policy.extend(i+1,width,reach,expected,1.):
                self.pruned += 1
                width = i+1
                break
            self.attempts += 1
            prev, token = d.advance(prev, proposed[-1], base-1+i)
            if policy:
                # Only prune later greedy proposals. Token zero seeds the
                # pending position and sampling must retain its original draws.
                if i and sample is None and not probabilistic and d.confidence < policy.greedy_floor:
                    width = i+1
                    break
                bucket, p = policy.estimate(i,d.confidence)
                if not policy.extend(i+1,width,reach,expected,p):
                    width = i+1
                    if i:
                        break
                observed.append(bucket)
                reach *= p
                expected += reach
            if i==0 and (width==1 or (not policy and d.confidence<threshold)):
                # The draft KV for this pending token is already valid.
                self.streak = 0
                self.skipped += 1
                started = perf_counter()
                self.draft_s += started-begin
                row = m.step(pending)
                g = m.w.graph
                host = g.host if len(m.history)<=g.short_limit else self.prompt.host[:10240]
                self.hidden = host.reshape(4,2560).copy()
                self.tokens = [int(row.argmax()) if sample is None else sample(row)]
                if policy and not probabilistic:
                    policy.update(observed, int(token==self.tokens[0]))
                if online:
                    online.observe(base+self.offset,1,1,started-begin,perf_counter()-started)
                return row[None,:]
            reliable = reliable and d.confidence>=0.85
            # Each decision retains all draws it has inspected. Otherwise a
            # length selected using future proposals could bias sampling.
            if probabilistic:
                token, q = sample.propose(d.logits,d.d2t)
                qs.append(q)
            proposed.append(token)
            if not policy and i==2 and width==8 and not reliable:
                width=4
                break

        start = perf_counter()
        self.draft_s += start-begin
        self.tiles[width] += 1
        m.w.graph.attach(m)
        if getattr(self.prompt,"pending",0):
            self.fused_commits += 1
        if sample is None and not probabilistic and getattr(self.prompt,"probe_tiles",0):
            res = self.prompt.prefill(m,proposed,verify=True,greedy=True)
            self.gpu_heads += getattr(self.prompt,"gpu_head",False)
            self.saved_logits += self.prompt.saved_logits
            self.shortened += self.prompt.live < width
        else:
            res = self.prompt.prefill(m,proposed,verify=True)
        tiles = getattr(self.prompt,"verified_tiles",None)
        winners = getattr(self.prompt,"winners",None) if sample is None and not probabilistic else None
        if winners is not None:
            # GPU acceptance includes the correction row. A streaming caller
            # only snapshots the final distribution of an uninterrupted tile.
            self.tokens = winners
            used = len(winners)
            logits = [None]*used
            # A greedy caller can often continue directly from the correction
            # ID. Copy a row before commit only if its cache may need it.
            if not last_only or retain_last is None or retain_last(winners):
                for i in range(used-1 if last_only else 0,used):
                    row = np.empty(sum(t.shape[1]*t.shape[2] for t in tiles),tiles[0].dtype)
                    copy_head_row(row,tiles,i)
                    logits[i] = row
            if not last_only:
                logits = np.stack(logits)
        else:
            if tiles is not None:
                logits = np.empty((getattr(self.prompt,"live",width),sum(t.shape[1]*t.shape[2] for t in tiles)),tiles[0].dtype)
            else:
                hidden,_ = m.mix_prompt("output_hc",res,False)
                logits = m.w.batch("output.weight",hidden)
            self.tokens = []
            for used,row in enumerate(logits,1):
                if tiles is not None:
                    copy_head_row(row,tiles,used-1)
                # Sample only along the verified branch. A mismatch emits the
                # target sample, consuming no RNG draws for rejected positions.
                if probabilistic and used<width:
                    token = sample.verify(row,proposed[used],qs[used-1])
                else:
                    token = int(row.argmax()) if sample is None else sample(row)
                self.tokens.append(token)
                if used==width or token!=proposed[used]:
                    break
        if used < width and self.tokens[-1] == proposed[used]:
            raise RuntimeError("Truncated verifier without a mismatch")
        self.first_misses += used==1
        checked = perf_counter()
        self.verify_s += checked-start
        if getattr(self.prompt,"control",0):
            self.prompt.commit(m,used,defer=True)
        else:
            self.prompt.commit(m,used)
        self.hidden = res[used-1].copy()
        if hasattr(m,"draft_tail"):
            pos = np.arange(base,base+used)+self.offset
            m.draft_tail[pos%len(m.draft_tail)] = res[:used]
        # Refresh the draft KV from accepted *target* states. All rejected
        # positions will be overwritten, including on an immediate miss.
        committed = perf_counter()
        self.commit_s += committed-checked
        if copied:
            # There was no draft step for pending. Include its KV too.
            states = np.concatenate((prev[None],res[:used-1]))
            d.seed(states, proposed[:used], base-1)
            self.copied += used-1
            if not (online and used==width==2):
                self.lookup.feedback(used)
        else:
            d.seed(res[:used-1], proposed[1:used], base)
        finished = perf_counter()
        self.seed_s += finished-committed
        if online:
            online.outcome(width,used,bool(copied))
            if not copied:
                online.observe(base+self.offset,width,self.attempts-initial_attempts,start-begin,finished-start)
        self.streak = self.streak+1 if used==width else 0
        self.wide += width==8
        self.pairs += width==2
        # Only the first mismatch is evidence. The untested suffix still
        # counts as draft work in the public acceptance metric.
        tested = min(used,width-1)
        self.tested += tested
        if policy:
            policy.update(observed[:tested], used-1)
        self.tried += width-1
        self.matched += used-1
        return logits[:used]

    def timings(self):
        return dict(mtp_seed_ms=1000*self.seed_s, mtp_draft_ms=1000*self.draft_s,
                    mtp_verify_ms=1000*self.verify_s, mtp_commit_ms=1000*self.commit_s,
                    mtp_fused_commits_n=self.fused_commits,
                    mtp_first_miss_n=self.first_misses, mtp_head_pruned_n=self.shortened,
                    mtp_head_saved_logits=self.saved_logits, mtp_gpu_head_n=self.gpu_heads,
                    mtp_tested_n=self.tested, mtp_skipped_n=self.skipped,
                    mtp_attempts_n=self.attempts, mtp_pruned_n=self.pruned,
                    mtp_copied_n=self.copied, mtp_rebases=self.rebases,
                    **(self.policy.online.timings() if self.policy and self.policy.online else {}),
                    **{f"mtp_batch_{k}_n":n for k,n in enumerate(self.tiles) if n})


class RoundCosts:
    """Request-local cost of greedy neural verification, in ms.

    Only completed rounds count. A shared scale absorbs clock changes without
    sensor reads. Residuals are per width, shrunk toward the original table;
    no observation of a wide tile is attributed to its early accepted prefix.
    """
    def __init__(self, verify, proposal, mode):
        self.mode = mode
        self.prior = verify
        self.step = proposal
        self.scale = None
        self.residual = [1.] * len(verify)
        self.samples = self.disagreements = self.outliers = self.resets = 0
        self.in_zone = 0
        self.zone = None
        self.slow = 0
        self.model = None
        self.depth = [[0,0] for _ in verify]
        self.literal = [[0,0] for _ in verify]

    def outcome(self, width, used, copied):
        # Conditional probabilities only count positions that the verifier
        # actually reached. A lookup never trains the neural proposal model.
        data = self.literal if copied else self.depth
        # A completely matched short lookup gives no evidence about the
        # next position. Forget stale misses so it can regrow naturally.
        if copied and width==used:
            for i in range(width,len(data)):
                data[i][0] *= .75
                data[i][1] *= .75
        for i in range(1,min(used,width-1)+1):
            slot = data[i]
            if slot[1] >= 32:
                slot[0] *= .5
                slot[1] *= .5
            slot[0] += int(i<used)
            slot[1] += 1

    def lookup_width(self, goal):
        # The literal path pays no proposal projections. Prefer the original
        # longest suffix until enough observed continuations support a cut.
        if self.literal[1][1] < 4 or self.in_zone < 4:
            return goal
        reach = expected = 1.
        best, score = goal, 0.
        for k in range(2,goal+1):
            hit,n = self.literal[k-1]
            reach *= (hit+4.5)/(n+5)
            expected += reach
            benefit = expected / (self.model[k]-(k-1)*self.step)
            if benefit >= score:
                best,score=k,benefit
        self.disagreements += int(best!=goal)
        return best if self.mode=="1" else goal

    def enter(self, context):
        # Check before proposing, even for consecutive literal continuations.
        zone = max(1, context >> 12).bit_length()
        if self.zone != zone:
            self.residual = [1.] * len(self.prior)
            self.resets += int(self.zone is not None)
            self.zone = zone
            self.in_zone = 0
            self.scale = None
            self.slow = 0
            self.model = None

    def observe(self, context, width, attempts, draft, target):
        # Exclude literal matches, prefill, rebases, and partial/cancelled work.
        if not attempts or not (0 < draft < 2 and 0 < target < 3):
            self.outliers += 1
            return
        self.enter(context)
        ratio = 1000*target / self.prior[width]
        if self.scale is None:
            self.scale = ratio
        change = ratio / self.scale
        direction = 1 if change > 1.30 else -1 if change < .76 else 0
        self.slow = (self.slow + direction if self.slow * direction > 0 else direction)
        if abs(self.slow) >= 3:
            # Persistent clock changes deserve a new scale, not a permanent
            # penalty on the width that happened to be first after the change.
            self.resets += 1
            self.scale, self.slow = ratio, 0
            self.in_zone = 0
            self.residual = [1.] * len(self.prior)
            change = 1.
        elif not .55 <= change <= 1.85:
            self.outliers += 1
            return
        # Do not let a transient move the reference while detecting a
        # sustained change. A different width alone may have caused it.
        if not self.slow:
            self.scale += .19 * (ratio - self.scale)
            err = max(.80,min(1.20,ratio / self.scale))
            self.residual[width] += .23 * (err - self.residual[width])
        # Include the last, declined proposal in per-projection accounting.
        per_step = 1000*draft/attempts
        self.step += .20*(max(.5*self.step,min(2*self.step,per_step))-self.step)
        prev = 0.
        cost = [0.]
        for k in range(1,len(self.prior)):
            # An unseen width inherits the current scale. Preserve monotonic
            # costs even with a small sample of unusually cheap early exits.
            prev = max(prev, self.scale*self.prior[k]*self.residual[k])
            cost.append(prev + max(0,k-1)*self.step)
        self.model = cost
        self.samples += 1
        self.in_zone += 1

    def timings(self):
        return dict(mtp_cost_samples_n=self.samples, mtp_cost_outliers_n=self.outliers,
                    mtp_cost_changes_n=self.disagreements, mtp_cost_resets_n=self.resets)


class DraftPolicy:
    """Compare expected accepted tokens per unit cost at the tile boundaries."""
    def __init__(self, full, probabilistic=False, greedy_floor=0., cost_mode="0"):
        if not 0. <= greedy_floor <= 1.:
            raise ValueError("Invalid greedy draft confidence floor")
        self.greedy_floor = greedy_floor
        # Relative cycle costs, including draft and recurrent-state replay.
        # Full-vocabulary proposals read an extra 474 MiB per draft step.
        # Median verifier ms on 780M, including the output head and GDN
        # commit. Width 1 is a normal target step without speculative state.
        verify = (0,80,101,116,123,141,153,170,180)
        proposal = 12. if full else 5.4
        self.cost = tuple(v+max(0,k-1)*proposal for k,v in enumerate(verify))
        if cost_mode not in ("0", "1", "shadow"):
            raise ValueError("Invalid MTP cost mode")
        self.online = RoundCosts(verify,proposal,cost_mode) if cost_mode!="0" and not probabilistic else None
        prior = (.52,.67,.80,.91,.98) if probabilistic else (.23,.53,.76,.92,.986)
        self.hits = [12*p for p in prior]*2
        self.total = [12]*len(self.hits)

    def estimate(self, index, confidence):
        bucket = 5*int(index>0)+bisect((.25,.5,.75,.93),confidence)
        return bucket, self.hits[bucket]/self.total[bucket]

    def extend(self, width, goal, reach, expected, p):
        original = self._extend(self.cost,width,goal,reach,expected,p)
        online = self.online
        if not online or online.in_zone < 4:
            return original
        new = self._extend(online.model,width,goal,reach,expected,p,online.depth)
        online.disagreements += int(new != original)
        return new if online.mode=="1" else original

    @staticmethod
    def _extend(cost, width, goal, reach, expected, p, depth=None):
        # The next proposal has just been evaluated but not sampled. Compare
        # all remaining tile sizes: cheap jumps to 4/8 can amortize a slower
        # intermediate width. The prior for unseen positions is conservative.
        gain = 0.
        for k in range(width+1,goal+1):
            reach *= p
            gain += reach
            if (expected+gain)*cost[width] > expected*cost[k]:
                return True
            p = .74+.16*reach
            if depth and k < goal:
                hits,total = depth[k]
                p = (12*p+hits)/(12+total)
        return False

    def update(self, buckets, matched):
        for i,k in enumerate(buckets):
            if self.total[k] >= 48:
                self.total[k] *= .5
                self.hits[k] *= .5
            self.hits[k] += i<matched
            self.total[k] += 1


class SuffixDraft:
    """Bounded, request-local prompt lookup. Never predict from rejected IDs."""
    def __init__(self):
        self.data = bytearray()
        self.cooldown = 0

    def find(self, history, pending, limit):
        if self.cooldown:
            self.cooldown -= 1
            return []
        if limit<4 or len(history)<11:
            return []
        n = len(self.data)//4
        self.data.extend(np.asarray(history[n:]+[pending],dtype="<u4").tobytes())
        # pending is always committed, even on immediate rejection. Repeated
        # patterns may overlap the search suffix, e.g. a periodic list.
        match = self.data.rfind(self.data[-48:],0,len(self.data)-4)
        if match<0 or match%4:
            return []
        i = match//4+12
        k = limit-1
        run = history[i:i+k]
        if len(run)<k:
            run = run+[pending]
        return (run*((k+len(run)-1)//len(run)))[:k]

    def feedback(self, used):
        if used<=2:
            self.cooldown = 8
