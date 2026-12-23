"""Continuous-time Step 2b model, fixed-lattice queries, and frozen evaluation."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from . import level1, level1b, s200 as S, s200b as B


DT = S.DT
H = .5
KAPPA = 1.02
POWER = .5
KNOTS = 49
SAMPLES = 32
PURPOSE = 200
WORKERS = 3
MEMORY_BYTES = 8_000_000_000
DISK_BYTES = 150_000_000
TIME_LIMIT = 9_000
TICKS = 12
STAGES = (24, 51, 102, 150, 200)
F_NAMES = S.LINEAGES
LAGS = (1, 5, 12)
BRANCHES = ("E","P4","MS","D")
SPEC = Path("docs/plans/2026-12-23-200-cell-step2b-dispatch-v2-GPT-Sol-claude.md")
MERGES = (Path("docs/reviews/2026-12-23-200-cell-step2b-dispatch-review-merge-claude.md"),
          Path("docs/reviews/2026-12-23-200-cell-step2b-discussion-merge-claude.md"))
GATES = {
    "continuous": {"same_labels": True, "reverse": .10, "large_move": .005,
                   "flash_E": .02, "division_median_um": .5},
    "ingression": {"E_num":122,"P4_num":109,"E_mean_min":2.78,"P4_mean_min":4.17,
                   "sd_ratio":[.65,1.50],"late_F_increase":.02,"stage_F_diff":.05},
    "shape_action": {"legal":127,"lag5":[.90,1.10],"fragmentation":.01,
                     "volume_failure":.01,"lost":0},
}
PILOT = (("g0",0,(24,102,200)),("Sample04",0,(51,150,200)),
         ("g1",1,(24,150)),("g2",2,(51,200)))
WORKER_DEADLINE = float("inf")


def stop_watch():
    if monotonic()>=WORKER_DEADLINE:
        raise S.Stop("2.5-hour execution limit reached")


def archive(path,obj,**kwargs):
    S.json_write(path,S.jsonify(obj),**kwargs)


def lock_payload(root,step1,step2a,dataset):
    old = B.verify_lock(root,step1,step2a,dataset)
    first = B.read_json(step1/"replay.json")
    code = list(S.code_paths())+[Path(x) for x in (
        "src/embryo4d/mainline/s200b.py","scripts/run_s200_step2a.py","tests/test_mainline_s200b.py",
        "src/embryo4d/mainline/s200c.py","scripts/run_s200_step2b.py","tests/test_mainline_s200c.py")]
    raw = {}
    # B's lock already verifies the >=24 to 200+12 window. Add the earlier donor frames.
    for e in S.EMBRYOS:
        frames = B.list_segcell_files(dataset,e)
        for f in range(first[e]["frame_zero"],first[e]["stage_frames"]["24"]):
            p = frames[f]
            raw[str(p.relative_to(dataset))] = S.digest(p)
    return {
        "step2a_lock_sha256":old,
        "earlier_outputs":{
            base.name:{str(p.relative_to(base)):S.digest(p) for p in sorted(base.rglob("*")) if p.is_file()}
            for base in (step1,step2a)},
        "early_donor_segmentation_sha256":raw,
        "code_sha256":{str(p):S.digest(root/p) for p in code},
        "protocol_sha256":{str(p):S.digest(root/p) for p in (SPEC,*MERGES)},
        "folds":[dict(training=list(B.fold_ids(f)[0]),held=list(B.fold_ids(f)[1])) for f in range(4)],
        "random":{"seed":S.SEED,"generation_purpose":PURPOSE,"shuffle_purpose":201,"first_draws_per_fold":SAMPLES},
        "clock":{"photo_minutes":DT,"first_split_minutes":DT/2,"unobserved_clock":"infinity",
                 "stage_counts":list(STAGES),"born_inclusive":True,"division_exclusive":True,
                 "invalid_samples":"retained in denominators, no redraw","share_tolerance":1e-10},
        "paths":{"nodes":KNOTS,"field":0,"roots_left":0,"other_left_after_birth_frames":.5,
                 "right_before_split_frames":.5,"nonpositive_span":"midpoint","beyond":"endpoint"},
        "geometry":{"h_um":H,"padding_voxels":5,"kappa":KAPPA,"p":POWER,"alignment_rounds":1,
                    "threads":1,"solver":"s200b.solve, cold, lexical name order",
                    "shape":"linear donor normalized moments, from first visibility; roots from last four-nucleus frame",
                    "missing_shape":"identity","shell":"linear radial profile, log volume and axes; reintegrated",
                    "targets":"shell volume times inherited share, no renormalization",
                    "missing_photo_centroid":"use input centre and keep disappearance failure",
                    "transient":"inherits nearest photographed maternal ancestor offset, no handoff"},
        "replay":"held fold fit, measured own paths and clock, missing splits from fold mean",
        "fine":{"first_legal_each_fold":True,"ticks_per_photo":TICKS,"full_step_ticks":2,
                "half_step_radius_photos":2,"photo_reference_count":51,"division_side_seconds":1,
                "neighbor_division_limit":"half gap to adjacent distinct events and window edges",
                "angle_dot_cutoff":0,"large_step_um":.8,"flash_delta_F":.05,
                "overlap":"dice, raw lattice labels","missing_active_F":"failure, never skipped"},
        "timing":{"window":"first >=24 photo through first >=200 inclusive",
                  "E_primary":.25,"P4_primary":.10,"E_secondary":.10,"P4_secondary":.25,
                  "crossing":"first downward linear crossing among valid photos; record gap; already low counts separately",
                  "prior_rule":.10,"prior_consecutive":3,
                  "late_cell_count_bands":[[102,149],[150,None]],
                  "alternate_sd_ratio":[.75,1.33],
                  "mask":"same-fold held masks at relative photo indices; outside overlap missing"},
        "gates":GATES,"motion_lags":list(LAGS),
        "pilot":[list(x[:2])+[list(x[2])] for x in PILOT],
        "limits":{"workers":WORKERS,"total_processes":WORKERS+1,"bytes":DISK_BYTES,
                  "memory_bytes":MEMORY_BYTES,"seconds":TIME_LIMIT,"animation_bytes":10_000_000},
    }


def verify_lock(root,step1,step2a,out,dataset):
    p = out/"lock.json"
    if not p.is_file():
        raise S.Stop("run lock before any Step 2b computation")
    if B.read_json(p)!=lock_payload(root,step1,step2a,dataset):
        raise S.Stop("Step 2b lock mismatch")
    return S.digest(p)


def tick_time(k):
    return (k//TICKS)*DT if k%TICKS==0 else k*DT/TICKS


def floor_photo(time):
    f = int(np.floor(time/DT))
    if tick_time(f*TICKS)>time:
        f -= 1
    elif tick_time((f+1)*TICKS)<=time:
        f += 1
    return f


def photo_number(time):
    index = int(round(time/DT))
    exact = tick_time(index*TICKS)
    return index if time==exact else None


@dataclass
class Clock:
    birth: np.ndarray
    end: np.ndarray
    stages: dict
    events: dict
    issues: tuple

    def alive(self,t):
        return np.flatnonzero((self.birth<=t)&(t<self.end))


def continuous_clock(tree,marks,unknown,shares):
    """Phase the first split and validate even events between adjacent photographs."""
    raw = np.array(marks,dtype=float,copy=True)
    raw[unknown] = np.inf
    end = np.full(len(raw),np.inf)
    birth = np.full(len(raw),np.inf)
    birth[tree.roots] = 0.
    roots = raw[tree.roots]
    finite_root = np.isfinite(roots)
    if not finite_root.any():
        return Clock(birth,end,{}, {},("no_T",))
    end[tree.roots] = roots-roots[finite_root].min()+DT/2
    issues = []
    for c in tree.order[len(tree.roots):]:
        birth[c] = end[tree.parents[c]]
        end[c] = birth[c]+np.exp(raw[c])
        if np.isfinite(birth[c]) and (not end[c]>birth[c]):
            issues.append("nonpositive_cycle")
    supported = np.sort(end[tree.internal])
    stages = {}
    for k in STAGES:
        i = k-5
        if i<len(supported) and np.isfinite(supported[i]):
            f = int(np.ceil(supported[i]/DT))
            while f>0 and tick_time((f-1)*TICKS)>=supported[i]:
                f -= 1
            while tick_time(f*TICKS)<supported[i]:
                f += 1
            stages[k] = f
    batches = defaultdict(list)
    clock = Clock(birth,end,stages,{},())
    if 200 not in stages:
        issues.append("no_T")
    else:
        stop = tick_time(stages[200]*TICKS)
        terminal = tree.daughters[:,0]<0
        if (terminal&np.isfinite(end)&(end<=stop)).any():
            issues.append("unsupported_split")
        for m in tree.internal:
            if np.isfinite(end[m]) and end[m]<=stop:
                batches[float(end[m])].append(int(m))
        active = set(tree.roots)
        for t in (0.,*sorted(batches)):
            batch = batches.get(t,())
            incoming = {int(x) for p in batch for x in tree.daughters[p]}
            if not set(batch)<=active or incoming&active or len(incoming)!=2*len(batch):
                issues.append("roster_conservation")
            active = (active-set(batch))|incoming
            # Only supported cohorts can satisfy the model roster.
            if set(clock.alive(t))!=active:
                issues.append("roster_conservation")
            sh = shares[sorted(active)]
            if np.any(~np.isfinite(sh)|(sh<=0)) or abs(sh.sum()-1.)>1e-10:
                issues.append("share_conservation")
    clock.events = dict(sorted(batches.items()))
    clock.issues = tuple(dict.fromkeys(issues))
    return clock


@dataclass
class ShellAt:
    profile: np.ndarray
    scale: np.ndarray
    volume: float


def shell_at(template,size,t):
    x = np.clip(t/DT,0,len(template.volume)-1)
    frame = photo_number(t)
    if frame is not None or x>=len(template.volume)-1:
        f = template.at(frame if frame is not None else len(template.volume)-1)
        return ShellAt(template.profiles[f],template.scaling(f,size),float(template.volume[f]*np.exp(size[0])))
    lo = int(x)
    w = x-lo
    profile = (1-w)*template.profiles[lo]+w*template.profiles[lo+1]
    volume = np.exp((1-w)*np.log(template.volume[lo])+w*np.log(template.volume[lo+1])+size[0])
    axes = np.exp((1-w)*np.log(template.axes[lo])+w*np.log(template.axes[lo+1])+size[1:])
    scale = axes*np.cbrt(volume/(axes.prod()*S.radial_volume(profile)))
    return ShellAt(profile,scale,float(volume))


def blend_moment(age,years,values):
    i = int(np.searchsorted(years,age))
    if i==0 or len(years)==1:
        return values[0]
    if i==len(years):
        return values[-1]
    w = (age-years[i-1])/(years[i]-years[i-1])
    q = (1-w)*values[i-1]+w*values[i]
    return q/np.cbrt(np.linalg.det(q))


def fit_donors(moment,root_start,training,held,tree):
    if set(training)&set(held) or len(set(training))!=len(training):
        raise S.Stop("shape donors overlap the holdout")
    names = set(tree.names)
    roots = set(S.ROOTS)
    donors = defaultdict(list)
    for e in training:
        for name,(age,cov) in moment[e].items():
            if name in names:
                correction = root_start[e].get(name,0) if name in roots else 0
                donors[name].append(((age+correction)*DT,cov.astype(float)))
    return dict(donors)


@dataclass
class Case:
    fold: int
    name: str
    index: int
    paths: np.ndarray
    size: np.ndarray
    share: np.ndarray
    clock: Clock


@dataclass
class QueryModel:
    tree: S.Tree
    template: S.Template
    duration: np.ndarray


@dataclass
class Fold:
    model: QueryModel
    donors: dict
    generated: list
    replay: list
    no_clock: tuple


def make_fold(tree,embryos,moments,root_start,fold):
    training,held = B.fold_ids(fold)
    model,unknown = B.fit_arrangement(tree,embryos,training,forbidden=held)
    donors = fit_donors(moments,root_start,training,held,tree)
    paths,_,clocks,sizes,roots,splits = S.draw_components(model,SAMPLES,S.rng_for(fold,PURPOSE))
    shares = S.propagated_shares(tree,roots,splits)
    cases = [Case(fold,f"f{fold}_{i:02d}",i,paths[i],sizes[i],shares[i],
                  continuous_clock(tree,clocks[i],unknown,shares[i])) for i in range(SAMPLES)]
    replay = []
    for e in held:
        data = embryos[e]
        _,_,_,latent = S.encode_truth(data,model.template)
        nodes,_,_ = S.encode_paths(tree,data,latent,model.duration,KNOTS)
        clocks = S.clock_marks(tree,data)
        fallback = ~np.isfinite(clocks)
        frames = np.arange(data.marks[-1]+1)
        v,a = data.shape(frames*DT)
        size = np.r_[np.log(v/model.template.volume[frames]).mean(),
                     np.log(a/model.template.axes[frames]).mean(axis=0)]
        roots,splits = S.true_splits(tree,data)
        roots = np.where(np.isfinite(roots),roots,model.root_share.mean(axis=0))
        splits = np.where(np.isfinite(splits),splits,model.split_share.mean(axis=0))
        share = S.propagated_shares(tree,roots[None],splits[None])[0]
        replay.append(Case(fold,e,-1,nodes,size,share,continuous_clock(tree,clocks,fallback,share)))
    cfg = QueryModel(tree,model.template,model.duration)
    return Fold(cfg,donors,cases,replay,tuple(tree.names[i] for i in np.flatnonzero(unknown)))


@dataclass
class State:
    time: float
    ids: np.ndarray
    path: np.ndarray
    target: np.ndarray
    metrics: np.ndarray
    shell: ShellAt


@dataclass
class SegSummary:
    xyz: np.ndarray
    counts: np.ndarray
    flags: np.ndarray
    exposure: np.ndarray
    passes: tuple


@dataclass
class Result:
    state: State
    centres: np.ndarray
    labels: np.ndarray | None = None
    final: SegSummary | None = None
    before: SegSummary | None = None

    @property
    def positions(self):
        return self.final.xyz if self.final is not None else self.state.path


def short_anchor(t,left,right,divides,duration):
    span = np.where(divides,right-left,duration)
    fraction = np.divide(t-left,span,out=np.zeros_like(left),where=span>0)
    fraction[divides&(span<=0)] = .5
    return np.clip(fraction,0.,1.)


class Query:
    """One fixed lattice per embryo. Cached offsets are pure photo results."""

    def __init__(self,case,fold,solver=B.solve):
        if case.clock.issues:
            raise S.Stop(f"{case.name}: {case.clock.issues}")
        self.case = case
        self.tree = fold.model.tree
        self.template = fold.model.template
        self.duration = fold.model.duration
        self.donors = fold.donors
        self.solver = solver
        self.first = case.clock.stages[24]
        self.last = case.clock.stages[200]
        self.stop = tick_time(self.last*TICKS)
        birth,end = case.clock.birth,case.clock.end
        self.left = birth+DT/2
        self.left[self.tree.roots] = 0.
        self.right = end-DT/2
        self.divides = (end<=self.stop)&(self.tree.daughters[:,0]>=0)
        self.rows = np.arange(len(birth))
        self.rows[self.tree.internal] = np.where(self.divides[self.tree.internal],
            len(birth)+np.arange(len(self.tree.internal)),self.tree.internal)
        self.short_span = self.divides&(self.right<=self.left)
        radius = np.zeros(3)
        for f in range(self.first,self.last+1):
            s = shell_at(self.template,case.size,tick_time(f*TICKS))
            surface = level1.DIRECTIONS*s.profile[...,None]*s.scale*KAPPA
            radius = np.maximum(radius,np.abs(surface).max(axis=(0,1)))
        self.half = np.ceil(radius/H).astype(int)+5
        shape = tuple(2*self.half+1)
        axes = np.indices(shape,dtype=np.float32).reshape(3,-1).T
        self.points = np.ascontiguousarray((axes-self.half)*H,dtype=np.float32)
        self.raw_grid = np.zeros(shape,dtype=np.uint8)
        self.offsets = {}
        self.segments = {}
        self.sorted_ids = np.argsort(self.tree.names)

    def active(self,t):
        clock = self.case.clock
        sort = self.sorted_ids
        return sort[(clock.birth[sort]<=t)&(t<clock.end[sort])]

    def paths_at(self,t,ids,shell):
        u = short_anchor(t,self.left[ids],self.right[ids],self.divides[ids],self.duration[ids])
        latent = S.interpolate_nodes(self.case.paths[self.rows[ids]],u)
        return level1b.from_shell(latent,S.Radial(shell.profile),t)*shell.scale

    def state(self,t):
        s = shell_at(self.template,self.case.size,t)
        ids = self.active(t)
        path = self.paths_at(t,ids,s)
        metrics = []
        for i in ids:
            age = max(0.,t-self.left[i])
            votes = [blend_moment(age,a,m) for a,m in self.donors.get(self.tree.names[i],())]
            metrics.append(B.shape_matrix(votes))
        target = (s.volume/H**3)*self.case.share[ids]
        return State(t,ids,path,target,np.asarray(metrics),s)

    def _domain(self,s):
        direction,length = level1b.unit_direction(self.points/s.scale)
        allowed = length<=KAPPA*level1.radial_at(s.profile,direction)
        box = allowed.reshape(self.raw_grid.shape)
        if any(np.moveaxis(box,a,0)[[0,-1]].any() for a in range(3)):
            raise S.Stop(f"{self.case.name}: allowed cells touched fixed lattice boundary")
        return allowed

    def _partition(self,state,centres,allowed):
        grid = B.WorkGrid(self.raw_grid,-self.half,None,self.points,None,np.zeros(3),None)
        part = self.solver(grid,allowed,centres,state.metrics,state.target,POWER)
        labels = part.label
        if any(np.moveaxis(labels,a,0)[[0,-1]].any() for a in range(3)):
            raise S.Stop(f"{self.case.name}: label touched fixed lattice boundary")
        return part

    def _summarize(self,state,part,*,offset_only=False):
        idx = part.label.ravel()
        n = len(state.ids)
        count = part.actual.copy()
        xyz = np.column_stack([np.bincount(idx,x,minlength=n+1)[1:n+1] for x in self.points.T])
        xyz = np.divide(xyz,count[:,None],out=np.full_like(xyz,np.nan),where=count[:,None]>0)
        if offset_only:
            return xyz
        names = tuple(self.tree.names[i] for i in state.ids)
        fg,closed,shell = S.close_shell(part.label,H)
        f = S.exposure_fractions(part.label,fg,closed,shell,dict(enumerate(names,1)),set(names))
        flags = np.column_stack((B.broken_cells(part.label,n),count==0,
                                np.abs(count-state.target)>B.tolerance(state.target)))
        return SegSummary(xyz,count,flags,np.asarray([f[k] for k in F_NAMES],dtype=float),part.evaluations)

    def _photo_offset(self,f):
        if f not in self.offsets:
            t = tick_time(f*TICKS)
            state = self.state(t)
            part = self._partition(state,state.path,self._domain(state.shell))
            points = self._summarize(state,part,offset_only=True)
            self._store_offset(f,state,points)
        return self.offsets[f]

    def _store_offset(self,f,state,xyz):
        a = np.full((len(self.tree.names),3),np.nan)
        a[state.ids] = np.nan_to_num(xyz-state.path,nan=0.)
        self.offsets[f] = a
        return a

    def _interval(self,f):
        if f in self.segments:
            return self.segments[f]
        o0,o1 = self._photo_offset(f),self._photo_offset(f+1)
        lo,hi = tick_time(f*TICKS),tick_time((f+1)*TICKS)
        has0,has1 = np.isfinite(o0[:,0]),np.isfinite(o1[:,0])
        first,second = o0.copy(),o1.copy()
        transient = ~(has0|has1)&(self.case.clock.birth<hi)&(self.case.clock.end>lo)
        for i in self.tree.order:
            if transient[i]:
                first[i] = second[i] = first[self.tree.parents[i]]
        bridge = {}
        for d,mothers in self.case.clock.events.items():
            if not lo<d<=hi:
                continue
            shell = shell_at(self.template,self.case.size,d)
            u = (d-lo)/(hi-lo)
            for m in mothers:
                if not has0[m]:
                    continue
                kids = self.tree.daughters[m]
                x = self.paths_at(d,np.r_[m,kids],shell)
                xm = x[0]+first[m]
                their_offset = np.where(has1[kids,None],second[kids],first[m])
                weights = self.case.share[kids]/self.case.share[m]
                junction = weights@(x[1:]+their_offset)
                mid = xm+u*(junction-xm)
                bridge[m] = (d,True,mid-xm)
                for kid in kids[has1[kids]]:
                    bridge[int(kid)] = (d,False,mid-junction)
        value = (first,second,has0,has1,transient,bridge,lo,hi)
        self.segments[f] = value
        return value

    def aligned(self,state,f):
        a,b,h0,h1,transient,bridge,lo,hi = self._interval(f)
        t = state.time
        alpha = (t-lo)/(hi-lo)
        ids = state.ids
        on_both = h0[ids]&h1[ids]
        offset = np.where(h0[ids,None],a[ids],b[ids])
        offset[on_both] = (1-alpha)*a[ids[on_both]]+alpha*b[ids[on_both]]
        offset[transient[ids]] = a[ids[transient[ids]]]
        for i,j in enumerate(ids):
            if j in bridge:
                d,mother,c = bridge[j]
                ratio = (t-lo)/(d-lo) if mother else (hi-t)/(hi-d)
                offset[i] += c*ratio
        if not np.isfinite(offset).all():
            raise S.Stop("non-finite temporal alignment offset")
        return state.path+offset

    def __call__(self,t):
        """Return state at any physical time, with cold-start lattice labels in the shape window."""
        f = photo_number(t)
        t = tick_time(f*TICKS) if f is not None else float(t)
        if not 0<=t<=self.stop:
            raise ValueError("time outside the embryo")
        state = self.state(t)
        if t<tick_time(self.first*TICKS):
            return Result(state,state.path)
        stop_watch()
        allowed = self._domain(state.shell)
        before = None
        if f is not None:
            pre = self._partition(state,state.path,allowed)
            before = self._summarize(state,pre)
            offsets = self._store_offset(f,state,before.xyz)
            centres = state.path+offsets[state.ids]
        else:
            centres = self.aligned(state,floor_photo(t))
        final = self._partition(state,centres,allowed)
        return Result(state,centres,final.label,self._summarize(state,final),before)


class Records:
    def __init__(self):
        self.times = []
        self.tags = []
        self.length = []
        self.ids = []
        self.target = []
        self.stats = defaultdict(list)

    def add(self,result,tag):
        st = result.state
        self.times.append(st.time)
        self.tags.append(tag)
        self.length.append(len(st.ids))
        self.ids.append(st.ids.astype(np.uint16))
        self.target.append(st.target.astype(np.float32))
        for r,label in ((result.final,"final"),(result.before,"before")):
            if r is not None:
                for suffix,val in (
                    ("xyz",r.xyz.astype(np.float32)),("count",r.counts.astype(np.int32)),
                    ("flags",r.flags),("F",r.exposure),("passes",r.passes)):
                    self.stats[f"{label}_{suffix}"].append(val)

    def save(self,path):
        values = {k:(np.asarray(v) if k.endswith(("_F","_passes")) else np.concatenate(v))
                  for k,v in self.stats.items()}
        np.savez_compressed(path,time=self.times,tag=self.tags,offset=np.r_[0,np.cumsum(self.length)],
                            ids=np.concatenate(self.ids),target=np.concatenate(self.target),**values)


def photo_case(case,fold,out):
    clock = case.clock
    e = fold.model.tree.names.index("E")
    diagnostics = dict(name=case.name,fold=case.fold,index=case.index,stages=clock.stages,
                       issues=clock.issues,E_split=clock.end[e],short_spans=0)
    start = monotonic()
    if not clock.issues:
        q = Query(case,fold)
        diagnostics["short_spans"] = int(q.short_span.sum())
        diagnostics["unphotographed"] = sum(
            not any(clock.birth[i]<=tick_time(f*TICKS)<clock.end[i]
                    for f in range(q.first,q.last+1))
            for i in np.flatnonzero((clock.birth<q.stop)&(clock.end>tick_time(q.first*TICKS))))
        r = Records()
        for f in range(q.first,q.last+1):
            now = q(tick_time(f*TICKS))
            r.add(now,"photo")
        file = out/f"{case.name}.npz"
        r.save(file)
        diagnostics["sha256"] = S.digest(file)
    diagnostics["seconds"] = monotonic()-start
    return diagnostics


def event_group(tree,clock,left,right):
    codes = 0
    for t,parents in clock.events.items():
        if left<t<=right:
            codes |= 1
            for i in parents:
                if S.lineage_matches(tree.names[i],"E"):
                    codes |= 2
                if S.lineage_matches(tree.names[i],"P4"):
                    codes |= 4
    return codes


def measure_moves(triplet,tree,clock,groups,longest):
    past,prev,now = triplet
    a,b = prev.state,now.state
    kind = event_group(tree,clock,a.time,b.time)
    ids,i,j = np.intersect1d(a.ids,b.ids,return_indices=True)
    x = now.final.xyz[j]-prev.final.xyz[i]
    dist = np.linalg.norm(x,axis=1)
    valid = np.isfinite(dist)
    g = groups[kind]
    g["moves"] += len(dist)
    g["move_missing"] += int((~valid).sum())
    g["big"] += int(np.sum((dist>.8)|~valid))
    for k in np.argsort(np.nan_to_num(dist,nan=-1.))[-10:]:
        if valid[k]:
            p = now.final.xyz[j[k]]
            others = np.delete(now.final.xyz,j[k],axis=0)
            nn = np.linalg.norm(others-p,axis=1)
            nearest = nn[np.isfinite(nn)]
            longest.append({"cell":tree.names[ids[k]],"from_min":a.time,"to_min":b.time,
                            "distance_um":dist[k],"nearest_um":nearest.min() if len(nearest) else None,"group":kind})
    longest.sort(key=lambda r:r["distance_um"],reverse=True)
    del longest[10:]
    for name in ("E","P4"):
        lin = F_NAMES.index(name)
        f1,f2 = (v.final.exposure[lin] for v in (prev,now))
        if np.isfinite(f1)&np.isfinite(f2):
            delta = abs(f2-f1)
            g[name+"_steps"] += 1
            g[name+"_flash"] += int(delta>.05)
            g[name+"_max"] = max(g[name+"_max"],delta)
        elif all(any(S.lineage_matches(tree.names[i],name) for i in r.state.ids) for r in (prev,now)):
            g[name+"_steps"] += 1
            g[name+"_flash"] += 1
            g[name+"_missing"] += 1
    if past is not None:
        _,p,q = np.intersect1d(past.state.ids,ids,return_indices=True)
        y = prev.final.xyz[i[q]]-past.final.xyz[p]
        inner = np.sum(x[q]*y,axis=1)
        group = event_group(tree,clock,past.state.time,b.time)
        g = groups[group]
        g["triples"] += len(inner)
        g["dot_missing"] += int((~np.isfinite(inner)).sum())
        g["reverse"] += int(np.sum((inner<0.)|~np.isfinite(inner)))


def empty_group():
    return dict(moves=0,move_missing=0,big=0,triples=0,dot_missing=0,reverse=0,
                E_steps=0,E_flash=0,E_missing=0,E_max=0.,P4_steps=0,P4_flash=0,
                P4_missing=0,P4_max=0.)


def image_codes(result,q,y):
    a = result.labels
    middle = int(np.clip(np.rint(y/H)+q.half[1],0,a.shape[1]-1))
    sec = a[:,middle,:].T[::-1]
    names = q.tree.names
    lut = np.ones(len(result.state.ids)+1,dtype=np.uint8)
    lut[0] = 0
    for j,i in enumerate(result.state.ids,1):
        for b,k in enumerate(BRANCHES,2):
            if S.lineage_matches(names[i],k):
                lut[j] = b
                break
    colored = lut[sec]
    edge = np.zeros_like(sec,dtype=bool)
    edge[:-1] |= (sec[:-1]!=sec[1:])&(sec[:-1]>0)&(sec[1:]>0)
    edge[:,:-1] |= (sec[:,:-1]!=sec[:,1:])&(sec[:,:-1]>0)&(sec[:,1:]>0)
    colored[edge] = 6
    return colored


PALETTE = [(255,255,255),(188,192,194),(65,141,73),(215,124,70),(91,132,185),
           (161,110,174),(51,55,59),(24,38,50)]


def e_center_y(result,q):
    index = [i for i,c in enumerate(result.state.ids) if S.lineage_matches(q.tree.names[c],"E")]
    counts = result.final.counts[index]
    good = counts>0
    return float(np.average(result.final.xyz[index][good,1],weights=counts[good])) if good.any() else 0.


def animation_image(code,result,title=""):
    from PIL import Image,ImageDraw

    raster = Image.fromarray(code).convert("P")
    raster.putpalette([x for c in PALETTE for x in c]+[0]*(768-3*len(PALETTE)))
    factor = 3
    raster = raster.resize((raster.width*factor,raster.height*factor),Image.Resampling.NEAREST)
    panel = Image.new("P",(raster.width+20,raster.height+39),0)
    panel.putpalette(raster.getpalette())
    panel.paste(raster,(10,27))
    draw = ImageDraw.Draw(panel)
    draw.text((10,8),f"{title}  {result.state.time:6.2f} min  |  {len(result.state.ids):3d} cells",fill=7)
    return panel


def write_animation(frames,file):
    frames[0].save(file,format="GIF",save_all=True,append_images=frames[1:],duration=45,
                   loop=0,disposal=2,optimize=True)


def division_measure(before,after,q,parents,t,eps):
    rows = []
    for m in parents:
        d0 = np.flatnonzero(before.state.ids==m)
        kids = q.tree.daughters[m]
        d1 = np.flatnonzero(np.isin(after.state.ids,kids))
        dice,change,shift = np.nan,np.nan,np.nan
        if len(d0)==1 and len(d1)==2:
            a = before.labels==d0[0]+1
            b = np.isin(after.labels,d1+1)
            counts = after.final.counts[d1]
            orig = int(a.sum())
            if orig>0 and counts.sum()>0 and np.all(counts>0):
                dice = float(2*(a&b).sum()/(orig+counts.sum()))
                change = float(abs(counts.sum()/orig-1.))
                after_center = np.average(after.final.xyz[d1],axis=0,weights=counts)
                shift = float(np.linalg.norm(after_center-before.final.xyz[d0[0]]))
        rows.append(dict(cell=q.tree.names[m],time_min=t,side_seconds=eps*60,overlap_dice=dice,
                         abs_volume_change=change,centroid_shift_um=shift))
    return rows


def fine_case(case,fold,out):
    started = monotonic()
    q = Query(case,fold)
    photo = case.clock.stages[51]
    low = q.first*TICKS
    high = q.last*TICKS
    ticks = range(low,high+1,2)
    window = range(max(low,(photo-2)*TICKS),min(high,(photo+2)*TICKS)+1)
    common = set(ticks)&set(window)
    reference = {}
    groups = defaultdict(empty_group)
    top = []
    records = Records()
    panels,frames = {},[]
    plane = None
    if case.fold==0:
        p51 = q(tick_time(photo*TICKS))
        plane = e_center_y(p51,q)
        del p51
    before,previous = None,None
    chosen_stages = {case.clock.stages[k]*TICKS:k for k in S.STAGES}
    for k in ticks:
        now = q(tick_time(k))
        records.add(now,"step6")
        if k in common:
            reference[k] = (now.state.ids.copy(),now.labels.astype(np.uint16))
        if previous is not None:
            measure_moves((before,previous,now),q.tree,case.clock,groups,top)
        before,previous = previous,now
        if plane is not None:
            frames.append(animation_image(image_codes(now,q,plane),now,case.name))
            if k in chosen_stages:
                stage = chosen_stages[k]
                y = e_center_y(now,q)
                panels[stage] = (image_codes(now,q,y),y,len(now.state.ids))
    shuffled,standalone = [],[]
    order = S.rng_for(case.fold,201).permutation(list(window))
    shuffled_query = Query(case,fold)
    for k in order:
        now = shuffled_query(tick_time(int(k)))
        if k in common:
            a,b = reference[k]
            shuffled.append(bool(np.array_equal(a,now.state.ids) and np.array_equal(b,now.labels)))
        else:
            records.add(now,"step12")
    del shuffled_query
    for k in sorted(common):
        now = Query(case,fold)(tick_time(k))
        a,b = reference[k]
        standalone.append(bool(np.array_equal(a,now.state.ids) and np.array_equal(b,now.labels)))
    del reference
    events = list(case.clock.events)
    start_time = tick_time(low)
    stop_time = tick_time(high)
    division = []
    for j,t in enumerate(events):
        if not start_time<t<stop_time:
            continue
        left = max(start_time,events[j-1] if j else start_time)
        right = min(stop_time,events[j+1] if j+1<len(events) else stop_time)
        eps = min(1/60.,(t-left)/2.,(right-t)/2.)
        before_time,after_time = t-eps,t+eps
        if before_time>=t:
            before_time = np.nextafter(t,-np.inf)
        if after_time>=right or after_time<t:
            after_time = t
        a,b = q(before_time),q(after_time)
        records.add(a,"split_before")
        records.add(b,"split_after")
        division.extend(division_measure(a,b,q,case.clock.events[t],t,eps))
    path = out/f"fine_{case.fold}.npz"
    records.save(path)
    artifacts = {path.name:S.digest(path)}
    if frames:
        gif = out/"section_animation.gif"
        write_animation(frames,gif)
        if gif.stat().st_size>10_000_000:
            raise S.Stop("animation exceeds 10 MB")
        images = out/"section_panels.npz"
        np.savez_compressed(images,**{f"s{k}_{m}":v for k,row in panels.items()
                                      for m,v in zip(("image","LR","cells"),row,strict=True)},
                            half=q.half)
        artifacts.update({x.name:S.digest(x) for x in (gif,images)})
    return dict(fold=case.fold,name=case.name,n_fine=len(ticks),n_half=len(window),
                n_common=len(common),shuffled_same=sum(shuffled),isolated_same=sum(standalone),
                groups=dict(groups),top=top,division=division,artifacts=artifacts,
                seconds=monotonic()-started)


def crossing(time,values,threshold):
    t,f = np.asarray(time,dtype=float),np.asarray(values,dtype=float)
    good = np.isfinite(f)
    t,f = t[good],f[good]
    if not len(t):
        return {"status":"unmeasurable","time_min":None,"gap_min":None}
    if f[0]<=threshold:
        return {"status":"already_low","time_min":None,"gap_min":None}
    hit = np.flatnonzero((f[:-1]>threshold)&(f[1:]<=threshold))
    if not len(hit):
        return {"status":"not_occurred","time_min":None,"gap_min":None}
    i = hit[0]
    gap = t[i+1]-t[i]
    when = t[i]+gap*(f[i]-threshold)/(f[i]-f[i+1])
    return {"status":"occurred","time_min":float(when),"gap_min":float(gap)}


def strict_time(f,ls,split):
    x = f[list(F_NAMES)].to_numpy(dtype=float)
    e = np.where(f.time_min.to_numpy()<split,x[:,0],np.maximum(x[:,1],x[:,2]))
    times = f.frame.to_numpy()
    records = []
    for name, values in (("E",e),("P4",x[:,3])):
        first = S.first_persistent(times,values,.10)
        rebound = []
        if first is not None:
            t = times[times>=first+3]
            v = values[times>=first+3]
            above = t[np.isfinite(v)&(v>.10)]
            rebound = [len(x) for x in np.split(above,np.flatnonzero(np.diff(above)>1)+1) if len(x)>=3]
        records.append(dict(lineage=name,event_frame=first,time_min=None if first is None else first*DT,
                            rebound=bool(rebound),rebound_longest_min=max(rebound,default=0)*DT,
                            rebound_total_min=sum(rebound)*DT,arm=ls))
    return records


def photo_arm(data,which):
    frames = np.rint(data["time"]/DT).astype(int)
    counts = np.diff(data["offset"])
    f = pd.DataFrame(data[f"{which}_F"],columns=F_NAMES)
    f["time_min"],f["frame"],f["cells"] = data["time"],frames,counts
    return f


def lag_values(points,lag):
    delta = points[lag:]-points[:-lag]
    d = np.linalg.norm(delta,axis=-1)
    return S.finite_mean(d)


def dense_points(data,which,names_count):
    stop = data["offset"]
    points = np.full((len(stop)-1,names_count,3),np.nan,dtype=np.float32)
    for i,(a,b) in enumerate(zip(stop[:-1],stop[1:],strict=True)):
        points[i,data["ids"][a:b]] = data[f"{which}_xyz"][a:b]
    return points


def summarize_cross(rows):
    x = np.array([np.nan if r["time_min"] is None else r["time_min"] for r in rows])
    v = x[np.isfinite(x)]
    return dict(total=len(rows),n_timed=len(v),
                occurred=sum(r["status"] in ("occurred","already_low") for r in rows),
                already_low=sum(r["status"]=="already_low" for r in rows),
                not_occurred=sum(r["status"]=="not_occurred" for r in rows),
                unmeasurable=sum(r["status"]=="unmeasurable" for r in rows),
                invalid=sum(r["status"]=="invalid" for r in rows),
                mean_min=float(v.mean()) if len(v) else np.nan,
                sd_min=float(v.std(ddof=1)) if len(v)>1 else np.nan)


def mean_for_folds(arm,field):
    return S.finite_mean([S.finite_mean([x[field] for x in arm if x["fold"]==fold])
                            for fold in range(4)])


def seal_values(f):
    count = f.cells.to_numpy()
    return {"E_102_149":S.finite_mean(f.E[(count>=102)&(count<150)]),
            "E_150_end":S.finite_mean(f.E[count>=150]),"P4_150_end":S.finite_mean(f.P4[count>=150])}


def diagnostic_fine(rows):
    pooled = defaultdict(empty_group)
    per_case = []
    div = []
    top = []
    same = len(rows)==4
    for r in rows:
        same &= r["n_common"]>0 and r["n_common"]==r["shuffled_same"]==r["isolated_same"]
        groups = r["groups"]
        triples = sum(g["triples"] for g in groups.values())
        per_case.append(dict(fold=r["fold"],name=r["name"],n_common=r["n_common"],
                             n_fine=r["n_fine"],n_half=r["n_half"],triples=triples,
                             reverse=sum(g["reverse"] for g in groups.values())/triples if triples else np.nan,
                             groups=groups))
        for k,g in groups.items():
            for key,v in g.items():
                pooled[k][key] = max(pooled[k][key],v) if key.endswith("_max") else pooled[k][key]+v
        div.extend(x|{"case":r["name"],"fold":r["fold"]} for x in r["division"])
        top.extend(x|{"case":r["name"],"fold":r["fold"]} for x in r["top"])
    overall = {k:(max(g[k] for g in pooled.values()) if k.endswith("_max") else
                  sum(g[k] for g in pooled.values())) for k in empty_group()} if pooled else empty_group()
    def distribution(rows,key):
        values = np.asarray([r[key] if r[key] is not None else np.nan for r in rows],dtype=float)
        v = values[np.isfinite(values)]
        return dict(n=len(v),missing=len(values)-len(v),
                    p05=np.quantile(v,.05) if len(v) else np.nan,
                    median=np.median(v) if len(v) else np.nan,
                    p95=np.quantile(v,.95) if len(v) else np.nan,max=v.max() if len(v) else np.nan)
    distribution_by = {k:distribution(div,k) for k in ("overlap_dice","abs_volume_change","centroid_shift_um")}
    g = GATES["continuous"]
    rev = float(np.mean([r["reverse"] for r in per_case])) if per_case else np.nan
    big = overall["big"]/overall["moves"] if overall["moves"] else np.nan
    flash = overall["E_flash"]/overall["E_steps"] if overall["E_steps"] else np.nan
    shift = distribution_by["centroid_shift_um"]["median"]
    checks = {"same_labels":bool(same),"reverse":bool(rev<=g["reverse"]),
              "large_move":bool(big<=g["large_move"]),"flash_E":bool(flash<=g["flash_E"]),
              "division_median_um":bool(shift<=g["division_median_um"] and
                                        not distribution_by["centroid_shift_um"]["missing"])}
    return dict(checks=checks,stats={"reverse":rev,"large_move":big,"flash_E":flash,"division_median_um":shift},
                counts=overall,groups=dict(pooled),per_case=per_case,division=distribution_by,
                top_moves=sorted(top,key=lambda r:r["distance_um"],reverse=True)[:10]),div


def score_all(step1,out,photo_manifest,fine_manifest):
    tree,embryos = S.load_model_inputs(step1)
    replay_clock = B.read_json(step1/"replay.json")
    cell_events = pd.read_csv(step1/"cell_events.csv").query("cell=='E'").set_index("embryo")
    reference = pd.read_csv(step1/"exposure.csv").query("grid_um==.5")
    meta = dict()
    motion = defaultdict(list)
    curves = defaultdict(list)
    crossing_rows = []
    strict_rows = []
    grid_rows = []
    band_rows = []
    tissue_rows = []
    stage_points = defaultdict(list)
    valid = {}
    shape_cells = defaultdict(int)
    photo_reads = defaultdict(dict)
    for embryo in S.EMBRYOS:
        rec = replay_clock[embryo]
        first,last = rec["stage_frames"]["24"],rec["stage_frames"]["200"]
        fg = reference.query("embryo==@embryo and @first<=frame<=@last").copy().sort_values("frame")
        fg["frame"] -= rec["frame_zero"]
        fold = B.fold_for(embryo)
        stages = {k:rec["stage_frames"][str(k)]-rec["frame_zero"] for k in STAGES}
        split = (cell_events.loc[embryo,"division_first_daughter_frame"]-rec["frame_zero"]-.5)*DT
        meta[embryo] = dict(fold=fold,stages=stages,E_split=split)
        p = S.centered_truth(embryos[embryo])[stages[24]:stages[200]+1]
        motion["real"].append(dict(fold=fold,case=embryo,**{f"lag{k}":lag_values(p,k) for k in LAGS}))
        stage_points["real"].append((fold,embryo,p[[stages[k]-stages[24] for k in S.STAGES]]))
        photo_reads["real"][embryo] = fg.set_index("frame")
    for case in photo_manifest:
        name,fold = case["name"],case["fold"]
        prefix = "main" if case["index"]>=0 else "replay"
        valid[name] = not case["issues"]
        meta[name] = dict(fold=fold,stages={int(k):v for k,v in case["stages"].items()},
                          index=case["index"],E_split=case.get("E_split"))
        if case["issues"]:
            for which in (prefix,prefix+"_before"):
                for lin,threshold in (("E",.25),("P4",.10),("E",.10),("P4",.25)):
                    crossing_rows.append(dict(case=name,fold=fold,index=case["index"],arm=which,lineage=lin,
                                              threshold=threshold,status="invalid",time_min=None,gap_min=None))
            continue
        with np.load(out/"photos"/f"{name}.npz") as x:
            if prefix=="main":
                shape_cells["n"] += len(x["ids"])
                flags = x["final_flags"]
                shape_cells["broken"] += int(flags[:,0].sum())
                shape_cells["lost"] += int((flags[:,1]|x["before_flags"][:,1]).sum())
                shape_cells["volume_fail"] += int(flags[:,2].sum())
                shape_cells["before_broken"] += int(x["before_flags"][:,0].sum())
                shape_cells["before_lost"] += int(x["before_flags"][:,1].sum())
                shape_cells["before_volume_fail"] += int(x["before_flags"][:,2].sum())
            for label,arm in (("final",prefix),("before",prefix+"_before")):
                p = dense_points(x,label,len(tree.names))
                frame = photo_arm(x,label)
                # A topology-absent branch can lack F. Missing F with an active
                # branch is instead carried as a failed timing observation.
                tissue = {lin:np.array([S.lineage_matches(c,lin) for c in tree.names]) for lin in ("E","P4")}
                for lin,t in tissue.items():
                    ids = x["ids"]
                    on = np.add.reduceat(t[ids].astype(int),x["offset"][:-1])>0
                    frame[f"{lin}_failed"] = on & frame[lin].isna().to_numpy()
                photo_reads[arm][name] = frame.set_index("frame")
                motion[arm].append(dict(fold=fold,case=name,**{f"lag{k}":lag_values(p,k) for k in LAGS}))
                marks = meta[name]["stages"]
                if arm in ("main","replay"):
                    stage_points[arm].append((fold,name,p[[marks[k]-marks[24] for k in S.STAGES]]))
    for arm, read in photo_reads.items():
        for name,f in read.items():
            info = meta[name]
            fold = info["fold"]
            index = info.get("index",-1)
            tab = f.reset_index()
            curves[arm].append(tab.assign(case=name,fold=fold,arm=arm))
            strict_rows.extend(r|dict(case=name,fold=fold,index=index) for r in
                               strict_time(tab,arm,info["E_split"] if info["E_split"] is not None else np.inf))
            for lin,threshold in (("E",.25),("P4",.10),("E",.10),("P4",.25)):
                c = crossing(f.time_min,f[lin],threshold)
                if f.get(f"{lin}_failed",pd.Series(False,index=f.index)).any():
                    c = {"status":"invalid","time_min":None,"gap_min":None}
                crossing_rows.append(dict(case=name,fold=fold,index=index,arm=arm,lineage=lin,
                                          threshold=threshold,**c))
            band_rows.append(dict(case=name,fold=fold,index=index,arm=arm,**seal_values(f)))
            for k,kframe in info["stages"].items():
                for lin in ("E","P4"):
                    grid_rows.append(dict(case=name,fold=fold,index=index,arm=arm,stage=k,lineage=lin,
                                          F=f.loc[kframe,lin]))
            for lo,hi in ((24,50),(51,101),(102,149),(150,np.inf)):
                cells = f.cells.between(lo,hi)
                tissue_rows.append(dict(case=name,fold=fold,arm=arm,stage_min=lo,
                    **{lin:S.finite_mean(f.loc[cells,lin]) for lin in ("MS","D")}))
    masks = []
    for name,f in photo_reads["main"].items():
        fold = meta[name]["fold"]
        for held in B.fold_ids(fold)[1]:
            chooser = photo_reads["real"][held].reindex(f.index)
            for lin,thr in (("E",.25),("P4",.10)):
                a = f[lin].where(chooser[lin].notna())
                c = crossing(f.time_min,a,thr)
                if f[f"{lin}_failed"].any():
                    c = {"status":"invalid","time_min":None,"gap_min":None}
                masks.append(dict(case=name,held=held,fold=fold,lineage=lin,threshold=thr,**c))

    def rows_for(arm,lin,thr):
        return [x for x in crossing_rows if x["arm"]==arm and x["lineage"]==lin and x["threshold"]==thr]

    key_stats = {arm:{f"{lin}/{thr}":summarize_cross(rows_for(arm,lin,thr)) for lin,thr in
                      (("E",.25),("P4",.10),("E",.10),("P4",.25))}
                 for arm in ("real","main","main_before","replay","replay_before")}
    dual = {}
    sens = {}
    ing_checks = {}
    for lin,thr,d in (("E",.25,"E"),("P4",.10,"P4")):
        key = f"{lin}/{thr}"
        a,b = key_stats["main"][key],key_stats["real"][key]
        ratio = a["sd_min"]/b["sd_min"] if b["sd_min"]>0 else np.nan
        delta = a["mean_min"]-b["mean_min"]
        vals = []
        for held in S.EMBRYOS:
            stat = summarize_cross([r for r in rows_for("real",lin,thr) if r["case"]!=held])
            vals.append(a["sd_min"]/stat["sd_min"] if stat["sd_min"]>0 else np.nan)
        sens[key] = dict(by_omitted=dict(zip(S.EMBRYOS,vals,strict=True)),low=min(vals),high=max(vals))
        g = GATES["ingression"]
        dual[key] = dict(mean_diff=delta,sd_ratio=ratio,narrow_sd_pass=bool(.75<=ratio<=1.33))
        ing_checks[f"{d}_occurrence"] = bool(a["occurred"]>=g[f"{d}_num"])
        ing_checks[f"{d}_means"] = bool(abs(delta)<=g[f"{d}_mean_min"])
        ing_checks[f"{d}_sd"] = bool(g["sd_ratio"][0]<=ratio<=g["sd_ratio"][1])
    bands = {}
    for k in ("E_102_149","E_150_end","P4_150_end"):
        means = {a:S.finite_mean([r[k] for r in band_rows if r["arm"]==a])
                 for a in key_stats}
        diff = means["main"]-means["real"]
        bands[k] = dict(means=means,diff=diff)
        ing_checks[f"late_F_{k}"] = bool(diff<=GATES["ingression"]["late_F_increase"])
    ten_grid = []
    for k in STAGES:
        for lin in ("E","P4"):
            centers = {}
            for arm in key_stats:
                x = [r["F"] for r in grid_rows if r["arm"]==arm and r["stage"]==k and r["lineage"]==lin
                     and np.isfinite(r["F"])]
                centers[arm] = {"mean":S.finite_mean(x),"n":len(x)}
            diff = centers["main"]["mean"]-centers["real"]["mean"]
            passed = bool(abs(diff)<=GATES["ingression"]["stage_F_diff"])
            ten_grid.append(dict(stage=k,lineage=lin,groups=centers,diff=diff,passed=passed))
    ing_checks["ten_stage_F"] = all(r["passed"] for r in ten_grid)
    motion_summary = {}
    for lag in LAGS:
        key = f"lag{lag}"
        mu = {arm:mean_for_folds(rows,key) for arm,rows in motion.items()}
        real = mu["real"]
        motion_summary[key] = {a:{"mean_um":v,"ratio":v/real if real>0 else np.nan} for a,v in mu.items()}
    geometry = {}
    for k in ("main","replay"):
        rr = []
        for fold in range(4):
            training,held = B.fold_ids(fold)
            train = np.stack([S.real_stage_positions(embryos[e]) for e in training])
            true = np.stack([v for f,_,v in stage_points["real"] if f==fold])
            pool = [v for f,_,v in stage_points[k] if f==fold]
            if not pool:
                continue
            sim = np.stack(pool)
            rr.append([S.fold_stage_metrics(train[:,i],true[:,i],sim[:,i]) for i in range(len(S.STAGES))])
        if rr:
            col = lambda key:np.mean([[x[key] for x in r] for r in rr],axis=0)
            geometry[k] = dict(energy=col("energy"),
                               neighbor_sd_ratio=np.sqrt(col("neighbor_variance")/col("real_neighbor_variance")),
                               close_cell=col("overlap_cell"),close_embryo=col("overlap").mean(axis=-1)
                               if len({len(x["overlap"]) for rec in rr for x in rec})==1 else
                               np.mean([[np.mean(s["overlap"]) for s in r] for r in rr],axis=0))
    batch = []
    for fold in range(4):
        for lo,hi in ((0,16),(16,32)):
            per = {lin:summarize_cross([r for r in rows_for("main",lin,thr) if r["fold"]==fold and lo<=r["index"]<hi])
                   for lin,thr in (("E",.25),("P4",.10))}
            batch_legal = sum(valid[r["name"]] for r in photo_manifest if r["fold"]==fold and lo<=r["index"]<hi)
            names = {r["name"] for r in photo_manifest if r["fold"]==fold and lo<=r["index"]<hi}
            batch.append(dict(fold=fold,low=lo,high=hi,legal=batch_legal,timing=per,
                lag5_um=S.finite_mean([m["lag5"] for m in motion["main"] if m["case"] in names]),
                seal={k:S.finite_mean([r[k] for r in band_rows if r["arm"]=="main" and r["case"] in names])
                      for k in bands}))
    legal = sum(valid[c["name"]] for c in photo_manifest if c["index"]>=0)
    nt = shape_cells["n"]
    volume = shape_cells["volume_fail"]/nt if nt else np.nan
    broken = shape_cells["broken"]/nt if nt else np.nan
    lag5 = motion_summary.get("lag5",{}).get("main",{}).get("ratio",np.nan)
    g = GATES["shape_action"]
    shape_checks = dict(legal=legal>=g["legal"],lag5=bool(g["lag5"][0]<=lag5<=g["lag5"][1]),
                        fragmentation=bool(broken<=g["fragmentation"]),
                        volume_failure=bool(volume<=g["volume_failure"]),
                        lost=bool(nt and shape_cells["lost"]==g["lost"]))
    fine,division = diagnostic_fine(fine_manifest)
    checks = dict(continuous=fine["checks"],ingression=ing_checks,shape_action=shape_checks)
    failures = {n:[k for k,v in x.items() if not v] for n,x in checks.items()}
    decision = dict(decision="过" if not any(failures.values()) else "部分",
                    groups={k:{"decision":"部分" if failures[k] else "过","checks":v,"failed":failures[k]}
                            for k,v in checks.items()})
    rb = pd.DataFrame(strict_rows)
    table = pd.concat([p for byarm in curves.values() for p in byarm],ignore_index=True)
    pd.DataFrame(crossing_rows).to_csv(out/"crossing_times.csv",index=False)
    rb.to_csv(out/"formal_timing.csv",index=False)
    pd.DataFrame(masks).to_csv(out/"mask_crossing.csv",index=False)
    pd.DataFrame(division).to_csv(out/"division_diagnostics.csv",index=False)
    pd.DataFrame(tissue_rows).to_csv(out/"MS_D_bands.csv",index=False)
    pd.DataFrame([r|{"arm":name} for name,d in motion.items() for r in d]).to_csv(out/"motion.csv",index=False)
    table.to_csv(out/"photo_exposure.csv",index=False)
    summary = dict(decision=decision,timing=key_stats,timing_checks=dual,leave_real_out=sens,
                   bands=bands,stage_F=ten_grid,motion=motion_summary,geometry=geometry,batches=batch,
                   shape=dict(cells=shape_cells,legal=legal,broken_rate=broken,volume_failure_rate=volume),
                   fine=fine)
    return summary,table


def figures(out,table,names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    stage_file = out/"section_panels.npz"
    if stage_file.exists():
        cmap = ListedColormap([np.asarray(c)/255 for c in PALETTE])
        with np.load(stage_file) as p:
            panels,axes = plt.subplots(2,2,figsize=(8,5.5),layout="constrained")
            half = p["half"]*H
            extent = [-half[0],half[0],-half[2],half[2]]
            for stage,ax in zip(S.STAGES,axes.ravel(),strict=True):
                ax.imshow(p[f"s{stage}_image"],cmap=cmap,vmin=0,vmax=len(PALETTE)-1,extent=extent,
                          interpolation="nearest")
                ax.set_title(f"{p[f's{stage}_cells'].item()} cells · LR {p[f's{stage}_LR'].item():.2f} µm")
                ax.set_xlabel("AP (µm)")
                ax.set_ylabel("DV (µm)")
            panels.suptitle(names[0])
            panels.legend([Patch(color=np.asarray(c)/255) for c in PALETTE[1:6]],
                          ["Other","E","P4","MS","D"],loc="outside upper center",ncol=5,frameon=False)
            panels.savefig(out/"stages_sagittal.png",dpi=175)
            plt.close(panels)
    fig,axes = plt.subplots(2,2,figsize=(10.4,6.3),sharex=True,sharey=True,layout="constrained")
    for j,arm in enumerate(("real","main")):
        d = table[table.arm==arm]
        for i,(name,threshold) in enumerate((("E",.25),("P4",.10))):
            ax = axes[i,j]
            cohorts = (17 if arm=="real" else 128)
            ax.set_title(f"{'Measured' if arm=='real' else 'Generated'} {name} · {d.case.nunique()}/{cohorts} trajectories")
            for _,line in d.groupby("case"):
                ax.plot(line.time_min,line[name],lw=.5,alpha=.22 if arm=="real" else .09,color="#516076")
            mean = d.groupby("frame").agg(time_min=("time_min","first"),F=(name,"mean"))
            ax.plot(mean.time_min,mean.F,lw=2,color="#16667e")
            ax.axhline(threshold,lw=.8,ls="--",color="#ad4550")
            if j==0:
                ax.set_ylabel("External area fraction F")
            if i==1:
                ax.set_xlabel("Minutes after last four-nucleus photo")
    fig.savefig(out/"ingression_F.png",dpi=175)
    plt.close(fig)
