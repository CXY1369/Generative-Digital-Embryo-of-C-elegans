"""Frozen, separate evaluation of 49-knot arrangements and real-position shapes."""

from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
import json

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.optimize import minimize

from embryo4d.io.cshaper import list_segcell_files, read_name_dictionary, read_segcell_labels

from . import level1, level1b, s200 as prior


KNOTS = 49
SPACING = .5
KAPPAS = (1., 1.01, 1.02, 1.03, 1.05)
MAIN_P = .5
LINEAGES = ("E", "Ea", "Ep", "P4", "MS", "D")
STAGES = prior.STAGES
CHECK_STAGES = prior.INGRESS_STAGES
LAGS = (1, 5, 12)
N_WORKERS = 4
MEMORY_MB = 8000
DISK_BYTES = 150_000_000
MAX_SECONDS = 7200
COARSE_EVALS = 150
FULL_EVALS = 60
VOLUME_TOL = .02
VOXEL_TOL = 2
SMALL_FRACTION = .25
BLOCK_LIMIT = .95
SOURCE_NAMES = ("segmented", "interpolated", "training_share")
A_GATES = {k: v for k, v in prior.ARRANGEMENT_GATES.items() if k != "energy_zero_min_folds_if_positive"}
B_GATES = {
    "E_by_102_min": 16, "E_pairs_min": 16, "E_median_abs_frames_max": 2,
    "P4_by_200_mismatch_max": 2, "P4_pairs_min": 14, "P4_median_abs_frames_max": 3,
    "F_mae_max": .05, "F_min_n": 5, "broken_max": .01, "lost_max": 0, "volume_failure_max": .01,
}
SPEC = Path("docs/plans/2026-12-22-200-cell-step2a-dispatch-v2-GPT-Sol-claude.md")
MERGE = Path("docs/reviews/2026-12-22-200-cell-step2a-dispatch-review-merge-claude.md")
PILOT_EMBRYOS = ("Sample04", "Sample08")
DIAGNOSTICS = ("real_filled", "average_filled", "p2")
WORKER_DEADLINE = float("inf")


def time_guard():
    if monotonic() >= WORKER_DEADLINE:
        raise prior.Stop("two-hour runtime limit reached")


def read_json(path):
    return json.loads(path.read_text())


def fold_ids(fold):
    held = prior.EMBRYOS[fold::4]
    return tuple(e for e in prior.EMBRYOS if e not in held), held


def fold_for(embryo):
    return prior.EMBRYOS.index(embryo) % 4


def exposure_window(clock):
    stage = clock["stage_frames"]
    return range(stage["24"], stage["200"]+13)


def lock_payload(root, step1, dataset):
    earlier_lock = prior.verify_lock(root, step1)
    replay = read_json(step1/"replay.json")
    source = [Path("data/derived")/name for name in ("trajectories.csv", "seg_centroids.csv")]
    source += [Path("data/derived/transforms")/f"{e}.json" for e in prior.EMBRYOS]
    code = list(prior.code_paths())
    code += list(map(Path, ("src/embryo4d/mainline/s200b.py", "scripts/run_s200_step2a.py",
                            "tests/test_mainline_s200b.py")))
    raw = {"name_dictionary.csv": prior.digest(dataset/"name_dictionary.csv")}
    for e in prior.EMBRYOS:
        files = list_segcell_files(dataset, e)
        for frame in exposure_window(replay[e]):
            if frame not in files:
                raise prior.Stop(f"{e} frame {frame}: missing locked input label grid")
            path = files[frame]
            raw[str(path.relative_to(dataset))] = prior.digest(path)
    return {
        "step1_lock_sha256": earlier_lock,
        "step1_files": {str(p.relative_to(step1)): prior.digest(p)
                        for p in sorted(step1.rglob("*")) if p.is_file()},
        "code_sha256": {str(p): prior.digest(root/p) for p in code},
        "protocol_sha256": {str(p): prior.digest(root/p) for p in (SPEC, MERGE)},
        "derived_sha256": {str(p): prior.digest(root/p) for p in source},
        "segmentation_sha256": raw,
        "folds": [{"training": list(fold_ids(f)[0]), "held": list(fold_ids(f)[1])} for f in range(4)],
        "seed": prior.SEED, "generation_streams": {"main": 100, "independent": 101},
        "A": {"knots": KNOTS, "lambda": 0, "samples": prior.SAMPLES,
              "copy": "each training embryo once", "lags": list(LAGS), "gates": A_GATES,
              "motion_reference": "uncompressed observations",
              "motion_strata": "initial frame of interval within two frames of the cell birth",
              "dot": "raw consecutive-step inner product and negative frequency"},
        "B": {"grid_um": SPACING, "start_stage": 24, "stop_stage": 200, "tail_frames": 12,
              "roster": "exact nuclear table within window", "position": "step1 on full nuclear life",
              "volume": {"relative_min": SMALL_FRACTION, "endpoints": "nearest valid",
                         "missing": "fold training equal-weight same-name nearest age shares",
                         "scale": "each frame to measured closed and filled shell"},
              "metric": "body covariance plus h^2 I/12, determinant normalized, nearest age each embryo, shrink n/5 then inverse",
              "axes_center": "same-frame measured shell in body coordinates",
              "p": MAIN_P, "kappa": list(KAPPAS), "tuning_stages": list(STAGES),
              "selection_tie_relative": .02, "selection_error": "nested LOO, equal cells within frame, equal stages and embryos",
              "iterations": [COARSE_EVALS,FULL_EVALS], "subsample_stride": 6,
              "solver": "L-BFGS on discrete transport dual, retain minimum maximum error scaled by the cell tolerance, then squared error",
              "volume_tolerance": VOLUME_TOL, "voxel_tolerance": VOXEL_TOL,
              "empty_rule": "all costs > 0 assign exterior",
              "masks": "per embryo-frame-branch true reading missing only",
              "thresholds": list(prior.THRESHOLDS), "persistence": 3, "E_stage_cutoff": "strictly before",
              "P4_stage_cutoff": "through stage inclusive", "F_stages": list(CHECK_STAGES),
              "connected": 6, "largest_component_min": BLOCK_LIMIT,
              "diagnostics": list(DIAGNOSTICS), "gates": B_GATES},
        "pilot": {"embryos": list(PILOT_EMBRYOS), "stages": list(STAGES), "post200": 12, "kappa": 1.02},
        "limits": {"processes": N_WORKERS, "memory_mb": MEMORY_MB, "disk_bytes": DISK_BYTES,
                   "seconds": MAX_SECONDS, "png_bytes": 3_000_000}
    }


def verify_lock(root, step1, out, dataset):
    path = out/"lock.json"
    if not path.is_file():
        raise prior.Stop("run lock first")
    if read_json(path) != lock_payload(root, step1, dataset):
        raise prior.Stop("step2a lock mismatch")
    return prior.digest(path)


def fit_arrangement(tree, embryos, ids, *, forbidden=()):
    if set(ids) & set(forbidden) or len(set(ids)) != len(ids) or len(ids) < 2:
        raise prior.Stop("invalid or overlapping arrangement training set")
    training = [embryos[e] for e in ids]
    template = prior.fit_template(training)
    duration = np.maximum(0., np.max([x.marks[-1]*prior.DT + 10 - np.maximum(x.first, 0)*prior.DT
                                      for x in training], axis=0))
    paths, clocks, sizes, roots, splits, extensions = [], [], [], [], [], {}
    for embryo,data in zip(ids,training,strict=True):
        _, _, _, latent = prior.encode_truth(data, template)
        path, extended, single = prior.encode_paths(tree,data,latent,duration,KNOTS)
        paths.append(path)
        extensions[embryo] = {"minute_end_extensions": extended, "single_frame_paths": single}
        clocks.append(prior.clock_marks(tree,data))
        frames = np.arange(data.marks[-1]+1)
        volume, axes = data.shape(frames*prior.DT)
        sizes.append(np.r_[np.log(volume/template.volume[frames]).mean(),
                           np.log(axes/template.axes[frames]).mean(axis=0)])
        root, split = prior.true_splits(tree,data)
        roots.append(root)
        splits.append(split)
    splits = np.asarray(splits)
    observed = np.isfinite(splits)
    mean_share = prior.measured_mean(splits, axis=0)
    mean_share = np.nan_to_num(mean_share)
    clocks = np.asarray(clocks)
    finite = np.isfinite(clocks)
    default = np.nan_to_num(prior.measured_mean(clocks,axis=0))
    for i,data in enumerate(training):
        unavailable = ~finite[i] & finite.any(axis=0)
        lower = np.log(np.maximum((data.last-data.first+1)*prior.DT, prior.DT))
        clocks[i,unavailable] = np.maximum(default[unavailable],lower[unavailable])
    unknown = ~finite.any(axis=0)
    clocks[:,unknown] = 0.
    return prior.Arrangement(tree,template,duration,np.asarray(paths),clocks,np.asarray(sizes),
                             np.asarray(roots),np.where(observed,splits,mean_share),tuple(ids),
                             extensions,int((~observed).sum())), unknown


@dataclass
class Motion:
    birth: np.ndarray
    history: deque
    displacements: np.ndarray
    counts: np.ndarray
    dot_sum: np.ndarray
    dot_negative: np.ndarray
    dot_count: np.ndarray

    @classmethod
    def start(cls, birth):
        shape = (len(birth),len(LAGS),3)
        return cls(birth,deque(maxlen=max(LAGS)),np.zeros(shape),np.zeros(shape,dtype=int),
                   np.zeros(len(birth)),np.zeros(len(birth),dtype=int),np.zeros(len(birth),dtype=int))

    def push(self, points, frame):
        for i, lag in enumerate(LAGS):
            if len(self.history) < lag:
                continue
            length = np.linalg.norm(points-self.history[-lag],axis=-1)
            valid = np.isfinite(length)
            age = frame-lag-self.birth
            recent = (age>=0)&(age<2)
            for j,keep in enumerate((valid, valid&recent, valid&~recent)):
                self.displacements[:,i,j] += np.where(keep,length,0.).sum(axis=-1)
                self.counts[:,i,j] += keep.sum(axis=-1)
        if len(self.history)>=2:
            dot = np.sum((points-self.history[-1])*(self.history[-1]-self.history[-2]),axis=-1)
            valid = np.isfinite(dot)
            self.dot_sum += np.where(valid,dot,0.).sum(axis=1)
            self.dot_negative += (valid&(dot<0)).sum(axis=1)
            self.dot_count += valid.sum(axis=1)
        self.history.append(points)

    def collect(self):
        return dict(motion=np.divide(self.displacements,self.counts,
                                     out=np.full_like(self.displacements,np.nan),where=self.counts>0),
                    dot=np.divide(self.dot_sum,self.dot_count,out=np.full_like(self.dot_sum,np.nan),
                                  where=self.dot_count>0),
                    dot_negative=np.divide(self.dot_negative,self.dot_count,
                                           out=np.full_like(self.dot_sum,np.nan),where=self.dot_count>0))


def generated_products(model,draw,basis):
    samples = len(draw.paths)
    tree = model.tree
    coords = np.full((samples,len(STAGES),len(tree.names),3),np.nan,dtype=np.float32)
    share = prior.propagated_shares(tree,draw.roots,draw.splits)
    birth = draw.born.copy()
    birth[:,tree.roots] = -3
    motion = Motion.start(birth)
    checks = np.zeros((samples,4),dtype=bool)
    checks[:,3] = draw.unsupported.any(axis=1)
    for frame in range(int(draw.stages[:,-1].max())+1):
        points,rho,on = prior.decode_frame(model,draw,frame)
        use = draw.stages[:,-1]>=frame
        checks[:,0] |= use & (on.sum(axis=1)!=(draw.ends<=frame).sum(axis=1)+4)
        mass = (on*share).sum(axis=1)
        checks[:,1] |= use & (~np.isclose(mass,1.,rtol=0,atol=1e-10)|np.any(on&(share<=0),axis=1))
        checks[:,2] |= np.any(on&(~np.isfinite(rho)|(rho>1.+1e-7)),axis=1)
        i,j = np.nonzero(draw.stages==frame)
        coords[i,j] = points[i]
        motion.push(points,frame)
    measured = motion.collect()
    lag_motion = measured.pop("motion")
    deviations = draw.paths.reshape(samples,-1) - model.path.mean(axis=0).ravel()
    norm = np.einsum("ij,ij->i",deviations,deviations)
    projections = deviations@basis.T
    projection = np.einsum("ij,ij->i",projections,projections)
    return measured | dict(stage=coords, motion=lag_motion[:,0], lag_motion=lag_motion,
        checks=checks, stage_frames=draw.stages, gap=prior.root_gap(tree,draw.ends),
        clocks=prior.periods_minutes(tree,draw.clocks), roots=share[:,tree.roots],
        split=prior.expit(draw.splits), unsupported=draw.unsupported,
        unspanned=np.maximum(0.,1.-np.divide(projection,norm,out=np.ones_like(norm),where=norm>0)))


def replay_49(model, data, basis):
    tree = model.tree
    position,on,scale,latent = prior.encode_truth(data,model.template)
    paths,_,_ = prior.encode_paths(tree,data,latent,model.duration,KNOTS)
    born,ends,stages,unsupported = prior.discretize_clock(tree,prior.clock_marks(tree,data)[None])
    stop = data.marks[-1]
    if unsupported.any() or np.any(stages[0]!=data.marks):
        raise prior.Stop("49-node encoding failed to recover the measured clock")
    birth = data.first.copy()[None]
    birth[:,tree.roots] = -3
    raw, compressed = Motion.start(birth),Motion.start(birth)
    raw_errors, knot_errors = [],[]
    for f in range(stop+1):
        active = (born[0]<=f)&(ends[0]>f)
        if not np.array_equal(active,on[f]):
            raise prior.Stop(f"49-node replay changed a measured roster at relative frame {f}")
        ids = np.flatnonzero(active)
        radial = prior.Radial(model.template.profiles[model.template.at(f)])
        q = prior.lookup_path(tree,model.duration,paths,ids,f,born[0,ids],ends[0,ids],stop)
        raw_inverse = level1b.from_shell(latent[f,ids], radial, f*prior.DT)*scale[f]
        inverse = level1b.from_shell(q, radial, f*prior.DT)*scale[f]
        raw_errors.extend(np.linalg.norm(raw_inverse-position[f,ids],axis=1))
        knot_errors.extend(np.linalg.norm(inverse-position[f,ids],axis=1))
        reconstructed = np.full_like(position[f],np.nan)
        reconstructed[ids] = inverse
        raw.push(position[f:f+1],f)
        compressed.push(reconstructed[None],f)
    v = paths.ravel()-model.path.mean(axis=0).ravel()
    outside = max(0.,1.- np.linalg.norm(v@basis.T)**2/np.linalg.norm(v)**2) if np.any(v) else 0.
    return {"coordinate":prior.error_summary(np.asarray(raw_errors)),
            "paths":prior.error_summary(np.asarray(knot_errors)), "raw":raw.collect(),
            "compressed":compressed.collect(),"unspanned":outside}


def real_motion(model,embryos,ids):
    data = prior.stack_real_products(model,embryos,ids)
    extra = []
    for e in ids:
        embryo = embryos[e]
        birth = embryo.first.copy()[None]
        birth[:,model.tree.roots] = -3
        motion = Motion.start(birth)
        for f,position in enumerate(prior.centered_truth(embryo,embryo.marks[-1]+1)):
            motion.push(position[None],f)
        result = motion.collect()
        result["lag_motion"] = result.pop("motion")
        extra.append(result)
    for key in extra[0]:
        data[key] = np.concatenate([row[key] for row in extra])
    data["unspanned"] = np.zeros(len(ids))
    return data


def arrange_fold(tree,embryos,fold):
    training,held = fold_ids(fold)
    model,unknown = fit_arrangement(tree,embryos,training,forbidden=held)
    cloud = model.path.reshape(len(training),-1)
    _,sigma,basis = np.linalg.svd(cloud-cloud.mean(axis=0),full_matrices=False)
    basis = basis[sigma>sigma[0]*1e-10]
    checked = {e:replay_49(model,embryos[e],basis) for e in held}
    if any(v["coordinate"]["median_um"]>A_GATES["roundtrip_median_max_um"] for v in checked.values()):
        raise prior.Stop(f"fold {fold}: coordinate roundtrip gate")
    products = {"copy":real_motion(model,embryos,training), "held":real_motion(model,embryos,held)}
    products["held"]["unspanned"] = np.array([checked[e]["unspanned"] for e in held])
    for arm,purpose in (("main",100),("independent",101)):
        components = prior.draw_components(model,prior.SAMPLES,prior.rng_for(fold,purpose),
                                           independent=arm=="independent")
        draw = prior.assemble_draw(model,unknown,components,0.)
        products[arm] = generated_products(model,draw,basis)
        del draw,components
    return products,{"fold":fold,"training":training,"held":held,"knots":KNOTS,"path_rank":len(basis),
                     "roundtrip":checked}


def score_arrangement(folds,manifests):
    arms = ("main","independent","copy","held")
    scores = {arm:prior.summarize_arm(folds,arm) for arm in arms}
    result = prior.grade_summary(scores|{"zero":scores["main"]},[0.]*4)
    result["checks"].pop("energy_vs_zero")
    result.pop("lower_energy_than_zero_folds")
    diagnostics = {}
    reference = np.mean([f["held"]["lag_motion"].mean(axis=0) for f in folds],axis=0)
    for arm in arms:
        v = [f[arm] for f in folds]
        diagnostics[arm] = {
            "lag_ratio":np.mean([p["lag_motion"].mean(axis=0) for p in v],axis=0)/reference,
            "dot_um2":np.mean([p["dot"].mean() for p in v]),
            "dot_negative":np.mean([p["dot_negative"].mean() for p in v]),
        }
    diagnostics["held_49_motion_ratio"] = np.mean([
        np.mean([x["compressed"]["motion"] for x in f["roundtrip"].values()],axis=0)
        for f in manifests],axis=0)[0]/reference
    diagnostics["held_unspanned_by_embryo"] = {
        e:x["unspanned"] for f in manifests for e,x in f["roundtrip"].items()}
    return {"judgment":result,"scores":scores,"diagnostics":diagnostics}


@dataclass
class FrameTrack:
    names: tuple
    position: np.ndarray
    age: np.ndarray
    volume: np.ndarray
    volume_source: np.ndarray
    position_source: np.ndarray


@dataclass
class Tracks:
    frames: dict
    valid_volume: dict


def interpolate_volume(frames, volumes):
    volumes = np.asarray(volumes,dtype=float)
    valid = np.isfinite(volumes)&(volumes>0)
    if valid.any():
        valid &= volumes>=SMALL_FRACTION*np.median(volumes[valid])
    if not valid.any():
        return np.full(len(frames), np.nan),np.full(len(frames),2,dtype=np.uint8)
    assigned = np.interp(frames,frames[valid],volumes[valid])
    return assigned,np.where(valid,0,1).astype(np.uint8)


def full_tracks(nuclei,centroids,clock):
    positions = prior.measured_positions(nuclei,centroids).sort_values(["cell","frame"])
    first = positions.groupby("cell").frame.transform("min")
    positions["age"] = positions.frame-first
    positions["volume"] = np.nan
    positions["volume_source"] = np.uint8(2)
    valid_volume = {}
    for name,h in positions.groupby("cell",sort=False):
        frame = h.frame.to_numpy()
        vol,source = interpolate_volume(frame,h.n_voxels.to_numpy(dtype=float)/8)
        positions.loc[h.index,"volume"] = vol
        positions.loc[h.index,"volume_source"] = source
        valid_volume[name] = (frame[source==0],vol[source==0],int(frame[0]))
    result = {}
    for f,h in positions[positions.frame.isin(exposure_window(clock))].groupby("frame"):
        h = h.sort_values("cell")
        names = tuple(h.cell)
        truth = tuple(sorted(nuclei.loc[nuclei.frame==f,"cell"]))
        if names!=truth or len(set(names))!=len(names):
            raise prior.Stop(f"frame {f}: B roster differs from the complete nuclear table")
        result[int(f)] = FrameTrack(names,h[prior.XYZ].to_numpy(),h.age.to_numpy(),
                                    h.volume.to_numpy(),h.volume_source.to_numpy(),h.source.to_numpy())
    if set(result)!=set(exposure_window(clock)):
        raise prior.Stop("nuclear window is missing at least one frame")
    return Tracks(result,valid_volume)


def load_training_shells(step1):
    with np.load(step1/"shells.npz") as shells:
        keys = ("time","volume","center","axes","profile")
        return {e:prior.Embryo(None,None,None,None,None,
                              *[shells[f"{e}_{key}"] for key in keys],None)
                for e in prior.EMBRYOS}


def shape_matrix(samples):
    if not len(samples):
        return np.eye(3)
    a = min(len(samples)/5.,1.)
    shape = (1.-a)*np.eye(3)+a*np.mean(samples,axis=0)
    return np.cbrt(np.linalg.det(shape))*np.linalg.inv(shape)


def moment_rows(labels,rotation):
    vox = np.argwhere(labels>0)
    ids,inv = np.unique(labels[tuple(vox.T)],return_inverse=True)
    count = np.bincount(inv)
    x = vox.astype(float)*SPACING
    means = np.column_stack([np.bincount(inv,weights=v)/count for v in x.T])
    delta = x-means[inv]
    cov = np.column_stack([np.bincount(inv,weights=delta[:,i]*delta[:,j])/count
                           for i in range(3) for j in range(3)]).reshape(-1,3,3)
    cov = rotation@cov@rotation.T
    cov += SPACING**2/12.*np.eye(3)
    cov /= np.cbrt(np.linalg.det(cov))[:,None,None]
    return ids,cov


@dataclass
class FrameGrid:
    raw: np.ndarray
    origin: np.ndarray
    foreground: np.ndarray
    closed: np.ndarray
    shell: np.ndarray


def grid_read(path):
    labels,origin = prior.crop_labels(read_segcell_labels(path),2)
    fg,closed,shell = prior.close_shell(labels,SPACING)
    return FrameGrid(labels,origin,fg,closed,shell)


def collect_moments(embryo,files,track,rotation,lookup):
    result = defaultdict(list)
    shell_sizes = {}
    for f,frame in track.frames.items():
        time_guard()
        grid = grid_read(files[f])
        shell_sizes[f] = int(grid.shell.sum())
        ids,cov = moment_rows(grid.raw,rotation)
        ages = dict(zip(frame.names,frame.age,strict=True))
        for label,moment in zip(ids,cov,strict=True):
            cell = lookup.get(int(label))
            if cell not in ages:
                continue
            good,_,_ = track.valid_volume[cell]
            index = np.searchsorted(good,f)
            if index<len(good) and good[index]==f:
                result[cell].append((int(ages[cell]),moment))
    result = {name:(np.array([a for a,_ in v]),np.stack([x for _,x in v]).astype(np.float32))
              for name,v in result.items()}
    shares = {}
    for name,(frames,volume,birth) in track.valid_volume.items():
        in_window = np.isin(frames,list(shell_sizes))
        if in_window.any():
            size = np.array([shell_sizes[int(f)] for f in frames[in_window]])
            shares[name] = (frames[in_window]-birth,volume[in_window]/size)
    return embryo,result,shares


def closest(ages, age):
    right = np.clip(np.searchsorted(ages,age),0,len(ages)-1)
    left = max(0,right-1)
    return left if abs(ages[left]-age)<=abs(ages[right]-age) else right


@dataclass
class ShapeFit:
    training: tuple
    template: prior.Template
    moments: dict
    shares: dict

    def for_frame(self, frame, exterior_voxels):
        volume = frame.volume.copy()
        shapes = []
        absent = []
        for i,(name,age) in enumerate(zip(frame.names,frame.age,strict=True)):
            sources = self.moments.get(name,())
            shapes.append(shape_matrix([values[closest(ages,age)] for ages,values in sources]))
            if np.isfinite(volume[i]):
                continue
            share_data = self.shares.get(name,())
            if share_data:
                volume[i] = exterior_voxels*np.mean([v[closest(t,age)] for t,v in share_data])
            else:
                absent.append(name)
        if absent:
            raise prior.Stop("no valid training shares for "+", ".join(absent))
        if not volume.sum()>0:
            raise prior.Stop("nonpositive total target volume")
        return np.asarray(shapes),volume*(exterior_voxels/volume.sum())


def fit_shapes(shells,moments,shares,training,*,forbidden=()):
    if set(training)&set(forbidden) or len(set(training))!=len(training):
        raise prior.Stop("overlapping shape training and validation")
    by_cell,by_share = defaultdict(list),defaultdict(list)
    for e in training:
        for c,entry in moments[e].items():
            by_cell[c].append(entry)
        for c,entry in shares[e].items():
            by_share[c].append(entry)
    return ShapeFit(tuple(training),prior.fit_template([shells[e] for e in training]),by_cell,by_share)


def grid_geometry(grid,rotation,raw_origin):
    com = np.asarray(ndimage.center_of_mass(grid.shell))
    center = ((com+grid.origin)*SPACING-raw_origin)@rotation.T
    boundary = grid.shell&~ndimage.binary_erosion(grid.shell)
    face = (np.argwhere(boundary)-com)*SPACING@rotation.T
    axes = np.ptp(face,axis=0)/2+SPACING/2
    return center,axes


@dataclass
class WorkGrid:
    raw: np.ndarray
    origin: np.ndarray
    measured_shell: np.ndarray
    points: np.ndarray
    radial: np.ndarray
    center: np.ndarray
    outside_radius: np.ndarray


def work_grid(grid,fit,rotation,raw_origin,frame0,sites):
    center,axes = grid_geometry(grid,rotation,raw_origin)
    volume = int(grid.shell.sum())*SPACING**3
    index = fit.template.at(frame0)
    profile = fit.template.profiles[index]
    scale = axes*np.cbrt(volume/(fit.template.integral[index]*axes.prod()))
    surf = ((level1.DIRECTIONS*profile[...,None]*scale*max(KAPPAS)+center)@rotation + raw_origin)/SPACING
    low = np.minimum(grid.origin,np.floor(surf.min(axis=(0,1))).astype(int)-3)
    high = np.maximum(grid.origin+grid.raw.shape,np.ceil(surf.max(axis=(0,1))).astype(int)+4)
    pad = list(zip(grid.origin-low,high-grid.origin-grid.raw.shape,strict=True))
    raw = np.pad(grid.raw,pad)
    shell = np.pad(grid.shell,pad)
    points = ((np.indices(raw.shape,dtype=np.float32).reshape(3,-1).T+low)*SPACING-raw_origin)@rotation.T
    points -= center
    direction,length = level1b.unit_direction(points/scale)
    radial = length/level1.radial_at(profile,direction)
    u,r = level1b.unit_direction((sites-center)/scale)
    outside = r/level1.radial_at(profile,u)
    return WorkGrid(raw,low,shell,points.astype(np.float32),radial,center,outside)


def quadratic_cost(points,sites,metrics,p):
    x,y,z = points.T
    basis = np.column_stack((x*x,y*y,z*z,2*x*y,2*x*z,2*y*z,x,y,z,np.ones(len(x),dtype=np.float32)))
    b = np.einsum("nij,nj->ni",metrics,sites)
    coef = np.column_stack((metrics[:,0,0],metrics[:,1,1],metrics[:,2,2],metrics[:,0,1],
                            metrics[:,0,2],metrics[:,1,2],-2*b,np.einsum("ni,ni->n",b,sites)))
    cost = basis@coef.astype(np.float32).T
    np.maximum(cost,0.,out=cost)
    if p==.5:
        np.sqrt(cost,out=cost)
        np.sqrt(cost,out=cost)
    elif p!=2.:
        np.power(cost,p/2,out=cost)
    return cost


def assignments(distance,weights,free,scratch,index):
    np.subtract(distance,weights.astype(np.float32),out=scratch)
    assignment = scratch.argmin(axis=1)
    minimum = scratch[index,assignment]
    if free:
        out = minimum>0
        assignment[out] = len(weights)
        minimum[out] = 0.
    return assignment,minimum


def tolerance(target):
    return np.maximum(VOLUME_TOL*target,VOXEL_TOL)


class EvaluationLimit(Exception):
    pass


def refine(cost,target,weights,free,limit,step):
    nc = len(target)
    work = np.empty_like(cost)
    index = np.arange(len(cost))
    tol = tolerance(target)
    best_score = (np.inf,np.inf)
    best = None
    calls = 0

    def measure(z):
        nonlocal calls,best_score,best
        if calls>=limit:
            raise EvaluationLimit
        calls += 1
        w = weights+z*step
        a,d = assignments(cost,w,free,work,index)
        count = np.bincount(a,minlength=nc+1)[:nc]
        delta = count-target
        scaled = np.abs(delta)/tol
        score = (float(scaled.max()),float(scaled@scaled))
        if score<best_score:
            best_score = score
            best = (w,a,count)
        if score[0]<=1.:
            raise EvaluationLimit
        return -float(np.dot(w,target)+d.sum(dtype=np.float64)),delta*step

    try:
        minimize(measure,np.zeros(nc),method="L-BFGS-B",jac=True,
                 options={"maxfun":limit,"maxiter":limit,"gtol":1e-8,"ftol":1e-13,"maxls":25})
    except EvaluationLimit:
        pass
    return *best,calls


@dataclass
class Partition:
    label: np.ndarray
    target: np.ndarray
    actual: np.ndarray
    evaluations: tuple


def solve(grid,allowed,sites,metrics,target,p=MAIN_P,*,free=True):
    if not allowed.any() or np.any(target<=0):
        raise prior.Stop("empty domain or nonpositive requested cell volume")
    points = grid.points[allowed]
    if 3*len(points)*len(sites)*np.dtype(np.float32).itemsize>1_300_000_000:
        raise prior.Stop("projected solver workspace exceeds per-worker memory budget")
    centered = sites-grid.center
    radius = np.cbrt(3.*target*SPACING**3/(4*np.pi))
    weights = radius**p
    step = np.sqrt(np.maximum(p*weights/(3.*target),1e-8))
    stride = min(6,max(1,len(points)//max(8*len(target),1)))
    sub = points[::stride]
    factor = len(sub)/len(points)
    sampled = quadratic_cost(sub,centered,metrics,p)
    weights,_,_,passes0 = refine(sampled,target*factor,weights,free,COARSE_EVALS,step/np.sqrt(factor))
    del sampled
    complete = quadratic_cost(points,centered,metrics,p)
    _,assign,count,passes1 = refine(complete,target,weights,free,FULL_EVALS,step)
    label = np.zeros(grid.raw.size,dtype=np.int32)
    label[allowed] = np.where(assign==len(target),0,assign+1)
    return Partition(label.reshape(grid.raw.shape),target,count,(passes0,passes1))


def label_codes(raw,lookup,names):
    ids = np.unique(raw[raw>0])
    label_index = {n:i+1 for i,n in enumerate(names)}
    code = np.zeros(int(raw.max())+1,dtype=np.int32)
    extra = len(names)
    for i in ids:
        name = lookup.get(int(i))
        if name in label_index:
            code[i] = label_index[name]
        else:
            extra += 1
            code[i] = extra
    return code[raw],extra


def face_counts(labels,n,*,closed=None,shell=None):
    """Face areas with separate exterior and closed-cavity background codes."""
    z = labels
    outer = n+1
    if shell is not None:
        fg = labels>0
        gap = closed&~fg
        z = labels.copy()
        if gap.any():
            nearest = ndimage.distance_transform_edt(~fg,return_distances=False,return_indices=True)
            z[gap] = labels[tuple(nearest[:,gap])]
        z[~shell] = outer
    matrix = np.zeros((n+2,n+2),dtype=np.int64)
    for axis in range(3):
        l = np.moveaxis(z,axis,0)
        a,b = l[:-1],l[1:]
        edge = a!=b
        i = a[edge]*(n+2)+b[edge]
        matrix += np.bincount(i,minlength=(n+2)**2).reshape(n+2,n+2)
    return matrix+matrix.T


@dataclass
class GeometryStats:
    matrix: np.ndarray
    fraction: np.ndarray
    sphericity: np.ndarray
    contact_area_fraction: float


def geometry_stats(label,names_count,total_ids):
    fg,closed,shell = prior.close_shell(label,SPACING)
    matrix = face_counts(label,total_ids,closed=closed,shell=shell)
    area = matrix.sum(axis=1)[1:names_count+1].astype(float)
    external = matrix[1:names_count+1,-1]
    fraction = np.divide(external,area,out=np.full_like(area,np.nan),where=area>0)
    raw_area = face_counts(label,total_ids).sum(axis=1)[1:names_count+1]
    vox = np.bincount(label.ravel(),minlength=total_ids+1)[1:names_count+1]
    numerator = np.cbrt(36*np.pi*vox.astype(float)**2)
    roundness = np.divide(numerator,raw_area,out=np.full_like(area,np.nan),where=raw_area>0)
    contacts = matrix[1:names_count+1,1:total_ids+1].sum()
    fraction_of_area = float(contacts/area.sum()) if area.sum()>0 else np.nan
    return GeometryStats(matrix, fraction,roundness,fraction_of_area)


def stage_metrics(real,model,names_count,truth_stats,pred_stats):
    n = names_count+1
    have = np.bincount(real.ravel(),minlength=n)[1:n]>0
    both = (real==model)&(real>0)&(real<n)
    intersection = np.bincount(real[both],minlength=n)[1:n]
    counts = np.bincount(real.ravel(),minlength=n)[1:n]+np.bincount(model.ravel(),minlength=n)[1:n]
    dice = prior.finite_mean(2*intersection[have]/counts[have])
    t = np.triu(truth_stats.matrix[1:n,1:n]>0,1)
    p = np.triu(pred_stats.matrix[1:n,1:n]>0,1)
    comparable = have[:,None]&have[None,:]
    t &= comparable
    p &= comparable
    f1 = float(2*(t&p).sum()/(t.sum()+p.sum())) if t.any() or p.any() else 1.
    return {"dice":dice,"real_sphericity":prior.finite_mean(truth_stats.sphericity[have]),
            "model_sphericity":prior.finite_mean(pred_stats.sphericity[have]),
            "real_contact_area_fraction":truth_stats.contact_area_fraction,
            "model_contact_area_fraction":pred_stats.contact_area_fraction,"contact_pair_f1":f1}


def broken_cells(labels,count):
    result = np.zeros(count,dtype=bool)
    for i,bounds in enumerate(ndimage.find_objects(labels,max_label=count),1):
        if bounds is None:
            continue
        components,_ = ndimage.label(labels[bounds]==i)
        counts = np.bincount(components.ravel())[1:]
        result[i-1] = counts.max()<BLOCK_LIMIT*counts.sum()
    return result


def split_indices(nuclear,step1_names):
    return sorted(set(nuclear)-set(step1_names))


@dataclass
class Context:
    dataset: Path
    replay: dict
    lookup: dict
    tracks: dict
    transform: dict
    shells: dict
    step1_names: tuple
    moments: dict
    shares: dict


def read_context(root,step1,dataset):
    replay = read_json(step1/"replay.json")
    lookup = read_name_dictionary(dataset/"name_dictionary.csv")
    tables = {}
    for file in ("trajectories","seg_centroids"):
        table = pd.read_csv(root/"data/derived"/f"{file}.csv")
        if set(table.embryo)!=set(prior.EMBRYOS):
            raise prior.Stop(f"{file} has samples outside Sample04–20")
        tables[file] = dict(tuple(table.groupby("embryo")))
    tracks,transform = {},{}
    for e in prior.EMBRYOS:
        tracks[e] = full_tracks(tables["trajectories"][e],tables["seg_centroids"][e],replay[e])
        t = read_json(root/"data/derived/transforms"/f"{e}.json")
        transform[e] = np.asarray(t["rotation_seg_to_body"]),np.asarray(t["origin_um"])
    return Context(dataset,replay,lookup,tracks,transform,load_training_shells(step1),
                   tuple(read_json(step1/"roster.json")["names"]),{},{})


def score_kappa(errors):
    matrix = np.asarray(errors)
    if not np.isfinite(matrix).all() or matrix.ndim!=3 or matrix.shape[-1]!=len(KAPPAS):
        raise prior.Stop("nonfinite or incomplete kappa validation scores")
    values = matrix.mean(axis=(0,1))
    best = int(values.argmin())
    chosen = min(j for j,v in enumerate(values) if j==best or v<values[best]*1.02)
    return KAPPAS[chosen],dict(zip(KAPPAS,values,strict=True))


def kappa_for_case(ctx,fold,validation):
    training,held = fold_ids(fold)
    if validation not in training:
        raise prior.Stop("kappa validation embryo is not in outer training set")
    ids = tuple(e for e in training if e!=validation)
    fit = fit_shapes(ctx.shells,ctx.moments,ctx.shares,ids,forbidden=(*held,validation))
    labels = list_segcell_files(ctx.dataset,validation)
    rotation,origin = ctx.transform[validation]
    record = ctx.replay[validation]
    errors = []
    for stage in STAGES:
        time_guard()
        f = record["stage_frames"][str(stage)]
        frame = ctx.tracks[validation].frames[f]
        raw = grid_read(labels[f])
        work = work_grid(raw,fit,rotation,origin,f-record["frame_zero"],frame.position)
        metrics,target = fit.for_frame(frame,int(raw.shell.sum()))
        measured,n = label_codes(work.raw,ctx.lookup,frame.names)
        reference = geometry_stats(measured,len(frame.names),n).fraction
        valid = np.isfinite(reference)
        if not valid.any():
            raise prior.Stop(f"{validation} frame {f}: no labeled cells for kappa score")
        row = []
        for kappa in KAPPAS:
            part = solve(work,work.radial<=kappa,frame.position,metrics,target)
            compare = geometry_stats(part.label,len(frame.names),len(frame.names)).fraction
            # A disappeared prediction has zero exposed-area fraction and is still
            # scored for this tuning readout. Disappearance is a separate held gate.
            row.append(float(np.abs(np.nan_to_num(compare[valid])-reference[valid]).mean()))
        errors.append(row)
    return fold,validation,ids,errors


def sagittal(work,rotation,origin,truth,model,track,lookup):
    is_e = np.array([prior.lineage_matches(lookup.get(int(i),""),"E") for i in np.unique(truth)])
    codes = np.unique(truth)[is_e]
    indices = np.argwhere(np.isin(truth,codes))
    if not len(indices):
        raise prior.Stop("Sample04 stage figure has no measured E voxels")
    centroid = ((indices.mean(axis=0)+work.origin)*SPACING-origin)@rotation.T
    body = work.points[work.measured_shell.ravel()]+work.center
    bounds = np.array([body.min(axis=0),body.max(axis=0)])
    ap = np.arange(bounds[0,0]-2.,bounds[1,0]+2.,SPACING)
    dv = np.arange(bounds[0,2]-2.,bounds[1,2]+2.,SPACING)
    A,D = np.meshgrid(ap,dv)
    ray = np.stack((A,np.full_like(A,centroid[1]),D),axis=-1)
    grid = ((ray@rotation+origin)/SPACING-work.origin).reshape(-1,3)
    slices = [ndimage.map_coordinates(label,grid.T,order=0,mode="constant").reshape(A.shape)
              for label in (truth,model)]
    coloring=[]
    for image,table in zip(slices,(lookup,dict(enumerate(track.names,1))),strict=True):
        lut = np.ones(int(image.max())+1,dtype=np.uint8)
        lut[0] = 0
        for symbol in range(1,len(lut)):
            name = table.get(symbol,"")
            for b,branch in enumerate(("E","P4","MS","D"),2):
                if prior.lineage_matches(name,branch):
                    lut[symbol] = b
                    break
        coloring.append(lut[image])
    return np.stack(coloring),[float(ap[0]),float(ap[-1]),float(dv[0]),float(dv[-1])],float(centroid[1])


def score_partition(part,frame,work,exterior,stage,rule,embryo,f,lookup):
    n = len(frame.names)
    fg,closed,shell = prior.close_shell(part.label,SPACING)
    fractions = prior.exposure_fractions(part.label,fg,closed,shell,dict(enumerate(frame.names,1)),set(frame.names))
    err = np.abs(part.actual-part.target)
    unconverged = err>tolerance(part.target)
    lost = part.actual==0
    broken = broken_cells(part.label,n)
    data = dict(embryo=embryo,frame=f,stage=stage,rule=rule,cells=n,
                model_shell_voxels=int(shell.sum()),measured_shell_voxels=exterior,
                exterior_ratio=shell.sum()/exterior, broken=int(broken.sum()), lost=int(lost.sum()),
                failed_volume=int(unconverged.sum()),max_volume_error=float(np.max(err/part.target)),
                coarse_evals=part.evaluations[0],full_evals=part.evaluations[1])
    if stage in STAGES:
        t,extra = label_codes(work.raw,lookup,frame.names)
        data |= stage_metrics(t,part.label,n,geometry_stats(t,n,extra),geometry_stats(part.label,n,n))
    failed = []
    for i in np.flatnonzero(unconverged|lost|broken):
        failed.append(dict(embryo=embryo,frame=f,cell=frame.names[i],rule=rule,
                           target_voxels=part.target[i],assigned_voxels=part.actual[i],
                           broken=bool(broken[i]),lost=bool(lost[i]),volume_fail=bool(unconverged[i])))
    return data|{k:fractions[k] for k in LINEAGES},failed


def shape_case(ctx,embryo,kappa,*,pilot=False):
    fold = fold_for(embryo)
    training,held = fold_ids(fold)
    fit = fit_shapes(ctx.shells,ctx.moments,ctx.shares,training,forbidden=held)
    paths = list_segcell_files(ctx.dataset,embryo)
    record = ctx.replay[embryo]
    stage_by_frame = {record["stage_frames"][str(k)]:k for k in CHECK_STAGES}
    rotation,origin = ctx.transform[embryo]
    rows, failures, panels = [],[],{}
    times = [record["stage_frames"][str(k)] for k in STAGES]+[record["stage_frames"]["200"]+12] if pilot else exposure_window(record)
    step1_names = set(ctx.step1_names)
    for f in times:
        time_guard()
        started = monotonic()
        frame = ctx.tracks[embryo].frames[f]
        raw = grid_read(paths[f])
        n_shell = int(raw.shell.sum())
        try:
            metrics,target = fit.for_frame(frame,n_shell)
        except prior.Stop as e:
            raise prior.Stop(f"{embryo} frame {f}: {e}") from e
        work = work_grid(raw,fit,rotation,origin,f-record["frame_zero"],frame.position)
        allowed = work.radial<=kappa
        stage = stage_by_frame.get(f,0)
        part = solve(work,allowed,frame.position,metrics,target)
        data,errors = score_partition(part,frame,work,n_shell,stage,"main",embryo,f,ctx.lookup)
        data["time_min"] = (f-record["frame_zero"])*prior.DT
        data["outside_positions"] = int((work.outside_radius>kappa).sum())
        data["extra_roster"] = len(split_indices(frame.names,step1_names))
        data["seconds"] = monotonic()-started
        for i,key in enumerate(SOURCE_NAMES):
            data["volume_"+key] = int((frame.volume_source==i).sum())
        for name in ("segmentation","offset","nucleus"):
            data["position_"+name] = int((frame.position_source==name).sum())
        rows.append(data)
        failures.extend(errors)
        if stage in STAGES and not pilot:
            if embryo=="Sample04":
                panels[stage] = sagittal(work,rotation,origin,work.raw,part.label,frame,ctx.lookup)
            variants = (("real_filled",work.measured_shell.ravel(),MAIN_P,False),
                        ("average_filled",work.radial<=1.,MAIN_P,False),
                        ("p2",allowed,2.,True))
            for rule,domain,p,free in variants:
                capacity = target if free else target*(domain.sum()/target.sum())
                diag = solve(work,domain,frame.position,metrics,capacity,p,free=free)
                result,errors = score_partition(diag,frame,work,n_shell,stage,rule,embryo,f,ctx.lookup)
                rows.append(result)
                failures.extend(errors)
    return embryo,rows,failures,panels


def masked_model(measured,model):
    columns = list(LINEAGES)
    if model.duplicated(["embryo","frame"]).any() or measured.duplicated(["embryo","frame"]).any():
        raise prior.Stop("duplicate exposure frame")
    m = measured.set_index(["embryo","frame"])
    p = model.set_index(["embryo","frame"])
    if set(m.index)!=set(p.index):
        raise prior.Stop("model and real exposure windows differ")
    p[columns] = p[columns].where(m.reindex(p.index)[columns].notna())
    return p.reset_index()


def ingress_events(exposure,clock,cells):
    x = exposure.assign(grid_um=SPACING,AB=np.nan)
    return prior.timing_rows(x,clock,cells).query("lineage != 'AB'").drop(columns="grid_um")


def shape_scores(rows,failures,measured,replay,events):
    result = rows.query("rule == 'main'").copy()
    masked = masked_model(measured,result)
    timings = {"real":ingress_events(measured,replay,events),
               "masked":ingress_events(masked,replay,events),
               "unmasked":ingress_events(result,replay,events)}
    primary = timings["masked"].query("threshold == .10")
    real = timings["real"].query("threshold == .10")
    stage_ranges = pd.DataFrame({e:{k:v["stage_frames"][str(k)] for k in CHECK_STAGES}
                                 for e,v in replay.items()}).T
    btime = []
    for name in LINEAGES:
        t = real[real.lineage==name].set_index("embryo")
        p = primary[primary.lineage==name].set_index("embryo")
        t0 = t.event_frame.reindex(stage_ranges.index)
        p0 = p.event_frame.reindex(stage_ranges.index)
        delta = p0-t0
        k = 102 if name=="E" else 200
        m_by = p0.lt(stage_ranges[k]) if name=="E" else p0.le(stage_ranges[k])
        r_by = t0.lt(stage_ranges[k]) if name=="E" else t0.le(stage_ranges[k])
        btime.append({
            "lineage":name,"stage":k,"real_occurs_by_stage":int(r_by.sum()),
            "model_occurs_by_stage":int(m_by.sum()),"discordant_embryos":list(stage_ranges.index[m_by!=r_by]),
            "n_pairs":int(delta.notna().sum()),"median_abs_frames":float(delta.abs().median()),
            "median_signed_frames":float(delta.median()),"real_sd_frames":float(t0.std()),
            "model_sd_frames":float(p0.std()),"sd_ratio":float(p0.std()/t0.std()) if t0.std()>0 else None,
            "real_status":t.status.value_counts().to_dict(),"masked_status":p.status.value_counts().to_dict(),
        })
    lookup = {row["lineage"]:row for row in btime}
    frows = []
    truth_grid = measured.set_index(["embryo","frame"])
    model_grid = result.set_index(["embryo","frame"])
    for k in CHECK_STAGES:
        keys = list(stage_ranges[k].items())
        for lineage in ("E","P4"):
            actual = truth_grid.loc[keys,lineage].dropna()
            predicted = model_grid.loc[actual.index,lineage]
            error = (predicted-actual).abs()
            n = len(actual)
            missing = int(predicted.isna().sum())
            mae = float(error.mean())
            checked = n>=B_GATES["F_min_n"]
            frows.append({"stage":k,"lineage":lineage,"n":n,"model_missing":missing,"mae":mae,
                          "checked":checked,"passes":bool(not checked or (missing==0 and mae<=B_GATES["F_mae_max"]))})
    total = int(result.cells.sum())
    totals = {"cells":total,"frames":len(result),"broken":int(result.broken.sum()),
              "lost":int(result.lost.sum()),"volume_failure":int(result.failed_volume.sum()),
              "outside_positions":int(result.outside_positions.sum()),"extra_roster":int(result.extra_roster.sum())}
    e,p = lookup["E"],lookup["P4"]
    checks = {
        "E_occurrence":e["model_occurs_by_stage"]>=B_GATES["E_by_102_min"],
        "E_timing":e["n_pairs"]>=B_GATES["E_pairs_min"] and e["median_abs_frames"]<=B_GATES["E_median_abs_frames_max"],
        "P4_occurrence":len(p["discordant_embryos"])<=B_GATES["P4_by_200_mismatch_max"],
        "P4_timing":p["n_pairs"]>=B_GATES["P4_pairs_min"] and p["median_abs_frames"]<=B_GATES["P4_median_abs_frames_max"],
        "F_grid":all(x["passes"] for x in frows),
        "fragmentation":totals["broken"]/total<=B_GATES["broken_max"],
        "lost_cells":totals["lost"]<=B_GATES["lost_max"],
        "volume_convergence":totals["volume_failure"]/total<=B_GATES["volume_failure_max"],
    }
    failed = [key for key,value in checks.items() if not value]
    metrics = ["dice","real_sphericity","model_sphericity","real_contact_area_fraction",
               "model_contact_area_fraction","contact_pair_f1","exterior_ratio","E","P4"]
    stage_diagnostics = rows[rows.stage.isin(STAGES)].groupby(["rule","stage"])[metrics].mean().reset_index()
    for c in ("E","P4"):
        base = measured.set_index(["embryo","frame"])[c]
        exactly = rows[rows.stage.isin(STAGES)].assign(
            abs_error=lambda df:(df[c].to_numpy()-base.reindex(pd.MultiIndex.from_frame(df[["embryo","frame"]])).to_numpy()))
        error = exactly.groupby(["rule","stage"]).abs_error.agg(lambda s:s.abs().mean())
        stage_diagnostics[f"{c}_mae"] = [error.loc[rule,k] for rule,k in zip(stage_diagnostics.rule,stage_diagnostics.stage,strict=True)]
    source = result.groupby("embryo")[[c for c in result.columns if c.startswith(("volume_","position_")) or c=="extra_roster"]].sum()
    broken = failures[(failures.rule=="main")&failures.broken]
    streak_rows = []
    for (embryo,cell),g in broken.groupby(["embryo","cell"]):
        frames = np.sort(g.frame.unique())
        longest = max(map(len,np.split(frames,np.flatnonzero(np.diff(frames)>1)+1)))
        streak_rows.append(dict(embryo=embryo,cell=cell,longest=int(longest),
                                E=prior.lineage_matches(cell,"E"),P4=prior.lineage_matches(cell,"P4")))
    streaks = pd.DataFrame(streak_rows,columns=["embryo","cell","longest","E","P4"])
    comparison = timings["real"].merge(timings["masked"],on=["embryo","lineage","threshold"],suffixes=("_real","_masked"))
    extra = timings["unmasked"][["embryo","lineage","threshold","event_frame","time_min","status"]]
    comparison = comparison.merge(extra.rename(columns={c:f"{c}_unmasked" for c in ("event_frame","time_min","status")}),
                                  on=["embryo","lineage","threshold"])
    comparison["masked_minus_unmasked_frames"] = comparison.event_frame_masked-comparison.event_frame_unmasked
    comparison["masked_minus_real_frames"] = comparison.event_frame_masked-comparison.event_frame_real
    summary = dict(judgment={"decision":"部分" if failed else "过","checks":checks,"failed_checks":failed},
                   timings=btime,F_grid=frows,totals=totals,volume_position_sources=source.to_dict(orient="index"),
                   max_broken_streaks={"all":int(streaks.longest.max()) if len(streaks) else 0,
                                       **{name:int(streaks.loc[streaks[name],"longest"].max()) if streaks[name].any() else 0
                                          for name in ("E","P4")}},
                   diagnostics=stage_diagnostics.to_dict(orient="records"))
    return summary,masked,comparison,streaks,stage_diagnostics


def make_figures(out,panels,measured,masked):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    if set(panels)!=set(STAGES):
        raise prior.Stop("Sample04 figure requires all four stages")
    colors = ["white","#b6b6b6","#398d43","#cf7944","#537db0","#9b6eb4"]
    fig,axes = plt.subplots(4,2,figsize=(7.2,8.8),layout="constrained")
    for i,stage in enumerate(STAGES):
        images,extent,lr = panels[stage]
        for j in range(2):
            ax = axes[i,j]
            ax.imshow(images[j],cmap=ListedColormap(colors),vmin=0,vmax=5,interpolation="nearest",
                      extent=extent,origin="lower")
            if i==0:
                ax.set_title(("Measured","Model")[j])
            if j==0:
                ax.set_ylabel(f"{stage} cells\nDV (µm)")
            if i==3:
                ax.set_xlabel("AP (µm)")
            ax.tick_params(labelsize=8)
        axes[i,1].text(.98,.03,f"LR {lr:.1f} µm",transform=axes[i,1].transAxes,ha="right",fontsize=8)
    fig.legend([Patch(color=c) for c in colors[1:]],["Other","E","P4","MS","D"],loc="outside upper center",
               ncol=5,frameon=False)
    fig.savefig(out/"sample04_sagittal.png",dpi=170)
    plt.close(fig)
    fig,axes = plt.subplots(2,2,figsize=(10.2,5.8),sharex=True,sharey=True,layout="constrained")
    for j,(table,title) in enumerate(((measured,"Measured"),(masked,"Model, measured mask"))):
        for i,lin in enumerate(("E","P4")):
            ax = axes[i,j]
            ax.set_title(f"{title} · {lin}")
            for _,g in table.groupby("embryo"):
                ax.plot(g.time_min,g[lin],lw=.55,color="#444f5c",alpha=.28)
            average = table.groupby("time_min")[lin].mean()
            ax.plot(average.index,average,color="#035a7a",lw=1.8)
            ax.axhline(.1,color="#ad4550",ls="--",lw=.8)
            if j==0:
                ax.set_ylabel("Exposed fraction F")
            if i==1:
                ax.set_xlabel("Minutes from last four-nucleus frame")
    fig.savefig(out/"ingression_F.png",dpi=170)
    plt.close(fig)
    if sum((out/name).stat().st_size for name in ("sample04_sagittal.png","ingression_F.png"))>3_000_000:
        raise prior.Stop("figure size exceeds the 3 MB budget")
