#!/usr/bin/env python3
"""Execute the registered v5 experiment with frozen v4 readouts and controls."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
import subprocess
from time import perf_counter, time

import numpy as np
import pandas as pd

from embryo4d.geometry.power_formal import scaled_targets
from embryo4d.mainline import recon_v3 as v3, recon_v4 as v4, recon_v5 as v5
from embryo4d.mainline.exam_a_metrics import cell_geometry
import run_recon_e5 as e5run
import run_recon_v2 as v2run
import run_recon_v4 as prev
from run_recon_ceiling import digest, prepare, rc, read_frame, save, write_json

OUT = Path("runs/mainline_dev/recon_v5")
PRIOR = Path("runs/mainline_dev/recon_v4")
PLAN = Path("docs/plans/2026-12-21-recon-v5-dispatch-GPT-Sol-claude.md")
REPORT = Path("docs/reviews/2026-12-21-recon-v5-report-GPT-Sol.md")
HELD = prev.HELD
EMBRYOS = v2run.EMBRYOS
CALIBRATION = tuple(e for e in EMBRYOS if e not in HELD)
DEADLINE = 10800
CAP = 50_000_000
NEW = "all17"
load = prev.load


def config():
    project = prev.load_config()
    if (project.embryos,project.seg_voxel_um,project.dt_min_group1)!=(EMBRYOS,rc.GRID,v2run.DT):
        raise ValueError("expected frozen cohorts, grid and time step")
    out = project.repo_root/OUT
    out.mkdir(exist_ok=True)
    return project,out


def lock(project,out):
    repo = project.repo_root
    anchor = (repo/REPORT).read_bytes().split("\n## s 与年龄项的估计\n".encode(),1)[0].rstrip()+b"\n"
    if anchor != (out/"preregistration.md").read_bytes():
        raise ValueError("pre-registration differs from the frozen report")
    watch = (*prev.OLD,PRIOR)
    proof = dict(epoch=time(),head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip(),
                 dispatch=digest(repo/PLAN),registration=digest(out/"preregistration.md"),
                 earlier={str(p.relative_to(repo)):digest(p) for folder in watch
                          for p in sorted((repo/folder).rglob("*")) if p.is_file()})
    write_json(out/"opening_proof.json",proof)
    return proof["epoch"]+DEADLINE


def deadline(out):
    return json.loads((out/"opening_proof.json").read_text())["epoch"]+DEADLINE


def all_ages(project):
    table = pd.read_csv(project.derived_dir/"seg_centroids.csv",
                        usecols=["embryo","frame","cell","n_voxels"])
    present = table[table.n_voxels.gt(0)]
    return {embryo:v5.seen_ages(group.groupby("frame").cell.agg(list).to_dict(),project.dt_min_group1)
            for embryo,group in present.groupby("embryo",sort=True)}


def stored_bases(project):
    table = load(project.repo_root/PRIOR,"frame_bases")
    return {e:{int(row[0]):np.asarray(row[1:]).reshape(3,3)
               for row in g[["frame",*prev.AXES]].itertuples(index=False,name=None)}
            for e,g in table.groupby("embryo",sort=True)}


def read_training(embryo,task,bases,ages,due):
    profiles,tensors=[],[]
    with e5run.within(due):
        for frame,plan in sorted(task[0].items()):
            raw,names,_ = read_frame(task[1][frame],task[2][frame],task[3])
            moments = prev.v2.cell_moments(raw,names)
            center,_,length = prev.v2.shell_axes(moments)
            axes = bases[frame]
            shell,core = rc.shell_and_core(raw)
            truth = rc.fill_truth(raw,names,shell,core)
            roster = list(names.values())
            sites = np.array([moments[n][1] for n in roster])
            cov = np.array([moments[n][2] for n in roster])
            logged = v4.log_shape(axes.T@cov@axes)
            relative = (sites-center)@axes/length
            radius2 = equivalent_radius2(truth,len(roster))
            pair = v5.pair_moments(truth)
            profiles.append((frame,plan["band"],roster,sites,axes,radius2,pair))
            for name,vec,mat in zip(roster,relative,logged,strict=True):
                tensors.append(dict(embryo=embryo,frame=frame,band=plan["band"],cell=name,
                                    age=ages[frame,name]) |
                               dict(zip(prev.COORD,vec,strict=True)) |
                               dict(zip(v5.LOG,mat[prev.TRIU],strict=True)))
    return embryo,profiles,tensors


def equivalent_radius2(grid,n):
    volume = np.bincount(grid.ravel(),minlength=n+1)[1:] * rc.GRID**3
    return float(np.median(np.cbrt(volume * (3/(4*np.pi)))**2))


def collect(project,out,workers):
    due = deadline(out)
    tasks,bases,ages = prepare(project),stored_bases(project),all_ages(project)
    profiles,rows = {},[]
    with e5run.within(due), ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(read_training,e,tasks[e],bases[e],ages[e],due) for e in EMBRYOS]
        for job in as_completed(jobs):
            embryo,data,moments = job.result()
            profiles[embryo] = data
            rows.extend(moments)
    return profiles,pd.DataFrame(rows).sort_values(["embryo","frame","cell"])


def fitting_cache(profiles,moments,anchors,due):
    global FIT
    FIT = profiles,moments,anchors,due


def numeric_sign(s):
    return np.asarray([1 if x=="+" else -1 for x in s])


def aligned_models(moments,target,anchors):
    means = moments.groupby(["embryo","band","cell"])[[*prev.COORD,*v5.LOG]].mean().reset_index()
    skeleton,tensors = {},{}
    for e,g in means.groupby("embryo",sort=True):
        keys = list(zip(g.band,g.cell,strict=True))
        skeleton[e] = dict(zip(keys,g[list(prev.COORD)].to_numpy(),strict=True))
        tensors[e] = dict(zip(keys,map(prev.symmetric,g[list(v5.LOG)].to_numpy()),strict=True))
    if target==NEW:
        skeleton[NEW] = skeleton[min(skeleton)]
    donor_sign,sign,mean,support,diagnostics = v4.loo_tensor(target,skeleton,tensors)
    if target in anchors:
        stored_sign,stored_mean,stored_donors = anchors[target]
        if not np.array_equal(sign,stored_sign) or donor_sign.keys()!=stored_donors.keys():
            raise ValueError(f"v4 sign reference changed for {target}")
        if any(not np.array_equal(donor_sign[e],s) for e,s in stored_donors.items()):
            raise ValueError(f"v4 donor signs changed for {target}")
        if any(not np.allclose(mean.get(key,np.zeros((3,3))),mat,atol=1e-13,rtol=0)
               for key,mat in stored_mean.items()):
            raise ValueError(f"v4 mean tensor changed for {target}")
        # Use the exact same CSV roundtrip as v4 for evaluation and S's donor fits.
        mean=stored_mean
    return donor_sign,sign,mean,support,diagnostics["reference"]


def fold(target):
    profiles,moments,anchors,due = FIT
    start = perf_counter()
    with e5run.within(due):
        donor_sign,sign,mean,support,reference = aligned_models(moments,target,anchors)
        fits = []
        zero = np.zeros((3,3))
        for e,s in sorted(donor_sign.items()):
            for frame,band,names,sites,axes,radius2,pairs in profiles[e]:
                matrices = np.array([mean.get((band,n),zero) for n in names])
                metric = v4.rotate_metric(axes*s,matrices,1.)
                scales,_ = v5.fit_scale(pairs,sites,metric,radius2)
                fits.extend(dict(embryo=e,frame=frame,band=band,cell=n,s=value)
                            for n,value in zip(names,scales,strict=True))
        fits = pd.DataFrame(fits)
        prior,inner = v5.fit_cell_scales(fits,leave_one=True)
        age_rows = moments[moments.embryo.ne(target)].copy()
        # Multiply the six entries of each symmetric tensor by the appropriate signs.
        for e,s in donor_sign.items():
            age_rows.loc[age_rows.embryo.eq(e),list(v5.LOG)] *= np.outer(s,s)[prev.TRIU]
        age = v5.fit_age(age_rows)
        matrices = pd.DataFrame(dict(band=band,cell=n,tensor_donors=support.get((band,n),0)) |
                                dict(zip(v5.LOG,mat[prev.TRIU],strict=True))
                                for (band,n),mat in sorted(mean.items()))
        ref = [dict(band=band,cell=n,center=x.tolist()) for (band,n),x in sorted(reference.items())]
        print(f"{target}: {len(fits)} donor cell-frame scale fits, {perf_counter()-start:.1f}s",flush=True)
        return (target,prev.sign_text(sign),matrices,prior,inner,age,fits,
                {e:prev.sign_text(s) for e,s in sorted(donor_sign.items())},ref)


def frozen_anchors(project):
    source = project.repo_root/PRIOR
    choices,means,donors = (load(source,n) for n in ("target_signs","average_tensors","training_signs"))
    return {e:(numeric_sign(choices.loc[choices.embryo.eq(e),"sign"].iloc[0]),
               {(row[0],row[1]):prev.symmetric(row[2:]) for row in means[means.embryo.eq(e)][
                   ["band","cell",*v5.LOG]].itertuples(index=False,name=None)},
               {r.donor:tuple(numeric_sign(r.sign)) for r in donors[donors.target.eq(e)].itertuples()})
            for e in HELD}


def train(project,out,workers):
    due = deadline(out)
    profiles,moments = collect(project,out,workers)
    anchors = frozen_anchors(project)
    with e5run.within(due), ProcessPoolExecutor(max_workers=workers,initializer=fitting_cache,
                                                initargs=(profiles,moments,anchors,due)) as pool:
        pending = [pool.submit(fold,e) for e in EMBRYOS]
        for job in as_completed(pending):
            e,sign,matrices,prior,inner,age,fits,donors,_ = job.result()
            v2run.persist(out,dict(tensors=matrices.assign(target=e).to_dict("records"),
                scale_prior=prior.assign(target=e).to_dict("records"),
                scale_training=fits.assign(target=e).to_dict("records"),
                scale_leave_donor=inner.assign(target=e).to_dict("records"),
                age_prior=age.assign(target=e).to_dict("records"),
                signs=[dict(target=e,sign=sign)],
                donor_signs=[dict(target=e,donor=d,sign=s) for d,s in donors.items()]))
    write_json(out/"training_complete.json",{"elapsed":time()-(due-DEADLINE)})


def curvature_calibration(out):
    if (out/"curvature_calibration.csv.gz").exists():
        return
    rows = []
    for radius in (3.,5.,8.,12.):
        for shift in ((0.,0.,0.),(.03,-.05,.07),(-.11,.12,.065)):
            labels,truth = v5.sphere_fixture(radius,shift)
            observed = v5.mechanism(labels,{1:"inside",2:"outside"},
                                    np.ones_like(labels,bool),np.zeros_like(labels,bool))
            for name,row in observed.items():
                expected = truth if name=="inside" else -truth
                rows.append(dict(radius=radius,dx=shift[0],dy=shift[1],dz=shift[2],side=name,
                                 expected=expected,measured=row["curvature"],
                                 relative_error=row["curvature"]/expected-1,faces=row["curvature_faces"]))
    save(out,"curvature_calibration.csv.gz",rows)


def partitions(domain,sites,target,metric,names,shell,core):
    power,solver = prev.v2.anisotropic(domain,sites,target,metric)
    smooth,_ = rc.smooth(power,len(names),sigma=2,steps=1)
    labels,clean,_ = v3.clean_sequential(smooth,target,names)
    quality = v2run.hard_result(labels,shell,core,clean)
    return power,smooth,labels,quality | dict(solver_max=solver["max_target_error"],solver_evals=solver["fine_evals"])


def parameters(project,out):
    means,scales,ages,signs = (load(out,k) for k in ("tensors","scale_prior","age_prior","signs"))
    bases,seen = stored_bases(project),all_ages(project)
    source = project.repo_root/PRIOR
    points = load(source,"frames").query('method=="FM1"').set_index(["embryo","frame","readout"]).to_dict("index")
    quality = load(source,"quality").query('method=="FM1"').set_index(["embryo","frame"]).to_dict("index")
    anchors = frozen_anchors(project)
    result = {}
    for e in EMBRYOS:
        tensors = {(r[0],r[1]):prev.symmetric(r[2:]) for r in means[means.target.eq(e)][
            ["band","cell",*v5.LOG]].itertuples(index=False,name=None)}
        if e in anchors:
            tensors = anchors[e][1]
        s_prior = scales[scales.target.eq(e)].set_index(["band","cell"])[["log_s","s_donors"]].to_dict("index")
        t_prior = ages[ages.target.eq(e)].set_index(["band","cell"]).to_dict("index")
        sign = numeric_sign(signs.loc[signs.target.eq(e),"sign"].iloc[0])
        result[e] = (tensors,s_prior,t_prior,bases[e],sign,seen[e])
    return result,points,quality


def frame_parameters(t,band,names,payload,age_enabled):
    tensors,scale_prior,age_prior,bases,sign,ages = payload
    keys = [(band,n) for n in names]
    empty = np.zeros((3,3))
    normal = np.array([tensors.get(k,empty) for k in keys])
    used = np.zeros(len(keys),dtype=bool)
    adjusted = normal.copy()
    known = [ages[t,n] for n in names]
    if age_enabled:
        for i,k in enumerate(keys):
            row = age_prior.get(k)
            if row is None or not np.isfinite(known[i]) or row["slope_donors"]<v5.AGE_DONORS:
                continue
            slope = prev.symmetric([row[c] for c in v5.LOG])
            adjusted[i] = v5.age_adjustment(normal[i],slope,known[i],row["age_mean"],row["age_min"],row["age_max"])
            used[i] = True
    axes = bases[t]*sign
    pars = [scale_prior.get(k,{"log_s":0.,"s_donors":0}) for k in keys]
    supported = np.asarray([p["s_donors"]>=v5.SCALE_DONORS for p in pars])
    scale = v5.apply_scales(np.asarray([p["log_s"] for p in pars]),supported)
    return v4.rotate_metric(axes,normal,1.),v4.rotate_metric(axes,adjusted,1.),scale,supported,known,used


def replay_record(tables,key,points,quality,q):
    pts = {r["readout"]:r for r in tables["frames"][-2:]}
    e,t = key["embryo"],key["frame"]
    hard_ok,hard_miss,hard_delta = e5run.parity(q,quality[e,t],e5run.QC_FIELDS)
    for mode in v4.MODES:
        passed,miss,delta = e5run.parity(pts[mode],points[e,t,mode],(*e5run.POINTS,"centroid_rms_um"))
        tables["replay"].append(key | dict(readout=mode,score_ok=passed,quality_ok=hard_ok,
            score_diff=miss,quality_diff=hard_miss,max_score_delta=delta,max_quality_delta=hard_delta))


def reconstruct(embryo,task,selected,arms,payload,points,quality,due):
    tables = defaultdict(list)
    start = perf_counter()
    with e5run.within(due):
        for t in selected:
            began = perf_counter()
            plan,raw,filled,names,origin,moments,_,shell,core,domain = prev.native_frame(task,t)
            band = plan["band"]
            roster = list(names.values())
            sites = np.array([moments[n][1] for n in roster])
            target = scaled_targets([moments[n][0] for n in roster],int(domain.sum()))
            truth = rc.observe(filled,names,origin,shell,core,use_reads=())
            reference = v4.face_readouts(filled,names,shell)
            truth.contacts["d050"] = reference["orthogonal"][0]
            truth_eigen = prev.output_axes(filled,names)
            true_geometry = v5.mechanism(filled,names,shell,core)
            raw_geometry = cell_geometry(raw,names,rc.GRID,None)
            base_key = v2run.frame_key(plan,"truth")
            prev.obs_records(tables,base_key,truth,reference,True)
            tables["mechanism_truth"].extend(base_key | dict(cell=n,
                raw_sphericity=raw_geometry[n]["sphericity"],
                filled_sphericity=truth.geometry[n]["sphericity"]) | g for n,g in true_geometry.items())
            fixed,aged,scale,supported,age,used = frame_parameters(
                t,band,roster,payload,any(m in arms for m in ("T","ST")))
            native_d,_ = v5.fit_scale(v5.pair_moments(filled),sites,fixed,equivalent_radius2(filled,len(names)))
            scale_for = dict(F=np.ones(len(names)),D=native_d,S=scale,T=np.ones(len(names)),ST=scale)
            base_seconds = perf_counter()-began
            for arm in arms:
                now = perf_counter()
                timing = aged if arm in ("T","ST") else fixed
                metric = v5.scale_metric(timing,scale_for[arm])
                power,smooth,labels,q = partitions(domain,sites,target,metric,names,shell,core)
                observation = rc.observe(labels,names,origin,shell,core,use_reads=())
                pre_shape = cell_geometry(power,names,rc.GRID,None)
                after_shape = observation.geometry if np.array_equal(smooth,labels) else cell_geometry(smooth,names,rc.GRID,None)
                reads = v4.face_readouts(labels,names,shell)
                observation.contacts["d050"] = reads["orthogonal"][0]
                key = v2run.frame_key(plan,arm)
                prev.obs_records(tables,key,observation,reads,q["hard_ok"])
                prev.points_record(tables,key,truth,observation,reference,reads,truth_eigen,q)
                geometry = v5.mechanism(labels,names,shell,core)
                added = dict(new_enclosed=False,new_cavity=False,new_core=False,lost_core=False)
                for i,n in enumerate(roster):
                    g,ref = geometry.get(n,{}),true_geometry[n]
                    stats = {k:g.get(k) for k in ref}
                    if not g:
                        stats.update(enclosed=False,cavity=False,core_area=0.)
                    flags = dict(new_enclosed=stats["enclosed"] and not ref["enclosed"],
                                 new_cavity=stats["cavity"] and not ref["cavity"],
                                 new_core=stats["core_area"]>0 and ref["core_area"]==0,
                                 lost_core=stats["core_area"]==0 and ref["core_area"]>0)
                    added = {k:added[k] or val for k,val in flags.items()}
                    tables["mechanism_cells"].append(key | dict(cell=n,hard_ok=q["hard_ok"],
                        pre_sphericity=pre_shape.get(n,{}).get("sphericity"),
                        smoothed_sphericity=after_shape.get(n,{}).get("sphericity"),
                        final_sphericity=observation.geometry.get(n,{}).get("sphericity")) | stats | flags)
                    s = scale_for[arm][i]
                    tables["scale_age_cells"].append(key | dict(cell=n,s=s,
                        s_supported=bool(supported[i]) if arm in ("S","ST") else arm=="D",
                        s_bound=bool(np.isclose(s,v5.LOW,rtol=0,atol=1e-10) or np.isclose(s,v5.HIGH,rtol=0,atol=1e-10)),
                        age_min=age[i],age_used=bool(used[i]) and arm in ("T","ST")))
                tables["quality"].append(key | q | added)
                if arm=="F" and embryo in HELD:
                    replay_record(tables,key,points,quality,q)
                tables["timing"].append(key | dict(seconds=perf_counter()-now,base_seconds=base_seconds))
    print(f"{embryo}: {len(selected)} frames × {len(arms)} arms, {perf_counter()-start:.1f}s",flush=True)
    return dict(tables)


def pilot_or_run(project,out,workers):
    due = deadline(out)
    curvature_calibration(out)
    tasks = prepare(project)
    manifest = load(project.repo_root/PRIOR,"plan")
    save(out,"plan.csv.gz",manifest)
    params,points,quality = parameters(project,out)
    with e5run.within(due), ProcessPoolExecutor(max_workers=workers) as pool:
        pilot = []
        for e in CALIBRATION:
            by_band = pd.DataFrame(tasks[e][0].values()).sort_values("frame").groupby("band")
            for _,stage in by_band:
                t = int(stage.iloc[len(stage)//2].frame)
                pilot.append(pool.submit(reconstruct,e,tasks[e],[t],v5.ARMS,params[e],{},{},due))
        trials = [job.result() for job in as_completed(pilot)]
        times = pd.DataFrame(row for trial in trials for row in trial["timing"])
        save(out,"pilot_timing.csv.gz",times)
        per_frame = times.groupby(["embryo","frame","band"]).agg(seconds=("seconds","sum"),base=("base_seconds","max"))
        stage = (per_frame.seconds+per_frame.base).groupby("band").quantile(.9)
        estimate = float(1.5*stage.dot(manifest.band.value_counts())/workers+1500)
        trial_names = set().union(*(t.keys() for t in trials))
        trial_bytes = sum(len(gzip.compress(pd.DataFrame(
            [row for trial in trials for row in trial.get(name,[])]).to_csv(index=False).encode()))
            for name in trial_names)
        prior_bytes = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
        estimate_bytes = int(trial_bytes*len(manifest)/len(trials)+prior_bytes+15_000_000)
        arms = v5.ARMS if estimate<due-time() and estimate_bytes<CAP else ("F","D","S")
        write_json(out/"arm_lock.json",dict(arms=arms,estimate_seconds=estimate,estimate_bytes=estimate_bytes,
                                           calibration_frames=len(trials),epoch=time()))
        print(f"Pilot locked {arms}; projected {estimate/60:.1f} min, {estimate_bytes/1e6:.1f} MB",flush=True)
        del trials
        jobs = []
        for e in HELD:
            pts = {k:v for k,v in points.items() if k[0]==e}
            qc = {k:v for k,v in quality.items() if k[0]==e}
            jobs.append(pool.submit(reconstruct,e,tasks[e],sorted(tasks[e][0]),arms,params[e],pts,qc,due))
        for job in as_completed(jobs):
            v2run.persist(out,job.result())
    write_json(out/"reconstruction_complete.json",dict(arms=arms,epoch=time()))


def geometry_summary(out):
    truth = load(out,"mechanism_truth").drop(columns="method")
    fitted = load(out,"mechanism_cells")
    columns = ["embryo","frame","band","n_cells","cell"]
    joined = fitted.merge(truth,on=columns,suffixes=("","_truth"),validate="many_to_one")
    first = truth.groupby(["band","cell","embryo"]).filled_sphericity.mean()
    sd = first.groupby(level=["band","cell"]).std().replace(0,np.nan).rename("truth_sd")
    joined = joined.join(sd,on=["band","cell"])
    joined["bias_sphericity"] = joined.final_sphericity-joined.filled_sphericity
    joined["psi_ratio_minus_one"] = joined.filled_sphericity/joined.final_sphericity-1
    joined["standardized_bias"] = joined.bias_sphericity/joined.truth_sd
    joined["abs_bias"] = joined.bias_sphericity.abs()
    for col in ("curvature","wall_fraction","core_area"):
        joined["delta_"+col] = joined[col]-joined[col+"_truth"]
    save(out,"mechanism_joined.csv.gz",joined)
    keys = ["method","band","cell","embryo"]
    good = joined[joined.hard_ok]
    by = prev.pooled(good).groupby(keys).agg(
        truth_curvature=("curvature_truth","mean"),pred_curvature=("curvature","mean"),
        delta_curvature=("delta_curvature","mean"),
        truth_wall_fraction=("wall_fraction_truth","mean"),pred_wall_fraction=("wall_fraction","mean"),
        delta_wall_fraction=("delta_wall_fraction","mean"),truth_core_area=("core_area_truth","mean"),
        pred_core_area=("core_area","mean"),delta_core_area=("delta_core_area","mean"),
        raw_sphericity=("raw_sphericity","mean"),filled_sphericity=("filled_sphericity","mean"),
        pre_sphericity=("pre_sphericity","mean"),smoothed_sphericity=("smoothed_sphericity","mean"),
        final_sphericity=("final_sphericity","mean"),bias_sphericity=("bias_sphericity","mean"),
        abs_psi_median=("abs_bias","median"),abs_psi_p95=("abs_bias",lambda s:s.quantile(.95)),
        psi_ratio_minus_one=("psi_ratio_minus_one","mean"),standardized_bias=("standardized_bias","mean"),
        truth_sd=("truth_sd","mean"),frames=("frame","size")).reset_index()
    save(out,"mechanism_embryos.csv.gz",by)
    group = by.groupby(keys[:-1])
    summary = group.mean(numeric_only=True).join(group.embryo.nunique().rename("embryos")).reset_index()
    save(out,"mechanism_summary.csv.gz",summary)
    anomalies = joined[joined[["new_enclosed","new_cavity","new_core","lost_core"]].any(axis=1)]
    save(out,"anomaly_cells.csv.gz",anomalies)


def scale_summary(out):
    cells = load(out,"scale_age_cells")
    groups = prev.pooled(cells).groupby(["method","band"])
    table = groups.agg(count=("s","size"),min_s=("s","min"),median_s=("s","median"),
                       p95_s=("s",lambda x:x.quantile(.95)),max_s=("s","max"),
                       bound_rate=("s_bound","mean"),age_coverage=("age_used","mean")).reset_index()
    table["age_judgeable"] = table.method.isin(["T","ST"]) & table.age_coverage.ge(.5)
    save(out,"scale_summary.csv.gz",table)
    paired = cells[cells.method.isin(["D","S"])].pivot(
        index=["embryo","frame","band","cell"],columns="method",values="s").reset_index()
    save(out,"scale_pairs.csv.gz",paired)
    if "ST" in set(cells.method):
        actual = cells[cells.method.eq("ST")].set_index(["embryo","frame","band","cell"]).s.sort_index()
        expected = cells[cells.method.eq("S")].set_index(["embryo","frame","band","cell"]).s.sort_index()
        pd.testing.assert_series_equal(actual,expected)
    output = []
    strata = prev.pooled(paired)
    for excluded in ("none",*HELD):
        selected = strata[strata.embryo.ne(excluded)]
        for band,group in selected.groupby("band"):
            output.append(dict(band=band,excluded=excluded,n=len(group),
                               pearson=group.D.corr(group.S),spearman=group.D.corr(group.S,method="spearman")))
    save(out,"scale_correlations.csv.gz",output)
    jack = prev.pooled(cells)
    rows = []
    for excluded in ("none",*HELD):
        for (method,band),g in jack[jack.embryo.ne(excluded)].groupby(["method","band"]):
            rows.append(dict(method=method,band=band,excluded=excluded,median_s=g.s.median(),
                             bound_rate=g.s_bound.mean(),age_coverage=g.age_used.mean()))
    save(out,"scale_evaluation_leave_one.csv.gz",rows)


def compare_replay(out,features,coords,old,pop,old_scores):
    pairs = load(out,"replay")
    count = 511*2
    matched = len(pairs)==count and not pairs.duplicated(["embryo","frame","readout"]).any()
    max_score = pairs.max_score_delta.max()
    max_quality = pairs.max_quality_delta.max()
    matched = matched and bool(pairs[["score_ok","quality_ok"]].all().all()
                               and max_score<=1e-10 and max_quality<=1e-10)
    keys = ["readout","band","family","method"]
    diffs = []
    for mode in v4.MODES:
        for band in prev.BANDS:
            for family in prev.v3.FAMILIES:
                a = prev.align_vectors(features,mode,band,family,coords)
                b = prev.align_vectors(old,mode,band,family,coords)
                for method in ("truth","template","shuffle","F"):
                    reference = "FM1" if method=="F" else method
                    x,y = a[method].to_numpy(),b[reference].to_numpy()
                    delta = np.max(np.abs(x-y),initial=0.)
                    agree = bool(np.allclose(x,y,rtol=0,atol=1e-10,equal_nan=True))
                    diffs.append(dict(readout=mode,band=band,family=family,method=method,
                                      reference=reference,matched=agree,max_delta=delta))
    table = pd.DataFrame(diffs)
    save(out,"feature_replay.csv.gz",table)
    values = ["rho","energy","energy_p95","delta","reference_iqr","B","T","beta"]
    a = pop[pop.method.eq("F")].set_index(keys)[values].sort_index()
    b = old_scores[old_scores.method.eq("FM1")].assign(method="F").set_index(keys)[values].sort_index()
    if not a.index.equals(b.index):
        raise ValueError("v4/v5 baseline score coordinates differ")
    max_rho_delta = (a.rho-b.rho).abs().max()
    matched = bool(matched and table.matched.all() and np.allclose(a,b,rtol=0,atol=1e-10,equal_nan=True))
    save(out,"replay_status.csv.gz",[dict(expected=count,observed=len(pairs),matched=matched,max_score_delta=max_score,
        max_quality_delta=max_quality,max_feature_delta=table.max_delta.max(),max_rho_delta=max_rho_delta)])
    return matched


def effects(out,features,coord,split,arms):
    plan = {"S−F":{"S":1,"F":-1}}
    if "T" in arms:
        plan.update({"T−F":{"T":1,"F":-1},"ST−S−T+F":{"ST":1,"S":-1,"T":-1,"F":1}})
    rows,omissions = [],[]
    for mode in v4.MODES:
        for band in prev.BANDS:
            for family in prev.v3.FAMILIES:
                matrices = prev.align_vectors(features,mode,band,family,coord)
                a = matrices["truth"].to_numpy()
                if not a.shape[1] or not np.isfinite(a).all():
                    continue
                vals = {}
                for m in arms:
                    if m not in matrices or not np.isfinite(matrices[m].to_numpy()).all():
                        continue
                    b = matrices[m].to_numpy()
                    cache = prev._distance_cache(a,b)
                    vals[m] = [prev._value(cache,a,b,split),*(prev._value(cache,a,b,split,[i])
                              for i in range(len(HELD)))]
                for term,contrasts in plan.items():
                    if not contrasts.keys()<=vals.keys():
                        continue
                    for metric in ("rho","beta"):
                        x = np.sum([w*np.array([r[metric] for r in vals[m]])
                                    for m,w in contrasts.items()],axis=0)
                        key = dict(readout=mode,band=band,family=family,metric=metric,term=term)
                        rows.append(key | dict(effect=x[0],loo_n=len(x)-1,
                            same_sign=int(np.count_nonzero(np.sign(x[1:])==np.sign(x[0]))),
                            loo_min=float(np.min(x[1:])),loo_max=float(np.max(x[1:]))))
                        omissions.extend(key | dict(excluded=e,effect=v) for e,v in zip(HELD,x[1:],strict=True))
    save(out,"effects.csv.gz",rows)
    save(out,"effects_loo.csv.gz",omissions)


def judgments(out,pop,quality,wrong,arms,baseline):
    read = pop[pop.band.eq("all")&pop.method.isin(arms)]
    wrong = wrong[wrong.band.eq("all")]
    rows,result = [],{}
    for mode in v4.MODES:
        family = read[read.readout.eq(mode)]
        rho = {m:g.set_index("family").rho.to_dict() for m,g in family.groupby("method")}
        support = bool(family.controls_ok.all() and family[family.method.eq("F")].scored.all())
        ok,gates = {},{}
        for m in arms:
            g = quality[quality.method.eq(m)]
            if len(g)!=511:
                raise ValueError(f"incomplete {m} reconstruction")
            fail = int((~g.hard_ok).sum())
            enclosure,cavity,core,lost = [int(g[k].sum()) for k in ("new_enclosed","new_cavity","new_core","lost_core")]
            edge = bool(wrong.loc[wrong.readout.eq(mode)&wrong.method.eq(m),"wrong_pass"].item())
            passed = bool(family.loc[family.method.eq(m),"grade"].eq("pass").all())
            ok[m] = m in ("S","T","ST") and fail==0 and enclosure==0 and cavity==0 and edge
            gates[m] = passed
            rows.append(dict(readout=mode,method=m,hard_fails=fail,new_enclosed=enclosure,new_cavity=cavity,
                             new_core=core,lost_core=lost,wrong_pass=edge,eligible=ok[m],all_pass=passed))
        step,arm,released = v5.decision(baseline and support,rho,ok,gates)
        gain = rho["F"]["shape"]-rho["D"]["shape"]
        transfer = rho["F"]["shape"]-rho["S"]["shape"]
        result[mode] = dict(step=step,arm=arm,released=released,baseline=baseline,controls=support,
                            diagnostic_gain=float(gain) if np.isfinite(gain) else None,
                            d_transfer=bool(gain>=.5 and transfer>=.5))
    save(out,"gates.csv.gz",rows)
    chosen=lambda r:(r["step"],r["arm"],r["released"])
    write_json(out/"decision.json",dict(primary="normal",rulings=result,
               disagrees=chosen(result["normal"])!=chosen(result["orthogonal"])))
    return result["normal"]


def analyze(project,out):
    arms = tuple(json.loads((out/"arm_lock.json").read_text())["arms"])
    with e5run.within(deadline(out)):
        manifest,q,points,obs,contacts,shape,net = [load(out,n) for n in
            ("plan","quality","frames","observations","contacts","shapes","net_frames")]
        if q.duplicated(["embryo","frame","method"]).any() or len(q)!=511*len(arms):
            raise ValueError("expected exactly the frozen frame cohort in every arm")
        cells = pd.read_csv(project.derived_dir/"cells.csv",usecols=["embryo","cell","mother"])
        shuffle = load(project.repo_root/prev.OLD[1],"shuffle_order").set_index(["embryo","frame"]).source.to_dict()
        times,areas = prev.temporal(out,manifest,cells,obs,contacts,shuffle)
        features = prev.features(manifest,net,shape,times,areas)
        split_groups,split,coords,old,old_scores = prev.frozen(project)
        # Keep the same frozen template feature vector in both readouts and all bands.
        original = load(project.repo_root/PRIOR,"features")
        template = original[original.method.eq("template")]
        features = pd.concat([features,template],ignore_index=True)
        save(out,"features.csv.gz",features)
        save(out,"frozen_coordinates.csv.gz",coords)
        pop,_ = prev.populations(out,features,coords,split_groups,split,arms,[])
        wrong = prev.wrong_area(out,points,times)
        prev.point_tables(out,points,q,load(out,"cells"),times)
        top = load(project.repo_root/prev.OLD[2],"edge_bias_top20")
        prev.edge_offsets(out,features,coords,top,arms)
        geometry_summary(out)
        scale_summary(out)
        effects(out,features,coords,split,arms)
        reproduced = compare_replay(out,features,coords,original,pop,load(project.repo_root/PRIOR,"population_summary"))
        result = judgments(out,pop,q,wrong,arms,reproduced)
    print(f"Selected rule {result['step']}, arm {result['arm']}, released: {result['released']}",flush=True)


def freeze(project,out,workers):
    state = json.loads((out/"decision.json").read_text())
    chosen = state["rulings"][state["primary"]]
    due = deadline(out)
    if chosen["step"]>0:
        # Re-read all donors only after the held-cohort result is committed to disk.
        profiles,moments = collect(project,out,workers)
        with e5run.within(due):
            fitting_cache(profiles,moments,{},due)
            _,_,tensor,scales,_,age,_,signs,reference = fold(NEW)
            for name,rows in (("generation_tensors",tensor),("generation_scales",scales),("generation_age",age)):
                save(out,name+".csv.gz",rows.assign(target=NEW))
            constants = dict(grid_um=rc.GRID,dt_min=project.dt_min_group1,kappa=1.,
                variance_floor=v4.VAR_FLOOR,s_bounds=[v5.LOW,v5.HIGH],s_penalty=v5.PENALTY,
                s_min_pair_faces=v5.FACE_MIN,s_min_training_embryos=v5.SCALE_DONORS,
                age_min_training_embryos=v5.AGE_DONORS,age_min_coverage=.5,age_clip="training_cell_stage_range",
                unknown_age="zero_age_term",s_normalization="clip_then_mean_one_supported",
                missing_s="one",shell="real",core="real",sites="raw_centroids",shares="raw_scaled_to_tissue",
                volume_tolerance=rc.POWER_TOL,smoothing_sigma_voxels=2,smoothing_steps=1,
                contact_area_primary="normal",contact_threshold_um2=rc.THRESHOLD,
                normal_sigma_voxels=prev.e5.GAUSS_SIGMA,normal_radius_voxels=prev.e5.GAUSS_RADIUS,
                truth_fill_um=rc.DISTANCE,curvature_sigma_voxels=v5.CURVATURE_SIGMA,
                curvature_radius_voxels=v5.CURVATURE_RADIUS,cleanup="v3_sequential",
                shape_improvement=.5,nonworse_rho_increment=.02,temporal_max_rho=1.,
                wrong_edge_limit_multiplier=2.,population_splits=512,embryos_per_split_side=7,
                stage_names=list(v2run.BANDS),preserve_signs="right_handed_centroid_reference",
                core_min_radius_um=rc.CAVITY_RADIUS_UM,core_min_voxels=rc.MIN_CAVITY_CORE_VOXELS,
                score_reference_quantile=.95,score_dispersion_limit="true_pair_iqr",
                score_shapes="marching_cubes_grid_area",score_close_axis_relative_gap=v3.CLOSE_AXIS,
                temporal_lags_frames=[1,7],split_seed=prev.v2.SEED,scale_solver_ftol=1e-12,
                scale_solver_max_iterations=160,scale_model_pinv_rcond=1e-11,
                scale_normalization_max_iterations=1024,scale_normalization_tolerance=1e-13,
                budget_seconds=DEADLINE,budget_bytes=CAP)
            repo = project.repo_root
            files = ["scripts/run_recon_v5.py","src/embryo4d/mainline/recon_v5.py",
                     "tests/test_mainline_recon_v5.py","scripts/run_recon_v4.py","scripts/run_recon_e5.py",
                     "src/embryo4d/mainline/recon_v4.py","src/embryo4d/mainline/recon_v3.py",
                     "src/embryo4d/mainline/recon_v2.py","src/embryo4d/mainline/recon_ceiling.py"]
            write_json(out/"frozen_level2.json",dict(arm=chosen["arm"],released=chosen["released"],
                primary=state["primary"],decision_step=chosen["step"],training_embryos=list(EMBRYOS),
                used_for_v5_scoring=False,constants=constants,hashes={name:digest(repo/name) for name in files},
                mean_tensors=tensor.to_dict("records"),scale_priors=scales.to_dict("records"),
                age_slopes=age.to_dict("records"),training_signs=signs,sign_reference=reference))
    proof = json.loads((out/"opening_proof.json").read_text())
    for p,original in proof["earlier"].items():
        if digest(project.repo_root/p)!=original:
            raise ValueError(f"previous artifact changed: {p}")
    size = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
    elapsed = time()-proof["epoch"]
    if size>CAP or elapsed>DEADLINE:
        raise ValueError(f"registered budget exceeded: {size} bytes, {elapsed:.1f}s")
    arms = json.loads((out/"arm_lock.json").read_text())["arms"]
    write_json(out/"complete.json",dict(elapsed_seconds=elapsed,bytes=size,arms=arms,decision=chosen,
                                        runner_sha256=digest(Path(__file__).resolve())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("train","reconstruct","analyze","freeze","all"))
    parser.add_argument("--workers",type=int,default=6,choices=range(1,9))
    args = parser.parse_args()
    project,out = config()
    if args.phase in ("all","train") and not (out/"training_complete.json").exists():
        if not (out/"opening_proof.json").exists():
            lock(project,out)
        train(project,out,args.workers)
    if args.phase in ("all","reconstruct") and not (out/"reconstruction_complete.json").exists():
        pilot_or_run(project,out,args.workers)
    if args.phase in ("all","analyze") and not (out/"decision.json").exists():
        analyze(project,out)
    if args.phase in ("all","freeze") and not (out/"complete.json").exists():
        freeze(project,out,args.workers)


if __name__=="__main__":
    main()
