#!/usr/bin/env python3
"""Execute the frozen v2 reconstruction and population development screen."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
from time import perf_counter, time

import numpy as np
import pandas as pd
from scipy import ndimage

from embryo4d.config import load_config
from embryo4d.geometry.power_formal import scaled_targets
from embryo4d.mainline import recon_ceiling as rc, recon_v2 as v2
from run_recon_ceiling import (
    BANDS, CALIBRATE, DT, EMBRYOS, check_time, digest, edge_rows, prepare, read_frame,
    save, tuning_frames, write_json,
)

OUTPUT = Path("runs/mainline_dev/recon_v2")
PREVIOUS = Path("runs/mainline_dev/recon_ceiling")
REPORT = Path("docs/reviews/2026-12-21-recon-v2-report-GPT-Sol.md")
PLAN = Path("docs/plans/2026-12-21-recon-ceiling-v2-dispatch-GPT-Sol-claude.md")
HELD = EMBRYOS[3:]
BASE = rc.METHODS
ARMS = ("A1", "A2")
LIMIT = 3*3600
DISK = 50_000_000
PASS_FIELDS = ("connected", "roster_ok", "volume_ok", "cavity_ok", "gap_ok",
               "overlap_ok", "exterior_ok", "large_ok", "recipient_ok")
ERRORS = ("truth_total", "pred_total", "miss_area", "false_area")
METRICS = list(rc.MEASURES)


def load_table(output, name):
    return pd.read_csv(output / f"{name}.csv.gz", keep_default_na=True)


def proof_and_tasks(project, output):
    registered = (output/"preregistration.md").read_bytes()
    report = (project.repo_root/REPORT).read_bytes().split("\n## 文件清单\n".encode(), 1)[0]
    if registered.rstrip() != report.rstrip():
        raise ValueError("preregistration and report differ")
    before = project.repo_root/PREVIOUS
    proof = dict(head=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                 epoch=time(), registration=sha256(registered).hexdigest(),
                 dispatch=digest(project.repo_root/PLAN),
                 previous={str(p.relative_to(before)):digest(p) for p in before.rglob("*") if p.is_file()})
    write_json(output/"opening_proof.json", proof)
    tasks = prepare(project)
    manifest = pd.DataFrame(row for task in tasks.values() for row in task[0].values())
    prev = load_table(before, "plan")
    cols = ["embryo","frame","n_cells","roster"]
    pd.testing.assert_frame_equal(manifest[cols].reset_index(drop=True), prev[cols].reset_index(drop=True))
    if len(manifest) != 617:
        raise ValueError("the v2 cohort must reproduce the 617 source frames")
    save(output, "plan.csv.gz", manifest)
    return proof, tasks


def moments_task(embryo, task, deadline):
    plans, files, roster, symbols, *_ = task
    rows = []
    for t, frame in sorted(plans.items()):
        check_time(deadline)
        raw,names,_ = read_frame(files[t], roster[t], symbols)
        moments = v2.cell_moments(raw,names)
        center,axes,scale = v2.shell_axes(moments)
        shell,core = rc.shell_and_core(raw)
        n = int(np.count_nonzero(shell & ~core))
        for cell,(count,pos,cov) in moments.items():
            normal = (pos-center) @ axes / scale
            sigma = np.sqrt(np.maximum(np.diag(axes.T @ cov @ axes), 1e-10))
            ratio = sigma / np.prod(sigma)**(1/3)
            rows.append(dict(embryo=embryo, frame=t, band=frame["band"], roster=frame["roster"],
                             cell=cell, voxels=count, capacity=n,
                             r0=ratio[0],r1=ratio[1],r2=ratio[2],
                             pos0=normal[0],pos1=normal[1],pos2=normal[2],
                             shell0=scale[0],shell1=scale[1],shell2=scale[2]))
    return rows


def collect_moments(project, output, workers):
    proof, tasks = proof_and_tasks(project, output)
    deadline = proof["epoch"] + LIMIT
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(moments_task,e,tasks[e],deadline) for e in EMBRYOS]
        records = [row for job in jobs for row in job.result()]
    save(output, "skeleton_moments.csv.gz", records)
    print(f"Input frame moments complete for {len(tasks)} embryos", flush=True)


def load_frame(t, task):
    plans, paths, roster, symbols, *_ = task
    raw, names, origin = read_frame(paths[t], roster[t], symbols)
    shell, core = rc.shell_and_core(raw)
    filled = rc.fill_truth(raw, names, shell, core)
    truth = {"d050": rc.observe(filled,names,origin,shell,core,use_reads=("d050",)),
             "old": rc.observe(raw,names,origin,shell,core,use_reads=("old",))}
    domain = shell & ~core
    moments = v2.cell_moments(raw, names)
    center, axes, lengths = v2.shell_axes(moments)
    sites = np.array([moments[n][1] for n in names.values()])
    targets = scaled_targets([moments[n][0] for n in names.values()],int(domain.sum()))
    return plans[t],truth,shell,core,domain,names,origin,sites,targets,(center,axes,lengths)


def priors(moments, embryo, *, calibrating=False):
    training = CALIBRATE if calibrating else EMBRYOS
    valid = moments[moments.embryo.isin(set(training)-{embryo})]
    cols = ["r0","r1","r2"]
    per_embryo = valid.groupby(["band","cell","embryo"])[cols].mean()
    avg = per_embryo.groupby(level=[0,1]).mean()
    return {index:row.to_numpy() for index,row in avg.iterrows()}


def reconstruct(domain, sites, targets, axes, names, stage, method, strength, prior, baseline=None):
    if method == "P2" or strength == 0:
        if baseline is not None:
            return baseline
        _,p1,_ = rc.partitions(domain,sites,targets)
    else:
        metrics = (v2.a1_metrics(sites,targets,strength) if method == "A1" else
                   v2.a2_metrics(axes,[prior.get((stage,cell),np.ones(3)) for cell in names.values()],strength))
        p1,_ = v2.anisotropic(domain,sites,targets,metrics)
    p2,_ = rc.smooth(p1,len(names),sigma=2,steps=1)
    return p2


def hard_result(grid, shell, core, info):
    info = info | dict(cavity_ok=not np.any(grid[core]),
                       gap_ok=not np.any((shell & ~core) & (grid == 0)),
                       exterior_ok=not np.any(grid[~shell]), overlap_ok=True,
                       large_ok=not info["large_fragment_failed"],
                       recipient_ok=not info["no_recipient_blocks"])
    return info | dict(hard_ok=all(info[k] for k in PASS_FIELDS))


def calibrate_e(embryo, task, prior, deadline):
    rows = []
    for t in tuning_frames(task[0]):
        check_time(deadline)
        began = perf_counter()
        plan, truth, shell, core, domain, names, origin, sites, target, (_,axes,_) = load_frame(t, task)
        _,p1,_ = rc.partitions(domain,sites,target)
        base,_ = rc.smooth(p1,len(names),sigma=2,steps=1)
        for method,strength in product(ARMS,v2.STRENGTHS):
            initial = reconstruct(domain,sites,target,axes,names,plan["band"],method,strength,prior,base)
            _,frags = v2.fragment_census(initial,len(names))
            cleaned,info = v2.clean(initial,target,frags)
            info = hard_result(cleaned,shell,core,info)
            observed = rc.named_areas(cleaned,names,rc.GRID)
            stats = v2.network(truth["d050"].contacts["d050"],observed,names.values())
            rows.append(dict(embryo=embryo, frame=t, band=plan["band"], method=method,
                             strength=strength, **info, **stats))
        for row in rows[-2*len(v2.STRENGTHS):]:
            row["seconds"] = perf_counter()-began
    print(f"{embryo} completed v2 calibration",flush=True)
    return rows


def frame_key(plan, method):
    return {k:plan[k] for k in ("embryo","frame","n_cells","band")} | dict(method=method)


def shell_fraction(obs, shell):
    previous = v2.threshold(obs.contacts["d050"])
    if not previous:
        return dict(contact_count=0,mean_area=0.,wall_fraction=0.)
    a,b = rc.interface_faces(obs.labels)
    flat = obs.labels.ravel()
    left,right = np.minimum(flat[a],flat[b]),np.maximum(flat[a],flat[b])
    boundary = ndimage.binary_dilation(~shell,rc.ball(2),border_value=1).ravel()
    base = len(obs.names)+1
    keep = np.zeros(base*base,dtype=bool)
    inverse = {cell:code for code,cell in obs.names.items()}
    for u,v in previous:
        i,j = sorted((inverse[u],inverse[v]))
        keep[i*base+j] = True
    near = (boundary[a] | boundary[b]) & keep[left.astype(int)*base+right]
    total = sum(previous.values())
    return dict(contact_count=len(previous),mean_area=total/len(previous),
                wall_fraction=np.count_nonzero(near)*rc.GRID**2/total)


def add_obs(tables,key,obs,shell):
    tables["obs"].append(key | shell_fraction(obs,shell))
    for read,contact in obs.contacts.items():
        tables["contacts"].extend(key | dict(read=read,a=a,b=b,area=area)
                                  for (a,b),area in v2.threshold(contact).items())
    for name,data in obs.geometry.items():
        tables["shape"].append(key | dict(cell=name,sphericity=data["sphericity"],
                                          elongation=data["elongation"]))


def event_flags(task, t, truth, shell, core):
    return (task[5], *rc.edge_context(truth["d050"].labels,shell,core,truth["d050"].names))


def score_arm(tables,key,grid,truth,shell,core,names,origin,target,sisters,wall,cavity,
              *, census=None):
    rows, blocks = v2.fragment_census(grid,len(names))
    if census is not None:
        if census != sum(row["fragments"] > 0 for row in rows):
            raise ValueError(f"v1 disconnected count differs for {key}: {census}")
        tables["census"].extend(key | row | dict(cell=names[row["code"]]) for row in rows)
        tables["blocks"].extend(key | dict(cell=names[block.cell],size=block.size,
                                cell_voxels=block.total, fraction=block.size/block.total,
                                attachment=block.attachment) for block in blocks)
    cleaned,info = v2.clean(grid,target,blocks)
    info = hard_result(cleaned,shell,core,info)
    tables["quality"].append(key | info)
    obs = rc.observe(cleaned,names,origin,shell,core)
    if info["connected"] != (obs.qc["disconnected"] == 0):
        raise ValueError("cleaner and observer disagree on connectivity")
    add_obs(tables,key,obs,shell)
    for read in rc.READS:
        stats,_ = rc.compare(truth[read],obs,read,names.values())
        errors = v2.wrong_area(truth[read].contacts[read],obs.contacts[read])
        tables["frames"].append(key | dict(read=read) | stats | errors)
        tables["edges"].extend(edge_rows(key | dict(read=read), truth[read].contacts[read],
                                         obs.contacts[read],key["frame"],sisters,wall,cavity))
    return info


def evaluate_e(embryo, task, prior, selected, locks, previous, deadline, *, fitted=()):
    began = perf_counter()
    tables = defaultdict(list)
    selected = set(selected)
    for t in sorted(selected if fitted else task[0]):
        check_time(deadline)
        start = perf_counter()
        plan,truth,shell,core,domain,names,origin,sites,target,ellipsoid = load_frame(t,task)
        if not fitted:
            add_obs(tables,frame_key(plan,"truth"),truth["d050"],shell)
            tables["contacts"].extend(frame_key(plan,"truth") | dict(read="old",a=a,b=b,area=x)
                                      for (a,b),x in v2.threshold(truth["old"].contacts["old"]).items())
            if t not in selected:
                continue
        sisters,wall,cavity = event_flags(task,t,truth,shell,core)
        center,axes,radius = ellipsoid
        if fitted:
            fitted_domain, fitted_origin = v2.raster_ellipsoid(center,axes,radius,int(domain.sum()),origin)
            fitted_sites = sites + (np.asarray(origin)-fitted_origin)*rc.GRID
            empty_core = np.zeros(fitted_domain.shape,dtype=bool)
            for method in fitted:
                grid = reconstruct(fitted_domain,fitted_sites,target,axes,names,plan["band"],
                                   method,locks.get(method,0.),prior)
                score_arm(tables,frame_key(plan,f"{method}_shell"),grid,truth,fitted_domain,empty_core,
                          names,fitted_origin,target,sisters,wall,cavity)
        else:
            voronoi,p1,_ = rc.partitions(domain,sites,target)
            p2,_ = rc.smooth(p1,len(names),sigma=2,steps=1)
            for m,grid in zip(BASE,(voronoi,p1,p2),strict=True):
                score_arm(tables,frame_key(plan,m),grid,truth,shell,core,names,origin,target,
                          sisters,wall,cavity,census=previous[(t,m)])
            if embryo in HELD:
                for method in ARMS:
                    grid = reconstruct(domain,sites,target,axes,names,plan["band"],
                                       method,locks[method],prior,p2)
                    score_arm(tables,frame_key(plan,method),grid,truth,shell,core,names,origin,target,
                              sisters,wall,cavity)
        tables["timing"].append(dict(embryo=embryo,frame=t,mode="shell" if fitted else "real",
                                     seconds=perf_counter()-start))
    print(f"{embryo} {'fitted shells' if fitted else 'real shells'}: "
          f"{len(selected)} frames, {perf_counter()-began:.1f}s",flush=True)
    return dict(tables)


def persist(output,tables):
    for name,rows in tables.items():
        if not rows:
            continue
        path = output/f"{name}.csv.gz"
        data = pd.DataFrame(rows)
        if path.exists():
            columns = pd.read_csv(path,nrows=0).columns
            if set(data.columns) != set(columns):
                raise ValueError(f"schema differs while appending {name}")
            data = data.reindex(columns=columns)
        save(output,path.name,data,append=True)


def templates(moments,manifest):
    result = []
    unique_frame = moments.drop_duplicates(["embryo","frame"])
    averages = unique_frame.groupby("band")[["capacity","shell0","shell1","shell2"]].mean()
    for (band,roster), group in moments.groupby(["band","roster"],sort=True):
        values = group.groupby("cell")[["voxels","pos0","pos1","pos2"]].mean().sort_index()
        shell = averages.loc[band].to_numpy()
        targets = scaled_targets(np.rint(values.voxels.to_numpy()),int(round(shell[0])))
        names = dict(enumerate(values.index,1))
        params = manifest[(manifest.band==band) & (manifest.roster==roster)]
        result.append((band,roster,shell,names,values[["pos0","pos1","pos2"]].to_numpy(),targets,
                       params[["embryo","frame","n_cells","band"]].to_dict("records")))
    return result


def template_one(spec, deadline):
    check_time(deadline)
    band,roster,shell,names,normalized,target,keys = spec
    domain,origin = v2.raster_ellipsoid(np.zeros(3),np.eye(3),shell[1:],int(target.sum()),(0,0,0))
    sites = normalized * shell[1:] - np.asarray(origin)*rc.GRID
    grid = reconstruct(domain,sites,target,np.eye(3),names,band,"P2",0.,{})
    _,blocks = v2.fragment_census(grid,len(names))
    clean,info = v2.clean(grid,target,blocks)
    obs = rc.observe(clean,names,origin,domain,np.zeros_like(domain),use_reads=("d050",))
    tables = defaultdict(list)
    for key in keys:
        add_obs(tables,key | dict(method="template"),obs,domain)
    tables["template_specs"].extend(dict(band=band,roster=roster,cell=name,target=int(n),
                                        x=float(p[0]),y=float(p[1]),z=float(p[2]),
                                        template_hard_ok=info["connected"] and info["volume_ok"])
                                    for name,p,n in zip(names.values(),sites,target,strict=True))
    return tables


def run_calibration(project, output, workers):
    proof = json.loads((output/"opening_proof.json").read_text())
    deadline = proof["epoch"] + LIMIT
    tasks = prepare(project)
    moments = load_table(output,"skeleton_moments")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(calibrate_e,e,tasks[e],priors(moments,e,calibrating=True),deadline)
                for e in CALIBRATE]
        cal = pd.DataFrame(row for job in jobs for row in job.result())
    save(output,"calibration.csv.gz",cal)
    by_e = cal.groupby(["method","strength","embryo"]).weighted_jaccard.median()
    ranks = cal.groupby(["method","strength"]).hard_ok.sum().to_frame("passes")
    ranks["jaccard"] = by_e.groupby(level=[0,1]).median()
    ranks = ranks.reset_index().sort_values(["method","passes","jaccard","strength"],
                                          ascending=[True,False,True,True])
    save(output,"calibration_ranks.csv.gz",ranks)
    frozen = ranks.groupby("method").first().strength.to_dict()
    # Calibration produces eight arms per frame. Reserve twice its measured
    # wall per worker-frame for all scoring, controls, and fitted shells.
    n_frames = sum(len(t[0]) for t in tasks.values())
    estimate = float(cal.seconds.quantile(.9)*n_frames*2/workers)
    stride = 2 if time()+estimate > deadline-300 else 1
    write_json(output/"frozen.json", dict(strength=frozen, stride=stride, epoch=time(),
               calibration_hash=digest(output/"calibration_ranks.csv.gz"), estimate_seconds=estimate))
    print(f"v2 frozen strengths {frozen}, stride={stride}, budget projection={estimate:.0f}s",flush=True)


def contacts_map(contacts):
    return {(meth,read,embryo,int(t)):dict(zip(zip(group.a,group.b,strict=True),group.area,strict=True))
            for (meth,read,embryo,t),group in contacts.groupby(["method","read","embryo","frame"],sort=False)}


def temporal(output, manifest, cells, obs, contacts):
    measurements = obs.groupby(["embryo","frame"]).method.agg(set).to_dict()
    available = contacts_map(contacts)
    mapping_rows, scores, shuffled = [], [], {}
    rng = np.random.default_rng(v2.SEED+1)
    for (embryo,band,roster),group in manifest.groupby(["embryo","band","roster"],sort=True):
        frames = np.sort(group.frame.to_numpy())
        for a,b in zip(frames,rng.permutation(frames),strict=True):
            shuffled[embryo,a] = int(b)
    for embryo,sub in manifest.groupby("embryo",sort=True):
        records = {r.frame:r for r in sub.itertuples()}
        parents = dict(cells[cells.embryo.eq(embryo)].dropna(subset=["mother"])[["cell","mother"]].itertuples(
            index=False,name=None))
        for before,early in sorted(records.items()):
            roots = set(early.roster.split(";"))
            for lag in (1,7):
                after = before+lag
                late = records.get(after)
                if late is None:
                    continue
                end = set(late.roster.split(";"))
                mapped = v2.root_mapping(roots,end,parents)
                common = measurements.get((embryo,before),set()) & measurements.get((embryo,after),set())
                meta = dict(embryo=embryo, pre_frame=before, frame=after, lag=lag, minutes=lag*DT,
                            band=early.band, same_roster=roots==end,
                            crosses_division=bool(end-roots),
                            root_cells=len(roots), late_cells=len(end), root_ok=mapped is not None)
                mapping_rows.append(meta | dict(mapping=";".join(f"{a}:{b}" for a,b in sorted((mapped or {}).items())),
                                                pre_roster=early.roster,late_roster=late.roster))
                if mapped is None:
                    continue
                for meth in sorted(common | ({"shuffle"} if "truth" in common else set())):
                    reads = ("d050",) if meth in {"template","shuffle"} else rc.READS
                    arm = "truth" if meth == "shuffle" else meth
                    a,b = (shuffled[embryo,before],shuffled[embryo,after]) if meth == "shuffle" else (before,after)
                    for read in reads:
                        first = available.get((arm,read,embryo,a),{})
                        second = v2.root_areas(available.get((arm,read,embryo,b),{}),mapped)
                        scores.append(meta | dict(method=meth,read=read) | v2.network(first,second,roots))
    return pd.DataFrame(mapping_rows), pd.DataFrame(scores), available, shuffled


def features(manifest, obs, shapes, time_scores, edge_map):
    bins = manifest.set_index(["embryo","frame"])[["band","roster"]].to_dict("index")
    values = []
    for (method,embryo),group in obs.groupby(["method","embryo"],sort=True):
        pair_count, totals = Counter(), Counter()
        for f in group.frame:
            info = bins[embryo,f]
            stage = info["band"]
            roster = info["roster"].split(";")
            pair_count.update((stage,a,b) for a,b in combinations(roster,2))
            totals.update({(stage,a,b):area for (a,b),area in
                           edge_map.get((method,"d050",embryo,f),{}).items()})
        key = dict(method=method,embryo=embryo)
        values.extend(key | dict(family="contact",feature="|".join(pair),
                                 value=totals[pair]/count/100)
                      for pair,count in pair_count.items())
        for field,unit in (("contact_count",10),("mean_area",100),("wall_fraction",.1)):
            values.append(key | dict(family="embryo",feature=field,value=float(group[field].mean()/unit)))
    for (method,embryo,stage,cell),group in shapes.groupby(["method","embryo","band","cell"],sort=True):
        for field,unit in (("sphericity",.1),("elongation",.5)):
            value = group[field].mean()/unit
            if pd.notna(value):
                values.append(dict(method=method,embryo=embryo,family="shape",
                                   feature=f"{stage}|{cell}|{field}",value=float(value)))
    chosen = time_scores[(time_scores.lag==1)&(time_scores.read=="d050")]
    for (method,embryo,stage),group in chosen.groupby(["method","embryo","band"],sort=True):
        for metric in v2.TEMPORAL:
            active = group[metric].dropna()
            if len(active):
                for summary,value in (("mean",active.mean()),("p90",active.quantile(.9))):
                    values.append(dict(method=method,embryo=embryo,family="temporal",
                                       feature=f"{stage}|{metric}|{summary}",value=float(value)))
    table = pd.DataFrame(values)
    # Static summaries are unchanged by this temporal permutation.
    static = table[(table.method=="truth")&(table.family!="temporal")].assign(method="shuffle")
    return pd.concat([table,static],ignore_index=True)


def population(vectors, methods, cohorts, *, details):
    summaries, split_rows, delta_rows = [],[],[]
    for cohort,embryos in cohorts.items():
        partitions = v2.splits(len(embryos))
        names = np.asarray(embryos)
        a,b = partitions
        groups = pd.DataFrame(dict(
            draw=np.arange(len(a)), a=[";".join(x) for x in names[a]],
            b=[";".join(x) for x in names[b]]))
        indi = {m for m in methods if m not in ARMS and not m.startswith(("A1_","A2_"))
                or cohort == "held14"}
        for family in v2.FAMILIES:
            family_data = vectors[(vectors.family==family)&vectors.embryo.isin(embryos)]
            columns = ["embryo","feature","value"]
            truth = family_data[family_data.method=="truth"][columns].pivot(
                index="embryo",columns="feature",values="value").reindex(embryos).dropna(axis=1)
            methods_order = ("template","shuffle",*sorted(indi))
            result = {}
            for method in methods_order:
                pivot = family_data[family_data.method==method][columns].pivot(
                    index="embryo",columns="feature",values="value").reindex(index=embryos,columns=truth.columns)
                key = dict(cohort=cohort,family=family,method=method,features=truth.shape[1])
                if not truth.shape[1] or pivot.isna().any().any():
                    result[method] = key | dict(assessment="incomplete",pass_energy=False,pass_dispersion=False)
                    continue
                scores,delta = v2.distribution(truth.to_numpy(),pivot.to_numpy(),partitions)
                threshold = scores.reference.quantile(.95)
                value = scores.energy_scaled.median()
                iqr = delta.reference.quantile(.75)-delta.reference.quantile(.25)
                displacement = delta.delta.median()
                result[method] = key | dict(assessment="scored",energy=value,energy_p95=threshold,
                                            energy_ratio=value/threshold if threshold else
                                            (0. if not value else np.inf),
                                            delta=displacement,reference_iqr=iqr,
                                            pass_energy=value <= threshold+1e-12,
                                            pass_dispersion=abs(displacement) <= iqr+1e-12)
                if details:
                    split_rows.append(pd.concat([groups,scores],axis=1).assign(**key))
                    delta_rows.append(delta.assign(embryo_i=names[delta.i],embryo_j=names[delta.j],**key))
            applicable = ("template","shuffle") if family == "temporal" else ("template",)
            controls = {control: result[control]["assessment"]=="scored" and not
                        (result[control]["pass_energy"] and result[control]["pass_dispersion"])
                        for control in ("template","shuffle")}
            for method,row in result.items():
                if method in controls:
                    grade = "detected" if controls[method] else "undetected"
                elif row["assessment"]!="scored" or not all(controls[c] for c in applicable):
                    grade = "indeterminate"
                else:
                    grade = "pass" if row["pass_energy"] and row["pass_dispersion"] else "fail"
                summaries.append(row | dict(grade=grade,template_detected=controls["template"],
                                             shuffle_detected=controls["shuffle"]))
    return (pd.DataFrame(summaries),pd.concat(split_rows,ignore_index=True) if details else None,
            pd.concat(delta_rows,ignore_index=True) if details else None)


def read_analysis(output,project):
    manifest = load_table(output,"plan")
    cells = pd.read_csv(project.derived_dir/"cells.csv",usecols=["embryo","cell","mother"])
    obs,shapes,contacts = (load_table(output,x) for x in ("obs","shape","contacts"))
    root,temporal_rows,edge_map,shuffled = temporal(output,manifest,cells,obs,contacts)
    vectors = features(manifest,obs,shapes,temporal_rows,edge_map)
    return root,temporal_rows,vectors,shuffled


def winner_and_arms(output, temporal_rows, population_summary):
    frames = load_table(output,"frames")
    quality = load_table(output,"quality")
    selected = frames[(frames.read=="d050")&frames.embryo.isin(HELD)]
    coverage = quality[quality.embryo.isin(HELD)]
    base_connected = coverage[coverage.method=="P2"].set_index(["embryo","frame"]).connected
    table = population_summary[population_summary.cohort=="held14"]
    base = selected[selected.method=="P2"].set_index(["embryo","frame"])[METRICS]
    records, pairs, deltas = [],[],[]
    for method in ("P2",*ARMS):
        per = selected[selected.method==method].set_index(["embryo","frame"])[METRICS]
        diff = (per-base).reset_index().assign(method=method)
        pairs.append(diff)
        medians = diff.groupby("embryo")[METRICS].median()
        deltas.append(medians.reset_index().assign(method=method))
        grades = table[table.method==method]
        valid = grades[grades.grade.isin(["pass","fail"])]
        ratios = valid.energy_ratio
        record = dict(method=method,jaccard=per.groupby("embryo").weighted_jaccard.median().median(),
                      jaccard_pair=medians.weighted_jaccard.median(),
                      hard_fails=int((~coverage[coverage.method==method].hard_ok).sum()),
                      families_pass=int(grades.grade.eq("pass").sum()),families_finite=len(valid),
                      energy_ratio=ratios.median(),temporal_grade=grades[grades.family=="temporal"].grade.iloc[0])
        if method == "P2":
            baseline = record
        else:
            record["area_improved"] = record["jaccard_pair"] < -1e-12
            record["population_improved"] = (len(valid)==baseline["families_finite"] and (
                record["families_pass"]>baseline["families_pass"] or
                record["families_pass"]==baseline["families_pass"] and
                record["energy_ratio"] < baseline["energy_ratio"]-1e-12))
            connected = coverage[coverage.method==method].set_index(["embryo","frame"]).connected
            record["new_connectivity_fails"] = int((base_connected & ~connected).sum())
            record["no_new_hard_fails"] = (record["hard_fails"] <= baseline["hard_fails"]
                                           and not record["new_connectivity_fails"])
            time = temporal_rows[(temporal_rows.read=="d050")&temporal_rows.embryo.isin(HELD)
                                 &(temporal_rows.lag==1)&temporal_rows.method.isin(["truth","P2",method])]
            temporal_median = time.groupby(["method","embryo"]).weighted_jaccard.median().groupby(level=0).median()
            record["temporal_jaccard"] = temporal_median[method]
            record["temporal_limit"] = 2*temporal_median["truth"]
            record["temporal_ok"] = (record["temporal_grade"] not in {"fail","indeterminate"}
                                     or record["temporal_grade"] == baseline["temporal_grade"])
            record["temporal_ok"] &= (temporal_median[method] <= max(2*temporal_median["truth"],
                                                                   temporal_median["P2"])+1e-12)
            record["decision"] = "保留" if all(record[k] for k in ("area_improved","population_improved",
                                          "no_new_hard_fails","temporal_ok")) else "停用"
        records.append(record)
    ranks = pd.DataFrame(records)
    winner = ranks[ranks.method.isin(ARMS)].sort_values(["hard_fails","families_pass","jaccard","method"],
                                                       ascending=[True,False,True,True]).method.iloc[0]
    return winner,ranks,pd.concat(pairs,ignore_index=True),pd.concat(deltas,ignore_index=True)


def summed_ratios(table, keys):
    result = table.groupby(keys,observed=True)[list(ERRORS)].sum().reset_index()
    for metric,denominator in (("miss","truth_total"),("false","pred_total")):
        result[f"{metric}_ratio"] = result[f"{metric}_area"].div(
            result[denominator].where(result[denominator]>0))
    return result


def error_tables(output,edges,frames):
    keys = ["method","read","embryo"]
    out = [summed_ratios(frames.assign(area_band="all"),[*keys,"area_band"])]
    for band in v2.BINS[1:]:
        lower,upper = {"2-10":(2,10),"10-50":(10,50),"50+":(50,np.inf)}[band]
        truth = edges.true_um2.where(edges.true_um2.between(lower,upper,inclusive="left"),0.)
        pred = edges.pred_um2.where(edges.pred_um2.between(lower,upper,inclusive="left"),0.)
        expanded = edges[keys].assign(area_band=band,truth_total=truth,pred_total=pred,
                                    miss_area=truth.where(edges.loss,0.),false_area=pred.where(edges.gain,0.))
        out.append(summed_ratios(expanded,[*keys,"area_band"]))
    embryos = pd.concat(out,ignore_index=True)
    save(output,"wrong_area_embryos.csv.gz",embryos)
    summary = embryos.groupby(["method","read","area_band"])[["miss_ratio","false_ratio"]].median().reset_index()
    save(output,"wrong_area_summary.csv.gz",summary)

    criteria = ["method","read","embryo","cell_a","cell_b"]
    switches = []
    for direction in ("gain","loss"):
        present = edges.loc[edges[direction],criteria+["frame"]].sort_values([*criteria,"frame"])
        present["run"] = present.groupby(criteria).frame.diff().ne(1).cumsum()
        runs = present.groupby([*criteria,"run"]).frame.agg(first="min",last="max",frames="size").reset_index()
        switches.append(runs.drop(columns="run").assign(direction=direction))
    save(output,"wrong_edge_runs.csv.gz",pd.concat(switches,ignore_index=True))

    names = {"all":np.ones(len(edges),dtype=bool),"shell":edges.at_shell,
             "cavity":edges.near_cavity,"sisters":edges.recent_sisters,
             "false":edges.gain,"other":~(edges.at_shell|edges.near_cavity|edges.recent_sisters|edges.gain)}
    layers = []
    for layer,mask in names.items():
        row = edges[mask].groupby(keys).agg(n=("abs_error_um2","size"),absolute=("abs_error_um2","sum"),
                                   median=("abs_error_um2","median"),union=("union_um2","sum"),
                                   gains=("gain","sum"),losses=("loss","sum")).reset_index()
        layers.append(row.assign(layer=layer))
    save(output,"edge_layers_embryos.csv.gz",pd.concat(layers,ignore_index=True))
    return embryos


def time_tables(output, rows):
    cuts = [rows.assign(stratum="all"),rows[rows.same_roster & rows.lag.eq(1)].assign(stratum="same_roster"),
            rows[rows.crosses_division].assign(stratum="crosses_division"),
            rows[~rows.crosses_division].assign(stratum="no_division")]
    layers = pd.concat(cuts,ignore_index=True)
    keep = [*v2.TEMPORAL,"binary_jaccard"]
    keys = ["method","read","lag","stratum","band"]
    pooled = pd.concat([layers,layers.assign(band="all")],ignore_index=True)
    by_embryo = pooled.groupby([*keys,"embryo"])[keep].median().reset_index()
    save(output,"temporal_embryos.csv.gz",by_embryo)
    summary = by_embryo.groupby(keys)[keep].median().reset_index()
    save(output,"temporal_summary.csv.gz",summary)
    reference = rows[(rows.method=="truth")&(rows.read=="d050")&rows.same_roster&rows.lag.eq(1)]
    return summed_ratios(reference,["embryo"])


def shell_pairs(output,frames,quality):
    keys = ["embryo","frame","read"]
    selected = frames[frames.method.str.endswith("_shell")]
    differences = []
    for name,group in selected.groupby("method"):
        method = name.removesuffix("_shell")
        base = frames[frames.method.eq(method)].set_index(keys)[METRICS+["miss_ratio","false_ratio"]]
        other = group.set_index(keys)[base.columns]
        delta = (other-base.reindex(other.index)).reset_index().assign(method=method)
        differences.append(delta)
    combined = pd.concat(differences,ignore_index=True)
    save(output,"shell_paired_frames.csv.gz",combined)
    save(output,"shell_paired_embryos.csv.gz",
         combined.groupby(["method","read","embryo"])[METRICS+["miss_ratio","false_ratio"]].median().reset_index())


def old_variant_pairs(output, frames):
    selection = frames[frames.read.eq("old") & frames.embryo.isin(HELD)]
    keys = ["embryo", "frame"]
    baseline = selection[selection.method == "P2"].set_index(keys)[METRICS]
    differences = []
    for method in ARMS:
        variant = selection[selection.method == method].set_index(keys)[METRICS]
        differences.append((variant - baseline).reset_index().assign(method=method, read="old"))
    paired = pd.concat(differences, ignore_index=True)
    by_embryo = paired.groupby(["method", "read", "embryo"])[METRICS].median().reset_index()
    save(output, "anisotropic_old_pairs.csv.gz", paired)
    save(output, "anisotropic_old_pair_embryos.csv.gz", by_embryo)


def grades_and_summaries(output,frames,quality,pop,wrong,reference,stride):
    keys = ["method","read","embryo"]
    by_e = frames.groupby(keys)[METRICS].median().reset_index()
    save(output,"embryos.csv.gz",by_e)
    stages = frames.groupby([*keys,"band"])[METRICS].median().reset_index()
    save(output,"stage_embryos.csv.gz",stages)
    save(output,"stages.csv.gz",stages.groupby(["method","read","band"])[METRICS].median().reset_index())
    flags = [*PASS_FIELDS,"hard_ok"]
    quality_by_embryo = quality.groupby(["method","embryo"])[flags].agg(["sum","size"])
    quality_by_embryo.columns = ["_".join(col) for col in quality_by_embryo.columns]
    save(output,"quality_embryos.csv.gz",quality_by_embryo.reset_index())
    save(output,"hard_failures.csv.gz",quality[~quality.hard_ok])
    wrong = wrong[wrong.area_band.eq("all") & wrong.read.eq("d050")]
    decisions = []
    for method, group in quality.groupby("method"):
        cohort = "held14" if method.startswith(("A1","A2")) else "all17"
        embryos = HELD if cohort=="held14" else EMBRYOS
        judged = pop[pop.method.eq(method) & pop.cohort.eq(cohort)]
        total = int(len(group))
        passed = int(group.hard_ok.sum())
        failed = int(judged.grade.eq("fail").sum())
        indeterminate = int(judged.grade.eq("indeterminate").sum())
        miss, false = wrong[wrong.method.eq(method)][["miss_ratio","false_ratio"]].median()
        miss_limit, false_limit = 2*reference[reference.embryo.isin(embryos)][["miss_ratio","false_ratio"]].median()
        wrong_pass = bool(miss<=miss_limit and false<=false_limit)
        decisions.append(dict(method=method,cohort=cohort,frames=total,hard_pass=passed,
                              hard_fail=total-passed,pop_pass=int(judged.grade.eq("pass").sum()),
                              pop_fail=failed,pop_indeterminate=indeterminate, miss=miss,false=false,
                              miss_limit=miss_limit,false_limit=false_limit,wrong_pass=wrong_pass,
                              all_frames=stride==1,release=total==passed and not failed and wrong_pass and stride==1))
    save(output,"release.csv.gz",decisions)


def selected_frames(task,stride):
    return sorted(task[0])[::stride]


def run_full(project, output, workers):
    begun = perf_counter()
    proof = json.loads((output/"opening_proof.json").read_text())
    lock = json.loads((output/"frozen.json").read_text())
    deadline = proof["epoch"]+LIMIT
    locks,stride = lock["strength"],lock["stride"]
    if lock["calibration_hash"] != digest(output/"calibration_ranks.csv.gz"):
        raise ValueError("calibration evidence changed after freezing")
    if (output/"frames.csv.gz").exists():
        raise FileExistsError("v2 already has observations")
    tasks = prepare(project)
    moments = load_table(output,"skeleton_moments")
    manifest = load_table(output,"plan")
    old = load_table(project.repo_root/PREVIOUS,"frames")
    old = old[(old.read=="d050")&(old.site=="centroid")]
    prev = {(r.embryo,r.frame,r.method):int(round(r.disconnected*r.n_cells)) for r in old.itertuples()}
    parent = {e:priors(moments,e) for e in EMBRYOS}
    jobs = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for embryo,task in tasks.items():
            before = {(t,m):prev[(embryo,t,m)] for t in task[0] for m in BASE}
            futures = pool.submit(evaluate_e,embryo,task,parent[embryo],selected_frames(task,stride),
                                  locks,before,deadline)
            jobs[futures] = embryo
        for spec in templates(moments,manifest):
            jobs[pool.submit(template_one,spec,deadline)] = "template"
        n_template = 0
        for job in as_completed(jobs):
            key = jobs.pop(job)
            persist(output,job.result())
            n_template += key=="template"
    print(f"Real-shell evaluation and {n_template} template reconstructions complete",flush=True)
    _,temporal_rows,vectors,_ = read_analysis(output,project)
    cohorts = dict(all17=EMBRYOS,held14=HELD)
    population_summary,_,_ = population(vectors,BASE+ARMS,cohorts,details=False)
    winner,arms,paired,pair_embryos = winner_and_arms(output,temporal_rows,population_summary)
    save(output,"anisotropic_ranking.csv.gz",arms)
    save(output,"anisotropic_pairs.csv.gz",paired[paired.method.isin(ARMS)])
    save(output,"anisotropic_pair_embryos.csv.gz",pair_embryos[pair_embryos.method.isin(ARMS)])
    write_json(output/"fitted_selection.json",dict(method=winner,epoch=time()))
    print(f"Fitted-shell comparator frozen: {winner}",flush=True)
    del temporal_rows,vectors,paired,pair_embryos
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(evaluate_e,e,task,parent[e],selected_frames(task,stride),locks,{},deadline,
                            fitted=("P2",winner) if e in HELD else ("P2",)):e
                for e,task in tasks.items()}
        for job in as_completed(jobs):
            jobs.pop(job)
            persist(output,job.result())
    check_time(deadline)
    summarize_run(output,project,winner,stride)
    files = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
    if files > DISK:
        raise ValueError(f"v2 evidence is {files} bytes, above the cap")
    for name,h in proof["previous"].items():
        if digest(project.repo_root/PREVIOUS/name)!=h:
            raise ValueError(f"v1 evidence changed: {name}")
    check_time(deadline)
    write_json(output/"complete.json",dict(total_seconds=time()-proof["epoch"],
               evaluation_seconds=perf_counter()-begun,bytes=files,stride=stride,
               calibration_seconds=lock["epoch"]-proof["epoch"],shell_comparator=winner))


def summarize_run(output,project,winner,stride):
    root,temporal_rows,vectors,shuffled = read_analysis(output,project)
    save(output,"root_pairs.csv.gz",root)
    save(output,"temporal_pairs.csv.gz",temporal_rows)
    save(output,"features.csv.gz",vectors)
    save(output,"shuffle_order.csv.gz",[dict(embryo=e,frame=a,source=b) for (e,a),b in shuffled.items()])
    methods = BASE+ARMS+("P2_shell",f"{winner}_shell")
    pop, draws, deltas = population(vectors,methods,dict(all17=EMBRYOS,held14=HELD),details=True)
    save(output,"population_summary.csv.gz",pop)
    save(output,"population_draws.csv.gz",draws)
    save(output,"population_pair_distances.csv.gz",deltas)
    frames, quality, edges = (load_table(output,x) for x in ("frames","quality","edges"))
    wrong = error_tables(output,edges,frames)
    reference = time_tables(output,temporal_rows)
    save(output,"same_roster_reference_embryos.csv.gz",reference)
    grades_and_summaries(output,frames,quality,pop,wrong,reference,stride)
    shell_pairs(output,frames,quality)
    old_variant_pairs(output,frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","calibrate","run","all"))
    parser.add_argument("--workers",default=6,type=int,choices=range(1,9))
    args = parser.parse_args()
    project = load_config()
    if (project.embryos,project.seg_voxel_um,project.dt_min_group1)!=(EMBRYOS,rc.GRID,DT):
        parser.error("expected the frozen CShaper cohort, grid, and clock")
    output = project.repo_root/OUTPUT
    output.mkdir(exist_ok=True)
    if not (output/"preregistration.md").exists():
        report = (project.repo_root/REPORT).read_bytes()
        (output/"preregistration.md").write_bytes(report.split("\n## 文件清单\n".encode(),1)[0].rstrip()+b"\n")
    if args.phase in {"prepare","all"}:
        collect_moments(project,output,args.workers)
    if args.phase in {"calibrate","all"}:
        run_calibration(project,output,args.workers)
    if args.phase in {"run","all"}:
        run_full(project,output,args.workers)


if __name__ == "__main__":
    main()
