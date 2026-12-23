#!/usr/bin/env python3
"""Run the frozen two-arm reconstruction v3 development diagnosis."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter, time

import numpy as np
import pandas as pd

from embryo4d.config import load_config
from embryo4d.mainline import recon_ceiling as rc, recon_v2 as v2, recon_v3 as v3
import run_recon_v2 as trial
from run_recon_ceiling import check_time, digest, edge_rows, prepare, save, write_json

OUTPUT = Path("runs/mainline_dev/recon_v3")
PREVIOUS = (Path("runs/mainline_dev/recon_ceiling"), Path("runs/mainline_dev/recon_v2"))
PLAN = Path("docs/plans/2026-12-21-recon-v3-dispatch-GPT-Sol-claude.md")
REPORT = Path("docs/reviews/2026-12-21-recon-v3-report-GPT-Sol.md")
HELD = trial.HELD
TRACE = {("Sample11",39), ("Sample20",21)}
DEADLINE = 3*3600
CAP = 50_000_000
STRENGTH = .5
SHAPES = ("sphericity","elongation")
load = trial.load_table


def registration(repo):
    original = (repo/REPORT).read_bytes()
    return original.split("\n## 文件清单\n".encode(),1)[0].rstrip()+b"\n"


def opening(project, output):
    root = project.repo_root
    reg = output/"preregistration.md"
    if not reg.exists():
        with reg.open("xb") as f:
            f.write(registration(root))
    if reg.read_bytes() != registration(root):
        raise ValueError("frozen registration differs from report")
    proof = dict(head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip(),
                 start_epoch=time(), registration=digest(reg), dispatch=digest(root/PLAN),
                 source={str(path.relative_to(root)):digest(path) for path in
                         (Path(__file__).resolve(),Path(v3.__file__).resolve())},
                 previous={str(path.relative_to(root)):digest(path) for parent in PREVIOUS
                           for path in sorted((root/parent).rglob("*")) if path.is_file()})
    prior = root/PREVIOUS[1]
    v2_lock = json.loads((prior/"frozen.json").read_text())
    if v2_lock["strength"]["A2"] != STRENGTH or v2_lock["stride"] != 1:
        raise ValueError("v2 A2 lock differs from v3 plan")
    write_json(output/"opening_proof.json",proof)
    return proof


def evaluate(embryo, task, prior, axis_prior, original_quality, deadline):
    began = perf_counter()
    tables = defaultdict(list)
    previous_axes = previous_lengths = previous_ratios = previous_t = None
    last = None
    for t in sorted(task[0]):
        check_time(deadline)
        start = perf_counter()
        packet = trial.load_frame(t,task)
        plan,truth,shell,core,domain,names,origin,sites,target,(_,axes,lengths) = packet
        observed = v2.cell_moments(truth["old"].labels,names)
        ratios = {}
        for name,(_,_,cov) in observed.items():
            sigmas = np.sqrt(np.maximum(np.diag(axes.T @ cov @ axes),1e-10))
            ratios[name] = sigmas/np.prod(sigmas)**(1/3)
        for name,ratio in ratios.items():
            if not np.allclose(ratio,axis_prior[t,name],atol=1e-10,rtol=1e-10):
                raise ValueError(f"target-axis ruler differs from v2 moments for {embryo}:{t}:{name}")
        if previous_t is not None and t-previous_t == 1:
            assignment = v3.axis_assignment(previous_axes,axes)
            shell_swap = assignment != (0,1,2)
            previous_close = v3.near_axis(previous_lengths)
            close = v3.near_axis(lengths)
            cos = np.abs(previous_axes.T@axes)
            key = dict(embryo=embryo,pre_frame=previous_t,frame=t,band=plan["band"],shell_swap=shell_swap,
                       shell_near=previous_close or close, permutation=";".join(map(str,assignment)),
                       worst_matched_cos=min(cos[i,j] for i,j in enumerate(assignment)))
            tables["axis_shell"].append(key)
            for name in sorted(previous_ratios.keys() & ratios.keys()):
                a,b = previous_ratios[name], ratios[name]
                close_cell = v3.near_axis(a) or v3.near_axis(b)
                changed = not np.array_equal(np.argsort(-a,kind="stable"),np.argsort(-b,kind="stable"))
                tables["axis_cells"].append(key | dict(cell=name,cell_near=close_cell,cell_rank_changed=changed,
                                                       pre0=a[0],pre1=a[1],pre2=a[2],now0=b[0],now1=b[1],now2=b[2]))
        previous_axes,previous_lengths,previous_ratios,previous_t = axes,lengths,ratios,t

        sisters,wall,cavity = trial.event_flags(task,t,truth,shell,core)
        trace = (embryo,t) in TRACE
        for method in v3.METHODS:
            table = [ratios[n] if method=="O" else prior.get((plan["band"],n),np.ones(3)) for n in names.values()]
            metric = v2.a2_metrics(axes,table,STRENGTH)
            p1,solver = v2.anisotropic(domain,sites,target,metric)
            p2,_ = rc.smooth(p1,len(names),sigma=2,steps=1)
            cleaned,info,chain = v3.clean_sequential(p2,target,names,trace=trace)
            key = trial.frame_key(plan,method)
            qc = trial.hard_result(cleaned,shell,core,info)
            tables["quality"].append(key | qc | dict(solver_max=solver["max_target_error"],
                                                      solver_evals=solver["fine_evals"]))
            if trace:
                older = v3.original_receivers(p2,names)
                tables["cleanup_trace"].extend(key | row | dict(v2_snapshot_recipient=older.get(row["block"],""))
                                               for row in chain)
                if method == "A2c":
                    _,fragments = v2.fragment_census(p2,len(names))
                    old_grid,old_info = v2.clean(p2,target,fragments)
                    replay = trial.hard_result(old_grid,shell,core,old_info)
                    expected = original_quality[t]
                    for field in ("connected","moved_fragment_voxels","large_blocks","hard_ok"):
                        if replay[field] != expected[field]:
                            raise ValueError(f"v2 failure-frame replay differs at {embryo}:{t}:{field}")
                    old_cells,_ = v2.fragment_census(old_grid,len(names))
                    new_cells,_ = v2.fragment_census(cleaned,len(names))
                    tables["cleanup_cases"].append(key | dict(
                        v2_hard_ok=replay["hard_ok"],v2_connected=replay["connected"],
                        v2_moved=replay["moved_fragment_voxels"],v3_hard_ok=qc["hard_ok"],
                        v3_connected=qc["connected"],v3_moved=qc["moved_fragment_voxels"],
                        v2_remaining=";".join(names[r["code"]] for r in old_cells if r["fragments"]),
                        v3_remaining=";".join(names[r["code"]] for r in new_cells if r["fragments"])))
            obs = rc.observe(cleaned,names,origin,shell,core)
            if qc["connected"] != (obs.qc["disconnected"] == 0):
                raise ValueError("post-cleaning connectivity does not reproduce")
            if qc["hard_ok"]:
                trial.add_obs(tables,key,obs,shell)
            for read in rc.READS:
                stats,detail = rc.compare(truth[read],obs,read,names.values())
                errors = v2.wrong_area(truth[read].contacts[read],obs.contacts[read])
                key_read = key | dict(read=read,hard_ok=qc["hard_ok"])
                tables["frames"].append(key_read | stats | errors)
                for row in detail:
                    values = {}
                    for field in SHAPES:
                        a,b = row[f"truth_{field}"],row[f"pred_{field}"]
                        values[f"truth_{field}"],values[f"pred_{field}"] = a,b
                        values[f"bias_{field}"] = None if a is None or b is None else b-a
                    tables["cell_scores"].append(key_read | dict(cell=row["cell"]) | values)
                tables["edges"].extend(edge_rows(key_read,truth[read].contacts[read],obs.contacts[read],
                                                 t,sisters,wall,cavity))
        tables["timing"].append(dict(embryo=embryo,frame=t,seconds=perf_counter()-start))
        last = t
    print(f"{embryo}: {len(task[0])} frames through {last}, {perf_counter()-began:.1f}s",flush=True)
    return dict(tables)


def reconstruct(project,output,workers):
    if (output/"opening_proof.json").exists():
        raise FileExistsError("v3 reconstruction already started")
    proof = opening(project,output)
    deadline = proof["start_epoch"]+DEADLINE
    tasks = prepare(project)
    parent = project.repo_root/PREVIOUS[1]
    manifest = load(parent,"plan")
    manifest = manifest[manifest.embryo.isin(HELD)].reset_index(drop=True)
    actual = pd.DataFrame(row for e in HELD for row in tasks[e][0].values())
    keycols = ["embryo","frame","n_cells","roster","band"]
    pd.testing.assert_frame_equal(manifest[keycols],actual[keycols].reset_index(drop=True))
    if len(manifest) != 511:
        raise ValueError("target cohort must have exactly 511 frames")
    save(output,"plan.csv.gz",manifest)
    moments = load(parent,"skeleton_moments")
    original = load(parent,"quality")
    original = original[original.method=="A2"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {}
        for e in HELD:
            ratios = {(r.frame,r.cell):np.asarray([r.r0,r.r1,r.r2]) for r in
                      moments[moments.embryo==e].itertuples()}
            old = original[original.embryo==e].set_index("frame").to_dict("index")
            job = pool.submit(evaluate,e,tasks[e],trial.priors(moments,e),ratios,old,deadline)
            jobs[job] = e
        for job in as_completed(jobs):
            jobs.pop(job)
            trial.persist(output,job.result())
    check_time(deadline)
    save(output,"reconstruction_complete.csv.gz",[dict(seconds=time()-proof["start_epoch"],frames=len(manifest))])


def fixed_reference(parent):
    original = load(parent,"features")
    fixed = original[original.embryo.isin(HELD) & original.method.isin(["truth","template","shuffle"])]
    library = load(parent,"population_draws")
    library = library[(library.cohort=="held14")&(library.method=="A2")]
    groups = library[library.family.eq("contact")][["draw","a","b"]].sort_values("draw").reset_index(drop=True)
    if len(groups) != 512 or groups.draw.duplicated().any():
        raise ValueError("invalid v2 split reference")
    for _,subset in library.groupby("family"):
        pd.testing.assert_frame_equal(groups,subset[groups.columns].sort_values("draw").reset_index(drop=True))
    named = {name:i for i,name in enumerate(HELD)}
    sides = []
    for left,right in zip(groups.a,groups.b,strict=True):
        a,b = left.split(";"),right.split(";")
        if len(set(a))!=7 or len(set(b))!=7 or set(a)&set(b):
            raise ValueError("split membership is not a disjoint 7+7 pair")
        sides.append(([named[e] for e in a],[named[e] for e in b]))
    split_a,split_b = np.asarray(sides).transpose(1,0,2)
    return fixed,groups,(split_a,split_b),library


def population(output, features, groups, split, old):
    references, predictions = {},{}
    summary,draws,deltas,coordinates = [],[],[],[]
    names = np.asarray(HELD)
    for family,count in v3.FAMILIES.items():
        subset = features[features.family.eq(family)]
        truth = (subset[subset.method.eq("truth")].pivot(index="embryo",columns="feature",values="value")
                 .reindex(HELD).dropna(axis=1))
        if truth.shape[1] != count:
            raise ValueError(f"frozen feature dimension differs for {family}")
        references[family] = truth
        coordinates.extend(dict(family=family,index=i,feature=name) for i,name in enumerate(truth.columns))
        old_ref = old[old.family.eq(family)].sort_values("draw").reference
        family_runs = []
        for method in ("template","shuffle",*v3.METHODS):
            key = dict(family=family,method=method,dimensions=count)
            pred = (subset[subset.method.eq(method)].pivot(index="embryo",columns="feature",values="value")
                    .reindex(index=HELD,columns=truth.columns))
            predictions[method,family] = pred
            missing = int(pred.isna().sum().sum())
            if missing:
                family_runs.append(key | dict(missing_coordinates=missing,scored=False,dual_pass=False))
                continue
            distance,pairs = v2.distribution(truth.to_numpy(),pred.to_numpy(),split)
            if not np.allclose(old_ref,distance.reference,rtol=0,atol=1e-12):
                raise ValueError(f"v2 true-energy reference differs for {family}")
            energy = distance.energy_scaled.median()
            p95 = distance.reference.quantile(.95)
            delta = pairs.delta.median()
            iqr = pairs.reference.quantile(.75)-pairs.reference.quantile(.25)
            pass_energy,pass_dispersion = energy<=p95+1e-12,abs(delta)<=iqr+1e-12
            family_runs.append(key | dict(missing_coordinates=0,scored=True,energy=energy,energy_p95=p95,
                                          delta=delta,reference_iqr=iqr,pass_energy=pass_energy,
                                          pass_dispersion=pass_dispersion,dual_pass=pass_energy and pass_dispersion))
            draws.append(pd.concat([groups,distance],axis=1).assign(**key))
            deltas.append(pairs.assign(embryo_i=names[pairs.i],embryo_j=names[pairs.j],**key))
        controls = {row["method"]:row["scored"] and not row["dual_pass"] for row in family_runs[:2]}
        controls_ok = controls["template"] and (family!="temporal" or controls["shuffle"])
        for row in family_runs:
            method = row["method"]
            if method in controls:
                grade = "detected" if controls[method] else "undetected"
            else:
                grade = ("pass" if row["dual_pass"] else "fail") if row["scored"] and controls_ok else "indeterminate"
            summary.append(row | dict(grade=grade,controls_ok=controls_ok,
                                      template_detected=controls["template"],shuffle_detected=controls["shuffle"]))
    table = pd.DataFrame(summary)
    save(output,"population_summary.csv.gz",table)
    save(output,"population_draws.csv.gz",pd.concat(draws,ignore_index=True))
    save(output,"population_pair_distances.csv.gz",pd.concat(deltas,ignore_index=True))
    save(output,"frozen_coordinates.csv.gz",coordinates)
    return table,references,predictions


def bias(output,references,predictions):
    rows,jack,edge_coords,norms = [],[],[],[]
    b_lookup = {}
    for family in ("contact","shape"):
        truth = references[family]
        for method in v3.METHODS:
            pred = predictions[method,family]
            for band in ("all",*trial.BANDS):
                cols = list(truth.columns if band=="all" else
                            truth.columns[truth.columns.str.startswith(band+"|")])
                a,b = truth[cols],pred[cols]
                key = dict(family=family,method=method,band=band)
                if not cols or b.isna().any().any():
                    rows.append(key | dict(embryos=len(HELD),dimensions=len(cols),status="incomplete"))
                    continue
                result,leave = v3.decompose(a.to_numpy(),b.to_numpy())
                rows.append(key | dict(status="scored") | result)
                b_lookup[family,method,band] = result["B"]
                jack.extend(key | dict(excluded=e,T=t,B=b0,B_over_T=ratio)
                            for e,(t,b0,ratio) in zip(HELD,leave,strict=True))
                norm = np.sqrt(((b-a)**2).mean(axis=1))
                norms.extend(key | dict(embryo=e,residual_rms=value) for e,value in norm.items())
            if family=="contact":
                error = pred-truth
                edge_coords.append(pd.DataFrame(dict(feature=truth.columns,method=method,
                     bias_um2=100*error.mean().where(error.notna().all()),
                     true_mean_um2=100*truth.mean(),true_sd_um2=100*truth.std(ddof=1))))
    long = pd.concat(edge_coords,ignore_index=True)
    pivot = long.pivot(index=["feature","true_mean_um2","true_sd_um2"],columns="method",values="bias_um2")
    pivot = pivot.rename(columns=lambda x:f"bias_{x}_um2").reset_index()
    if len(pivot) != v3.FAMILIES["contact"]:
        raise ValueError("contact offset family lost frozen coordinates")
    pivot[["band","cell_a","cell_b"]] = pivot.feature.str.split("|",expand=True)
    pivot["a2c_abs"] = pivot.bias_A2c_um2.abs()
    pivot = pivot.sort_values(["a2c_abs","feature"],ascending=[False,True])
    save(output,"systematic.csv.gz",rows)
    save(output,"systematic_jackknife.csv.gz",jack)
    save(output,"systematic_norms.csv.gz",norms)
    save(output,"edge_bias_all.csv.gz",pivot)
    save(output,"edge_bias_top20.csv.gz",pivot.head(20))
    return b_lookup


def temporal_analysis(output,manifest,parent,project,obs,shape,contacts):
    gold_obs=load(parent,"obs")
    gold_obs=gold_obs[gold_obs.method.eq("truth")&gold_obs.embryo.isin(HELD)]
    gold_contacts=load(parent,"contacts")
    gold_contacts=gold_contacts[gold_contacts.method.eq("truth")&gold_contacts.embryo.isin(HELD)]
    people = pd.read_csv(project.derived_dir/"cells.csv",usecols=["embryo","cell","mother"])
    combined = pd.concat([gold_contacts,contacts],ignore_index=True)
    root,times,edge_map,_ = trial.temporal(output,manifest,people,pd.concat([gold_obs,obs]),combined)
    times=times[times.method.ne("shuffle")]
    keys=["method","embryo","read","pre_frame","frame"]
    fields=[*v2.TEMPORAL,"binary_jaccard",*trial.ERRORS]
    v2_times=load(parent,"temporal_pairs")
    v2_times=v2_times[v2_times.method.eq("truth")&v2_times.embryo.isin(HELD)]
    pd.testing.assert_frame_equal(
        times[times.method.eq("truth")].set_index(keys)[fields].sort_index(),
        v2_times.set_index(keys)[fields].sort_index(),check_exact=False,atol=1e-12,rtol=1e-12)
    save(output,"root_pairs.csv.gz",root)
    save(output,"temporal_pairs.csv.gz",times)
    trial.time_tables(output,times)
    root_edges=[]
    all_obs=pd.concat([gold_obs,obs]).groupby(["embryo","frame"]).method.agg(set).to_dict()
    for r in root[root.root_ok].itertuples():
        mapping=dict(p.split(":") for p in r.mapping.split(";"))
        common=all_obs.get((r.embryo,r.pre_frame),set()) & all_obs.get((r.embryo,r.frame),set())
        for method in sorted(common):
            for read in rc.READS:
                first=edge_map.get((method,read,r.embryo,r.pre_frame),{})
                second=v2.root_areas(edge_map.get((method,read,r.embryo,r.frame),{}),mapping)
                key=dict(embryo=r.embryo,method=method,read=read,pre_frame=r.pre_frame,frame=r.frame,
                         lag=r.lag,band=r.band,crosses_division=r.crosses_division)
                root_edges.extend(key | dict(root_a=a,root_b=b,early_um2=first.get((a,b),0.),
                                              late_um2=second.get((a,b),0.))
                                  for a,b in sorted(first.keys()|second.keys()))
    save(output,"root_contact_areas.csv.gz",root_edges)
    predicted_time = times[times.method.isin(v3.METHODS)]
    return trial.features(manifest,obs,shape,predicted_time,edge_map),combined,pd.concat([gold_obs,obs])


def shape_summary(output,cell_scores):
    metrics = [f"bias_{m}" for m in SHAPES]
    keys = ["method","read","embryo","band","frame"]
    passed = cell_scores[cell_scores.hard_ok]
    by_frame = passed.groupby(keys)[metrics].median().reset_index()
    by_frame = pd.concat([by_frame,by_frame.assign(band="all")],ignore_index=True)
    within = by_frame.groupby(keys[:-1])[metrics].median().reset_index()
    save(output,"shape_bias_frames.csv.gz",by_frame)
    save(output,"shape_bias_embryos.csv.gz",within)
    save(output,"shape_bias_summary.csv.gz",within.groupby(["method","read","band"])[metrics].median().reset_index())

    base = ["method","read","embryo","cell"]
    values = [f"{source}_{m}" for source in ("truth","pred") for m in SHAPES]
    rows = passed.sort_values([*base,"frame"]).copy()
    prev = rows.groupby(base)[["frame","band",*values]].shift(1)
    good = rows.frame.sub(prev.frame).eq(1)
    adjacent = rows.loc[good,[*base,"frame","band"]].assign(pre_frame=prev.loc[good,"frame"].astype(int),
                                                           band=prev.loc[good,"band"])
    for field in SHAPES:
        truth_delta = rows.loc[good,f"truth_{field}"]-prev.loc[good,f"truth_{field}"]
        pred_delta = rows.loc[good,f"pred_{field}"]-prev.loc[good,f"pred_{field}"]
        adjacent[f"truth_jump_{field}"] = truth_delta.abs()
        adjacent[f"pred_jump_{field}"] = pred_delta.abs()
        adjacent[f"jump_bias_{field}"] = pred_delta.abs()-truth_delta.abs()
        adjacent[f"delta_error_{field}"] = (pred_delta-truth_delta).abs()
    save(output,"shape_jumps_cells.csv.gz",adjacent)
    metrics = [x for x in adjacent.columns if "_jump_" in x or x.startswith(("jump_bias_","delta_error_"))]
    by_frame = adjacent.groupby(keys)[metrics].median().reset_index()
    pooled = pd.concat([by_frame,by_frame.assign(band="all")])
    grouped = pooled.groupby(keys[:-1])[metrics]
    within = grouped.median().join(grouped.quantile(.95).add_suffix("_p95")).reset_index()
    save(output,"shape_jumps_frames.csv.gz",by_frame)
    save(output,"shape_jumps_embryos.csv.gz",within)
    summary_fields = metrics+[m+"_p95" for m in metrics]
    save(output,"shape_jumps_summary.csv.gz",
         within.groupby(["method","read","band"])[summary_fields].median().reset_index())


def descriptions(output,contacts,obs):
    table=contacts.copy()
    table["area_band"]=table.area.map(v2.area_band)
    table["founder_a"]=table.a.map(v3.lineage_group)
    table["founder_b"]=table.b.map(v3.lineage_group)
    founders=np.sort(table[["founder_a","founder_b"]].to_numpy(str),axis=1)
    table[["founder_a","founder_b"]]=founders
    keys=["method","read","embryo","frame","band"]
    within=table[table.founder_a.ne(table.founder_b)]
    groups=[*keys,"founder_a","founder_b"]
    network=within.groupby(groups).area.agg(n="size",area_um2="sum").reset_index()
    counts=table.groupby([*keys,"area_band"]).area.agg(n="size",area_um2="sum").reset_index()
    planned=obs[["method","embryo","frame","band"]].drop_duplicates()
    coverage=(pd.concat([planned,planned.assign(band="all")])
              .groupby(["method","embryo","band"]).size().rename("supported_frames"))
    save(output,"founder_edges.csv.gz",network)
    save(output,"edge_size_frames.csv.gz",counts)
    for name,data,last in (("founder_edges",network,["founder_a","founder_b"]),("edge_size",counts,["area_band"])):
        pooled=pd.concat([data,data.assign(band="all")])
        by=pooled.groupby(["method","read","embryo","band",*last])[["n","area_um2"]].sum().reset_index()
        if name=="edge_size":
            empty=pd.MultiIndex.from_product([list(rc.READS),v2.BINS[1:]],names=["read","area_band"]).to_frame(index=False)
            keys=coverage.reset_index().merge(empty,how="cross").drop(columns="supported_frames")
        else:
            roster = pooled[["read","band",*last]].drop_duplicates()
            keys = coverage.reset_index().merge(roster,on="band").drop(columns="supported_frames")
        by=keys.merge(by,how="left").fillna({"n":0,"area_um2":0.})
        by=by.join(coverage,on=["method","embryo","band"])
        by["mean_n"]=by.n/by.supported_frames
        by["mean_area_um2"]=by.area_um2/by.supported_frames
        save(output,f"{name}_embryos.csv.gz",by)
        summary=by.groupby(["method","read","band",*last])[["mean_n","mean_area_um2"]].median().reset_index()
        save(output,f"{name}_summary.csv.gz",summary)


def decide(output, quality, wrong, scores, offsets, parent, manifest):
    reference = load(parent,"same_roster_reference_embryos")
    reference = reference[reference.embryo.isin(HELD)]
    miss_limit,false_limit = 2*reference[["miss_ratio","false_ratio"]].median()
    all_coords = all(scores[scores.method.isin(v3.METHODS)].scored)
    controls = bool(scores.controls_ok.all())
    baseline = wrong[wrong.area_band.eq("all")&wrong.read.eq("d050")]
    flags = [*trial.PASS_FIELDS,"hard_ok"]
    sizes=quality.groupby(["method","embryo"])[flags].agg(["sum","size"])
    sizes.columns = ["_".join(col) for col in sizes.columns]
    save(output,"quality_embryos.csv.gz",sizes.reset_index())
    save(output,"hard_failures.csv.gz",quality[~quality.hard_ok])
    potential=[]
    for method in v3.METHODS:
        group=quality[quality.method.eq(method)]
        scored=scores[scores.method.eq(method)]
        rates=baseline[baseline.method.eq(method)][["miss_ratio","false_ratio"]].median()
        if len(group)!=len(manifest) or group.duplicated(["embryo","frame"]).any():
            raise ValueError("method coverage differs from 511 planned frames")
        n=len(group)
        count=int(group.hard_ok.sum())
        good_families=int(scored.grade.eq("pass").sum())
        enough=(n-count)/n<=.01
        wrong_pass=bool(rates.miss_ratio<=miss_limit and rates.false_ratio<=false_limit)
        potential.append(dict(method=method,frames=n,passes=count,failures=n-count,valid=enough,
                              pop_pass=good_families,pop_fail=int(scored.grade.eq("fail").sum()),
                              pop_indeterminate=int(scored.grade.eq("indeterminate").sum()),
                              miss=rates.miss_ratio,false=rates.false_ratio,miss_limit=miss_limit,false_limit=false_limit,
                              wrong_pass=wrong_pass, shape_pass=bool(scored[scored.family=="shape"].dual_pass.iloc[0]),
                              release=bool(method=="A2c" and count==n and good_families==len(v3.FAMILIES) and wrong_pass)))
    table=pd.DataFrame(potential)
    save(output,"release.csv.gz",table)
    valid=bool(table.valid.all())
    support=controls and all_coords
    a2c=potential[0]["release"]
    o_shape=potential[1]["shape_pass"]

    def fewer_bias(band):
        current=offsets.get(("contact","O",band),np.nan)
        baseline=offsets.get(("contact","A2c",band),np.nan)
        return bool(np.isfinite([current,baseline]).all() and current<=.5*baseline)

    full,early=fewer_bias("all"),fewer_bias("4–8")
    conclusion=v3.route(valid,support,a2c,o_shape,full,early)
    write_json(output/"decision.json",dict(branch=conclusion,arms_valid=valid,controls_detected=controls,
               coordinates_complete=all_coords,a2c_release=a2c,o_shape_pass=o_shape,
               contact_B_halved=full,early_contact_B_halved=early))
    return conclusion


def analyze(project,output):
    began=perf_counter()
    proof=json.loads((output/"opening_proof.json").read_text())
    check_time(proof["start_epoch"]+DEADLINE)
    root=project.repo_root
    if not (output/"reconstruction_complete.csv.gz").exists():
        raise FileNotFoundError("the 511-frame reconstruction stage has not completed")
    manifest,quality,frames,cell_scores,edges,obs,shape,contacts=(
        load(output,n) for n in ("plan","quality","frames","cell_scores","edges","obs","shape","contacts"))
    predicted,combined,gold_and_obs=temporal_analysis(output,manifest,root/PREVIOUS[1],project,obs,shape,contacts)
    fixed,groups,split,old=fixed_reference(root/PREVIOUS[1])
    tagged=pd.concat([predicted,fixed],ignore_index=True)
    save(output,"features.csv.gz",tagged)
    scores,reference,pred=population(output,tagged,groups,split,old)
    offsets=bias(output,reference,pred)
    shape_summary(output,cell_scores)
    descriptions(output,combined,gold_and_obs)
    wrong=trial.error_tables(output,edges,frames)
    cols=["method","read","embryo","band"]
    strat=frames.groupby(cols+["hard_ok"])[list(rc.MEASURES)].median().reset_index()
    save(output,"point_embryos.csv.gz",strat)
    save(output,"point_summary.csv.gz",strat.groupby(["method","read","band","hard_ok"])[
         list(rc.MEASURES)].median().reset_index())
    conclusion=decide(output,quality,wrong,scores,offsets,root/PREVIOUS[1],manifest)
    size=sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
    if size>CAP:
        raise ValueError(f"v3 data exceeded the disk cap at {size} bytes")
    for name,h in proof["previous"].items():
        if digest(root/name)!=h:
            raise ValueError(f"prior artifact changed: {name}")
    check_time(proof["start_epoch"]+DEADLINE)
    prep=load(output,"reconstruction_complete").iloc[0]
    write_json(output/"complete.json",dict(compute_seconds=float(prep.seconds)+perf_counter()-began,
               elapsed_seconds=time()-proof["start_epoch"],analysis_seconds=perf_counter()-began,
               bytes=size,branch=conclusion,frames=len(manifest),
               analysis_runner_sha256=digest(Path(__file__).resolve())))
    print(f"Frozen decision: {conclusion}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("reconstruct","analyze","all"))
    parser.add_argument("--workers",type=int,default=6,choices=range(1,9))
    args=parser.parse_args()
    project=load_config()
    if (project.embryos,project.seg_voxel_um,project.dt_min_group1)!=(trial.EMBRYOS,rc.GRID,trial.DT):
        parser.error("expected frozen CShaper cohort, clock and grid")
    output=project.repo_root/OUTPUT
    output.mkdir(exist_ok=True)
    if args.phase in {"reconstruct","all"}:
        reconstruct(project,output,args.workers)
    if args.phase in {"analyze","all"}:
        analyze(project,output)


if __name__=="__main__":
    main()
