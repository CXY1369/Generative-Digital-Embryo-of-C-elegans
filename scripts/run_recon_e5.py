#!/usr/bin/env python3
"""Run the E5 diagnostic with a verified in-memory A2c replay barrier."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import json
from pathlib import Path
import signal
import subprocess
from time import perf_counter, time
import zlib

import numpy as np
import pandas as pd
from scipy import ndimage

from embryo4d.config import load_config
from embryo4d.geometry.power_formal import scaled_targets
from embryo4d.mainline import recon_ceiling as rc, recon_e5 as e5, recon_v2 as v2, recon_v3 as v3
import run_recon_v2 as trial
import run_recon_v3 as prior
from run_recon_ceiling import digest, edge_rows, prepare, save, write_json
from run_recon_v2 import load_table as load

OUTPUT = Path("runs/mainline_dev/recon_e5")
PLAN = Path("docs/plans/2026-12-21-recon-e5-dispatch-GPT-Sol-claude.md")
REPORT = Path("docs/reviews/2026-12-21-recon-e5-report-GPT-Sol.md")
OLD = (*prior.PREVIOUS,Path("runs/mainline_dev/recon_v3"))
HELD = prior.HELD
DEADLINE = 3*3600
SIZE_CAP = 50_000_000
STRENGTH = .5
SHAPES = ("sphericity","elongation")
POINTS = rc.MEASURES + ("truth_total","pred_total","miss_area","false_area","miss_ratio","false_ratio")
QC_FIELDS = (*trial.PASS_FIELDS,"hard_ok","large_blocks","no_recipient_blocks",
             "moved_fragment_voxels","bridge_blocks","bridge_voxels","balance_moves",
             "balance_lower_bound","balance_rounds","max_target_error","solver_max","solver_evals")
EARLY = trial.BANDS[:2]


def _expired(signum, frame):
    raise TimeoutError("E5 exceeded the registered three-hour deadline")


@contextmanager
def within(deadline):
    previous = signal.signal(signal.SIGALRM,_expired)
    signal.setitimer(signal.ITIMER_REAL,max(deadline-time(),.001))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,previous)


def registered(repo):
    doc=(repo/REPORT).read_bytes()
    return doc.split("\n## 基线复现\n".encode(),1)[0].rstrip()+b"\n"


def open_run(project, output):
    root=project.repo_root
    reg=output/"preregistration.md"
    if not reg.exists():
        with reg.open("xb") as f:
            f.write(registered(root))
    if reg.read_bytes()!=registered(root):
        raise ValueError("E5 registration does not agree with the frozen report")
    proof=dict(head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip(),
               start_epoch=time(),preregistration=digest(reg),dispatch=digest(root/PLAN),
               prior={str(p.relative_to(root)):digest(p) for directory in OLD
                      for p in sorted((root/directory).rglob("*")) if p.is_file()},
               code={str(p.relative_to(root)):digest(p)
                     for p in (Path(__file__).resolve(),Path(e5.__file__).resolve())})
    write_json(output/"opening_proof.json",proof)
    return proof


def snapshot(path,method):
    frame=load(path,"frames")
    frame=frame[frame.method.eq(method)].set_index(["embryo","frame","read"])
    q=load(path,"quality")
    q=q[q.method.eq(method)].set_index(["embryo","frame"])
    return frame.to_dict("index"),q.to_dict("index")


def partition(domain, sites, target, metric, names, shell, core):
    power, solver=v2.anisotropic(domain,sites,target,metric)
    smoothed,_=rc.smooth(power,len(names),sigma=2,steps=1)
    labels,clean,_=v3.clean_sequential(smoothed,target,names)
    safety=trial.hard_result(labels,shell,core,clean)
    return labels,safety | dict(solver_max=solver["max_target_error"],solver_evals=solver["fine_evals"])


def prior_metric(axes,names,ratios,band):
    return v2.a2_metrics(axes,[ratios.get((band,n),np.ones(3)) for n in names.values()],STRENGTH)


def errors(truth,obs,read):
    stats,details=rc.compare(truth,obs,read,truth.names.values())
    return stats | v2.wrong_area(truth.contacts[read],obs.contacts[read]),details


def parity(values,expected,fields):
    actual=np.asarray([np.nan if values[name] is None else values[name] for name in fields],dtype=float)
    old=np.asarray([expected[name] for name in fields],dtype=float)
    equal=np.isclose(actual,old,rtol=1e-10,atol=1e-10,equal_nan=True)
    failures=";".join(name for i,name in enumerate(fields) if not equal[i])
    finite=np.isfinite(actual)&np.isfinite(old)
    max_diff=float(np.max(np.abs(actual[finite]-old[finite]),initial=0.))
    return not failures,failures,max_diff


def replay_e(embryo,task,ratios,point_ref,quality_ref,deadline):
    started=perf_counter()
    rows,cache=[],{}
    with within(deadline):
        for t in sorted(task[0]):
            plan,truth,shell,core,domain,names,origin,sites,target,(_,axes,_)=trial.load_frame(t,task)
            labels,q=partition(domain,sites,target,prior_metric(axes,names,ratios,plan["band"]),names,shell,core)
            obs=rc.observe(labels,names,origin,shell,core)
            qc_ok,q_diff,q_max=parity(q,quality_ref[t],QC_FIELDS)
            checks=[]
            for read in rc.READS:
                result,_=errors(truth[read],obs,read)
                ok,diff,maximum=parity(result,point_ref[t,read],POINTS)
                rows.append(dict(embryo=embryo,frame=t,band=plan["band"],read=read,score_ok=ok,
                                 quality_ok=qc_ok,score_diff=diff,quality_diff=q_diff,
                                 score_max_delta=maximum,quality_max_delta=q_max))
                checks.append(ok)
            if qc_ok and all(checks):
                packed=zlib.compress(labels.tobytes(),1)
                cache[t]=(labels.shape,packed,q)
    print(f"{embryo} A2c replay {len(cache)}/{len(task[0])}, {perf_counter()-started:.1f}s",flush=True)
    return rows,cache


def centers(obs,names):
    return np.asarray([[obs.geometry.get(name,{}).get(k,np.nan) for k in ("x","y","z")]
                       for name in names.values()])


def counts(obs,names):
    return np.asarray([round(obs.geometry[name]["volume"]/rc.GRID**3) for name in names.values()],dtype=int)


def roster_record(plan,method,*,reused=False):
    return trial.frame_key(plan,method) | dict(reused_A2c=reused)


def point_read(tables,key,obs,truth,shell,q,names,context):
    sisters,wall,bubble=context
    hard=bool(q["hard_ok"])
    tables["quality"].append(key | q)
    if hard:
        trial.add_obs(tables,key,obs,shell)
    truth_centers=centers(truth["d050"],names)
    predicted_centers=centers(obs,names)
    distance=np.linalg.norm(predicted_centers-truth_centers,axis=1)
    rms=float(np.sqrt(np.mean(distance**2))) if np.isfinite(distance).all() else None
    for read in rc.READS:
        metrics,details=errors(truth[read],obs,read)
        read_key=key | dict(read=read,hard_ok=hard)
        tables["frames"].append(read_key | metrics | dict(centroid_rms_um=rms))
        for cell,row,delta in zip(sorted(names.values()),details,distance,strict=True):
            if row["cell"]!=cell:
                raise ValueError("point shape and centroid orders differ")
            data={}
            for field in SHAPES:
                a,b=row[f"truth_{field}"],row[f"pred_{field}"]
                data[f"truth_{field}"],data[f"pred_{field}"]=a,b
                data[f"bias_{field}"]=None if a is None or b is None else b-a
            tables["cell_scores"].append(read_key | data | dict(cell=cell,centroid_error_um=delta))
        tables["edges"].extend(edge_rows(read_key,truth[read].contacts[read],obs.contacts[read],
                                         key["frame"],sisters,wall,bubble))
    return predicted_centers


def accounting(tables,key,truth,obs,domain,names):
    raw,filled=truth["old"],truth["d050"]
    r,f,a=centers(raw,names),centers(filled,names),centers(obs,names)
    raw_n,filled_n=counts(raw,names),counts(filled,names)
    for i,name in enumerate(names.values()):
        metrics=dict(cell=name,raw_voxels=raw_n[i],filled_voxels=filled_n[i],
                     raw_share=raw_n[i]/raw_n.sum(),filled_share=filled_n[i]/filled_n.sum(),
                     share_diff=filled_n[i]/filled_n.sum()-raw_n[i]/raw_n.sum(),
                     raw_to_filled_um=np.linalg.norm(r[i]-f[i]),raw_to_A2c_um=np.linalg.norm(r[i]-a[i]),
                     filled_to_A2c_um=np.linalg.norm(f[i]-a[i]))
        for prefix,points in (("raw",r),("filled",f),("A2c",a)):
            metrics.update({f"{prefix}_{axis}_um":value for axis,value in zip("xyz",points[i],strict=True)})
        tables["account_cells"].append(key | metrics)
    tables["account_frames"].append(key | dict(domain_voxels=int(domain.sum()),
        raw_unfilled=np.count_nonzero(domain & (raw.labels==0))/domain.sum(),
        filled_unfilled=np.count_nonzero(domain & (filled.labels==0))/domain.sum(),
        A2c_unfilled=np.count_nonzero(domain & (obs.labels==0))/domain.sum()))


def reread(tables,key,truth,obs,names,shell,core):
    raw,filled=truth["old"],truth["d050"]
    alternatives={}
    for d in e5.DISTANCES:
        if d==.50:
            alternatives[d]=filled.contacts["d050"]
        else:
            grid=rc.fill_labels(raw.labels,names,shell,d)
            grid[core]=0
            alternatives[d]=rc.named_areas(grid,names,rc.GRID)
    pred=obs.contacts["d050"]
    gold_correct, gold_q=e5.normal_areas(filled.labels,names,set(v2.threshold(alternatives[.50])))
    pred_correct, pred_q=e5.normal_areas(obs.labels,names,set(v2.threshold(pred)))
    for role,diag in (("truth",gold_q),("A2c",pred_q)):
        tables["normal_qc"].append(key | dict(role=role,selected_faces=diag["selected_faces"],zero_faces=diag["zero_faces"]))
    legacy1,legacy2=raw.contacts["old"],obs.contacts["old"]
    union=set(pred)|set(legacy1)|set(legacy2)
    for mapping in alternatives.values():
        union.update(mapping)
    for a,b in sorted(union):
        p=(a,b)
        face,zero=gold_q["edge_faces"].get(p,(0,0))
        p_face,p_zero=pred_q["edge_faces"].get(p,(0,0))
        tables["readout_edges"].append(key | dict(a=a,b=b,truth_d025=alternatives[.25].get(p,0.),
            truth_d050=alternatives[.50].get(p,0.),truth_d075=alternatives[.75].get(p,0.),
            A2c_d050=pred.get(p,0.),truth_old=legacy1.get(p,0.),A2c_old=legacy2.get(p,0.),
            truth_normal=gold_correct.get(p,0.),A2c_normal=pred_correct.get(p,0.),
            truth_faces=face,truth_zero_faces=zero,A2c_faces=p_face,A2c_zero_faces=p_zero))


def shape_geometry(tables,key,truth,names,sites,shell_axes,moments):
    labels=truth.labels
    for code,box in enumerate(ndimage.find_objects(labels,max_label=len(names)),1):
        name=names[code]
        _,position,cov=moments[name]
        mask=labels[box]==code
        origin=np.asarray([sl.start for sl in box])
        a,a_near,a_dist=e5.boundary_position(mask,sites[code-1]/rc.GRID-origin)
        b,b_near,b_dist=e5.boundary_position(mask,position/rc.GRID-origin)
        _,vectors=np.linalg.eigh(cov)
        axes=vectors[:,::-1]
        degrees=np.degrees(np.arccos(np.clip(np.abs(axes.T@shell_axes),0.,1.)))
        tables["geometry_cells"].append(key | dict(cell=name,raw_inside=a,filled_inside=b,
            raw_near_boundary=a_near,filled_near_boundary=b_near,
            raw_boundary_um=a_dist*rc.GRID,filled_boundary_um=b_dist*rc.GRID,
            convexity=e5.convexity(mask),major_shell0_deg=degrees[0,0],major_shell1_deg=degrees[0,1],
            major_shell2_deg=degrees[0,2],middle_shell1_deg=degrees[1,1],minor_shell2_deg=degrees[2,2]))


def experiment_e(embryo,task,ratios,cache,deadline):
    started=perf_counter()
    tables=defaultdict(list)
    with within(deadline):
        for t in sorted(task[0]):
            start=perf_counter()
            plan,truth,shell,core,domain,names,origin,sites,target,(_,axes,_)=trial.load_frame(t,task)
            shape,packed,q=cache.pop(t)
            base=np.frombuffer(zlib.decompress(packed),dtype=np.uint8).reshape(shape)
            measured=rc.observe(base,names,origin,shell,core)
            context=trial.event_flags(task,t,truth,shell,core)
            baseline=roster_record(plan,e5.BASELINE)
            records=defaultdict(list)
            point_read(records,baseline,measured,truth,shell,q,names,context)
            for name,rows in records.items():
                tables[name].extend(rows)
            accounting(tables,baseline,truth,measured,domain,names)
            reread(tables,baseline,truth,measured,names,shell,core)
            if plan["band"] not in EARLY:
                for method in e5.ARMS:
                    for name,rows in records.items():
                        tables[name].extend(row | dict(method=method,reused_A2c=True) for row in rows)
            else:
                moments=v2.cell_moments(truth["d050"].labels,names)
                goal=centers(truth["d050"],names)
                share_target=scaled_targets(counts(truth["d050"],names),int(domain.sum()))
                metric=prior_metric(axes,names,ratios,plan["band"])
                full=np.asarray([e5.full_metric(moments[n][2]) for n in names.values()])
                shape_geometry(tables,baseline,truth["d050"],names,sites,axes,moments)
                arm_input={"C":(goal,target,metric),"V":(sites,share_target,metric),
                           "CV":(goal,share_target,metric),"O_full":(goal,share_target,full)}
                first=None
                for method in e5.ARMS:
                    if method=="F":
                        if first is None:
                            raise ValueError("F requires the initial CV output")
                        apply=e5.feedback(goal,first)
                        arm_input["F"]=(apply,share_target,metric)
                        displacement=np.linalg.norm(apply-goal,axis=1)
                        tables["feedback_steps"].extend(baseline | dict(method="F",cell=n,displacement_um=delta,
                              observed=bool(np.isfinite(row).all()),site_x=position[0],
                              site_y=position[1],site_z=position[2])
                              for n,delta,row,position in zip(names.values(),displacement,first,apply,strict=True))
                    locations,desired,cost=arm_input[method]
                    labels,quality=partition(domain,locations,desired,cost,names,shell,core)
                    observation=rc.observe(labels,names,origin,shell,core)
                    current=point_read(tables,roster_record(plan,method),observation,truth,shell,quality,names,context)
                    if method=="CV":
                        first=current
            tables["timing"].append(dict(embryo=embryo,frame=t,band=plan["band"],seconds=perf_counter()-start))
    print(f"{embryo} E5 diagnostic {len(task[0])} frames, {perf_counter()-started:.1f}s",flush=True)
    return dict(tables)


def reconstruct(project,output,workers):
    proof=open_run(project,output)
    deadline=proof["start_epoch"]+DEADLINE
    source=project.repo_root/OLD[-1]
    jobs=prepare(project)
    manifest=pd.DataFrame(row for e in HELD for row in jobs[e][0].values())
    gold=load(source,"plan")
    columns=["embryo","frame","band","n_cells","roster"]
    pd.testing.assert_frame_equal(manifest[columns],gold[columns])
    if manifest.band.value_counts().to_dict()!={"4–8":237,"9–16":163,"17–24":111}:
        raise ValueError("unexpected E5 stage roster")
    save(output,"plan.csv.gz",manifest)
    moments=load(project.repo_root/OLD[1],"skeleton_moments")
    points,quality=snapshot(source,e5.BASELINE)
    cache,checks={},[]
    with within(deadline), ProcessPoolExecutor(max_workers=workers) as pool:
        handles={}
        for e in HELD:
            p={(t,r):points[e,t,r] for t in jobs[e][0] for r in rc.READS}
            q={t:quality[e,t] for t in jobs[e][0]}
            handle=pool.submit(replay_e,e,jobs[e],trial.priors(moments,e),p,q,deadline)
            handles[handle]=e
        for future in as_completed(handles):
            e=handles.pop(future)
            rows,labels=future.result()
            checks.extend(rows)
            cache[e]=labels
        check=pd.DataFrame(checks).sort_values(["embryo","frame","read"])
        save(output,"replay_validation.csv.gz",check)
        if len(check)!=1022 or not bool(check[["score_ok","quality_ok"]].all().all()):
            raise ValueError("A2c replay differs from frozen v3 evidence")
        total_bytes=sum(len(row[1]) for frames in cache.values() for row in frames.values())
        print(f"A2c replay barrier passed: 511 frames, {total_bytes} compressed bytes in RAM",flush=True)
        write_json(output/"replay_barrier.json",dict(epoch=time(),frames=511,compressed_ram_bytes=total_bytes))
        handles={}
        for e in HELD:
            handle=pool.submit(experiment_e,e,jobs[e],trial.priors(moments,e),cache.pop(e),deadline)
            handles[handle]=e
        for future in as_completed(handles):
            handles.pop(future)
            trial.persist(output,future.result())
    write_json(output/"reconstruction_complete.json",dict(epoch=time(),frames=len(manifest)))


def configure():
    project=load_config()
    if (project.embryos,project.seg_voxel_um,project.dt_min_group1)!=(trial.EMBRYOS,rc.GRID,trial.DT):
        raise ValueError("expected the frozen cohort, grid and clock")
    output=project.repo_root/OUTPUT
    output.mkdir(exist_ok=True)
    return project,output


def record_stop(output,error):
    path=output/"decision.json"
    if not path.exists():
        write_json(path,dict(branch="不可判",reason=str(error)))


def stages(table, fields, extra=()):
    group=["method",*extra,"embryo","band"]
    pooled=pd.concat([table,table.assign(band="all")],ignore_index=True)
    per=pooled.groupby(group)[list(fields)].median().reset_index()
    summary=per.groupby(["method",*extra,"band"])[list(fields)].median().reset_index()
    return per,summary


def write_stages(output,name,table,fields,extra=()):
    per,summary=stages(table,fields,extra)
    save(output,f"{name}_embryos.csv.gz",per)
    save(output,f"{name}_summary.csv.gz",summary)
    return summary


def frozen_inputs(project):
    repo=project.repo_root
    fixed,groups,split,old_draws=prior.fixed_reference(repo/OLD[1])
    v3_fixed=load(repo/OLD[-1],"features")
    v3_fixed=v3_fixed[v3_fixed.method.isin(["truth","template","shuffle"])]
    order=["method","family","embryo","feature"]
    pd.testing.assert_frame_equal(fixed.sort_values(order).reset_index(drop=True),
                                  v3_fixed.sort_values(order).reset_index(drop=True))
    v3_draws=load(repo/OLD[-1],"population_draws")
    v3_draws=v3_draws[v3_draws.method.eq(e5.BASELINE)]
    compare=["family","draw","a","b","reference"]
    sort=["family","draw"]
    pd.testing.assert_frame_equal(old_draws[compare].sort_values(sort).reset_index(drop=True),
                                  v3_draws[compare].sort_values(sort).reset_index(drop=True),
                                  check_exact=False,atol=1e-12,rtol=1e-12)
    return v3_fixed,groups,split,v3_draws


def population(output,features,groups,split,old,coordinate_manifest):
    reference={}
    predicted={}
    summary,draws,deltas=[],[],[]
    names=np.asarray(HELD)
    projection=lambda x: x.pivot(index="embryo",columns="feature",values="value").reindex(index=HELD)
    for family,n in v3.FAMILIES.items():
        data=features[features.family.eq(family)]
        dims=coordinate_manifest[coordinate_manifest.family.eq(family)].sort_values("index").feature
        if len(dims)!=n:
            raise ValueError(f"frozen dimension changed for {family}")
        truth=projection(data[data.method.eq("truth")]).reindex(columns=dims)
        if truth.isna().any().any():
            raise ValueError(f"incomplete frozen true vector for {family}")
        reference[family]=truth
        gold=old[old.family.eq(family)].sort_values("draw").reference
        records=[]
        for method in ("template","shuffle",*e5.METHODS):
            pred=projection(data[data.method.eq(method)]).reindex(columns=dims)
            predicted[method,family]=pred
            key=dict(family=family,method=method,dimensions=n,missing_coordinates=int(pred.isna().sum().sum()))
            if key["missing_coordinates"]:
                records.append(key | dict(scored=False,dual_pass=False))
                continue
            values,pair=v2.distribution(truth.to_numpy(),pred.to_numpy(),split)
            if not np.allclose(gold,values.reference,rtol=0,atol=1e-12):
                raise ValueError(f"frozen reference energy changed for {family}")
            energy,p95=values.energy_scaled.median(),values.reference.quantile(.95)
            delta=pair.delta.median()
            iqr=pair.reference.quantile(.75)-pair.reference.quantile(.25)
            pass_e,pass_d=energy<=p95+1e-12,abs(delta)<=iqr+1e-12
            records.append(key | dict(scored=True,energy=energy,energy_p95=p95,delta=delta,reference_iqr=iqr,
                                      pass_energy=pass_e,pass_dispersion=pass_d,dual_pass=pass_e and pass_d))
            draws.append(pd.concat([groups,values],axis=1).assign(**key))
            deltas.append(pair.assign(embryo_i=names[pair.i],embryo_j=names[pair.j],**key))
        controls={x["method"]:x["scored"] and not x["dual_pass"] for x in records[:2]}
        available=controls["template"] and (family!="temporal" or controls["shuffle"])
        for entry in records:
            method=entry["method"]
            if method in controls:
                grade="detected" if controls[method] else "undetected"
            else:
                grade=("pass" if entry["dual_pass"] else "fail") if entry["scored"] and available else "indeterminate"
            summary.append(entry | dict(grade=grade,controls_ok=available,
                                         template_detected=controls["template"],shuffle_detected=controls["shuffle"]))
    scores=pd.DataFrame(summary)
    save(output,"population_summary.csv.gz",scores)
    save(output,"population_draws.csv.gz",pd.concat(draws,ignore_index=True))
    save(output,"population_pair_distances.csv.gz",pd.concat(deltas,ignore_index=True))
    save(output,"frozen_coordinates.csv.gz",coordinate_manifest)
    return scores,reference,predicted


def offsets(output,reference,predicted,top):
    results,jack,norms=[],[],[]
    lookup={}
    for family in ("contact","shape"):
        truth=reference[family]
        for method in e5.METHODS:
            pred=predicted[method,family]
            for group in ("all",*trial.BANDS):
                dims=list(truth.columns if group=="all" else
                          truth.columns[truth.columns.str.startswith(group+"|")])
                a,b=truth[dims],pred[dims]
                key=dict(family=family,method=method,band=group)
                if b.isna().any().any():
                    results.append(key | dict(status="incomplete",embryos=len(HELD),dimensions=len(dims)))
                    continue
                row,loo=v3.decompose(a.to_numpy(),b.to_numpy())
                lookup[family,method,group]=row
                results.append(key | dict(status="scored") | row)
                jack.extend(key | dict(excluded=e,T=t,B=b0,B_over_T=ratio)
                            for e,(t,b0,ratio) in zip(HELD,loo,strict=True))
                residual=np.sqrt(((b-a)**2).mean(axis=1))
                norms.extend(key | dict(embryo=e,residual_rms=value) for e,value in residual.items())
    truth=reference["contact"]
    edge=pd.DataFrame(dict(feature=truth.columns,truth_mean_um2=100*truth.mean(),truth_sd_um2=100*truth.std(ddof=1)))
    residual={m:predicted[m,"contact"]-truth for m in e5.METHODS}
    for method,values in residual.items():
        edge[f"bias_{method}_um2"]=100*values.mean().where(values.notna().all())
    edge[["band","cell_a","cell_b"]]=edge.feature.str.split("|",expand=True)
    edge=edge.reset_index(drop=True)
    declared=top[["feature"]].assign(rank=np.arange(1,len(top)+1))
    save(output,"edge_bias_all.csv.gz",edge)
    save(output,"edge_bias_top20.csv.gz",declared.merge(edge,on="feature",validate="one_to_one"))
    save(output,"systematic.csv.gz",results)
    save(output,"systematic_jackknife.csv.gz",jack)
    save(output,"systematic_norms.csv.gz",norms)

    base=residual[e5.BASELINE]
    contrasts={"C−A2c":residual["C"]-base,"V−A2c":residual["V"]-base,
               "CV−C−V＋A2c":residual["CV"]-residual["C"]-residual["V"]+base}
    per_edge=[]
    for name,values in contrasts.items():
        mean=values.mean().where(values.notna().all()).reindex(truth.columns)
        per_edge.extend(dict(contrast=name,feature=k,band=k.split("|")[0],mean_um2=100*v) for k,v in mean.items())
    data=pd.DataFrame(per_edge)
    save(output,"input_factor_edges.csv.gz",data)
    med=lambda x:np.sqrt((x**2).mean())
    summary=pd.concat([data,data.assign(band="all")]).groupby(["contrast","band"]).mean_um2.agg(
        rms_um2=med,median_um2="median").reset_index()
    save(output,"input_factor_summary.csv.gz",summary)
    return lookup


READ_COLUMNS=("truth_d025","truth_d050","truth_d075","A2c_d050","truth_old","A2c_old","truth_normal","A2c_normal")


def sensitivity(output,manifest,reference,predicted,top):
    observations=load(output,"readout_edges")
    fixed=reference["contact"]
    normal=observations[["truth_normal","A2c_normal"]]
    if not np.isfinite(normal).all().all():
        raise ValueError("nonfinite area correction")
    given=Counter()
    from itertools import combinations
    for row in manifest.itertuples():
        given.update((row.embryo,f"{row.band}|{a}|{b}") for a,b in combinations(row.roster.split(";"),2))
    observation=observations.assign(feature=observations.band+"|"+observations.a+"|"+observations.b)
    table=observation[["embryo","feature",*READ_COLUMNS]].copy()
    pure=tuple(n for n in READ_COLUMNS if not n.endswith("_normal"))
    table[list(pure)]=table[list(pure)].where(table[list(pure)]>=rc.THRESHOLD,0.)
    totals=table.groupby(["embryo","feature"])[list(READ_COLUMNS)].sum()
    index=pd.MultiIndex.from_product([HELD,fixed.columns],names=["embryo","feature"])
    factor=pd.Series([given[x] for x in index],index=index,dtype=float)
    if not factor.gt(0).all():
        raise ValueError("a frozen contact coordinate lacks a same-name denominator")
    exact=totals.reindex(index,fill_value=0).div(factor,axis=0)
    gold=exact.truth_d050.unstack().reindex(index=HELD,columns=fixed.columns)/100
    pred=exact.A2c_d050.unstack().reindex(index=HELD,columns=fixed.columns)/100
    if not (np.allclose(fixed,gold,atol=1e-12,rtol=1e-12)
            and np.allclose(predicted[e5.BASELINE,"contact"],pred,atol=1e-12,rtol=1e-12)):
        raise ValueError("re-read main contact areas disagree with the frozen feature computation")
    save(output,"readout_features_embryos.csv.gz",exact.reset_index())
    mean=exact.groupby("feature").mean()
    for col,label in (("truth_d025","d025"),("truth_d050","d050"),("truth_d075","d075"),
                      ("truth_old","old"),("truth_normal","normal")):
        which="A2c_d050" if label not in {"old","normal"} else ("A2c_old" if label=="old" else "A2c_normal")
        mean[f"bias_{label}"]=mean[which]-mean[col]
    checks=[]
    for a,b in e5.BRANCH_EDGES:
        key=f"4–8|{a}|{b}"
        row=mean.loc[key]
        change=abs(row.truth_d075-row.truth_d025)
        limit=abs(row.bias_d050)/2
        checks.append(dict(edge=key,d025=row.truth_d025,d050=row.truth_d050,d075=row.truth_d075,
                           observed_change=change,A2c_bias=row.bias_d050,half_bias=limit,
                           qualifies=change>=limit-1e-12))
    save(output,"readout_branch_edges.csv.gz",checks)
    selected=top[["feature"]].assign(rank=np.arange(1,len(top)+1))
    save(output,"readout_top20.csv.gz",selected.merge(mean.reset_index(),on="feature",validate="one_to_one"))
    results,jack=[],[]
    for tag,a,b in (("d025","truth_d025","A2c_d050"),("d050","truth_d050","A2c_d050"),
                    ("d075","truth_d075","A2c_d050"),("normal","truth_normal","A2c_normal"),
                    ("old","truth_old","A2c_old")):
        true_values=exact[a].unstack()
        fitted_values=exact[b].unstack()
        for band in (*EARLY,"all"):
            dims=list(fixed.columns if band=="all" else fixed.columns[fixed.columns.str.startswith(band+"|")])
            first=true_values.reindex(index=HELD,columns=dims)/100
            second=fitted_values.reindex(index=HELD,columns=dims)/100
            row,leave=v3.decompose(first.to_numpy(),second.to_numpy())
            results.append(dict(readout=tag,band=band,**row))
            jack.extend(dict(readout=tag,band=band,excluded=e,T=t,B=b0,B_over_T=r)
                        for e,(t,b0,r) in zip(HELD,leave,strict=True))
    result=pd.DataFrame(results)
    save(output,"readout_systematic.csv.gz",result)
    save(output,"readout_systematic_jackknife.csv.gz",jack)
    qc=load(output,"normal_qc")
    roll=pd.concat([qc,qc.assign(band="all")]).groupby(["role","band"])[["selected_faces","zero_faces"]].sum().reset_index()
    roll["zero_fraction"]=roll.zero_faces/roll.selected_faces
    save(output,"normal_qc_summary.csv.gz",roll)
    return checks,result[result.band.eq("4–8")].set_index("readout")


def axis_geometry(output):
    accounts=load(output,"account_cells")
    domain=load(output,"account_frames")
    fields=["raw_to_filled_um","raw_to_A2c_um","filled_to_A2c_um","share_diff"]
    accounts["abs_share_diff"]=accounts.share_diff.abs()
    write_stages(output,"account",accounts,fields+["abs_share_diff"])
    write_stages(output,"account_named",accounts,fields+["abs_share_diff"],extra=("cell",))
    write_stages(output,"unfilled",domain,("raw_unfilled","filled_unfilled","A2c_unfilled"))
    geometry=load(output,"geometry_cells")
    keys=["embryo","band","cell"]
    flags=["raw_inside","filled_inside","raw_near_boundary","filled_near_boundary"]
    numbers=["convexity","major_shell0_deg","major_shell1_deg","major_shell2_deg",
             "middle_shell1_deg","minor_shell2_deg"]
    averaged=geometry.groupby(keys)[flags].mean()
    by=averaged.join(geometry.groupby(keys)[numbers].median())
    by["n_frames"]=geometry.groupby(keys).size()
    by=by.reset_index()
    summary=by.groupby(["band","cell"])[flags+numbers].median()
    summary["embryos"]=by.groupby(["band","cell"]).size()
    save(output,"geometry_embryos.csv.gz",by)
    save(output,"geometry_summary.csv.gz",summary.reset_index())


def temporal_analysis(output,manifest,project,obs,shape,contacts):
    source=project.repo_root/OLD[-1]
    gold_obs=load(project.repo_root/OLD[1],"obs")
    gold_obs=gold_obs[gold_obs.method.eq("truth")&gold_obs.embryo.isin(HELD)]
    gold_edges=load(project.repo_root/OLD[1],"contacts")
    gold_edges=gold_edges[gold_edges.method.eq("truth")&gold_edges.embryo.isin(HELD)]
    cells=pd.read_csv(project.derived_dir/"cells.csv",usecols=["embryo","cell","mother"])
    root,times,contacts_map,_=trial.temporal(output,manifest,cells,pd.concat([gold_obs,obs]),
                                            pd.concat([gold_edges,contacts]))
    times=times[times.method.ne("shuffle")]
    old_times=load(source,"temporal_pairs")
    truth=old_times[old_times.method.eq("truth")]
    keys=["method","embryo","frame","pre_frame","read"]
    fields=[*v2.TEMPORAL,"binary_jaccard",*trial.ERRORS]
    pd.testing.assert_frame_equal(times[times.method.eq("truth")].set_index(keys)[fields].sort_index(),
                                  truth.set_index(keys)[fields].sort_index(),check_exact=False,
                                  atol=1e-12,rtol=1e-12)
    save(output,"root_pairs.csv.gz",root)
    save(output,"temporal_pairs.csv.gz",times)
    trial.time_tables(output,times)
    predicted_time=times[times.method.isin(e5.METHODS)]
    return trial.features(manifest,obs,shape,predicted_time,contacts_map),root


def shape_analysis(output,cells,root,manifest):
    good=cells[cells.hard_ok]
    fields=[f"bias_{m}" for m in SHAPES]
    keys=["method","read","embryo","band","frame"]
    by_frame=good.groupby(keys)[fields].median().reset_index()
    save(output,"shape_bias_frames.csv.gz",by_frame)
    write_stages(output,"shape_bias",by_frame,fields,extra=("read",))

    details=root[root.lag.eq(1)][["embryo","pre_frame","frame","same_roster","crosses_division"]]
    meta=manifest.set_index(["embryo","frame"])[["band","n_cells"]]
    details=details.join(meta.add_prefix("pre_"),on=["embryo","pre_frame"]).join(
        meta.add_prefix("late_"),on=["embryo","frame"])
    details["cross_stage"]=details.pre_band.ne(details.late_band)
    details["exact_16_17"]=details.pre_n_cells.eq(16)&details.late_n_cells.eq(17)
    details["handoff"]=details.pre_n_cells.le(16)&details.late_n_cells.ge(17)
    strata=("same_roster","crosses_division","cross_stage","exact_16_17","handoff")
    save(output,"shape_transition_inventory.csv.gz",details)
    pair_keys=["method","read","embryo","cell"]
    field_names=[f"{src}_{metric}" for src in ("truth","pred") for metric in SHAPES]
    current=good.sort_values([*pair_keys,"frame"]).copy()
    earlier=current.groupby(pair_keys)[["frame",*field_names]].shift()
    ready=current.frame.sub(earlier.frame).eq(1)
    jumps=current.loc[ready,[*pair_keys,"frame"]].assign(pre_frame=earlier.loc[ready,"frame"].astype(int))
    for field in SHAPES:
        truth=current.loc[ready,f"truth_{field}"]-earlier.loc[ready,f"truth_{field}"]
        pred=current.loc[ready,f"pred_{field}"]-earlier.loc[ready,f"pred_{field}"]
        jumps[f"truth_jump_{field}"]=truth.abs()
        jumps[f"pred_jump_{field}"]=pred.abs()
        jumps[f"jump_bias_{field}"]=pred.abs()-truth.abs()
        jumps[f"delta_error_{field}"]=(pred-truth).abs()
    jumps=jumps.merge(details,on=["embryo","pre_frame","frame"],validate="many_to_one")
    save(output,"shape_jumps_cells.csv.gz",jumps)
    cols=[x for x in jumps.columns if "_jump_" in x or x.startswith(("jump_bias_","delta_error_"))]
    group=["method","read","embryo","frame","pre_frame","pre_band",*strata]
    pair=jumps.groupby(group)[cols].median().reset_index().rename(columns={"pre_band":"band"})
    save(output,"shape_jumps_frames.csv.gz",pair)
    pooled=pd.concat([pair.assign(stratum="all"),
                      *(pair[pair[s]].assign(stratum=s) for s in strata)],ignore_index=True)
    write_stages(output,"shape_jumps",pooled,cols,extra=("read","stratum"))
    supported=[]
    for field in ("all",*strata):
        count=int(len(details) if field=="all" else details[field].sum())
        for m in e5.METHODS:
            n=int((pooled.method.eq(m)&pooled.stratum.eq(field)&pooled.read.eq("d050")).sum())
            supported.append(dict(method=m,stratum=field,possible_pairs=count,scored_pairs=n))
    save(output,"shape_transition_support.csv.gz",supported)


def evaluate_branch(output, quality, frames, scores, lookup, checks, reads, centroid, wrong, prev):
    flags=[*trial.PASS_FIELDS,"hard_ok"]
    by=quality.groupby(["method","embryo"])[flags].agg(["sum","size"])
    by.columns=["_".join(c) for c in by.columns]
    save(output,"quality_embryos.csv.gz",by.reset_index())
    save(output,"hard_failures.csv.gz",quality[~quality.hard_ok])
    ref=load(prev,"same_roster_reference_embryos")
    limit=2*ref[ref.embryo.isin(HELD)][["miss_ratio","false_ratio"]].median()
    rates=wrong[wrong.area_band.eq("all")&wrong.read.eq("d050")].groupby("method")[["miss_ratio","false_ratio"]].median()
    rows=[]
    for method in e5.METHODS:
        g=quality[quality.method.eq(method)]
        assessed=scores[scores.method.eq(method)]
        if len(g)!=511 or g.duplicated(["embryo","frame"]).any() or len(frames[frames.method==method])!=1022:
            raise ValueError(f"incomplete diagnostic frame coverage for {method}")
        if not g[g.band.eq("17–24")].reused_A2c.eq(method!=e5.BASELINE).all():
            raise ValueError(f"incorrect late-frame stitching for {method}")
        failed=int((~g.hard_ok).sum())
        miss,false=rates.loc[method].to_numpy()
        rows.append(dict(method=method,frames=len(g),hard_pass=len(g)-failed,hard_fail=failed,
                         valid=failed/len(g)<=.01,miss=miss,false=false,
                         miss_limit=limit.miss_ratio,false_limit=limit.false_ratio,
                         wrong_pass=bool(miss<=limit.miss_ratio and false<=limit.false_ratio),
                         shape_gate=assessed[assessed.family.eq("shape")].grade.iloc[0],
                         contact_gate=assessed[assessed.family.eq("contact")].grade.iloc[0],
                         temporal_gate=assessed[assessed.family.eq("temporal")].grade.iloc[0],
                         embryo_gate=assessed[assessed.family.eq("embryo")].grade.iloc[0]))
    arm=pd.DataFrame(rows)
    save(output,"arm_diagnostics.csv.gz",arm)

    baseline=lookup.get(("contact",e5.BASELINE,"4–8"),dict(B=np.nan,T=np.nan))
    normal=reads.loc["normal"]
    read_count=sum(bool(row["qualifies"]) for row in checks)
    normal_half=e5.halved(normal["B"],normal["T"],baseline["B"],baseline["T"])
    diagnostic={}
    for method in ("CV","F","O_full"):
        row=lookup.get(("contact",method,"4–8"),dict(B=np.nan,T=np.nan))
        diagnostic[method]=dict(B=row["B"],T=row["T"],halved=e5.halved(row["B"],row["T"],baseline["B"],baseline["T"]))
    centroid=centroid[centroid.band.eq("4–8")].set_index("method").centroid_rms_um
    better=bool(centroid.loc["F"]<centroid.loc["CV"])
    o_shape=bool(arm.set_index("method").loc["O_full","shape_gate"]=="pass")
    valid=bool(arm.valid.all() and scores.controls_ok.all() and scores.scored.all())
    conditions=(read_count>=2 or normal_half,diagnostic["CV"]["halved"],
                better and diagnostic["F"]["halved"],diagnostic["O_full"]["halved"] and o_shape)
    branch=e5.pick_branch(valid,conditions)
    write_json(output/"decision.json",dict(branch=branch,valid=valid,
        qualifying_fill_edges=read_count,normal_B=float(normal["B"]),normal_T=float(normal["T"]),
        normal_halved=normal_half,base_B=baseline["B"],base_T=baseline["T"],
        CV=diagnostic["CV"],F=diagnostic["F"] | dict(rms=float(centroid.loc["F"]),
            CV_rms=float(centroid.loc["CV"]),better_rms=better),
        O_full=diagnostic["O_full"] | dict(shape_dual_pass=o_shape),
        branches=[bool(c) for c in conditions]+[not any(conditions)]))
    return branch


def analyze(project,output):
    root=project.repo_root
    proof=json.loads((output/"opening_proof.json").read_text())
    complete=json.loads((output/"reconstruction_complete.json").read_text())
    source=root/OLD[-1]
    with within(proof["start_epoch"]+DEADLINE):
        manifest,quality,frames,cell_scores,edges,obs,shape,contacts=(
            load(output,n) for n in ("plan","quality","frames","cell_scores","edges","obs","shape","contacts"))
        predicted,roots=temporal_analysis(output,manifest,project,obs,shape,contacts)
        fixed,groups,split,old=frozen_inputs(project)
        features=pd.concat([fixed,predicted],ignore_index=True)
        save(output,"features.csv.gz",features)
        scores,truth,pred=population(output,features,groups,split,old,load(source,"frozen_coordinates"))
        top=load(source,"edge_bias_top20")
        b_lookup=offsets(output,truth,pred,top)
        checks,reads=sensitivity(output,manifest,truth,pred,top)
        axis_geometry(output)
        shape_analysis(output,cell_scores,roots,manifest)
        write_stages(output,"point",frames,rc.MEASURES,extra=("read","hard_ok"))
        selected=frames[frames.read.eq("d050")&frames.hard_ok]
        centroid=write_stages(output,"centroid",selected,("centroid_rms_um",))
        wrong=trial.error_tables(output,edges,frames)
        files=sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
        if files>SIZE_CAP:
            raise ValueError(f"E5 storage cap exceeded at {files} bytes")
        for name,h in proof["prior"].items():
            if digest(root/name)!=h:
                raise ValueError(f"prior output changed: {name}")
        result=evaluate_branch(output,quality,frames,scores,b_lookup,checks,reads,centroid,wrong,root/OLD[1])
        write_json(output/"complete.json",dict(elapsed_seconds=time()-proof["start_epoch"],bytes=files,
                   replay_seconds=json.loads((output/"replay_barrier.json").read_text())["epoch"]-proof["start_epoch"],
                   reconstruction_seconds=complete["epoch"]-proof["start_epoch"],branch=result,
                   analysis_runner_sha256=digest(Path(__file__).resolve())))
        print(f"E5 frozen branch: {result}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("reconstruct","analyze","all"))
    parser.add_argument("--workers",default=6,type=int,choices=range(1,9))
    args=parser.parse_args()
    project,out=configure()
    try:
        if args.phase in ("all","reconstruct"):
            reconstruct(project,out,args.workers)
        if args.phase in ("all","analyze"):
            analyze(project,out)
    except (ValueError,TimeoutError,KeyError,AssertionError,OSError) as error:
        record_stop(out,error)
        raise


if __name__=="__main__":
    main()
