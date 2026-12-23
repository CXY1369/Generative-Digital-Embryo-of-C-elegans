#!/usr/bin/env python3
"""Validate contact readout before evaluating the frozen v4 tensor design."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
from time import perf_counter, time

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial.distance import cdist

from embryo4d.config import load_config
from embryo4d.geometry.power_formal import scaled_targets
from embryo4d.mainline import recon_ceiling as rc, recon_e5 as e5, recon_v2 as v2, recon_v3 as v3, recon_v4 as v4
from run_recon_ceiling import digest, prepare, read_frame, save, write_json
import run_recon_e5 as e5run
import run_recon_v3 as v3run
import run_recon_v2 as trial

OUT=Path("runs/mainline_dev/recon_v4")
REPORT=Path("docs/reviews/2026-12-21-recon-v4-report-GPT-Sol.md")
PLAN=Path("docs/plans/2026-12-21-recon-v4-dispatch-GPT-Sol-claude.md")
OLD=(*e5run.OLD,Path("runs/mainline_dev/recon_e5"))
HELD=trial.HELD
BANDS=(*trial.BANDS,"4–16","all")
DEADLINE=10800
CAP=50_000_000
SHAPES=("sphericity","elongation")
load=trial.load_table


def config():
    project=load_config()
    if (project.embryos,project.seg_voxel_um,project.dt_min_group1)!=(trial.EMBRYOS,rc.GRID,trial.DT):
        raise ValueError("expected the frozen cohort, grid and clock")
    out=project.repo_root/OUT
    out.mkdir(exist_ok=True)
    return project,out


def registration(repo):
    return (repo/REPORT).read_bytes().split("\n## 面积计量验证\n".encode(),1)[0].rstrip()+b"\n"


def begin(project,out):
    repo=project.repo_root
    lock=out/"preregistration.md"
    if not lock.exists():
        lock.write_bytes(registration(repo))
    if lock.read_bytes()!=registration(repo):
        raise ValueError("report and pre-run registration differ")
    proof=dict(head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip(),
               epoch=time(),registration=digest(lock),dispatch=digest(repo/PLAN),
               earlier={str(p.relative_to(repo)):digest(p) for folder in OLD
                        for p in sorted((repo/folder).rglob("*")) if p.is_file()})
    write_json(out/"opening_proof.json",proof)
    return proof


def _phantom_coordinates(radius,shift,padding):
    n=int(np.ceil(radius/rc.GRID))+padding
    return np.ix_(*(np.arange(-n,n+1)*rc.GRID-d for d in shift))


def synthetic(job,deadline):
    kind,case,radius,orientation,shift,rough_seed=job
    with e5run.within(deadline):
        if kind=="sphere":
            x,y,z=_phantom_coordinates(radius,shift,10)
            labels=np.where(x*x+y*y+z*z<=radius*radius,1,2).astype(np.uint8)
            expected=4*np.pi*radius*radius
        else:
            x,y,z=_phantom_coordinates(radius,shift,10)
            n=np.asarray(orientation)
            plane=x*n[0]+y*n[1]+z*n[2]
            radial=x*x+y*y+z*z-plane*plane
            support=(radial<=radius*radius)&(abs(plane)<=2.)
            if rough_seed is None:
                height=0.
            else:
                ref=np.eye(3)[np.abs(n).argmin()]
                tangent=np.cross(n,ref)
                tangent/=np.linalg.norm(tangent)
                other=np.cross(n,tangent)
                u=x*tangent[0]+y*tangent[1]+z*tangent[2]
                v=x*other[0]+y*other[1]+z*other[2]
                dim=int(np.ceil(2*radius/rc.GRID))+10
                rng=np.random.default_rng(rough_seed)
                field=ndimage.gaussian_filter(rng.standard_normal((dim,dim)),1.)
                idx=np.array([u[support]/rc.GRID+(dim-1)/2,v[support]/rc.GRID+(dim-1)/2])
                noise=ndimage.map_coordinates(field,idx,order=1,mode="nearest")
                height=np.zeros_like(plane)
                height[support]=rc.GRID*noise / np.max(abs(noise))
            labels=np.where(support,np.where(plane<=height,1,2),0).astype(np.uint8)
            expected=np.pi*radius*radius
        codes={1:"a",2:"b"}
        corrected,counts=e5.normal_areas(labels,codes,{("a","b")})
        orth=counts["selected_faces"]*rc.GRID**2
        normal=corrected.get(("a","b"),0.)
        return dict(kind=kind,case=case,radius_um=radius,nominal_area=expected,
                    known_area=expected if kind!="rough" else None,
                    nx=orientation[0],ny=orientation[1],nz=orientation[2],
                    dx=shift[0],dy=shift[1],dz=shift[2],
                    orthogonal=orth,normal=normal,faces=counts["selected_faces"],zero=counts["zero_faces"],
                    orthogonal_error=orth/expected-1 if kind!="rough" else None,
                    normal_error=normal/expected-1 if kind!="rough" else None)


def phantom_jobs():
    rng=np.random.default_rng(v4.SEED)
    rows=[]
    for i in range(240):
        z=1-2*(i+.5)/240
        a=i*np.pi*(3-np.sqrt(5))
        unit=np.array([np.sqrt(1-z*z)*np.cos(a),np.sqrt(1-z*z)*np.sin(a),z])
        shift=rng.uniform(-rc.GRID/2,rc.GRID/2,3)
        rows.append(("plane",i,8.,unit,shift,None))
        if i<64:
            rows.append(("rough",i,8.,unit,shift,v4.SEED+1+i))
    for k,radius in enumerate((3.,5.,8.,12.)):
        for i in range(32):
            rows.append(("sphere",32*k+i,radius,(0.,0.,0.),
                         rng.uniform(-rc.GRID/2,rc.GRID/2,3),None))
    for k,area in enumerate((2.,5.,10.,20.)):
        for i in range(48):
            direction=rng.standard_normal(3)
            direction/=np.linalg.norm(direction)
            rows.append(("small",48*k+i,np.sqrt(area/np.pi),direction,
                         rng.uniform(-rc.GRID/2,rc.GRID/2,3),None))
    return rows


def measure(project,out,workers):
    proof=begin(project,out)
    deadline=proof["epoch"]+DEADLINE
    with e5run.within(deadline), ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(synthetic,j,deadline) for j in phantom_jobs()]
        frame=pd.DataFrame(j.result() for j in jobs)
    save(out,"area_phantoms.csv.gz",frame)
    rough=frame[frame.kind.eq("rough")].set_index("case")
    plane=frame[frame.kind.eq("plane")].set_index("case").loc[rough.index]
    delta=(rough[["normal","orthogonal"]]/plane[["normal","orthogonal"]]-1).reset_index()
    save(out,"area_rough_pairs.csv.gz",delta)
    selected=frame[frame.kind.ne("rough")]
    rows,tests=[],{}
    for kind,group in [(k,g) for k,g in selected.groupby("kind")]+[
            ("large_small",selected[selected.kind.eq("small")&selected.nominal_area.ge(10-1e-12)])]:
        for m in v4.MODES:
            error=group[m+"_error"]
            rows.append(dict(kind=kind,readout=m,radius_um="all",samples=len(group),
                             median_signed=error.median(),median_abs=error.abs().median(),
                             p95_abs=error.abs().quantile(.95)))
            if m=="normal":
                tests[kind]=(float(error.abs().median()),float(error.abs().quantile(.95)))
            if kind in {"sphere","small"}:
                for r,sub in group.groupby("radius_um"):
                    error=sub[m+"_error"]
                    rows.append(dict(kind=kind,readout=m,radius_um=r,samples=len(sub),
                                     median_signed=error.median(),median_abs=error.abs().median(),
                                     p95_abs=error.abs().quantile(.95)))
    save(out,"area_calibration.csv.gz",rows)
    passed=v4.calibration_pass(tests)
    write_json(out/"area_lock.json",dict(passed=passed,readout="normal" if passed else "orthogonal",
               tests=tests,epoch=time(),calibration=digest(out/"area_calibration.csv.gz")))
    print(f"Synthetic readout locked: {'normal' if passed else 'orthogonal'}, {len(frame)} fixtures, "
          f"{time()-proof['epoch']:.1f}s",flush=True)


MATRIX=("l00","l01","l02","l11","l12","l22")
COORD=("x0","x1","x2")
AXES=tuple(f"axis{i}{j}" for i in range(3) for j in range(3))
TRIU=np.triu_indices(3)


def symmetric(values):
    mat=np.zeros((3,3))
    mat[TRIU]=values
    mat[(TRIU[1],TRIU[0])]=values
    return mat


def extract_training(embryo, task, deadline):
    previous=None
    basis,moments=[],[]
    with e5run.within(deadline):
        for frame,plan in sorted(task[0].items()):
            raw,names,_=read_frame(task[1][frame],task[2][frame],task[3])
            data=v2.cell_moments(raw,names)
            center,axes,length=v2.shell_axes(data)
            current=v4.right_axes(axes,previous)
            previous=current
            key=dict(embryo=embryo,frame=frame,band=plan["band"])
            basis.append(key | dict(zip(AXES,current.ravel(),strict=True)))
            for cell,(_,site,cov) in data.items():
                relative=(site-center)@current/length
                logged=v4.log_shape(current.T@cov@current)
                moments.append(key | dict(cell=cell) | dict(zip(COORD,relative,strict=True)) |
                               dict(zip(MATRIX,logged[TRIU],strict=True)))
    return basis,moments


def sign_text(value):
    return "".join("+" if v>0 else "-" for v in value)


def train(project,out,workers):
    proof=json.loads((out/"opening_proof.json").read_text())
    deadline=proof["epoch"]+DEADLINE
    lock=json.loads((out/"area_lock.json").read_text())
    if lock["calibration"]!=digest(out/"area_calibration.csv.gz"):
        raise ValueError("synthetic area gate changed")
    tasks=prepare(project)
    manifest=pd.DataFrame(row for e in HELD for row in tasks[e][0].values())
    old=load(project.repo_root/OLD[2],"plan")
    cols=["embryo","frame","band","n_cells","roster"]
    pd.testing.assert_frame_equal(manifest[cols],old[cols])
    if len(manifest)!=511:
        raise ValueError("expected 511 v3 roster frames")
    save(out,"plan.csv.gz",manifest)
    basis,records=[],[]
    started=perf_counter()
    with e5run.within(deadline),ProcessPoolExecutor(max_workers=workers) as pool:
        pending=[pool.submit(extract_training,e,task,deadline) for e,task in tasks.items()]
        for job in as_completed(pending):
            a,b=job.result()
            basis.extend(a)
            records.extend(b)
    # Named centroids and log tensors are averaged first inside each embryo.
    table=pd.DataFrame(records)
    save(out,"frame_bases.csv.gz",pd.DataFrame(basis).sort_values(["embryo","frame"]))
    reduced=table.groupby(["embryo","band","cell"])[[*COORD,*MATRIX]].mean().reset_index()
    skeleton,tensors={},{}
    for e,group in reduced.groupby("embryo"):
        keys=list(zip(group.band,group.cell,strict=True))
        skeleton[e]=dict(zip(keys,group[list(COORD)].to_numpy(),strict=True))
        tensors[e]={key:symmetric(v) for key,v in zip(keys,group[list(MATRIX)].to_numpy(),strict=True)}
    choices,training,frames,prior_rows=[],[],[],[]
    axis_ref=load(project.repo_root/OLD[1],"skeleton_moments")
    for e in HELD:
        models,chosen,averages,support,diag=v4.loo_tensor(e,skeleton,tensors)
        axis_mean=trial.priors(axis_ref,e)
        axis_counts=(axis_ref[axis_ref.embryo.ne(e)].groupby(["band","cell"]).embryo.nunique()).to_dict()
        for key in sorted(averages.keys()|axis_mean.keys()):
            matrix=averages.get(key,np.zeros((3,3)))
            std=axis_mean.get(key,np.ones(3))
            prior_rows.append(dict(embryo=e,band=key[0],cell=key[1],tensor_donors=support.get(key,0),
                                  axis_donors=axis_counts.get(key,0),r0=std[0],r1=std[1],r2=std[2]) |
                              dict(zip(MATRIX,matrix[TRIU],strict=True)))
        training.extend(dict(target=e,donor=d,sign=sign_text(s)) for d,s in sorted(models.items()))
        scores=diag["residuals"]
        ms=diag["mirror"]
        first,second=np.sort(scores)[:2]
        gap=float((second-first)/first) if first else float(np.inf if second else 0.)
        rows=table[table.embryo.eq(e)]
        for (frame,band),group in rows.groupby(["frame","band"]):
            points={(band,n):np.array([x,y,z]) for n,x,y,z in group[["cell",*COORD]].itertuples(index=False,name=None)}
            costs=v4.sign_scores(points,diag["reference"])
            one=v4.RIGHT_SIGNS[int(costs.argmin())]
            frames.append(dict(embryo=e,frame=frame,band=band,embryo_sign=sign_text(chosen),
                               frame_sign=sign_text(one),agreement=one==chosen,**{
                                   "cost_"+sign_text(s):c for s,c in zip(v4.RIGHT_SIGNS,costs,strict=True)}))
        these=[x for x in frames if x["embryo"]==e]
        choices.append(dict(embryo=e,sign=sign_text(chosen),sx=chosen[0],sy=chosen[1],sz=chosen[2],
                            train_iterations=diag["iterations"],best=first,second=second,relative_gap=gap,
                            uncertain=gap<.10,mirror_best=float(ms.min()),mirror_preferred=ms.min()<.90*first,
                            frame_agreement=float(np.mean([x["agreement"] for x in these])),
                            **{"cost_"+sign_text(s):c for s,c in zip(v4.RIGHT_SIGNS,scores,strict=True)},
                            **{"mirror_"+sign_text(s):c for s,c in zip(v4.MIRROR_SIGNS,ms,strict=True)}))
    save(out,"target_signs.csv.gz",choices)
    save(out,"training_signs.csv.gz",training)
    save(out,"frame_signs.csv.gz",frames)
    save(out,"average_tensors.csv.gz",prior_rows)
    print(f"Completed orientation training in {perf_counter()-started:.1f}s; "
          f"{sum(r['uncertain'] for r in choices)} uncertain embryo assignments",flush=True)


def obs_records(tables,key,obs,reads,usable):
    tables["observations"].append(key | dict(usable=usable))
    native,wall=reads["orthogonal"]
    calibrated,corrected=reads["normal"]
    n=len(native)
    tables["net_frames"].append(key | dict(usable=usable,contact_count=n,
        orthogonal_mean=sum(native.values())/n if n else 0.,normal_mean=sum(calibrated.values())/n if n else 0.,
        orthogonal_wall=wall,normal_wall=corrected,zero_faces=reads["zero"],selected_faces=reads["faces"]))
    tables["contacts"].extend(key | dict(usable=usable,a=a,b=b,orthogonal=value,normal=calibrated[a,b])
                              for (a,b),value in sorted(native.items()))
    tables["shapes"].extend(key | dict(usable=usable,cell=cell,sphericity=row["sphericity"],
                                      elongation=row["elongation"]) for cell,row in obs.geometry.items())


def output_axes(labels,names):
    results={}
    for code,box in enumerate(ndimage.find_objects(labels,max_label=len(names)),1):
        if box is None:
            continue
        xyz=np.argwhere(labels[box]==code).astype(float)*rc.GRID
        xyz-=xyz.mean(axis=0)
        results[names[code]]=np.linalg.eigh(xyz.T@xyz/len(xyz))
    return results


def points_record(tables,key,truth,obs,reference,reads,truth_eig,qc):
    points,details=rc.compare(truth,obs,"d050",truth.names.values())
    truth_names=list(truth.names.values())
    centers=e5run.centers(truth,truth.names)
    fitted=e5run.centers(obs,truth.names)
    error=np.linalg.norm(centers-fitted,axis=1)
    rms=float(np.sqrt(np.mean(error**2))) if np.isfinite(error).all() else None
    by_name=dict(zip(truth_names,error,strict=True))
    eig=output_axes(obs.labels,obs.names)
    for detail in details:
        name=detail["cell"]
        values=truth_eig[name]
        pred=eig.get(name)
        a0=a1=a2=None
        predicted_near=False
        if pred is not None:
            predicted_near=v4.near_axes(pred[0])
            angle=np.rad2deg(np.arccos(np.clip(np.abs(np.diag(values[1].T@pred[1])),0.,1.)))
            a2,a1,a0=angle
        table=key | dict(cell=name,hard_ok=qc["hard_ok"],truth_near=v4.near_axes(values[0]),
                         pred_near=predicted_near,axis0_deg=a0,axis1_deg=a1,axis2_deg=a2,
                         centroid_error_um=by_name[name])
        for field in SHAPES:
            t,p=detail[f"truth_{field}"],detail[f"pred_{field}"]
            table.update({f"truth_{field}":t,f"pred_{field}":p,
                          f"bias_{field}":p-t if t is not None and p is not None else None})
        tables["cells"].append(table)
    result={}
    for mode in v4.MODES:
        stats=v4.network(reference[mode][0],reads[mode][0],truth.names.values())
        row=points | stats
        result[mode]=row
        tables["frames"].append(key | row | dict(readout=mode,hard_ok=qc["hard_ok"],centroid_rms_um=rms))
    return result["orthogonal"]


def native_frame(task,frame):
    plan=task[0][frame]
    raw,names,origin=read_frame(task[1][frame],task[2][frame],task[3])
    moments=v2.cell_moments(raw,names)
    _,axes,_=v2.shell_axes(moments)
    shell,core=rc.shell_and_core(raw)
    domain=shell&~core
    truth=rc.fill_truth(raw,names,shell,core)
    return plan,raw,truth,names,origin,moments,axes,shell,core,domain


def reconstruct_batch(embryo,task,selected,arms,bases,sign,averages,previous,deadline):
    started=perf_counter()
    tables=defaultdict(list)
    with e5run.within(deadline):
        for frame in selected:
            clock=perf_counter()
            plan,raw,filled,names,origin,moments,axes,shell,core,domain=native_frame(task,frame)
            band=plan["band"]
            pos=np.array([moments[n][1] for n in names.values()])
            cov=np.array([moments[n][2] for n in names.values()])
            target=scaled_targets([moments[n][0] for n in names.values()],int(domain.sum()))
            truth=rc.observe(filled,names,origin,shell,core,use_reads=())
            truth_eig=output_axes(filled,names)
            reference=v4.face_readouts(filled,names,shell)
            truth.contacts["d050"]=reference["orthogonal"][0]
            key=trial.frame_key(plan,"truth")
            obs_records(tables,key,truth,reference,True)
            projected=np.sqrt(np.maximum(np.diagonal(axes.T@cov@axes,axis1=1,axis2=2),v4.VAR_FLOOR))
            projected/=np.prod(projected,axis=1)[:,None]**(1/3)
            prior_ratios=np.asarray([averages.get((band,n),(np.ones(3),np.zeros((3,3))))[0] for n in names.values()])
            prior_log=np.asarray([averages.get((band,n),(np.ones(3),np.zeros((3,3))))[1] for n in names.values()])
            aligned=bases[frame]*sign
            individual=v4.log_shape(cov)
            base_sec=perf_counter()-clock
            for arm in arms:
                clock=perf_counter()
                orientation,source,k=v4.ARMS[arm]
                if orientation=="S":
                    metric=v4.shell_metric(axes,prior_ratios if source=="M" else projected,k)
                elif source=="M":
                    metric=v4.rotate_metric(aligned,prior_log,k)
                else:
                    metric=v4.metric(individual,k)
                labels,q=e5run.partition(domain,pos,target,metric,names,shell,core)
                obs=rc.observe(labels,names,origin,shell,core,use_reads=())
                readout=v4.face_readouts(labels,names,shell)
                obs.contacts["d050"]=readout["orthogonal"][0]
                key=trial.frame_key(plan,arm)
                obs_records(tables,key,obs,readout,q["hard_ok"])
                tables["quality"].append(key | q)
                validation=points_record(tables,key,truth,obs,reference,readout,truth_eig,q)
                if arm in {"A2c","SO05"}:
                    old_pts,old_q=previous[frame,arm]
                    ok,miss,p=e5run.parity(validation,old_pts,e5run.POINTS)
                    safe,qmiss,delta=e5run.parity(q,old_q,e5run.QC_FIELDS)
                    tables["replay"].append(key | dict(score_ok=ok,quality_ok=safe,score_diff=miss,quality_diff=qmiss,
                                                       max_score_delta=p,max_quality_delta=delta))
                tables["timing"].append(key | dict(seconds=perf_counter()-clock,base_seconds=base_sec))
    print(f"{embryo}: {len(selected)} frames × {len(arms)} arms, {perf_counter()-started:.1f}s",flush=True)
    return dict(tables)


def template_batch(spec,deadline):
    with e5run.within(deadline):
        band,roster,shell,names,normalized,target,keys=spec
        domain,origin=v2.raster_ellipsoid(np.zeros(3),np.eye(3),shell[1:],int(target.sum()),(0,0,0))
        sites=normalized*shell[1:]-np.asarray(origin)*rc.GRID
        grid=trial.reconstruct(domain,sites,target,np.eye(3),names,band,"P2",0.,{})
        _,blocks=v2.fragment_census(grid,len(names))
        cleaned,_=v2.clean(grid,target,blocks)
        obs=rc.observe(cleaned,names,origin,domain,np.zeros_like(domain),use_reads=())
        readout=v4.face_readouts(cleaned,names,domain)
        output=defaultdict(list)
        for key in keys:
            if key["embryo"] in HELD:
                obs_records(output,key | dict(method="template"),obs,readout,True)
        return output


def inputs(project,out):
    tasks=prepare(project)
    bases=load(out,"frame_bases")
    choices=load(out,"target_signs")
    tensors=load(out,"average_tensors")
    old_frames=load(project.repo_root/OLD[2],"frames")
    old_quality=load(project.repo_root/OLD[2],"quality")
    payload={}
    for e in HELD:
        by=bases[bases.embryo.eq(e)]
        axes={row[0]:np.asarray(row[1:]).reshape(3,3)
              for row in by[["frame",*AXES]].itertuples(index=False,name=None)}
        sign=choices[choices.embryo.eq(e)][["sx","sy","sz"]].iloc[0].to_numpy()
        prior=tensors[tensors.embryo.eq(e)]
        avg={(r[0],r[1]):(np.asarray(r[2:5]),symmetric(r[5:]))
             for r in prior[["band","cell","r0","r1","r2",*MATRIX]].itertuples(index=False,name=None)}
        point=old_frames[(old_frames.embryo==e)&(old_frames.read=="d050")].set_index(["frame","method"]).to_dict("index")
        quality=old_quality[old_quality.embryo==e].set_index(["frame","method"]).to_dict("index")
        previous={}
        for t in tasks[e][0]:
            for m in ("A2c","SO05"):
                name="O" if m=="SO05" else m
                previous[t,m]=point[t,name],quality[t,name]
        payload[e]=(tasks[e],axes,sign,avg,previous)
    return payload


def packet(pool,e,selected,methods,args,deadline):
    task,axes,sign,avg,previous=args
    return pool.submit(reconstruct_batch,e,task,selected,methods,axes,sign,avg,previous,deadline)


def run_frames(project,out,workers):
    if (out/"reconstruction_complete.json").is_file():
        return
    if (out/"quality.csv.gz").exists():
        raise ValueError("partial reconstruction evidence already exists; refusing to append duplicate frames")
    proof=json.loads((out/"opening_proof.json").read_text())
    deadline=proof["epoch"]+DEADLINE
    manifest=load(out,"plan")
    payload=inputs(project,out)
    pilot={}
    for e in HELD[:2]:
        pilot[e]=[g.iloc[len(g)//2].frame for _,g in manifest[manifest.embryo.eq(e)].groupby("band")]
    with e5run.within(deadline),ProcessPoolExecutor(max_workers=workers) as pool:
        sample={packet(pool,e,[t],tuple(v4.ARMS),payload[e],deadline):(e,t)
                for e,ts in pilot.items() for t in ts}
        held=[job.result() for job in as_completed(sample)]
        timing=pd.DataFrame(row for part in held for row in part["timing"])
        save(out,"pilot_timing.csv.gz",timing)
        per_frame=timing.groupby(["embryo","frame","band"]).agg(seconds=("seconds","sum"),base=("base_seconds","max"))
        stage=(per_frame.seconds+per_frame.base).groupby("band").quantile(.9)
        estimate=float(1.8*stage.dot(manifest.band.value_counts())/workers+1800)
        # Compress a representative numeric batch to estimate retained evidence.
        import gzip
        pilot_sizes=sum(len(gzip.compress(pd.DataFrame(
            [row for part in held for row in part.get(name,[])]).to_csv(index=False).encode()))
                        for name in held[0])
        projected_bytes=int(pilot_sizes*len(manifest)/len(sample)+18_000_000)
        arms=tuple(v4.ARMS) if estimate<deadline-time() and projected_bytes<CAP else v4.PRIORITY
        write_json(out/"arm_lock.json",dict(arms=list(arms),estimate_seconds=estimate,estimate_bytes=projected_bytes,
                                           pilot_frames=len(sample),epoch=time()))
        print(f"Pilot locked {len(arms)} arms; projected {estimate/60:.1f} min, "
              f"{projected_bytes/1e6:.1f} MB",flush=True)
        for part in held:
            trial.persist(out,{k:[r for r in v if r["method"] in (*arms,"truth")] for k,v in part.items()})
        del held
        pending={packet(pool,e,sorted(set(args[0][0])-set(pilot.get(e,()))),arms,args,deadline):e
                 for e,args in payload.items()}
        training=load(project.repo_root/OLD[1],"skeleton_moments")
        full_plan=load(project.repo_root/OLD[1],"plan")
        for spec in trial.templates(training,full_plan):
            pending[pool.submit(template_batch,spec,deadline)]="template"
        for job in as_completed(pending):
            pending.pop(job)
            trial.persist(out,job.result())
    write_json(out/"reconstruction_complete.json",dict(epoch=time(),arms=arms))


def temporal(out,manifest,cells,observations,contacts,shuffle):
    active=observations[observations.usable].groupby(["embryo","frame"]).method.agg(set).to_dict()
    areas={(e,int(t),m):{read:dict(zip(zip(g.a,g.b,strict=True),g[read],strict=True)) for read in v4.MODES}
           for (e,t,m),g in contacts[contacts.usable].groupby(["embryo","frame","method"],sort=False)}
    values,roots=[],[]
    for e,group in manifest.groupby("embryo"):
        rows={r.frame:r for r in group.itertuples()}
        parents=dict(cells[cells.embryo.eq(e)].dropna(subset=["mother"])[["cell","mother"]].itertuples(
            index=False,name=None))
        for t,early in rows.items():
            start=set(early.roster.split(";"))
            for lag in (1,7):
                late=rows.get(t+lag)
                if late is None:
                    continue
                end=set(late.roster.split(";"))
                mapping=v2.root_mapping(start,end,parents)
                key=dict(embryo=e,pre_frame=t,frame=t+lag,lag=lag,band=early.band,
                         same_roster=start==end,crosses_division=bool(end-start),root_ok=mapping is not None,
                         cross_stage=early.band!=late.band,handoff=early.n_cells<=16 and late.n_cells>=17,
                         pre_cells=early.n_cells,late_cells=late.n_cells)
                roots.append(key | dict(mapping=";".join(f"{a}:{b}" for a,b in sorted((mapping or {}).items()))))
                if mapping is None:
                    continue
                valid=active.get((e,t),set()) & active.get((e,t+lag),set())
                for method in sorted(valid|{"shuffle"}):
                    if method=="shuffle":
                        a,b,source=shuffle[e,t],shuffle[e,t+lag],"truth"
                    else:
                        a,b,source=t,t+lag,method
                    for mode in v4.MODES:
                        first=areas.get((e,a,source),{}).get(mode,{})
                        last=areas.get((e,b,source),{}).get(mode,{})
                        metrics=v4.network(first,v4.collapse(last,mapping),start)
                        values.append(key | dict(readout=mode,method=method) | metrics)
    save(out,"root_pairs.csv.gz",roots)
    table=pd.DataFrame(values)
    save(out,"temporal_pairs.csv.gz",table)
    return table,areas


def pooled(table):
    return pd.concat([table,table[table.band.isin(BANDS[:2])].assign(band="4–16"),
                      table.assign(band="all")],ignore_index=True)


def features(manifest,net_frames,shapes,time_scores,areas):
    plans=manifest.set_index(["embryo","frame"])[["band","roster"]].to_dict("index")
    rows=[]
    active=net_frames[net_frames.usable]
    for (e,method,band),g in active.groupby(["embryo","method","band"],sort=False):
        pair_count=Counter()
        sums={m:Counter() for m in v4.MODES}
        for frame in g.frame:
            pair_count.update(combinations(plans[e,frame]["roster"].split(";"),2))
            for read in v4.MODES:
                sums[read].update(areas.get((e,frame,method),{}).get(read,{}))
        for mode in v4.MODES:
            rows.extend(dict(method=method,embryo=e,family="contact",readout=mode,band=band,
                             feature=f"{band}|{a}|{b}",value=sums[mode][a,b]/count/100)
                        for (a,b),count in pair_count.items())
    for (e,method,band),g in pooled(active).groupby(["embryo","method","band"],sort=False):
        for mode in v4.MODES:
            for feature,column,scale in (("contact_count","contact_count",10),
                  ("mean_area",mode+"_mean",100),("wall_fraction",mode+"_wall",.1)):
                rows.append(dict(method=method,embryo=e,family="embryo",readout=mode,band=band,
                                 feature=feature,value=g[column].mean()/scale))
    geometry=shapes[shapes.usable]
    for (e,method,band,cell),g in geometry.groupby(["embryo","method","band","cell"],sort=False):
        for field,unit in (("sphericity",.1),("elongation",.5)):
            value=g[field].mean()/unit
            if pd.notna(value):
                rows.append(dict(method=method,embryo=e,family="shape",readout="shared",band=band,
                                 feature=f"{band}|{cell}|{field}",value=value))
    selected=time_scores[time_scores.lag.eq(1)]
    for (mode,e,method,band),g in selected.groupby(["readout","embryo","method","band"],sort=False):
        for field in v2.TEMPORAL:
            values=g[field].dropna()
            if len(values):
                for aggregate,value in (("mean",values.mean()),("p90",values.quantile(.9))):
                    rows.append(dict(method=method,embryo=e,family="temporal",readout=mode,band=band,
                                     feature=f"{band}|{field}|{aggregate}",value=value))
    result=pd.DataFrame(rows)
    copy=result[(result.family!="temporal")&(result.method=="truth")].assign(method="shuffle")
    return pd.concat([result,copy],ignore_index=True)


def frozen(project):
    reference=project.repo_root/OLD[2]
    previous=project.repo_root/OLD[1]
    _,groups,split,_=v3run.fixed_reference(previous)
    coords=load(reference,"frozen_coordinates")
    same=load(reference,"population_draws")
    chosen=same[(same.method=="A2c")&(same.family=="contact")][["draw","a","b"]]
    pd.testing.assert_frame_equal(chosen.sort_values("draw").reset_index(drop=True),groups)
    old_vectors=load(reference,"features")
    old_summary=load(reference,"population_summary")
    return groups,split,coords,old_vectors,old_summary


def align_vectors(features,mode,band,family,coords):
    read="shared" if family=="shape" else mode
    frame=features[(features.family==family)&(features.readout==read)]
    names=coords[coords.family.eq(family)].sort_values("index").feature.tolist()
    if family=="embryo":
        frame=frame[frame.band.eq(band)]
    elif band=="4–16":
        names=[name for name in names if not name.startswith("17–24|")]
    elif band!="all":
        names=[name for name in names if name.startswith(band+"|")]
    result={}
    for method,g in frame.groupby("method"):
        result[method]=g.pivot(index="embryo",columns="feature",values="value").reindex(index=HELD,columns=names)
    return result


def _split_weights(split,n,drop=None):
    sides=[]
    for groups in split:
        weight=np.zeros((len(groups),n))
        weight[np.arange(len(groups))[:,None],groups]=1
        if drop is not None:
            weight[:,np.asarray(drop,dtype=int)]=0
        sizes=weight.sum(axis=1)
        sides.append((weight/np.maximum(sizes,1)[:,None],sizes>=2))
    valid=sides[0][1]&sides[1][1]
    return sides[0][0][valid],sides[1][0][valid]


def _energy(r,q,h,a,b):
    aa=np.sum((a@q)*a,axis=1)
    bb=np.sum((b@r)*b,axis=1)
    return 2*np.sum((a@h)*b,axis=1)-aa-bb


def _distance_cache(a,b):
    scale=np.sqrt(a.shape[1])
    return cdist(a,a)/scale,cdist(b,b)/scale,cdist(b,a)/scale


def _shift_metrics(a,b,selected):
    first=a[selected]
    after=b[selected]
    residual=after-first
    count,d=residual.shape
    dot=residual@residual.T/d
    t=np.diag(dot).mean()
    b0=(dot.sum()-np.trace(dot))/(count*(count-1))
    return t,b0,b0/t if t else np.nan


def _value(cache,a,b,split,deleted=None):
    r,q,h=cache
    ai,bi=_split_weights(split,len(r),deleted)
    if len(ai)==0:
        return {}
    baseline=_energy(r,r,r,ai,bi)
    scores=_energy(r,q,h,ai,bi)
    mask=np.ones(len(r),dtype=bool)
    if deleted is not None:
        mask[np.asarray(deleted,dtype=int)]=False
    keep=np.flatnonzero(mask)
    if len(keep)<2:
        return {}
    i,j=np.triu_indices(len(keep),1)
    ti,tj=keep[i],keep[j]
    old=r[ti,tj]
    delta=q[ti,tj]-old
    cutoff=float(np.quantile(baseline,.95))
    value=float(np.median(scores))
    shift=float(np.median(delta))
    iqr=float(np.quantile(old,.75)-np.quantile(old,.25))
    t,b0,ratio=_shift_metrics(a,b,keep)
    denom=float(np.median(old))
    rho=value/cutoff if cutoff>0 else np.nan
    beta=float(np.sqrt(max(b0,0))/denom) if denom>0 else np.nan
    variance=np.sqrt(np.mean(np.var(b[keep],axis=0,ddof=1)))
    truth_variance=np.sqrt(np.mean(np.var(a[keep],axis=0,ddof=1)))
    return dict(energy=value,energy_p95=cutoff,rho=rho,delta=shift,reference_iqr=iqr,
                B=b0,T=t,B_over_T=ratio,beta=beta,truth_pair_median=denom,
                dispersion_ratio=variance/truth_variance if truth_variance>0 else np.nan,
                pass_energy=value<=cutoff+1e-12,pass_dispersion=abs(shift)<=iqr+1e-12,
                splits=len(ai),embryos=len(keep))


def populations(out,features,coord,groups,split,arms,uncertain):
    rows,draws,pairs,sensitivity,loo=[],[],[],[],[]
    for mode,band,family in product(v4.MODES,BANDS,v3.FAMILIES):
        mats=align_vectors(features,mode,band,family,coord)
        truth=mats["truth"]
        a=truth.to_numpy()
        keys=dict(readout=mode,band=band,family=family,dimensions=truth.shape[1])
        results=[]
        for method in ("template","shuffle",*arms):
            key=keys | dict(method=method)
            b=mats[method].to_numpy() if method in mats else np.full_like(a,np.nan)
            missing=int(np.count_nonzero(~np.isfinite(a)|~np.isfinite(b)))
            if missing or not a.shape[1]:
                results.append(key | dict(scored=False,missing=missing))
                continue
            cache=_distance_cache(a,b)
            summary=_value(cache,a,b,split)
            results.append(key | summary | dict(scored=True,missing=0))
            if mode=="orthogonal" or family!="shape":
                aa,bb=_split_weights(split,len(a))
                true,pred,cross=cache
                draws.append(groups.assign(**key,reference=_energy(true,true,true,aa,bb),
                                           energy_scaled=_energy(true,pred,cross,aa,bb)))
                i,j=np.triu_indices(len(a),1)
                pairs.append(pd.DataFrame(dict(i=i,j=j,embryo_i=np.asarray(HELD)[i],
                             embryo_j=np.asarray(HELD)[j],reference=true[i,j],
                             reconstructed=pred[i,j],delta=pred[i,j]-true[i,j])).assign(**key))
            if method in arms and family in {"contact","shape"}:
                for i,embryo in enumerate(HELD):
                    reduced=_value(cache,a,b,split,[i])
                    loo.append(key | dict(excluded=embryo,**{m:reduced[m] for m in ("rho","beta")}))
            if uncertain:
                item=_value(cache,a,b,split,uncertain)
                sensitivity.append(key | item)
        controls={r["method"]:r["scored"] and not (r["pass_energy"] and r["pass_dispersion"]) for r in results[:2]}
        support=controls["template"] and (family!="temporal" or controls["shuffle"])
        for r in results:
            method=r["method"]
            if method in controls:
                grade="detected" if controls[method] else "undetected"
            elif r["scored"] and support:
                grade="pass" if r["pass_energy"] and r["pass_dispersion"] else "fail"
            else:
                grade="indeterminate"
            rows.append(r | dict(grade=grade,controls_ok=support))
    summary=pd.DataFrame(rows)
    leave=pd.DataFrame(loo)
    save(out,"population_summary.csv.gz",summary)
    save(out,"population_draws.csv.gz",pd.concat(draws,ignore_index=True))
    save(out,"population_pair_distances.csv.gz",pd.concat(pairs,ignore_index=True))
    save(out,"factorial_leave_one_inputs.csv.gz",leave)
    if not uncertain:
        sensitive=summary.assign(note="no uncertain embryos; same retained cohort")
    else:
        sensitive=pd.DataFrame(sensitivity).assign(note="uncertain embryos excluded within each frozen split")
    save(out,"orientation_sensitivity.csv.gz",sensitive)
    return summary,leave


def wrong_area(out,frames,times):
    metrics=["truth_total","pred_total","miss_area","false_area"]
    keys=["readout","method","band","embryo"]
    summed=pooled(frames).groupby(keys)[metrics].sum().reset_index()
    ref=times[(times.method=="truth")&(times.lag==1)&times.same_roster]
    reference=pooled(ref).groupby(keys)[metrics].sum().reset_index()
    for f in (summed,reference):
        f["miss_ratio"]=f.miss_area/f.truth_total.replace(0,np.nan)
        f["false_ratio"]=f.false_area/f.pred_total.replace(0,np.nan)
    save(out,"wrong_area_embryos.csv.gz",summed)
    save(out,"wrong_area_reference.csv.gz",reference)
    group=summed.groupby(keys[:-1])[["miss_ratio","false_ratio"]].median().reset_index()
    limit=(2*reference.groupby(["readout","band"])[["miss_ratio","false_ratio"]].median()).rename(
        columns={"miss_ratio":"miss_limit","false_ratio":"false_limit"})
    summary=group.join(limit,on=["readout","band"])
    summary["wrong_pass"]=(summary.miss_ratio<=summary.miss_limit)&(summary.false_ratio<=summary.false_limit)
    save(out,"wrong_area_summary.csv.gz",summary)
    return summary


def point_tables(out,frames,quality,cells,times):
    checks=[*trial.PASS_FIELDS,"hard_ok"]
    for name,data,keys,metrics in (
        ("point",frames,["readout","method","band","embryo"],
         [*rc.MEASURES,"centroid_rms_um"]),
        ("shape_bias",cells,["method","band","embryo"],
         ["bias_sphericity","bias_elongation","centroid_error_um"]),
    ):
        by=pooled(data[data.hard_ok]).groupby(keys)[metrics].median().reset_index()
        save(out,f"{name}_embryos.csv.gz",by)
        save(out,f"{name}_summary.csv.gz",by.groupby(keys[:-1])[metrics].median().reset_index())
    by=pooled(quality).groupby(["method","band","embryo"])[checks].agg(["sum","size"])
    by.columns=["_".join(c) for c in by.columns]
    save(out,"quality_embryos.csv.gz",by.reset_index())
    save(out,"hard_failures.csv.gz",quality[~quality.hard_ok])
    source=cells[cells.hard_ok]
    near=source.truth_near|source.pred_near
    angles=pd.concat([source.assign(axis_group="all"),source[near].assign(axis_group="near"),
                      source[~near].assign(axis_group="distinct")])
    keys=["method","band","axis_group","embryo"]
    angles=pooled(angles).groupby(keys)[["axis0_deg","axis1_deg","axis2_deg"]].median().reset_index()
    save(out,"axis_error_embryos.csv.gz",angles)
    save(out,"axis_error_summary.csv.gz",angles.groupby(keys[:-1])[["axis0_deg","axis1_deg","axis2_deg"]].median().reset_index())
    evidence=source.sort_values(["method","embryo","cell","frame"]).copy()
    fields=[f"{side}_{field}" for field in SHAPES for side in ("truth","pred")]
    lag=evidence.groupby(["method","embryo","cell"])[["frame",*fields]].shift()
    match=evidence.frame.sub(lag.frame).eq(1)
    current=evidence.loc[match,["method","embryo","frame","cell"]].assign(pre_frame=lag.loc[match,"frame"].astype(int))
    for field in SHAPES:
        a=evidence.loc[match,f"truth_{field}"]-lag.loc[match,f"truth_{field}"]
        b=evidence.loc[match,f"pred_{field}"]-lag.loc[match,f"pred_{field}"]
        current[f"truth_jump_{field}"]=a.abs()
        current[f"pred_jump_{field}"]=b.abs()
        current[f"jump_error_{field}"]=(b-a).abs()
    strata=["same_roster","crosses_division","handoff"]
    meta=times[times.lag.eq(1)&times.readout.eq("orthogonal")&times.method.eq("truth")]
    current=current.merge(meta[["embryo","frame","pre_frame","band",*strata]],
                          on=["embryo","frame","pre_frame"],validate="many_to_one")
    save(out,"shape_jump_cells.csv.gz",current)
    metrics=[col for col in current if "_jump_" in col or col.startswith("jump_error_")]
    by=current.groupby(["method","band","embryo","frame",*strata])[metrics].median().reset_index()
    rows=pd.concat([by.assign(stratum="all"),*(by[by[k]].assign(stratum=k) for k in strata)])
    keys=["method","band","stratum","embryo"]
    p=pooled(rows).groupby(keys)[metrics].median().reset_index()
    save(out,"shape_jump_embryos.csv.gz",p)
    save(out,"shape_jump_summary.csv.gz",p.groupby(keys[:-1])[metrics].median().reset_index())


def edge_offsets(out,features,coord,top,arms):
    table=[]
    for mode in v4.MODES:
        all_vectors=align_vectors(features,mode,"all","contact",coord)
        truth=all_vectors["truth"]
        mean=truth.mean()*100
        for method in arms:
            arm=all_vectors[method]
            avg=arm.mean().where(arm.notna().all())*100
            delta=avg-mean
            rows=pd.DataFrame(dict(readout=mode,method=method,feature=mean.index,
                                   truth_um2=mean,pred_um2=avg,signed_um2=delta,
                                   relative=delta/mean.replace(0,np.nan)))
            table.append(rows.reset_index(drop=True))
    rows=pd.concat(table,ignore_index=True)
    save(out,"edge_bias_all.csv.gz",rows)
    score=top[["feature"]].assign(rank=np.arange(1,len(top)+1)).merge(rows,on="feature",validate="one_to_many")
    save(out,"edge_bias_top20.csv.gz",score)


def factors(out,pop,leave,arms):
    if set(arms)!=set(v4.ARMS):
        save(out,"factorial.csv.gz",[dict(status="incomplete factorial")])
        return
    groups=["readout","band","family"]
    rows,jack=[],[]
    data=pop[pop.method.isin(arms)&pop.family.isin(["contact","shape"])]
    for names,g in data.groupby(groups):
        lookup=g.set_index("method")
        sample=leave
        key=dict(zip(groups,names,strict=True))
        for field,value in key.items():
            sample=sample[sample[field].eq(value)]
        for metric in ("rho","beta"):
            levels=lookup[metric].reindex(arms)
            complete=bool(np.isfinite(levels).all())
            actual=v4.factorial(levels.to_dict())
            values={name:[] for name in actual}
            for e,holdout in sample.groupby("excluded"):
                levels=holdout.set_index("method")[metric].reindex(arms)
                if not np.isfinite(levels).all():
                    continue
                estimate=v4.factorial(levels.to_dict())
                for term,value in estimate.items():
                    jack.append(key | dict(metric=metric,term=term,excluded=e,effect=value))
                    values[term].append(value)
            for term,value in actual.items():
                finite=np.asarray(values[term],dtype=float)
                rows.append(key | dict(metric=metric,term=term,effect=value,complete=complete,loo_n=len(finite),
                                       same_sign=int((np.sign(finite)==np.sign(value)).sum()),
                                       loo_min=float(finite.min()) if len(finite) else np.nan,
                                       loo_max=float(finite.max()) if len(finite) else np.nan))
    save(out,"factorial.csv.gz",rows)
    save(out,"factorial_jackknife.csv.gz",jack)


def judgments(out,pop,quality,wrong,arms,lock,reproduced):
    full=pop[(pop.band=="all")&pop.method.isin(arms)]
    q=quality.groupby("method").hard_ok.agg(passes="sum",frames="size")
    q["valid"]=(1-q.passes/q.frames)<=.01
    if len(q)!=len(arms) or not q.frames.eq(511).all():
        raise ValueError("missing full-cohort frames")
    table=[]
    rulings={}
    for mode in v4.MODES:
        read=full[full.readout.eq(mode)]
        ratios=read.pivot(index="method",columns="family",values="rho")
        c=ratios.loc["A2c","contact"]-ratios.loc["FO1","contact"]
        s=ratios.loc["A2c","shape"]-ratios.loc["FO1","shape"]
        controls=bool(read.controls_ok.all())
        endpoints=read[read.method.isin(["A2c","FO1"])]
        valid=bool(reproduced and controls and endpoints.scored.all()
                   and q.loc[["A2c","FO1"],"valid"].all() and np.isfinite([c,s]).all())
        wrong_read=wrong[(wrong.readout==mode)&wrong.band.eq("all")].set_index("method")
        gates,retained={},{}
        for method in arms:
            grade=read[read.method.eq(method)].set_index("family").grade
            gate=bool(q.loc[method,"passes"]==511 and grade.eq("pass").all() and wrong_read.loc[method,"wrong_pass"])
            cr=(ratios.loc["A2c","contact"]-ratios.loc[method,"contact"])/c if c>=.2 else np.nan
            sr=(ratios.loc["A2c","shape"]-ratios.loc[method,"shape"])/s if s>=.2 else np.nan
            gates[method]=gate
            retained[method]=bool(q.loc[method,"valid"] and cr>=2/3-1e-12 and sr>=2/3-1e-12)
            table.append(dict(readout=mode,method=method,passes=int(q.loc[method,"passes"]),valid=bool(q.loc[method,"valid"]),
                              contact_rho=ratios.loc[method,"contact"],shape_rho=ratios.loc[method,"shape"],
                              contact_R=cr,shape_R=sr,contact_grade=grade.contact,shape_grade=grade["shape"],
                              temporal_grade=grade.temporal,embryo_grade=grade.embryo,
                              wrong_pass=wrong_read.loc[method,"wrong_pass"],gate=gate,retention_pass=retained[method]))
        step,arm=v4.ordered_decision(valid,c,s,gates,retained)
        rulings[mode]=dict(step=step,arm=arm,contact_gain=float(c) if np.isfinite(c) else None,
                           shape_gain=float(s) if np.isfinite(s) else None,
                           controls=controls,reproduced=reproduced)
    primary=lock["readout"]
    save(out,"retention.csv.gz",table)
    write_json(out/"decision.json",dict(primary=primary,measurement_pass=lock["passed"],rulings=rulings,
              disagrees=(rulings["normal"]["step"],rulings["normal"]["arm"])!=
                        (rulings["orthogonal"]["step"],rulings["orthogonal"]["arm"])))
    return rulings[primary]


def analyze(project,out):
    if not (out/"reconstruction_complete.json").is_file():
        raise ValueError("reconstruction must complete before analysis")
    proof=json.loads((out/"opening_proof.json").read_text())
    arm_lock=json.loads((out/"arm_lock.json").read_text())
    area_lock=json.loads((out/"area_lock.json").read_text())
    arms=tuple(arm_lock["arms"])
    with e5run.within(proof["epoch"]+DEADLINE):
        manifest,q,pred,obs,contacts,shapes,net,replay=(load(out,name) for name in
            ("plan","quality","frames","observations","contacts","shapes","net_frames","replay"))
        q=q.sort_values(["method","embryo","frame"])
        if q.duplicated(["method","embryo","frame"]).any() or len(q)!=511*len(arms):
            raise ValueError("nonunique or incomplete reconstruction coverage")
        expected=511*(2 if "SO05" in arms else 1)
        match=bool(len(replay)==expected and replay[["score_ok","quality_ok"]].all().all())
        save(out,"replay_status.csv.gz",[dict(expected=expected,observed=len(replay),reproduced=match,
             max_score_delta=replay.max_score_delta.max(),max_quality_delta=replay.max_quality_delta.max())])
        project_root=project.repo_root
        cells=pd.read_csv(project.derived_dir/"cells.csv",usecols=["embryo","cell","mother"])
        shuffle=load(project_root/OLD[1],"shuffle_order").set_index(["embryo","frame"]).source.to_dict()
        times,areas=temporal(out,manifest,cells,obs,contacts,shuffle)
        feat=features(manifest,net,shapes,times,areas)
        save(out,"features.csv.gz",feat)
        split_groups,split,coord,old_features,old_summary=frozen(project)
        save(out,"frozen_coordinates.csv.gz",coord)
        # Native truth, controls, and replayed arms should reproduce v3 vectors
        # on the complete cohort at all frozen coordinates.
        parity=[]
        method_map={"truth":"truth","template":"template","shuffle":"shuffle","A2c":"A2c","SO05":"O"}
        for family in v3.FAMILIES:
            new=align_vectors(feat,"orthogonal","all",family,coord)
            original=old_features[old_features.family.eq(family)]
            for method,original_name in method_map.items():
                if method not in new:
                    continue
                a=new[method]
                b=original[original.method.eq(original_name)].pivot(index="embryo",columns="feature",values="value")
                b=b.reindex(index=HELD,columns=a.columns)
                ok=np.allclose(a,b,atol=1e-10,rtol=1e-10,equal_nan=True)
                maximum=np.nanmax(np.abs(a.to_numpy()-b.to_numpy()))
                parity.append(dict(family=family,method=method,original=original_name,matched=ok,max_delta=maximum))
        save(out,"feature_replay.csv.gz",parity)
        match=match and all(r["matched"] for r in parity)
        signs=load(out,"target_signs")
        uncertain=[HELD.index(e) for e in signs[signs.uncertain].embryo]
        pop,leave=populations(out,feat,coord,split_groups,split,arms,uncertain)
        wrong=wrong_area(out,pred,times)
        point_tables(out,pred,q,load(out,"cells"),times)
        edge_offsets(out,feat,coord,load(project_root/OLD[2],"edge_bias_top20"),arms)
        factors(out,pop,leave,arms)
        for path,h in proof["earlier"].items():
            if digest(project_root/path)!=h:
                raise ValueError(f"existing artifact changed: {path}")
        result=judgments(out,pop,q,wrong,arms,area_lock,match)
        size=sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
        if size>CAP:
            raise ValueError(f"v4 disk budget exceeded at {size} bytes")
        write_json(out/"complete.json",dict(total_seconds=time()-proof["epoch"],bytes=size,
                   arms=arms,primary=area_lock["readout"],decision=result,
                   analyzer_sha256=digest(Path(__file__).resolve())))
        print(f"V4 selected branch {result['step']}, arm {result['arm']}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("measure","train","reconstruct","analyze","all"))
    parser.add_argument("--workers",type=int,default=6,choices=range(1,9))
    args=parser.parse_args()
    project,out=config()
    if args.phase in ("measure","all") and not (out/"area_lock.json").is_file():
        measure(project,out,args.workers)
    if args.phase in ("train","all") and not (out/"average_tensors.csv.gz").is_file():
        train(project,out,args.workers)
    if args.phase in ("reconstruct","all"):
        run_frames(project,out,args.workers)
    if args.phase in ("analyze","all") and not (out/"complete.json").is_file():
        analyze(project,out)


if __name__=="__main__":
    main()
