#!/usr/bin/env python3
"""Execute the registered r1c phases."""

import argparse
import json
from pathlib import Path
from time import time, perf_counter
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import product
from scipy.spatial.distance import cdist

import numpy as np
import pandas as pd

import run_level1 as old
import run_level1b as b
from embryo4d.mainline import level1 as r1, level1b as r1b, level1c as c

OUT = Path("runs/mainline_dev/level1_r1c")
PLAN = Path("docs/plans/2026-12-22-level1-r1c-dispatch-GPT-Sol-claude.md")
DEADLINE = 10800
COUNTS = (12, 13, 13, 13)


def cohort(fold, data):
    held = old.FOLDS[fold - 1]
    c.check_training(tuple(data), 17)
    c.check_training(held, 17 - COUNTS[fold - 1])
    train = tuple(e for e in data if e not in held)
    c.check_training(train, COUNTS[fold - 1])
    assert set(held).issubset(data)
    return tuple(sorted(train)), held


def pair_structure(tree, training):
    near = {stage:c.near_pairs(np.stack([c.stage_points(s, stage) for s in training])) for stage in c.STAGES}
    sisters, cross = r1.sister_events(tree), r1.branches_at_stages(tree)
    assert len(sisters) == 8, "expected eight sister-period pairs"
    return near, sisters, cross


def pair_names(tree, structure, block):
    near, sisters, cross = structure
    if block == "branch_distance":
        return [(stage,tree.names[a],tree.names[b]) for stage,a,b in cross]
    pairs = sisters if block == "sister_period" else near[int(block[4:])]
    stage = 0 if block == "sister_period" else int(block[4:])
    return [(stage,tree.names[a],tree.names[b]) for a,b in pairs]


def variance_rows(tree, structure, groups, fold, arm):
    result = []
    for block, train in groups["train"].items():
        tn, tv = c.variances(train)
        hn, hv = c.variances(groups["held"][block])
        gn, gv = c.variances(groups["samples"][block])
        applicable = (tn >= 8) & (hn >= 3)
        names = pair_names(tree,structure,block)
        for i in np.flatnonzero(applicable):
            stage, p, q = names[i]
            parents = dict(zip(tree.names,range(len(tree.names))))
            pi, qi = parents[p], parents[q]
            sister = pi in tree.parents and tree.parents.get(pi) == tree.parents.get(qi)
            result.append(dict(fold=fold, arm=arm, block=block, stage=stage, a=p, b=q, sister=sister,
                train_n=tn[i], train_var=tv[i], held_n=hn[i], held_var=hv[i], generated_n=gn[i],
                generated_var=gv[i], effective=gn[i]/len(groups["samples"][block])))
    return result


def true_reference(out, tree, folds, templates, dt, originals):
    rows, shuffle, sub = [], [], []
    for fold,data in sorted(folds.items()):
        train, held = cohort(fold,data)
        donors = [data[e] for e in train]
        tests = [data[e] for e in held]
        structure = pair_structure(tree, donors)
        raw_train = c.block_arrays(tree,donors,structure,dt)
        raw_held = c.block_arrays(tree,tests,structure,dt)
        reconstructed = []
        times, radii, _ = templates[fold]
        for test in tests:
            shell = r1.Shell(times,radii,r1b.shell_marks(test))
            rebuilt,_ = r1b.reconstruct_truth(test,shell,dt)
            reconstructed.append(rebuilt)
        restored = c.block_arrays(tree,reconstructed,structure,dt)
        rows.extend(variance_rows(tree,structure,dict(train=raw_train,held=raw_held,samples=restored),fold,"restored"))
        for stage in (14,24):
            key=f"near{stage}"
            points = np.stack([c.stage_points(s,stage) for s in tests])
            pairs=structure[0][stage]
            keep=(np.isfinite(raw_held[key]).sum(axis=0)>=3)&(np.isfinite(raw_train[key]).sum(axis=0)>=8)
            _, ref=c.variances(raw_train[key][:,keep])
            for draw in range(1,201):
                rng=r1.random_stream(fold,draw,6)
                perm=np.stack([rng.permutation(len(tests)) for _ in tree.names],axis=1)
                permuted=points[perm,np.arange(len(tree.names))]
                _, sample=c.variances(c.pair_distances(permuted,pairs[keep]))
                assert np.isfinite(sample).all(), "permutation lost the minimum support for variance"
                shuffle.append(dict(fold=fold,stage=stage,draw=draw,variance=np.mean(sample),
                                    reference=np.mean(ref)))
        real=np.stack([r1.features(tree,s,dt)["centroid"] for s in (*donors,*tests)])
        z=r1.Standardization.fit(real[:len(train)]).apply(real)
        donor=z[:len(train)]-z[:len(train)].mean(axis=0)
        basis=c.subspace(donor)
        assert len(basis)==len(train)-1
        rng=r1.random_stream(fold,0,7)
        mixes=rng.normal(size=(256,len(train)))@donor
        for arm,v in (("real",z[len(train):]-z[:len(train)].mean(axis=0)),("mix",mixes)):
            sub.extend(dict(fold=fold,arm=arm,sample=i,ratio=x)
                       for i,x in enumerate(c.projection_ratio(v,basis),1))
    table, permutations, projections=map(pd.DataFrame,(rows,shuffle,sub))
    for name,v in (("selfcheck_pair_variance",table),("selfcheck_permutations",permutations),
                   ("selfcheck_subspace",projections)):
        old.append_csv(out,name,v)
    v=table.groupby(["fold","block"])[["train_var","held_var","generated_var"]].mean()
    pooled=v.groupby("block").mean()
    compare=np.sqrt(pooled.held_var/pooled.train_var)
    restored=np.sqrt(pooled.generated_var/pooled.held_var)
    perm=permutations.groupby(["stage","draw"])[["variance","reference"]].mean()
    perm_ratio=np.sqrt(perm.variance/perm.reference).groupby("stage").median()
    sub_medians=projections.groupby(["fold","arm"]).ratio.median().groupby("arm").mean()
    checks=dict(inherited=originals["passed"], real_ratio=compare.to_dict(), reconstructed_ratio=restored.to_dict(),
        shuffle=perm_ratio.to_dict(), subspace=sub_medians.to_dict())
    checks["passed"]=bool(checks["inherited"] and all(c.grade(compare[key])=="pass" for key in c.PRIMARY)
            and (perm_ratio>1.25).all() and sub_medians["mix"]>sub_medians["real"]+.10)
    old.write_json(out/"r1c_selfcheck.json",checks)
    return checks


def dispatch(stage,out,project,due,scratch):
    tree,folds,templates=b.read_truth(project.repo_root/old.OUT)
    dt=project.dt_min_group1
    if stage=="selfcheck":
        inherited=b.truth_check(out,tree,folds,templates,dt)
        old.write_json(out/"selfcheck.json",inherited)
        status=true_reference(out,tree,folds,templates,dt,inherited)
        print(json.dumps(status),flush=True)
        if not status["passed"]:
            old.write_json(out/"decision.json",dict(rule=1,stage="selfcheck"))
        return
    assert json.loads((out/"r1c_selfcheck.json").read_text())["passed"]
    if stage=="skeleton":
        run_skeleton(out,tree,folds,templates,dt,scratch)
    elif stage=="shell":
        run_shell(project,out,tree,dt,due,scratch)
    elif stage=="shell-resume":
        resume_shell(project,out,tree,dt,due,scratch)
    else:
        run_trial(project,out,tree,folds,dt,due,scratch)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("selfcheck","skeleton","shell","shell-resume","trial"))
    parser.add_argument("--scratch",type=Path,required=True)
    args=parser.parse_args()
    project=old.v4run.load_config()
    out=project.repo_root/OUT
    proof=json.loads((out/"opening_proof.json").read_text())
    assert old.v5run.digest(out/"preregistration.md")==proof["registration"]
    assert old.v5run.digest(project.repo_root/PLAN)==proof["dispatch"]
    due=proof["epoch"]+DEADLINE
    with old.e5run.within(due):
        dispatch(args.stage,out,project,due,args.scratch)

def record_parameters(out,fold,fitted,scale):
    labels=[f"{n}/{a}/{axis}" for n in fitted.tree.names for a in c.AGES for axis in range(3)]
    old.append_csv(out,"path_parameters",pd.DataFrame(dict(fold=fold,coordinate=labels,
        mean=fitted.path_mean.ravel(),sd=fitted.path_sd.ravel(),elastic_scale=scale)))
    old.append_csv(out,"path_correlation",pd.DataFrame(fitted.path_corr).assign(fold=fold,age=c.AGES))
    t=fitted.tree
    old.append_csv(out,"split_parameters",pd.DataFrame([dict(fold=fold,mother=t.names[cell],axis=axis,
        fraction=fitted.fraction[i],parent_sd=fitted.bridge_sd[i,axis,0],
        midpoint_sd=fitted.bridge_sd[i,axis,1],separation_sd=fitted.bridge_sd[i,axis,2],
        parent_midpoint=fitted.bridge_corr[i,axis,0,1],parent_separation=fitted.bridge_corr[i,axis,0,2],
        midpoint_separation=fitted.bridge_corr[i,axis,1,2],g=fitted.g[i,axis,0])
        for i,cell in enumerate(t.events) for axis in range(3)]))
    clock=fitted.clock
    old.append_csv(out,"clock_parameters",pd.DataFrame(dict(fold=fold,cell=[t.names[i] for i in t.events],
        mean=clock.mean,sd=clock.sd,observed_sd=clock.observed_sd,parent_corr=clock.parent_corr,
        sister_corr=clock.sister_corr,start=fitted.start,tail_mean=fitted.tail[0],tail_sd=fitted.tail[1],dt=fitted.dt)))
    shares=[t.names[i] for i in t.roots[:-1]]+[t.names[i] for i in t.events]
    old.append_csv(out,"share_shell_parameters",pd.DataFrame(dict(fold=fold,
        label=shares+["log_volume","log_ax0_ax2","log_ax1_ax2"],mean=fitted.other_mean,sd=fitted.other_sd)))
    old.append_csv(out,"root_share_curves",pd.DataFrame(fitted.balance,columns=shares[:3]).assign(fold=fold,age=r1.AGES))
    old.append_csv(out,"split_share_curves",pd.DataFrame(fitted.splits.T,columns=shares[3:]).assign(fold=fold,age=r1.AGES))
    old.append_csv(out,"radial",pd.DataFrame(fitted.radial.reshape(3,-1).T,columns=r1.BANDS).assign(
        fold=fold,direction=np.arange(fitted.radial.size//3)))
    old.append_csv(out,"shell_times",pd.DataFrame(dict(fold=fold,band=r1.BANDS,time=fitted.shape_times)))


def nearest_metrics(data, stage):
    j=c.stage_index(data,stage)
    if j is None:
        return {}
    ids=data.active[j]
    xyz=data.position[j,ids]
    w=data.share[j,ids]
    radii=np.cbrt(3*np.exp(data.shell[j,0])*w/(4*np.pi))
    d=cdist(xyz,xyz)
    np.fill_diagonal(d,np.inf)
    closest=d.argmin(axis=1)
    nearest=d[np.arange(len(d)),closest]
    ratio=nearest/(radii+radii[closest])
    return dict(near_p10=np.quantile(nearest,.1), radius_ratio_p5=np.quantile(ratio,.05),
                radius_ratio_p10=np.quantile(ratio,.1))


def turnover(data):
    last=None
    changes,eligible=0,0
    for j,row in enumerate(data.position):
        ids=np.flatnonzero(data.active[j])
        points=row[ids]
        d=cdist(points,points)
        np.fill_diagonal(d,np.inf)
        now=dict(zip(ids,ids[d.argmin(axis=1)],strict=True)) if len(ids)>1 else {}
        if last is not None:
            same=last.keys()&now.keys()
            eligible+=len(same)
            changes+=sum(last[i]!=now[i] for i in same)
        last=now
    return changes/eligible if eligible else np.nan


def assess_fold(out,tree,structure,fold,train,held,groups,dt):
    labels=r1.feature_labels(tree)
    sisters,cross=structure[1:]
    identities={"train":train,"held":held,"B+":list(range(1,257)),"E":list(range(1,257))}
    features={}
    for arm,samples in groups.items():
        point=[r1.features(tree,s,dt) for s in samples]
        joint=[r1.joint(tree,s,dt,cross,sisters) for s in samples]
        features[arm]={part:np.stack([x[part] for x in source]) for source in (point,joint)
                       for part in source[0]}
    joint_labels={
        "branch_distance":[f"{stage}/{tree.names[a]}/{tree.names[b]}" for stage,a,b in cross],
        "split_shell":[f"{tree.names[i]}/{k}" for i in tree.events for k in range(3)]+["x/z","y/z"],
        "sister_period":[f"{tree.names[a]}/{tree.names[b]}" for a,b in sisters]}
    splits=r1.train_groups(fold,len(train),len(held))
    names=np.asarray(train)[splits]
    old.append_csv(out,"group_ids",pd.DataFrame(dict(fold=fold,draw=np.arange(1,len(splits)+1),
                            a=[";".join(x) for x in names[:,0]],b=[";".join(x) for x in names[:,1]])))
    scores,groupscores,missing,excluded=[],[],[],[]
    maps={arm:{} for arm in groups}
    for key,cols in (labels|joint_labels).items():
        spec=r1.Standardization.fit(features["train"][key])
        old.append_csv(out,"standardization",pd.DataFrame(dict(fold=fold,block=key,index=np.arange(len(cols)),
            coordinate=cols,mean=spec.mean,sd=spec.sd,keep=spec.keep,donors=spec.support)))
        for arm,items in features.items():
            values=items[key]
            maps[arm][key]=spec.apply(values)
            if key in labels:
                f=pd.DataFrame(values,columns=cols).assign(fold=fold,arm=arm,sample=identities[arm])
                old.append_csv(out,"features_"+key,f)
            else:
                f=pd.DataFrame(values[:,spec.keep],columns=np.flatnonzero(spec.keep)).assign(arm=arm,sample=identities[arm])
                old.append_csv(out,f"joint_{key}_fold{fold}",f,fmt="%.10g")
            i,j=np.nonzero(~np.isfinite(values)&spec.keep)
            missing.extend(dict(fold=fold,block=key,arm=arm,sample=identities[arm][a],coordinate=cols[b])
                           for a,b in zip(i,j,strict=True))
    for arm,p in maps.items():
        p["joint"]=np.concatenate([p[x] for x in joint_labels],axis=1)/np.sqrt(3)
    for key in (*labels,"joint"):
        for arm in ("B+","E"):
            values,reference,samples=r1.scores(maps["train"][key],maps["held"][key],maps[arm][key],splits)
            scores.append(dict(fold=fold,block=key,arm=arm)|values)
            for a,x in ((arm,samples),("reference",reference)) if arm=="B+" else ((arm,samples),):
                groupscores.extend(dict(fold=fold,block=key,arm=a,draw=i,energy=y)
                                   for i,y in enumerate(x,1))
    for key,values in (("score_folds",scores),("distribution_groups",groupscores),("missing_features",missing)):
        old.append_csv(out,key,pd.DataFrame(values))
    combined={a:np.concatenate([p[k] for k in labels],axis=1)/2 for a,p in maps.items()}
    z=maps["train"]["centroid"]
    center=z.mean(axis=0)
    basis=c.subspace(z)
    for arm in ("held","B+","E"):
        dist=r1.nearest(combined[arm],combined["train"])
        ratio=c.projection_ratio(maps[arm]["centroid"]-center,basis)
        old.append_csv(out,"copy_subspace",pd.DataFrame(dict(fold=fold,arm=arm,sample=identities[arm],
            nearest_training=dist,subspace=ratio)))
    diag=[b.generation_sd(tree,features["train"]["centroid"],features[arm]["centroid"]).assign(fold=fold,arm=arm)
          for arm in ("B+","E")]
    old.append_csv(out,"generation_sd",pd.concat(diag,ignore_index=True))


def run_skeleton(out,tree,folds,templates,dt,scratch):
    import pickle
    from dataclasses import replace
    selected={}
    checks=[]
    old.append_csv(out,"lineage",pd.DataFrame(dict(cell=np.arange(len(tree.names)),name=tree.names,
        mother=[tree.names[tree.parents[i]] if i in tree.parents else None for i in range(len(tree.names))])))
    for fold,truth in sorted(folds.items()):
        train,held=cohort(fold,truth)
        model=c.fit(tree,train,truth,templates[fold],dt,COUNTS[fold-1])
        signature=pickle.dumps(model,protocol=5)
        for e in held:
            s=truth[e]
            other=truth|{e:replace(s,position=s.position+40,events=s.events+5,share=s.share/3,shell=s.shell+4)}
            perturbed=c.fit(tree,train,other,templates[fold],dt,COUNTS[fold-1])
            equal=signature==pickle.dumps(perturbed,protocol=5)
            assert equal,(fold,e)
            checks.append(dict(fold=fold,embryo=e,equal=equal))
        matrix,scale=c.pairing_mixer(model,fold)
        record_parameters(out,fold,model,scale)
        groups={"train":[truth[e] for e in train],"held":[truth[e] for e in held],"B+":[],"E":[]}
        structure=pair_structure(tree,groups["train"])
        threshold=min(r1.min_distance(s) for s in groups["train"])/2
        cells,shells,events,timing,legality,diagnostics=[],[],[],[],[],[]
        selected[fold]={"B+":{},"E":{}}
        for number in range(1,257):
            path,mark,duration=model.draw(r1.random_stream(fold,number))
            modified=c.mixed_paths(model,path,matrix,scale)
            for arm,latent in (("B+",path),("E",modified)):
                data,sh,closure=model.realize(latent[0],mark[0],float(duration[0]))
                if number<=2:
                    selected[fold][arm][number]=(data,sh)
                groups[arm].append(data)
                frame,reason,cell,near=r1.legality(tree,data,sh,closure,threshold,dt)
                key=dict(fold=fold,arm=arm,sample=number)
                legality.append(key|dict(legal=not reason,frame=frame,reason=reason,cell=cell,near=near,
                                         roster_order=old.roster_order(data,tree)))
                timing.append(key|r1.time_scores(tree,data,dt))
                if arm=="E":
                    order=r1.random_stream(fold,number,3).permutation(len(data.frames))
                    timing.append(dict(fold=fold,arm="shuffle",sample=number)|r1.time_scores(tree,data,dt,order))
        for arm,samples in groups.items():
            ids=(train if arm=="train" else held) if arm in ("train","held") else range(1,257)
            for number,data in zip(ids,samples,strict=True):
                cells.append(old.measure_frame_rows(fold,arm,number,data))
                shells.append(old.shell_frame_rows(fold,arm,number,data))
                events.append(np.r_[data.events,data.tail].tolist()+[fold,arm,number])
                if arm=="held":
                    timing.append(dict(fold=fold,arm=arm,sample=number)|r1.time_scores(tree,data,dt))
                if arm!="train":
                    rate=turnover(data)
                    diagnostics.extend(dict(fold=fold,arm=arm,sample=number,stage=stage,turnover=rate)|
                                       nearest_metrics(data,stage) for stage in c.STAGES)
        old.append_csv(out,"skeletons",pd.concat(cells,ignore_index=True),fmt="%.7g")
        old.append_csv(out,"shell_frames",pd.concat(shells,ignore_index=True),fmt="%.8g")
        cols=[tree.names[i] for i in tree.events]+["tail","fold","arm","sample"]
        old.append_csv(out,"skeleton_events",pd.DataFrame(events,columns=cols))
        for key,data in (("legality",legality),("time",timing),("near_diagnostics",diagnostics)):
            old.append_csv(out,key,pd.DataFrame(data))
        arrays={arm:c.block_arrays(tree,items,structure,dt) for arm,items in groups.items()}
        for arm in ("B+","E"):
            rows=variance_rows(tree,structure,arrays|{"samples":arrays[arm]},fold,arm)
            old.append_csv(out,"pair_variance",pd.DataFrame(rows))
        assess_fold(out,tree,structure,fold,train,held,groups,dt)
        old.check_size(out)
        print(f"Completed paired fold {fold}",flush=True)
    old.append_csv(out,"fold_fit_isolation",pd.DataFrame(checks))
    with (scratch/"selected.pkl").open("xb") as stream:
        pickle.dump(selected,stream)
    skeleton_decision(out)


def skeleton_decision(out):
    score,vol,legal,metrics,copy=[b.load(out,x) for x in ("score_folds","pair_variance","legality","time","copy_subspace")]
    rows=vol.groupby(["arm","block","fold"])[["generated_var","held_var"]].mean()
    middle=rows.groupby(["arm","block"]).mean()
    proportions=np.sqrt(middle.generated_var/middle.held_var)
    raw=metrics[metrics.arm.eq("held")]
    bounds=raw[list(r1.TIME_GATE)].quantile([.1,.9])
    reference=copy[copy.arm.eq("held")].nearest_training.to_numpy()
    sub=copy.groupby(["arm","fold"]).subspace.median().groupby("arm").mean()
    shuffle=metrics[metrics.arm.eq("shuffle")][list(r1.TIME_GATE)].median()
    time_control=not shuffle.between(bounds.iloc[0],bounds.iloc[1]).all()
    data={}
    for arm in ("B+","E"):
        s=score[score.arm.eq(arm)&score.block.isin(r1.BLOCKS)]
        group=s.groupby("block")[["rho","variation"]].median()
        rr=legal[legal.arm.eq(arm)].groupby("fold").legal.mean().to_list()
        t=metrics[metrics.arm.eq(arm)][list(r1.TIME_METRICS)].median()
        frac,exact,not_copy=r1.copy_check(copy.loc[copy.arm.eq(arm),"nearest_training"].to_numpy(),reference)
        gates=dict(legality=bool(np.median(rr)>=.95),
            distribution=bool((group.rho<=1).all() and s.rho.max()<=1.5),
            dispersion=bool(group.variation.between(.8,1.25).all()),copy=not_copy,
            time=bool(time_control and t[list(r1.TIME_GATE)].between(bounds.iloc[0],bounds.iloc[1]).all()),
            subspace=bool(sub[arm]<=sub["held"]+.10))
        val=proportions[arm].to_dict()
        grades={x:c.grade(val[x]) for x in c.PRIMARY}
        data[arm]=dict(gates=gates,differences=val,grades=grades,legality=rr,time=t.to_dict(),
                       copy_fraction=frac,copy_exact=exact,subspace=float(sub[arm]),
                       eligible=all(gates.values()) and "fail" not in grades.values())
    e,base=data["E"],data["B+"]
    if e["eligible"] and all(e["differences"][k]<base["differences"][k] for k in ("near14","near24")):
        model,rule="E",2
    elif base["eligible"]:
        model,rule="B+",3
    else:
        model,rule=None,4
    old.write_json(out/"decision_skeleton.json",old.clean_json(dict(rule=rule,model=model,arms=data,
        truth_subspace=float(sub["held"]),time_gate=bounds.to_dict(),time_control=bool(time_control))))

@dataclass(frozen=True)
class FrameInput:
    plan: dict
    native: np.ndarray
    core: np.ndarray
    truth: np.ndarray
    names: dict
    origin: tuple
    base: r1.Shell
    center: np.ndarray
    axes: np.ndarray
    axes_scale: np.ndarray
    sites: np.ndarray
    volume: float
    masses: np.ndarray
    metric: np.ndarray
    minutes: float


def frame_input(task,frame,payload,template,zero,dt):
    plan,_,truth,names,origin,moments,_,native,core,_=old.v4run.native_frame(task,frame)
    center,_,scale=old.v4run.v2.shell_axes(moments)
    orientation=payload[3][frame]*payload[4]
    roster=list(names.values())
    sites=np.asarray([moments[n][1] for n in roster])
    masses=np.asarray([moments[n][0] for n in roster])
    volume=native.sum()*old.rc.GRID**3
    mark=np.r_[np.log(volume),np.log(scale[:2]/scale[2])]
    shell=r1.Shell(template.times,template.radial,mark)
    _,metric,*_=old.v5run.frame_parameters(frame,plan["band"],roster,payload,True)
    return FrameInput(plan,native,core,truth,names,origin,shell,center,orientation,scale,sites,volume,masses,
                      metric,(frame-zero)*dt)


def raster(item,ripple=None):
    return c.shell_mask(item.base,item.minutes,item.center,item.axes,item.sites,item.masses,item.metric,
                        old.rc.GRID,item.volume,ripple)


def inside_mask(mask,sites,low):
    indices=np.rint(sites/old.rc.GRID).astype(int)-low
    in_box=((indices>=0)&(indices<np.asarray(mask.shape))).all(axis=1)
    valid=np.zeros(len(indices),dtype=bool)
    valid[in_box]=mask[tuple(indices[in_box].T)]
    return valid


def readout_rows(key,observation,reads):
    totals=[dict(key,readout=mode,contact_total=sum(reads[mode][0].values())) for mode in old.v4.MODES]
    shape=[dict(key,cell=name,sphericity=res["sphericity"]) for name,res in observation.geometry.items()]
    return totals,shape


def decode_item(item,mask,low):
    core=np.zeros_like(mask)
    goals=old.scaled_targets(item.masses,int(mask.sum()))
    _,_,labels,quality=old.v5run.partitions(mask,item.sites-low*old.rc.GRID,goals,item.metric,item.names,
                                           mask,core)
    ref=old.honest_topology(item.truth,item.names,item.native,item.core)
    fixed=old.corrected_quality(labels,item.names,mask,core,quality,ref)
    origin=tuple(np.asarray(item.origin)+low)
    observation=old.rc.observe(labels,item.names,origin,mask,core,use_reads=())
    reads=old.v4.face_readouts(labels,item.names,mask)
    return labels,origin,quality|fixed,observation,reads


def q_replay_metrics(item,mask,low,labels,reads):
    surface,wall=b.exposure(labels,mask)
    denominator,_=b.exposure(item.native,item.native)
    origin=tuple(np.asarray(item.origin)+low)
    return dict(iou=b.shell_iou(mask,origin,item.native,item.origin),surface_ratio=surface/denominator,
                wall_area_ratio=wall/denominator)


def q_pass(embryo, task, frames, target, payload, shape, zero, dt, q_quality, q_ratios, n_totals,
           inverse, trial_descriptors, due):
    rows=[]
    coefficients=[]
    totals,spheres=[],[]
    with old.e5run.within(due):
        for frame in frames:
            item=frame_input(task,frame,payload,shape,zero,dt)
            mask,low,_=raster(item)
            n,missing_n=old.read_shell(item.native,item.center,item.axes,item.axes_scale)
            q,missing_q=old.read_shell(mask,item.center-low*old.rc.GRID,item.axes,item.axes_scale)
            coefficients.append((frame,c.shell_coefficients(n,q,inverse),missing_n,missing_q))
            describes=trial_descriptors and item.plan["n_cells"] in (14,24)
            if frame!=target and not describes:
                continue
            labels,_,quality,observation,reads=decode_item(item,mask,low)
            key=old.v2run.frame_key(item.plan,"Q_T")
            if describes:
                tt,ss=readout_rows(key,observation,reads)
                totals.extend(tt)
                spheres.extend(ss)
            if frame==target:
                fields=old.e5run.QC_FIELDS+("corrected_ok",)
                ok,miss,delta=old.e5run.parity(quality,q_quality,fields)
                spatial=q_replay_metrics(item,mask,low,labels,reads)
                for mode in old.v4.MODES:
                    actual=spatial|{"contact_area_ratio":sum(reads[mode][0].values())/n_totals[mode]}
                    agree,mismatch,shape_delta=old.e5run.parity(actual,q_ratios[mode],tuple(actual))
                    rows.append(dict(key,readout=mode,hard_ok=ok,score_ok=agree,hard_diff=miss,
                        score_diff=mismatch,max_hard_delta=delta,max_score_delta=shape_delta))
    return coefficients,rows,totals,spheres,b.rss_bytes()


def sh_pass(embryo,task,frames,payload,shape,zero,dt,basis,noise,n_totals,due):
    result=defaultdict(list)
    with old.e5run.within(due):
        for j,frame in enumerate(frames):
            began=perf_counter()
            item=frame_input(task,frame,payload,shape,zero,dt)
            ripple=np.einsum("ijc,c->ij",basis[...,1:],noise[j])
            mask,low,adjusted=raster(item,ripple)
            labels,_,quality,observation,reads=decode_item(item,mask,low)
            key=old.v2run.frame_key(item.plan,"Q_sh")
            inside=inside_mask(mask,item.sites,low)
            result["quality"].append(key|quality|dict(seconds=perf_counter()-began,adjusted_voxels=adjusted,
                shell_voxels=int(mask.sum()),all_sites_inside=bool(inside.all()),
                outside=";".join(np.asarray(list(item.names.values()))[~inside])))
            geometry=q_replay_metrics(item,mask,low,labels,reads)
            for mode in old.v4.MODES:
                result["ratios"].append(dict(key,readout=mode)|geometry|
                    dict(contact_area_ratio=r1.ratio(sum(reads[mode][0].values()),n_totals[frame,mode])))
            old.v4run.obs_records(result,key,observation,reads,quality["corrected_ok"])
    return dict(result),b.rss_bytes()


def shell_scores(project,out,manifest,tables):
    q=pd.DataFrame(tables["quality"])
    assert len(q)==511 and not q.duplicated(["embryo","frame"]).any()
    old.append_csv(out,"level2_quality",q)
    old.append_csv(out,"shell_ratios",pd.DataFrame(tables["ratios"]))
    data=[pd.DataFrame(tables[k]) for k in ("observations","contacts","net_frames","shapes")]
    observations,contacts,net,shapes=data
    cells=pd.read_csv(project.derived_dir/"cells.csv",usecols=["embryo","cell","mother"])
    shuffled=old.v5run.load(project.repo_root/old.v4run.OLD[1],"shuffle_order").set_index(
        ["embryo","frame"]).source.to_dict()
    times,areas=old.v4run.temporal(out,manifest,cells,observations,contacts,shuffled)
    added=old.v4run.features(manifest,net,shapes,times,areas).query("method=='Q_sh'")
    prev=project.repo_root/b.OUT
    base=b.load(prev,"features_level2").query("method in ['truth','N_T','Q_T']")
    features=pd.concat([base,added],ignore_index=True)
    old.append_csv(out,"features_level2",features)
    groups,splits,coordinates,*_=old.v4run.frozen(project)
    old.append_csv(out,"groups_level2_ids",groups)
    original=b.load(prev,"score_level2").query("method in ['N_T','Q_T']")
    scores,draws=[],[]
    for read,band,family in product(old.v4.MODES,old.v4run.BANDS,old.v4run.v3.FAMILIES):
        vectors=old.v4run.align_vectors(features,read,band,family,coordinates)
        a=vectors["truth"].to_numpy()
        z=vectors["Q_sh"].to_numpy() if "Q_sh" in vectors else np.full_like(a,np.nan)
        missing=np.count_nonzero(~np.isfinite(a)|~np.isfinite(z))
        key=dict(readout=read,band=band,family=family,method="Q_sh",missing=int(missing))
        if missing:
            scores.append(key|dict(rho=np.nan))
            continue
        cache=old.v4run._distance_cache(a,z)
        scores.append(key|old.v4run._value(cache,a,z,splits))
        x,y,h=cache
        u,v=old.v4run._split_weights(splits,len(a))
        draws.append(groups[["draw"]].assign(**key,reference=old.v4run._energy(x,x,x,u,v),
            energy=old.v4run._energy(x,y,h,u,v)))
    combined=pd.concat([original,pd.DataFrame(scores)],ignore_index=True)
    old.append_csv(out,"score_level2",combined)
    if draws:
        old.append_csv(out,"groups_level2",pd.concat(draws,ignore_index=True),fmt="%.12g")
    result=combined.query("band=='all'").pivot(index=["readout","family"],columns="method",values="rho")
    result["delta_N"]=result.Q_sh-result.N_T
    result["delta_Q"]=result.Q_sh-result.Q_T
    old.append_csv(out,"shell_comparison",result.reset_index())
    hard=int((~q.corrected_ok).sum())
    passed=bool(result.delta_N.notna().all() and result.delta_N.le(.10).all() and hard/511<=.01)
    diagnostic=result.loc["normal"].loc[["contact","shape","temporal"],"delta_Q"]
    better=bool((diagnostic<0).sum()>=2 and diagnostic.le(.05).all() and hard/511<=.01)
    return dict(passed=passed,shell="Q_sh" if passed or better else "Q",hard_fail=hard,
                outside=int((~q.all_sites_inside).sum()),frames=len(q),
                median_seconds=float(q.seconds.median()),p90_seconds=float(q.seconds.quantile(.9)))


def run_shell(project,out,tree,dt,due,scratch):
    prev=project.repo_root/b.OUT
    v5root=project.repo_root/old.v5run.OUT
    tasks=old.prepare(project)
    checked,audit=old.assert_data(project,tasks)
    assert checked==tree and len({x["embryo"] for x in audit})==len(audit)==17
    old.append_csv(out,"data_audit",pd.DataFrame(audit))
    manifest=b.load(v5root,"plan")
    assert len(manifest)==511
    payload,_,_=old.v5run.parameters(project,v5root)
    embryos=sorted(old.v5run.HELD)
    frames={e:sorted(manifest[manifest.embryo.eq(e)].frame) for e in embryos}
    anchor={e:seq[(len(seq)-1)//2] for e,seq in frames.items()}
    end=json.loads((out/"decision_skeleton.json").read_text())
    memory=b.memory_limit()
    workers=max(1,min(5,(memory//2-512_000_000)//1_500_000_000))
    old.write_json(out/"worker_budget.json",dict(machine=memory,workers=workers,limit=memory//2))
    previous=project.repo_root/old.OUT
    points=b.load(previous,"level2_points").query("method=='N_T'").set_index(
        ["embryo","frame","readout"]).to_dict("index")
    n=b.load(previous,"level2_quality").query("method=='N_T'").set_index(["embryo","frame"]).to_dict("index")
    quality=b.load(prev,"level2_quality").set_index(["embryo","frame"]).to_dict("index")
    ratios=b.load(prev,"shell_ratios").set_index(["embryo","frame","readout"]).to_dict("index")
    zeros={e:next(t for t in sorted(tasks[e][0]) if tasks[e][0][t]["n_cells"]>=8) for e in embryos}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(b.n_replay,e,tasks[e],anchor[e],payload[e],
            {r:points[e,anchor[e],r] for r in old.v4.MODES},n[e,anchor[e]],due) for e in embryos]
        checked=pd.DataFrame(row for job in jobs for row in job.result())
    old.append_csv(out,"n_replay",checked)
    if len(checked)!=28 or not checked[["hard_ok","score_ok"]].to_numpy().all():
        old.write_json(out/"decision.json",dict(rule=1,stage="N_replay"))
        return
    measurements=old.collect(project,tasks,tree,due,workers)
    signs=b.load(v5root,"donor_signs")
    shape={e:old.parametric_loo(measurements,e,{r.donor:old.v5run.numeric_sign(r.sign)
                     for r in signs[signs.target.eq(e)].itertuples()}) for e in embryos}
    basis,inverse=c.harmonic_basis()
    coefficients={}
    peak=0
    replay,totals,spheres=[],[],[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(q_pass,e,tasks[e],frames[e],anchor[e],payload[e],shape[e],zeros[e],dt,
            quality[e,anchor[e]],{r:ratios[e,anchor[e],r] for r in old.v4.MODES},
            {r:points[e,anchor[e],r]["pred_total"] for r in old.v4.MODES},
            inverse,bool(end["model"]),due):e for e in embryos}
        for future in as_completed(pending):
            e=pending[future]
            coeff,check,tt,ss,mem=future.result()
            peak=max(peak,mem)
            coefficients[e]=np.stack([x[1] for x in coeff])
            replay.extend(check)
            totals.extend(tt)
            spheres.extend(ss)
            rows=[dict(embryo=e,frame=t,missing_N=mn,missing_Q=mq)|dict(enumerate(v)) for t,v,mn,mq in coeff]
            old.append_csv(out,"harmonics_observed",pd.DataFrame(rows),fmt="%.10g")
            print(f"Q coefficients and replay {e}",flush=True)
    check=pd.DataFrame(replay)
    old.append_csv(out,"q_replay",check)
    if len(check)!=28 or not check[["hard_ok","score_ok"]].to_numpy().all():
        old.write_json(out/"decision.json",dict(rule=1,stage="Q_replay"))
        return
    old.append_csv(out,"real_descriptive_area",pd.DataFrame(totals))
    old.append_csv(out,"real_descriptive_sphericity",pd.DataFrame(spheres))
    assert workers*peak+b.rss_bytes()<=memory//2
    tables=defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending={}
        for e in embryos:
            sigma,rho=c.ar_parameters(coefficients,e)
            seed=int(e[-2:])
            z=c.noise_sequence(sigma,rho,len(frames[e]),r1.random_stream(seed,0,9))
            old.append_csv(out,"harmonic_parameters",pd.DataFrame(dict(embryo=e,degree=np.arange(1,9),
                sigma=sigma,rho=rho,donors=13,seed=seed)))
            old.append_csv(out,"harmonics_generated",pd.DataFrame(z).assign(embryo=e,frame=frames[e]),fmt="%.10g")
            pending[pool.submit(sh_pass,e,tasks[e],frames[e],payload[e],shape[e],zeros[e],dt,basis,z,
                {(i,r):points[e,i,r]["pred_total"] for i in frames[e] for r in old.v4.MODES},due)]=e
        for future in as_completed(pending):
            result,mem=future.result()
            peak=max(peak,mem)
            for kind,rows in result.items():
                tables[kind].extend(rows)
            print(f"Q_sh reconstructed {pending[future]}",flush=True)
    assert workers*peak+b.rss_bytes()<=memory//2
    finish_shell(project,out,manifest,tables,end,workers,peak)


def finish_shell(project,out,manifest,tables,end,workers,peak):
    status=shell_scores(project,out,manifest,tables)
    status|=dict(workers=workers,peak_worker=peak,peak_main=b.rss_bytes())
    old.write_json(out/"shell_status.json",status)
    partial=bool(end["model"] and "partial" in end["arms"][end["model"]]["grades"].values())
    round2=("formal" if status["passed"] and not partial else "diagnostic") if end["model"] else None
    old.write_json(out/"decision.json",dict(rule=end["rule"],model=end["model"],round2=round2,
                shell=status["shell"],shell_passed=status["passed"]))
    print(json.dumps(status),flush=True)
    old.check_size(out)



def resume_shell(project,out,tree,dt,due,scratch):
    """Repeat the same Q_sh realization after reducing the worker count."""
    assert not (out/"shell_status.json").exists()
    for key in ("n_replay","q_replay"):
        replay=b.load(out,key)
        assert len(replay)==28 and replay[["hard_ok","score_ok"]].to_numpy().all()
    params=b.load(out,"harmonic_parameters",float_precision="round_trip")
    v5root=project.repo_root/old.v5run.OUT
    tasks=old.prepare(project)
    manifest=b.load(v5root,"plan")
    payload,_,_=old.v5run.parameters(project,v5root)
    embryos=sorted(old.v5run.HELD)
    frames={e:sorted(manifest[manifest.embryo.eq(e)].frame) for e in embryos}
    zeros={e:next(t for t in sorted(tasks[e][0]) if tasks[e][0][t]["n_cells"]>=8) for e in embryos}
    n=b.load(project.repo_root/old.OUT,"level2_points").query("method=='N_T'").set_index(
        ["embryo","frame","readout"]).pred_total.to_dict()
    target=out/"worker_budget_retry.json"
    workers=3
    memory=b.memory_limit()
    if not target.exists():
        old.write_json(target,dict(workers=workers,limit=memory//2,
            reason="The initial 5-worker sum-of-peaks bound failed; repeat exactly the same coefficient draws."))
    measurements=old.collect(project,tasks,tree,due,workers)
    signs=b.load(v5root,"donor_signs")
    basis,_=c.harmonic_basis()
    tables=defaultdict(list)
    peak=0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending={}
        for e in embryos:
            shape=old.parametric_loo(measurements,e,{r.donor:old.v5run.numeric_sign(r.sign)
                    for r in signs[signs.target.eq(e)].itertuples()})
            sig=params[params.embryo.eq(e)].sort_values("degree")
            assert len(sig)==8
            seed=int(sig.seed.iat[0])
            z=c.noise_sequence(sig.sigma.to_numpy(),sig.rho.to_numpy(),len(frames[e]),
                               r1.random_stream(seed,0,9))
            pending[pool.submit(sh_pass,e,tasks[e],frames[e],payload[e],shape,zeros[e],dt,basis,z,
                {(t,r):n[e,t,r] for t in frames[e] for r in old.v4.MODES},due)]=e
        for future in as_completed(pending):
            result,mem=future.result()
            peak=max(peak,mem)
            for kind,rows in result.items():
                tables[kind].extend(rows)
            print(f"Q_sh budget retry {pending[future]} (worker RSS {mem})",flush=True)
    aggregate=workers*peak+b.rss_bytes()
    print(f"Q_sh budget retry conservative aggregate {aggregate}/{memory//2}",flush=True)
    assert aggregate<=memory//2
    end=json.loads((out/"decision_skeleton.json").read_text())
    finish_shell(project,out,manifest,tables,end,workers,peak)


def trial_one(fold,arm,number,tree,body,base,tensors,age,dt,due):
    rows,areas,spherical,panels=[],[],[],{}
    onset={}
    counts=body.active.sum(axis=1)
    images={int(np.flatnonzero(counts==k)[0]):k for k in r1.STAGES if (counts==k).any()}
    ages=age.set_index(["band","cell"]).to_dict("index")
    with old.e5run.within(due):
        for k,t in enumerate(body.frames):
            begin=perf_counter()
            active=np.flatnonzero(body.active[k])
            roster=[tree.names[i] for i in active]
            names=dict(enumerate(roster,1))
            seen={(t,n):(t-onset.setdefault(n,t))*dt if i not in tree.roots else np.nan
                  for i,n in zip(active,roster,strict=True)}
            payload=(tensors,{},ages,{t:np.eye(3)},np.ones(3),seen)
            _,metric,*_=old.v5run.frame_parameters(t,old.band(len(roster)),roster,payload,True)
            xyz=body.position[k,active]
            shares=body.share[k,active]
            key=dict(fold=fold,arm=arm,sample=number,frame=t,n_cells=len(active))
            try:
                mask,low,adj=c.shell_mask(base,t*dt,np.zeros(3),np.eye(3),xyz,shares,metric,old.rc.GRID)
                core=np.zeros_like(mask)
                capacities=old.integer_targets(shares,int(mask.sum()))
                _,_,labels,quality=old.v5run.partitions(mask,xyz-low*old.rc.GRID,capacities,metric,names,mask,core)
                inside=inside_mask(mask,xyz,low)
                key|=quality|old.corrected_quality(labels,names,mask,core,quality)
                key|=dict(all_sites_inside=bool(inside.all()),outside=";".join(np.asarray(roster)[~inside]),
                    adjusted_voxels=adj)
                if arm=="E" and number==1 and k in images:
                    panels[images[k]]=labels[:,:,-low[2]].T.copy(),low[:2]
                if len(active) in (14,24):
                    seen=old.rc.observe(labels,names,tuple(low),mask,core,use_reads=())
                    reads=old.v4.face_readouts(labels,names,mask)
                    a,s=readout_rows(key,seen,reads)
                    areas.extend(a)
                    spherical.extend(s)
            except (ValueError,FloatingPointError) as issue:
                key|=dict(corrected_ok=False,failures=str(issue),all_sites_inside=False)
            rows.append(key|dict(seconds=perf_counter()-begin))
    return rows,areas,spherical,panels,b.rss_bytes()


def run_trial(project,out,tree,folds,dt,due,scratch):
    import pickle
    result=json.loads((out/"decision.json").read_text())
    if not result.get("model"):
        old.write_json(out/"trial_status.json",dict(ran=False,reason="skeleton"))
        return
    with (scratch/"selected.pkl").open("rb") as stream:
        selected=pickle.load(stream)
    volume=sum(len(s.frames) for arms in selected.values() for group in arms.values() for s,_ in group.values())
    shell=json.loads((out/"shell_status.json").read_text())
    estimate=1.5*volume*shell["p90_seconds"]/shell["workers"]+240
    if due-time()<estimate:
        old.write_json(out/"trial_status.json",dict(ran=False,reason="budget",estimated_seconds=estimate,
                                                   available_seconds=due-time()))
        return
    tensor,age=(b.load(project.repo_root/old.OUT,key) for key in ("fold_tensors","fold_age"))
    panels={}
    peak=0
    workers=shell["workers"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs={}
        for fold,arms in selected.items():
            fit=tensor[tensor.fold.eq(fold)]
            matrix={(band,n):old.v4run.symmetric(row) for band,n,*row in
                    fit[["band","cell",*old.v5.LOG]].itertuples(index=False,name=None)}
            for arm,group in arms.items():
                for number,(data,base) in group.items():
                    job=pool.submit(trial_one,fold,arm,number,tree,data,base,matrix,age[age.fold.eq(fold)],dt,due)
                    jobs[job]=(fold,arm,number)
        all_rows,all_area,all_shape=[],[],[]
        for job in as_completed(jobs):
            fold,arm,number=jobs[job]
            rows,areas,shape,image,rss=job.result()
            peak=max(peak,rss)
            if arm=="E" and number==1:
                panels[fold]=image
            all_rows.extend(rows)
            all_area.extend(areas)
            all_shape.extend(shape)
            print(f"Completed trial {fold} {arm} {number}",flush=True)
    assert peak*workers+b.rss_bytes()<=b.memory_limit()//2
    for name,rows in (("trial_frames",all_rows),("trial_area",all_area),("trial_sphericity",all_shape)):
        old.append_csv(out,name,pd.DataFrame(rows))
    old.render_trial(out/"trial_sections.png",panels,tree)
    old.write_json(out/"trial_status.json",dict(ran=True,frames=len(all_rows),workers=workers,peak_worker=peak))
    old.check_size(out)


if __name__=="__main__":
    main()
