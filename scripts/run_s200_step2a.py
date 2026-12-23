#!/usr/bin/env python3
"""Execute the frozen Step 2a arrangement and real-position shape arms."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import resource
import sys
from time import monotonic

for name in ("VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS",
             "MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
import yaml

from embryo4d.mainline import s200 as S
from embryo4d.mainline import s200b as B


ROOT = Path(__file__).resolve().parents[1]
STEP1 = ROOT/"runs/mainline_dev/s200_step1"
OUT = ROOT/"runs/mainline_dev/s200_step2a"
CONTEXT = None
DEADLINE = None


def rss():
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage/(1024**2 if sys.platform=="darwin" else 1024)


def initializer(context,deadline):
    global CONTEXT,DEADLINE
    CONTEXT,DEADLINE = context,deadline
    B.WORKER_DEADLINE = deadline


def work(item):
    action,arg = item
    if monotonic()>=DEADLINE:
        raise S.Stop("two-hour runtime limit reached")
    c = CONTEXT
    if action=="moments":
        result = B.collect_moments(arg,B.list_segcell_files(c.dataset,arg),c.tracks[arg],
                                   c.transform[arg][0],c.lookup)
    elif action=="tune":
        result = B.kappa_for_case(c,*arg)
    else:
        result = B.shape_case(c,*arg,pilot=action=="pilot")
    memory = rss()
    if memory*(B.N_WORKERS-1)+600>B.MEMORY_MB:
        raise S.Stop("projected combined worker RSS exceeds the memory budget")
    return result,memory


def pool_jobs(context,action,args,deadline):
    with ProcessPoolExecutor(B.N_WORKERS-1,initializer=initializer,initargs=(context,deadline)) as workpool:
        yield from workpool.map(work,((action,arg) for arg in args),chunksize=1)


def archive(path, value, **kwargs):
    S.json_write(path,S.jsonify(value),**kwargs)


def disk_limit():
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    if size>B.DISK_BYTES:
        raise S.Stop("artifact disk budget exceeded")
    return size


def arrange(signature):
    start = monotonic()
    tree,data = S.load_model_inputs(STEP1)
    manifests = []
    for f in range(4):
        begin = monotonic()
        products,record = B.arrange_fold(tree,data,f)
        path = OUT/f"A_fold_{f}.npz"
        np.savez_compressed(path,**{f"{arm}_{k}":v for arm,block in products.items() for k,v in block.items()})
        manifests.append(record|{"sha256":S.digest(path),"seconds":monotonic()-begin})
        print(f"A fold {f}: {manifests[-1]['seconds']:.1f} s",flush=True)
        disk_limit()
    archive(OUT/"A_manifest.json",{"lock_sha256":signature,"folds":manifests,
                                  "seconds":monotonic()-start,"peak_mb":rss()})
    score_A(signature)


def score_A(signature):
    manifest = B.read_json(OUT/"A_manifest.json")
    if manifest["lock_sha256"]!=signature or [m["fold"] for m in manifest["folds"]]!=list(range(4)):
        raise S.Stop("A artifacts do not match the lock")
    folds = []
    for record in manifest["folds"]:
        path = OUT/f"A_fold_{record['fold']}.npz"
        if S.digest(path)!=record["sha256"]:
            raise S.Stop(f"A artifact checksum changed: {path.name}")
        with np.load(path) as blocks:
            arms = ("main","independent","copy","held")
            folds.append({a:{k.removeprefix(a+"_"):blocks[k] for k in blocks.files if k.startswith(a+"_")}
                          for a in arms})
    result = B.score_arrangement(folds,manifest["folds"])
    result["lock_sha256"] = signature
    archive(OUT/"A_score.json",result)
    print("A:",result["judgment"]["decision"],result["judgment"]["failed_checks"],flush=True)
    return result["judgment"]


def shape(dataset,signature):
    started = monotonic()
    arrange_time = B.read_json(OUT/"A_manifest.json")["seconds"] if (OUT/"A_manifest.json").exists() else 0.
    deadline = started+B.MAX_SECONDS-arrange_time
    ctx = B.read_context(ROOT,STEP1,dataset)
    memory = {"moments":0.,"pilot":0.,"tune":0.,"shape":0.}
    for (e,moments,shares),peak in pool_jobs(ctx,"moments",S.EMBRYOS,deadline):
        ctx.moments[e],ctx.shares[e] = moments,shares
        memory["moments"] = max(memory["moments"],peak)
        print(f"B moments {e}: {monotonic()-started:.1f} s",flush=True)
    prep_time = monotonic()-started
    pilot = []
    pilot_start = monotonic()
    for (_,rows,_,_),peak in pool_jobs(ctx,"pilot",[(e,1.02) for e in B.PILOT_EMBRYOS],deadline):
        pilot.extend(rows)
        memory["pilot"] = max(memory["pilot"],peak)
    pilot_time = monotonic()-pilot_start
    pilot_df = pd.DataFrame(pilot)
    pilot_df.to_csv(OUT/"B_pilot.csv",index=False)
    n_frames = sum(len(x.frames) for x in ctx.tracks.values())
    holdouts = sum(len(B.fold_ids(f)[0]) for f in range(4))
    # The stage pilot includes geometry and diagnostic reads as well as the solve.
    # It therefore bounds a kappa comparison conservatively.
    tune_cpu = holdouts*len(B.KAPPAS)*sum(pilot_df[pilot_df.stage==k].seconds.mean() for k in B.STAGES)
    stage_cpu = len(S.EMBRYOS)*len(B.DIAGNOSTICS)*sum(pilot_df[pilot_df.stage==k].seconds.mean() for k in B.STAGES)
    estimate = arrange_time+(monotonic()-started)+1.35*(n_frames*pilot_df.seconds.mean()+tune_cpu+stage_cpu)/(B.N_WORKERS-1)+120
    archive(OUT/"B_budget.json",{"lock_sha256":signature,"frames":n_frames,"pilot_frames":len(pilot),
                                "preparation_seconds":prep_time,"pilot_seconds":pilot_time,
                                "projected_total_seconds":estimate,"parent_peak_mb":rss(),
                                "largest_worker_mb":memory})
    print(f"B pilot: {len(pilot)} frames, projected {estimate/60:.1f} min",flush=True)
    if estimate>B.MAX_SECONDS:
        raise S.Stop("pilot projection exceeds two hours")
    tuning,selected = [],{}
    tune_start = monotonic()
    tasks = [(f,e) for f in range(4) for e in B.fold_ids(f)[0]]
    for (fold,e,ids,values),peak in pool_jobs(ctx,"tune",tasks,deadline):
        tuning.append(dict(fold=fold,validation=e,training=ids,stage_kappa_mae=values))
        memory["tune"] = max(memory["tune"],peak)
        print(f"B kappa fold {fold}, inner validation {e}",flush=True)
    for fold in range(4):
        subset = [x["stage_kappa_mae"] for x in tuning if x["fold"]==fold]
        kappa,means = B.score_kappa(subset)
        selected[fold] = {"kappa":kappa,"mean":means}
        print(f"B fold {fold}: kappa={kappa:.2f}",flush=True)
    archive(OUT/"B_kappa.json",{"lock_sha256":signature,"selected":selected,"inner":tuning,
                              "seconds":monotonic()-tune_start})
    rows,failures,panels = [],[],{}
    inputs = [(e,selected[B.fold_for(e)]["kappa"]) for e in S.EMBRYOS]
    for (e,results,failed,pics),peak in pool_jobs(ctx,"shape",inputs,deadline):
        rows.extend(results)
        failures.extend(failed)
        panels.update(pics)
        memory["shape"] = max(memory["shape"],peak)
        print(f"B reconstruction {e}: {monotonic()-started:.1f} s",flush=True)
    pd.DataFrame(rows).to_csv(OUT/"B_frames.csv",index=False)
    columns = ["embryo","frame","cell","rule","target_voxels","assigned_voxels","broken","lost","volume_fail"]
    pd.DataFrame(failures,columns=columns).to_csv(OUT/"B_failures.csv",index=False)
    np.savez_compressed(OUT/"sample04_sections.npz",**{
        f"s{k}_{j}":v for k,panel in panels.items()
        for j,v in zip(("image","extent","lr"),panel,strict=True)})
    files = ("B_frames.csv","B_failures.csv","B_kappa.json","sample04_sections.npz")
    archive(OUT/"B_manifest.json",{"lock_sha256":signature,"files":{f:S.digest(OUT/f) for f in files},
                                  "frames":n_frames,"seconds":monotonic()-started,
                                  "parent_peak_mb":rss(),"largest_worker_mb":memory})
    disk_limit()


def score_B(signature):
    manifest = B.read_json(OUT/"B_manifest.json")
    if manifest["lock_sha256"]!=signature:
        raise S.Stop("B artifacts do not match the lock")
    for p,h in manifest["files"].items():
        if S.digest(OUT/p)!=h:
            raise S.Stop(f"B artifact checksum changed: {p}")
    rows = pd.read_csv(OUT/"B_frames.csv").sort_values(["embryo","frame","rule"])
    failures = pd.read_csv(OUT/"B_failures.csv")
    real = pd.read_csv(STEP1/"exposure.csv").query("grid_um == .5").sort_values(["embryo","frame"])
    record = B.read_json(STEP1/"replay.json")
    cells = pd.read_csv(STEP1/"cell_events.csv")
    result,masked,paired,streaks,diagnostics = B.shape_scores(rows,failures,real,record,cells)
    result["lock_sha256"] = signature
    archive(OUT/"B_score.json",result)
    masked.to_csv(OUT/"B_masked.csv",index=False)
    paired.to_csv(OUT/"B_timing_pairs.csv",index=False)
    streaks.to_csv(OUT/"B_fragment_streaks.csv",index=False)
    diagnostics.to_csv(OUT/"B_diagnostics.csv",index=False)
    with np.load(OUT/"sample04_sections.npz") as panels:
        figures = {k:(panels[f"s{k}_image"],panels[f"s{k}_extent"],panels[f"s{k}_lr"].item()) for k in B.STAGES}
    B.make_figures(OUT,figures,real,masked)
    disk_limit()
    print("B:",result["judgment"]["decision"],result["judgment"]["failed_checks"],flush=True)
    return result["judgment"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("lock","arrange","shape","score"))
    cmd = parser.parse_args().command
    with (ROOT/"configs/paths.local.yaml").open() as file:
        dataset = Path(yaml.safe_load(file)["paths"]["dataset_g_dir"])
    OUT.mkdir(parents=True,exist_ok=True)
    if cmd=="lock":
        archive(OUT/"lock.json",B.lock_payload(ROOT,STEP1,dataset),immutable=True)
        print(S.digest(OUT/"lock.json"))
        return
    signature = B.verify_lock(ROOT,STEP1,OUT,dataset)
    if cmd=="arrange":
        arrange(signature)
    elif cmd=="shape":
        try:
            shape(dataset,signature)
        except S.Stop as e:
            archive(OUT/"B_stop.json",{"lock_sha256":signature,"reason":str(e)})
            raise
    else:
        a = score_A(signature) if (OUT/"A_manifest.json").exists() else None
        b = score_B(signature) if (OUT/"B_manifest.json").exists() else None
        archive(OUT/"decision.json",{"A":a,"B":b,"lock_sha256":signature})


if __name__=="__main__":
    try:
        main()
    except (S.Stop,FileExistsError) as error:
        sys.exit(str(error))
