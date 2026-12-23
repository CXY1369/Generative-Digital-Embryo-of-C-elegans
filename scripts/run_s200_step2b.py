#!/usr/bin/env python3
"""Run the locked continuous embryo study."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import os
from pathlib import Path
import resource
import sys
from time import monotonic

for n in ("VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS",
          "MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[n] = "1"

import numpy as np
import pandas as pd
import yaml

from embryo4d.io.cshaper import read_name_dictionary
from embryo4d.mainline import s200 as S, s200b as B, s200c as C


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/"runs/mainline_dev"
STEP1 = RUN/"s200_step1"
STEP2A = RUN/"s200_step2a"
OUT = RUN/"s200_step2b"
FOLDS = None
PARENT_RSS_BYTES = None


def rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform=="darwin" else 1024*value


def memory_bound(child):
    if rss_bytes()+C.WORKERS*child>C.MEMORY_BYTES:
        raise S.Stop("measured process peaks cannot establish the 8 GB aggregate memory bound")


def disk_check():
    used = sum(x.stat().st_size for x in OUT.rglob("*") if x.is_file())
    if used>C.DISK_BYTES:
        raise S.Stop("artifact disk limit exceeded")
    return used


def initialize(folds,deadline,parent_peak):
    global FOLDS,PARENT_RSS_BYTES
    FOLDS = folds
    PARENT_RSS_BYTES = parent_peak
    C.WORKER_DEADLINE = deadline
    B.WORKER_DEADLINE = deadline


def measure(job):
    e,paths,track,rotation,lookup = job
    eid,moments,_ = B.collect_moments(e,paths,track,rotation,lookup)
    return eid,moments,rss_bytes()


def case_work(job):
    kind,case,stages = job
    fold = FOLDS[case.fold]
    C.stop_watch()
    if kind=="photo":
        result = C.photo_case(case,fold,OUT/"photos")
    elif kind=="fine":
        result = C.fine_case(case,fold,OUT)
    else:
        q = C.Query(case,fold)
        times,interior,preview = [],[],[]
        for stage in stages:
            t = C.tick_time(case.clock.stages[stage]*C.TICKS)
            start = monotonic()
            p = q(t)
            times.append([stage,monotonic()-start])
            if case.fold==0 and case.index>=0:
                side = t+C.DT/6 if t<q.stop else t-C.DT/6
                f0 = C.floor_photo(side)
                q._photo_offset(f0)
                q._photo_offset(f0+1)
                start = monotonic()
                k = q(side)
                interior.append([stage,monotonic()-start])
                picstart = monotonic()
                preview.append(C.animation_image(C.image_codes(k,q,C.e_center_y(p,q)),k,case.name))
                times[-1].append(monotonic()-picstart)
        if preview:
            buf = io.BytesIO()
            start = monotonic()
            C.write_animation(preview,buf)
            encode_seconds = monotonic()-start
        else:
            encode_seconds = 0.
        result = dict(case=case.name,measurements=times,fine=interior,gif_seconds=encode_seconds)
    peak = rss_bytes()
    if PARENT_RSS_BYTES+C.WORKERS*peak>C.MEMORY_BYTES:
        raise S.Stop(f"{kind} {case.name}: bounded aggregate RSS exceeds 8 GB")
    return result,peak


def prepare(dataset,deadline):
    start = monotonic()
    transform = B.read_json(STEP1/"replay.json")
    lookup = read_name_dictionary(dataset/"name_dictionary.csv")
    by_table = {}
    for n in ("trajectories","seg_centroids"):
        x = pd.read_csv(ROOT/"data/derived"/f"{n}.csv")
        if set(x.embryo)!=set(S.EMBRYOS):
            raise S.Stop("non-development sample in source CSV")
        by_table[n] = dict(tuple(x.groupby("embryo")))
    tasks,root_start = [],{}
    for e in S.EMBRYOS:
        ck = transform[e]
        adjusted = ck|{"stage_frames":ck["stage_frames"]|{"24":ck["frame_zero"]}}
        track = B.full_tracks(by_table["trajectories"][e],by_table["seg_centroids"][e],adjusted)
        root_start[e] = {c:track.valid_volume[c][2]-ck["frame_zero"] for c in S.ROOTS}
        tr = B.read_json(ROOT/"data/derived/transforms"/f"{e}.json")
        tasks.append((e,B.list_segcell_files(dataset,e),track,np.asarray(tr["rotation_seg_to_body"]),lookup))
    del by_table
    parents = rss_bytes()
    moments = {}
    peak = 0
    with ProcessPoolExecutor(C.WORKERS,initializer=initialize,initargs=(None,deadline,parents)) as pool:
        for e,shape,mem in pool.map(measure,tasks):
            moments[e] = shape
            peak = max(peak,mem)
            memory_bound(peak)
    del tasks
    tree,embryos = S.load_model_inputs(STEP1)
    folds = [C.make_fold(tree,embryos,moments,root_start,k) for k in range(4)]
    return folds,{"seconds":monotonic()-start,"largest_child_bytes":peak,"parent_peak_bytes":rss_bytes()}


def jobs(folds,tasks,deadline):
    # Batches release native allocator state while retaining the same fitted inputs.
    batch = 18
    cfg = [C.Fold(f.model,f.donors,[],[],f.no_clock) for f in folds]
    for ip in range(0,len(tasks),batch):
        parent_peak = rss_bytes()
        with ProcessPoolExecutor(C.WORKERS,initializer=initialize,initargs=(cfg,deadline,parent_peak)) as pool:
            for result,peak in pool.map(case_work,tasks[ip:ip+batch],chunksize=1):
                memory_bound(peak)
                yield result,peak


def first_legal(fold):
    return next((case for case in fold.generated if not case.clock.issues),None)


def generate(dataset,signature):
    start = monotonic()
    deadline = start+C.TIME_LIMIT
    folds,prep = prepare(dataset,deadline)
    C.archive(OUT/"runtime.json",{"lock_sha256":signature,"start_monotonic":start,
                                  "deadline_monotonic":deadline,"prep":prep})
    sample = []
    for n,k,stage in C.PILOT:
        case = first_legal(folds[k]) if n.startswith("g") else next(x for x in folds[k].replay if x.name==n)
        if case is None or case.clock.issues:
            raise S.Stop("the locked 10-photo timing pilot cannot be evaluated")
        sample.append(("pilot",case,stage))
    peak = prep["largest_child_bytes"]
    pilot_start = monotonic()
    timing = []
    for result,rss in jobs(folds,sample,deadline):
        timing.append(result)
        peak = max(peak,rss)
    photo_seconds = np.mean([p[1] for x in timing for p in x["measurements"]])
    substep_seconds = np.mean([p[1] for x in timing for p in x["fine"]])
    per_gif = np.mean([p[2] for x in timing for p in x["measurements"] if len(p)>2])
    cases = [c for fold in folds for c in (*fold.generated,*fold.replay)]
    valid = [c for c in cases if not c.clock.issues]
    spans = lambda c:c.clock.stages[200]-c.clock.stages[24]
    photo_n = sum(spans(c)+1 for c in valid)
    fine_cases = [first_legal(f) for f in folds]
    fine_n = sum(6*spans(c)+1 for c in fine_cases if c is not None)
    division_n = sum(2*len(c.clock.events) for c in fine_cases if c is not None)
    estimated = 2*prep["seconds"]+(monotonic()-pilot_start)+(
        1.25*(photo_n*photo_seconds+(fine_n+division_n+400)*substep_seconds
              +(4*145+150)*photo_seconds)/C.WORKERS
        + (6*spans(fine_cases[0])+1)*(per_gif+.015)+120)
    C.archive(OUT/"pilot.json",dict(lock_sha256=signature,photos=timing,photo_seconds=photo_seconds,
              fine_seconds=substep_seconds,photo_n=photo_n,fine_n=fine_n,division_query_n=division_n,
              estimate_seconds=estimated,rss_child_bytes=peak,parent_peak_bytes=rss_bytes(),
              preparation_seconds=prep["seconds"],pilot_seconds=monotonic()-pilot_start))
    print(f"10-photo timing pilot: {estimated/60:.1f} min projected, {photo_n} photos, "
          f"{fine_n} fine queries plus divisions",flush=True)
    if estimated>C.TIME_LIMIT:
        raise S.Stop("locked pilot projects more than 2.5 hours")
    photos = OUT/"photos"
    photos.mkdir(exist_ok=True)
    cases_actual = [("photo",case,None) for case in cases]
    manifests = []
    for result,rss in jobs(folds,cases_actual,deadline):
        peak = max(peak,rss)
        manifests.append(result)
        if len(manifests)%6==0 or len(manifests)==len(cases_actual):
            print(f"Photo batch {len(manifests)}/{len(cases_actual)}; "
                  f"{(monotonic()-start)/60:.1f} min",flush=True)
        disk_check()
    C.archive(OUT/"photo_manifest.json",dict(lock_sha256=signature,cases=manifests,
              no_clock={f:list(x.no_clock) for f,x in enumerate(folds)},seconds=monotonic()-start,
              max_worker_bytes=peak,parent_peak_bytes=rss_bytes(),deadline_monotonic=deadline))
    valid_g = sum(not x["issues"] and x["index"]>=0 for x in manifests)
    print(f"All photographs finished; {valid_g}/{4*C.SAMPLES} generated cases clock/legal",flush=True)


def fine(dataset,signature):
    start = monotonic()
    p = B.read_json(OUT/"photo_manifest.json")
    if p["lock_sha256"]!=signature:
        raise S.Stop("photo manifest belongs to another lock")
    deadline = p["deadline_monotonic"]
    folds,prep = prepare(dataset,deadline)
    registered = {x["name"]:x for x in p["cases"]}
    tasks = []
    for f in folds:
        c = first_legal(f)
        if c is None:
            continue
        if registered[c.name]["issues"]:
            raise S.Stop("fine case differs from its photo registered status")
        tasks.append(("fine",c,None))
    peak = prep["largest_child_bytes"]
    results = []
    for result,rss in jobs(folds,tasks,deadline):
        peak = max(peak,rss)
        results.append(result)
        print(f"Fine fold {result['fold']}: {result['name']} · {result['n_fine']} steps",flush=True)
        disk_check()
    C.archive(OUT/"fine_manifest.json",dict(lock_sha256=signature,cases=results,seconds=monotonic()-start,
              preparation=prep,max_worker_bytes=peak,parent_peak_bytes=rss_bytes()))


def score(signature):
    start = monotonic()
    p = B.read_json(OUT/"photo_manifest.json")
    f = B.read_json(OUT/"fine_manifest.json")
    if p["lock_sha256"]!=signature or f["lock_sha256"]!=signature:
        raise S.Stop("result manifests do not match the lock")
    for m in p["cases"]:
        if not m["issues"] and S.digest(OUT/"photos"/f"{m['name']}.npz")!=m["sha256"]:
            raise S.Stop(f"photo artifact checksum mismatch: {m['name']}")
    for m in f["cases"]:
        for name,value in m["artifacts"].items():
            if S.digest(OUT/name)!=value:
                raise S.Stop(f"fine artifact checksum mismatch: {name}")
    result,exposure = C.score_all(STEP1,OUT,p["cases"],f["cases"])
    C.figures(OUT,exposure,[m["name"] for m in f["cases"] if m["fold"]==0])
    result["lock_sha256"] = signature
    result["seconds"] = monotonic()-start
    C.archive(OUT/"score.json",result)
    C.archive(OUT/"decision.json",result["decision"]|{"lock_sha256":signature})
    disk_check()
    print(result["decision"],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("lock","generate","fine","score"))
    cmd = parser.parse_args().command
    with (ROOT/"configs/paths.local.yaml").open() as f:
        dataset = Path(yaml.safe_load(f)["paths"]["dataset_g_dir"])
    OUT.mkdir(parents=True,exist_ok=True)
    if cmd=="lock":
        C.archive(OUT/"lock.json",C.lock_payload(ROOT,STEP1,STEP2A,dataset),immutable=True)
        print(S.digest(OUT/"lock.json"),flush=True)
        return
    signature = C.verify_lock(ROOT,STEP1,STEP2A,OUT,dataset)
    try:
        if cmd=="generate":
            generate(dataset,signature)
        elif cmd=="fine":
            fine(dataset,signature)
        else:
            score(signature)
    except S.Stop as error:
        C.archive(OUT/"stop.json",dict(command=cmd,reason=str(error),lock_sha256=signature))
        raise


if __name__=="__main__":
    try:
        main()
    except (S.Stop,FileExistsError) as error:
        sys.exit(str(error))
