#!/usr/bin/env python3
"""Run the staged 200-cell development experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import resource
import sys
from time import monotonic

# Prevent each worker from opening a second pool of BLAS threads.
for name in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
             "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
import yaml

from embryo4d.io.cshaper import read_name_dictionary
from embryo4d.mainline import s200


PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "runs/mainline_dev/s200_step1"


def rss_mb(who=resource.RUSAGE_SELF):
    rss = resource.getrusage(who).ru_maxrss
    return rss / (1024**2 if sys.platform == "darwin" else 1024)


def audit(out, workers):
    start = monotonic()
    if (out / "lock.json").exists():
        raise s200.Stop("audit is immutable after lock")
    derived = PROJECT / "data/derived"
    tables = s200.read_tables(derived)
    nuclei, clocks, roster = s200.audit_events(tables, out)
    observations, sources, unpaired = s200.prepare_observations(
        nuclei, tables["seg_centroids"], clocks, roster["names"])
    sources.to_csv(out / "position_sources.csv", index=False)
    np.savez_compressed(out / "observations.npz", **{
        f"{embryo}_{key}": value for embryo, arrays in observations.items()
        for key, value in arrays.items()})
    with (PROJECT / "configs/paths.local.yaml").open() as handle:
        dataset = Path(yaml.safe_load(handle)["paths"]["dataset_g_dir"])
    lookup = read_name_dictionary(dataset / "name_dictionary.csv")
    jobs = []
    for embryo in s200.EMBRYOS:
        transform = json.loads((derived / "transforms" / f"{embryo}.json").read_text())
        nuclear = nuclei[embryo].groupby("frame").cell.agg(set).to_dict()
        jobs.append((embryo, dataset, lookup, transform, *clocks[embryo], nuclear))
    exposure, volumes, shell_arrays = [], [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for embryo, ledger, readings, shells in pool.map(s200.measure_embryo, jobs):
            volumes.extend(ledger)
            exposure.extend(readings)
            for name, values in zip(("time", "volume", "center", "axes", "profile"), zip(*shells), strict=True):
                shell_arrays[f"{embryo}_{name}"] = np.asarray(values)
            print(f"Measured {embryo} ({monotonic()-start:.1f} s)", flush=True)
    coarse = pd.DataFrame(exposure)
    coarse.to_csv(out / "exposure.csv", index=False)
    pd.DataFrame(volumes).to_csv(out / "volume_ledger.csv", index=False)
    np.savez_compressed(out / "shells.npz", **shell_arrays)
    replay = json.loads((out / "replay.json").read_text())
    cell_events = pd.read_csv(out / "cell_events.csv")
    timing = s200.timing_rows(coarse, replay, cell_events)
    timing.to_csv(out / "ingression.csv", index=False)
    # Convert JSON's numeric-string keys for the stage lookups.
    for row in replay.values():
        row["stage_frames"] = {int(key): val for key, val in row["stage_frames"].items()}
    s200.json_write(out / "true_ingression.json", s200.summarize_ingression(coarse, timing, replay))
    s200.json_write(out / "audit.json", dict(
        seconds=monotonic()-start, workers=workers, peak_parent_mb=rss_mb(),
        peak_largest_child_mb=rss_mb(resource.RUSAGE_CHILDREN),
        no_centroid_pair=unpaired, roster_cells=len(roster["names"]),
        counts={"volume": len(volumes), "exposure": len(exposure),
                "coarse_exposure": int(coarse.grid_um.eq(.5).sum()),
                "fine_exposure": int(coarse.grid_um.eq(.25).sum())}))



def arrange(out, signature, pilot):
    start = monotonic()
    target = out / "pilot" if pilot else out
    target.mkdir(exist_ok=True)
    pilot_report = out / "pilot/arrangement.json"
    if not pilot:
        if not pilot_report.exists():
            raise s200.Stop("complete the locked one-fold pilot before the full arrangement")
        micro = json.loads(pilot_report.read_text())
        if micro["lock_sha256"] != signature:
            raise s200.Stop("pilot was run under a different lock")
        if not (out / "pilot/score.json").exists():
            raise s200.Stop("score the pilot before the full arrangement")
        pilot_scored = json.loads((out / "pilot/score.json").read_text())
        if pilot_scored["lock_sha256"] != signature:
            raise s200.Stop("pilot scoring was run under a different lock")
        measured = json.loads((out / "audit.json").read_text())["seconds"]
        timings = micro["folds"][0]
        growth = s200.SAMPLES / s200.PILOT_SAMPLES
        pessimistic = measured + 4 * (timings["preparation_seconds"] + 1.25 * timings["selection_seconds"]
                                     + growth * timings["generation_seconds"])
        pessimistic += 20 * pilot_scored["seconds"] + 600
        print(f"Estimated upper runtime budget: {pessimistic/60:.1f} min", flush=True)
        if pessimistic > 7200:
            raise s200.Stop("pilot extrapolation exceeds two hours")
    tree, embryos = s200.load_model_inputs(out)
    manifest = []
    for fold in (range(1) if pilot else range(4)):
        t = monotonic()
        chosen = None
        prior = None
        if not pilot and fold == 0:
            prior = micro["folds"][0]
            chosen = (prior["selected_lambda"], prior["lambda_mean"], prior["lambda_inner"])
        products, diagnostics = s200.run_fold(
            tree, embryos, fold, s200.PILOT_SAMPLES if pilot else s200.SAMPLES,
            chosen=chosen, roundtrip_errors=prior["roundtrip"] if prior else None)
        path = target / f"fold_{fold}.npz"
        np.savez_compressed(path, **{f"{arm}_{key}": v for arm, d in products.items() for key, v in d.items()})
        diagnostics["artifact_sha256"] = s200.digest(path)
        diagnostics["seconds"] = monotonic()-t
        manifest.append(diagnostics)
        print(f"Fold {fold}: completed {diagnostics['seconds']:.1f} s", flush=True)
    s200.json_write(target / "arrangement.json", s200.jsonify(dict(
        lock_sha256=signature, pilot=pilot, folds=manifest, seconds=monotonic()-start,
        peak_mb=rss_mb())))


def score(out, signature, pilot):
    start = monotonic()
    target = out / "pilot" if pilot else out
    artifact = target / "arrangement.json"
    if not artifact.exists():
        raise s200.Stop("arrange must finish before score")
    arrangement = json.loads(artifact.read_text())
    if arrangement["lock_sha256"] != signature or arrangement["pilot"] != pilot:
        raise s200.Stop("arrangement manifest does not match the lock or evaluation scope")
    expected = [0] if pilot else list(range(4))
    if [m["fold"] for m in arrangement["folds"]] != expected:
        raise s200.Stop("arrangement is missing a fold")
    folds = []
    for item in arrangement["folds"]:
        f = target / f"fold_{item['fold']}.npz"
        if s200.digest(f) != item["artifact_sha256"]:
            raise s200.Stop(f"arrangement artifact hash mismatch: {f.name}")
        with np.load(f) as saved:
            folds.append({arm: {k.removeprefix(f"{arm}_"): saved[k]
                                for k in saved.files if k.startswith(f"{arm}_")}
                          for arm in s200.ARMS})
    summary = {arm: s200.summarize_arm(folds, arm) for arm in s200.ARMS}
    tree = s200.Tree.read(json.loads((out / "roster.json").read_text()))
    diagnostic_rows = []
    for arm, item in summary.items():
        for i, name in enumerate(tree.names):
            diagnostic_rows.append(dict(arm=arm, cell=name, cycle_sd_ratio=item["cycle_sd_ratio"][i]))
    pd.DataFrame(diagnostic_rows).to_csv(target / "cycle_sd.csv", index=False)
    split_rows = []
    for arm, item in summary.items():
        for i, mother in enumerate(tree.internal):
            a, b = tree.daughters[mother]
            split_rows.append(dict(arm=arm, mother=tree.names[mother], first_daughter=tree.names[a],
                                   second_daughter=tree.names[b], mean_first_share=item["split_mean_share"][i],
                                   first_share_sd_ratio=item["split_sd_ratio"][i]))
    pd.DataFrame(split_rows).to_csv(target / "split_shares.csv", index=False)
    if not pilot:
        drop = []
        for i, fold in enumerate(folds):
            for j in range(len(fold["held"]["stage"])):
                omitted = arrangement["folds"][i]["held"][j]
                estimates = s200.summarize_arm(folds, "main", drop=(i, j))
                keys = ("stage_mean_diff_frames", "stage_sd_ratio", "AB_gap_sd_ratio", "neighbor_sd_ratio",
                        "motion_ratio", "novelty_ratio", "energy")
                drop.append(dict(omitted=omitted, **{k: estimates[k] for k in keys}))
        s200.json_write(target / "leave_one_held.json", s200.jsonify(drop))
        selected = [m["selected_lambda"] for m in arrangement["folds"]]
        result = s200.grade_summary(summary, selected)
        result["lock_sha256"] = signature
        s200.json_write(target / "decision.json", s200.jsonify(result))
        print(f"Decision: {result['decision']} {result['failed_checks']}", flush=True)
    s200.radial_summary(folds).to_csv(target / "relative_radius.csv", index=False)
    s200.json_write(target / "score.json", s200.jsonify(dict(
        scores=summary, lock_sha256=signature, pilot=pilot, seconds=monotonic()-start,
        peak_mb=rss_mb())))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("audit").add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    commands.add_parser("lock")
    commands.add_parser("arrange").add_argument("--pilot", action="store_true")
    commands.add_parser("score").add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command == "audit":
        audit(OUT, args.workers)
    elif args.command == "lock":
        s200.json_write(OUT / "lock.json", s200.lock_payload(PROJECT, OUT), immutable=True)
        print(s200.digest(OUT / "lock.json"))
    else:
        signature = s200.verify_lock(PROJECT, OUT)
        if args.command == "arrange":
            arrange(OUT, signature, args.pilot)
        else:
            score(OUT, signature, args.pilot)


if __name__ == "__main__":
    try:
        main()
    except (s200.Stop, FileExistsError) as error:
        sys.exit(str(error))
