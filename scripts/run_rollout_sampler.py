#!/usr/bin/env python3
"""Run the registered causal rollout and the frozen-graph sampler rerun."""

import argparse
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from pathlib import Path
import signal
from time import monotonic

import pandas as pd

from embryo4d.config import load_config
from embryo4d.mainline import dev_diagnostics as dev, fair_check as fair, rollout
from embryo4d.mainline import sampler_rerun as rerun
from embryo4d.mainline import exam_a_arms as arms, exam_a_collection as clock
from embryo4d.mainline.contact_study import EMBRYOS
from embryo4d.mainline.exam_a_arms_summary import SEED, cluster_summary
from embryo4d.mainline.exam_a_arms_trial import load_study
from embryo4d.mainline.population_sampler import N_SAMPLES
from run_dev_diagnostics import population_summaries
from run_fair_check import run_jobs, store

OUTPUT = Path("runs/mainline_dev/rollout_sampler")
FAIR = Path("runs/mainline_dev/fair_check")
PRIOR = Path("runs/mainline_dev/dev_diagnostics")
REPORT = Path("docs/reviews/2026-12-21-rollout-sampler-report-GPT-Sol.md")
MAX_SECONDS = 2 * 60 * 60
PHASES = ("rollout_inputs", "1_rollout", "2_sampler")


def run_fold(study, training, observations, embryo, coverage):
    return rollout.score_rollout(dev.DiagnosticData(study, training, observations), embryo, coverage)


def rollout_summaries(scores, scales):
    pairs = []
    summary = []
    for (rep, metric, step), rows in scores.groupby(["representation", "metric", "step"]):
        pivot = rows.pivot(index="embryo", columns="arm", values="value")
        reference = scales.loc[scales.representation.eq(rep) & scales.metric.eq(metric)].iloc[0]
        for a, b in rollout.COMPARISONS:
            paired = pivot[[a, b]].rename(columns={a: "left", b: "right"}).reset_index()
            key = dict(representation=rep, metric=metric, step=step, left_arm=a, right_arm=b)
            paired["value"] = pd.to_numeric(paired.left - paired.right)
            pairs.extend(paired.assign(**key).to_dict("records"))
            stats = cluster_summary(paired)
            scale = reference.scale
            summary.append(key | stats | dict(scale=scale, scale_source=reference.perturbation,
                            scale_ratio=abs(stats["median"]) / scale))

    errors = []
    for (rep, metric), group in scores.groupby(["representation", "metric"]):
        for arms, label in ((group, "available"), (group.loc[group.embryo.isin(
                group.groupby("embryo").value.count().loc[lambda x: x == rollout.STEPS * len(rollout.ARMS)].index
        )], "complete_steps")):
            for (step, arm), chunk in arms.groupby(["step", "arm"]):
                errors.append(dict(representation=rep, metric=metric, step=step, arm=arm,
                                   cohort=label, **cluster_summary(chunk)))
    return pairs, summary, errors


def sampler_summaries(windows):
    pairs, summaries, spread = population_summaries(windows)
    for rep, rows in windows.loc[windows.status.eq("ok")].groupby("representation"):
        for metric in ("variogram", "energy"):
            wide = rows.pivot(index=["embryo", "window"], columns="generator", values=metric)
            pair = (wide[["G2c", "G1c"]].rename(columns={"G2c": "left", "G1c": "right"})
                    .reset_index().assign(value=lambda t: t.left - t.right))
            key = dict(representation=rep, metric=metric, comparison="G2c-G1c")
            pairs.extend(pair.assign(**key).to_dict("records"))
            summaries.append(key | cluster_summary(pair))
    return pairs, summaries, spread


def run_sampling(repo, output):
    prior = repo / PRIOR
    targets = pd.read_csv(prior / "population_target_graphs.csv.gz")
    train = pd.read_csv(prior / "population_training_graphs.csv.gz")
    windows, draws, coverage = rerun.score_windows(targets, train)
    windows, draws = pd.DataFrame(windows), pd.DataFrame(draws)
    old_windows = pd.read_csv(prior / "population_windows.csv.gz")
    old_draws = pd.read_csv(prior / "population_draws.csv.gz", keep_default_na=False,
                            dtype={"donor_indices": str})
    verification = rerun.check_full_subset(windows, draws, old_windows, old_draws)
    pairs, summary, dispersion = sampler_summaries(windows)
    full_pairs, full_summary, full_dispersion = sampler_summaries(windows.loc[windows.full_training])
    for name, data in (("windows", windows), ("draws", draws), ("coverage", coverage),
                       ("paired_windows", pairs), ("summary", summary), ("dispersion", dispersion),
                       ("full_paired_windows", full_pairs), ("full_summary", full_summary),
                       ("full_dispersion", full_dispersion), ("full_check", verification)):
        store(output, f"sampler_{name}.csv.gz", data)


def deadline_alarm(_signum, _frame):
    raise TimeoutError("the registered two-hour wall-clock limit expired")


def main():
    started = monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    config = load_config(repo / "configs/paths.local.yaml")
    if (config.repo_root, config.embryos, config.seg_voxel_um, config.dt_min_group1) != (
            repo, EMBRYOS, arms.GRID, clock.DT):
        parser.error("expected the CShaper Sample04–20 development clock and grid")
    source = config.dataset_g_dir.resolve()
    if source.name != "Cshaper DataSet G" or (repo / "data/raw_archive").resolve() in source.parents:
        parser.error("expected the local development CShaper DataSet G source")
    output = repo / OUTPUT
    if any(path.is_symlink() for path in (output, *output.parents)):
        parser.error("output may not traverse a symbolic link")
    frozen = (output / "preregistration.md").read_bytes()
    if not (repo / REPORT).read_bytes().startswith(frozen):
        parser.error("the report must begin with its frozen preregistration")
    store(output, "run_plan.csv", [dict(start_utc=datetime.now(timezone.utc).isoformat(),
          preregistration_sha256=sha256(frozen).hexdigest(), max_seconds=MAX_SECONDS,
          workers=args.workers, seed=SEED, samples=N_SAMPLES, rollout_steps=rollout.STEPS,
          train_min=rerun.MIN_TRAIN, embryos=";".join(EMBRYOS))])
    evidence_paths = (
        "temporal_coverage.csv.gz", "population_target_graphs.csv.gz",
        "population_training_graphs.csv.gz", "population_windows.csv.gz", "population_draws.csv.gz"
    )
    manifest = []
    for path in [*(PRIOR / name for name in evidence_paths), FAIR / "scales.csv"]:
        with (repo / path).open("rb") as handle:
            manifest.append(dict(path=str(path), sha256=file_digest(handle, "sha256").hexdigest()))
    store(output, "prior_files.csv", manifest)
    scales = store(output, "scales.csv", pd.read_csv(repo / FAIR / "scales.csv"))

    deadline = started + MAX_SECONDS
    signal.signal(signal.SIGALRM, deadline_alarm)
    signal.setitimer(signal.ITIMER_REAL, max(.001, deadline - monotonic()))
    timings = []
    phase, phase_start = PHASES[0], monotonic()

    def finish():
        seconds = monotonic() - phase_start
        timings.append(dict(phase=phase, seconds=seconds, status="complete"))
        print(f"Complete {phase} ({seconds:.1f}s)", flush=True)

    try:
        print(f"Starting {phase}", flush=True)
        study = load_study(repo, source)
        observations = run_jobs(fair.observe, {
            e: (repo, source, study.symbols, e, study.clocks[e]) for e in EMBRYOS
        }, args.workers, deadline)
        observed = store(output, "segcell_inputs.csv.gz",
                         [r for block in observations.values() for r in block.raw_hashes])
        reference = pd.read_csv(repo / PRIOR / "segcell_inputs.csv.gz")
        pd.testing.assert_frame_equal(observed, reference)
        training = fair.training_representations(study, observations)
        frozen_clock = pd.read_csv(repo / PRIOR / "temporal_coverage.csv.gz",
                                   keep_default_na=False, dtype={"frames": str})
        if len(frozen_clock) != 230 or frozen_clock.duplicated(["embryo", "representation", "post"]).any():
            raise ValueError("previous 10-minute clock evidence failed validation")
        finish()

        phase, phase_start = PHASES[1], monotonic()
        print(f"Starting {phase}", flush=True)
        # Process workers accept simple records because itertuples creates an unpicklable dynamic class.
        frozen_rows = {e: list(frozen_clock.loc[frozen_clock.embryo.eq(e)].itertuples(index=False, name=None))
                       for e in EMBRYOS}
        by_embryo = run_jobs(run_named_fold, {
            e: (study, training, observations, e, tuple(frozen_clock.columns), frozen_rows[e])
            for e in EMBRYOS
        }, args.workers, deadline)
        for i, key in enumerate(("scores", "donors", "graphs", "schedule", "starts")):
            table = store(output, f"rollout_{key}.csv.gz",
                          [r for result in by_embryo.values() for r in result[i]])
            if i == 0:
                scores = table
        pairs, summary, errors = rollout_summaries(scores, scales)
        for name, table in (("paired_steps", pairs), ("summary", summary), ("arm_errors", errors)):
            store(output, f"rollout_{name}.csv.gz", table)
        finish()

        phase, phase_start = PHASES[2], monotonic()
        print(f"Starting {phase}", flush=True)
        run_sampling(repo, output)
        finish()
    except TimeoutError:
        timings.append(dict(phase=phase, seconds=monotonic() - phase_start, status="cutoff"))
        print(f"Wall-clock cutoff during {phase}", flush=True)
    except Exception:
        timings.append(dict(phase=phase, seconds=monotonic() - phase_start, status="error"))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.)
        done = {row["phase"] for row in timings}
        timings.extend(dict(phase=p, seconds=None, status="not_run") for p in PHASES if p not in done)
        elapsed = monotonic() - started
        store(output, "timing.csv", [*timings, dict(phase="total", seconds=elapsed,
              status="complete" if all(r["status"] == "complete" for r in timings) else "incomplete")])
    print(f"Finished after {elapsed:.1f}s", flush=True)


def run_named_fold(study, training, observations, embryo, columns, rows):
    table = pd.DataFrame(rows, columns=columns)
    return run_fold(study, training, observations, embryo, list(table.itertuples(index=False)))


if __name__ == "__main__":
    main()
