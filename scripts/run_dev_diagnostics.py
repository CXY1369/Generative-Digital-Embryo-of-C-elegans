#!/usr/bin/env python3
"""Run the four preregistered CShaper development diagnostics."""

import argparse
from datetime import datetime, timezone
from hashlib import file_digest
from itertools import combinations
from pathlib import Path
import signal
from time import monotonic

import numpy as np
import pandas as pd

from embryo4d.config import load_config
from embryo4d.mainline import dev_diagnostics as dev, population_sampler as sampler
from embryo4d.mainline import exam_a_arms as arms, exam_a_metrics as metrics
from embryo4d.mainline import fair_check as fair, template_check as previous
from embryo4d.mainline.contact_study import EMBRYOS
from embryo4d.mainline.exam_a_arms_summary import DRAWS, SEED, cluster_summary
from embryo4d.mainline.exam_a_arms_trial import load_study
from embryo4d.mainline.exam_a_collection import DT
from run_fair_check import run_jobs, store

OUTPUT = Path("runs/mainline_dev/dev_diagnostics")
FAIR = Path("runs/mainline_dev/fair_check")
REPORT = Path("docs/reviews/2026-12-21-dev-diagnostics-report-GPT-Sol.md")
MAX_SECONDS = 4 * 60 * 60
PHASES = ("observation", "2_temporal", "1_segmentation", "3_late_stage", "4_population")
ALPHABET = "0123456789abcdef"


def collect_segmentation(embryo, study, training, observations, common, donors):
    return dev.segmentation_sensitivity(dev.DiagnosticData(study, training, observations),
                                        embryo, common, donors)


def collect_late(embryo, study, training, observations, selected):
    return dev.late_stage(dev.DiagnosticData(study, training, observations), embryo, selected)


def grouped_summary(rows, groups, direction=None):
    summaries = []
    for key, group in rows.groupby(groups):
        values = key if isinstance(key, tuple) else (key,)
        result = (cluster_summary(group) if direction is None else dev.directional_summary(group, direction))
        summaries.append(dict(zip(groups, values, strict=True)) | result)
    return summaries


def population(data, common):
    windows, draws, matches, evidence = [], [], [], []
    for k, (embryo, block) in enumerate(data.observations.items()):
        for w in block.windows:
            if w.index not in common[embryo]:
                continue
            roots = common[embryo][w.index]
            edges = sorted(combinations(sorted(roots), 2))
            groups = metrics.root_groups(roots, block.active[w.post], block.divisions, w.post)
            gp = {root: {root} for root in roots}
            for r, rep in enumerate(previous.PRIMARY):
                key = dict(embryo=embryo, window=w.index, representation=rep, pre=w.pre, post=w.post)
                center = data.endpoint(embryo, rep, w.post)
                observed = dev.vector(dev.area_read(center, groups, roots), edges)
                start = dev.vector(dev.area_read(block.raw[rep][w.pre], gp, roots), edges)
                start_template = dev.vector(dev.area_read(data.frequency(embryo, rep, w.pre), gp, roots), edges)
                train = []
                for donor, graph, frame, frames in data.donor_graphs(embryo, rep, w.post, groups):
                    info = dict(donor=donor, center=frame, frames=fair.frame_text(frames), status="unavailable")
                    if graph is not None:
                        train.append(dev.vector(graph, edges))
                        other = data.observations[donor]
                        info.update(status="ok", index=len(train) - 1, areas=dev.encode_vector(train[-1]),
                                    n_cells=len(other.active[frame]),
                                    relative_age=frame - data.study.clocks[donor][0])
                    matches.append(key | info)
                evidence.append(key | dict(edges=dev.encode_edges(edges), observation=dev.encode_vector(observed),
                                           start=dev.encode_vector(start), start_template=dev.encode_vector(start_template)))
                n_train = len(train)
                if n_train != 16:
                    windows.extend(key | dict(generator=g, status="incomplete_training", n_train=n_train)
                                   for g in sampler.GENERATORS)
                    continue
                matrix = np.stack(train)
                ref_spread = sampler.dispersion(matrix)
                rng = np.random.default_rng(np.random.SeedSequence([SEED, k, w.index, r]))
                samples, indices = sampler.sample_graphs(matrix, .5 * (start - start_template), rng)
                for generator, graph in samples.items():
                    scores, per_sample = sampler.score_graphs(graph, observed)
                    windows.append(key | scores | dict(generator=generator, status="ok", n_train=n_train,
                                                       n_edges=len(edges), training_dispersion=ref_spread))
                    for i, (to_obs, to_sample) in enumerate(zip(*per_sample.values(), strict=True)):
                        selected = indices[generator][i] if generator in indices else ()
                        encoded = "".join(ALPHABET[j] for j in np.atleast_1d(selected))
                        draws.append(key | dict(generator=generator, sample=i, donor_indices=encoded,
                                                distance_observed=to_obs, mean_distance_sample=to_sample))
        print(f"Population fold {embryo} ({k + 1}/17)", flush=True)
    return windows, draws, matches, evidence


def population_summaries(windows):
    comparisons = [("variogram", "G2", "G1"), ("energy", "G2", "G0"),
                   ("variogram", "G2c", "G2"), ("energy", "G2c", "G2")]
    pairs, summaries, spread_rows = [], [], []
    for rep, rows in windows.groupby("representation"):
        good = rows.loc[rows.status.eq("ok")]
        for metric, a, b in comparisons:
            wide = good.pivot(index=["embryo", "window"], columns="generator", values=metric)
            pair = wide.reindex(columns=[a, b]).reset_index().assign(value=lambda t: t[a] - t[b])
            key = dict(representation=rep, metric=metric, comparison=f"{a}-{b}")
            pairs.extend(pair.rename(columns={a: "left", b: "right"}).assign(**key).to_dict("records"))
            stat = cluster_summary(pair) if a == "G2c" else dev.directional_summary(pair, -1)
            summaries.append(key | stat)
        for generator, g in good.groupby("generator"):
            paired = g.dropna(subset=["training_dispersion", "dispersion"])
            cohort = paired.groupby("embryo")[["training_dispersion", "dispersion"]].median()
            ref = cohort.training_dispersion.to_numpy()
            if len(ref):
                bootstrap = np.random.default_rng(SEED).choice(ref, (DRAWS, len(ref)))
                low, high = np.quantile(np.median(bootstrap, axis=1), [.025, .975])
                sampled = cohort.dispersion.median()
                spread_rows.append(dict(representation=rep, generator=generator,
                     n_windows=len(paired), n_embryos=len(ref), sample_median=sampled,
                     reference_median=float(np.median(ref)), ci_low=low, ci_high=high,
                     inside=bool(low <= sampled <= high)))
    return pairs, summaries, spread_rows


def read_inputs(repo, output):
    support = pd.read_csv(repo / FAIR / "coverage.csv", keep_default_na=False)
    common_rows = support.loc[support.status.eq("ok")]
    late = support.loc[support.cell_band.eq("33–50") & ~support.status.eq("ok")]
    if len(support) != 115 or len(common_rows) != 51 or len(late) != 13:
        raise ValueError("the fair-check support changed")
    common = {e: {r.window: set(r.common_roots.split(";"))
                  for r in common_rows.loc[common_rows.embryo.eq(e)].itertuples()} for e in EMBRYOS}
    inputs = pd.read_csv(repo / FAIR / "a_common_window_inputs.csv.gz", keep_default_na=False)
    frames = {(r.embryo, r.window, r.representation): tuple(map(int, r.end_observation_frames.split(";")))
              for r in inputs.itertuples() if r.status == "ok"}
    if len(frames) != 102:
        raise ValueError("the fair-check endpoint inputs changed")
    donor_inputs = pd.read_csv(repo / FAIR / "a_common_donor_inputs.csv.gz", keep_default_na=False)
    donors = {}
    for row in donor_inputs.loc[donor_inputs.status.eq("ok")].itertuples():
        donors.setdefault((row.embryo, row.window, row.representation), []).append(
            (row.donor, int(row.donor_input_frames)))
    store(output, "scales.csv", pd.read_csv(repo / FAIR / "scales.csv"))
    store(output, "late_prior_coverage.csv.gz", late)
    return common, late, frames, donors


def baseline_check(sensitivity, prior_path):
    baseline = pd.read_csv(prior_path)
    baseline = baseline.loc[baseline.layer.eq("total") & baseline.metric.eq("jaccard")
                            & baseline.arm.isin(["hold", "mismatch"])]
    key = ["embryo", "window", "representation"]
    expected = baseline.pivot(index=key, columns="arm", values="value")
    actual = sensitivity.loc[sensitivity.variant.eq("area")].set_index(key).rename(columns={"own": "hold"})
    if set(expected.index) != set(actual.index):
        raise ValueError("fair-check A baseline window mismatch")
    actual = actual.loc[expected.index, ["hold", "mismatch"]]
    if not np.allclose(actual, expected[["hold", "mismatch"]], rtol=0, atol=1e-10, equal_nan=True):
        raise ValueError("fair-check A baseline scores changed")


def deadline_alarm(_signum, _frame):
    raise TimeoutError("the preregistered data wall-clock budget expired")


def main():
    started = monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    config = load_config(repo / "configs/paths.local.yaml")
    if (config.repo_root, config.embryos, config.seg_voxel_um, config.dt_min_group1) != (
            repo, EMBRYOS, arms.GRID, DT):
        parser.error("expected the CShaper Sample04–20 development clock and grid")
    source = config.dataset_g_dir.resolve()
    if source.name != "Cshaper DataSet G" or (repo / "data/raw_archive").resolve() in source.parents:
        parser.error("expected the existing development CShaper DataSet G source")
    output = repo / OUTPUT
    if any(path.is_symlink() for path in (output, *output.parents)):
        parser.error("output may not traverse a symbolic link")
    frozen = (output / "preregistration.md").read_bytes()
    if not (repo / REPORT).read_bytes().startswith(frozen):
        parser.error("the report must start with its frozen preregistration")
    with (output / "preregistration.md").open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    store(output, "run_plan.csv", [dict(start_utc=datetime.now(timezone.utc).isoformat(),
          preregistration_sha256=digest, workers=args.workers, seed=SEED, samples=sampler.N_SAMPLES,
          wall_seconds=MAX_SECONDS, embryos=";".join(EMBRYOS))])
    common, late, frames, donors = read_inputs(repo, output)

    deadline = started + MAX_SECONDS
    signal.signal(signal.SIGALRM, deadline_alarm)
    signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - monotonic()))
    timings = []
    phase = "observation"
    phase_start = monotonic()

    def finish_phase():
        timings.append(dict(phase=phase, seconds=monotonic() - phase_start, status="complete"))
        print(f"Complete {phase} ({timings[-1]['seconds']:.1f}s)", flush=True)

    try:
        print(f"Starting {phase}", flush=True)
        study = load_study(repo, source)
        reads = run_jobs(dev.observe_with_quality, {
            e: (repo, source, study.symbols, e, study.clocks[e]) for e in EMBRYOS
        }, args.workers, deadline)
        observations = {e: block for e, (block, _) in reads.items()}
        manifest = store(output, "segcell_inputs.csv.gz",
                         [r for block in observations.values() for r in block.raw_hashes])
        expected = pd.read_csv(repo / FAIR / "segcell_inputs.csv.gz")
        pd.testing.assert_frame_equal(manifest, expected)
        quality = pd.DataFrame([quality for _, quality in reads.values()])
        gap = pd.read_csv(repo / FAIR / "gap_calibration.csv", usecols=["embryo", "frame", "p95_um"])
        quality = quality.merge(gap, on=["embryo", "frame"], validate="one_to_one")
        store(output, "segmentation_quality.csv.gz", quality)
        training = fair.training_representations(study, observations)
        data = dev.DiagnosticData(study, training, observations)
        finish_phase()

        phase, phase_start = "2_temporal", monotonic()
        print(f"Starting {phase}", flush=True)
        windows, evidence, coverage = dev.temporal(data)
        windows = store(output, "temporal_windows.csv.gz", windows)
        store(output, "temporal_donors.csv.gz", evidence)
        store(output, "temporal_coverage.csv.gz", coverage)
        store(output, "temporal_summary.csv.gz", grouped_summary(windows, ["representation", "lag"], 1))
        finish_phase()

        phase, phase_start = "1_segmentation", monotonic()
        print(f"Starting {phase}", flush=True)
        traj = pd.read_csv(repo / "data/derived/trajectories.csv",
                           usecols=["embryo", "frame", "cell", "cd_x", "cd_y", "cd_z"])
        windows, fits, evidence = dev.cross_channel(data, traj, common, frames, donors)
        windows = store(output, "nuclear_windows.csv.gz", windows)
        store(output, "nuclear_fits.csv.gz", fits)
        store(output, "nuclear_edge_predictions.csv.gz", evidence)
        store(output, "nuclear_summary.csv.gz", grouped_summary(windows, ["representation", "model"], -1))
        result = run_jobs(collect_segmentation, {
            e: (e, study, training, observations, common[e], donors) for e in EMBRYOS
        }, args.workers, deadline)
        windows = store(output, "style_windows.csv.gz", [r for rows, _ in result.values() for r in rows])
        baseline_check(windows, repo / FAIR / "a_common_window_errors.csv.gz")
        store(output, "style_donors.csv.gz", [r for _, rows in result.values() for r in rows])
        store(output, "style_summary.csv.gz", grouped_summary(windows, ["representation", "variant"]))
        points, summary = dev.describe_quality(windows, quality)
        store(output, "style_quality_points.csv.gz", points)
        store(output, "style_quality_summary.csv.gz", summary)
        finish_phase()

        phase, phase_start = "3_late_stage", monotonic()
        print(f"Starting {phase}", flush=True)
        result = run_jobs(collect_late, {
            e: (e, study, training, observations, set(late.loc[late.embryo.eq(e), "window"]))
            for e in EMBRYOS if e in set(late.embryo)
        }, args.workers, deadline)
        table = {}
        for i, key in enumerate(("windows", "donors", "perturbations", "coverage")):
            table[key] = store(output, f"late_{key}.csv.gz",
                               [r for parts in result.values() for r in parts[i]])
        components = pd.DataFrame(grouped_summary(table["perturbations"],
                                                   ["representation", "perturbation"]))
        late_scales = components.loc[components.groupby("representation")["median"].idxmax()].copy()
        store(output, "late_scale_components.csv.gz", components)
        store(output, "late_scales.csv.gz", late_scales)
        summary = pd.DataFrame(grouped_summary(table["windows"], ["representation", "comparison"]))
        summary = summary.merge(late_scales[["representation", "median", "perturbation", "n_embryos"]]
                                 .rename(columns={"median": "scale", "n_embryos": "scale_n_embryos"}),
                                 on="representation", how="left")
        summary["scale_ratio"] = summary["median"].abs() / summary["scale"].replace(0., np.nan)
        store(output, "late_summary.csv.gz", summary)
        finish_phase()

        phase, phase_start = "4_population", monotonic()
        print(f"Starting {phase}", flush=True)
        windows, draws, matches, evidence = population(data, common)
        windows = store(output, "population_windows.csv.gz", windows)
        store(output, "population_draws.csv.gz", draws)
        store(output, "population_training_graphs.csv.gz", matches)
        store(output, "population_target_graphs.csv.gz", evidence)
        pairs, summary, dispersion = population_summaries(windows)
        store(output, "population_paired_windows.csv.gz", pairs)
        store(output, "population_summary.csv.gz", summary)
        store(output, "population_dispersion.csv.gz", dispersion)
        finish_phase()
    except TimeoutError:
        timings.append(dict(phase=phase, seconds=monotonic() - phase_start, status="cutoff"))
        print(f"Wall-clock cutoff during {phase}", flush=True)
    except Exception:
        timings.append(dict(phase=phase, seconds=monotonic() - phase_start, status="error"))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.)
        elapsed = monotonic() - started
        complete = {row["phase"] for row in timings}
        timings.extend(dict(phase=p, seconds=None, status="not_run") for p in PHASES if p not in complete)
        store(output, "timing.csv", [*timings, dict(phase="total", seconds=elapsed,
              status="complete" if all(r["status"] == "complete" for r in timings) else "incomplete")])
    print(f"Finished after {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
