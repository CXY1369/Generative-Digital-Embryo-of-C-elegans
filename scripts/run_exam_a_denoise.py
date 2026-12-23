#!/usr/bin/env python3
"""Replay the CShaper Exam A arms and score 1-, 3-, and 5-frame endpoint reads."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter

import pandas as pd

from embryo4d.config import load_config
from embryo4d.mainline.contact_study import EMBRYOS
from embryo4d.mainline.exam_a_arms import GAP, GRID, THRESHOLD
from embryo4d.mainline.exam_a_arms_summary import cluster_summary, summarize_scores
from embryo4d.mainline.exam_a_arms_trial import EVIDENCE, load_study
from embryo4d.mainline.exam_a_collection import DT, save
from embryo4d.mainline.exam_a_denoise import DURATIONS, WIDTHS
from embryo4d.mainline.exam_a_denoise_study import run_fold


def init_worker(repo, source):
    global STUDY
    STUDY = load_study(repo, source)


def worker(repo, embryo, output):
    return run_fold(STUDY, repo, embryo, output)


def write_json(path, val):
    with path.open('x') as dest:
        json.dump(val, dest, indent=2, ensure_ascii=False)


def git(repo, *args):
    return subprocess.check_output(['git', *args], cwd=repo, text=True).strip()


def jitter_summaries(output, frames, coverage):
    rows = []
    for width, cohort in frames.groupby('width'):
        groups = [('all', cohort), *cohort.groupby('embryo', sort=True)]
        for embryo, group in groups:
            for series in ('raw_jaccard', 'raw_matched_jaccard', 'smoothed_matched_jaccard'):
                values = group[series].dropna()
                quantiles = values.quantile([0, .1, .25, .5, .75, .9, 1]).to_list()
                rows.append(dict(width=width, embryo=embryo, series=series, n_pairs=len(values),
                                 n_candidates=len(group), **dict(zip(
                                     ('min', 'p10', 'p25', 'median', 'p75', 'p90', 'max'), quantiles, strict=True))))
    save(output, 'jitter_distribution.csv', rows)

    raw = frames[frames.width.eq(3)]
    rows = []
    for w in coverage[coverage.width.eq(1)].itertuples():
        pairs = raw[raw.embryo.eq(w.embryo) & raw.pre.ge(w.pre) & raw.post.le(w.post)].dropna(subset=['raw_jaccard'])
        if pairs.empty:
            continue
        peak = pairs.loc[pairs.raw_jaccard.idxmax()]
        rows.append(dict(duration_min=w.duration_min, embryo=w.embryo, window=w.window, pre=w.pre, post=w.post,
                         n_pairs=len(pairs), window_median=pairs.raw_jaccard.median(), peak_pre=peak.pre,
                         peak_post=peak.post, peak_pre_cells=peak.pre_cells, peak_post_cells=peak.post_cells,
                         peak_divisions=peak.n_divisions, peak_jaccard=peak.raw_jaccard))
    ranked = pd.DataFrame(rows).sort_values(['duration_min', 'peak_jaccard', 'embryo', 'window'],
                                            ascending=[True, False, True, True])
    save(output, 'jitter_windows.csv', ranked)
    save(output, 'jitter_top10.csv', ranked.groupby('duration_min', sort=False).head(10))


def summarize(output):
    scores = pd.read_csv(output / 'window_scores.csv')
    adjacent = pd.read_csv(output / 'adjacent_references.csv')
    results = {name: [] for name in ('scores', 'paired', 'pair_references', 'paired_windows')}
    for (minutes, width), group in scores.groupby(['duration_min', 'width']):
        block = dict(duration_min=minutes, width=width)
        for name, records in zip(results, summarize_scores(group, len(EMBRYOS)), strict=True):
            results[name].extend(block | row for row in records)
    for name, rows in results.items():
        save(output, f'{name}.csv', rows)
    save(output, 'adjacent_summary.csv', [dict(duration_min=minutes, width=width, direction=direction,
                                               metric=metric, **cluster_summary(group))
         for (minutes, width, direction, metric), group in adjacent.groupby(
             ['duration_min', 'width', 'direction', 'metric'])])
    jitter_summaries(output, pd.read_csv(output / 'jitter_frames.csv'), pd.read_csv(output / 'coverage.csv'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    parser.add_argument('--opening-proof', type=Path)
    parser.add_argument('--repeat', help='write to a fresh run subdirectory')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    cfg = load_config()
    if (cfg.repo_root, cfg.embryos, cfg.seg_voxel_um, cfg.dt_min_group1) != (repo, EMBRYOS, GRID, DT):
        parser.error('expected the repository root, CShaper Sample04–20, and the specified grid and clock')
    output = repo / 'runs/mainline_dev/exam_a_denoise'
    if args.repeat:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.repeat):
            parser.error('repeat must be a fresh name using letters, digits, underscores or hyphens')
        output /= args.repeat
    if any(path.is_symlink() for path in (output, *output.parents)):
        parser.error('output path must not traverse symbolic links')
    start = perf_counter()
    manifest = dict(head=git(repo, 'rev-parse', 'HEAD'), branch=git(repo, 'branch', '--show-current'),
                    status=git(repo, 'status', '--short').splitlines(), embryos=EMBRYOS,
                    started_utc=datetime.now(timezone.utc).isoformat(), workers=args.workers,
                    dt_min=DT, grid_um=GRID, gap_um=GAP, threshold_um2=THRESHOLD, durations_min=DURATIONS,
                    widths_frames=WIDTHS, observation_evidence=EVIDENCE, r1_full_cohort=True)
    if args.opening_proof:
        manifest['opening_proof'] = json.loads(args.opening_proof.read_text())
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'manifest.json', manifest)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(repo, cfg.dataset_g_dir)) as pool:
        jobs = [pool.submit(worker, repo, embryo, output) for embryo in EMBRYOS]
        groups = [job.result() for job in jobs]
    evidence_seconds = perf_counter() - start
    for name in groups[0]:
        save(output, f'{name}.csv', [row for group in groups for row in group[name]])
    summarize(output)
    write_json(output / 'timing.json', dict(evidence_wall_seconds=evidence_seconds,
               total_wall_seconds=perf_counter()-start, finished_utc=datetime.now(timezone.utc).isoformat()))
    print(output, flush=True)


if __name__ == '__main__':
    main()
