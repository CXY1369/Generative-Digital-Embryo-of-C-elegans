"""Collect Exam A window evidence using the original endpoint scorer."""

from collections import defaultdict
from time import perf_counter

from embryo4d.io import cshaper

from . import exam_a_arms as arms, exam_a_metrics as metrics, exam_a_summary as v2
from . import exam_a_denoise as denoise, exam_a_denoise_forecast as forecast
from .exam_a_arms_summary import applicable
from .exam_a_arms_trial import EVIDENCE, _scores, fit_fold
from .exam_a_collection import DT, save


def score_window(window, active, divisions, observed, forecasts, start, finish, missing_start):
    absent = [label for label, frame in (('start', window.pre), ('end', window.post)) if frame not in observed]
    if absent:
        status = 'missing_observed_' + '_and_'.join(absent)
        scores = [dict(metric=metric, series=arm, kind='endpoint', value=None, n_units=0,
                       n_observed_units=0, status=status if applicable(arm, metric) else 'not_applicable')
                  for arm in arms.ARMS for metric in arms.MEASURES]
        return scores, [], [], dict(n_obs_roots=0, n_common_roots=0, n_scorable_divisions=0, n_common_divisions=0)
    frames = {window.pre, window.post - 1, window.post, window.post + 1} & observed.keys()
    snapshots = {(t, arms.GRID, arms.GAP): (observed[t].present, observed[t].areas) for t in frames}
    geometry = {(t, arms.GRID): observed[t].geometry for t in frames}
    scores, units, edges, coverage = _scores(window, active, divisions, snapshots, geometry, forecasts,
                                            start, finish, True)
    for row in scores:
        if row['kind'] == 'endpoint' and row['series'] != 'frequency' and row['series'] not in forecasts:
            row['status'] = 'missing_raw_start_roster' if missing_start else 'missing_prediction_read'
    return scores, units, edges, coverage


def run_fold(study, repo, embryo, output):
    started = perf_counter()
    plans, active, divisions, snapshots, _, geometry = v2.load_evidence(repo / EVIDENCE / embryo)
    start, finish = study.clocks[embryo]
    active = {t: active[t] for t in range(start, finish + 1)}
    windows = {minutes: denoise.fixed_windows(start, finish, minutes) for minutes in denoise.DURATIONS}
    old = plans[plans.family.eq('10min')][['pre', 'post']].itertuples(index=False, name=None)
    if [(w.pre, w.post) for w in windows[10]] != list(old):
        raise ValueError(f'{embryo}: 10-minute windows differ from the original Exam A trial')

    files = cshaper.list_segcell_files(study.source, embryo)
    initial = cshaper.read_segcell_labels(files[start])
    depth_shell = metrics.initial_shells(initial, (arms.GRID,))[arms.GRID]
    codes = {name: code for code, name in study.symbols.items()}
    frame_sets, reads, output_rows = {}, {}, defaultdict(list)
    original, sources = {}, {}
    for t in active:
        cached = snapshots.get((t, arms.GRID, arms.GAP))
        if cached is not None:
            original[t] = arms.Prediction(*cached, geometry[t, arms.GRID])
            sources[t] = 'exam_a_v2'
        elif t in files:
            raw = initial if t == start else cshaper.read_segcell_labels(files[t])
            original[t] = arms.read_prediction(raw, study.symbols, depth_shell)
            sources[t] = 'segcell'
        else:
            sources[t] = 'missing_segcell'
    for width in denoise.WIDTHS:
        reads[width] = {}
        for t, names in active.items():
            frames = frame_sets[width, t] = denoise.endpoint_frames(active, t, width)
            read, info = denoise.median_read(original, frames, names, geometry=True, width=width)
            if read is not None:
                reads[width][t] = read
            output_rows['observed_reads'].append(dict(embryo=embryo, width=width, frame=t,
                                                      center_source=sources[t], **info))
    output_rows['jitter_frames'] = [dict(embryo=embryo, **row) for row in denoise.jitter_rows(active, divisions, reads)]

    fit_started = perf_counter()
    fitted, shares = fit_fold(study, embryo)
    fit_seconds = perf_counter() - fit_started
    events = sorted(tuple(row) for row in study.events.loc[study.events.embryo.eq(embryo),
                    ['birth_frame', 'mother', 'daughter_1', 'daughter_2', 'letter_axis']].itertuples(index=False))

    by_start = defaultdict(list)
    for minutes, group in windows.items():
        for window in group:
            by_start[window.pre].append((minutes, window))
    needed = {pre: {t for _, w in group for width in denoise.WIDTHS
                    for t in frame_sets[width, w.post] if len(frame_sets[width, w.post]) >= (1 if width == 1 else 2)}
              for pre, group in by_start.items()}
    frequency = forecast.frequency_frames(study, embryo, active, start, set().union(*needed.values()))
    for pre, group in sorted(by_start.items()):
        missing_start = active[pre] - (original[pre].present if pre in original else set())
        per_arm = {'frequency': frequency}
        if not missing_start:
            raw = initial if pre == start else cshaper.read_segcell_labels(files[pre])
            predictions, diagnostics = forecast.geometry_frames(
                embryo, pre, needed[pre], start, active, events, raw, depth_shell,
                study.transforms[embryo], codes, study.frames, fitted, shares,
            )
            per_arm.update(predictions)
            output_rows['forecast_frames'].extend(dict(embryo=embryo, pre=pre, **r) for r in diagnostics)
        for minutes, window in group:
            post = window.post
            identity = dict(embryo=embryo, duration_min=minutes, window=window.index, pre=pre, post=post,
                            actual_min=DT*(post-pre), pre_cells=len(active[pre]), post_cells=len(active[post]))
            for width in denoise.WIDTHS:
                base = identity | dict(width=width)
                observed = reads[width]
                forecasts = {}
                for arm in arms.ARMS:
                    read, info = denoise.median_read(per_arm.get(arm, {}), frame_sets[width, post], active[post],
                                                     geometry=arm != 'frequency', width=width)
                    if missing_start and arm != 'frequency':
                        info['status'] = 'missing_raw_start_roster'
                    if read is not None:
                        forecasts[arm] = read
                    output_rows['prediction_reads'].append(base | dict(arm=arm) | info)
                scores, units, edges, coverage = score_window(window, active, divisions, observed, forecasts,
                                                              start, finish, missing_start)
                for name, rows in (('window_scores', scores), ('geometry_units', units), ('mapped_edges', edges)):
                    output_rows[name].extend(base | row for row in rows)
                output_rows['coverage'].append(base | coverage | dict(
                    observed_start=pre in observed, observed_end=post in observed,
                    n_missing_raw_start=len(missing_start), missing_raw_start=';'.join(sorted(missing_start)),
                    n_divisions=sum(pre < e.frame <= post for e in divisions), arms=';'.join(forecasts),
                ))
                if width == 1:
                    continue
                for offset in (-1, 1):
                    index = window.index - 1 + offset
                    if 0 <= index < len(windows[minutes]):
                        neighbor = windows[minutes][index].post
                        values = denoise.adjacent_reference(window, neighbor, active, divisions,
                                                           observed.get(post), observed.get(neighbor))
                        output_rows['adjacent_references'].extend(
                            base | dict(neighbor_post=neighbor, direction=offset, gap_min=abs(post-neighbor)*DT,
                                        metric=metric, unscaled=value, value=scaled, n_units=n)
                            for metric, (value, scaled, n) in values.items()
                        )

    detail = output / 'evidence' / embryo
    detail.mkdir(parents=True, exist_ok=False)
    for name in ('geometry_units', 'mapped_edges'):
        save(detail, f'{name}.csv.gz', output_rows.pop(name))
    seconds = perf_counter() - started
    r1_seconds = sum(r['seconds'] for r in output_rows['forecast_frames'] if r['arm'].startswith('force_'))
    output_rows['folds'].append(dict(embryo=embryo, train_embryos=';'.join(fitted.train_embryos),
                                    k_rep=fitted.k_rep, k_adh=fitted.k_adh, fit_seconds=fit_seconds,
                                    r1_seconds=r1_seconds, seconds=seconds, stage_start=start, stage_finish=finish))
    print(f'{embryo}: {len(windows[10])} + {len(windows[20])} windows in {seconds:.1f}s', flush=True)
    return output_rows
