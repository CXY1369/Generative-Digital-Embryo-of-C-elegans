"""Read the existing Exam A arms at several frames of the same replay."""

from dataclasses import replace
from time import perf_counter

import numpy as np

from embryo4d.models import shape_feedback, three_arm

from . import exam_a_arms as arms, exam_a_metrics as metrics


def replay_frames(prop, schedule, stage_start, frames):
    """Use the original R1 substeps and event RNG, retaining each requested state."""
    state = prop.start(list(schedule.t0_names), schedule.t0_pos)
    for frame in range(schedule.frame_t0, schedule.f50):
        next_frame = frame + 1
        time = (next_frame - stage_start) * three_arm.DT_MIN
        prop.substeps(state, time, 4)
        batch = schedule.batches.get(frame, ())
        if batch:
            prop.divide(state, list(batch), schedule.embryo, frame, arms.TRAJECTORY_ID)
        prop.substeps(state, time, 4)
        prop.finish_step(state, time)
        if tuple(state.names) != schedule.names_by_frame[next_frame]:
            raise ValueError(f'R1 roster differs from schedule after frame {frame}')
        if next_frame in frames:
            yield next_frame, state.pos.copy()


def frequency_frames(study, embryo, active, stage_start, frames):
    forecasts = {}
    for frame in frames:
        names = active[frame]
        values, _, _ = arms.contact_lookup(study.frames, embryo, names, len(names), frame - stage_start)
        forecasts[frame] = arms.Prediction(names, {pair: v[0] for pair, v in values.items() if v[0] > 0}, None)
    return forecasts


def geometry_frames(embryo, pre, frames, stage_start, active, events, raw, depth_shell,
                    transform, codes, training_frames, fit, shares):
    roi = arms.crop(raw)
    raw = raw[roi]
    depth_shell = depth_shell[roi]
    transform = transform | {'origin_um': np.asarray(transform['origin_um'])
                             - np.array([a.start * arms.GRID for a in roi])}
    begin = sorted(active[pre])
    sites, initial_counts = arms.raw_sites(raw, codes, begin)
    schedule = arms.start_schedule(embryo, metrics.Window('forecast', 0, pre, max(frames)),
                                   active, events, arms.in_body(sites, transform))
    targets, fallbacks = shape_feedback.propagate_counts(initial_counts, schedule.batches,
                                                         pre, schedule.f50, shares)
    dictionary = {code: name for name, code in codes.items()}
    forecasts = {arm: {} for arm in arms.ARMS if arm != 'frequency'}
    diagnostics = []

    for frame in sorted(frames):
        started = perf_counter()
        truncated = replace(schedule, f50=frame, batches={f: batch for f, batch in schedule.batches.items()
                                                         if f < frame})
        static = arms.hold_grid(raw, truncated, fit, shares, transform, codes)
        forecasts['hold'][frame] = arms.read_prediction(static, dictionary, depth_shell)
        diagnostics.append(dict(arm='hold', frame=frame, status='ok', seconds=perf_counter()-started))

    started = perf_counter()
    shell = arms.PowerGeometry(raw, transform)
    diagnostics.append(dict(arm='power_shell', status='ok', seconds=perf_counter()-started,
                            n_shell_native=len(shell.points)))

    def partition(arm, frame, positions, started, **extra):
        names = schedule.names_by_frame[frame]
        grid, info = shell.partition(names, positions, targets[frame], codes)
        if grid is not None:
            forecasts[arm][frame] = arms.read_prediction(grid, dictionary, depth_shell)
        diagnostics.append(dict(arm=arm, frame=frame, seconds=perf_counter()-started, **info, **extra))

    anchor, _ = arms.position_lookup(training_frames, embryo, begin, len(begin), pre - stage_start)
    offsets = [schedule.t0_pos[i] - anchor[name] for i, name in enumerate(begin) if name in anchor]
    for frame in sorted(frames):
        started = perf_counter()
        names = schedule.names_by_frame[frame]
        lookup, coverage = arms.position_lookup(training_frames, embryo, names, len(names), frame - stage_start)
        missing = set(names) - lookup.keys()
        if missing or not offsets:
            diagnostics.append(dict(arm='lookup_power', frame=frame, status='missing_lookup',
                                    seconds=perf_counter()-started, missing_names=';'.join(sorted(missing))))
        else:
            translated = np.array([lookup[name] for name in names]) + np.mean(offsets, axis=0)
            partition('lookup_power', frame, translated, started, min_lookup_support=min(coverage.values()))

    for arm, enabled in (('force_on', True), ('force_off', False)):
        started = perf_counter()
        positions = {}
        try:
            for frame, state in replay_frames(arms.ShellPropagator(fit, shell.projector, enabled),
                                              schedule, stage_start, frames):
                positions[frame] = state
        except three_arm.Divergence as exc:
            diagnostics.append(dict(arm=arm, status='diverged', reason=str(exc), seconds=perf_counter()-started))
        diagnostics.append(dict(arm=arm, status='replayed', seconds=perf_counter()-started,
                                n_requested_frames=len(frames), n_predicted_frames=len(positions),
                                n_equal_share=fallbacks))
        for frame, points in positions.items():
            partition(arm, frame, points, perf_counter())
    return forecasts, diagnostics
