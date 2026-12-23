from dataclasses import replace

import numpy as np
import pytest

from embryo4d.mainline import exam_a_arms as arms
from embryo4d.mainline.exam_a_metrics import Division, Window


def test_centered_window_stays_on_center_side_of_divisions():
    from embryo4d.mainline.exam_a_denoise import endpoint_frames

    active = {1: {'M'}, 2: {'M'}, 3: {'A', 'B'}, 4: {'A', 'B'}, 5: {'Aa', 'Ap', 'B'}}
    assert endpoint_frames(active, 2, 3) == (1, 2)
    assert endpoint_frames(active, 3, 5) == (3, 4)
    assert endpoint_frames(active, 5, 5) == (5,)
    assert endpoint_frames(active, 1, 1) == (1,)


def test_endpoint_median_distinguishes_missing_labels_from_zero_contact():
    from embryo4d.mainline.exam_a_denoise import median_read

    def read(cells, area, first):
        return arms.Prediction(set(cells), {('A', 'B'): area} if area else {},
                               {key: {'volume': first, 'depth': None} for key in cells})

    reads = {1: read('AB', 9., 4.), 2: read('AB', 0., 6.), 3: read('A', 0., 20.)}
    blended, info = median_read(reads, (1, 2, 3), set('AB'), geometry=True)
    assert blended.areas == {('A', 'B'): 4.5}
    assert blended.geometry == {'A': {'volume': 6., 'depth': None}, 'B': {'volume': 5., 'depth': None}}
    assert info['n_cells_missing'] == 0
    assert median_read(reads, (3,), set('AB'), geometry=True)[0] is None


def test_median_drops_network_units_with_no_pairwise_frame_support():
    from embryo4d.mainline.exam_a_denoise import median_read

    reads = {i: arms.Prediction(set(cells), {}, None)
             for i, cells in enumerate(('AB', 'AC', 'BC'), start=1)}
    blended, info = median_read(reads, (1, 2, 3), set('ABC'), geometry=False)
    assert blended.present == set()
    assert info['n_edges_jointly_missing'] == 3


def test_complete_windows_use_half_up_clock_and_share_even_endpoints():
    from embryo4d.mainline.exam_a_denoise import fixed_windows

    ten = fixed_windows(1, 43, 10)
    twenty = fixed_windows(1, 43, 20)
    assert [(w.pre, w.post) for w in ten] == [(1, 8), (8, 15), (15, 23), (23, 30), (30, 37)]
    assert [(w.pre, w.post) for w in twenty] == [(1, 15), (15, 30)]


def test_adjacent_window_control_scales_by_actual_gap_and_keeps_survivor_scope():
    from embryo4d.mainline.exam_a_denoise import adjacent_reference

    active = {1: {'A', 'B', 'M'}, 8: {'A', 'B', 'M'}, 15: {'A', 'B', 'X', 'Y'}}
    divisions = (Division(15, 'M', ('X', 'Y')),)
    before = arms.Prediction(active[8], {('A', 'B'): 8.},
                             {'A': {'sphericity': .5}, 'M': {'sphericity': .2}})
    after = arms.Prediction(active[15], {('A', 'B'): 4.},
                            {'A': {'sphericity': .71}, 'X': {'volume': 3.}, 'Y': {'volume': 1.}})
    result = adjacent_reference(Window('10min', 1, 1, 8), 15, active, divisions, before, after)
    assert result['jaccard'] == pytest.approx((.5, .5/7, 3))
    assert result['sphericity'] == pytest.approx((.21, .03, 1))
    assert result['daughter_share'] == (None, None, 0)


def test_jitter_pairs_use_same_mapped_roots_for_raw_and_smoothed():
    from embryo4d.mainline.exam_a_denoise import jitter_rows

    active = {1: {'A', 'B', 'M'}, 2: {'A', 'B', 'X', 'Y'}}
    divisions = (Division(2, 'M', ('X', 'Y')),)
    raw = {t: arms.Prediction(names, {('A', 'B'): 4.*t}, None) for t, names in active.items()}
    smooth = {1: raw[1], 2: replace(raw[2], present={'A', 'B', 'X'}, areas={('A', 'B'): 4.})}
    row, = jitter_rows(active, divisions, {1: raw, 3: smooth})
    assert row['raw_jaccard'] == .5 and row['n_raw_roots'] == 3
    assert row['raw_matched_jaccard'] == .5 and row['smoothed_matched_jaccard'] == 0.
    assert row['n_matched_roots'] == 2 and row['n_divisions'] == 1


def test_jitter_retains_missing_raw_transition_for_coverage():
    from embryo4d.mainline.exam_a_denoise import jitter_rows

    active = {1: {'A', 'B'}, 2: {'A', 'B'}}
    read = arms.Prediction(active[1], {('A', 'B'): 4.}, None)
    row, = jitter_rows(active, (), {1: {1: read}, 3: {1: read, 2: read}})
    assert row['raw_jaccard'] is None and row['n_raw_roots'] == 0
    assert row['smoothed_matched_jaccard'] is None and row['n_matched_roots'] == 0


def test_frame_replay_matches_single_terminus_replay():
    from embryo4d.mainline.exam_a_denoise_forecast import replay_frames
    from embryo4d.models.three_arm import State

    class ClockRecorder:
        def start(self, names, pos):
            return State(names, pos.copy(), set(), 0)

        def substeps(self, state, time, n):
            state.pos += time * n

        def finish_step(self, state, time):
            pass

    active = dict.fromkeys(range(10, 14), {'A'})
    initial = np.array([[3., 4., 5.]])
    schedule = arms.start_schedule('E', Window('10min', 1, 10, 13), active, (), initial)
    states = dict(replay_frames(ClockRecorder(), schedule, 5, {11, 13}))
    assert set(states) == {11, 13}
    for frame, positions in states.items():
        np.testing.assert_equal(positions, arms.replay(ClockRecorder(), replace(schedule, f50=frame), 5))


def test_window_scores_shift_the_observation_without_resmoothing_predictions():
    from embryo4d.mainline.exam_a_denoise_study import score_window

    names = {'A', 'B'}
    active = dict.fromkeys(range(1, 5), names)
    observed = {t: arms.Prediction(names, {('A', 'B'): float(2*t)}, {}) for t in active}
    predictions = {'frequency': arms.Prediction(names, {('A', 'B'): 3.}, None)}
    window = Window('10min', 1, 1, 3)
    scores, _, _, coverage = score_window(window, active, (), observed, predictions, 1, 4, set())
    jaccard = {r['series']: r['value'] for r in scores if r['metric'] == 'jaccard' and r['kind'] != 'change'}
    assert jaccard == pytest.approx({'frequency': .5, 'hold': None, 'lookup_power': None,
                                   'force_on': None, 'force_off': None, 'threshold_1': 0.,
                                   'threshold_4': 0., 'shift_minus': 1/3, 'shift_plus': .25})
    assert coverage['n_common_roots'] == 2


def test_insufficient_smoothed_start_window_has_explicit_missing_scores():
    from embryo4d.mainline.exam_a_denoise_study import score_window

    window = Window('10min', 1, 1, 3)
    names = {'A', 'B'}
    observed = {3: arms.Prediction(names, {('A', 'B'): 6.}, {})}
    scores, _, _, coverage = score_window(window, {1: names, 3: names}, (), observed, {}, 1, 4, set())
    assert len(scores) == len(arms.MEASURES) * len(arms.ARMS)
    assert {row['status'] for row in scores if row['metric'] == 'jaccard'} == {'missing_observed_start'}
    assert coverage['n_common_roots'] == 0
