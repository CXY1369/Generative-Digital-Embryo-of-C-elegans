from types import SimpleNamespace

import pytest

from embryo4d.mainline import exam_a_arms as arms, exam_a_metrics as metrics, fair_check as fair


@pytest.mark.parametrize("mode, expected", [("A", (6,)), ("B", (3, 4, 6))])
def test_every_arm_uses_only_its_causal_start_frames(mode, expected):
    names = {"A", "B"}
    active = {t: names if t >= 3 else {"C"} for t in range(1, 10)}

    class PastOnly(dict):
        def __getitem__(self, frame):
            assert frame <= 6
            return super().__getitem__(frame)

    edge = ("A", "B")
    reads = PastOnly({t: arms.Prediction(names, {edge: float(t)}, None) for t in (3, 4, 6, 7, 8)})
    used = fair.start_frames(active, reads, 6, mode)
    assert used == expected
    assert fair.start_frames(active, reads, 5, mode) == ()
    start = fair.reduce_start(reads, used, names)
    calls = []

    def replay(frame):
        calls.append(frame)
        return reads[frame]

    held = fair.reduce_start({t: replay(t) for t in used}, used, names)
    assert tuple(calls) == used
    assert start.areas == held.areas == {edge: 6. if mode == "A" else 4.}
    predictions = fair.predict_graphs({}, start.areas, start.areas, held.areas,
                                      donor=(start.areas, held.areas))
    assert set(predictions) == set(fair.ARMS)


def test_identical_threshold_pipeline_and_arm_equations():
    ab, ac, bc = ("A", "B"), ("A", "C"), ("B", "C")
    groups = {"A": {"A"}, "B": {"B1", "B2"}, "C": {"C"}}
    read = SimpleNamespace(areas={("A", "B1"): 1., ("A", "B2"): 1., ("A", "C"): 1.99})
    assert fair.map_areas(read, groups, groups) == {ab: 2.}
    graphs = fair.predict_graphs({ab: 4., ac: 1.9}, {ab: 8., bc: 4.}, {ab: 2.},
                                 {ab: 6.}, donor=({ab: 4.}, {ab: 3.}))
    assert graphs["template"] == {ab: 4.}
    assert graphs["conditional_05"] == {ab: 7., bc: 2.}
    assert graphs["conditional_10"] == {ab: 10., bc: 4.}
    assert graphs["shrink_05"] == {ab: 6., bc: 2.}
    assert graphs["mismatch_residual_05"] == {ab: 5.}
    assert graphs["hold"] == {ab: 6.}
    assert graphs["mismatch"] == {ab: 3.}


def test_daughter_scoring_uses_names_and_separates_sisters():
    groups = {"A": {"A"}, "B": {"Ba", "Bp"}, "C": {"C"}}
    roots = {("A", "B"): 12.}
    template = {("A", "Ba"): 3., ("A", "Bp"): 1.}
    assert fair.lift_roots(roots, template, groups) == {("A", "Ba"): 9., ("A", "Bp"): 3.}
    divisions = (metrics.Division(2, "B", ("Ba", "Bp")),)
    named = fair.named_layers(groups, divisions, 1, 2, roots, {
        ("A", "Ba"): 2., ("Ba", "Bp"): 8., ("Ba", "C"): 4.,
    })
    assert named["sisters"] == {("Ba", "Bp")}
    assert ("A", "Ba") in named["daughters"]
    assert ("Ba", "Bp") not in named["daughters"]
    assert named["new_edges"] == {("Ba", "C")}


@pytest.mark.parametrize("mode, expected", [("A", (6,)), ("B", (4, 5, 6))])
def test_scoring_path_keeps_target_and_donor_anchors_causal(monkeypatch, mode, expected):
    import pandas as pd

    target, donor = "Sample04", "Sample05"
    names = {"A", "B"}
    edge = ("A", "B")
    active = {t: names if 4 <= t <= 6 else {"A", "B", "C"} for t in range(1, 15)}
    window = metrics.Window("10min", 1, 6, 13)
    gold = arms.Prediction(names, {edge: 9.}, None)
    keys = [target, donor]
    blocks = {}
    for e in keys:
        reads = {t: arms.Prediction(active[t], {edge: float(t)}, None) for t in active}
        blocks[e] = SimpleNamespace(active=active, windows=[window], divisions=(),
                                    raw={r: reads for r in fair.previous.PRIMARY},
                                    smooth={r: {13: gold} for r in fair.previous.PRIMARY},
                                    files={t: (e, t) for t in active})
    fit = SimpleNamespace(train_embryos=tuple(e for e in fair.EMBRYOS if e != target))
    empty = pd.DataFrame({"embryo": []})
    study = SimpleNamespace(symbols={1: "A", 2: "B"}, events=empty, volumes=empty,
                            clocks={e: (1, 14) for e in keys}, transforms={e: e for e in keys})
    monkeypatch.setattr(fair, "fit_fold", lambda *args: (fit, {}))
    monkeypatch.setattr(fair.shape_feedback, "share_table", lambda *args: {})
    monkeypatch.setattr(fair.previous, "lineage_events", lambda *args: [])
    monkeypatch.setattr(fair.previous, "hold_start", lambda path: path)
    monkeypatch.setattr(fair, "tissue_domain", lambda grid: None)
    monkeypatch.setattr(fair, "fill_labels", lambda grid, *args: grid)
    replayed = []

    def replay(grid, schedule, fitted, shares, source, codes, symbols):
        assert grid[0] == source
        assert grid[1] <= schedule.frame_t0
        replayed.append(grid)
        return gold

    def template_train(study, embryo, active, onset, frames):
        return {t: arms.Prediction(active[t], {edge: 3.}, None) for t in frames}

    monkeypatch.setattr(fair.previous, "hold_read", replay)
    monkeypatch.setattr(fair.forecast, "frequency_frames", template_train)
    reductions = []
    original_reduce = fair.reduce_start

    def reduce(reads, frames, cells):
        assert all(t <= 6 for t in frames)
        reductions.append(frames)
        return original_reduce(reads, frames, cells)

    monkeypatch.setattr(fair, "reduce_start", reduce)
    scores, _, inputs, windows, _ = fair.score_fold(
        {"original": study, "d050": study}, blocks, target, mode, "common", {1: names})
    assert {row["arm"] for row in scores} == set(fair.ARMS)
    assert set(replayed) == {(e, t) for e in keys for t in expected}
    assert set(reductions) == {expected}
    assert {row["donor_input_frames"] for row in inputs} == {fair.frame_text(expected)}
    assert {row["anchor_template_frames"] for row in windows} == {fair.frame_text(expected)}
    assert {row["end_observation_frames"] for row in windows} == {"11;12;13;14"}
