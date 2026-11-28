"""3b-1 tests for conditional-flow migration."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from embryo4d.models.features import (
    CellAttrs,
    DivisionSamples,
    FrameState,
    MigrationSamples,
    TrainingSet,
    encode_frame,
    torch_frame_features,
)
from embryo4d.baselines.base import TrainTables
from embryo4d.models.migration import MigrationOperator, make_migration_batch
from embryo4d.models.networks import collate_frames


def _train(group: str, n_frames: int = 6) -> TrainingSet:
    keys = (
        ("AB", "P1", "EMS", "P2", "ABa", "ABp", "ABal", "ABar")
        if group == "C2"
        else ("ABa", "ABp", "EMS", "P2", "ABa.c0", "ABa.c1", "ABp.c0", "ABp.c1")
    )
    attrs = CellAttrs(
        keys,
        np.asarray([2] * 4 + [3] * 4, dtype=np.int64),
        np.asarray([np.nan] * 4 + [5.0] * 4),
        np.asarray([True] * 4 + [False] * 4),
    )
    rng = np.random.default_rng(7)
    frames = []
    frame_idx = []
    cell_idx = []
    delta = []
    for frame in range(n_frames):
        pos = rng.normal(size=(8, 3)) + frame * np.array([0.1, -0.04, 0.02])
        pos -= pos.mean(axis=0)
        frames.append(FrameState("syn", frame, float(frame), attrs, pos))
        if frame + 1 < n_frames:
            for cell in range(8):
                frame_idx.append(frame)
                cell_idx.append(cell)
                delta.append([0.1 + 0.01 * cell, -0.05, 0.02])
    delta_a = np.asarray(delta, dtype=np.float64)
    empty_i = np.empty(0, dtype=np.int64)
    empty_v = np.empty((0, 3), dtype=np.float64)
    return TrainingSet(
        "B2" if group == "C2" else "B1",
        "centered",
        ("syn",),
        tuple(frames),
        MigrationSamples(np.asarray(frame_idx), np.asarray(cell_idx), delta_a),
        DivisionSamples(empty_i, empty_i, empty_v, empty_v),
        np.asarray([20.0, 15.0, 12.0]),
        delta_a.std(axis=0, ddof=0),
    )


def test_m2_migration_01_batch_order_and_c_frame_tau() -> None:
    train = _train("A")
    batch = np.asarray([16, 0, 9, 1], dtype=np.int64)
    tf, extra, moving_rows, target, tau, z = make_migration_batch(
        train, batch, "A", 0.0, np.random.default_rng(11)
    )
    ordered = np.asarray([0, 1, 9, 16])
    expected = train.migration.delta[ordered]
    np.testing.assert_allclose(target.numpy(), expected, rtol=0.0, atol=1e-7)
    np.testing.assert_array_equal(moving_rows.numpy(), np.arange(4))
    expected_x = np.vstack([
        encode_frame(train.frames[0], "A", train.envelope_axes).x_rel[[0, 1]],
        encode_frame(train.frames[1], "A", train.envelope_axes).x_rel[[1]],
        encode_frame(train.frames[2], "A", train.envelope_axes).x_rel[[0]],
    ])
    np.testing.assert_allclose(tf.x_rel.numpy(), expected_x, atol=1e-6)
    assert extra.shape == (4, 4)
    assert tau.shape == (4,)
    assert z.shape == (4, 3)

    ctrain = _train("C2")
    ctf, cextra, crows, _, ctau, _ = make_migration_batch(
        ctrain, np.asarray([1, 0]), "C2", 0.0, np.random.default_rng(11)
    )
    assert ctf.nbr is not None and cextra.shape[1] == 5
    assert crows.shape == (16,)
    assert torch.all(ctau[:8] == ctau[0])
    assert torch.all(ctau[8:] == ctau[8])
    assert float(ctau[0]) != float(ctau[8])
    for group in ("A", "B1"):
        train = _train(group)
        _, _, _, _, tau, _ = make_migration_batch(
            train, np.asarray([0, 1, 2, 3]), group, 0.0, np.random.default_rng(11)
        )
        assert not torch.all(tau == tau[0])


def test_m2_migration_02_torch_features_match_numpy_features_off_origin() -> None:
    train = _train("C2")
    state = train.frames[0]
    pos = torch.as_tensor(state.pos + np.array([5.0, -3.0, 2.0]), dtype=torch.float32)
    got = torch_frame_features(state.attrs, state.t_min, pos, "C2", train.envelope_axes)
    want = collate_frames([encode_frame(state, "C2", train.envelope_axes, pos=pos.numpy())])
    for name in ("x_rel", "scalars", "b2_root", "b2_letters", "b2_special", "nbr"):
        torch.testing.assert_close(getattr(got, name), getattr(want, name), rtol=0.0, atol=1e-6)


def test_m2_migration_03_mean_path_still_consumes_z() -> None:
    class ZeroNet(torch.nn.Module):
        def forward(self, tf, extra):
            return torch.zeros((tf.x_rel.shape[0], 3), dtype=torch.float32)

    train = _train("A")
    op = MigrationOperator("A")
    op.net = ZeroNet()
    op.sigma_z = train.sigma_z.copy()
    feat = encode_frame(train.frames[0], "A", train.envelope_axes)
    a_gen = torch.Generator().manual_seed(12)
    b_gen = torch.Generator().manual_seed(12)
    np.testing.assert_array_equal(op.sample(feat, np.arange(8), a_gen, z_scale=0.0), np.zeros((8, 3)))
    assert not np.array_equal(op.sample(feat, np.arange(8), b_gen, z_scale=1.0), np.zeros((8, 3)))
    torch.testing.assert_close(a_gen.get_state(), b_gen.get_state())


def test_m2_migration_04_fit_is_deterministic_and_checks_is_moving() -> None:
    train = _train("A")
    a = MigrationOperator("A", hidden=8)
    b = MigrationOperator("A", hidden=8)
    assert a.fit(train, 0.0, 2, seed=19) == b.fit(train, 0.0, 2, seed=19)
    assert a.net is not None and b.net is not None
    for key, value in a.net.state_dict().items():
        torch.testing.assert_close(value, b.net.state_dict()[key], rtol=0.0, atol=0.0)
    bad = dataclasses.replace(
        train,
        migration=MigrationSamples(
            train.migration.frame_idx[:-1],
            train.migration.cell_idx[:-1],
            train.migration.delta[:-1],
        ),
    )
    with pytest.raises(ValueError, match="syn frame"):
        MigrationOperator("A", hidden=8).fit(bad, 0.0, 1, seed=19)


def _sixteen_cell_state(group: str) -> FrameState:
    if group == "C2":
        keys = (
            "AB", "P1", "EMS", "P2", "MS", "C", "D", "P3",
            "P4", "E", "ABa", "ABp", "ABaa", "ABap", "ABpa", "ABpp",
        )
    else:
        keys = tuple(f"cell{i}" for i in range(16))
    rng = np.random.default_rng(17)
    pos = rng.normal(size=(16, 3))
    pos -= pos.mean(axis=0)
    attrs = CellAttrs(
        keys,
        np.zeros(16, dtype=np.int64),
        np.zeros(16, dtype=np.float64),
        np.ones(16, dtype=bool),
    )
    return FrameState("syn", 0, 0.0, attrs, pos)


@pytest.mark.parametrize("group", ["A", "C2"])
def test_m2_migration_05_synthetic_constant_velocity_mean_and_variance(group: str) -> None:
    state = _sixteen_cell_state(group)
    feats = encode_frame(state, group, np.asarray([10.0, 11.0, 12.0]))
    mean = np.asarray([0.2, -0.1, 0.05], dtype=np.float64)
    sigma = np.asarray([0.4, 0.3, 0.2], dtype=np.float64)

    class ConstantVelocity(torch.nn.Module):
        def forward(self, tf, extra):
            return torch.as_tensor(mean / sigma, dtype=torch.float32).expand(tf.x_rel.shape[0], -1)

    op = MigrationOperator(group, hidden=8)
    op.net = ConstantVelocity()
    op.sigma_z = sigma
    samples = np.stack(
        [op.sample(feats, np.arange(16), torch.Generator().manual_seed(seed)) for seed in range(512)],
        axis=0,
    )
    np.testing.assert_allclose(samples.mean(axis=(0, 1)), mean, atol=0.08)
    np.testing.assert_allclose(samples.std(axis=(0, 1), ddof=0), sigma, atol=0.08)


def test_m2_migration_06_sigma_z_is_population_std_of_training_rows() -> None:
    train = _train("A")
    op = MigrationOperator("A", hidden=8)
    op.fit(train, 0.0, 1, seed=13)
    np.testing.assert_array_equal(op.sigma_z, train.migration.delta.std(axis=0, ddof=0))
    assert not np.array_equal(op.sigma_z, train.migration.delta.std(axis=0, ddof=1))


@pytest.mark.parametrize("group", ["A", "C2"])
def test_m2_migration_07_synthetic_ou_response_is_in_range(group: str) -> None:
    state = _sixteen_cell_state(group)
    envelope_axes = np.asarray([10.0, 11.0, 12.0])
    beta = np.asarray([-0.0426, -0.0456, -0.0235], dtype=np.float64)
    sigma = np.ones(3, dtype=np.float64)

    class OUNet(torch.nn.Module):
        def forward(self, tf, extra):
            out = torch.zeros((tf.x_rel.shape[0], 3), dtype=torch.float32)
            return out + tf.x_rel * torch.as_tensor(beta, dtype=torch.float32)

    op = MigrationOperator(group, hidden=8)
    op.net = OUNet()
    op.sigma_z = sigma
    moving = np.arange(16, dtype=np.int64)
    slope = np.zeros(3, dtype=np.float64)
    for direction in range(3):
        plus = state.pos.copy()
        minus = state.pos.copy()
        plus[0, direction] += 1.0
        minus[0, direction] -= 1.0
        plus_value = op.sample(
            encode_frame(state, group, envelope_axes, pos=plus), moving,
            torch.Generator().manual_seed(5), z_scale=0.0,
        )[0]
        minus_value = op.sample(
            encode_frame(state, group, envelope_axes, pos=minus), moving,
            torch.Generator().manual_seed(5), z_scale=0.0,
        )[0]
        slope[direction] = (plus_value[direction] - minus_value[direction]) / 2.0
    assert np.all(slope >= np.minimum(0.6 * beta, 1.4 * beta))
    assert np.all(slope <= np.maximum(0.6 * beta, 1.4 * beta))


def test_m2_migration_08_euler_uses_tau_i_equal_i_over_eight() -> None:
    train = _train("A")
    feats = encode_frame(train.frames[0], "A", train.envelope_axes)

    class TauNet(torch.nn.Module):
        def forward(self, tf, extra):
            return extra[:, 3:4].expand(-1, 3)

    op = MigrationOperator("A", hidden=8)
    op.net = TauNet()
    op.sigma_z = np.ones(3, dtype=np.float64)
    got = op.sample(feats, np.arange(8), torch.Generator().manual_seed(3), z_scale=0.0)
    np.testing.assert_allclose(got, np.full((8, 3), 0.4375), rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("group", ["A", "C2"])
def test_m2_migration_09_targets_ignore_input_noise_and_keep_row_alignment(group: str) -> None:
    train = _train(group)
    batch = np.asarray([17, 1, 9, 25, 3], dtype=np.int64) if group != "C2" else np.asarray([3, 1, 4], dtype=np.int64)
    zero = make_migration_batch(train, batch, group, 0.0, np.random.default_rng(22))
    noisy = make_migration_batch(train, batch, group, 2.0, np.random.default_rng(22))
    torch.testing.assert_close(zero[3], noisy[3], rtol=0.0, atol=0.0)
    if group != "C2":
        ordered = batch[np.lexsort((batch, train.migration.frame_idx[batch]))]
        np.testing.assert_array_equal(zero[2].numpy(), np.arange(len(batch)))
        np.testing.assert_allclose(zero[3].numpy(), train.migration.delta[ordered])


def _finetune_division_stub() -> SimpleNamespace:
    return SimpleNamespace(net=torch.nn.Linear(1, 1), group="A")


def test_m2_migration_10_finetune_optimizer_freezes_division_and_updates_migration(monkeypatch) -> None:
    import embryo4d.models.migration as migration_module

    train = _train("A", n_frames=5)
    operator = MigrationOperator("A", hidden=8)
    operator.fit(train, 0.0, 1, seed=41)
    assert operator.net is not None
    before = {key: value.detach().clone() for key, value in operator.net.state_dict().items()}
    division = _finetune_division_stub()
    real_adamw = migration_module.AdamW
    captured: dict[str, set[int]] = {}

    def recording_adamw(parameters, *args, **kwargs):
        params = list(parameters)
        captured["ids"] = {id(parameter) for parameter in params}
        return real_adamw(params, *args, **kwargs)

    monkeypatch.setattr(migration_module, "AdamW", recording_adamw)
    result = operator.finetune(train_tables=TrainTables(
        trajectories=pd.DataFrame(), cells=pd.DataFrame(), events=pd.DataFrame(), last_frames={"syn": 7}, mode="B1"
    ), train=train, division_op=division, steps=8, n_start=1, seed=43)
    assert captured["ids"] == {id(parameter) for parameter in operator.net.parameters()}
    assert all(not parameter.requires_grad for parameter in division.net.parameters())
    assert any(not torch.equal(before[key], value) for key, value in operator.net.state_dict().items())
    assert result["losses"][-1] < result["losses"][0]


def test_m2_migration_11_finetune_same_seed_is_bitwise_reproducible() -> None:
    train = _train("A", n_frames=8)
    a = MigrationOperator("A", hidden=8)
    b = MigrationOperator("A", hidden=8)
    a.fit(train, 0.0, 1, seed=47)
    b.fit(train, 0.0, 1, seed=47)
    division_a = _finetune_division_stub()
    division_b = _finetune_division_stub()
    tables = TrainTables(trajectories=pd.DataFrame(), cells=pd.DataFrame(), events=pd.DataFrame(), last_frames={"syn": 7}, mode="B1")
    result_a = a.finetune(tables, train, division_a, steps=2, n_start=1, seed=53)
    torch.manual_seed(987654)
    np.random.seed(987654)
    result_b = b.finetune(tables, train, division_b, steps=2, n_start=1, seed=53)
    assert result_a["losses"] == result_b["losses"]
    assert a.net is not None and b.net is not None
    for key, value in a.net.state_dict().items():
        torch.testing.assert_close(value, b.net.state_dict()[key], rtol=0.0, atol=0.0)


def _late_division_fixture() -> tuple[TrainTables, TrainingSet]:
    keys0 = ("AB", "P1")
    keys1 = ("ABa", "ABp", "P1")
    attrs0 = CellAttrs(keys0, np.zeros(2, dtype=np.int64), np.zeros(2), np.ones(2, dtype=bool))
    attrs1 = CellAttrs(keys1, np.zeros(3, dtype=np.int64), np.zeros(3), np.ones(3, dtype=bool))
    frames = (
        FrameState("syn", 0, 0.0, attrs0, np.zeros((2, 3))),
        FrameState("syn", 1, 1.39, attrs1, np.asarray([[1000.0, 1000.0, 1000.0], [-1000.0, -1000.0, -1000.0], [0.0, 0.0, 0.0]])),
        FrameState("syn", 2, 2.78, attrs1, np.zeros((3, 3))),
        FrameState("syn", 3, 4.17, attrs1, np.zeros((3, 3))),
        FrameState("syn", 4, 5.56, attrs1, np.zeros((3, 3))),
    )
    empty_i = np.empty(0, dtype=np.int64)
    train = TrainingSet(
        "B2", "centered", ("syn",), frames,
        MigrationSamples(np.asarray([0, 0, 1, 1, 2, 2, 3, 3]), np.asarray([0, 1, 2, 2, 2, 2, 2, 2]), np.zeros((8, 3))),
        DivisionSamples(np.asarray([0]), np.asarray([0]), np.zeros((1, 3)), np.zeros((1, 3))),
        np.ones(3), np.ones(3),
    )
    events = pd.DataFrame([{
        "embryo": "syn", "mother": "AB", "daughter_1": "ABa", "daughter_2": "ABp",
        "mother_end_frame": 0, "birth_frame": 1, "t_div_min": 1.39,
        "late_unconfirmed_2f": True,
    }])
    tables = TrainTables(
        trajectories=pd.DataFrame(), cells=pd.DataFrame(), events=events,
        last_frames={"syn": 4}, mode="B2",
    )
    return tables, train


def test_m2_migration_12_late_unconfirmed_daughters_do_not_leak_true_positions() -> None:
    tables, train = _late_division_fixture()

    class ZeroMigration(torch.nn.Module):
        def forward(self, tf, extra):
            return torch.zeros((tf.x_rel.shape[0], 3), dtype=torch.float32)

    class SafeDivision:
        group = "B2"
        net = torch.nn.Linear(1, 1)

        def sample(self, feats, mother_idx, mother_pos, generator):
            return mother_pos + 0.1, mother_pos - 0.1

    operator = MigrationOperator("B2", hidden=8)
    operator.net = ZeroMigration()
    operator.sigma_z = np.ones(3, dtype=np.float64)
    _, generated = operator._rollout_window(train, tables, ("syn", 0), SafeDivision(), torch.Generator().manual_seed(3))
    assert all(np.all(np.abs(state.pos) < 10.0) for state in generated)
