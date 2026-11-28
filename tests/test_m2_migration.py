"""3b-1 tests for conditional-flow migration."""

from __future__ import annotations

import dataclasses

import numpy as np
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
