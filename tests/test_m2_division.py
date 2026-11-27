"""T4 tests for the M2 division likelihood and operator."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from embryo4d.baselines.l2 import a3_func, sample_vmf_3d
from embryo4d.models.division import (
    DivisionNet,
    DivisionOperator,
    DivisionParams,
    division_batches,
    division_log_prob,
    division_targets,
    make_division_batch,
    sample_vmf,
    symmetric_vmf_log_prob,
    vmf_log_normalizer,
)
from embryo4d.models.features import (
    CellAttrs,
    DivisionSamples,
    FrameState,
    GROUPS,
    MigrationSamples,
    TrainingSet,
    encode_frame,
)


def _synthetic_train(group: str, d: int, seed: int = 0) -> tuple[TrainingSet, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    positions = [rng.normal(0.0, 5.0, size=(8, 3)) for _ in range(d)]
    delta = np.array([0.3, -0.2, 0.1]) + 0.2 * rng.normal(size=(d, 3))
    log_s = np.log(4.0) + 0.1 * rng.normal(size=d)
    u0 = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    units = sample_vmf_3d(u0, 10.0, rng, size=d)
    if group == "A":
        units = units * np.where(rng.random(d) < 0.5, -1.0, 1.0)[:, None]
    frames: list[FrameState] = []
    first: list[np.ndarray] = []
    second: list[np.ndarray] = []
    for f, (raw, off, ls, unit) in enumerate(zip(positions, delta, log_s, units)):
        order = np.lexsort((raw[:, 2], raw[:, 1], raw[:, 0]))
        pos = raw[order]
        if group in ("A", "C1"):
            keys = ("ABa", "ABp", "EMS", "P2", "ABa.c0", "ABa.c1", "ABp.c0", "ABp.c1")
        else:
            keys = ("ABa", "ABp", "EMS", "P2", "ABal", "ABar", "ABpl", "ABpr")
        attrs = CellAttrs(
            keys,
            np.array([2] * 4 + [3] * 4, dtype=np.int64),
            np.array([np.nan] * 4 + [5.0] * 4),
            np.array([True] * 4 + [False] * 4),
        )
        frames.append(FrameState("syn", f, 10.0, attrs, pos))
        midpoint = pos[0] + off
        distance = np.exp(ls)
        first.append(midpoint - distance / 2.0 * unit)
        second.append(midpoint + distance / 2.0 * unit)
    mode = GROUPS[group].mode
    train = TrainingSet(
        mode=mode,
        frame_name="centered",
        embryos=("syn",),
        frames=tuple(frames),
        migration=MigrationSamples(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty((0, 3))),
        division=DivisionSamples(np.arange(d), np.zeros(d, dtype=np.int64), np.asarray(first), np.asarray(second)),
        envelope_axes=np.array([20.0, 15.0, 12.0]),
        sigma_z=np.ones(3),
    )
    return train, np.asarray(first), np.asarray(second)


def test_m2_division_01_vmf_normalizer_is_stable() -> None:
    values = torch.tensor([1e-3, 0.1, 1.0, 10.0, 100.0], dtype=torch.float64)
    expected = torch.log(values / (4.0 * math.pi * torch.sinh(values)))
    torch.testing.assert_close(vmf_log_normalizer(values), expected, atol=1e-10, rtol=0.0)
    mu = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    u = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64)
    val = symmetric_vmf_log_prob(u, mu, torch.tensor([1e4], dtype=torch.float64))
    assert torch.isfinite(val).all()


def test_m2_division_02_vmf_sampling() -> None:
    mu = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    for kappa in (0.5, 5.0, 50.0):
        generator = torch.Generator().manual_seed(0)
        samples = sample_vmf(mu.repeat(20000, 1), torch.full((20000,), kappa, dtype=torch.float64), generator)
        mean = samples.mean(dim=0)
        assert abs(float(mean.norm()) - a3_func(kappa)) <= 0.01
        if kappa == 50.0:
            assert float((mean / mean.norm() * mu[0]).sum()) > 0.99


def test_m2_division_03_symmetric_likelihood_ignores_sister_order() -> None:
    mother = torch.zeros(3, 3)
    d_first = torch.tensor([[1.0, 0, 0], [0, 1, 0], [0, 0, 1]])
    d_second = -d_first
    delta, log_s, u = division_targets(mother, d_first, d_second)
    params = DivisionParams(torch.zeros(3, 3), torch.zeros(3, 3), torch.zeros(3), torch.zeros(3), torch.tensor([[1.0, 0, 0]]).repeat(3, 1), torch.full((3,), 5.0))
    for group in ("A", "B1", "C1"):
        a = division_log_prob(params, delta, log_s, u, symmetric=GROUPS[group].symmetric)
        delta2, log_s2, u2 = division_targets(mother, d_second, d_first)
        b = division_log_prob(params, delta2, log_s2, u2, symmetric=True)
        assert torch.equal(a, b)


def test_m2_division_04_directed_likelihood_penalizes_reversal() -> None:
    mother = torch.zeros(1, 3)
    d_first = torch.tensor([[0.0, -1.0, 0.0]])
    d_second = torch.tensor([[0.0, 1.0, 0.0]])
    delta, log_s, u = division_targets(mother, d_first, d_second)
    params = DivisionParams(torch.zeros(1, 3), torch.zeros(1, 3), torch.zeros(1), torch.zeros(1), torch.tensor([[0.0, 1.0, 0.0]]), torch.tensor([5.0]))
    forward = division_log_prob(params, delta, log_s, u, symmetric=False)
    _, _, reverse_u = division_targets(mother, d_second, d_first)
    reverse = division_log_prob(params, delta, log_s, reverse_u, symmetric=False)
    assert float(forward) > float(reverse)


def test_m2_division_05_synthetic_data_learns_parameters() -> None:
    for group in ("A", "B2"):
        train, _, _ = _synthetic_train(group, 512)
        op = DivisionOperator(group)
        op.fit(train, 0.0, 500, seed=0, batch_size=256)
        assert op.net is not None
        states = [encode_frame(s, group, train.envelope_axes) for s in train.frames]
        tf, mother_rows, _, _, _ = make_division_batch(train, np.arange(512), group, 0.0, np.random.default_rng(0))
        with torch.no_grad():
            params = op.net(tf, mother_rows)
        assert float((params.delta_mu.mean(dim=0) - torch.tensor([0.3, -0.2, 0.1])).abs().max()) <= 0.05
        assert torch.all((torch.exp(0.5 * params.delta_logvar).mean(dim=0) >= 0.15) & (torch.exp(0.5 * params.delta_logvar).mean(dim=0) <= 0.25))
        assert abs(float(params.logs_mu.mean()) - math.log(4.0)) <= 0.03
        assert 5.0 <= float(params.kappa.median()) <= 20.0
        u0 = torch.tensor([1.0, 1.0, 0.0]) / math.sqrt(2.0)
        alignment = (params.mu * u0).sum(dim=-1)
        if group == "A":
            assert float(alignment.abs().mean()) > 0.98
        else:
            assert float(alignment.mean()) > 0.98


def test_m2_division_06_batch_targets_are_unnoised_and_aligned() -> None:
    train, _, _ = _synthetic_train("A", 16)
    idx = np.array([9, 2, 14, 5, 0, 11, 7, 3])
    for group in ("A", "C1"):
        a = make_division_batch(train, idx, group, 0.0, np.random.default_rng(1))
        b = make_division_batch(train, idx, group, 5.0, np.random.default_rng(1))
        torch.testing.assert_close(a[2], b[2], rtol=0, atol=0)
        torch.testing.assert_close(a[3], b[3], rtol=0, atol=0)
        torch.testing.assert_close(a[4], b[4], rtol=0, atol=0)
        assert not torch.equal(a[0].x_rel, b[0].x_rel)
        ordered = np.sort(idx)
        expected = division_targets(
            torch.as_tensor([train.frames[i].pos[0] for i in ordered], dtype=torch.float32),
            torch.as_tensor(train.division.d_first[ordered], dtype=torch.float32),
            torch.as_tensor(train.division.d_second[ordered], dtype=torch.float32),
        )
        for actual, want in zip(a[2:5], expected):
            torch.testing.assert_close(actual, want, rtol=0, atol=0)
    many, _, _ = _synthetic_train("A", 900)
    batches = division_batches(many, 256, np.random.default_rng(2))
    order = np.concatenate(batches)
    np.testing.assert_array_equal(np.sort(order), np.arange(900))
    assert all(len(b) == 256 for b in batches[:-1])


def test_m2_division_07_training_is_reproducible() -> None:
    for group in ("A", "C2"):
        train, _, _ = _synthetic_train(group, 64)
        a = DivisionOperator(group)
        b = DivisionOperator(group)
        la = a.fit(train, 0.0, 2, seed=3)
        lb = b.fit(train, 0.0, 2, seed=3)
        assert la == lb
        assert a.net is not None and b.net is not None
        for key, value in a.net.state_dict().items():
            torch.testing.assert_close(value, b.net.state_dict()[key], rtol=0, atol=0)


def test_m2_division_08_sampling_is_reproducible_and_separated() -> None:
    for group in ("A", "B2"):
        train, _, _ = _synthetic_train(group, 64)
        op = DivisionOperator(group)
        op.fit(train, 0.0, 2, seed=3)
        state = train.frames[0]
        feat = encode_frame(state, group, train.envelope_axes)
        pos = state.pos[[0]]
        a = op.sample(feat, np.array([0]), pos, torch.Generator().manual_seed(5))
        b = op.sample(feat, np.array([0]), pos, torch.Generator().manual_seed(5))
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        assert a[0].shape == (1, 3)
        assert float(np.linalg.norm(a[1] - a[0])) > 0.0
