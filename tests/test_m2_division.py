"""T4 tests for the M2 division likelihood and operator."""

from __future__ import annotations

import dataclasses
import importlib.util
import math
from pathlib import Path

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
    division_log_prob_parts,
    division_targets,
    make_division_batch,
    sample_vmf,
    symmetric_vmf_log_prob,
    vmf_log_normalizer,
)
from embryo4d.models.features import (
    CellAttrs,
    DivisionSamples,
    FrameFeatures,
    FrameState,
    GROUPS,
    MigrationSamples,
    TrainingSet,
    encode_frame,
)


_SCRIPT_SPEC = importlib.util.spec_from_file_location(
    "run_m2_division_check", Path(__file__).resolve().parents[1] / "scripts" / "run_m2_division_check.py"
)
assert _SCRIPT_SPEC is not None and _SCRIPT_SPEC.loader is not None
_SCRIPT_MODULE = importlib.util.module_from_spec(_SCRIPT_SPEC)
_SCRIPT_SPEC.loader.exec_module(_SCRIPT_MODULE)
_sample_reference_r = _SCRIPT_MODULE._sample_reference_r
_mean_log_prob_parts = _SCRIPT_MODULE._mean_log_prob_parts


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
        if GROUPS[group].mode == "B1":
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


def _multi_division_train() -> TrainingSet:
    """Four synthetic frames, two of them with two divisions at different mother rows."""
    base, _, _ = _synthetic_train("A", 4)
    rng = np.random.default_rng(11)
    division = DivisionSamples(
        np.array([0, 0, 1, 2, 2, 3]),
        np.array([0, 3, 5, 1, 6, 2]),
        rng.normal(size=(6, 3)),
        rng.normal(size=(6, 3)),
    )
    return dataclasses.replace(base, division=division)


def _check_batch_alignment(train: TrainingSet, idx: np.ndarray, group: str, batch) -> None:
    """sigma = 0 batch: feature rows and targets match the sorted samples, via independent formulas."""
    tf, rows, delta, log_s, u = batch
    ordered = np.sort(idx)
    mother = np.stack([train.frames[int(train.division.frame_idx[s])].pos[int(train.division.mother_idx[s])] for s in ordered])
    d1 = train.division.d_first[ordered]
    d2 = train.division.d_second[ordered]
    vec = d2 - d1
    dist = np.linalg.norm(vec, axis=1)
    np.testing.assert_allclose(delta.numpy(), 0.5 * (d1 + d2) - mother, rtol=0, atol=1e-5)
    np.testing.assert_allclose(log_s.numpy(), np.log(dist), rtol=0, atol=1e-5)
    np.testing.assert_allclose(u.numpy(), vec / dist[:, None], rtol=0, atol=1e-5)
    for r, s in enumerate(ordered):
        state = train.frames[int(train.division.frame_idx[s])]
        want = (state.pos - state.pos.mean(axis=0))[int(train.division.mother_idx[s])]
        np.testing.assert_array_equal(tf.x_rel[rows[r]].numpy(), want.astype(np.float32))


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
    for group in ("A", "B1", "C1"):
        train, _, _ = _synthetic_train(group, 8)
        idx = np.arange(8)
        tf, mother_rows, delta, log_s, u = make_division_batch(train, idx, group, 0.0, np.random.default_rng(0))
        torch.manual_seed(0)
        net = DivisionNet(group)
        with torch.no_grad():
            params = net(tf, mother_rows)
        mother = torch.as_tensor(np.stack([train.frames[i].pos[0] for i in idx]), dtype=torch.float32)
        d1 = torch.as_tensor(train.division.d_first[idx], dtype=torch.float32)
        d2 = torch.as_tensor(train.division.d_second[idx], dtype=torch.float32)
        delta2, log_s2, u2 = division_targets(mother, d2, d1)
        assert torch.equal(delta2, delta) and torch.equal(log_s2, log_s) and torch.equal(u2, -u)
        assert GROUPS[group].symmetric
        a = division_log_prob(params, delta, log_s, u, symmetric=GROUPS[group].symmetric)
        b = division_log_prob(params, delta2, log_s2, u2, symmetric=GROUPS[group].symmetric)
        assert torch.equal(a, b)


def test_m2_division_04_directed_likelihood_penalizes_reversal() -> None:
    mother = torch.zeros(1, 3)
    d_first = torch.tensor([[0.0, -1.0, 0.0]])
    d_second = torch.tensor([[0.0, 1.0, 0.0]])
    delta, log_s, u = division_targets(mother, d_first, d_second)
    _, _, reverse_u = division_targets(mother, d_second, d_first)
    params = DivisionParams(torch.zeros(1, 3), torch.zeros(1, 3), torch.zeros(1), torch.zeros(1), torch.tensor([[0.0, 1.0, 0.0]]), torch.tensor([5.0]))
    for group in ("B2", "C2"):
        forward = division_log_prob(params, delta, log_s, u, symmetric=GROUPS[group].symmetric)
        reverse = division_log_prob(params, delta, log_s, reverse_u, symmetric=GROUPS[group].symmetric)
        assert float(forward) > float(reverse), group


def test_m2_division_05_synthetic_data_learns_parameters() -> None:
    for group in ("A", "B2"):
        train, _, _ = _synthetic_train(group, 512)
        op = DivisionOperator(group)
        op.fit(train, 0.0, 500, seed=0, batch_size=256)
        assert op.net is not None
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
        _check_batch_alignment(train, idx, group, a)
    multi = _multi_division_train()
    midx = np.array([4, 1, 5, 0, 3, 2])
    for group in ("A", "C1"):
        _check_batch_alignment(multi, midx, group, make_division_batch(multi, midx, group, 0.0, np.random.default_rng(1)))
    rep = TrainingSet(
        mode="B1",
        frame_name="centered",
        embryos=("syn",),
        frames=(),
        migration=MigrationSamples(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty((0, 3))),
        division=DivisionSamples(np.repeat(np.arange(300), 3), np.zeros(900, dtype=np.int64), np.zeros((900, 3)), np.zeros((900, 3))),
        envelope_axes=np.ones(3),
        sigma_z=np.ones(3),
    )
    batches = division_batches(rep, 256, np.random.default_rng(2))
    order = np.concatenate(batches)
    np.testing.assert_array_equal(np.sort(order), np.arange(900))
    assert all(len(b) == 256 for b in batches[:-1])
    fseq = rep.division.frame_idx[order]
    assert int(np.sum(fseq[1:] != fseq[:-1])) == 299
    spans: dict[int, set[int]] = {}
    for bi, b in enumerate(batches):
        for f in rep.division.frame_idx[b]:
            spans.setdefault(int(f), set()).add(bi)
    assert max(len(v) for v in spans.values()) <= 2
    assert not np.array_equal(order, np.arange(900))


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


def test_m2_division_09_sampling_matches_params() -> None:
    n = 20000
    delta_mu = torch.tensor([[0.3, -0.2, 0.1]], dtype=torch.float64)
    delta_logvar = torch.full((1, 3), math.log(0.04), dtype=torch.float64)
    logs_mu = torch.tensor([math.log(4.0)], dtype=torch.float64)
    logs_logvar = torch.tensor([math.log(0.01)], dtype=torch.float64)
    mu = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64)
    kappa = torch.tensor([20.0], dtype=torch.float64)
    params = DivisionParams(delta_mu, delta_logvar, logs_mu, logs_logvar, mu, kappa)

    class StubNet(torch.nn.Module):
        def __init__(self, fixed: DivisionParams) -> None:
            super().__init__()
            self.fixed = fixed

        def forward(self, tf, mother_rows) -> DivisionParams:
            count = int(mother_rows.numel())
            return DivisionParams(
                self.fixed.delta_mu.expand(count, -1),
                self.fixed.delta_logvar.expand(count, -1),
                self.fixed.logs_mu.expand(count),
                self.fixed.logs_logvar.expand(count),
                self.fixed.mu.expand(count, -1),
                self.fixed.kappa.expand(count),
            )

    def virtual_features(group: str) -> FrameFeatures:
        if group == "B1":
            return FrameFeatures(
                np.zeros((1, 3)), np.zeros((1, 5)), np.array([0]), None, None, None, None
            )
        return FrameFeatures(
            np.zeros((1, 3)),
            np.zeros((1, 4)),
            None,
            np.array([0]),
            np.full((1, 10), -1),
            np.array([-1]),
            None,
        )

    mother_idx = np.zeros(n, dtype=np.int64)
    for group in ("B2", "B1"):
        op = DivisionOperator(group)
        op.net = StubNet(params)
        features = virtual_features(group)
        outputs = []
        for mother in (np.array([1.0, 2.0, 3.0]), np.array([-4.0, 5.0, 6.0])):
            first, second = op.sample(
                features,
                mother_idx,
                np.repeat(mother[None, :], n, axis=0),
                torch.Generator().manual_seed(123),
            )
            delta_hat = 0.5 * (first + second) - mother
            spacing = np.linalg.norm(second - first, axis=1)
            direction = (second - first) / spacing[:, None]
            outputs.append((delta_hat, np.log(spacing), direction))

        delta_hat, log_spacing, direction = outputs[0]
        np.testing.assert_allclose(delta_hat, outputs[1][0], rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(
            delta_hat.mean(axis=0), [0.3, -0.2, 0.1], rtol=0.0, atol=4.0 * 0.2 / math.sqrt(n)
        )
        np.testing.assert_allclose(delta_hat.var(axis=0), 0.04, rtol=0.05, atol=0.0)
        np.testing.assert_allclose(log_spacing.mean(), math.log(4.0), rtol=0.0, atol=4.0 * 0.1 / math.sqrt(n))
        np.testing.assert_allclose(log_spacing.var(), 0.01, rtol=0.05, atol=0.0)
        alignment = direction @ np.array([0.0, 1.0, 0.0])
        if GROUPS[group].symmetric:
            assert abs(float(alignment.mean())) < 0.03
            np.testing.assert_allclose(np.abs(alignment).mean(), a3_func(20.0), rtol=0.0, atol=0.01)
        else:
            np.testing.assert_allclose(alignment.mean(), a3_func(20.0), rtol=0.0, atol=0.01)


def test_m2_division_14_sampling_diagnostics_preserve_random_draws() -> None:
    params = DivisionParams(
        torch.tensor([[0.3, -0.2, 0.1]], dtype=torch.float64),
        torch.log(torch.full((1, 3), 0.04, dtype=torch.float64)),
        torch.tensor([math.log(4.0)], dtype=torch.float64),
        torch.log(torch.full((1,), 0.01, dtype=torch.float64)),
        torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64),
        torch.tensor([20.0], dtype=torch.float64),
    )

    class StubNet(torch.nn.Module):
        def forward(self, tf, mother_rows) -> DivisionParams:
            count = int(mother_rows.numel())
            values = (
                params.delta_mu,
                params.delta_logvar,
                params.logs_mu,
                params.logs_logvar,
                params.mu,
                params.kappa,
            )
            return DivisionParams(*(x.expand(count, *x.shape[1:]) for x in values))

    op = DivisionOperator("B2")
    op.net = StubNet()
    features = FrameFeatures(
        np.zeros((4, 3)), np.zeros((4, 4)), None, np.zeros(4, dtype=np.int64),
        np.full((4, 10), -1, dtype=np.int64), np.full(4, -1, dtype=np.int64), None,
    )
    mother_idx = np.arange(4, dtype=np.int64)
    mother_pos = np.zeros((4, 3), dtype=np.float64)
    seed = 123
    states = []
    outputs = []
    for kwargs in ({}, {"mean": True}, {"delta_noise_mask": np.array([False, True, False, True])}):
        generator = torch.Generator().manual_seed(seed)
        outputs.append(op.sample(features, mother_idx, mother_pos, generator, **kwargs))
        states.append(generator.get_state())
    torch.testing.assert_close(states[0], states[1])
    torch.testing.assert_close(states[0], states[2])
    expected_first = params.delta_mu.numpy() - 0.5 * np.exp(params.logs_mu.numpy())[:, None] * params.mu.numpy()
    expected_second = params.delta_mu.numpy() + 0.5 * np.exp(params.logs_mu.numpy())[:, None] * params.mu.numpy()
    np.testing.assert_allclose(outputs[1][0], expected_first.repeat(4, axis=0))
    np.testing.assert_allclose(outputs[1][1], expected_second.repeat(4, axis=0))
    masked_mid = 0.5 * (outputs[2][0] + outputs[2][1])
    np.testing.assert_allclose(masked_mid[[0, 2]], np.repeat(params.delta_mu.numpy(), 2, axis=0))
    assert not np.array_equal(masked_mid[[1, 3]], np.repeat(params.delta_mu.numpy(), 2, axis=0))

    reference_generator = torch.Generator().manual_seed(seed)
    eps_delta = torch.randn((4, 3), dtype=torch.float64, generator=reference_generator)
    eps_s = torch.randn(4, dtype=torch.float64, generator=reference_generator)
    direction = sample_vmf(params.mu.expand(4, -1), params.kappa.expand(4), reference_generator)
    delta = params.delta_mu.expand(4, -1) + torch.exp(0.5 * params.delta_logvar.expand(4, -1)) * eps_delta
    spacing = torch.exp(params.logs_mu.expand(4) + torch.exp(0.5 * params.logs_logvar.expand(4)) * eps_s)
    expected_first = torch.as_tensor(mother_pos) + delta - 0.5 * spacing[:, None] * direction
    expected_second = torch.as_tensor(mother_pos) + delta + 0.5 * spacing[:, None] * direction
    np.testing.assert_array_equal(outputs[0][0], expected_first.numpy())
    np.testing.assert_array_equal(outputs[0][1], expected_second.numpy())


def test_m2_division_10_log_prob_parts() -> None:
    torch.manual_seed(17)
    params = DivisionParams(
        torch.randn(7, 3),
        torch.randn(7, 3).clamp(-2.0, 2.0),
        torch.randn(7),
        torch.randn(7).clamp(-2.0, 2.0),
        torch.nn.functional.normalize(torch.randn(7, 3), dim=-1),
        torch.rand(7) * 8.0 + 0.2,
    )
    delta = torch.randn(7, 3)
    log_s = torch.randn(7)
    u = torch.nn.functional.normalize(torch.randn(7, 3), dim=-1)
    for symmetric in (False, True):
        parts = division_log_prob_parts(params, delta, log_s, u, symmetric=symmetric)
        assert set(parts) == {"delta", "log_s", "u", "total"}
        torch.testing.assert_close(
            parts["total"], division_log_prob(params, delta, log_s, u, symmetric=symmetric), atol=1e-6, rtol=0.0
        )
        expected_delta = -0.5 * (
            math.log(2.0 * math.pi)
            + params.delta_logvar
            + (delta - params.delta_mu) ** 2 / torch.exp(params.delta_logvar)
        ).sum(dim=-1)
        expected_log_s = -0.5 * (
            math.log(2.0 * math.pi)
            + params.logs_logvar
            + (log_s - params.logs_mu) ** 2 / torch.exp(params.logs_logvar)
        )
        torch.testing.assert_close(parts["delta"], expected_delta, atol=1e-6, rtol=0.0)
        torch.testing.assert_close(parts["log_s"], expected_log_s, atol=1e-6, rtol=0.0)
        directed = vmf_log_normalizer(params.kappa) + params.kappa * (params.mu * u).sum(dim=-1)
        if symmetric:
            reverse = vmf_log_normalizer(params.kappa) + params.kappa * (params.mu * -u).sum(dim=-1)
            expected_u = torch.logsumexp(torch.stack([directed, reverse], dim=-1), dim=-1) - math.log(2.0)
        else:
            expected_u = directed
        torch.testing.assert_close(parts["u"], expected_u, atol=1e-6, rtol=0.0)


def test_m2_division_11_epoch_callback_is_inert() -> None:
    train, _, _ = _synthetic_train("A", 512)
    plain = DivisionOperator("A")
    with_callback = DivisionOperator("A")
    plain_loss = plain.fit(train, 0.0, 3, seed=19)

    def callback(epoch: int, net: torch.nn.Module) -> None:
        assert epoch in (1, 2, 3)
        net.eval()
        with torch.no_grad():
            tf, rows, _, _, _ = make_division_batch(
                train, np.arange(len(train.division.frame_idx)), "A", 0.0, np.random.default_rng(0)
            )
            _ = net(tf, rows)
        net.train()

    callback_loss = with_callback.fit(train, 0.0, 3, seed=19, on_epoch_end=callback)
    assert plain_loss == callback_loss
    assert plain.net is not None and with_callback.net is not None
    for key, value in plain.net.state_dict().items():
        torch.testing.assert_close(value, with_callback.net.state_dict()[key], rtol=0, atol=0)


def test_m2_division_12_reference_r_samples_same_mother_candidates() -> None:
    candidates = {
        "ABa": [
            {"first": np.array([100.0, 0.0, 0.0]), "second": np.array([101.0, 0.0, 0.0])},
            {"first": np.array([200.0, 0.0, 0.0]), "second": np.array([201.0, 0.0, 0.0])},
        ],
        "ABp": [
            {"first": np.array([-100.0, 0.0, 0.0]), "second": np.array([-101.0, 0.0, 0.0])},
            {"first": np.array([-200.0, 0.0, 0.0]), "second": np.array([-201.0, 0.0, 0.0])},
        ],
    }
    records = [
        {"mother": "ABa", "mother_pos": np.zeros(3)},
        {"mother": "ABp", "mother_pos": np.zeros(3)},
    ] * 32
    first, second = _sample_reference_r(candidates, records, [7]) [0]
    allowed = {
        "ABa": {(100.0, 101.0), (200.0, 201.0)},
        "ABp": {(-100.0, -101.0), (-200.0, -201.0)},
    }
    for record, p_first, p_second in zip(records, first, second):
        assert (float(p_first[0]), float(p_second[0])) in allowed[record["mother"]]


def test_m2_division_13_nll_curve_is_negative_mean_log_prob() -> None:
    train, _, _ = _synthetic_train("B2", 32, seed=23)
    op = DivisionOperator("B2")
    op.fit(train, 0.0, 1, seed=29)
    assert op.net is not None
    sample_idx = np.arange(len(train.division.frame_idx), dtype=np.int64)
    observed = _mean_log_prob_parts(op.net, "B2", train, sample_idx)
    tf, mother_rows, delta, log_s, u = make_division_batch(
        train, sample_idx, "B2", 0.0, np.random.default_rng(0)
    )
    with torch.no_grad():
        params = op.net(tf, mother_rows)
        expected = float(-division_log_prob(params, delta, log_s, u, symmetric=False).mean())
    assert observed["total"] == pytest.approx(expected, rel=0.0, abs=1e-7)
