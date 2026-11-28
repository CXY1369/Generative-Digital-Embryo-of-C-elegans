"""T4 tests for M2 neural backbones."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from embryo4d.models.features import CellAttrs, FrameState, encode_frame
from embryo4d.models.networks import (
    Backbone,
    CellInputEncoder,
    MessagePassingNet,
    collate_frames,
)


def _frame(group: str, n: int = 12) -> FrameState:
    rng = np.random.default_rng(12)
    pos = rng.normal(size=(n, 3))
    if group in ("A", "B1", "C1"):
        suffixes = ["c0", "c1", "c0.c0", "c0.c1", "c1.c0", "c1.c1", "c0.c0.c0", "c0.c0.c1"]
        keys = tuple(["ABa", "ABp", "EMS", "P2"] + [f"ABa.{suffix}" for suffix in suffixes[: n - 4]])
    else:
        keys = tuple(["AB", "P1", "EMS", "P2"] + ["ABa", "ABp", "ABal", "ABar", "ABpl", "ABpr", "ABala", "ABalp"][: n - 4])
    return FrameState(
        embryo="syn",
        frame=0,
        t_min=10.0,
        attrs=CellAttrs(keys, np.full(n, 2, dtype=np.int64), np.array([np.nan] * 4 + [5.0] * (n - 4)), np.array([True] * 4 + [False] * (n - 4))),
        pos=pos,
    )


def test_m2_networks_01_output_shapes_and_input_dims() -> None:
    expected_scalars = {"A": 4, "B1": 5, "B2": 4, "C1": 6, "C2": 5}
    for group, scalar_dim in expected_scalars.items():
        state = _frame(group)
        feat = encode_frame(state, group, (20.0, 15.0, 12.0))
        net = Backbone(group, 5)
        out = net(collate_frames([feat]))
        assert out.shape == (12, 5)
        assert net.encoder.in_dim == 3 + scalar_dim + (0 if group == "A" else 16)


def test_m2_networks_02_translation_invariance() -> None:
    for group in ("A", "B1", "B2", "C1", "C2"):
        torch.manual_seed(0)
        net = Backbone(group, 5)
        state = _frame(group)
        base = net(collate_frames([encode_frame(state, group, (20.0, 15.0, 12.0))]))
        shifted = state.pos + np.array([3.7, -12.1, 5.3])
        moved = net(collate_frames([encode_frame(state, group, (20.0, 15.0, 12.0), pos=shifted)]))
        assert float((base - moved).abs().max()) <= 1e-6


def test_m2_networks_03_permutation_equivariance() -> None:
    perm = np.array([5, 0, 7, 2, 4, 1, 6, 3, 10, 8, 11, 9])
    for group in ("A", "B1", "B2", "C1", "C2"):
        torch.manual_seed(1)
        net = Backbone(group, 5)
        state = _frame(group)
        out = net(collate_frames([encode_frame(state, group, (20.0, 15.0, 12.0))]))
        shuffled = FrameState(
            state.embryo,
            state.frame,
            state.t_min,
            CellAttrs(state.attrs.keys, state.attrs.generation, state.attrs.birth_t_min, state.attrs.is_t0),
            state.pos[perm],
        )
        # Reorder attributes with the rows; the keys are identity labels, not a positional sort.
        shuffled = FrameState(
            state.embryo,
            state.frame,
            state.t_min,
            CellAttrs(tuple(state.attrs.keys[i] for i in perm), state.attrs.generation[perm], state.attrs.birth_t_min[perm], state.attrs.is_t0[perm]),
            state.pos[perm],
        )
        shuffled_out = net(collate_frames([encode_frame(shuffled, group, (20.0, 15.0, 12.0))]))
        np.testing.assert_allclose(shuffled_out.detach().numpy(), out.detach().numpy()[perm], atol=1e-6, rtol=0.0)


def test_m2_networks_04_singleton_graph_has_zero_aggregate() -> None:
    for group in ("C1", "C2"):
        state = _frame(group, n=1)
        state = FrameState(state.embryo, state.frame, state.t_min, CellAttrs(("ABa" if group == "C1" else "AB",), np.array([2]), np.array([np.nan]), np.array([True])), np.zeros((1, 3)))
        net = Backbone(group, 3)
        out = net(collate_frames([encode_frame(state, group, (20.0, 15.0, 12.0))]))
        assert torch.isfinite(out).all()

    net = MessagePassingNet(5, 2)
    seen: list[torch.Tensor] = []

    class Recorder(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            seen.append(x.detach())
            return torch.zeros(x.shape[0], net.hidden, dtype=x.dtype)

    net.node_mlps[0] = Recorder()
    h0 = torch.randn(1, 5)
    x_rel = torch.randn(1, 3)
    nbr = torch.full((1, 6), -1, dtype=torch.int64)
    net(h0, x_rel, nbr)
    assert seen
    torch.testing.assert_close(seen[0][:, net.hidden:], torch.zeros_like(seen[0][:, net.hidden:]))


def test_m2_networks_05_extra_inputs_are_appended_and_validated() -> None:
    state = _frame("C2", n=4)
    tf = collate_frames([encode_frame(state, "C2", (20.0, 15.0, 12.0))])
    net = Backbone("C2", 3, extra_dim=2)
    extra = torch.zeros((4, 2), dtype=torch.float32)
    assert net(tf, extra).shape == (4, 3)
    with pytest.raises(ValueError, match="extra"):
        net(tf)
    with pytest.raises(ValueError, match="float32"):
        net(tf, extra.double())
    with pytest.raises(ValueError, match="extra must be None"):
        Backbone("C2", 3)(collate_frames([encode_frame(state, "C2", (20.0, 15.0, 12.0))]), extra[:, :0])
