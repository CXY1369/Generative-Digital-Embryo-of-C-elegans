import numpy as np
import pytest

from embryo4d.mainline import recon_v3 as v3


def goals(grid):
    return np.bincount(grid.ravel())[1:]


def test_sequential_current_body_uses_earlier_recipient():
    grid = np.zeros((29, 26, 26), dtype=np.uint8)
    grid[1:13, 1:25, 1:25] = 1
    grid[16:28, 1:25, 1:25] = 2
    grid[14, 12, 12:14] = 1
    grid[15, 12, 12] = 2
    grid[15, 12, 13] = 3
    grid[14:16, 13:25, 14:25] = 3
    grid[13:16, 10:25, 17:25] = 3
    grid[16:27, 1:25, 17:25] = 3
    names = {1: "a", 2: "b", 3: "c"}
    # b's single voxel belongs to its body via x=16. Cell a is a size-2 island.
    clean, info, trace = v3.clean_sequential(grid, goals(grid), names, trace=True)
    assert info["moved_fragment_voxels"] >= 2
    moved = next(row for row in trace if row["source"] == "a" and row["size"] == 2)
    assert moved["recipient"] == "b"
    assert np.array_equal(grid > 0, clean > 0)


def test_non_body_neighbor_is_not_a_recipient_and_bridge_can_join():
    grid = np.zeros((26, 24, 24), dtype=np.uint8)
    grid[2:14, 2:22, 2:22] = 1
    grid[14, 14, 12] = 0
    grid[14, 13, 12] = 1
    grid[13, 13, 12] = 0
    grid[14, 12, 12] = 0
    # Only a diagonal route can use a legal donor. Two donor voxels form
    # a protrusion from a large connected second cell.
    grid[15:25, 4:23, 2:23] = 2
    grid[15, 13, 12] = 0
    grid[14, 13, 13] = 2
    # b's protrusion faces a's island and connects directly to b's body.
    clean, info, trace = v3.clean_sequential(grid, goals(grid), {1:"a", 2:"b"}, trace=True)
    assert clean[14, 13, 12] == 2
    assert info["connected"]
    assert all(row["action"] != "no_legal_recipient" for row in trace)


def test_large_block_is_protected():
    grid = np.full((16, 16, 16), 2, dtype=np.uint8)
    grid[1:11, 1:11, 1:11] = 1
    grid[12:14, 12:14, 12:14] = 1
    clean, info, _ = v3.clean_sequential(grid, goals(grid), {1:"a", 2:"b"})
    assert (clean[12:14, 12:14, 12:14] == 1).all()
    assert info["large_fragment_failed"] and not info["connected"]


def test_recipient_body_includes_preceding_small_block():
    grid = np.zeros((35, 40, 27), dtype=np.uint8)
    grid[1:13, 1:25, 1:25] = 1
    grid[15:27, 1:25, 1:25] = 2
    grid[12:26, 28:39, 3:24] = 3
    grid[14, 12, 12] = 1
    grid[14, 11, 12] = 3
    grid[15, 11, 12] = 0
    names = {1: "a", 2: "b", 3: "c"}
    old = v3.original_receivers(grid, names)
    clean, info, trace = v3.clean_sequential(grid, goals(grid), names, trace=True)
    upstream, downstream = trace
    assert old[downstream["block"]] == "a"
    assert upstream["recipient"] == downstream["recipient"] == "b"
    assert downstream["support_blocks"] == upstream["block"]
    assert clean[14, 11, 12] == 2
    assert info["connected"]


def test_shortest_diagonal_bridge_leaves_donor_connected():
    grid = np.zeros((25, 25, 25), dtype=np.uint8)
    grid[2:14, 2:14, 2:14] = 1
    grid[15:24, 2:24, 2:24] = 2
    grid[14, 14, 8] = 1
    grid[14, 13, 8] = 2
    _, fragments = v3.v2.fragment_census(grid, 2)
    body = grid.copy()
    body.ravel()[fragments[0].indices] = 0
    moved, path = v3._bridge(grid, body, fragments[0], np.zeros(grid.size, dtype=bool))
    assert len(path) == len(moved) == 1
    assert grid[14, 13, 8] == 1
    assert not v3.v2.fragment_census(grid, 2)[1]


def test_bias_decomposition_and_drop_one():
    truth=np.array([[1., 1.],[2., 2.],[3., 3.]])
    pred=truth+np.array([[2.,0.],[2.,0.],[2.,0.]])
    row,jack=v3.decompose(truth,pred)
    assert row["T"] == row["B"] == 2.
    assert row["B_over_T"] == row["loo_min"] == row["loo_max"] == 1.
    assert row["median_residual"] == pytest.approx(np.sqrt(2))
    assert len(jack)==3


def test_axis_swap_is_invariant_to_axis_sign():
    eye=np.eye(3)
    assert v3.axis_assignment(eye,eye[:,(1,0,2)]*[-1,1,-1]) == (1,0,2)
    assert v3.axis_assignment(eye,-eye) == (0,1,2)


@pytest.mark.parametrize("valid,controls,a2,shape,all_b,early,expected",[
    (False, True, True, True,True,True,"不可判"),
    (True, False, True, True,True,True,"不可判"),
    (True, True, True, False,False,False,"保留 A2c"),
    (True, True, False, True,True,True,"路 1"),
    (True, True, False, True,True,False,"路 2"),
    (True, True, False, False,True,True,"路 2"),
])
def test_frozen_route(valid,controls,a2,shape,all_b,early,expected):
    assert v3.route(valid,controls,a2,shape,all_b,early)==expected
