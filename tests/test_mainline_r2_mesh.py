import numpy as np
import pytest

from embryo4d.mainline.r2_mesh import GRID_M, Mesh, extract_meshes, mesh_quality, voxelize


def box(low, high):
    # Polygon diagonals cross grid rays and must not become double crossings.
    corners = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    faces = np.array([[0, 2, 1], [0, 3, 2], [0, 1, 5], [0, 5, 4],
                      [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6],
                      [3, 0, 4], [3, 4, 7], [4, 5, 6], [4, 6, 7]])
    vertices = np.where(corners, np.asarray(high), np.asarray(low)) * GRID_M
    return Mesh(vertices, faces)


def test_unsmoothed_marching_cubes_preserves_mask_and_grid_position():
    raw = np.zeros((22, 22, 22), dtype=np.uint16)
    raw[2:7, 3:10, 4:11] = 21
    raw[8:12, 12:18, 15:20] = 2
    codes = {'ABa': 21, 'ABp': 2}
    meshes = extract_meshes(raw, codes, sigma=0, stride=1)
    for mesh in meshes.values():
        qc = mesh_quality(mesh)
        assert qc['closed_manifold'] and qc['outward'] and qc['consistent_winding']
        assert qc['euler'] == 2 and qc['n_components'] == 1
        assert qc['min_edge_um'] > 0
        assert qc['self_intersection_samples'] > 0 and not qc['self_intersections_found']
    obtained, qc, cells = voxelize(meshes, raw.shape, codes)
    np.testing.assert_array_equal(obtained, raw)
    assert qc['overlap_voxels'] == 0
    assert cells['ABa']['inside_voxels'] == cells['ABa']['assigned_voxels'] == 245


def test_sampled_quality_detects_crossing_components_and_reversed_winding():
    first = box([0., 0., 0.], [5., 5., 5.])
    second = box([2., 2., 2.], [6., 6., 6.])
    joined = Mesh(np.concatenate([first.vertices, second.vertices]),
                  np.concatenate([first.faces, second.faces + 8]))
    qc = mesh_quality(joined)
    assert qc['n_components'] == 2 and qc['self_intersections_found'] > 0
    assert mesh_quality(Mesh(first.vertices, first.faces[:, ::-1]))['outward'] is False
    assert mesh_quality(Mesh(first.vertices, first.faces[:-1]))['closed_manifold'] is False


def test_vertex_nonmanifold_when_two_closed_surfaces_share_only_one_vertex():
    first = box([-2., -2., -2.], [0., 0., 0.])
    second = box([0., 0., 0.], [2., 2., 2.])
    remap = np.array([6, 8, 9, 10, 11, 12, 13, 14])
    joined = Mesh(np.concatenate([first.vertices, second.vertices[1:]]),
                  np.concatenate([first.faces, remap[second.faces]]))
    assert not mesh_quality(joined)['closed_manifold']


def test_overlap_uses_mesh_distance_and_fixed_name_order_before_clipping():
    first = box([0.5, 0.5, 0.5], [4.8, 7.5, 7.5])
    second = box([1.8, 0.5, 0.5], [6.5, 7.5, 7.5])
    # At (3,4,4), A is 1.8 voxels deep and B 1.2. At (4,1,4) both are 0.5 deep.
    meshes = {'B': second, 'A': first}
    labels, qc, cells = voxelize(meshes, (8, 9, 9), {'B': 7, 'A': 22})
    assert labels[3, 4, 4] == 22
    assert labels[4, 4, 4] == 7
    assert labels[4, 1, 4] == 22
    assert labels[0, 1, 4] == 0
    assert qc['overlap_voxels'] == qc['excess_claims'] == 3 * 7 * 7
    assert sum(q['lost_voxels'] for q in cells.values()) == qc['excess_claims']


def test_overlap_measures_subvoxel_depth_when_masks_are_identical():
    shallow = box([0.8, 0.8, 0.8], [5.2, 5.2, 5.2])
    deep = box([0.2, 0.2, 0.2], [5.8, 5.8, 5.8])
    out, qc, _ = voxelize({'A': shallow, 'Z': deep}, (7, 7, 7), {'A': 1, 'Z': 2})
    assert qc['overlap_voxels'] == 125
    assert (out[1:6, 1:6, 1:6] == 2).all()


def test_clipping_and_triple_overlap_accounting():
    mesh = box([-1.5, -1.5, -1.5], [2.5, 2.5, 2.5])
    outside = box([6.5, 6.5, 6.5], [9.5, 9.5, 9.5])
    out, qc, cells = voxelize({'A': mesh, 'B': mesh, 'F': mesh, 'Z': outside}, (6, 6, 6),
                              {'A': 1, 'B': 2, 'F': 3, 'Z': 4})
    assert qc['overlap_voxels'] == 27 and qc['excess_claims'] == 54
    assert cells['A']['assigned_voxels'] == 27 and cells['Z']['inside_voxels'] == 0
    assert np.count_nonzero(out) == 27 and (out[:3, :3, :3] == 1).all()


def test_extraction_controls_strength_and_stride_without_translating_symmetric_cell():
    coordinates = np.indices((27, 31, 35)) - np.array([12, 14, 16])[:, None, None, None]
    raw = (np.sum(coordinates**2, axis=0) <= 9**2).astype(np.uint16)
    fine = extract_meshes(raw, {'A': 1}, sigma=0, stride=1)['A']
    coarse = extract_meshes(raw, {'A': 1}, sigma=1, stride=2)['A']
    assert len(coarse.faces) < len(fine.faces)
    assert mesh_quality(coarse)['euler'] == 2
    out, _, _ = voxelize({'A': coarse}, raw.shape, {'A': 1})
    np.testing.assert_allclose(np.argwhere(out).mean(axis=0), [12, 14, 16], atol=.2)


def test_extract_rejects_missing_roster_label():
    raw = np.zeros((10, 10, 10), dtype=np.uint16)
    with pytest.raises(ValueError, match='ABa'):
        extract_meshes(raw, {'ABa': 21}, sigma=0, stride=1)
