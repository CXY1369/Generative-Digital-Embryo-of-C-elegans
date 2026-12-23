"""Triangular meshes and round trips on the Exam A native SegCell lattice."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from .exam_a_arms import GRID

GRID_M = GRID * 1e-6
_RAY_OFFSET = np.array([1.0, 1.41421356237, 1.73205080757]) * 1e-7
_DISTANCE_TIE = 1e-9  # In native voxel units.


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray  # Metres, unpermuted ROI-local axes.
    faces: np.ndarray     # Zero-based vertex indices.


def _signed_tetrahedra(vertices, faces):
    triangles = (vertices - vertices.mean(axis=0))[faces]
    return np.einsum('ij,ij->i', triangles[:, 0],
                     np.cross(triangles[:, 1], triangles[:, 2])) / 6


def extract_meshes(grid, codes, sigma, stride):
    """Extract 0.5 level sets; sigma is in native voxels and stride is integral."""
    if not np.isfinite(sigma) or sigma < 0 or not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError('Expected nonnegative voxel sigma and positive integer stride')
    boxes = ndimage.find_objects(grid)
    halo = max(2 * stride, int(np.ceil(4 * sigma)) + stride)
    meshes = {}
    for name, code in sorted(codes.items()):
        box = boxes[code - 1] if 0 < code <= len(boxes) else None
        if box is None:
            raise ValueError(f'Missing starting label {name} ({code})')
        start = np.array([a.start for a in box])
        stop = np.array([a.stop for a in box])
        low = (start - halo) // stride * stride
        high = (stop + halo + stride - 2) // stride * stride + 1
        # Use the filled exterior of each cell, and measure that choice against raw labels.
        filled = ndimage.binary_fill_holes(grid[box] == code)
        level_field = np.pad(filled, tuple(zip(start - low, high - stop, strict=True))).astype(np.float32)
        if sigma:
            level_field = ndimage.gaussian_filter(level_field, sigma)
        try:
            vertices, faces, _, _ = marching_cubes(level_field, level=.5, step_size=stride,
                                                    allow_degenerate=False)
        except (RuntimeError, ValueError) as exc:
            raise ValueError(f'Cannot extract cell {name} at sigma={sigma}, stride={stride}') from exc
        vertices = (vertices + low) * GRID_M
        if _signed_tetrahedra(vertices, faces).sum() < 0:
            faces = faces[:, ::-1].copy()
        meshes[name] = Mesh(vertices, faces)
    return meshes


def _components(size, edges):
    graph = sparse.coo_matrix((np.ones(len(edges), dtype=np.uint8), edges.T), shape=(size, size))
    return sparse.csgraph.connected_components(graph, directed=False)


def _has_triangle_intersection(a, candidates, tolerance):
    """Separating axes for general and coplanar triangle pairs."""
    edges_a = np.roll(a, -1, axis=0) - a
    edges_b = np.roll(candidates, -1, axis=1) - candidates
    normal_a = np.cross(edges_a[0], edges_a[1])
    normal_b = np.cross(edges_b[:, 0], edges_b[:, 1])
    axes = np.concatenate([
        np.broadcast_to(normal_a, (len(candidates), 1, 3)), normal_b[:, None, :],
        np.cross(edges_a[None, :, None, :], edges_b[:, None, :, :]).reshape(-1, 9, 3),
        np.broadcast_to(np.cross(normal_a, edges_a), candidates.shape),
        np.cross(normal_b[:, None, :], edges_b),
    ], axis=1)
    norms = np.linalg.norm(axes, axis=2)
    a_proj = np.einsum('nki,ji->nkj', axes, a)
    b_proj = np.einsum('nki,nji->nkj', axes, candidates)
    gap = np.maximum(a_proj.min(axis=2) - b_proj.max(axis=2),
                     b_proj.min(axis=2) - a_proj.max(axis=2))
    return ~np.any(gap > tolerance * norms, axis=1)


def _sample_self_intersections(vertices, faces, max_samples):
    """Compare evenly spaced input face IDs against all nearby nonincident faces."""
    triangles = vertices[faces]
    centers = triangles.mean(axis=1)
    radii = np.linalg.norm(triangles - centers[:, None, :], axis=2).max(axis=1)
    tree = cKDTree(centers)
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    samples = np.linspace(0, len(faces) - 1, min(max_samples, len(faces)), dtype=int)
    tolerance = 1e-8  # Micrometres.
    hits = set()
    for ix in samples:
        close = np.asarray(tree.query_ball_point(centers[ix], radii[ix] + radii.max() + tolerance))
        overlap = np.all((low[close] <= high[ix] + tolerance) & (high[close] >= low[ix] - tolerance), axis=1)
        shared_vertex = np.isin(faces[close], faces[ix]).any(axis=1)
        close = close[overlap & ~shared_vertex]
        if len(close):
            crossing = _has_triangle_intersection(triangles[ix], triangles[close], tolerance)
            hits.update(tuple(sorted((int(ix), int(j)))) for j in close[crossing])
    return len(samples), len(hits)


def mesh_quality(mesh, max_samples=256):
    """Check topology, winding, and deterministic sampled nonincident-face intersections."""
    points_um, faces = mesh.vertices * 1e6, mesh.faces
    corners = np.arange(faces.size).reshape(faces.shape)
    edge_corners = np.column_stack((corners.ravel(), np.roll(corners, -1, axis=1).ravel()))
    directed = faces.ravel()[edge_corners]
    ascending = directed[:, 0] < directed[:, 1]
    ordered = np.sort(directed, axis=1)
    edges, multiplicities = np.unique(ordered, return_counts=True, axis=0)
    n_components, components = _components(len(points_um), edges)
    lengths = np.linalg.norm(points_um[edges[:, 1]] - points_um[edges[:, 0]], axis=1)
    edge_sort = np.lexsort(ordered.T[::-1])
    edge_manifold = bool((multiplicities == 2).all() and (lengths > 0).all())
    winding = False
    vertex_manifold = False
    if edge_manifold:
        two_incident = edge_sort.reshape(-1, 2)
        winding = bool((ascending[two_incident[:, 0]] != ascending[two_incident[:, 1]]).all())
        # The two corners at each end of an edge belong to the same vertex link.
        ordered_corners = np.where(ascending[:, None], edge_corners, edge_corners[:, ::-1])
        corner_edges = np.column_stack((ordered_corners[two_incident[:, 0]].ravel(),
                                        ordered_corners[two_incident[:, 1]].ravel()))
        link_count, _ = _components(faces.size, corner_edges)
        vertex_manifold = link_count == len(points_um) and len(np.unique(faces)) == len(points_um)
    volumes = np.bincount(components[faces[:, 0]], weights=_signed_tetrahedra(points_um, faces),
                          minlength=n_components)
    triangles = points_um[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1) / 2
    checked, hits = _sample_self_intersections(points_um, faces, max_samples)
    return dict(n_vertices=len(points_um), n_faces=len(faces), n_edges=len(edges),
                n_components=n_components, euler=len(points_um) - len(edges) + len(faces),
                closed_manifold=edge_manifold and vertex_manifold, consistent_winding=winding,
                outward=bool(winding and (volumes > 0).all()), signed_volume_um3=float(volumes.sum()),
                min_edge_um=float(lengths.min()), min_face_area_um2=float(areas.min()),
                self_intersection_samples=checked,
                self_intersections_found=hits)


def _cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _voxel_mask(mesh, shape):
    points = mesh.vertices / GRID_M
    low = np.clip(np.ceil(points.min(axis=0) - _RAY_OFFSET).astype(int), 0, shape)
    high = np.clip(np.floor(points.max(axis=0) - _RAY_OFFSET).astype(int) + 1, 0, shape)
    roi = tuple(slice(a, b) for a, b in zip(low, high, strict=True))
    extent = np.maximum(high - low, 0)
    crossings = np.zeros(extent, dtype=bool)
    if not crossings.size:
        return roi, crossings
    # A tiny fixed translation keeps rays off projected mesh edges and resolves centers
    # on the surface consistently. Parity of crossings gives the mesh interior.
    triangles = (points - low - _RAY_OFFSET)[mesh.faces]
    for batch in np.array_split(triangles, max(1, (len(triangles) + 4095) // 4096)):
        base = batch[:, 0]
        u, v = batch[:, 1] - base, batch[:, 2] - base
        det = _cross2(u, v)
        lo = np.clip(np.ceil(batch[:, :, :2].min(axis=1)).astype(int), 0, extent[:2])
        hi = np.clip(np.floor(batch[:, :, :2].max(axis=1)).astype(int) + 1, 0, extent[:2])
        width = np.maximum(hi - lo, 0)
        count = width.prod(axis=1) * (np.abs(det) > 1e-14)
        face = np.repeat(np.arange(len(batch)), count)
        linear = np.arange(len(face)) - (count.cumsum() - count)[face]
        x = lo[face, 0] + linear // width[face, 1]
        y = lo[face, 1] + linear % width[face, 1]
        delta = np.column_stack((x, y)) - base[face, :2]
        alpha = _cross2(delta, v[face]) / det[face]
        beta = _cross2(u[face], delta) / det[face]
        hit = (alpha >= 0) & (beta >= 0) & (alpha + beta <= 1)
        ids = face[hit]
        z_intersect = base[ids, 2] + alpha[hit] * u[ids, 2] + beta[hit] * v[ids, 2]
        z = np.maximum(np.ceil(z_intersect).astype(int), 0)
        valid = z < extent[2]
        np.logical_xor.at(crossings, (x[hit][valid], y[hit][valid], z[valid]), True)
    return roi, np.logical_xor.accumulate(crossings, axis=2)


def _point_triangle_distance(points, triangles):
    """Pairwise shortest Euclidean distance, including triangle edges and vertices."""
    segments = np.roll(triangles, -1, axis=1) - triangles
    delta = points[:, None, :] - triangles
    norm2 = np.einsum('ijk,ijk->ij', segments, segments)
    projection = np.divide(np.einsum('ijk,ijk->ij', delta, segments), norm2,
                           out=np.zeros_like(norm2), where=norm2 > 0)
    dist = np.linalg.norm(delta - projection.clip(0, 1)[:, :, None] * segments, axis=2).min(axis=1)
    normal = np.cross(segments[:, 0], segments[:, 1])
    normal_len = np.linalg.norm(normal, axis=1)
    signs = np.einsum('ijk,ik->ij', np.cross(segments, delta), normal)
    interior_projection = (signs >= 0).all(axis=1) & (normal_len > 0)
    dist[interior_projection] = np.abs(np.einsum('ij,ij->i', delta[:, 0], normal)[interior_projection]
                                       / normal_len[interior_projection])
    return dist


def _mesh_distance(points, mesh):
    vertices = mesh.vertices / GRID_M
    triangles = vertices[mesh.faces]
    centers = triangles.mean(axis=1)
    max_radius = np.linalg.norm(triangles - centers[:, None, :], axis=2).max()
    tree = cKDTree(centers)
    vertex_tree = cKDTree(vertices)
    distances = np.empty(len(points))
    for start in range(0, len(points), 256):
        batch = points[start:start + 256]
        # The nearest vertex supplies an upper bound. A closest face's centroid is
        # within that bound plus the maximum centroid-to-vertex radius.
        upper, _ = vertex_tree.query(batch)
        candidates = tree.query_ball_point(batch, upper + max_radius + _DISTANCE_TIE)
        face = np.concatenate(candidates).astype(np.intp)
        owner = np.repeat(np.arange(len(batch)), [len(row) for row in candidates])
        np.minimum.at(upper, owner, _point_triangle_distance(batch[owner], triangles[face]))
        distances[start:start + len(batch)] = upper
    return distances


def voxelize(meshes, shape, codes):
    """Rasterize mesh interiors, then resolve multiple claims by distance and cell name."""
    if any(name not in codes for name in meshes):
        raise ValueError('Missing code for a mesh')
    labels = np.zeros(shape, dtype=np.min_scalar_type(int(max(codes.values(), default=1))))
    owners = np.zeros(shape, dtype=np.uint16)
    domains = {}
    for name, mesh in sorted(meshes.items()):
        roi, inside = _voxel_mask(mesh, shape)
        domains[name] = roi, inside
        owners[roi] += inside
    depth = np.full(shape, -np.inf)
    details = {}
    for name, (roi, inside) in domains.items():
        target = labels[roi]
        count = owners[roi]
        target[inside & (count == 1)] = codes[name]
        overlap = np.nonzero(inside & (count > 1))
        if len(overlap[0]):
            points = np.transpose(overlap) + [s.start for s in roi]
            distances = _mesh_distance(points, meshes[name])
            current = depth[roi]
            better = distances > current[overlap] + _DISTANCE_TIE
            winners = tuple(axis[better] for axis in overlap)
            current[winners] = distances[better]
            target[winners] = codes[name]
        details[name] = dict(inside_voxels=int(inside.sum()), overlap_claims=len(overlap[0]))
    for name, (roi, _) in domains.items():
        assigned = int(np.count_nonzero(labels[roi] == codes[name]))
        details[name].update(assigned_voxels=assigned, lost_voxels=details[name]['inside_voxels'] - assigned)
    occupied = int(np.count_nonzero(owners))
    return labels, dict(occupied_voxels=occupied, overlap_voxels=int(np.count_nonzero(owners > 1)),
                        excess_claims=int(owners.sum()) - occupied,
                        background_voxels=owners.size - occupied), details
