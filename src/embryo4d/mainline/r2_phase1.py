"""Exam A measurement, preselected starting frames and phase 1 gates."""

from itertools import combinations
from statistics import median

import numpy as np
import pandas as pd

from . import exam_a_arms as arms, exam_a_metrics as metrics

MEASURES = ("jaccard", "neighbor_tv", "sphericity", "elongation", "volume_relative")
SETTINGS = ((.5, 1), (1., 2), (2., 4))
LIMIT = .5
MEDIAN_VOLUME_LIMIT = .03
MAX_VOLUME_LIMIT = .08


def local_to_body(mesh, transform):
    rotation = np.asarray(transform["rotation_seg_to_body"])
    vertices = arms.in_body(mesh.vertices * 1e6, transform) * 1e-6
    return vertices, mesh.faces[:, ::-1] if np.linalg.det(rotation) < 0 else mesh.faces


def body_to_local(vertices, faces, transform):
    rotation = np.asarray(transform["rotation_seg_to_body"])
    local = (vertices * 1e6 @ rotation + transform["origin_um"]) * 1e-6
    return local, faces[:, ::-1] if np.linalg.det(rotation) < 0 else faces


def compare_reads(reference, returned, expected):
    """Score identical lineage roots and retain the cell and pair inputs."""
    names = expected & reference.present & returned.present
    groups = {name: {name} for name in names}
    before = metrics.mapped_areas(reference.areas, groups, names, arms.THRESHOLD)[0]
    after = metrics.mapped_areas(returned.areas, groups, names, arms.THRESHOLD)[0]
    net = metrics.network_metrics(before, after, names)
    rows = []
    for name in sorted(expected):
        p = reference.geometry.get(name, {})
        q = returned.geometry.get(name, {})
        cell = dict(cell=name, present_reference=name in reference.present, present_returned=name in returned.present)
        for field in ("sphericity", "elongation", "volume"):
            cell[f"{field}_reference"] = p.get(field)
            cell[f"{field}_returned"] = q.get(field)
        if p.get("volume"):
            delta = (q.get("volume", 0.) / p["volume"]) - 1.
            cell.update(volume_signed_relative=delta, volume_absolute_relative=abs(delta))
        for field in ("sphericity", "elongation"):
            if p.get(field) is not None and q.get(field) is not None:
                cell[f"{field}_absolute"] = abs(q[field] - p[field])
        rows.append(cell)
    edges = [dict(cell_a=a, cell_b=b, area_reference_um2=before.get((a, b), 0.),
                  area_returned_um2=after.get((a, b), 0.),
                  raw_reference_um2=reference.areas.get((a, b), 0.),
                  raw_returned_um2=returned.areas.get((a, b), 0.))
             for a, b in combinations(sorted(names), 2)]
    volumes = [r["volume_absolute_relative"] for r in rows if "volume_absolute_relative" in r]
    result = dict(jaccard=net["jaccard"], neighbor_tv=net["neighbor_tv"], n_common=len(names),
                  n_expected=len(expected), n_volume=len(volumes),
                  volume_relative=float(np.mean(volumes)) if volumes else None,
                  median_cell_volume=median(volumes) if volumes else None,
                  max_cell_volume=max(volumes) if volumes else None)
    for field in ("sphericity", "elongation"):
        values = [r[f"{field}_absolute"] for r in rows if f"{field}_absolute" in r]
        result.update({field: float(np.mean(values)) if values else None, f"n_{field}": len(values)})
    return result, rows, edges


def cohort_scales(refs, minimum=12):
    """Compute the larger direction-specific median with equal embryo weights."""
    scales, details = {}, []
    for metric in MEASURES:
        direction_medians = []
        for direction in (-1, 1):
            seen = refs[(refs.metric == metric) & (refs.direction == direction)].dropna(subset=["value"])
            embryo_values = seen.groupby("embryo").value.median()
            value = float(embryo_values.median()) if len(embryo_values) else None
            details.append(dict(metric=metric, direction=direction, n_windows=len(seen),
                                n_embryos=len(embryo_values), median=value))
            if len(embryo_values) >= minimum and value is not None:
                direction_medians.append(value)
        if len(direction_medians) == 2 and max(direction_medians) > 0:
            scales[metric] = max(direction_medians)
    return scales, details


def gate_values(row, scales):
    def ratio(metric):
        value = row.get(metric)
        return value / scales[metric] if pd.notna(value) and metric in scales else None

    ratios = {f"{m}_times": ratio(m) for m in MEASURES}
    coverage = all(row.get(key) == row.get("n_expected") for key in
                   ("n_common", "n_volume", "n_sphericity", "n_elongation"))
    finite = [value for value in ratios.values() if value is not None]
    volume_ok = (pd.notna(row.get("median_cell_volume")) and pd.notna(row.get("max_cell_volume"))
                 and row["median_cell_volume"] <= MEDIAN_VOLUME_LIMIT
                 and row["max_cell_volume"] <= MAX_VOLUME_LIMIT)
    return ratios | dict(complete_roster=coverage, volume_gate=volume_ok,
                         metric_gate=len(finite) == len(MEASURES) and max(finite) <= LIMIT,
                         worst_times=max(finite, default=None))


def eligible_mesh(quality):
    return (quality["closed_manifold"] and quality["n_components"] == 1
            and quality["euler"] == 2 and quality["consistent_winding"] and quality["outward"]
            and quality["min_edge_um"] > 0 and quality["min_face_area_um2"] > 0
            and quality["self_intersection_samples"] > 0
            and quality["self_intersections_found"] == 0)
