"""Two matched R1 replays and their point-seeded geometric visualizations."""

import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from embryo4d.eval import three_arm_driver as driver
from embryo4d.geometry import shape_feedback_geom as geom
from embryo4d.geometry.free_power import free_power
from embryo4d.io import cshaper
from embryo4d.io.read_gate import ReadGate
from embryo4d.models import shape_feedback as shape, three_arm
from embryo4d.viz import glb, meshes

from .contacts import describe_transition, named_areas
from .scale import CS, XYZ

EMBRYO = "Sample05"
TRAIN = tuple(name for name in CS if name != EMBRYO)
TRAJECTORY_ID = 32
SPACING = 1.
OBS_SPACING = .5
AREA_THRESHOLD = 2.
ARMS = ("force_on", "force_off", "observed")
DISCLAIMER = "R1 原型·开发数据·非验证结果；细胞形状由核位置做幂图划分得到，不是弹性细胞"


class FixedShell:
    """Initial voxel shell shared by the motion constraint and both partitions."""

    def __init__(self, mask, transform):
        self.mask = mask
        self.transform = transform
        self.rotation = np.asarray(transform["rotation_seg_to_body"])
        self.origin = np.asarray(transform["origin_um"])
        self.points = meshes.voxel_to_body(np.argwhere(mask), SPACING, self.rotation, self.origin)
        self.tree = cKDTree(self.points)

    def project(self, sites):
        voxel = np.rint((sites @ self.rotation + self.origin) / SPACING).astype(int)
        bounded = np.clip(voxel, 0, np.asarray(self.mask.shape) - 1)
        inside = (voxel == bounded).all(axis=1) & self.mask[tuple(bounded.T)]
        if inside.all():
            return sites
        result = sites.copy()
        _, indices = self.tree.query(sites[~inside])
        result[~inside] = self.points[indices]
        return result


class ShellPropagator(three_arm.Propagator):
    def __init__(self, fit, shell, interact):
        super().__init__(fit, "P", interact=interact)
        self.shell = shell

    def substeps(self, state, t_next, n):
        for _ in range(n):
            super().substeps(state, t_next, 1)
            state.pos = self.shell.project(state.pos)


def predict_pair(fit, shell, schedule):
    return {
        arm: driver.replay(ShellPropagator(fit, shell, interact), schedule, TRAJECTORY_ID)
        for arm, interact in zip(ARMS[:2], (True, False), strict=True)
    }


def partition(shell, names, nuclei, target_um3, codes):
    targets = shape.solver_targets({name: target_um3[name] / SPACING**3 for name in names}, names)
    if geom.check_sites(nuclei):
        raise ValueError("invalid sites for the R1 partition")
    _, assigned, diag = free_power(shell.points, nuclei, targets, SPACING**3, max_iter=60)
    if assigned is None:
        raise ValueError(f"R1 partition has no assignment: {diag['status']}")
    grid = geom.pred_label_grid(shell.mask.shape, shell.mask, assigned, names,
                                {name: name for name in names}, codes)
    return grid, diag


def export_mesh(output, arm, frame, grid, names, spacing, transform):
    relative = Path(arm) / f"frame_{frame:03d}.glb"
    path = output / relative
    path.parent.mkdir(exist_ok=True)
    surfaces = meshes.frame_meshes(grid, names, spacing, transform["rotation_seg_to_body"],
                                   transform["origin_um"])
    glb.write_glb(path, surfaces, extras={"dataset": "mainline_r1", "arm": arm, "frame": frame,
                                          "disclaimer": DISCLAIMER})
    return {"glb": relative.as_posix(), "mesh_count": len(surfaces)}


def load_forecast(cfg, output):
    with_gate = ReadGate("advance", EMBRYO, repo_root=cfg.repo_root, cfg=cfg, out_root=output, embryos=CS)
    try:
        transforms = {name: with_gate.read_json(f"transform:{name}") for name in CS}
        starts = {name: tf["frame_t0"] for name, tf in transforms.items()}
        with_gate.set_frame_t0(starts)
        train_nuclei, train_cells, train_events = with_gate.train_tables()
        held_names, held_events = with_gate.heldout_schedule_inputs()
        counts = held_names.groupby("frame").cell.size()
        f50 = int(counts[counts >= 50].index[0])
        schedule = driver.build_schedule(EMBRYO, held_names, held_events, starts[EMBRYO], f50)
        envelopes = {name: with_gate.read_json(f"envelope:{name}")["t0"] for name in TRAIN}
        fitted = three_arm.fit_shared(train_nuclei, train_cells, train_events, TRAIN, envelopes)
        raw_start = with_gate.read_segcell(EMBRYO, schedule.frame_t0)
        dictionary = with_gate.read_name_dictionary()
        start = shape.start_counts(raw_start, dictionary, schedule.t0_names)
        shares = shape.share_table(with_gate.read_csv("seg_centroids"), train_events, EMBRYO)
        target_counts, missing_shares = shape.propagate_counts(
            start, schedule.batches, schedule.frame_t0, schedule.f50, shares
        )
    finally:
        with_gate.close()

    shell = FixedShell(geom.shell_f2(raw_start)[::2, ::2, ::2], transforms[EMBRYO])
    volumes = {frame: {name: count * OBS_SPACING**3 for name, count in rows.items()}
               for frame, rows in target_counts.items()}
    return schedule, fitted, shell, volumes, missing_shares, dictionary


def run(cfg, output):
    schedule, fitted, shell, volumes, missing_shares, dictionary = load_forecast(cfg, output)
    predictions = predict_pair(fitted, shell, schedule)
    print(f"{EMBRYO}: replays complete, frames {schedule.frame_t0}–{schedule.f50}", flush=True)

    codes = geom.label_codes(set(), {name for names in schedule.names_by_frame.values() for name in names})
    prediction_dict = {code: name for name, code in codes.items()}
    obs_paths = cshaper.list_segcell_files(cfg.dataset_g_dir, EMBRYO)
    trajectories, contact_rows, index, division_rows, event_rows = [], [], [], [], []
    previous_areas, previous_cells = {}, {}
    for frame, names in schedule.names_by_frame.items():
        elapsed = (frame - schedule.frame_t0) * three_arm.DT_MIN
        record = dict(frame=frame, t_min=elapsed, n_nuclei=len(names), arms={})
        grids = {}
        for arm, positions in predictions.items():
            nuclei = positions[frame]
            grid, diag = partition(shell, names, nuclei, volumes[frame], codes)
            grids[arm] = (grid, prediction_dict, SPACING)
            record["arms"][arm] = {key: diag[key] for key in (
                "status", "iterations", "err_last", "n_zero", "n_empty_points"
            )}
            trajectories.extend((arm, frame, elapsed, name, *pos, volumes[frame][name])
                                for name, pos in zip(names, nuclei, strict=True))

        raw = cshaper.read_segcell_labels(obs_paths[frame])
        grids["observed"] = (raw[::2, ::2, ::2], dictionary, OBS_SPACING)
        record["arms"]["observed"] = {"status": "segmented"}
        areas, present = {}, {}
        for arm, (grid, name_dict, spacing) in grids.items():
            meshes_info = export_mesh(output, arm, frame, grid, name_dict, spacing, shell.transform)
            record["arms"][arm].update(meshes_info)
            present[arm] = {name_dict.get(label) for label in np.unique(grid) if label > 0}
            present[arm].discard(None)
            record["arms"][arm]["missing_scheduled_cells"] = sorted(set(names) - present[arm])
            record["arms"][arm]["extra_segmented_cells"] = sorted(present[arm] - set(names))
            areas[arm] = named_areas(grid, name_dict, spacing, bridge=(arm == "observed"))
            contact_rows.extend((arm, frame, elapsed, a, b, area, area >= AREA_THRESHOLD)
                                for (a, b), area in sorted(areas[arm].items()))
        common_predicted = present["force_on"] & present["force_off"] & set(names)
        eligible = {"force_on": common_predicted, "force_off": common_predicted,
                    "observed": present["observed"] & set(names)}

        batch = schedule.batches.get(frame - 1)
        if batch:
            division_rows.extend((frame - 1, frame, mother, first, second, axis)
                                 for mother, first, second, axis in batch)
            for arm in ARMS:
                description = describe_transition(previous_areas[arm], areas[arm], previous_cells[arm],
                                                  eligible[arm], AREA_THRESHOLD)
                gain_pairs, loss_pairs = description.pop("gains"), description.pop("losses")
                event_rows.append(dict(arm=arm, before_frame=frame-1, after_frame=frame,
                                       mothers=";".join(division[0] for division in batch), **description,
                                       n_gains=len(gain_pairs), n_losses=len(loss_pairs),
                                       gain_pairs=json.dumps(gain_pairs), loss_pairs=json.dumps(loss_pairs)))
        previous_areas, previous_cells = areas, eligible
        index.append(record)
        if len(index) % 10 == 0:
            print(f"{EMBRYO}: exported {len(index)} frames per track", flush=True)

    pd.DataFrame(trajectories, columns=["arm", "frame", "t_min", "cell", *XYZ, "target_um3"]).to_csv(
        output / "trajectories.csv", index=False
    )
    pd.DataFrame(contact_rows, columns=["arm", "frame", "t_min", "cell_a", "cell_b", "area_um2",
                                        "at_least_2_um2"]).to_csv(output / "contacts.csv", index=False)
    pd.DataFrame(division_rows, columns=["before_frame", "after_frame", "mother", "daughter_1", "daughter_2",
                                        "letter_axis"]).to_csv(output / "divisions.csv", index=False)
    pd.DataFrame(event_rows).to_csv(output / "contact_rearrangements.csv", index=False)
    manifest = dict(embryo=EMBRYO, train_embryos=TRAIN, traj_id=TRAJECTORY_ID, disclaimer=DISCLAIMER,
                    axes=glb.SCENE_AXES, arms=ARMS, contact_threshold_um2=AREA_THRESHOLD,
                    predicted_spacing_um=SPACING, observed_spacing_um=OBS_SPACING,
                    shell_points=len(shell.points), k_rep_per_min=fitted.k_rep, k_adh_per_min=fitted.k_adh,
                    equal_split_fallback_count=missing_shares, frames=index)
    (output / "index.json").write_text(json.dumps(manifest, ensure_ascii=False, allow_nan=False) + "\n")
    copyfile(cfg.repo_root / "scripts/blender_import_mainline.py", output / "blender_import_mainline.py")
    return manifest
