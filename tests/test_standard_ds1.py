"""Unit and offline batch tests for T7 Standard Dataset 1."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from embryo4d.config import load_config
from embryo4d.io.standard_ds1 import (
    EXPECTED_EMBRYOS_46,
    extract_standard_ds1_frame,
    read_imaging_parameters,
    run_sd1_batch_pipeline,
    validate_sd1_frame_df,
)


def _create_fake_cellname_mat(path: Path) -> None:
    """Create a minimal MATLAB v7.3 HDF5 WorkSpace_CellName.mat with 9 slots and 4 founder cells."""
    slot_shapes = [(1, 2), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1)]
    populated = {
        (0, (0, 0)): "ABa",
        (0, (0, 1)): "ABp",
        (7, (0, 0)): "EMS",
        (8, (0, 0)): "P2",
    }
    with h5py.File(str(path), "w") as f:
        refs_grp = f.create_group("#refs#")
        top = np.empty((1, 9), dtype=h5py.ref_dtype)
        counter = 0
        for s, shp in enumerate(slot_shapes):
            grid = np.empty(shp, dtype=h5py.ref_dtype)
            for idx in np.ndindex(shp):
                counter += 1
                name = populated.get((s, idx))
                if name is not None:
                    arr = np.array([[ord(ch)] for ch in name], dtype=np.uint16)
                else:
                    arr = np.array([[0.0]], dtype=np.float64)
                ds = refs_grp.create_dataset(f"c{counter}", data=arr)
                grid[idx] = ds.ref
            slot_ds = refs_grp.create_dataset(f"slot{s}", data=grid, dtype=h5py.ref_dtype)
            top[0, s] = slot_ds.ref
        f.create_dataset("CellName", data=top, dtype=h5py.ref_dtype)


def _create_fake_dataset_mat(path: Path, frame_offset: float = 0.0) -> None:
    """Create a minimal MATLAB v7.3 HDF5 WorkSpace_Dataset_NN.mat for 46 embryos.

    Stores raw coordinates in MATLAB order [dv, ap, lr] inside /Dataset[0, 0] and puts
    a sentinel unreadable/dummy dataset in /Dataset[0, 1] to confirm membranes are untouched.
    """
    slot_shapes = [(1, 2), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1)]
    # Canonical [dv, ap, lr]
    base_coords = {
        (0, (0, 0)): np.array([2.5, -15.0, 0.1]),   # ABa
        (0, (0, 1)): np.array([6.5, 2.0, -0.1]),    # ABp
        (7, (0, 0)): np.array([-11.5, 0.5, 0.2]),   # EMS
        (8, (0, 0)): np.array([-0.5, 19.1, -0.2]),  # P2
    }
    with h5py.File(str(path), "w") as f:
        refs_grp = f.create_group("#refs#")
        emb_refs = np.empty((46, 1), dtype=h5py.ref_dtype)
        counter = 0
        for emb_i in range(46):
            slot_refs = np.empty((1, 9), dtype=h5py.ref_dtype)
            for s, shp in enumerate(slot_shapes):
                grid = np.empty(shp, dtype=h5py.ref_dtype)
                for idx in np.ndindex(shp):
                    counter += 1
                    val = base_coords.get((s, idx))
                    if val is not None:
                        vec = (val + 0.01 * emb_i + frame_offset).reshape(3, 1)
                        ds = refs_grp.create_dataset(f"d{counter}", data=vec)
                    else:
                        ds = refs_grp.create_dataset(f"d{counter}", data=np.array([[0.0]]))
                    grid[idx] = ds.ref
                s_ds = refs_grp.create_dataset(f"e{emb_i}_s{s}", data=grid, dtype=h5py.ref_dtype)
                slot_refs[0, s] = s_ds.ref
            e_ds = refs_grp.create_dataset(f"emb{emb_i}", data=slot_refs, dtype=h5py.ref_dtype)
            emb_refs[emb_i, 0] = e_ds.ref

        nuc_ds = refs_grp.create_dataset("nuclei_46", data=emb_refs, dtype=h5py.ref_dtype)
        memb_ds = refs_grp.create_dataset("membrane_placeholder", data=np.array([0], dtype=np.uint64))
        top = np.empty((1, 2), dtype=h5py.ref_dtype)
        top[0, 0] = nuc_ds.ref
        top[0, 1] = memb_ds.ref
        f.create_dataset("Dataset", data=top, dtype=h5py.ref_dtype)


def test_offline_batch_pipeline_resume_and_cleanup(tmp_path: Path) -> None:
    """Offline T7 test: fake .mat + mock downloader verifies extract, axis reorder, delete, SHA256, and resume."""
    cellname_path = tmp_path / "WorkSpace_CellName.mat"
    _create_fake_cellname_mat(cellname_path)

    # Imaging group map matching 17 + 11 + 18
    group_map = {}
    for i in range(4, 50):
        emb = f"Sample{i:02d}"
        if 4 <= i <= 20:
            group_map[emb] = 1
        elif (21 <= i <= 25) or (34 <= i <= 39):
            group_map[emb] = 2
        else:
            group_map[emb] = 3

    calls: list[int] = []

    def mock_download(frame_idx: int, dest: Path) -> Path:
        calls.append(frame_idx)
        _create_fake_dataset_mat(dest, frame_offset=0.1 * frame_idx)
        return dest

    out_dir = tmp_path / "derived_sd1"
    staging_dir = tmp_path / "staging"
    ledger_path = out_dir / "batch_sha256_ledger.json"

    # First run: frames 2 and 3
    recs1 = run_sd1_batch_pipeline(
        frame_indices=[2, 3],
        output_dir=out_dir,
        cellname_mat_path=cellname_path,
        imaging_group_map=group_map,
        download_fn=mock_download,
        staging_dir=staging_dir,
        ledger_path=ledger_path,
        delete_mat_after_extract=True,
    )
    assert calls == [2, 3]
    assert [r.status for r in recs1] == ["processed", "processed"]
    assert all(r.mat_sha256 is not None and len(r.mat_sha256) == 64 for r in recs1)
    assert all(len(r.csv_sha256) == 64 for r in recs1)
    # Verify .mat files were deleted after extraction
    assert list(staging_dir.glob("*.mat")) == []

    # Verify extracted CSV contents and axis reordering (dv, ap, lr) -> (ap, lr, dv)
    df2 = pd.read_csv(out_dir / "frame_02.csv")
    assert list(df2.columns) == ["embryo", "frame_idx", "imaging_group", "cell", "ap", "lr", "dv"]
    assert len(df2) == 46 * 4
    s04_aba = df2[(df2["embryo"] == "Sample04") & (df2["cell"] == "ABa")].iloc[0]
    assert np.isclose(s04_aba["ap"], -15.0 + 0.2)
    assert np.isclose(s04_aba["lr"], 0.1 + 0.2)
    assert np.isclose(s04_aba["dv"], 2.5 + 0.2)

    # Verify ledger persisted both mat_sha256 and csv_sha256
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert "frame_02" in ledger and "frame_03" in ledger
    assert ledger["frame_02"]["mat_sha256"] == recs1[0].mat_sha256

    # Second run (resume): frames 2, 3, 4 -> 2 & 3 skipped, only 4 downloaded
    recs2 = run_sd1_batch_pipeline(
        frame_indices=[2, 3, 4],
        output_dir=out_dir,
        cellname_mat_path=cellname_path,
        imaging_group_map=group_map,
        download_fn=mock_download,
        staging_dir=staging_dir,
        ledger_path=ledger_path,
        delete_mat_after_extract=True,
    )
    assert calls == [2, 3, 4]
    assert [r.status for r in recs2] == ["skipped_existing", "skipped_existing", "processed"]
    assert recs2[0].mat_sha256 == recs1[0].mat_sha256


def test_real_standard_ds1_frame1_and_imaging_params() -> None:
    cfg = load_config()
    if not cfg.standard_ds1_frame1_mat.is_file() or not cfg.supplementary_data_1_xlsx.is_file():
        pytest.skip("Local Standard Dataset 1 or Supplementary Data 1 not available")

    img_df = read_imaging_parameters(cfg.supplementary_data_1_xlsx)
    assert len(img_df) == 46
    assert list(img_df["embryo"]) == list(EXPECTED_EMBRYOS_46)
    counts = img_df["imaging_group"].value_counts().sort_index().to_dict()
    assert counts == {1: 17, 2: 11, 3: 18}

    grp_map = dict(zip(img_df["embryo"], img_df["imaging_group"]))
    df1 = extract_standard_ds1_frame(
        dataset_mat_path=cfg.standard_ds1_frame1_mat,
        cellname_mat_path=cfg.standard_ds1_cellname_mat,
        frame_idx=1,
        imaging_group_map=grp_map,
    )
    val = validate_sd1_frame_df(df1, frame_idx=1)
    assert val["n_embryos"] == 46
    assert val["n_rows"] == 46 * 4
    assert set(val["cell_stats"].keys()) == {"ABa", "ABp", "EMS", "P2"}
    assert val["imaging_group_counts"] == {1: 17, 2: 11, 3: 18}

    # Verify AP and DV quantitative expectations (M0 spec Section 5 T7)
    assert -16.5 < val["cell_stats"]["ABa"]["ap_mean"] < -13.5
    assert 17.5 < val["cell_stats"]["P2"]["ap_mean"] < 20.5
    assert val["cell_stats"]["ABp"]["dv_mean"] > 0.0
    assert val["cell_stats"]["EMS"]["dv_mean"] < 0.0
