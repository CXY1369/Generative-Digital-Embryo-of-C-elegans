"""Build local viewer assets for the allowlisted Sample04 SegCell frames."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from embryo4d.config import load_config
from embryo4d.io.cshaper import list_segcell_files, read_name_dictionary, read_segcell_labels
from embryo4d.manifest import sha256_file
from embryo4d.viz.glb import SCENE_AXES, to_scene, write_glb
from embryo4d.viz.meshes import cell_step, frame_meshes

EMBRYO = 'Sample04'
PROBE_FRAMES = (1, 75, 150)
SIZE_LIMIT = 400_000_000


def cell_index(cells, known_names):
    result = {}
    for row in cells.itertuples(index=False):
        founder = row.founder if pd.notna(row.founder) and row.founder else 'early'
        result[row.cell] = dict(
            group=founder if row.cell in known_names else 'unnamed',
            mother=row.mother if pd.notna(row.mother) and row.mother else None,
            birth_frame=int(row.birth_frame), end_frame=int(row.end_frame),
        )
    return result


def _build_frame(task):
    frame, raw, output, names, voxel, rotation, origin = task
    try:
        labels = read_segcell_labels(raw)
        meshes = frame_meshes(labels, names, voxel, rotation, origin)
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f'Frame {frame}: {exc}') from exc
    file = f'frame_{frame:03}.glb'
    count = write_glb(output / file, meshes, extras={'embryo': EMBRYO, 'frame': frame})
    return dict(
        frame=frame, n_cells=len(meshes), n_unnamed=sum(m['name'] is None for m in meshes), file=file,
        bytes=count, triangles=sum(len(m['faces']) for m in meshes),
        steps=dict(sorted(Counter(m['step'] for m in meshes).items())),
        fallback=sum(m['step'] < cell_step(m['n_voxels']) for m in meshes),
        names=[m['name'] or f"unnamed_{m['label']}" for m in meshes],
    )


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')


def _build(frames, cfg, files, names, transform, output, *, workers):
    tasks = [(f, files[f], output, names, cfg.seg_voxel_um,
              np.array(transform['rotation_seg_to_body']), np.array(transform['origin_um'])) for f in frames]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_build_frame, tasks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--embryo', required=True, choices=[EMBRYO])
    parser.add_argument('--frames', required=True)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    cfg = load_config()
    files = list_segcell_files(cfg.dataset_g_dir, args.embryo)
    selected = list(files)
    if args.frames != 'all':
        try:
            lo, hi = map(int, args.frames.split('-'))
        except ValueError:
            parser.error('--frames must be all or a-b')
        selected = list(range(lo, hi + 1))
        if not selected or not set(selected) <= files.keys():
            parser.error('Frame range is empty or unavailable')
    names = read_name_dictionary(cfg.dataset_g_dir / 'name_dictionary.csv')
    transform = json.loads((cfg.derived_dir / 'transforms/Sample04.json').read_text())
    if args.probe:
        with TemporaryDirectory(prefix='embryo4d-viewer-probe-') as tmp:
            results = _build(PROBE_FRAMES, cfg, files, names, transform, Path(tmp), workers=3)
        bounds = np.interp(np.arange(1, 151), PROBE_FRAMES, [r['bytes'] for r in results])
        for row in results:
            print(json.dumps({k: v for k, v in row.items() if k != 'names'}), flush=True)
        estimate = int(round(bounds.sum()))
        print(f'Estimated 150-frame GLB bytes: {estimate:,}', flush=True)
        return int(estimate > SIZE_LIMIT)

    output = cfg.repo_root / 'viewer/data/Sample04'
    if output.exists() and not args.force:
        parser.error(f'Output exists: {output}')
    start = datetime.now(timezone.utc).isoformat()
    traj, cells, events = (
        table.loc[table.embryo.eq(EMBRYO)].copy() for table in (
            pd.read_csv(cfg.derived_dir / f'{file}.csv') for file in ('trajectories', 'cells', 'events')
        )
    )
    times = traj.groupby('frame').t_min.first()
    nuclei = {}
    for frame, rows in traj[traj.frame.isin(selected)].groupby('frame'):
        points = to_scene(rows[['ap', 'lr', 'dv']].to_numpy())
        nuclei[str(frame)] = [[name, *point] for name, point in zip(rows.cell, points.tolist(), strict=True)]
    divisions = [
        dict(birth_frame=int(row.birth_frame), frame_t_min=float(times[row.birth_frame]),
             t_div_min=float(row.t_div_min), mother=row.mother, daughters=[row.daughter_1, row.daughter_2])
        for row in events[events.birth_frame.isin(selected)].itertuples(index=False)
    ]
    data = dict(embryo=EMBRYO, source='CShaper SegCell', voxel_um=cfg.seg_voxel_um,
                units='um', axes=SCENE_AXES, cells=cell_index(cells, set(names.values())),
                divisions=divisions, nuclei=nuclei)
    code = ['src/embryo4d/viz/meshes.py', 'src/embryo4d/viz/glb.py', 'scripts/build_viewer_data.py']
    manifest = dict(
        code_sha256={name: sha256_file(cfg.repo_root / name) for name in code}, input_frames=len(selected),
        commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=cfg.repo_root, text=True).strip(),
        started_at=start,
    )
    with TemporaryDirectory(dir=output.parent, prefix='.Sample04-build-') as tmp:
        stage = Path(tmp)
        rows = _build(selected, cfg, files, names, transform, stage, workers=6)
        for row in rows:
            for name in row['names']:
                if name not in data['cells']:
                    data['cells'][name] = dict(group='unnamed' if name.startswith('unnamed_') else 'early',
                                               mother=None, birth_frame=None, end_frame=None)
        data['frames'] = [dict(**{k: row[k] for k in ('frame', 'n_cells', 'n_unnamed', 'file', 'bytes')},
                               t_min=float(times[row['frame']])) for row in rows]
        manifest.update(finished_at=datetime.now(timezone.utc).isoformat(),
                        step_fallbacks={row['frame']: row['fallback'] for row in rows})
        _write_json(stage / 'index.json', data)
        _write_json(stage / 'manifest.json', manifest)
        output.mkdir(exist_ok=args.force)
        for path in stage.iterdir():
            path.replace(output / path.name)
    print(f'{len(rows)} frames, {sum(row["bytes"] for row in rows):,} GLB bytes, '
          f'{sum(row["fallback"] for row in rows)} step fallbacks', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
