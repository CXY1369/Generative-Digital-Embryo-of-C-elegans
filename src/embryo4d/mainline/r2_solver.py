"""Run the existing SimuCell3D binding with bounded, disposable geometry I/O."""

import csv
from contextlib import suppress
import glob
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

IMAGE = "simucell3d_docker_img:latest"
IMAGE_ID = "sha256:73ca108fe924ab5844d48f452a261787872e4a6f3271ecfedf0599609ac82a36"
TMPFS_BYTES = 150 * 1024**2
BEGIN = b"R2_INITIALIZER_BEGIN"
RESULT = b"R2_RESULT "


def write_input(stream, meshes):
    """Write legacy VTK 4.2 polyhedra, one type-0 cell per sorted lineage name."""
    names = tuple(sorted(meshes))
    if not names:
        raise ValueError("no input cells")
    stream.write("# vtk DataFile Version 4.2\nCShaper R2 phase 1, meters\nASCII\nDATASET UNSTRUCTURED_GRID\n")
    stream.write(f"POINTS {sum(len(meshes[n][0]) for n in names)} double\n")
    for name in names:
        stream.writelines(" ".join(format(v, ".17g") for v in point) + "\n"
                          for point in meshes[name][0])
    size = sum(2 + 4 * len(meshes[n][1]) for n in names)
    stream.write(f"CELLS {len(names)} {size}\n")
    offset = 0
    for name in names:
        vertices, faces = meshes[name]
        stream.write(f"{1 + 4 * len(faces)} {len(faces)}")
        for a, b, c in faces:
            stream.write(f" 3 {offset+a} {offset+b} {offset+c}")
        stream.write("\n")
        offset += len(vertices)
    stream.write(f"CELL_TYPES {len(names)}\n" + "42\n" * len(names))
    stream.write(f"CELL_DATA {len(names)}\nFIELD FieldData 1\ncell_type_id 1 {len(names)} int\n")
    stream.write(" ".join("0" for _ in names) + "\n")
    return names


def compare_nodes(before, after):
    """Compare exact stored nodes, and point clouds when indices may differ."""
    import numpy as np
    from scipy.spatial import cKDTree

    rows = []
    for name in sorted(before.keys() | after.keys()):
        if name not in before or name not in after:
            rows.append(dict(cell=name, same_counts=False, bitwise_equal=False, same_faces=False))
            continue
        a, fa = before[name]
        b, fb = after[name]
        same_counts = a.shape == b.shape
        bits = same_counts and np.array_equal(a.view(np.uint64), b.view(np.uint64))
        same_faces = np.array_equal(fa, fb)
        if same_counts:
            displacement = np.linalg.norm(a - b, axis=1) * 1e6
            changed = int(np.any(a.view(np.uint64) != b.view(np.uint64), axis=1).sum())
            indexed_max = float(displacement.max())
            indexed_rms = float(np.sqrt(np.mean(displacement**2)))
        else:
            changed = indexed_max = indexed_rms = None
        distances = (np.zeros(1) if bits else
                     np.r_[cKDTree(a).query(b)[0], cKDTree(b).query(a)[0]] * 1e6)
        rows.append(dict(cell=name, nodes_first=len(a), nodes_second=len(b),
                         same_counts=same_counts, bitwise_equal=bool(bits), same_faces=bool(same_faces),
                         changed_nodes=changed, index_max_um=indexed_max, index_rms_um=indexed_rms,
                         nearest_max_um=float(distances.max()),
                         nearest_rms_um=float(np.sqrt(np.mean(distances**2)))))
    return dict(same_counts=all(r["same_counts"] for r in rows),
                bitwise_equal=bool(rows) and all(r["bitwise_equal"] for r in rows),
                same_faces=bool(rows) and all(r["same_faces"] for r in rows),
                changed_nodes=sum(r.get("changed_nodes") or 0 for r in rows),
                index_max_um=max((r.get("index_max_um") or 0 for r in rows), default=0.)
                if all(r["same_counts"] for r in rows) else None,
                nearest_max_um=max((r.get("nearest_max_um") or 0 for r in rows), default=0.)), rows


def _parameter(xml, key):
    return re.search(fr"<{key}>\s*([^<]+?)\s*</{key}>", xml)[1]


def _binding_parameters(binding, template, root, steps, remesh, weak, min_edge_um, dt_s):
    numerical = template.split("<numerical_parameters>", 1)[1].split("</numerical_parameters>", 1)[0]
    epithelial = template.split("<cell_type>", 1)[1].split("</cell_type>", 1)[0]
    sim = binding.global_simulation_parameters()
    sim.input_mesh_path_ = str(root / "input.vtk")
    sim.output_folder_path_ = str(root / "results")
    sim.perform_initial_triangulation_ = remesh
    sim.enable_edge_swap_operation_ = bool(int(_parameter(numerical, "enable_edge_swap_operation")))
    fields = dict(damping_coefficient_="damping_coefficient", time_step_="time_step",
                  min_edge_len_="min_edge_length", contact_cutoff_adhesion_="contact_cutoff_adhesion",
                  contact_cutoff_repulsion_="contact_cutoff_repulsion")
    for attribute, tag in fields.items():
        setattr(sim, attribute, float(_parameter(numerical, tag)))
    if min_edge_um is not None:
        sim.min_edge_len_ = min_edge_um * 1e-6
    if dt_s is not None:
        sim.time_step_ = dt_s
    sim.simulation_duration_ = (steps - .25) * sim.time_step_ if steps else 0.
    sim.sampling_period_ = (steps + 1) * sim.time_step_
    cell = binding.cell_type_parameters()
    cell.name_ = _parameter(epithelial, "cell_type_name")
    cell.global_type_id_ = int(_parameter(epithelial, "global_cell_id"))
    fields = dict(mass_density_="cell_mass_density", bulk_modulus_="cell_bulk_modulus",
                  max_pressure_="max_inner_pressure", area_elasticity_modulus_="area_elasticity_modulus",
                  target_isoperimetric_ratio_="target_isoperimetric_ratio",
                  angle_regularization_factor_="angle_regularization_factor", min_vol_="min_vol",
                  surface_coupling_max_curvature_="surface_coupling_max_curvature")
    for attribute, tag in fields.items():
        setattr(cell, attribute, float(_parameter(epithelial, tag)))
    cell.initial_pressure_ = 0.
    cell.avg_growth_rate_ = cell.std_growth_rate_ = cell.std_division_vol_ = 0.
    cell.avg_division_vol_ = float("inf")
    strengths = []
    for body in re.findall(r"<face_type>(.*?)</face_type>", epithelial, re.S):
        face = binding.face_type_parameters()
        face.name_ = _parameter(body, "face_type_name")
        face.face_type_global_id_ = int(_parameter(body, "global_face_id"))
        face.surface_tension_ = float(_parameter(body, "surface_tension"))
        face.bending_modulus_ = float(_parameter(body, "bending_modulus"))
        face.adherence_strength_ = 0. if weak else float(_parameter(body, "adherence_strength"))
        face.repulsion_strength_ = 0. if weak else float(_parameter(body, "repulsion_strength"))
        strengths.append((face.name_, face.adherence_strength_, face.repulsion_strength_))
        cell.add_face_type(face)
    qc = dict(dt_s=sim.time_step_, min_edge_um=sim.min_edge_len_ * 1e6,
              face_strengths=strengths, duration_s=sim.simulation_duration_)
    return sim, [cell], qc


def _container_run(steps, remesh, weak, min_edge_um, dt_s):
    """Container entry point. Standard library and the preinstalled binding only."""
    paths = glob.glob("/app/container_build/bin/python_bindings/simucell3d_python_wrapper*.so")
    if len(paths) != 1:
        raise RuntimeError("expected a single Python binding in the pinned image")
    sys.path.insert(0, str(Path(paths[0]).parent))
    import simucell3d_python_wrapper as binding

    with TemporaryDirectory(dir="/tmp", prefix="r2_phase1_") as temp:
        root = Path(temp)
        initial_free = os.statvfs(root)
        source = sys.stdin.buffer.read()
        (root / "input.vtk").write_bytes(source)
        del source
        sim, cells, qc = _binding_parameters(
            binding, Path("/app/parameters_default_dynamic.xml").read_text(), root, steps, remesh, weak,
            min_edge_um, dt_s,
        )
        print(BEGIN.decode(), flush=True)
        start = perf_counter()
        runner = binding.simucell3d_wrapper(sim, cells, True, 1)
        result = runner.get_simulation_outputs()
        qc["binding_s"] = perf_counter() - start
        stat = os.statvfs(root)
        qc["peak_tmpfs_bytes"] = (initial_free.f_bfree - stat.f_bfree) * stat.f_frsize
        qc["tmpfs_cap_bytes"] = stat.f_blocks * stat.f_frsize
        qc["files_removed"] = {str(path.relative_to(root)): path.stat().st_size
                               for path in root.rglob("*") if path.is_file()}
        qc["solver_output_bytes"] = sum(size for path, size in qc["files_removed"].items()
                                        if path.startswith("results/"))
        qc["solver_status"] = result.RETURN_CODE_
        if result.RETURN_CODE_:
            qc["error"] = result.error_message_
            qc["cells"] = []
        else:
            statistics = list(csv.DictReader(io.StringIO(result.cell_statistics_)))
            qc["executed_steps"] = max(int(r["iteration"]) for r in statistics)
            qc["cells"] = [(c.get_id(), c.get_node_coord_lst(), c.get_face_point_ids())
                           for c in result.cell_lst_]
    print(RESULT.decode() + json.dumps(qc, allow_nan=False, separators=(",", ":")), flush=True)


def run_solver(vtk, names, steps, *, remesh=False, weak=False, min_edge_um=None, dt_s=None,
               timeout_s=240):
    """Stream input and exact double coordinates. Do not mount a host directory."""
    import numpy as np

    start = perf_counter()
    container_name = f"r2-phase1-{os.getpid()}-{int(start * 1e6)}"
    command = ["docker", "run", "--rm", "--pull=never", "--network=none", "--read-only", "--log-driver=none",
               "--cpus=1", "--env", "OMP_NUM_THREADS=1", "--env", "OMP_THREAD_LIMIT=1",
               "--tmpfs", f"/tmp:rw,noexec,nosuid,size={TMPFS_BYTES}", "--name", container_name,
               "--entrypoint", "/usr/bin/timeout", "-i", IMAGE_ID, "--kill-after=10s", f"{timeout_s}s",
               "python3", "-u", "-c", Path(__file__).read_text(), str(steps), str(int(remesh)), str(int(weak)),
               "" if min_edge_um is None else str(min_edge_um), "" if dt_s is None else str(dt_s)]
    payload, init_started, read_seconds = None, None, None
    last_iteration = None
    diagnostics = []
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT) as process:
        try:
            process.stdin.write(vtk)
        except BrokenPipeError:
            pass
        finally:
            with suppress(BrokenPipeError):
                process.stdin.close()
        for line in process.stdout:
            if line.startswith(RESULT):
                payload = json.loads(line[len(RESULT):])
            elif line.rstrip() == BEGIN:
                init_started = perf_counter()
            elif init_started is not None and line.startswith(b"The output folder is:"):
                read_seconds = perf_counter() - init_started
            elif line.startswith(b"Progression "):
                iteration = re.search(rb"iteration: (\d+)", line)
                if iteration:
                    last_iteration = int(iteration[1])
            else:
                diagnostics = (diagnostics + [line.decode(errors="replace").strip()])[-8:]
        status = process.wait()
    elapsed = perf_counter() - start
    if status or payload is None:
        return {}, dict(status="container_error", container_status=status, wall_s=elapsed,
                        input_bytes=len(vtk), read_init_s=read_seconds, image_id=IMAGE_ID,
                        last_progress_iteration=last_iteration, error=" | ".join(diagnostics))
    entries = payload.pop("cells")
    qc = payload | dict(wall_s=elapsed, read_init_s=read_seconds, input_bytes=len(vtk), image_id=IMAGE_ID,
                        status="ok", container_status=status, last_progress_iteration=last_iteration)
    if payload["solver_status"] or payload.get("executed_steps") != steps:
        return {}, qc | dict(status="solver_error")
    if sorted(entry[0] for entry in entries) != list(range(len(names))):
        return {}, qc | dict(status="roster_error", exported_ids=";".join(str(e[0]) for e in entries))
    return {names[i]: (np.asarray(points, dtype=np.float64), np.asarray(faces, dtype=np.int64))
            for i, points, faces in entries}, qc


if __name__ == "__main__":
    steps, remesh, weak = map(int, sys.argv[1:4])
    min_edge_um = float(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] else None
    dt_s = float(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else None
    _container_run(steps, bool(remesh), bool(weak), min_edge_um, dt_s)
