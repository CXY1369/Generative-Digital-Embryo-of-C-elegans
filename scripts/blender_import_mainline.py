"""Build an animated blend from a completed R1 export using Blender 4.x.

From a new Blender process:
    blender --background --factory-startup --python blender_import_mainline.py -- --input /path/to/r1
"""

import argparse
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector


LABELS = {"force_on": "Force on", "force_off": "Force off", "observed": "Observed membrane"}
COLORS = {
    "AB": (.18, .60, .83), "MS": (.77, .34, .16), "E": (.30, .66, .33),
    "C": (.61, .40, .82), "D": (.85, .61, .20), "P": (.79, .30, .49),
    "other": (.46, .60, .70),
}
FONT_PATHS = (
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
)
GAP = 67


def point_at(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def make_materials():
    result = {}
    for name, rgb in COLORS.items():
        material = bpy.data.materials.new(f"Lineage {name}")
        material.diffuse_color = (*rgb, 1)
        material.use_nodes = True
        shader = material.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = (*rgb, 1)
        shader.inputs["Roughness"].default_value = .55
        result[name] = material
    return result


def import_frame(scene, file, number, offset, name, materials):
    collection = bpy.data.collections.new(f"{name} · {number}")
    scene.collection.children.link(collection)
    before = set(bpy.data.objects)
    result = bpy.ops.import_scene.gltf(filepath=str(file))
    if "FINISHED" not in result:
        raise RuntimeError(f"Import failed: {file}")
    objects = set(bpy.data.objects) - before
    for obj in objects:
        for original in list(obj.users_collection):
            original.objects.unlink(obj)
        collection.objects.link(obj)
        cell = obj.name.split(".", 1)[0]
        if obj.parent is None:
            obj.location.x += offset
        if obj.type == "MESH":
            group = next((prefix for prefix in COLORS if cell.startswith(prefix)), "other")
            obj.data.materials.clear()
            obj.data.materials.append(materials[group])
        for frame, hidden in [(number - 1, True), (number, False), (number + 1, True)]:
            obj.hide_viewport = obj.hide_render = hidden
            obj.keyframe_insert("hide_viewport", frame=frame)
            obj.keyframe_insert("hide_render", frame=frame)


def add_light(scene, name, location, energy, size):
    light = bpy.data.lights.new(name, "AREA")
    light.energy = energy
    light.shape = "DISK"
    light.size = size
    obj = bpy.data.objects.new(name, light)
    scene.collection.objects.link(obj)
    obj.location = location
    point_at(obj, (0, 0, 0))


def add_caption(scene, camera, name, value, x, y, size, material, font=None):
    data = bpy.data.curves.new(name, "FONT")
    data.body, data.size, data.align_x = value, size, "CENTER"
    if font:
        data.font = font
    data.materials.append(material)
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.parent = camera
    obj.location = (x, y, -200)


def presentation(scene, disclaimer, font_path):
    camera = bpy.data.objects.new("Synchronized tracks", bpy.data.cameras.new("Synchronized tracks"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.location = (0, -245, 44)
    point_at(camera, (0, 0, 0))
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 208
    camera.data.clip_end = 600
    scene.world = bpy.data.worlds.new("R1 background")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs["Color"].default_value = (.11, .15, .21, 1.)
    add_light(scene, "Key", (0, -85, 115), 190000, 90)
    add_light(scene, "Fill", (-100, -65, 40), 95000, 80)
    add_light(scene, "Rim", (85, 60, 100), 110000, 80)
    scene.render.resolution_x, scene.render.resolution_y = 1920, 660
    scene.render.resolution_percentage = 100
    scene.render.fps = 4

    caption = bpy.data.materials.new("Caption")
    caption.use_nodes = True
    shader = caption.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Emission Color"].default_value = (.8, .9, 1., 1.)
    shader.inputs["Emission Strength"].default_value = 1.
    fonts = [font_path] if font_path else map(Path, FONT_PATHS)
    font = None
    for path in fonts:
        if path.is_file():
            try:
                font = bpy.data.fonts.load(str(path))
                break
            except RuntimeError:
                if font_path is not None:
                    raise
    caption_text = disclaimer if font else (
        "R1 prototype / Development data / No validation claim"
        " / Predicted shapes are nuclear power partitions"
    )
    add_caption(scene, camera, "Development disclaimer", caption_text, 0, -26, 3, caption, font)
    for i, label in enumerate(LABELS.values()):
        add_caption(scene, camera, label, label, (i - 1) * GAP, 23, 3.5, caption)
    text = bpy.data.texts.new("R1 声明")
    text.write(disclaimer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--font", type=Path, help="Optional CJK font for the camera caption")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    output = args.input.resolve() / "mainline_r1.blend"
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    manifest = json.loads((args.input / "index.json").read_text(encoding="utf-8"))

    # A dedicated scene leaves the startup scene and its objects available.
    scene = bpy.data.scenes.new("R1 · Sample05")
    bpy.context.window.scene = scene
    materials = make_materials()
    scene.frame_start, scene.frame_end = 1, len(manifest["frames"])
    for number, entry in enumerate(manifest["frames"], 1):
        scene.frame_set(number)
        if number == 1 or number == scene.frame_end:
            scene.timeline_markers.new(f"Source {entry['frame']} / {entry['n_nuclei']} nuclei", frame=number)
        for i, arm in enumerate(manifest["arms"]):
            import_frame(scene, args.input / entry["arms"][arm]["glb"], number,
                         (i - 1) * GAP, LABELS[arm], materials)
    presentation(scene, manifest["disclaimer"], args.font)
    scene.frame_set(1)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
    bpy.ops.wm.save_as_mainfile(filepath=str(output))


if __name__ == "__main__":
    main()
