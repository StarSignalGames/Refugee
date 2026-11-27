"""Builds the skeletal test scene and exports it with the Refugee exporter.

Run from the repository root (Blender in background, no UI):

    "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" -b --factory-startup \
        --python BlenderXPort/scenes/make_skeletaltest.py -- RefugeeLab/assets/skeletaltest

It writes into the given folder:
    skeletaltest.rfmesh   the static scene (a textured floor)
    hero.rfskel           the character: skinned mesh, 13-bone rig, animations Idle, Walk, Wave
    skeletaltest.blend    the Blender scene, to open and edit
    Floor_Concrete_*.png  the floor's maps (copied from earlytest)
    Character_BaseColor.png

The character is a low-poly figure made of boxes. Each box is cut along its length and its
vertices are weighted to the nearest one or two bones of its body part, so elbows, knees and the
torso bend smoothly. Blender is Z up and the character faces -Y.
"""

import math
import os
import shutil
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "addons"))

from refugee_xport import collect, collect_skeletal, skeletal  # noqa: E402
from refugee_xport import format as rfmt  # noqa: E402

OUT_DIR = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
EARLYTEST = os.path.join(OUT_DIR, "..", "earlytest")
FPS = 24

# name, head, tail, parent
BONES = [
    ("hips", (0, 0, 0.92), (0, 0, 1.05), None),
    ("spine", (0, 0, 1.05), (0, 0, 1.30), "hips"),
    ("chest", (0, 0, 1.30), (0, 0, 1.52), "spine"),
    ("neck", (0, 0, 1.52), (0, 0, 1.62), "chest"),
    ("head", (0, 0, 1.62), (0, 0, 1.88), "neck"),
    ("upper_arm.L", (0.19, 0, 1.47), (0.44, 0, 1.47), "chest"),
    ("forearm.L", (0.44, 0, 1.47), (0.70, 0, 1.47), "upper_arm.L"),
    ("upper_arm.R", (-0.19, 0, 1.47), (-0.44, 0, 1.47), "chest"),
    ("forearm.R", (-0.44, 0, 1.47), (-0.70, 0, 1.47), "upper_arm.R"),
    ("thigh.L", (0.10, 0, 0.92), (0.10, 0, 0.50), "hips"),
    ("shin.L", (0.10, 0, 0.50), (0.10, 0, 0.08), "thigh.L"),
    ("thigh.R", (-0.10, 0, 0.92), (-0.10, 0, 0.50), "hips"),
    ("shin.R", (-0.10, 0, 0.50), (-0.10, 0, 0.08), "thigh.R"),
]

# Body parts: box min, box max, long axis (0 x, 2 z), cuts along it, bones that may move it.
PARTS = [
    ((-0.17, -0.10, 0.88), (0.17, 0.10, 1.52), 2, 6, ["hips", "spine", "chest"]),
    ((-0.05, -0.05, 1.50), (0.05, 0.05, 1.63), 2, 1, ["neck"]),
    ((-0.11, -0.12, 1.62), (0.11, 0.12, 1.88), 2, 1, ["head"]),
    ((0.17, -0.05, 1.42), (0.72, 0.05, 1.52), 0, 8, ["upper_arm.L", "forearm.L"]),
    ((-0.72, -0.05, 1.42), (-0.17, 0.05, 1.52), 0, 8, ["upper_arm.R", "forearm.R"]),
    ((0.03, -0.07, 0.06), (0.17, 0.07, 0.92), 2, 8, ["thigh.L", "shin.L"]),
    ((-0.17, -0.07, 0.06), (-0.03, 0.07, 0.92), 2, 8, ["thigh.R", "shin.R"]),
    ((0.03, -0.20, 0.00), (0.17, 0.07, 0.08), 0, 0, ["shin.L"]),
    ((-0.17, -0.20, 0.00), (-0.03, 0.07, 0.08), 0, 0, ["shin.R"]),
]


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.render.fps_base = 1.0
    return scene


def textured_material(name, image_path):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    principled = next(n for n in nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = bpy.data.images.load(image_path)
    material.node_tree.links.new(texture.outputs["Color"], principled.inputs["Base Color"])
    return material


def make_character_texture(path):
    """A 64x64 colour texture: a blue-grey suit with lighter bands, so movement is easy to read."""
    size = 64
    image = bpy.data.images.new("Character_BaseColor", size, size)
    pixels = []
    for y in range(size):
        for x in range(size):
            band = (y // 8) % 2
            base = (0.18, 0.32, 0.55) if band else (0.75, 0.62, 0.38)
            shade = 0.85 + 0.15 * ((x // 8) % 2)
            pixels.extend((base[0] * shade, base[1] * shade, base[2] * shade, 1.0))
    image.pixels = pixels
    image.filepath_raw = path
    image.file_format = "PNG"
    image.save()


def distance_to_segment(p, a, b):
    ab = b - a
    t = max(0.0, min(1.0, (p - a).dot(ab) / ab.length_squared))
    return (p - (a + ab * t)).length


def build_character(material):
    bones = {name: (Vector(head), Vector(tail)) for name, head, tail, _ in BONES}
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    deform = bm.verts.layers.deform.verify()
    bone_order = [name for name, *_ in BONES]

    for low, high, axis, cuts, part_bones in PARTS:
        # New vertices are appended, so this part's are the ones from here on. (Comparing sets of
        # BMVert wrappers is not reliable: bmesh operators can reallocate them.)
        start = len(bm.verts)
        made = bmesh.ops.create_cube(bm, size=1.0, calc_uvs=True)
        low, high = Vector(low), Vector(high)
        for v in made["verts"]:
            v.co = Vector(low[i] + (v.co[i] + 0.5) * (high[i] - low[i]) for i in range(3))
        if cuts:
            edges = {e for v in made["verts"] for e in v.link_edges}
            along = [e for e in edges if abs((e.verts[0].co - e.verts[1].co)[axis]) > 1e-6]
            bmesh.ops.subdivide_edges(bm, edges=along, cuts=cuts, use_grid_fill=True)
        bm.verts.ensure_lookup_table()
        for v in bm.verts[start:]:
            # Weight each vertex to its part's nearest one or two bones, smoothly by distance.
            scored = []
            for name in part_bones:
                head, tail = bones[name]
                d = distance_to_segment(v.co, head, tail)
                scored.append((1.0 / (d + 0.02) ** 4, name))
            scored.sort(reverse=True)
            scored = scored[:2]
            total = sum(w for w, _ in scored)
            for w, name in scored:
                v[deform][bone_order.index(name)] = w / total

    mesh = bpy.data.meshes.new("HeroMesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("HeroBody", mesh)
    bpy.context.scene.collection.objects.link(obj)
    for name in bone_order:
        obj.vertex_groups.new(name=name)
    obj.data.materials.append(material)
    return obj


def build_armature():
    data = bpy.data.armatures.new("HeroRig")
    armature = bpy.data.objects.new("Hero", data)
    bpy.context.scene.collection.objects.link(armature)
    bpy.context.view_layer.objects.active = armature
    armature.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for name, head, tail, parent in BONES:
        bone = data.edit_bones.new(name)
        bone.head, bone.tail, bone.roll = head, tail, 0.0
        if parent:
            bone.parent = data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    for pose_bone in armature.pose.bones:
        pose_bone.rotation_mode = "QUATERNION"
    return armature


def rotation(*turns):
    """Armature-space rotation: (axis, degrees) pairs, applied first to last."""
    result = Matrix.Identity(3)
    for axis, degrees in turns:
        result = Matrix.Rotation(math.radians(degrees), 3, axis) @ result
    return result


def key_pose(armature, frame, pose):
    """Keys every bone at `frame`: the bones in `pose` turned by their armature-space rotation
    (about their own head, relative to their parent), the others at rest."""
    for pose_bone in armature.pose.bones:
        rest = pose_bone.bone.matrix_local.to_3x3()
        turn = pose.get(pose_bone.name, Matrix.Identity(3))
        pose_bone.rotation_quaternion = (rest.inverted() @ turn @ rest).to_quaternion()
        pose_bone.keyframe_insert("rotation_quaternion", frame=frame, group=pose_bone.name)


def make_action(armature, name, length, keys):
    """An action of `length` frames (1 to length + 1, the last equal to the first, so it loops)."""
    action = bpy.data.actions.new(name)
    action.use_fake_user = True
    armature.animation_data.action = action
    for frame, pose in keys:
        key_pose(armature, frame, pose)
    key_pose(armature, length + 1, keys[0][1])
    action.use_frame_range = True
    action.frame_start, action.frame_end = 1, length + 1
    return action


ARMS_DOWN = {"upper_arm.L": rotation(("Y", 70)), "upper_arm.R": rotation(("Y", -70))}


def animations(armature):
    armature.animation_data_create()

    idle = []
    for frame, chest, head in [(1, 0, 0), (13, 2, 10), (25, 4, 0), (37, 2, -10)]:
        pose = dict(ARMS_DOWN)
        pose["chest"] = rotation(("X", -chest))
        pose["head"] = rotation(("Z", head))
        idle.append((frame, pose))
    make_action(armature, "Idle", 48, idle)

    walk = []
    # (frame, left thigh, right thigh, left shin, right shin): negative swings a leg forward (-Y).
    for frame, thigh_l, thigh_r, shin_l, shin_r in [(1, -25, 25, 5, 20), (9, 0, 0, 35, 5), (17, 25, -25, 20, 5), (25, 0, 0, 5, 35)]:
        arm = thigh_l * 0.8  # arms swing against the legs: left arm with the right leg
        walk.append(
            (
                frame,
                {
                    "thigh.L": rotation(("X", thigh_l)),
                    "thigh.R": rotation(("X", thigh_r)),
                    "shin.L": rotation(("X", shin_l)),
                    "shin.R": rotation(("X", shin_r)),
                    "upper_arm.L": rotation(("Y", 70), ("X", -arm)),
                    "upper_arm.R": rotation(("Y", -70), ("X", arm)),
                    "forearm.L": rotation(("X", -15)),
                    "forearm.R": rotation(("X", -15)),
                    "chest": rotation(("Z", -thigh_l * 0.2)),
                },
            )
        )
    make_action(armature, "Walk", 32, walk)

    wave = []
    for frame, swing in [(1, 25), (9, 70), (17, 25), (25, 70), (33, 25), (41, 70)]:
        wave.append(
            (
                frame,
                {
                    "upper_arm.L": rotation(("Y", 70)),
                    "upper_arm.R": rotation(("Y", 60)),
                    "forearm.R": rotation(("Y", swing)),
                    "head": rotation(("Z", -12)),
                },
            )
        )
    make_action(armature, "Wave", 48, wave)
    armature.animation_data.action = bpy.data.actions["Idle"]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    scene = reset()
    for kind in ("BaseColor", "Normal", "Roughness", "Metallic"):
        name = f"Floor_Concrete_{kind}.png"
        shutil.copyfile(os.path.join(EARLYTEST, name), os.path.join(OUT_DIR, name))
    make_character_texture(os.path.join(OUT_DIR, "Character_BaseColor.png"))

    bpy.ops.mesh.primitive_plane_add(size=12.0)
    floor = bpy.context.active_object
    floor.name = "Floor"
    floor.data.materials.append(textured_material("Floor", os.path.join(OUT_DIR, "Floor_Concrete_BaseColor.png")))

    body = build_character(textured_material("Hero", os.path.join(OUT_DIR, "Character_BaseColor.png")))
    armature = build_armature()
    body.parent = armature
    modifier = body.modifiers.new("Armature", "ARMATURE")
    modifier.object = armature
    animations(armature)
    scene.frame_set(1)

    meshes, warnings = collect.collect_scene(bpy.context, OUT_DIR)
    with open(os.path.join(OUT_DIR, "skeletaltest.rfmesh"), "wb") as out:
        out.write(rfmt.to_bytes(meshes))
    data, skel_warnings = collect_skeletal.collect_armature(bpy.context, armature, OUT_DIR)
    with open(os.path.join(OUT_DIR, "hero.rfskel"), "wb") as out:
        out.write(skeletal.to_bytes(data))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT_DIR, "skeletaltest.blend"))

    for warning in warnings + skel_warnings:
        print(f"[skeletaltest] warning: {warning}")
    print(f"[skeletaltest] static meshes: {[m.name for m in meshes]}")
    print(
        f"[skeletaltest] {data.name}: {len(data.bones)} bones, {data.vertex_count} vertices, "
        f"{len(data.indices) // 3} triangles, animations "
        + ", ".join(f"{a.name} ({a.frame_count} frames @ {a.frame_rate:g} fps)" for a in data.animations)
    )


main()
