"""Builds the logo test scene ("Star Signal presents Antony Wells") and exports it with the Refugee scene exporter.

Run from the repository root (Blender in background, no UI):

    "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" -b --factory-startup \
        --python BlenderXPort/scenes/make_logo_scene.py -- RefugeeLab/assets/logo

Each word is its own mesh (STAR, SIGNAL, PRESENTS, ANTONY, WELLS). One camera, the scene camera, moves from word to word on
keyframes, looking at a focus empty; each word grows in as the camera reaches it; a point light fades in and a sun lights the
scene. Everything that has keyframes is exported to scene.rfanim, sampled at every frame, so the camera, the focus, the words and
the lights stay in sync.

Blender is Z up. The words stand in the XZ plane, readable from -Y, where the camera is.
"""

import glob
import math
import os
import sys

import bpy
from mathutils import Euler, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "addons"))

import refugee_xport  # noqa: E402

OUT_DIR = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
FPS = 24
LAST_FRAME = 240

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.name = "Star Signal presents Antony Wells"
scene.render.fps = FPS
scene.render.fps_base = 1.0
scene.frame_start = 1
scene.frame_end = LAST_FRAME


def material(name, colour, metallic=0.0, roughness=0.35):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (colour[0], colour[1], colour[2], 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def word(text, name, centre, size, mat):
    """A word as one mesh object, standing in the XZ plane (facing -Y)."""
    bpy.ops.object.text_add(location=(0, 0, 0))
    text_obj = bpy.context.object
    text_obj.data.body = text
    text_obj.data.size = size
    text_obj.data.align_x = "CENTER"
    text_obj.data.align_y = "CENTER"
    text_obj.data.extrude = 0.08
    text_obj.rotation_euler = Euler((math.radians(90), 0.0, 0.0))
    text_obj.location = Vector(centre)
    bpy.context.view_layer.objects.active = text_obj
    for other in bpy.context.selected_objects:
        other.select_set(False)
    text_obj.select_set(True)
    bpy.ops.object.convert(target="MESH")
    obj = bpy.context.object
    obj.name = name
    obj.data.name = name
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return obj


def keyframe_scale_in(obj, start, end):
    """The word grows from nothing to its full size between `start` and `end`."""
    full = obj.scale.copy()
    obj.scale = Vector((0.001, 0.001, 0.001))
    obj.keyframe_insert("scale", frame=start)
    obj.scale = full
    obj.keyframe_insert("scale", frame=end)


# Materials: warm gold for the title, cool white for the rest.
gold = material("Gold", (0.95, 0.72, 0.28), metallic=1.0, roughness=0.22)
steel = material("Steel", (0.82, 0.86, 0.92), metallic=1.0, roughness=0.3)
white = material("White", (0.96, 0.96, 0.98), metallic=0.0, roughness=0.5)

# The words, with where they stand and when they arrive.
words = [
    ("STAR", "STAR", (-2.6, 0.0, 3.6), 1.7, gold, 1),
    ("SIGNAL", "SIGNAL", (3.0, 0.0, 3.6), 1.7, gold, 12),
    ("PRESENTS", "PRESENTS", (0.0, 0.0, 1.4), 0.8, white, 60),
    ("ANTONY", "ANTONY", (0.0, 0.0, -0.8), 1.6, steel, 100),
    ("WELLS", "WELLS", (0.0, 0.0, -3.2), 1.6, steel, 130),
]
word_objects = {}
for text, name, centre, size, mat, arrive in words:
    obj = word(text, name, centre, size, mat)
    word_objects[name] = obj
    keyframe_scale_in(obj, arrive, arrive + 24)

# The camera's path: the focus (what it looks at) and the camera's place, one key per stop. The wide stop pulls back to see them all.
STOPS = [
    # frame, focus, distance behind the focus
    (1, word_objects["STAR"].location, 13.0),
    (48, word_objects["SIGNAL"].location, 13.0),
    (96, word_objects["PRESENTS"].location, 9.0),
    (144, word_objects["ANTONY"].location, 13.0),
    (192, word_objects["WELLS"].location, 13.0),
    (LAST_FRAME, Vector((0.0, 0.0, 0.2)), 24.0),
]

focus = bpy.data.objects.new("Focus", None)
focus.empty_display_type = "PLAIN_AXES"
focus.empty_display_size = 0.3
scene.collection.objects.link(focus)

camera_data = bpy.data.cameras.new("Camera")
camera_data.lens = 50.0
camera_data.clip_start = 0.1
camera_data.clip_end = 300.0
camera = bpy.data.objects.new("Camera", camera_data)
camera.rotation_mode = "QUATERNION"
scene.collection.objects.link(camera)
scene.camera = camera

for frame, centre, distance in STOPS:
    focus.location = Vector(centre)
    focus.keyframe_insert("location", frame=frame)
    place = Vector(centre) + Vector((0.0, -distance, 1.2))
    camera.location = place
    camera.keyframe_insert("location", frame=frame)
    # Looking at the focus: the camera's -Z axis points from its place at the focus, with +Y up.
    direction = (Vector(centre) - place).normalized()
    camera.rotation_quaternion = direction.to_track_quat("-Z", "Y")
    camera.keyframe_insert("rotation_quaternion", frame=frame)

# Lights: a point light that fades in, and a sun from the front-high.
key_data = bpy.data.lights.new("Key", type="POINT")
key_data.color = (1.0, 0.92, 0.8)
key_data.energy = 0.0
key_data.shadow_soft_size = 0.4
key = bpy.data.objects.new("Key", key_data)
key.location = (4.0, -7.0, 7.0)
scene.collection.objects.link(key)
key_data.keyframe_insert("energy", frame=1)
key_data.energy = 4000.0
key_data.keyframe_insert("energy", frame=24)

sun_data = bpy.data.lights.new("Sun", type="SUN")
sun_data.color = (1.0, 0.97, 0.92)
sun_data.energy = 4.0
sun = bpy.data.objects.new("Sun", sun_data)
sun.rotation_euler = Euler((math.radians(-50), 0.0, math.radians(25)))
scene.collection.objects.link(sun)

# A dark blue backdrop (the world's colour: not exported, only the render uses it).
world = bpy.data.worlds.new("Backdrop")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.03, 0.04, 0.07, 1.0)
scene.world = world

# The source, beside the export folder (not in it: the exporter wants an empty folder).
os.makedirs(OUT_DIR + "_source", exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT_DIR + "_source", "logo.blend"))

# Export: clear the folder of an earlier export (only the files the exporter writes), then export into it.
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(OUT_DIR + "_source", exist_ok=True)
for pattern in ("*.rfmesh", "*.rfskel", "*.rfanim", "scene.json"):
    for old in glob.glob(os.path.join(OUT_DIR, pattern)):
        os.remove(old)

refugee_xport.register()
result = bpy.ops.export_scene.refugee_scene(directory=OUT_DIR)
print("export result:", result)
print("folder:", OUT_DIR)
