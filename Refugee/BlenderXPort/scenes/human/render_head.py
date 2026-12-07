"""Renders the experimental head (PlayerHuman.blend) with the same three area lights, lens and angles as the current
player's comparison renders, so the two can be set side by side with the reference.

Run:  blender-launcher -b scenes/Characters/PlayerHuman/PlayerHuman.blend --python BlenderXPort/scenes/human/render_head.py -- <out prefix>
      writes <prefix>_ref.png (the reference's angle: 32 degrees round, from a little above), _front.png, _side.png, _eyes.png
"""

import math
import sys

import bpy
from mathutils import Vector

out = sys.argv[sys.argv.index("--") + 1]
scene = bpy.context.scene
for o in [o for o in bpy.data.objects if o.type in ("LIGHT", "CAMERA")]:
    bpy.data.objects.remove(o)
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "HIP"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "HIP"
scene.cycles.device = "GPU"
scene.cycles.samples = 128
scene.cycles.use_denoising = True
scene.render.resolution_x = scene.render.resolution_y = 900
world = bpy.data.worlds.new("w")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.045, 0.047, 0.05, 1)

# aim between the eyes, a little below (the head's middle)
eyes = next(o for o in bpy.data.objects if o.type == "MESH" and "high-poly" in o.name)
corners = [eyes.matrix_world @ Vector(c) for c in eyes.bound_box]
centre = sum(corners, Vector()) / 8
aim = centre + Vector((0, 0.04, -0.037))
print("HUMAN eyes at", tuple(round(v, 4) for v in centre))


def light(name, offset, energy, size, colour=(1, 1, 1)):
    data = bpy.data.lights.new(name, "AREA")
    data.energy, data.size, data.color = energy, size, colour
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.location = aim + Vector(offset)
    obj.rotation_euler = (-Vector(offset)).to_track_quat("-Z", "Y").to_euler()


# the same rig as the current player's renders (positions relative to the aim point)
light("key", (-0.7, -0.88, 0.395), 11, 0.5, (1, 0.96, 0.92))
light("fill", (0.9, -0.68, -0.005), 3.5, 0.8, (0.9, 0.94, 1))
light("rim", (0.5, 0.82, 0.345), 12, 0.4)
cam_data = bpy.data.cameras.new("c")
cam_data.lens = 120
cam = bpy.data.objects.new("c", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
for name, yaw, up in (("ref", 32, 0.18), ("front", 0, 0.0), ("side", 90, 0.0)):
    a = math.radians(yaw)
    cam.location = aim + Vector((math.sin(a), -math.cos(a), up)).normalized() * 1.2
    cam.rotation_euler = (aim - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = f"{out}_{name}.png"
    bpy.ops.render.render(write_still=True)
# the eyes close up, from slightly to one side: the lid shapes, the lash line and the catchlight (CHECKLIST.md #3)
cam_data.lens = 400
scene.render.resolution_x, scene.render.resolution_y = 1200, 500
a = math.radians(12)
cam.location = centre + Vector((math.sin(a), -math.cos(a), 0.05)).normalized() * 1.2
cam.rotation_euler = (centre - cam.location).to_track_quat("-Z", "Y").to_euler()
scene.render.filepath = f"{out}_eyes.png"
bpy.ops.render.render(write_still=True)
