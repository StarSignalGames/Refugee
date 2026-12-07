"""A test scene for the sky's volumetric clouds: a flat plain, a few boxes for scale, a camera, and the sky with the clouds set from the
environment, exported to assets/scenes/CloudTest. Show it with  REFUGEE_MENU_SCENE=scenes/CloudTest  (the main menu's loader).

  CT_COVER=0.5 CT_DENSITY=1 CT_HEIGHT=1 CT_PITCH=10 CT_TIME=11.5 CT_KIND=cumulus  blender -b --python BlenderXPort/scenes/make_cloudtest_scene.py
"""
import math
import os
import shutil

import addon_utils
import bpy
from mathutils import Vector

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXPORT = os.path.join(ROOT, "RefugeeGame", "assets", "scenes", "CloudTest")
env = lambda k, d: float(os.environ.get(k, d))

addon_utils.enable("refugee_xport", default_set=False)
bpy.ops.wm.read_homefile(use_empty=True)
addon_utils.enable("refugee_xport", default_set=False)
scene = bpy.context.scene
scene.name = "CloudTest"
scene.frame_start, scene.frame_end = 1, 2
if os.path.isdir(EXPORT):
    shutil.rmtree(EXPORT)
os.makedirs(os.path.join(EXPORT, "textures"))

mat = bpy.data.materials.new("Ground")
mat.use_nodes = True
mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.1, 0.3, 0.1, 1)


def mesh_object(name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return obj


mesh_object("Ground", [(-3000, -3000, 0), (3000, -3000, 0), (3000, 3000, 0), (-3000, 3000, 0)], [(0, 1, 2, 3)])
for i, x in enumerate((-60, -20, 25, 70)):
    h = 30 + 15 * i
    mesh_object(f"Tower{i}", [(x - 6, 200 - 6, 0), (x + 6, 200 - 6, 0), (x + 6, 200 + 6, 0), (x - 6, 200 + 6, 0),
                              (x - 6, 200 - 6, h), (x + 6, 200 - 6, h), (x + 6, 200 + 6, h), (x - 6, 200 + 6, h)],
                [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])

cam_data = bpy.data.cameras.new("Cam")
cam_data.lens = 28.0
cam_data.sensor_width = 36.0
cam_data.clip_start, cam_data.clip_end = 0.1, 9000.0
cam = bpy.data.objects.new("Camera", cam_data)
scene.collection.objects.link(cam)
cam.location = (0, 0, 4)
pitch = math.radians(env("CT_PITCH", 8))
cam.rotation_euler = (math.pi / 2 + pitch, 0, 0)      # looking along +y, tipped up by the pitch
scene.camera = cam

sky = scene.refugee_sky
sky.on = True
sky.time = env("CT_TIME", 11.5)
sky.day = 100
sky.latitude = 38.0
sky.seed = int(env("CT_SEED", 0))
sky.sun_intensity = 5.0
sky.ambient = 1.0
sky.aerosol = env("CT_AEROSOL", 0.03)
sky.alien = env("CT_ALIEN", 0.85)
sky.alien_hue = 222.0
sky.second_sun = "none"
sky.moon = "none"
sky.cumulus = 0.0
sky.stratus = 0.0
sky.cirrus = 0.0
setattr(sky, os.environ.get("CT_KIND", "cumulus"), env("CT_COVER", 0.5))
sky.cloud_density = env("CT_DENSITY", 1.0)
sky.cloud_height = env("CT_HEIGHT", 1.0)
sky.cloud_motion_scale = 1.0
scene.refugee.volumetrics = True
scene.view_settings.view_transform = "Standard"
scene.frame_set(1)

from refugee_xport import collect_scene  # noqa: E402

export = collect_scene.collect_scene(bpy.context, EXPORT)
for name, data in export.files.items():
    path = os.path.join(EXPORT, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as out:
        out.write(data)
print("CLOUDTEST", export.node_count, export.warnings[:5])
