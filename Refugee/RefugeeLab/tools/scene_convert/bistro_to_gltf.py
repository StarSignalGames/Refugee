"""Converts the Bistro FBX scenes to glTF (separate .gltf + .bin + PNG textures).

Run with Blender in background mode:
  blender -b --factory-startup --python bistro_to_gltf.py -- <fbx> <out.gltf>
"""
import os
import sys

import bpy

args = sys.argv[sys.argv.index("--") + 1:]
source, output = args[0], args[1]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=source)

os.makedirs(os.path.dirname(output), exist_ok=True)
bpy.ops.export_scene.gltf(
    filepath=output,
    export_format="GLTF_SEPARATE",
    export_image_format="AUTO",
    export_apply=True,
)
print("exported", output, "objects:", len(bpy.data.objects), "meshes:", len(bpy.data.meshes))
