"""Finds the emissive surfaces of a Bistro FBX (the interior's lamps and lights) and writes them as
point lights to a JSON file, in glTF's coordinates (x, y-up, z = -Blender y).

Run with Blender in background mode:
  blender -b --factory-startup --python bistro_emissive_lights.py -- <fbx> <out.json>
"""
import json
import os
import sys

import bpy
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
source, output = args[0], args[1]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=source)


# The Bistro's lamp materials (the FBX does not carry their emission, so they are found by name).
LAMP_MATERIALS = ("Lightbulb", "Paris_Ceiling_Lamp", "Paris_Wall_Bulb_Light", "Paris_Wall_Light_Interior", "Wall_Lamp")
LAMP_COLOUR = (1.0, 0.78, 0.58)
# How the lab lights from them: point lights with this intensity, fading out at this range (metres).
LAMP_INTENSITY = 4.0
LAMP_RANGE = 8.0
# Lamps closer than this (metres) are one light.
MERGE_DISTANCE = 0.6


def emission(material):
    """(colour, strength) of a lamp material, or None for anything else."""
    if material is None:
        return None
    if material.name.split(".")[0] in LAMP_MATERIALS:
        return LAMP_COLOUR, 1.0
    return None


found_centres = []
emissive_objects = 0
for obj in bpy.data.objects:
    if obj.type != "MESH":
        continue
    found = None
    for slot in obj.material_slots:
        found = emission(slot.material) or found
    if found is None:
        continue
    emissive_objects += 1
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    centre = sum(corners, Vector()) / 8.0
    colour, strength = found
    # glTF axes: x stays, y is Blender's z, z is Blender's -y.
    position = [centre.x, centre.z, -centre.y]
    found_centres.append((position, colour, strength, obj.name))

# Merge lamps that sit together (a lamp is often several meshes).
lights = []
for position, colour, strength, name in found_centres:
    for light in lights:
        if sum((a - b) ** 2 for a, b in zip(light["position"], position)) < MERGE_DISTANCE ** 2:
            break
    else:
        lights.append({"name": name, "position": position, "color": list(colour), "intensity": LAMP_INTENSITY, "range": LAMP_RANGE})

print("emissive objects:", emissive_objects, "lights:", len(lights))
os.makedirs(os.path.dirname(output), exist_ok=True)
with open(output, "w", encoding="utf-8") as f:
    json.dump(lights, f, indent=1)
print("wrote", output)
