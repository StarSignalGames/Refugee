"""For each lamp in lights.json, the fraction of directions (within its range) that reach open space
without hitting geometry. Run with Blender in background mode:
  blender -b --factory-startup --python lamp_visibility.py -- <gltf> <lights.json>
"""
import json, math, sys
import bpy
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args[0])
lights = json.load(open(args[1], encoding="utf-8"))
depsgraph = bpy.context.evaluated_depsgraph_get()

def to_blender(p):  # glTF (x, y, z) -> Blender (x, -z, y)
    return Vector((p[0], -p[2], p[1]))

N = 400
golden = math.pi * (3 - math.sqrt(5))
for k, lamp in enumerate(lights):
    origin = to_blender(lamp["position"])
    rng = lamp["range"]
    open_count = 0
    hit_dist = []
    for i in range(N):
        y = 1 - 2 * (i + 0.5) / N
        r = math.sqrt(1 - y * y)
        d = Vector((math.cos(golden * i) * r, math.sin(golden * i) * r, y))
        hit, loc, normal, idx, obj, mat = bpy.context.scene.ray_cast(depsgraph, origin, d, distance=rng)
        if not hit:
            open_count += 1
        else:
            hit_dist.append((loc - origin).length)
    med = sorted(hit_dist)[len(hit_dist)//2] if hit_dist else -1
    print(f"lamp {k:2d} {lamp['name'][:40]:40s} open {open_count/N*100:5.1f}%  median hit {med:5.2f} m  range {rng}")
