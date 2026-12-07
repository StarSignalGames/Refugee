"""Renders the city's impostors: each tower design of city_towers.py, seen from the front, as a PBR atlas the cinematic puts
on flat cards to sprawl the city off to the mountains (scenes/CityAssets/textures):

  CityImpostors_BaseColor.png   colour (ambient occlusion baked in), alpha the tower's outline (a cut-out)
  CityImpostors_Normal.png      the tower's surface normals, in the card's tangent space (the engine's convention)
  CityImpostors_Roughness.png, CityImpostors_Metallic.png, CityImpostors_Emission.png (lit windows and light strips)
  impostors.json                each cell's place in the atlas and the size of the card it needs (metres, at scale 1)

Each pass is a Cycles render in which every material is swapped for an emission shader showing one of its properties. Also
writes the facade textures (City_*), which the near city's towers use.

Run:  ~/Downloads/blender53/blender-launcher -b --python BlenderXPort/scenes/make_city_impostors.py
"""

import json
import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import city_towers as ct  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ASSETS = os.path.join(ROOT, "scenes", "CityAssets")
TEXTURES = os.path.join(ASSETS, "textures")
WORK = os.path.join(ASSETS, "renders")
CELL_W, CELL_H = 320, 640
COLS, ROWS = 5, 6
# (design, turned about its axis in degrees): every design but the dome, and the slab, twins and cluster side on as well
CELLS = [(0, 0), (1, 0), (2, 0), (3, 0), (5, 0), (6, 0), (7, 0), (8, 0), (9, 0), (10, 0), (11, 0), (12, 0), (13, 0), (14, 0),
         (15, 0), (16, 0), (17, 0), (8, 90), (6, 90), (9, 90),
         (18, 0), (19, 0), (19, 90), (20, 0), (21, 0), (22, 0), (23, 0), (24, 0), (25, 0), (26, 0)]
EMIT_REF = 2.0       # the cards' emission strength: the emission pass is stored against it
PASSES = ("color", "rough", "metal", "emit", "normal", "ao")

os.makedirs(TEXTURES, exist_ok=True)
os.makedirs(WORK, exist_ok=True)
bpy.ops.wm.read_homefile(use_empty=True)
scene = bpy.context.scene
ct.make_facades(TEXTURES)
mats = ct.materials(TEXTURES)

# ---------------------------------------------------------------- render setup
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
try:
    prefs.compute_device_type = "HIP"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "HIP"
    scene.cycles.device = "GPU"
except Exception:
    scene.cycles.device = "CPU"
scene.cycles.use_denoising = False
scene.render.film_transparent = True
scene.render.resolution_x, scene.render.resolution_y = CELL_W, CELL_H
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.view_settings.look = "None"
scene.world = bpy.data.worlds.new("Black")
scene.world.color = (0, 0, 0)
cam_data = bpy.data.cameras.new("ImpostorCam")
cam_data.type = "ORTHO"
camera = bpy.data.objects.new("ImpostorCam", cam_data)
scene.collection.objects.link(camera)
scene.camera = camera
camera.rotation_euler = (math.pi / 2, 0, 0)      # looking along +Y: the tower's front faces -Y


def source(principled, name):
    socket = principled.inputs[name]
    return socket.links[0].from_socket if socket.is_linked else None


def pass_material(material, kind):
    """A copy of `material` that shows one of its properties as flat emission."""
    m = material.copy()
    m.name = f"{material.name}__{kind}"
    t = m.node_tree
    p = next(n for n in t.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    out = next(n for n in t.nodes if n.bl_idname == "ShaderNodeOutputMaterial")
    em = t.nodes.new("ShaderNodeEmission")

    def feed(name, scale=1.0):
        src = source(p, name)
        value = p.inputs[name].default_value
        if src is not None:
            t.links.new(src, em.inputs["Color"])
        elif hasattr(value, "__len__"):
            em.inputs["Color"].default_value = tuple(value)
        else:
            em.inputs["Color"].default_value = (value, value, value, 1.0)
        em.inputs["Strength"].default_value = scale

    if kind == "color":
        feed("Base Color")
    elif kind == "rough":
        feed("Roughness")
    elif kind == "metal":
        feed("Metallic")
    elif kind == "emit":
        feed("Emission Color", p.inputs["Emission Strength"].default_value / EMIT_REF)
    elif kind == "normal":
        geo = t.nodes.new("ShaderNodeNewGeometry")
        vt = t.nodes.new("ShaderNodeVectorTransform")
        vt.vector_type, vt.convert_from, vt.convert_to = "NORMAL", "WORLD", "CAMERA"
        t.links.new(geo.outputs["Normal"], vt.inputs["Vector"])
        # Cycles' camera space: x right, y down, z into the scene. The engine's tangent space: red right, green down the
        # texture, blue out of the surface (towards the camera).
        mapping = t.nodes.new("ShaderNodeVectorMath")
        mapping.operation = "MULTIPLY_ADD"
        mapping.inputs[1].default_value = (0.5, 0.5, -0.5)
        mapping.inputs[2].default_value = (0.5, 0.5, 0.5)
        t.links.new(vt.outputs["Vector"], mapping.inputs[0])
        t.links.new(mapping.outputs["Vector"], em.inputs["Color"])
    elif kind == "ao":
        ao = t.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 16
        ao.inputs["Distance"].default_value = 4.0
        t.links.new(ao.outputs["Color"], em.inputs["Color"])
    for link in list(out.inputs["Surface"].links):
        t.links.remove(link)
    t.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return m


key_of = {m.name: key for key, m in mats.items()}
pass_mats = {kind: {name: pass_material(m, kind) for name, m in mats.items()} for kind in PASSES}


def load_pixels(path):
    image = bpy.data.images.load(path)
    px = np.array(image.pixels[:], dtype=np.float32).reshape(image.size[1], image.size[0], 4)
    bpy.data.images.remove(image)
    return px


def bleed(px, steps=12):
    """Spreads the edge colours out into the transparent area, so a blurred mip does not darken the outline."""
    rgb, cover = px[..., :3].copy(), (px[..., 3] > 0.01).astype(np.float32)
    for _ in range(steps):
        acc, n = np.zeros_like(rgb), np.zeros_like(cover)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            acc += np.roll(np.roll(rgb * cover[..., None], dy, 0), dx, 1)
            n += np.roll(np.roll(cover, dy, 0), dx, 1)
        grow = (cover == 0) & (n > 0)
        rgb[grow] = acc[grow] / n[grow][:, None]
        cover = np.maximum(cover, grow.astype(np.float32))
    out = px.copy()
    out[..., :3] = rgb
    return out


atlas = {kind: np.zeros((CELL_H * ROWS, CELL_W * COLS, 4), np.float32) for kind in PASSES}
cells = []
for index, (design, yaw) in enumerate(CELLS):
    col, row = index % COLS, ROWS - 1 - index // COLS          # rows counted from the bottom, the first cell top left
    mesh = ct.build(design, mats, f"Impostor_{index}")
    obj = bpy.data.objects.new(f"Impostor_{index}", mesh)
    obj.rotation_euler = (0, 0, math.radians(yaw))
    scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    pts = np.array([obj.matrix_world @ v.co for v in mesh.vertices])
    lo, hi = pts.min(0), pts.max(0)
    height, width = hi[2] * 1.02, (hi[0] - lo[0]) * 1.04
    ortho = max(height, width * CELL_H / CELL_W)
    cx = (lo[0] + hi[0]) / 2
    cam_data.ortho_scale = ortho
    camera.location = (cx, lo[1] - 400, ortho / 2)
    cam_data.clip_end = 2000
    originals = list(mesh.materials)
    for kind in PASSES:
        for slot, m in enumerate(originals):
            mesh.materials[slot] = pass_mats[kind][key_of[m.name]]
        scene.view_settings.view_transform = "Standard" if kind in ("color", "emit") else "Raw"
        scene.cycles.samples = 64 if kind == "ao" else 16
        path = os.path.join(WORK, f"cell{index:02d}_{kind}.png")
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        px = bleed(load_pixels(path))
        atlas[kind][row * CELL_H:(row + 1) * CELL_H, col * CELL_W:(col + 1) * CELL_W] = px
    for slot, m in enumerate(originals):
        mesh.materials[slot] = m
    bpy.data.objects.remove(obj)
    cells.append({"design": ct.DESIGNS[design][0], "yaw": yaw, "col": col, "row": row,
                  "width": float(ortho * CELL_W / CELL_H), "height": float(ortho), "offset_x": float(cx)})
    print(f"IMPOSTOR {index} {ct.DESIGNS[design][0]} yaw {yaw}: card {ortho * CELL_W / CELL_H:.1f} x {ortho:.1f} m")


def save(name, rgba, keep_alpha=False):
    h, w = rgba.shape[:2]
    image = bpy.data.images.new(name, w, h, alpha=True)
    out = rgba.copy()
    if not keep_alpha:
        out[..., 3] = 1.0
    image.pixels.foreach_set(out.ravel())
    image.filepath_raw = os.path.join(TEXTURES, name + ".png")
    image.file_format = "PNG"
    image.save()


colour = atlas["color"].copy()
colour[..., :3] *= (0.5 + 0.5 * atlas["ao"][..., :1])
colour[..., 3] = atlas["color"][..., 3]
save("CityImpostors_BaseColor", colour, keep_alpha=True)
save("CityImpostors_Normal", atlas["normal"])
save("CityImpostors_Roughness", atlas["rough"])
save("CityImpostors_Metallic", atlas["metal"])
save("CityImpostors_Emission", atlas["emit"])
with open(os.path.join(ASSETS, "impostors.json"), "w") as f:
    json.dump({"cols": COLS, "rows": ROWS, "cells": cells}, f, indent=1)
print("IMPOSTORS done:", len(cells), "cells")
