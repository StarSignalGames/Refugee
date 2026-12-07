"""Builds the opening cinematic, saves it as scenes/IntroCine.blend and exports it for the engine.

A man wakes in a jungle, gets up, looks around, and finds a utopian city beyond the trees, on a world that is not Earth.
It is cut to the narration (assets/Narration/IntroCine/Where the Hell Am I.mp3): the scene is the narration's length plus
five seconds, and every shot starts on, or leads into, one of its phrases:

   3.8  "I awoke."                                         eyes open
   7.7  "All I could see was leaves and trees..."          his view of the canopy
  14.5  "I thought I was in some primitive jungle."        the camera comes down on him
  19.9  "I stood up."          23.5  "It was not."         he gets up and looks around
  27.6  "I could see utopian like buildings..."            past his shoulder, through the leaves, up to the city
  34.4  "Wherever I was,"      38.4  "it was not Earth."   the vista, then the sky
  44.2  "The only clue I have,"                            close on him
  47.4  "I was on the run from smugglers..."               he looks back; a red light of memory
  56.3  "The question now is,"  64.3  "where the hell am I" behind him, then the pull back

The sun, sky and clouds are the engine's procedural sky, switched on in this scene (Scene properties > Refugee sky) and
exported in scene.json; the scene also holds the
geometry, the man (the player character, appended from scenes/Characters/Player/Player.blend and animated by
introcine_player.py; exported as .rfskel), the camera, the extra lights and the post settings. `cine.json`,
written beside the export, gives the game the cut times and the per-shot sun shadow distance and fog.

Run:  blender -b --python BlenderXPort/scenes/make_introcine_scene.py      (with the Refugee Exporter enabled)
It rebuilds everything, so hand edits to the .blend or the export folder are replaced.
"""

import json
import math
import os
import random
import shutil
import sys

import addon_utils
import bpy
import numpy
from mathutils import Matrix, Quaternion, Vector, noise

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BLEND = os.path.join(ROOT, "scenes", "IntroCine.blend")
EXPORT = os.path.join(ROOT, "RefugeeGame", "assets", "scenes", "IntroCine")
TEXTURES = os.path.join(EXPORT, "textures")

FPS = 24
NARRATION_SECONDS = 74.76
LENGTH = NARRATION_SECONDS + 5.0
END = int(round(LENGTH * FPS))


def frame(seconds):
    return int(round(seconds * FPS)) + 1


def smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def mix(a, b, t):
    return a + (b - a) * t


random.seed(11)
addon_utils.enable("refugee_xport", default_set=False)
bpy.ops.wm.read_homefile(use_empty=True)
addon_utils.enable("refugee_xport", default_set=False)

scene = bpy.context.scene
scene.name = "IntroCine"
scene.frame_start, scene.frame_end = 1, END
scene.render.fps = FPS
scene.render.resolution_x, scene.render.resolution_y = 1920, 1080

if os.path.isdir(EXPORT):
    shutil.rmtree(EXPORT)
os.makedirs(TEXTURES)


# ================================================================ textures
def save_image(name, rgb):
    """Writes an (h, w, 3) array of 0..1 values as a PNG in the export's texture folder."""
    h, w, _ = rgb.shape
    image = bpy.data.images.new(name, w, h, alpha=True)
    rgba = numpy.ones((h, w, 4), dtype=numpy.float32)
    rgba[..., :3] = numpy.clip(rgb, 0.0, 1.0)
    image.pixels.foreach_set(rgba.ravel())
    image.filepath_raw = os.path.join(TEXTURES, name + ".png")
    image.file_format = "PNG"
    image.save()
    return image


def value_noise(size, cells, seed):
    """Tileable value noise, size x size, with `cells` cells across."""
    rng = numpy.random.default_rng(seed)
    grid = rng.random((cells, cells))
    x = numpy.arange(size) * cells / size
    i = x.astype(int)
    f = x - i
    f = f * f * (3 - 2 * f)
    j = (i + 1) % cells
    a = grid[i][:, i] * (1 - f) + grid[i][:, j] * f
    b = grid[j][:, i] * (1 - f) + grid[j][:, j] * f
    return a * (1 - f[:, None]) + b * f[:, None]


def fbm(size, cells, seed, octaves=5):
    total, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        total = total + value_noise(size, cells * 2 ** o, seed + o) * amp
        norm += amp
        amp *= 0.55
    return total / norm


def normal_map(height, strength):
    dx = (numpy.roll(height, -1, 1) - numpy.roll(height, 1, 1)) * strength
    dy = (numpy.roll(height, -1, 0) - numpy.roll(height, 1, 0)) * strength
    n = numpy.stack([-dx, -dy, numpy.ones_like(height)], axis=-1)
    n /= numpy.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5


def colour_by(t, stops):
    t = numpy.clip(t, 0, 1)
    positions = [p for p, _ in stops]
    return numpy.stack([numpy.interp(t, positions, [c[k] for _, c in stops]) for k in range(3)], axis=-1)


def leaf_texture(name, dark, light, seed):
    size = 256
    u, v = numpy.meshgrid(numpy.linspace(0, 1, size), numpy.linspace(0, 1, size))
    n = fbm(size, 6, seed)
    rgb = colour_by(n * 1.4 - 0.2, [(0.0, dark), (1.0, light)])
    side = numpy.abs(u - 0.5)
    midrib = numpy.exp(-(side / 0.012) ** 2)
    veins = numpy.exp(-(numpy.abs(((v * 9 - side * 7) % 1.0) - 0.5) / 0.05) ** 2) * (1 - side * 1.6)
    lines = numpy.clip(midrib + veins * 0.55, 0, 1)[..., None]
    rgb = rgb * (1 - lines) + numpy.array(light) * 1.45 * lines
    return save_image(name, rgb)


leaf_tex = [
    leaf_texture("Leaf_Deep_BaseColor", (0.04, 0.16, 0.05), (0.13, 0.34, 0.09), 1),
    leaf_texture("Leaf_Lime_BaseColor", (0.12, 0.30, 0.05), (0.38, 0.56, 0.12), 2),
    leaf_texture("Leaf_Teal_BaseColor", (0.02, 0.20, 0.17), (0.07, 0.40, 0.30), 3),
    leaf_texture("Leaf_Plum_BaseColor", (0.17, 0.04, 0.18), (0.42, 0.11, 0.36), 4),
]


def bark_textures():
    size = 256
    streak = value_noise(size, 32, 20)
    streak = (streak + numpy.roll(value_noise(size, 64, 21), 3, 0)) * 0.5
    columns = streak[:1, :].repeat(size, axis=0)
    height = columns * 0.7 + fbm(size, 8, 22) * 0.5
    rgb = colour_by(height - 0.1, [(0.0, (0.07, 0.045, 0.03)), (0.6, (0.22, 0.15, 0.09)), (1.0, (0.34, 0.27, 0.17))])
    moss = numpy.clip((fbm(size, 5, 23) - 0.55) * 6, 0, 1)[..., None]
    rgb = rgb * (1 - moss) + numpy.array((0.13, 0.23, 0.05)) * moss
    save_image("Bark_Normal", normal_map(height, 6.0))
    return save_image("Bark_BaseColor", rgb)


def ground_textures():
    size = 512
    height = fbm(size, 12, 30, 6)
    rgb = colour_by(fbm(size, 6, 31) * 1.8 - 0.4,
                    [(0.0, (0.07, 0.05, 0.03)), (0.45, (0.12, 0.13, 0.04)), (0.75, (0.11, 0.23, 0.05)), (1.0, (0.24, 0.36, 0.08))])
    rgb *= (0.6 + height * 0.8)[..., None]
    save_image("Ground_Normal", normal_map(height, 9.0))
    return save_image("Ground_BaseColor", rgb)


bark_tex = bark_textures()
ground_tex = ground_textures()


# ================================================================ materials
def material(name, colour=(0.8, 0.8, 0.8), rough=0.6, metal=0.0, emission=None, strength=0.0, texture=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    tree = m.node_tree
    p = next(n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    p.inputs["Base Color"].default_value = (*colour, 1.0)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    if emission is not None:
        p.inputs["Emission Color"].default_value = (*emission, 1.0)
        p.inputs["Emission Strength"].default_value = strength
    else:
        p.inputs["Emission Strength"].default_value = 0.0
    if texture is not None:
        p.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = texture
        tree.links.new(node.outputs["Color"], p.inputs["Base Color"])
    m.diffuse_color = (*colour, 1.0)
    return m


M = {
    "leaf0": material("Leaf_Deep", rough=0.55, texture=leaf_tex[0]),
    "leaf1": material("Leaf_Lime", rough=0.5, texture=leaf_tex[1]),
    "leaf2": material("Leaf_Teal", rough=0.45, texture=leaf_tex[2]),
    "leaf3": material("Leaf_Plum", rough=0.5, texture=leaf_tex[3]),
    "bark": material("Bark", rough=0.9, texture=bark_tex),
    "ground": material("Ground", rough=0.95, texture=ground_tex),
    "rock": material("Rock", (0.17, 0.18, 0.16), 0.85),
    "glow_cyan": material("Glow_Cyan", (0.02, 0.05, 0.06), 0.4, emission=(0.2, 0.95, 1.0), strength=4.0),
    "glow_violet": material("Glow_Violet", (0.05, 0.02, 0.06), 0.4, emission=(0.8, 0.3, 1.0), strength=3.0),
    "glow_gold": material("Glow_Gold", (0.06, 0.05, 0.02), 0.4, emission=(1.0, 0.72, 0.3), strength=7.0),
    # city
    "ivory": material("City_Ivory", (0.62, 0.55, 0.45), 0.35),
    "pearl": material("City_Pearl", (0.30, 0.46, 0.62), 0.22, 0.35),
    "glass": material("City_Glass", (0.03, 0.22, 0.34), 0.08, 0.9),
    "gold": material("City_Gold", (0.85, 0.48, 0.12), 0.22, 1.0),
    "window": material("City_Light", (0.3, 0.5, 0.6), 0.3, emission=(0.45, 0.85, 1.0), strength=2.2),
    "park": material("City_Park", (0.035, 0.14, 0.035), 0.9),
    "water": material("City_Water", (0.004, 0.05, 0.14), 0.45, 0.0, emission=(0.03, 0.22, 0.55), strength=0.9),
    "plaza": material("City_Plaza", (0.34, 0.31, 0.25), 0.6),
    "mountain": material("Mountain", (0.045, 0.095, 0.15), 0.95),
    "planet": material("Planet", (0.28, 0.12, 0.08), 0.9, emission=(0.40, 0.15, 0.10), strength=0.22),
    "band": material("Planet_Band", (0.55, 0.36, 0.22), 0.9, emission=(0.72, 0.42, 0.24), strength=0.3),
    "ring": material("Planet_Ring", (0.72, 0.68, 0.62), 0.9, emission=(0.62, 0.56, 0.50), strength=0.4),
    # the man
    "skin": material("Man_Skin", (0.50, 0.27, 0.17), 0.55),
    "hair": material("Man_Hair", (0.045, 0.025, 0.015), 0.6),
    "jacket": material("Man_Jacket", (0.13, 0.085, 0.045), 0.7),
    "shirt": material("Man_Shirt", (0.30, 0.31, 0.30), 0.85),
    "pants": material("Man_Pants", (0.045, 0.062, 0.082), 0.8),
    "boots": material("Man_Boots", (0.025, 0.018, 0.012), 0.5),
    "belt": material("Man_Belt", (0.09, 0.055, 0.025), 0.45),
    "metal": material("Man_Metal", (0.5, 0.5, 0.52), 0.3, 1.0),
    "eye": material("Man_Eye", (0.015, 0.012, 0.01), 0.15),
    "white": material("Man_EyeWhite", (0.55, 0.52, 0.48), 0.25),
    "lip": material("Man_Lip", (0.33, 0.13, 0.11), 0.45),
}


# ================================================================ mesh building
class Builder:
    """Gathers faces (with their material and uvs) into one mesh."""

    def __init__(self):
        self.verts, self.faces, self.mats, self.uvs, self.slots = [], [], [], [], []

    def slot(self, key):
        if key not in self.slots:
            self.slots.append(key)
        return self.slots.index(key)

    def face(self, points, key, uvs=None):
        base = len(self.verts)
        self.verts.extend(Vector(p) for p in points)
        self.faces.append(list(range(base, base + len(points))))
        self.mats.append(self.slot(key))
        self.uvs.append(uvs or [(0.5, 0.5)] * len(points))

    def grid(self, rows, key, closed=True, u_scale=1.0, v_scale=1.0):
        """Rows of points, joined into a smooth sheet (closed: each row loops)."""
        base = len(self.verts)
        n = len(rows[0])
        for row in rows:
            self.verts.extend(Vector(p) for p in row)
        slot = self.slot(key)
        span = n if closed else n - 1
        for r in range(len(rows) - 1):
            for i in range(span):
                j = (i + 1) % n
                self.faces.append([base + r * n + i, base + r * n + j, base + (r + 1) * n + j, base + (r + 1) * n + i])
                self.mats.append(slot)
                u0, u1 = i / span * u_scale, (i + 1) / span * u_scale
                v0, v1 = r / (len(rows) - 1) * v_scale, (r + 1) / (len(rows) - 1) * v_scale
                self.uvs.append([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])

    def tube(self, path, radii, key, sides=8, v_scale=1.0, u_scale=1.0):
        path = [Vector(p) for p in path]
        rows = []
        ref = None
        for k, p in enumerate(path):
            d = (path[min(k + 1, len(path) - 1)] - path[max(k - 1, 0)]).normalized()
            if ref is None:
                ref = d.orthogonal().normalized()
            ref = (ref - d * ref.dot(d)).normalized()
            other = d.cross(ref)
            rows.append([p + (ref * math.cos(a) + other * math.sin(a)) * radii[k]
                         for a in (i / sides * math.tau for i in range(sides))])
        self.grid(rows, key, True, u_scale, v_scale)

    def ball(self, centre, size, key, segments=12, rings=8):
        centre = Vector(centre)
        rows = []
        for r in range(rings + 1):
            t = math.pi * (r / rings) - math.pi / 2
            rows.append([centre + Vector((math.cos(a) * math.cos(t) * size[0], math.sin(a) * math.cos(t) * size[1],
                                          math.sin(t) * size[2]))
                         for a in (i / segments * math.tau for i in range(segments))])
        self.grid(rows, key)

    def lathe(self, profile, key, segments=24, centre=(0, 0, 0), squash=1.0, twist=0.0):
        """A surface of revolution from (radius, height) pairs."""
        c = Vector(centre)
        rows = []
        for r, z in profile:
            rows.append([c + Vector((math.cos(a + z * twist) * r, math.sin(a + z * twist) * r * squash, z))
                         for a in (i / segments * math.tau for i in range(segments))])
        self.grid(rows, key)

    def leaf(self, base, direction, length, width, key, droop=0.25, fold=0.12):
        """One leaf: a folded, pointed blade that droops towards its tip."""
        base, d = Vector(base), Vector(direction).normalized()
        side = d.cross(Vector((0, 0, 1)))
        side = side.normalized() if side.length > 1e-3 else Vector((1, 0, 0))
        up = side.cross(d).normalized()
        profile = [(0.0, 0.08), (0.22, 0.85), (0.5, 1.0), (0.78, 0.6), (1.0, 0.0)]
        rows = []
        for t, w in profile:
            p = base + d * (length * t) + Vector((0, 0, -droop * length * t * t))
            half = side * (width * 0.5 * w)
            lift = up * (fold * width * w)
            rows.append([p - half + lift, p, p + half + lift])
        start = len(self.verts)
        for row in rows:
            self.verts.extend(row)
        slot = self.slot(key)
        for r in range(len(rows) - 1):
            for i in range(2):
                a = start + r * 3 + i
                self.faces.append([a, a + 1, a + 4, a + 3])
                self.mats.append(slot)
                t0, t1 = profile[r][0], profile[r + 1][0]
                w0, w1 = profile[r][1], profile[r + 1][1]
                u = lambda col, w: 0.5 + (col - 1) * 0.5 * w
                self.uvs.append([(u(i, w0), t0), (u(i + 1, w0), t0), (u(i + 1, w1), t1), (u(i, w1), t1)])

    def mesh(self, name, smooth_faces=True):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.verts, [], self.faces)
        for key in self.slots:
            mesh.materials.append(M[key])
        layer = mesh.uv_layers.new(name="UVMap")
        for poly, slot, uvs in zip(mesh.polygons, self.mats, self.uvs):
            poly.material_index = slot
            poly.use_smooth = smooth_faces
            for loop, uv in zip(poly.loop_indices, uvs):
                layer.data[loop].uv = uv
        mesh.update()
        return mesh


def add_object(name, data, location=(0, 0, 0), rotation=(0, 0, 0), scale=1.0):
    obj = bpy.data.objects.new(name, data)
    obj.location = location
    obj.rotation_euler = rotation
    obj.scale = (scale, scale, scale) if isinstance(scale, (int, float)) else scale
    scene.collection.objects.link(obj)
    return obj


# ================================================================ terrain
EDGE = 13.0       # where the ridge he walks to falls away
VALLEY = -42.0


def ground_height(x, y):
    n = noise.noise(Vector((x * 0.09, y * 0.09, 0.3))) * 0.9 + noise.noise(Vector((x * 0.31, y * 0.31, 7.0))) * 0.22
    flat = smooth((math.hypot(x * 0.8, y - 4.0) - 5.0) / 9.0)      # level where he lies and walks
    high = n * flat + n * 0.08
    edge = EDGE + noise.noise(Vector((x * 0.06, 0.0, 3.0))) * 2.5 * smooth((abs(x) - 3.0) / 8.0)
    fall = smooth((y - edge) / 34.0)
    low = VALLEY + noise.noise(Vector((x * 0.012, y * 0.012, 1.0))) * 3.0 * smooth((y - 50) / 60) * (1 - smooth((y - 90) / 60))
    return mix(high, low, fall)


def build_ground():
    def axis(lo, hi, fine_lo, fine_hi, fine, coarse):
        values, v = [], lo
        while v < hi:
            values.append(v)
            v += fine if fine_lo <= v < fine_hi else coarse
        values.append(hi)
        return values

    xs = axis(-900, 900, -45, 45, 0.9, 18.0)
    ys = axis(-120, 900, -35, 60, 0.9, 18.0)
    b = Builder()
    rows = [[(x, y, ground_height(x, y)) for x in xs] for y in ys]
    start = len(b.verts)
    for row in rows:
        b.verts.extend(Vector(p) for p in row)
    n = len(xs)
    for r in range(len(ys) - 1):
        for i in range(n - 1):
            quad = [start + r * n + i, start + r * n + i + 1, start + (r + 1) * n + i + 1, start + (r + 1) * n + i]
            key = "ground" if ys[r] < 70 else "park"
            b.faces.append(quad)
            b.mats.append(b.slot(key))
            b.uvs.append([(b.verts[k].x / 3.5, b.verts[k].y / 3.5) for k in quad])
    add_object("Ground", b.mesh("Ground"))


build_ground()


# ================================================================ plants
def rand_dir(elevation_lo, elevation_hi):
    a = random.uniform(0, math.tau)
    e = random.uniform(elevation_lo, elevation_hi)
    return Vector((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)))


def broadleaf(name, leaf_key):
    b = Builder()
    for i in range(11):
        a = i / 11 * math.tau + random.uniform(-0.3, 0.3)
        reach = random.uniform(0.25, 0.65)
        top = Vector((math.cos(a) * reach, math.sin(a) * reach, random.uniform(0.45, 1.25)))
        b.tube([(0, 0, 0), top * 0.5 + Vector((0, 0, 0.18)), top], [0.025, 0.017, 0.01], "leaf0", 5)
        d = Vector((math.cos(a), math.sin(a), random.uniform(0.0, 0.5)))
        b.leaf(top, d, random.uniform(0.5, 0.85), random.uniform(0.32, 0.52), leaf_key, droop=0.4)
    return b.mesh(name)


def fern(name, leaf_key):
    b = Builder()
    for i in range(12):
        a = i / 12 * math.tau + random.uniform(-0.2, 0.2)
        length = random.uniform(0.6, 1.0)
        out = Vector((math.cos(a), math.sin(a), 0))
        side = Vector((-out.y, out.x, 0))
        spine = [out * (length * t) + Vector((0, 0, length * (1.25 * t - 1.05 * t * t))) for t in (k / 9 for k in range(10))]
        b.tube(spine, [0.01 * (1 - k / 11) for k in range(10)], leaf_key, 3)
        for k in range(1, 10):
            size = 0.22 * (1 - abs(k / 9 - 0.45))
            for s in (-1, 1):
                b.leaf(spine[k], side * s + out * 0.5, size, size * 0.3, leaf_key, droop=0.3)
    return b.mesh(name)


def grass(name, leaf_key):
    b = Builder()
    for _ in range(26):
        base = Vector((random.uniform(-0.22, 0.22), random.uniform(-0.22, 0.22), -0.02))
        d = rand_dir(0.9, 1.45)
        b.leaf(base, d, random.uniform(0.2, 0.5), 0.035, leaf_key, droop=0.35)
    return b.mesh(name)


def flower(name, glow):
    b = Builder()
    for _ in range(4):
        base = Vector((random.uniform(-0.2, 0.2), random.uniform(-0.2, 0.2), 0))
        top = base + Vector((random.uniform(-0.1, 0.1), random.uniform(-0.1, 0.1), random.uniform(0.2, 0.55)))
        b.tube([base, (base + top) / 2, top], [0.012, 0.008, 0.006], "leaf2", 4)
        b.ball(top, (0.028, 0.028, 0.042), glow, 6, 4)
        for i in range(5):
            a = i / 5 * math.tau
            b.leaf(top - Vector((0, 0, 0.03)), (math.cos(a), math.sin(a), 0.6), 0.11, 0.055, "leaf3", droop=0.2)
    return b.mesh(name)


def leaf_clump(b, centre, radius, count, size, key):
    for _ in range(count):
        offset = rand_dir(-1.2, 1.3) * (radius * random.uniform(0.25, 1.0))
        offset.z *= 0.55
        b.leaf(centre + offset, rand_dir(-0.5, 0.4), size * random.uniform(0.7, 1.25), size * random.uniform(0.42, 0.6), key,
               droop=0.3)


def canopy_tree(name, height, leaf_key):
    b = Builder()
    lean = Vector((random.uniform(-0.8, 0.8), random.uniform(-0.8, 0.8), 0))
    path = [Vector((0, 0, -0.6)) + lean * (t * t) + Vector((0, 0, (height + 0.6) * t)) for t in (k / 7 for k in range(8))]
    radii = [0.52, 0.34, 0.28, 0.25, 0.22, 0.19, 0.15, 0.09]
    b.tube(path, radii, "bark", 10, v_scale=height / 2.0, u_scale=2.0)
    for i in range(6):      # buttress roots
        a = i / 6 * math.tau + random.uniform(-0.3, 0.3)
        out = Vector((math.cos(a), math.sin(a), 0))
        b.tube([Vector((0, 0, 1.0)), out * 0.55 + Vector((0, 0, 0.25)), out * 1.25 + Vector((0, 0, -0.15))],
               [0.2, 0.12, 0.04], "bark", 6)
    top = path[-1]
    for i in range(7):
        a = i / 7 * math.tau + random.uniform(-0.3, 0.3)
        start = path[random.randint(5, 7)]
        end = top + Vector((math.cos(a), math.sin(a), 0)) * random.uniform(1.8, 4.2) + Vector((0, 0, random.uniform(-0.6, 1.6)))
        b.tube([start, (start + end) / 2 + Vector((0, 0, 0.5)), end], [0.11, 0.07, 0.025], "bark", 6)
        leaf_clump(b, end, 1.9, 110, 0.52, leaf_key)
    leaf_clump(b, top + Vector((0, 0, 1.0)), 2.2, 160, 0.52, leaf_key)
    for _ in range(9):      # hanging vines
        a = random.uniform(0, math.tau)
        start = top + Vector((math.cos(a), math.sin(a), 0)) * random.uniform(0.8, 3.0)
        drop = random.uniform(1.5, height * 0.65)
        points = [start + Vector((math.sin(k * 0.9 + a) * 0.1, math.cos(k * 0.7) * 0.1, -drop * k / 8)) for k in range(9)]
        b.tube(points, [0.016] * 9, "bark", 4)
        for p in points[1:]:
            b.leaf(p, rand_dir(-0.9, 0.0), 0.2, 0.11, leaf_key)
    return b.mesh(name)


def palm(name, height, leaf_key):
    b = Builder()
    lean = Vector((random.uniform(-1.0, 1.0), random.uniform(-1.0, 1.0), 0))
    path = [lean * (t * t) + Vector((0, 0, height * t - 0.3)) for t in (k / 8 for k in range(9))]
    b.tube(path, [0.22 - 0.012 * k for k in range(9)], "bark", 8, v_scale=height / 1.5)
    top = path[-1]
    for i in range(13):
        a = i / 13 * math.tau + random.uniform(-0.2, 0.2)
        out = Vector((math.cos(a), math.sin(a), 0))
        side = Vector((-out.y, out.x, 0))
        length = random.uniform(2.2, 3.2)
        rise = random.uniform(0.2, 1.1)
        spine = [top + out * (length * t) + Vector((0, 0, length * (rise * t - 0.9 * t * t))) for t in (k / 11 for k in range(12))]
        b.tube(spine, [0.035 * (1 - k / 13) for k in range(12)], leaf_key, 4)
        for k in range(1, 12):
            size = 0.75 * (1 - abs(k / 11 - 0.4) * 0.8)
            for s in (-1, 1):
                b.leaf(spine[k], side * s + out * 0.7, size, 0.11, leaf_key, droop=0.45)
    return b.mesh(name)


def rock(name, size):
    b = Builder()
    rows = []
    seed = random.uniform(0, 50)
    for r in range(9):
        t = math.pi * r / 8 - math.pi / 2
        row = []
        for i in range(12):
            a = i / 12 * math.tau
            p = Vector((math.cos(a) * math.cos(t), math.sin(a) * math.cos(t), math.sin(t) * 0.65))
            p *= size * (1 + noise.noise(p * 1.7 + Vector((seed, 0, 0))) * 0.55)
            row.append(p)
        rows.append(row)
    b.grid(rows, "rock")
    return b.mesh(name, smooth_faces=False)


plants = {
    "broad": [broadleaf("Broad_A", "leaf0"), broadleaf("Broad_B", "leaf1"), broadleaf("Broad_C", "leaf2")],
    "fern": [fern("Fern_A", "leaf1"), fern("Fern_B", "leaf0"), fern("Fern_C", "leaf2")],
    "grass": [grass("Grass_A", "leaf1"), grass("Grass_B", "leaf0")],
    "flower": [flower("Flower_A", "glow_cyan"), flower("Flower_B", "glow_violet")],
    "tree": [canopy_tree("Tree_A", 11.0, "leaf0"), canopy_tree("Tree_B", 13.5, "leaf2"), canopy_tree("Tree_C", 9.0, "leaf1"),
             canopy_tree("Tree_D", 12.0, "leaf3")],
    "palm": [palm("Palm_A", 6.5, "leaf1"), palm("Palm_B", 4.5, "leaf0")],
    "rock": [rock("Rock_A", 0.6), rock("Rock_B", 1.1)],
}


def sway(obj, amount, period, phase):
    """Keys a gentle wind sway."""
    base = obj.rotation_euler.copy()
    for f in list(range(1, END + 1, 8)) + [END]:
        t = f / FPS
        obj.rotation_euler = (base.x + math.sin(t / period * math.tau + phase) * amount,
                              base.y + math.sin(t / (period * 1.37) * math.tau + phase * 1.7) * amount * 0.7,
                              base.z)
        obj.keyframe_insert("rotation_euler", frame=f)


counter = {}


# Towards the sun of the sky settings below (day 100, 15:00, latitude 38): high in the west.
TO_SUN = Vector((-0.65, -0.09, 0.755))


def shades_clearing(x, y, height, spread):
    """Whether something this tall and wide here would keep the sun off the ground he lies and stands on."""
    reach = height / TO_SUN.z
    for px, py in ((0.0, 0.0), (-0.4, 0.0), (0.0, 11.0)):
        sx, sy = TO_SUN.x * reach, TO_SUN.y * reach
        t = min(max(((x - px) * sx + (y - py) * sy) / (sx * sx + sy * sy), 0.0), 1.0)
        if math.hypot(x - px - sx * t, y - py - sy * t) < spread * min(t * 2.0, 1.0):
            return True
    return False


def place(kind, x, y, scale=1.0, z=None, index=None, swaying=False, sink=0.0):
    counter[kind] = counter.get(kind, 0) + 1
    meshes = plants[kind]
    mesh = meshes[index % len(meshes)] if index is not None else random.choice(meshes)
    obj = add_object(f"{kind}_{counter[kind]:03d}", mesh,
                     (x, y, (ground_height(x, y) if z is None else z) - sink),
                     (0, 0, random.uniform(0, math.tau)), scale)
    if swaying:
        sway(obj, math.radians(random.uniform(1.0, 2.4)), random.uniform(3.0, 5.0), random.uniform(0, 6))
    return obj


def in_path(x, y, margin=0.0):
    """The ground he lies, stands and walks on, kept clear."""
    lying = abs(y) < 1.3 + margin and -1.6 - margin < x < 1.7 + margin
    walk = abs(x) < 0.9 + margin and -0.5 < y < 13.0
    return lying or walk


def blocks_view(x, y, height):
    """Whether something this tall below the ridge would stand between him and the city."""
    return y > EDGE - 1 and abs(x) < 8.0 + (y - EDGE) * 0.8 and ground_height(x, y) + height > -1.5


def scatter(kind, count, x_range, y_range, scale_range, keep, swaying_within=0.0):
    placed = tries = 0
    while placed < count and tries < count * 30:
        tries += 1
        x, y = random.uniform(*x_range), random.uniform(*y_range)
        if not keep(x, y):
            continue
        place(kind, x, y, random.uniform(*scale_range), swaying=math.hypot(x, y) < swaying_within and random.random() < 0.5)
        placed += 1


# low growth
scatter("grass", 520, (-14, 14), (-10, 14), (0.6, 1.2), lambda x, y: not in_path(x, y, -0.35))
scatter("fern", 150, (-17, 17), (-14, 14), (0.7, 1.4), lambda x, y: not in_path(x, y, 0.7) and not (abs(x) < 3.5 and 11 < y))
scatter("broad", 130, (-20, 20), (-18, 14), (0.8, 1.7), lambda x, y: not in_path(x, y, 1.5) and math.hypot(x, y) > 3.2 and not (abs(x) < 4 and y > 9), 12)
scatter("flower", 34, (-8, 8), (-6, 12), (0.8, 1.2), lambda x, y: not in_path(x, y, 0.3) and not (abs(x) < 1.8 and y > 10))
# the slope below the ridge
scatter("broad", 160, (-45, 45), (14, 34), (1.0, 2.0), lambda x, y: not blocks_view(x, y, 2.6))
scatter("tree", 80, (-75, 75), (24, 66), (0.5, 0.95), lambda x, y: not blocks_view(x, y, 14.0))
scatter("palm", 40, (-60, 60), (18, 50), (0.7, 1.1), lambda x, y: not blocks_view(x, y, 8.0))
# leaves around where he lies, for the close shots
for x, y, s in [(1.9, 1.5, 1.0), (-1.7, -1.7, 1.2), (1.2, -1.9, 0.9), (-2.4, 1.6, 0.9), (2.6, -0.8, 1.1)]:
    place("fern", x, y, s, swaying=True)
for x, y in [(2.2, 0.55), (-1.9, -0.9), (0.2, 1.55), (-0.9, -1.5)]:
    place("flower", x, y, 0.85)
for x, y, s in [(-2.6, 0.2, 0.8), (3.3, 2.4, 1.4), (-3.5, -3.0, 1.6)]:
    place("rock", x, y, s * 0.7, index=0, sink=0.15)

# the wall of trees around the clearing (open towards the city, behind the foliage)
ring = 0
for radius, count in [(7.5, 12), (12.0, 18), (18.0, 26), (26.0, 36), (36.0, 44)]:
    for i in range(count):
        a = i / count * math.tau + random.uniform(-0.12, 0.12) + ring
        x, y = math.cos(a) * radius * random.uniform(0.9, 1.15), 1.0 + math.sin(a) * radius * random.uniform(0.9, 1.15)
        if y > EDGE - 1.5 or (y > 3.0 and abs(x) < 6.5) or shades_clearing(x, y, 12.0, 3.2):
            continue
        place("tree" if random.random() < 0.8 else "palm", x, y, random.uniform(0.75, 1.2))
    ring += 0.37
scatter("tree", 70, (-70, 70), (-80, -36), (0.9, 1.4), lambda x, y: True)
scatter("tree", 50, (-80, -36), (-36, 12), (0.9, 1.4), lambda x, y: True)
scatter("tree", 50, (36, 80), (-36, 12), (0.9, 1.4), lambda x, y: True)
# two trees framing the way out
place("tree", -8.0, 11.5, 1.0, index=1)
place("tree", 8.6, 12.0, 0.9, index=0)
place("palm", -5.2, 13.2, 0.9, index=0, swaying=True)
place("palm", 5.8, 13.6, 1.0, index=1, swaying=True)
# big leaves either side of the way out, framing the view from the ridge
for x, y, s in [(-4.4, 12.0, 1.7), (4.6, 11.8, 1.8), (-6.0, 9.5, 1.8), (6.0, 9.0, 1.9), (-2.9, 13.4, 0.8), (3.1, 13.6, 0.8)]:
    place("broad", x, y, s, swaying=True)


def hanging_vines(name, count, spread, drop):
    b = Builder()
    for _ in range(count):
        x, y = random.uniform(-spread[0], spread[0]), random.uniform(-spread[1], spread[1])
        length = random.uniform(drop * 0.4, drop)
        points = [Vector((x + math.sin(k * 0.8 + x) * 0.07, y, -length * k / 10)) for k in range(11)]
        b.tube(points, [0.012] * 11, "bark", 4)
        for p in points[1:]:
            for _ in range(2):
                b.leaf(p, rand_dir(-0.9, 0.1), random.uniform(0.12, 0.24), 0.09, "leaf1")
    return b.mesh(name)


# the roof of leaves over him, with gaps for the sky and the sun
def canopy_roof():
    b = Builder()
    for _ in range(105):
        a, r = random.uniform(0, math.tau), math.sqrt(random.random()) * 9.5
        centre = Vector((math.cos(a) * r, math.sin(a) * r, random.uniform(6.2, 10.5)))
        to_ground = centre - TO_SUN * (centre.z / TO_SUN.z)     # where its shadow falls
        if centre.y > 5.5 or math.hypot(centre.x + 0.6, centre.y + 0.2) < 1.7 or math.hypot(to_ground.x, to_ground.y) < 2.1:
            continue
        leaf_clump(b, centre, random.uniform(0.7, 1.4), random.randint(20, 45), 0.42, random.choice(["leaf0", "leaf0", "leaf1", "leaf2"]))
    for i in range(7):     # boughs reaching in
        a = i / 7 * math.tau + 0.4
        out = Vector((math.cos(a), math.sin(a), 0))
        if out.y > 0.5:
            continue
        b.tube([out * 9.0 + Vector((0, 0, 7.0)), out * 5.0 + Vector((0, 0, 8.2)), out * 1.8 + Vector((0, 0, 8.4))],
               [0.2, 0.12, 0.04], "bark", 7, v_scale=4)
    return b.mesh("CanopyRoof")


add_object("CanopyRoof", canopy_roof())
vines2 = add_object("Vines_Roof", hanging_vines("VinesRoof", 20, (5.0, 4.0), 3.0), (-0.5, -1.0, 7.6))
sway(vines2, math.radians(2.0), 5.1, 2.0)


def curtain(name, side):
    """One half of the wall of leaves at the ridge, from the ground to well over head height."""
    b = Builder()
    for _ in range(330):
        centre = Vector((side * random.uniform(0.0, 17.0), random.uniform(-0.9, 0.9), random.uniform(-0.3, 7.5)))
        leaf_clump(b, centre, random.uniform(0.6, 1.1), 26, 0.55, random.choice(["leaf0", "leaf0", "leaf2", "leaf1"]))
    for _ in range(26):
        x = side * random.uniform(0.2, 16.0)
        b.tube([(x, 0.3, -0.5), (x + random.uniform(-0.5, 0.5), 0.2, 4.0), (x + random.uniform(-1, 1), 0.0, 8.0)],
               [0.09, 0.06, 0.02], "bark", 5, v_scale=5)
    obj = add_object(name, b.mesh(name), (0, 15.4, 0))
    vines = add_object(f"{name}_Vines", hanging_vines(f"{name}Vines", 18, (2.4, 0.6), 4.0), (side * 2.4, -1.4, 6.0))
    vines.parent = obj
    # closed until the camera reaches it, drawn aside by 33.5 s, and gone once the shot cuts away
    for seconds, offset, drop in [(0.0, 0.0, 0.0), (29.2, 0.0, 0.0), (30.6, 2.2, 0.0), (32.2, 7.5, -0.5), (34.15, 19.0, -2.0),
                                  (34.25, 40.0, -60.0), (LENGTH, 40.0, -60.0)]:
        obj.location = (side * offset, 15.4, drop)
        obj.keyframe_insert("location", frame=min(frame(seconds), END))


curtain("Curtain_L", -1)
curtain("Curtain_R", 1)


# drifting motes of light
def motes():
    spore = Builder()
    spore.ball((0, 0, 0), (0.008, 0.008, 0.008), "glow_gold", 6, 4)
    mesh = spore.mesh("Mote")
    for i in range(60):
        home = Vector((random.uniform(-4, 4), random.uniform(-3.5, 9), random.uniform(0.25, 3.2)))
        obj = add_object(f"Mote_{i:02d}", mesh, home)
        phase = random.uniform(0, 20)
        for f in list(range(1, END + 1, 12)) + [END]:
            t = f / FPS
            obj.location = home + Vector((math.sin(t * 0.31 + phase), math.cos(t * 0.23 + phase * 2), math.sin(t * 0.41 + phase) * 0.6)) * 0.45
            obj.keyframe_insert("location", frame=f)


motes()


# ================================================================ the city
# Near the ridge, real towers (city_towers.py: twelve designs with tileable PBR facades); beyond, flat cards carrying the same
# towers rendered into an impostor atlas (make_city_impostors.py, run it first), sprawling off to the mountains.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import city_towers  # noqa: E402

_before_city = random.getstate()     # restored after the city: what follows (mountains, groves, flyers) stays as it was
CITY_ASSETS = os.path.join(ROOT, "scenes", "CityAssets")
for file in os.listdir(os.path.join(CITY_ASSETS, "textures")):
    shutil.copyfile(os.path.join(CITY_ASSETS, "textures", file), os.path.join(TEXTURES, file))
CITY = city_towers.materials(TEXTURES)
towers = [city_towers.build(k, CITY) for k in range(len(city_towers.DESIGNS))]
NEEDLE, TWISTED, SAIL, MUSHROOM, DOME, STEPPED, TWINS, HALO, SLAB, CLUSTER, ANTENNA, TERRACED, HELIX, HOURGLASS, TRIAD, ARCH, \
    CRYSTAL, PODS, GRAND_DOME, BLADE, CRESCENT, GARDEN_HILL, HALL, FINS, PLATFORM, ORBS, LATTICE = range(27)
FAR_SCALE = 3.0       # how far the far city (and the mountains beyond it) reaches, against the first city's 900 m


def add_tower(kind, x, y, scale, z_scale=1.0, label="City"):
    counter["tower"] = counter.get("tower", 0) + 1
    add_object(f"{label}_{counter['tower']:03d}", towers[kind], (x, y, VALLEY - 1.0),
               (0, 0, random.uniform(0, math.tau)), (scale, scale, scale * z_scale))


OX, OY = -122.0, -40.0           # the title picture's city, moved to stand round the spire the cinematic's camera is aimed at
# The city of the title picture: not a field of towers but a handful of great, different buildings, grouped. A tall back rank of
# slender silver spires of different shapes and heights; a middle rank of arches, orbs and fins; on the shore in front, a glass dome
# flanked by long halls and garden terraces; low gardens and a few small pavilions between, with groves. Each stands apart, so
# each is seen whole, and the skyline rises to a centre and falls away on both sides.
LANDMARKS = [
    # back rank (tall)
    (NEEDLE, 128, 410, 1.7), (BLADE, 62, 384, 1.35), (BLADE, 198, 396, 1.45), (LATTICE, 262, 372, 1.15), (HELIX, 160, 352, 1.25),
    (TWISTED, 22, 360, 1.2), (TWINS, 312, 392, 1.1), (HALO, -22, 428, 1.15), (ANTENNA, 232, 436, 1.3), (TRIAD, 96, 346, 1.1),
    (HOURGLASS, 208, 340, 1.0), (SAIL, -64, 344, 1.0),
    # middle rank
    (CRESCENT, 150, 300, 1.25), (ORBS, 44, 296, 0.95), (FINS, 280, 308, 1.0), (STEPPED, 6, 306, 0.8), (TERRACED, -96, 330, 0.9),
    (ARCH, 330, 330, 0.9), (CRYSTAL, -130, 360, 0.8),
    # the shore
    (GRAND_DOME, 150, 236, 1.05), (HALL, 52, 214, 0.95), (PLATFORM, 262, 244, 0.8), (GARDEN_HILL, -36, 244, 1.05),
    (GARDEN_HILL, 340, 252, 0.85), (DOME, 96, 252, 0.55), (MUSHROOM, -100, 280, 0.8), (PODS, 218, 262, 0.6), (DOME, 330, 280, 0.6),
]
taken = []
for kind, x, y, size in LANDMARKS:
    x, y = x + OX, y + OY
    add_tower(kind, x, y, size, 1.0, "Spire" if kind == NEEDLE else "City")
    taken.append((x, y))
# low pavilions and gardens between them (never tall), well spaced
LOW = [HALL, PLATFORM, GARDEN_HILL, DOME, MUSHROOM, TERRACED, PODS, STEPPED, ORBS]
for _ in range(4000):
    if len(taken) >= len(LANDMARKS) + 34:
        break
    x, y = random.uniform(-190, 380) + OX, random.uniform(205, 440) + OY
    if any(math.hypot(x - a, y - c) < 42 for a, c in taken):
        continue
    taken.append((x, y))
    add_tower(random.choice(LOW), x, y, random.uniform(0.22, 0.4) * (1.4 - 0.5 * smooth((y - 205) / 235)), random.uniform(0.8, 1.2))


def city_impostors():
    """The far city: one card per tower, standing on the valley floor and turned to face the ridge."""
    layout = json.load(open(os.path.join(CITY_ASSETS, "impostors.json")))
    cols, rows, cells = layout["cols"], layout["rows"], layout["cells"]
    m = bpy.data.materials.new("City_Impostor")
    m.use_nodes = True
    t = m.node_tree
    p = next(n for n in t.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    image = t.nodes.new("ShaderNodeTexImage")
    image.image = bpy.data.images.load(os.path.join(TEXTURES, "CityImpostors_BaseColor.png"))
    t.links.new(image.outputs["Color"], p.inputs["Base Color"])
    t.links.new(image.outputs["Alpha"], p.inputs["Alpha"])         # a cut-out (the exporter writes its cutoff)
    p.inputs["Base Color"].default_value = (1, 1, 1, 1)
    p.inputs["Metallic"].default_value = 1.0                       # its maps (found by name) carry the values
    p.inputs["Roughness"].default_value = 1.0
    p.inputs["Emission Color"].default_value = (1, 1, 1, 1)
    p.inputs["Emission Strength"].default_value = 2.0
    verts, faces, uvs = [], [], []
    rng = random.Random(91)
    reach = 870 * FAR_SCALE * 0.97
    spots, grid, cell = [], {}, 60.0

    def spacing(x, y):
        return 130.0 * (1.0 + 1.0 * smooth((math.hypot(x, y - 10) - 500) / 2000))

    tries = 0
    while tries < 400000 and len(spots) < 700:
        tries += 1
        x, y = rng.uniform(-reach, reach), rng.uniform(150, reach)
        inside = math.hypot(x, (y - 180) * 1.05) < 840 * FAR_SCALE * 0.87
        outside_near = y > 485 or abs(x) > 405
        if not (inside and outside_near):
            continue
        gap = spacing(x, y)
        gx, gy = int(x // cell), int(y // cell)
        if any(math.hypot(x - a, y - b) < gap for dx in (-1, 0, 1) for dy in (-1, 0, 1) for a, b in grid.get((gx + dx, gy + dy), ())):
            continue
        spots.append((x, y))
        grid.setdefault((gx, gy), []).append((x, y))
    for x, y in spots:
        cell = cells[rng.randrange(len(cells))]
        far = smooth((math.hypot(x, y - 10) - 450) / 2000)
        scale = rng.uniform(0.35, 0.65) + far * 0.75
        w, h = cell["width"] * scale, cell["height"] * scale * rng.uniform(0.85, 1.15)
        d = Vector((0 - x, 10 - y, 0)).normalized()
        right = Vector((-d.y, d.x, 0))                             # turned so the card's front looks along d
        base = Vector((x, y, VALLEY - 1.5)) + right * (cell["offset_x"] * scale)
        k = len(verts)
        verts += [base - right * (w / 2), base + right * (w / 2), base + right * (w / 2) + Vector((0, 0, h)),
                  base - right * (w / 2) + Vector((0, 0, h))]
        faces.append([k, k + 1, k + 2, k + 3])
        u0, u1 = cell["col"] / cols, (cell["col"] + 1) / cols
        v0, v1 = cell["row"] / rows, (cell["row"] + 1) / rows
        uvs.append([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
    mesh = bpy.data.meshes.new("CityImpostors")
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(m)
    layer = mesh.uv_layers.new(name="UVMap")
    for poly, uv in zip(mesh.polygons, uvs):
        for loop, value in zip(poly.loop_indices, uv):
            layer.data[loop].uv = value
    add_object("CityImpostors", mesh)
    print(f"INTROCINE city: {len(taken)} towers, {len(spots)} impostor cards")


city_impostors()


def _replay_first_city():
    """Draws the random numbers the first version of the city drew (12 landmarks, then up to 150 towers), so what follows the
    city (the mountains, the groves, the flyers) comes out as it always has."""
    random.setstate(_before_city)
    for _ in range(12):
        random.uniform(0, math.tau)
    placed = []
    for _ in range(2000):
        if len(placed) >= 150:
            break
        x, y = random.uniform(-380, 380), random.uniform(150, 560)
        if any(math.hypot(x - a, y - b) < 27 for a, b in placed):
            continue
        placed.append((x, y))
        random.choices(range(6), weights=[2, 2, 2, 1, 4, 3])
        random.uniform(0.3, 0.55)
        random.uniform(0.7, 1.15)
        random.uniform(0, math.tau)


_replay_first_city()


def city_floor():
    b = Builder()
    # a river, canals and ringed plazas on the valley floor
    left, right = [], []
    for k in range(41):
        x = -700 + k * 35
        y = 122 + math.sin(x * 0.011) * 22
        left.append((x, y - 17, VALLEY + 0.5))
        right.append((x, y + 17, VALLEY + 0.5))
    b.grid([left, right], "water", closed=False)
    for radius, width, key in [(48, 5, "plaza"), (96, 7, "water"), (160, 6, "plaza"), (230, 5, "window")]:
        for z in [VALLEY + 0.9]:
            rows = [[(6 + math.cos(a) * r, 330 + math.sin(a) * r, z) for a in (i / 96 * math.tau for i in range(96))]
                    for r in (radius, radius + (width if key != "window" else 1.2))]
            b.grid(rows, key)
    add_object("CityFloor", b.mesh("CityFloor"))


city_floor()


def bridges():
    b = Builder()
    ox, oy = -122.0, -40.0
    spans = [((150, 236, 30), (52, 214, 20)), ((150, 300, 60), (44, 296, 50)), ((150, 300, 60), (280, 308, 50)),
             ((128, 410, 50), (62, 384, 50)), ((128, 410, 50), (198, 396, 50)), ((160, 352, 40), (96, 346, 40)),
             ((262, 244, 24), (150, 236, 24))]
    spans = [((a[0] + ox, a[1] + oy, a[2]), (c[0] + ox, c[1] + oy, c[2])) for a, c in spans]
    for a, c in spans:
        a, c = Vector((a[0], a[1], VALLEY + a[2])), Vector((c[0], c[1], VALLEY + c[2]))
        points = [a.lerp(c, t) + Vector((0, 0, math.sin(t * math.pi) * 9)) for t in (k / 16 for k in range(17))]
        b.tube(points, [1.1] * 17, "ivory", 8)
        b.tube([p + Vector((0, -1.7, 0.3)) for p in points], [0.25] * 17, "window", 4)
    # great rings floating over the centre
    for radius, height, tube_r, key in [(34, 232, 1.5, "ivory"), (36.6, 232, 0.4, "window"), (21, 252, 0.9, "gold")]:
        pts = [(6 + math.cos(a) * radius, 370 + math.sin(a) * radius, VALLEY + height) for a in (i / 64 * math.tau for i in range(65))]
        b.tube(pts, [tube_r] * 65, key, 8)
    add_object("Bridges", b.mesh("Bridges"))


bridges()


def far_ground():
    """The valley floor beyond the terrain's own edge (x +-900, y 900), out under the far city and the mountains: it meets
    the terrain at its edges and does not overlap it."""
    b = Builder()
    edge, out, z = 900.0, 4200.0, VALLEY
    for (x0, x1, y0, y1) in ((-out, out, edge, out), (edge, out, -out, edge), (-out, -edge, -out, edge)):
        quad = [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
        b.verts.extend(Vector(p) for p in quad)
        k = len(b.verts) - 4
        b.faces.append([k, k + 1, k + 2, k + 3])
        b.mats.append(b.slot("park"))
        b.uvs.append([(p[0] / 30, p[1] / 30) for p in quad])
    add_object("FarGround", b.mesh("FarGround"))


far_ground()


def lake():
    """The lake between the ridge and the city, as in the main menu's picture."""
    b = Builder()
    z = VALLEY + 0.8
    b.face([(-1400, 28, z), (1400, 28, z), (1400, 186, z), (-1400, 186, z)], "water", [(0, 0), (1, 0), (1, 1), (0, 1)])
    add_object("Lake", b.mesh("Lake"))


lake()


def mountains():
    b = Builder()
    for _ in range(38):
        a = random.uniform(0.02, math.pi - 0.02)
        r = random.uniform(760, 1000) * FAR_SCALE              # beyond the far city
        centre = (math.cos(a) * r, 180 + math.sin(a) * r * 0.85, VALLEY - 4)
        radius, height = random.uniform(110, 240) * FAR_SCALE * 0.8, random.uniform(60, 185) * FAR_SCALE * 0.75
        rows = []
        seed = random.uniform(0, 100)
        for k in range(8):
            t = k / 7
            row = []
            for i in range(16):
                an = i / 16 * math.tau
                bump = 1 + noise.noise(Vector((math.cos(an) * 2 + seed, math.sin(an) * 2, t * 3))) * 0.5
                rr = radius * (1 - t) ** 1.15 * bump + 1.0
                row.append((centre[0] + math.cos(an) * rr, centre[1] + math.sin(an) * rr, centre[2] + height * t))
            rows.append(row)
        b.grid(rows, "mountain")
    add_object("Mountains", b.mesh("Mountains", smooth_faces=False))


mountains()

# groves between the buildings
for i in range(260):
    x, y = random.uniform(-330, 330), random.uniform(68, 330)
    if y < 190:                      # the lake is in front of the city
        continue
    place(random.choice(["tree", "tree", "palm"]), x, y, random.uniform(0.7, 1.3), z=VALLEY - 0.5)

# the greening of the city: groves of trees with palms and ferns, flower beds and mossy rocks, standing round and between the
# buildings (each clear of them), so the towers rise out of gardens
def city_greens(min_y):
    state = random.getstate()
    rng = random.Random(404)
    xs, ys = [t[0] for t in taken], [t[1] for t in taken]
    x0, x1, y0, y1 = min(xs) - 70, max(xs) + 70, max(min(ys) - 30, min_y), max(ys) + 50

    def clear(x, y, r):
        return all(math.hypot(x - a, y - b) > r for a, b in taken)

    for _ in range(260):
        cx, cy = rng.uniform(x0, x1), rng.uniform(y0, y1)
        spread = rng.uniform(14, 30)
        for _ in range(rng.randint(9, 20)):
            x, y = cx + rng.gauss(0, spread * 0.55), cy + rng.gauss(0, spread * 0.55)
            if y > min_y and clear(x, y, 34):
                place(rng.choice(["tree", "tree", "palm"]), x, y, rng.uniform(3.2, 6.0), z=VALLEY - 0.5)
        for _ in range(rng.randint(8, 18)):
            x, y = cx + rng.gauss(0, spread * 0.7), cy + rng.gauss(0, spread * 0.7)
            if y > min_y and clear(x, y, 32):
                place(rng.choice(["broad", "broad", "fern"]), x, y, rng.uniform(5.0, 9.0), z=VALLEY - 0.5)
        for _ in range(rng.randint(0, 4)):
            x, y = cx + rng.gauss(0, spread * 0.5), cy + rng.gauss(0, spread * 0.5)
            if y > min_y and clear(x, y, 32):
                place("flower", x, y, rng.uniform(3.5, 6.0), z=VALLEY - 0.5)
        if rng.random() < 0.35:
            x, y = cx + rng.gauss(0, spread * 0.4), cy + rng.gauss(0, spread * 0.4)
            if y > min_y and clear(x, y, 34):
                place("rock", x, y, rng.uniform(3.0, 7.0), z=VALLEY - 0.5)
    random.setstate(state)


city_greens(150)


def planet():
    """A ringed giant in the northern sky: this is not Earth."""
    b = Builder()
    radius = 330.0
    rows, keys = [], []
    for k in range(29):
        t = math.pi * k / 28 - math.pi / 2
        rows.append([(math.cos(a) * math.cos(t) * radius, math.sin(a) * math.cos(t) * radius, math.sin(t) * radius)
                     for a in (i / 48 * math.tau for i in range(48))])
        keys.append("band" if (k % 7 in (2, 3) or k % 11 == 6) else "planet")
    for k in range(28):
        b.grid(rows[k:k + 2], keys[k])
    for inner, outer in [(430, 505), (522, 600), (612, 628)]:
        b.grid([[(math.cos(a) * r, math.sin(a) * r, 0) for a in (i / 96 * math.tau for i in range(96))] for r in (inner, outer)], "ring")
    return add_object("Planet", b.mesh("Planet"), (-1150, 3300, 1220), (math.radians(14), math.radians(-24), 0))


def world_texture(name, seed, tint_a, tint_b, craters):
    """A blue, cratered world: soft continents of two tints, with craters (dark floors, bright rims) over them."""
    w, h = 1024, 512
    base = fbm(w, 8, seed, 6)[:h, :]
    rgb = colour_by(base * 1.5 - 0.25, [(0.0, tint_a), (1.0, tint_b)])
    rng = numpy.random.default_rng(seed)
    u = numpy.linspace(0, 1, w)[None, :].repeat(h, 0)
    v = numpy.linspace(0, 1, h)[:, None].repeat(w, 1)
    for _ in range(craters):
        cu, cv, r = rng.random(), 0.1 + 0.8 * rng.random(), 0.006 + rng.random() ** 3 * 0.05
        d = numpy.hypot((u - cu + 0.5) % 1.0 - 0.5, (v - cv) * 2.0) / r
        rgb = rgb * (1 - 0.35 * numpy.clip(1.2 - d, 0, 1)[..., None]) + 0.12 * numpy.exp(-((d - 1.05) / 0.12) ** 2)[..., None]
    return save_image(name, rgb)


world_a = world_texture("World_BaseColor", 61, (0.06, 0.14, 0.34), (0.22, 0.42, 0.72), 90)
world_b = world_texture("Moon_BaseColor", 62, (0.10, 0.18, 0.30), (0.30, 0.46, 0.66), 30)
M["world"] = material("World", rough=0.85, emission=(0.10, 0.22, 0.45), strength=0.35, texture=world_a)
M["moon"] = material("Moonlet", rough=0.85, emission=(0.12, 0.2, 0.38), strength=0.3, texture=world_b)


def sphere_object(name, key, radius, location):
    b = Builder()
    rows = [[(math.cos(a) * math.cos(math.pi * k / 40 - math.pi / 2) * radius,
              math.sin(a) * math.cos(math.pi * k / 40 - math.pi / 2) * radius,
              math.sin(math.pi * k / 40 - math.pi / 2) * radius)
             for a in (i / 64 * math.tau for i in range(65))] for k in range(41)]
    start = len(b.verts)
    n = 65
    for row in rows:
        b.verts.extend(Vector(p) for p in row)
    slot = b.slot(key)
    for r in range(40):
        for i in range(64):
            b.faces.append([start + r * n + i, start + r * n + i + 1, start + (r + 1) * n + i + 1, start + (r + 1) * n + i])
            b.mats.append(slot)
            b.uvs.append([(i / 64, r / 40), ((i + 1) / 64, r / 40), ((i + 1) / 64, (r + 1) / 40), (i / 64, (r + 1) / 40)])
    return add_object(name, b.mesh(name), location, (math.radians(70), 0, math.radians(30)))


sphere_object("World", "world", 820.0, (-1150, 3300, 1220))


def moonlet():
    b = Builder()
    b.ball((0, 0, 0), (85, 85, 85), "ring", 32, 20)
    add_object("Moonlet", b.mesh("Moonlet"), (520, 3300, 1620))


sphere_object("Moonlet", "moon", 95.0, (520, 3300, 1620))


def flyers():
    """Craft gliding between the towers: the city's detailed flying car (flying_car.py, shared with the main menu)."""
    import flying_car
    mesh = flying_car.build("Flyer")

    def fly(name, a, c, t0, t1, scale):
        a, c = Vector(a), Vector(c)
        d = c - a
        obj = add_object(name, mesh, a, (0, 0, math.atan2(-d.x, d.y)), scale)
        for f in list(range(1, END + 1, 6)) + [END]:
            t = (f / FPS - t0) / (t1 - t0)
            obj.location = a.lerp(c, t % 1.0) + Vector((0, 0, math.sin(t * 9) * 1.5))
            obj.keyframe_insert("location", frame=f)

    fly("Flyer_Near", (-130, 105, 14), (150, 150, 26), 30.0, 52.0, 1.6)
    fly("Flyer_Far", (190, 240, 46), (-200, 270, 60), 26.0, 66.0, 2.2)
    for i in range(14):
        y = random.uniform(170, 430)
        z = VALLEY + random.uniform(40, 150)
        side = random.choice([-1, 1])
        fly(f"Flyer_{i:02d}", (side * 340, y, z), (-side * 340, y + random.uniform(-80, 80), z + random.uniform(-15, 15)),
            random.uniform(0, 30), random.uniform(70, 130), random.uniform(1.0, 1.8))


flyers()


# ================================================================ the man
# The player character (scenes/Characters/Player/Player.blend, built by make_player_character.py), appended, with his
# performance (introcine_player.py). Nothing above draws on the random numbers after this point, so the jungle and the
# city come out the same whatever he does.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import introcine_player  # noqa: E402

rig = introcine_player.install(scene, TEXTURES, ground_height, FPS, END, LENGTH)


# ================================================================ camera
def catmull(points, times, t):
    """A smooth path through the points at the given times."""
    if t <= times[0]:
        return points[0]
    if t >= times[-1]:
        return points[-1]
    i = next(k for k in range(len(times) - 1) if times[k] <= t <= times[k + 1])
    t0, t1 = times[i], times[i + 1]
    h = t1 - t0
    u = (t - t0) / h

    def tangent(k):
        a, b = max(k - 1, 0), min(k + 1, len(points) - 1)
        if k == 0 or k == len(points) - 1:
            return (points[b] - points[a]) * (0.35 / (times[b] - times[a]))   # ease in and out at the ends
        return (points[b] - points[a]) / (times[b] - times[a])

    m0, m1 = tangent(i) * h, tangent(i + 1) * h
    u2, u3 = u * u, u * u * u
    return points[i] * (2 * u3 - 3 * u2 + 1) + m0 * (u3 - 2 * u2 + u) + points[i + 1] * (-2 * u3 + 3 * u2) + m1 * (u3 - u2)


V = Vector
# Each shot: its start, the sun shadows' reach, the haze's density, whether depth of field is on (with its f-stop),
# and its camera keys (seconds, position, target, lens mm, roll degrees).
SHOTS = [
    # 1. his own eyes: the leaves overhead
    dict(start=0.0, shadow=45, fog=0.005, dof=None, shake=0.012, keys=[
        (0.0, V((0.66, 0.0, 0.34)), V((0.2, 0.25, 8)), 22, 9), (4.2, V((0.66, 0.0, 0.34)), V((0.35, -0.1, 8)), 22, 5),
        (7.8, V((0.66, 0.0, 0.37)), V((-1.6, -0.9, 8)), 21, -4), (11.2, V((0.66, 0.02, 0.40)), V((-1.0, 2.6, 7)), 21, -11)]),
    # 2. down through the canopy to the man on the forest floor
    dict(start=11.2, shadow=40, fog=0.008, dof=2.8, shake=0.006, keys=[
        (11.2, V((-0.4, -1.5, 5.8)), V((0.2, 0.0, 0.2)), 32, -14), (15.0, V((0.1, -2.0, 3.3)), V((0.3, 0.0, 0.2)), 36, -3),
        (19.4, V((1.9, -1.9, 1.05)), V((0.35, 0.0, 0.22)), 42, 0)]),
    # 3. he stands, and looks about him
    dict(start=19.4, shadow=40, fog=0.007, dof=2.8, shake=0.010, keys=[
        (19.4, V((-0.9, -3.0, 0.55)), V((0.15, 0.0, 0.35)), 36, 0), (21.8, V((-1.5, -2.7, 0.8)), V((-0.2, 0.0, 0.75)), 36, 0),
        (23.4, V((-2.1, -2.0, 1.45)), V((-0.38, 0.0, 1.42)), 42, 0), (26.8, V((-2.5, -0.5, 1.62)), V((-0.38, 0.0, 1.52)), 52, 0)]),
    # 4. past his shoulder, through the leaves, and up: the city
    # (the forest's haze thins as the camera comes out through the leaves, to the vista's, so the cut after does not jump)
    dict(start=26.8, shadow=90, fog=0.0022, fog_fade=(29.5, 32.7, 0.00035), dof=None, shake=0.008, keys=[
        (26.8, V((0.55, -2.3, 1.75)), V((-0.2, 4.0, 1.7)), 32, 0), (29.0, V((0.45, 2.0, 2.05)), V((0.0, 16.0, 2.2)), 28, 0),
        (31.3, V((0.1, 10.0, 3.1)), V((0.0, 60.0, 1.0)), 26, 0), (34.2, V((0.0, 22.0, 8.5)), V((2.0, 320.0, 12.0)), 26, 0)]),
    # 5. the vista, then up to a sky that is not Earth's
    dict(start=34.2, shadow=420, fog=0.00035, dof=None, shake=0.002, keys=[
        (34.2, V((-34.0, 42.0, 20.0)), V((0.0, 320.0, 14.0)), 30, 0), (38.2, V((-12.0, 58.0, 25.0)), V((-10.0, 330.0, 36.0)), 29, 0),
        (41.0, V((0.0, 66.0, 28.0)), V((-88.0, 330.0, 106.0)), 26, 0), (44.0, V((5.0, 70.0, 29.0)), V((-62.0, 330.0, 112.0)), 28, 0)]),
    # 6. close on him: what he remembers
    dict(start=44.0, shadow=40, fog=0.003, dof=2.8, focus=-0.11, shake=0.007, keys=[
        (44.0, V((-0.95, 12.75, 1.58)), V((0.0, 11.0, 1.60)), 62, 0), (47.4, V((-0.62, 12.55, 1.63)), V((0.0, 11.0, 1.62)), 68, 0),
        (51.8, V((0.45, 12.45, 1.66)), V((0.02, 11.0, 1.62)), 62, 0), (55.8, V((1.55, 12.1, 1.55)), V((0.0, 11.0, 1.52)), 50, 0)]),
    # 7. behind him on the ridge
    dict(start=55.8, shadow=120, fog=0.0008, dof=None, shake=0.004, keys=[
        (55.8, V((2.2, 7.2, 1.6)), V((0.1, 20.0, 1.7)), 38, 0), (60.0, V((1.4, 7.3, 1.75)), V((0.3, 30.0, 2.2)), 35, 0),
        (64.0, V((0.9, 7.4, 1.85)), V((0.4, 60.0, 4.0)), 32, 0)]),
    # 8. "where the hell am I": away from him and up, until he is a speck and the city sprawls off to the mountains
    dict(start=64.0, shadow=300, fog=0.0004, dof=None, shake=0.003, keys=[
        (64.0, V((-1.0, 7.4, 2.0)), V((0.2, 40.0, 3.0)), 30, 0), (68.0, V((-1.6, 6.2, 3.9)), V((0.4, 40.0, -5.0)), 27, 0),
        (71.0, V((-1.5, 4.5, 14.0)), V((1.0, 120.0, 4.0)), 26, 0), (74.5, V((-1.0, -4.0, 62.0)), V((2.0, 420.0, 18.0)), 26, 0),
        (LENGTH, V((-0.5, -22.0, 150.0)), V((2.0, 640.0, 40.0)), 26, 0)]),
]


def shot_at(seconds):
    return [s for s in SHOTS if frame(s["start"]) <= frame(seconds)][-1]


camera_data = bpy.data.cameras.new("CineCamera")
camera_data.sensor_width = 36.0
camera_data.clip_start, camera_data.clip_end = 0.1, 8000.0   # (the near plane sets the depth precision far off)
camera = add_object("Camera", camera_data)
camera.rotation_mode = "QUATERNION"
scene.camera = camera

previous_q = None
for f in range(1, END + 1):
    t = (f - 1) / FPS
    shot = [s for s in SHOTS if frame(s["start"]) <= f][-1]
    keys = shot["keys"]
    times = [k[0] for k in keys]
    position = catmull([k[1] for k in keys], times, t)
    target = catmull([k[2] for k in keys], times, t)
    lens = catmull([V((k[3], 0, 0)) for k in keys], times, t).x
    roll = catmull([V((k[4], 0, 0)) for k in keys], times, t).x
    # a hand-held breath
    amount = shot["shake"]
    wobble = V((noise.noise(V((t * 0.55, 1.1, 0))), noise.noise(V((t * 0.55, 5.7, 0))), noise.noise(V((t * 0.55, 9.3, 0)))))
    distance = (target - position).length
    target = target + wobble * (amount * 2.2 * min(distance, 30.0))
    position = position + V((wobble.y, wobble.z, wobble.x)) * amount
    q = (target - position).to_track_quat("-Z", "Y") @ Quaternion((0, 0, 1), math.radians(roll))
    if previous_q is not None:
        q.make_compatible(previous_q)
    previous_q = q.copy()
    camera.location = position
    camera.rotation_quaternion = q
    camera_data.lens = lens
    camera.keyframe_insert("location", frame=f)
    camera.keyframe_insert("rotation_quaternion", frame=f)
    camera_data.keyframe_insert("lens", frame=f)


# ================================================================ titles
# The opening credits and the title, in the logos' style: their geometry-node titles (scenes/Intro3.blend), drawn by the
# engine from the text, with the same effects (a glitch as each comes in, the outline tracing itself on, the face filling
# in, a glitch as it goes), standing in the scene itself.
INTRO3 = os.path.join(ROOT, "scenes", "Intro3.blend")
FONTS = os.path.join(ROOT, "RefugeeSceneTest", "assets", "intro3", "fonts")
with bpy.data.libraries.load(INTRO3, link=False) as (src, dst):
    dst.node_groups = ["GN_C1_Word", "GN_C2_Word", "GN_C3_Small", "GN_C3_Name"]
for font, file in (("Audiowide Regular", "Audiowide-Regular.ttf"), ("Orbitron Regular", "Orbitron.ttf")):
    if font in bpy.data.fonts:
        bpy.data.fonts[font].filepath = os.path.join(FONTS, file)
        if bpy.data.fonts[font].packed_file is None:
            bpy.data.fonts[font].pack()
REVEAL, OUTLINE, GLITCH = 5, 6, 7
# The logos' materials are made for a black screen; in daylight their copies here glow a little brighter (not so bright that
# the screen's bloom spreads them over the whole picture), and the face is less of a mirror.
edge = bpy.data.materials["Txt_Edge"]
edge.node_tree.animation_data_clear()            # its strength is keyed for the logo's timing
for node in edge.node_tree.nodes:
    if node.bl_idname == "ShaderNodeEmission":
        node.inputs["Strength"].default_value = 10.0
face = bpy.data.materials["Txt_Face"]
for node in face.node_tree.nodes:
    if node.bl_idname == "ShaderNodeBsdfPrincipled":
        node.inputs["Base Color"].default_value = (0.70, 0.82, 0.95, 1.0)
        node.inputs["Metallic"].default_value = 0.35
        node.inputs["Emission Strength"].default_value = 2.0


def camera_at(seconds):
    scene.frame_set(frame(seconds))
    return camera.matrix_world.copy()


# The text is made at most this tall by its graph and the object is scaled up to its size: the outline's points are a fixed
# distance apart in the graph, so a graph-size letter 17 m tall would have 17 times the points of a logo's (and the engine
# remakes the mesh for every frame of the animation).
GRAPH_SIZE = 0.6


def title(name, group, text, size, spacing, depth, thick, seed, location, rotation):
    obj = bpy.data.objects.new(name, bpy.data.meshes.new(name))
    obj.location = location
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = rotation
    k = max(size / GRAPH_SIZE, 1.0)
    obj.scale = (k, k, k)
    size, depth, thick = size / k, depth / k, thick / k
    scene.collection.objects.link(obj)
    modifier = obj.modifiers.new("GN", "NODES")
    modifier.node_group = bpy.data.node_groups[group]
    for index, value in {0: text, 2: size, 3: spacing, 4: depth, 5: 0.0, 6: 0.0, 7: 0.0, 8: seed, 9: thick}.items():
        getattr(modifier.properties.inputs, f"Socket_{index}").value = value
    return obj


def title_keys(obj, index, pairs):
    for seconds, value in pairs:
        getattr(obj.modifiers["GN"].properties.inputs, f"Socket_{index}").value = float(value)
        obj.keyframe_insert(f'modifiers["GN"].properties.inputs.Socket_{index}.value', frame=frame(seconds))


def credit(obj, t_in, t_out, trace=1.7, delay=0.0):
    """The logos' entrance and exit: a glitch, the outline tracing on, the face filling in; a glitch burst, then gone."""
    t0 = t_in + delay
    title_keys(obj, GLITCH, [(t0 - 0.05, 0.0), (t0, 1.0), (t0 + 0.26, 0.0), (t_out - 0.45, 0.0), (t_out - 0.12, 0.85), (t_out, 1.0)])
    # (keys at least two frames apart: closer ones fall on the same frame, and the later one replaces the earlier)
    title_keys(obj, OUTLINE, [(t0, 0.0), (t0 + trace, 1.0), (t_out - 0.09, 1.0), (t_out, 0.0)])
    title_keys(obj, REVEAL, [(t0 + trace * 0.45, 0.0), (t0 + trace * 1.25, 1.0), (t_out - 0.09, 1.0), (t_out, 0.0)])
    for seconds, hidden in ((0.0, True), (t0 - 0.13, True), (t0 - 0.05, False), (t_out + 0.05, False), (t_out + 0.13, True)):
        obj.hide_render = hidden
        obj.keyframe_insert("hide_render", frame=frame(seconds))


def facing_view(view, distance, offset=(0.0, 0.0)):
    """A point `distance` in front of the camera (and offset across and up its picture), and the rotation that stands the text
    square to the picture and upright in it."""
    rot = view.to_quaternion()
    p = view.to_translation() + rot @ Vector((offset[0], offset[1], -distance))
    return p, rot


# "STAR SIGNAL / Presents": over the valley before the city, in the vista ("Wherever I was")
view = camera_at(37.6)
p, rot = facing_view(view, 42.0, (0.0, 3.0))
up = rot @ Vector((0, 1, 0))
star = title("Title_StarSignal", "GN_C1_Word", "STAR SIGNAL", 4.4, 1.12, 0.6, 0.045, 3, p, rot)
presents = title("Title_Presents", "GN_C2_Word", "Presents", 5.0, 1.06, 0.7, 0.050, 21, p - up * 6.4, rot)
credit(star, 35.0, 39.2, trace=1.7)
credit(presents, 35.0, 39.2, trace=1.2, delay=1.5)

# "An / Antony Wells / Game": out over the valley beside him, from behind him on the ridge ("The question now is")
view = camera_at(59.5)
p, rot = facing_view(view, 12.0, (2.1, 1.7))
up = rot @ Vector((0, 1, 0))
an = title("Title_An", "GN_C3_Small", "AN", 0.42, 2.1, 0.06, 0.010, 31, p + up * 0.95, rot)
name = title("Title_AntonyWells", "GN_C3_Name", "Antony Wells", 0.86, 1.05, 0.12, 0.014, 33, p, rot)
game = title("Title_Game", "GN_C3_Small", "GAME", 0.42, 2.1, 0.06, 0.010, 35, p - up * 0.90, rot)
credit(an, 56.5, 62.5, trace=1.0)
credit(name, 56.5, 62.5, trace=1.9, delay=0.5)
credit(game, 56.5, 62.5, trace=1.0, delay=1.6)

# ---------------------------------------------------------------- the REFUGEE title's own look
def jungle_to_scifi():
    """The REFUGEE title's textures, across the word from left to right: dark leafy greens with networks of veins, dissolving
    block by block into light blue with circuit traces and nodes. Returns (colour, emission) as (h, w, 3) arrays, row 0 at the
    bottom (Blender's order)."""
    w, h = 2048, 512
    rng = numpy.random.default_rng(42)
    u = numpy.linspace(0, 1, w)[None, :].repeat(h, 0)
    v = numpy.linspace(0, 1, h)[:, None].repeat(w, 1)
    aspect = w / h

    # the jungle: veins between leaf-shaped cells (a warped Voronoi), mottled greens
    def tile_noise(cells, seed):
        big = value_noise(w, cells, seed)              # w x w, tileable
        return big[:h, :]
    wx = tile_noise(10, 73) - 0.5
    wy = tile_noise(10, 74) - 0.5
    px = u * aspect * 7.0 + wx * 0.9
    py = v * 7.0 + wy * 0.9
    gx, gy = numpy.floor(px).astype(int), numpy.floor(py).astype(int)
    jitter = rng.random((64, 64, 2))
    f1 = numpy.full((h, w), 9.0)
    f2 = numpy.full((h, w), 9.0)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            cx, cy = gx + dx, gy + dy
            j = jitter[cx % 64, cy % 64]
            d = numpy.hypot(px - (cx + j[..., 0]), py - (cy + j[..., 1]))
            closer = d < f1
            f2 = numpy.where(closer, f1, numpy.minimum(f2, d))
            f1 = numpy.where(closer, d, f1)
    veins = 1.0 - numpy.clip((f2 - f1) / 0.07, 0, 1)
    fine = tile_noise(90, 75)
    small_veins = numpy.clip(1.0 - numpy.abs(numpy.sin((px * 2.7 + fine * 3) * numpy.pi)) / 0.12, 0, 1) * (1 - f1) * 0.6
    mottle = tile_noise(30, 76)
    jungle = colour_by(mottle * 1.3 - 0.15, [(0.0, (0.02, 0.10, 0.03)), (0.6, (0.07, 0.28, 0.06)), (1.0, (0.16, 0.42, 0.08))])
    leafy = numpy.clip(veins + small_veins, 0, 1)[..., None]
    jungle = jungle * (1 - leafy) + numpy.array((0.45, 0.78, 0.20)) * leafy
    jungle_glow = numpy.array((0.10, 0.30, 0.05)) * leafy

    # the sci-fi side: a grid of traces, some segments lit, with nodes where they end, over panels
    cols, rows = 96, 24
    cu, cv = u * cols, v * rows
    iu, iv = numpy.floor(cu).astype(int), numpy.floor(cv).astype(int)
    fu, fv = cu - iu, cv - iv
    hseg = rng.random((cols + 1, rows + 1)) < 0.45
    vseg = rng.random((cols + 1, rows + 1)) < 0.30
    width = 0.09
    hline = (numpy.abs(fv - 0.5) < width) & hseg[iu % (cols + 1), iv % (rows + 1)]
    vline = (numpy.abs(fu - 0.5) < width * aspect / (cols / rows)) & vseg[iu % (cols + 1), iv % (rows + 1)]
    nodes = (numpy.hypot((fu - 0.5) * cols / rows / aspect * aspect, fv - 0.5) < 0.22) & (rng.random((cols + 1, rows + 1)) < 0.12)[iu % (cols + 1), iv % (rows + 1)]
    rings = numpy.abs(numpy.hypot((fu - 0.5), fv - 0.5) - 0.32) < 0.05
    rings &= (rng.random((cols + 1, rows + 1)) < 0.06)[iu % (cols + 1), iv % (rows + 1)]
    panels = (numpy.minimum(numpy.abs(((u * 12) % 1) - 0.5), numpy.abs(((v * 3) % 1) - 0.5)) > 0.485)
    traces = (hline | vline | nodes | rings).astype(float)
    scifi = colour_by(tile_noise(16, 77) * 0.6 + 0.2, [(0.0, (0.30, 0.55, 0.80)), (1.0, (0.55, 0.80, 0.98))])
    scifi = scifi * (1 - 0.25 * panels[..., None])
    scifi = scifi * (1 - traces[..., None]) + numpy.array((0.85, 0.98, 1.0)) * traces[..., None]
    scifi_glow = numpy.array((0.05, 0.12, 0.18)) + numpy.array((0.55, 0.95, 1.0)) * traces[..., None]

    # the change: across the middle of the word, in square blocks (the jungle being turned into data)
    edge = numpy.clip((u - 0.28) / 0.44 + (tile_noise(6, 78) - 0.5) * 0.35, 0, 1)
    block = rng.random((64, 16))[(u * 63.99).astype(int), (v * 15.99).astype(int)]
    m = (block < edge).astype(float)
    m = numpy.clip(m * 0.85 + edge * 0.15, 0, 1)[..., None]
    colour = jungle * (1 - m) + scifi * m
    glow = jungle_glow * (1 - m) + scifi_glow * m
    return colour, glow


def refugee_group():
    """A copy of the title graph whose face and outline carry the jungle-to-sci-fi textures."""
    colour, glow = jungle_to_scifi()
    face_col = save_image("Refugee_Title_BaseColor", colour)
    save_image("Refugee_Title_Emission", glow)
    edge_glow = colour_by(numpy.linspace(-0.15, 1.15, 512)[None, :].repeat(64, 0),
                          [(0.0, (0.25, 0.85, 0.15)), (0.45, (0.25, 0.85, 0.15)), (0.6, (0.35, 0.85, 1.0)), (1.0, (0.55, 0.95, 1.0))])
    edge_col = save_image("Refugee_Edge_BaseColor", edge_glow * 0.05)
    save_image("Refugee_Edge_Emission", edge_glow)

    def textured(name, image, rough, metal, strength):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        p = next(n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
        p.inputs["Base Color"].default_value = (1, 1, 1, 1)
        p.inputs["Roughness"].default_value = rough
        p.inputs["Metallic"].default_value = metal
        p.inputs["Emission Color"].default_value = (1, 1, 1, 1)
        p.inputs["Emission Strength"].default_value = strength
        node = m.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        m.node_tree.links.new(node.outputs["Color"], p.inputs["Base Color"])
        return m

    face = textured("Refugee_Face", face_col, 0.35, 0.2, 4.5)
    edge = textured("Refugee_Edge", edge_col, 0.5, 0.0, 9.0)
    group = bpy.data.node_groups["GN_C1_Word"].copy()
    group.name = "GN_C1_Word_Refugee"
    for node in group.nodes:
        if node.bl_idname == "GeometryNodeSetMaterial":
            current = node.inputs["Material"].default_value
            node.inputs["Material"].default_value = face if current and current.name == "Txt_Face" else edge
    return group.name


# "REFUGEE": the title, in the sky over the city, coming into view as the camera rises
view = camera_at(77.5)
centre, rot = facing_view(view, 190.0, (0.0, 35.0))      # in front of the central spire
refugee = title("Title_Refugee", refugee_group(), "REFUGEE", 26.0, 1.10, 3.4, 0.23, 7, centre, rot)
credit(refugee, 72.0, LENGTH - 0.1, trace=2.4)
scene.frame_set(1)


# ================================================================ lights (the sun and moon are the sky system's)
def point_light(name, location, colour, energy, reach, shadows=False, radius=0.0):
    data = bpy.data.lights.new(name, "POINT")
    data.color = colour
    data.energy = energy
    data.use_shadow = shadows
    data.shadow_soft_size = radius
    data.use_custom_distance = True
    data.cutoff_distance = reach
    data.refugee.volumetric = False
    return add_object(name, data, location)


def key_energy(obj, pairs):
    for seconds, energy in pairs:
        obj.data.energy = energy
        obj.data.keyframe_insert("energy", frame=min(frame(seconds), END))


# soft bounce under the leaves where he lies and rises
fill = point_light("Fill_Clearing", (-1.2, -1.6, 2.4), (1.0, 0.86, 0.62), 55, 9.0)
key_energy(fill, [(0.0, 30), (11.2, 30), (11.25, 110), (26.8, 100), (29.0, 25), (LENGTH, 25)])
cool = point_light("Rim_Clearing", (1.8, 1.7, 1.7), (0.45, 0.75, 1.0), 40, 7.0)
key_energy(cool, [(0.0, 0), (11.2, 0), (11.25, 40), (26.8, 40), (28.0, 0), (LENGTH, 0)])
# the close shot on the ridge: a warm key and a cool rim
# (the key casts soft shadows: without them the brow, nose and cheekbones shade nothing and the face reads as a flat mask)
face = point_light("Face_Key", (-1.1, 12.5, 2.0), (1.0, 0.88, 0.75), 0, 5.0, shadows=True, radius=0.12)
key_energy(face, [(0.0, 0), (43.9, 0), (44.0, 160), (55.7, 160), (55.8, 0), (LENGTH, 0)])
rim = point_light("Face_Rim", (1.0, 10.2, 2.2), (0.4, 0.7, 1.0), 0, 4.0)
key_energy(rim, [(0.0, 0), (43.9, 0), (44.0, 30), (55.7, 30), (55.8, 0), (LENGTH, 0)])
# the memory of the chase: a red light that beats on him as he looks back
alarm = point_light("Memory_Red", (-1.1, 10.3, 2.0), (1.0, 0.06, 0.03), 0, 6.0)
beats = [(0.0, 0), (47.3, 0)]
t = 47.5
while t < 52.0:
    strength = 450 * math.sin((t - 47.0) / 5.4 * math.pi)
    beats += [(t, strength), (t + 0.42, strength * 0.06)]
    t += 0.85
beats += [(52.4, 0), (LENGTH, 0)]
key_energy(alarm, beats)


# ================================================================ sky
# The engine's sky lights the scene: a late-afternoon sun in the west-south-west, with a small red companion near it, thin
# high cloud and scattered cumulus, and a faint alien tint in the air.
sky = scene.refugee_sky
sky.on = True
sky.time = float(os.environ.get("IC_TIME", 9.0))      # morning sun: warm side light, long shadows
sky.day = 100
sky.latitude = 38.0
sky.sun_intensity = 5.0
sky.ambient = float(os.environ.get("IC_AMB", 1.0))   # the fill a third of the key or less: shape, not a bright day
sky.aerosol = 1.0
sky.alien = 0.22
sky.alien_hue = 172.0
sky.second_sun = "red_dwarf"
sky.exposure_bias = float(os.environ.get("IC_EXP", 0.85))
sky.second_sun_longitude = -58.0
sky.second_sun_latitude = 14.0
sky.moon = "large_slow"
sky.moon_radius = 2.2
sky.moon_phase = 0.62
sky.cumulus = 0.28
sky.cirrus = 0.4
sky.cloud_shadows = False
sky.cloud_motion_scale = 1.0          # physical: the camera's flights should not sweep the clouds across the sky


# ================================================================ post processing
s = scene.refugee
s.volumetrics = True
s.taa_on = True
s.taa_sharpen = 0.35
s.bloom_on = True
s.bloom_threshold = 3.0               # above the city's lights (2.2): only the titles' glowing edges bloom
s.bloom_knee = 0.4
s.bloom_intensity = 0.55
s.bloom_tint = (1.0, 0.86, 0.68)
s.bloom_smoothing = 0.4
s.bloom_stable = True
s.motion_on = True
s.motion_shutter = 0.45
s.ssr_on = False
s.gi_on = False                       # off unless asked for: it spreads the titles' glow over the whole city
s.gi_intensity = 1.0
s.gi_reach = 0.8
s.dof_on = False
s.dof_sensor_height = 20.25
scene.view_settings.view_transform = "AgX"
# The film grade the menu has too: cool, deep shadows, warm highlights, firmer contrast, darker corners.
s.grade_on = True
s.grade_saturation = float(os.environ.get("IC_SAT", 1.3))
s.grade_contrast = float(os.environ.get("IC_CON", 1.12))
s.grade_shadows = (0.84, 0.93, 1.04)
s.grade_highlights = (1.08, 1.0, 0.88)
s.grade_vignette = float(os.environ.get("IC_VIG", 0.5))


def key_setting(name, seconds, value):
    setattr(s, name, value)
    s.keyframe_insert(name, frame=min(max(frame(seconds), 1), END))


# depth of field follows each shot: on or off, focused on what the camera looks at
for f in list(range(1, END + 1, 6)) + [frame(x["start"]) for x in SHOTS] + [frame(x["start"]) - 1 for x in SHOTS[1:]]:
    t = (f - 1) / FPS
    shot = [x for x in SHOTS if frame(x["start"]) <= f][-1]
    times = [k[0] for k in shot["keys"]]
    distance = (catmull([k[2] for k in shot["keys"]], times, t) - catmull([k[1] for k in shot["keys"]], times, t)).length
    lens = catmull([V((k[3], 0, 0)) for k in shot["keys"]], times, t).x
    key_setting("dof_on", t, shot["dof"] is not None)
    key_setting("dof_f_stop", t, shot["dof"] or 8.0)
    # (a shot's `focus` moves the plane from the point looked at, e.g. forward from the middle of a head to its eyes)
    key_setting("dof_focus_distance", t, min(max(distance + shot.get("focus", 0.0), 0.1), 200.0))
    key_setting("dof_focal_length", t, lens)

# exposure, in stops: waking (two heavy blinks), dips between places, and the fade out
BLACK = -16.0
EXPOSURE = [
    (0.0, BLACK), (2.4, BLACK), (3.4, -2.8), (3.75, -7.0), (4.15, -1.4), (4.7, -1.7), (5.0, -6.0), (5.5, 0.2), (7.4, -0.8),
    (10.6, -0.8), (11.15, -5.0), (11.2, -5.0), (11.9, 0.95),
    (19.3, 0.95), (19.4, 0.45),      # the forest floor, in the shade of the canopy: half a stop up
    (26.8, 0.45), (29.5, 0.2), (32.5, -0.75),
    (43.5, -0.75), (43.95, -4.0), (44.0, -4.0), (44.6, 0.25),
    (47.4, 0.25), (49.5, -0.25), (52.4, 0.25), (55.75, 0.25), (55.8, -0.7),
    (75.0, -0.7), (77.2, -1.8), (78.4, -3.8), (79.3, BLACK), (LENGTH, BLACK),
]
view = scene.view_settings
for seconds, stops in EXPOSURE:
    view.exposure = stops
    view.keyframe_insert("exposure", frame=min(frame(seconds), END))
view.exposure = 0.0
scene.frame_set(1)


# ================================================================ save and export
bpy.ops.wm.save_as_mainfile(filepath=BLEND)

from refugee_xport import collect_scene  # noqa: E402  (the add-on is enabled above)

export = collect_scene.collect_scene(bpy.context, EXPORT)
for name, data in export.files.items():
    path = os.path.join(EXPORT, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as out:
        out.write(data)

cine = {
    "length": LENGTH,
    "shots": [{"start": (frame(x["start"]) - 1) / FPS, "shadow_distance": x["shadow"], "fog": x["fog"],
               **({"fog_fade": list(x["fog_fade"])} if "fog_fade" in x else {})} for x in SHOTS],
    # the worlds in the sky, with the air the engine draws round each (scene::fx::Atmosphere)
    "planets": [{"centre": [-1150, 3300, 1220], "radius": 820.0, "colour": [0.25, 0.55, 1.0], "height": 0.16, "fade": 2},
                {"centre": [520, 3300, 1620], "radius": 95.0, "colour": [0.25, 0.55, 1.0], "height": 0.2}],
}
with open(os.path.join(EXPORT, "cine.json"), "w") as out:
    json.dump(cine, out, indent=1)

triangles = sum(len(p.vertices) - 2 for o in scene.objects if o.type == "MESH" for p in o.data.polygons)
print("INTROCINE warnings:", export.warnings[:12])
print(f"INTROCINE nodes {export.node_count} meshes {export.mesh_count} skeletal {export.skeletal_count} "
      f"animated {export.track_count} frames {END} instanced triangles {triangles}")
