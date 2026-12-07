"""Builds the main menu's background, saves it as scenes/MainMenu.blend and exports it for the engine (assets/scenes/MainMenu).

The view from the ridge over the lake to the city, a huge blue world in the sky, with flying cars (flying_car.py) crossing between
the towers and over the water, waterfalls down the cliff, wind in the leaves and the REFUGEE title. It loops: every animated
thing repeats within LENGTH seconds and the last frame equals the first.

Run:  blender -b --python BlenderXPort/scenes/make_mainmenu_scene.py      (with the Refugee Exporter enabled)
Rebuilds everything, so hand edits to the .blend or the export folder are replaced.
(Built from the opening cinematic's jungle, city and title code: make_introcine_scene.py.)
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
from mathutils import Euler, Matrix, Quaternion, Vector, noise

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BLEND = os.path.join(ROOT, "scenes", "MainMenu.blend")
EXPORT = os.path.join(ROOT, "RefugeeGame", "assets", "scenes", "MainMenu")
TEXTURES = os.path.join(EXPORT, "textures")

FPS = 24
LENGTH = 40.0                      # the loop, in seconds: every animation repeats within it
END = int(round(LENGTH * FPS))     # the last frame (END + 1) equals the first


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
scene.name = "MainMenu"
scene.frame_start, scene.frame_end = 1, END + 1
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


_PERM = numpy.random.default_rng(4242).random((256, 256))
_BIG = numpy.random.default_rng(777).random((1024, 1024))      # cell values for the cliff's rock blocks


def cell(ix, iz, seed):
    """A random 0..1 per integer cell (arrays or ints)."""
    return _BIG[(numpy.asarray(iz) * 7 + seed * 131) & 1023, (numpy.asarray(ix) * 3 + seed * 57) & 1023]


def vnoise_big(x, y, seed):
    """Like vnoise, on a 1024-cell lattice, for fine detail over long faces without repeats."""
    x = x + seed * 17.13
    y = y + seed * 31.71
    xi, yi = numpy.floor(x).astype(int), numpy.floor(y).astype(int)
    fx, fy = x - xi, y - yi
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    x0, y0 = xi & 1023, yi & 1023
    x1, y1 = (x0 + 1) & 1023, (y0 + 1) & 1023
    a = _BIG[y0, x0] * (1 - fx) + _BIG[y0, x1] * fx
    b = _BIG[y1, x0] * (1 - fx) + _BIG[y1, x1] * fx
    return a * (1 - fy) + b * fy


def vnoise(x, y, seed):
    """Smooth value noise at any (x, y) arrays; the lattice repeats every 256 cells."""
    x = x + seed * 17.13
    y = y + seed * 31.71
    xi, yi = numpy.floor(x).astype(int), numpy.floor(y).astype(int)
    fx, fy = x - xi, y - yi
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    x0, y0 = xi & 255, yi & 255
    x1, y1 = (x0 + 1) & 255, (y0 + 1) & 255
    a = _PERM[y0, x0] * (1 - fx) + _PERM[y0, x1] * fx
    b = _PERM[y1, x0] * (1 - fx) + _PERM[y1, x1] * fx
    return a * (1 - fy) + b * fy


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
    "glow_cyan": material("Glow_Cyan", (0.02, 0.05, 0.06), 0.4, emission=(0.25, 0.7, 1.0), strength=6.0),
    "glow_violet": material("Glow_Violet", (0.05, 0.02, 0.06), 0.4, emission=(0.85, 0.3, 1.0), strength=6.0),
    "glow_gold": material("Glow_Gold", (0.06, 0.05, 0.02), 0.4, emission=(1.0, 0.72, 0.3), strength=7.0),
    # city
    "ivory": material("City_Ivory", (0.62, 0.55, 0.45), 0.35),
    "pearl": material("City_Pearl", (0.30, 0.46, 0.62), 0.22, 0.35),
    "glass": material("City_Glass", (0.03, 0.22, 0.34), 0.08, 0.9),
    "gold": material("City_Gold", (0.85, 0.48, 0.12), 0.22, 1.0),
    "window": material("City_Light", (0.3, 0.5, 0.6), 0.3, emission=(0.45, 0.85, 1.0), strength=2.2),
    "park": material("City_Park", (0.035, 0.14, 0.035), 0.9),
    "water": material("City_Water", (0.004, 0.06, 0.18), 0.4, 0.0, emission=(0.02, 0.27, 0.66), strength=1.0),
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
EDGE = 13.0       # where the ridge falls away
VALLEY = -42.0
LAKE_Z = VALLEY + 0.8
CITY_SHIFT = 420.0     # the city stands this far back from where the cinematic has it, across the lake
LAKE_Y = (24.0, 214.0 + CITY_SHIFT)


def ground_height(x, y):
    n = noise.noise(Vector((x * 0.09, y * 0.09, 0.3))) * 0.9 + noise.noise(Vector((x * 0.31, y * 0.31, 7.0))) * 0.22
    high = n * 0.45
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
        b.ball(top, (0.07, 0.07, 0.1), glow, 8, 5)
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
    """Keys a gentle wind sway that repeats exactly over the loop."""
    base = obj.rotation_euler.copy()
    k = max(1, round(LENGTH / period))
    for f in list(range(1, END + 1, 8)) + [END + 1]:
        t = (f - 1) / FPS
        obj.rotation_euler = (base.x + math.sin(t / LENGTH * k * math.tau + phase) * amount,
                              base.y + math.sin(t / LENGTH * (k + 1) * math.tau + phase * 1.7) * amount * 0.7,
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




# ================================================================ the view from the ridge
def rock_texture():
    size = 512
    strata = value_noise(size, 6, 40)[:, :1].repeat(size, axis=1) * 0.5 + fbm(size, 10, 41, 6) * 0.9
    height = strata + fbm(size, 40, 42, 3) * 0.25
    rgb = colour_by(height - 0.2, [(0.0, (0.18, 0.17, 0.15)), (0.5, (0.40, 0.37, 0.31)), (1.0, (0.60, 0.56, 0.48))])
    moss = numpy.clip((fbm(size, 7, 43) - 0.5) * 5, 0, 1)[..., None]
    rgb = rgb * (1 - moss * 0.8) + numpy.array((0.12, 0.26, 0.07)) * moss * 0.8
    save_image("Cliff_Normal", normal_map(height, 10.0))
    return save_image("Cliff_BaseColor", rgb)


M["mountain"] = material("Mountain_Mist", (0.45, 0.58, 0.78), 1.0, 0.0, emission=(0.35, 0.5, 0.75), strength=0.5)
M["cliff"] = material("Cliff_Rock", rough=0.9, texture=rock_texture())
M["rock"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.36, 0.35, 0.31, 1.0)     # lighter stone
M["foam"] = material("Waterfall_Foam", (0.8, 0.9, 0.95), 0.3, emission=(0.75, 0.88, 1.0), strength=1.1)
M["fall"] = material("Waterfall", (0.8, 0.9, 0.95), 0.12, 0.0, emission=(0.6, 0.78, 0.92), strength=0.9)


def trunk_and_branch():
    """The trunk at the left edge of the picture, and a limb sweeping up and across the top left, hung with leaves."""
    b = Builder()
    trunk = [Vector((-2.15, 10.5, -6.0)), Vector((-2.2, 10.4, 0.0)), Vector((-2.1, 10.5, 4.2))]
    b.tube(trunk, [0.26, 0.22, 0.2], "bark", 10, v_scale=6)
    limb = [Vector((-2.1, 10.5, 4.0)), Vector((-1.3, 10.4, 4.7)), Vector((-0.2, 10.3, 5.4)), Vector((0.9, 10.2, 6.3)), Vector((1.8, 10.0, 7.2))]
    b.tube(limb, [0.17, 0.14, 0.11, 0.07, 0.04], "bark", 8, v_scale=4)
    for q in limb[1:]:
        leaf_clump(b, q + Vector((0, -0.2, -0.2)), 0.5, 14, 0.32, random.choice(["leaf0", "leaf1", "leaf2"]))
    obj = add_object("Trunk_L", b.mesh("Trunk_L"))
    sway(obj, math.radians(0.4), 8.0, 2.0)


def foreground():
    """What the camera looks past: a rock and a trunk on the left, ferns and big leaves, a palm each side."""
    for x, y, s in [(-2.6, 12.0, 2.3), (-4.6, 13.5, 2.0), (7.4, 12.0, 2.2), (-2.4, 7.4, 3.6), (-0.6, 6.2, 2.4)]:
        place("rock", x, y, s, index=1)
    trunk_and_branch()
    place("tree", -5.6, 12.5, 1.1, index=1)                  # the trunk at the left edge
    place("palm", 9.0, 9.5, 1.1, index=0, swaying=True)
    place("palm", -8.0, 8.0, 1.2, index=1, swaying=True)
    for x, y, s in [(-2.2, 11.6, 2.4), (-4.4, 12.2, 2.6), (3.2, 11.0, 2.4), (4.6, 12.4, 2.6), (-6.4, 10.6, 2.9), (7.4, 10.4, 2.8),
                    (1.4, 9.4, 1.9), (-0.4, 8.6, 1.8), (-8.0, 12.0, 2.5), (10.4, 12.0, 2.6), (-3.0, 7.0, 2.2), (5.0, 7.0, 2.2)]:
        place("broad", x, y, s, swaying=True)
    for x, y, s in [(-1.0, 11.0, 2.4), (2.2, 10.2, 2.4), (-3.2, 8.4, 3.0), (5.4, 9.6, 2.6), (0.4, 12.6, 2.0), (-5.6, 9.4, 2.8),
                    (-1.6, 6.8, 2.8), (1.2, 7.6, 2.6), (3.4, 6.6, 3.0), (-3.8, 6.4, 2.6), (6.4, 7.4, 3.0), (0.2, 5.6, 2.4)]:
        place("fern", x, y, s, swaying=True)
    for x, y in [(-0.2, 10.0), (2.8, 11.6), (-2.6, 12.0), (4.2, 10.4), (-5.4, 8.4), (6.6, 9.4), (-7.0, 10.0), (9.0, 11.0),
                 (-1.8, 7.0), (3.8, 7.6), (7.8, 7.0), (-4.2, 6.6)]:
        place("flower", x, y, random.uniform(2.2, 3.2))
    scatter("grass", 160, (-12, 12), (4, 13), (0.7, 1.3), lambda x, y: True)
    scatter("fern", 70, (-14, 14), (0, 13), (0.8, 1.5), lambda x, y: True)
    scatter("broad", 24, (-16, 16), (0, 13), (1.0, 1.6), lambda x, y: abs(x) > 3.0 or y < 9.5)
    scatter("fern", 60, (-12, 12), (2, 11), (1.6, 2.6), lambda x, y: True)
    scatter("flower", 80, (-10, 10), (3, 13), (1.0, 1.6), lambda x, y: True)


def boughs():
    """Branches reaching in from the top corners, hung with leaves, as the picture is framed by trees."""
    for s_, name in ((-1, "Bough_L"), (1, "Bough_R")):
        b = Builder()
        path = [Vector((s_ * 21.0, 24.0, -8.0)), Vector((s_ * 19.0, 25.0, 4.0)), Vector((s_ * 15.0, 26.5, 9.5)),
                Vector((s_ * 12.5, 28.0, 12.5)), Vector((s_ * 9.0, 30.0, 13.5))]
        if s_ > 0:                      # the right-hand one hugs the corner: the small world has to show past it
            path = [Vector((21.0, 24.0, -8.0)), Vector((22.5, 25.0, 6.0)), Vector((21.0, 26.5, 12.0)), Vector((19.5, 28.0, 15.0)),
                    Vector((18.0, 30.0, 17.0))]
        pts = []
        for a, c in zip(path, path[1:]):
            pts += [a.lerp(c, t / 4) for t in range(4)]
        pts.append(path[-1])
        b.tube(pts, [0.9 * (1 - i / len(pts)) + 0.08 for i in range(len(pts))], "bark", 7, v_scale=6)
        for i in range(8, len(pts)):
            leaf_clump(b, pts[i] + Vector((0, 0, -0.5)), (2.1 + 0.3 * (i % 3)) * (0.55 if s_ > 0 else 1.0), 40 if s_ < 0 else 22, 1.5, random.choice(["leaf0", "leaf1", "leaf2"]))
        for k in range(10):
            p = pts[random.randint(5, len(pts) - 1)]
            b.tube([p, p + Vector((s_ * 0.2, 0.4, -0.8)), p + Vector((s_ * 0.3, 0.6, -2.6))], [0.015] * 3, "bark", 4)
        obj = add_object(name, b.mesh(name))
        sway(obj, math.radians(0.8), 8.0, 1.0 if s_ < 0 else 3.0)


boughs()
foreground()
# the slope below the ridge, open towards the lake and thickening at the sides
scatter("broad", 120, (-45, 45), (14, 40), (1.0, 2.0), lambda x, y: not blocks_view(x, y, 2.6))
scatter("tree", 90, (-80, 80), (22, 70), (0.5, 0.95), lambda x, y: not blocks_view(x, y, 14.0))
scatter("palm", 50, (-70, 70), (18, 56), (0.7, 1.1), lambda x, y: not blocks_view(x, y, 8.0))
scatter("tree", 50, (-90, -20), (-60, 12), (0.9, 1.5), lambda x, y: True)
scatter("tree", 50, (20, 90), (-60, 12), (0.9, 1.5), lambda x, y: True)


# ---------------------------------------------------------------- the lake
def lake():
    b = Builder()
    z = LAKE_Z
    x0, x1 = -1400, 1400
    y0, y1 = LAKE_Y
    b.face([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], "water", [(0, 0), (1, 0), (1, 1), (0, 1)])
    add_object("Lake", b.mesh("Lake"))


lake()

# ---------------------------------------------------------------- the cliff with the waterfalls, across the water to the left
# A wall facing the camera: a high jungle plateau to the north, falling steeply to the lake along an edge that wanders a little.
CLIFF_X = (-300.0, -30.0)


def cliff_edge(x):
    return 322.0 + (x + 150.0) * 0.12 + noise.noise(Vector((x * 0.012, 0.0, 6.0))) * 38.0


def cliff_height(x, y):
    side = smooth((x - CLIFF_X[0]) / 50.0) * smooth((CLIFF_X[1] - x) / 70.0)             # fades out to the west and east
    depth = smooth((y - cliff_edge(x)) / 26.0) * (1.0 - smooth((y - cliff_edge(x) - 190.0) / 90.0))
    top = 82.0 * (0.8 + 0.4 * noise.noise(Vector((x * 0.01, y * 0.01, 3.0))))
    rough = noise.noise(Vector((x * 0.05, y * 0.05, 2.0))) * 7.0 + noise.noise(Vector((x * 0.16, y * 0.16, 5.0))) * 2.2
    face = noise.noise(Vector((x * 0.07, y * 0.3, 8.0))) * 9.0 * depth * (1.0 - depth) * 4.0     # ledges and buttresses
    z = VALLEY - 3.0 + side * (top * depth + (rough + face) * min(1.0, depth * 3.0))
    # The face: irregular, tilted beds (soft ledges of varying thickness), vertical buttresses and gullies where the rock is
    # jointed, and blocky fractured steps, with knobbly rock over all of it.
    on_face = side * min(1.0, depth * (1.0 - depth) * 6.0)
    if on_face > 0.0:
        z0 = z
        period = 3.5 + 4.5 * (0.5 + 0.5 * noise.noise(Vector((x * 0.012, 0.0, 21.0))))
        q = (z0 - VALLEY + x * 0.05) / period + noise.noise(Vector((x * 0.03, y * 0.03, 11.0))) * 1.3
        t = q - math.floor(q)
        z += on_face * period * 0.32 * (t ** 3 - t) * (0.4 + 0.6 * (0.5 + 0.5 * noise.noise(Vector((x * 0.02, 0.0, 23.0)))))
        ridge = 1.0 - abs(noise.noise(Vector((x * 0.075, y * 0.01, 17.0))))
        z += on_face * (ridge * ridge - 0.45) * 9.0
        row = math.floor((z0 - VALLEY) / 4.5 + noise.noise(Vector((x * 0.02, 0.0, 29.0))) * 0.8)
        col = math.floor((x + float(cell(row, 0, 1)) * 20.0) / (4.0 + float(cell(row, 1, 2)) * 6.0))
        z += on_face * (float(cell(col, row, 3)) - 0.5) * 2.6
        z += on_face * (noise.noise(Vector((x * 0.32, y * 0.32, z0 * 0.32))) * 0.9 + noise.noise(Vector((x * 0.9, y * 0.9, z0 * 0.9))) * 0.3)
    return z


FALL_SPOTS = [(-205.0, 14.0), (-150.0, 9.0), (-100.0, 18.0), (-60.0, 7.0)]      # (x, width) of the waterfalls
CLIFF_UX = (-340.0, -24.0)                    # the face's texture spans these x ...
CLIFF_UZ = (VALLEY - 4.0, VALLEY + 100.0)     # ... and these heights, seen from the lake (projected along y)


def cliff_texture():
    """One unique picture of the whole face (about 13 texels a metre): layered sandstone with cracks and water stains, moss on the
    ledges, dark wet rock and algae under the falls, jungle over the lip. Coloured by how steep the face is where the camera sees it."""
    tw, th = 4096, 1536
    nx = 768
    cx = numpy.linspace(*CLIFF_UX, nx)
    cy = numpy.arange(250.0, 470.0, 0.75)
    G = numpy.array([[cliff_height(x, y) for x in cx] for y in cy])
    front = numpy.maximum.accumulate(G, axis=0) + numpy.arange(len(cy))[:, None] * 1e-5
    dzdy = numpy.gradient(G, cy, axis=0)
    zt = numpy.linspace(*CLIFF_UZ, th)
    steep_lo, over_lo = numpy.empty((th, nx)), numpy.empty((th, nx))
    for i in range(nx):
        yf = numpy.interp(zt, front[:, i], cy)
        steep_lo[:, i] = numpy.interp(yf, cy, dzdy[:, i])
        over_lo[:, i] = zt > front[-1, i] - 0.5
    cols = numpy.linspace(0, nx - 1, tw)
    up = lambda a: numpy.stack([numpy.interp(cols, numpy.arange(nx), row) for row in a])
    steep = numpy.clip((up(steep_lo) - 0.8) / 1.6, 0, 1)          # 0: a ledge, 1: a sheer face
    over = up(over_lo)

    X, Z = numpy.meshgrid(numpy.linspace(*CLIFF_UX, tw), zt)
    vb = vnoise_big
    # Bedding: thick, tilted, warped beds, broken into blocks by joints; only some of the lines show.
    warp = vb(X / 35.0, Z / 35.0, 20) - 0.5
    bed = (Z - VALLEY + X * 0.05 + warp * 9.0) / 4.5
    row = numpy.floor(bed).astype(int)
    width = 4.0 + cell(row, 1, 2) * 6.0
    across = (X + cell(row, 0, 1) * 20.0 + (vb(X / 6.0, Z / 6.0, 21) - 0.5) * 2.0) / width
    col = numpy.floor(across).astype(int)
    block = cell(col, row, 3)
    fb, fa = bed - row, across - col
    show_bed = numpy.clip((vb(X / 9.0, Z / 3.0, 22) - 0.55) * 4.0, 0, 1)
    show_joint = (cell(col, row, 4) > 0.72) * numpy.clip((vb(X / 4.0, Z / 8.0, 23) - 0.35) * 3.0, 0, 1)
    line_bed = numpy.exp(-(numpy.minimum(fb, 1 - fb) * 4.5 / 0.08) ** 2) * show_bed
    line_joint = numpy.exp(-(numpy.minimum(fa, 1 - fa) * width / 0.12) ** 2) * show_joint
    lines = numpy.clip(line_bed * 0.7 + line_joint, 0, 1) * (0.3 + 0.4 * steep)
    grain = vb(X / 0.25, Z / 0.25, 5) * 0.5 + vb(X / 0.9, Z / 0.9, 6) * 0.5
    tone = (0.5 + (block - 0.5) * 0.12 + (vb(X / 16.0, Z / 11.0, 24) - 0.5) * 0.6 + (vb(X / 3.5, Z / 3.0, 25) - 0.5) * 0.3
            + (grain - 0.5) * 0.18)
    runoff = numpy.clip((vb(X / 1.8, Z / 28.0, 4) - 0.55) * 3.0, 0, 1) * numpy.clip((vb(X / 30.0, Z / 30.0, 26) - 0.3) * 2.0, 0, 1)
    mineral = numpy.clip((vb(X / 2.6, Z / 20.0, 27) - 0.72) * 5.0, 0, 1)
    sand = colour_by(tone, [(0.0, (0.20, 0.17, 0.14)), (0.4, (0.42, 0.36, 0.28)), (0.7, (0.60, 0.52, 0.41)), (1.0, (0.74, 0.68, 0.57))])
    grey = colour_by(tone, [(0.0, (0.18, 0.18, 0.18)), (0.5, (0.40, 0.39, 0.37)), (1.0, (0.62, 0.61, 0.58))])
    mixg = numpy.clip((vb(X / 45.0, Z / 25.0, 28) - 0.4) * 2.5, 0, 1)[..., None]
    rock = sand * (1 - mixg) + grey * mixg
    rock = rock * (1.0 - 0.45 * runoff - 0.6 * lines)[..., None]
    rock = rock * (1 - mineral[..., None] * 0.5) + numpy.array((0.80, 0.78, 0.72)) * mineral[..., None] * 0.5
    lichen = numpy.clip((vb(X / 0.8, Z / 0.8, 29) - 0.78) * 6.0, 0, 1) * numpy.clip((vb(X / 10.0, Z / 10.0, 30) - 0.5) * 3.0, 0, 1)
    rock = rock * (1 - lichen[..., None] * 0.6) + numpy.array((0.72, 0.74, 0.62)) * lichen[..., None] * 0.6
    patch = vb(X / 7.0, Z / 5.0, 7)
    moss_col = colour_by(patch, [(0.0, (0.09, 0.19, 0.05)), (0.6, (0.17, 0.32, 0.08)), (1.0, (0.28, 0.42, 0.12))])
    moss = numpy.clip((1.0 - steep) * 0.7 + (patch - 0.68) * 1.6, 0, 0.75)
    wet = numpy.zeros_like(X)
    for fx, width in FALL_SPOTS:
        wet = numpy.maximum(wet, numpy.exp(-((X - fx) / (width * 0.95 + vnoise(Z / 6.0, fx, 12) * 4.0)) ** 2))
    foot = numpy.clip((LAKE_Z + 4.0 - Z) / 4.0, 0, 1)
    wet = numpy.maximum(wet, foot)
    rgb = rock * (1.0 - 0.55 * wet)[..., None]
    algae = numpy.clip(wet * (0.4 + patch), 0, 1) * 0.55
    rgb = rgb * (1 - algae[..., None]) + numpy.array((0.05, 0.14, 0.09)) * algae[..., None]
    rgb = rgb * (1 - moss[..., None]) + moss_col * moss[..., None]
    jungle = colour_by(vb(X / 3.0, Z / 3.0, 13), [(0.0, (0.04, 0.12, 0.03)), (1.0, (0.12, 0.28, 0.06))])
    rgb = rgb * (1 - over[..., None]) + jungle * over[..., None]
    save_image("Cliff_Face_BaseColor", rgb)

    detail = tone * 0.8 + block * 0.25 + grain * 0.15 - lines * 0.9 + moss * 0.15
    px, pz = (CLIFF_UX[1] - CLIFF_UX[0]) / tw, (CLIFF_UZ[1] - CLIFF_UZ[0]) / th
    gx = (numpy.roll(detail, -1, 1) - numpy.roll(detail, 1, 1)) / (2 * px) * 0.06
    gz = (numpy.roll(detail, -1, 0) - numpy.roll(detail, 1, 0)) / (2 * pz) * 0.06
    n = numpy.stack([-gx, -gz, numpy.ones_like(gx)], -1)
    n /= numpy.linalg.norm(n, axis=-1, keepdims=True)
    normal = save_image("Cliff_Face_Normal", n * 0.5 + 0.5)
    colour = bpy.data.images["Cliff_Face_BaseColor"]
    m = material("Cliff_Face", (0.4, 0.36, 0.3), rough=0.88, texture=colour)
    t = m.node_tree
    image = t.nodes.new("ShaderNodeTexImage")
    image.image = normal
    normal.colorspace_settings.name = "Non-Color"
    bump = t.nodes.new("ShaderNodeNormalMap")
    t.links.new(image.outputs["Color"], bump.inputs["Color"])
    t.links.new(bump.outputs["Normal"], next(nd for nd in t.nodes if nd.bl_idname == "ShaderNodeBsdfPrincipled").inputs["Normal"])
    return m


def cliff_mesh():
    """The cliff as one smooth sheet: a metre apart where the face is, coarser over the plateau behind."""
    xs = numpy.arange(-340.0, -23.9, 1.25)
    ys = numpy.concatenate([numpy.arange(250.0, 440.0, 1.0), numpy.arange(440.0, 631.0, 4.0)])
    H = numpy.array([[cliff_height(x, y) for x in xs] for y in ys])
    X, Y = numpy.meshgrid(xs, ys)
    verts = numpy.stack([X, Y, H], -1).reshape(-1, 3)
    rows, cols = H.shape
    idx = numpy.arange(rows * cols).reshape(rows, cols)
    quads = numpy.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
    keep = H.ravel()[quads].max(1) >= VALLEY - 2.0
    quads = quads[keep]
    mesh = bpy.data.meshes.new("Cliff")
    mesh.from_pydata(verts.tolist(), [], quads.tolist())
    loop_v = numpy.empty(len(mesh.loops), dtype=numpy.int64)
    mesh.loops.foreach_get("vertex_index", loop_v)
    u = (verts[loop_v, 0] - CLIFF_UX[0]) / (CLIFF_UX[1] - CLIFF_UX[0])
    v = (verts[loop_v, 2] - CLIFF_UZ[0]) / (CLIFF_UZ[1] - CLIFF_UZ[0])
    mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", numpy.stack([u, v], -1).ravel())
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    mesh.materials.append(cliff_texture())
    add_object("Cliff", mesh)


cliff_mesh()


def slope(x, y):
    return Vector((cliff_height(x + 2, y) - cliff_height(x - 2, y), cliff_height(x, y + 2) - cliff_height(x, y - 2), 4.0))


# jungle on the plateau, and clinging to the ledges of the face
for _ in range(520):
    x, y = random.uniform(-330, -20), random.uniform(250, 520)
    z = cliff_height(x, y)
    n = slope(x, y)
    flat = n.z / n.length
    if z > LAKE_Z + 1.0 and (flat > 0.8 or (flat > 0.5 and random.random() < 0.35)):
        place(random.choice(["tree", "tree", "palm", "broad"]) if flat > 0.8 else random.choice(["broad", "fern", "palm"]),
              x, y, random.uniform(0.9, 1.9) if flat > 0.8 else random.uniform(2.0, 4.0), z=z, sink=0.3)

FALLS = []      # (the way down: points, from the lip to the lake)


def waterfall(x, width):
    """The way a fall runs down the cliff's face from its lip. The water itself (the stream, spray and mist) is the engine's: it is
    exported in fx.json and simulated and drawn there (NanoEngine scene::water)."""
    edge = cliff_edge(x)
    path = []
    for k in range(0, 61):
        y = edge + 34.0 - 64.0 * k / 60                       # from the plateau, over the lip, down the face
        z = max(max(cliff_height(x, y + d) for d in (-3.0, 0.0, 3.0)), LAKE_Z - 0.2) + 0.6
        path.append(Vector((x, y - 1.8 * smooth((edge + 8 - y) / 10.0) - 0.4, z)))     # clear of the ledges below the lip
    keep = [p for p in path if p.z > LAKE_Z + 0.2]
    path = keep + [Vector((keep[-1].x, keep[-1].y - 3.0, LAKE_Z + 0.4))]
    across = Vector((1.0, 0.0, 0.0))
    FALLS.append((path, across, width))


for fall_x, fall_w in FALL_SPOTS:
    waterfall(fall_x, fall_w)




# ---------------------------------------------------------------- the island in the lake
def island():
    cx, cy, radius, height = 46.0, 330.0, 42.0, 12.0
    b = Builder()
    rows = []
    for k in range(0, 14):
        t = k / 13
        rr = radius * (1.0 - t) ** 0.8 + 0.01
        rows.append([(cx + math.cos(a) * rr * (1 + noise.noise(Vector((math.cos(a) * 1.4, math.sin(a) * 1.4, 3.0))) * 0.35),
                      cy + math.sin(a) * rr * 0.8 * (1 + noise.noise(Vector((math.cos(a) * 1.4, math.sin(a) * 1.4, 4.0))) * 0.35),
                      LAKE_Z - 2.0 + (height + 2.0) * (1 - (1 - t) ** 1.6) + noise.noise(Vector((t * 3, a * 2, 1.0))) * 0.6)
                     for a in (i / 28 * math.tau for i in range(28))])
    b.grid(rows, "ground", closed=True, u_scale=6, v_scale=3)
    add_object("Island", b.mesh("Island"))
    for _ in range(26):
        a, r = random.uniform(0, math.tau), math.sqrt(random.random()) * radius * 0.78
        x, y = cx + math.cos(a) * r, cy + math.sin(a) * r * 0.8
        z = LAKE_Z - 2.0 + (height + 2.0) * (1 - (1 - max(0.0, 1 - r / (radius * 0.95))) ** 1.6)
        place(random.choice(["tree", "palm", "palm", "broad"]), x, y, random.uniform(0.5, 0.95), z=z, sink=0.2)
    for a in (0.5, 1.9, 3.4, 4.6, 5.5):
        x, y = cx + math.cos(a) * radius * 0.9, cy + math.sin(a) * radius * 0.72
        place("rock", x, y, random.uniform(1.4, 2.6), index=1, z=LAKE_Z - 0.4)


island()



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
    add_tower(kind, x, y, size, 1.0, "Spire" if kind == NEEDLE else "City")
    taken.append((x, y))
# low pavilions and gardens between them (never tall), well spaced
LOW = [HALL, PLATFORM, GARDEN_HILL, DOME, MUSHROOM, TERRACED, PODS, STEPPED, ORBS]
for _ in range(4000):
    if len(taken) >= len(LANDMARKS) + 34:
        break
    x, y = random.uniform(-190, 380), random.uniform(205, 440)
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
    for radius, width, key in []:
        for z in [VALLEY + 0.9]:
            rows = [[(6 + math.cos(a) * r, 330 + math.sin(a) * r, z) for a in (i / 96 * math.tau for i in range(96))]
                    for r in (radius, radius + (width if key != "window" else 1.2))]
            b.grid(rows, key)
    add_object("CityFloor", b.mesh("CityFloor"))


city_floor()


def bridges():
    b = Builder()
    spans = [((150, 236, 30), (52, 214, 20)), ((150, 300, 60), (44, 296, 50)), ((150, 300, 60), (280, 308, 50)),
             ((128, 410, 50), (62, 384, 50)), ((128, 410, 50), (198, 396, 50)), ((160, 352, 40), (96, 346, 40)),
             ((262, 244, 24), (150, 236, 24))]
    for a, c in spans:
        a, c = Vector((a[0], a[1], VALLEY + a[2])), Vector((c[0], c[1], VALLEY + c[2]))
        points = [a.lerp(c, t) + Vector((0, 0, math.sin(t * math.pi) * 9)) for t in (k / 16 for k in range(17))]
        b.tube(points, [1.1] * 17, "ivory", 8)
        b.tube([p + Vector((0, -1.7, 0.3)) for p in points], [0.25] * 17, "window", 4)
    # great rings floating over the centre
    for radius, height, tube_r, key in [(34, 232, 1.5, "ivory"), (36.6, 232, 0.4, "window"), (21, 252, 0.9, "gold")]:
        pts = [(128 + math.cos(a) * radius, 410 + math.sin(a) * radius, VALLEY + height) for a in (i / 64 * math.tau for i in range(65))]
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


# ---------------------------------------------------------------- mountains
# Dense heightfield ranges with ridged, eroded relief and a baked colour/normal map (rock, snow, forest at the foot, haze), in
# place of the old low cones. The mesh and the texture sample the same relief, at their own resolutions.
def range_relief(X, Y, seed, feature):
    """Ridged multifractal (sharp crests, soft valleys) with a little domain warp: 0..~1."""
    px, py = X / feature, Y / feature
    wx = vnoise(px * 0.7, py * 0.7, seed + 5) - 0.5
    wy = vnoise(px * 0.7 + 9.0, py * 0.7, seed + 6) - 0.5
    px, py = px + wx * 0.9, py + wy * 0.9
    total, amp, weight, norm = 0.0, 1.0, 1.0, 0.0
    for o in range(8):
        f = 2.0 ** o
        n = vnoise(px * f, py * f, seed + o)
        r = (1.0 - numpy.abs(2.0 * n - 1.0)) ** 2
        r = r * weight
        weight = numpy.clip(r * 1.8, 0.0, 1.0)
        total = total + r * amp
        norm += amp
        amp *= 0.5
    big = vnoise(px * 0.35, py * 0.35, seed + 40)
    return total / norm * (0.45 + 1.1 * big)


def range_height(u, v, width, depth, height, seed, feature):
    X, Y = (u - 0.5) * width, (0.5 - v) * depth
    rel = range_relief(X, Y, seed, feature)
    # Highest along the middle of the band, down to the ground at its front, back and ends.
    env = numpy.sin(numpy.pi * numpy.clip(v, 0, 1)) ** 0.8
    ends = numpy.clip(numpy.minimum(u, 1 - u) / 0.12, 0, 1)
    env = env * (ends * ends * (3 - 2 * ends))
    # A soft ceiling: broad massifs with sharp crests rather than lone needles.
    return height * env * numpy.tanh(rel * 1.9)


def mountain_range(name, centre, width, depth, height, seed, haze, res=(448, 192), tex=(2048, 1024), feature=380.0):
    """One range facing the camera: a heightfield mesh and its colour and normal maps."""
    cols, rows = res
    u, v = numpy.meshgrid(numpy.linspace(0, 1, cols), numpy.linspace(0, 1, rows))
    z = range_height(u, v, width, depth, height, seed, feature)
    X, Y = (u - 0.5) * width, (0.5 - v) * depth
    verts = numpy.stack([X, Y, z], -1).reshape(-1, 3)
    idx = numpy.arange(rows * cols).reshape(rows, cols)
    quads = numpy.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], quads.tolist())
    uv = mesh.uv_layers.new(name="UVMap")
    loop_v = numpy.empty(len(mesh.loops), dtype=numpy.int64)
    mesh.loops.foreach_get("vertex_index", loop_v)
    uvs = numpy.stack([u.ravel()[loop_v], 1.0 - v.ravel()[loop_v]], -1)
    uv.data.foreach_set("uv", uvs.ravel())
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()

    # The maps, from the same relief at the texture's resolution.
    tw, th = tex
    tu, tv = numpy.meshgrid(numpy.linspace(0, 1, tw), numpy.linspace(0, 1, th))
    hz = range_height(tu, tv, width, depth, height, seed, feature)
    px = width / tw
    py = depth / th
    gx = (numpy.roll(hz, -1, 1) - numpy.roll(hz, 1, 1)) / (2 * px)
    gy = (numpy.roll(hz, -1, 0) - numpy.roll(hz, 1, 0)) / (2 * py)
    gx[:, 0] = gx[:, -1] = 0
    gy[0] = gy[-1] = 0
    slope = numpy.hypot(gx, gy)
    alt = hz / height
    X, Y = (tu - 0.5) * width, (0.5 - tv) * depth
    streak = vnoise(X / 9.0, Y / 90.0, seed + 70)            # gullies running down the faces
    grain = vnoise(X / 3.0, Y / 3.0, seed + 71)
    patch = vnoise(X / 60.0, Y / 60.0, seed + 72)
    blur = hz.copy()
    for _ in range(6):
        blur = (blur + numpy.roll(blur, 3, 0) + numpy.roll(blur, -3, 0) + numpy.roll(blur, 3, 1) + numpy.roll(blur, -3, 1)) / 5.0
    cavity = numpy.clip((hz - blur) / (height * 0.02), -1, 1)

    rock = colour_by(patch * 0.8 + streak * 0.5 - 0.15,
                     [(0.0, (0.20, 0.21, 0.24)), (0.5, (0.36, 0.37, 0.40)), (1.0, (0.52, 0.51, 0.50))])
    forest = colour_by(patch, [(0.0, (0.06, 0.11, 0.09)), (1.0, (0.12, 0.19, 0.13))])
    snow_col = numpy.array((0.93, 0.95, 0.99))
    snowline = 0.34 + (patch - 0.5) * 0.25 + (streak - 0.5) * 0.12
    snow = numpy.clip((alt - snowline) / 0.08, 0, 1) * (1 - numpy.clip((slope - 0.9) / 0.5, 0, 1))
    trees = numpy.clip((0.22 - alt + (patch - 0.5) * 0.12) / 0.08, 0, 1) * (1 - numpy.clip((slope - 0.7) / 0.4, 0, 1))
    rgb = rock * (0.85 + 0.3 * grain[..., None])
    rgb = rgb * (1 - trees[..., None]) + forest * trees[..., None]
    rgb = rgb * (1 - snow[..., None]) + snow_col * snow[..., None]
    rgb = rgb * (0.78 + 0.22 * cavity[..., None])               # crevices darker, crests brighter
    # Aerial perspective: the foot of the range sinks into a pale blue mist; the whole range a little hazed.
    mist = numpy.clip(haze + (1 - haze) * (1 - numpy.clip(alt / 0.35, 0, 1)) ** 2 * 0.85, 0, 1)[..., None]
    rgb = rgb * (1 - mist) + numpy.array((0.66, 0.77, 0.92)) * mist
    rgb = rgb[::-1]                                             # image rows run bottom-up
    colour = save_image(name + "_BaseColor", rgb)
    n = numpy.stack([-gx, gy, numpy.ones_like(hz)], -1)
    n /= numpy.linalg.norm(n, axis=-1, keepdims=True)
    normal = save_image(name + "_Normal", (n * 0.5 + 0.5)[::-1])

    m = material(name, (0.6, 0.65, 0.72), rough=0.92, texture=colour)
    t = m.node_tree
    image = t.nodes.new("ShaderNodeTexImage")
    image.image = normal
    normal.colorspace_settings.name = "Non-Color"
    bump = t.nodes.new("ShaderNodeNormalMap")
    t.links.new(image.outputs["Color"], bump.inputs["Color"])
    t.links.new(bump.outputs["Normal"], next(n for n in t.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled").inputs["Normal"])
    mesh.materials.append(m)
    cx, cy = centre
    return add_object(name, mesh, location=(cx, cy, VALLEY - 6), rotation=(0, 0, math.atan2(-(cx - CAM_POS[0]), cy - CAM_POS[1])))


CAM_POS = (2.0, 4.0)
for _ in range(38 * 5):          # the old cones drew from `random`: keep what follows (groves, flyers) where it was
    random.random()
mountain_range("Mountains", (-150, 3300), 7600, 1700, 560, 11, haze=0.62, feature=900.0)
mountain_range("MistyRidge", (-430, 900), 1500, 560, 250, 3, haze=0.4, feature=330.0)

# groves between the buildings
for i in range(260):
    x, y = random.uniform(-330, 330), random.uniform(68, 330)
    if y < 222:                      # the lake is in front of the city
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

    for _ in range(110):
        cx, cy = rng.uniform(x0, x1), rng.uniform(y0, y1)
        spread = rng.uniform(14, 30)
        for _ in range(rng.randint(7, 16)):
            x, y = cx + rng.gauss(0, spread * 0.55), cy + rng.gauss(0, spread * 0.55)
            if y > min_y and clear(x, y, 30):
                place(rng.choice(["tree", "tree", "palm"]), x, y, rng.uniform(0.8, 1.6), z=VALLEY - 0.5)
        for _ in range(rng.randint(8, 18)):
            x, y = cx + rng.gauss(0, spread * 0.7), cy + rng.gauss(0, spread * 0.7)
            if y > min_y and clear(x, y, 28):
                place(rng.choice(["broad", "broad", "fern"]), x, y, rng.uniform(1.4, 3.0), z=VALLEY - 0.5)
        for _ in range(rng.randint(0, 4)):
            x, y = cx + rng.gauss(0, spread * 0.5), cy + rng.gauss(0, spread * 0.5)
            if y > min_y and clear(x, y, 28):
                place("flower", x, y, rng.uniform(1.8, 3.0), z=VALLEY - 0.5)
        if rng.random() < 0.35:
            x, y = cx + rng.gauss(0, spread * 0.4), cy + rng.gauss(0, spread * 0.4)
            if y > min_y and clear(x, y, 30):
                place("rock", x, y, rng.uniform(1.5, 3.5), z=VALLEY - 0.5)
    random.setstate(state)


city_greens(205)





# ================================================================ the city, back across the lake
for obj in list(scene.objects):
    n = obj.name
    if n.startswith(("City_", "Spire_")) or n in ("CityImpostors", "CityFloor", "Bridges", "Mountains") or \
            (n.startswith(("tree_", "palm_", "broad_", "fern_", "flower_", "rock_")) and abs(obj.location.z - (VALLEY - 0.5)) < 1e-6):
        obj.location.y += CITY_SHIFT



# green hills along the city's shore, rising from the lake in front of the halls and the dome, covered with trees, ferns and flowers:
# what the towers stand behind, as in the picture. (Placed after the city's move, so in their final places.)
def shore_hills():
    rng = random.Random(515)
    state = random.getstate()
    base = VALLEY - 1.5
    for k, (cx, cy, radius, height) in enumerate([(-100, 628, 60, 30), (-10, 640, 46, 20), (70, 618, 40, 14), (210, 640, 66, 18),
                                                  (300, 640, 52, 28), (370, 612, 44, 26), (140, 656, 38, 12), (-170, 650, 50, 24)]):
        seed = rng.uniform(0, 50)

        def top(x, y):
            t = math.hypot(x - cx, y - cy) / radius
            n = 0.85 + 0.35 * noise.noise(Vector((x * 0.05 + seed, y * 0.05, 1.0)))
            return base + height * max(0.0, 1.0 - t * t) ** 0.75 * n

        b = Builder()
        rows = []
        for ring in range(0, 11):
            t = ring / 10
            rows.append([(cx + math.cos(a) * radius * t * 1.0, cy + math.sin(a) * radius * t * 0.8,
                          top(cx + math.cos(a) * radius * t, cy + math.sin(a) * radius * t * 0.8))
                         for a in (i / 28 * math.tau for i in range(28))])
        rows.reverse()
        b.grid(rows, "park", True, 4.0, 4.0)
        add_object(f"Shore_{k}", b.mesh(f"Shore_{k}"))
        for _ in range(int(radius * 0.9)):
            a, d = rng.uniform(0, math.tau), math.sqrt(rng.random()) * 0.82
            x, y = cx + math.cos(a) * radius * d, cy + math.sin(a) * radius * d * 0.8
            z = top(x, y)
            if z < LAKE_Z + 1.0:
                continue
            kind = rng.choice(["tree", "tree", "tree", "tree", "palm", "fern"])
            place(kind, x, y, rng.uniform(2.4, 4.2) if kind in ("tree", "palm") else rng.uniform(3.0, 5.5), z=z)
        for _ in range(int(radius * 0.25)):
            a, d = rng.uniform(0, math.tau), rng.random() * 0.8
            x, y = cx + math.cos(a) * radius * d, cy + math.sin(a) * radius * d * 0.8
            place("flower", x, y, rng.uniform(2.5, 4.0), z=top(x, y))
        for _ in range(4):
            a = rng.uniform(0, math.tau)
            x, y = cx + math.cos(a) * radius * 0.9, cy + math.sin(a) * radius * 0.72
            place("rock", x, y, rng.uniform(3.0, 6.0), z=max(top(x, y), LAKE_Z) - 0.5)
    random.setstate(state)


shore_hills()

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




# ================================================================ the world in the sky
def crater_height(seed, quarter_w=1024, h=2048, count=1500):
    """The big world's relief: rough ridged ground (broken, rocky country, as in the picture) with only small craters, in four equal
    quarters round the world, so it can turn a quarter and loop. Returns (h, 4 * quarter_w)."""
    rng = numpy.random.default_rng(seed)
    tile = lambda f, sd, o: numpy.tile(fbm(quarter_w, f, sd, o), (h // quarter_w, 1))
    ridged = 1.0 - numpy.abs(2.0 * tile(5, seed, 6) - 1.0)
    height = (ridged ** 1.6 * 1.0 + tile(18, seed + 1, 6) * 0.45 - 0.5) * 34.0
    for _ in range(count):
        r = 2.5 + 16.0 * rng.random() ** 4.0
        cx, cy = rng.random() * quarter_w, rng.uniform(0.04, 0.96) * h
        reach = int(r * 2.6)
        xs = (numpy.arange(int(cx) - reach, int(cx) + reach + 1)) % quarter_w
        y0, y1 = max(0, int(cy) - reach), min(h, int(cy) + reach + 1)
        gx, gy = numpy.meshgrid(numpy.arange(int(cx) - reach, int(cx) + reach + 1) - cx, numpy.arange(y0, y1) - cy)
        d = numpy.hypot(gx, gy) / r
        depth = 0.12 * r ** 0.9
        inside = numpy.clip((1.0 - d) / 0.15, 0, 1)
        bowl = -depth * numpy.clip(1.0 - d ** 3, 0, 1) ** 0.6
        rim = depth * 0.8 * numpy.exp(-((d - 1.0) / 0.1) ** 2)
        window = height[y0:y1][:, xs]
        height[y0:y1][:, xs] = window * (1 - inside) + bowl * inside + rim
    return numpy.tile(height, (1, 4))


def cratered_world(name, seed, count):
    """The big world, which in the picture is all cloud and air: soft pale-blue and white bands, swirled and billowed, no land and
    no relief. Four equal quarters round the world, so it can turn a quarter and loop."""
    h, w = 2048, 4096
    tile = lambda f, sd, o: numpy.tile(fbm(1024, f, sd, o), (2, 4))
    warp_a, warp_b = tile(3, seed, 5), tile(4, seed + 1, 5)
    y = numpy.linspace(0.0, 1.0, h)[:, None].repeat(w, 1)
    # Latitude bands bent by two layers of noise: long streams that curl into eddies.
    bands = 0.5 + 0.5 * numpy.sin((y * 7.0 + (warp_a - 0.5) * 2.6 + (warp_b - 0.5) * 1.1) * 2.0 * numpy.pi)
    billow = tile(9, seed + 2, 6)
    fine = tile(26, seed + 3, 5)
    k = numpy.clip(bands * 0.55 + billow * 0.5 + fine * 0.18 - 0.12, 0, 1)
    rgb = colour_by(k, [(0.0, (0.22, 0.34, 0.58)), (0.35, (0.46, 0.58, 0.80)), (0.7, (0.76, 0.84, 0.95)), (1.0, (0.96, 0.98, 1.0))])
    return save_image(name + "_BaseColor", rgb)


def ocean_world(name, seed):
    """The small world: deep blue seas under white swirling cloud."""
    w, h = 1024, 512
    sea = colour_by(numpy.tile(fbm(512, 4, seed, 5), (1, 2))[:h] * 1.3, [(0.0, (0.05, 0.20, 0.60)), (1.0, (0.18, 0.50, 0.90))])
    cloud = numpy.clip((numpy.tile(fbm(512, 5, seed + 3, 6), (1, 2))[:h] - 0.42) * 2.0, 0, 0.8)[..., None]
    return save_image(name, sea * (1 - cloud) + numpy.array((0.86, 0.91, 0.97)) * cloud)


def world_material(name, texture, emission, strength):
    m = material(name, rough=0.9, emission=emission, strength=strength, texture=texture)
    normal = bpy.data.images.get(texture.name.replace("_BaseColor", "_Normal"))
    if normal is not None:
        t = m.node_tree
        image = t.nodes.new("ShaderNodeTexImage")
        image.image = normal
        normal.colorspace_settings.name = "Non-Color"
        bump = t.nodes.new("ShaderNodeNormalMap")
        t.links.new(image.outputs["Color"], bump.inputs["Color"])
        t.links.new(bump.outputs["Normal"], next(n for n in t.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled").inputs["Normal"])
    return m


world_a = cratered_world("World", 61, 2500)
world_b = ocean_world("Moon_BaseColor", 62)
M["world"] = world_material("World", world_a, (0.30, 0.42, 0.62), 0.5)
M["moon"] = material("Moonlet", rough=0.7, emission=(0.12, 0.25, 0.5), strength=0.35, texture=world_b)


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
    obj = add_object(name, b.mesh(name), location, (math.radians(12), 0, math.radians(24)))
    # the world turns a quarter of a turn in the loop (its texture is four equal quarters, so it closes), about its own axis
    obj.rotation_mode = "QUATERNION"
    tilt = Euler((math.radians(12), 0, math.radians(24))).to_quaternion()
    for f in list(range(1, END + 2, 8)) + [END + 1]:
        obj.rotation_quaternion = tilt @ Quaternion((0, 0, 1), (f - 1) / END * math.pi / 2)
        obj.keyframe_insert("rotation_quaternion", frame=f)
    return obj


CAM_FOR_SKY, TARGET_FOR_SKY = Vector((2.0, 4.0, 3.8)), Vector((-4.0, 330.0, 18.0))
# The big world: its middle is in the upper right of the view (60% across, a third down), cropped by the top edge; only its
# right-hand crescent stays solid and the rest of it melts into the sky.
_f0 = (TARGET_FOR_SKY - CAM_FOR_SKY).normalized()
_r0 = _f0.cross(Vector((0, 0, 1))).normalized()
_u0 = _r0.cross(_f0)
PLANET_R = 1145.0
PLANET = tuple(CAM_FOR_SKY + (_f0 + _r0 * (0.195 * 0.6429) + _u0 * (0.298 * 0.3616)).normalized() * 3500.0)
sphere_object("World", "world", PLANET_R, PLANET)
# the small world, where the picture has it: 88% across and 14% down the view (the camera's 28 mm lens, 16:9)
_f = (TARGET_FOR_SKY - CAM_FOR_SKY).normalized()
_r = _f.cross(Vector((0, 0, 1))).normalized()
_u = _r.cross(_f)
_moon = CAM_FOR_SKY + (_f + _r * (0.76 * 0.6429) + _u * (0.72 * 0.3616)).normalized() * 3500.0
sphere_object("Moonlet", "moon", 95.0, tuple(_moon))


# ================================================================ cloud banks on the horizon
# Heaps of white cumulus standing in the haze at the sides, as in the picture (soft balls, flat at the foot).
M["cloud"] = material("Cloud_Bank", (0.93, 0.95, 0.98), 1.0, 0.0, emission=(0.72, 0.82, 0.98), strength=0.55)


def cloud_bank(name, px, py, width_px, seed):
    """A bank of cloud where the picture has it: (px, py) in 1640x960 pixels, width_px wide."""
    rng = random.Random(seed)
    dist = 3000.0
    ndc_x, ndc_y = px / 820.0 - 1.0, 1.0 - py / 480.0
    centre = CAM_FOR_SKY + (_f0 + _r0 * (ndc_x * 0.6429) + _u0 * (ndc_y * 0.3616)).normalized() * dist
    span = width_px / 820.0 * 0.6429 * dist                # metres across
    b = Builder()
    for _ in range(46):
        along = rng.uniform(-0.5, 0.5) * span
        lump = 1.0 - abs(along) / (span * 0.5)
        r = span * rng.uniform(0.06, 0.13) * (0.5 + 0.7 * lump)
        cx = along
        cz = r * 0.8 + rng.uniform(0, 1) * span * 0.16 * lump
        cy = rng.uniform(-0.1, 0.1) * span
        rows = []
        for k in range(9):
            la = math.pi * k / 8 - math.pi / 2
            rows.append([(cx + math.cos(i / 12 * math.tau) * math.cos(la) * r, cy + math.sin(i / 12 * math.tau) * math.cos(la) * r, max(cz + math.sin(la) * r * 0.85, 0.0)) for i in range(13)])
        b.grid(rows, "cloud")
    obj = add_object(name, b.mesh(name), centre)
    obj.rotation_euler = (0, 0, 0)
    obj["rf_noshadow"] = True
    return obj



# ================================================================ the flying cars
import flying_car  # noqa: E402

CAR = flying_car.build("Flyer")
CAR_RNG = random.Random(5)


def fly(name, y0, z0, reach, cycles, direction, scale, y_swing=0.0, z_swing=0.0, phase=0.0):
    """A car crossing the view and coming round again: it travels `reach` m either side of the middle, `cycles` times in the
    loop, drifting in depth and height on whole waves, so the loop closes. It leaves the view well before it wraps."""
    obj = add_object(name, CAR, (0, y0, z0), (0, 0, 0), scale)
    m, n = CAR_RNG.choice([1, 2]), CAR_RNG.choice([1, 2, 3])
    psi, chi = CAR_RNG.uniform(0, math.tau), CAR_RNG.uniform(0, math.tau)

    def at(u):
        u %= 1.0
        x = direction * (-reach + 2 * reach * u)
        y = y0 + y_swing * math.sin(math.tau * u * m + psi)
        z = z0 + z_swing * math.sin(math.tau * u * n + chi)
        return Vector((x, y, z))

    for f in range(1, END + 2):
        u = (f - 1) / END * cycles + phase
        p, q = at(u), at(u + 0.002)
        before = at(u - 0.002)
        d = q - before
        a, c = q - p, p - before
        turn = math.atan2(a.x * c.y - a.y * c.x, a.x * c.x + a.y * c.y)
        obj.location = p
        obj.rotation_euler = (math.atan2(d.z, math.hypot(d.x, d.y)) * 0.8, max(-0.45, min(0.45, turn * 260 * direction)),
                              math.atan2(-d.x, d.y))
        obj.keyframe_insert("location", frame=f)
        obj.keyframe_insert("rotation_euler", frame=f)


# close ones, over the lake and the trees, for the detail to be seen: always one or two in view
for n, (y0, z0, reach, cycles, direction, scale, phase) in enumerate([
        (84, 20, 115, 1, 1, 1.6, 0.05), (110, 26, 130, 1, -1, 1.7, 0.55)]):
    fly(f"Flyer_Hero_{n}", y0, z0, reach, cycles, direction, scale, y_swing=8, z_swing=4, phase=phase)
# over the lake
for i in range(1):
    fly(f"Flyer_Lake_{i}", CAR_RNG.uniform(420, 640), CAR_RNG.uniform(14, 60), 520, CAR_RNG.choice([1, 2]), CAR_RNG.choice([-1, 1]),
        CAR_RNG.uniform(2.2, 3.2), y_swing=CAR_RNG.uniform(10, 40), z_swing=CAR_RNG.uniform(2, 8), phase=CAR_RNG.random())
# the traffic between the towers
for i in range(5):
    fly(f"Flyer_{i:02d}", CITY_SHIFT + CAR_RNG.uniform(170, 430), VALLEY + CAR_RNG.uniform(40, 220), 900,
        CAR_RNG.choice([1, 2, 2, 3]), CAR_RNG.choice([-1, 1]), CAR_RNG.uniform(3.0, 5.0), y_swing=CAR_RNG.uniform(5, 40),
        z_swing=CAR_RNG.uniform(2, 20), phase=CAR_RNG.random())


# ================================================================ the camera
CAM = Vector((2.0, 4.0, 3.8))
TARGET = Vector((-4.0, 330.0, 18.0))
camera_data = bpy.data.cameras.new("MenuCamera")
camera_data.sensor_width = 36.0
camera_data.lens = 28.0
camera_data.clip_start, camera_data.clip_end = 0.1, 9000.0
camera = add_object("Camera", camera_data)
camera.rotation_mode = "QUATERNION"
scene.camera = camera
BASE_ROT = (TARGET - CAM).to_track_quat("-Z", "Y")
for f in range(1, END + 2):
    t = (f - 1) / END * math.tau            # one slow breath over the loop: the near leaves slide across the far city
    camera.location = CAM + Vector((math.sin(t) * 1.6, math.sin(t * 2.0 + 1.0) * 0.5, math.sin(t + 2.0) * 0.35))
    look = TARGET + Vector((math.sin(t + 0.6) * 4.0, 0.0, math.sin(t * 2.0) * 1.0))
    camera.rotation_quaternion = (look - camera.location).to_track_quat("-Z", "Y")
    camera.keyframe_insert("location", frame=f)
    camera.keyframe_insert("rotation_quaternion", frame=f)



# ================================================================ the menu, in 3D
# Four buttons on a tipped panel, hung in front of the camera (parented to it, so it stays put as the view breathes). The engine
# (RefugeeGame states/main_menu.rs) finds the nodes by name: each Menu_Button_<i> is hit-tested where it is drawn and, as the mouse
# comes over it, grows and lifts towards the viewer while its Menu_Glow_<i> plate and Menu_Arrow_<i> chevrons come up.
M["ui_shadow"] = material("UI_Shadow", (0.0, 0.015, 0.04), 0.6, 0.0, emission=(0.0, 0.02, 0.05), strength=0.2)
M["ui_title"] = material("UI_Title", (0.2, 0.5, 0.7), 0.3, emission=(0.35, 0.85, 1.0), strength=3.2)


def rounded_outline(w, h, r, n=6):
    pts = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for k in range(n + 1):
            a = math.radians(a0 + 90 * k / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def slab(name, w, h, depth, r, face_key, side_key, bevel=0.012):
    """A rounded plate facing +Z: a flat face, a bevel round it, and sides."""
    b = Builder()
    outer = rounded_outline(w, h, r)
    inner = rounded_outline(w - 2 * bevel, h - 2 * bevel, max(r - bevel, 0.005))
    zt, zb = depth / 2, -depth / 2
    b.face([(x, y, zt) for x, y in inner], face_key)
    n = len(outer)
    for i in range(n):
        j = (i + 1) % n
        b.face([(inner[i][0], inner[i][1], zt), (inner[j][0], inner[j][1], zt), (outer[j][0], outer[j][1], zt - bevel), (outer[i][0], outer[i][1], zt - bevel)], side_key)
        b.face([(outer[i][0], outer[i][1], zt - bevel), (outer[j][0], outer[j][1], zt - bevel), (outer[j][0], outer[j][1], zb), (outer[i][0], outer[i][1], zb)], side_key)
    b.face([(x, y, zb) for x, y in reversed(outer)], side_key)
    return b.mesh(name, smooth_faces=False)


def text_mesh(name, body, size, key, extrude=0.012, align="CENTER", font=None, spacing=1.0):
    curve = bpy.data.curves.new(name + "_curve", "FONT")
    curve.body = body
    curve.size = size
    if font is not None:
        curve.font = font
    curve.space_character = spacing
    curve.align_x, curve.align_y = align, "CENTER"
    curve.extrude = extrude
    obj = bpy.data.objects.new(name + "_tmp", curve)
    scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    mesh.name = name
    mesh.materials.clear()
    mesh.materials.append(M[key])
    for poly in mesh.polygons:
        poly.material_index = 0
    bpy.data.objects.remove(obj)
    bpy.data.curves.remove(curve)
    return mesh


def ui_object(name, mesh, parent, location=(0, 0, 0), scale=1.0):
    obj = add_object(name, mesh, location, (0, 0, 0), scale)
    obj.parent = parent
    obj["rf_noshadow"] = True
    return obj


# --- the four buttons: slim, low-contrast chamfered plates of dark blue steel, edged by one fine teal hairline, with wide-spaced
# Orbitron labels in a pale steel (not white), a fine "<" pair at the left and three hair slashes at the lower right. One warm
# accent (the morning sun's amber) is kept for hover alone. They idle (a faint glint runs the top rim, the chevrons breathe, the
# slashes pulse in turn) and, hovered, a lighter steel wash opens across the plate, an amber hairline wakes round it and under
# the label, the chevrons slide in. The scene grade (saturation 1.3, contrast 1.4) applies to them too, so the colours are kept
# soft and the darks lifted. Parts carry how they move as `rf_*` props (the engine drives them):
#   hover (springy 0..1):  rf_mx/my/mz move, rf_rx/ry/rz turn (degrees), rf_sc scale, rf_s0/rf_s1 scale from/to, rf_spx/spy/spz spin
#   idle loop:             rf_ax/ay/az amplitude, rf_af hertz, rf_ap phase (0..1), rf_aw 0 sine / 1 travelling (slides across and
#                          fades in and out), rf_as scale pulse
M["ui_panel"] = material("UI_Panel", (0.030, 0.038, 0.046), 0.6, 0.25, emission=(0.032, 0.043, 0.053), strength=1.0)
M["ui_wash"] = material("UI_Wash", (0.050, 0.068, 0.078), 0.55, 0.25, emission=(0.064, 0.098, 0.112), strength=1.0)
M["ui_inset"] = material("UI_Inset", (0.018, 0.024, 0.030), 0.7, 0.1, emission=(0.020, 0.027, 0.034), strength=1.0)
M["ui_edge"] = material("UI_Edge", (0.05, 0.065, 0.078), 0.65, 0.2, emission=(0.07, 0.10, 0.12), strength=0.8)
M["ui_glow"] = material("UI_Glow", (0.18, 0.30, 0.33), 0.4, emission=(0.30, 0.58, 0.64), strength=1.15)
M["ui_dim"] = material("UI_Dim", (0.12, 0.19, 0.22), 0.4, emission=(0.20, 0.36, 0.42), strength=0.8)
M["ui_hot"] = material("UI_Hot", (0.45, 0.33, 0.22), 0.4, emission=(1.0, 0.70, 0.42), strength=1.5)
M["ui_text"] = material("UI_Text", (0.55, 0.62, 0.66), 0.4, emission=(0.62, 0.72, 0.78), strength=1.05)
UI_FONT = bpy.data.fonts.load(os.path.join(FONTS, "Orbitron.ttf"), check_existing=True)


def cube(b, c, s, key):
    x0, x1 = c[0] - s[0] / 2, c[0] + s[0] / 2
    y0, y1 = c[1] - s[1] / 2, c[1] + s[1] / 2
    z0, z1 = c[2] - s[2] / 2, c[2] + s[2] / 2
    b.face([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], key)
    b.face([(x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)], key)
    b.face([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], key)
    b.face([(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], key)
    b.face([(x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)], key)
    b.face([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], key)


def part(name, mesh, parent, location=(0, 0, 0), rotation=(0, 0, 0), scale=1.0, **move):
    obj = add_object(name, mesh, location, rotation, scale)
    obj.parent = parent
    obj["rf_noshadow"] = True
    for key, value in move.items():
        obj["rf_" + key] = float(value)
    return obj


def mesh_of(name, build):
    b = Builder()
    build(b)
    return b.mesh(name, smooth_faces=False)


def octo(w, h, c, d):
    """The plate's outline (counter-clockwise): a long octagon, chamfered at its four corners."""
    return [(-w + c, -h), (w - c, -h), (w, -h + d), (w, h - d), (w - c, h), (-w + c, h), (-w, h - d), (-w, -h + d)]


def extrude(b, pts, z0, z1, key_face, key_side):
    n = len(pts)
    cx, cy = sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n
    for i in range(n):
        j = (i + 1) % n
        b.face([(cx, cy, z1), (pts[i][0], pts[i][1], z1), (pts[j][0], pts[j][1], z1)], key_face)
        b.face([(cx, cy, z0), (pts[j][0], pts[j][1], z0), (pts[i][0], pts[i][1], z0)], key_face)
        b.face([(pts[i][0], pts[i][1], z0), (pts[j][0], pts[j][1], z0), (pts[j][0], pts[j][1], z1), (pts[i][0], pts[i][1], z1)], key_side)


def outline(b, outer, inner, z, key, depth=0.0):
    n = len(outer)
    for i in range(n):
        j = (i + 1) % n
        b.face([(outer[i][0], outer[i][1], z), (outer[j][0], outer[j][1], z), (inner[j][0], inner[j][1], z), (inner[i][0], inner[i][1], z)], key)


def beam(name, parent, a, b, z=0.0, thick=0.006, depth=0.008, key="ui_glow", **move):
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    mesh = mesh_of(f"{name}_mesh", lambda bd: cube(bd, (0, 0, 0), (length, thick, depth), key))
    return part(name, mesh, parent, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, z), (0, 0, math.atan2(b[1] - a[1], b[0] - a[0])), **move)


PLATE_W, PLATE_H, STEP = 0.92, 0.12, 0.165
MENU_LABELS = [("new", "NEW GAME"), ("load", "LOAD GAME"), ("config", "SETTINGS"), ("exit", "EXIT GAME")]
# Bottom-left of the view, turned a little towards the middle of the screen.
menu = add_object("Menu", None, (-1.72, -0.62, -3.4), (math.radians(-12), math.radians(13), 0))
menu.parent = camera
w, h = PLATE_W / 2, PLATE_H / 2
c, d = h * 0.5, h * 0.45
TOP = 0.008                                           # the face of the plate
outer = octo(w, h, c, d)
body = octo(w - 0.003, h - 0.003, c, d)
line = octo(w - 0.012, h - 0.012, c * 0.85, d * 0.85)
line2 = octo(w - 0.0148, h - 0.0148, c * 0.85, d * 0.85)
plate_mesh = mesh_of("Menu_Plate", lambda b: (extrude(b, outer, -0.006, TOP - 0.001, "ui_edge", "ui_edge"), extrude(b, body, 0.0, TOP, "ui_panel", "ui_edge")))
frame_mesh = mesh_of("Menu_Frame", lambda b: outline(b, line, line2, TOP + 0.0008, "ui_glow"))
# the hover wash: a lighter steel that opens out from the middle of the plate (inside the hairline)
wash_mesh = mesh_of("Menu_Wash", lambda b: extrude(b, octo(w - 0.017, h - 0.017, c * 0.8, d * 0.8), 0.0, 0.0002, "ui_wash", "ui_wash"))
# the hover outline: an amber hairline just outside the plate; at rest it is shrunk and hidden under the plate's face
hot_mesh = mesh_of("Menu_Hot", lambda b: outline(b, octo(w + 0.0075, h + 0.0075, c, d), octo(w + 0.0045, h + 0.0045, c, d), 0.0, "ui_hot"))
LABEL_X = -w + 0.17

for i, (action, label) in enumerate(MENU_LABELS):
    item = ui_object(f"Menu_Button_{i}", None, menu, (w + 0.02, 0.27 - STEP * i, 0))
    item["rf_menu"], item["rf_w"], item["rf_h"] = action, PLATE_W, PLATE_H
    ph = i * 0.23                                   # each button's loop is a little out of step with the next
    part(f"Menu_{i}_Plate", plate_mesh, item, (0, 0, 0))
    part(f"Menu_{i}_Frame", frame_mesh, item, (0, 0, 0))
    part(f"Menu_{i}_Wash", wash_mesh, item, (0, 0, TOP + 0.0004), s0=0.0, s1=1.0)
    text = text_mesh(f"Menu_Label_{i}", label, 0.054, "ui_text", 0.003, align="LEFT", font=UI_FONT, spacing=1.32)
    part(f"Menu_{i}_Label", text, item, (LABEL_X, -0.002, TOP + 0.003), mx=0.012, mz=0.006, sc=1.03, az=0.002, af=0.4, ap=ph)
    # the underline: an amber hair that draws out under the label when hovered
    beam(f"Menu_{i}_Underline", item, (LABEL_X, -h + 0.026), (LABEL_X + 0.30, -h + 0.026), z=TOP + 0.0012, thick=0.0034, depth=0.001,
         key="ui_hot", s0=0.0, s1=1.0, mx=0.012)
    part(f"Menu_{i}_Hot", hot_mesh, item, (0, 0, TOP - 0.003), s0=0.95, s1=1.0)
    # a faint glint that runs along the top hairline, and one back along the bottom
    beam(f"Menu_{i}_SweepTop", item, (-0.06, h - 0.0134), (0.06, h - 0.0134), z=TOP + 0.0012, thick=0.0024, depth=0.001, key="ui_glow",
         ax=w * 1.4, af=0.16, ap=ph, aw=1)
    beam(f"Menu_{i}_SweepBottom", item, (-0.04, -h + 0.0134), (0.04, -h + 0.0134), z=TOP + 0.0012, thick=0.0018, depth=0.001, key="ui_dim",
         ax=-w * 1.3, af=0.12, ap=ph + 0.5, aw=1)
    # the fine "<" pair at the left: they breathe sideways, and slide in when hovered
    x0 = -w + 0.06
    for k in range(2):
        x = x0 + k * 0.022
        for sgn in (-1, 1):
            beam(f"Menu_{i}_Chev{k}{sgn}", item, (x, 0), (x + 0.022, sgn * (h - 0.03) * 0.8), z=TOP + 0.0012, thick=0.0028, depth=0.001,
                 key="ui_glow" if k == 0 else "ui_dim", ax=-0.006, af=0.45, ap=ph + 0.12 * k, mx=0.012 - 0.004 * k)
    # three hair slashes at the lower right: they light up in turn
    for k in range(3):
        x = w - 0.075 + k * 0.013
        beam(f"Menu_{i}_Slash{k}", item, (x, -h + 0.022), (x + 0.010, -h + 0.050), z=TOP + 0.0012, thick=0.0024, depth=0.001, key="ui_dim",
             af=0.5, ap=ph + 0.16 * k, aw=0, **{"as": 0.35}, sc=1.15)
    # the right-hand wedge: a tone-on-tone inset that nudges when hovered
    part(f"Menu_{i}_Wedge", mesh_of(f"Menu_Wedge{i}", lambda b: extrude(b, [(w - 0.10, h - 0.017), (w - 0.06, h - 0.017), (w - 0.018, h - d - 0.004), (w - 0.018, -h + 0.017), (w - 0.10, -h + 0.017)], 0.0, 0.0006, "ui_inset", "ui_inset")),
         item, (0, 0, TOP + 0.0006), mx=0.004)

for f in range(1, END + 2):                              # it floats a little, over whole waves of the loop
    t = (f - 1) / END * math.tau
    menu.location = (-1.72, -0.62 + math.sin(t) * 0.008, -3.4 + math.sin(t * 2 + 1) * 0.01)
    menu.keyframe_insert("location", frame=f)

# ================================================================ the title
# REFUGEE as in the picture: wide, clean, white-hot letters built from straight strokes (units: a letter is 1 high), a thin
# ring round the middle letter, and (in the engine, see main_menu.rs) a long horizontal streak of bloom through it all.
def facing_view(rot, position, distance, offset=(0.0, 0.0)):
    p = position + rot @ Vector((offset[0], offset[1], -distance))
    return p, rot


M["title_white"] = material("Title_White", (0.7, 0.85, 1.0), 0.25, emission=(0.78, 0.92, 1.0), strength=7.0)
M["title_ring"] = material("Title_Ring", (0.3, 0.6, 1.0), 0.25, emission=(0.35, 0.75, 1.0), strength=6.0)


def obox(b, c, ex, ey, ez, key):
    c, ex, ey, ez = Vector(c), Vector(ex), Vector(ey), Vector(ez)
    for n, u, v in ((ez, ex, ey), (ex, ey, ez), (ey, ez, ex)):
        b.face([c + n - u - v, c + n + u - v, c + n + u + v, c + n - u + v], key)
        b.face([c - n - u - v, c - n - u + v, c - n + u + v, c - n + u - v], key)


def stroke(b, path, thick, depth, key):
    """A line of points as joined square strokes."""
    for a, c in zip(path, path[1:]):
        a, c = Vector((a[0], a[1], 0)), Vector((c[0], c[1], 0))
        u = (c - a).normalized()
        n = Vector((-u.y, u.x, 0))
        obox(b, (a + c) / 2, u * ((c - a).length / 2 + thick / 2), n * (thick / 2), Vector((0, 0, depth / 2)), key)


LETTERS = {
    "R": [[(0, 0), (0, 1), (0.85, 1), (1.05, 0.92), (1.12, 0.75), (1.05, 0.58), (0.85, 0.5), (0, 0.5)], [(0.55, 0.5), (1.12, 0)]],
    "E": [[(1.1, 1), (0, 1), (0, 0), (1.1, 0)], [(0, 0.5), (0.95, 0.5)]],
    "F": [[(1.1, 1), (0, 1), (0, 0)], [(0, 0.5), (0.95, 0.5)]],
    "U": [[(0, 1), (0, 0.28), (0.14, 0.07), (0.34, 0), (0.78, 0), (0.98, 0.07), (1.12, 0.28), (1.12, 1)]],
    "G": [[(1.12, 0.86), (1.0, 0.97), (0.8, 1), (0.34, 1), (0.14, 0.93), (0, 0.72), (0, 0.28), (0.14, 0.07), (0.34, 0), (0.8, 0), (1.12, 0.1), (1.12, 0.46), (0.62, 0.46)]],
}
T_THICK, T_GAP, T_W = 0.19, 0.78, 1.12
word = "REFUGEE"
total = len(word) * T_W + (len(word) - 1) * T_GAP
bt = Builder()
x_at = -total / 2
centre_u = 0.0
for k, ch in enumerate(word):
    for path in LETTERS[ch]:
        stroke(bt, [(x_at + px, py - 0.5) for px, py in path], T_THICK, 0.16, "title_white")
    if ch == "U":
        centre_u = x_at + T_W / 2
    x_at += T_W + T_GAP
title_mesh = bt.mesh("Title_Letters", smooth_faces=False)
br = Builder()
for sgn in (1, -1):
    pts = []
    for k in range(41):
        a = math.radians(205 + 130 * k / 40) if sgn < 0 else math.radians(25 + 130 * k / 40)
        pts.append(Vector((centre_u + math.cos(a) * 2.1, math.sin(a) * 1.55, 0.0)))
    br.tube(pts, [0.012 + 0.03 * math.sin(math.pi * k / 40) for k in range(41)], "title_ring", 6)
ring_mesh = br.mesh("Title_Ring", smooth_faces=False)
centre, rot = facing_view(BASE_ROT, CAM, 210.0, (0.0, 33.0))
TITLE_SCALE = 12.0
refugee = add_object("Title_Refugee", None, centre, (0, 0, 0), TITLE_SCALE)
refugee.rotation_mode = "QUATERNION"
refugee.rotation_quaternion = rot
for nm, ms in (("Title_Letters", title_mesh), ("Title_Ring", ring_mesh)):
    o = add_object(nm, ms, (-centre_u, 0, 0) if False else (0, 0, 0), (0, 0, 0), 1.0)
    o.parent = refugee
    o["rf_noshadow"] = True
refugee["rf_noshadow"] = True
scene.frame_set(1)


# ================================================================ sky
# The engine's sky lights the scene: a late-afternoon sun in the west-south-west, with a small red companion near it, thin
# high cloud and scattered cumulus, and a faint alien tint in the air.
sky = scene.refugee_sky
sky.on = True
sky.time = float(os.environ.get("MM_TIME", 7.7))
sky.day = 100
sky.latitude = 38.0
sky.sun_intensity = 5.0
sky.ambient = float(os.environ.get("MM_AMB", 0.8))
sky.aerosol = 0.03
sky.alien = 0.85
sky.alien_hue = 222.0
sky.second_sun = "red_dwarf"
sky.exposure_bias = -0.45
sky.second_sun_longitude = -58.0
sky.second_sun_latitude = 14.0
sky.moon = "large_slow"
sky.moon_radius = 2.2
sky.moon_phase = 0.62
sky.cumulus = 0.45
sky.stratus = 0.0
sky.cloud_density = 1.0
sky.cloud_height = 0.3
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
scene.view_settings.view_transform = os.environ.get("MM_VIEW", "AgX")
# A film grade: cool, deep shadows, warm highlights, firmer contrast, heavy corners (split toning, as in cinema).
s.grade_on = True
s.grade_saturation = float(os.environ.get("MM_SAT", 1.3))
s.grade_contrast = float(os.environ.get("MM_CON", 1.22))
s.grade_shadows = (0.84, 0.93, 1.04)
s.grade_highlights = (1.08, 1.0, 0.88)
s.grade_vignette = float(os.environ.get("MM_VIG", 0.5))




s.ssr_on = True
s.ssr_intensity = 1.0
s.ssr_max_distance = 300.0
s.bloom_threshold = 3.0
sky.exposure_bias = float(os.environ.get("MM_EXP", 0.45))
sky.cloud_motion_scale = 1.0
scene.view_settings.exposure = 0.0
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

# the effects the engine makes: the falls (the way down, the width, the rock they run down) and the lake they land in
fx = {"lake_z": LAKE_Z, "planets": [{"centre": list(PLANET), "radius": PLANET_R, "colour": [0.25, 0.55, 1.0], "height": 0.16, "fade": 1}],
      "falls": [{"path": [[round(c, 3) for c in p] for p in path], "across": list(across), "width": width,
                                  "face_normal": [0.0, -1.0, 0.0]} for path, across, width in FALLS]}
with open(os.path.join(EXPORT, "fx.json"), "w") as out:
    json.dump(fx, out)

triangles = sum(len(p.vertices) - 2 for o in scene.objects if o.type == "MESH" for p in o.data.polygons)
print("MAINMENU warnings:", export.warnings[:12])
print(f"MAINMENU nodes {export.node_count} meshes {export.mesh_count} animated {export.track_count} frames {END + 1} "
      f"instanced triangles {triangles}")
