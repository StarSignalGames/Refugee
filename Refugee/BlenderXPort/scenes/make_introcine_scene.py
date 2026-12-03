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
geometry, the man (an armature, exported as .rfskel), the camera, the extra lights and the post settings. `cine.json`,
written beside the export, gives the game the cut times and the per-shot sun shadow distance and fog.

Run:  blender -b --python BlenderXPort/scenes/make_introcine_scene.py      (with the Refugee Exporter enabled)
It rebuilds everything, so hand edits to the .blend or the export folder are replaced.
"""

import json
import math
import os
import random
import shutil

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
    "water": material("City_Water", (0.015, 0.13, 0.19), 0.06, 0.85),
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
def tower_mesh(name, kind):
    b = Builder()
    if kind == 0:      # a needle with rings
        b.lathe([(11, 0), (8, 12), (6.2, 50), (5.4, 100), (4.0, 128), (1.2, 150), (0.2, 185)], "ivory", 20)
        for z, r in [(48, 12), (86, 10), (116, 8)]:
            b.lathe([(5.0, z - 1.5), (r, z), (r, z + 1.2), (5.0, z + 2.2)], "pearl", 24)
            b.lathe([(r + 0.12, z + 0.25), (r + 0.12, z + 0.9)], "window", 24)
        for z in (20, 30, 60, 70, 100):
            b.lathe([(7.4 - z * 0.022, z), (7.4 - z * 0.022, z + 3.0)], "glass", 20)
    elif kind == 1:    # a twisted glass spire
        profile = [(11 - 7 * (k / 20) ** 1.3 + math.sin(k / 20 * math.pi) * 2.5, k * 6.0) for k in range(21)]
        b.lathe(profile, "glass", 7, twist=0.017)
        for k in range(2, 20, 3):
            r, z = profile[k]
            b.lathe([(r + 0.6, z), (r + 0.6, z + 0.9)], "ivory", 7, twist=0.017)
        b.lathe([(profile[-1][0], 120), (0.15, 148)], "gold", 7)
    elif kind == 2:    # a sail: two curved blades with a lit core
        for sign in (-1, 1):
            rows = []
            for k in range(17):
                t = k / 16
                w = 13 * (1 - t ** 2.2) + 0.4
                bulge = sign * (3.5 + math.sin(t * math.pi) * 3.0) * (1 - t * 0.8)
                rows.append([(w * math.cos(a), bulge + sign * math.sin(a) * 2.0 * (1 - t), t * 120) for a in (i / 18 * math.tau for i in range(18))])
            b.grid(rows, "pearl")
        b.lathe([(2.2, 0), (2.0, 90), (0.2, 105)], "window", 10)
    elif kind == 3:    # a mushroom: a stem carrying garden discs
        b.lathe([(9, 0), (4.0, 14), (3.0, 66), (4.5, 80)], "ivory", 18)
        for z, r in [(36, 15), (58, 19), (80, 24)]:
            b.lathe([(3.0, z - 7), (r * 0.6, z - 3), (r, z), (r, z + 1.6), (r - 1.5, z + 2.0)], "ivory", 28)
            b.lathe([(r - 1.5, z + 2.0), (r * 0.5, z + 2.6), (0.5, z + 2.8)], "park", 28)
            b.lathe([(r + 0.15, z + 0.3), (r + 0.15, z + 1.1)], "window", 28)
        b.lathe([(7, 82), (6, 88), (3, 94), (0.2, 97)], "glass", 18)
    elif kind == 4:    # a dome
        b.lathe([(math.cos(t) * 20, math.sin(t) * 15) for t in (k / 10 * math.pi / 2 for k in range(10))] + [(0.3, 15.2)], "glass", 28)
        b.lathe([(22, 0), (22, 2.2), (20.2, 2.6)], "ivory", 28)
        b.lathe([(22.2, 0.8), (22.2, 1.5)], "window", 28)
        b.lathe([(1.0, 14.5), (0.6, 22), (0.1, 27)], "gold", 8)
    else:              # a stepped garden tower
        z, r = 0.0, 13.0
        for step in range(5):
            h = 17 - step * 1.5
            b.lathe([(r, z), (r * 0.94, z + h)], "ivory", 6)
            b.lathe([(r * 0.965, z + h * 0.35), (r * 0.95, z + h * 0.65)], "window" if step % 2 else "glass", 6)
            b.lathe([(r * 0.94, z + h), (r * 1.04, z + h + 0.8), (r * 0.7, z + h + 1.4)], "park", 6)
            z += h + 1.2
            r *= 0.75
        b.lathe([(r, z), (0.2, z + 16)], "gold", 6)
    return b.mesh(name, smooth_faces=kind != 5)


towers = [tower_mesh(f"Tower_{k}", k) for k in range(6)]


def add_tower(kind, x, y, scale, z_scale=1.0, label="City"):
    counter["tower"] = counter.get("tower", 0) + 1
    add_object(f"{label}_{counter['tower']:03d}", towers[kind], (x, y, VALLEY - 1.0),
               (0, 0, random.uniform(0, math.tau)), (scale, scale, scale * z_scale))


# the landmarks, composed for the view from the ridge
add_tower(0, 6, 330, 1.45, 1.05, "Spire")
add_tower(1, -62, 292, 1.05, 1.1)
add_tower(2, 78, 300, 1.15)
add_tower(3, -128, 262, 1.05)
add_tower(1, 138, 350, 1.1, 1.2)
add_tower(5, -30, 232, 0.85)
add_tower(3, 48, 220, 0.7)
add_tower(0, -190, 380, 1.1)
add_tower(2, 205, 400, 1.2)
add_tower(4, 14, 190, 0.9)
add_tower(4, -92, 188, 0.75)
add_tower(4, 112, 232, 0.8)

taken = []
for _ in range(2000):
    if len(taken) >= 150:
        break
    x, y = random.uniform(-380, 380), random.uniform(150, 560)
    if any(math.hypot(x - a, y - b) < 27 for a, b in taken):
        continue
    taken.append((x, y))
    kind = random.choices(range(6), weights=[2, 2, 2, 1, 4, 3])[0]
    near = smooth((y - 150) / 220)
    add_tower(kind, x, y, random.uniform(0.3, 0.55) + near * 0.25, random.uniform(0.7, 1.15))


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
    spans = [((6, 330, 40), (-62, 292, 24)), ((6, 330, 40), (78, 300, 30)), ((-62, 292, 48), (-128, 262, 36)),
             ((78, 300, 52), (138, 350, 66)), ((6, 330, 86), (-62, 292, 76))]
    for a, c in spans:
        a, c = Vector((a[0], a[1], VALLEY + a[2])), Vector((c[0], c[1], VALLEY + c[2]))
        points = [a.lerp(c, t) + Vector((0, 0, math.sin(t * math.pi) * 9)) for t in (k / 16 for k in range(17))]
        b.tube(points, [1.1] * 17, "ivory", 8)
        b.tube([p + Vector((0, -1.05, 0.2)) for p in points], [0.22] * 17, "window", 4)
    # great rings floating over the centre
    for radius, height, tube_r, key in [(34, 232, 1.5, "ivory"), (35.8, 232, 0.35, "window"), (21, 252, 0.9, "gold")]:
        pts = [(6 + math.cos(a) * radius, 330 + math.sin(a) * radius, VALLEY + height) for a in (i / 64 * math.tau for i in range(65))]
        b.tube(pts, [tube_r] * 65, key, 8)
    add_object("Bridges", b.mesh("Bridges"))


bridges()


def mountains():
    b = Builder()
    for _ in range(38):
        a = random.uniform(0.02, math.pi - 0.02)
        r = random.uniform(760, 1000)
        centre = (math.cos(a) * r, 180 + math.sin(a) * r * 0.85, VALLEY - 4)
        radius, height = random.uniform(110, 240), random.uniform(60, 185)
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
    if 98 < y - math.sin(x * 0.011) * 22 < 146:
        continue
    place(random.choice(["tree", "tree", "palm"]), x, y, random.uniform(0.7, 1.3), z=VALLEY - 0.5)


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


planet()


def moonlet():
    b = Builder()
    b.ball((0, 0, 0), (85, 85, 85), "ring", 32, 20)
    add_object("Moonlet", b.mesh("Moonlet"), (520, 3300, 1620))


moonlet()


def flyers():
    """Craft gliding between the towers."""
    b = Builder()
    b.ball((0, 0, 0), (1.1, 3.4, 0.55), "ivory", 14, 8)
    b.ball((0, 0.8, 0.35), (0.7, 1.4, 0.42), "glass", 12, 6)
    for s in (-1, 1):
        b.face([(0, 0.4, 0), (s * 3.2, -2.0, -0.1), (s * 3.0, -2.6, -0.1), (0, -1.4, 0)], "pearl")
        b.ball((s * 0.7, -3.0, 0), (0.28, 0.28, 0.28), "window", 8, 6)
    mesh = b.mesh("Flyer")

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
# He is modelled standing, facing +Y, arms held a little away from the body, so +X is his right.
J = {  # joint positions
    "hips": (0, 0, 0.98), "spine": (0, 0, 1.10), "chest": (0, 0, 1.28), "neck": (0, 0, 1.50), "head": (0, 0.005, 1.59),
    "crown": (0, 0.005, 1.80),
}
for s, side in ((1, "R"), (-1, "L")):
    J.update({
        f"shoulder{side}": (s * 0.19, 0, 1.435), f"elbow{side}": (s * 0.34, -0.012, 1.175), f"wrist{side}": (s * 0.475, 0.012, 0.935),
        f"tip{side}": (s * 0.545, 0.025, 0.81), f"hip{side}": (s * 0.095, 0, 0.95), f"knee{side}": (s * 0.12, 0.014, 0.52),
        f"ankle{side}": (s * 0.14, -0.012, 0.09), f"toe{side}": (s * 0.15, 0.17, 0.03),
    })

BONES = [  # name, head, tail, parent, radius used for the skin weights
    ("hips", "hips", "spine", None, 0.14), ("spine", "spine", "chest", "hips", 0.135), ("chest", "chest", "neck", "spine", 0.16),
    ("neck", "neck", "head", "chest", 0.06), ("head", "head", "crown", "neck", 0.10),
]
for side in "RL":
    BONES += [
        (f"upperarm.{side}", f"shoulder{side}", f"elbow{side}", "chest", 0.065),
        (f"forearm.{side}", f"elbow{side}", f"wrist{side}", f"upperarm.{side}", 0.05),
        (f"hand.{side}", f"wrist{side}", f"tip{side}", f"forearm.{side}", 0.04),
        (f"thigh.{side}", f"hip{side}", f"knee{side}", "hips", 0.085),
        (f"shin.{side}", f"knee{side}", f"ankle{side}", f"thigh.{side}", 0.065),
        (f"foot.{side}", f"ankle{side}", f"toe{side}", f"shin.{side}", 0.055),
    ]


def man_body():
    """The body as overlapping forms, fused into one skin by a voxel remesh."""
    b = Builder()

    def limb(points, radii):
        pts = [Vector(p) for p in points]
        b.tube(pts, radii, "shirt", 14)
        for p, r in ((pts[0], radii[0]), (pts[-1], radii[-1])):
            b.ball(p, (r, r, r), "shirt", 14, 8)

    def torso(rows):
        grid = []
        for z, w, d, y in rows:
            grid.append([(math.cos(a) * w, y + math.sin(a) * d, z) for a in (i / 20 * math.tau for i in range(20))])
        b.grid(grid, "shirt")
        for z, w, d, y in (rows[0], rows[-1]):
            b.ball((0, y, z), (w, d, 0.03), "shirt", 20, 6)

    torso([(0.90, 0.145, 0.095, 0), (0.99, 0.16, 0.11, 0), (1.09, 0.135, 0.095, 0), (1.20, 0.152, 0.108, 0.005),
           (1.33, 0.185, 0.125, 0.008), (1.42, 0.19, 0.11, 0), (1.47, 0.13, 0.08, -0.005)])
    limb([(0, -0.005, 1.44), J["head"]], [0.058, 0.052])
    for side in "RL":
        s = 1 if side == "R" else -1
        limb([(s * 0.08, -0.005, 1.43), J[f"shoulder{side}"]], [0.065, 0.068])
        mid = Vector(J[f"shoulder{side}"]).lerp(Vector(J[f"elbow{side}"]), 0.45)
        limb([J[f"shoulder{side}"], mid, J[f"elbow{side}"]], [0.064, 0.055, 0.045])
        mid = Vector(J[f"elbow{side}"]).lerp(Vector(J[f"wrist{side}"]), 0.3)
        limb([J[f"elbow{side}"], mid, J[f"wrist{side}"]], [0.045, 0.047, 0.029])
        wrist, tip = Vector(J[f"wrist{side}"]), Vector(J[f"tip{side}"])
        limb([wrist, wrist.lerp(tip, 0.55), tip], [0.029, 0.038, 0.018])
        limb([wrist.lerp(tip, 0.2), wrist.lerp(tip, 0.5) + Vector((-s * 0.012, 0.052, 0.0))], [0.019, 0.012])
        hip, knee, ankle = Vector(J[f"hip{side}"]), Vector(J[f"knee{side}"]), Vector(J[f"ankle{side}"])
        limb([hip, hip.lerp(knee, 0.5), knee], [0.09, 0.073, 0.056])
        limb([knee, knee.lerp(ankle, 0.35), ankle + Vector((0, 0, 0.11))], [0.056, 0.058, 0.05])
        limb([ankle + Vector((0, 0, 0.17)), ankle + Vector((0, -0.005, -0.01))], [0.062, 0.06])
        limb([ankle + Vector((0, -0.02, -0.035)), Vector(J[f"toe{side}"]) + Vector((0, 0, 0.022))], [0.058, 0.048])

    raw = add_object("ManRaw", b.mesh("ManRaw"))
    for slot in range(len(raw.data.materials)):
        raw.data.materials[slot] = M["shirt"]
    bpy.context.view_layer.objects.active = raw
    raw.select_set(True)
    modifier = raw.modifiers.new("Remesh", "REMESH")
    modifier.mode, modifier.voxel_size, modifier.use_smooth_shade = "VOXEL", 0.0095, True
    smoother = raw.modifiers.new("Smooth", "SMOOTH")
    smoother.factor, smoother.iterations = 0.55, 5
    reduce = raw.modifiers.new("Decimate", "DECIMATE")
    reduce.ratio = 0.85
    mesh = bpy.data.meshes.new_from_object(raw.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(raw, do_unlink=True)
    return mesh


def segment_distance(p, a, b):
    ab = b - a
    t = min(max((p - a).dot(ab) / ab.length_squared, 0.0), 1.0)
    return (p - (a + ab * t)).length


def clothe(mesh):
    """Gives each face of the skin the material of what is worn there."""
    order = ["shirt", "jacket", "pants", "boots", "skin", "belt"]
    mesh.materials.clear()
    for key in order:
        mesh.materials.append(M[key])
    arms = [(Vector(J[f"shoulder{s}"]), Vector(J[f"elbow{s}"]), Vector(J[f"wrist{s}"]), Vector(J[f"tip{s}"])) for s in "RL"]
    for poly in mesh.polygons:
        p = poly.center
        on_arm = None
        for shoulder, elbow, wrist, tip in arms:
            d = min(segment_distance(p, shoulder, elbow), segment_distance(p, elbow, wrist), segment_distance(p, wrist, tip))
            if d < 0.085 and abs(p.x) > 0.175:
                on_arm = (wrist - elbow).normalized(), wrist
        if on_arm:
            axis, wrist = on_arm
            key = "skin" if (p - wrist).dot(axis) > -0.025 else "jacket"
        elif p.z < 0.27:
            key = "boots"
        elif p.z < 0.975:
            key = "pants"
        elif p.z < 1.025:
            key = "belt"
        elif p.z > 1.505 or (p.z > 1.47 and math.hypot(p.x, p.y) < 0.062):
            key = "skin"
        elif abs(p.x) < 0.018 + max(p.z - 1.18, 0) * 0.2 and p.y > 0.03:
            key = "shirt"       # the open front of his jacket
        else:
            key = "jacket"
        poly.material_index = order.index(key)


def man_head():
    """The head's features: separate forms that follow the head bone."""
    b = Builder()
    b.ball((0, 0.008, 1.668), (0.086, 0.102, 0.112), "skin", 28, 20)
    b.ball((0, 0.028, 1.614), (0.064, 0.064, 0.046), "skin", 20, 12)      # jaw
    b.ball((0, 0.108, 1.655), (0.015, 0.022, 0.017), "skin", 10, 8)       # nose
    b.tube([(0, 0.098, 1.69), (0, 0.112, 1.66)], [0.008, 0.012], "skin", 8)
    b.ball((0, 0.091, 1.619), (0.023, 0.009, 0.0065), "lip", 12, 6)
    for s in (-1, 1):
        b.ball((s * 0.032, 0.0945, 1.677), (0.015, 0.007, 0.008), "white", 12, 8)
        b.ball((s * 0.031, 0.1005, 1.677), (0.0062, 0.003, 0.0062), "eye", 10, 8)
        b.tube([(s * 0.013, 0.103, 1.696), (s * 0.036, 0.103, 1.701), (s * 0.058, 0.087, 1.695)], [0.004, 0.0055, 0.003], "hair", 6)
        b.ball((s * 0.088, 0.0, 1.662), (0.011, 0.02, 0.03), "skin", 10, 8)  # ears
    # hair: a cap over the top and back of the skull, with tufts
    rows = []
    for k in range(10):
        row = []
        for i in range(32):
            a = i / 32 * math.tau
            # from the nape, over the ears, to the line of the forehead
            side = smooth((math.sin(a) + 0.65) / 0.55)
            front = smooth((math.sin(a) - 0.35) / 0.45)
            lowest = math.radians(-30 + 40 * side + 31 * front)
            t = mix(lowest, math.radians(90), k / 9)
            row.append((math.cos(a) * math.cos(t) * 0.096, 0.004 + math.sin(a) * math.cos(t) * 0.112,
                        1.668 + math.sin(t) * 0.124))
        rows.append(row)
    b.grid(rows, "hair")
    for _ in range(170):
        a, t = random.uniform(0, math.tau), random.uniform(0.35, 1.5)
        n = Vector((math.cos(a) * math.cos(t) * 0.093, 0.004 + math.sin(a) * math.cos(t) * 0.108, math.sin(t) * 0.12))
        if math.sin(a) > 0.4 and t < 0.8 or t < 0.55:
            continue
        p = n + Vector((0, 0, 1.668))
        tip = p + Vector((n.x * 0.12, -0.03, 0.012 + random.uniform(-0.01, 0.012)))
        b.tube([p, tip], [0.009, 0.001], "hair", 4)
    # a belt buckle
    b.ball((0, 0.108, 1.0), (0.028, 0.01, 0.019), "metal", 10, 6)
    return b


def build_man():
    body = man_body()
    clothe(body)
    head_obj = add_object("ManHead", man_head().mesh("ManHead"))
    body_obj = add_object("ManBody", body)

    arm_data = bpy.data.armatures.new("ManRig")
    rig = add_object("Man", arm_data)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    made = {}
    for name, head, tail, parent, _ in BONES:
        bone = arm_data.edit_bones.new(name)
        bone.head, bone.tail = J[head], J[tail]
        bone.parent = made.get(parent)
        made[name] = bone
    bpy.ops.object.mode_set(mode="OBJECT")

    segments = [(name, Vector(J[h]), Vector(J[t]), r) for name, h, t, _, r in BONES]
    for obj in (body_obj, head_obj):
        groups = {name: obj.vertex_groups.new(name=name) for name, *_ in segments}
        for v in obj.data.vertices:
            if obj is head_obj:
                bone = "head" if v.co.z > 1.55 else ("chest" if v.co.z > 1.2 else "hips")
                groups[bone].add([v.index], 1.0, "REPLACE")
                continue
            p = v.co
            scored = []
            for name, a, b_, r in segments:
                side = name[-1]
                if name[-2] == "." and ((side == "R" and p.x < 0.0) or (side == "L" and p.x > 0.0)):
                    continue
                if name.startswith(("upperarm", "forearm", "hand")) and abs(p.x) < 0.15:
                    continue
                scored.append((max(segment_distance(p, a, b_) / r, 0.25), name))
            scored.sort()
            weights = [(d ** -6, name) for d, name in scored[:3]]
            total = sum(w for w, _ in weights)
            for w, name in weights:
                if w / total > 0.02:
                    groups[name].add([v.index], w / total, "REPLACE")
        obj.parent = rig
        modifier = obj.modifiers.new("Armature", "ARMATURE")
        modifier.object = rig
    return rig


rig = build_man()


# ---------------------------------------------------------------- his performance
X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))


def turn(*steps):
    """A rotation from (axis, degrees) steps, applied in order, in the rest pose's axes. With him facing +Y: about X, positive
    swings a hanging limb forward (and tips an upright part back); about Z, positive turns him to his left."""
    q = Quaternion()
    for axis, degrees in steps:
        q = Quaternion(axis, math.radians(degrees)) @ q
    return q


def both(name, sides_steps):
    """The same movement for both sides, mirrored."""
    out = {}
    for side, s in (("R", 1), ("L", -1)):
        out[f"{name}.{side}"] = turn(*[(axis, deg if axis == X else deg * s) for axis, deg in sides_steps])
    return out


def pose(*parts, **extra):
    out = {}
    for part in parts:
        out.update(part)
    for key, value in extra.items():
        out[key.replace("_", ".")] = value
    return out


# arms: about Y, positive brings the right arm in towards the body from its rest angle
RELAXED = pose(both("upperarm", [(Y, 21), (X, 3)]), both("forearm", [(X, 13), (Y, 5)]), both("hand", [(Y, 4)]))
LYING = pose(both("upperarm", [(Y, 6), (X, 2)]), both("forearm", [(X, 6)]), both("thigh", [(Y, -3)]), both("foot", [(X, -22)]),
             neck=turn((X, -6)), head=turn((X, -4)))


def stand(**extra):
    return pose(RELAXED, extra)


KEYS = []   # (seconds, hips position, heading degrees, body pitch degrees, pose)


def key(seconds, position, heading, pitch, bones):
    KEYS.append((seconds, Vector(position), heading, pitch, bones))


LIE = (0.05, 0.0, 0.135)
key(0.0, LIE, 90, 90, LYING)
key(7.0, LIE, 90, 90, pose(LYING, {"head": turn((Z, -9), (X, -4))}))
key(10.5, LIE, 90, 90, pose(LYING, {"head": turn((Z, 14), (X, -2))}))
key(14.0, LIE, 90, 90, pose(LYING, {"head": turn((Z, 2), (X, -4))}))
# a hand to his aching head
HAND_TO_HEAD = pose(LYING, {"upperarm.R": turn((Y, -8), (X, 62)), "forearm.R": turn((X, 105), (Y, 48)), "hand.R": turn((X, 15)),
                            "head": turn((Z, -6), (X, -8)), "thigh.L": turn((X, 30), (Y, 4)), "shin.L": turn((X, -58))})
key(16.3, LIE, 90, 90, HAND_TO_HEAD)
key(18.2, LIE, 90, 90, HAND_TO_HEAD)
# up on an elbow, then sitting
key(19.4, (0.05, 0.0, 0.14), 90, 78, pose(both("upperarm", [(Y, 4), (X, -35)]), both("forearm", [(X, 35)]),
                                          both("thigh", [(X, 28)]), both("shin", [(X, -50)]), spine=turn((X, -18)),
                                          chest=turn((X, -16)), neck=turn((X, -12))))
SITTING = pose(both("upperarm", [(Y, 10), (X, -28)]), both("forearm", [(X, 20)]), both("thigh", [(X, 108), (Y, -6)]),
               both("shin", [(X, -108)]), both("foot", [(X, 8)]), spine=turn((X, -14)), chest=turn((X, -12)),
               neck=turn((X, 4)), head=turn((X, 6)))
key(20.6, (0.02, 0.0, 0.19), 90, 8, SITTING)
CROUCH = pose(both("upperarm", [(Y, 14), (X, 40)]), both("forearm", [(X, 30)]), both("thigh", [(X, 98), (Y, -5)]),
              both("shin", [(X, -118)]), both("foot", [(X, 20)]), spine=turn((X, -18)), chest=turn((X, -14)),
              neck=turn((X, 10)), head=turn((X, 10)))
key(21.7, (-0.30, 0.0, 0.50), 90, -8, CROUCH)
key(23.1, (-0.38, 0.0, 0.965), 90, 0, stand(spine=turn((X, -5)), head=turn((X, -8))))
# looking around: "it was not"
key(23.9, (-0.38, 0.0, 0.97), 90, 0, stand(head=turn((X, 4))))
key(24.8, (-0.38, 0.0, 0.97), 98, 0, stand(chest=turn((Z, 16)), neck=turn((Z, 20)), head=turn((Z, 32), (X, 12))))
key(25.9, (-0.38, 0.0, 0.97), 78, 0, stand(chest=turn((Z, -18)), neck=turn((Z, -20)), head=turn((Z, -34), (X, 8))))
# something behind the leaves: he turns to it
key(27.0, (-0.34, 0.02, 0.97), 40, 0, stand(head=turn((Z, -24), (X, 6))))
key(28.4, (-0.22, 0.10, 0.97), 0, 0, stand(head=turn((X, 8))))
key(31.0, (-0.22, 0.15, 0.97), 0, 0, stand(head=turn((X, 10))))


def walk(t0, t1, start, end):
    """Steps from start to end between the two times."""
    distance = (Vector(end) - Vector(start)).length
    steps = max(2, int(round(distance / 0.62)))
    for i in range(1, steps * 2):
        u = i / (steps * 2)
        t = mix(t0, t1, u)
        position = Vector(start).lerp(Vector(end), u)
        half = i % 4
        bones = stand(chest=turn((X, -3)), head=turn((X, 8)))
        if half in (0, 2):      # passing: one leg swings through
            swing = "R" if half == 0 else "L"
            bones[f"thigh.{swing}"] = turn((X, 14))
            bones[f"shin.{swing}"] = turn((X, -52))
            position.z += 0.018
        else:                   # contact: one leg ahead, the other behind
            front, back = ("L", "R") if half == 1 else ("R", "L")
            bones[f"thigh.{front}"] = turn((X, 23))
            bones[f"shin.{front}"] = turn((X, -4))
            bones[f"foot.{front}"] = turn((X, 8))
            bones[f"thigh.{back}"] = turn((X, -20))
            bones[f"shin.{back}"] = turn((X, -16))
            bones[f"foot.{back}"] = turn((X, -4))
            bones[f"upperarm.{back}"] = turn((Y, 21 if back == "R" else -21), (X, 22))
            bones[f"upperarm.{front}"] = turn((Y, 21 if front == "R" else -21), (X, -16))
            position.z -= 0.025
        key(t, position, 0, 0, bones)


walk(31.0, 38.0, (-0.22, 0.15, 0.97), (0.0, 11.0, 0.97))
SPOT = (0.0, 11.0, 0.97)
key(38.5, SPOT, 0, 0, stand(head=turn((X, 6))))
# "it was not Earth": his eyes go to the sky
UP = stand(chest=turn((X, 7)), neck=turn((X, 15), (Z, 8)), head=turn((X, 22), (Z, 6)))
key(40.4, SPOT, 0, 0, UP)
key(43.0, SPOT, 4, 0, UP)
key(44.6, SPOT, 0, 0, stand(head=turn((X, -14)), neck=turn((X, -6))))
key(47.0, SPOT, 0, 0, stand(head=turn((X, -16)), neck=turn((X, -6))))
# on the run: he looks back over his shoulder
LOOK_BACK = pose(both("upperarm", [(Y, 17), (X, 6)]), both("forearm", [(X, 28)]), both("thigh", [(Y, -2)]),
                 spine=turn((Z, 14)), chest=turn((Z, 28)), neck=turn((Z, 32)), head=turn((Z, 42), (X, 2)))
key(48.6, SPOT, 16, 0, LOOK_BACK)
key(51.4, SPOT, 22, 0, LOOK_BACK)
key(53.4, SPOT, 0, 0, stand(head=turn((X, -4))))
# "the question now is"
key(56.0, SPOT, 0, 0, stand(head=turn((X, 2))))
key(58.6, SPOT, -7, 0, stand(head=turn((Z, -26), (X, 6)), neck=turn((Z, -10))))
key(61.6, SPOT, 7, 0, stand(head=turn((Z, 26), (X, 8)), neck=turn((Z, 10))))
key(63.6, SPOT, 0, 0, stand(head=turn((X, 4))))
# "where the hell am I..."
ASK = pose(both("upperarm", [(Y, 4), (X, 8)]), both("forearm", [(X, 34), (Y, -12)]), both("hand", [(Y, -14)]),
           chest=turn((X, 5)), neck=turn((X, 8)), head=turn((X, 12)))
key(65.4, SPOT, 0, 0, ASK)
key(68.2, SPOT, 0, 0, ASK)
key(71.5, SPOT, 0, 0, stand(head=turn((X, 6))))
key(LENGTH, SPOT, 0, 0, stand(head=turn((X, 6))))


def animate_man():
    rig.animation_data_create()
    action = bpy.data.actions.new("Intro")
    rig.animation_data.action = action
    rest = {name: rig.data.bones[name].matrix_local.to_quaternion() for name, *_ in BONES}
    hips_rest = rig.data.bones["hips"].matrix_local.to_translation()
    previous = {}
    for seconds, position, heading, pitch, bones in sorted(KEYS, key=lambda k: k[0]):
        f = min(frame(seconds), END)
        for name, *_ in BONES:
            pb = rig.pose.bones[name]
            pb.rotation_mode = "QUATERNION"
            delta = bones.get(name, Quaternion())
            if name == "hips":
                delta = turn((X, pitch), (Z, heading)) @ delta
                pb.location = rest[name].inverted() @ (position - hips_rest)
                pb.keyframe_insert("location", frame=f)
            q = rest[name].inverted() @ delta @ rest[name]
            if name in previous:
                q.make_compatible(previous[name])
            previous[name] = q.copy()
            pb.rotation_quaternion = q
            pb.keyframe_insert("rotation_quaternion", frame=f)
    # breathing and small life on top of the keys, baked frame by frame
    action.use_frame_range = True
    action.frame_start, action.frame_end = 1, END
    base = {}
    for f in range(1, END + 1, 2):
        scene.frame_set(f)
        base[f] = {n: rig.pose.bones[n].rotation_quaternion.copy() for n in ("chest", "head")}
    for f, values in base.items():
        t = (f - 1) / FPS
        for name, amount, period in (("chest", 1.5, 3.8), ("head", 0.8, 5.3)):
            wobble = Quaternion(X, math.radians(amount * math.sin(t / period * math.tau)))
            pb = rig.pose.bones[name]
            pb.rotation_quaternion = values[name] @ (rest[name].inverted() @ wobble @ rest[name])
            pb.keyframe_insert("rotation_quaternion", frame=f)
    scene.frame_set(1)


animate_man()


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
    dict(start=26.8, shadow=90, fog=0.0022, dof=None, shake=0.008, keys=[
        (26.8, V((0.55, -2.3, 1.75)), V((-0.2, 4.0, 1.7)), 32, 0), (29.0, V((0.45, 2.0, 2.05)), V((0.0, 16.0, 2.2)), 28, 0),
        (31.3, V((0.1, 10.0, 3.1)), V((0.0, 60.0, 1.0)), 26, 0), (34.2, V((0.0, 22.0, 8.5)), V((2.0, 320.0, 12.0)), 26, 0)]),
    # 5. the vista, then up to a sky that is not Earth's
    dict(start=34.2, shadow=420, fog=0.00035, dof=None, shake=0.002, keys=[
        (34.2, V((-34.0, 42.0, 20.0)), V((0.0, 320.0, 14.0)), 30, 0), (38.2, V((-12.0, 58.0, 25.0)), V((-10.0, 330.0, 36.0)), 29, 0),
        (41.0, V((0.0, 66.0, 28.0)), V((-88.0, 330.0, 106.0)), 26, 0), (44.0, V((5.0, 70.0, 29.0)), V((-62.0, 330.0, 112.0)), 28, 0)]),
    # 6. close on him: what he remembers
    dict(start=44.0, shadow=40, fog=0.003, dof=2.0, shake=0.007, keys=[
        (44.0, V((-0.95, 12.75, 1.58)), V((0.0, 11.0, 1.60)), 62, 0), (47.4, V((-0.62, 12.55, 1.63)), V((0.0, 11.0, 1.62)), 68, 0),
        (51.8, V((0.45, 12.45, 1.66)), V((0.02, 11.0, 1.62)), 62, 0), (55.8, V((1.55, 12.1, 1.55)), V((0.0, 11.0, 1.52)), 50, 0)]),
    # 7. behind him on the ridge
    dict(start=55.8, shadow=120, fog=0.0008, dof=None, shake=0.004, keys=[
        (55.8, V((2.2, 7.2, 1.6)), V((0.1, 20.0, 1.7)), 38, 0), (60.0, V((1.4, 7.3, 1.75)), V((0.3, 30.0, 2.2)), 35, 0),
        (64.0, V((0.9, 7.4, 1.85)), V((0.4, 60.0, 4.0)), 32, 0)]),
    # 8. "where the hell am I": away from him, until he is a speck before it all
    dict(start=64.0, shadow=300, fog=0.0004, dof=None, shake=0.003, keys=[
        (64.0, V((-1.0, 7.4, 2.0)), V((0.2, 40.0, 3.0)), 30, 0), (68.0, V((-1.6, 6.2, 3.9)), V((0.4, 40.0, -5.0)), 27, 0),
        (73.0, V((-1.2, 6.5, 6.4)), V((0.9, 62.0, -2.0)), 24, 0), (LENGTH, V((-1.0, 7.4, 13.0)), V((1.6, 120.0, 22.0)), 23, 0)]),
]


def shot_at(seconds):
    return [s for s in SHOTS if frame(s["start"]) <= frame(seconds)][-1]


camera_data = bpy.data.cameras.new("CineCamera")
camera_data.sensor_width = 36.0
camera_data.clip_start, camera_data.clip_end = 0.05, 8000.0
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
face = point_light("Face_Key", (-1.1, 12.5, 2.0), (1.0, 0.82, 0.62), 0, 5.0)
key_energy(face, [(0.0, 0), (43.9, 0), (44.0, 22), (55.7, 22), (55.8, 0), (LENGTH, 0)])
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
sky.time = 15.0
sky.day = 100
sky.latitude = 38.0
sky.sun_intensity = 5.0
sky.ambient = 1.0
sky.aerosol = 1.0
sky.alien = 0.22
sky.alien_hue = 172.0
sky.second_sun = "red_dwarf"
sky.exposure_bias = -0.15
sky.second_sun_longitude = -58.0
sky.second_sun_latitude = 14.0
sky.moon = "large_slow"
sky.moon_radius = 2.2
sky.moon_phase = 0.62
sky.cumulus = 0.28
sky.cirrus = 0.4
sky.cloud_shadows = False


# ================================================================ post processing
s = scene.refugee
s.volumetrics = True
s.taa_on = True
s.taa_sharpen = 0.35
s.bloom_on = True
s.bloom_threshold = 1.25
s.bloom_knee = 0.6
s.bloom_intensity = 0.55
s.bloom_tint = (1.0, 0.86, 0.68)
s.bloom_smoothing = 0.4
s.bloom_stable = True
s.motion_on = True
s.motion_shutter = 0.45
s.ssr_on = False
s.gi_on = True
s.gi_intensity = 1.0
s.gi_reach = 0.8
s.dof_on = False
s.dof_sensor_height = 20.25
scene.view_settings.view_transform = "AgX"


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
    key_setting("dof_focus_distance", t, min(max(distance, 0.1), 200.0))
    key_setting("dof_focal_length", t, lens)

# exposure, in stops: waking (two heavy blinks), dips between places, and the fade out
BLACK = -16.0
EXPOSURE = [
    (0.0, BLACK), (2.4, BLACK), (3.4, -2.8), (3.75, -7.0), (4.15, -1.4), (4.7, -1.7), (5.0, -6.0), (5.5, 0.2), (7.4, -0.8),
    (10.6, -0.8), (11.15, -5.0), (11.2, -5.0), (11.9, 0.45),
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
    "shots": [{"start": (frame(x["start"]) - 1) / FPS, "shadow_distance": x["shadow"], "fog": x["fog"]} for x in SHOTS],
}
with open(os.path.join(EXPORT, "cine.json"), "w") as out:
    json.dump(cine, out, indent=1)

triangles = sum(len(p.vertices) - 2 for o in scene.objects if o.type == "MESH" for p in o.data.polygons)
print("INTROCINE warnings:", export.warnings[:12])
print(f"INTROCINE nodes {export.node_count} meshes {export.mesh_count} skeletal {export.skeletal_count} "
      f"animated {export.track_count} frames {END} instanced triangles {triangles}")
