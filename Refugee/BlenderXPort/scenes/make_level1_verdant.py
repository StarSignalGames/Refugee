"""Builds Level 1 (The Verdant Shelf), saves it as scenes/Level1_Verdant.blend and exports it to
RefugeeGame/assets/levels/level1_verdant, which the game's GameplayState loads. So far it holds zone A1, Awakening Hollow.

Run:  ~/Downloads/blender53/blender-launcher -b --python BlenderXPort/scenes/make_level1_verdant.py

This script is the level's source: it rebuilds the .blend and the export from scratch, so hand edits to them are lost.

COORDINATES are the design spec's: metres, +X right (progress), +Y up, +Z into the screen. In Blender that is (x, z, y): the
game's camera looks along Blender's +Y, so Blender's front view shows the level as the player sees it.

GAMEPLAY DATA is carried by objects with custom properties named rf_* (the exporter writes them into scene.json):
cube empties are boxes (collision and triggers: the empty's scale is the box's size, its location the centre), and
`rf_type` says what each one is. See RefugeeGame/src/gameplay/level.rs for the types the game reads.

Plants, the rock and the ringed planet come from scenes/IntroCine.blend (the opening cinematic's), so the two match.
"""

import math
import os
import random
import shutil
import sys

import addon_utils
import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector, noise

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BLEND = os.path.join(ROOT, "scenes", "Level1_Verdant.blend")
EXPORT = os.path.join(ROOT, "RefugeeGame", "assets", "levels", "level1_verdant")
CINE_BLEND = os.path.join(ROOT, "scenes", "IntroCine.blend")
TEXTURES = os.path.join(EXPORT, "textures")

random.seed(7)
addon_utils.enable("refugee_xport", default_set=False)
bpy.ops.wm.read_homefile(use_empty=True)
addon_utils.enable("refugee_xport", default_set=False)

scene = bpy.context.scene
scene.name = "Level1_Verdant"
scene.render.fps = 30
scene.frame_start, scene.frame_end = 1, 1
scene.render.resolution_x, scene.render.resolution_y = 1920, 1280

if os.path.isdir(EXPORT):
    shutil.rmtree(EXPORT)
os.makedirs(TEXTURES)


def collection(name):
    c = bpy.data.collections.new(name)
    scene.collection.children.link(c)
    return c


GAMEPLAY = collection("Gameplay")      # boxes and markers the game reads
TERRAIN = collection("Terrain")        # what the boxes look like
SET = collection("Set")                # props and tech
PLANTS = collection("Plants")
BACKDROP = collection("Backdrop")
FOREGROUND = collection("Foreground")  # F1/F2 silhouettes in front of the play band (tagged rf_occluder)


# ====================================================================== textures and materials
def linear(hex_colour):
    def channel(c):
        c /= 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return tuple(channel((hex_colour >> s) & 255) for s in (16, 8, 0))


def value_noise(size, cells, seed):
    """Tileable smooth noise in 0..1."""
    rng = np.random.default_rng(seed)
    grid = rng.random((cells, cells))
    t = np.arange(size) * cells / size
    i = t.astype(int) % cells
    f = t - np.floor(t)
    f = f * f * (3 - 2 * f)
    j = (i + 1) % cells
    a = grid[np.ix_(i, i)] * (1 - f)[None, :] + grid[np.ix_(i, j)] * f[None, :]
    b = grid[np.ix_(j, i)] * (1 - f)[None, :] + grid[np.ix_(j, j)] * f[None, :]
    return a * (1 - f)[:, None] + b * f[:, None]


def fbm(size, cells, seed, octaves=5):
    out, amp, total = np.zeros((size, size)), 1.0, 0.0
    for o in range(octaves):
        out += value_noise(size, cells * 2 ** o, seed + o) * amp
        total += amp
        amp *= 0.55
    return out / total


def save_png(name, rgb):
    size = rgb.shape[0]
    rgba = np.ones((size, size, 4), np.float32)
    rgba[..., :3] = np.clip(rgb, 0, 1)
    image = bpy.data.images.new(name, size, size, alpha=True)
    image.pixels.foreach_set(rgba.ravel())
    image.filepath_raw = os.path.join(TEXTURES, name)
    image.file_format = "PNG"
    image.save()
    return image


def surface_textures(key, low, high, cells, bumps, rough, seed, stretch=1, size=1024):
    """A colour, normal and roughness set between two sRGB colours. Returns the colour image. `size` is the texture's side in
    pixels (a texture covers 3 m): the finest noise gets more octaves as it grows, so a bigger texture has more detail, not
    just more pixels."""
    extra = max(0, int(math.log2(size / 512)))
    h = fbm(size, cells, seed, 5 + extra)
    if stretch > 1:                    # bark and strata: stretched along one axis
        h = h[:, (np.arange(size) * stretch) % size]
    fine = fbm(size, cells * 8, seed + 40, 3 + extra)
    t = np.clip((h * 0.75 + fine * 0.25 - 0.3) * 2.3, 0, 1)[..., None]
    c = lambda v: np.array([(v >> s) & 255 for s in (16, 8, 0)], np.float32) / 255.0
    colour = c(low) * (1 - t) + c(high) * t
    colour *= 0.9 + 0.2 * fine[..., None]
    height = (h + fine * 0.35) * bumps
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * size / 64
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * size / 64
    n = np.dstack([-dx, -dy, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    image = save_png(f"{key}_BaseColor.png", colour)
    normal = n * 0.5 + 0.5
    normal[..., 1] = 1.0 - normal[..., 1]          # the engine's v runs down the picture
    save_png(f"{key}_Normal.png", normal)
    small = fine[::2, ::2] if size > 1024 else fine                # the roughness needs no more than half the detail
    save_png(f"{key}_Roughness.png", np.dstack([rough + (small - 0.5) * 0.2] * 3))
    return image


def water_textures(key, size=1024):
    """The water's colour (deep to shallow teal, with a net of caustic light), ripple normals and roughness."""
    a = fbm(size, 8, 21, 5)
    b = fbm(size, 22, 22, 4)
    ridge = 1.0 - np.abs(2.0 * fbm(size, 6, 23, 4) - 1.0)
    caustic = ridge ** 6
    ripple = a * 0.6 + b * 0.4
    c = lambda v: np.array([(v >> sh) & 255 for sh in (16, 8, 0)], np.float32) / 255.0
    t = np.clip(a * 1.5 - 0.25, 0, 1)[..., None]
    colour = c(0x0A2A31) * (1 - t) + c(0x2A8A8C) * t + caustic[..., None] * c(0x8FE6DC) * 0.22
    height = ripple * 2.8
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * size / 64
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * size / 64
    n = np.dstack([-dx, -dy, np.ones_like(a)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    image = save_png(f"{key}_BaseColor.png", colour)
    normal = n * 0.5 + 0.5
    normal[..., 1] = 1.0 - normal[..., 1]
    save_png(f"{key}_Normal.png", normal)
    save_png(f"{key}_Roughness.png", np.dstack([0.07 + (b - 0.5) * 0.08] * 3))
    return image


def material(name, colour=(1, 1, 1), rough=0.8, metal=0.0, emit=None, strength=0.0, image=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    tree = m.node_tree
    bsdf = tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*colour, 1)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if emit is not None:
        bsdf.inputs["Emission Color"].default_value = (*emit, 1)
        bsdf.inputs["Emission Strength"].default_value = strength
    if image is not None:
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = image
        tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    m.diffuse_color = (*colour, 1)
    return m


SOIL = material("L1_Soil", image=surface_textures("L1_Soil", 0x2A1D14, 0x5A3E2B, 6, 3.0, 0.9, 1, size=2048))
STONE = material("L1_Stone", image=surface_textures("L1_Stone", 0x3C443C, 0x79806E, 4, 4.0, 0.75, 2, stretch=3))
MOSS = material("L1_Moss", image=surface_textures("L1_Moss", 0x5E8F32, 0xC5E17A, 10, 1.6, 0.95, 3, size=2048))
BARK = material("L1_Bark", image=surface_textures("L1_Bark", 0x33221A, 0x7A573B, 5, 3.5, 0.85, 4, stretch=7))
SOIL_DEEP = material("L1_SoilDeep", image=surface_textures("L1_SoilDeep", 0x141610, 0x2E3324, 6, 2.0, 0.95, 6))
MOSS_WALK = material("L1_MossWalk", image=surface_textures("L1_MossWalk", 0x7DAA3C, 0xE2F293, 10, 1.4, 0.95, 7, size=2048))
MOSS_BANK = material("L1_MossBank", image=surface_textures("L1_MossBank", 0x2C4626, 0x6A8A4C, 8, 1.6, 0.95, 8, size=2048))
PEBBLE = material("L1_Pebble", image=surface_textures("L1_Pebble", 0x29383A, 0x6A7C74, 12, 2.5, 0.6, 5, size=2048))
WATER = material("L1_Water", linear(0x0B2C33), rough=0.07, emit=linear(0x1B8C93), strength=0.08, image=water_textures("L1_Water"))
HEARTWOOD = [material("L1_Heartwood", linear(0xA67C4E), rough=0.8), material("L1_Ring", linear(0x6B4A2C), rough=0.85)]
FAR_RING = material("L1_SkyRing", linear(0xE8E4DC), rough=1.0, emit=linear(0xEFE6DA), strength=0.45)
RIDGE = [material(f"L1_Ridge{i}", linear(c), rough=1.0, emit=linear(c), strength=s) for i, (c, s) in enumerate(((0x45606A, 0.25), (0x7A93A4, 0.45)))]
WHITE = material("L1_TechWhite", linear(0xF2F1EC), rough=0.22)
GOLD = material("L1_Gold", linear(0xC9A45C), rough=0.3, metal=1.0)
RUST = material("L1_RustGold", linear(0x8A6A34), rough=0.65, metal=0.8)
CYAN = material("L1_Cyan", linear(0x3FE0E8), emit=linear(0x3FE0E8), strength=3.0)
CYAN_SOFT = material("L1_CyanSoft", linear(0x2A8F96), emit=linear(0x3FE0E8), strength=1.0)
SCREEN = material("L1_Screen", (0.01, 0.03, 0.04), rough=0.1, emit=linear(0x0E3A40), strength=1.0)
PETAL = material("L1_Petal", linear(0xE9EFE2), rough=0.5)
BUD = material("L1_BudGreen", linear(0x3E8E4F), rough=0.7)
MOTH = material("L1_Moth", linear(0xF4F0D8), emit=linear(0xF7E9B0), strength=1.6)
SPIRE = material("L1_Spire", linear(0xF2F1EC), rough=0.25, emit=linear(0xF2F1EC), strength=0.12)
ISLAND = material("L1_Island", linear(0x56685E), rough=0.9, emit=linear(0x6E8794), strength=0.08)
FALLS = material("L1_Falls", linear(0xDCEFF2), emit=linear(0xDCEFF2), strength=0.6)
# a little of their own light keeps the far jungle green (with a blue haze) against the orange dawn
CANOPY = [material(f"L1_Canopy{i}", linear(c) , rough=1.0, emit=linear(h), strength=0.55)
          for i, (c, h) in enumerate(((0x17492E, 0x2E8A6A), (0x245A38, 0x3F9A72), (0x2F6B44, 0x5AA88A)))]


# ====================================================================== geometry helpers
def link(obj, col):
    col.objects.link(obj)
    return obj


def at(x, y, z=0.0):
    """Spec coordinates to Blender's."""
    return Vector((x, z, y))


def box_uv(mesh, scale=0.33):
    """Box-projected UVs in metres, so textures keep one size everywhere."""
    layer = mesh.uv_layers.new(name="UVMap").data
    for poly in mesh.polygons:
        n = poly.normal
        axis = max(range(3), key=lambda i: abs(n[i]))
        u, v = [i for i in range(3) if i != axis]
        for li in poly.loop_indices:
            co = mesh.vertices[mesh.loops[li].vertex_index].co
            layer[li].uv = (co[u] * scale, co[v] * scale)


def mesh_object(name, bm, mat, col, smooth=False):
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    for m in mat if isinstance(mat, list) else [mat]:
        mesh.materials.append(m)
    for poly in mesh.polygons:
        poly.use_smooth = smooth
    box_uv(mesh)
    return link(bpy.data.objects.new(name, mesh), col)


def block(name, x0, x1, y0, y1, z0, z1, mat, col=TERRAIN, bevel=0.0, rough=0.0, keep_top=True, smooth=False):
    """A box in spec coordinates. `bevel` rounds its edges; `rough` pushes its faces about with noise (the top stays flat
    when `keep_top`, so what the player stands on is where the collision is)."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    size = Vector((x1 - x0, z1 - z0, y1 - y0))
    centre = Vector(((x0 + x1) / 2, (z0 + z1) / 2, (y0 + y1) / 2))
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    bmesh.ops.translate(bm, vec=centre, verts=bm.verts)
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(bevel, min(size) * 0.45), segments=3, affect="EDGES", profile=0.5)
    if rough > 0:
        for _ in range(6):
            long_edges = [e for e in bm.edges if e.calc_length() > 0.7]
            if not long_edges:
                break
            bmesh.ops.subdivide_edges(bm, edges=long_edges, cuts=1, use_grid_fill=True)
        bm.normal_update()
        for v in bm.verts:
            n = noise.noise_vector(v.co * 0.9) * rough
            if keep_top:
                depth = max(0.0, min(1.0, (y1 - v.co.z) / 0.5))
                n *= depth
            # never push the sides out past the box, so gaps look their true width
            n.x = max(-rough, min(0.0, n.x)) if v.co.x > x1 - 0.2 else (min(rough, max(0.0, n.x)) if v.co.x < x0 + 0.2 else n.x)
            v.co += n
    return mesh_object(name, bm, mat, col, smooth)


def empty(name, rf_type, x, y, w=0.2, h=0.2, depth=2.0, **props):
    """A gameplay box: a cube empty whose scale is the box's size."""
    obj = bpy.data.objects.new(name, None)
    obj.empty_display_type = "CUBE"
    obj.empty_display_size = 0.5
    obj.location = at(x, y)
    obj.scale = (w, depth, h)
    obj["rf_type"] = rf_type
    for key, value in props.items():
        obj[f"rf_{key}"] = value
    return link(obj, GAMEPLAY)


def collider(name, x0, x1, y0, y1, ledge="", rf_type="solid"):
    """A solid box. `ledge` tags its top corners: "left", "right" or "both"."""
    props = {"ledge": ledge} if ledge else {}
    return empty(f"COL_{name}", rf_type, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, **props)


def trigger(name, rf_type, x0, x1, y0, y1, **props):
    return empty(name, rf_type, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, **props)


def ground(name, x0, x1, top, bottom=-9.0, body=SOIL, ledge="", lip=True, front=-1.4, back=3.2):
    """A stretch of ground: the collision box, a rough earth block and a mossy lip along its top."""
    collider(name, x0, x1, bottom, top, ledge)
    block(f"{name}_earth", x0, x1, bottom, top - 0.09, front, back, body, bevel=0.12, rough=0.16, smooth=False)
    if lip:
        block(f"{name}_lip", x0 - 0.02, x1 + 0.02, top - 0.14, top, front - 0.08, back + 0.05, MOSS, bevel=0.06, rough=0.035)


def tube(name, points, radius, mat, col=SET, sides=10, taper=1.0):
    """A tube along spec-coordinate points (x, y, z): roots, vines, pipes."""
    pts = [at(*p) for p in points]
    path = []
    for i in range(len(pts) - 1):                      # Catmull-Rom through the points
        p0, p1, p2, p3 = pts[max(i - 1, 0)], pts[i], pts[i + 1], pts[min(i + 2, len(pts) - 1)]
        for s in range(8):
            t = s / 8
            path.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    path.append(pts[-1])
    bm = bmesh.new()
    rings = []
    normal = Vector((0, 0, 1))
    for i, p in enumerate(path):
        tangent = (path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]).normalized()
        normal = (normal - tangent * normal.dot(tangent))
        if normal.length < 1e-3:
            normal = tangent.orthogonal()
        normal.normalize()
        side = tangent.cross(normal)
        k = i / (len(path) - 1)
        r = radius * (1 + (taper - 1) * k) * (1 + 0.18 * noise.noise(p * 2.7))
        rings.append([bm.verts.new(p + (normal * math.cos(a) + side * math.sin(a)) * r)
                      for a in (2 * math.pi * j / sides for j in range(sides))])
    for a, b in zip(rings, rings[1:]):
        for j in range(sides):
            bm.faces.new((a[j], a[(j + 1) % sides], b[(j + 1) % sides], b[j]))
    for ring, flip in ((rings[0], True), (rings[-1], False)):
        bm.faces.new(list(reversed(ring)) if flip else ring)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return mesh_object(name, bm, mat, col, smooth=True)


def ellipsoid(name, x, y, z, rx, ry, rz, mat, col=SET, detail=3, lumps=0.0):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=detail, radius=1.0)
    for v in bm.verts:
        k = 1.0 + lumps * noise.noise(v.co * 2.1 + Vector((x, y, z)))
        v.co = Vector((v.co.x * rx, v.co.y * rz, v.co.z * ry)) * k
    obj = mesh_object(name, bm, mat, col, smooth=True)
    obj.location = at(x, y, z)
    return obj


def point_light(name, x, y, z, colour, energy, radius=0.2, reach=8.0, shadows=False, **props):
    data = bpy.data.lights.new(name, "POINT")
    data.color = colour
    data.energy = energy
    data.shadow_soft_size = radius
    data.use_custom_distance = True
    data.cutoff_distance = reach
    data.use_shadow = shadows
    data.refugee.volumetric = True
    obj = link(bpy.data.objects.new(name, data), SET)
    obj.location = at(x, y, z)
    for key, value in props.items():
        obj[f"rf_{key}"] = value
    return obj


# ====================================================================== plants from the cinematic
WANTED = ["Fern_A", "Fern_B", "Fern_C", "Broad_A", "Broad_B", "Broad_C", "Flower_A", "Flower_B", "Grass_A", "Grass_B",
          "Palm_A", "Palm_B", "Tree_A", "Tree_B", "Tree_C", "Tree_D", "Rock_A", "VinesRoof", "Planet"]
with bpy.data.libraries.load(CINE_BLEND, link=False) as (src, dst):
    dst.meshes = [m for m in WANTED if m in src.meshes]
LIBRARY = {m.name: m for m in dst.meshes}
missing = [m for m in WANTED if m not in LIBRARY]
# IntroCine.blend has since dropped some (the Planet, as of 2026-12-06): those come from this level's own last build instead
if missing and os.path.isfile(BLEND):
    # (read from a copy: Blender will not save over a file it has loaded data from)
    last_build = os.path.join(bpy.app.tempdir, "Level1_Verdant_last.blend")
    shutil.copyfile(BLEND, last_build)
    with bpy.data.libraries.load(last_build, link=False) as (src, dst):
        dst.meshes = [m for m in missing if m in src.meshes]
    LIBRARY.update({m.name: m for m in dst.meshes})
    for library in list(bpy.data.libraries):
        bpy.data.libraries.remove(library)
    missing = [m for m in WANTED if m not in LIBRARY]
assert not missing, f"not in {CINE_BLEND}: {missing}"
for image in bpy.data.images:          # any texture those meshes brought comes into the export
    source = bpy.path.abspath(image.filepath)
    if image.filepath and os.path.isfile(source) and not source.startswith(TEXTURES):
        target = os.path.join(TEXTURES, os.path.basename(source))
        shutil.copyfile(source, target)
        image.filepath = target


def place(kind, x, y, z=0.0, scale=1.0, turn=None, col=PLANTS, name=None, **props):
    """An instance of a library mesh with its base at spec (x, y, z)."""
    mesh = LIBRARY[kind]
    obj = bpy.data.objects.new(name or f"{kind}_inst", mesh)
    obj.location = at(x, y, z)
    obj.rotation_euler = (0, 0, random.uniform(0, 2 * math.pi) if turn is None else turn)
    obj.scale = (scale,) * 3
    low = min(v.co.z for v in mesh.vertices)
    if kind != "Planet":
        obj.location.z -= low * scale
    for key, value in props.items():
        obj[f"rf_{key}"] = value
    return link(obj, col)


# ====================================================================== the kit (LEVEL_STYLE.md)
import sys  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import level_kit as kit  # noqa: E402

kit.setup(at=at, mesh_object=mesh_object, tube=tube, ellipsoid=ellipsoid, place=place, collider=collider,
          materials=dict(DEEP=SOIL_DEEP, MOSS_WALK=MOSS_WALK, MOSS_BANK=MOSS_BANK, SOIL=SOIL, STONE=STONE, MOSS=MOSS, BARK=BARK, PEBBLE=PEBBLE, WATER=WATER),
          collections=dict(terrain=TERRAIN, set=SET, plants=PLANTS, backdrop=BACKDROP, foreground=FOREGROUND))


# ====================================================================== A1: Awakening Hollow
# Every collider is as it was; the art around it is the kit's: ground that rolls over at the front and runs back into a
# bank, a fallen trunk lying into the depth, streams winding away.

# The cliff behind the start (nowhere to go left): a rock mass rising behind, its face toward him steep.
kit.ledge_outcrop("start_cliff", -9.0, 0.0, 9.0, end0=("none", 0), end1=("cliff", 0.5), ledge="", bank_h=5.0, bottom=-18.0,
                  seed=11, dress=False)
kit.ground_run("start_floor", -6.0, 0.3, 0.0, end0=("none", 0), end1=("none", 0), collide=False, seed=12, dress=False)

# The shallow pool he wakes in (X 6): 0.3 m deep, fed by a brook from the back.
kit.ground_run("bank_left", 0.0, 4.2, 0.0, end0=("none", 0), end1=("round", 0.3), seed=13)
kit.stream_bed("pool_bed", 4.2, 8.0, -0.3, water_depth=0.24, z_far=9.0, bend=1.6, widen=1.2, seed=14, overlap=0.4)

# The long moss floor from the pool to the stream: one run of ground (the grate, the root step, the log and the arch
# stand on it); its colliders are the old pieces.
kit.ground_run("meadow", 8.0, 44.0, 0.0, end0=("round", 0.3), end1=("round", 0.35), collide=False, seed=15)
for name, x0, x1 in (("meadow_a", 8.0, 19.0), ("meadow_grate", 19.0, 21.0), ("meadow_b", 21.0, 34.0), ("arch_floor", 34.0, 40.0),
                     ("approach", 40.0, 44.0)):
    collider(name, x0, x1, -9.0, 0.0)

# The grate over the archive at X 20 (visual only here: it opens from below, later).
block("grate_frame_l", 19.0, 19.18, -0.1, 0.035, -1.0, 1.0, RUST, col=SET, bevel=0.02)
block("grate_frame_r", 20.82, 21.0, -0.1, 0.035, -1.0, 1.0, RUST, col=SET, bevel=0.02)
block("grate_frame_f", 19.0, 21.0, -0.1, 0.035, -1.12, -0.95, RUST, col=SET, bevel=0.02)
block("grate_glow", 19.18, 20.82, -0.12, -0.075, -0.9, 0.9, CYAN_SOFT, col=SET)
for i in range(7):
    x = 19.32 + i * 0.23
    block(f"grate_bar{i}", x, x + 0.07, -0.06, 0.025, -0.95, 0.95, RUST, col=SET, bevel=0.02)
point_light("grate_light", 20.0, 0.25, 0.0, linear(0x3FE0E8), 18.0, reach=4.0)

# Root step, 0.4 m (walked over): a big root breaking out of the ground, running from under the near lip back to a tree.
collider("root_step", 24.0, 25.2, 0.0, 0.4)
tube("root_step_body", [(25.9, -1.1, -2.7), (25.1, -0.15, -1.3), (24.6, -0.12, 0.0), (24.2, -0.05, 2.2), (23.4, 0.3, 5.0),
                        (22.8, 1.2, 8.0)], 0.52, BARK, col=TERRAIN, sides=14, taper=0.75)
ellipsoid("root_step_moss", 24.6, 0.38, -0.1, 0.5, 0.06, 0.9, MOSS, lumps=0.3)
tube("root_step_a", [(23.5, -0.3, -1.3), (24.1, 0.24, -1.05), (24.7, 0.27, -0.9), (25.6, -0.3, -1.4)], 0.16, BARK)
tube("root_step_b", [(23.8, -0.2, 2.6), (24.5, 0.25, 0.9), (25.3, 0.1, 1.4), (26.0, -0.3, 2.2)], 0.2, BARK)
kit.trunk("root_step_tree", 22.6, 9.0, 1.4, 16.0, diameter=1.6, lean=-0.8, seed=16)

# Fallen trunk, its top 1.5 m up at the walk line (climb up): it lies across the path and back into the depth, the near end
# broken off over the lip.
collider("log", 28.0, 29.4, 0.0, 1.5, ledge="both")
kit.fallen_trunk("log", 28.7, 1.5, diameter=1.9, z_near=-3.0, z_far=10.0, skew=0.18, rise=0.07, collide=False, seed=17)

# Root arch, X 34-40, 1.0 m clearance (crawl).
collider("arch", 34.0, 40.0, 1.0, 6.5)
for i in range(16):
    x = 34.5 + (i % 8) * 0.72 + random.uniform(-0.2, 0.2)
    z = 0.1 + (i // 8) * 1.2 + random.uniform(-0.3, 0.3)
    lean = random.uniform(-1.3, 1.3)
    tube(f"arch_trunk{i}", [(x, 1.5, z), (x + lean * 0.5, 2.9, z + random.uniform(-0.4, 0.4)), (x - lean * 0.3, 4.6, z),
                            (x + lean, 7.4, z + random.uniform(-0.3, 0.6))], random.uniform(0.3, 0.5), BARK, taper=0.6)
for i in range(9):
    ellipsoid(f"arch_knot{i}", 34.8 + i * 0.55, 1.85 + 0.35 * (i % 3), 0.35, 0.62, 0.55, 0.75, BARK, lumps=0.45)
for i in range(22):
    place(random.choice(["Fern_A", "Broad_A", "Broad_B", "Fern_C"]), random.uniform(34.2, 39.8), random.uniform(3.6, 6.2),
          random.uniform(-0.6, 0.6), random.uniform(0.45, 0.8))
for i, (z, r) in enumerate(((-0.95, 0.2), (-0.7, 0.26), (0.9, 0.3), (1.8, 0.34))):
    wob = 0.1 * i
    tube(f"arch_root{i}", [(33.7 - wob, -0.4, z + 0.4), (34.25, 0.9, z), (35.4, 1.28 + r * 0.4, z), (37.0 + wob, 1.2 + r * 0.6, z + 0.1),
                           (38.7, 1.3 + r * 0.4, z), (39.75, 0.9, z), (40.4 + wob, -0.4, z + 0.5)], r, BARK)
for i in range(9):
    x = 34.4 + i * 0.65
    tube(f"arch_hang{i}", [(x, 1.35, -0.85), (x + 0.1, 1.15, -0.9), (x + random.uniform(-0.1, 0.1), 1.02 + random.uniform(0, 0.08), -0.92)],
         0.025, BARK, sides=6, taper=0.3)
ellipsoid("arch_top_moss", 37.0, 1.6, -0.35, 2.9, 0.32, 0.6, MOSS, lumps=0.35)
# the arch is the foot of a great tree behind it
kit.trunk("arch_tree", 37.2, 6.5, 0.8, 20.0, diameter=2.6, lean=0.6, roots=7, seed=18)


def stream(name, x0, x1, seed):
    """A gap over a stream: the bed 1.4 m down, with stepping stones on the near (left) side only to wade back out."""
    kit.stepping_stone(f"{name}_step1", x0, x0 + 0.45, -0.47, seed=seed)
    kit.stepping_stone(f"{name}_step2", x0 + 0.45, x0 + 0.9, -0.94, seed=seed + 1)
    kit.stream_bed(f"{name}_bed", x0 + 0.9, x1, -1.4, water_depth=0.28, seed=seed + 2, overlap=1.3)
    for i in range(int((x1 - x0) * 2)):
        place("Rock_A", random.uniform(x0 + 0.9, x1 - 0.3), -1.42, random.uniform(0.6, 2.4), random.uniform(0.25, 0.5))


# 1.8 m gap (walk jump), then the stream widens: 4 m (long jump) after a 6.2 m flat run-up.
stream("stream_narrow", 44.0, 45.8, 20)
kit.ground_run("runup", 45.8, 52.0, 0.0, end0=("round", 0.35), end1=("round", 0.35), seed=23)
stream("stream_wide", 52.0, 56.0, 24)
# the jungle floor runs on under the shelf, so the shelf overhangs ground, not a void
kit.ground_run("shelf_foot", 56.0, 71.0, 0.0, end0=("round", 0.35), end1=("round", 0.35), collide=False, seed=27)
collider("shelf_foot", 56.0, 59.0, -9.0, 0.0)

# The 2.6 m rock shelf (standing jump), the vista and the first Rest Bloom. It is a promontory: behind it the ground falls
# away to the jungle below, so the view stays open.
kit.ledge_outcrop("shelf", 59.0, 71.0, 2.6, end0=("cliff", 0.25), end1=("cliff", 0.25), ledge="left", bank_z=4.0, bank_h=-1.6,
                  collide=False, bottom=-11.6, seed=28)
collider("shelf", 59.0, 71.0, -9.0, 2.6, ledge="left")

# The vine gap (a test of the swingable vines): past the bloom the shelf breaks off over a 10 m chasm, too far for any jump.
# A vine hangs over it from a great branch; caught from a running jump off the edge, it swings him out, and a leap off it
# near the top of the swing reaches the perch beyond. The vine is simulated in the game (RefugeeGame/src/gameplay/vine.rs):
# the `vine` marker is its anchor, its length and segment count are properties. Falling in is death.
VINE_X, VINE_TOP, VINE_LENGTH = 75.5, 10.4, 6.6
empty("vine1", "vine", VINE_X, VINE_TOP, length=VINE_LENGTH, segments=12)
tube("vine_branch", [(64.0, 13.4, 2.0), (70.0, 11.4, 0.5), (VINE_X, VINE_TOP + 0.25, 0.0), (81.0, 10.9, 0.3), (88.0, 13.0, 1.6)],
     0.34, BARK, col=TERRAIN, sides=12, taper=0.6)
ellipsoid("vine_knot", VINE_X, VINE_TOP + 0.2, 0.0, 0.32, 0.28, 0.32, BARK, lumps=0.3)
trigger("kill_vine_gap", "kill", 71.0, 81.0, -8.0, -4.0)
kit.ground_run("perch_foot", 81.0, 100.0, 0.0, end0=("round", 0.35), end1=("none", 0), collide=False, seed=29)
kit.ledge_outcrop("perch", 81.0, 100.0, 2.6, end0=("cliff", 0.25), end1=("none", 0), ledge="left", bank_z=4.0, bank_h=-1.6,
                  collide=False, bottom=-11.6, seed=30)
collider("perch", 81.0, 89.0, -9.0, 2.6, ledge="left")
collider("end_ground", 89.0, 97.0, -9.0, 2.6)
block("shelf_rim", 58.98, 59.25, 2.47, 2.585, -1.3, 3.2, GOLD, col=SET, bevel=0.02)

# The end of what is built: a wall of roots (A2 comes later).
collider("end_wall", 89.0, 91.0, -9.0, 14.0)
for i in range(9):
    x = 89.2 + random.uniform(0, 1.0)
    z = -1.0 + i * 0.35
    tube(f"end_root{i}", [(x + 0.8, 2.3, z), (x, 3.6 + i * 0.1, z), (x - 0.2 + random.uniform(-0.3, 0.3), 5.2, z + 0.2), (x + 0.9, 8.0, z + 0.4)],
         random.uniform(0.13, 0.26), BARK)

# behind every hollow and gap, dark earth
kit.underworld("underworld", -12.0, 104.0)

# standing trees in the near set (M1) the ground runs back to
for i, (x, z, h, d) in enumerate(((3.0, 10.0, 18.0, 1.8), (13.5, 11.0, 20.0, 2.2), (31.5, 12.0, 18.0, 1.7), (48.5, 9.5, 17.0, 1.9))):
    kit.trunk(f"set_tree{i}", x, z, 1.2, h, diameter=d, lean=random.uniform(-1, 1), seed=40 + i)

# foreground (F1/F2): big leaves along the bottom of the frame, vines into the top, two trunks passing close to the camera
# on plain stretches of path (never at a ledge, gap or prompt)
kit.fg_plants("fg_low", -6.0, 54.5, 0.0, seed=50)
kit.fg_plants("fg_low_shelf", 63.5, 70.2, 2.6, seed=51)
kit.fg_plants("fg_low_perch", 82.5, 90.0, 2.6, seed=57)
kit.fg_vines("fg_vines_a", 0.0, 26.0, 5.6, seed=52)
kit.fg_vines("fg_vines_b", 29.5, 56.0, 5.6, seed=53, density=0.8)
kit.fg_vines("fg_vines_c", 62.0, 70.0, 8.2, seed=54, density=0.7)
kit.fg_vines("fg_vines_d", 82.0, 90.0, 8.2, seed=58, density=0.7)
kit.fg_trunk("fg_trunk_a", 22.0, 0.0, z=-7.5, diameter=0.7, seed=55)      # slim: it crosses him in about a second (F2)
kit.fg_trunk("fg_trunk_b", 88.2, 2.6, z=-7.5, diameter=0.9, seed=56)


# ====================================================================== the arrival pod (X 5, behind him)
def pod():
    shell = ellipsoid("pod_shell", 4.6, 0.55, 2.3, 1.75, 1.15, 1.0, WHITE, detail=4)
    shell.rotation_euler = (0, math.radians(-14), math.radians(6))
    for i, k in enumerate((-0.75, 0.15, 1.0)):
        ring = [(4.6 + k + 0.0, 0.55 + math.sin(a) * 1.17 * math.sqrt(max(0, 1 - (k / 1.75) ** 2)) + k * 0.24,
                 2.3 - math.cos(a) * 1.02 * math.sqrt(max(0, 1 - (k / 1.75) ** 2))) for a in (math.radians(d) for d in range(-30, 211, 30))]
        tube(f"pod_band{i}", ring, 0.045, GOLD)
    # the crack, glowing, and the screen of the broken console
    tube("pod_crack", [(5.0, 1.62, 1.82), (5.22, 1.28, 1.42), (5.08, 0.98, 1.3), (5.38, 0.66, 1.3)], 0.022, CYAN, sides=6)
    block("pod_screen_rim", 5.45, 6.45, 0.62, 1.38, 1.17, 1.3, GOLD, col=SET, bevel=0.03)
    block("pod_screen", 5.52, 6.38, 0.69, 1.31, 1.14, 1.18, SCREEN, col=SET)

    def mark(name, x0, x1, y0, y1, flicker=True):
        obj = block(name, x0, x1, y0, y1, 1.125, 1.14, CYAN, col=SET)
        if flicker:
            obj["rf_type"] = "flicker"

    # the broken map: the lake, a glowing point far below it, and a door
    for i in range(7):
        mark(f"map_lake{i}", 5.6 + i * 0.07, 5.65 + i * 0.07, 1.12 + 0.025 * (i % 2), 1.135 + 0.025 * (i % 2))
    mark("map_point", 5.78, 5.85, 0.78, 0.85)
    for i in range(3):
        mark(f"map_trail{i}", 5.805, 5.822, 0.9 + i * 0.07, 0.935 + i * 0.07)
    mark("map_door_l", 6.13, 6.15, 0.95, 1.18)
    mark("map_door_r", 6.25, 6.27, 0.95, 1.18)
    mark("map_door_t", 6.13, 6.27, 1.17, 1.19)
    point_light("pod_light", 5.2, 1.3, 0.9, linear(0x3FE0E8), 30.0, reach=5.0, type="flicker")
    empty("steam", "steam", 4.4, 1.55, depth=0.2)


pod()
empty("shard_pod", "shard", 5.9, 1.0, id=1)
trigger("shard1_trigger", "shard_trigger", 7.6, 9.0, -0.5, 2.5, id=1)
ellipsoid("shard1_mesh", 0, 0, 0, 0.07, 0.15, 0.07, CYAN, detail=1)
bpy.data.objects["shard1_mesh"].location = at(5.9, 1.0, 1.0)
bpy.data.objects["shard1_mesh"]["rf_type"] = "shard_mesh"
bpy.data.objects["shard1_mesh"]["rf_id"] = 1
point_light("shard1_light", 5.9, 1.0, 0.9, linear(0x9FF4FF), 6.0, reach=3.0, type="shard_light", id=1)


# ====================================================================== Rest Bloom 1 (X 66)
def rest_bloom(number, x, y):
    key = f"bloom{number}"
    trigger(key, "rest_bloom", x - 0.7, x + 0.7, y, y + 2.0, id=number)
    tube(f"{key}_stem", [(x + 0.1, y - 0.2, 1.1), (x - 0.12, y + 0.5, 1.0), (x, y + 0.95, 0.85)], 0.1, BUD)
    for i, turn in enumerate((0.4, 2.5, 4.4)):
        place("Broad_B", x + math.cos(turn) * 0.35, y - 0.05, 1.0 + math.sin(turn) * 0.3, 0.35, turn=turn)
    for i in range(7):
        # each petal hinges at the flower's heart: built along +Z (Blender), the game opens it by tilting it out
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
        for v in bm.verts:
            v.co = Vector((v.co.x * 0.19, v.co.y * 0.05, v.co.z * 0.42 + 0.42))
        petal = mesh_object(f"{key}_petal{i}", bm, PETAL, SET, smooth=True)
        petal.location = at(x, y + 0.95, 0.85)
        petal.rotation_mode = "XYZ"
        petal.rotation_euler = (math.radians(12), 0, 2 * math.pi * i / 7)
        petal["rf_type"] = "bloom_petal"
        petal["rf_id"] = number
        petal["rf_spoke"] = 2 * math.pi * i / 7
    heart = ellipsoid(f"{key}_heart", x, y + 1.12, 0.85, 0.15, 0.2, 0.15, CYAN, detail=2)
    heart["rf_type"] = "bloom_heart"
    heart["rf_id"] = number
    point_light(f"{key}_light", x, y + 1.35, 0.4, linear(0x3FE0E8), 40.0, reach=6.0, type="bloom_light", id=number)


rest_bloom(1, 66.0, 2.6)


# ====================================================================== markers, camera zones, prompts
empty("level", "level", 0, 0, title="The Verdant Shelf", zone="Awakening Hollow", kill_plane=-70.0, fog=0.007, shadow_distance=45.0)
empty("spawn", "spawn", 6.0, -0.3, facing=1)
trigger("zone_vista1", "camera_zone", 61.0, 90.0, -2.0, 16.0, distance=24.0, offset_y=3.0, yaw=6.0, blend=2.0)
trigger("zone_arch", "camera_zone", 33.0, 41.0, -1.0, 3.0, distance=13.0, offset_y=1.1, blend=1.0)

trigger("prompt_walk", "prompt", 3.0, 9.0, -1.0, 2.0, text="walk", idle=3.0)
trigger("prompt_run", "prompt", 10.0, 20.0, -0.5, 2.0, text="run")
trigger("prompt_climb", "prompt", 26.4, 28.0, -0.5, 1.4, text="climb")
trigger("prompt_crawl", "prompt", 31.5, 34.0, -0.5, 2.0, text="crawl", when="standing")
trigger("prompt_stand", "prompt", 40.0, 43.0, -0.5, 2.0, text="stand", when="crawling")
trigger("prompt_walkjump", "prompt", 41.0, 44.0, -0.5, 2.0, text="walk_jump", when="standing")
trigger("prompt_longjump", "prompt", 46.2, 52.0, -0.5, 2.0, text="long_jump")
trigger("prompt_jump", "prompt", 56.0, 59.0, -0.5, 2.0, text="jump")


# ====================================================================== glow moths (X 10-22)
def moth(i, x, y, z):
    bm = bmesh.new()
    for s in (-1, 1):
        wing = [bm.verts.new(Vector(p)) for p in ((0, 0, 0), (s * 0.07, 0, 0.045), (s * 0.085, 0, 0.0), (s * 0.05, 0, -0.035))]
        bm.faces.new(wing if s > 0 else list(reversed(wing)))
        back = [bm.verts.new(v.co + Vector((0, 0.002, 0))) for v in wing]
        bm.faces.new(list(reversed(back)) if s > 0 else back)
    obj = mesh_object(f"moth{i}", bm, MOTH, SET)
    obj.location = at(x, y, z)
    obj["rf_type"] = "moth"


for i in range(26):
    moth(i, random.uniform(10.5, 22.0), random.uniform(0.15, 1.5), random.uniform(-0.8, 1.4))


# ====================================================================== planting
# Planting goes onto the terrain as built: each plant is dropped onto the ground under it.
bpy.context.view_layer.update()


def on_ground(kind, x, z, scale, sink=0.03, **kw):
    y = kit.surface(x, z)
    if y is not None:
        place(kind, x, y - sink, z, scale, **kw)


def scatter(kinds, count, x0, x1, z0, z1, s0, s1):
    for _ in range(count):
        on_ground(random.choice(kinds), random.uniform(x0, x1), random.uniform(z0, z1), random.uniform(s0, s1))


FLOORS = [(0.2, 4.0), (8.2, 18.8), (21.2, 23.5), (25.8, 27.6), (29.8, 33.4), (40.6, 43.7), (46.1, 51.6), (56.3, 58.6), (59.4, 75.0)]
for x0, x1 in FLOORS:
    length = x1 - x0
    scatter(["Grass_A", "Grass_B"], int(length * 5), x0, x1, 0.55, 3.0, 0.5, 1.0)
    scatter(["Grass_A", "Grass_B"], int(length * 1.2), x0, x1, -1.2, -0.85, 0.3, 0.55)
    scatter(["Flower_A", "Flower_B"], int(length * 0.45), x0, x1, 0.8, 2.6, 0.6, 1.0)
    scatter(["Fern_A", "Fern_B", "Fern_C"], int(length * 0.8), x0, x1, 1.8, 3.1, 0.55, 1.0)

# the bank behind the path: big leaves, ferns and grass on its slope and crest
x = -3.0
while x < 84.0:
    on_ground(random.choice(["Broad_A", "Broad_B", "Broad_C"]), x + random.uniform(-0.6, 0.6), random.uniform(3.4, 4.6), random.uniform(0.7, 1.2))
    on_ground(random.choice(["Fern_A", "Fern_B", "Fern_C"]), x + 1.1, random.uniform(3.0, 4.0), random.uniform(0.9, 1.5))
    on_ground(random.choice(["Broad_A", "Broad_C", "Fern_B", "Broad_B"]), x + random.uniform(-1, 1), random.uniform(5.5, 8.0), random.uniform(1.0, 1.7))
    scatter(["Grass_A", "Grass_B"], 4, x - 1, x + 1, 4.0, 8.5, 0.7, 1.2)
    x += 2.1

# trees: gaps are left so the sky and the far shelf show; none behind the vista
for x, z, kind, s in ((-4, 6, "Tree_A", 1.1), (2, 8.5, "Tree_C", 1.0), (9, 11, "Palm_A", 0.9), (14.5, 6.5, "Tree_B", 0.85),
                      (23, 9, "Tree_D", 1.0), (30.5, 6.0, "Palm_B", 1.0), (36.5, 5.0, "Tree_A", 1.15), (43, 10, "Tree_C", 1.1),
                      (49, 7, "Palm_A", 1.0), (55, 12, "Tree_B", 1.0), (79, 6, "Tree_D", 1.1), (84, 10, "Tree_A", 1.2)):
    y = kit.surface(x, z)
    place(kind, x, (y if y is not None else -0.5) - 0.2, z, s)
for x in range(-8, 56, 7):
    place(random.choice(["Tree_A", "Tree_B", "Tree_C", "Tree_D"]), x + random.uniform(-2, 2), -3.0, random.uniform(14, 24), random.uniform(0.8, 1.2))

# the ground between the bank and the far jungle (M2): it falls away in soft mossy swells, so the bank is not a wall
for i, x in enumerate(range(-12, 64, 9)):
    ellipsoid(f"swell{i}", x + random.uniform(-2, 2), -3.2, random.uniform(15, 20), random.uniform(6, 9), 3.0, 4.0, SOIL, col=SET, lumps=0.4)
    ellipsoid(f"swell{i}_moss", x + random.uniform(-2, 2), -0.6, random.uniform(15, 20), random.uniform(5, 7), 0.6, 3.5, MOSS, col=SET, lumps=0.4)

# vines hanging into the top of the frame
for x in (3, 12, 19, 27, 45, 52):
    place("VinesRoof", x, 4.9, random.uniform(1.8, 3.2), 0.7)


# ====================================================================== far midground and backdrop
def canopy_clump(i, x, y, z, r):
    ellipsoid(f"far_canopy{i}", x, y, z, r * 1.25, r * 0.62, r, CANOPY[i % 3], col=BACKDROP, detail=2, lumps=0.45)


# the jungle below the shelf, dropping away and running to the horizon
n = 0
for depth, drop, size, step in ((26, -3.8, 3.4, 3.6), (42, -5.2, 4.6, 5.0), (68, -7.6, 6.5, 7.5), (115, -11.5, 10.0, 12.0),
                                (200, -18.0, 17.0, 20.0), (360, -29.0, 30.0, 36.0)):
    x = -depth - 40
    while x < depth + 130:
        canopy_clump(n, x + random.uniform(-2, 2), drop + random.uniform(-2.0, 1.2), depth + random.uniform(-depth * 0.1, depth * 0.1),
                     size * random.uniform(0.8, 1.25))
        x += step
        n += 1
block("far_floor", -900, 1000, -90, -75, 10, 900, CANOPY[0], col=BACKDROP)


def floating_island(i, x, y, z, r):
    ellipsoid(f"island{i}", x, y, z, r, r * 0.55, r * 0.8, ISLAND, col=BACKDROP, detail=3, lumps=0.55)
    ellipsoid(f"island{i}_keel", x, y - r * 0.55, z, r * 0.45, r * 0.8, r * 0.4, ISLAND, col=BACKDROP, detail=3, lumps=0.7)
    ellipsoid(f"island{i}_top", x, y + r * 0.42, z, r * 0.85, r * 0.2, r * 0.7, CANOPY[1], col=BACKDROP, detail=3, lumps=0.4)
    block(f"island{i}_falls", x - r * 0.45, x - r * 0.42, y - r * 1.7, y + r * 0.2, z - r * 0.82, z - r * 0.8, FALLS, col=BACKDROP)


for i, (x, y, z, r) in enumerate(((20, 62, 420, 26), (190, 88, 520, 34), (-90, 40, 600, 22), (300, 45, 700, 40))):
    floating_island(i, x, y, z, r)

# the white spire with its gold ring, on the horizon
SX, SZ = 150.0, 560.0
tube("spire_shaft", [(SX, -75, SZ), (SX, 30, SZ), (SX, 110, SZ), (SX, 175, SZ)], 7.0, SPIRE, col=BACKDROP, sides=16, taper=0.12)
tube("spire_ring", [(SX + math.cos(a) * 22, 112 + math.sin(a) * 5, SZ + math.sin(a) * 22) for a in (math.radians(d) for d in range(0, 361, 24))],
     1.8, GOLD, col=BACKDROP, sides=8)

planet = place("Planet", -420.0, 330.0, 1600.0, 0.32, turn=0.0, col=BACKDROP, name="planet")
planet.rotation_euler = (math.radians(14), math.radians(-18), 0)
planet["rf_noshadow"] = True




def ribbon(name, points, half, mat, col=BACKDROP):
    bm = bmesh.new()
    rows = [(bm.verts.new(at(x, y - half(i), z)), bm.verts.new(at(x, y + half(i), z))) for i, (x, y, z) in enumerate(points)]
    for a, b in zip(rows, rows[1:]):
        bm.faces.new((a[0], b[0], b[1], a[1]))
    obj = mesh_object(name, bm, mat, col)
    obj["rf_noshadow"] = True
    return obj


# the pale ring: two thin bands arching over the sky
for k, (radius, width) in enumerate(((1500.0, 7.0), (1535.0, 2.5))):
    arc = [(250 + math.cos(a) * radius, -1080 + math.sin(a) * radius * 0.98 + math.cos(a) * 130, 2100.0)
           for a in (math.radians(d) for d in range(40, 141, 2))]
    ribbon(f"sky_ring{k}", arc, lambda i, w=width: w, FAR_RING)

# ridges on the horizon, the further one paler
for k, (z, base, height) in enumerate(((620.0, -45.0, 38.0), (1150.0, -50.0, 80.0))):
    line = [(x, base + height * (0.55 + 0.9 * noise.noise(Vector((x * 0.006, k * 7.3, 0.0))) + 0.25 * noise.noise(Vector((x * 0.025, k, 1.0)))), z)
            for x in range(-1100, 1300, 18)]
    bm = bmesh.new()
    rows = [(bm.verts.new(at(x, -120.0, d)), bm.verts.new(at(x, y, d))) for x, y, d in line]
    for a, b in zip(rows, rows[1:]):
        bm.faces.new((a[0], b[0], b[1], a[1]))
    mesh_object(f"ridge{k}", bm, RIDGE[k], BACKDROP)["rf_noshadow"] = True


# ====================================================================== lights, camera, sky, post
# a soft fill from the camera's side: the dawn sun is behind the scene, and what faces the player must still read
fill = bpy.data.lights.new("fill_sun", "SUN")
fill.color = linear(0xBFD6EC)
fill.energy = float(os.environ.get("LV_FILL", 1.1))     # a cool fill from the camera's side: the camera faces the dawn, so it keeps the platforms' fronts readable
fill.use_shadow = False
fill.refugee.volumetric = False
fill_obj = link(bpy.data.objects.new("fill_sun", fill), SET)
fill_obj.rotation_euler = (math.radians(52), 0, math.radians(18))

cam = bpy.data.cameras.new("PreviewCamera")
cam.sensor_fit = "VERTICAL"
cam.angle_y = math.radians(35)
cam.clip_start, cam.clip_end = 0.3, 3000.0
cam_obj = link(bpy.data.objects.new("PreviewCamera", cam), SET)
cam_obj.location = at(8.0, 1.5, -16.0)
cam_obj.rotation_euler = (math.radians(90), 0, 0)
scene.camera = cam_obj

sky = scene.refugee_sky
sky.on = True
sky.latitude = 65.0               # far north in midsummer: the dawn suns rise ahead and to the right of the camera
sky.day = 93
sky.time = 2.45
sky.sun_intensity = 9.0
sky.ambient = float(os.environ.get("LV_AMB", 1.25))
sky.aerosol = 2.2
sky.alien = 0.18
sky.alien_hue = 172.0
sky.exposure_bias = float(os.environ.get("LV_EXP", 0.5))
sky.second_sun = "blue_giant"
sky.second_sun_longitude = -9.0
sky.second_sun_latitude = 7.0
sky.moon = "none"
sky.cumulus = 0.22
sky.cirrus = 0.35
sky.cloud_shadows = False
sky.cloud_motion_scale = 1.0

post = scene.refugee
post.volumetrics = True
post.taa_on = True
post.taa_sharpen = 0.35
post.bloom_on = True
post.bloom_threshold = 1.6
post.bloom_knee = 0.5
post.bloom_intensity = 0.45
post.motion_on = False
post.ssr_on = True                # the water (and wet stones) mirror what is on screen
post.ssr_intensity = 1.0
post.ssr_max_distance = 80.0
post.ssr_thickness = 0.6
post.ssr_steps = 64
post.gi_on = False
post.dof_on = False
scene.view_settings.view_transform = "AgX"
# The film grade of the menu and the opening: cool, deep shadows, warm highlights, firmer contrast, darker corners.
post.grade_on = True
post.grade_saturation = float(os.environ.get("LV_SAT", 1.25))
post.grade_contrast = float(os.environ.get("LV_CON", 1.1))
post.grade_shadows = (0.84, 0.93, 1.04)
post.grade_highlights = (1.08, 1.0, 0.88)
post.grade_vignette = float(os.environ.get("LV_VIG", 0.45))


# ====================================================================== save and export
bpy.context.view_layer.update()
bpy.ops.wm.save_as_mainfile(filepath=BLEND)

from refugee_xport import collect_scene  # noqa: E402  (the add-on is enabled above)

export = collect_scene.collect_scene(bpy.context, EXPORT)
for name, data in export.files.items():
    path = os.path.join(EXPORT, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as out:
        out.write(data)
triangles = sum(len(p.vertices) - 2 for o in scene.objects if o.type == "MESH" for p in o.data.polygons)
print("LEVEL1 warnings:", export.warnings[:12])
print(f"LEVEL1 nodes {export.node_count} meshes {export.mesh_count} instanced triangles {triangles}")
