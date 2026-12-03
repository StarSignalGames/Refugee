"""Builds the "Nano Engine" logo intro, saves it as scenes/NanoEngine.blend and exports it for the engine.

It starts from scenes/Intro3.blend for that intro's techniques (geometry-node titles with outline trace, reveal wipe and glitch,
HUD rings, particles, bevel curves that draw themselves on, keyed emission, TAA, bloom and motion blur) and adds a rigid-body
drop: the logo's letters fall to the ground, are pulled into place, and the camera climbs to look down on them.

The physics is simulated here and baked to ordinary keyframes (the engine plays keyframes, not physics).

Run inside Blender with the Refugee Exporter enabled:  exec(open(this).read())   (or: blender -b --python this)
It follows the studio intro in the game, so it has no "presents" card of its own: it opens straight on the fall.
The scene is cut to its music (assets/Music/Logos/nanoengine.mp3): it is as long as the song, the story beats sit on the song's
hits (see the times below), and the glow, bloom, flashes and camera follow its loudness and accents.
Seconds: 0-2 the quiet swell (the emblem falls), 1.96 impact, 2.5-5.2 the letters land, 5.2-6.4 accents, 7.5-10.5 pulled into
place as the camera climbs, 10.48 the big hit (the logo locks), 13.1-14.4 the tagline on the second swell, 17.2 on fading out.
"""

import math
import os
import random
import shutil

import aud
import bmesh
import bpy
import numpy
from mathutils import Euler, Matrix, Quaternion, Vector

ROOT = "/home/awells/Documents/StarSignal/Refugee"
if "__file__" in globals() and os.path.isfile(globals()["__file__"]):
    ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(ROOT, "scenes", "Intro3.blend")
BLEND = os.path.join(ROOT, "scenes", "NanoEngine.blend")
EXPORT = os.path.join(ROOT, "RefugeeGame", "assets", "scenes", "NanoEngine")
FONTS = os.path.join(ROOT, "RefugeeSceneTest", "assets", "intro3", "fonts")

MUSIC = os.path.join(ROOT, "RefugeeGame", "assets", "Music", "Logos", "nanoengine.mp3")
FPS = 24


def at(seconds):
    """The frame that shows at this time in the song."""
    return int(round(seconds * FPS)) + 1


def loudness():
    """The song's loudness for each frame (0 to 1, quick to rise and slower to fall), one entry per frame of its length."""
    sound = aud.Sound(MUSIC)
    rate = sound.specs[0]
    samples = numpy.array(sound.data()).mean(axis=1)
    count = int(math.ceil(len(samples) / rate * FPS))
    rms = [float(numpy.sqrt(numpy.mean(samples[int(i * rate / FPS):int((i + 1) * rate / FPS)] ** 2))) for i in range(count)]
    top = float(numpy.percentile(rms, 95))
    out, last = [], 0.0
    for value in rms:
        last = max(min(value / top, 1.0), last * 0.8)
        out.append(last)
    return out


LOUD = loudness()
END = len(LOUD)

# The song's hits.
IMPACT = at(1.96)    # the music kicks in: the emblem lands
LETTERS = [at(t) for t in (2.55, 2.98, 3.46, 3.90, 4.23, 4.40, 4.55, 4.75, 4.97, 5.20)]  # NANO, then ENGINE
KICKS = [at(t) for t in (5.20, 5.53, 5.87)]
LOCK = at(10.48)     # the big hit: the logo locks together
SWELL = at(14.37)    # the second swell's peak
ACCENTS = [(IMPACT, 1.0), (at(4.23), 0.35)] + [(k, 0.7) for k in KICKS] + [(at(6.44), 0.5), (LOCK, 1.0), (at(13.87), 0.3), (SWELL, 0.6)]

FALL = 1             # first frame of the drop
SNAP_LEN = 58
SNAP = LOCK - 14 - SNAP_LEN   # the letters start being pulled into place (the last arrives on the hit)
CLIMB = (SNAP - 2, LOCK)      # the camera rises to the top view
GRAVITY = 9.81


def loud(frame):
    return LOUD[min(max(frame, 1), END) - 1]


def accent(frame):
    """A flash on each of the song's hits, dying away over a few frames."""
    return min(sum(weight * math.exp(-(frame - hit) / 4.0) for hit, weight in ACCENTS if 0 <= frame - hit < 24), 1.2)


def ramp(table, frame):
    """The value at `frame` of the straight lines through (frame, value) points."""
    if frame <= table[0][0]:
        return table[0][1]
    for (a, x), (b, y) in zip(table, table[1:]):
        if frame <= b:
            return x + (y - x) * (frame - a) / (b - a)
    return table[-1][1]


random.seed(7)

bpy.ops.wm.open_mainfile(filepath=BASE)
scene = bpy.context.scene
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
for collection in (bpy.data.meshes, bpy.data.curves, bpy.data.lights, bpy.data.cameras, bpy.data.actions):
    for block in list(collection):
        collection.remove(block)
if hasattr(scene, "compositing_node_group"):
    scene.compositing_node_group = None  # Intro3's compositor is timed to Intro3
scene.timeline_markers.clear()
scene.name = "NanoEngine"
scene.frame_start, scene.frame_end = 1, END
scene.render.fps = 24
scene.frame_set(1)

# ---------------------------------------------------------------- fonts and materials
fonts = {}
for key, file in (("Audiowide Regular", "Audiowide-Regular.ttf"), ("Orbitron Regular", "Orbitron.ttf")):
    font = bpy.data.fonts[key]
    font.filepath = os.path.join(FONTS, file)
    if font.packed_file is None:
        font.pack()
    fonts[key] = font

for material in bpy.data.materials:
    if material.node_tree:
        material.node_tree.animation_data_clear()


def emission(name, color, strength):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    node = tree.nodes.new("ShaderNodeEmission")
    node.inputs["Color"].default_value = (*color, 1.0)
    node.inputs["Strength"].default_value = strength
    tree.links.new(node.outputs[0], out.inputs[0])
    return material


def surface(name, base, metallic, roughness, glow=(0, 0, 0), strength=0.0):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    node = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    node.inputs["Base Color"].default_value = (*base, 1.0)
    node.inputs["Metallic"].default_value = metallic
    node.inputs["Roughness"].default_value = roughness
    node.inputs["Emission Color"].default_value = (*glow, 1.0)
    node.inputs["Emission Strength"].default_value = strength
    return material


def key_strength(material, keys):
    node = next(n for n in material.node_tree.nodes if n.type in ("EMISSION", "BSDF_PRINCIPLED"))
    socket = node.inputs["Strength" if node.type == "EMISSION" else "Emission Strength"]
    for frame, value in keys:
        socket.default_value = value
        socket.keyframe_insert("default_value", frame=frame)


M_edge = bpy.data.materials["Txt_Edge"]
M_hatch = bpy.data.materials["Hatch"]
M_panel = bpy.data.materials["PanelGlass"]
M_scan = bpy.data.materials["ScanBar"]
M_core = bpy.data.materials["Star_Core"]
for material, strength in ((M_core, 4.0), (M_scan, 3.0)):  # Intro3 keyed these; give them a fixed strength
    next(n for n in material.node_tree.nodes if n.type == "EMISSION").inputs["Strength"].default_value = strength
M_face = surface("Nano_Face", (0.16, 0.24, 0.40), 0.45, 0.42, (0.08, 0.30, 0.9), 0.10)
M_trim = emission("Nano_Edge", (0.06, 0.45, 1.0), 3.0)
M_emblem = surface("Nano_Emblem", (0.07, 0.13, 0.28), 0.6, 0.38, (0.05, 0.25, 0.9), 0.12)
M_floor = surface("Nano_Floor", (0.004, 0.006, 0.012), 0.2, 0.32)
M_grid = emission("Nano_Grid", (0.03, 0.22, 0.7), 0.25)
M_shard = surface("Nano_Shard", (0.2, 0.4, 0.7), 0.6, 0.3, (0.1, 0.5, 1.0), 1.6)
M_wave = emission("Nano_Wave", (0.35, 0.75, 1.0), 5.0)


# ---------------------------------------------------------------- helpers
def link(obj, parent=None):
    scene.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def empty(name, loc=(0, 0, 0)):
    obj = bpy.data.objects.new(name, None)
    obj.location = loc
    return link(obj)


def shown(obj, first, last=END):
    """Rendered from frame `first` to `last` (the exporter turns hide_render into a scale track)."""
    keys = [(1, first > 1)]
    if first > 1:
        keys.append((first, False))
    if last < END:
        keys.append((last + 1, True))
    for frame, hidden in keys:
        obj.hide_render = hidden
        obj.keyframe_insert("hide_render", frame=frame)
        obj.hide_viewport = hidden
        obj.keyframe_insert("hide_viewport", frame=frame)


def keys(obj, path, pairs):
    for frame, value in pairs:
        setattr(obj, path, value)
        obj.keyframe_insert(path, frame=frame)


def mesh_object(name, verts, faces, material, loc=(0, 0, 0), parent=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    return link(obj, parent)


def curve(name, splines, depth, material, loc=(0, 0, 0), parent=None, cyclic=False):
    data = bpy.data.curves.new(name, "CURVE")
    data.dimensions = "3D"
    data.bevel_depth = depth
    data.bevel_resolution = 1
    for points in splines:
        spline = data.splines.new("POLY")
        spline.points.add(len(points) - 1)
        for point, co in zip(spline.points, points):
            point.co = (*co, 1.0)
        spline.use_cyclic_u = cyclic
    data.materials.append(material)
    obj = bpy.data.objects.new(name, data)
    obj.location = loc
    return link(obj, parent)


def arc(radius, a0, a1, steps=64, z=0.0):
    return [(radius * math.cos(a0 + (a1 - a0) * i / steps), radius * math.sin(a0 + (a1 - a0) * i / steps), z) for i in range(steps + 1)]


def draw_on(obj, first, last, start=0.0):
    for frame, value in ((first, start), (last, 1.0)):
        obj.data.bevel_factor_end = value
        obj.data.keyframe_insert("bevel_factor_end", frame=frame)


def title(name, group, text, size, spacing, depth, thick, seed, loc, parent=None, material_font=None):
    """One of Intro3's geometry-node titles with its own inputs."""
    obj = bpy.data.objects.new(name, bpy.data.meshes.new(name))
    obj.location = loc
    link(obj, parent)
    modifier = obj.modifiers.new("GN", "NODES")
    modifier.node_group = bpy.data.node_groups[group]
    values = {0: text, 2: size, 3: spacing, 4: depth, 5: 0.0, 6: 0.0, 7: 0.0, 8: seed, 9: thick}
    for index, value in values.items():
        getattr(modifier.properties.inputs, f"Socket_{index}").value = value
    return obj


REVEAL, OUTLINE, GLITCH = 5, 6, 7


def key_input(obj, index, pairs):
    modifier = obj.modifiers["GN"]
    for frame, value in pairs:
        getattr(modifier.properties.inputs, f"Socket_{index}").value = float(value)
        obj.keyframe_insert(f'modifiers["GN"].properties.inputs.Socket_{index}.value', frame=frame)


def gn_object(name, group, values, loc=(0, 0, 0), parent=None):
    obj = bpy.data.objects.new(name, bpy.data.meshes.new(name))
    obj.location = loc
    link(obj, parent)
    modifier = obj.modifiers.new("GN", "NODES")
    modifier.node_group = bpy.data.node_groups[group]
    for index, value in values.items():
        getattr(modifier.properties.inputs, f"Socket_{index}").value = value
    return obj


def hexagon(radius, z=0.0, turn=math.pi / 6):
    return [(radius * math.cos(turn + i * math.pi / 3), radius * math.sin(turn + i * math.pi / 3), z) for i in range(6)]


def diamond(name, radius, thickness, material, parent, loc=(0, 0, 0)):
    top, bottom = (0, 0, thickness), (0, 0, -thickness)
    ring = hexagon(radius)
    verts = ring + [top, bottom]
    faces = [(i, (i + 1) % 6, 6) for i in range(6)] + [((i + 1) % 6, i, 7) for i in range(6)]
    return mesh_object(name, verts, faces, material, loc, parent)


# ================================================================ 2. the logo: solid letters with glowing trim
def letter_mesh(name, char, font, size, depth, trim):
    """One extruded glyph, centred on its own middle, with a glowing tube around its top outline (material slot 1)."""
    data = bpy.data.curves.new(name, "FONT")
    data.body, data.font, data.size, data.extrude = char, font, size, depth / 2
    data.align_x, data.align_y = "CENTER", "BOTTOM_BASELINE"
    data.resolution_u = 6
    temp = bpy.data.objects.new(name + "_tmp", data)
    scene.collection.objects.link(temp)
    mesh = bpy.data.meshes.new_from_object(temp.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(temp, do_unlink=True)
    bpy.data.curves.remove(data)

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    bm.normal_update()
    top = depth / 2
    outline = []
    for edge in bm.edges:
        on_top = all(abs(v.co.z - top) < 1e-4 for v in edge.verts)
        if on_top and sum(1 for f in edge.link_faces if f.normal.z > 0.9) == 1:
            outline.append((edge.verts[0].co.copy(), edge.verts[1].co.copy()))
    for face in bm.faces:
        face.material_index = 0
    # The trim: a small square tube along every outline edge.
    for a, b in outline:
        along = (b - a)
        if along.length < 1e-4:
            continue
        along.normalize()
        side = along.cross(Vector((0, 0, 1))).normalized() * trim
        up = Vector((0, 0, trim))
        a2, b2 = a - along * trim * 0.6, b + along * trim * 0.6
        ring_a = [bm.verts.new(a2 + o) for o in (side, up, -side, -up)]
        ring_b = [bm.verts.new(b2 + o) for o in (side, up, -side, -up)]
        tube = [bm.faces.new((ring_a[i], ring_a[(i + 1) % 4], ring_b[(i + 1) % 4], ring_b[i])) for i in range(4)]
        tube += [bm.faces.new(ring_a), bm.faces.new(list(reversed(ring_b)))]
        for face in tube:
            face.material_index = 1
        bmesh.ops.recalc_face_normals(bm, faces=tube)  # outward, or the engine culls them
    bm.normal_update()
    lo = Vector((min(v.co.x for v in bm.verts), min(v.co.y for v in bm.verts), min(v.co.z for v in bm.verts)))
    hi = Vector((max(v.co.x for v in bm.verts), max(v.co.y for v in bm.verts), max(v.co.z for v in bm.verts)))
    centre = (lo + hi) / 2
    for v in bm.verts:
        v.co -= centre
    bm.to_mesh(mesh)
    bm.free()
    mesh.name = name
    mesh.materials.clear()
    mesh.materials.append(M_face)
    mesh.materials.append(M_trim)
    return mesh, hi - lo


def word_of_letters(text, prefix, font, size, depth, trim, gap, y):
    """The letters of a word as separate objects, laid out centred at height y on the ground. Returns [(object, home, size)]."""
    built = [letter_mesh(f"{prefix}{i}_{c}", c, font, size, depth, trim) for i, c in enumerate(text)]
    total = sum(extent.x for _, extent in built) + gap * (len(built) - 1)
    x = -total / 2
    out = []
    for mesh, extent in built:
        obj = link(bpy.data.objects.new(mesh.name, mesh))
        home = Vector((x + extent.x / 2, y, depth / 2 + 0.01))
        x += extent.x + gap
        out.append((obj, home, extent))
    return out


nano = word_of_letters("NANO", "Logo_Nano", fonts["Audiowide Regular"], 2.55, 0.5, 0.034, 0.22, 0.25)
engine = word_of_letters("ENGINE", "Logo_Engine", fonts["Audiowide Regular"], 1.12, 0.34, 0.022, 0.30, -1.75)


def emblem_mesh():
    """The mark: a hexagonal ring around a nucleus with three atoms."""
    bm = bmesh.new()

    def prism(points, z0, z1, material):
        low = [bm.verts.new((x, y, z0)) for x, y in points]
        high = [bm.verts.new((x, y, z1)) for x, y in points]
        n = len(points)
        faces = [bm.faces.new(high), bm.faces.new(list(reversed(low)))]
        faces += [bm.faces.new((low[i], low[(i + 1) % n], high[(i + 1) % n], high[i])) for i in range(n)]
        for face in faces:
            face.material_index = material

    outer = [(x, y) for x, y, _ in hexagon(1.0)]
    inner = [(x, y) for x, y, _ in hexagon(0.74)]
    for i in range(6):
        j = (i + 1) % 6
        prism([outer[i], outer[j], inner[j], inner[i]], -0.2, 0.2, 0)
    for radius, z, thick in ((1.0, 0.205, 0.022), (0.74, 0.205, 0.016)):
        ring = [(x, y) for x, y, _ in hexagon(radius)]
        small = [(x, y) for x, y, _ in hexagon(radius - thick * 2)]
        for i in range(6):
            j = (i + 1) % 6
            prism([ring[i], ring[j], small[j], small[i]], z, z + 0.02, 1)
    prism([(x, y) for x, y, _ in hexagon(0.24, turn=0)], -0.2, 0.24, 1)
    for k in range(3):
        angle = math.pi / 2 + k * 2 * math.pi / 3
        cx, cy = 0.5 * math.cos(angle), 0.5 * math.sin(angle)
        prism([(cx + x, cy + y) for x, y, _ in hexagon(0.13, turn=0)], -0.15, 0.2, 1)
        side = Vector((-math.sin(angle), math.cos(angle))) * 0.03
        d = Vector((math.cos(angle), math.sin(angle)))
        a, b = d * 0.2, d * 0.45
        prism([tuple(a - side), tuple(b - side), tuple(b + side), tuple(a + side)], -0.05, 0.12, 1)
    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Logo_Emblem")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(M_emblem)
    mesh.materials.append(M_trim)
    return mesh


emblem = link(bpy.data.objects.new("Logo_Emblem", emblem_mesh()))
pieces = [(emblem, Vector((0, 2.55, 0.21)), Vector((2.0, 2.0, 0.4)))] + nano + engine

# ---------------------------------------------------------------- the ground
GROUND_FROM = FALL
floor = mesh_object("Ground", [(-40, -30, 0), (40, -30, 0), (40, 30, 0), (-40, 30, 0)], [(0, 1, 2, 3)], M_floor)
shown(floor, GROUND_FROM)


def grid_mesh(name, step, half, width, material, z):
    verts, faces = [], []
    count = int(half / step)
    for i in range(-count, count + 1):
        for horizontal in (False, True):
            a, w = i * step, width * (2.0 if i % 4 == 0 else 1.0)
            quad = [(a - w, -half), (a + w, -half), (a + w, half), (a - w, half)]
            if horizontal:
                quad = [(y, x) for x, y in reversed(quad)]
            base = len(verts)
            verts += [(x, y, z + (0.0005 if horizontal else 0.0)) for x, y in quad]
            faces.append(tuple(range(base, base + 4)))
    return mesh_object(name, verts, faces, material)


grid = grid_mesh("Ground_Grid", 1.5, 24.0, 0.006, M_grid, 0.004)
shown(grid, GROUND_FROM)

# ---------------------------------------------------------------- physics: the drop, simulated then baked
bpy.context.view_layer.update()


def context_for(active, selected):
    """Operator context: right after a file is opened from a script, Blender's own context has no window or active object."""
    window = bpy.context.window or bpy.context.window_manager.windows[0] if bpy.context.window_manager.windows else None
    extra = {"window": window} if window else {}
    return bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0], active_object=active, object=active,
                                     selected_objects=selected, selected_editable_objects=selected, **extra)


if scene.rigidbody_world is None:
    with context_for(None, []):
        bpy.ops.rigidbody.world_add()
world = scene.rigidbody_world
world.substeps_per_frame = 12
world.solver_iterations = 30
world.point_cache.frame_start = 1
world.point_cache.frame_end = END


def rigid(obj, passive=False, shape="CONVEX_HULL", mass=1.0, friction=0.7, bounce=0.2):
    with context_for(obj, [obj]):
        bpy.ops.rigidbody.object_add(type="PASSIVE" if passive else "ACTIVE")
    body = obj.rigid_body
    body.collision_shape = shape
    body.friction, body.restitution = friction, bounce
    body.use_margin, body.collision_margin = True, 0.002
    if not passive:
        body.mass = mass
        body.linear_damping, body.angular_damping = 0.05, 0.12
    return body


box = [(x, y, z) for x in (-40, 40) for y in (-30, 30) for z in (-1.0, 0.0)]
collider = mesh_object("Ground_Collider", box, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], M_floor)
rigid(collider, passive=True, shape="BOX", friction=0.8, bounce=0.3)


def thrown(obj, release, start, start_rot, velocity, spin, mass, bounce=0.28):
    """Holds a body on a keyed path for two frames, then lets the simulation have it with that velocity and spin."""
    body = rigid(obj, mass=mass, bounce=bounce)
    obj.rotation_mode = "XYZ"
    dt = 1.0 / scene.render.fps
    for frame, step in ((1, -2), (release - 2, -2), (release - 1, -1), (release, 0)):
        obj.location = Vector(start) + Vector(velocity) * (step * dt)
        obj.rotation_euler = Euler(tuple(Vector(start_rot) + Vector(spin) * (step * dt)))
        obj.keyframe_insert("location", frame=frame)
        obj.keyframe_insert("rotation_euler", frame=frame)
    body.kinematic = True
    body.keyframe_insert("kinematic", frame=1)
    body.keyframe_insert("kinematic", frame=release)
    body.kinematic = False
    body.keyframe_insert("kinematic", frame=release + 1)


# The emblem lands first (the "impact"), then NANO left to right, then ENGINE, each released so that it lands on its hit.
DROP = 11.0
releases = {}
for (obj, home, extent), landing in zip(pieces, [IMPACT] + LETTERS):
    tilt = (random.uniform(-0.55, 0.55), random.uniform(-0.55, 0.55), random.uniform(-0.35, 0.35))
    spin = (random.uniform(-0.9, 0.9), random.uniform(-0.9, 0.9), random.uniform(-0.5, 0.5))
    height = DROP + random.uniform(-0.6, 0.6)
    fall = int(round((-2.0 + math.sqrt(4.0 + 2 * GRAVITY * (height - 0.3))) / GRAVITY * FPS))
    releases[obj.name] = landing - fall
    thrown(obj, releases[obj.name], (home.x * 1.06, home.y, height), tilt, (0, 0, -2.0), spin, mass=max(extent.x * extent.y, 0.4))

HIT = IMPACT

# Shards thrown out by the first impacts: one shared mesh.
tetra = bpy.data.meshes.new("Shard")
tetra.from_pydata([(0.11, 0, -0.05), (-0.06, 0.1, -0.05), (-0.06, -0.1, -0.05), (0, 0, 0.12)], [], [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)])
tetra.materials.append(M_shard)
shards = []
for i in range(56):
    obj = link(bpy.data.objects.new(f"Shard{i:02d}", tetra))
    size = random.uniform(0.45, 1.25)
    obj.scale = (size,) * 3
    angle = i / 56 * 2 * math.pi + random.uniform(-0.08, 0.08)
    reach = random.uniform(5.2, 7.0)  # outside the letters, so the shards do not knock them
    start = (reach * math.cos(angle), reach * 0.62 * math.sin(angle), random.uniform(0.15, 0.5))
    speed = random.uniform(2.0, 6.0)
    velocity = (math.cos(angle) * speed, math.sin(angle) * speed, random.uniform(2.5, 7.5))
    spin = tuple(random.uniform(-9, 9) for _ in range(3))
    thrown(obj, HIT + 1 + (i % 4), start, (random.uniform(0, 6), random.uniform(0, 6), 0), velocity, spin, mass=0.05, bounce=0.45)
    shards.append(obj)

# Simulate once, keeping every body's pose at every frame.
bodies = [obj for obj, _, _ in pieces] + shards
poses = {obj.name: {} for obj in bodies}
for frame in range(1, END + 1):
    scene.frame_set(frame)
    graph = bpy.context.evaluated_depsgraph_get()
    for obj in bodies:
        location, rotation, _ = obj.evaluated_get(graph).matrix_world.decompose()
        poses[obj.name][frame] = (location, rotation)
scene.frame_set(1)

# Take the physics out again: from here the motion is plain keyframes.
with context_for(collider, bodies + [collider]):
    bpy.ops.rigidbody.objects_remove()
with context_for(None, []):
    bpy.ops.rigidbody.world_remove()
bpy.data.objects.remove(collider, do_unlink=True)
for obj in bodies:
    obj.animation_data_clear()


def smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def bake(obj, pose_of, first, last):
    obj.rotation_mode = "QUATERNION"
    previous = None
    for frame in range(first, last + 1):
        location, rotation = pose_of(frame)
        rotation = rotation.copy()
        if previous is not None:
            rotation.make_compatible(previous)
        previous = rotation
        obj.location, obj.rotation_quaternion = location, rotation
        obj.keyframe_insert("location", frame=frame)
        obj.keyframe_insert("rotation_quaternion", frame=frame)


rest = {}
for index, (obj, home, extent) in enumerate(pieces):
    start = SNAP + (index % 6) * 2 + (0 if index < 5 else 4)

    def pose_of(frame, obj=obj, home=home, start=start):
        if frame < start:
            return poses[obj.name][frame]
        # Pulled into place: a lift, a turn to face straight up, and a settle.
        t = smooth(max((frame - start) / SNAP_LEN, 0.0) ** 1.5)  # drifts up, then rushes in
        location, rotation = poses[obj.name][start]
        place = location.lerp(home, t)
        place.z += math.sin(math.pi * t) * 0.9
        return place, rotation.slerp(Quaternion((1, 0, 0, 0)), t)

    rest[obj.name] = (poses[obj.name][SNAP][0] - home).length
    bake(obj, pose_of, FALL, start + SNAP_LEN)
    shown(obj, releases[obj.name])

for i, obj in enumerate(shards):
    release = HIT + 1 + (i % 4)
    gone = SNAP + 20 + (i % 24)
    bake(obj, lambda frame, obj=obj: poses[obj.name][frame], release, gone)
    keys(obj, "scale", [(gone - 14, tuple(obj.scale)), (gone, (0.001,) * 3)])
    shown(obj, release, gone)

# Shockwaves (on the impact, the kicks and the lock) and impact dust.
waves = [(HIT, 12.0, 0.010), (HIT + 4, 9.0, 0.005), (HIT + 14, 7.0, 0.004)] + [(k, 8.0, 0.004) for k in KICKS]
waves += [(LOCK, 13.0, 0.010), (LOCK + 5, 10.0, 0.005)]
for i, (first, grow, depth) in enumerate(waves):
    wave = curve(f"Shockwave{i}", [arc(1.0, 0, 2 * math.pi, 96)], depth, M_wave, loc=(0, 0.6, 0.03), cyclic=False)
    keys(wave, "scale", [(first + int(26 * f), (0.4 + (grow - 0.4) * (1 - (1 - f) ** 3),) * 2 + (1.0,)) for f in (0, 0.12, 0.25, 0.4, 0.6, 0.8, 1.0)])
    shown(wave, first, first + (24 if first not in KICKS[:2] else 7))
dust = gn_object("Particles_Impact", "ParticlesGN", {0: float(HIT), 1: 420}, loc=(0, 0.6 - 1.32, 0.25))
shown(dust, HIT, LOCK - 6)

# The grid, the letters' trim and their faces follow the song: its loudness, and a flare on each hit.
every = range(1, END + 1)
trim_base = [(FALL, 0.9), (HIT, 1.3), (SNAP, 0.9), (LOCK, 1.6), (END, 1.6)]
grid_base = [(FALL, 0.2), (HIT, 0.25), (LOCK, 0.15), (END, 0.12)]
key_strength(M_trim, [(f, ramp(trim_base, f) + 1.8 * loud(f) + 4.0 * accent(f)) for f in every])
key_strength(M_grid, [(f, ramp(grid_base, f) + 0.45 * loud(f) + 1.4 * accent(f)) for f in every])
key_strength(M_face, [(f, 0.05 + 0.10 * loud(f) + 0.22 * accent(f)) for f in every])

# ================================================================ 3. the top view: HUD, frame, titles (drawn on the ground plane)
TOP = LOCK - 14
hud_top = gn_object("HUD_Top", "HudGN", {0: 0.8, 1: 0.0}, loc=(0, 0.55, 0.02))
hud_top.scale = (1.15, 1.15, 1.0)
for frame, grow in ((TOP + 8, 0.0), (TOP + 80, 1.0)):
    hud_top.modifiers["GN"].properties.inputs.Socket_1.value = grow
    hud_top.keyframe_insert('modifiers["GN"].properties.inputs.Socket_1.value', frame=frame)
shown(hud_top, TOP + 8)

lines = (
    ("Frame_Top", [(-6.9, 3.05), (-3.0, 3.05), (-2.55, 3.5), (2.55, 3.5), (3.0, 3.05), (6.9, 3.05)], 0.014),
    ("Frame_Bottom", [(-6.9, -2.75), (-3.9, -2.75), (-3.5, -3.1), (3.5, -3.1), (3.9, -2.75), (6.9, -2.75)], 0.014),
    ("Frame_Mid", [(-4.8, -0.95), (4.8, -0.95)], 0.007),
    ("Frame_BracketL", [(-4.9, 1.75), (-5.35, 1.75), (-5.35, -2.3), (-4.9, -2.3)], 0.012),
    ("Frame_BracketR", [(4.9, 1.75), (5.35, 1.75), (5.35, -2.3), (4.9, -2.3)], 0.012),
)
for i, (name, points, depth) in enumerate(lines):
    line = curve(name, [[(x, y, 0.05) for x, y in points]], depth, M_edge)
    draw_on(line, TOP + 10 + i * 5, TOP + 44 + i * 5)
    shown(line, TOP + 10 + i * 5)
for side in (-1, 1):
    for i, (radius, a0, a1, depth) in enumerate(((1.5, 0.35, 2.8, 0.016), (1.75, 3.6, 5.8, 0.007))):
        ring = curve(f"Mark_Arc{'L' if side < 0 else 'R'}{i}", [arc(radius, a0, a1)], depth, M_edge, loc=(0, 2.55, 0.1))
        ring.scale.x = side
        keys(ring, "rotation_euler", [(TOP, (0, 0, 0)), (END, (0, 0, side * (1.4 if i == 0 else -0.9)))])
        draw_on(ring, TOP + 12 + i * 6, TOP + 40 + i * 6)
        shown(ring, TOP + 12)


def panel(name, side, y, enter):
    """A glass wing with hatch marks that slides in from its side (Intro3's panels)."""
    root = empty(name + "_Root")
    keys(root, "location", [(enter, (side * 6.0, 0, 0)), (enter + 14, (-side * 0.12, 0, 0)), (enter + 20, (0, 0, 0))])
    x0, x1 = side * 3.0, side * 7.6
    glass = mesh_object(name, [(x0, y - 0.17, 0.03), (x1, y - 0.17, 0.03), (x1, y + 0.17, 0.03), (x0 + side * 0.3, y + 0.17, 0.03)], [(0, 1, 2, 3) if side > 0 else (3, 2, 1, 0)], M_panel, parent=root)
    shown(glass, enter)
    for k in range(5):
        x = side * (4.2 + k * 0.2)
        hatch = mesh_object(f"{name}_Hatch{k}", [(x, y - 0.11, 0.05), (x + 0.07, y - 0.11, 0.05), (x + 0.17, y + 0.11, 0.05), (x + 0.10, y + 0.11, 0.05)], [(0, 1, 2, 3)], M_hatch, parent=root)
        shown(hatch, enter + 8 + k * 2)


panel("Wing_L", -1, 2.55, TOP + 14)
panel("Wing_R", 1, 2.55, TOP + 14)

sub = title("Top_Tagline", "GN_C1_Games", "A STAR SIGNAL TECHNOLOGY", 0.30, 1.45, 0.04, 0.0038, 31, (0, -3.55, 0.05))
TAG = at(13.1)  # the second swell: fully revealed at its peak
key_input(sub, OUTLINE, [(TAG, 0), (SWELL, 1)])
key_input(sub, REVEAL, [(TAG, 0), (TAG + 12, 0), (SWELL, 1)])
key_input(sub, GLITCH, [(TAG, 0.9), (TAG + 8, 0.2), (TAG + 14, 0), (at(15.95), 0), (at(16.1), 0.55), (at(16.4), 0), (END, 0)])
shown(sub, TAG)

top_scan = mesh_object("ScanBar_Top", [(-0.06, -0.5, 0), (0.06, -0.5, 0), (0.06, 0.5, 0), (-0.06, 0.5, 0)], [(0, 1, 2, 3)], M_scan)
SCAN = at(13.3)
keys(top_scan, "location", [(SCAN, (-4.4, 0.25, 0.7)), (SCAN + 24, (4.4, 0.25, 0.7)), (SCAN + 25, (-4.4, -1.75, 0.55)), (SCAN + 46, (4.4, -1.75, 0.55))])
keys(top_scan, "scale", [(SCAN, (1, 1.9, 1)), (SCAN + 24, (1, 1.9, 1)), (SCAN + 25, (1, 0.9, 1)), (SCAN + 46, (1, 0.9, 1))])
shown(top_scan, SCAN, SCAN + 46)

for i in range(4):
    x, y = (-1, 1, 1, -1)[i] * 6.2, (-1, -1, 1, 1)[i] * 1.2
    dot = diamond(f"Corner_Dot{i}", 0.09, 0.04, M_hatch, None, (x, y, 0.06))
    first = at((13.75, 13.87, 14.12, 14.37)[i])  # one on each of the swell's beats
    keys(dot, "scale", [(first, (0,) * 3), (first + 5, (1.8,) * 3), (first + 12, (1,) * 3)])
    shown(dot, first)

# ================================================================ camera
camera_data = bpy.data.cameras.new("Camera")
camera_data.sensor_width = 36.0
camera_data.clip_start, camera_data.clip_end = 0.1, 200.0
camera = link(bpy.data.objects.new("Camera", camera_data))
camera.rotation_mode = "QUATERNION"
scene.camera = camera


def catmull(table, frame):
    """A smooth path through (frame, value...) rows."""
    if frame <= table[0][0]:
        return table[0][1:]
    if frame >= table[-1][0]:
        return table[-1][1:]
    i = next(k for k in range(len(table) - 1) if table[k][0] <= frame <= table[k + 1][0])
    t = smooth((frame - table[i][0]) / (table[i + 1][0] - table[i][0]))
    return tuple(a + (b - a) * t for a, b in zip(table[i][1:], table[i + 1][1:]))


# frame, target x, y, z, elevation (degrees above the ground), azimuth (degrees), distance, lens
path = [
    (FALL, 0.0, 0.4, 10.2, -1.0, -24.0, 18.0, 30.0),
    (HIT - 12, 0.0, 0.5, 5.0, 4.0, -19.0, 17.0, 32.0),
    (HIT + 6, 0.0, 0.5, 1.2, 16.0, -13.0, 15.5, 38.0),
    (HIT + 28, 0.0, 0.4, 0.6, 22.0, -3.0, 14.5, 42.0),
    (at(6.5), 0.0, 0.3, 0.5, 19.0, 6.0, 12.8, 45.0),
    (CLIMB[0], 0.0, 0.3, 0.4, 25.0, 15.0, 14.0, 45.0),
    (CLIMB[1], 0.0, 0.25, 0.0, 90.0, 0.0, 22.2, 50.0),
    (END, 0.0, 0.3, 0.0, 90.0, 0.0, 20.8, 50.0),
]
previous = None
for frame in range(1, END + 1):
    tx, ty, tz, elevation, azimuth, distance, lens = catmull(path, frame)
    turn = Matrix.Rotation(math.radians(azimuth), 3, "Z") @ Matrix.Rotation(math.radians(90.0 - elevation), 3, "X")
    position = Vector((tx, ty, tz)) + turn @ Vector((0, 0, distance))
    rotation = turn.to_quaternion()
    # Shake from each landing (strongest on the first), the kicks and the lock; and a small push of the lens on every hit.
    lens *= 1.0 + 0.03 * accent(frame)
    for moment, strength in [(HIT, 0.22)] + [(f, 0.07) for f in LETTERS[:4]] + [(f, 0.04) for f in LETTERS[4:]] + [(f, 0.07) for f in KICKS] + [(LOCK, 0.16), (SWELL, 0.04)]:
        age = frame - moment
        if 0 <= age < 16:
            amount = strength * math.exp(-age / 4.0)
            position += Vector((math.sin(age * 2.9 + moment), math.cos(age * 3.7 + moment), math.sin(age * 4.3))) * amount
    if previous is not None:
        rotation.make_compatible(previous)
    previous = rotation
    camera.location, camera.rotation_quaternion = position, rotation
    camera_data.lens = lens
    camera.keyframe_insert("location", frame=frame)
    camera.keyframe_insert("rotation_quaternion", frame=frame)
    camera_data.keyframe_insert("lens", frame=frame)


# ================================================================ lights
def light(name, color, loc, energy_keys, reach, shadows=True, radius=0.4, loc_keys=None):
    data = bpy.data.lights.new(name, "POINT")
    data.color = color
    data.shadow_soft_size = radius
    data.use_shadow = shadows
    data.use_custom_distance = True
    data.cutoff_distance = reach
    obj = link(bpy.data.objects.new(name, data))
    obj.location = loc
    for frame, value in energy_keys:
        data.energy = value
        data.keyframe_insert("energy", frame=frame)
    if loc_keys:
        keys(obj, "location", loc_keys)
    if hasattr(data, "refugee"):
        data.refugee.volumetric = False
    return obj


light("Key", (0.75, 0.86, 1.0), (-14.0, -10.0, 7.0), [(FALL, 2300), (END, 2300)], 48.0, radius=1.5)
light("Rim", (0.15, 0.45, 1.0), (14.0, 10.0, 5.0), [(FALL, 1700), (END, 1700)], 44.0, radius=1.2)
light("Fill", (0.45, 0.65, 1.0), (11.0, -14.0, 8.0), [(FALL, 700), (END, 850)], 48.0, shadows=False, radius=2.0)
flashes = [(HIT - 1, 0), (HIT + 1, 2400), (HIT + 7, 600), (HIT + 24, 0)]
for kick in KICKS:
    flashes += [(kick - 1, 0), (kick + 1, 900), (kick + 6, 0)]
flashes += [(LOCK - 1, 0), (LOCK + 1, 1800), (LOCK + 20, 0)]
light("Impact_Flash", (0.45, 0.75, 1.0), (0.0, 0.6, 1.6), flashes, 22.0, shadows=False)
light("Glint_Sweep", (0.85, 0.95, 1.0), (-12.0, 0.4, 3.2),
      [(262, 0), (268, 70), (304, 70), (310, 0), (SWELL - 2, 0), (SWELL + 4, 60), (SWELL + 42, 60), (SWELL + 48, 0)], 20.0, shadows=False,
      loc_keys=[(262, (-10.0, 0.4, 3.2)), (310, (10.0, 0.4, 3.2)), (SWELL - 2, (-10.0, -1.4, 2.6)), (SWELL + 48, (10.0, -1.4, 2.6))])

# ================================================================ post processing
post = scene.refugee
post.environment = ""
post.volumetrics = False
post.taa_on = True
post.motion_on, post.motion_shutter = True, 0.5
post.ssr_on, post.ssr_intensity, post.ssr_roughness_cutoff = True, 0.7, 0.4
post.dof_on = False
post.gi_on = False
post.bloom_on, post.bloom_stable = True, True
post.bloom_threshold, post.bloom_knee, post.bloom_smoothing = 0.9, 0.5, 0.5
post.bloom_tint = (0.3, 0.6, 1.0)
# The bloom follows the song too.
for frame in range(1, END + 1):
    post.bloom_intensity = 0.6 + 0.3 * loud(frame) + 1.4 * accent(frame)
    post.keyframe_insert("bloom_intensity", frame=frame)
scene.view_settings.view_transform = "AgX"
# Fade in over the opening swell, and out to black with the song's tail (black is held for the final frames).
for frame, stops in ((1, -7.0), (at(1.0), 0.0), (at(17.2), 0.0), (END - 8, -12.0), (END, -14.0)):
    scene.view_settings.exposure = stops
    scene.view_settings.keyframe_insert("exposure", frame=frame)

# ================================================================ save and export
scene.frame_set(at(15.0))
bpy.ops.wm.save_as_mainfile(filepath=BLEND, copy=False)
if os.path.isdir(EXPORT):
    shutil.rmtree(EXPORT)
os.makedirs(EXPORT)
exported = bpy.ops.export_scene.refugee_scene(directory=EXPORT)

result = {
    "hit_frame": HIT,
    "frames": END,
    "export": list(exported),
    "files": len(os.listdir(EXPORT)),
    "distance_from_home_before_snap": {k: round(v, 2) for k, v in rest.items()},
    "objects": len(scene.objects),
}
