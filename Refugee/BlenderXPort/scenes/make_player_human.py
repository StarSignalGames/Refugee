"""Puts the MakeHuman-based head (scenes/Characters/PlayerHuman/PlayerHuman.blend, built by human/make_human_head.py) on
the player's body and rig, in place of the sculpted head, hair, brows and lashes, and bakes its textures for the engine.

It starts from the player with the sculpted head and writes Player.blend:

  blender-launcher -b scenes/Characters/Player/Player_sculpt.blend --python BlenderXPort/scenes/make_player_human.py

Player_sculpt.blend keeps the sculpted-head player, but this script deletes that head's textures, so going back means a
full rebuild (make_player_character.py). The full rebuild does not run this script yet: after one, copy the new Player.blend
over Player_sculpt.blend and run the command above again.
Before saving it also swaps the sculpted boots for the trainers (make_player_trainers.py).
It also gives the jacket its 3D details (make_player_jacket_trim.py).
Last, it binds the face rigidly to the head bone (make_player_head_weights.py).
"""

import math
import os
import sys

import bmesh
import bpy
import numpy
from mathutils import Matrix, Vector, kdtree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FOLDER = os.path.join(ROOT, "scenes", "Characters", "Player")
TEXTURES = os.path.join(FOLDER, "textures")
HUMAN = os.path.join(ROOT, "scenes", "Characters", "PlayerHuman", "PlayerHuman.blend")
SKIN_SET = os.path.join(HERE, "skin")
HEAD_TEXTURE = 4096
EYE_WIDTH = 0.0262                  # metres
EYE_SET_BACK = 0.0006
EYE_DROP = 0.0020                   # the eyeball's middle below the middle of the new eye mesh: the lids' opening
SCALE = 0.985                       # MakeHuman's man is a little taller than the player
NECK_BOTTOM = 1.452                 # the neck ends here, inside the collar
# the skin the user asked for: darker than the photo and one even tone (linear colour)
SKIN_TONE = numpy.array((0.285, 0.155, 0.095))
EVENNESS = 0.40                     # how far the photo's colour is drawn towards its own middle
HAIR_TINT = numpy.array((1.7, 1.05, 0.68))

scene = bpy.context.scene
rig = bpy.data.objects["Player"]
old_head = bpy.data.objects["Player_Head"]
GAME = old_head.users_collection[0]
for layer in bpy.context.view_layer.layer_collection.children:
    if layer.name == GAME.name:
        layer.exclude = False
rig.data.pose_position = "REST"


def select_only(obj):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    obj.hide_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def centre_of(points):
    return Vector([(min(p[i] for p in points) + max(p[i] for p in points)) / 2 for i in range(3)])


# ====================================================================== bring the human's parts in
with bpy.data.libraries.load(HUMAN, link=False) as (src, dst):
    dst.objects = [n for n in src.objects if n.startswith("PlayerHuman.")]
appended = {o.name.split(".", 1)[1]: o for o in dst.objects}
for o in appended.values():
    scene.collection.objects.link(o)
for key, o in appended.items():
    for m in o.modifiers:
        if m.type == "SUBSURF":
            m.levels = 1 if key in ("body", "short04", "high-poly") else 0
depsgraph = bpy.context.evaluated_depsgraph_get()
meshes = {}
for key, o in appended.items():
    mesh = bpy.data.meshes.new_from_object(o.evaluated_get(depsgraph), preserve_all_data_layers=True, depsgraph=depsgraph)
    mesh.transform(o.matrix_world)
    meshes[key] = mesh

# lined up on the eyes: the middle between the new eyeballs goes where the old ones' was
eye_points = [v.co.copy() for v in meshes["high-poly"].vertices]
human_eye = {s: centre_of([p for p in eye_points if (p.x > 0) == (s == "L")]) for s in ("L", "R")}
old_eye = {s: centre_of([v.co for v in bpy.data.objects[f"Player_Eye_{s}"].data.vertices]) for s in ("L", "R")}
human_mid = (human_eye["L"] + human_eye["R"]) / 2
player_mid = (old_eye["L"] + old_eye["R"]) / 2
fit = Matrix.Translation(player_mid - human_mid * SCALE) @ Matrix.Scale(SCALE, 4)
for mesh in meshes.values():
    mesh.transform(fit)
human_eye = {s: fit @ p for s, p in human_eye.items()}
eye_front = {s: min((fit @ p).y for p in eye_points if (p.x > 0) == (s == "L")) for s in "LR"}
E = player_mid
print("HUMAN eyes", [tuple(round(v, 4) for v in human_eye[s]) for s in "LR"], "fronts", eye_front)

# only the head and neck of the body
bm = bmesh.new()
bm.from_mesh(meshes["body"])


def kept(p):
    if p.z < NECK_BOTTOM or abs(p.x) > 0.12:
        return False
    if p.z < 1.478 and p.y > 0.025:          # the nape is under the collar
        return False
    return p.z > 1.53 or math.hypot(p.x, p.y - 0.012) < 0.072 + max(p.z - 1.50, 0.0) * 1.2


bmesh.ops.delete(bm, geom=[f for f in bm.faces if not all(kept(v.co) for v in f.verts)], context="FACES")
bm.to_mesh(meshes["body"])
bm.free()
for v in meshes["body"].vertices:
    below = min(max((1.525 - v.co.z) / 0.045, 0.0), 1.0)
    if below > 0:
        radius = math.hypot(v.co.x, v.co.y - 0.012)
        limit = 0.056 - 0.013 * min(max((v.co.y - 0.012) / 0.035, 0.0), 1.0)      # closer in behind, under the collar
        if radius > limit:
            pull = 1.0 - below * (1.0 - limit / radius)
            v.co.x *= pull
            v.co.y = 0.012 + (v.co.y - 0.012) * pull
# the nape's cut edge stood out behind the collar as a flap: under the hairline the back is held to a slope into it
for v in meshes["body"].vertices:
    if v.co.z < 1.548:
        v.co.y = min(v.co.y, 0.030 + max(v.co.z - 1.50, 0.0) * 1.2)
# and its sides, where the neck spreads toward the shoulders, stay inside the collar
for v in meshes["body"].vertices:
    radius = math.hypot(v.co.x, v.co.y - 0.012)
    behind = min(max((v.co.y + 0.015) / 0.02, 0.0), 1.0)                 # not the throat or under the chin
    low = min(max((1.568 - v.co.z) / 0.055, 0.0), 1.0)                  # eased in, so no corner shows
    if radius > 0.054 and behind * low > 0:
        pull = 1.0 - behind * low * (1.0 - 0.054 / radius)
        v.co.x *= pull
        v.co.y = 0.012 + (v.co.y - 0.012) * pull
for mesh in meshes.values():
    for poly in mesh.polygons:
        poly.use_smooth = True

# ====================================================================== the weights come from the old head
group_names = [g.name for g in old_head.vertex_groups]
old_weights = [{group_names[g.group]: g.weight for g in v.groups} for v in old_head.data.vertices]
tree = kdtree.KDTree(len(old_head.data.vertices))
for i, v in enumerate(old_head.data.vertices):
    tree.insert(v.co, i)
tree.balance()


def new_object(name, mesh):
    mesh.name = name
    obj = bpy.data.objects.new(name, mesh)
    GAME.objects.link(obj)
    obj.parent = rig
    obj.modifiers.new("Armature", "ARMATURE").object = rig
    return obj


def weigh_like_head(obj):
    groups = {n: obj.vertex_groups.new(name=n) for n in group_names}
    for v in obj.data.vertices:
        total, mix = 0.0, {}
        for _, i, distance in tree.find_n(v.co, 6):
            w = 1.0 / (distance + 0.002) ** 2
            total += w
            for name, value in old_weights[i].items():
                mix[name] = mix.get(name, 0.0) + value * w
        for name, value in mix.items():
            if value / total > 0.001:
                groups[name].add([v.index], value / total, "REPLACE")


def weigh_to_head(obj):
    obj.vertex_groups.new(name="head").add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")


for name in ("Player_Head", "Player_Hair", "Player_Strands"):
    bpy.data.objects[name].name = "Old_" + name
for name in ("Player_Head", "Player_Hair", "Player_Strands"):
    if name in bpy.data.materials:
        bpy.data.materials[name].name = "Old_" + name
# the old maps of these names lie in another unwrap: none may be left to be picked up by the new meshes
for file in os.listdir(TEXTURES):
    if file.startswith(("Player_Head_", "Player_Hair_", "Player_Strands_", "Player_Brows_", "Player_Lashes_")):
        os.remove(os.path.join(TEXTURES, file))

head = new_object("Player_Head", meshes["body"])
weigh_like_head(head)
hair = new_object("Player_Hair", meshes["short04"])
brows = new_object("Player_Brows", meshes["eyebrow001"])
lashes = new_object("Player_Lashes", meshes["eyelashes01"])
for obj in (hair, brows, lashes):
    weigh_to_head(obj)
for name in ("Old_Player_Head", "Old_Player_Hair", "Old_Player_Strands"):
    bpy.data.objects.remove(bpy.data.objects[name])
for o in appended.values():
    bpy.data.objects.remove(o)
for collection in ("Sculpt",):
    if collection in bpy.data.collections:
        for o in list(bpy.data.collections[collection].objects):
            o.hide_render = True
# the old eyeballs, sized and placed for the new lids
for s in "LR":
    eye = bpy.data.objects[f"Player_Eye_{s}"]
    width = max(v.co.x for v in eye.data.vertices) - min(v.co.x for v in eye.data.vertices)
    grow = EYE_WIDTH / width
    front = min(v.co.y for v in eye.data.vertices)
    place = Vector((human_eye[s].x, eye_front[s] + (old_eye[s].y - front) * grow + EYE_SET_BACK, human_eye[s].z - EYE_DROP))
    eye.data.transform(Matrix.Translation(place) @ Matrix.Scale(grow, 4) @ Matrix.Translation(-old_eye[s]))
    print("HUMAN eye", s, "scaled", round(grow, 3))


# ====================================================================== textures
def to_srgb(x):
    x = numpy.clip(x, 0, 1)
    return numpy.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def to_linear(x):
    return numpy.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def pixels_of(image):
    w, h = image.size
    out = numpy.empty(w * h * 4, numpy.float32)
    image.pixels.foreach_get(out)
    return out.reshape(h, w, 4)


def write_png(name, rgba, alpha=True):
    h, w = rgba.shape[:2]
    image = bpy.data.images.new(name, w, h, alpha=alpha)
    image.pixels.foreach_set(numpy.ascontiguousarray(rgba, numpy.float32).ravel())
    image.filepath_raw = os.path.join(TEXTURES, name + ".png")
    image.file_format = "PNG"
    image.save()
    return image


def material(name, base, roughness, cutout=False):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    p = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    p.inputs["Roughness"].default_value = roughness
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = base
    mat.node_tree.links.new(tex.outputs["Color"], p.inputs["Base Color"])
    if cutout:
        mat.node_tree.links.new(tex.outputs["Alpha"], p.inputs["Alpha"])
    return mat


def assign(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    for poly in obj.data.polygons:
        poly.material_index = 0


def source_image(key):
    mat = {"body": None}.get(key)
    if key == "body":
        group = appended_materials["body"]
        found = []

        def walk(tree):
            for n in tree.nodes:
                if n.bl_idname == "ShaderNodeTexImage" and n.image:
                    found.append(n.image)
                elif n.bl_idname == "ShaderNodeGroup" and n.node_tree:
                    walk(n.node_tree)

        walk(group.node_tree)
        return max((i for i in found if "diffuse" in i.name.lower() or "diffuse" in i.filepath.lower()), key=lambda i: i.size[0])
    mat = appended_materials[key]
    return next(n.image for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeTexImage" and n.image)


appended_materials = {"body": meshes["body"].materials[0], "short04": meshes["short04"].materials[0],
                      "eyebrow001": meshes["eyebrow001"].materials[0], "eyelashes01": meshes["eyelashes01"].materials[0]}

# ---- hair: the photo texture warmed to dark brown, its strands as a normal map
hair_rgba = pixels_of(source_image("short04")).copy()
luminance = hair_rgba[..., :3].mean(axis=2)
hair_rgba[..., :3] = to_srgb(to_linear(hair_rgba[..., :3]) * HAIR_TINT)
hair_base = write_png("Player_Hair_BaseColor", hair_rgba)
dx = (numpy.roll(luminance, -1, 1) - numpy.roll(luminance, 1, 1)) * 3.0
dy = (numpy.roll(luminance, -1, 0) - numpy.roll(luminance, 1, 0)) * 3.0
normal = numpy.stack([-dx, -dy, numpy.ones_like(dx)], axis=2)
normal /= numpy.linalg.norm(normal, axis=2, keepdims=True)
write_png("Player_Hair_Normal", numpy.dstack([normal * 0.5 + 0.5, numpy.ones_like(dx)]), alpha=False)
assign(hair, material("Player_Hair", hair_base, 0.5, cutout=True))

# ---- brows and lashes: their shapes, in dark hair colour
for obj, key, name, shade in ((brows, "eyebrow001", "Player_Brows", (0.050, 0.032, 0.020)), (lashes, "eyelashes01", "Player_Lashes", (0.012, 0.008, 0.006))):
    rgba = pixels_of(source_image(key)).copy()
    own = rgba[..., :3].mean(axis=2)
    own = numpy.clip(own / max(float(numpy.median(own[rgba[..., 3] > 0.5])), 1e-3), 0.55, 1.7)[..., None]
    rgba[..., :3] = to_srgb(numpy.array(shade) * own)
    # the engine cuts the hairs out at half cover: thin ones would vanish, so their cover is raised
    rgba[..., 3] = numpy.clip(rgba[..., 3] * (1.2 if obj is brows else 0.85), 0, 1)
    if obj is lashes:
        # the lower lids' lashes (the texture's lower right) read as a drawn dotted line: thinned
        v, u = numpy.mgrid[0:rgba.shape[0], 0:rgba.shape[1]] / numpy.array(rgba.shape[:2])[:, None, None]
        lower = ((v < 0.40) & (u > 0.30)) | ((v < 0.48) & (u > 0.72))
        rgba[..., 3] *= numpy.where(lower, 0.45, 1.0)
    # a direction map makes them hair to the engine, whose soft cut-off keeps thin hairs as a faint cover, not blobs
    along = numpy.array((1.0, 0.5, 0.5) if obj is brows else (0.5, 1.0, 0.5))
    write_png(name + "_Flow", numpy.ones((4, 4, 4), numpy.float32) * numpy.append(to_srgb(along), 1.0), alpha=False)
    assign(obj, material(name, write_png(name + "_BaseColor", rgba), 1.0, cutout=True))
    write_png(name + "_Roughness", numpy.ones((4, 4, 4), numpy.float32) * numpy.array((0.8, 0.8, 0.8, 1.0)), alpha=False)

# ---- the head: its own unwrap over a 4K square, baked from the photo skin and a scanned pore tile
diffuse = source_image("body")
source_uv = head.data.uv_layers[0].name
d = pixels_of(diffuse)
face_loops = [i for poly in head.data.polygons
              if poly.center.y < E.y + 0.025 and E.z - 0.07 < poly.center.z < E.z + 0.06 and abs(poly.center.x) < 0.055
              and poly.normal.y < -0.5 for i in poly.loop_indices]
uvs = numpy.array([head.data.uv_layers[source_uv].data[i].uv for i in face_loops])
w, h = diffuse.size
samples = d[(uvs[:, 1] % 1 * (h - 1)).astype(int), (uvs[:, 0] % 1 * (w - 1)).astype(int), :3]
middle = numpy.median(to_linear(samples), axis=0)
print("HUMAN skin photo", diffuse.name, "middle", numpy.round(middle, 3))

target_uv = head.data.uv_layers.new(name="game")
head.data.uv_layers.active = target_uv
select_only(head)
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.003, area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
bpy.ops.object.mode_set(mode="OBJECT")

mat = bpy.data.materials.new("Bake_Human")
mat.use_nodes = True
tree_ = mat.node_tree
tree_.nodes.clear()


def node(kind, **inputs):
    n = tree_.nodes.new(kind)
    for key, value in inputs.items():
        if key.startswith("_"):
            setattr(n, key[1:], value)
        else:
            socket = n.inputs[key.replace("__", " ")] if not key.startswith("i") or not key[1:].isdigit() else n.inputs[int(key[1:])]
            if isinstance(value, bpy.types.NodeSocket):
                tree_.links.new(value, socket)
            else:
                socket.default_value = value
    return n


def math_(op, a, b=None):
    inputs = {"i0": a}
    if b is not None:
        inputs["i1"] = b
    return node("ShaderNodeMath", _operation=op, **inputs).outputs[0]


def vmath(op, a, b=None):
    inputs = {"i0": a}
    if b is not None:
        inputs["i1"] = b
    out = node("ShaderNodeVectorMath", _operation=op, **inputs)
    return out.outputs["Value"] if op == "LENGTH" else out.outputs[0]


def mix(factor, a, b):
    return node("ShaderNodeMix", _data_type="RGBA", i0=factor, i6=a, i7=b).outputs[2]


def ramp(value, start, end):
    return node("ShaderNodeMapRange", _clamp=True, i0=value, i1=start, i2=end, i3=0.0, i4=1.0).outputs[0]


position = node("ShaderNodeNewGeometry").outputs["Position"]


def zone(offset, radii, mirrored=True):
    """1 inside an ellipsoid at `offset` from the point between the eyes, fading out at its edge."""
    p = position
    if mirrored:
        split = node("ShaderNodeSeparateXYZ", i0=position)
        p = node("ShaderNodeCombineXYZ", X=math_("ABSOLUTE", split.outputs[0]), Y=split.outputs[1], Z=split.outputs[2]).outputs[0]
    centre = (offset[0], E.y + offset[1], E.z + offset[2])
    r = vmath("LENGTH", vmath("DIVIDE", vmath("SUBTRACT", p, centre), radii))
    return ramp(r, 1.15, 0.55)


def tile(name, data=True):
    image = bpy.data.images.load(os.path.join(SKIN_SET, name), check_existing=True)
    if data:
        image.colorspace_settings.name = "Non-Color"
    n = node("ShaderNodeTexImage", Vector=vmath("MULTIPLY", position, (1 / 0.17,) * 3))
    n.image, n.projection, n.projection_blend = image, "BOX", 0.35
    return n.outputs["Color"]


photo = node("ShaderNodeTexImage", Vector=node("ShaderNodeUVMap", _uv_map=source_uv).outputs[0])
photo.image = diffuse
photo = photo.outputs["Color"]
lips = zone((0.0, -0.025, -0.0737), (0.027, 0.022, 0.0090), mirrored=False)
colour = mix(math_("MULTIPLY", math_("SUBTRACT", 1.0, lips), EVENNESS), photo, tuple(middle) + (1.0,))
colour = vmath("MULTIPLY", colour, tuple(SKIN_TONE / middle))
variation = vmath("DIVIDE", tile("skin_0001_color_1k.jpg", False), (0.637, 0.296, 0.188))
colour = mix(0.30, colour, vmath("MULTIPLY", colour, variation))
cavity = tile("skin_0001_ao_1k.jpg")
pit = ramp(cavity, 0.96, 0.72)
colour = mix(math_("MULTIPLY", pit, 0.28), colour, vmath("MULTIPLY", colour, (0.72, 0.55, 0.50)))

# the lips' own colour (the photo's is too faint once evened)
colour = mix(math_("MULTIPLY", lips, 0.55), colour, (0.215, 0.078, 0.068, 1.0))
# a day's stubble on the upper lip, chin and jaw: an even cool shade (follicle dots drawn from the tile read as a grid)
beard = math_("MAXIMUM", zone((0.0, -0.012, -0.101), (0.045, 0.048, 0.024), mirrored=False),
              zone((0.045, 0.025, -0.084), (0.030, 0.055, 0.028)))
beard = math_("MAXIMUM", beard, zone((0.0, -0.027, -0.062), (0.030, 0.025, 0.008), mirrored=False))
beard = math_("MULTIPLY", beard, math_("SUBTRACT", 1.0, lips))
colour = mix(math_("MULTIPLY", beard, 0.36), colour, (0.085, 0.066, 0.058, 1.0))
grain = math_("DIVIDE", tile("skin_0001_roughness_1k.jpg"), 0.392)
rough = math_("SUBTRACT", 0.62, math_("MULTIPLY", lips, 0.10))
rough = math_("MINIMUM", math_("MULTIPLY", rough, grain), 0.92)

thin = math_("ADD", 0.04, math_("MULTIPLY", zone((0.078, 0.095, -0.005), (0.016, 0.028, 0.036)), 0.9))
thin = math_("ADD", thin, math_("MULTIPLY", zone((0.011, -0.034, -0.045), (0.012, 0.012, 0.010)), 0.4))
thin = math_("MINIMUM", math_("ADD", thin, math_("MULTIPLY", lips, 0.15)), 1.0)

# relief: the photo's own fine light and shade, then the scanned pores over it
grey_photo = node("ShaderNodeRGBToBW", i0=photo).outputs[0]
first = node("ShaderNodeBump", Strength=1.0, Distance=0.0006, Height=grey_photo)
pores = math_("ADD", math_("MULTIPLY", cavity, 1.1), math_("MULTIPLY", tile("skin_0001_height_1k.png"), 0.8))
second = node("ShaderNodeBump", Strength=1.0, Distance=0.00065, Height=pores, Normal=first.outputs[0])
surface = node("ShaderNodeBsdfDiffuse", Normal=second.outputs[0])
emission = node("ShaderNodeEmission", Strength=1.0)
output = node("ShaderNodeOutputMaterial")
target = node("ShaderNodeTexImage")
tree_.nodes.active = target
assign(head, mat)

scene.render.engine = "CYCLES"
preferences = bpy.context.preferences.addons["cycles"].preferences
try:
    preferences.compute_device_type = "HIP"
    preferences.get_devices()
    for device in preferences.devices:
        device.use = device.type == "HIP"
    scene.cycles.device = "GPU"
except Exception as error:
    print("HUMAN baking on the processor:", error)
scene.render.bake.margin = 8
for o in scene.objects:
    if o.type == "MESH":
        o.hide_render = not (o.name in GAME.objects)

for kind, is_data, socket in (("BaseColor", False, colour), ("Roughness", True, rough), ("Subsurface", False, thin), ("Normal", True, None), ("AO", True, None)):
    image = bpy.data.images.new(f"Player_Head_{kind}", HEAD_TEXTURE if kind != "AO" else 1024, HEAD_TEXTURE if kind != "AO" else 1024, alpha=False)
    if is_data:
        image.colorspace_settings.name = "Non-Color"
    target.image = image
    tree_.nodes.active = target
    for link in list(output.inputs["Surface"].links):
        tree_.links.remove(link)
    if socket is not None:
        for link in list(emission.inputs["Color"].links):
            tree_.links.remove(link)
        tree_.links.new(socket, emission.inputs["Color"])
        tree_.links.new(emission.outputs[0], output.inputs["Surface"])
        scene.cycles.samples = 4
        bake = "EMIT"
    else:
        tree_.links.new(surface.outputs[0], output.inputs["Surface"])
        bake = "NORMAL" if kind == "Normal" else "AO"
        scene.cycles.samples = 8 if kind == "Normal" else 96
    select_only(head)
    bpy.ops.object.bake(type=bake)
    image.filepath_raw = os.path.join(TEXTURES, f"Player_Head_{kind}.png")
    image.file_format = "PNG"
    image.save()
    print(f"HUMAN baked head {kind}")

head.data.uv_layers.remove(head.data.uv_layers[source_uv])
assign(head, material("Player_Head", bpy.data.images.load(os.path.join(TEXTURES, "Player_Head_BaseColor.png")), 1.0))

# ---- the eyeballs' shade under the new lids (both eyes share one map: the right half is the left's mirror)
eye = bpy.data.objects["Player_Eye_L"]
eye_material = eye.data.materials[0]
keep = eye_material.node_tree.nodes.active
image = bpy.data.images.new("Player_Eye_AO", 512, 512, alpha=False)
image.colorspace_settings.name = "Non-Color"
bake_node = eye_material.node_tree.nodes.new("ShaderNodeTexImage")
bake_node.image = image
eye_material.node_tree.nodes.active = bake_node
scene.cycles.samples = 128
scene.world = scene.world or bpy.data.worlds.new("w")
scene.world.light_settings.distance = 0.03
select_only(eye)
bpy.ops.object.bake(type="AO")
shade = pixels_of(image).copy()
shade[:, :256] = shade[:, 256:][:, ::-1]                 # the outer half was baked against open air on one side
image.pixels.foreach_set(shade.ravel())
image.filepath_raw = os.path.join(TEXTURES, "Player_Eye_AO.png")
image.file_format = "PNG"
image.save()
eye_material.node_tree.nodes.remove(bake_node)

# ---- the direction of the hair, for the engine's hair shader
flow = {"__file__": os.path.join(HERE, "make_player_hair_flow.py")}
source = open(flow["__file__"]).read().replace('_strand_cards()\n_cap(bpy.data.objects["Player_Hair"])', '_cap(bpy.data.objects["Player_Hair"])')
exec(source, flow)

rig.data.pose_position = "POSE"
for o in scene.objects:
    o.hide_render = False
# ---- the trainers in place of the sculpted boots
trainers = os.path.join(HERE, "make_player_trainers.py")
exec(compile(open(trainers).read(), trainers, "exec"), {"__name__": "trainers", "__file__": trainers})

# ---- the jacket's zips, pockets, stitching and studs as real geometry
trim = os.path.join(HERE, "make_player_jacket_trim.py")
exec(compile(open(trim).read(), trim, "exec"), {"__name__": "jacket_trim", "__file__": trim})

# ---- the face and skull follow the head bone alone, so nothing bends as he turns it
weights = os.path.join(HERE, "make_player_head_weights.py")
exec(compile(open(weights).read(), weights, "exec"), {"__name__": "head_weights", "__file__": weights})
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(FOLDER, "Player.blend"), relative_remap=True)
print("HUMAN saved", {o.name: len(o.data.polygons) for o in GAME.objects if o.type == "MESH" and o.name.startswith("Player_")})
