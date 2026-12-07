"""EXPERIMENT: the player built from a real human base (MPFB, the MakeHuman add-on for Blender) instead of the SDF sculpt,
to see whether it reads as a person rather than a mannequin. Kept apart from the current player: it saves only
scenes/Characters/PlayerHuman/PlayerHuman.blend and touches nothing the game uses.

The base mesh and its assets (skin, eyes, brows, lashes, teeth) are MakeHuman's CC0 system assets and skins, installed
with MPFB (see ThirdParty/mpfb/README.txt). He is a man in his forties, 1.82 m, after the face reference
(Concept Art / the user's reference: short dark slicked-back hair, deep-set eyes, strong brow, straight nose, defined jaw).

Run:  blender-launcher -b --python BlenderXPort/scenes/human/make_human_head.py
      HUMAN_HAIR=<hair folder name>  adds that MPFB hair;  HUMAN_BLEND=<path>  saves elsewhere (for trials)
      HUMAN_SKIN=<skin folder name>  picks another skin (default middleage_caucasian_male)
"""

import json
import os
import sys

import bmesh
import bpy

from bl_ext.user_default.mpfb.services import HumanService, TargetService, ObjectService

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
FOLDER = os.path.join(ROOT, "scenes", "Characters", "PlayerHuman")
BLEND = os.environ.get("HUMAN_BLEND") or os.path.join(FOLDER, "PlayerHuman.blend")
HAIR = os.environ.get("HUMAN_HAIR", "short04")            # one of MPFB's own hair assets, e.g. short02
SKIN = os.environ.get("HUMAN_SKIN", "middleage_caucasian_male")

# start from an empty scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)

# The body: male, about 42 (MakeHuman's age 0.5 is 25 and 1.0 is 90), fit, a little leaner than average, European.
phenotype = TargetService.get_default_macro_info_dict()
phenotype.update({"gender": 1.0, "age": 0.63, "muscle": 0.75, "weight": 0.36, "proportions": 0.75, "height": 0.64,
                  "race": {"asian": 0.0, "caucasian": 1.0, "african": 0.0}})

# The face, toward the reference without copying it: a strong brow and deep-set eyes, a straight nose, a defined
# square jaw and chin, lean cheeks. MakeHuman's own targets, each a measured blend (0..1).
targets = {
    "forehead/forehead-nubian-decr|incr": 0.25,          # a fuller brow ridge
    "eyebrows/eyebrows-trans-down|up": -0.20,             # brows set low over the eyes
    "eyebrows/eyebrows-angle-down|up": -0.15,
    "eyes/r-eye-push1-in|out": -0.12, "eyes/l-eye-push1-in|out": -0.12,     # a little deep-set (the brow does the rest)
    "nose/nose-hump-decr|incr": -0.20,                    # a straight bridge
    "nose/nose-width1-decr|incr": -0.10,
    "chin/chin-prominent-decr|incr": 0.45,
    "chin/chin-width-decr|incr": 0.35,
    "head/head-square": 0.65,                             # broad jaw angles under the ears
    "cheek/r-cheek-inner-decr|incr": -0.25, "cheek/l-cheek-inner-decr|incr": -0.25,
    "neck/measure-neck-height-decr|incr": -0.15,
    # leaner and more defined: less soft tissue over the jaw and cheeks, a narrower face, the jaw's bones showing
    "head/head-fat-decr|incr": -1.0,
    "head/head-scale-horiz-decr|incr": -0.12,
    "cheek/r-cheek-volume-decr|incr": -0.45, "cheek/l-cheek-volume-decr|incr": -0.45,
    "cheek/r-cheek-bones-decr|incr": 0.20, "cheek/l-cheek-bones-decr|incr": 0.20,
    "chin/chin-bones-decr|incr": 0.35,
    "forehead/forehead-temple-decr|incr": 0.20,
    "neck/measure-neck-circ-decr|incr": -0.45,            # a neck that lets the jawline show
    "eyes/r-eye-bag-decr|incr": -0.35, "eyes/l-eye-bag-decr|incr": -0.35,   # less puffy under the eyes
}

human_info = HumanService._create_default_human_info_dict()
human_info.update({
    "name": "PlayerHuman",
    "phenotype": phenotype,
    "skin_mhmat": f"{SKIN}/{SKIN}.mhmat",
    "skin_material_type": "ENHANCED_SSS",
    "eyes": "high-poly/high-poly.mhclo",
    "eyes_material_type": "PROCEDURAL_EYES",
    "eyebrows": "eyebrow001/eyebrow001.mhclo",            # thick, straight
    "eyelashes": "eyelashes01/eyelashes01.mhclo",          # short, natural
    "teeth": "teeth_base/teeth_base.mhclo",
    "tongue": "tongue01/tongue01.mhclo",
})
if HAIR:
    human_info["hair"] = f"{HAIR}/{HAIR}.mhclo"
# hazel-green eyes (MPFB's procedural eye shader, its defaults otherwise)
eye_settings_file = os.path.join(os.path.dirname(sys.modules["bl_ext.user_default.mpfb"].__file__), "data", "settings", "eye_settings.default.json")
with open(eye_settings_file) as f:
    eye_settings = json.load(f)
eye_settings["IrisMajorColor"] = [0.20, 0.24, 0.10, 1.0]
eye_settings["IrisMinorColor"] = [0.16, 0.10, 0.035, 1.0]
eye_settings["EyeWhiteColor"] = [0.86, 0.82, 0.78, 1.0]
human_info["eyes_material_settings"] = eye_settings


def target_entry(name, value):
    """A two-way MakeHuman target 'group/name-a|b' (negative: towards a) or a one-way one, as a preset's target entry."""
    if "|" in name:
        group, rest = name.split("/")
        stem, ends = rest.rsplit("-", 1)
        low, high = ends.split("|")
        name, value = f"{group}/{stem}-{high if value >= 0 else low}", abs(value)
    name = name.split("/")[1]
    if TargetService.target_full_path(name) is None:
        print(f"HUMAN missing target {name}")
    return {"target": name, "value": value}


# In the preset itself, so MPFB fits the eyes, brows, lashes and teeth to the final shape (loaded afterwards, the
# lashes were left floating off the lids it had moved).
human_info["targets"] = [target_entry(n, v) for n, v in targets.items()]
settings = HumanService.get_default_deserialization_settings()
settings["load_clothes"] = False
settings["subdiv_levels"] = 1
basemesh = HumanService.deserialize_from_dict(human_info, settings)



def finish_short04():
    """MPFB's slicked-back hair: a textured cap (good strand detail) with loose flat strips laid over it, which render as
    hard plastic ridges. The strips go; the near-black texture is warmed to dark brown and its grey sheen turned down."""
    hair = next(o for o in bpy.data.objects if o.name.endswith(".short04"))
    bm = bmesh.new()
    bm.from_mesh(hair.data)
    uv = bm.loops.layers.uv.active
    seen, strips = set(), []
    for start in bm.faces:
        if start in seen:
            continue
        seen.add(start)
        island, todo = [], [start]
        while todo:
            face = todo.pop()
            island.append(face)
            for edge in face.edges:
                for other in edge.link_faces:
                    if other not in seen:
                        seen.add(other)
                        todo.append(other)
        # the strips sit in the lower half of the texture; the cap reaches its top
        if max(loop[uv].uv.y for face in island for loop in face.loops) < 0.6:
            strips += island
    print(f"HUMAN hair: {len(strips)} of {len(bm.faces)} faces are loose strips, removed")
    bmesh.ops.delete(bm, geom=strips, context="FACES")
    bm.to_mesh(hair.data)
    bm.free()
    tree = hair.data.materials[0].node_tree
    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    colour = shader.inputs["Base Color"]
    tint = tree.nodes.new("ShaderNodeMix")
    tint.data_type, tint.blend_type = "RGBA", "MULTIPLY"
    tint.inputs[0].default_value = 1.0
    tint.inputs[7].default_value = (1.7, 1.05, 0.68, 1.0)
    tree.links.new(colour.links[0].from_socket, tint.inputs[6])
    tree.links.new(tint.outputs[2], colour)
    shader.inputs["Roughness"].default_value = 0.5
    shader.inputs["Specular IOR Level"].default_value = 0.12
    shader.inputs["Specular Tint"].default_value = (0.55, 0.36, 0.22, 1.0)      # hair's highlight takes its colour
    # the texture's strands as relief, so the highlight breaks up along them instead of lying on a smooth shell
    image = next(n for n in tree.nodes if n.type == "TEX_IMAGE")
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    bump.inputs["Distance"].default_value = 0.008
    tree.links.new(image.outputs["Color"], bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], shader.inputs["Normal"])


if HAIR == "short04":
    finish_short04()
print("HUMAN objects", sorted(o.name for o in bpy.data.objects))
os.makedirs(os.path.dirname(BLEND), exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=BLEND)
print(f"HUMAN saved {BLEND}")
