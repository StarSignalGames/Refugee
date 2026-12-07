# Refugee Exporter (Blender)

Exports Blender scenes to NanoEngine: static meshes to `.rfmesh`, and skinned meshes with
their rig and animations to `.rfskel`. Install once; after that, edits to the files in this folder
take effect after a reload, with no reinstall.

## Install (once)

1. In Blender, open **Edit > Preferences > File Paths**.
2. Under **Script Directories**, add `C:\StarSignal\Refugee\BlenderXPort`.
3. Open **Edit > Preferences > Add-ons**, search for "Refugee", and tick **Refugee Exporter**.

## Use

**File > Export > Refugee Mesh (.rfmesh)** writes every static mesh object in the scene to the
file you choose. Empties, cameras and lights are skipped, and so are meshes deformed by an
armature (those belong in a `.rfskel`). Modifiers are applied. Texture paths are stored for each
material's Base Color image, relative to the exported file when possible.

**File > Export > Refugee Skeletal (.rfskel)** writes one armature (the active one, or the only
one in the scene) with:

- every mesh it deforms (Armature modifier, or parented with Armature deform), merged into one
  mesh in its rest pose, with up to four bone weights per vertex (from the vertex groups named
  after bones);
- the skeleton: each bone's parent, rest transform and inverse bind matrix;
- every action that animates its bones, each as a separate named clip, sampled at the scene's
  frame rate over the action's frame range (its manual range if set). Constraints, IK and drivers
  are baked into the samples.

**File > Export > Refugee Scene (folder)** exports the whole scene into a folder, which must be empty
(it is created if missing; choose the folder in the file browser):

- `scene.json`: the scene graph. Every object becomes a node with its name, type (`empty`, `mesh`,
  `skeletal`, `camera` or `light`), parent, and local transform (translation, quaternion, scale; a
  node without an exported parent holds its world transform). Cameras carry their field of view and
  clip planes; lights carry kind, colour, energy, radius, spot angle and range. Blender's own
  coordinates (Z up, metres).
- `<name>.rfmesh`: one file per unique mesh (a mesh shared by several objects is one file, and each
  object is a node that places it). Format version 2: each submesh also carries its material's
  factors from the Principled BSDF (base colour, emission colour and strength, metallic, roughness),
  so colours and glow come through. Version 1 files still load.
- `<name>.rfskel`: one file per armature that deforms meshes (the same as Refugee Skeletal).
- `scene.rfanim`: every node that has keyframes (its own action, or its camera or light data's),
  sampled at every frame of the scene's range (widened to any action that runs past it), so all the
  tracks are in sync: translation, rotation, scale, and for cameras the lens and sensor, for lights
  the colour and energy. Skeletal bones are not in here (they are in each `.rfskel`).

The scene must have exactly one camera: the scene's camera (Scene properties) is used when there
are several. Without one the export stops. Format details: `addons
efugee_xport\scenefmt.py`.

Logo test scene: `scenes\make_logo_scene.py` builds "Star Signal presents Antony Wells" (each word a
separate mesh, one animated camera moving from word to word, animated lights) and exports it:

```
"C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" -b --factory-startup --python BlenderXPort/scenes/make_logo_scene.py -- RefugeeSceneTest/assets/logo
```

Nano Engine intro: `scenes/make_nanoengine_scene.py` builds it from `scenes/Intro3.blend` (the letters' fall is simulated with
Blender's rigid bodies and baked to keyframes; it has no "presents" card, as it plays after the studio intro), saves `scenes/NanoEngine.blend` and exports to `RefugeeGame/assets/scenes/NanoEngine`,
which the game plays (the Scene Test app's bundled copy is an earlier one). Run it from Blender's Text Editor, or with `blender -b --python` (with the add-on
installed). It rebuilds both from scratch, so hand edits to the .blend or that folder are replaced.

Scene settings are set in Blender: **Scene properties > Refugee post processing** (the environment map folder, volumetric
lighting, and each post effect on or off with its settings) and, for each light, **Light properties > Refugee** (volumetric on or
off). The export writes them into `scene.json`, and copies the environment map into the folder under `environment\`.

**The sky system**: tick **Scene properties > Refugee sky** to have the scene lit by the engine's procedural sky, which also
draws it: time, day and latitude, haze and alien air, a second sun, a moon, and cloud layers. Its suns and moons are the
directional lights (the scene needs no sun lamp) and Blender +Y is the sky's north. It is written to `scene.json` as
`settings.sky` (`null` when off) and read into `SceneSettings::sky`; the game state makes the `Sky` from it and applies and
draws it (see `RefugeeGame/src/states/intro_cine.rs`). The values are not animated.

**Skinned characters** in a scene export load with the scene: each character's first clip runs from the scene's first frame
and is posed by `SceneInstance::apply`. `.rfskel` version 2 carries each submesh's material factors, as `.rfmesh` does;
version 3 adds the alpha cutoff, for hair cards (versions 1 and 2 still load).

**The player character** is built by `scenes/make_player_character.py` (with `sdf_sculpt.py`, `make_player_finish.py` and
`make_player_rig.py`) into `scenes/Characters/Player/Player.blend`, after the concept art in `Concept Art/Characters/Player/`.
He is sculpted as signed-distance fields (OpenVDB), the sculpts kept in the file's hidden "Sculpt" collection; reduced to game
meshes (about 114k triangles); unwrapped and baked with Cycles (colour, normal, roughness and occlusion maps in `textures/`);
and rigged (54 deforming bones with five-finger hands and eyes, plus IK foot, knee, hand and elbow controls). The cinematic
appends his "Player" collection and animates him with `scenes/introcine_player.py`. Run with Blender's own launcher:
`~/Downloads/blender53/blender-launcher -b --python BlenderXPort/scenes/make_player_character.py` (about 4 minutes;
`PLAYER_PREVIEW=<folder>` also renders preview pictures). The script replaces Player.blend, so hand edits to it are lost.
Every build adds an entry to `scenes/Characters/Player/UPDATES.md` (newest first: what changed, his measurements, joints,
and a checklist of what to redo); say what changed with `PLAYER_NOTE="..."`. Anything that uses the character should check
that log and refresh itself (re-export the cinematic, re-check framing).

**Texture coordinates**: the exporter writes v as 1 - v (Blender puts v = 0 at the bottom of an image; the engine, like
Vulkan and glTF, at the top). Exports made before this fix had every texture upside down. Normal maps baked in Blender need
their green flipped for the engine (the player's bakes do this).

**Opening cinematic**: `scenes/make_introcine_scene.py` builds `scenes/IntroCine.blend` and exports it to
`RefugeeGame/assets/scenes/IntroCine`, cut to the narration (its shot times are in the script's header). The game plays it on
New Game. It replaces the .blend and the folder, so hand edits to them are lost. Run it with
`blender -b --python BlenderXPort/scenes/make_introcine_scene.py`; `REFUGEE_CINE=1` starts the game in it, and
`REFUGEE_CINE_SHOTS="4,31,60" REFUGEE_CINE_OUT=<folder>` saves those moments as PNGs and quits.

**Geometry nodes** on a mesh object are exported as node graphs, not baked: `geonodes.json` holds each group (its nodes, settings,
values and links), the object's input values (a keyed input is sampled at every frame from its first key to its last), the fonts the
graphs use (`fonts\`) and the factors of the materials they set; the engine builds the mesh each frame. Only the nodes the engine has
are exported (see `geonodes_export.SUPPORTED`); an object whose group uses another node is baked instead, with a warning naming it.
The Python side needs the add-on reloaded after an edit (`refugee_xport.reload_plugin()`); a new module must also be added to
`_RELOADED` in `__init__.py`, which takes a Blender restart.

**The city** in the cinematic: `scenes/city_towers.py` holds twelve tower designs and five tileable PBR facade sets (glass,
ivory, pearl, gold, garden). `scenes/make_city_impostors.py` renders the designs in Cycles into an impostor atlas (colour with
ambient occlusion and a cut-out alpha, normals, roughness, metallic, emission) in `scenes/CityAssets/`; run it before the
cinematic's script whenever the towers or facades change. The near city is real towers; past ~480 m it is about 1100
impostor cards facing the ridge, all in one mesh. `.rfmesh` version 3 carries each submesh's alpha cutoff (a material whose
Principled Alpha is fed by an image's alpha is a cut-out); versions 1 and 2 still load.

**Textured geometry-node materials**: a material a geometry-nodes graph sets can have an image on its Principled Base Color; the
image and the maps named after it (`_Normal`, `_Roughness`, `_Emission`, ...) are copied to the export's `textures/` and named in
`geonodes.json` (`textures`). The engine lays the texture flat across the whole of what the graph makes (u left to right, v top
down), as the REFUGEE title's jungle-to-circuit texture is. An `_Emission` map beside any colour texture is now found by name too.

**Animating post effects:** right-click any value in that panel (for example Bloom > Intensity) and choose **Insert Keyframe**,
then key it at other frames as usual. A switch (an effect's on/off box) can be keyed too. The export samples every keyed value at each
frame of the scene and writes the ones that change into `post.rfpanim` (named in `scene.json` under `settings.animation`). The
engine applies them as the scene plays: a number is blended between frames, while a switch, an int, an enum or a bool takes the
nearer frame. Values that are never keyed stay as the panel has them.

The live scene is built through Blender MCP and saved as `scenes\Logo Scene.blend` at the repository root; that is the one to edit.
The Refugee Scene Test app (`cargo run -p refugee_scene_test`) opens the export in `RefugeeSceneTest\assets\logo`.

A scene can mix both: export the static set as `.rfmesh` and each character as its own `.rfskel`.
For a clip that loops, make its last frame match its first.

## Example scene

`scenes\make_skeletaltest.py` builds the lab's skeletal test from scratch in background Blender (a
floor, and a low-poly figure with a 13-bone rig and the clips Idle, Walk and Wave) and exports it:

```
"C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" -b --factory-startup --python BlenderXPort/scenes/make_skeletaltest.py -- RefugeeLab/assets/skeletaltest
```

It also saves `skeletaltest.blend` next to the exports, to open and edit.

## Live development

After editing any file in `addons\refugee_xport\` (except `__init__.py`), run
**Reload Refugee Exporter** from F3 search. Changes apply immediately. Edits to `__init__.py`
need a Blender restart.

## Formats

See the docstrings at the top of `addons\refugee_xport\format.py` (`.rfmesh`, magic `RFMS`) and
`addons\refugee_xport\skeletal.py` (`.rfskel`, magic `RFSK`). The engine's loaders
(`scene/rfmesh.rs`, `scene/rfskel.rs`) read the same layouts.

## Tests (no Blender needed)

```
python -m unittest discover -s tests -v
```

`test_format.py` and `test_skeletal.py` cover the mesh and skeletal files; `test_scene_format.py` covers scene.json and
`scene.rfanim`.

## Game properties and levels

An object's custom properties named `rf_*` are written into its node in `scene.json` (`props`, without the prefix) and read
into `SceneNode::props`. The game's levels use them: each cube empty with `rf_type` is a collision box, trigger, camera zone
and so on (the types are listed at the top of `RefugeeGame/src/gameplay/level.rs`). After updating the add-on, run **Reload
Refugee Exporter** in an open Blender.

**Level 1**: `scenes/make_level1_verdant.py` builds `scenes/Level1_Verdant.blend` and exports it to
`RefugeeGame/assets/levels/level1_verdant` (zone A1 so far). The script is the source: hand edits to the .blend or the folder
are replaced. `REFUGEE_LEVEL=level1_verdant` starts the game in it; `REFUGEE_LEVEL_SHOTS="6:-0.3,37:0:crawl,66:2.6"
REFUGEE_LEVEL_OUT=<folder>` saves pictures at those places and quits.
