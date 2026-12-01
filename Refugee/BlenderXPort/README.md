# Refugee Exporter (Blender)

Exports Blender scenes to the Refugee engine: static meshes to `.rfmesh`, and skinned meshes with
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

Scene settings are set in Blender: **Scene properties > Refugee post processing** (the environment map folder, volumetric
lighting, and each post effect on or off with its settings) and, for each light, **Light properties > Refugee** (volumetric on or
off). The export writes them into `scene.json`, and copies the environment map into the folder under `environment\`.

**Geometry nodes** on a mesh object are exported as node graphs, not baked: `geonodes.json` holds each group (its nodes, settings,
values and links), the object's input values (a keyed input is sampled at every frame from its first key to its last), the fonts the
graphs use (`fonts\`) and the factors of the materials they set; the engine builds the mesh each frame. Only the nodes the engine has
are exported (see `geonodes_export.SUPPORTED`); an object whose group uses another node is baked instead, with a warning naming it.
The Python side needs the add-on reloaded after an edit (`refugee_xport.reload_plugin()`); a new module must also be added to
`_RELOADED` in `__init__.py`, which takes a Blender restart.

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
