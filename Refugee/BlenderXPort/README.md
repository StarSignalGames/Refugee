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
