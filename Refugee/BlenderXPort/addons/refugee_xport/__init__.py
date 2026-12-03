"""Refugee exporter: writes Blender meshes in the Refugee .rfmesh format, armatures with
their skinned meshes and animations in the .rfskel format, and whole scenes (see scenefmt.py).

Live development: the code is loaded straight from the repository, so after editing a file,
run "Reload Refugee Exporter" from F3 search and the changes take effect without restarting
Blender.
"""

bl_info = {
    "name": "Refugee Exporter",
    "author": "Star Signal Games",
    "version": (0, 3, 0),
    "blender": (5, 2, 0),
    "location": "File > Export > Refugee Mesh (.rfmesh) / Refugee Skeletal (.rfskel)",
    "description": "Export static meshes (.rfmesh), skinned meshes with rig and animations (.rfskel), and whole scenes to a folder (scene.json, meshes, skeletal, scene animation) for NanoEngine",
    "category": "Import-Export",
}

import importlib
import sys

from . import ops

# Modules reloaded by reload_plugin(), dependencies first. ops is last because it uses the others.
_RELOADED = ("format", "skeletal", "collect", "collect_skeletal", "scenefmt", "settings", "geonodes_export", "collect_scene", "ops")


def reload_plugin():
    """Unregister, re-import the code modules from disk, then register again.

    Edits to this file (__init__.py) need a Blender restart; the other modules reload in place.
    """
    package = sys.modules[__name__]
    package.ops.unregister()
    for name in _RELOADED:
        importlib.reload(importlib.import_module(f"{__name__}.{name}"))
    package.ops.register()


def register():
    ops.register()


def unregister():
    ops.unregister()
