"""The export operator, its File > Export entry, and the live-reload operator."""

import os
import sys

import bpy
from bpy.props import BoolProperty, StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ExportHelper

from . import collect, collect_scene, collect_skeletal, settings, skeletal
from . import format as rfmt
from . import scenefmt as sf


class EXPORT_OT_refugee_mesh(Operator, ExportHelper):
    """Export the scene's meshes to a Refugee .rfmesh file"""

    bl_idname = "export_scene.refugee_rfmesh"
    bl_label = "Export Refugee Mesh"

    filename_ext = ".rfmesh"
    filter_glob: StringProperty(default="*.rfmesh", options={"HIDDEN"})

    def execute(self, context):
        output_dir = os.path.dirname(os.path.abspath(self.filepath))
        try:
            meshes, warnings = collect.collect_scene(context, output_dir)
        except Exception as error:  # report anything unexpected instead of failing silently
            self.report({"ERROR"}, f"Could not read the scene: {error}")
            return {"CANCELLED"}
        for warning in warnings:
            self.report({"WARNING"}, warning)
        if not meshes:
            self.report({"ERROR"}, "No mesh objects to export")
            return {"CANCELLED"}
        try:
            data = rfmt.to_bytes(meshes)  # build everything first, so a failure writes no file
            with open(self.filepath, "wb") as out:
                out.write(data)
        except (rfmt.FormatError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Exported {len(meshes)} meshes to {self.filepath}")
        return {"FINISHED"}


class EXPORT_OT_refugee_skeletal(Operator, ExportHelper):
    """Export an armature, the meshes it deforms and all its animations to a Refugee .rfskel file"""

    bl_idname = "export_scene.refugee_rfskel"
    bl_label = "Export Refugee Skeletal"

    filename_ext = ".rfskel"
    filter_glob: StringProperty(default="*.rfskel", options={"HIDDEN"})

    def execute(self, context):
        armature = collect_skeletal.find_armature(context)
        if armature is None:
            self.report({"ERROR"}, "Select the armature to export (or have exactly one in the scene)")
            return {"CANCELLED"}
        output_dir = os.path.dirname(os.path.abspath(self.filepath))
        try:
            data, warnings = collect_skeletal.collect_armature(context, armature, output_dir)
            raw = skeletal.to_bytes(data)  # build everything first, so a failure writes no file
        except (ValueError, skeletal.FormatError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        except Exception as error:  # report anything unexpected instead of failing silently
            self.report({"ERROR"}, f"Could not read the armature: {error}")
            return {"CANCELLED"}
        for warning in warnings:
            self.report({"WARNING"}, warning)
        try:
            with open(self.filepath, "wb") as out:
                out.write(raw)
        except OSError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        clips = ", ".join(a.name for a in data.animations) or "none"
        self.report(
            {"INFO"},
            f"Exported {armature.name!r}: {len(data.bones)} bones, {data.vertex_count} vertices, animations: {clips}",
        )
        return {"FINISHED"}


class EXPORT_OT_refugee_scene(Operator):
    """Export the whole scene to an empty folder: scene.json (every node, the camera, the lights), one .rfmesh per unique mesh, one
    .rfskel per armature that deforms meshes, and scene.rfanim (every animated node, sampled in sync)"""

    bl_idname = "export_scene.refugee_scene"
    bl_label = "Export Refugee Scene"

    directory: StringProperty(subtype="DIR_PATH")
    filter_folder: BoolProperty(default=True, options={"HIDDEN"})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        folder = os.path.abspath(bpy.path.abspath(self.directory))
        if not folder or folder == os.path.abspath(os.sep):
            self.report({"ERROR"}, "Choose a folder for the scene export")
            return {"CANCELLED"}
        if os.path.isfile(folder):
            folder = os.path.dirname(folder)  # a file was chosen: export into the folder it is in
        if os.path.isdir(folder) and os.listdir(folder):
            self.report({"ERROR"}, f"The folder is not empty: {folder}. Choose an empty folder for the scene export")
            return {"CANCELLED"}
        try:
            export = collect_scene.collect_scene(context, folder)  # everything is built first, so a failure writes no files
        except sf.SceneError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        except (rfmt.FormatError, skeletal.FormatError, ValueError) as error:
            self.report({"ERROR"}, f"Could not export the scene: {error}")
            return {"CANCELLED"}
        except Exception as error:  # report anything unexpected instead of failing silently
            self.report({"ERROR"}, f"Could not read the scene: {error}")
            return {"CANCELLED"}
        for warning in export.warnings:
            self.report({"WARNING"}, warning)
        try:
            os.makedirs(folder, exist_ok=True)
            for name, data in export.files.items():
                path = os.path.join(folder, name)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as out:
                    out.write(data)
        except OSError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report(
            {"INFO"},
            f"Exported {export.node_count} nodes, {export.mesh_count} meshes, {export.skeletal_count} skeletal, "
            f"{export.track_count} animated nodes to {folder}",
        )
        return {"FINISHED"}


class REFUGEE_OT_reload(Operator):
    """Reload the Refugee exporter's code from disk, without restarting Blender"""

    bl_idname = "refugee_xport.reload"
    bl_label = "Reload Refugee Exporter"

    def execute(self, context):
        package = sys.modules[__package__]
        package.reload_plugin()
        self.report({"INFO"}, "Refugee exporter reloaded")
        return {"FINISHED"}


def _menu_draw(self, context):
    self.layout.operator(EXPORT_OT_refugee_mesh.bl_idname, text="Refugee Mesh (.rfmesh)")
    self.layout.operator(EXPORT_OT_refugee_skeletal.bl_idname, text="Refugee Skeletal (.rfskel)")
    self.layout.operator(EXPORT_OT_refugee_scene.bl_idname, text="Refugee Scene (folder)")


_classes = (EXPORT_OT_refugee_mesh, EXPORT_OT_refugee_skeletal, EXPORT_OT_refugee_scene, REFUGEE_OT_reload)


def register():
    settings.register()
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_export.append(_menu_draw)


def unregister():
    try:
        bpy.types.TOPBAR_MT_file_export.remove(_menu_draw)
    except (RuntimeError, ValueError):
        pass  # not registered (for example, a reload after a failed register)
    for cls in reversed(_classes):
        if cls.is_registered:
            bpy.utils.unregister_class(cls)
    settings.unregister()
