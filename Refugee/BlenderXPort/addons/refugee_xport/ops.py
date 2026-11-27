"""The export operator, its File > Export entry, and the live-reload operator."""

import os
import sys

import bpy
from bpy.props import StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ExportHelper

from . import collect, collect_skeletal, skeletal
from . import format as rfmt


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


_classes = (EXPORT_OT_refugee_mesh, EXPORT_OT_refugee_skeletal, REFUGEE_OT_reload)


def register():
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
