"""Exports Blender geometry nodes for the engine to evaluate: each node group as a graph (nodes, their settings, their input values and
links), each object's input values (fixed, or one number per frame where keyed), the fonts the graphs use and the factors of the
materials they set. Written as `geonodes.json` (and `fonts/`) beside scene.json; the engine's scene/geonodes/ reads it.

Only the nodes the engine implements are exported (SUPPORTED, kept in step with the engine's list). A group that uses another is not
exported as geometry nodes: the exporter bakes that object instead (see collect_scene). Needs bpy.
"""

import json
import os
import re

import bpy

from .collect import _texture_path, material_factors

# Kept in step with NanoEngine/src/scene/geonodes/mod.rs (SUPPORTED).
SUPPORTED = {
    "NodeGroupInput",
    "NodeGroupOutput",
    "GeometryNodeStringToCurves",
    "GeometryNodeInputSceneTime",
    "GeometryNodeInputIndex",
    "GeometryNodeInputPosition",
    "GeometryNodeInputNamedAttribute",
    "ShaderNodeMath",
    "ShaderNodeVectorMath",
    "ShaderNodeMix",
    "ShaderNodeCombineXYZ",
    "ShaderNodeSeparateXYZ",
    "FunctionNodeRandomValue",
    "GeometryNodeTranslateInstances",
    "GeometryNodeStoreNamedAttribute",
    "GeometryNodeRealizeInstances",
    "GeometryNodeBoundBox",
    "GeometryNodeFillCurve",
    "GeometryNodeExtrudeMesh",
    "GeometryNodeSetMaterial",
    "GeometryNodeResampleCurve",
    "GeometryNodeTrimCurve",
    "GeometryNodeCurvePrimitiveCircle",
    "GeometryNodeCurveToMesh",
    "GeometryNodeMeshToCurve",
    "GeometryNodeDeleteGeometry",
    "GeometryNodeTransform",
    "GeometryNodeJoinGeometry",
    "GeometryNodePoints",
    "GeometryNodeSetPosition",
    "GeometryNodeMeshIcoSphere",
    "GeometryNodeInstanceOnPoints",
}

# Node properties that are layout or UI, not settings.
_SKIP_PROPS = {"rna_type", "name", "label", "location", "location_absolute", "width", "height", "dimensions", "select", "show_options",
               "show_preview", "show_texture", "hide", "mute", "color", "use_custom_color", "warning_propagation", "color_tag", "bl_idname",
               "bl_label", "bl_description", "bl_icon", "bl_static_type", "type"}


def fcurves(idblock):
    """The F-curves of an ID's action, in either the old or the slotted-action API."""
    anim = getattr(idblock, "animation_data", None)
    if anim is None or anim.action is None:
        return []
    action = anim.action
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    curves = []
    slot = getattr(anim, "action_slot", None)
    for layer in action.layers:
        for strip in layer.strips:
            bag = strip.channelbag(slot) if slot is not None else None
            if bag is not None:
                curves.extend(bag.fcurves)
    return curves


def active_modifier(obj):
    """The object's geometry nodes modifier (the first enabled one with a group), or None."""
    for modifier in obj.modifiers:
        if modifier.type == "NODES" and modifier.node_group is not None and modifier.show_render:
            return modifier
    return None


def unsupported_nodes(group):
    """The names of the nodes in the group the engine cannot evaluate (empty when it can evaluate the whole group)."""
    return [f"{n.name} ({n.bl_idname})" for n in group.nodes if n.bl_idname not in SUPPORTED]


def _node_props(node):
    props = {}
    for prop in node.bl_rna.properties:
        if prop.identifier in _SKIP_PROPS or prop.type not in ("BOOLEAN", "INT", "FLOAT", "STRING", "ENUM") or getattr(prop, "is_array", False):
            continue
        value = getattr(node, prop.identifier, None)
        if isinstance(value, (bool, int, float, str)):
            props[prop.identifier] = value
    return props


def _socket_value(socket, used):
    """The constant an unlinked input holds, as JSON, or None for a socket that has none (geometry)."""
    kind = socket.bl_idname
    if kind == "NodeSocketMaterial":
        material = socket.default_value
        if material is not None:
            used["materials"].add(material.name)
        return {"material": material.name if material is not None else None}
    if kind == "NodeSocketFont":
        font = socket.default_value
        if font is not None:
            used["fonts"][font.name] = font
        return {"font": font.name if font is not None else None}
    if not hasattr(socket, "default_value"):
        return None
    value = socket.default_value
    if isinstance(value, (bool, int, float, str)):
        return value
    try:
        return [float(v) for v in value]
    except TypeError:
        return None


def serialize_group(group, used):
    """The group as a JSON-able graph. `used` collects the materials and fonts it refers to."""
    nodes = []
    for node in group.nodes:
        inputs = {}
        for socket in node.inputs:
            if not socket.enabled:
                continue
            if socket.is_linked:
                links = [[l.from_node.name, l.from_socket.identifier] for l in socket.links if not l.is_muted and l.is_valid]
                if links:
                    inputs[socket.identifier] = {"links": links}
                    continue
            value = _socket_value(socket, used)
            if value is not None:
                inputs[socket.identifier] = {"value": value}
        nodes.append({"name": node.name, "type": node.bl_idname, "props": _node_props(node), "inputs": inputs})
    interface = [{"name": item.name, "id": item.identifier} for item in group.interface.items_tree if item.item_type == "SOCKET" and item.in_out == "INPUT"]
    return {"inputs": interface, "nodes": nodes}


def object_binding(obj, modifier):
    """The object's input values for its group: {"group": name, "inputs": {identifier: value, or {"frame_start", "values"} when keyed}}.
    A keyed value is the F-curve evaluated at every frame from its first key to its last (it holds its end values outside)."""
    keyed = {}
    for curve in fcurves(obj):
        if curve.data_path.startswith("modifiers[") and ".inputs." in curve.data_path:
            identifier = curve.data_path.split(".inputs.")[1].split(".")[0]
            keyed[identifier] = curve
    inputs = {}
    for item in modifier.node_group.interface.items_tree:
        if item.item_type != "SOCKET" or item.in_out != "INPUT" or item.socket_type == "NodeSocketGeometry":
            continue
        identifier = item.identifier
        curve = keyed.get(identifier)
        if curve is not None and len(curve.keyframe_points) > 0:
            first = int(round(min(k.co.x for k in curve.keyframe_points)))
            last = int(round(max(k.co.x for k in curve.keyframe_points)))
            inputs[identifier] = {"frame_start": first, "values": [float(curve.evaluate(f)) for f in range(first, last + 1)]}
            continue
        try:
            value = getattr(modifier.properties.inputs, identifier).value
        except AttributeError:
            continue
        if isinstance(value, (bool, int, float, str)):
            inputs[identifier] = value
        else:
            try:
                inputs[identifier] = [float(v) for v in value]
            except TypeError:
                pass
    return {"group": modifier.node_group.name, "inputs": inputs}


def peak_frame(material):
    """The frame where the material's keyed values are highest (its glow at its brightest), or None when it is not animated."""
    tree = material.node_tree if material.use_nodes else None
    curves = fcurves(tree) if tree is not None else []
    keys = sorted({int(round(k.co.x)) for c in curves for k in c.keyframe_points})
    if not keys:
        return None
    return max(keys, key=lambda f: sum(c.evaluate(f) for c in curves))


def _bezier_points(spline, resolution):
    """A Bezier spline as a polyline: each segment sampled `resolution` times."""
    from mathutils import geometry

    points = spline.bezier_points
    count = len(points)
    segments = count if spline.use_cyclic_u else count - 1
    out = []
    for i in range(segments):
        a, b = points[i], points[(i + 1) % count]
        samples = geometry.interpolate_bezier(a.co, a.handle_right, b.handle_left, b.co, resolution + 1)
        out.extend([[v.x, v.y, v.z] for v in samples[:-1]])
    if not spline.use_cyclic_u and count:
        end = points[-1].co
        out.append([end.x, end.y, end.z])
    return out


def _factor_source(data, name):
    """A curve's bevel factor: its value, or {"frame_start", "values"} (one per frame from its first key to its last) when keyed."""
    for curve in fcurves(data):
        if curve.data_path == name and len(curve.keyframe_points) > 0:
            first = int(round(min(k.co.x for k in curve.keyframe_points)))
            last = int(round(max(k.co.x for k in curve.keyframe_points)))
            return {"frame_start": first, "values": [float(curve.evaluate(f)) for f in range(first, last + 1)]}
    return float(getattr(data, name))


def curve_binding(obj, used):
    """A curve object with a round bevel as a binding the engine draws itself (a tube along the curve, drawn from the bevel factor
    start to end), or None when it uses something the engine does not draw (an extrusion, a bevel object, a taper, a NURBS spline)."""
    if obj.type != "CURVE":
        return None
    data = obj.data
    if data.bevel_depth <= 0 or data.extrude != 0 or data.bevel_mode != "ROUND" or data.bevel_object is not None or data.taper_object is not None:
        return None
    splines = []
    for spline in data.splines:
        if spline.type == "POLY":
            points = [[p.co.x, p.co.y, p.co.z] for p in spline.points]
        elif spline.type == "BEZIER":
            points = _bezier_points(spline, data.resolution_u)
        else:
            return None
        splines.append({"points": points, "cyclic": bool(spline.use_cyclic_u)})
    if not splines:
        return None
    material = obj.material_slots[0].material if obj.material_slots else None
    if material is not None:
        used["materials"].add(material.name)
    return {
        "splines": splines,
        "bevel_depth": float(data.bevel_depth),
        "resolution": int(data.bevel_resolution),
        "material": material.name if material is not None else None,
        "start": _factor_source(data, "bevel_factor_start"),
        "end": _factor_source(data, "bevel_factor_end"),
    }


def strength_track(material):
    """The material's keyed emission strength, as {"frame_start", "values"} (one value per frame from its first key to its last; the
    last holds), or None when the strength is not keyed. Reads the Strength of an Emission shader, or a Principled BSDF's Emission
    Strength."""
    tree = material.node_tree if material is not None and material.use_nodes else None
    if tree is None:
        return None
    for curve in fcurves(tree):
        found = re.match(r'nodes\["(.+)"\]\.inputs\[(\d+)\]\.default_value', curve.data_path)
        if not found or len(curve.keyframe_points) == 0:
            continue
        node = tree.nodes.get(found.group(1))
        index = int(found.group(2))
        if node is None or index >= len(node.inputs) or node.inputs[index].name not in ("Strength", "Emission Strength"):
            continue
        first = int(round(min(k.co.x for k in curve.keyframe_points)))
        last = int(round(max(k.co.x for k in curve.keyframe_points)))
        return {"frame_start": first, "values": [float(curve.evaluate(f)) for f in range(first, last + 1)]}
    return None


class Library:
    """What the exported geometry nodes need besides the objects: the groups, fonts and materials."""

    def __init__(self):
        self.groups = {}
        self.used = {"materials": set(), "fonts": {}}
        self.strengths = {}  # material name -> its keyed emission strength (see strength_track)

    def track(self, material):
        """Notes a material the export uses: if its emission strength is keyed, the engine will play it. Returns whether it is."""
        if material is None:
            return False
        if material.name not in self.strengths:
            track = strength_track(material)
            if track is None:
                return False
            self.strengths[material.name] = track
        return True

    def add_group(self, group):
        if group.name not in self.groups:
            self.groups[group.name] = serialize_group(group, self.used)

    def files(self, scene, warnings):
        """(file name -> bytes) for geonodes.json and the fonts. The materials' factors are read here, at each material's peak frame."""
        files = {}
        fonts = {}
        for name, font in self.used["fonts"].items():
            path = os.path.normpath(bpy.path.abspath(font.filepath)) if font.filepath else ""
            if font.packed_file is not None:
                data = bytes(font.packed_file.data)
            elif os.path.isfile(path):
                with open(path, "rb") as source:
                    data = source.read()
            else:
                warnings.append(f"font {name!r} not found: {path}")
                continue
            file_name = "fonts/" + os.path.basename(path or name).replace(" ", "_")
            files[file_name] = data
            fonts[name] = file_name
        materials = {}
        textures = {}
        for name in sorted(self.used["materials"]):
            # A material whose colour is an image: the image goes with the export, and so do the maps named after it (its
            # normal, roughness, emission ...), which the engine finds by name.
            material = bpy.data.materials.get(name)
            path = _texture_path(material, warnings) if material is not None else ""
            if not path:
                continue
            folder, base = os.path.split(path)
            stem = os.path.splitext(base)[0]
            prefix = stem
            for token in ("_BaseColor", "_Base_Color", "_Albedo", "_Diffuse", "_Color", "_Colour"):
                if stem.lower().endswith(token.lower()):
                    prefix = stem[: -len(token)]
            for file in sorted(os.listdir(folder)):
                if file.startswith(prefix + "_") or file == base:
                    with open(os.path.join(folder, file), "rb") as source:
                        files["textures/" + file] = source.read()
            textures[name] = "textures/" + base
        original = scene.frame_current
        for name in sorted(self.used["materials"]):
            material = bpy.data.materials.get(name)
            if material is None:
                continue
            frame = peak_frame(material)
            if frame is not None:
                scene.frame_set(frame)
            materials[name] = list(material_factors(material))
        scene.frame_set(original)
        for name in self.used["materials"]:
            self.track(bpy.data.materials.get(name))
        document = {"version": 1, "fonts": fonts, "materials": materials, "material_strength": self.strengths, "groups": self.groups,
                    "textures": textures}
        files["geonodes.json"] = (json.dumps(document, indent=1) + "\n").encode("utf-8")
        return files
