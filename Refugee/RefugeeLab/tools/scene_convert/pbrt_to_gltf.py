"""Converts a pbrt (v2/v3/v4 style) scene to glTF with Blender, for testing.

Handled: Include/Import, AttributeBegin/End, Transform/ConcatTransform/Translate/Scale/Rotate,
NamedMaterial/MakeNamedMaterial/Material (colour or imagemap base colour), Texture (imagemap),
Shape "plymesh" and Shape "trianglemesh" (positions, indices, uvs). Object instances (ObjectBegin /
ObjectInstance) are skipped; lights and the camera are not exported.

Run with Blender in background mode:
  blender -b --factory-startup --python pbrt_to_gltf.py -- <main.pbrt> <out.gltf>
"""
import math
import os
import re
import sys

import bpy
from mathutils import Matrix

args = sys.argv[sys.argv.index("--") + 1:]
main_file, output = os.path.abspath(args[0]), os.path.abspath(args[1])
base = os.path.dirname(main_file)

TOKEN = re.compile(r'"[^"]*"|\[|\]|[^\s\[\]"]+')


def tokens(path):
    with open(path, encoding="latin-1") as f:
        for line in f:
            for t in TOKEN.findall(line.split("#", 1)[0]):
                yield t


def numbers(toks, i, count):
    """Reads `count` numbers, optionally in brackets. Returns (values, next index)."""
    bracketed = i < len(toks) and toks[i] == "["
    if bracketed:
        i += 1
    vals = []
    while len(vals) < count and i < len(toks):
        try:
            vals.append(float(toks[i]))
        except ValueError:
            break
        i += 1
    if bracketed and i < len(toks) and toks[i] == "]":
        i += 1
    return vals, i


def block(toks, i):
    """Reads a directive's parameters: `"type name" value` or `"type name" [values]`.
    Returns (dict name -> (type, [values as strings]), next index)."""
    params = {}
    while i < len(toks) and toks[i].startswith('"') and len(toks[i].strip('"').split()) == 2:
        kind, name = toks[i].strip('"').split()
        i += 1
        if i < len(toks) and toks[i] == "[":
            i += 1
            values = []
            while i < len(toks) and toks[i] != "]":
                values.append(toks[i].strip('"'))
                i += 1
            i += 1
        else:
            values = [toks[i].strip('"')] if i < len(toks) else []
            i += 1
        params[name] = (kind, values)
    return params, i


def floats(params, name):
    return [float(v) for v in params[name][1]] if name in params else None


class Scene:
    def __init__(self):
        self.ctm = Matrix.Identity(4)
        self.stack = []
        self.textures = {}  # texture name -> image file (relative to the scene folder)
        self.materials = {}  # named material -> its parameters
        self.material = None  # the current material: a name, or ("inline", params)
        self.in_object = 0
        self.shapes = []  # (kind, data, ctm, material)
        self.instances_skipped = 0

    def read(self, path):
        toks = list(tokens(path))
        here = os.path.dirname(path)
        i = 0
        while i < len(toks):
            t = toks[i]
            i += 1
            if t in ("Include", "Import"):
                self.read(os.path.join(here, toks[i].strip('"')))
                i += 1
            elif t in ("AttributeBegin", "TransformBegin"):
                self.stack.append((self.ctm.copy(), self.material))
            elif t in ("AttributeEnd", "TransformEnd"):
                if self.stack:
                    self.ctm, self.material = self.stack.pop()
            elif t == "WorldBegin":
                self.ctm = Matrix.Identity(4)
            elif t == "Transform":
                vals, i = numbers(toks, i, 16)
                self.ctm = Matrix([vals[0:4], vals[4:8], vals[8:12], vals[12:16]]).transposed()
            elif t == "ConcatTransform":
                vals, i = numbers(toks, i, 16)
                self.ctm = self.ctm @ Matrix([vals[0:4], vals[4:8], vals[8:12], vals[12:16]]).transposed()
            elif t == "Translate":
                vals, i = numbers(toks, i, 3)
                self.ctm = self.ctm @ Matrix.Translation(vals)
            elif t == "Scale":
                vals, i = numbers(toks, i, 3)
                self.ctm = self.ctm @ Matrix.Diagonal((vals[0], vals[1], vals[2], 1.0))
            elif t == "Rotate":
                vals, i = numbers(toks, i, 4)
                self.ctm = self.ctm @ Matrix.Rotation(math.radians(vals[0]), 4, (vals[1], vals[2], vals[3]))
            elif t == "NamedMaterial":
                self.material = toks[i].strip('"')
                i += 1
            elif t == "MakeNamedMaterial":
                name = toks[i].strip('"')
                params, i = block(toks, i + 1)
                self.materials[name] = params
            elif t == "Material":
                params, i = block(toks, i + 1)
                self.material = ("inline", params)
            elif t == "Texture":
                name = toks[i].strip('"')
                cls = toks[i + 2].strip('"')
                params, i = block(toks, i + 3)
                if cls == "imagemap" and "filename" in params:
                    self.textures[name] = params["filename"][1][0]
            elif t == "ObjectBegin":
                self.in_object += 1
                self.stack.append((self.ctm.copy(), self.material))
                i += 1
            elif t == "ObjectEnd":
                self.in_object = max(0, self.in_object - 1)
                if self.stack:
                    self.ctm, self.material = self.stack.pop()
            elif t == "ObjectInstance":
                self.instances_skipped += 1
                i += 1
            elif t == "Shape":
                kind = toks[i].strip('"')
                params, i = block(toks, i + 1)
                if self.in_object == 0:
                    self.shapes.append((kind, params, self.ctm.copy(), self.material))
            elif t == "LookAt":
                _, i = numbers(toks, i, 9)
            elif t in ("Camera", "Film", "Sampler", "Integrator", "PixelFilter", "Accelerator", "ColorSpace", "Option"):
                i += 1
                _, i = block(toks, i)
            elif t in ("LightSource", "AreaLightSource", "MakeNamedMedium", "MediumInterface"):
                i += 1
                _, i = block(toks, i)
            # Other tokens (WorldEnd, Attribute, comments already removed) are skipped.


def resolve(scene, material):
    """Returns (colour, texture file) for a shape's material."""
    if material is None:
        return (0.7, 0.7, 0.7), None
    if isinstance(material, tuple):
        params = material[1]
    else:
        params = scene.materials.get(material, {})
    colour = (0.7, 0.7, 0.7)
    texture = None
    for key in ("reflectance", "Kd"):
        if key in params:
            kind, values = params[key]
            if kind.startswith("texture") and values:
                texture = scene.textures.get(values[0])
            elif kind.startswith("color") or kind.startswith("rgb") or kind.startswith("spectrum"):
                try:
                    vals = [float(v) for v in values]
                    if len(vals) == 3:
                        colour = tuple(vals)
                except ValueError:
                    pass
            break
    return colour, texture


def make_material(name, colour, texture, cache):
    key = (name, colour, texture)
    if key in cache:
        return cache[key]
    mat = bpy.data.materials.new(name=name or "pbrt")
    mat.use_nodes = True
    principled = mat.node_tree.nodes.get("Principled BSDF")
    principled.inputs["Base Color"].default_value = (colour[0], colour[1], colour[2], 1.0)
    if texture and os.path.exists(os.path.join(base, texture)):
        image = bpy.data.images.load(os.path.join(base, texture), check_existing=True)
        node = mat.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        mat.node_tree.links.new(node.outputs["Color"], principled.inputs["Base Color"])
    cache[key] = mat
    return mat


def add_object(name, verts, faces, uvs, matrix, material):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    if uvs is not None and len(uvs) == len(verts):
        layer = mesh.uv_layers.new(name="UVMap")
        for loop in mesh.loops:
            layer.data[loop.index].uv = uvs[loop.vertex_index]
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.matrix_world = matrix
    return obj


def import_plymesh(path):
    before = set(bpy.data.objects)
    bpy.ops.wm.ply_import(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    return new[0] if new else None


def main():
    scene = Scene()
    scene.read(main_file)
    print("shapes:", len(scene.shapes), "instances skipped:", scene.instances_skipped, "textures:", len(scene.textures))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    cache = {}
    imported = 0
    for index, (kind, params, matrix, material) in enumerate(scene.shapes):
        colour, texture = resolve(scene, material)
        mat = make_material(str(material if not isinstance(material, tuple) else "inline"), colour, texture, cache)
        if kind == "plymesh" and "filename" in params:
            path = os.path.join(base, params["filename"][1][0])
            if not os.path.exists(path):
                print("missing", path)
                continue
            obj = import_plymesh(path)
            if obj is None:
                continue
            obj.matrix_world = matrix
            obj.data.materials.clear()
            obj.data.materials.append(mat)
        elif kind == "trianglemesh" and "P" in params:
            p = floats(params, "P")
            verts = [tuple(p[k:k + 3]) for k in range(0, len(p) - 2, 3)]
            idx = [int(v) for v in params["indices"][1]] if "indices" in params else list(range(len(verts)))
            faces = [tuple(idx[k:k + 3]) for k in range(0, len(idx) - 2, 3)]
            uv_name = next((n for n in ("uv", "st") if n in params), None)
            uvs = None
            if uv_name:
                t = floats(params, uv_name)
                uvs = [tuple(t[k:k + 2]) for k in range(0, len(t) - 1, 2)]
            add_object(f"tri_{index}", verts, faces, uvs, matrix, mat)
        else:
            continue
        imported += 1
    print("imported", imported)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=output, export_format="GLTF_SEPARATE", export_image_format="AUTO", export_apply=True)
    print("exported", output)


main()


def fix_texcoords(path):
    """Blender can write texCoord -1 for textures without UVs; glTF requires an index >= 0."""
    import json

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "texCoord" and isinstance(value, int) and value < 0:
                    node[key] = 0
                else:
                    walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(data)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)


fix_texcoords(output)
