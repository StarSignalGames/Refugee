"""Reads the open Blender scene into MeshData for the .rfmesh writer. Needs bpy."""

import os

import bpy

from . import format as rfmt

# Position, normal and uv are rounded to this many decimals when matching vertices, so that
# float noise does not split a vertex that should be shared.
_KEY_DECIMALS = 5


def _texture_path(material, warnings):
    """The colour texture file behind a material's Base Color, or '' if there is none."""
    if material is None or not material.use_nodes or material.node_tree is None:
        return ""
    principled = next((n for n in material.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if principled is None:
        return ""
    base_color = principled.inputs.get("Base Color")
    if base_color is None or not base_color.is_linked:
        return ""
    source = base_color.links[0].from_node
    if source.bl_idname != "ShaderNodeTexImage" or source.image is None:
        return ""
    image = source.image
    path = bpy.path.abspath(image.filepath, library=image.library)
    if not path or not os.path.isfile(path):
        warnings.append(f"texture not found for material {material.name!r}: {image.filepath}")
        return ""
    return os.path.normpath(path)


def _socket_value(principled, name, default):
    socket = principled.inputs.get(name) if principled is not None else None
    if socket is None or not hasattr(socket, "default_value"):
        return default
    value = socket.default_value
    try:
        return tuple(float(v) for v in value)
    except TypeError:
        return float(value)


def _upstream_ramp(socket, depth=0):
    """The first colour ramp node feeding `socket` (through any chain of nodes), or None."""
    if depth > 8 or not socket.is_linked:
        return None
    for link in socket.links:
        node = link.from_node
        if node.bl_idname == "ShaderNodeValToRGB":
            return node
        for upstream in node.inputs:
            found = _upstream_ramp(upstream, depth + 1)
            if found is not None:
                return found
    return None


def _emission_factors(nodes):
    """Factors for a material made of an Emission shader (optionally mixed with a transparent one): black base, the emission colour
    and strength. A colour driven by a ramp takes the ramp's colour a little above its middle. A mix weights the strength."""
    emission = next((n for n in nodes if n.bl_idname == "ShaderNodeEmission"), None)
    if emission is None:
        return None
    color_socket = emission.inputs["Color"]
    ramp = _upstream_ramp(color_socket)
    if ramp is not None:
        color = tuple(ramp.color_ramp.evaluate(0.5))[:3]
    else:
        color = tuple(color_socket.default_value)[:3]
    strength_socket = emission.inputs["Strength"]
    strength = float(strength_socket.default_value)
    if strength_socket.is_linked:
        # A strength driven by an attribute times a constant gain: the engine scales by the attribute itself (a "fade" on the
        # geometry), so the strength it needs here is the gain.
        source = strength_socket.links[0].from_node
        if source.bl_idname == "ShaderNodeMath" and source.operation == "MULTIPLY":
            gains = [float(i.default_value) for i in source.inputs[:2] if not i.is_linked]
            if gains:
                strength = gains[0]
    mix = next((n for n in nodes if n.bl_idname == "ShaderNodeMixShader"), None)
    if mix is not None:
        factor = float(mix.inputs[0].default_value)
        for slot in (1, 2):
            links = mix.inputs[slot].links
            if links and links[0].from_node == emission:
                strength *= factor if slot == 2 else 1.0 - factor
    # Metallic with a black base reflects nothing, so a light or the environment does not grey a pure emitter.
    return (0.0, 0.0, 0.0, 1.0, color[0], color[1], color[2], strength, 1.0, 0.5)


def material_factors(material):
    """The material's factors for the engine (see format.FACTOR_COUNT): from the Principled BSDF (base colour, emission, metallic,
    roughness), or from an Emission shader. A texture on an input is not read here (the colour texture is stored separately); its
    input's value stands in, and an emission strength driven by a node chain counts as a gentle glow."""
    if material is None or not material.use_nodes or material.node_tree is None:
        return rfmt.DEFAULT_FACTORS
    nodes = material.node_tree.nodes
    principled = next((n for n in nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if principled is None:
        return _emission_factors(nodes) or rfmt.DEFAULT_FACTORS
    base = _socket_value(principled, "Base Color", (1.0, 1.0, 1.0, 1.0))
    base = tuple(base) + (1.0,) * (4 - len(base))
    emission = tuple(_socket_value(principled, "Emission Color", (0.0, 0.0, 0.0, 1.0)))[:3]
    strength = float(_socket_value(principled, "Emission Strength", 1.0))
    strength_socket = principled.inputs.get("Emission Strength")
    if strength_socket is not None and strength_socket.is_linked and any(emission):
        strength = max(strength, 0.4)
    metallic = float(_socket_value(principled, "Metallic", 0.0))
    roughness = float(_socket_value(principled, "Roughness", 0.5))
    return (base[0], base[1], base[2], base[3], emission[0], emission[1], emission[2], strength, metallic, roughness)


def material_alpha_cutoff(material):
    """A cut-out material (its Principled Alpha fed by an image's alpha): the alpha below which nothing is drawn; 0 if opaque."""
    if material is None or not material.use_nodes or material.node_tree is None:
        return 0.0
    principled = next((n for n in material.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    alpha = principled.inputs.get("Alpha") if principled is not None else None
    if alpha is not None and alpha.is_linked and alpha.links[0].from_node.bl_idname == "ShaderNodeTexImage":
        return 0.5
    return 0.0


def _store_path(absolute, output_dir):
    """Relative to the output file's folder when the file is under it, otherwise absolute."""
    try:
        relative = os.path.relpath(absolute, output_dir)
    except ValueError:  # different drive
        return absolute
    if relative.startswith("..") or os.path.isabs(relative):
        return absolute
    return relative.replace(os.sep, "/")


def engine_uv(uv):
    """Blender's uv (v = 0 at the bottom of the image) as the engine reads it (v = 0 at the top, as in Vulkan and glTF)."""
    return (float(uv[0]), 1.0 - float(uv[1]))


def _corner_normals(mesh):
    """One normal per loop (corner), in object space."""
    if hasattr(mesh, "corner_normals"):  # Blender 4.1 and later
        return [tuple(n.vector) for n in mesh.corner_normals]
    return [tuple(loop.normal) for loop in mesh.loops]


def _mesh_geometry(mesh):
    """Triangles grouped by material slot, as (vertices, indices-per-slot)."""
    mesh.calc_loop_triangles()
    normals = _corner_normals(mesh)
    uv_layer = mesh.uv_layers.active.data if mesh.uv_layers.active else None

    vertices = []
    lookup = {}
    per_slot = {}

    def vertex_index(loop_index):
        loop = mesh.loops[loop_index]
        normal = normals[loop_index]
        uv = engine_uv(uv_layer[loop_index].uv) if uv_layer else (0.0, 0.0)
        co = tuple(mesh.vertices[loop.vertex_index].co)
        key = (
            loop.vertex_index,
            tuple(round(v, _KEY_DECIMALS) for v in normal),
            tuple(round(v, _KEY_DECIMALS) for v in uv),
        )
        index = lookup.get(key)
        if index is None:
            index = len(vertices) // rfmt.FLOATS_PER_VERTEX
            lookup[key] = index
            vertices.extend(co + normal + uv)
        return index

    for tri in mesh.loop_triangles:
        slot = tri.material_index
        bucket = per_slot.setdefault(slot, [])
        bucket.extend(vertex_index(loop_index) for loop_index in tri.loops)
    return vertices, per_slot


def _matrix_row_major(matrix):
    return tuple(float(matrix[row][col]) for row in range(4) for col in range(4))


def collect_scene(context, output_dir):
    """All mesh objects in the scene, parents first, with warnings for anything skipped.

    Returns (meshes, warnings). Transforms are relative to the nearest exported ancestor, so
    an empty or camera between two meshes does not change where the mesh ends up.
    """
    warnings = []
    depsgraph = context.evaluated_depsgraph_get()
    # Meshes deformed by an armature are skeletal: they go in .rfskel files with their rig.
    from .collect_skeletal import is_skinned

    skinned = [o for o in context.scene.objects if is_skinned(o)]
    for obj in skinned:
        warnings.append(f"{obj.name!r} is deformed by an armature, skipped (export it as Refugee Skeletal)")
    objects = [o for o in context.scene.objects if o.type == "MESH" and not is_skinned(o)]
    exported = {o.as_pointer(): o for o in objects}

    def exported_ancestor(obj):
        parent = obj.parent
        while parent is not None:
            if parent.as_pointer() in exported:
                return parent
            parent = parent.parent
        return None

    order = []
    placed = set()

    def place(obj):
        key = obj.as_pointer()
        if key in placed:
            return
        ancestor = exported_ancestor(obj)
        if ancestor is not None:
            place(ancestor)
        placed.add(key)
        order.append(obj)

    for obj in objects:
        place(obj)

    index_of = {}  # object key -> index in the output, only for meshes actually written
    meshes = []
    for obj in order:
        if obj.data is None:
            warnings.append(f"{obj.name!r} has no mesh data, skipped")
            continue
        ancestor = exported_ancestor(obj)
        parent_index = rfmt.NO_PARENT
        local = obj.matrix_world
        if ancestor is not None and ancestor.as_pointer() in index_of:
            parent_index = index_of[ancestor.as_pointer()]
            local = ancestor.matrix_world.inverted() @ obj.matrix_world

        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            if len(mesh.loop_triangles) == 0 and len(mesh.polygons) == 0:
                warnings.append(f"{obj.name!r} has no faces, skipped")
                continue
            vertices, per_slot = _mesh_geometry(mesh)
        finally:
            evaluated.to_mesh_clear()

        slots = list(obj.material_slots) or [None]
        submeshes = []
        indices = []
        for slot_index, slot in enumerate(slots):
            triangle_indices = per_slot.get(slot_index, [])
            if not triangle_indices:
                continue
            material = slot.material if slot is not None else None
            texture = _store_path(_texture_path(material, warnings), output_dir) if material else ""
            submeshes.append(rfmt.Submesh(texture, len(triangle_indices), material_factors(material), material_alpha_cutoff(material)))
            indices.extend(triangle_indices)

        index_of[obj.as_pointer()] = len(meshes)
        meshes.append(
            rfmt.MeshData(
                name=obj.name,
                parent=parent_index,
                transform=_matrix_row_major(local),
                submeshes=submeshes,
                vertices=vertices,
                indices=indices,
            )
        )
    return meshes, warnings
