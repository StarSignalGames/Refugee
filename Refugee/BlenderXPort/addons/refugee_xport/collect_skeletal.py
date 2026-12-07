"""Reads an armature, the meshes it deforms and its animations into SkeletalData. Needs bpy.

Everything is expressed in the armature object's space: the mesh in its bind (rest) pose, the
bones' inverse bind matrices, and every animation frame as each bone's transform relative to its
parent. The armature object's own world transform is written once, as the file's transform.
"""

import bpy
from mathutils import Vector

from . import skeletal as sk
from .collect import _KEY_DECIMALS, _corner_normals, _matrix_row_major, _store_path, _texture_path, engine_uv, material_alpha_cutoff, material_factors


def is_skinned(obj):
    """Whether a mesh object is deformed by an armature (and so belongs in a .rfskel file)."""
    if obj.type != "MESH":
        return False
    if obj.parent is not None and obj.parent_type == "ARMATURE":
        return True
    return any(m.type == "ARMATURE" and m.object is not None for m in obj.modifiers)


def deformed_by(obj, armature):
    if obj.type != "MESH":
        return False
    if obj.parent == armature and obj.parent_type == "ARMATURE":
        return True
    return any(m.type == "ARMATURE" and m.object == armature for m in obj.modifiers)


def find_armature(context):
    """The armature to export: the active object, else the selected one, else the only one."""
    active = context.active_object
    if active is not None and active.type == "ARMATURE":
        return active
    selected = [o for o in context.selected_objects if o.type == "ARMATURE"]
    if len(selected) == 1:
        return selected[0]
    armatures = [o for o in context.scene.objects if o.type == "ARMATURE"]
    return armatures[0] if len(armatures) == 1 else None


def _ordered_bones(armature_data):
    """Bones with every parent before its children."""
    order = []

    def visit(bone):
        order.append(bone)
        for child in bone.children:
            visit(child)

    for bone in armature_data.bones:
        if bone.parent is None:
            visit(bone)
    return order


def _pose_values(matrix):
    translation, rotation, scale = matrix.decompose()
    return [translation.x, translation.y, translation.z, rotation.x, rotation.y, rotation.z, rotation.w, scale.x, scale.y, scale.z]


def _action_fcurves(action):
    """Every F-curve of an action: layered (Blender 4.4+) or legacy."""
    layers = getattr(action, "layers", None)
    if layers:
        for layer in layers:
            for strip in layer.strips:
                for bag in getattr(strip, "channelbags", []):
                    yield from bag.fcurves
    elif hasattr(action, "fcurves"):
        yield from action.fcurves


def _animates_bones(action, bone_names):
    for curve in _action_fcurves(action):
        path = curve.data_path
        if path.startswith('pose.bones["'):
            name = path[len('pose.bones["'):].split('"]', 1)[0]
            if name in bone_names:
                return True
    return False


def _collect_mesh(context, armature, bone_index, output_dir, warnings, data):
    """The deformed meshes, merged, in the armature's space and its rest pose."""
    meshes = [o for o in context.scene.objects if deformed_by(o, armature)]
    if not meshes:
        raise ValueError(f"no mesh is deformed by armature {armature.name!r}")

    saved_position = armature.data.pose_position
    armature.data.pose_position = "REST"
    context.view_layer.update()
    try:
        depsgraph = context.evaluated_depsgraph_get()
        to_armature_space = armature.matrix_world.inverted()
        per_material = {}  # material key -> (texture, indices, factors)
        lookup = {}
        for object_index, obj in enumerate(meshes):
            evaluated = obj.evaluated_get(depsgraph)
            mesh = evaluated.to_mesh()
            try:
                mesh.calc_loop_triangles()
                transform = to_armature_space @ obj.matrix_world
                normal_matrix = transform.to_3x3().inverted().transposed()
                normals = _corner_normals(mesh)
                uv_layer = mesh.uv_layers.active.data if mesh.uv_layers.active else None
                group_bone = {g.index: bone_index.get(g.name) for g in obj.vertex_groups}
                unweighted = 0

                def vertex(loop_index):
                    nonlocal unweighted
                    loop = mesh.loops[loop_index]
                    normal = normals[loop_index]
                    uv = engine_uv(uv_layer[loop_index].uv) if uv_layer else (0.0, 0.0)
                    key = (
                        object_index,
                        loop.vertex_index,
                        tuple(round(v, _KEY_DECIMALS) for v in normal),
                        tuple(round(v, _KEY_DECIMALS) for v in uv),
                    )
                    index = lookup.get(key)
                    if index is None:
                        index = data.vertex_count
                        lookup[key] = index
                        source = mesh.vertices[loop.vertex_index]
                        position = transform @ source.co
                        n = (normal_matrix @ Vector(normal)).normalized()
                        data.vertices.extend((position.x, position.y, position.z, n.x, n.y, n.z, uv[0], uv[1]))
                        groups = [(group_bone[g.group], g.weight) for g in source.groups if group_bone.get(g.group) is not None]
                        if not groups:
                            unweighted += 1
                        joints, weights = sk.best_influences(groups)
                        data.joints.extend(joints)
                        data.weights.extend(weights)
                    return index

                slots = list(obj.material_slots)
                for tri in mesh.loop_triangles:
                    material = slots[tri.material_index].material if tri.material_index < len(slots) else None
                    key = material.name if material is not None else ""
                    if key not in per_material:
                        texture = _store_path(_texture_path(material, warnings), output_dir) if material else ""
                        per_material[key] = (texture, [], material_factors(material), material_alpha_cutoff(material))
                    per_material[key][1].extend(vertex(i) for i in tri.loops)
                if unweighted:
                    warnings.append(f"{obj.name!r}: {unweighted} vertices have no bone weights (bound to the first bone)")
            finally:
                evaluated.to_mesh_clear()
        for texture, indices, factors, cutoff in per_material.values():
            data.submeshes.append(sk.Submesh(texture, len(indices), factors, cutoff))
            data.indices.extend(indices)
    finally:
        armature.data.pose_position = saved_position
        context.view_layer.update()


def _collect_animations(context, armature, bones, warnings, data):
    """Every action that animates this armature's bones, sampled at the scene's frame rate."""
    scene = context.scene
    names = {b.name for b in bones}
    actions = [a for a in bpy.data.actions if _animates_bones(a, names)]
    if not actions:
        warnings.append(f"armature {armature.name!r} has no animations")
        return
    frame_rate = scene.render.fps / scene.render.fps_base
    anim_data = armature.animation_data or armature.animation_data_create()
    saved_action = anim_data.action
    saved_slot = getattr(anim_data, "action_slot", None)
    saved_frame = scene.frame_current
    saved_position = armature.data.pose_position
    armature.data.pose_position = "POSE"
    try:
        for action in sorted(actions, key=lambda a: a.name):
            anim_data.action = action
            if hasattr(anim_data, "action_slot") and anim_data.action_slot is None and len(action.slots):
                anim_data.action_slot = action.slots[0]
            start, end = (action.frame_start, action.frame_end) if action.use_frame_range else action.frame_range
            first, last = int(round(start)), int(round(end))
            samples = []
            previous = {}
            for frame in range(first, last + 1):
                scene.frame_set(frame)
                for bone in bones:
                    pose_bone = armature.pose.bones[bone.name]
                    matrix = pose_bone.matrix
                    if bone.parent is not None:
                        matrix = armature.pose.bones[bone.parent.name].matrix.inverted() @ matrix
                    values = _pose_values(matrix)
                    # Keep each bone's quaternion on one side, so interpolation takes the short way.
                    last_q = previous.get(bone.name)
                    q = values[3:7]
                    if last_q is not None and sum(a * b for a, b in zip(q, last_q)) < 0.0:
                        values[3:7] = [-v for v in q]
                    previous[bone.name] = values[3:7]
                    samples.extend(values)
            data.animations.append(sk.Animation(action.name, frame_rate, last - first + 1, samples))
    finally:
        anim_data.action = saved_action
        if saved_slot is not None and hasattr(anim_data, "action_slot"):
            anim_data.action_slot = saved_slot
        armature.data.pose_position = saved_position
        scene.frame_set(saved_frame)


def collect_armature(context, armature, output_dir):
    """The armature, its deformed meshes and its animations. Returns (SkeletalData, warnings)."""
    warnings = []
    bones = _ordered_bones(armature.data)
    if not bones:
        raise ValueError(f"armature {armature.name!r} has no bones")
    bone_index = {b.name: i for i, b in enumerate(bones)}
    data = sk.SkeletalData(name=armature.name, transform=_matrix_row_major(armature.matrix_world))
    for bone in bones:
        parent = bone_index[bone.parent.name] if bone.parent is not None else sk.NO_PARENT
        local = bone.matrix_local if bone.parent is None else bone.parent.matrix_local.inverted() @ bone.matrix_local
        data.bones.append(
            sk.Bone(bone.name, parent, _matrix_row_major(bone.matrix_local.inverted()), tuple(_pose_values(local)))
        )
    _collect_mesh(context, armature, bone_index, output_dir, warnings, data)
    _collect_animations(context, armature, bones, warnings, data)
    return data, warnings
