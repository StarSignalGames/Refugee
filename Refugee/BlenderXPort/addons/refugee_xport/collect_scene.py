"""Reads the open Blender scene into a scene export: scene.json, one .rfmesh per unique mesh, one .rfskel per armature that
deforms meshes, and scene.rfanim with every animated node sampled over the scene's frame range. Needs bpy.

The result is built in memory (file name -> bytes) before anything is written, so a failure writes no files.
"""

import os

import bpy

from . import format as rfmt
from . import geonodes_export as gne
from . import scenefmt as sf
from . import settings as xsettings
from . import skeletal
from .collect import _matrix_row_major, _mesh_geometry, _store_path, _texture_path, material_alpha_cutoff, material_factors
from .collect_skeletal import collect_armature, is_skinned

# Object types that become nodes. Anything else in the scene (curves, text, ...) is reported and left out.
_NODE_OBJECT_TYPES = ("EMPTY", "MESH", "CURVE", "CAMERA", "LIGHT", "ARMATURE")

# A hidden mesh is drawn at this scale (the engine has no visibility track, so hide_render becomes a scale track).
_HIDDEN_SCALE = 1e-4
# Geometry that changes over time (geometry nodes, a curve's bevel factors) is baked into at most this many states.
_MAX_STATES = 48


class SceneExport:
    """What a scene export holds: the files to write, with their bytes, and the warnings."""

    def __init__(self, context):
        self.context = context
        self.files = {}  # file name -> bytes
        self.warnings = []
        self.mesh_files = {}  # mesh datablock name -> its .rfmesh file name (None: no geometry)
        self.mesh_materials = {}  # .rfmesh file name -> the keyed material of each submesh ("" for none), when any is keyed
        self.library = None  # the geonodes_export.Library of the export (set by collect_scene)
        self.node_count = 0
        self.mesh_count = 0
        self.skeletal_count = 0
        self.track_count = 0


def _has_keyframes(obj):
    """Whether the object, or its camera or light data, has an action (its own keyframes)."""
    if obj.animation_data is not None and obj.animation_data.action is not None:
        return True
    data = obj.data
    if data is not None and getattr(data, "animation_data", None) is not None and data.animation_data.action is not None:
        return True
    return False


def _action_range(obj):
    """The frame range of the object's own action(s), or None."""
    actions = []
    if obj.animation_data is not None and obj.animation_data.action is not None:
        actions.append(obj.animation_data.action)
    data = obj.data
    if data is not None and getattr(data, "animation_data", None) is not None and data.animation_data.action is not None:
        actions.append(data.animation_data.action)
    if not actions:
        return None
    starts = [a.frame_range[0] for a in actions]
    ends = [a.frame_range[1] for a in actions]
    return min(starts), max(ends)


def _pick_camera(scene, cameras, warnings):
    if not cameras:
        raise sf.SceneError("the scene has no camera: every scene needs one")
    if scene.camera is not None and scene.camera in cameras:
        if len(cameras) > 1:
            warnings.append(f"{len(cameras)} cameras in the scene: exporting the scene camera {scene.camera.name!r}")
        return scene.camera
    if len(cameras) == 1:
        return cameras[0]
    raise sf.SceneError(f"{len(cameras)} cameras in the scene and no scene camera set: choose the scene camera (Scene properties)")


def _fcurves(idblock):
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


def _geometry_range(obj):
    """The frames over which the object's geometry changes (keyed modifier inputs, a curve's keyed bevel), as (first, last), or None."""
    keys = []
    for curve in _fcurves(obj):
        if curve.data_path.startswith("modifiers["):
            keys.extend(k.co.x for k in curve.keyframe_points)
    if obj.type == "CURVE":
        for curve in _fcurves(obj.data):
            keys.extend(k.co.x for k in curve.keyframe_points)
    if keys and max(keys) > min(keys):
        return int(min(keys)), int(max(keys))
    return None


def _state_frames(first, last):
    """The frames to bake an animated geometry at: evenly from `first` to `last`, on a grid of two frames (so objects share frames),
    at most _MAX_STATES of them."""
    stride = max(1, -(-(last - first) // (_MAX_STATES - 1)))
    frames = list(range(first, last + 1, stride)) + [last]
    snapped = {1 + 2 * round((f - 1) / 2) for f in frames}
    snapped.add(1 + 2 * round((first - 1) / 2))
    return sorted(snapped)


def _hold_frame(obj, scene):
    """The frame to bake a static mesh at: the middle of the longest stretch it is rendered (its materials may be keyed), or None."""
    hide = next((c for c in _fcurves(obj) if c.data_path == "hide_render"), None)
    if hide is None:
        return None
    best, run_start = None, None
    for frame in range(scene.frame_start, scene.frame_end + 2):
        visible = frame <= scene.frame_end and hide.evaluate(frame) < 0.5
        if visible and run_start is None:
            run_start = frame
        if not visible and run_start is not None:
            if best is None or frame - run_start > best[1] - best[0]:
                best = (run_start, frame - 1)
            run_start = None
    return (best[0] + best[1]) // 2 if best else None


def _mesh_file(obj, output_dir, out, taken, warnings, label=None):
    """Builds the .rfmesh for the object's geometry at the current frame. A static mesh is built once per datablock and frame
    (`label` None); a baked state has its own file named for `label`. Returns the file name, or None when there is no geometry."""
    data = obj.data
    cache_key = (data.name, out.context.scene.frame_current)
    if label is None and cache_key in out.mesh_files:
        return out.mesh_files[cache_key]
    evaluated = obj.evaluated_get(out.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        if len(mesh.polygons) == 0:
            if label is None:
                warnings.append(f"{obj.name!r} has no faces: exported as an empty")
                out.mesh_files[cache_key] = None
            return None
        vertices, per_slot = _mesh_geometry(mesh)
        # Geometry nodes can set materials on the evaluated mesh itself; otherwise the object's slots hold them.
        materials = list(mesh.materials) or [slot.material for slot in obj.material_slots] or [None]
    finally:
        evaluated.to_mesh_clear()
    submeshes = []
    indices = []
    names = []
    for slot_index in sorted(per_slot):
        triangle_indices = per_slot[slot_index]
        material = materials[slot_index] if slot_index < len(materials) else None
        names.append(material.name if material is not None and out.library.track(material) else "")
        texture = _store_path(_texture_path(material, warnings), output_dir) if material else ""
        submeshes.append(rfmt.Submesh(texture, len(triangle_indices), material_factors(material), material_alpha_cutoff(material)))
        indices.extend(triangle_indices)
    name = label or data.name
    file_name = sf.safe_name(name, taken, ".rfmesh")
    mesh_data = rfmt.MeshData(name=name, parent=rfmt.NO_PARENT, transform=sf.identity_matrix_row_major(), submeshes=submeshes, vertices=vertices, indices=indices)
    out.files[file_name] = rfmt.to_bytes([mesh_data])
    if label is None:
        out.mesh_files[cache_key] = file_name
    if any(names):
        out.mesh_materials[file_name] = names
    out.mesh_count += 1
    return file_name


def _bake_meshes(context, jobs, output_dir, out, taken, warnings):
    """Builds every planned mesh. `jobs` maps a frame to [(object, key, label)]; the scene is stepped through those frames once.
    Returns {key: file name or None}."""
    scene = context.scene
    original = scene.frame_current
    baked = {}
    try:
        for frame in sorted(jobs):
            scene.frame_set(frame)
            context.view_layer.update()
            for obj, key, label in jobs[frame]:
                baked[key] = _mesh_file(obj, output_dir, out, taken, warnings, label)
    finally:
        scene.frame_set(original)
    return baked


def _visible_row_scale(obj, row, is_mesh):
    """A mesh that is not rendered at this frame is drawn at a vanishing scale."""
    if is_mesh and obj.hide_render:
        row[7:10] = [_HIDDEN_SCALE] * 3
    return row


def _state_row(obj, frame, lo, hi):
    """The track row of a baked-state node: identity, at full scale while this state is the current one and the object is rendered."""
    shown = (not obj.hide_render) and lo <= frame < hi
    scale = 1.0 if shown else _HIDDEN_SCALE
    return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, scale, scale, scale, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def _armature_file(armature, output_dir, out, taken):
    """Builds the .rfskel for an armature that deforms meshes. Returns the file name."""
    data, warnings = collect_armature(out.context, armature, output_dir)
    out.warnings.extend(warnings)
    file_name = sf.safe_name(armature.name, taken, ".rfskel")
    out.files[file_name] = skeletal.to_bytes(data)
    out.skeletal_count += 1
    return file_name


def _trs(matrix):
    translation, rotation, scale = matrix.decompose()
    return [float(translation.x), float(translation.y), float(translation.z)], [float(rotation.x), float(rotation.y), float(rotation.z), float(rotation.w)], [float(scale.x), float(scale.y), float(scale.z)]


def _vertical_fov(data, scene):
    """The vertical field of view the render really has, in radians. Blender's `angle_y` uses the sensor height as it is, but the sensor
    fit spreads the sensor *width* over the longer side of the image (Auto and Horizontal fits), so the real vertical angle is smaller."""
    import math

    res_x = scene.render.resolution_x * scene.render.pixel_aspect_x
    res_y = scene.render.resolution_y * scene.render.pixel_aspect_y
    lens = float(data.lens)
    if data.sensor_fit == "VERTICAL":
        return 2.0 * math.atan(data.sensor_height / 2.0 / lens)
    if data.sensor_fit == "AUTO" and res_x < res_y:
        return 2.0 * math.atan(data.sensor_width / 2.0 / lens)
    return 2.0 * math.atan(math.tan(math.atan(data.sensor_width / 2.0 / lens)) * res_y / res_x)


def _camera_info(data, scene):
    return {
        "fov_y_deg": _vertical_fov(data, scene) * 180.0 / 3.141592653589793,
        "lens_mm": float(data.lens),
        "sensor_mm": float(data.sensor_width),
        "near": float(data.clip_start),
        "far": float(data.clip_end),
    }


def _light_info(data):
    kind = {"POINT": "point", "SUN": "sun", "SPOT": "spot", "AREA": "area"}.get(data.type, "point")
    spot = data.type == "SPOT"
    return {
        "kind": kind,
        "color": [float(c) for c in data.color],
        "energy": float(data.energy),
        "radius": float(getattr(data, "shadow_soft_size", 0.0)),
        "spot_angle_deg": float(data.spot_size) * 180.0 / 3.141592653589793 if spot else 0.0,
        "spot_blend": float(data.spot_blend) if spot else 0.0,
        "range": float(data.cutoff_distance) if getattr(data, "use_custom_distance", False) else None,
        "shadows": bool(data.use_shadow),
        "volumetric": xsettings.light_volumetric(data),
    }


def _sample_row(obj, world):
    """The CHANNELS values of an object at the current frame (see scenefmt's layout): its local transform, or its world transform
    when its node has no exported parent (as scene.json says)."""
    translation, rotation, scale = _trs(obj.matrix_world if world else obj.matrix_local)
    row = list(translation) + list(rotation) + list(scale)
    data = obj.data
    if obj.type == "CAMERA":
        row += [float(data.lens), float(data.sensor_width), 0.0, 0.0, 0.0, 0.0]
    elif obj.type == "LIGHT":
        row += [0.0, 0.0, float(data.color[0]), float(data.color[1]), float(data.color[2]), float(data.energy)]
    else:
        row += [0.0] * 6
    return row


def _node_props(obj):
    """The object's game properties: its custom properties named rf_*, without the prefix (numbers, bools, strings or lists of
    numbers). The engine hands them to the game untouched (see SceneNode::props)."""
    props = {}
    for key in obj.keys():
        if not key.startswith("rf_"):
            continue
        value = obj[key]
        if hasattr(value, "to_list"):
            value = value.to_list()
        if isinstance(value, (bool, int, float, str, list)):
            props[key[3:]] = value
    return props


def collect_scene(context, output_dir):
    """Builds the whole export into a SceneExport. Raises SceneError for a scene that cannot be exported (no or several cameras)."""
    scene = context.scene
    out = SceneExport(context)
    taken = set()
    warnings = out.warnings

    # Which objects become nodes, and which armatures deform meshes (their meshes live in the armature's .rfskel).
    objects = []
    for obj in scene.objects:
        if obj.type not in _NODE_OBJECT_TYPES:
            warnings.append(f"{obj.name!r} is a {obj.type.lower()} object: not exported")
            continue
        if obj.type == "MESH" and is_skinned(obj):
            continue  # inside its armature's .rfskel
        objects.append(obj)
    armatures_used = set()
    for obj in scene.objects:
        if obj.type == "MESH" and is_skinned(obj):
            for modifier in obj.modifiers:
                if modifier.type == "ARMATURE" and modifier.object is not None:
                    armatures_used.add(modifier.object.as_pointer())
            if obj.parent is not None and obj.parent_type == "ARMATURE":
                armatures_used.add(obj.parent.as_pointer())

    cameras = [o for o in objects if o.type == "CAMERA"]
    camera = _pick_camera(scene, cameras, warnings)

    # Parents first, so every node's parent index is earlier.
    included = {o.as_pointer() for o in objects}
    order = []
    placed = set()

    def place(obj):
        key = obj.as_pointer()
        if key in placed:
            return
        parent = obj.parent
        while parent is not None and parent.as_pointer() not in included:
            parent = parent.parent
        if parent is not None:
            place(parent)
        placed.add(key)
        order.append(obj)

    for obj in objects:
        place(obj)

    # Geometry nodes the engine can evaluate are exported as graphs (the engine makes the mesh each frame); a group that uses a node it
    # does not have yet is baked like any other animated geometry.
    library = gne.Library()
    out.library = library
    native = {}
    for obj in order:
        if obj.type != "MESH":
            continue
        modifier = gne.active_modifier(obj)
        if modifier is None:
            continue
        missing = gne.unsupported_nodes(modifier.node_group)
        if missing:
            warnings.append(f"{obj.name!r}: geometry nodes the engine does not have yet ({', '.join(missing)}): baked instead")
            continue
        library.add_group(modifier.node_group)
        native[obj.as_pointer()] = modifier

    # A curve with a round bevel is drawn by the engine itself (a tube along it, as far as its bevel factors say).
    curve_native = {}
    for obj in order:
        binding = gne.curve_binding(obj, library.used) if obj.type == "CURVE" else None
        if binding is not None:
            curve_native[obj.as_pointer()] = binding

    # Geometry: a static mesh is baked once (at the middle of when it is rendered); geometry that changes over time (geometry nodes,
    # a curve's bevel) is baked at a handful of frames, and the states are switched between by scale tracks.
    plans = {}
    jobs = {}
    for obj in order:
        if obj.type not in ("MESH", "CURVE") or obj.data is None:
            continue
        if obj.as_pointer() in native or obj.as_pointer() in curve_native:
            plans[obj.as_pointer()] = ("native", None)
            continue
        geometry = _geometry_range(obj)
        if geometry is None:
            frame = _hold_frame(obj, scene)
            frame = scene.frame_current if frame is None else frame
            plans[obj.as_pointer()] = ("static", frame)
            jobs.setdefault(frame, []).append((obj, (obj.name, frame), None))
        else:
            frames = _state_frames(*geometry)
            plans[obj.as_pointer()] = ("states", frames)
            for number, frame in enumerate(frames):
                jobs.setdefault(frame, []).append((obj, (obj.name, frame), f"{obj.name}_s{number:02d}"))
    baked = _bake_meshes(context, jobs, output_dir, out, taken, warnings)

    index_of = {}
    nodes = []
    tracks = []  # (node index, object, sampler) for the animation: sampler(frame) gives the node's row
    for obj in order:
        parent = obj.parent
        while parent is not None and parent.as_pointer() not in index_of:
            parent = parent.parent
        parent_index = index_of[parent.as_pointer()] if parent is not None else sf.NO_PARENT
        matrix = obj.matrix_local if parent is not None else obj.matrix_world
        translation, rotation, scale = _trs(matrix)
        node = {
            "name": obj.name,
            "type": "empty",
            "parent": parent_index,
            "translation": translation,
            "rotation": rotation,
            "scale": scale,
            "mesh": None,
            "skeletal": None,
            "camera": None,
            "light": None,
            "props": _node_props(obj) or None,
            "animated": _has_keyframes(obj),
        }
        state_files = None
        if obj.type in ("MESH", "CURVE"):
            kind, detail = plans[obj.as_pointer()] if obj.as_pointer() in plans else ("static", scene.frame_current)
            if kind == "static":
                file_name = baked.get((obj.name, detail))
                if file_name is not None:
                    node["type"] = "mesh"
                    node["mesh"] = file_name
                    if file_name in out.mesh_materials:
                        node["materials"] = out.mesh_materials[file_name]
            elif kind == "native":
                node["type"] = "mesh"
                if obj.as_pointer() in native:
                    node["geonodes"] = gne.object_binding(obj, native[obj.as_pointer()])
                else:
                    node["curve"] = curve_native[obj.as_pointer()]
            else:
                # Consecutive states with identical files are one state.
                state_files = []
                for frame in detail:
                    file_name = baked.get((obj.name, frame))
                    if state_files and file_name is not None and state_files[-1][1] is not None and out.files[state_files[-1][1]] == out.files[file_name]:
                        out.files.pop(file_name)
                        taken.discard(file_name.lower())
                        out.mesh_count -= 1
                        continue
                    if file_name is None and state_files and state_files[-1][1] is None:
                        continue
                    state_files.append((frame, file_name))
        elif obj.type == "ARMATURE":
            if obj.as_pointer() in armatures_used:
                node["type"] = "skeletal"
                node["skeletal"] = _armature_file(obj, output_dir, out, taken)
            else:
                warnings.append(f"armature {obj.name!r} deforms no mesh: exported as an empty")
        elif obj.type == "CAMERA":
            node["type"] = "camera"
            node["camera"] = _camera_info(obj.data, scene)
        elif obj.type == "LIGHT":
            node["type"] = "light"
            node["light"] = _light_info(obj.data)
        index_of[obj.as_pointer()] = len(nodes)
        nodes.append(node)
        base_index = len(nodes) - 1
        if node["animated"]:
            tracks.append((base_index, obj, lambda frame, obj=obj, world=(parent is None), mesh=(node["type"] == "mesh"): _visible_row_scale(obj, _sample_row(obj, world), mesh)))
        for number, (frame, file_name) in enumerate(state_files or []):
            if file_name is None:
                continue
            first = number == 0
            lo = -10 ** 9 if first else frame
            hi = state_files[number + 1][0] if number + 1 < len(state_files) else 10 ** 9
            nodes.append({
                "name": f"{obj.name}@{number}",
                "type": "mesh",
                "parent": base_index,
                "translation": [0.0, 0.0, 0.0],
                "rotation": [0.0, 0.0, 0.0, 1.0],
                "scale": [1.0, 1.0, 1.0],
                "mesh": file_name,
                "skeletal": None,
                "camera": None,
                "light": None,
                "animated": True,
            })
            tracks.append((len(nodes) - 1, obj, lambda f, obj=obj, lo=lo, hi=hi: _state_row(obj, f, lo, hi)))

    camera_index = index_of[camera.as_pointer()]

    # The animation: every node with keyframes, sampled at every frame of the range that any of them uses (the scene's range, widened
    # to any action that runs past it), so the tracks are in sync.
    animation_name = None
    if tracks:
        start, end = scene.frame_start, scene.frame_end
        for _, obj, _ in tracks:
            action_range = _action_range(obj)
            if action_range is not None:
                start = min(start, int(action_range[0]))
                end = max(end, int(action_range[1]))
        frame_count = end - start + 1
        original_frame = scene.frame_current
        samples = {index: [] for index, _, _ in tracks}
        suspended = [(m, m.show_viewport) for o in scene.objects for m in o.modifiers if m.type == "NODES"]
        for modifier, _ in suspended:
            modifier.show_viewport = False
        for frame in range(start, end + 1):
            scene.frame_set(frame)
            context.view_layer.update()
            for index, obj, sampler in tracks:
                samples[index].extend(sampler(frame))
        for modifier, shown in suspended:
            modifier.show_viewport = shown
        scene.frame_set(original_frame)
        animation = sf.Animation(
            fps=float(scene.render.fps) / float(scene.render.fps_base or 1.0),
            frame_start=start,
            frame_count=frame_count,
            tracks=[sf.Track(index, samples[index]) for index, _, _ in tracks],
        )
        animation_name = "scene.rfanim"
        out.files[animation_name] = sf.anim_to_bytes(animation)
        out.track_count = len(tracks)
        frame_start, frame_end = start, end
    else:
        frame_start, frame_end = scene.frame_start, scene.frame_end

    # The post-process settings, and the environment map: its folder is copied into the export ("environment/").
    settings_block, environment_source = xsettings.scene_settings(scene)
    if environment_source:
        if os.path.isdir(environment_source):
            for dirpath, _, filenames in os.walk(environment_source):
                for filename in filenames:
                    relative = os.path.relpath(os.path.join(dirpath, filename), environment_source).replace(os.sep, "/")
                    with open(os.path.join(dirpath, filename), "rb") as source:
                        out.files[f"environment/{relative}"] = source.read()
            settings_block["environment"] = "environment"
        else:
            warnings.append(f"environment map folder not found: {environment_source}")

    # The post-process values that animate (keyframes on the Refugee settings), sampled over the same frames.
    post_animation = xsettings.animated_post(scene, frame_start, frame_end)
    if post_animation is not None:
        settings_block["animation"] = "post.rfpanim"
        out.files["post.rfpanim"] = sf.post_anim_to_bytes(post_animation)

    if native or curve_native or out.mesh_materials or library.strengths:
        out.files.update(library.files(scene, warnings))

    document = sf.scene_document(
        settings=settings_block,
        name=scene.name,
        fps=float(scene.render.fps) / float(scene.render.fps_base or 1.0),
        frame_start=frame_start,
        frame_end=frame_end,
        nodes=nodes,
        camera=camera_index,
        animation=animation_name,
    )
    out.files["scene.json"] = sf.scene_json_bytes(document)
    out.node_count = len(nodes)
    return out
