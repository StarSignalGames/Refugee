"""The scene export's files: the scene graph (scene.json) and the scene's animation (.rfanim).

A scene export is a folder holding:

    scene.json          the scene graph: every node (its name, type, parent, local transform, and what it
                        is: a mesh, a skeletal object, a camera or a light), the one camera the scene uses,
                        and the scene's frame rate and frame range
    <name>.rfmesh       one file per unique mesh (a mesh datablock shared by several objects is one file;
                        each object is a node that places it)
    <name>.rfskel       one file per armature that deforms meshes (see skeletal.py)
    scene.rfanim        every node that has keyframes, sampled at every frame of the scene's range, so the
                        animations of cameras, lights, objects and armatures stay in sync

This module does not import bpy, so it can be tested with plain Python.

scene.json (UTF-8):

    {
      "format": "RFSCENE", "version": 1,
      "name": "...",
      "units": "blender",              coordinates are Blender's: Z up, metres
      "fps": 24.0,
      "frame_start": 1, "frame_end": 240,
      "camera": 3,                     index of the node the scene is seen through
      "animation": "scene.rfanim",     or null when nothing is animated
      "nodes": [
        {
          "name": "Logo",
          "type": "mesh",              empty | mesh | skeletal | camera | light
          "parent": -1,                index of the parent node; -1 means no exported parent: the
                                       translation, rotation and scale are then the world transform
          "translation": [x, y, z],
          "rotation": [x, y, z, w],    a unit quaternion
          "scale": [x, y, z],
          "mesh": "Logo.rfmesh",       for type mesh, else null
          "skeletal": "Hero.rfskel",   for type skeletal, else null
          "camera": {"fov_y_deg": 39.6, "lens_mm": 50.0, "sensor_mm": 36.0, "near": 0.1, "far": 1000.0} or null,
          "light": {"kind": "point", "color": [r, g, b], "energy": 1000.0, "radius": 0.0,
                    "spot_angle_deg": 0.0, "spot_blend": 0.0, "range": null, "shadows": true,
                    "volumetric": true} or null,
          "animated": true             whether the node has a track in the animation file
        }
      ],
      "settings": {                    the post-process effects, on or off with their settings, and the environment
        "post": [
          {"effect": "Bloom", "enabled": true, "properties": {"Threshold": 1.0, "Tint": [0.3, 0.6, 1.0]}}
        ],                             effect names and property names are the engine's (PostStack::effects, properties_of)
        "environment": "environment"   a folder in the export (copied from the scene's environment map), or null
      }
    }

scene.rfanim (little-endian):

    header
        magic           4 bytes  b"RFAN"
        version         u32      ANIM_VERSION
        fps             f32
        frame_start     i32      the first frame sampled
        frame_count     u32      frames sampled (frame_start, frame_start + 1, ...)
        track_count     u32

    per track
        node            u32      index of the node in scene.json
        values          frame_count x CHANNELS x f32, frame by frame, in the order below

    CHANNELS (16 values per frame; those that do not apply to a node are 0, the scale 1):
        translation xyz       3   local translation (relative to the parent node, or the world when parent is -1)
        rotation xyzw         4   local rotation quaternion
        scale xyz             3   local scale
        lens_mm               1   camera: focal length (0 for other nodes)
        sensor_mm             1   camera: sensor width (0 for other nodes)
        light colour rgb      3   light: colour (0 for other nodes)
        light energy          1   light: energy (0 for other nodes)
"""

from __future__ import annotations

import io
import json
import re
import struct
from dataclasses import dataclass, field

SCENE_FORMAT = "RFSCENE"
SCENE_VERSION = 1
ANIM_MAGIC = b"RFAN"
ANIM_VERSION = 1
CHANNELS = 16
NODE_TYPES = ("empty", "mesh", "skeletal", "camera", "light")
LIGHT_KINDS = ("point", "sun", "spot", "area")
NO_PARENT = -1
IDENTITY_ROTATION = (0.0, 0.0, 0.0, 1.0)
IDENTITY_SCALE = (1.0, 1.0, 1.0)
IDENTITY_TRANSLATION = (0.0, 0.0, 0.0)


class SceneError(ValueError):
    """The scene cannot be exported, or a file is not a valid scene file."""


@dataclass
class Track:
    """One node's animation: the node's index in the scene, and one row of CHANNELS values per frame."""

    node: int
    values: list[float] = field(default_factory=list)  # frame_count x CHANNELS


@dataclass
class Animation:
    fps: float
    frame_start: int
    frame_count: int
    tracks: list[Track] = field(default_factory=list)


def safe_name(name: str, taken: set[str], suffix: str) -> str:
    """A file name for `name` with `suffix`, made of letters, digits, '_', '-' and '.', unique among `taken` (which it joins)."""
    base = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._") or "unnamed"
    candidate = base
    number = 2
    while f"{candidate}{suffix}".lower() in taken:
        candidate = f"{base}_{number}"
        number += 1
    taken.add(f"{candidate}{suffix}".lower())
    return f"{candidate}{suffix}"


def validate_nodes(nodes: list[dict], camera: int) -> None:
    """Raise SceneError when the node list cannot be a scene: a parent out of range or after its child, a bad type, or a camera
    index that is not a camera node."""
    for i, node in enumerate(nodes):
        where = f"node {i} ({node.get('name', '?')!r})"
        if node.get("type") not in NODE_TYPES:
            raise SceneError(f"{where}: unknown type {node.get('type')!r}")
        parent = node.get("parent", NO_PARENT)
        if not (parent == NO_PARENT or 0 <= parent < i):
            raise SceneError(f"{where}: parent {parent} must be -1 or an earlier node")
        for key, count in (("translation", 3), ("rotation", 4), ("scale", 3)):
            if len(node.get(key, [])) != count:
                raise SceneError(f"{where}: {key} needs {count} numbers")
    if not (0 <= camera < len(nodes)) or nodes[camera].get("type") != "camera":
        raise SceneError(f"the scene camera (node {camera}) is not a camera node")


def scene_document(name: str, fps: float, frame_start: int, frame_end: int, nodes: list[dict], camera: int, animation: str | None, settings: dict | None = None) -> dict:
    """The scene.json document, validated. `settings` is the post-process and environment block (see settings.py)."""
    validate_nodes(nodes, camera)
    return {
        "format": SCENE_FORMAT,
        "version": SCENE_VERSION,
        "name": name,
        "units": "blender",
        "fps": float(fps),
        "frame_start": int(frame_start),
        "frame_end": int(frame_end),
        "camera": camera,
        "animation": animation,
        "settings": settings if settings is not None else {"post": [], "environment": None},
        "nodes": nodes,
    }


def scene_json_bytes(document: dict) -> bytes:
    return (json.dumps(document, indent=2) + "\n").encode("utf-8")


def write_rfanim(out, animation: Animation) -> None:
    """Writes an animation. Each track's values must hold frame_count rows of CHANNELS numbers."""
    for track in animation.tracks:
        if len(track.values) != animation.frame_count * CHANNELS:
            raise SceneError(f"track for node {track.node}: {len(track.values)} values, expected {animation.frame_count * CHANNELS}")
    out.write(struct.pack("<4sIfiII", ANIM_MAGIC, ANIM_VERSION, float(animation.fps), int(animation.frame_start), animation.frame_count, len(animation.tracks)))
    for track in animation.tracks:
        out.write(struct.pack("<I", track.node))
        out.write(struct.pack(f"<{len(track.values)}f", *track.values))


def anim_to_bytes(animation: Animation) -> bytes:
    buf = io.BytesIO()
    write_rfanim(buf, animation)
    return buf.getvalue()


def _read_exact(src, size: int) -> bytes:
    data = src.read(size)
    if len(data) != size:
        raise SceneError("file ends early")
    return data


def read_rfanim(src) -> Animation:
    """Reads an animation file back. Raises SceneError on bad input."""
    magic, version, fps, frame_start, frame_count, track_count = struct.unpack("<4sIfiII", _read_exact(src, struct.calcsize("<4sIfiII")))
    if magic != ANIM_MAGIC:
        raise SceneError("not an .rfanim file (bad magic)")
    if version != ANIM_VERSION:
        raise SceneError(f"unsupported .rfanim version {version}")
    tracks = []
    for _ in range(track_count):
        (node,) = struct.unpack("<I", _read_exact(src, 4))
        values = list(struct.unpack(f"<{frame_count * CHANNELS}f", _read_exact(src, frame_count * CHANNELS * 4)))
        tracks.append(Track(node, values))
    return Animation(fps, frame_start, frame_count, tracks)


def identity_matrix_row_major() -> tuple:
    return (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)


# post.rfpanim: the post-process values that animate (keyframes on the scene's Refugee settings). Named by scene.json's
# settings.animation. Little-endian:
#
#     header
#         magic           4 bytes  b"RFPA"
#         version         u32      POST_ANIM_VERSION
#         fps             f32
#         frame_start     i32
#         frame_count     u32
#         channel_count   u32
#     per channel
#         effect          string   the engine's effect name: u32 byte count, then UTF-8
#         property        string   the engine's property name, or "@enabled" for the effect's on/off switch
#         component       u32      the vector component (0 for a scalar)
#     values              frame_count x channel_count f32, frame by frame, in channel order
#
# Channels of one property are consecutive (a vector's components, in order).

POST_ANIM_MAGIC = b"RFPA"
POST_ANIM_VERSION = 1
ENABLED = "@enabled"


@dataclass
class PostChannel:
    effect: str
    property: str
    component: int = 0


@dataclass
class PostAnimation:
    fps: float
    frame_start: int
    frame_count: int
    channels: list = field(default_factory=list)  # PostChannel
    values: list = field(default_factory=list)  # frame_count x len(channels)


def _pack_text(text: str) -> bytes:
    data = text.encode("utf-8")
    return struct.pack("<I", len(data)) + data


def write_rfpanim(out, animation: PostAnimation) -> None:
    channel_count = len(animation.channels)
    if len(animation.values) != animation.frame_count * channel_count:
        raise SceneError(f"post animation: {len(animation.values)} values, expected {animation.frame_count * channel_count}")
    out.write(struct.pack("<4sIfiII", POST_ANIM_MAGIC, POST_ANIM_VERSION, float(animation.fps), int(animation.frame_start), animation.frame_count, channel_count))
    for channel in animation.channels:
        out.write(_pack_text(channel.effect))
        out.write(_pack_text(channel.property))
        out.write(struct.pack("<I", int(channel.component)))
    out.write(struct.pack(f"<{len(animation.values)}f", *animation.values))


def post_anim_to_bytes(animation: PostAnimation) -> bytes:
    buf = io.BytesIO()
    write_rfpanim(buf, animation)
    return buf.getvalue()


def _read_text(src) -> str:
    (size,) = struct.unpack("<I", _read_exact(src, 4))
    try:
        return _read_exact(src, size).decode("utf-8")
    except UnicodeDecodeError:
        raise SceneError("a name in the post animation is not UTF-8")


def read_rfpanim(src) -> PostAnimation:
    """Reads a post animation back. Raises SceneError on bad input."""
    magic, version, fps, frame_start, frame_count, channel_count = struct.unpack("<4sIfiII", _read_exact(src, struct.calcsize("<4sIfiII")))
    if magic != POST_ANIM_MAGIC:
        raise SceneError("not a post animation file (bad magic)")
    if version != POST_ANIM_VERSION:
        raise SceneError(f"unsupported post animation version {version}")
    channels = []
    for _ in range(channel_count):
        effect = _read_text(src)
        prop = _read_text(src)
        (component,) = struct.unpack("<I", _read_exact(src, 4))
        channels.append(PostChannel(effect, prop, component))
    values = list(struct.unpack(f"<{frame_count * channel_count}f", _read_exact(src, frame_count * channel_count * 4)))
    return PostAnimation(fps, frame_start, frame_count, channels, values)
