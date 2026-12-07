"""The .rfskel binary format: one skinned mesh, its skeleton and its animations.

A scene's static geometry goes in .rfmesh files; each animated character (or other skinned
object) goes in its own .rfskel file, so the engine can load any mix of the two. Everything a
skinned object needs travels together: the mesh in its bind pose, the bones that deform it, and
every animation, each stored separately so the engine can play any one by name.

This module does not import bpy, so it can be tested with plain Python.

Layout (all values little-endian):

    header
        magic           4 bytes  b"RFSK"
        version         u32      FORMAT_VERSION
        name            string   (u32 byte length, then UTF-8 bytes)
        transform       16 x f32 the object's world transform, row-major 4x4 (as .rfmesh)

    skeleton
        bone_count      u32
        per bone (parents always before their children)
            name        string
            parent      i32      index of the parent bone, or NO_PARENT (-1)
            inverse_bind 16 x f32 row-major: from the mesh's space to the bone's rest space
            rest        10 x f32 the bone's rest transform relative to its parent:
                                 translation xyz, rotation quaternion xyzw, scale xyz

    mesh (in the bind pose, in the object's space)
        submesh_count   u32
        per submesh
            texture     string   colour texture path, or "" for none
            index_count u32
            factors     10 x f32 (version 2) base colour rgba, emission rgb, emission strength, metallic,
                                 roughness, as in .rfmesh
            alpha_cutoff f32  (version 3) a cut-out: nothing drawn below this texture alpha; 0 is opaque
        vertex_count    u32
        per vertex      8 x f32  position xyz, normal xyz, uv xy
                        4 x u16  joints: bone indices
                        4 x f32  weights for those bones (sum to 1; unused slots weigh 0)
        index_count     u32
        indices         index_count x u32   triangles, grouped by submesh in order

    animations
        animation_count u32
        per animation
            name        string
            frame_rate  f32      samples per second
            frame_count u32      at least 1; the clip lasts (frame_count - 1) / frame_rate seconds
            samples     frame_count x bone_count x 10 x f32
                                 per frame, per bone: its transform relative to its parent, as
                                 translation xyz, rotation quaternion xyzw, scale xyz

The animations are sampled: constraints, IK and drivers are baked in, and the engine only
interpolates between neighbouring frames.
"""

from __future__ import annotations

import io
import struct
import sys
from array import array
from dataclasses import dataclass, field
from typing import BinaryIO

MAGIC = b"RFSK"
FORMAT_VERSION = 3  # version 1 had no material factors, 2 no alpha cutoff
FACTOR_COUNT = 10
DEFAULT_FACTORS = (1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0)  # as format.py's
NO_PARENT = -1
MATRIX_SIZE = 16
POSE_SIZE = 10  # translation xyz, rotation xyzw, scale xyz
FLOATS_PER_VERTEX = 8  # position xyz, normal xyz, uv xy
INFLUENCES = 4  # bones per vertex
IDENTITY = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
REST_IDENTITY = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0)


class FormatError(ValueError):
    """The data cannot be written, or a file is not a valid .rfskel."""


@dataclass
class Bone:
    name: str
    parent: int = NO_PARENT
    inverse_bind: tuple = IDENTITY  # row-major 4x4
    rest: tuple = REST_IDENTITY  # translation xyz, rotation xyzw, scale xyz


@dataclass
class Submesh:
    texture: str  # colour texture path, "" for none
    index_count: int
    factors: tuple = DEFAULT_FACTORS
    alpha_cutoff: float = 0.0


@dataclass
class Animation:
    name: str
    frame_rate: float
    frame_count: int
    samples: list[float] = field(default_factory=list)  # frame_count x bone_count x POSE_SIZE


@dataclass
class SkeletalData:
    name: str
    transform: tuple = IDENTITY
    bones: list[Bone] = field(default_factory=list)
    submeshes: list[Submesh] = field(default_factory=list)
    vertices: list[float] = field(default_factory=list)  # FLOATS_PER_VERTEX per vertex
    joints: list[int] = field(default_factory=list)  # INFLUENCES per vertex
    weights: list[float] = field(default_factory=list)  # INFLUENCES per vertex
    indices: list[int] = field(default_factory=list)
    animations: list[Animation] = field(default_factory=list)

    @property
    def vertex_count(self) -> int:
        return len(self.vertices) // FLOATS_PER_VERTEX


def validate(data: SkeletalData) -> None:
    """Raise FormatError if anything is inconsistent. Called before anything is written."""
    if len(data.transform) != MATRIX_SIZE:
        raise FormatError("transform needs 16 numbers")
    if not data.bones:
        raise FormatError("a skeletal mesh needs at least one bone")
    names = set()
    for i, bone in enumerate(data.bones):
        if not (bone.parent == NO_PARENT or 0 <= bone.parent < i):
            raise FormatError(f"bone {i} ({bone.name!r}): parent {bone.parent} is not an earlier bone")
        if len(bone.inverse_bind) != MATRIX_SIZE or len(bone.rest) != POSE_SIZE:
            raise FormatError(f"bone {i} ({bone.name!r}): wrong number of transform values")
        if bone.name in names:
            raise FormatError(f"bone name {bone.name!r} is used twice")
        names.add(bone.name)
    if len(data.vertices) % FLOATS_PER_VERTEX:
        raise FormatError(f"vertex data is not a multiple of {FLOATS_PER_VERTEX}")
    count = data.vertex_count
    if len(data.joints) != count * INFLUENCES or len(data.weights) != count * INFLUENCES:
        raise FormatError(f"every vertex needs {INFLUENCES} joints and {INFLUENCES} weights")
    if any(not (0 <= j < len(data.bones)) for j in data.joints):
        raise FormatError("a vertex refers to a bone that does not exist")
    for v in range(count):
        total = sum(data.weights[v * INFLUENCES:(v + 1) * INFLUENCES])
        if abs(total - 1.0) > 1e-3:
            raise FormatError(f"vertex {v}: weights add up to {total:.4f}, not 1")
    if len(data.indices) % 3:
        raise FormatError(f"index count {len(data.indices)} is not a multiple of 3")
    if any(len(s.factors) != FACTOR_COUNT for s in data.submeshes):
        raise FormatError(f"a submesh's factors need {FACTOR_COUNT} numbers")
    if sum(s.index_count for s in data.submeshes) != len(data.indices):
        raise FormatError("submeshes do not cover the index list exactly")
    if any(not (0 <= i < count) for i in data.indices):
        raise FormatError(f"an index points outside the {count} vertices")
    clip_names = set()
    for anim in data.animations:
        if anim.name in clip_names:
            raise FormatError(f"animation name {anim.name!r} is used twice")
        clip_names.add(anim.name)
        if anim.frame_count < 1 or not anim.frame_rate > 0.0:
            raise FormatError(f"animation {anim.name!r}: needs at least one frame and a positive frame rate")
        expected = anim.frame_count * len(data.bones) * POSE_SIZE
        if len(anim.samples) != expected:
            raise FormatError(f"animation {anim.name!r}: {len(anim.samples)} sample values, expected {expected}")


def _write_string(out: BinaryIO, text: str) -> None:
    data = text.encode("utf-8")
    out.write(struct.pack("<I", len(data)))
    out.write(data)


def _write(out: BinaryIO, typecode: str, values) -> None:
    buf = array(typecode, values)
    if sys.byteorder != "little":
        buf.byteswap()
    out.write(buf.tobytes())


def write_rfskel(out: BinaryIO, data: SkeletalData) -> None:
    """Write `data` to a binary file object. Validates everything first."""
    validate(data)
    out.write(struct.pack("<4sI", MAGIC, FORMAT_VERSION))
    _write_string(out, data.name)
    _write(out, "f", data.transform)
    out.write(struct.pack("<I", len(data.bones)))
    for bone in data.bones:
        _write_string(out, bone.name)
        out.write(struct.pack("<i", bone.parent))
        _write(out, "f", bone.inverse_bind)
        _write(out, "f", bone.rest)
    out.write(struct.pack("<I", len(data.submeshes)))
    for sub in data.submeshes:
        _write_string(out, sub.texture)
        out.write(struct.pack("<I", sub.index_count))
        _write(out, "f", sub.factors)
        _write(out, "f", [sub.alpha_cutoff])
    out.write(struct.pack("<I", data.vertex_count))
    for v in range(data.vertex_count):
        _write(out, "f", data.vertices[v * FLOATS_PER_VERTEX:(v + 1) * FLOATS_PER_VERTEX])
        _write(out, "H", data.joints[v * INFLUENCES:(v + 1) * INFLUENCES])
        _write(out, "f", data.weights[v * INFLUENCES:(v + 1) * INFLUENCES])
    out.write(struct.pack("<I", len(data.indices)))
    _write(out, "I", data.indices)
    out.write(struct.pack("<I", len(data.animations)))
    for anim in data.animations:
        _write_string(out, anim.name)
        out.write(struct.pack("<fI", anim.frame_rate, anim.frame_count))
        _write(out, "f", anim.samples)


def to_bytes(data: SkeletalData) -> bytes:
    buf = io.BytesIO()
    write_rfskel(buf, data)
    return buf.getvalue()


def _read_exact(src: BinaryIO, size: int) -> bytes:
    data = src.read(size)
    if len(data) != size:
        raise FormatError("file ends early")
    return data


def _read_struct(src: BinaryIO, fmt: str):
    return struct.unpack(fmt, _read_exact(src, struct.calcsize(fmt)))


def _read_string(src: BinaryIO) -> str:
    (length,) = _read_struct(src, "<I")
    return _read_exact(src, length).decode("utf-8")


def _read(src: BinaryIO, typecode: str, count: int) -> list:
    buf = array(typecode)
    buf.frombytes(_read_exact(src, count * buf.itemsize))
    if sys.byteorder != "little":
        buf.byteswap()
    return buf.tolist()


def read_rfskel(src: BinaryIO) -> SkeletalData:
    """Read a .rfskel file object back. Raises FormatError on bad input."""
    magic, version = _read_struct(src, "<4sI")
    if magic != MAGIC:
        raise FormatError("not an .rfskel file (bad magic)")
    if version not in (1, 2, FORMAT_VERSION):
        raise FormatError(f"unsupported .rfskel version {version}")
    data = SkeletalData(name=_read_string(src), transform=tuple(_read(src, "f", MATRIX_SIZE)))
    (bone_count,) = _read_struct(src, "<I")
    for _ in range(bone_count):
        name = _read_string(src)
        (parent,) = _read_struct(src, "<i")
        data.bones.append(Bone(name, parent, tuple(_read(src, "f", MATRIX_SIZE)), tuple(_read(src, "f", POSE_SIZE))))
    (submesh_count,) = _read_struct(src, "<I")
    for _ in range(submesh_count):
        texture = _read_string(src)
        (index_count,) = _read_struct(src, "<I")
        factors = tuple(_read(src, "f", FACTOR_COUNT)) if version >= 2 else DEFAULT_FACTORS
        cutoff = _read(src, "f", 1)[0] if version >= 3 else 0.0
        data.submeshes.append(Submesh(texture, index_count, factors, cutoff))
    (vertex_count,) = _read_struct(src, "<I")
    for _ in range(vertex_count):
        data.vertices.extend(_read(src, "f", FLOATS_PER_VERTEX))
        data.joints.extend(_read(src, "H", INFLUENCES))
        data.weights.extend(_read(src, "f", INFLUENCES))
    (index_count,) = _read_struct(src, "<I")
    data.indices = _read(src, "I", index_count)
    (animation_count,) = _read_struct(src, "<I")
    for _ in range(animation_count):
        name = _read_string(src)
        frame_rate, frame_count = _read_struct(src, "<fI")
        samples = _read(src, "f", frame_count * bone_count * POSE_SIZE)
        data.animations.append(Animation(name, frame_rate, frame_count, samples))
    if src.read(1):
        raise FormatError("unexpected bytes after the last animation")
    validate(data)
    return data


def best_influences(groups: list[tuple[int, float]]) -> tuple[list[int], list[float]]:
    """The INFLUENCES strongest (bone, weight) pairs, weights scaled to add up to 1. A vertex
    with no weight at all goes fully to bone 0. Unused slots get bone 0 and weight 0."""
    strongest = sorted((g for g in groups if g[1] > 0.0), key=lambda g: -g[1])[:INFLUENCES]
    total = sum(w for _, w in strongest)
    if total <= 0.0:
        return [0] * INFLUENCES, [1.0] + [0.0] * (INFLUENCES - 1)
    joints = [b for b, _ in strongest] + [0] * (INFLUENCES - len(strongest))
    weights = [w / total for _, w in strongest] + [0.0] * (INFLUENCES - len(strongest))
    return joints, weights
