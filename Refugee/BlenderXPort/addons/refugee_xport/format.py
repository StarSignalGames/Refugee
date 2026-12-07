"""The .rfmesh binary format: a scene of meshes for NanoEngine.

This module does not import bpy, so it can be tested with plain Python.

Layout (all values little-endian):

    header
        magic           4 bytes  b"RFMS"
        version         u32      FORMAT_VERSION
        mesh_count      u32

    per mesh
        name            string   (u32 byte length, then UTF-8 bytes)
        parent          i32      index of the parent mesh in this file, or NO_PARENT (-1)
        transform       16 x f32 local transform, row-major 4x4 (translation in the last column,
                                 indices 3, 7, 11). A point transforms as M * (x, y, z, 1).
        submesh_count   u32
        per submesh
            texture     string   colour texture path, or "" for none
            index_count u32      number of indices in this submesh
            factors     10 x f32 the material's factors: base colour rgba (4), emissive rgb (3), emissive strength (1),
                                 metallic (1), roughness (1). Without them the engine would draw every surface grey.
            alpha_cutoff f32     (version 3) a cut-out: nothing is drawn where the colour texture's alpha is below this;
                                 0 for an opaque surface
        vertex_count    u32
        vertices        vertex_count x 8 x f32   position xyz, normal xyz, uv xy
        index_count     u32      total of the submesh index counts
        indices         index_count x u32        triangles, grouped by submesh in order

Submeshes are in material-slot order. Each triangle's three indices point into this mesh's
own vertex list.
"""

from __future__ import annotations

import io
import struct
import sys
from array import array
from dataclasses import dataclass, field
from typing import BinaryIO

MAGIC = b"RFMS"
FORMAT_VERSION = 3  # 2 added each submesh's material factors, 3 its alpha cutoff (the engine still reads 1 and 2)
NO_PARENT = -1
FACTOR_COUNT = 10
DEFAULT_FACTORS = (1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0)
FLOATS_PER_VERTEX = 8  # position xyz, normal xyz, uv xy
MATRIX_SIZE = 16


@dataclass
class Submesh:
    texture: str  # colour texture path, "" for none
    index_count: int
    # base colour rgba, emissive rgb, emissive strength, metallic, roughness (see FACTOR_COUNT)
    factors: tuple = DEFAULT_FACTORS
    alpha_cutoff: float = 0.0  # a cut-out below this alpha; 0 is opaque


@dataclass
class MeshData:
    name: str
    parent: int = NO_PARENT
    transform: tuple = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    submeshes: list[Submesh] = field(default_factory=list)
    vertices: list[float] = field(default_factory=list)  # FLOATS_PER_VERTEX per vertex
    indices: list[int] = field(default_factory=list)  # triangles, grouped by submesh

    @property
    def vertex_count(self) -> int:
        return len(self.vertices) // FLOATS_PER_VERTEX


class FormatError(ValueError):
    """The data cannot be written, or a file is not a valid .rfmesh."""


def validate(meshes: list[MeshData]) -> None:
    """Raise FormatError if any mesh is inconsistent. Called before anything is written."""
    for i, mesh in enumerate(meshes):
        where = f"mesh {i} ({mesh.name!r})"
        if not (-1 <= mesh.parent < len(meshes)) or mesh.parent == i:
            raise FormatError(f"{where}: parent index {mesh.parent} is out of range")
        if len(mesh.transform) != MATRIX_SIZE:
            raise FormatError(f"{where}: transform needs {MATRIX_SIZE} numbers")
        if len(mesh.vertices) % FLOATS_PER_VERTEX:
            raise FormatError(f"{where}: vertex data is not a multiple of {FLOATS_PER_VERTEX}")
        if len(mesh.indices) % 3:
            raise FormatError(f"{where}: index count {len(mesh.indices)} is not a multiple of 3")
        total = sum(sub.index_count for sub in mesh.submeshes)
        for sub in mesh.submeshes:
            if len(sub.factors) != FACTOR_COUNT:
                raise FormatError(f"{where}: a submesh's factors need {FACTOR_COUNT} numbers")
        if total != len(mesh.indices):
            raise FormatError(f"{where}: submeshes cover {total} indices, mesh has {len(mesh.indices)}")
        count = mesh.vertex_count
        if any(not (0 <= index < count) for index in mesh.indices):
            raise FormatError(f"{where}: an index points outside its {count} vertices")


def _write_string(out: BinaryIO, text: str) -> None:
    data = text.encode("utf-8")
    out.write(struct.pack("<I", len(data)))
    out.write(data)


def _write_floats(out: BinaryIO, values: list[float]) -> None:
    buf = array("f", values)
    if sys.byteorder != "little":
        buf.byteswap()
    out.write(buf.tobytes())


def _write_uints(out: BinaryIO, values: list[int]) -> None:
    buf = array("I", values)
    if sys.byteorder != "little":
        buf.byteswap()
    out.write(buf.tobytes())


def write_rfmesh(out: BinaryIO, meshes: list[MeshData]) -> None:
    """Write `meshes` to a binary file object. Validates everything first."""
    validate(meshes)
    out.write(struct.pack("<4sII", MAGIC, FORMAT_VERSION, len(meshes)))
    for mesh in meshes:
        _write_string(out, mesh.name)
        out.write(struct.pack("<i", mesh.parent))
        _write_floats(out, list(mesh.transform))
        out.write(struct.pack("<I", len(mesh.submeshes)))
        for sub in mesh.submeshes:
            _write_string(out, sub.texture)
            out.write(struct.pack("<I", sub.index_count))
            _write_floats(out, list(sub.factors))
            _write_floats(out, [float(sub.alpha_cutoff)])
        out.write(struct.pack("<I", mesh.vertex_count))
        _write_floats(out, mesh.vertices)
        out.write(struct.pack("<I", len(mesh.indices)))
        _write_uints(out, mesh.indices)


def to_bytes(meshes: list[MeshData]) -> bytes:
    buf = io.BytesIO()
    write_rfmesh(buf, meshes)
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


def _read_array(src: BinaryIO, typecode: str, count: int) -> list:
    buf = array(typecode)
    buf.frombytes(_read_exact(src, count * buf.itemsize))
    if sys.byteorder != "little":
        buf.byteswap()
    return buf.tolist()


def read_rfmesh(src: BinaryIO) -> list[MeshData]:
    """Read a .rfmesh file object back into mesh data. Raises FormatError on bad input."""
    magic, version, count = _read_struct(src, "<4sII")
    if magic != MAGIC:
        raise FormatError("not an .rfmesh file (bad magic)")
    if version not in (2, FORMAT_VERSION):
        raise FormatError(f"unsupported .rfmesh version {version}")
    meshes: list[MeshData] = []
    for _ in range(count):
        name = _read_string(src)
        (parent,) = _read_struct(src, "<i")
        transform = tuple(_read_array(src, "f", MATRIX_SIZE))
        (submesh_count,) = _read_struct(src, "<I")
        submeshes = []
        for _ in range(submesh_count):
            texture = _read_string(src)
            (index_count,) = _read_struct(src, "<I")
            factors = tuple(_read_array(src, "f", FACTOR_COUNT))
            cutoff = _read_array(src, "f", 1)[0] if version >= 3 else 0.0
            submeshes.append(Submesh(texture, index_count, factors, cutoff))
        (vertex_count,) = _read_struct(src, "<I")
        vertices = _read_array(src, "f", vertex_count * FLOATS_PER_VERTEX)
        (index_count,) = _read_struct(src, "<I")
        indices = _read_array(src, "I", index_count)
        meshes.append(MeshData(name, parent, transform, submeshes, vertices, indices))
    validate(meshes)  # a file that reads cleanly but is inconsistent is still an error
    return meshes
