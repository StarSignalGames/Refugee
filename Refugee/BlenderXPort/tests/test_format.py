"""Round-trip tests for the .rfmesh format. Run from BlenderXPort with: python -m unittest

These load format.py directly, so no Blender (and no bpy) is needed.
"""

import importlib.util
import io
import os
import struct
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
FORMAT_PATH = os.path.join(HERE, "..", "addons", "refugee_xport", "format.py")

spec = importlib.util.spec_from_file_location("rfmesh_format", FORMAT_PATH)
fmt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fmt)


def triangle_mesh(name="tri", parent=fmt.NO_PARENT, texture="textures/brick.png"):
    # One triangle: three vertices with position, normal and uv.
    vertices = [
        0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0,
        0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0,
    ]
    return fmt.MeshData(
        name=name,
        parent=parent,
        transform=(1, 0, 0, 2.5, 0, 1, 0, -1.0, 0, 0, 1, 4.0, 0, 0, 0, 1),
        submeshes=[fmt.Submesh(texture, 3)],
        vertices=vertices,
        indices=[0, 1, 2],
    )


class RoundTripTests(unittest.TestCase):
    def roundtrip(self, meshes):
        return fmt.read_rfmesh(io.BytesIO(fmt.to_bytes(meshes)))

    def test_header_is_magic_version_and_count(self):
        data = fmt.to_bytes([triangle_mesh(), triangle_mesh("b")])
        magic, version, count = struct.unpack_from("<4sII", data, 0)
        self.assertEqual(magic, b"RFMS")
        self.assertEqual(version, fmt.FORMAT_VERSION)
        self.assertEqual(count, 2)

    def test_names_parents_and_transforms_survive(self):
        parent = triangle_mesh("cube")
        child = triangle_mesh("sphere", parent=0)
        back = self.roundtrip([parent, child])
        self.assertEqual([m.name for m in back], ["cube", "sphere"])
        self.assertEqual(back[0].parent, fmt.NO_PARENT)
        self.assertEqual(back[1].parent, 0)
        for got, want in zip(back[0].transform, parent.transform):
            self.assertAlmostEqual(got, want, places=6)

    def test_vertices_indices_and_textures_survive(self):
        mesh = triangle_mesh(texture="textures/brick_basecolor.png")
        back = self.roundtrip([mesh])[0]
        self.assertEqual(back.submeshes, [fmt.Submesh("textures/brick_basecolor.png", 3)])
        self.assertEqual(back.indices, [0, 1, 2])
        self.assertEqual(back.vertex_count, 3)
        for got, want in zip(back.vertices, mesh.vertices):
            self.assertAlmostEqual(got, want, places=6)

    def test_empty_texture_and_several_submeshes(self):
        mesh = fmt.MeshData(
            name="two_materials",
            submeshes=[fmt.Submesh("", 3), fmt.Submesh("a.png", 3)],
            vertices=triangle_mesh().vertices,
            indices=[0, 1, 2, 2, 1, 0],
        )
        back = self.roundtrip([mesh])[0]
        self.assertEqual(back.submeshes, [fmt.Submesh("", 3), fmt.Submesh("a.png", 3)])
        self.assertEqual(back.indices, [0, 1, 2, 2, 1, 0])

    def test_unicode_names_round_trip(self):
        back = self.roundtrip([triangle_mesh(name="Ruína_ünïcode")])[0]
        self.assertEqual(back.name, "Ruína_ünïcode")

    def test_a_scene_with_no_meshes_is_valid(self):
        self.assertEqual(self.roundtrip([]), [])


class ValidationTests(unittest.TestCase):
    def assertRejected(self, mesh):
        with self.assertRaises(fmt.FormatError):
            fmt.to_bytes([mesh])

    def test_index_outside_the_vertices_is_rejected(self):
        mesh = triangle_mesh()
        mesh.indices = [0, 1, 7]
        self.assertRejected(mesh)

    def test_submeshes_must_cover_all_indices(self):
        mesh = triangle_mesh()
        mesh.submeshes = [fmt.Submesh("", 6)]
        self.assertRejected(mesh)

    def test_parent_must_exist_and_not_be_self(self):
        mesh = triangle_mesh(parent=3)
        self.assertRejected(mesh)
        self_parent = triangle_mesh(parent=0)
        self.assertRejected(self_parent)

    def test_bad_magic_is_rejected_on_read(self):
        with self.assertRaises(fmt.FormatError):
            fmt.read_rfmesh(io.BytesIO(b"NOPE" + b"\x00" * 8))

    def test_truncated_file_is_rejected_on_read(self):
        data = fmt.to_bytes([triangle_mesh()])
        with self.assertRaises(fmt.FormatError):
            fmt.read_rfmesh(io.BytesIO(data[:-4]))


if __name__ == "__main__":
    unittest.main()
