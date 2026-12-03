"""Round-trip tests for the .rfskel format. Run from BlenderXPort with: python -m unittest

These load skeletal.py directly, so no Blender (and no bpy) is needed.
"""

import importlib.util
import io
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SKELETAL_PATH = os.path.join(HERE, "..", "addons", "refugee_xport", "skeletal.py")

spec = importlib.util.spec_from_file_location("rfskel_format", SKELETAL_PATH)
sk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sk)


def two_bone_arm():
    """A triangle skinned to a two-bone chain, with one two-frame animation."""
    bones = [
        sk.Bone("upper", sk.NO_PARENT, sk.IDENTITY, sk.REST_IDENTITY),
        sk.Bone(
            "lower",
            0,
            (1, 0, 0, -1.0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1),
            (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0),
        ),
    ]
    vertices = [
        0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0,
        2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0,
    ]
    joints = [0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0]
    weights = [1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    frame = list(sk.REST_IDENTITY) + [1.0, 0.0, 0.0, 0.0, 0.0, 0.7071, 0.7071, 1.0, 1.0, 1.0]
    anim = sk.Animation("Bend", 24.0, 2, frame + frame)
    return sk.SkeletalData(
        name="Arm",
        transform=(1, 0, 0, 3.0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1),
        bones=bones,
        submeshes=[sk.Submesh("textures/skin.png", 3)],
        vertices=vertices,
        joints=joints,
        weights=weights,
        indices=[0, 1, 2],
        animations=[anim, sk.Animation("Still", 30.0, 1, list(sk.REST_IDENTITY) * 2)],
    )


class RoundTrip(unittest.TestCase):
    def test_everything_survives_a_round_trip(self):
        data = two_bone_arm()
        back = sk.read_rfskel(io.BytesIO(sk.to_bytes(data)))
        self.assertEqual(back.name, "Arm")
        self.assertEqual([b.name for b in back.bones], ["upper", "lower"])
        self.assertEqual(back.bones[1].parent, 0)
        self.assertEqual(back.joints, data.joints)
        self.assertEqual(back.indices, data.indices)
        self.assertEqual(back.submeshes[0].texture, "textures/skin.png")
        self.assertEqual([a.name for a in back.animations], ["Bend", "Still"])
        self.assertEqual(back.animations[0].frame_count, 2)
        for got, want in zip(back.animations[0].samples, data.animations[0].samples):
            self.assertAlmostEqual(got, want, places=5)
        for got, want in zip(back.weights, data.weights):
            self.assertAlmostEqual(got, want, places=6)
        self.assertAlmostEqual(back.transform[3], 3.0)

    def test_header_and_size(self):
        raw = sk.to_bytes(two_bone_arm())
        self.assertEqual(raw[:4], b"RFSK")
        self.assertEqual(int.from_bytes(raw[4:8], "little"), sk.FORMAT_VERSION)


class Validation(unittest.TestCase):
    def assert_rejected(self, data, message):
        with self.assertRaisesRegex(sk.FormatError, message):
            sk.to_bytes(data)

    def test_parent_must_come_first(self):
        data = two_bone_arm()
        data.bones[0].parent = 1
        self.assert_rejected(data, "not an earlier bone")

    def test_joint_must_exist(self):
        data = two_bone_arm()
        data.joints[0] = 7
        self.assert_rejected(data, "bone that does not exist")

    def test_weights_must_add_up_to_one(self):
        data = two_bone_arm()
        data.weights[0] = 0.4
        self.assert_rejected(data, "add up to")

    def test_animation_size_must_match_the_skeleton(self):
        data = two_bone_arm()
        data.animations[0].samples.pop()
        self.assert_rejected(data, "sample values")

    def test_animation_names_are_unique(self):
        data = two_bone_arm()
        data.animations[1].name = "Bend"
        self.assert_rejected(data, "used twice")

    def test_truncated_file_is_rejected(self):
        raw = sk.to_bytes(two_bone_arm())
        with self.assertRaisesRegex(sk.FormatError, "ends early"):
            sk.read_rfskel(io.BytesIO(raw[:-3]))

    def test_trailing_bytes_are_rejected(self):
        raw = sk.to_bytes(two_bone_arm())
        with self.assertRaisesRegex(sk.FormatError, "unexpected bytes"):
            sk.read_rfskel(io.BytesIO(raw + b"\0"))


class Influences(unittest.TestCase):
    def test_keeps_the_four_strongest_and_normalises(self):
        joints, weights = sk.best_influences([(3, 0.1), (1, 0.4), (5, 0.2), (2, 0.2), (4, 0.05)])
        self.assertEqual(joints, [1, 5, 2, 3])
        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertAlmostEqual(weights[0], 0.4 / 0.9)

    def test_unweighted_vertex_goes_to_the_first_bone(self):
        self.assertEqual(sk.best_influences([]), ([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]))


if __name__ == "__main__":
    unittest.main()
