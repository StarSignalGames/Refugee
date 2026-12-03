"""Tests for the scene export's files: scene.json and the .rfanim animation. Run from BlenderXPort with: python -m unittest

These load scenefmt.py directly, so no Blender (and no bpy) is needed.
"""

import importlib.util
import io
import json
import os
import struct
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCENEFMT_PATH = os.path.join(HERE, "..", "addons", "refugee_xport", "scenefmt.py")

spec = importlib.util.spec_from_file_location("scenefmt", SCENEFMT_PATH)
sf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sf)


def node(name, type_="empty", parent=sf.NO_PARENT, **extra):
    base = {
        "name": name,
        "type": type_,
        "parent": parent,
        "translation": [0.0, 0.0, 0.0],
        "rotation": [0.0, 0.0, 0.0, 1.0],
        "scale": [1.0, 1.0, 1.0],
        "mesh": None,
        "skeletal": None,
        "camera": None,
        "light": None,
        "animated": False,
    }
    base.update(extra)
    return base


class SafeNameTests(unittest.TestCase):
    def test_names_are_made_safe_and_unique(self):
        taken = set()
        self.assertEqual(sf.safe_name("Logo / main", taken, ".rfmesh"), "Logo_main.rfmesh")
        self.assertEqual(sf.safe_name("Logo / main", taken, ".rfmesh"), "Logo_main_2.rfmesh")
        self.assertEqual(sf.safe_name("logo_main", taken, ".rfmesh"), "logo_main_3.rfmesh", "case-insensitive: file systems on Windows")

    def test_an_empty_name_gets_a_placeholder(self):
        self.assertEqual(sf.safe_name("...", set(), ".rfmesh"), "unnamed.rfmesh")


class SceneDocumentTests(unittest.TestCase):
    def camera_scene(self):
        nodes = [
            node("Root"),
            node("Logo", "mesh", parent=0, mesh="Logo.rfmesh"),
            node("Camera", "camera", parent=0, camera={"fov_y_deg": 39.6, "lens_mm": 50.0, "sensor_mm": 36.0, "near": 0.1, "far": 1000.0}),
            node("Key", "light", parent=0, light={"kind": "point", "color": [1, 1, 1], "energy": 1000.0, "radius": 0.0, "spot_angle_deg": 0.0, "spot_blend": 0.0, "range": None, "shadows": True}),
        ]
        return nodes

    def test_a_document_round_trips_through_json(self):
        nodes = self.camera_scene()
        document = sf.scene_document("Star Signal", 24.0, 1, 120, nodes, camera=2, animation="scene.rfanim")
        loaded = json.loads(sf.scene_json_bytes(document).decode("utf-8"))
        self.assertEqual(loaded["format"], "RFSCENE")
        self.assertEqual(loaded["version"], sf.SCENE_VERSION)
        self.assertEqual(loaded["camera"], 2)
        self.assertEqual(loaded["fps"], 24.0)
        self.assertEqual(loaded["frame_end"], 120)
        self.assertEqual([n["name"] for n in loaded["nodes"]], ["Root", "Logo", "Camera", "Key"])

    def test_the_camera_must_be_a_camera_node(self):
        nodes = self.camera_scene()
        with self.assertRaises(sf.SceneError):
            sf.scene_document("x", 24.0, 1, 2, nodes, camera=1, animation=None)  # node 1 is the mesh
        with self.assertRaises(sf.SceneError):
            sf.scene_document("x", 24.0, 1, 2, nodes, camera=9, animation=None)

    def test_a_parent_must_come_before_its_child(self):
        nodes = [node("Child", parent=1), node("Parent")]
        with self.assertRaises(sf.SceneError):
            sf.validate_nodes(nodes, camera=1)

    def test_an_unknown_type_is_refused(self):
        nodes = [node("Thing", "curve")]
        with self.assertRaises(sf.SceneError):
            sf.validate_nodes(nodes, camera=0)

    def test_transform_lengths_are_checked(self):
        bad = node("Bad")
        bad["rotation"] = [0.0, 0.0, 1.0]
        with self.assertRaises(sf.SceneError):
            sf.validate_nodes([bad], camera=0)


class AnimationTests(unittest.TestCase):
    def values(self, frames, base):
        row = []
        for f in range(frames):
            row.extend([base + f, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 50.0, 36.0, 1.0, 0.5, 0.25, 800.0])
        return row

    def test_an_animation_round_trips(self):
        anim = sf.Animation(fps=24.0, frame_start=1, frame_count=3, tracks=[sf.Track(2, self.values(3, 0.0)), sf.Track(5, self.values(3, 10.0))])
        raw = sf.anim_to_bytes(anim)
        back = sf.read_rfanim(io.BytesIO(raw))
        self.assertEqual(back.fps, 24.0)
        self.assertEqual(back.frame_start, 1)
        self.assertEqual(back.frame_count, 3)
        self.assertEqual([t.node for t in back.tracks], [2, 5])
        self.assertEqual(back.tracks[1].values[0], 10.0)
        self.assertEqual(len(back.tracks[0].values), 3 * sf.CHANNELS)

    def test_the_header_is_as_documented(self):
        anim = sf.Animation(fps=30.0, frame_start=-4, frame_count=1, tracks=[sf.Track(0, self.values(1, 0.0))])
        raw = sf.anim_to_bytes(anim)
        magic, version, fps, start, frames, tracks = struct.unpack("<4sIfiII", raw[:24])
        self.assertEqual((magic, version, fps, start, frames, tracks), (b"RFAN", sf.ANIM_VERSION, 30.0, -4, 1, 1))

    def test_a_track_must_hold_every_frame(self):
        anim = sf.Animation(fps=24.0, frame_start=1, frame_count=3, tracks=[sf.Track(0, self.values(2, 0.0))])
        with self.assertRaises(sf.SceneError):
            sf.anim_to_bytes(anim)

    def test_a_bad_magic_is_refused(self):
        with self.assertRaises(sf.SceneError):
            sf.read_rfanim(io.BytesIO(b"XXXX" + b"\x00" * 20))

    def test_a_short_file_is_refused(self):
        anim = sf.Animation(fps=24.0, frame_start=1, frame_count=2, tracks=[sf.Track(0, self.values(2, 0.0))])
        raw = sf.anim_to_bytes(anim)
        with self.assertRaises(sf.SceneError):
            sf.read_rfanim(io.BytesIO(raw[:-8]))

    def test_every_channel_count_is_sixteen(self):
        self.assertEqual(sf.CHANNELS, 16)
        self.assertEqual(len(self.values(1, 0.0)), sf.CHANNELS)


class PostAnimationTests(unittest.TestCase):
    def sample(self):
        channels = [
            sf.PostChannel("Bloom", "@enabled", 0),
            sf.PostChannel("Bloom", "Intensity", 0),
            sf.PostChannel("Bloom", "Tint", 0),
            sf.PostChannel("Bloom", "Tint", 1),
            sf.PostChannel("Bloom", "Tint", 2),
        ]
        values = []
        for frame in range(3):
            values += [1.0 if frame < 2 else 0.0, 0.5 + frame, 0.1, 0.2, 0.3 * frame]
        return sf.PostAnimation(24.0, 1, 3, channels, values)

    def test_round_trip(self):
        anim = self.sample()
        back = sf.read_rfpanim(io.BytesIO(sf.post_anim_to_bytes(anim)))
        self.assertEqual(back.fps, 24.0)
        self.assertEqual(back.frame_start, 1)
        self.assertEqual(back.frame_count, 3)
        self.assertEqual([(c.effect, c.property, c.component) for c in back.channels], [(c.effect, c.property, c.component) for c in anim.channels])
        as_f32 = [struct.unpack("<f", struct.pack("<f", v))[0] for v in anim.values]  # the file stores float32
        self.assertEqual(back.values, as_f32)

    def test_header_and_magic(self):
        raw = sf.post_anim_to_bytes(self.sample())
        self.assertEqual(raw[:4], b"RFPA")
        self.assertEqual(struct.unpack_from("<I", raw, 4)[0], sf.POST_ANIM_VERSION)

    def test_a_value_count_that_does_not_match_is_refused(self):
        anim = self.sample()
        anim.values = anim.values[:-1]
        with self.assertRaises(sf.SceneError):
            sf.post_anim_to_bytes(anim)

    def test_bad_magic_and_truncation_are_refused(self):
        raw = sf.post_anim_to_bytes(self.sample())
        with self.assertRaises(sf.SceneError):
            sf.read_rfpanim(io.BytesIO(b"NOPE" + raw[4:]))
        with self.assertRaises(sf.SceneError):
            sf.read_rfpanim(io.BytesIO(raw[:-4]))


if __name__ == "__main__":
    unittest.main()
