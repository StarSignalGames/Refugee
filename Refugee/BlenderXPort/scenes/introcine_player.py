"""The player character's performance in the opening cinematic: appended from scenes/Characters/Player/Player.blend (built
by make_player_character.py) and animated through his rig's controls, for make_introcine_scene.py.

He lies dazed on the forest floor, lifts a hand to his head, sits up, rolls to one knee and pushes himself up, looks about,
turns to the light through the leaves and walks to the ridge, where he stands, looks up at the sky, back over his shoulder,
and asks where he is.

The animation is computed frame by frame and written as one key per frame (the exporter samples every frame anyway):
  - key poses, blended with monotone cubic curves (no overshoot, holds stay still, moves ease in and out);
  - the feet are IK controls planted on the ground: each step lifts the heel, rolls off the toe, swings in an arc and lands
    heel first, so the feet never slide; the knees follow poles in front of them;
  - the pelvis bobs and sways over the standing foot as he walks, the shoulders counter the hips and the arms swing;
  - on top of it all: breathing, a slow shift of weight while standing, and the small jumps of the eyes (saccades).
"""

import bisect
import math
import os
import random
import shutil

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PLAYER_BLEND = os.path.join(ROOT, "scenes", "Characters", "Player", "Player.blend")
PLAYER_TEXTURES = os.path.join(ROOT, "scenes", "Characters", "Player", "textures")

FINGERS = ["index", "middle", "ring", "pinky"]
STAND_Z = 0.952          # the pelvis's height standing (knees just short of straight)
STEP = 0.66              # walking stride (one foot's step)
FOOT_SPAN = 0.105        # each ankle from the body's centre line


# ====================================================================== appending the character
def append_player(scene, export_textures):
    """Appends the Player collection, with its textures copied next to the export. Returns the rig."""
    with bpy.data.libraries.load(PLAYER_BLEND, link=False) as (src, dst):
        dst.collections = ["Player"]
    collection = dst.collections[0]
    scene.collection.children.link(collection)
    os.makedirs(export_textures, exist_ok=True)
    for image in bpy.data.images:
        name = os.path.basename(image.filepath)
        if not name.startswith("Player_"):
            continue
        source = os.path.join(PLAYER_TEXTURES, name)
        target = os.path.join(export_textures, name)
        shutil.copyfile(source, target)
        image.filepath = target
        for map_name in os.listdir(PLAYER_TEXTURES):       # the maps found by name (normal, roughness, occlusion)
            if map_name.startswith(name.rsplit("_", 1)[0] + "_"):
                shutil.copyfile(os.path.join(PLAYER_TEXTURES, map_name), os.path.join(export_textures, map_name))
    rig = next(o for o in collection.objects if o.type == "ARMATURE")
    if rig.animation_data:
        rig.animation_data_clear()
    return rig


# ====================================================================== curves
class Track:
    """A value through key times, blended with a monotone cubic (Fritsch-Carlson): no overshoot, flat at holds."""

    def __init__(self):
        self.times, self.values = [], []

    def key(self, t, value):
        i = bisect.bisect(self.times, t)
        self.times.insert(i, t)
        self.values.insert(i, value)

    def _slopes(self, comp):
        t, v = self.times, [x[comp] if isinstance(x, (tuple, list, Vector)) else x for x in self.values]
        n = len(t)
        d = [(v[k + 1] - v[k]) / max(t[k + 1] - t[k], 1e-6) for k in range(n - 1)]
        m = [0.0] * n
        for k in range(1, n - 1):
            if d[k - 1] * d[k] <= 0:
                m[k] = 0.0
            else:
                w1 = 2 * (t[k + 1] - t[k]) + (t[k] - t[k - 1])
                w2 = (t[k + 1] - t[k]) + 2 * (t[k] - t[k - 1])
                m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])
        return v, m

    def at_last_before(self, time):
        """The value of the last key before `time`."""
        return self.values[max(bisect.bisect_left(self.times, time) - 1, 0)]

    def prepare(self):
        first = self.values[0]
        self.size = len(first) if isinstance(first, (tuple, list, Vector)) else 0
        self.cache = [self._slopes(c) for c in range(max(self.size, 1))]

    def at(self, time):
        t = self.times
        out = []
        for v, m in self.cache:
            if time <= t[0]:
                out.append(v[0])
                continue
            if time >= t[-1]:
                out.append(v[-1])
                continue
            k = bisect.bisect(t, time) - 1
            h = t[k + 1] - t[k]
            u = (time - t[k]) / h
            h00, h10, h01, h11 = 2 * u ** 3 - 3 * u * u + 1, u ** 3 - 2 * u * u + u, -2 * u ** 3 + 3 * u * u, u ** 3 - u * u
            out.append(h00 * v[k] + h10 * h * m[k] + h01 * v[k + 1] + h11 * h * m[k + 1])
        return tuple(out) if self.size else out[0]


def smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def noise1(t, seed):
    """Smooth 1D noise in -1..1."""
    i = math.floor(t)
    f = t - i
    rnd = lambda k: random.Random(k * 7919 + seed * 104729).uniform(-1, 1)
    return rnd(i) + (rnd(i + 1) - rnd(i)) * (f * f * (3 - 2 * f))


# ====================================================================== the performance
# points round a boot's outline in the rest pose, x from the foot's centre line (make_player_character.py, boots_field)
BOOT = [(dx, y, 0.0) for dx in (-0.052, 0.0, 0.052) for y in (0.079, 0.0, -0.07, -0.12, -0.18)] + [
    (0.0, 0.102, 0.058), (0.0, 0.092, 0.02), (0.0, -0.195, 0.0), (0.0, -0.216, 0.042), (0.06, 0.02, 0.1), (-0.06, 0.02, 0.1)]


class Performance:
    def __init__(self, rig, ground, fps, end):
        self.rig, self.ground, self.fps, self.end = rig, ground, fps, end
        self.tracks = {}
        self.walks = []        # procedural walks: (t0, t1, start, end, yaw)
        self.rest = {pb.name: rig.data.bones[pb.name].matrix_local.copy() for pb in rig.pose.bones}

    def k(self, channel, t, value):
        self.tracks.setdefault(channel, Track()).key(t, value)

    def pose(self, t, **channels):
        for channel, value in channels.items():
            self.k(channel.replace("__", "."), t, value)

    # ------------------------------------------------------------ body frame helpers
    @staticmethod
    def facing(yaw):
        a = math.radians(yaw)
        return Vector((math.sin(a), -math.cos(a), 0.0))

    @staticmethod
    def left_of(yaw):
        a = math.radians(yaw)
        return Vector((math.cos(a), math.sin(a), 0.0))

    def body_point(self, origin, yaw, left, forward, up=0.0):
        return Vector(origin) + self.left_of(yaw) * left + self.facing(yaw) * forward + Vector((0, 0, up))

    def on_ground(self, p, lift=0.0):
        return Vector((p.x, p.y, self.ground(p.x, p.y) + lift))

    # ------------------------------------------------------------ walking
    def walk(self, t0, t1, start, end, yaw):
        self.walks.append((t0, t1, Vector(start), Vector(end), yaw))

    def walk_state(self, t):
        """Inside a walk: the pelvis, its yaw, each foot's (ball point, yaw, pitch, lift), and the stride phase."""
        for t0, t1, a, b, yaw in self.walks:
            if not (t0 <= t <= t1):
                continue
            dist = (b - a).length
            steps = max(2, round(dist / STEP))
            stride = dist / steps
            ease = 0.9

            def d_of(time):
                # accelerate over `ease` seconds, cruise, decelerate: the distance covered
                total = t1 - t0
                v = dist / (total - ease)
                x = time - t0
                if x < ease:
                    return v * x * x / (2 * ease)
                if x > total - ease:
                    y = total - x
                    return dist - v * y * y / (2 * ease)
                return v * (x - ease / 2)

            # footfalls: alternate feet, each lands ahead of the pelvis; the last brings the feet together
            falls = []
            for i in range(1, steps + 1):
                target = i * stride
                lo, hi = t0, t1
                for _ in range(40):
                    mid = (lo + hi) / 2
                    if d_of(mid) < target - 0.30 * stride:
                        lo = mid
                    else:
                        hi = mid
                falls.append((hi, target, "L" if i % 2 else "R"))
            falls.append((min(falls[-1][0] + 0.55, t1 - 0.05), dist, "R" if steps % 2 else "L"))
            direction = (b - a).normalized()
            out = {}
            for side, s in (("L", 1.0), ("R", -1.0)):
                plants = [(t0 - 1.0, 0.0)] + [(tf, dd) for tf, dd, sd in falls if sd == side]
                lift = pitch = 0.0
                pos_d = plants[0][1]
                for k in range(1, len(plants)):
                    land, dd = plants[k]
                    prev_land, prev_d = plants[k - 1]
                    # it lifts once the other foot has landed (a short double support)
                    others = [tf for tf, _, sd in falls if sd != side and tf < land]
                    start_t = (others[-1] + 0.10) if others else max(t0 + 0.05, land - 0.55)
                    start_t = max(start_t, prev_land + 0.15)
                    if t < start_t - 0.18:
                        break
                    if t < start_t:                       # heel peels up before the toe leaves
                        pos_d, pitch = prev_d, -22.0 * smooth((t - (start_t - 0.18)) / 0.18)
                        break
                    if t < land:
                        u = (t - start_t) / (land - start_t)
                        pos_d = prev_d + (dd - prev_d) * smooth(u)
                        lift = math.sin(math.pi * u) * 0.075 + (0.03 * (1 - u) if u < 0.3 else 0.0)
                        pitch = -22.0 * (1 - smooth(u / 0.35)) + 14.0 * smooth((u - 0.6) / 0.4)
                        break
                    if t < land + 0.12:                   # heel strike, then the sole comes down
                        pos_d, pitch = dd, 14.0 * (1 - smooth((t - land) / 0.12))
                        break
                    pos_d, pitch = dd, 0.0
                centre = a + direction * pos_d
                ball = centre + self.left_of(yaw) * (FOOT_SPAN * s) + self.facing(yaw) * 0.13
                out[side] = (ball, yaw + 7.0 * s, pitch, lift)
            d = d_of(t)
            # the stride's phase (0 at each footfall) for the bob, the sway and the arm swing
            times = [t0] + [tf for tf, _, _ in falls]
            k = max(0, bisect.bisect(times, t) - 1)
            nxt = times[min(k + 1, len(times) - 1)]
            phase = (t - times[k]) / max(nxt - times[k], 1e-3) if nxt > times[k] else 0.0
            leading = falls[k - 1][2] if k > 0 else "R"
            moving = min(1.0, d / 0.35, (dist - d) / 0.35 + 0.15)
            return {"pelvis": a + direction * d, "yaw": yaw, "feet": out, "phase": phase, "leading": leading, "moving": moving}
        return None

    # ------------------------------------------------------------ posing
    def local(self, name, euler_deg):
        pb = self.rig.pose.bones[name]
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Euler([math.radians(a) for a in euler_deg], "XYZ").to_quaternion()

    def world_bone(self, name, position, rotation):
        """Places a bone (parented to the static root) at an armature-space position and rotation (a delta from rest)."""
        rest = self.rest[name]
        m = Matrix.Translation(position) @ (rotation.to_matrix().to_4x4() @ rest.to_3x3().to_4x4())
        # its parent (the root) is never posed, so the pose is the rest matrix times the bone's own transform
        basis = rest.inverted() @ m
        pb = self.rig.pose.bones[name]
        pb.rotation_mode = "QUATERNION"
        loc, rot, _ = basis.decompose()
        pb.location = loc
        pb.rotation_quaternion = rot

    def foot_world(self, side, ball, yaw, pitch, lift, roll=0.0):
        """The foot control from where the ball of the foot is: pitch is toes up (+) or heel up (-), about the ball (heel up)
        or the heel (toes up)."""
        s = 1.0 if side == "L" else -1.0
        rest = self.rest[f"foot_ik.{side}"]
        ankle_rest = rest.to_translation()
        ball_rest = self.rest[f"toe.{side}"].to_translation()
        heel_rest = Vector((ankle_rest.x, ankle_rest.y + 0.045, 0.0))
        # (about +X a forward vector tips down, so toes up is a negative turn)
        rot = Quaternion((0, 0, 1), math.radians(yaw)) @ Quaternion((1, 0, 0), math.radians(-pitch)) @ Quaternion((0, 1, 0), math.radians(roll * s))
        ball = Vector(ball) + Vector((0.0, 0.0, ball_rest.z))            # the ball joint rides above the sole
        # yaw is the world direction he faces (rest faces -Y, yaw 0); the rest foot is placed in the rest frame first
        pivot_rest = ball_rest if pitch <= 0 else heel_rest
        ankle = Vector(ball) + rot @ (ankle_rest - ball_rest) if pitch <= 0 else None
        if ankle is None:
            heel_world = Vector(ball) + Quaternion((0, 0, 1), math.radians(yaw)) @ (heel_rest - ball_rest)
            ankle = heel_world + rot @ (ankle_rest - heel_rest)
        ankle.z += lift
        # the boot's outline (rest pose, metres): whatever would be under the ground lifts the foot
        toe_turn = Quaternion((1, 0, 0), math.radians(min(pitch, 0.0) * 0.9))
        deficit = 0.0
        for q in BOOT:
            p = Vector((q[0] + 0.118 * s, q[1], q[2]))
            if p.y < ball_rest.y:                                        # the toes bend back flat as the heel rises
                p = ball_rest + toe_turn @ (p - ball_rest)
            w = ankle + rot @ (p - ankle_rest)
            deficit = max(deficit, self.ground(w.x, w.y) + 0.004 - w.z)
        ankle.z += deficit
        self.world_bone(f"foot_ik.{side}", ankle, rot)
        return ankle

    def bake(self):
        rig = self.rig
        for track in self.tracks.values():
            track.prepare()
        frames = range(1, self.end + 1)
        names = [pb.name for pb in rig.pose.bones]
        samples = {n: [] for n in names}
        influence = {f"{s}": [] for s in ("L", "R")}
        rng = random.Random(3)
        saccades = []
        t = 0.0
        while t < self.end / self.fps + 1:
            t += rng.uniform(0.5, 2.2)
            saccades.append((t, rng.uniform(-9, 9), rng.uniform(-4, 4)))
        for f in frames:
            t = (f - 1) / self.fps
            self.pose_at(t, saccades)
            for n in names:
                pb = rig.pose.bones[n]
                samples[n].append((tuple(pb.location), tuple(pb.rotation_quaternion)))
            for s in ("L", "R"):
                influence[s].append(rig.pose.bones[f"forearm.{s}"].constraints["IK"].influence)
        self.write(samples, influence)

    def write(self, samples, influence):
        rig = self.rig
        rig.animation_data_create()
        action = bpy.data.actions.new("Intro")
        rig.animation_data.action = action
        count = self.end

        def curve(path, index, values):
            fc = action.fcurve_ensure_for_datablock(rig, path, index=index)
            fc.keyframe_points.add(count)
            co = []
            for f, v in enumerate(values, start=1):
                co += [float(f), float(v)]
            fc.keyframe_points.foreach_set("co", co)
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
            fc.update()

        for name, rows in samples.items():
            pb = rig.pose.bones[name]
            moved = any(abs(c) > 1e-6 for loc, _ in rows for c in loc)
            if moved:
                for i in range(3):
                    curve(f'pose.bones["{name}"].location', i, [loc[i] for loc, _ in rows])
            prev = None
            fixed = []
            for _, q in rows:
                q = Quaternion(q)
                if prev is not None and q.dot(prev) < 0:
                    q.negate()
                prev = q
                fixed.append(q)
            if any(abs(q.angle) > 1e-5 for q in fixed):
                for i in range(4):
                    curve(f'pose.bones["{name}"].rotation_quaternion', i, [q[i] for q in fixed])
        for s, values in influence.items():
            curve(f'pose.bones["forearm.{s}"].constraints["IK"].influence', 0, values)
        action.use_frame_range = True
        action.frame_start, action.frame_end = 1, count

    # ------------------------------------------------------------ one frame
    def value(self, channel, t, default):
        track = self.tracks.get(channel)
        return track.at(t) if track else default

    def pose_at(self, t, saccades):
        rig = self.rig
        for pb in rig.pose.bones:
            pb.location = (0, 0, 0)
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = (1, 0, 0, 0)

        walking = self.walk_state(t)
        breathe = math.sin(t / 4.1 * 2 * math.pi)
        dazed = 1.0 - smooth((t - 20.0) / 6.0)              # heavier breaths while he is dazed

        # the pelvis: from the keys, or the walk
        pos = Vector(self.value("pelvis", t, (0, 0, STAND_Z)))
        yaw, pitch, roll = self.value("pelvis_rot", t, (0, 0, 0))
        arm_swing = 0.0
        if walking:
            ph, mv = walking["phase"], walking["moving"]
            lead = 1.0 if walking["leading"] == "L" else -1.0
            p = walking["pelvis"]
            yaw = walking["yaw"]
            gz = self.ground(p.x, p.y)
            pos = Vector((p.x, p.y, gz + STAND_Z - (0.012 + 0.016 * math.cos(2 * math.pi * ph)) * mv))
            pos += self.left_of(yaw) * (0.022 * lead * math.sin(math.pi * ph) * mv)
            roll += 3.0 * lead * math.sin(math.pi * ph) * mv
            yaw += 4.5 * lead * math.cos(math.pi * ph) * mv
            pitch += 4.0 * mv
            arm_swing = lead * math.cos(math.pi * ph) * mv
        else:
            # standing still: a slow shift of the weight from foot to foot
            standing = self.value("standing", t, 0.0)
            pos += self.left_of(yaw) * (0.012 * noise1(t / 3.5, 11) * standing)
            pos.z += 0.004 * noise1(t / 2.0, 12) * standing
        body = Quaternion((0, 0, 1), math.radians(yaw)) @ Quaternion((1, 0, 0), math.radians(pitch)) @ Quaternion((0, 1, 0), math.radians(-roll))
        self.world_bone("pelvis", pos, body)

        # the spine, neck and head: the keyed bend shared out, against the hips' twist while walking
        fwd, turn, lean = self.value("torso", t, (0, 0, 0))
        hfwd, hturn, hlean = self.value("headlook", t, (0, 0, 0))
        counter = (-(4.5 + 4.0) * arm_swing) if walking else 0.0
        b = 1.2 * breathe * (1 + 1.5 * dazed)
        self.local("spine1", (fwd * 0.3, turn * 0.25 + counter * 0.3, -lean * 0.3))
        self.local("spine2", (fwd * 0.35 + b * 0.4, turn * 0.35 + counter * 0.4, -lean * 0.35))
        self.local("chest", (fwd * 0.35 - b, turn * 0.4 + counter * 0.3, -lean * 0.35))
        sway = 1.2 * noise1(t / 1.7, 21)
        self.local("neck", (hfwd * 0.35 + b * 0.3, hturn * 0.5 + sway * 0.4, -hlean * 0.4))
        self.local("head", (hfwd * 0.65 + 0.8 * noise1(t / 1.3, 22), hturn * 0.5 + sway * 0.6, -hlean * 0.6))

        # the eyes: where he looks, in quick jumps
        k = bisect.bisect([s[0] for s in saccades], t) - 1
        ex, ey = (saccades[k][1], saccades[k][2]) if k >= 0 else (0.0, 0.0)
        jitter = self.value("eyes_free", t, 1.0)
        look_l, look_u = self.value("eyes", t, (0.0, 0.0))
        for side in "LR":
            self.local(f"eye.{side}", (look_u + ey * jitter, 0.0, look_l + ex * jitter))

        # arms (FK: forward swing, out from the side, twist; elbow; wrist), unless a hand is on something (IK)
        for side, s in (("L", 1.0), ("R", -1.0)):
            a_fwd, a_out, a_twist = self.value(f"arm.{side}", t, (6.0, -36.0, 0.0))
            elbow = self.value(f"elbow.{side}", t, 14.0)
            w_flex, w_dev = self.value(f"wrist.{side}", t, (6.0, 0.0))
            swing = -arm_swing * s * 22.0
            self.local(f"clavicle.{side}", (0.0, 0.0, 1.5 * b * 0.3))
            self.local(f"upperarm.{side}", (a_fwd + swing, a_twist * s, a_out * s))
            self.local(f"forearm.{side}", (elbow + (8 if walking else 0) + abs(swing) * 0.3, 0.0, 0.0))
            self.local(f"hand.{side}", (w_flex, 0.0, w_dev * s))
            curl = self.value(f"curl.{side}", t, 0.28)
            for i, name in enumerate(FINGERS):
                c = curl * (1.0 + i * 0.12)
                self.local(f"{name}_01.{side}", (c * 55, 0, 0))
                self.local(f"{name}_02.{side}", (c * 70, 0, 0))
                self.local(f"{name}_03.{side}", (c * 45, 0, 0))
            self.local(f"thumb_02.{side}", (curl * 25, 0, 0))
            self.local(f"thumb_03.{side}", (curl * 30, 0, 0))
            ik = self.value(f"hand_ik.{side}", t, None)
            weight = self.value(f"hand_on.{side}", t, 0.0)
            con = self.rig.pose.bones[f"forearm.{side}"].constraints["IK"]
            con.influence = weight
            self.rig.pose.bones[f"hand.{side}"].constraints["Copy Rotation"].influence = 0.0   # the wrist stays posed by hand
            if ik is not None:
                hp, hyaw, hpitch = Vector(ik[:3]), ik[3], ik[4]
                rot = Quaternion((0, 0, 1), math.radians(hyaw)) @ Quaternion((1, 0, 0), math.radians(hpitch))
                self.world_bone(f"hand_ik.{side}", hp, rot)
                self.world_bone(f"elbow_pole.{side}", hp + self.left_of(yaw) * (0.3 * s) + self.facing(yaw) * -0.6 + Vector((0, 0, 0.2)),
                                Quaternion())

        # the feet and knees
        for side, s in (("L", 1.0), ("R", -1.0)):
            if walking:
                ball, fyaw, fpitch, lift = walking["feet"][side]
                ball = self.on_ground(ball)
                ankle = self.foot_world(side, ball, fyaw, fpitch, lift)
            else:
                fx, fy, fyaw, fpitch, lift, froll = self.value(f"foot.{side}", t, (0, 0, 0, 0, 0, 0))
                ball = self.on_ground(Vector((fx, fy, 0)))
                ankle = self.foot_world(side, ball, fyaw, fpitch, lift, froll)
            knee_dir = Vector(self.value(f"knee.{side}", t, (0, 0, 0)))
            natural = body @ Vector((0.08 * s, -1.0, 0.0))
            knee_dir += natural * max(0.0, 1.0 - knee_dir.length)
            hip = pos + body @ Vector((0.095 * s, -0.01, -0.03))
            self.world_bone(f"knee_pole.{side}", (hip + ankle) / 2 + knee_dir.normalized() * 0.6, Quaternion())
            toe = -min(fpitch if not walking else walking["feet"][side][2], 0.0) * 0.9
            self.local(f"toe.{side}", (toe, 0, 0))


# ====================================================================== the story
def perform(rig, ground, fps, end, length):
    P = Performance(rig, ground, fps, end)
    g = ground
    W = -90.0                 # yaw: facing -X (lying, he faces up with his head to +X; standing, he faces -X)
    CITY = 180.0              # facing +Y, towards the ridge and the city

    def feet_flat(t, centre, yaw, spread=FOOT_SPAN, forward=0.13, splay=7.0, side_shift=0.0):
        c = Vector(centre)
        for side, s in (("L", 1.0), ("R", -1.0)):
            ball = P.body_point(c, yaw, spread * s + side_shift, forward)
            P.k(f"foot.{side}", t, (ball.x, ball.y, yaw + splay * s, 0.0, 0.0, 0.0))

    # --- lying on his back, dazed (0 - 18 s)
    LIE = Vector((-0.02, 0.0, 0.0))
    lie_z = g(LIE.x, LIE.y) + 0.152
    for t in (0.0, 16.0):
        P.pose(t, pelvis=(LIE.x, LIE.y, lie_z), pelvis_rot=(W, -90.0, 0.0), torso=(-4, 0, 0), standing=0.0)
    for side, s in (("L", 1.0), ("R", -1.0)):
        # legs out straight, toes falling outwards
        ankle_y = -FOOT_SPAN * 1.25 * s
        for t in (0.0, 13.0):
            P.k(f"foot.{side}", t, (LIE.x - 0.93, ankle_y + 0.0, W + 22 * s, 62.0, 0.0, 30.0))
            P.k(f"knee.{side}", t, (0.0, 0.0, 1.0))
        # the arms rest on the ground (held by a second key: without it they drift to the next pose all through)
        P.k(f"arm.{side}", 0.0, (-12.0, -24.0, 20.0))
        P.k(f"elbow.{side}", 0.0, 4.0)
        P.k(f"curl.{side}", 0.0, 0.35)
    P.k("headlook", 0.0, (-6, -8, 0))
    P.k("eyes", 0.0, (0, 0))
    P.k("eyes_free", 0.0, 0.3)
    # "I awoke": a stir, then the head rolls one way and the other as he takes in the canopy
    P.k("curl.R", 4.4, 0.6)
    P.k("curl.R", 5.4, 0.25)
    P.k("headlook", 4.0, (-6, -8, 0))
    P.k("headlook", 6.8, (-2, 12, 4))
    P.k("headlook", 9.6, (-4, -16, -3))
    P.k("headlook", 12.6, (-5, 4, 0))
    P.k("eyes", 6.8, (10, 6))
    P.k("eyes", 9.6, (-12, 8))
    P.k("eyes", 12.6, (0, 10))
    P.k("eyes_free", 7.0, 1.0)
    # the left knee draws up; the right hand comes to his forehead
    P.k("foot.L", 14.6, (LIE.x - 0.62, -FOOT_SPAN * 1.1, W + 10, 0.0, 0.0, 0.0))
    P.k("knee.L", 14.6, (0.0, -0.3, 1.0))
    P.k("arm.R", 14.4, (-12.0, -24.0, 20.0))
    P.k("elbow.R", 14.4, 4.0)
    P.k("arm.L", 17.6, (-12.0, -24.0, 20.0))
    P.k("elbow.L", 17.6, 4.0)
    # (the hand goes to his brow by IK: the wrist just above it, in front of his face)
    lying = Quaternion((0, 0, 1), math.radians(W)) @ Quaternion((1, 0, 0), math.radians(-90.0))
    brow = Vector((LIE.x, LIE.y, lie_z)) + lying @ Vector((-0.085, -0.15, 0.79))
    for tt in (14.8, 18.6):
        P.k("hand_ik.R", tt, (brow.x, brow.y, brow.z, 0.0, 0.0))
    P.k("hand_on.R", 14.8, 0.0)
    P.k("hand_on.R", 15.9, 1.0)
    P.k("hand_on.R", 17.9, 1.0)
    P.k("hand_on.R", 18.6, 0.0)
    P.k("arm.R", 15.9, (70.0, 0.0, 0.0))
    P.k("elbow.R", 15.9, 110.0)
    P.k("wrist.R", 15.9, (35.0, 10.0))
    P.k("curl.R", 15.9, 0.45)
    P.k("headlook", 15.9, (-10, -6, 0))
    P.k("arm.R", 17.9, (70.0, 0.0, 0.0))
    P.k("elbow.R", 17.9, 110.0)
    P.k("headlook", 17.9, (-14, -4, 0))
    P.k("torso", 17.9, (-2, 0, 0))

    # --- up: onto his elbows, sitting, onto one knee, standing (18 - 23 s)
    P.k("foot.R", 17.6, P.tracks["foot.R"].values[-1])
    P.k("knee.R", 17.6, (0.0, 0.0, 1.0))
    # both knees bent, feet flat by his hips
    P.k("foot.R", 18.3, (LIE.x - 0.55, FOOT_SPAN * 1.1, W - 6, 0.0, 0.0, 0.0))
    P.k("knee.R", 18.3, (0.0, 0.3, 1.0))
    P.k("foot.L", 18.3, (LIE.x - 0.52, -FOOT_SPAN * 1.1, W + 8, 0.0, 0.0, 0.0))
    P.k("knee.L", 18.3, (0.0, -0.3, 1.0))
    P.pose(16.6, pelvis=(LIE.x, LIE.y, lie_z), pelvis_rot=(W, -90.0, 0.0))
    P.pose(18.4, pelvis=(LIE.x, LIE.y, lie_z + 0.005), pelvis_rot=(W, -86.0, 0.0), torso=(4, 0, 0))
    # up on his elbows
    for side, s in (("L", 1.0), ("R", -1.0)):
        P.k(f"arm.{side}", 18.5, (-19.0, -30.0, 10.0))          # the shoulders still low: the elbows stop at the ground
        P.k(f"arm.{side}", 18.8, (-29.0, -30.0, 10.0))
        P.k(f"arm.{side}", 19.1, (-46.0, -30.0, 10.0))
        P.k(f"elbow.{side}", 19.1, 92.0)                        # forearms forward, so the hands clear the ground
        P.k(f"elbow.{side}", 18.5, 70.0)
        P.k(f"wrist.{side}", 18.5, (-10.0, 0.0))
    P.pose(19.1, pelvis=(LIE.x, LIE.y, lie_z + 0.01), pelvis_rot=(W, -70.0, 0.0), torso=(26, 0, 0), headlook=(34, 0, 0))
    # sitting, leaning back on his hands, head hanging
    sit = Vector((LIE.x + 0.03, LIE.y, 0.0))
    for side, s in (("L", 1.0), ("R", -1.0)):
        hand = P.body_point(sit, W, 0.20 * s, -0.20)
        P.k(f"hand_ik.{side}", 19.3, (hand.x, hand.y, g(hand.x, hand.y) + 0.14, W + 180 + 20 * s, -60.0))
        P.k(f"hand_ik.{side}", 20.6, (hand.x, hand.y, g(hand.x, hand.y) + 0.14, W + 180 + 20 * s, -60.0))
        P.k(f"hand_on.{side}", 18.9, 0.0)
        P.k(f"hand_on.{side}", 19.5, 1.0)
        P.k(f"wrist.{side}", 19.5, (-62.0, 0.0))
        P.k(f"wrist.{side}", 20.6, (-62.0, 0.0))
        P.k(f"curl.{side}", 19.5, 0.12)
    P.pose(19.9, pelvis=(sit.x, sit.y, g(sit.x, sit.y) + 0.135), pelvis_rot=(W, -26.0, 0.0), torso=(30, 0, 0), headlook=(30, 0, 0))
    P.k("eyes", 19.9, (0, -14))
    # rolling forward onto the right knee, the left foot planted, the left hand coming to the left knee
    kneel = P.body_point(sit, W, 0.0, 0.34)
    P.k("hand_on.R", 20.6, 1.0)
    P.k("hand_on.R", 21.2, 0.0)
    P.k("hand_on.L", 20.4, 1.0)
    P.k("hand_on.L", 20.9, 0.0)
    knee_l = P.body_point(kneel, W, 0.10, 0.22)
    P.k("foot.L", 20.7, (knee_l.x, knee_l.y, W + 5, 0.0, 0.0, 0.0))
    # (the left knee is held up through the roll forward: left to its default "forward", which here runs almost along the
    # leg itself, it had no clear way to point and flopped to the side and back)
    P.k("knee.L", 20.7, (0.0, -0.3, 1.0))
    P.k("knee.L", 21.4, tuple(P.facing(W) * 0.6 + Vector((0, 0, 0.8))))
    toes_r = P.body_point(kneel, W, -0.12, -0.45)
    right = -P.left_of(W)
    ahead = P.facing(W)
    out_r = P.body_point(kneel, W, -0.48, -0.05)
    P.k("foot.R", 20.25, (LIE.x - 0.55, FOOT_SPAN * 1.1, W - 6, 0.0, 0.0, 0.0))
    P.k("foot.R", 20.75, (out_r.x, out_r.y, W - 40, -25.0, 0.06, 0.0))
    P.k("foot.R", 21.25, (toes_r.x, toes_r.y, W - 4, -62.0, 0.0, 0.0))
    P.k("knee.R", 20.25, (0.0, 0.3, 1.0))
    P.k("knee.R", 20.75, tuple(right * 0.75 + ahead * 0.55 + Vector((0, 0, 0.35))))
    P.k("knee.R", 21.25, tuple(ahead + Vector((0, 0, -0.25))))
    P.pose(20.6, pelvis=(sit.x - 0.05, sit.y, g(sit.x, sit.y) + 0.25), pelvis_rot=(W, 18.0, 0.0), torso=(38, 0, 0), headlook=(22, 0, 0))
    P.pose(21.3, pelvis=(kneel.x, kneel.y, g(kneel.x, kneel.y) + 0.56), pelvis_rot=(W, 6.0, 0.0), torso=(40, 0, 0), headlook=(10, 0, 0))
    for side, s in (("L", 1.0), ("R", -1.0)):
        P.k(f"arm.{side}", 20.9, (25.0, -30.0, 0.0))
        P.k(f"elbow.{side}", 20.9, 40.0)
        P.k(f"wrist.{side}", 20.9, (6.0, 0.0))
    P.k("arm.L", 21.4, (40.0, -26.0, 10.0))
    P.k("elbow.L", 21.4, 62.0)
    P.k("wrist.L", 21.4, (-25.0, 0.0))
    # pushing up off the knee
    up = P.body_point(kneel, W, 0.0, 0.10)
    P.pose(22.2, pelvis=(up.x, up.y, g(up.x, up.y) + 0.76), pelvis_rot=(W, 16.0, 0.0), torso=(30, 0, 0), headlook=(4, 0, 0))
    feet_flat(22.3, up, W, spread=FOOT_SPAN * 1.05)
    P.k("knee.L", 22.3, (0, 0, 0))
    P.k("knee.R", 22.3, (0, 0, 0))
    P.k("arm.L", 22.3, (20.0, -32.0, 0.0))
    P.k("elbow.L", 22.3, 30.0)
    P.k("wrist.L", 22.3, (6.0, 0.0))
    stand = up
    P.pose(23.2, pelvis=(stand.x, stand.y, g(stand.x, stand.y) + STAND_Z - 0.01), pelvis_rot=(W, 4.0, 0.0), torso=(10, 0, 0),
           headlook=(14, 0, 0), standing=0.0)
    P.pose(24.0, pelvis=(stand.x, stand.y, g(stand.x, stand.y) + STAND_Z), pelvis_rot=(W, 0.0, 0.0), torso=(2, 0, 0),
           headlook=(-4, 0, 0), standing=1.0)
    feet_flat(24.0, stand, W)
    for side in "LR":
        P.k(f"arm.{side}", 23.6, (6.0, -36.0, 0.0))
        P.k(f"elbow.{side}", 23.6, 14.0)
        P.k(f"curl.{side}", 23.6, 0.3)
    P.k("eyes", 23.2, (0, -6))
    P.k("eyes", 24.0, (0, 2))

    # --- "It was not.": he looks about him (24 - 27 s)
    P.pose(24.9, headlook=(-8, 34, 0), torso=(0, 12, 0))
    P.k("eyes", 24.9, (14, 4))
    P.pose(26.0, headlook=(-6, -38, 0), torso=(0, -14, 0))
    P.k("eyes", 26.0, (-14, 4))
    # something past the leaves behind him: a turn of the head, then of the body, stepping round
    P.pose(26.8, headlook=(-4, -60, 0), torso=(0, -20, 0))
    P.k("eyes", 26.8, (-16, 0))
    P.k("eyes_free", 26.8, 0.4)
    turn_c = Vector(stand)
    P.pose(27.0, pelvis=(turn_c.x, turn_c.y, g(turn_c.x, turn_c.y) + STAND_Z), pelvis_rot=(W, 0.0, 0.0))
    # two steps round to face the ridge
    mid_yaw = (W + (-180.0)) / 2
    feet_flat(27.0, turn_c, W)
    r_mid = P.body_point(turn_c, mid_yaw, -FOOT_SPAN, 0.13)
    P.k("foot.R", 27.35, (r_mid.x, r_mid.y, mid_yaw - 7, 0.0, 0.07, 0.0))
    P.k("foot.R", 27.6, (r_mid.x, r_mid.y, mid_yaw - 7, 0.0, 0.0, 0.0))
    P.pose(27.7, pelvis=(turn_c.x - 0.02, turn_c.y + 0.02, g(turn_c.x, turn_c.y) + STAND_Z - 0.01), pelvis_rot=(mid_yaw, 1.0, 0.0),
           torso=(0, -8, 0), headlook=(-2, -24, 0))
    turn_end = turn_c + Vector((0.02, 0.10, 0))
    l_end = P.body_point(turn_end, -180.0, FOOT_SPAN, 0.13)
    P.k("foot.L", 27.6, P.tracks["foot.L"].values[-1])
    P.k("foot.L", 27.95, (l_end.x, l_end.y, -180 + 7, 0.0, 0.07, 0.0))
    P.k("foot.L", 28.2, (l_end.x, l_end.y, -180 + 7, 0.0, 0.0, 0.0))
    r_end = P.body_point(turn_end, -180.0, -FOOT_SPAN, 0.13)
    P.k("foot.R", 28.25, (r_mid.x, r_mid.y, mid_yaw - 7, 0.0, 0.0, 0.0))
    P.k("foot.R", 28.55, (r_end.x, r_end.y, -180 - 7, 0.0, 0.06, 0.0))
    P.k("foot.R", 28.8, (r_end.x, r_end.y, -180 - 7, 0.0, 0.0, 0.0))
    P.pose(28.6, pelvis=(turn_end.x, turn_end.y, g(turn_end.x, turn_end.y) + STAND_Z), pelvis_rot=(-180.0, 0.0, 0.0),
           torso=(0, 0, 0), headlook=(-6, 0, 0), standing=1.0)
    P.k("eyes", 28.6, (0, 4))
    P.k("eyes_free", 28.6, 1.0)

    # --- to the ridge (29.6 - 39.6 s)
    SPOT = Vector((0.0, 11.0, 0.0))
    P.pose(29.6, pelvis=(turn_end.x, turn_end.y, g(turn_end.x, turn_end.y) + STAND_Z), pelvis_rot=(-180.0, 0.0, 0.0), standing=0.0,
           headlook=(-2, 0, 0))
    for side in "LR":          # held until the walk takes the feet over (else they creep towards where they are next keyed)
        P.k(f"foot.{side}", 29.6, P.tracks[f"foot.{side}"].at_last_before(29.6))
    P.walk(29.6, 39.6, turn_end, SPOT, -180.0)
    P.pose(39.6, pelvis=(SPOT.x, SPOT.y, g(SPOT.x, SPOT.y) + STAND_Z - 0.004), pelvis_rot=(-180.0, 0.0, 0.0), standing=0.0)
    feet_flat(39.6, SPOT, -180.0)
    P.pose(40.4, pelvis=(SPOT.x, SPOT.y, g(SPOT.x, SPOT.y) + STAND_Z), standing=1.0)
    feet_flat(length, SPOT, -180.0)
    for side in "LR":
        P.k(f"knee.{side}", 29.0, (0, 0, 0))
        P.k(f"arm.{side}", 29.5, (6.0, -36.0, 0.0))
        P.k(f"arm.{side}", 39.8, (6.0, -36.0, 0.0))

    # --- the sky that is not Earth's (40 - 44 s)
    P.pose(41.0, headlook=(-30, 6, 0), torso=(-8, 0, 0))
    P.k("eyes", 41.0, (0, 8))
    P.pose(43.4, headlook=(-28, -4, 0), torso=(-8, 0, 0))
    # "the only clue I have": eyes down, inward (44 - 47.4 s)
    P.pose(44.6, headlook=(10, 0, 0), torso=(3, 0, 0))
    P.k("eyes", 44.6, (0, -10))
    P.k("eyes_free", 44.6, 0.5)
    P.pose(47.0, headlook=(14, -4, 2), torso=(4, 0, 0))
    for side in "LR":
        P.k(f"curl.{side}", 46.0, 0.3)
        P.k(f"curl.{side}", 47.4, 0.75)          # his fists close as he remembers
    # "on the run from smugglers": a look back over his shoulder, the body following
    P.pose(48.7, headlook=(2, 46, 0), torso=(0, 34, 0))
    P.k("eyes", 48.7, (18, 0))
    P.k("eyes_free", 48.7, 0.2)
    P.pose(51.4, headlook=(0, 50, 0), torso=(0, 36, 0))
    P.pose(53.2, headlook=(6, 0, 0), torso=(2, 0, 0))
    P.k("eyes", 53.2, (0, -4))
    for side in "LR":
        P.k(f"curl.{side}", 51.4, 0.75)
        P.k(f"curl.{side}", 53.6, 0.3)
    P.k("eyes_free", 53.6, 1.0)
    # "the question now is": to his right, to his left
    P.pose(56.0, headlook=(-2, 0, 0), torso=(0, 0, 0))
    P.pose(58.6, headlook=(-4, -30, 0), torso=(0, -10, 0))
    P.k("eyes", 58.6, (-12, 2))
    P.pose(61.4, headlook=(-6, 30, 0), torso=(0, 10, 0))
    P.k("eyes", 61.4, (12, 2))
    P.pose(63.6, headlook=(-4, 0, 0), torso=(0, 0, 0))
    P.k("eyes", 63.6, (0, 4))
    # "where the hell am I...": hands open, out from his sides
    for side in "LR":
        P.k(f"arm.{side}", 64.2, (6.0, -36.0, 0.0))
        P.k(f"elbow.{side}", 64.2, 14.0)
        P.k(f"wrist.{side}", 64.2, (6.0, 0.0))
        P.k(f"curl.{side}", 64.2, 0.3)
        P.k(f"arm.{side}", 65.6, (16.0, -30.0, -28.0))
        P.k(f"elbow.{side}", 65.6, 58.0)
        P.k(f"wrist.{side}", 65.6, (-18.0, 6.0))
        P.k(f"curl.{side}", 65.6, 0.12)
        P.k(f"arm.{side}", 68.2, (14.0, -31.0, -26.0))
        P.k(f"elbow.{side}", 68.2, 54.0)
        P.k(f"arm.{side}", 70.6, (6.0, -36.0, 0.0))
        P.k(f"elbow.{side}", 70.6, 14.0)
        P.k(f"wrist.{side}", 70.6, (6.0, 0.0))
        P.k(f"curl.{side}", 70.6, 0.3)
    P.pose(65.6, headlook=(-12, 0, 0), torso=(-3, 0, 0))
    P.pose(68.2, headlook=(-14, 0, 2), torso=(-3, 0, 0))
    P.pose(71.0, headlook=(-4, 0, 0), torso=(0, 0, 0))
    P.pose(length, headlook=(-4, 0, 0), torso=(0, 0, 0), standing=1.0)

    P.bake()
    return P


def install(scene, export_textures, ground, fps, end, length):
    """Appends the player and gives him his performance. Returns the rig."""
    rig = append_player(scene, export_textures)
    perform(rig, ground, fps, end, length)
    scene.frame_set(1)
    return rig
