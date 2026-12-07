"""The player's gameplay animations, exported for the game: `RefugeeGame/assets/gameplay/characters/player/` (player.rfskel
and its own textures/). Opens scenes/Characters/Player/Player.blend (never saves it), animates his rig through its controls
and exports the mesh, skeleton and clips.

Run:  ~/Downloads/blender53/blender-launcher -b --python BlenderXPort/scenes/make_player_gameplay.py
      PLAYER_PREVIEW=<folder>  also renders each clip's poses (side view) into the folder, for checking.
      PLAYER_CLIPS=Walk,Run    only those clips (for previews).

THE CLIPS (the game picks them by name: RefugeeGame/src/gameplay/character.rs). All are in place, the feet at the origin,
facing Blender's -Y; the game moves him. Loops end on their first pose. Baked at 60 frames a second.
  Wake       4 s   face down in the pool, up on hands and knees, one knee, standing
  Idle       6 s   loop; IdleLook 7 s, IdleHands 8 s: the game plays one of the three at random each time one ends
  Walk       loop  authored for 1.4 m/s (WALK_V), the game plays it at speed / 1.4
  Run        loop  authored for 5.0 m/s (RUN_V)
  Skid       0.3 s the running turn-around
  ProneDown  0.4 s standing to hands and knees      StandUp 0.4 s the way back      Bump 0.4 s head against a low roof
  Crawl      loop  authored for 1.2 m/s              CrawlIdle loop
  JumpStand / JumpWalk / JumpLong (+2, 3: other legs)   the arcs (holding the landing pose); Fall loop
  ClimbUp_<cm>  1 s  pulling up onto a ledge <cm> above his feet (60 90 120 150 180 200), from standing 0.3 m from its
                     corner. The hands are placed by IK on the moving ledge, so the climb's path must be the game's
                     (player.rs climb_curve): up over 70% of the time, forward from 55%.
  PullUp_<cm> 1 s  caught a ledge <cm> above his feet (150 200 250 300): hanging from it, legs scrabbling, then the pull
  Land       0.32 s touching down standing still (the game plays it on landing when slow)
  HardLand   0.6 s the stumble              Hit 1 s the death: drops to his knees and slumps face down

THE LEGS are posed by limb_lib.py, not by the rig's IK: each foot's path off the ground is rounded, each leg is solved
exactly, its knee bend is rounded where the leg is nearly straight (a heel up on its ball turns to take the new bend), and
every clip is checked (LIMBCHECK lines). A clip that fails the check stops the export.
"""

import math
import os
import shutil
import sys

import addon_utils
import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
PLAYER_BLEND = os.path.join(ROOT, "scenes", "Characters", "Player", "Player.blend")
PLAYER_TEXTURES = os.path.join(ROOT, "scenes", "Characters", "Player", "textures")
OUT = os.path.join(ROOT, "RefugeeGame", "assets", "gameplay", "characters", "player")
PREVIEW = os.environ.get("PLAYER_PREVIEW", "")
ONLY = [c for c in os.environ.get("PLAYER_CLIPS", "").split(",") if c]
FPS = 60
STAND = 0.952
SPAN = 0.105          # each ankle from the centre line
BALL = 0.13           # the ball of the foot ahead of the pelvis, standing

addon_utils.enable("refugee_xport", default_set=False)
import introcine_player as ip  # noqa: E402
import limb_lib  # noqa: E402  (the legs: solved, rounded and checked; see limb_lib.py)  (the cinematic's rig helpers: Performance.world_bone, foot_world, local)

bpy.ops.wm.open_mainfile(filepath=PLAYER_BLEND)
scene = bpy.context.scene
scene.render.fps = FPS
rig = next(o for o in bpy.data.objects if o.type == "ARMATURE" and o.name == "Player")
if rig.animation_data:
    rig.animation_data_clear()
P = ip.Performance(rig, lambda x, y: 0.0, FPS, 1)
# The poses below were authored for the cinematic's stand height (0.952 m); the rebuilt character stands taller. Every
# pelvis height is raised by the difference, so a standing pose has the rest pose's nearly straight knees, not 27 degrees.
PELVIS_SHIFT = rig.data.bones["pelvis"].head_local.z + 0.002 - STAND
# and the feet stand where the rest pose has them (ball of the foot relative to the pelvis)
_toe, _pel = rig.data.bones["toe.L"].head_local, rig.data.bones["pelvis"].head_local
BALL = round(-(_toe.y - _pel.y), 3)
SPAN = round(abs(_toe.x - _pel.x), 3)

smooth = ip.smooth
V = Vector


def lerp(a, b, t):
    if isinstance(a, (tuple, list)):
        return tuple(lerp(x, y, t) for x, y in zip(a, b))
    return a + (b - a) * t


def clamp01(t):
    return min(max(t, 0.0), 1.0)


class Keys:
    """Poses keyed in time, blended with the cinematic's monotone cubic; holds before the first and after the last."""

    def __init__(self):
        self.tracks = {}

    def k(self, channel, t, value):
        self.tracks.setdefault(channel, ip.Track()).key(t, value)
        return self

    def many(self, t, **values):
        for channel, value in values.items():
            self.k(channel, t, value)
        return self

    def prepare(self):
        for track in self.tracks.values():
            if len(track.times) == 1:
                track.key(track.times[0] + 1.0, track.values[0])
            track.prepare()
        return self

    def at(self, t):
        return {channel: track.at(t) for channel, track in self.tracks.items()}


STAND_FEET = {"foot_L": (SPAN, BALL, 0.0, 0.0, 7.0, 0.0), "foot_R": (-SPAN, BALL, 0.0, 0.0, -7.0, 0.0)}
DEFAULT = dict(
    pelvis=(0.0, 0.0, STAND), pelvis_rot=(0.0, 0.0, 0.0), torso=(0.0, 0.0, 0.0), headlook=(0.0, 0.0, 0.0), eyes=(0.0, 0.0),
    arm_L=(6.0, -36.0, 0.0), arm_R=(6.0, -36.0, 0.0), elbow_L=14.0, elbow_R=14.0, wrist_L=(6.0, 0.0), wrist_R=(6.0, 0.0),
    curl_L=0.28, curl_R=0.28, fingers_L=(0.0, 0.0, 0.0, 0.0), fingers_R=(0.0, 0.0, 0.0, 0.0), spread_L=0.0, spread_R=0.0,
    thumb_L=0.17, thumb_R=0.17, clav_L=(0.0, 0.0), clav_R=(0.0, 0.0), hand_L=None, hand_R=None, handw_L=0.0, handw_R=0.0, knee_L=None, knee_R=None, breathe=0.0,
    **STAND_FEET)


# ---------------------------------------------------------------- the hands
# A hand's controls (channels, per side):
#   curl_<side>     0 open (fingers relaxed straight) .. 1 a fist; a little below 0 stretches them open
#   fingers_<side>  (index, middle, ring, pinky): each finger's curl on top of curl_ (the outer fingers curl a touch more
#                   by themselves, as a relaxed hand does)
#   spread_<side>   0 together .. 1 splayed (negative closes the gaps)
#   thumb_<side>    0 beside the hand .. 1 folded across the palm (over the fingers in a fist)
# The joints share a curl the way a real finger does: the middle joint most, the knuckle next, the tip least.
SPREAD = {"index": 1.0, "middle": 0.15, "ring": -0.7, "pinky": -1.4}
KNUCKLE, MIDDLE, TIP = 62.0, 88.0, 55.0
THUMB = (0.0, -10.0, -25.0, -30.0, -40.0)   # thumb_01 (x, y, z), thumb_02, thumb_03 bends at thumb 1


ARM_W = {"L": 0.0, "R": 0.0}     # each arm's hand-target weight in the pose just applied
LIB_ARMS = True


def pose_hand(side, s, d):
    curl = d[f"curl_{side}"]
    each = d[f"fingers_{side}"] or (0.0, 0.0, 0.0, 0.0)
    spread = d[f"spread_{side}"]
    thumb = d[f"thumb_{side}"]
    for i, name in enumerate(ip.FINGERS):
        c = curl * (1.0 + i * 0.08) + each[i]
        lag = max(c, 0.0)
        # spread opens at the knuckles, less as the finger curls (a fist closes the gaps)
        splay = 9.0 * spread * SPREAD[name] * (1.0 - 0.7 * min(lag, 1.0))
        P.local(f"{name}_01.{side}", (c * KNUCKLE, 0.0, splay * s))
        P.local(f"{name}_02.{side}", (c * MIDDLE, 0, 0))
        P.local(f"{name}_03.{side}", (c * TIP * (0.6 + 0.4 * min(lag, 1.0)), 0, 0))
    tx, ty, tz, t2, t3 = THUMB
    P.local(f"thumb_01.{side}", (thumb * tx, thumb * ty * s, thumb * tz * s))
    P.local(f"thumb_02.{side}", (thumb * t2, 0, 0))
    P.local(f"thumb_03.{side}", (thumb * t3, 0, 0))


def apply_pose(d):
    """Poses the rig from a pose dict (missing channels take DEFAULT's). Character space: x to his left, y forward (the rig's
    -Y), z up."""
    d = {**DEFAULT, **d}
    for pb in rig.pose.bones:
        pb.location = (0, 0, 0)
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
    px, pf, pz = d["pelvis"]
    pos = V((px, -pf, pz + PELVIS_SHIFT))
    yaw, pitch, roll = d["pelvis_rot"]
    body = Quaternion((0, 0, 1), math.radians(yaw)) @ Quaternion((1, 0, 0), math.radians(pitch)) @ Quaternion((0, 1, 0), math.radians(-roll))
    P.world_bone("pelvis", pos, body)

    fwd, turn, lean = d["torso"]
    hfwd, hturn, hlean = d["headlook"]
    b = d["breathe"]
    P.local("spine1", (fwd * 0.3, turn * 0.25, -lean * 0.3))
    P.local("spine2", (fwd * 0.35 + b * 0.4, turn * 0.35, -lean * 0.35))
    P.local("chest", (fwd * 0.35 - b, turn * 0.4, -lean * 0.35))
    P.local("neck", (hfwd * 0.35 + b * 0.3, hturn * 0.5, -hlean * 0.4))
    P.local("head", (hfwd * 0.65, hturn * 0.5, -hlean * 0.6))
    look_l, look_u = d["eyes"]
    for side in "LR":
        P.local(f"eye.{side}", (look_u, 0.0, look_l))

    for side, s in (("L", 1.0), ("R", -1.0)):
        a_fwd, a_out, a_twist = d[f"arm_{side}"]
        w_flex, w_dev = d[f"wrist_{side}"]
        prot, lift = d[f"clav_{side}"]           # the shoulder forward / up (degrees): see shoulder_rhythm
        P.local(f"clavicle.{side}", (prot, 0.0, (1.5 * b * 0.3 + lift) * s))
        P.local(f"upperarm.{side}", (a_fwd, a_twist * s, a_out * s))
        P.local(f"forearm.{side}", (d[f"elbow_{side}"], 0.0, 0.0))
        P.local(f"hand.{side}", (w_flex, 0.0, w_dev * s))
        pose_hand(side, s, d)
        HAND_FLAT[side] = d.get(f"handflat_{side}")
        weight = d[f"handw_{side}"]
        ARM_W[side] = weight if d[f"hand_{side}"] is not None else 0.0
        # the arm's IK is done by limb_lib (pose_arms), not the constraint: the constraint stays off
        rig.pose.bones[f"forearm.{side}"].constraints["IK"].influence = 0.0 if LIB_ARMS else weight
        rig.pose.bones[f"hand.{side}"].constraints["Copy Rotation"].influence = 0.0
        target = d[f"hand_{side}"]
        if target is not None:
            hx, hf, hz, hyaw, hpitch = target
            rot = Quaternion((0, 0, 1), math.radians(hyaw)) @ Quaternion((1, 0, 0), math.radians(hpitch))
            hp = V((hx, -hf, hz))
            P.world_bone(f"hand_ik.{side}", hp, rot)
            P.world_bone(f"elbow_pole.{side}", hp + V((0.3 * s, 0.6, 0.2)) + V((0, 0, 0)), Quaternion())

    for side, s in (("L", 1.0), ("R", -1.0)):
        fx, ff, fh, fpitch, fyaw, froll = d[f"foot_{side}"]
        ankle = P.foot_world(side, V((fx, -ff, 0.0)), fyaw, fpitch, fh, froll)
        natural = body @ V((0.08 * s, -1.0, 0.0))
        knee = d[f"knee_{side}"]
        knee_dir = V(knee) if knee is not None else natural
        hip = pos + body @ V((0.095 * s, -0.01, -0.03))
        P.world_bone(f"knee_pole.{side}", (hip + ankle) / 2 + knee_dir.normalized() * 0.6, Quaternion())
        P.local(f"toe.{side}", (-min(fpitch, 0.0) * 0.9, 0, 0))


# ====================================================================== walking and running
def catmull(keys, u):
    """Catmull-Rom through (u, value-tuple) keys, u in 0..1 (ends held by mirroring)."""
    us = [k[0] for k in keys]
    n = len(keys)
    i = max(0, min(n - 2, next((k for k in range(n - 1) if us[k] <= u <= us[k + 1]), n - 2)))
    p1, p2 = keys[i][1], keys[i + 1][1]
    p0 = keys[i - 1][1] if i > 0 else tuple(2 * a - b for a, b in zip(p1, p2))
    p3 = keys[i + 2][1] if i + 2 < n else tuple(2 * b - a for a, b in zip(p1, p2))
    t = (u - us[i]) / max(us[i + 1] - us[i], 1e-6)
    t2, t3 = t * t, t * t * t
    return tuple(0.5 * (2 * b + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t2 + (-a + 3 * b - 3 * c + d) * t3)
                 for a, b, c, d in zip(p0, p1, p2, p3))


def hermite_loop(keys, p, flat_zero=False):
    """A looping cubic through (phase, value-tuple) keys (phase 0..1, the last key before 1 wraps to the first): the
    tangent at each key is the slope between its neighbours, so position and velocity are continuous everywhere (no
    frame-to-frame kinks), and keys spaced evenly on a straight line give exactly straight, even motion between them.
    flat_zero: a value of 0 keeps a level tangent (a foot height settles onto the ground rather than passing through it)."""
    n = len(keys)
    ts = [k[0] for k in keys]
    vs = [k[1] for k in keys]
    p %= 1.0
    i = max(k for k in range(n) if ts[k] <= p) if p >= ts[0] else n - 1
    j = (i + 1) % n

    def t_of(k, wrap):
        return ts[k % n] + wrap

    fixed = [k[2] if len(k) > 2 else None for k in keys]

    def tangent(k):
        if fixed[k] is not None and any(f is not None for f in fixed[k]):
            auto = tangent_auto(k)
            return [a if f is None else f for a, f in zip(auto, fixed[k])]
        return tangent_auto(k)

    def tangent_auto(k):
        kp, kn = (k - 1) % n, (k + 1) % n
        tp = ts[kp] - (1.0 if kp > k else 0.0)
        tn = ts[kn] + (1.0 if kn < k else 0.0)
        out = []
        for c in range(len(vs[k])):
            if flat_zero and abs(vs[k][c]) < 1e-9:
                out.append(0.0)
            else:
                out.append((vs[kn][c] - vs[kp][c]) / (tn - tp))
        return out

    t0 = ts[i]
    t1 = ts[j] + (1.0 if j <= i else 0.0)
    pp = p if p >= t0 else p + 1.0
    h = t1 - t0
    x = (pp - t0) / h
    m0, m1 = tangent(i), tangent(j)
    h00, h10, h01, h11 = 2 * x**3 - 3 * x**2 + 1, x**3 - 2 * x**2 + x, -2 * x**3 + 3 * x**2, x**3 - x**2
    return tuple(h00 * a + h10 * h * ma + h01 * b + h11 * h * mb for a, b, ma, mb in zip(vs[i], vs[j], m0, m1))


# The cycles are authored at the game's own speeds (player.rs WALK_SPEED, RUN_SPEED), and the game plays them at
# speed / that speed: a planted foot then moves back exactly as fast as the ground goes by, so nothing skates.
# Walk (ref: Muybridge, "Man walking", 12 frames a stride): about 0.7 m steps at 120 steps a minute. Run: 176 a minute.
WALK_V, WALK_T, WALK_STANCE = 1.40, 1.0, 0.60
RUN_V, RUN_T, RUN_STANCE = 5.0, 0.68, 0.22


def foot_keys(run):
    """One foot's whole cycle as keys (phase, (forward, pitch)) and (phase, (height,)): contact at phase 0, toe-off at the
    stance's end. Forward is the ball of the foot from where it stands at rest, metres; pitch + toes up, - heel up."""
    v, period, stance = (RUN_V, RUN_T, RUN_STANCE) if run else (WALK_V, WALK_T, WALK_STANCE)
    slope = v * period                                  # metres the ground moves back per unit of phase
    sweep = slope * stance
    if run:
        af = 0.20                                       # lands a little ahead of the hips (ball), on a bent knee
        ab = sweep - af
        # stance: contact (flat-ish, midfoot), down, push: the heel peels up as the leg drives back
        stance_pitch = [0.0, 2.0, -6.0, -28.0, -62.0]
        # swing (fractions of the swing): follow-through up and back, heel kick to the seat, knee drive, reach, paw back
        swing = [(0.08, -ab - 0.07, 0.11, -66.0), (0.26, -ab - 0.04, 0.38, -82.0), (0.45, -0.30, 0.46, -68.0),
                 (0.62, 0.0, 0.38, -36.0), (0.77, af + 0.30, 0.20, -6.0), (0.91, af + 0.19, 0.05, 2.0)]
    else:
        af = 0.31                                       # heel strike well ahead, the leg nearly straight
        ab = sweep - af
        # stance (Muybridge 8-9-10-11-12): heel strike toes up, foot flat by 12%, flat through mid-stance, the heel rises
        # from about 35%, on the ball and toes at toe-off
        stance_pitch = [17.0, 0.5, -2.0, -18.0, -62.0]
        # swing (Muybridge 10-11-12-1): the foot peels off the toe and lifts behind (toes down), the knee bends most early in
        # the swing, the foot passes the standing one low, the shin swings forward and the leg straightens to reach for the
        # heel strike, coming back down a little as it lands
        swing = [(0.10, -ab - 0.005, 0.03, -62.0), (0.30, -ab * 0.55, 0.085, -34.0), (0.52, -0.02, 0.07, -10.0),
                 (0.74, af * 0.75, 0.05, 8.0), (0.90, af + 0.06, 0.022, 16.0)]
    fp, hz = [], []
    for i, pitch in enumerate(stance_pitch):              # stance keys evenly spaced on the ground line
        ph = stance * i / (len(stance_pitch) - 1)
        fp.append((ph, (af - slope * ph, pitch), (-slope, None)))   # a planted foot moves with the ground, ends included
        hz.append((ph, (0.0,)))
    lift = 0.9 if run else 1.0                          # (the run's feet came up 10% too high)
    for u, fwd, h, pitch in swing:
        h *= lift
        ph = stance + (1 - stance) * u
        fp.append((ph, (fwd, pitch)))
        hz.append((ph, (h,)))
    return fp, hz


FOOT_KEYS = {False: foot_keys(False), True: foot_keys(True)}


def gait(phi, run):
    """One frame of a cycle at phase phi (0..1): the left foot lands at 0 and the right at 0.5.

    Walk (refs: Muybridge's walking man, clinical gait: stance 60% / swing 40%): heel strike with the toes up, the foot rolls
    flat, the body is lowest at the double support and highest over the standing leg; the heel rises late in stance, toe-off
    at 60%, the knee bends to about 60 degrees early in the swing, then straightens to reach for the next heel strike. The
    arms hang and swing gently against the legs, a little more bend in front.

    Run (refs: contact, down, push, flight; heel kick, knee drive, paw back): lands under-ish the hips on a bent knee, lowest
    just after, drives back to toe-off, the heel kicks up behind, the knee drives forward and high, the shin swings out and
    paws back into the next contact. Both feet are off the ground between push and contact; highest mid-flight. Forward lean,
    elbows near 90 degrees, arms opposing the legs.

    Every channel is a smooth loop (cubic through keys, or sines), so nothing kinks from one frame to the next."""
    stance = RUN_STANCE if run else WALK_STANCE
    fp, hz = FOOT_KEYS[run]
    d = {}
    for side, s, off in (("L", 1.0, 0.0), ("R", -1.0, 0.5)):
        p = (phi - off) % 1.0
        fwd, pitch = hermite_loop(fp, p)
        (h,) = hermite_loop(hz, p, flat_zero=True)
        h = max(h, 0.0) if p < stance else h
        d[f"foot_{side}"] = (SPAN * s, BALL + fwd, h, pitch, 7.0 * s, 0.0)
        # the knee points ahead, a touch out
        d[f"knee_{side}"] = (0.06 * s, -1.0, 0.0)
    w = 2 * math.pi * phi
    c = math.cos(w)
    if run:
        # lowest at mid-stance (0.10, 0.60), highest mid-flight (0.38, 0.88)
        z = 0.885 + 0.028 * math.cos(2 * w - 2 * 2 * math.pi * 0.38)
        lean = 10.0
        d["pelvis"] = (0.010 * math.cos(w - 2 * math.pi * 0.1), 0.0, z)
        d["pelvis_rot"] = (-7.0 * c, lean, 3.0 * math.sin(w))
        d["torso"] = (lean * 0.3, 11.0 * c, 0.0)             # shoulders counter the hips
        d["headlook"] = (-lean * 0.9, -2.0 * c, 0.0)
        arm = 40.0
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            # each arm forward as the opposite leg drives forward: the left arm is furthest forward at the right knee drive
            swing = sgn * arm * math.cos(w - 2 * math.pi * 0.62)
            d[f"arm_{side}"] = (-6.0 + swing, -18.0, 0.0)
            d[f"elbow_{side}"] = 86.0 + 10.0 * math.sin(math.atan2(swing, arm * 0.6))   # tighter in front, more open behind
            d[f"wrist_{side}"] = (4.0, -6.0)
            d[f"curl_{side}"] = 0.55 + 0.05 * math.sin(w - 2 * math.pi * 0.62 + (0 if sgn > 0 else math.pi))
            d[f"fingers_{side}"] = (-0.05, 0.0, 0.05, 0.1)
            d[f"thumb_{side}"] = 0.55
            d[f"spread_{side}"] = -0.1
    else:
        # Loose rather than marching (refs: the body is a chain of counter-motions). Lowest at the double supports (0.05,
        # 0.55), highest over the standing leg (0.30, 0.80): about 3 cm. The hips sway over the standing foot, turn with the
        # swinging leg and drop on its side as it lifts (the standing hip high); the chest turns the other way and leans
        # a touch over the standing leg; the head stays nearly level, riding the bob a moment late. The body is a little
        # quicker over the standing foot's push and slower as it vaults over it.
        z = 0.937 + 0.014 * math.cos(2 * w - 2 * 2 * math.pi * 0.30)
        surge = 0.008 * math.sin(2 * w - 2 * 2 * math.pi * 0.05)
        d["pelvis"] = (0.024 * math.cos(w - 2 * math.pi * 0.28), surge, z)
        d["pelvis_rot"] = (-6.0 * c, 3.0 + 1.0 * math.cos(2 * w), 4.5 * math.sin(w - 2 * math.pi * 0.08))
        d["torso"] = (2.0 - 0.8 * math.cos(2 * w - 2 * 2 * math.pi * 0.3), 10.0 * c, -2.0 * math.sin(w - 2 * math.pi * 0.08))
        d["headlook"] = (-3.0 + 1.0 * math.cos(2 * w - 2 * 2 * math.pi * 0.36), -3.0 * c, 1.2 * math.sin(w - 2 * math.pi * 0.08))
        arm = 21.0
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            ph = w - math.pi if side == "L" else w        # the left arm furthest forward as the right foot lands
            swing = arm * math.cos(ph)
            fwd = max(swing, 0.0) / arm
            # the arm hangs from the shoulder and swings like a pendulum: forward it bends at the elbow and turns in a little,
            # back it straightens and drifts out; the hand trails (the wrist and the fingers lag behind the arm)
            d[f"arm_{side}"] = (6.0 + swing, -34.0 - 3.0 * (1 - fwd), -6.0 + 6.0 * fwd)
            d[f"elbow_{side}"] = 16.0 + 20.0 * fwd + 4.0 * math.sin(ph)
            d[f"wrist_{side}"] = (8.0 - 6.0 * math.sin(ph), -3.0)
            d[f"curl_{side}"] = 0.32 + 0.04 * math.sin(ph + 1.0)
            d[f"fingers_{side}"] = (-0.06, 0.0, 0.05, 0.12)
            d[f"thumb_{side}"] = 0.25
    d["breathe"] = 0.0
    return d


# ====================================================================== all fours
CRAWL_Z, CRAWL_PITCH = 0.54, 80.0


def all_fours(extra=None, hand_fwd=0.50):
    """Hands and knees: the body low and level, the hands flat ahead of the shoulders, the shins along the ground."""
    d = dict(
        pelvis=(0.0, 0.0, CRAWL_Z), pelvis_rot=(0.0, CRAWL_PITCH, 0.0), torso=(8.0, 0.0, 0.0), headlook=(-42.0, 0.0, 0.0),
        handflat_L=(1.0, 0.0, 4.0), handflat_R=(1.0, 0.0, 4.0),
        hand_L=(0.19, hand_fwd, 0.03, 0.0, 0.0), hand_R=(-0.19, hand_fwd, 0.03, 0.0, 0.0), handw_L=1.0, handw_R=1.0,
        wrist_L=(-80.0, 0.0), wrist_R=(-80.0, 0.0), curl_L=0.0, curl_R=0.0,
        foot_L=(0.12, -0.46, 0.0, -78.0, 0.0, 0.0), foot_R=(-0.12, -0.46, 0.0, -78.0, 0.0, 0.0),
        knee_L=(0.15, -1.0, -0.6), knee_R=(-0.15, -1.0, -0.6))
    d.update(extra or {})
    return d


def crawl_cycle(phi):
    """In place, a diagonal gait (refs: infant crawling): the left hand moves with the right knee, the right hand with the left
    knee. The hands stay down longer than the knees (stance 62% and 52%), and the spine bends towards the planted hand."""
    d = all_fours()
    for hand, knee, s, off in (("L", "R", 1.0, 0.0), ("R", "L", -1.0, 0.5)):
        for limb, stance in (("hand", 0.62), ("knee", 0.52)):
            # refs (infant/adult hands-and-knees crawl): the arm swings only about +-20 cm about the vertical under the
            # shoulder (it never folds back under the chest), the knees travel a little less than the hands' stride
            reach = 0.21 if limb == "hand" else 0.20
            p = (phi - off - (0.04 if limb == "knee" else 0.0)) % 1.0
            if p < stance:
                u = p / stance
                move, up = reach - 2 * reach * u, 0.0
            else:
                u = (p - stance) / (1 - stance)
                move, up = -reach + 2 * reach * smooth(u), math.sin(math.pi * u)
            if limb == "hand":
                # the hand swings wide round the body's side (an arc, not a lift), and the shoulder follows it: forward as the
                # hand reaches, back as it pulls past, dropping onto the planted arm
                d[f"hand_{hand}"] = (0.19 * s + 0.03 * s * up, 0.52 + move, 0.03 + 0.08 * up, 0.0, 0.0)
                d[f"wrist_{hand}"] = (-80.0 + 25.0 * up, 0.0)
                d[f"handflat_{hand}"] = (1.0, 24.0 * up, 4.0 * s)
                d[f"curl_{hand}"] = 0.15 * up
                d[f"clav_{hand}"] = (11.0 * move / reach, 3.0 * up - 3.0 * (1 - up))
            else:
                d[f"foot_{knee}"] = (-0.12 * s, -0.46 + move * 0.9, 0.07 * up, -78.0, 0.0, 0.0)
    wave = math.sin(2 * math.pi * phi)
    d["pelvis"] = (0.025 * wave, 0.0, CRAWL_Z + 0.014 * math.cos(4 * math.pi * (phi - 0.08)))
    d["pelvis_rot"] = (5.0 * wave, CRAWL_PITCH, 3.0 * wave)
    d["torso"] = (8.0 + 2.0 * math.cos(4 * math.pi * (phi - 0.1)), -8.0 * wave, -5.0 * wave)
    d["headlook"] = (-42.0 + 2.0 * math.cos(4 * math.pi * phi), 4.0 * wave, 2.0 * wave)
    return d

def standing_arms():
    return {}


# ====================================================================== the clips
CLIPS = []  # (name, seconds, loops, function(t) -> pose dict, optional ledge function)


def clip(name, seconds, loop=False):
    def register(fn):
        CLIPS.append((name, seconds, loop, fn))
        return fn

    return register


@clip("Idle", 6.0, loop=True)
def idle(t):
    """Standing at rest (refs: 1-2 cm of breath, a slow asymmetric weight shift, the head riding the breath). His weight sits
    mostly on the right leg: that hip high, the left knee soft and its foot a little ahead and out; once a loop he eases
    across onto the left and back. Arms hang relaxed, elbows soft, the hands half-curled."""
    w = 2 * math.pi * t / 6.0
    breath = math.sin(2 * w)                      # three breaths a loop
    shift = 0.5 * (1 - math.cos(w))               # 0 on the right leg .. 1 on the left, and back
    shift = smooth(shift)
    side = lerp(-1.0, 1.0, shift)                 # -1 right, +1 left
    look = smooth(clamp01((t - 2.2) / 0.6)) * (1 - smooth(clamp01((t - 3.8) / 0.7)))
    # the hands are never quite still: the right hand opens and stretches its fingers (1.0..2.3 s) and relaxes; the left
    # closes into a loose fist (3.4..4.4 s), opens out wide, and its fingers roll closed one after another, pinky first
    def bump(a, b, ease):
        return smooth(clamp01((t - a) / ease)) * (1 - smooth(clamp01((t - b) / ease)))
    r_open = bump(1.0, 1.75, 0.35)
    l_close = 0.45 * bump(3.4, 3.85, 0.3)
    l_open = bump(4.05, 4.45, 0.3)
    l_roll = [0.22 * bump(4.75 + 0.09 * (3 - i), 5.05 + 0.09 * (3 - i), 0.18) for i in range(4)]
    return dict(
        breathe=1.6 * breath,
        pelvis=(0.028 * side, 0.0, STAND + 0.002 + 0.004 * breath),
        pelvis_rot=(2.0 * side, 1.0, -2.6 * side),          # the free hip drops
        torso=(1.5 + 0.6 * breath, -1.5 * side, 1.6 * side),
        headlook=(-1.5 - 0.8 * breath, 4.0 * math.sin(w + 0.6) + 14.0 * look, -1.2 * side),
        eyes=(6.0 * look, 0.0),
        arm_L=(8.0 + 1.2 * breath, -34.0 + 1.5 * side, -6.0), arm_R=(9.0 - 1.2 * breath, -35.0 - 1.5 * side, -6.0),
        elbow_L=19.0 + 1.5 * breath, elbow_R=21.0 - 1.5 * breath, wrist_L=(8.0, -4.0), wrist_R=(10.0, -4.0),
        curl_L=0.34 + l_close - 0.42 * l_open, curl_R=0.38 - 0.46 * r_open + 0.04 * breath,
        spread_L=0.5 * l_open, spread_R=0.7 * r_open,
        thumb_L=0.22 + 0.5 * l_close, thumb_R=0.24 - 0.2 * r_open,
        fingers_L=tuple(-0.05 + 0.05 * i + l_roll[i] for i in range(4)), fingers_R=(-0.04, 0.0, 0.05, 0.12),
        foot_L=(SPAN + 0.02, BALL + 0.03, 0.0, 0.0, 12.0, 0.0), foot_R=(-SPAN, BALL - 0.01, 0.0, 0.0, -9.0, 0.0),
        knee_L=(0.12, -1.0, 0.1 * (1 - shift)), knee_R=(-0.12, -1.0, 0.1 * shift))

@clip("Walk", WALK_T, loop=True)
def walk(t):
    return gait(t / WALK_T, False)


@clip("Run", RUN_T, loop=True)
def run(t):
    return gait(t / RUN_T, True)


@clip("Skid", 0.3)
def skid(t):
    k = Keys()
    k.many(0.0, pelvis=(0, 0, 0.86), pelvis_rot=(0, 9, 0), torso=(8, 0, 0), foot_L=(SPAN, BALL + 0.15, 0, 0, 7, 0), foot_R=(-SPAN, BALL - 0.3, 0.05, -24, -7, 0),
           arm_L=(-30, -30, 0), arm_R=(35, -30, 0), elbow_L=70.0, elbow_R=70.0)
    k.many(0.12, pelvis=(0, -0.08, 0.80), pelvis_rot=(0, -12, 0), torso=(-14, 0, 0), headlook=(6, 0, 0),
           foot_L=(SPAN, BALL + 0.55, 0.0, 22, 7, 0), foot_R=(-SPAN, BALL + 0.35, 0.0, 14, -7, 0),
           arm_L=(40, -55, 0), arm_R=(40, -55, 0), elbow_L=30.0, elbow_R=30.0)
    # (refs: the planted foot is the brake; the hips settle over it, the chest overshoots forward a little, then settles)
    k.many(0.21, pelvis=(0, -0.03, 0.86), pelvis_rot=(0, 2, 0), torso=(5, 0, 0), headlook=(-2, 0, 0), arm_L=(28, -48, 0), arm_R=(28, -48, 0),
           elbow_L=34.0, elbow_R=34.0)
    k.many(0.3, pelvis=(0, -0.02, 0.9), pelvis_rot=(0, -1, 0), torso=(1, 0, 0), foot_L=(SPAN, BALL + 0.3, 0, 0, 7, 0),
           foot_R=(-SPAN, BALL + 0.2, 0, 0, -7, 0), arm_L=(20, -45, 0), arm_R=(20, -45, 0), elbow_L=30.0, elbow_R=30.0)
    return k.prepare().at(t)


@clip("ProneDown", 0.4)
def prone_down(t):
    s = smooth(t / 0.4)
    stand = DEFAULT
    fours = all_fours()
    d = {}
    # through a kneel: the knees go down first, then the hands
    knees = smooth(t / 0.25)
    hands = smooth((t - 0.1) / 0.3)
    d["pelvis"] = lerp(stand["pelvis"], fours["pelvis"], s)
    d["pelvis"] = (0.0, 0.0, STAND + (0.62 - STAND) * knees + (CRAWL_Z - 0.62) * hands)
    d["pelvis_rot"] = (0.0, CRAWL_PITCH * hands, 0.0)
    d["torso"] = lerp((0, 0, 0), fours["torso"], hands)
    d["headlook"] = lerp((0, 0, 0), fours["headlook"], hands)
    d["foot_L"] = lerp(stand["foot_L"], fours["foot_L"], knees)
    d["foot_R"] = lerp(stand["foot_R"], fours["foot_R"], knees)
    d["knee_L"] = d["knee_R"] = (0.1, -1.0, -0.3 * knees)
    for side in "LR":
        sgn = 1.0 if side == "L" else -1.0
        h = fours[f"hand_{side}"]
        d[f"hand_{side}"] = (h[0], lerp(0.25, h[1], hands), lerp(0.55, h[2], hands), 0, 0)
        d[f"handw_{side}"] = clamp01(t / 0.12)
        d[f"wrist_{side}"] = lerp((6, 0), (-80, 0), hands)
        d[f"curl_{side}"] = 0.28 * (1 - hands)
    return d


@clip("StandUp", 0.4)
def stand_up(t):
    """From hands and knees (refs: getting up off the ground): the weight rocks back, one foot steps up under him as the hands
    push off, the trunk comes up last and the head lifts to look ahead."""
    fours = all_fours()
    k = Keys()
    k.many(0.0, **{**fours, "handw_L": 1.0, "handw_R": 1.0})
    k.many(0.14, **{**fours, "pelvis": (0, -0.02, 0.50), "pelvis_rot": (0, 66, 0), "torso": (-6, 0, 0), "headlook": (-30, 0, 0),
                    "foot_L": (0.11, -0.10, 0.05, -52, 7, 0), "knee_L": (0.1, -1, 0.3), "handw_L": 1.0, "handw_R": 1.0,
                    "hand_L": (0.19, 0.40, 0.03, 0, 0), "hand_R": (-0.19, 0.40, 0.03, 0, 0)})
    k.many(0.28, pelvis=(0, 0.02, 0.72), pelvis_rot=(0, 30, 0), torso=(8, 0, 0), headlook=(-14, 0, 0), arm_L=(40, -40, 0), arm_R=(50, -50, 0),
           elbow_L=30.0, elbow_R=30.0, foot_L=(SPAN, BALL + 0.16, 0, -5, 7, 0), foot_R=(-SPAN, BALL - 0.24, 0.0, -40, -7, 0), knee_L=(0.1, -1, 0.1), knee_R=(-0.1, -1, -0.2),
           handw_L=0.3, handw_R=0.0, hand_L=(0.19, 0.38, 0.40, 0, 0), hand_R=(-0.19, 0.40, 0.03, 0, 0), wrist_L=(-20, 0), curl_L=0.3)
    k.many(0.4, pelvis=(0, 0, STAND), pelvis_rot=(0, 0, 0), torso=(1.5, 0, 0), headlook=(-2, 0, 0), arm_L=(8, -36, 0), arm_R=(8, -36, 0),
           elbow_L=18.0, elbow_R=18.0, foot_L=(SPAN, BALL, 0, 0, 7, 0), foot_R=(-SPAN, BALL, 0, 0, -7, 0), knee_L=(0.1, -1, 0), knee_R=(-0.1, -1, 0),
           handw_L=0.0, handw_R=0.0, hand_L=(0.19, 0.38, 0.55, 0, 0), hand_R=(-0.19, 0.40, 0.03, 0, 0))
    d = k.prepare().at(t)
    for side in "LR":
        if d.get(f"handw_{side}", 0.0) < 0.01:
            d[f"hand_{side}"] = None
    return d


@clip("Bump", 0.4)
def bump(t):
    k = Keys()
    k.many(0.0, **all_fours())
    k.k("pelvis", 0.0, (0, 0, CRAWL_Z)).k("pelvis", 0.12, (0, 0.04, 0.64)).k("pelvis", 0.2, (0, 0.04, 0.66)).k("pelvis", 0.4, (0, 0, CRAWL_Z))
    k.k("pelvis_rot", 0.0, (0, CRAWL_PITCH, 0)).k("pelvis_rot", 0.12, (0, 62, 0)).k("pelvis_rot", 0.4, (0, CRAWL_PITCH, 0))
    k.k("headlook", 0.0, (-38, 0, 0)).k("headlook", 0.14, (-12, 0, 0)).k("headlook", 0.2, (-4, 0, 0)).k("headlook", 0.4, (-38, 0, 0))
    k.k("torso", 0.0, (-6, 0, 0)).k("torso", 0.14, (-22, 0, 0)).k("torso", 0.4, (-6, 0, 0))
    return k.prepare().at(t)


@clip("Crawl", 0.8, loop=True)
def crawl(t):
    return crawl_cycle(t / 0.8)


@clip("CrawlIdle", 3.0, loop=True)
def crawl_idle(t):
    w = 2 * math.pi * t / 3.0
    d = all_fours()
    d["breathe"] = 1.5 * math.sin(w)
    d["pelvis"] = (0.0, 0.0, CRAWL_Z + 0.006 * math.sin(w))
    d["headlook"] = (-38.0 + 2.0 * math.sin(w), 4.0 * math.sin(w + 0.7), 0.0)
    return d


@clip("Fall", 1.2, loop=True)
def fall(t):
    """Dropping: arms out and up for balance and slowly circling, the legs pedalling a little, ready to land."""
    w = 2 * math.pi * t / 1.2
    a, b = math.sin(w), math.cos(w)
    return dict(
        pelvis=(0.0, 0.0, 0.95), pelvis_rot=(3.0 * a, 4.0 + 2.0 * b, 2.0 * a), torso=(5.0 + 2.0 * b, -4.0 * a, 0.0), headlook=(-12.0, 3.0 * a, 0.0),
        arm_L=(40.0 + 14.0 * a, -68.0 + 8.0 * b, -10.0), arm_R=(40.0 - 14.0 * a, -68.0 - 8.0 * b, -10.0),
        elbow_L=32.0 + 8.0 * b, elbow_R=32.0 - 8.0 * b, wrist_L=(-10.0, 0.0), wrist_R=(-10.0, 0.0), curl_L=0.2, curl_R=0.2,
        foot_L=(SPAN + 0.02, BALL + 0.10 + 0.08 * a, 0.05 + 0.04 * (1 + b), -12.0, 7.0, 0.0),
        foot_R=(-SPAN - 0.02, BALL - 0.04 - 0.08 * a, 0.05 + 0.04 * (1 - b), -18.0, -7.0, 0.0),
        knee_L=(0.06, -1.0, 0.2 + 0.12 * a), knee_R=(-0.06, -1.0, 0.2 - 0.12 * a))

@clip("JumpStand", 1.0)
def jump_stand(t):
    # The game launches him the moment the key goes down, so there is no crouch here: the clip opens on the push-off
    # (stretched, toes pointed, arms swinging up), tucks at the top, hangs, and reaches the legs down for the landing.
    k = Keys()
    k.many(0.0, pelvis=(0, 0, 0.99), pelvis_rot=(0, -2, 0), torso=(-3, 0, 0), headlook=(-10, 0, 0), arm_L=(95, -24, 0), arm_R=(95, -24, 0),
           elbow_L=10.0, elbow_R=10.0, foot_L=(SPAN, BALL - 0.02, 0.03, -48, 7, 0), foot_R=(-SPAN, BALL - 0.04, 0.03, -50, -7, 0),
           knee_L=(0.05, -1, 0), knee_R=(-0.05, -1, 0), curl_L=0.2, curl_R=0.2)
    k.many(0.14, pelvis=(0, 0, 0.97), torso=(-4, 0, 0), headlook=(-14, 0, 0), arm_L=(150, -16, 0), arm_R=(150, -16, 0), elbow_L=6.0, elbow_R=6.0,
           foot_L=(SPAN, BALL + 0.04, 0.16, -38, 7, 0), foot_R=(-SPAN, BALL - 0.02, 0.13, -42, -7, 0), knee_L=(0.05, -1, 0.3), knee_R=(-0.05, -1, 0.2))
    k.many(0.34, pelvis=(0, 0, 0.95), pelvis_rot=(0, 4, 0), torso=(2, 0, 0), headlook=(-10, 0, 0), arm_L=(140, -22, 0), arm_R=(140, -22, 0),
           elbow_L=18.0, elbow_R=18.0, foot_L=(SPAN, BALL + 0.14, 0.30, -22, 7, 0), foot_R=(-SPAN, BALL + 0.04, 0.27, -30, -7, 0),
           knee_L=(0.05, -1, 0.6), knee_R=(-0.05, -1, 0.5), curl_L=0.35, curl_R=0.35)
    k.many(0.62, pelvis=(0, 0, 0.95), pelvis_rot=(0, 3, 0), arm_L=(95, -38, 0), arm_R=(95, -38, 0), elbow_L=22.0, elbow_R=22.0,
           foot_L=(SPAN, BALL + 0.12, 0.18, -10, 7, 0), foot_R=(-SPAN, BALL + 0.02, 0.15, -16, -7, 0), knee_L=(0.05, -1, 0.35), knee_R=(-0.05, -1, 0.3))
    k.many(1.0, pelvis=(0, 0, 0.95), pelvis_rot=(0, 2, 0), torso=(3, 0, 0), headlook=(-6, 0, 0), arm_L=(55, -48, 0), arm_R=(55, -48, 0), elbow_L=24.0, elbow_R=24.0,
           foot_L=(SPAN, BALL + 0.08, 0.04, 4, 7, 0), foot_R=(-SPAN, BALL + 0.02, 0.03, 2, -7, 0), knee_L=(0.05, -1, 0.1), knee_R=(-0.05, -1, 0.1))
    return k.prepare().at(t)


@clip("Land", 0.32)
def land(t):
    """Touching down from a jump or a fall without moving on: the legs take the weight (squash), then he straightens."""
    k = Keys()
    k.many(0.0, pelvis=(0, 0, 0.93), pelvis_rot=(0, 3, 0), torso=(3, 0, 0), headlook=(-6, 0, 0), arm_L=(50, -48, 0), arm_R=(50, -48, 0),
           elbow_L=24.0, elbow_R=24.0, foot_L=(SPAN, BALL + 0.06, 0, 0, 7, 0), foot_R=(-SPAN, BALL, 0, 0, -7, 0), knee_L=(0.08, -1, 0), knee_R=(-0.08, -1, 0))
    k.many(0.09, pelvis=(0, -0.02, 0.80), pelvis_rot=(0, 14, 0), torso=(12, 0, 0), headlook=(4, 0, 0), arm_L=(30, -40, 0), arm_R=(30, -40, 0),
           elbow_L=30.0, elbow_R=30.0)
    k.many(0.32, pelvis=(0, 0, STAND), pelvis_rot=(0, 0, 0), torso=(1.5, 0, 0), headlook=(0, 0, 0), arm_L=(6, -36, 0), arm_R=(6, -36, 0),
           elbow_L=14.0, elbow_R=14.0, foot_L=(SPAN, BALL, 0, 0, 7, 0), foot_R=(-SPAN, BALL, 0, 0, -7, 0))
    return k.prepare().at(t)


@clip("JumpWalk", 1.0)
def jump_walk(t):
    k = Keys()
    k.many(0.0, pelvis=(0, 0, 0.88), pelvis_rot=(0, 5, 0), torso=(5, 0, 0), arm_L=(-20, -30, 0), arm_R=(20, -30, 0), elbow_L=40.0, elbow_R=40.0,
           foot_L=(SPAN, BALL + 0.38, 0, 8, 7, 0), foot_R=(-SPAN, BALL - 0.36, 0.05, -28, -7, 0))
    k.many(0.15, pelvis=(0, 0, 0.95), pelvis_rot=(0, 5, 0), torso=(6, 0, 0), headlook=(-6, 0, 0), arm_L=(-40, -35, 0), arm_R=(70, -40, 0), elbow_L=50.0, elbow_R=60.0,
           foot_L=(SPAN, BALL + 0.50, 0.36, 0, 7, 0), foot_R=(-SPAN, BALL - 0.28, 0.22, -40, -7, 0), knee_L=(0.05, -1, 0.7), knee_R=(-0.05, -1, -0.2))
    k.many(0.42, pelvis=(0, 0, 0.95), torso=(8, 0, 0), arm_L=(-50, -40, 0), arm_R=(90, -45, 0),
           foot_L=(SPAN, BALL + 0.55, 0.30, 0, 7, 0), foot_R=(-SPAN, BALL - 0.1, 0.30, -35, -7, 0))
    k.many(0.8, pelvis=(0, 0, 0.93), torso=(4, 0, 0), headlook=(-2, 0, 0), arm_L=(30, -50, 0), arm_R=(50, -50, 0), elbow_L=30.0, elbow_R=30.0,
           foot_L=(SPAN, BALL + 0.45, 0.04, 14, 7, 0), foot_R=(-SPAN, BALL + 0.30, 0.06, 6, -7, 0), knee_L=(0.05, -1, 0.1), knee_R=(-0.05, -1, 0.1))
    return k.prepare().at(t)


@clip("JumpLong", 1.0)
def jump_long(t):
    k = Keys()
    k.many(0.0, pelvis=(0, 0, 0.88), pelvis_rot=(0, 9, 0), torso=(7, 0, 0), arm_L=(-40, -25, 0), arm_R=(40, -25, 0), elbow_L=80.0, elbow_R=80.0,
           foot_L=(SPAN, BALL + 0.30, 0, 8, 7, 0), foot_R=(-SPAN, BALL - 0.5, 0.2, -50, -7, 0))
    k.many(0.2, pelvis=(0, 0, 0.93), pelvis_rot=(0, 12, 0), torso=(10, 0, 0), headlook=(-10, 0, 0), arm_L=(-70, -35, 0), arm_R=(110, -40, 0), elbow_L=50.0, elbow_R=30.0,
           foot_L=(SPAN, BALL + 0.68, 0.42, -10, 7, 0), foot_R=(-SPAN, BALL - 0.55, 0.40, -55, -7, 0), knee_L=(0.05, -1, 0.5), knee_R=(-0.05, -1, -0.5))
    k.many(0.45, pelvis=(0, 0, 0.92), torso=(8, 0, 0), arm_L=(-60, -40, 0), arm_R=(100, -45, 0),
           foot_L=(SPAN, BALL + 0.62, 0.40, -5, 7, 0), foot_R=(-SPAN, BALL - 0.35, 0.36, -45, -7, 0))
    k.many(0.75, pelvis=(0, 0, 0.90), pelvis_rot=(0, 8, 0), torso=(6, 0, 0), headlook=(-4, 0, 0), arm_L=(20, -50, 0), arm_R=(55, -50, 0), elbow_L=40.0, elbow_R=40.0,
           foot_L=(SPAN, BALL + 0.55, 0.06, 16, 7, 0), foot_R=(-SPAN, BALL + 0.28, 0.10, 8, -7, 0), knee_L=(0.05, -1, 0.15), knee_R=(-0.05, -1, 0.15))
    k.many(1.0, pelvis=(0, 0, 0.90), foot_L=(SPAN, BALL + 0.55, 0.05, 16, 7, 0), foot_R=(-SPAN, BALL + 0.28, 0.08, 8, -7, 0))
    return k.prepare().at(t)


@clip("JumpLong2", 1.0)
def jump_long_2(t):
    """A running leap, the other way round: the right leg leads, reaching long and straight with the toe up, the left trails
    low behind with the knee bent (a stride leap). The arms swing the opposite way."""
    k = Keys()
    k.many(0.0, pelvis=(0, 0, 0.88), pelvis_rot=(0, 9, 0), torso=(7, 0, 0), arm_L=(40, -25, 0), arm_R=(-40, -25, 0), elbow_L=80.0, elbow_R=80.0,
           foot_R=(-SPAN, BALL + 0.30, 0, 8, -7, 0), foot_L=(SPAN, BALL - 0.5, 0.2, -50, 7, 0))
    k.many(0.2, pelvis=(0, 0, 0.93), pelvis_rot=(0, 13, 0), torso=(11, 0, 0), headlook=(-10, 0, 0), arm_L=(120, -40, 0), arm_R=(-60, -35, 0), elbow_L=30.0, elbow_R=40.0,
           foot_R=(-SPAN, BALL + 0.74, 0.30, 12, -7, 0), foot_L=(SPAN, BALL - 0.62, 0.22, -60, 7, 0), knee_R=(-0.05, -1, 0.15), knee_L=(0.05, -1, -0.8))
    k.many(0.45, pelvis=(0, 0, 0.92), torso=(8, 0, 0), arm_L=(105, -45, 0), arm_R=(-50, -40, 0),
           foot_R=(-SPAN, BALL + 0.70, 0.30, 8, -7, 0), foot_L=(SPAN, BALL - 0.52, 0.22, -55, 7, 0))
    k.many(0.75, pelvis=(0, 0, 0.90), pelvis_rot=(0, 8, 0), torso=(6, 0, 0), headlook=(-4, 0, 0), arm_L=(55, -50, 0), arm_R=(20, -50, 0), elbow_L=40.0, elbow_R=40.0,
           foot_R=(-SPAN, BALL + 0.55, 0.06, 16, -7, 0), foot_L=(SPAN, BALL + 0.28, 0.10, 8, 7, 0), knee_R=(-0.05, -1, 0.15), knee_L=(0.05, -1, 0.15))
    k.many(1.0, pelvis=(0, 0, 0.90), foot_R=(-SPAN, BALL + 0.55, 0.05, 16, -7, 0), foot_L=(SPAN, BALL + 0.28, 0.08, 8, 7, 0))
    return k.prepare().at(t)


@clip("JumpLong3", 1.0)
def jump_long_3(t):
    """A running leap with a tuck: both knees drawn up high at the top (a hurdle), the arms out wide for balance, then the
    legs reach down together for the landing."""
    k = Keys()
    k.many(0.0, pelvis=(0, 0, 0.88), pelvis_rot=(0, 7, 0), torso=(6, 0, 0), arm_L=(-20, -35, 0), arm_R=(30, -35, 0), elbow_L=70.0, elbow_R=70.0,
           foot_L=(SPAN, BALL + 0.28, 0, 8, 7, 0), foot_R=(-SPAN, BALL - 0.45, 0.15, -45, -7, 0))
    k.many(0.2, pelvis=(0, 0, 0.94), pelvis_rot=(0, 10, 0), torso=(9, 0, 0), headlook=(-8, 0, 0), arm_L=(30, -70, 0), arm_R=(50, -70, 0), elbow_L=40.0, elbow_R=40.0,
           foot_L=(SPAN, BALL + 0.50, 0.55, -20, 7, 0), foot_R=(-SPAN, BALL + 0.10, 0.58, -40, -7, 0), knee_L=(0.12, -1, 0.9), knee_R=(-0.12, -1, 0.9))
    k.many(0.45, pelvis=(0, 0, 0.93), torso=(10, 0, 0), arm_L=(45, -80, 0), arm_R=(55, -80, 0), elbow_L=35.0, elbow_R=35.0,
           foot_L=(SPAN, BALL + 0.45, 0.58, -25, 7, 0), foot_R=(-SPAN, BALL + 0.18, 0.55, -35, -7, 0), knee_L=(0.12, -1, 0.9), knee_R=(-0.12, -1, 0.9))
    k.many(0.75, pelvis=(0, 0, 0.90), pelvis_rot=(0, 8, 0), torso=(6, 0, 0), headlook=(-4, 0, 0), arm_L=(30, -60, 0), arm_R=(55, -55, 0), elbow_L=40.0, elbow_R=40.0,
           foot_L=(SPAN, BALL + 0.55, 0.08, 14, 7, 0), foot_R=(-SPAN, BALL + 0.30, 0.10, 8, -7, 0), knee_L=(0.05, -1, 0.15), knee_R=(-0.05, -1, 0.15))
    k.many(1.0, pelvis=(0, 0, 0.90), foot_L=(SPAN, BALL + 0.55, 0.05, 16, 7, 0), foot_R=(-SPAN, BALL + 0.28, 0.08, 8, -7, 0))
    return k.prepare().at(t)


@clip("HardLand", 0.6)
def hard_land(t):
    """A big drop (refs: full compression, a hand to the ground, the spine extending as he settles, a slow rise). The legs
    fold deep, the right hand slaps down beside the right foot, the left arm flies out; he holds it, then pushes up."""
    k = Keys()
    k.many(0.0, pelvis=(0, 0, 0.90), pelvis_rot=(0, 8, 0), torso=(4, 0, 0), headlook=(-6, 0, 0), arm_L=(60, -60, 0), arm_R=(60, -60, 0),
           elbow_L=24.0, elbow_R=24.0, foot_L=(SPAN + 0.05, BALL + 0.10, 0, 0, 14, 0), foot_R=(-SPAN - 0.05, BALL + 0.02, 0, 0, -14, 0),
           knee_L=(0.18, -1, 0), knee_R=(-0.18, -1, 0), handw_R=0.0)
    k.many(0.10, pelvis=(0.02, -0.06, 0.46), pelvis_rot=(4, 42, 4), torso=(30, -6, 4), headlook=(-6, 0, 0), arm_L=(55, -95, 0), elbow_L=30.0,
           hand_R=(-0.30, 0.34, 0.03, 0, 0), handw_R=1.0, wrist_R=(-75, 0), curl_R=0.05)
    k.many(0.26, pelvis=(0.02, -0.05, 0.48), pelvis_rot=(4, 38, 4), torso=(26, -6, 4), headlook=(-18, 0, 0), arm_L=(45, -85, 0), elbow_L=40.0,
           handw_R=1.0)
    k.many(0.42, pelvis=(0.0, -0.02, 0.74), pelvis_rot=(0, 22, 0), torso=(14, 0, 0), headlook=(-10, 0, 0), arm_L=(25, -50, 0), elbow_L=30.0,
           arm_R=(30, -45, 0), elbow_R=35.0, handw_R=0.0, hand_R=(-0.30, 0.34, 0.40, 0, 0), wrist_R=(0, 0), curl_R=0.3)
    k.many(0.6, pelvis=(0, 0, STAND - 0.01), pelvis_rot=(0, 3, 0), torso=(3, 0, 0), headlook=(-2, 0, 0), arm_L=(8, -36, 0), arm_R=(8, -36, 0),
           elbow_L=18.0, elbow_R=18.0, foot_L=(SPAN, BALL + 0.04, 0, 0, 9, 0), foot_R=(-SPAN, BALL, 0, 0, -8, 0), knee_L=(0.1, -1, 0), knee_R=(-0.1, -1, 0))
    d = k.prepare().at(t)
    if d.get("handw_R", 0.0) < 0.01:
        d["hand_R"] = None
    d["handw_L"], d["hand_L"] = 0.0, None
    return d

@clip("Trip", 3.6)
def trip(t):
    """Running into a low ledge (ankle to knee high) without jumping: the toe catches, he pitches forward with his arms thrown
    out, goes down on his hands and chest and slides, lies a beat, then pushes up to his knees and stands. The game keeps him
    sliding a metre or so (player.rs, State::Trip)."""
    fours = all_fours()
    k = Keys()
    k.many(0.0, pelvis=(0, 0, 0.90), pelvis_rot=(0, 8, 0), torso=(8, 0, 0), headlook=(-4, 0, 0), arm_L=(-30, -35, 0), arm_R=(35, -35, 0), elbow_L=70.0, elbow_R=70.0,
           foot_L=(SPAN, BALL + 0.30, 0.04, -20, 7, 0), foot_R=(-SPAN, BALL - 0.30, 0.12, -40, -7, 0), handw_L=0.0, handw_R=0.0, hand_L=(0.19, 0.5, 0.03, 0, 0), hand_R=(-0.19, 0.5, 0.03, 0, 0))
    k.many(0.10, pelvis=(0, 0, 0.92), pelvis_rot=(0, 22, 0), torso=(14, 0, 0), headlook=(-12, 0, 0), arm_L=(60, -25, 0), arm_R=(100, -30, 0), elbow_L=40.0, elbow_R=30.0,
           foot_L=(SPAN, BALL + 0.45, 0.10, -35, 7, 0), foot_R=(-SPAN, BALL - 0.55, 0.35, -55, -7, 0), knee_L=(0.05, -1, 0.2), knee_R=(-0.05, -1, -0.5))
    k.many(0.28, pelvis=(0, 0.02, 0.72), pelvis_rot=(0, 52, 0), torso=(18, 0, 0), headlook=(-20, 0, 0), arm_L=(150, -20, 0), arm_R=(145, -25, 0), elbow_L=15.0, elbow_R=18.0,
           foot_L=(SPAN, BALL - 0.40, 0.30, -60, 7, 0), foot_R=(-SPAN, BALL - 0.52, 0.42, -65, -7, 0), knee_L=(0.08, -1, -0.5), knee_R=(-0.08, -1, -0.6))
    k.many(0.45, **{**LYING, "breathe": 0.0, "headlook": (-16.0, 40.0, 0.0), "handw_L": 0.0, "handw_R": 0.0, "hand_L": (0.19, 0.5, 0.03, 0, 0), "hand_R": (-0.19, 0.5, 0.03, 0, 0)})
    k.many(0.8, **{**LYING, "breathe": 2.2, "headlook": (-16.0, 52.0, 0.0), "handw_L": 0.0, "handw_R": 0.0})
    # dazed: a breath, the head lifts and sags once before the arms take the weight
    k.many(1.1, **{**LYING, "breathe": 2.0, "headlook": (-6.0, 40.0, 0.0), "torso": (-10, 0, 0), "pelvis_rot": (0.0, 80.0, 0.0), "handw_L": 0.0, "handw_R": 0.0})
    k.many(1.35, **{**fours, "pelvis": (0, 0, 0.30), "pelvis_rot": (0, 70, 0), "torso": (-20, 0, 0), "headlook": (-12, 30, 0), "handw_L": 1.0, "handw_R": 1.0,
                    "hand_L": (0.19, 0.38, 0.03, 0, 0), "hand_R": (-0.19, 0.40, 0.03, 0, 0)})
    # on hands and knees: the weight rocks from arm to arm as he shakes his head clear, then he looks back over his shoulder to
    # what he tripped on, and forward again
    k.many(1.6, **{**fours, "pelvis": (0.03, 0, CRAWL_Z + 0.02), "pelvis_rot": (7, CRAWL_PITCH, 3), "torso": (-16, 8, 4), "headlook": (-22, -26, 0), "handw_L": 1.0, "handw_R": 1.0})
    k.many(1.85, **{**fours, "pelvis": (-0.03, 0, CRAWL_Z + 0.02), "pelvis_rot": (-7, CRAWL_PITCH, -3), "torso": (-16, -8, -4), "headlook": (-20, 28, 0), "handw_L": 1.0, "handw_R": 1.0})
    k.many(2.15, **{**fours, "headlook": (-4, -64, 0), "torso": (-12, 8, 0), "handw_L": 1.0, "handw_R": 1.0})
    k.many(2.4, **{**fours, "headlook": (-24, -8, 0), "torso": (-8, 0, 0), "handw_L": 1.0, "handw_R": 1.0})
    # the left foot comes forward under him (a lunge), the left hand goes to the knee, the right arm flings out for balance
    k.many(2.65, pelvis=(0, 0.04, 0.58), pelvis_rot=(0, 34, 0), torso=(4, 0, 0), headlook=(-20, 0, 0), arm_L=(40, -30, 0), arm_R=(55, -70, 0),
           elbow_L=30.0, elbow_R=25.0, foot_L=(SPAN, BALL + 0.30, 0, -10, 7, 0), foot_R=(-SPAN, -0.40, 0.0, -78, 0, 0), knee_L=(0.1, -1, 0.3), knee_R=(-0.15, -1, -0.6),
           handw_L=1.0, handw_R=0.0, hand_L=(0.15, 0.30, 0.42, 0, 0), wrist_L=(-20, 0), curl_L=0.3, hand_R=(-0.19, 0.4, 0.03, 0, 0))
    k.many(2.95, pelvis=(0, 0.02, 0.82), pelvis_rot=(0, 12, 0), torso=(12, 0, 0), headlook=(-14, 0, 0), arm_L=(18, -40, 0), arm_R=(40, -60, 0),
           elbow_L=30.0, elbow_R=30.0, foot_L=(SPAN, BALL + 0.10, 0, 0, 7, 0), foot_R=(-SPAN, BALL - 0.30, 0.0, -30, -7, 0), knee_L=(0.1, -1, 0.1), knee_R=(-0.1, -1, 0),
           handw_L=0.0, handw_R=0.0, hand_L=(0.15, 0.30, 0.55, 0, 0))
    # up on a loose step to catch his balance, the shoulders rolling back as he breathes out, a glance down at his hands
    k.many(3.2, pelvis=(0, 0, STAND - 0.03), pelvis_rot=(2, 4, -3), torso=(8, -4, 0), headlook=(-22, 16, 0), arm_L=(30, -40, 0), arm_R=(22, -44, 0),
           elbow_L=44.0, elbow_R=40.0, foot_L=(SPAN + 0.03, BALL + 0.12, 0, 0, 9, 0), foot_R=(-SPAN, BALL - 0.04, 0, -4, -8, 0), knee_L=(0.1, -1, 0.1), knee_R=(-0.1, -1, 0),
           handw_L=0.0, handw_R=0.0)
    k.many(3.6, pelvis=(0, 0, STAND - 0.01), pelvis_rot=(0, 3, 0), torso=(1, 0, 0), headlook=(-2, 0, 0), arm_L=(8, -36, 0), arm_R=(8, -36, 0),
           elbow_L=18.0, elbow_R=18.0, foot_L=(SPAN, BALL + 0.04, 0, 0, 9, 0), foot_R=(-SPAN, BALL, 0, 0, -8, 0), knee_L=(0.1, -1, 0), knee_R=(-0.1, -1, 0),
           handw_L=0.0, handw_R=0.0)
    d = k.prepare().at(t)
    for side in "LR":
        if d.get(f"handw_{side}", 0.0) < 0.01:
            d[f"hand_{side}"] = None
    return d


@clip("Hit", 1.0)
def hit(t):
    """Death (the game shows 0.25 s, then fades over 0.4 s): the legs give way at once, he drops to his knees, pitches
    forward onto his hands and slumps face down. Held at the end."""
    lying = LYING
    k = Keys()
    k.many(0.0, pelvis=(0, 0, 0.86), pelvis_rot=(0, 12, 0), torso=(10, 0, 0), headlook=(-4, 0, 0), arm_L=(30, -55, 0), arm_R=(30, -55, 0),
           elbow_L=30.0, elbow_R=30.0, foot_L=(SPAN + 0.03, BALL, 0, 0, 10, 0), foot_R=(-SPAN - 0.03, BALL, 0, 0, -10, 0),
           knee_L=(0.12, -1, 0), knee_R=(-0.12, -1, 0), curl_L=0.4, curl_R=0.4)
    k.many(0.22, pelvis=(0, -0.02, 0.56), pelvis_rot=(0, 26, 0), torso=(22, 0, 0), headlook=(14, 0, 0), arm_L=(35, -30, 0), arm_R=(30, -32, 0),
           elbow_L=20.0, elbow_R=24.0, foot_L=(0.12, -0.42, 0.0, -78.0, 0.0, 0.0), foot_R=(-0.12, -0.44, 0.0, -78.0, 0.0, 0.0),
           knee_L=(0.15, -1, -0.6), knee_R=(-0.15, -1, -0.6), curl_L=0.3, curl_R=0.3)
    k.many(0.45, pelvis=(0, -0.05, 0.42), pelvis_rot=(0, 62, 0), torso=(16, 0, 0), headlook=(10, 0, 0), arm_L=(80, -40, 0), arm_R=(70, -45, 0),
           elbow_L=20.0, elbow_R=26.0)
    k.many(0.75, **{**lying, "headlook": (-14.0, 50.0, 0.0), "breathe": 0.0})
    k.many(1.0, **{**lying, "headlook": (-18.0, 55.0, 0.0), "breathe": 0.0})
    return k.prepare().at(t)

# face down on the ground, the head turned to one side (the wake starts here; death ends here)
LYING = dict(pelvis=(0.0, -0.05, 0.17), pelvis_rot=(0.0, 88.0, 0.0), torso=(-2, 0, 0), headlook=(-18.0, 55.0, 0.0), breathe=2.2,
                 arm_L=(160, -30, 0), arm_R=(130, -45, 0), elbow_L=35.0, elbow_R=30.0, curl_L=0.4, curl_R=0.3,
                 foot_L=(0.12, -0.78, 0.04, -75.0, 0.0, 0.0), foot_R=(-0.12, -0.80, 0.04, -75.0, 0.0, 0.0),
                 knee_L=(0.1, -1, -0.3), knee_R=(-0.1, -1, -0.3), eyes=(0, 0))


# ---------------------------------------------------------------- climbing
CORNER_F = 0.40          # from his feet to the ledge's corner, after the game steps him in (its front is 0.3 m from it)
GRAB_F = 0.50            # the same, when he has caught it in the air (hands on it, 0.15 m from his front)
LAND_F = 0.40            # where he ends, beyond the corner
SETTLE = 0.0             # the game starts the pull at once (player.rs: climb_curve over CLIMB_TIME)


_IDLE0 = {}


def idle0():
    """The idle's first frame as it is baked (lags included): where a clip that ends standing should end."""
    if not _IDLE0:
        _IDLE0.update({**DEFAULT, **layered(idle, 6.0, True, 0.0)})
    return _IDLE0


def climb_curve(u):
    return smooth(u / 0.7), smooth((u - 0.55) / 0.45)


def climb(h, corner_f, hanging):
    """Pulling up onto a ledge `h` above his feet, `corner_f` ahead of them. The pivot (his feet) is what the game moves along
    the climb curve, so the ledge comes down and back past him in these poses, and his hands hold it by IK."""
    total = corner_f + LAND_F
    ledge = {}
    # the feet's timing: the left foot goes onto the ledge once its edge is no higher than a knee-up step (1.15 m), so a
    # high ledge he hangs from waits for the arms to haul him up first; the right follows; the left steps through last
    u_high = next((i / 200.0 for i in range(201) if h * (1 - climb_curve(i / 200.0)[0]) <= 1.15), 0.0)
    u_l = max(0.10, u_high)
    u_r = max(0.45, u_l + 0.18)
    r_len = min(0.28, 0.88 - u_r)
    u_s = max(0.76, u_r + r_len - 0.06)

    def fn(t):
        u = clamp01((t - SETTLE) / (1.0 - SETTLE))
        up, fw = climb_curve(u)
        cf, cz = corner_f - total * fw, h * (1 - up)       # the ledge's corner, relative to his feet
        ledge["corner"] = (cf, cz)
        reach = smooth(t / 0.12) if not hanging else 1.0
        hold = 1.0 - smooth((u - 0.62) / 0.25)
        weight = reach * hold
        d = dict(handw_L=weight, handw_R=weight, wrist_L=(10, 0), wrist_R=(10, 0))
        # the hands: open and spread as they reach, the fingers hooked over the edge while they hold, then let go (relaxed)
        grip = smooth((reach - 0.6) / 0.4) * hold
        open_ = (1.0 - grip) * (1.0 - smooth((u - 0.75) / 0.15))
        for side in "LR":
            d[f"curl_{side}"] = 0.62 * grip + 0.05 * open_ + 0.3 * (1 - grip - open_)
            d[f"fingers_{side}"] = (0.0, 0.0, 0.03 * grip, 0.07 * grip)
            d[f"spread_{side}"] = 0.15 * grip + 0.5 * open_
            d[f"thumb_{side}"] = 0.22 * grip + 0.05 * open_ + 0.2 * (1 - grip - open_)
        hand_z = cz + 0.03
        for side, s in (("L", 1.0), ("R", -1.0)):
            d[f"hand_{side}"] = (0.17 * s, cf + 0.10, hand_z, 0.0, 0.0)
        # the body: hauled up by the arms, leaning in, then rising over the ledge
        lean = 38.0 * smooth((u - 0.15) / 0.4) * (1 - smooth((u - 0.75) / 0.25))
        pelvis_f = 0.34 * smooth((u - 0.15) / 0.45) - 0.12 * smooth((u - 0.7) / 0.3)
        d["pelvis"] = (0.0, pelvis_f, STAND - 0.11 * math.sin(math.pi * clamp01(u * 1.15)) - 0.0)
        d["pelvis_rot"] = (0.0, lean * 0.6, 0.0)
        d["torso"] = (lean * 0.7, 0.0, 0.0)
        d["headlook"] = (-26 * (1 - smooth(u / 0.7)) - 6, 0.0, 0.0)
        d["elbow_L"] = d["elbow_R"] = 14.0
        # feet (refs: a mantle - one knee up and the foot set on the ledge, push up, the other foot steps through, stand):
        # the left foot is set on the ledge 0.3 m past the corner and stays there; the right comes up the wall and steps on
        # 0.52 m past it, which is where it stands at the end; last, the left steps through to stand beside it. A foot on the
        # ledge never slides: its place is fixed on the ledge, so it moves back past him exactly as he moves forward.
        lf = smooth((u - u_l) / 0.20)
        rt = smooth((u - u_r) / r_len)
        step = smooth((u - u_s) / (1.0 - u_s))
        heel = smooth((u - (u_s - 0.14)) / 0.14) * (1.0 - step)     # the trailing heel peels up before it steps (a toe-off)
        wall_l = (SPAN, cf - 0.12, 0.10 + 0.10 * smooth(u / 0.1), -6.0, 7.0, 0.0)
        wall_r = (-SPAN, cf - 0.14, 0.04 + 0.5 * smooth((u - 0.2) / 0.25), -10.0, -7.0, 0.0)
        ledge_z = max(cz, 0.0)
        idle_l, idle_r = idle0()["foot_L"], idle0()["foot_R"]
        on_l = (SPAN, cf + 0.30, ledge_z + 0.002, -38.0 * heel, 7.0, 0.0)
        on_l = lerp(on_l, idle_l, step)
        on_l = (on_l[0], on_l[1], on_l[2] + 0.08 * math.sin(math.pi * step), on_l[3] - 25.0 * math.sin(math.pi * step), on_l[4], on_l[5])
        on_r = (-SPAN, cf + 0.52, ledge_z + 0.002, 0.0, -7.0, 0.0)
        rise_r = 0.10 * math.sin(math.pi * clamp01((u - u_r) / r_len)) * (1 - rt)      # lifted clear of the corner
        d["foot_L"] = lerp(wall_l, on_l, lf)
        wr = lerp(wall_r, on_r, rt)
        d["foot_R"] = (wr[0], wr[1], wr[2] + rise_r, wr[3], wr[4], wr[5])
        d["knee_L"] = (0.1, -1.0, 0.8 * (1 - smooth((u - 0.6) / 0.3)))
        d["knee_R"] = (-0.1, -1.0, 0.5 * (1 - smooth((u - 0.8) / 0.2)))
        # and the body comes to rest exactly in the idle's first pose, so the blend into it moves nothing
        settle = smooth((u - 0.82) / 0.18)
        if settle > 0:
            for ch in ("pelvis", "pelvis_rot", "torso", "headlook", "elbow_L", "elbow_R", "arm_L", "arm_R", "wrist_L", "wrist_R",
                       "curl_L", "curl_R", "fingers_L", "fingers_R", "spread_L", "spread_R", "thumb_L", "thumb_R",
                       "breathe", "eyes"):
                d[ch] = lerp(d.get(ch, DEFAULT[ch]), idle0()[ch], settle)
        if hanging:
            # hanging from the edge at first: arms straight, the body long under them, the feet scrabbling at the wall in turn
            hang = 1.0 - smooth(u / 0.4)
            scrabble = math.sin(2 * math.pi * u / 0.22) * smooth(u / 0.06) * hang
            for side, sgn, kick in (("L", 1.0, max(scrabble, 0.0)), ("R", -1.0, max(-scrabble, 0.0))):
                dangle = (SPAN * sgn, BALL + 0.02 + 0.20 * kick, 0.02 + 0.28 * kick, -35.0 + 30.0 * kick, 7.0 * sgn, 0.0)
                d[f"foot_{side}"] = lerp(d[f"foot_{side}"], dangle, hang)
                d[f"knee_{side}"] = lerp(d[f"knee_{side}"], (0.08 * sgn, -1.0, 0.6 * kick), hang)
            d["elbow_L"] = d["elbow_R"] = 4.0 + 10.0 * (1 - hang)
            d["headlook"] = (-30.0 * hang + d["headlook"][0] * (1 - hang), 0.0, 0.0)
        return d

    return fn, ledge


for cm in (60, 90, 120, 150, 180, 200):
    fn, ledge_state = climb(cm / 100.0, CORNER_F, False)
    CLIPS.append((f"ClimbUp_{cm}", 1.0, False, fn))
    CLIPS[-1] += (ledge_state,)
for cm in (150, 200, 250, 300):
    fn, ledge_state = climb(cm / 100.0, GRAB_F, True)
    CLIPS.append((f"PullUp_{cm}", 1.0, False, fn, ledge_state))


@clip("Wake", 4.0)
def wake(t):
    # face down in the pool: the head turned to one side
    lying = dict(LYING)
    k = Keys()
    k.many(0.0, **lying)
    k.many(0.9, **{**lying, "breathe": -1.5, "headlook": (-20.0, 50.0, 0.0), "curl_R": 0.6})
    # the head comes up and round, a hand pressed under the chest
    k.many(1.5, **{**lying, "headlook": (-34.0, 10.0, 0.0), "torso": (-10, 0, 0), "pelvis": (0, 0, 0.19),
                   "hand_L": (0.2, 0.42, 0.04, 0, 0), "handw_L": 1.0, "wrist_L": (-70, 0), "hand_R": (-0.25, 0.30, 0.04, 0, 0), "handw_R": 1.0, "wrist_R": (-70, 0)})
    # up onto hands and knees
    fours = all_fours()
    k.many(2.2, **{**fours, "pelvis": (0, 0, 0.50), "pelvis_rot": (0, 76, 0), "headlook": (-26, 22, 0), "breathe": 2.0})
    k.many(2.55, **{**fours, "headlook": (-18, -18, 0), "breathe": 2.0})
    # one foot forward, a hand on the knee, then up
    k.many(3.05, pelvis=(0.0, 0.1, 0.80), pelvis_rot=(0, 28, 0), torso=(20, 0, 0), headlook=(-10, 0, 0), breathe=1.6, handw_L=0.7, handw_R=0.0,
           hand_L=(0.2, 0.3, 0.55, 0, 0), arm_R=(40, -45, 0), elbow_R=40.0, wrist_L=(0, 0), curl_L=0.3,
           foot_L=(SPAN + 0.03, BALL + 0.38, 0.0, 0, 10, 0), foot_R=(-SPAN, BALL - 0.30, 0.04, -50.0, -7, 0), knee_L=(0.1, -1, 0.5), knee_R=(-0.05, -1, -0.5))
    k.many(3.55, pelvis=(0.0, 0.04, 0.93), pelvis_rot=(0, 8, 0), torso=(8, 0, 0), headlook=(-6, 0, 0), breathe=1.4, handw_L=0.0, handw_R=0.0,
           foot_L=(SPAN, BALL + 0.18, 0.0, 0, 7, 0), foot_R=(-SPAN, BALL - 0.06, 0.0, 0, -7, 0), arm_L=(8, -36, 0), arm_R=(8, -36, 0))
    k.many(4.0, pelvis=(0.0, 0.0, STAND), pelvis_rot=(0, 0, 0), torso=(1.5, 0, 0), headlook=(-2, 0, 0), breathe=0.5, **STAND_FEET)
    d = k.prepare().at(t)
    for side in "LR":                                   # keys without a target keep the last: drop IK where its weight is 0
        if d.get(f"handw_{side}", 0.0) < 0.01:
            d[f"hand_{side}"] = None
    return d


# ====================================================================== the other idles
# The game plays one of the three idles at random each time the last one ends (character.rs). Each starts and ends in the
# first pose of Idle, so they follow one another without a blend showing. Offsets from that pose are eased bumps, zero at
# both ends; the breathing runs a whole number of breaths.
def idle_from_rest(t, seconds, breaths):
    d = dict(idle0())
    b = math.sin(2 * math.pi * breaths * t / seconds)
    d["breathe"] = 1.6 * b
    px, pf, pz = d["pelvis"]
    d["pelvis"] = (px, pf, pz + 0.004 * b)
    return d


def add(d, ch, delta, w=1.0):
    v = d[ch]
    d[ch] = tuple(a + b * w for a, b in zip(v, delta)) if isinstance(v, tuple) else v + delta * w


@clip("IdleLook", 7.0)
def idle_look(t):
    """Looking round (refs: the eyes lead, the head follows, the chest last; the weight goes onto the leg on the side he
    turns to). He shifts onto his left leg and looks back over his left shoulder, holds, glances the other way, and comes
    back to the front. The right hand's thumb rubs along the fingers while he looks."""
    d = idle_from_rest(t, 7.0, 2)
    left = bump_in(t, 0.6, 3.1, 0.7)                  # looking back over the left shoulder
    right = bump_in(t, 3.5, 5.2, 0.5)                 # a glance to the right
    lean = bump_in(t, 0.4, 3.4, 0.9) - 0.5 * right     # the weight onto the left leg, then partly back
    eyes = bump_in(t, 0.45, 3.0, 0.35) - bump_in(t, 3.35, 5.1, 0.3)
    add(d, "eyes", (28.0 * eyes, 0.0))
    add(d, "headlook", (-4.0, 52.0, 3.0), left)
    add(d, "headlook", (2.0, -38.0, -2.0), right)
    add(d, "torso", (0.0, 16.0, 1.0), left)
    add(d, "torso", (0.0, -10.0, 0.0), right)
    add(d, "pelvis_rot", (6.0, 0.0, 3.0), lean)
    add(d, "pelvis", (0.03, 0.0, -0.004), lean)
    add(d, "arm_L", (-6.0, 2.0, 0.0), left)
    add(d, "elbow_R", 8.0, left)
    add(d, "knee_R", (0.0, 0.0, 0.25), lean)          # the free knee softens
    rub = bump_in(t, 1.2, 2.8, 0.3)
    add(d, "thumb_R", 0.35 + 0.15 * math.sin(2 * math.pi * t / 0.55), rub)
    add(d, "curl_R", 0.12, rub)
    return d


@clip("IdleHands", 8.0)
def idle_hands(t):
    """A long breath out, then he looks at his hands (refs: a sigh drops the shoulders and the head on the out-breath; a
    person checking their hands brings the forearms up and flexes the fingers). He sighs, raises both forearms, opens his
    hands wide and closes them twice into loose fists, turns them a little, and lets the arms fall back."""
    d = idle_from_rest(t, 8.0, 2)
    sigh_in = bump_in(t, 0.2, 1.0, 0.6)
    sigh_out = bump_in(t, 1.1, 2.0, 0.6)
    d["breathe"] += 2.2 * sigh_in - 1.4 * sigh_out
    add(d, "headlook", (8.0, 0.0, 0.0), sigh_out)
    add(d, "torso", (3.0, 0.0, 0.0), sigh_out)
    up = bump_in(t, 2.2, 6.6, 0.55)                    # the forearms up in front of him
    add(d, "headlook", (20.0, -4.0, 0.0), up)
    add(d, "eyes", (0.0, -12.0), up)
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        add(d, f"arm_{side}", (22.0, 18.0, 0.0), up)
        add(d, f"elbow_{side}", 72.0, up)
        add(d, f"wrist_{side}", (-12.0, 0.0), up)
        # flexing: open wide, a loose fist, open, a fist, relax (the right hand a beat behind the left)
        lag = 0.0 if side == "L" else 0.12
        u = t - lag
        open1 = bump_in(u, 3.0, 3.55, 0.22)
        fist1 = bump_in(u, 3.75, 4.3, 0.22)
        open2 = bump_in(u, 4.5, 5.0, 0.22)
        fist2 = bump_in(u, 5.2, 5.8, 0.25)
        add(d, f"curl_{side}", -0.4 * (open1 + open2) + 0.55 * (fist1 + fist2))
        add(d, f"spread_{side}", 0.8 * (open1 + open2) - 0.1 * (fist1 + fist2))
        add(d, f"thumb_{side}", -0.2 * (open1 + open2) + 0.55 * (fist1 + fist2))
        d[f"fingers_{side}"] = tuple(f + 0.08 * (open1 + open2) * (i - 1.5) * -0.5 for i, f in enumerate(d[f"fingers_{side}"]))
    return d


# ====================================================================== the hands in each clip
# What each clip's hands do (refs: hands planted to take weight spread flat; hands thrown out for balance open and splay;
# a hand at rest hangs half-curled, the outer fingers more; effort closes them, a collapse leaves them limp). Applied on top
# of the clip's own pose; the climbs and the walk, run and idles set theirs themselves.
def _mix(a, b, t):
    return lerp(a, b, clamp01(t))


RELAXED = dict(curl=0.32, fingers=(-0.04, 0.0, 0.05, 0.12), spread=0.0, thumb=0.22)
FLAT = dict(curl=-0.05, fingers=(0.0, 0.0, 0.0, 0.02), spread=0.45, thumb=0.08)      # pressed on the ground
SPLAY = dict(curl=0.06, fingers=(-0.04, 0.0, 0.03, 0.08), spread=0.7, thumb=0.05)      # thrown out for balance
REACHING = dict(curl=0.12, fingers=(-0.06, -0.02, 0.02, 0.06), spread=0.4, thumb=0.1)
LIMP = dict(curl=0.45, fingers=(0.0, 0.05, 0.1, 0.15), spread=0.05, thumb=0.35)


def hand_mix(a, b, t):
    t = clamp01(t)
    return {k: lerp(a[k], b[k], t) for k in a}


def set_hand(d, side, h):
    for k, v in h.items():
        d[f"{k}_{side}"] = v


def planted(d, side):
    """How firmly a hand is on the ground: by its IK weight and how low its target is."""
    target = d.get(f"hand_{side}")
    w = d.get(f"handw_{side}", 0.0)
    if target is None or w < 0.01:
        return 0.0
    return w * (1.0 - smooth((target[2] - 0.03) / 0.10))


def hands_on_ground(d, t):
    for side in "LR":
        set_hand(d, side, hand_mix(RELAXED, FLAT, planted(d, side)))
    return d


def bump_in(t, a, b, ease):
    return smooth((t - a) / ease) * (1 - smooth((t - b) / ease))


def hands_skid(d, t):
    out = bump_in(t, 0.02, 0.2, 0.08)                   # flung out for balance as he brakes
    for side in "LR":
        set_hand(d, side, hand_mix(RELAXED, SPLAY, out))
    return d


def hands_fall(d, t):
    w = 2 * math.pi * t / 1.2
    for side, ph in (("L", 0.0), ("R", 1.7)):
        h = dict(SPLAY)
        h["curl"] = 0.06 + 0.06 * math.sin(w + ph)
        h["fingers"] = tuple(0.05 * math.sin(w * 2 + ph + i * 0.7) for i in range(4))
        set_hand(d, side, h)
    return d


def hands_jump(d, t):
    # open and reaching as he pushes off and rises, easing to relaxed as he comes down to land
    for side in "LR":
        set_hand(d, side, hand_mix(REACHING, RELAXED, smooth((t - 0.45) / 0.45)))
    return d


def hands_land(d, t):
    out = bump_in(t, 0.0, 0.14, 0.08)
    for side in "LR":
        set_hand(d, side, hand_mix(RELAXED, SPLAY, 0.7 * out))
    return d


def hands_hard_land(d, t):
    set_hand(d, "R", hand_mix(hand_mix(RELAXED, SPLAY, bump_in(t, 0.0, 0.1, 0.05)), FLAT, planted(d, "R")))
    set_hand(d, "L", hand_mix(RELAXED, SPLAY, bump_in(t, 0.02, 0.3, 0.1)))
    return d


def hands_hit(d, t):
    # a reflexive splay as the legs go, a brace as he pitches forward, then limp
    for side in "LR":
        h = hand_mix(RELAXED, SPLAY, bump_in(t, 0.0, 0.18, 0.08))
        h = hand_mix(h, FLAT, 0.6 * bump_in(t, 0.3, 0.55, 0.12))
        set_hand(d, side, hand_mix(h, LIMP, smooth((t - 0.55) / 0.3)))
    return d


def hands_trip(d, t):
    out = bump_in(t, 0.05, 0.4, 0.1)                    # thrown out as he goes
    for side in "LR":
        h = hand_mix(RELAXED, SPLAY, out)
        set_hand(d, side, hand_mix(h, FLAT, planted(d, side)))
    return d


def hands_wake(d, t):
    # limp while he lies there; the fingers stir (1.0 s), then flat and spread as they push him up, relaxed when he stands
    stir = bump_in(t, 0.7, 1.2, 0.2)
    for side in "LR":
        h = hand_mix(LIMP, RELAXED, smooth((t - 0.9) / 0.6))
        h["fingers"] = tuple(f - 0.15 * stir * math.sin(math.pi * clamp01((t - 0.7 - 0.06 * i) / 0.45)) for i, f in enumerate(h["fingers"]))
        set_hand(d, side, hand_mix(h, FLAT, planted(d, side)))
    return d


HAND_PASS = {"Skid": hands_skid, "ProneDown": hands_on_ground, "StandUp": hands_on_ground, "Bump": hands_on_ground,
             "Crawl": hands_on_ground, "CrawlIdle": hands_on_ground, "Fall": hands_fall, "JumpStand": hands_jump,
             "JumpWalk": hands_jump, "JumpLong": hands_jump, "JumpLong2": hands_jump, "JumpLong3": hands_jump, "Land": hands_land, "HardLand": hands_hard_land, "Hit": hands_hit, "Trip": hands_trip,
             "Wake": hands_wake}


def with_hands(name, fn):
    pass_ = HAND_PASS[name]

    def posed(t):
        return pass_(dict(fn(t)), t)

    return posed


CLIPS[:] = [(c[0], c[1], c[2], with_hands(c[0], c[3])) + tuple(c[4:]) if c[0] in HAND_PASS else c for c in CLIPS]


# ====================================================================== baking
# Overlapping action: the head, the arms and the fingers follow the body a moment late, which is most of what makes a pose
# sequence read as flesh rather than a mechanism. channel -> seconds late.
LAG = {"headlook": 0.07, "torso": 0.03, "eyes": 0.1, "arm_L": 0.05, "arm_R": 0.05, "elbow_L": 0.07, "elbow_R": 0.07,
       "wrist_L": 0.09, "wrist_R": 0.09, "curl_L": 0.1, "curl_R": 0.1,
       "fingers_L": 0.12, "fingers_R": 0.12, "thumb_L": 0.1, "thumb_R": 0.1, "spread_L": 0.1, "spread_R": 0.1}
# clips whose body is on or near the ground: nothing of him may go through it
GROUNDED = {"Wake", "ProneDown", "StandUp", "Bump", "Crawl", "CrawlIdle", "HardLand", "Hit", "Trip"}


def layered(fn, seconds, loop, t):
    """fn(t) with the lagging channels taken from earlier in the clip."""
    pose = dict(fn(t))
    for channel, delay in LAG.items():
        if channel not in pose:
            continue
        before = t - delay
        before = before % seconds if loop else max(before, 0.0)
        pose[channel] = fn(before).get(channel, pose[channel])
    return pose


def lowest_point():
    """The lowest world z of his evaluated meshes."""
    import numpy as np

    graph = bpy.context.evaluated_depsgraph_get()
    low = 1e9
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_render or obj.parent != rig:
            continue
        ev = obj.evaluated_get(graph)
        mesh = ev.to_mesh()
        n = len(mesh.vertices)
        if n:
            co = np.empty(n * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            m = np.array(ev.matrix_world)
            z = co @ m[2, :3] + m[2, 3]
            low = min(low, float(z.min()))
        ev.to_mesh_clear()
    return low


DIAG = os.environ.get("PLAYER_DIAG", "")
DIAG_ROWS = {}


def diag_row(name, t):
    """Records the evaluated legs: each ball of foot in character space (x left, f forward, z up) and each knee's bend."""
    row = {"t": t}
    for side in "LR":
        toe = rig.matrix_world @ rig.pose.bones[f"toe.{side}"].matrix.translation
        th, sh = rig.pose.bones[f"thigh.{side}"], rig.pose.bones[f"shin.{side}"]
        bend = math.degrees((th.tail - th.head).angle(sh.tail - sh.head))
        foot = rig.pose.bones[f"foot.{side}"].matrix.translation
        target = rig.pose.bones[f"foot_ik.{side}"].matrix.translation
        row[side] = (toe.x, -toe.y, toe.z, bend, (foot - target).length)
        row["knee" + side] = rig.matrix_world @ sh.head
        row["ankle" + side] = rig.matrix_world @ foot
    DIAG_ROWS.setdefault(name, []).append(row)


def diag_report():
    for name, rows in DIAG_ROWS.items():
        print(f"DIAG {name}: {len(rows)} frames")
        for side in "LR":
            knee = [r[side][3] for r in rows]
            jerk = [abs(knee[i + 1] - 2 * knee[i] + knee[i - 1]) for i in range(1, len(knee) - 1)]
            worst = max(range(len(jerk)), key=lambda i: jerk[i]) + 1 if jerk else 0
            ground = [(i, r) for i, r in enumerate(rows) if r[side][2] < 0.05]
            slide = []
            for (i, a), (j, b) in zip(ground, ground[1:]):
                if j == i + 1:
                    slide.append((b[side][1] - a[side][1]) * FPS)
            miss = max(r[side][4] for r in rows)
            def worst_accel(key):
                pts = [r[key + side] for r in rows]
                acc = [((pts[i + 1] - 2 * pts[i] + pts[i - 1]) * FPS * FPS).length for i in range(1, len(pts) - 1)]
                acc.sort()
                return f"{acc[-1]:.0f} (median {acc[len(acc) // 2]:.0f})"
            print(f"DIAG   {side}: knee path accel max {worst_accel('knee')}, ankle {worst_accel('ankle')} m/s2")
            print(f"DIAG   {side}: knee {min(knee):.0f}..{max(knee):.0f} deg, worst knee jerk {max(jerk):.1f} deg at frame {worst}, IK miss {miss * 100:.1f} cm; "
                  f"planted frames {len(ground)}, foot speed while planted {min(slide, default=0):.2f}..{max(slide, default=0):.2f} m/s")
        if DIAG == "all":
            for i, r in enumerate(rows):
                print("DIAGROW", name, i, " ".join(f"{v:.3f}" for side in "LR" for v in r[side]))


MIN_KNEE = 10.5     # degrees: a planted leg never asks to be straighter (the hips come down instead); limb_lib eases any
                    # leg onto 9 degrees, so standing legs are left as they are and only the singular moments are rounded


def leg_lengths():
    bones = rig.data.bones
    return {side: bones[f"thigh.{side}"].length + bones[f"shin.{side}"].length for side in "LR"}


LEGS = leg_lengths()
REACH = limb_lib.reach_from_bend(MIN_KNEE, rig.data.bones["thigh.L"].length, rig.data.bones["shin.L"].length) / LEGS["L"]


def reach_drop():
    """How far the hips must come down for both feet to be within reach (0 if they are)."""
    drop = 0.0
    for side in "LR":
        hip = rig.matrix_world @ rig.pose.bones[f"thigh.{side}"].head
        ankle = rig.matrix_world @ rig.pose.bones[f"foot_ik.{side}"].head
        dx, dy, dz = hip - ankle
        span = (REACH * LEGS[side]) ** 2 - dx * dx - dy * dy
        need = dz - math.sqrt(span) if span > 0 else 0.3
        drop = max(drop, min(need, 0.3))
    return drop


def smooth_drops(drops, loop):
    """A moving maximum, then a moving average, so the hips settle rather than jolt."""
    n = len(drops)

    def at(i):
        return drops[i % (n - 1)] if loop else drops[min(max(i, 0), n - 1)]

    peak = [max(at(i + k) for k in range(-5, 6)) for i in range(n)]
    pk = (lambda i: peak[i % (n - 1)]) if loop else (lambda i: peak[min(max(i, 0), n - 1)])
    # a bell (binomial) average rather than a box: the hips ease in and out of the drop instead of changing speed at once
    w = [math.comb(10, k) for k in range(11)]
    return [sum(wk * pk(i + k - 5) for k, wk in enumerate(w)) / sum(w) for i in range(n)]


# The legs are posed by limb_lib, not by the rig's IK constraints: solved exactly, their bends rounded over each clip so a
# knee never snaps near straight, and every clip checked (LIMBCHECK lines; problems are listed at the end).
LIMBS = limb_lib.LimbRig(rig, {**{f"leg.{s}": (f"thigh.{s}", f"shin.{s}", (f"shin.{s}", "IK")) for s in "LR"},
                               **{f"arm.{s}": (f"upperarm.{s}", f"forearm.{s}", (f"forearm.{s}", "IK")) for s in "LR"}})
LIMBS.switch_off_ik()
for _s in "LR":
    LIMBS.calibrate(f"leg.{_s}", rig.data.bones[f"shin.{_s}"].head_local + V((0.0, -1.0, 0.0)))
    LIMBS.calibrate(f"arm.{_s}", rig.data.bones[f"elbow_pole.{_s}"].head_local)
LIMB_PROBLEMS = {}


def pose_legs(bends=None):
    """Solves and poses both legs on the evaluated pose (bends: {side: degrees} to impose). Returns {side: (bend, moved)},
    moved being how far the ankle lands from its target."""
    out = {}
    for side in "LR":
        root, end, pole = LIMBS.points(f"leg.{side}")
        joint, reached, bend, normal = limb_lib.solve(root, end, pole, LIMBS.limbs[f"leg.{side}"]["l1"], LIMBS.limbs[f"leg.{side}"]["l2"],
                                                      None if bends is None else bends[side])
        LIMBS.pose(f"leg.{side}", root, joint, reached, normal * LIMBS.limbs[f"leg.{side}"]["x_sign"])
        out[side] = (bend, (reached - end).length)
    bpy.context.view_layer.update()
    return out


def heel_for_bend(pose, side, bend):
    """The foot (pose channel) with its heel pitched about the planted ball so the leg's hip-to-ankle distance gives `bend`
    (the pose applied and evaluated: the hip is where it stands)."""
    key = f"foot_{side}"
    fx, ff, fh, fpitch, fyaw, froll = pose.get(key, DEFAULT[key])
    hip = rig.pose.bones[f"thigh.{side}"].head.copy()
    limb = LIMBS.limbs[f"leg.{side}"]
    want = limb_lib.reach_from_bend(bend, limb["l1"], limb["l2"])

    def reach(pitch):
        return (P.foot_world(side, V((fx, -ff, 0.0)), fyaw, pitch, fh, froll) - hip).length

    pitch = limb_lib.bisect(reach, -85.0, -0.5, want)
    return (fx, ff, fh, pitch, fyaw, froll)


ARM_LIMIT_SCALE = 2.0     # arms may accelerate harder than legs (they are lighter and carry no weight)
IMPACTS = {"Land", "HardLand", "Skid", "Hit", "Trip"}   # clips that start with a jolt: checked against limb_lib.LIMIT_IMPACT
FOOT_LAM = {"Walk": 90.0, "Run": 90.0}   # how strongly a foot's path off the ground is rounded (limb_lib.smooth_path)
FOOT_LAM_DEFAULT = 40.0


def smooth_feet(name, poses, loop):
    """Rounds each foot's path where it is off the ground (pinned where it stands: height 0), so it never stops and
    reverses within a frame or two: forward and sideways position, height and pitch."""
    for side in "LR":
        key = f"foot_{side}"
        feet = [p.get(key, DEFAULT[key]) for p in poses]
        pinned = [abs(ft[2]) < 1e-5 for ft in feet]
        if all(pinned):
            continue
        before = limb_lib.peak_accel([ft[1] for ft in feet], loop)
        chans = list(zip(*feet))
        out = [list(c) for c in chans]
        for c in (0, 1, 2):
            out[c] = limb_lib.smooth_path(list(chans[c]), pinned, FOOT_LAM.get(name, FOOT_LAM_DEFAULT), loop)
        out[2] = [max(h, 0.0) for h in out[2]]
        # pitch turns about the planted ball or heel, so it may be rounded everywhere (pinned only where it is held level)
        out[3] = limb_lib.smooth_path(list(chans[3]), [False] * len(feet), FOOT_LAM.get(name, FOOT_LAM_DEFAULT) * 0.25, loop)
        for p, *vals in zip(poses, *out):
            p[key] = tuple(vals)
        if DIAG:
            print(f"DIAG {name} foot {side}: forward path accel {before * FPS * FPS:.0f} -> "
                  f"{limb_lib.peak_accel(out[1], loop) * FPS * FPS:.0f} m/s2")


def fk_bend(label):
    """The bend (degrees) of a limb as the pose has it now."""
    limb = LIMBS.limbs[label]
    up, lo = rig.pose.bones[limb["upper"]], rig.pose.bones[limb["lower"]]
    return math.degrees((up.tail - up.head).angle(lo.tail - lo.head))


HAND_FLAT = {"L": None, "R": None}   # (weight, pitch down, yaw out) degrees: a hand laid palm-down, fingers forward, whatever the forearm's roll
_HAND_FRAME = {}


def lay_hand_flat(side, weight, pitch, yaw):
    """Turns the hand bone so its palm faces down and its fingers point forward (pitched down by `pitch`, turned out by
    `yaw`), by `weight` against the arm's own forward pose. The forearm's roll comes from the elbow's bend plane, so with
    the wrist bent back to lay the hand flat the plain pose points the fingers sideways."""
    pb = rig.pose.bones[f"hand.{side}"]
    sgn = 1.0 if side == "L" else -1.0
    if side not in _HAND_FRAME:                      # the bone's palm axis, measured once on the rest pose (palm to the thigh)
        rest = pb.bone.matrix_local.to_3x3()
        yb = Vector((0, 1, 0))
        inward = rest.transposed() @ Vector((-sgn, 0, 0))
        nb = (inward - yb * inward.dot(yb)).normalized()
        _HAND_FRAME[side] = (yb, nb, yb.cross(nb))
    yb, nb, cb = _HAND_FRAME[side]
    p, yw = math.radians(pitch), math.radians(yaw)
    f = Vector((math.sin(yw) * math.cos(p) * sgn * -1.0, -math.cos(yw) * math.cos(p), -math.sin(p)))
    down = Vector((0, 0, -1))
    nw = (down - f * down.dot(f)).normalized()
    B = Matrix((yb, nb, cb)).transposed()
    W = Matrix((f, nw, f.cross(nw))).transposed()
    target = W @ B.transposed()
    cur = pb.matrix.to_3x3()
    q = cur.to_quaternion().slerp(target.to_quaternion(), weight)
    limb_lib.set_pose_matrix(pb, q.to_matrix(), pb.head.copy())


def pose_arms(bends=None):
    """Solves the arms that hold a hand target (weight above 0) and poses them by their weight; the others are left as their
    channels pose them. Returns {side: (bend, moved, weight)}: the bend the arm has (solved, or as posed when free), how far
    the hand lands from its target, and the weight."""
    out = {}
    for side in "LR":
        label = f"arm.{side}"
        w = ARM_W[side]
        if w <= 1e-4:
            out[side] = (fk_bend(label), 0.0, 0.0, False)
            continue
        limb = LIMBS.limbs[label]
        root, end, pole = LIMBS.points(label)
        # a hand target below the shoulder and beyond the arm's reach lets go smoothly instead of locking the arm straight
        # down towards it (a hand cannot hold what it cannot reach): fully held up to 95% of the reach, gone by 160%. (A
        # target above is a ledge he is reaching up for: the arm stays on it.)
        reach = limb["l1"] + limb["l2"]
        if end.z < root.z:
            w = w * (1.0 - limb_lib.smoothstep(((end - root).length / reach - 0.95) / 0.65))
        if w <= 1e-4:
            out[side] = (fk_bend(label), 0.0, 0.0, False)
            continue
        joint, reached, bend, normal = limb_lib.solve(root, end, pole, limb["l1"], limb["l2"], None if bends is None else bends[side])
        LIMBS.pose_blend(label, root, joint, reached, normal, w)
        out[side] = (bend, (reached - end).length, w, (end - root).length <= reach)
    bpy.context.view_layer.update()
    for side in "LR":
        flat = HAND_FLAT[side]
        if flat is not None and ARM_W[side] > 1e-4:
            lay_hand_flat(side, flat[0] * ARM_W[side], flat[1], flat[2])
    bpy.context.view_layer.update()
    return out


def shoulder_rhythm(upper, loop):
    """The collarbone's share of an arm's lift: as the arm rises past about 30 degrees from hanging, the shoulder rises with it
    (about a third of the arm's elevation, the scapulohumeral rhythm), and as it reaches forward the shoulder rolls forward.
    upper: per frame, the upper arm's direction (armature space, a unit vector, hanging = (0, 0, -1), forward = -y).
    Returns per frame (protract, lift) degrees, smoothed over time so the shoulder never snaps."""
    raw = []
    for v in upper:
        elev = math.degrees(math.acos(min(max(-v.z, -1.0), 1.0)))
        fwd = max(-v.y, 0.0)
        lift = min(0.33 * max(elev - 30.0, 0.0), 26.0)
        prot = 13.0 * fwd * limb_lib.smoothstep(elev / 70.0)
        raw.append((prot, lift))
    sm = [limb_lib._gauss([r[i] for r in raw], 2.5, loop) for i in range(2)]
    return list(zip(*sm))


WRIST_SIGN = {}       # which way a wrist flex turns the hand in the forearm's swing plane (measured once, per side)


def hand_follow_through(forearm, loop, tau=0.055, gain=0.8, limit=22.0):
    """The hand drags behind the forearm and overshoots a little when it stops: its deflection is how far the forearm's
    swing angle (forward from hanging) is from a lagged copy of itself (a one-pole lowpass of time constant tau seconds,
    run twice round a loop so it has settled). Returns per frame the deflection in degrees, to turn into wrist flex."""
    ang = [math.degrees(math.atan2(-v.y, -v.z)) for v in forearm]
    n = len(ang)
    m = n - 1 if loop else n
    a = math.exp(-1.0 / (tau * FPS))
    lp, state = [0.0] * m, ang[0]
    for lap in range(2 if loop else 1):
        for i in range(m):
            state = a * state + (1 - a) * ang[i]
            lp[i] = state
    out = [max(-limit, min(limit, gain * (lp[i] - ang[i]))) for i in range(m)]
    if loop:
        out.append(out[0])
    return out


def smooth_arms(rows, weights, loop, target):
    """Where an arm lets go of (or takes up) a hand target, its two bones are smoothed over time, as little as it takes to be
    clean; frames that hold a target keep their pose exactly, so a hand on a ledge stays on it."""
    for side in "LR":
        w = weights[side]
        if not any(0.01 < x < 0.99 for x in w):
            continue
        # a held hand keeps its place firmly but not to the millimetre: a few centimetres of give, in a quick pull, are not seen
        firm = [150.0 if x >= 0.99 else (20.0 if x <= 0.01 else 1.0) for x in w]
        for bone in (f"upperarm.{side}", f"forearm.{side}"):
            quats = [Quaternion(r["bones"][bone][1]) for r in rows]
            new = limb_lib.smooth_quats(quats, firm, loop, target)
            for r, q in zip(rows, new):
                r["bones"][bone] = (r["bones"][bone][0], tuple(q))


def sample(clip_entry):
    name, seconds, loop, fn = clip_entry[:4]
    ledge_state = clip_entry[4] if len(clip_entry) > 4 else None
    frames = round(seconds * FPS) + 1
    poses, drops = [], []
    for f in range(frames):                              # pass 0: the poses as authored
        t = f / FPS
        if loop and f == frames - 1:
            t = 0.0
        poses.append(layered(fn, seconds, loop, t))
    smooth_feet(name, poses, loop)
    for pose in poses:                                   # pass 1: how far each must drop for the feet to be in reach
        apply_pose(pose)
        bpy.context.view_layer.update()
        drops.append(reach_drop())
    if DIAG:
        print(f"DIAG {name}: reach drop max {max(drops) * 100:.1f} cm", " ".join(f"{x * 100:.0f}" for x in drops))
    drops = smooth_drops(drops, loop)
    raw = {s: [] for s in "LR"}
    arm_raw, arm_w = {s: [] for s in "LR"}, {s: [] for s in "LR"}
    arm_dir, fore_dir = {s: [] for s in "LR"}, {s: [] for s in "LR"}
    for f, (pose, drop) in enumerate(zip(poses, drops)):     # pass 2: the hips settled, the legs solved as asked
        if drop > 1e-4:
            px, pf, pz = pose.get("pelvis", DEFAULT["pelvis"])
            pose["pelvis"] = (px, pf, pz - drop)
        apply_pose(pose)
        bpy.context.view_layer.update()
        got = pose_legs()
        if name in GROUNDED:
            low = lowest_point()
            if low < -0.004:                             # through the floor: lift the pelvis out of it
                px, pf, pz = pose.get("pelvis", DEFAULT["pelvis"])
                pose["pelvis"] = (px, pf, pz - low)
                apply_pose(pose)
                bpy.context.view_layer.update()
                got = pose_legs()
        for s in "LR":
            raw[s].append(got[s][0])
        gotarm = pose_arms()
        for s in "LR":
            up, lo = rig.pose.bones[f"upperarm.{s}"], rig.pose.bones[f"forearm.{s}"]
            arm_dir[s].append((rig.matrix_world.to_3x3() @ (up.tail - up.head)).normalized())
            fore_dir[s].append((rig.matrix_world.to_3x3() @ (lo.tail - lo.head)).normalized())
        if DIAG == "armrows" and f % 4 == 0:
            r, e, _pl = LIMBS.points("arm.L")
            print(f"ARMROW {name} {f} w={ARM_W['L']:.2f} moved={gotarm['L'][1] * 100:.1f}cm dist={(e - r).length:.3f} reach={LIMBS.limbs['arm.L']['l1'] + LIMBS.limbs['arm.L']['l2']:.3f} bend={gotarm['L'][0]:.0f}")
        for s in "LR":
            arm_raw[s].append(gotarm[s][0])
            arm_w[s].append(gotarm[s][2])
    # a foot on its ball with the heel up is free: its knee is rounded like the rest, and its heel then turns to match
    # (standing legs only: a kneeling leg's heel cannot take up its bend)
    heel_up = {s: [abs(p.get(f"foot_{s}", DEFAULT[f"foot_{s}"])[2]) < 1e-5 and p.get(f"foot_{s}", DEFAULT[f"foot_{s}"])[3] < -3.0
                   and b < 60.0 for p, b in zip(poses, raw[s])] for s in "LR"}
    bends = {s: limb_lib.condition_bends(raw[s], loop, LIMBS.limbs[f"leg.{s}"]["l1"], LIMBS.limbs[f"leg.{s}"]["l2"], free=heel_up[s],
                                       budget=[0.002 if abs(p.get(f"foot_{s}", DEFAULT[f"foot_{s}"])[2]) < 1e-5 else 0.012 for p in poses])
             for s in "LR"}
    for f, pose in enumerate(poses):                     # pass 2b: those heels turned so the knees take their new bends
        if not (heel_up["L"][f] or heel_up["R"][f]):
            continue
        apply_pose(pose)
        bpy.context.view_layer.update()
        for s in "LR":
            if heel_up[s][f]:
                pose[f"foot_{s}"] = heel_for_bend(pose, s, bends[s][f])
    rows, ledges, moved = [], [], {s: [] for s in "LR"}
    moved_arm = {s: [] for s in "LR"}
    # the shoulders follow the arms' lift and reach; the hands trail the forearms (not where a hand is holding a target)
    shoulders = {s: shoulder_rhythm(arm_dir[s], loop) for s in "LR"}
    drag = {s: hand_follow_through(fore_dir[s], loop) for s in "LR"}
    for s in "LR":
        for f, pose in enumerate(poses):
            pose[f"clav_{s}"] = shoulders[s][f]
            free = 1.0 - arm_w[s][f]                       # a hand that holds something is not let swing
            flex, dev = pose.get(f"wrist_{s}", DEFAULT[f"wrist_{s}"])
            pose[f"wrist_{s}"] = (flex + WRIST_SIGN.get(s, 1.0) * drag[s][f] * free, dev)
    # the arms solved again with the shoulders moved, then the elbows rounded where an arm is nearly straight (as the knee is)
    arm_raw, arm_w = {s: [] for s in "LR"}, {s: [] for s in "LR"}
    for pose in poses:
        apply_pose(pose)
        bpy.context.view_layer.update()
        gotarm = pose_arms()
        for s in "LR":
            arm_raw[s].append(gotarm[s][0])
            arm_w[s].append(gotarm[s][2])
    arm_bends = {s: limb_lib.condition_bends(arm_raw[s], loop, LIMBS.limbs[f"arm.{s}"]["l1"], LIMBS.limbs[f"arm.{s}"]["l2"], floor=7.0,
                                             budget=[0.003 if w > 0.5 else 0.012 for w in arm_w[s]]) for s in "LR"}
    for f, pose in enumerate(poses):                     # pass 3: the legs with their rounded bends
        t = f / FPS
        if loop and f == frames - 1:
            t = 0.0
        fn(t)                                            # leaves the ledge state at this moment
        apply_pose(pose)
        bpy.context.view_layer.update()
        got = pose_legs({s: bends[s][f] for s in "LR"})
        gotarm = pose_arms({s: arm_bends[s][f] for s in "LR"})
        for s in "LR":
            if gotarm[s][2] > 0.99 and gotarm[s][3]:          # holding, and within reach
                moved_arm[s].append(gotarm[s][1])
        for s in "LR":
            on_ground = abs(pose.get(f"foot_{s}", DEFAULT[f"foot_{s}"])[2]) < 1e-5
            moved[s].append((got[s][1], on_ground))
        if DIAG:
            diag_row(name, t)
        if DIAG == "path":
            fk = rig.pose.bones["foot_ik.L"].head
            print(f"PATH {name} {f} y={-fk.y:.4f} z={fk.z:.4f} pitch={pose.get('foot_L', DEFAULT['foot_L'])[3]:.1f} "
                  f"h={pose.get('foot_L', DEFAULT['foot_L'])[2]:.4f} hip={rig.pose.bones['thigh.L'].head.z:.4f} bend={bends['L'][f]:.1f}")
        rows.append({
            "bones": {pb.name: (tuple(pb.location), tuple(pb.rotation_quaternion)) for pb in rig.pose.bones},
            "ik": {s: rig.pose.bones[f"forearm.{s}"].constraints["IK"].influence for s in "LR"},
        })
        ledges.append(tuple(ledge_state["corner"]) if ledge_state else None)
    if DIAG == "wake" and name == "Wake":
        for f in range(170, 190):
            r = rows[f]["bones"]
            print("WAKE", f, " ".join(f"{k}={Quaternion(r[k][1]).to_euler()}" for k in ("thigh.L", "shin.L")),
                  "knee_L", poses[f].get("knee_L"), "bend", round(bends["L"][f], 1), "raw", round(raw["L"][f], 1))
    if DIAG:
        print(f"DIAG {name}: raw knee L " + " ".join(f"{b:.0f}" for b in raw["L"]))
        print(f"DIAG {name}: new knee L " + " ".join(f"{b:.0f}" for b in bends["L"]))
    legs = [f"{b}.{s}" for b in ("thigh", "shin", "foot") for s in "LR"]
    arms = [f"{b}.{s}" for b in ("upperarm", "forearm", "clavicle") for s in "LR"]
    limit = limb_lib.limit_for(loop, len(rows), impact=name in IMPACTS)
    smooth_arms(rows, arm_w, loop, limit * ARM_LIMIT_SCALE * 0.85)
    problems = limb_lib.check_clip(name, rows, loop, bone_limit=limit, watch=legs, ends={**{f"planted ankle.{s}": ([m for m, g in moved[s] if g] or [0.0], 0.004) for s in "LR"},   # 2 mm smoothing + the floor
                                         **{f"lifted ankle.{s}": ([m for m, g in moved[s] if not g] or [0.0], 0.015) for s in "LR"}},
                                   bends={f"knee.{s}": bends[s] for s in "LR"})
    arm_problems = limb_lib.check_clip(name + " arms", rows, loop, bone_limit=limit * ARM_LIMIT_SCALE, watch=arms,
                                       ends={f"gripping hand.{s}": (moved_arm[s] or [0.0], 0.03) for s in "LR"})
    problems += arm_problems
    if problems:
        LIMB_PROBLEMS[name] = problems
    return rows, ledges


def write_action(name, rows):
    action = bpy.data.actions.new(name)
    rig.animation_data_create()
    rig.animation_data.action = action
    count = len(rows)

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

    for bone in rows[0]["bones"]:
        for i in range(3):
            curve(f'pose.bones["{bone}"].location', i, [r["bones"][bone][0][i] for r in rows])
        previous, fixed = None, []
        for r in rows:
            q = Quaternion(r["bones"][bone][1])
            if previous is not None and q.dot(previous) < 0:
                q.negate()
            previous = q
            fixed.append(q)
        for i in range(4):
            curve(f'pose.bones["{bone}"].rotation_quaternion', i, [q[i] for q in fixed])
    for s in "LR":
        curve(f'pose.bones["forearm.{s}"].constraints["IK"].influence', 0, [r["ik"][s] for r in rows])
    action.use_frame_range = True
    action.frame_start, action.frame_end = 1, count
    return action


def calibrate_wrist():
    """Which way a wrist flex (channel wrist_<side>[0]) turns the hand in the plane the forearm swings in."""
    def theta(side, flex):
        apply_pose({"elbow_L": 40.0, "elbow_R": 40.0, f"wrist_{side}": (flex, 0.0)})
        bpy.context.view_layer.update()
        h = rig.pose.bones[f"hand.{side}"]
        v = rig.matrix_world.to_3x3() @ (h.tail - h.head)
        return math.degrees(math.atan2(-v.y, -v.z))

    for side in "LR":
        WRIST_SIGN[side] = 1.0 if theta(side, 15.0) > theta(side, 0.0) else -1.0
    if DIAG:
        print(f"DIAG wrist sign {WRIST_SIGN}")


def bake():
    calibrate_wrist()
    entries = [c for c in CLIPS if not ONLY or c[0] in ONLY]
    baked = {}
    for entry in entries:
        rows, ledges = sample(entry)
        baked[entry[0]] = (rows, ledges, entry)
        print(f"PLAYERANIM {entry[0]}: {len(rows)} frames")
    for name, problems in LIMB_PROBLEMS.items():
        print(f"LIMBPROBLEM {name}: " + "; ".join(problems))
    if LIMB_PROBLEMS and not DIAG and not PREVIEW and not os.environ.get("PLAYER_ALLOW_LIMB_PROBLEMS"):
        # nothing that shakes is exported: fix the clip (or set PLAYER_ALLOW_LIMB_PROBLEMS=1 to look at it in game)
        raise SystemExit(f"limb check failed in {', '.join(LIMB_PROBLEMS)}: not exported")
    return baked


# ====================================================================== preview
def preview(baked):
    """Side-view renders of each clip's poses: a row of frames per clip, with the ledge where a climb has one."""
    import mathutils

    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "TEXTURE"
    scene.render.resolution_x, scene.render.resolution_y = 300, 380
    scene.render.film_transparent = False
    world = scene.world or bpy.data.worlds.new("W")
    scene.world = world
    world.color = (0.55, 0.62, 0.7)
    cam = bpy.data.cameras.new("PreviewCam")
    cam.type = "ORTHO"
    cam.ortho_scale = 2.3
    cam_obj = bpy.data.objects.new("PreviewCam", cam)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (6.0, 0.0, 0.9)
    cam_obj.rotation_euler = (math.radians(90), 0, math.radians(90))
    view = os.environ.get("PLAYER_PREVIEW_CAM", "side")     # side | front | q34
    if view == "front":
        cam_obj.location, cam_obj.rotation_euler = (0.0, -6.0, 0.9), (math.radians(90), 0, 0)
    elif view == "q34":
        cam_obj.location, cam_obj.rotation_euler = (4.0, -4.0, 2.2), (math.radians(70), 0, math.radians(45))
    elif view == "top":
        cam_obj.location, cam_obj.rotation_euler = (0.0, -0.2, 6.0), (0, 0, 0)
    if os.environ.get("PLAYER_PREVIEW_ZOOM"):
        cam.ortho_scale = float(os.environ["PLAYER_PREVIEW_ZOOM"])
        if view == "q34":
            cam_obj.location = (4.0, -4.0 - 0.5, 1.4)
        elif view == "side":
            cam_obj.location = (6.0, -0.5, 0.4)
    scene.camera = cam_obj
    bpy.ops.mesh.primitive_plane_add(size=6, location=(0, 0, -0.005))
    floor = bpy.context.object
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    box = bpy.context.object
    box.scale = (1.4, 1.4, 3.0)
    box.hide_render = True
    os.makedirs(PREVIEW, exist_ok=True)
    for name, (rows, ledges, entry) in baked.items():
        action = write_action(name, rows)
        count = len(rows)
        picks = list(range(count)) if os.environ.get("PLAYER_PREVIEW_ALL") else sorted({round(i * (count - 1) / 7) for i in range(8)})
        for n, f in enumerate(picks):
            scene.frame_set(f + 1)
            corner = ledges[f]
            if corner:
                # the ledge is to his front (-Y): its corner (cf, cz) ahead of him, the block beyond it and below it
                box.hide_render = False
                box.location = (0.0, -(corner[0] + 0.7), corner[1] - 1.5)
            else:
                box.hide_render = True
            scene.render.filepath = os.path.join(PREVIEW, f"{name}_{n:02d}.png")
            if os.environ.get("PLAYER_ARMDUMP"):
                bpy.context.view_layer.update()
                pts = []
                for sd in "LR":
                    for bn, tail in ((f"upperarm.{sd}", 0), (f"forearm.{sd}", 0), (f"hand.{sd}", 0), (f"middle_03.{sd}", 1)):
                        pb = rig.pose.bones[bn]
                        v = rig.matrix_world @ (pb.tail if tail else pb.head)
                        pts.append(f"{bn}=({v.x:.2f},{-v.y:.2f},{v.z:.2f})")
                print("ARMDUMP", name, f, " ".join(pts))
            if os.environ.get("PLAYER_NORENDER"):
                continue
            bpy.ops.render.render(write_still=True)
        rig.animation_data.action = None
        bpy.data.actions.remove(action)


def export(baked):
    for entry in baked.values():
        write_action(entry[2][0], entry[0])
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    textures = os.path.join(OUT, "textures")
    os.makedirs(textures)
    for name in os.listdir(PLAYER_TEXTURES):         # the character's own copy of his materials
        if name.startswith("Player_") and os.path.isfile(os.path.join(PLAYER_TEXTURES, name)):
            shutil.copyfile(os.path.join(PLAYER_TEXTURES, name), os.path.join(textures, name))
    for image in bpy.data.images:
        source = bpy.path.abspath(image.filepath) if image.filepath else ""
        if source and os.path.dirname(os.path.abspath(source)) == os.path.abspath(PLAYER_TEXTURES):
            image.filepath = os.path.join(textures, os.path.basename(source))
    from refugee_xport import skeletal
    from refugee_xport.collect_skeletal import collect_armature

    data, warnings = collect_armature(bpy.context, rig, OUT)
    path = os.path.join(OUT, "player.rfskel")
    with open(path, "wb") as f:
        f.write(skeletal.to_bytes(data))
    print("PLAYERANIM warnings:", warnings[:10])
    print(f"PLAYERANIM wrote {path}: {len(data.bones)} bones, {len(data.animations)} clips, {len(data.vertices) // 8} vertices")


if DIAG:
    print(f"DIAG BALL {BALL} SPAN {SPAN} PELVIS_SHIFT {PELVIS_SHIFT:.3f}")
    for side in "LR":
        th, sh = rig.data.bones[f"thigh.{side}"], rig.data.bones[f"shin.{side}"]
        print(f"DIAG rest {side}: bend {math.degrees((th.tail_local - th.head_local).angle(sh.tail_local - sh.head_local)):.1f} deg, "
              f"hip z {th.head_local.z:.3f}, ankle z {sh.tail_local.z:.3f}, legs {LEGS[side]:.3f}")
    apply_pose({})
    bpy.context.view_layer.update()
    pel = rig.pose.bones["pelvis"]
    print(f"DIAG default stand: pelvis z {(rig.matrix_world @ pel.head).z:.3f}, rest pelvis z {rig.data.bones['pelvis'].head_local.z:.3f}")
    for side in "LR":
        th, sh = rig.pose.bones[f"thigh.{side}"], rig.pose.bones[f"shin.{side}"]
        print(f"DIAG default {side}: bend {math.degrees((th.tail - th.head).angle(sh.tail - sh.head)):.1f}, hip {th.head.z:.3f}, ankle {sh.tail.z:.3f}")
if DIAG == "hands":
    # the hand controls: each must move the right way on both hands (a fist brings the tips to the palm, spread parts the
    # index and the pinky, the thumb folds in towards the middle knuckle)
    def tips(pose):
        apply_pose(pose)
        bpy.context.view_layer.update()
        out = {}
        for side in "LR":
            w = lambda n: rig.matrix_world @ rig.pose.bones[f"{n}.{side}"].tail
            palm = rig.matrix_world @ rig.pose.bones[f"middle_01.{side}"].head
            out[side] = dict(curl=sum((w(f"{f}_03") - palm).length for f in ip.FINGERS) / 4,
                             spread=(w("index_03") - w("pinky_03")).length, thumb=(w("thumb_03") - palm).length)
        return out
    base = tips({"curl_L": 0.0, "curl_R": 0.0, "thumb_L": 0.0, "thumb_R": 0.0})
    for label, pose in (("fist", {"curl_L": 1.0, "curl_R": 1.0, "thumb_L": 0.0, "thumb_R": 0.0}),
                        ("spread", {"curl_L": 0.0, "curl_R": 0.0, "spread_L": 1.0, "spread_R": 1.0, "thumb_L": 0.0, "thumb_R": 0.0}),
                        ("thumb", {"curl_L": 0.0, "curl_R": 0.0, "thumb_L": 1.0, "thumb_R": 1.0})):
        got = tips(pose)
        for side in "LR":
            key = {"fist": "curl", "spread": "spread", "thumb": "thumb"}[label]
            print(f"DIAG hand {label} {side}: {key} {base[side][key] * 100:.1f} -> {got[side][key] * 100:.1f} cm")
    # and a look: the left hand in each pose
    import mathutils
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "TEXTURE"
    scene.render.resolution_x = scene.render.resolution_y = 260
    cam = bpy.data.objects.new("handcam", bpy.data.cameras.new("handcam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.lens = 85
    out = os.environ.get("PLAYER_PREVIEW") or "/tmp"
    for label, pose in (("open", {"curl_L": -0.05, "thumb_L": 0.0, "spread_L": 0.3}), ("relaxed", {"curl_L": 0.3}),
                        ("spread", {"curl_L": -0.1, "spread_L": 1.0, "thumb_L": 0.0}), ("fist", {"curl_L": 1.0, "thumb_L": 1.0}),
                        ("point", {"curl_L": 0.9, "fingers_L": (-0.95, 0, 0, 0), "thumb_L": 0.8}),
                        *[(f"idle{t:.2f}", {**idle(t), "arm_L": (70, -10, 0), "elbow_L": 10.0}) for t in (0.5, 3.7, 4.3, 4.95)]):
        apply_pose({"arm_L": (70, -10, 0), "elbow_L": 10.0, **pose})
        bpy.context.view_layer.update()
        hand = rig.matrix_world @ rig.pose.bones["middle_01.L"].head
        for view, offset in (("side", mathutils.Vector((0.45, 0.0, 0.05))), ("palm", mathutils.Vector((0.0, -0.45, -0.1)))):
            cam.location = hand + offset
            cam.rotation_euler = (hand - cam.location).to_track_quat("-Z", "Y").to_euler()
            scene.render.filepath = os.path.join(out, f"hand_{label}_{view}.png")
            bpy.ops.render.render(write_still=True)
    raise SystemExit(0)
if DIAG == "clav":
    for axis in range(3):
        for side in "LR":
            apply_pose({})
            bpy.context.view_layer.update()
            base = rig.matrix_world @ rig.pose.bones[f"upperarm.{side}"].head
            rot = [0.0, 0.0, 0.0]
            rot[axis] = 10.0
            rig.pose.bones[f"clavicle.{side}"].rotation_mode = "XYZ"
            rig.pose.bones[f"clavicle.{side}"].rotation_euler = [math.radians(v) for v in rot]
            bpy.context.view_layer.update()
            moved = rig.matrix_world @ rig.pose.bones[f"upperarm.{side}"].head - base
            print(f"CLAV axis {'XYZ'[axis]} +10deg side {side}: shoulder moves x {moved.x * 100:+.1f} y(back) {moved.y * 100:+.1f} z(up) {moved.z * 100:+.1f} cm")
    raise SystemExit(0)
if DIAG == "armcmp":
    # the library's arm solution against Blender's own IK, on the clips that hold hands to things
    worst = {}
    for entry in CLIPS:
        if not entry[0].startswith(("ClimbUp_120", "PullUp_200", "Crawl", "Wake")):
            continue
        name, seconds, loop, fn = entry[:4]
        for f in range(0, round(seconds * FPS) + 1, 6):
            pose = layered(fn, seconds, loop, min(f / FPS, seconds))
            res = []
            for lib in (False, True):
                LIB_ARMS = lib
                apply_pose(pose)
                bpy.context.view_layer.update()
                if lib:
                    pose_arms()
                else:
                    for sd in "LR":
                        rig.pose.bones[f"forearm.{sd}"].constraints["IK"].influence = ARM_W[sd]
                    bpy.context.view_layer.update()
                res.append({sd: (rig.matrix_world @ rig.pose.bones[f"forearm.{sd}"].head, rig.matrix_world @ rig.pose.bones[f"hand.{sd}"].head,
                                 rig.pose.bones[f"hand.{sd}"].matrix.to_quaternion()) for sd in "LR"})
            for sd in "LR":
                if ARM_W[sd] > 0.01:
                    e = (res[0][sd][0] - res[1][sd][0]).length
                    h = (res[0][sd][1] - res[1][sd][1]).length
                    worst[name] = max(worst.get(name, (0, 0, 0)), (e, h, ARM_W[sd]))
    LIB_ARMS = True
    for k, v in worst.items():
        print(f"ARMCMP {k}: elbow differs by {v[0] * 100:.2f} cm, hand by {v[1] * 100:.2f} cm (weight {v[2]:.2f})")
    raise SystemExit(0)
baked = bake()
if DIAG:
    diag_report()
    raise SystemExit(0)
if PREVIEW:
    preview(baked)
else:
    export(baked)
