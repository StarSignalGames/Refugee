"""Builds the player character, after the concept art (Concept Art/Characters/Player/Rugged Brown Jacket Character Render.png),
and saves him as scenes/Characters/Player/Player.blend: a man in his forties with swept-back salt-and-pepper hair and a short
grey beard, a worn brown leather jacket open over a charcoal T-shirt, dark cargo trousers and hiking boots.

How he is made:
  1. Sculpted. Every part is a signed-distance field (sdf_sculpt.py): forms pressed together with smooth unions, carved with
     smooth subtractions, and creased with noise (leather folds, hair clumps, cargo pockets); the surfaces come out through
     OpenVDB at 1 mm (head, hands, hair, beard) to 3 mm (clothes). These high-resolution sculpts are kept in the hidden
     "Sculpt" collection.
  2. Made a game model. Each sculpt is reduced (collapse decimation) to a game mesh, unwrapped, and the sculpt's detail and
     its painted surface (skin tones, stubble, leather wear, fabric weave, hair strands) are baked onto it with Cycles: a
     colour, a normal and a roughness map per part (textures/Player_<part>_BaseColor|Normal|Roughness.png).
  3. Rigged. A 60-bone skeleton (spine, neck, head, eyes, clavicles, arms, five-finger hands, legs, toes) with IK foot and
     hand controls (foot_ik, knee_pole, hand_ik, elbow_pole: not exported as deforming bones), weighted by bone heat on a
     body proxy, and those weights carried onto the clothes (nearest point on the body); hands and eyes are weighted
     directly from their bones.

He stands in an A pose, 1.82 m tall, facing -Y (Blender's front), feet on z = 0. The cinematic appends him from this file.

Run:  blender -b --python BlenderXPort/scenes/make_player_character.py
      PLAYER_PREVIEW=<folder>  also renders preview pictures there (Cycles).
      PLAYER_ONLY=head         builds only the head, hair, beard and eyes (for quick looks at the face).
"""

import math
import os
import random
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sdf_sculpt as sd  # noqa: E402
from sdf_sculpt import Box, Capsule, Chain, Ellipsoid, Field, Func, RoundCone, Sphere  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FOLDER = os.path.join(ROOT, "scenes", "Characters", "Player")
TEXTURES = os.path.join(FOLDER, "textures")
BLEND = os.path.join(FOLDER, "Player.blend")
PREVIEW = os.environ.get("PLAYER_PREVIEW")
ONLY = os.environ.get("PLAYER_ONLY", "")

random.seed(5)
np.random.seed(5)
os.makedirs(TEXTURES, exist_ok=True)


def V(*a):
    return np.array(a, dtype=np.float64)


def both(fn):
    """Calls fn(s) for the left (+X, s = 1) and right (-X, s = -1) sides."""
    for s in (1.0, -1.0):
        fn(s)


def halfspace_below(z):
    """Outside below z: keeps what is above."""
    return Func(lambda X, Y, Z: z - Z + 0 * X * Y, (-9, -9, -9), (9, 9, 9))


def halfspace_above(z):
    return Func(lambda X, Y, Z: Z - z + 0 * X * Y, (-9, -9, -9), (9, 9, 9))


# ====================================================================== skeleton landmarks
# Arms in an A pose, 45 degrees down; the elbows a touch back so they bend forward.
ARM = V(1.0, 0.0, -1.0) / math.sqrt(2.0)
J = {}
for s, side in ((1.0, "L"), (-1.0, "R")):
    shoulder = V(0.19 * s, 0.010, 1.460)
    elbow = shoulder + V(ARM[0] * s, 0, ARM[2]) * 0.290 + V(0, 0.012, 0)
    wrist = elbow + V(ARM[0] * s, 0, ARM[2]) * 0.255 + V(0, -0.012, 0)
    J.update({
        f"clavicle{side}": V(0.020 * s, -0.020, 1.450), f"shoulder{side}": shoulder, f"elbow{side}": elbow, f"wrist{side}": wrist,
        f"hip{side}": V(0.095 * s, 0.000, 0.940), f"knee{side}": V(0.105 * s, -0.014, 0.505), f"ankle{side}": V(0.115 * s, 0.022, 0.085),
        f"ball{side}": V(0.120 * s, -0.120, 0.025), f"toe{side}": V(0.122 * s, -0.192, 0.022),
        f"eye{side}": V(0.0322 * s, -0.0738, 1.6920),
    })
J.update({"pelvis": V(0, 0.010, 0.970), "spine1": V(0, 0.000, 1.080), "spine2": V(0, -0.004, 1.200), "spine3": V(0, 0.002, 1.330),
          "neck": V(0, 0.016, 1.475), "head": V(0, 0.014, 1.605), "crown": V(0, 0.014, 1.820)})


def hand_frame(side):
    """The hand's frame: along the fingers, towards the little finger, and out of the palm."""
    s = 1.0 if side == "L" else -1.0
    along = J[f"wrist{side}"] - J[f"elbow{side}"]
    along /= np.linalg.norm(along)
    palm = V(-0.70 * s, 0.0, -0.71)      # the palm faces the thigh
    palm -= along * np.dot(palm, along)
    palm /= np.linalg.norm(palm)
    pinky = np.cross(palm, along) * s
    pinky /= np.linalg.norm(pinky)
    if pinky[1] < 0:
        pinky = -pinky                   # the little finger is at the back
    return along, pinky, palm


# The fingers: (name, base along, base across, segment lengths, radii at the joints, spread degrees, curl degrees per joint)
FINGERS = [
    ("index", 0.090, -0.0265, (0.039, 0.024, 0.020), (0.0086, 0.0078, 0.0071, 0.0062), -7.0, (8, 13, 9)),
    ("middle", 0.092, -0.0085, (0.043, 0.027, 0.022), (0.0089, 0.0081, 0.0073, 0.0064), -2.0, (10, 15, 10)),
    ("ring", 0.088, 0.0095, (0.040, 0.025, 0.021), (0.0085, 0.0077, 0.0069, 0.0060), 4.0, (12, 16, 11)),
    ("pinky", 0.080, 0.0260, (0.032, 0.020, 0.018), (0.0076, 0.0068, 0.0061, 0.0054), 10.0, (14, 17, 12)),
]
THUMB = ((0.016, -0.026, 0.010), (0.040, 0.033, 0.028), (0.0128, 0.0112, 0.0098, 0.0082))


def finger_points(side):
    """World points of each finger's joints, and the thumb's: {name: [base, j1, j2, tip]}."""
    a, p, n = hand_frame(side)
    w = J[f"wrist{side}"]

    def L(u, v, z):
        return w + a * u + p * v + n * z

    out = {}
    for name, u0, v0, lengths, _, spread, curls in FINGERS:
        pts = [L(u0, v0, 0.0)]
        flex = 4.0
        sp = math.radians(spread)
        for length, curl in zip(lengths, curls):
            flex += curl
            f = math.radians(flex)
            d = a * (math.cos(sp) * math.cos(f)) + p * (math.sin(sp) * math.cos(f)) + n * math.sin(f)
            pts.append(pts[-1] + d * length)
        out[name] = pts
    base, lengths, _ = THUMB
    pts = [L(*base)]
    for i, length in enumerate(lengths):
        d = a * (0.62 + 0.12 * i) + p * (-0.52 + 0.14 * i) + n * (0.58 + 0.05 * i)
        d /= np.linalg.norm(d)
        pts.append(pts[-1] + d * length)
    out["thumb"] = pts
    return out


FINGER_PTS = {side: finger_points(side) for side in "LR"}


# ====================================================================== body forms (the proxy and the clothes)
def torso_prims(inf, neck=True):
    out = [
        (Ellipsoid((0, 0.006, 1.330), (0.150 + inf, 0.102 + inf, 0.170 + inf)), 0.0),
        (Ellipsoid((0, 0.030, 1.360), (0.160 + inf, 0.088 + inf, 0.120 + inf)), 0.04),
        (Ellipsoid((0, -0.010, 1.150), (0.140 + inf, 0.100 + inf, 0.150 + inf)), 0.05),
        (Ellipsoid((0, 0.010, 0.985), (0.160 + inf, 0.108 + inf, 0.110 + inf)), 0.05),
    ]
    for s in (1.0, -1.0):
        out += [
            (Ellipsoid((0.068 * s, -0.058, 1.365), (0.072 + inf, 0.048 + inf, 0.058 + inf)), 0.03),
            (RoundCone((0.040 * s, 0.016, 1.455), (0.185 * s, 0.014, 1.458), 0.062 + inf * 0.5, 0.056 + inf * 0.55), 0.04),
            (Sphere((0.192 * s, 0.010, 1.438), 0.056 + inf * 0.55), 0.03),
        ]
    if neck:
        out.append((RoundCone((0, 0.016, 1.625), (0, 0.012, 1.40), 0.054 + inf, 0.064 + inf), 0.04))
    return out


def arm_prims(inf, side, to_wrist=True):
    sh, el, wr = J[f"shoulder{side}"], J[f"elbow{side}"], J[f"wrist{side}"]
    out = [
        (RoundCone(sh, el, 0.051 + inf, 0.041 + inf), 0.03),
        (Ellipsoid(sh * 0.45 + el * 0.55 + V(0, -0.010, 0), (0.040 + inf, 0.075, 0.040 + inf), sd.frame_from(el - sh)), 0.03),
        (RoundCone(el, wr, 0.042 + inf, 0.028 + inf), 0.03),
        (Ellipsoid(el * 0.7 + wr * 0.3, (0.045 + inf, 0.07, 0.038 + inf), sd.frame_from(wr - el)), 0.03),
    ]
    return out


def leg_prims(inf, side, calf_inf=None):
    calf_inf = inf if calf_inf is None else calf_inf
    hp, kn, an = J[f"hip{side}"], J[f"knee{side}"], J[f"ankle{side}"]
    s = 1.0 if side == "L" else -1.0
    return [
        (RoundCone(hp, kn, 0.084 + inf, 0.054 + inf), 0.04),
        (Ellipsoid(hp * 0.5 + kn * 0.5 + V(0.01 * s, -0.010, 0), (0.066 + inf, 0.17, 0.068 + inf), sd.frame_from(kn - hp, (0, -1, 0))), 0.04),
        (Ellipsoid(V(0.07 * s, 0.055, 0.93), (0.075 + inf, 0.062 + inf, 0.090 + inf)), 0.04),
        (RoundCone(kn, an + V(0, 0, 0.03), 0.052 + calf_inf, 0.036 + calf_inf), 0.03),
        (Ellipsoid(kn * 0.68 + an * 0.32 + V(0, 0.016, 0), (0.046 + calf_inf, 0.12, 0.048 + calf_inf), sd.frame_from(an - kn, (0, -1, 0))), 0.03),
    ]


def add_all(field, prims):
    for prim, k in prims:
        field.add(prim, k)


# ====================================================================== the head
HEAD_LO, HEAD_HI = (-0.125, -0.150, 1.385), (0.125, 0.155, 1.870)
VOX_FINE = 0.0011


def mirror(c):
    return [V(c[0], c[1], c[2]), V(-c[0], c[1], c[2])]


def eye_opening(e, s):
    """The almond the lids leave open, as a form to cut: a cone out of the eyeball's centre, cut off past the lids."""
    def fn(X, Y, Z):
        dx, dy, dz = (X - e[0]) * s, Y - e[1], Z - e[2]
        r = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9
        h = np.degrees(np.arctan2(dx, -dy))                     # out towards the temple is positive
        v = np.degrees(np.arctan2(dz, np.sqrt(dx * dx + dy * dy)))
        half = 68.0
        u = np.clip(h / half, -1.2, 1.2)
        top = 14.5 * np.clip(1 - u * u, 0, 1) ** 0.5 * (1 - 0.15 * u) + 3.0 * u
        bottom = -12.5 * np.clip(1 - u * u, 0, 1) ** 0.65 + 3.0 * u
        mid, span = (top + bottom) * 0.5, np.maximum((top - bottom) * 0.5, 0.01)
        inside = np.maximum(np.abs(h) / half, np.abs(v - mid) / span) - 1.0
        return np.maximum(r - 0.0168, inside * r * 0.6)
    return Func(fn, e - 0.02, e + 0.02)


def ear_frame(s):
    """The ear's root (its front edge, where it meets the head) and its axes: back along the ear, up it, and out of it."""
    root = V(0.0705 * s, -0.004, 1.680)
    flare = math.radians(24)
    back = V(math.sin(flare) * s, math.cos(flare), 0.0)
    up = V(0.0, 0.22, 1.0)
    up = up - back * np.dot(up, back)
    up /= np.linalg.norm(up)
    out = np.cross(back, up) * (1 if s > 0 else -1)
    if out[0] * s < 0:
        out = -out
    return root, back, up, out


def add_ear(F, s):
    root, back, up, out = ear_frame(s)
    axes = np.stack([back, up, out], axis=1)

    def P(a, b, n=0.0):
        return root + back * a + up * b + out * n

    F.add(Ellipsoid(P(0.016, 0.000, 0.0015), (0.0165, 0.030, 0.0032), axes), 0.004)            # the shell
    rim = [P(0.016 + 0.0168 * math.cos(math.radians(a)), 0.0295 * math.sin(math.radians(a)), 0.0030 + 0.0012 * math.sin(math.radians(a)))
           for a in range(110, -95, -15)]
    F.add(Chain(rim, [0.0030] * len(rim)), 0.002)                                                  # helix
    anti = [P(0.007, 0.021, 0.0028), P(0.016, 0.015, 0.0030), P(0.022, 0.004, 0.0030), P(0.020, -0.009, 0.0028), P(0.014, -0.016, 0.0024)]
    F.add(Chain(anti, [0.0021, 0.0024, 0.0025, 0.0024, 0.0020]), 0.002)                            # antihelix
    F.cut(Ellipsoid(P(0.009, -0.004, 0.0048), (0.0075, 0.0105, 0.0036), axes), 0.0018)            # concha
    F.cut(Ellipsoid(P(0.013, 0.019, 0.0045), (0.007, 0.004, 0.0022), axes), 0.0012)              # the hollow above the antihelix
    F.add(Sphere(P(0.0015, -0.006, 0.0050), 0.0034), 0.002)                                        # tragus
    F.add(Ellipsoid(P(0.011, -0.026, 0.0010), (0.0075, 0.0085, 0.0038), axes), 0.003)             # lobe
    F.add(Capsule(P(-0.001, 0.016, -0.003), P(-0.001, -0.020, -0.003), 0.0045), 0.006)             # where it joins the head


def head_field():
    F = Field(HEAD_LO, HEAD_HI, VOX_FINE, margin=0.03)
    F.add(Ellipsoid((0, 0.012, 1.712), (0.076, 0.096, 0.092)))
    F.add(Ellipsoid((0, -0.030, 1.730), (0.066, 0.060, 0.064)), 0.02)
    F.add(Ellipsoid((0, 0.058, 1.690), (0.064, 0.050, 0.058)), 0.02)
    # brow
    F.add(Capsule((-0.032, -0.0765, 1.708), (0.032, -0.0765, 1.708), 0.0085), 0.022)
    for s in (1, -1):
        F.add(RoundCone((0.026 * s, -0.0775, 1.709), (0.061 * s, -0.0635, 1.707), 0.0080, 0.0065), 0.02)
        F.add(Ellipsoid((0.045 * s, -0.066, 1.672), (0.017, 0.016, 0.012)), 0.02)                       # cheekbones
        F.add(RoundCone((0.052 * s, -0.056, 1.674), (0.062 * s, -0.016, 1.676), 0.006, 0.005), 0.016)   # zygomatic arch
        F.cut(Ellipsoid((0.083 * s, -0.035, 1.718), (0.008, 0.020, 0.015)), 0.025)                      # temple (a touch)
    F.add(Ellipsoid((0, -0.073, 1.646), (0.033, 0.031, 0.029)), 0.016)                                    # maxilla
    # the face's mass from the temples to the jaw: one smooth side, so the cheek line runs clean down to the chin
    # (it stops above the jaw, which draws the lower face's outline itself)
    F.add(Ellipsoid((0, -0.012, 1.668), (0.064, 0.060, 0.070)), 0.03)
    for s in (1, -1):                                                                                     # the mandible
        F.add(RoundCone((0.0555 * s, 0.002, 1.668), (0.0490 * s, -0.004, 1.606), 0.0088, 0.0088), 0.010)  # ramus, to the angle
        F.add(RoundCone((0.0490 * s, -0.004, 1.604), (0.019 * s, -0.075, 1.581), 0.0088, 0.0086), 0.008)  # the jawline
        F.add(Ellipsoid((0.037 * s, -0.063, 1.640), (0.019, 0.021, 0.025)), 0.014)                      # cheeks
        F.add(Ellipsoid((0.044 * s, -0.024, 1.638), (0.008, 0.024, 0.024)), 0.012)                      # masseter
    F.add(Box((0, -0.0785, 1.586), (0.016, 0.009, 0.011), None, 0.008), 0.010)                          # a squared chin
    F.add(Ellipsoid((0, -0.074, 1.602), (0.028, 0.018, 0.020)), 0.012)                                  # from the lower lip to the chin
    for s in (1, -1):
        F.add(Ellipsoid((0.030 * s, -0.070, 1.606), (0.013, 0.015, 0.016)), 0.012)                      # below the mouth's corners
        F.add(Ellipsoid((0.032 * s, -0.050, 1.617), (0.010, 0.028, 0.014)), 0.012)                      # the lower cheek, inside the jawline
    F.add(Ellipsoid((0, -0.044, 1.595), (0.030, 0.034, 0.008)), 0.008)                                  # under the jaw, flat
    # eyes: sockets, lids hugging the eyeballs, and the almond they leave open
    for s in (1, -1):
        e = J["eyeL"] * V(s, 1, 1)
        F.cut(Ellipsoid(e + V(0.002 * s, -0.008, 0.003), (0.019, 0.013, 0.0125)), 0.013)
        F.add(Sphere(e + V(0, 0.0003, 0.0003), 0.0127), 0.0035)
        F.add(Ellipsoid(e + V(0.001 * s, -0.0078, -0.0136), (0.0125, 0.0045, 0.0033)), 0.005)             # lower lid
        F.cut(eye_opening(e, s), 0.0010, margin=0.004)
    # nose
    F.add(RoundCone((0, -0.088, 1.700), (0, -0.1115, 1.661), 0.0066, 0.0084), 0.010)
    F.add(Sphere((0, -0.1140, 1.6555), 0.0096), 0.008)
    for s in (1, -1):
        F.add(Sphere((0.0135 * s, -0.1025, 1.6485), 0.0072), 0.006)
    F.add(RoundCone((0, -0.1135, 1.648), (0, -0.1025, 1.6405), 0.0040), 0.004)
    for s in (1, -1):
        F.cut(Ellipsoid((0.0076 * s, -0.1085, 1.6435), (0.0040, 0.0056, 0.0025)), 0.002)
    # mouth
    F.add(Ellipsoid((0, -0.0965, 1.6295), (0.0225, 0.0090, 0.0055)), 0.006)
    F.add(Ellipsoid((0, -0.0935, 1.6185), (0.0205, 0.0090, 0.0064)), 0.006)
    F.cut(Ellipsoid((0, -0.1030, 1.6238), (0.025, 0.008, 0.0009)), 0.0012)
    for s in (1, -1):
        F.cut(Sphere((0.0240 * s, -0.0885, 1.624), 0.0032), 0.004)
        F.cut(RoundCone((0.0175 * s, -0.1035, 1.652), (0.031 * s, -0.092, 1.618), 0.0024, 0.0018), 0.006)  # nasolabial
    F.cut(Capsule((-0.013, -0.0950, 1.6075), (0.013, -0.0950, 1.6075), 0.0018), 0.005)
    F.cut(Capsule((0, -0.1075, 1.6395), (0, -0.1028, 1.6335), 0.0015), 0.003)                            # philtrum
    # ears: a shell angled back from the head, a rolled rim (helix), the ridge inside it (antihelix), the bowl (concha),
    # the tragus and the lobe
    for s in (1, -1):
        add_ear(F, s)
    # neck
    # the neck: narrow at the top, where it tucks up inside the jaw and skull, so the jaw runs in one line into it
    F.add(RoundCone((0, 0.026, 1.645), (0, 0.016, 1.52), 0.044, 0.054), 0.012)
    F.add(RoundCone((0, 0.016, 1.52), (0, 0.012, 1.40), 0.054, 0.064), 0.02)
    for s in (1, -1):
        F.add(RoundCone((0.038 * s, 0.030, 1.600), (0.016 * s, -0.034, 1.470), 0.0070, 0.011), 0.016)
        F.add(RoundCone((0.026 * s, 0.036, 1.555), (0.095 * s, 0.028, 1.465), 0.024, 0.020), 0.025)
    F.add(Ellipsoid((0, -0.034, 1.556), (0.008, 0.007, 0.012)), 0.012)
    F.keep(halfspace_below(1.405))

    # skin: forehead lines, crow's feet and the unevenness of a weathered face
    def lines(X, Y, Z):
        mask = sd.smoothstep(-0.050, -0.070, Y) * sd.smoothstep(1.722, 1.730, Z) * sd.smoothstep(1.768, 1.757, Z)
        mask = mask * sd.smoothstep(0.050, 0.030, np.abs(X))
        wave = np.sin((Z - 1.70) * 2 * np.pi / 0.0078 + np.sin(X * 90) * 0.9)
        return 0.00028 * np.maximum(wave, 0) ** 3 * mask

    F.displace(lines, (-0.06, -0.12, 1.715), (0.06, -0.04, 1.775))

    def crows(X, Y, Z):
        ax = np.abs(X)
        r = np.sqrt((ax - 0.050) ** 2 + (Z - 1.693) ** 2)
        ang = np.arctan2(Z - 1.693, ax - 0.050)
        mask = sd.smoothstep(0.004, 0.008, r) * sd.smoothstep(0.022, 0.012, r) * sd.smoothstep(0.044, 0.050, ax)
        return 0.00022 * np.maximum(np.sin(ang * 9), 0) ** 4 * mask

    F.displace(crows, (-0.08, -0.09, 1.67), (0.08, -0.03, 1.72))
    F.displace(lambda X, Y, Z: sd.fbm(X / 0.010, Y / 0.010, Z / 0.010, 3) * 0.0005)
    return F


def hair_and_beard(head):
    """The hair (a cap of clumps, swept back) and the beard, grown out of the head's surface."""
    H = head.copy()
    centre = V(0, 0.012, 1.712)

    hairline_pts = [(0, 1.762), (12, 1.766), (25, 1.768), (38, 1.778), (52, 1.750), (68, 1.718), (84, 1.708), (100, 1.708), (112, 1.692),
                    (135, 1.640), (180, 1.622)]

    def hairline(theta):
        return np.interp(theta, [p[0] for p in hairline_pts], [p[1] for p in hairline_pts])

    def theta_of(X, Y):
        return np.degrees(np.abs(np.arctan2(X, -(Y - 0.012))))

    # a thin base under the locks, so no scalp shows between them
    sl = H.all()
    X, Y, Z = H.coords(sl)
    region = hairline(theta_of(X, Y)) - Z                     # outside below the hairline
    H.D = sd.smax(head.D - 0.0028, region + 0.002, 0.003).astype(np.float32)

    # stylised locks: flattened, tapered clumps, each laid along the scalp from its root to a pointed tip
    def project(p, off):
        d = p - centre
        d /= np.linalg.norm(d)
        r = 0.09
        for _ in range(6):
            r -= head.sample(centre + d * r) - off
        return centre + d * r

    def flow(p):
        back = sd.smoothstep(-0.01, 0.075, p[1])
        f = V(0.0, 1.0, 0.55 - 2.0 * back)                    # up and back over the crown, then down the back
        side = sd.smoothstep(0.045, 0.075, abs(p[0]))
        return f * (1 - side * 0.45) + V(0.0, 0.85, -0.55) * side * 0.6

    rng = random.Random(17)
    groups = [  # (count, azimuth range, start above the hairline, length, root width, thickness, lift, layer)
        (34, (-34, 34), (0.004, 0.014), (0.11, 0.15), (0.0090, 0.0105), 0.0058, 0.0120, 2),   # the front, swept up and back
        (28, (-40, 40), (0.025, 0.060), (0.09, 0.12), (0.0090, 0.0105), 0.0055, 0.0070, 2),   # the top
        (36, (35, 120), (0.006, 0.026), (0.08, 0.11), (0.0110, 0.0130), 0.0050, 0.0040, 1),   # the sides, back over the ears
        (22, (115, 180), (0.010, 0.060), (0.07, 0.10), (0.0110, 0.0130), 0.0050, 0.0025, 1),  # the back, down to the nape
        (34, (-180, 180), (0.008, 0.070), (0.06, 0.09), (0.0110, 0.0130), 0.0045, 0.0015, 0), # underlayer fill
    ]
    clumps = 0
    for count, (a0, a1), (z0, z1), (l0, l1), (w0, w1), thick, lift, layer in groups:
        for i in range(count):
            theta = rng.uniform(a0, a1)
            if a0 >= 0 and rng.random() < 0.5:
                theta = -theta                                   # the side groups on both sides
            a = math.radians(theta)
            z = float(hairline(abs(theta))) + rng.uniform(z0, z1)
            start = V(math.sin(a) * 0.1, 0.012 - math.cos(a) * 0.1, z)
            length, width = rng.uniform(l0, l1), rng.uniform(w0, w1)
            steps = 14
            base = 0.0015 + layer * 0.0028
            phase, wave = rng.uniform(0, 6.3), rng.uniform(0.002, 0.004)
            pts = [project(start, base)]
            heading = None
            for k in range(1, steps + 1):
                u = k / steps
                f = flow(pts[-1])
                n = pts[-1] - centre
                n /= np.linalg.norm(n)
                f = f - n * np.dot(f, n)
                f /= np.linalg.norm(f) + 1e-9
                heading = f if heading is None else heading * 0.6 + f * 0.4
                heading /= np.linalg.norm(heading)
                lat = np.cross(n, heading)
                q = pts[-1] + heading * (length / steps) + lat * (math.sin(phase + u * 4.0) * wave * (1.0 / steps) * 6)
                off = base + lift * math.sin(min(u / 0.35, 1.0) * math.pi / 2) * (1.0 - 0.5 * u) + 0.0035 * u ** 3
                q = project(q, off)
                if k > 3 and q[2] < hairline(abs(math.degrees(math.atan2(q[0], -(q[1] - 0.012))))) - 0.012:
                    break
                pts.append(q)
            if len(pts) < 4:
                continue
            m = len(pts) - 1
            for k in range(m):
                u = (k + 0.5) / m
                a_, b_ = pts[k], pts[k + 1]
                d = b_ - a_
                seg = float(np.linalg.norm(d))
                if seg < 1e-5:
                    continue
                d /= seg
                n = (a_ + b_) / 2 - centre
                n /= np.linalg.norm(n)
                x = np.cross(d, n)
                x /= np.linalg.norm(x)
                z_ = np.cross(x, d)
                root = min(1.0, 0.4 + 0.6 * u / 0.25)            # rooted thin at the scalp, full a quarter along
                w = width * 0.5 * root * (1.0 - u ** 1.6) + 0.0007
                th = thick * 0.5 * root * (1.0 - u) + 0.0005
                H.add(Ellipsoid((a_ + b_) / 2, (w, seg * 1.5, th), np.stack([x, d, z_], axis=1)), 0.0011, margin=0.006)
            clumps += 1
    # fine strands along the locks
    H.displace(lambda X, Y, Z: (sd.value_noise(X / 0.0012, Y / 0.02, Z / 0.002, 9) - 0.5) * 0.0004)
    H.keep(Func(lambda X, Y, Z: hairline(theta_of(X, Y)) - 0.016 - Z, HEAD_LO, HEAD_HI), 0.003)

    # the beard: a moustache and a chin beard, joined round the corners of the mouth, clear of the lips
    B = head.copy()
    X, Y, Z = B.coords(B.all())
    ax = np.abs(X)
    top = 1.6395 - 0.30 * ax                      # under the nose, falling a little towards the corners
    region = sd.smax(sd.smax(ax - 0.033, Z - top, 0.006), sd.smax(1.567 - Z, Y + 0.050, 0.006), 0.006)
    lips = np.sqrt((X / 0.0245) ** 2 + ((Z - 1.6238) / 0.0080) ** 2)
    feather = sd.smoothstep(0.0, 0.006, -region) * sd.smoothstep(1.0, 1.5, lips)
    tb = (0.0020 + 0.0008 * sd.smoothstep(1.605, 1.580, Z)) * (0.35 + 0.65 * feather)
    tb = np.maximum(tb, 0.0012)
    B.D = sd.smax(head.D - tb, region, 0.002).astype(np.float32)
    B.cut(Ellipsoid((0, -0.1045, 1.6230), (0.0245, 0.013, 0.0092)), 0.002)
    B.displace(lambda X, Y, Z: (sd.value_noise(X / 0.0018, Y / 0.0018, Z / 0.0045, 21) - 0.5) * 0.0007)
    return H, B, clumps


# ====================================================================== the hands
def hand_field(side):
    a, p, n = hand_frame(side)
    w = J[f"wrist{side}"]
    axes = np.stack([a, p, n], axis=1)
    fingers = FINGER_PTS[side]
    pts = [w - a * 0.13] + [q for f in fingers.values() for q in f]
    lo, hi = np.min(pts, axis=0) - 0.035, np.max(pts, axis=0) + 0.035
    F = Field(lo, hi, VOX_FINE, margin=0.02)

    def L(u, v, z):
        return w + a * u + p * v + n * z

    F.add(Ellipsoid(L(-0.075, 0, 0.0), (0.075, 0.031, 0.022), axes))
    F.add(Ellipsoid(L(-0.008, 0, 0.0), (0.022, 0.0285, 0.0175), axes), 0.012)
    F.add(Box(L(0.050, 0.001, 0.0), (0.044, 0.039, 0.0105), axes, 0.0095), 0.012)
    F.add(Ellipsoid(L(0.030, -0.025, 0.0085), (0.030, 0.015, 0.0115), axes), 0.010)   # thenar
    F.add(Ellipsoid(L(0.042, 0.029, 0.0060), (0.032, 0.011, 0.0090), axes), 0.010)    # hypothenar
    for name, _, _, _, radii, _, _ in FINGERS:
        f = fingers[name]
        F.add(Chain(f[:2], radii[:2]), 0.006)
        F.add(Chain(f[1:], radii[1:]), 0.0015)
        F.add(Sphere(f[0] - n * 0.0035, radii[0] * 0.95), 0.006)                     # knuckle
        for q, r in zip(f[1:3], radii[1:3]):
            F.add(Sphere(q - n * 0.0012, r * 1.02), 0.002)                           # finger joints
    F.add(Chain(fingers["thumb"], THUMB[2]), 0.012)
    # veins and tendons on the back of the hand
    for v0 in (-0.02, -0.005, 0.012, 0.027):
        F.add(Capsule(L(0.004, v0 * 0.5, -0.0115), L(0.075, v0, -0.0095), 0.0018), 0.003)
    F.keep(Func(lambda X, Y, Z: -((X - w[0]) * a[0] + (Y - w[1]) * a[1] + (Z - w[2]) * a[2]) - 0.11, lo, hi))
    F.displace(lambda X, Y, Z: sd.fbm(X / 0.006, Y / 0.006, Z / 0.006, 2) * 0.0003)
    return F


# ====================================================================== the body proxy (for the weights) and the clothes
BODY_LO, BODY_HI = (-0.78, -0.30, -0.01), (0.78, 0.22, 1.86)


def proxy_field():
    F = Field(BODY_LO, BODY_HI, 0.0065, margin=0.03)
    add_all(F, torso_prims(0.0))
    for side in "LR":
        add_all(F, arm_prims(0.0, side))
        add_all(F, leg_prims(0.0, side))
        a, p, n = hand_frame(side)
        w = J[f"wrist{side}"]
        F.add(Box(w + a * 0.05, (0.048, 0.040, 0.012), np.stack([a, p, n], 1), 0.01), 0.02)
        for f in FINGER_PTS[side].values():
            F.add(Chain(f, [0.010, 0.009, 0.008, 0.007]), 0.004)
        F.add(Box(J[f"ankle{side}"] * 0.5 + J[f"ball{side}"] * 0.5 + V(0, 0, 0.0), (0.045, 0.11, 0.035), None, 0.03), 0.03)
    F.add(Ellipsoid((0, 0.012, 1.712), (0.075, 0.097, 0.10)), 0.03)
    F.add(Ellipsoid((0, -0.06, 1.62), (0.06, 0.05, 0.05)), 0.03)
    return F


def sleeve_coords(X, Y, Z, side):
    """Along the sleeve (metres from the shoulder) and the angle around it."""
    sh, el, wr = J[f"shoulder{side}"], J[f"elbow{side}"], J[f"wrist{side}"]
    out_t = out_a = None
    best = None
    base = 0.0
    for a, b in ((sh, el), (el, wr)):
        ab = b - a
        L2 = float(np.dot(ab, ab))
        d = ab / math.sqrt(L2)
        t = ((X - a[0]) * ab[0] + (Y - a[1]) * ab[1] + (Z - a[2]) * ab[2]) / L2
        tc = np.clip(t, 0, 1)
        px, py, pz = X - a[0] - ab[0] * tc, Y - a[1] - ab[1] * tc, Z - a[2] - ab[2] * tc
        dist = np.sqrt(px * px + py * py + pz * pz)
        frame = sd.frame_from(d, (0, -1, 0))
        u = px * frame[0, 0] + py * frame[1, 0] + pz * frame[2, 0]
        v = px * frame[0, 2] + py * frame[1, 2] + pz * frame[2, 2]
        along = base + t * math.sqrt(L2)
        ang = np.arctan2(v, u)
        if best is None:
            best, out_t, out_a = dist, along, ang
        else:
            closer = dist < best
            best = np.where(closer, dist, best)
            out_t = np.where(closer, along, out_t)
            out_a = np.where(closer, ang, out_a)
        base += math.sqrt(L2)
    return out_t, out_a, best


def place_on(field, x, z, outward=(0, -1, 0), from_y=None):
    """A point on the field's surface seen from outside along `outward`, and the surface's normal there."""
    o = V(x, 0.0, z) + V(*outward) * 0.45 if from_y is None else V(x, from_y, z)
    hit = field.surface(o, -V(*outward), far=0.9)
    if hit is None:
        return None, None
    e = field.voxel * 1.5
    g = V(field.sample(hit + V(e, 0, 0)) - field.sample(hit - V(e, 0, 0)),
          field.sample(hit + V(0, e, 0)) - field.sample(hit - V(0, e, 0)),
          field.sample(hit + V(0, 0, e)) - field.sample(hit - V(0, 0, e)))
    return hit, g / (np.linalg.norm(g) + 1e-9)


def surface_frame(normal, up=(0, 0, 1)):
    """Columns: across, up the surface, out of it."""
    nrm = V(*normal)
    u = V(*up) - nrm * np.dot(V(*up), nrm)
    u /= np.linalg.norm(u)
    x = np.cross(u, nrm)
    return np.stack([x, u, nrm], axis=1)


def jacket_field():
    F = Field((-0.66, -0.26, 0.93), (0.66, 0.21, 1.62), 0.0028, margin=0.03)
    add_all(F, torso_prims(0.024, neck=False))
    for side in "LR":
        add_all(F, arm_prims(0.026, side))
    F.add(RoundCone((0, 0.014, 1.450), (0, 0.010, 1.568), 0.084, 0.076), 0.02)                   # stand collar
    # knitted hem band and cuffs, seams, pockets and the folds of worn leather
    def hem(X, Y, Z):
        ang = np.arctan2(X, Y)
        band = sd.smoothstep(1.035, 1.028, Z)
        return band * (0.0028 + 0.0009 * np.sin(ang * 150))

    F.displace(hem, (-0.3, -0.3, 0.93), (0.3, 0.3, 1.05))
    for side in "LR":
        def cuff(X, Y, Z, side=side):
            t, ang, _ = sleeve_coords(X, Y, Z, side)
            total = np.linalg.norm(J[f"elbow{side}"] - J[f"shoulder{side}"]) + np.linalg.norm(J[f"wrist{side}"] - J[f"elbow{side}"])
            band = sd.smoothstep(total - 0.075, total - 0.068, t)
            return band * (0.0030 + 0.0007 * np.sin(ang * 46))

        def folds(X, Y, Z, side=side):
            t, ang, dist = sleeve_coords(X, Y, Z, side)
            upper = np.linalg.norm(J[f"elbow{side}"] - J[f"shoulder{side}"])
            total = upper + np.linalg.norm(J[f"wrist{side}"] - J[f"elbow{side}"])
            near = sd.smoothstep(0.11, 0.06, dist)
            ramp = sd.smoothstep(0.04, 0.12, t) * sd.smoothstep(total - 0.06, total - 0.085, t)
            elbow = 1.0 + 1.0 * np.exp(-((t - upper) / 0.06) ** 2)
            c, s_ = np.cos(ang), np.sin(ang)
            r = sd.ridged(t / 0.032 + c * 0.7, c * 1.6 + 7.0, s_ * 1.6 + t / 0.09, seed=3 if side == "L" else 4)
            return (r - 0.45) * 0.0042 * elbow * ramp * near

        sh, wr = J[f"shoulder{side}"], J[f"wrist{side}"]
        lo, hi = np.minimum(sh, wr) - 0.12, np.maximum(sh, wr) + 0.12
        F.displace(cuff, lo, hi)
        F.displace(folds, lo, hi)

    def torso_folds(X, Y, Z):
        low = sd.smoothstep(1.20, 1.07, Z) * sd.smoothstep(1.03, 1.06, Z)
        pit = np.exp(-((np.abs(X) - 0.15) / 0.05) ** 2 - ((Z - 1.33) / 0.09) ** 2)
        r = sd.ridged(X / 0.07, Y / 0.07, Z / 0.022, seed=6)
        r2 = sd.ridged((np.abs(X) - Z * 0.6) / 0.03, Y / 0.05, (Z + np.abs(X)) / 0.05, seed=7)
        return (r - 0.45) * 0.0032 * low + (r2 - 0.45) * 0.0035 * pit

    F.displace(torso_folds, (-0.3, -0.3, 0.98), (0.3, 0.3, 1.45))
    F.displace(lambda X, Y, Z: sd.fbm(X / 0.03, Y / 0.03, Z / 0.03, seed=8, octaves=3) * 0.0014)

    inner = Field(F.lo, F.lo + (V(*F.shape) - 1) * F.voxel, F.voxel, margin=0.03)
    add_all(inner, torso_prims(0.011, neck=False))
    for side in "LR":
        add_all(inner, arm_prims(0.013, side))
    inner.add(RoundCone((0, 0.014, 1.44), (0, 0.010, 1.60), 0.071, 0.064), 0.01)
    F.D = sd.smax(F.D, -inner.D, 0.002).astype(np.float32)
    # the hem, the sleeve ends, the open front
    F.keep(halfspace_below(0.985), 0.006)
    for side in "LR":
        a = J[f"wrist{side}"] - J[f"elbow{side}"]
        a /= np.linalg.norm(a)
        F.cut(Box(J[f"wrist{side}"] + a * 0.058, (0.13, 0.06, 0.13), sd.frame_from(a), 0.0), 0.003)
    F.cut(Box((0, -0.21, 1.27), (0.046, 0.19, 0.40), None, 0.012), 0.008)
    F.cut(Ellipsoid((0, -0.21, 1.46), (0.088, 0.20, 0.17)), 0.03)

    metal = []
    for s in (1.0, -1.0):
        # the shoulder seam and the chest yoke
        yoke = [place_on(F, s * x, 1.375 - 0.03 * (x - 0.06) / 0.1)[0] for x in (0.055, 0.09, 0.13, 0.165)]
        for path in (yoke,):
            path = [q for q in path if q is not None]
            if len(path) > 1:
                F.cut(Chain(path, [0.0017] * len(path)), 0.0025, margin=0.01)
        # chest zip pockets: a slit with a zip, a little proud
        zp = [place_on(F, s * 0.098, z)[0] for z in (1.235, 1.27, 1.305, 1.34)]
        zp = [q for q in zp if q is not None]
        if len(zp) > 1:
            F.cut(Chain(zp, [0.0022] * len(zp)), 0.0015, margin=0.01)
            metal.append(("zip", zp))
        # lower flap pockets
        hit, nrm = place_on(F, s * 0.112, 1.105)
        if hit is not None:
            fr = surface_frame(nrm)
            F.add(Box(hit + nrm * 0.0015 + fr[:, 1] * -0.025, (0.060, 0.050, 0.004), fr, 0.004), 0.010)
            F.add(Box(hit + nrm * 0.006 + fr[:, 1] * 0.022, (0.064, 0.024, 0.0035), fr, 0.003), 0.0015)
            metal.append(("snap", [hit + nrm * 0.010 + fr[:, 1] * 0.012]))
    return F, metal


def shirt_field():
    F = Field((-0.27, -0.20, 0.96), (0.27, 0.18, 1.56), 0.0028, margin=0.03)
    add_all(F, torso_prims(0.0065, neck=False))
    F.keep(halfspace_below(1.005), 0.004)
    F.cut(RoundCone((0, 0.014, 1.66), (0, 0.012, 1.43), 0.058, 0.066), 0.004)
    ring = []
    for k in range(25):
        a = 2 * math.pi * k / 24
        ring.append(V(math.sin(a) * 0.068, 0.012 - math.cos(a) * 0.066, 1.476 - 0.014 * max(-math.cos(a), 0) ** 1.5))
    F.add(Chain(ring, [0.0042] * 25), 0.003)
    F.displace(lambda X, Y, Z: (sd.ridged(X / 0.08, Y / 0.08, Z / 0.03, seed=11) - 0.45) * 0.0018 * sd.smoothstep(1.2, 1.05, Z))
    return F


def pants_field():
    F = Field((-0.27, -0.20, 0.09), (0.27, 0.19, 1.07), 0.0028, margin=0.03)
    F.add(Ellipsoid((0, 0.010, 0.985), (0.176, 0.124, 0.12)), 0.0)
    for side in "LR":
        add_all(F, leg_prims(0.020, side, calf_inf=0.030))
        s = 1.0 if side == "L" else -1.0
        F.add(RoundCone(J[f"knee{side}"], J[f"ankle{side}"] + V(0, 0, 0.08), 0.068, 0.066), 0.03)
    F.keep(halfspace_above(1.048), 0.003)
    F.keep(halfspace_below(0.165), 0.004)

    def wrinkles(X, Y, Z):
        stack = sd.smoothstep(0.33, 0.18, Z)
        knee = np.exp(-((Z - 0.50) / 0.07) ** 2)
        hip = np.exp(-((Z - 0.90) / 0.05) ** 2) * sd.smoothstep(0.0, -0.06, Y)
        r = sd.ridged(X / 0.06, Y / 0.06, Z / 0.020, seed=12)
        return (r - 0.45) * (0.0045 * stack + 0.0030 * knee + 0.0025 * hip + 0.0008)

    F.displace(wrinkles)
    F.displace(lambda X, Y, Z: sd.fbm(X / 0.05, Y / 0.05, Z / 0.05, seed=13, octaves=3) * 0.0007)
    for s in (1.0, -1.0):
        # cargo pockets on the outside of the thighs, with a flap
        hit, nrm = place_on_side(F, s, 0.665)
        if hit is not None:
            fr = surface_frame(nrm)
            F.add(Box(hit - nrm * 0.002, (0.058, 0.074, 0.0055), fr, 0.005), 0.012)
            F.cut(Box(hit + nrm * 0.009 + fr[:, 0] * 0.0, (0.050, 0.064, 0.0012), fr, 0.001), 0.001)
            hit2, nrm2 = place_on_side(F, s, 0.752)
            if hit2 is not None:
                fr2 = surface_frame(nrm2)
                F.add(Box(hit2 + nrm2 * 0.006, (0.064, 0.024, 0.0035), fr2, 0.003), 0.0015)
        # front pockets' openings
        opening = [q for q in (place_on(F, s * x, z)[0] for x, z in ((0.075, 1.035), (0.115, 0.985), (0.14, 0.95))) if q is not None]
        if len(opening) > 1:
            F.cut(Chain(opening, [0.0016] * len(opening)), 0.002, margin=0.01)
    F.cut(Chain([q for q in (place_on(F, 0.012, z)[0] for z in (1.03, 0.97, 0.93, 0.905)) if q is not None], [0.0015] * 4), 0.002,
          margin=0.01)
    return F


def place_on_side(F, s, z):
    leg = J["kneeL"] if s > 0 else J["kneeR"]
    hip = J["hipL"] if s > 0 else J["hipR"]
    t = (hip[2] - z) / (hip[2] - leg[2])
    c = hip + (leg - hip) * t
    o = c + V(s * 0.4, 0.0, 0.0)
    hit = F.surface(o, V(-s, 0.0, 0.0), far=0.6)
    if hit is None:
        return None, None
    e = F.voxel * 1.5
    g = V(F.sample(hit + V(e, 0, 0)) - F.sample(hit - V(e, 0, 0)), F.sample(hit + V(0, e, 0)) - F.sample(hit - V(0, e, 0)),
          F.sample(hit + V(0, 0, e)) - F.sample(hit - V(0, 0, e)))
    return hit, g / np.linalg.norm(g)


def belt_field():
    F = Field((-0.22, -0.16, 0.99), (0.22, 0.16, 1.06), 0.0022, margin=0.02)
    F.add(Ellipsoid((0, 0.010, 0.99), (0.181, 0.128, 0.12)))
    F.keep(Func(lambda X, Y, Z: np.abs(Z - 1.026) - 0.0165 + 0 * X * Y, (-1, -1, -1), (1, 1, 2)), 0.0015)
    return F


def boots_field():
    F = Field((-0.20, -0.25, -0.005), (0.20, 0.12, 0.25), 0.0024, margin=0.03)
    laces = []
    for s in (1.0, -1.0):
        x = 0.118 * s
        F.add(RoundCone((x, 0.022, 0.210), (x, 0.020, 0.070), 0.057, 0.059))
        F.add(Box((x + 0.003 * s, -0.058, 0.052), (0.047, 0.125, 0.040), None, 0.036), 0.03)
        F.add(Ellipsoid((x + 0.004 * s, -0.168, 0.042), (0.048, 0.048, 0.036)), 0.02)
        F.add(Ellipsoid((x, 0.058, 0.058), (0.045, 0.044, 0.052)), 0.02)
        F.add(Box((x + 0.003 * s, -0.058, 0.0165), (0.053, 0.137, 0.0165), None, 0.012), 0.004)
        ring = [V(x + math.sin(2 * math.pi * k / 20) * 0.059, 0.021 - math.cos(2 * math.pi * k / 20) * 0.059, 0.209) for k in range(21)]
        F.add(Chain(ring, [0.0075] * 21), 0.004)
        F.add(Chain([V(x, -0.045 - 0.12 * t, 0.205 - 0.12 * t) for t in (0, 0.5, 1)], [0.024, 0.026, 0.02]), 0.012)  # tongue
        pts = []
        for k in range(8):
            z = 0.185 - k * 0.018
            hit, nrm = place_on(F, x + (0.016 if k % 2 else -0.016), z)
            if hit is not None:
                pts.append(hit + nrm * 0.001)
        laces.append(pts)
    F.keep(halfspace_below(0.0))
    F.displace(lambda X, Y, Z: sd.smoothstep(0.012, 0.004, Z) * (np.sign(np.sin(Y * 260) * np.sin(X * 300)) * 0.0012))
    F.displace(lambda X, Y, Z: sd.fbm(X / 0.02, Y / 0.02, Z / 0.02, seed=14, octaves=3) * 0.0010)
    for pts in laces:
        for k in range(len(pts) - 1):
            F.add(Capsule(pts[k], pts[k + 1], 0.0026), 0.001, margin=0.006)
    return F


def metal_parts(jacket_metal):
    """Zips, snaps, the belt buckle and the watch, as small meshes (one gunmetal material)."""
    F = Field((-0.66, -0.20, 0.95), (0.66, 0.10, 1.45), 0.0012, margin=0.006)
    for kind, pts in jacket_metal:
        if kind == "zip":
            F.add(Chain(pts, [0.0016] * len(pts)), 0.0, margin=0.006)
            F.add(Box(pts[0] + V(0, -0.003, -0.008), (0.004, 0.0015, 0.008), None, 0.0012), 0.0, margin=0.006)
        else:
            F.add(Sphere(pts[0], 0.0042), 0.0, margin=0.006)
    F.add(Box((0, -0.124, 1.026), (0.026, 0.004, 0.019), None, 0.003), margin=0.006)
    F.cut(Box((0, -0.128, 1.026), (0.019, 0.006, 0.012), None, 0.002), margin=0.006)
    # the watch, on his left wrist
    a, p, n = hand_frame("L")
    w = J["wristL"] - a * 0.006
    ring = []
    for k in range(25):
        t = 2 * math.pi * k / 24
        ring.append(w + p * math.cos(t) * 0.0305 + n * math.sin(t) * 0.0215)
    F.add(Chain(ring, [0.0038] * 25), 0.0, margin=0.006)
    F.add(Box(w - n * 0.024, (0.0055, 0.016, 0.016), np.stack([a, p, n], 1), 0.004), 0.002, margin=0.006)
    return F


# ====================================================================== meshes
SCULPT = bpy.data.collections.new("Sculpt")
GAME = bpy.data.collections.new("Player")


def mesh_object(name, points, faces, collection):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points.tolist(), [], faces)
    mesh.validate()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # keep only the biggest pieces (floating crumbs of the noise go)
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def from_field(name, field, collection, adaptivity=0.0):
    points, faces = field.mesh(adaptivity)
    obj = mesh_object(name, points, faces, collection)
    print(f"PLAYER {name}: {len(obj.data.vertices)} verts")
    return obj


def eye_mesh(name, side, collection):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=24, radius=0.0118, calc_uvs=False)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    uv = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        poly.use_smooth = True
        for li in poly.loop_indices:
            co = mesh.vertices[mesh.loops[li].vertex_index].co
            uv.data[li].uv = (0.5 + co.x / 0.0236 * 0.98, 0.5 + co.z / 0.0236 * 0.98)
    # bulge of the cornea, at the front (-Y)
    for v in mesh.vertices:
        if v.co.y < -0.0085:
            v.co.y -= (abs(v.co.y) - 0.0085) * 0.6
    mesh.transform(Matrix.Translation(Vector(J[f"eye{side}"])))
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


scene = bpy.context.scene
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
scene.collection.children.link(SCULPT)
scene.collection.children.link(GAME)

print("PLAYER head")
head = head_field()
hair, beard, clumps = hair_and_beard(head)
print(f"PLAYER {clumps} hair clumps")
hi = {"Head": from_field("Head_HD", head, SCULPT), "Hair": from_field("Hair_HD", hair, SCULPT),
      "Beard": from_field("Beard_HD", beard, SCULPT)}
eyes = [eye_mesh("Player_Eye_L", "L", GAME), eye_mesh("Player_Eye_R", "R", GAME)]
if ONLY != "head":
    for side in "LR":
        hi[f"Hand_{side}"] = from_field(f"Hand_{side}_HD", hand_field(side), SCULPT)
    jacket, metal = jacket_field()
    hi["Jacket"] = from_field("Jacket_HD", jacket, SCULPT)
    hi["Shirt"] = from_field("Shirt_HD", shirt_field(), SCULPT)
    hi["Pants"] = from_field("Pants_HD", pants_field(), SCULPT)
    hi["Belt"] = from_field("Belt_HD", belt_field(), SCULPT)
    hi["Boots"] = from_field("Boots_HD", boots_field(), SCULPT)
    hi["Metal"] = from_field("Metal_HD", metal_parts(metal), SCULPT)
    proxy = from_field("Body_Proxy", proxy_field(), SCULPT)

exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_player_finish.py")).read())
