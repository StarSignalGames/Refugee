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
      PLAYER_NOTE="..."         what changed, for the update log (scenes/Characters/Player/UPDATES.md, see player_updates.py).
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
import jacket_detail as jd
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
    shoulder = V(0.172 * s, 0.010, 1.438)
    elbow = shoulder + V(ARM[0] * s, 0, ARM[2]) * 0.290 + V(0, 0.012, 0)
    wrist = elbow + V(ARM[0] * s, 0, ARM[2]) * 0.255 + V(0, -0.012, 0)
    J.update({
        f"clavicle{side}": V(0.020 * s, -0.020, 1.450), f"shoulder{side}": shoulder, f"elbow{side}": elbow, f"wrist{side}": wrist,
        f"hip{side}": V(0.095 * s, 0.000, 0.940), f"knee{side}": V(0.105 * s, -0.014, 0.505), f"ankle{side}": V(0.115 * s, 0.022, 0.085),
        f"ball{side}": V(0.120 * s, -0.120, 0.025), f"toe{side}": V(0.122 * s, -0.192, 0.022),
        f"eye{side}": V(0.0322 * s, -0.0690, 1.6920),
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
    # An average build: shoulders about two heads wide, sloping from the neck; a flat chest; a waist little narrower than
    # the chest and hips.
    out = [
        (Ellipsoid((0, 0.006, 1.320), (0.146 + inf, 0.096 + inf, 0.165 + inf)), 0.0),     # rib cage
        (Ellipsoid((0, 0.022, 1.360), (0.148 + inf, 0.082 + inf, 0.105 + inf)), 0.04),    # upper back
        (Ellipsoid((0, -0.006, 1.155), (0.146 + inf, 0.101 + inf, 0.150 + inf)), 0.05),   # belly and flanks
        (Ellipsoid((0, 0.010, 0.985), (0.150 + inf, 0.100 + inf, 0.110 + inf)), 0.05),    # hips
    ]
    for s in (1.0, -1.0):
        out += [
            (Ellipsoid((0.062 * s, -0.050, 1.355), (0.068 + inf, 0.036 + inf, 0.052 + inf)), 0.035),               # chest
            (RoundCone((0.040 * s, 0.018, 1.462), (0.158 * s, 0.012, 1.428), 0.052 + inf * 0.5, 0.041 + inf * 0.55), 0.045),
        ]
    if neck:
        out.append((RoundCone((0, 0.016, 1.625), (0, 0.012, 1.40), 0.054 + inf, 0.062 + inf), 0.04))
    return out


def arm_prims(inf, side, to_wrist=True):
    sh, el, wr = J[f"shoulder{side}"], J[f"elbow{side}"], J[f"wrist{side}"]
    down = (el - sh) / np.linalg.norm(el - sh)
    out = [
        (Ellipsoid(sh + down * 0.045, (0.036 + inf, 0.070, 0.038 + inf), sd.frame_from(down)), 0.035),       # deltoid
        (RoundCone(sh, el, 0.041 + inf, 0.032 + inf), 0.03),
        (RoundCone(el, wr, 0.034 + inf, 0.024 + inf), 0.03),
        (Ellipsoid(el * 0.72 + wr * 0.28, (0.035 + inf, 0.066, 0.030 + inf), sd.frame_from(wr - el)), 0.03),
    ]
    return out


def leg_prims(inf, side, calf_inf=None):
    calf_inf = inf if calf_inf is None else calf_inf
    hp, kn, an = J[f"hip{side}"], J[f"knee{side}"], J[f"ankle{side}"]
    s = 1.0 if side == "L" else -1.0
    return [
        (RoundCone(hp, kn, 0.077 + inf, 0.052 + inf), 0.04),
        (Ellipsoid(hp * 0.5 + kn * 0.5 + V(0.01 * s, -0.010, 0), (0.066 + inf, 0.17, 0.068 + inf), sd.frame_from(kn - hp, (0, -1, 0))), 0.04),
        (Ellipsoid(V(0.068 * s, 0.048, 0.93), (0.068 + inf, 0.054 + inf, 0.088 + inf)), 0.04),
        (RoundCone(kn, an + V(0, 0, 0.03), 0.052 + calf_inf, 0.036 + calf_inf), 0.03),
        (Ellipsoid(kn * 0.68 + an * 0.32 + V(0, 0.016, 0), (0.046 + calf_inf, 0.12, 0.048 + calf_inf), sd.frame_from(an - kn, (0, -1, 0))), 0.03),
    ]


def add_all(field, prims):
    for prim, k in prims:
        field.add(prim, k)


# ====================================================================== the head
# The head is sculpted at these heights, then lowered by HEAD_DROP with its hair and eyes when the build is done (a
# shorter neck): see make_player_finish.py, before the rig.
HEAD_DROP = 0.030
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
        half = 78.0
        u = np.clip(h / half, -1.2, 1.2)
        top = 20.0 * np.clip(1 - u * u, 0, 1) ** 0.62 * (1 - 0.20 * u) + 3.5 * u
        bottom = -22.0 * np.clip(1 - u * u, 0, 1) ** 0.70 * (1 + 0.14 * u) + 3.5 * u
        mid, span = (top + bottom) * 0.5, np.maximum((top - bottom) * 0.5, 0.01)
        inside = np.maximum(np.abs(h) / half, np.abs(v - mid) / span) - 1.0
        return np.maximum(r - 0.0190, inside * r * 0.6)
    return Func(fn, e - 0.02, e + 0.02)


def ear_frame(s):
    """The ear's root (its front edge, where it meets the head) and its axes: back along the ear, up it, and out of it."""
    root = V(0.0690 * s, -0.002, 1.678)
    flare = math.radians(17)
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
        return root + (back * a + up * b) * 0.94 + out * n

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


# The head's base shape: for each height, half a cross-section as points from the front middle round to the back middle:
# (z, front y, front plane, front corner, side front, widest, back corner, back y). One smooth surface through them all,
# so the cheeks, temples and jaw are planes, not a pile of forms. Face to the chin 232 mm below the crown, 140 mm across the
# cheekbones, 108 mm across the jaw's angles (average adult male measures).
HEAD_SECTIONS = [
    (1.576, -0.085, (0.0140, -0.0835), (0.0210, -0.0710), (0.0250, -0.0530), (0.0340, -0.026), (0.032, 0.002), 0.012),
    (1.584, -0.0935, (0.0163, -0.0915), (0.0250, -0.0765), (0.0322, -0.0550), (0.0429, -0.026), (0.04, 0.006), 0.016),
    (1.593, -0.096, (0.0178, -0.093), (0.0292, -0.0781), (0.0406, -0.0553), (0.0503, -0.018), (0.045, 0.012), 0.022),
    (1.603, -0.0905, (0.0185, -0.0885), (0.0314, -0.0763), (0.0465, -0.0562), (0.0548, -0.012), (0.048, 0.02), 0.03),
    (1.615, -0.0925, (0.0180, -0.0895), (0.0313, -0.0758), (0.0498, -0.0574), (0.0574, -0.012), (0.05, 0.025), 0.04),
    (1.624, -0.093, (0.0190, -0.09), (0.0320, -0.0763), (0.0520, -0.0593), (0.0598, -0.012), (0.052, 0.032), 0.05),
    (1.634, -0.0955, (0.0190, -0.092), (0.0327, -0.0767), (0.0543, -0.0614), (0.0622, -0.012), (0.055, 0.04), 0.058),
    (1.645, -0.093, (0.0200, -0.09), (0.0353, -0.0761), (0.0552, -0.0611), (0.0640, -0.01), (0.058, 0.048), 0.067),
    (1.66, -0.09, (0.0210, -0.0875), (0.0412, -0.0758), (0.0585, -0.0600), (0.0670, -0.008), (0.063, 0.055), 0.081),
    (1.674, -0.087, (0.0190, -0.0835), (0.0456, -0.0751), (0.0635, -0.0550), (0.0698, -0.006), (0.068, 0.062), 0.092),
    (1.692, -0.0875, (0.0170, -0.079), (0.0462, -0.0732), (0.0609, -0.0536), (0.0701, 0.0), (0.072, 0.065), 0.1),
    (1.702, -0.0895, (0.0190, -0.0845), (0.0466, -0.0767), (0.0604, -0.0539), (0.0706, 0.002), (0.074, 0.066), 0.102),
    (1.712, -0.093, (0.0220, -0.0915), (0.0459, -0.0823), (0.0606, -0.0542), (0.0728, 0.004), (0.0755, 0.066), 0.104),
    (1.725, -0.0915, (0.0240, -0.0895), (0.0460, -0.0795), (0.0621, -0.0520), (0.0762, 0.01), (0.0765, 0.064), 0.105),
    (1.745, -0.0875, (0.0260, -0.085), (0.0480, -0.0745), (0.0640, -0.0500), (0.0790, 0.012), (0.074, 0.062), 0.103),
    (1.765, -0.078, (0.0270, -0.075), (0.0470, -0.0645), (0.0631, -0.0400), (0.0747, 0.012), (0.068, 0.058), 0.095),
    (1.785, -0.059, (0.0260, -0.056), (0.0430, -0.0460), (0.0542, -0.0250), (0.0633, 0.012), (0.056, 0.048), 0.081),
    (1.798, -0.038, (0.0220, -0.035), (0.0340, -0.0270), (0.0430, -0.0110), (0.0480, 0.012), (0.043, 0.037), 0.06),
    (1.8065, -0.012, (0.0090, -0.01), (0.0140, -0.0060), (0.0190, 0.0030), (0.0210, 0.012), (0.019, 0.023), 0.034),
]


def pchip(x, y, xq):
    """Monotone cubic interpolation of the columns of y over x (no overshoot between the given heights)."""
    h = np.diff(x)[:, None]
    d = np.diff(y, axis=0) / h
    m = np.zeros_like(y)
    w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    same = d[:-1] * d[1:] > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        m[1:-1] = np.where(same, (w1 + w2) / (w1 / np.where(same, d[:-1], 1) + w2 / np.where(same, d[1:], 1)), 0.0)
    m[0], m[-1] = d[0], d[-1]
    k = np.clip(np.searchsorted(x, xq) - 1, 0, len(x) - 2)
    hk = (x[k + 1] - x[k])[:, None]
    t = np.clip((xq - x[k])[:, None] / hk, 0.0, 1.0)
    return ((2 * t**3 - 3 * t**2 + 1) * y[k] + (t**3 - 2 * t**2 + t) * hk * m[k]
            + (-2 * t**3 + 3 * t**2) * y[k + 1] + (t**3 - t**2) * hk * m[k + 1])


def head_loft():
    """HEAD_SECTIONS as a distance function: the radius about the head's upright axis, tabled by height and angle."""
    thetas = np.linspace(0.0, math.pi, 241)                       # 0 at the front, pi at the back
    zs = np.array([r[0] for r in HEAD_SECTIONS])
    radii = []
    for z, yf, p1, p2, p3, p4, p5, yb in HEAD_SECTIONS:
        wide = np.interp(z, [1.576, 1.595, 1.625, 1.665, 1.700, 1.750], [1.07, 1.08, 1.075, 1.045, 1.030, 1.015])
        p1, p2, p3, p4, p5 = [(x * wide, y) for x, y in (p1, p2, p3, p4, p5)]
        half = [(0.0, yf), p1, p2, p3, p4, p5, (0.0, yb)]
        pts = np.array([(-p1[0], p1[1])] + half + [(-p5[0], p5[1])])
        curve = []
        for i in range(1, len(pts) - 2):                          # a Catmull-Rom curve through them, mirrored at the ends
            a, b, c, d = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
            for t in np.linspace(0, 1, 40, endpoint=False):
                curve.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3))
        curve.append(pts[-2])
        curve = np.array(curve)
        angle = np.arctan2(np.maximum(curve[:, 0], 0.0), -curve[:, 1])
        order = np.argsort(angle)
        radii.append(np.interp(thetas, angle[order], np.hypot(curve[order, 0], curve[order, 1])))
    dz = 0.0005
    fine = np.arange(zs[0], zs[-1] + dz / 2, dz)
    table = pchip(zs, np.array(radii), fine)
    slope_z = np.gradient(table, dz, axis=0)
    slope_a = np.gradient(table, thetas[1] - thetas[0], axis=1) / np.maximum(table, 0.01)
    stretch = np.sqrt(1.0 + np.minimum(slope_z**2, 25.0) + slope_a**2)

    def look(a, zi, ti):
        i, j = np.floor(zi).astype(np.int64), np.floor(ti).astype(np.int64)
        i, j = np.clip(i, 0, a.shape[0] - 2), np.clip(j, 0, a.shape[1] - 2)
        fz, ft = np.clip(zi - i, 0, 1), np.clip(ti - j, 0, 1)
        return ((a[i, j] * (1 - ft) + a[i, j + 1] * ft) * (1 - fz) + (a[i + 1, j] * (1 - ft) + a[i + 1, j + 1] * ft) * fz)

    def distance(X, Y, Z):
        X, Y, Z = np.broadcast_arrays(X, Y, Z)
        theta = np.arctan2(np.abs(X), -Y)
        zi, ti = (Z - fine[0]) / dz, theta / (thetas[1] - thetas[0])
        d = (np.hypot(X, Y) - look(table, zi, ti)) / look(stretch, zi, ti)
        d = np.maximum(d, Z - zs[-1])
        under = zs[0] - 0.001 + np.maximum(Y + 0.080, 0.0) * 0.30        # under the jaw: rising from the chin to its angles
        return sd.smax(d, under - Z, 0.006)

    return Func(distance, (-0.085, -0.100, 1.565), (0.085, 0.110, 1.810))


def head_field():
    F = Field(HEAD_LO, HEAD_HI, VOX_FINE, margin=0.03)
    F.add(head_loft())
    # eyes: a shallow socket, lids over the eyeball, a heavy fold above and the opening they leave
    for s in (1, -1):
        e = J["eyeL"] * V(s, 1, 1)

        def at(x, y, z):
            return e + V(x * s, y, z)

        F.add(Chain([(0.010 * s, -0.0885, 1.7065), (0.026 * s, -0.0905, 1.7085), (0.044 * s, -0.0840, 1.7080), (0.057 * s, -0.0725, 1.7035)],
                    [0.0050, 0.0059, 0.0053, 0.0030]), 0.012)                                              # the brow's ridge
        F.cut(Ellipsoid(at(-0.001, -0.0155, 0.0010), (0.0170, 0.0085, 0.0100)), 0.009)
        F.add(Sphere(e, 0.0131), 0.0075)
        F.add(Chain([at(-0.0135, -0.0085, 0.0048), at(-0.005, -0.0120, 0.0080), at(0.005, -0.0116, 0.0085), at(0.0155, -0.0070, 0.0052)],
                    [0.0013, 0.0019, 0.0022, 0.0019]), 0.0055)                                              # the upper lid's fold
        F.add(Chain([at(-0.012, -0.0086, -0.0044), at(-0.002, -0.0112, -0.0073), at(0.009, -0.0100, -0.0064), at(0.014, -0.0068, -0.0030)],
                    [0.0010, 0.0012, 0.0012, 0.0010]), 0.0050)                                              # the lower lid's edge
        F.cut(eye_opening(e, s), 0.0008, margin=0.004)
        # the upper lid's crease, the heavy fold of skin over it (lower towards the temple), and the furrow under the lower lid
        F.cut(Chain([at(-0.0125, -0.0115, 0.0072), at(-0.003, -0.0142, 0.0103), at(0.007, -0.0133, 0.0103), at(0.0160, -0.0085, 0.0068)],
                    [0.0005, 0.0009, 0.0009, 0.0005]), 0.0022)
        F.add(Chain([at(-0.010, -0.0098, 0.0128), at(0.000, -0.0122, 0.0138), at(0.010, -0.0118, 0.0124), at(0.0175, -0.0075, 0.0072)],
                    [0.0012, 0.0022, 0.0027, 0.0016]), 0.0040)
        F.cut(Chain([at(-0.0135, -0.0100, -0.0075), at(-0.004, -0.0135, -0.0118), at(0.007, -0.0122, -0.0115), at(0.0150, -0.0085, -0.0070)],
                    [0.0004, 0.0008, 0.0007, 0.0003]), 0.0035)
        # the cheekbone and the temple's hollow
        F.add(Ellipsoid((0.0450 * s, -0.0640, 1.6665), (0.0125, 0.0060, 0.0072)), 0.022)
        F.add(Ellipsoid((0.0560 * s, -0.0570, 1.7020), (0.0070, 0.0120, 0.0110)), 0.016)                   # the orbit's outer rim
    F.add(Ellipsoid((0, -0.0885, 1.7075), (0.0085, 0.0050, 0.0065)), 0.011)                                  # between the brows
    # nose: a straight bridge, a rounded tip, wings and nostrils
    F.add(RoundCone((0, -0.0865, 1.6990), (0, -0.1080, 1.6600), 0.0050, 0.0058), 0.008)
    F.add(RoundCone((0, -0.0800, 1.6850), (0, -0.0935, 1.6560), 0.0075, 0.0108), 0.009)                      # its sides
    F.add(Ellipsoid((0, -0.0945, 1.6800), (0.0056, 0.0056, 0.0100)), 0.006)                                  # the bone's end
    for s in (1, -1):
        F.add(Sphere((0.0030 * s, -0.1078, 1.6560), 0.0060), 0.0040)
    for s in (1, -1):
        F.add(Ellipsoid((0.0112 * s, -0.0972, 1.6520), (0.0058, 0.0080, 0.0056)), 0.005)
    F.add(RoundCone((0, -0.1080, 1.6505), (0, -0.0950, 1.6465), 0.0034, 0.0032), 0.004)
    for s in (1, -1):
        F.cut(Ellipsoid((0.0068 * s, -0.1018, 1.6455), (0.0032, 0.0052, 0.0022)), 0.0014)
        F.cut(Chain([(0.0095 * s, -0.1050, 1.6592), (0.0168 * s, -0.1000, 1.6598), (0.0202 * s, -0.0932, 1.6535), (0.0180 * s, -0.0925, 1.6468)],
                    [0.0004, 0.0009, 0.0010, 0.0005]), 0.0022)
    # mouth: two lips curving back to the corners (a cupid's bow in the upper one), the line between them
    F.add(Chain([(-0.0272, -0.0845, 1.6234), (-0.0160, -0.0935, 1.6272), (-0.0058, -0.0968, 1.6296), (0, -0.0963, 1.6280),
                 (0.0058, -0.0968, 1.6296), (0.0160, -0.0935, 1.6272), (0.0272, -0.0845, 1.6234)],
                [0.0013, 0.0036, 0.0040, 0.0037, 0.0040, 0.0036, 0.0013]), 0.0026)
    F.add(Chain([(-0.0262, -0.0842, 1.6226), (-0.0125, -0.0928, 1.6172), (0, -0.0948, 1.6162), (0.0125, -0.0928, 1.6172), (0.0262, -0.0842, 1.6226)],
                [0.0013, 0.0050, 0.0055, 0.0050, 0.0013]), 0.0028)
    F.cut(Chain([(-0.0290, -0.0855, 1.6230), (-0.0145, -0.0975, 1.6234), (-0.005, -0.1000, 1.6238), (0, -0.0998, 1.6230), (0.005, -0.1000, 1.6238),
                 (0.0145, -0.0975, 1.6234), (0.0290, -0.0855, 1.6230)], [0.0006, 0.0009, 0.0010, 0.0010, 0.0010, 0.0009, 0.0006]), 0.0009)
    for s in (1, -1):
        F.cut(Sphere((0.0292 * s, -0.0862, 1.6224), 0.0016), 0.0030)
        F.add(Capsule((0.0042 * s, -0.0958, 1.6408), (0.0055 * s, -0.0966, 1.6322), 0.0009), 0.0032)
    F.cut(Capsule((0, -0.0975, 1.6420), (0, -0.0985, 1.6335), 0.0014), 0.0035)                                # philtrum
    for s in (1, -1):
        F.cut(Chain([(0.0190 * s, -0.0965, 1.6530), (0.0280 * s, -0.0890, 1.6390), (0.0330 * s, -0.0825, 1.6250)],
                    [0.0005, 0.0007, 0.0004]), 0.008)                                                          # nasolabial fold
        F.cut(Capsule((0.003 * s, -0.0990, 1.7130), (0.004 * s, -0.0960, 1.7000), 0.0006), 0.003)             # the frown lines
    # ears
    for s in (1, -1):
        add_ear(F, s)
    # neck: tucked up inside the jaw and skull, thick as a man's
    F.add(RoundCone((0, 0.030, 1.640), (0, 0.016, 1.52), 0.042, 0.053), 0.010)
    F.add(RoundCone((0, 0.016, 1.52), (0, 0.012, 1.43), 0.056, 0.058), 0.02)
    for s in (1, -1):
        F.add(RoundCone((0.040 * s, 0.032, 1.598), (0.016 * s, -0.034, 1.470), 0.0070, 0.011), 0.014)
        F.add(RoundCone((0.026 * s, 0.036, 1.555), (0.050 * s, 0.026, 1.485), 0.022, 0.014), 0.022)
    F.add(Ellipsoid((0, -0.037, 1.553), (0.007, 0.006, 0.010)), 0.012)
    F.keep(halfspace_below(1.438 + HEAD_DROP))          # (any lower or wider, it shows through the jacket when the head tips)

    # skin: forehead lines, crow's feet and the unevenness of a weathered face
    def lines(X, Y, Z):
        mask = sd.smoothstep(-0.050, -0.070, Y) * sd.smoothstep(1.722, 1.730, Z) * sd.smoothstep(1.768, 1.757, Z)
        mask = mask * sd.smoothstep(0.050, 0.030, np.abs(X))
        wave = np.sin((Z - 1.70) * 2 * np.pi / 0.0095 + np.sin(X * 90) * 0.9)
        return 0.00010 * np.maximum(wave, 0) ** 3 * mask

    F.displace(lines, (-0.06, -0.12, 1.715), (0.06, -0.04, 1.775))

    def crows(X, Y, Z):
        ax = np.abs(X)
        r = np.sqrt((ax - 0.050) ** 2 + (Z - 1.693) ** 2)
        ang = np.arctan2(Z - 1.693, ax - 0.050)
        mask = sd.smoothstep(0.004, 0.008, r) * sd.smoothstep(0.022, 0.012, r) * sd.smoothstep(0.044, 0.050, ax)
        return 0.00018 * np.maximum(np.sin(ang * 9), 0) ** 4 * mask

    F.displace(crows, (-0.08, -0.09, 1.67), (0.08, -0.03, 1.72))
    F.displace(lambda X, Y, Z: sd.fbm(X / 0.010, Y / 0.010, Z / 0.010, 3) * 0.00035)
    return F


GUIDES = []          # the locks' centre lines, for the strand cards (make_player_strands.py): (points, width, layer, azimuth)


def hair_and_beard(head):
    """The scalp's cap, the beard's base and the lines the hair is combed along, grown out of the head's surface."""
    H = head.copy()
    centre = V(0, 0.012, 1.712)

    hairline_pts = [(0, 1.760), (12, 1.762), (24, 1.767), (36, 1.779), (48, 1.770), (60, 1.735), (72, 1.716), (86, 1.708), (100, 1.708), (112, 1.692),
                    (135, 1.640), (180, 1.622)]

    def hairline(theta):
        return np.interp(theta, [p[0] for p in hairline_pts], [p[1] for p in hairline_pts])

    def theta_of(X, Y):
        return np.degrees(np.abs(np.arctan2(X, -(Y - 0.012))))

    # a thin base under the locks, so no scalp shows between them
    sl = H.all()
    X, Y, Z = H.coords(sl)
    region = hairline(theta_of(X, Y)) + 0.007 - Z             # outside below the hairline: the strands make the edge itself
    H.D = sd.smax(head.D - 0.0022, region, 0.004).astype(np.float32)

    # the locks, each a line laid along the scalp from its root to its tip (drawn as strand cards)
    def project(p, off):
        d = p - centre
        d /= np.linalg.norm(d)
        r = 0.09
        for _ in range(6):
            r -= head.sample(centre + d * r) - off
        return centre + d * r

    def flow(p):
        back = sd.smoothstep(-0.040, 0.065, p[1])
        f = V(0.10 * np.sign(p[0]), 1.0, 0.20 - 1.5 * back)                            # combed straight back, then down the back
        side = sd.smoothstep(0.048, 0.072, abs(p[0]))
        return f * (1 - side) + V(0.0, 0.85, -0.45) * side

    rng = random.Random(17)
    groups = [  # (count, azimuth range, start above the hairline, length, root width, thickness, lift, layer)
        (56, (-42, 42), (0.002, 0.012), (0.090, 0.130), (0.0050, 0.0068), 0.0024, 0.0016, 2),   # the front, swept back
        (70, (-60, 60), (0.020, 0.062), (0.080, 0.115), (0.0050, 0.0070), 0.0022, 0.0010, 2),   # the top
        (70, (38, 122), (0.002, 0.030), (0.055, 0.090), (0.0055, 0.0075), 0.0024, 0.0010, 1),   # the sides, back over the ears
        (40, (112, 180), (0.006, 0.060), (0.050, 0.085), (0.0060, 0.0080), 0.0026, 0.0008, 1),  # the back, down to the nape
        (60, (-180, 180), (0.006, 0.075), (0.045, 0.075), (0.0080, 0.0110), 0.0034, 0.0012, 0), # underlayer fill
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
            base = 0.0006 + layer * 0.0007
            phase, wave = rng.uniform(0, 1.2), rng.uniform(0.0006, 0.0014)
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
                q = pts[-1] + heading * (length / steps) + lat * (math.sin(phase + u * 7.5) * wave * (1.0 / steps) * 6)
                off = base + lift * math.sin(min(u / 0.35, 1.0) * math.pi / 2) * (1.0 - 0.6 * u) + 0.0003 * u ** 3
                q = project(q, off)
                if k > 3 and q[2] < hairline(abs(math.degrees(math.atan2(q[0], -(q[1] - 0.012))))) - 0.012:
                    break
                pts.append(q)
            if len(pts) < 4:
                continue
            GUIDES.append((np.array(pts), width, layer, abs(theta)))
            clumps += 1
    H.displace(lambda X, Y, Z: (sd.value_noise(X / 0.0015, Y / 0.02, Z / 0.0025, 9) - 0.5) * 0.0006)

    # the beard: short and full, from the sideburns round the jaw and chin, with a moustache, clear of the lips
    B = head.copy()
    X, Y, Z = B.coords(B.all())
    ax = np.abs(X)
    top = np.interp(ax, [0.000, 0.012, 0.026, 0.036, 0.048, 0.060, 0.067, 0.072],
                    [1.6420, 1.6430, 1.6385, 1.6320, 1.6370, 1.6530, 1.6850, 1.7120])          # the cheek line
    under = 1.5590 + np.maximum(Y + 0.080, 0.0) * 0.52                                          # how far down the throat
    region = sd.smax(sd.smax(Z - top, under - Z, 0.006), Y + 0.004 + 0.012 * sd.smoothstep(1.640, 1.600, Z), 0.006)
    lips = np.sqrt((X / 0.0288) ** 2 + ((Z - 1.6218) / 0.0078) ** 2)
    feather = sd.smoothstep(0.0, 0.009, -region) * sd.smoothstep(0.95, 1.35, lips)
    chin = np.exp(-((X / 0.032) ** 2 + ((Z - 1.585) / 0.022) ** 2))
    tache = np.exp(-((X / 0.026) ** 2 + ((Z - 1.6355) / 0.0065) ** 2))
    tb = 0.0003 + feather * (0.0004 + 0.0014 * chin + 0.0008 * tache)
    B.D = sd.smax(head.D - tb, region, 0.002).astype(np.float32)
    B.cut(Ellipsoid((0, -0.1030, 1.6212), (0.0250, 0.014, 0.0080)), 0.002)
    B.displace(lambda X, Y, Z: (sd.value_noise(X / 0.0015, Y / 0.0015, Z / 0.0040, 21) - 0.5) * 0.0011)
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
    F.add(Box(L(0.050, 0.001, 0.0), (0.044, 0.039, 0.0114), axes, 0.0104), 0.012)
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
        F.add(Capsule(L(0.004, v0 * 0.5, -0.0108), L(0.075, v0, -0.0098), 0.0014), 0.005)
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
    """The leather jacket: (outer shell, metal fittings, inner field, sleeve layouts)."""
    F = Field((-0.66, -0.26, 0.93), (0.66, 0.21, 1.62), 0.0022, margin=0.03)
    add_all(F, torso_prims(0.0215, neck=False))
    for side in "LR":
        add_all(F, arm_prims(0.0155, side))
    F.add(RoundCone((0, 0.014, 1.440), (0, 0.012, 1.522), 0.082, 0.074), 0.02)                   # stand collar
    for s in (1.0, -1.0):                                                    # the shoulders' line, padded out by the leather
        F.add(RoundCone((0.075 * s, 0.016, 1.450), (0.158 * s, 0.014, 1.431), 0.040, 0.046), 0.03)
    inner = Field(F.lo, F.lo + (V(*F.shape) - 1) * F.voxel, F.voxel, margin=0.03)
    add_all(inner, torso_prims(0.0085, neck=False))
    for side in "LR":
        add_all(inner, arm_prims(0.0028, side))
    inner.add(RoundCone((0, 0.014, 1.44), (0, 0.010, 1.60), 0.071, 0.066), 0.01)
    F.add(Ellipsoid((0, 0.008, 1.000), (0.179, 0.130, 0.085)), 0.02)          # the hem band clears the belt and hips
    inner.add(Ellipsoid((0, 0.008, 1.000), (0.170, 0.121, 0.085)), 0.015)
    sleeves = [jd.Sleeve(J, side, sleeve_coords) for side in "LR"]
    jd.sculpt(F, inner, sleeves)          # seams, pockets, zips, cuffs and the folds of worn leather
    F.D = sd.smax(F.D, -inner.D, 0.002).astype(np.float32)
    # the hem, the sleeve ends, the open front
    F.keep(halfspace_below(0.985), 0.005)
    F.keep(halfspace_above(1.532), 0.004)
    for side in "LR":
        a = J[f"wrist{side}"] - J[f"elbow{side}"]
        a /= np.linalg.norm(a)
        F.cut(Box(J[f"wrist{side}"] + a * 0.058, (0.13, 0.06, 0.13), sd.frame_from(a), 0.0), 0.003)
    F.cut(Box((0, -0.21, 1.27), (0.046, 0.19, 0.40), None, 0.012), 0.006)
    F.cut(Ellipsoid((0, -0.21, 1.46), (0.088, 0.20, 0.17)), 0.022)
    F.add(Func(jd.collar_leaf, (-0.15, -0.13, 1.42), (0.15, 0.16, 1.54)), 0.003)

    # metal: zip pulls and snaps (the zips' teeth are drawn in the jacket's own maps)
    metal = []
    for s in (1.0, -1.0):
        x, z = jd.CHEST_ZIP[0]
        hit, nrm = place_on(F, s * (x - 0.001), z - 0.008)
        if hit is not None:
            metal.append(("pull", [hit, nrm]))
    hit, nrm = place_on(F, jd.ZIP_X, 1.012)
    if hit is not None:
        metal.append(("pull", [hit, nrm]))
    for x, z in jd.SNAPS:
        hit, nrm = place_on(F, x, z)
        if hit is not None:
            metal.append(("snap", [hit + nrm * 0.0006, nrm]))
    return F, metal, inner, sleeves


def shirt_field():
    F = Field((-0.27, -0.20, 0.96), (0.27, 0.18, 1.56), 0.0028, margin=0.03)
    add_all(F, torso_prims(0.0065, neck=False))
    F.keep(halfspace_below(1.005), 0.004)
    F.cut(RoundCone((0, 0.014, 1.66), (0, 0.012, 1.43), 0.058, 0.066), 0.004)
    ring = []
    for k in range(25):
        a = 2 * math.pi * k / 24
        ring.append(V(math.sin(a) * 0.068, 0.012 - math.cos(a) * 0.066, 1.476 - 0.022 * max(-math.cos(a), 0) ** 1.5))
    F.add(Chain(ring, [0.0042] * 25), 0.003)
    F.add(Chain([q + V(0, 0.0025, -0.0055) for q in ring], [0.0045] * 25), 0.004)          # no gap under the neckband
    F.displace(lambda X, Y, Z: (sd.ridged(X / 0.08, Y / 0.08, Z / 0.03, seed=11) - 0.45) * 0.0018 * sd.smoothstep(1.2, 1.05, Z))
    return F


def pants_field():
    F = Field((-0.27, -0.20, 0.09), (0.27, 0.19, 1.07), 0.0028, margin=0.03)
    F.add(Ellipsoid((0, 0.010, 0.985), (0.164, 0.115, 0.12)), 0.0)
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
    F.add(Ellipsoid((0, 0.010, 0.99), (0.169, 0.119, 0.12)))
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
        F.add(RoundCone((x, -0.022, 0.128), (x, -0.112, 0.070), 0.047, 0.036), 0.016)     # the instep under it
        F.add(RoundCone((x, -0.012, 0.176), (x, -0.058, 0.122), 0.043, 0.037), 0.016)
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
    for kind, (hit, nrm) in jacket_metal:
        fr = surface_frame(nrm)             # columns: across, up, out
        if kind == "pull":
            F.add(Box(hit + nrm * 0.0022, (0.0042, 0.0050, 0.0022), fr, 0.0016), 0.0, margin=0.006)
            F.add(Box(hit + nrm * 0.0036 - fr[:, 1] * 0.012, (0.0032, 0.0105, 0.0013), fr, 0.0011), 0.001, margin=0.006)
        else:
            F.add(Ellipsoid(hit + nrm * 0.0008, (0.0058, 0.0058, 0.0027), fr), 0.0, margin=0.006)
            F.cut(Sphere(hit + nrm * 0.0034, 0.0018), 0.0006, margin=0.006)
    F.add(Box((0, -0.115, 1.026), (0.026, 0.004, 0.019), None, 0.003), margin=0.006)
    F.cut(Box((0, -0.119, 1.026), (0.019, 0.006, 0.012), None, 0.002), margin=0.006)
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
            v.co.y -= (abs(v.co.y) - 0.0085) * 0.2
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
hi = {"Head": from_field("Head_HD", head, SCULPT), "Hair": from_field("Hair_HD", hair, SCULPT)}      # (clean shaven: no beard)
eyes = [eye_mesh("Player_Eye_L", "L", GAME), eye_mesh("Player_Eye_R", "R", GAME)]
if ONLY != "head":
    for side in "LR":
        hi[f"Hand_{side}"] = from_field(f"Hand_{side}_HD", hand_field(side), SCULPT)
    jacket, metal, jacket_inner, jacket_sleeves = jacket_field()
    hi["Jacket"] = from_field("Jacket_HD", jacket, SCULPT)
    jd.attributes(hi["Jacket"].data, jacket_inner, jacket_sleeves)
    del jacket, jacket_inner
    hi["Shirt"] = from_field("Shirt_HD", shirt_field(), SCULPT)
    hi["Pants"] = from_field("Pants_HD", pants_field(), SCULPT)
    hi["Belt"] = from_field("Belt_HD", belt_field(), SCULPT)
    hi["Boots"] = from_field("Boots_HD", boots_field(), SCULPT)
    hi["Metal"] = from_field("Metal_HD", metal_parts(metal), SCULPT)
    proxy = from_field("Body_Proxy", proxy_field(), SCULPT)

exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_player_finish.py")).read())
