"""Limbs without errors: a small library for posing two-bone limbs (legs, arms) in baked animation so that they never snap,
shake or shimmer, and for proving it.

WHY LIMBS SHIMMER. A two-bone limb's middle joint (the knee) follows from how far the end (the ankle) is from the root (the
hip). Near straight that relation is singular: with the leg at 7 degrees, a 1 mm change in hip-to-ankle distance turns the knee
by about 1 degree, and the bend falls to its minimum and comes back up in a V (a cusp) instead of a rounded curve. A walk
reaches nearly straight twice a stride (heel strike, toe-off), so the knee kicks there every step. An iterative solver
(Blender's IK) adds its own noise right where it is least stable.

WHAT THIS DOES INSTEAD.
  1. Solves each limb exactly (closed form: law of cosines plus a pole for the bend plane) and writes the bones' rotations
     itself, so nothing iterates and nothing is re-solved at export.
  2. Conditions the bend over the whole clip in ANGLE space: a soft floor keeps the limb from ever reaching straight, and
     a smoothing pass (strong where the limb is nearly straight, none where it is well bent) rounds every V. Near straight a
     big change of angle moves the end by only millimetres (the same singularity, working for us), so the feet stay planted.
  3. Checks the result: the bend's acceleration frame to frame, every bone's angular acceleration, and how far each end was
     moved from where it was asked to be. A clip that fails is reported.

Pure maths, apart from `LimbRig`, which reads and writes a Blender armature. Positions are armature-space Vectors.
"""

import math

from mathutils import Matrix, Quaternion, Vector


def smoothstep(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


# ====================================================================== the maths of one limb
def bend_from_reach(d, l1, l2):
    """The interior bend (0 = straight, degrees) of a two-bone limb whose root-to-end distance is d."""
    c = (l1 * l1 + l2 * l2 - d * d) / (2 * l1 * l2)          # cosine of the angle AT the joint (180 = straight)
    c = min(max(c, -1.0), 1.0)
    return 180.0 - math.degrees(math.acos(c))


def reach_from_bend(bend, l1, l2):
    """The root-to-end distance for a bend (degrees, 0 = straight)."""
    inner = math.radians(180.0 - bend)
    return math.sqrt(max(l1 * l1 + l2 * l2 - 2 * l1 * l2 * math.cos(inner), 0.0))


def solve(root, end, pole, l1, l2, bend=None):
    """The joint position of a two-bone limb from root towards end, bending towards the pole. With `bend` given
    (degrees), the limb takes that bend and its end lands on the root-to-end line at the matching distance; otherwise the
    bend comes from the distance (clamped to what the limb can reach). Returns (joint, end_reached, bend, normal), the
    normal being the bend plane's (root-end x root-pole)."""
    axis = end - root
    d = axis.length
    u = axis / d if d > 1e-9 else Vector((0.0, 0.0, -1.0))
    if bend is None:
        bend = bend_from_reach(min(d, l1 + l2 - 1e-6), l1, l2)
    d = reach_from_bend(bend, l1, l2)
    to_pole = pole - root
    w = to_pole - u * to_pole.dot(u)
    if w.length < 1e-9:
        w = u.orthogonal()
    w.normalize()
    # the angle at the root between the root-end line and the upper bone
    cos_a = (l1 * l1 + d * d - l2 * l2) / (2 * l1 * max(d, 1e-9))
    a = math.acos(min(max(cos_a, -1.0), 1.0))
    joint = root + (u * math.cos(a) + w * math.sin(a)) * l1
    reached = root + u * d
    return joint, reached, bend, u.cross(w).normalized()


# ====================================================================== conditioning a clip
def softplus_floor(x, floor, soft):
    """x where it is well above floor, never below floor, and smooth (all derivatives) in between."""
    z = (x - floor) / soft
    return floor + soft * (z if z > 30 else math.log1p(math.exp(z)))


def _gauss(values, sigma, loop):
    n = len(values)
    if sigma <= 0 or n < 3:
        return list(values)
    radius = int(math.ceil(sigma * 3))
    weights = [math.exp(-0.5 * (k / sigma) ** 2) for k in range(-radius, radius + 1)]
    m = n - 1 if loop else n                                  # a loop's last frame repeats its first
    out = []
    for i in range(n):
        acc = tot = 0.0
        for k, wk in zip(range(-radius, radius + 1), weights):
            j = i + k
            if loop:
                j %= m
            else:
                j = min(max(j, 0), n - 1)
            acc += wk * values[j]
            tot += wk
        out.append(acc / tot)
    if loop:
        out[-1] = out[0]
    return out


def second_differences(values, loop):
    n = len(values)
    m = n - 1 if loop else n
    out = []
    for i in range(n if not loop else m):
        if loop:
            a, b, c = values[(i - 1) % m], values[i], values[(i + 1) % m]
        elif 0 < i < n - 1:
            a, b, c = values[i - 1], values[i], values[i + 1]
        else:
            continue
        out.append(abs(a - 2 * b + c))
    return out


def reach_rate(bend, l1, l2):
    """How far the end moves per radian of bend (metres): tiny near straight, largest at a right angle."""
    d = max(reach_from_bend(bend, l1, l2), 1e-6)
    return l1 * l2 * math.sin(math.radians(bend)) / d


def whittaker(values, weights, lam, loop):
    """The curve closest to `values` (each frame's closeness weighted) with the least squared second difference, lam
    trading the two: min sum w_i (x_i - v_i)^2 + lam * sum (x_{i-1} - 2 x_i + x_{i+1})^2. Loops wrap."""
    import numpy as np

    n = len(values)
    m = n - 1 if loop else n
    v = np.array(values[:m], dtype=float)
    w = np.array(weights[:m], dtype=float)
    D = np.zeros((m if loop else m - 2, m))
    for r in range(D.shape[0]):
        i = r if loop else r + 1
        D[r, (i - 1) % m] += 1.0
        D[r, i % m] -= 2.0
        D[r, (i + 1) % m] += 1.0
    A = np.diag(w) + lam * (D.T @ D)
    x = np.linalg.solve(A, w * v)
    out = list(x)
    if loop:
        out.append(out[0])
    return out


def smooth_path(values, pinned, lam, loop, pin_weight=1e6):
    """Rounds one channel of a limb target's path (a foot's forward position, its height...) through a clip: frames marked
    pinned (on the ground, holding a ledge) keep their values exactly, the rest are smoothed (least squared second
    difference, `lam` how strongly). Turns a path that is continuous but stops and reverses in a frame or two into one that
    accelerates over many."""
    weights = [pin_weight if p else 1.0 for p in pinned]
    return whittaker(values, weights, lam, loop)


def bisect(f, lo, hi, target, steps=40):
    """x in [lo, hi] where the monotonic f(x) equals target (the nearer end if it is out of range)."""
    flo, fhi = f(lo), f(hi)
    if (flo - target) * (fhi - target) > 0:
        return lo if abs(flo - target) < abs(fhi - target) else hi
    for _ in range(steps):
        mid = (lo + hi) / 2
        fm = f(mid)
        if (fm - target) * (flo - target) <= 0:
            hi = mid
        else:
            lo, flo = mid, fm
    return (lo + hi) / 2


def peak_accel(values, loop):
    acc = second_differences(values, loop)
    return max(acc) if acc else 0.0


def condition_bends(bends, loop, l1, l2, floor=9.0, soft=2.5, budget=0.004, min_rate=0.01, free=None, free_weight=0.003):
    """Rounds a limb's bend over a clip (degrees per frame; a loop's last frame repeats its first) as smoothly as it can
    while no frame's end moves more than `budget` metres from where it was asked to be (one value, or one per frame: a
    planted foot gets less than one in the air).

    The bend first eases onto `floor` instead of reaching straight. Then a smoother weighs each frame's change by how far it
    would move the end (`reach_rate`): near straight, where the solver is singular and a bend change costs almost nothing in
    position, the curve is free to round off; well bent, it keeps to what was authored.

    free: frames where the bend may change at almost no cost because something else will absorb it (a foot on its ball
    with the heel up: the heel's pitch is solved afterwards to match the new bend, see `bisect`); they do not count
    against the budget."""
    floored = [softplus_floor(b, floor, soft) for b in bends]
    free = free or [False] * len(bends)
    rates = [max(reach_rate(b, l1, l2), min_rate) for b in floored]
    weights = [r * r * (free_weight if f else 1.0) for r, f in zip(rates, free)]

    budgets = budget if isinstance(budget, (list, tuple)) else [budget] * len(bends)

    def shift(curve):
        # the worst use of the budget, as a share of each frame's own budget
        return max((abs(math.radians(c - b)) * r / g for c, b, r, f, g in zip(curve, floored, rates, free, budgets) if not f),
                   default=0.0)

    lo, hi = -9.0, 3.0                                       # log10 of lam
    best = floored
    if shift(whittaker(floored, weights, 10 ** lo, loop)) > 1.0:
        return floored
    for _ in range(30):
        mid = (lo + hi) / 2
        curve = whittaker(floored, weights, 10 ** mid, loop)
        if shift(curve) <= 1.0:
            lo, best = mid, curve
        else:
            hi = mid
    return best


# ====================================================================== checking a clip
def quat_angle(a, b):
    """Degrees between two rotations."""
    d = abs(a.dot(b))
    return math.degrees(2 * math.acos(min(d, 1.0)))


def angular_accel(quats, loop):
    """Per frame, how much a bone's turn changed from the last frame's turn (degrees per frame per frame)."""
    n = len(quats)
    m = n - 1 if loop else n
    out = []
    rng = range(m) if loop else range(1, n - 1)
    for i in rng:
        a = quats[(i - 1) % m] if loop else quats[i - 1]
        b = quats[i]
        c = quats[(i + 1) % m] if loop else quats[i + 1]
        step1 = b @ a.inverted()
        step2 = c @ b.inverted()
        out.append((i, quat_angle(step1, step2)))
    return out


# How fast a limb may change its turn, degrees per frame per frame at 60 fps. A real walking knee peaks near 2.2 (about 8000
# degrees a second squared, braking the shin before heel strike); running roughly doubles it; an impact (a landing, a
# stumble) is a jolt by nature. Loops scale by tempo: a cycle twice as quick may accelerate four times as hard.
LIMIT_WALK = 2.5
LIMIT_MOVE = 3.5
LIMIT_IMPACT = 10.0


def limit_for(loop, frames, impact=False, walk_frames=60):
    if impact:
        return LIMIT_IMPACT
    if loop:
        return LIMIT_WALK * max(1.0, (walk_frames / max(frames - 1, 1)) ** 2)
    return LIMIT_MOVE


def check_clip(name, rows, loop, bone_limit=2.5, ends=None, end_limit=0.006, bends=None, bend_limit=None, watch=None):
    """Checks a baked clip. rows: [{"bones": {name: (loc, quat)}}], one per frame.

    bone_limit: the largest allowed angular acceleration of any watched bone, degrees per frame per frame.
    ends: {label: [moved distance per frame]}: how far the solver moved each limb end from its target; end_limit metres.
    bends: {label: [bend per frame]}: the bend's own second difference is held to bend_limit.
    Returns a list of problems (empty: the clip is clean) and prints a one-line summary."""
    problems = []
    bend_limit = bone_limit if bend_limit is None else bend_limit
    worst = (0.0, None, 0)
    names = watch or list(rows[0]["bones"])
    for bone in names:
        quats = [Quaternion(r["bones"][bone][1]) for r in rows]
        for i, acc in angular_accel(quats, loop):
            if acc > worst[0]:
                worst = (acc, bone, i)
    if worst[0] > bone_limit:
        problems.append(f"{worst[1]} turns unevenly at frame {worst[2]}: {worst[0]:.1f} deg/frame^2 (limit {bone_limit})")
    for label, moved in (ends or {}).items():
        # (label, moved per frame) or (label, moved per frame, its own limit)
        limit = end_limit
        if isinstance(moved, tuple):
            moved, limit = moved
        big = max(moved) if moved else 0.0
        if big > limit:
            problems.append(f"{label} moved {big * 1000:.1f} mm off its target (limit {limit * 1000:.0f})")
    for label, series in (bends or {}).items():
        acc = second_differences(series, loop)
        if acc and max(acc) > bend_limit:
            problems.append(f"{label} bend jerks {max(acc):.1f} deg/frame^2 (limit {bend_limit})")
    print(f"LIMBCHECK {name}: worst bone {worst[1]} {worst[0]:.2f} deg/frame^2 at frame {worst[2]}"
          + ("" if not problems else " | " + "; ".join(problems)))
    return problems


def smooth_quats(quats, weights, loop, target, lam_range=(-2.0, 5.0)):
    """Smooths a bone's rotation over a clip, as little as it takes to bring its angular acceleration (degrees per frame per
    frame) under `target`. weights: per frame, how firmly it keeps its value (1e6: exactly, as a hand held on a ledge must;
    1: free). Each quaternion component is smoothed as a curve (least squared second difference), then renormalised."""
    out = [Quaternion(q) for q in quats]
    for i in range(1, len(out)):                                # one hemisphere, so the components are continuous
        if out[i].dot(out[i - 1]) < 0:
            out[i].negate()

    def smoothed(lam):
        comps = [whittaker([q[c] for q in out], weights, lam, loop) for c in range(4)]
        res = []
        for i in range(len(out)):
            q = Quaternion((comps[0][i], comps[1][i], comps[2][i], comps[3][i]))
            q.normalize()
            res.append(q)
        return res

    def peak(qs):
        return max((a for _, a in angular_accel(qs, loop)), default=0.0)

    if peak(out) <= target:
        return out
    lo, hi = lam_range
    best = smoothed(10 ** hi)
    if peak(best) > target:
        return best                                             # as smooth as it can be made
    for _ in range(14):
        mid = (lo + hi) / 2
        cand = smoothed(10 ** mid)
        if peak(cand) <= target:
            hi, best = mid, cand
        else:
            lo = mid
    return best


# ====================================================================== Blender: posing the bones
class LimbRig:
    """Two-bone limbs of an armature posed by this library rather than by IK constraints.

    limbs: {label: (upper bone, lower bone, IK constraint owner and name or None)}, e.g.
        {"leg.L": ("thigh.L", "shin.L", ("shin.L", "IK"))}
    The listed IK constraints are switched off: the bones' own rotations carry the solution, so it is baked and exported
    exactly as solved."""

    def __init__(self, rig, limbs):
        self.rig = rig
        self.limbs = {}
        bones = rig.data.bones
        for label, (upper, lower, ik) in limbs.items():
            bu, bl = bones[upper], bones[lower]
            l1 = (bl.head_local - bu.head_local).length
            l2 = bl.length
            # which way each bone's own X axis points relative to the bend plane in the rest pose (so the bend turns the
            # joint the right way whatever the bone rolls are): the rest bend plane from a pole ahead of the joint
            self.limbs[label] = dict(upper=upper, lower=lower, ik=ik, l1=l1, l2=l2,
                                     rest_u=bu.matrix_local.to_3x3(), rest_l=bl.matrix_local.to_3x3())

    def switch_off_ik(self):
        for limb in self.limbs.values():
            if limb["ik"]:
                owner, con = limb["ik"]
                self.rig.pose.bones[owner].constraints[con].influence = 0.0

    def points(self, label):
        """(root, end target, pole) for a limb from the current evaluated pose: the end target is where its IK target bone
        is, the pole where its pole bone is (read from the constraint)."""
        limb = self.limbs[label]
        pb = self.rig.pose.bones
        owner, con_name = limb["ik"]
        con = pb[owner].constraints[con_name]
        root = pb[limb["upper"]].head.copy()
        end = pb[con.subtarget].head.copy()
        pole = pb[con.pole_subtarget].head.copy()
        return root, end, pole

    def _frame(self, rest3, y_axis, normal):
        """A bone's armature-space rotation: its Y along y_axis, and of the two ways to roll it, the one whose X axis keeps
        the rest pose's relation to the bend normal."""
        y = y_axis.normalized()
        # the bones bend about their X axis: X is the bend plane's normal (its sign fixed once by `calibrate`)
        x = normal - y * normal.dot(y)
        x.normalize()
        z = x.cross(y)
        return Matrix((x, y, z)).transposed()

    def pose(self, label, root, joint, end, normal):
        """Writes the limb's two bones so the upper runs root→joint and the lower joint→end, bending in the plane with
        that normal. Call with the parent (hip) already evaluated."""
        limb = self.limbs[label]
        pb_u = self.rig.pose.bones[limb["upper"]]
        pb_l = self.rig.pose.bones[limb["lower"]]
        # keep the rest relation between each bone's X axis and the bend normal: measure it once on the rest pose
        if "x_sign" not in limb:
            limb["x_sign"] = 1.0
        mu = self._frame(limb["rest_u"], joint - root, normal * limb["x_sign"])
        ml = self._frame(limb["rest_l"], end - joint, normal * limb["x_sign"])
        set_pose_matrix(pb_u, mu, root)
        lower_parent = mu.to_4x4()
        lower_parent.translation = root
        set_pose_matrix(pb_l, ml, joint, parent_pose=lower_parent)

    def pose_blend(self, label, root, joint, end, normal, weight):
        """Like `pose`, but the limb takes the solved pose only by `weight` (0..1): each bone's armature-space rotation is
        mixed with the one it has now (the forward-kinematic pose, evaluated with the IK constraint off), as a constraint's
        influence would. At weight 1 it is `pose`."""
        if weight >= 0.999:
            return self.pose(label, root, joint, end, normal)
        limb = self.limbs[label]
        pb_u = self.rig.pose.bones[limb["upper"]]
        pb_l = self.rig.pose.bones[limb["lower"]]
        fk_u, fk_l = pb_u.matrix.to_quaternion(), pb_l.matrix.to_quaternion()
        n = normal * limb["x_sign"]
        mu = self._frame(limb["rest_u"], joint - root, n)
        ml = self._frame(limb["rest_l"], end - joint, n)
        q_u = fk_u.slerp(mu.to_quaternion(), weight)
        q_l = fk_l.slerp(ml.to_quaternion(), weight)
        ru = q_u.to_matrix()
        parent = ru.to_4x4()
        parent.translation = root
        set_pose_matrix(pb_u, ru, root)
        elbow = root + ru @ Vector((0.0, limb["l1"], 0.0))
        set_pose_matrix(pb_l, q_l.to_matrix(), elbow, parent_pose=parent)

    def calibrate(self, label, pole_ahead):
        """Fixes the roll sign once from the rest pose: with the limb at rest and a pole at `pole_ahead` (armature space),
        the solved frame must match the rest bones' X axes."""
        limb = self.limbs[label]
        bones = self.rig.data.bones
        root = bones[limb["upper"]].head_local
        joint = bones[limb["lower"]].head_local
        end = bones[limb["lower"]].tail_local
        n = (end - root).cross(pole_ahead - root)
        limb["x_sign"] = 1.0 if n.dot(limb["rest_u"].col[0]) >= 0 else -1.0


def set_pose_matrix(pb, rot3, head, parent_pose=None):
    """Sets a pose bone's basis so that its armature-space matrix has rotation rot3 at its (connected) head. parent_pose: the
    parent's armature-space pose matrix, when it was just set and not yet evaluated."""
    bone = pb.bone
    target = rot3.to_4x4()
    target.translation = head
    if bone.parent:
        parent_pose = parent_pose if parent_pose is not None else pb.parent.matrix
        offset = bone.parent.matrix_local.inverted() @ bone.matrix_local
        rest_in_pose = parent_pose @ offset
    else:
        rest_in_pose = bone.matrix_local
    basis = rest_in_pose.inverted() @ target
    loc, rot, _ = basis.decompose()
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = rot
    if not bone.use_connect:
        pb.location = loc
