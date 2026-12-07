"""The jacket's details as real geometry: zips (tape, teeth, sliders and pulls), the pockets with their flaps and edges,
the chest pockets' welts, raised stitching, snaps, the plackets, the cuffs' edges and the main seams. Until this, they
were mostly drawn in the jacket's textures and looked flat.

Everything is laid on the game jacket's own surface at the places jacket_detail.py gives, the same layout the textures
were baked from, so the geometry sits on top of its painted counterpart.

  - Leather pieces join Player_Jacket and take their texture coordinates from the leather under them (same maps).
  - Metal, zip tape and thread are Player_JacketTrim, with a small palette texture of its own (Player_JacketTrim_*).
  - The old blob zip pulls and snaps are taken out of Player_Metal (the buckle and the watch stay).

  blender-launcher -b scenes/Characters/Player/Player.blend --python BlenderXPort/scenes/make_player_jacket_trim.py

Safe to run again (it first removes what it added). make_player_human.py runs it before it saves.
"""

import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector, geometry
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jacket_detail as jd  # noqa: E402
import player_updates  # noqa: E402
import sdf_sculpt as sd  # noqa: E402

FOLDER = os.path.abspath(os.path.join(HERE, "..", "..", "scenes", "Characters", "Player"))
TEXTURES = os.path.join(FOLDER, "textures")
LAYER = "trim"                       # marks the jacket's vertices this script added

# the trim's palette: (linear colour, roughness, metalness), a swatch each
PALETTE = {
    "brass": ((0.420, 0.300, 0.140), 0.34, 1.0),
    "aged": ((0.185, 0.130, 0.066), 0.46, 1.0),
    "gunmetal": ((0.130, 0.122, 0.110), 0.38, 1.0),
    "tape": ((0.0085, 0.0070, 0.0058), 0.88, 0.0),
    "thread": ((0.205, 0.128, 0.066), 0.80, 0.0),
}
SWATCH = 64


# ====================================================================== the jacket to lay things on
class Jacket:
    def __init__(self, obj):
        mesh = obj.data
        mesh.calc_loop_triangles()
        self.obj = obj
        self.points = [v.co.copy() for v in mesh.vertices]
        self.tris = [tuple(t.vertices) for t in mesh.loop_triangles]
        uv = mesh.uv_layers.active.data
        self.uvs = [[uv[i].uv.copy() for i in t.loops] for t in mesh.loop_triangles]
        self.tree = BVHTree.FromPolygons(self.points, self.tris)
        self.weights = [[(g.group, g.weight) for g in v.groups] for v in mesh.vertices]

    def corner_weights(self, tri, at):
        a, b, c = (self.points[i] for i in self.tris[tri])
        bary = geometry.barycentric_transform(at, a, b, c, Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1)))
        bary = [max(x, 0.0) for x in bary]
        total = sum(bary) or 1.0
        out = {}
        for share, i in zip(bary, self.tris[tri]):
            for group, weight in self.weights[i]:
                out[group] = out.get(group, 0.0) + weight * share / total
        return out

    def weights_at(self, p):
        hit, _, tri, _ = self.tree.find_nearest(p)
        return self.corner_weights(tri, hit)

    def uv_on(self, tri, p):
        """The texture coordinate of `p` carried onto triangle `tri`'s plane (past its edges too)."""
        a, b, c = (self.points[i] for i in self.tris[tri])
        n = (b - a).cross(c - a).normalized()
        q = p - n * (p - a).dot(n)
        ua, ub, uc = (u.to_3d() for u in self.uvs[tri])
        return geometry.barycentric_transform(q, a, b, c, ua, ub, uc).to_2d()


# ====================================================================== layouts: (u, v) in metres -> a point on the jacket
class Front:
    """The chest and belly seen from the front: u = x (at the leather), v = z. The rays close in on the body's middle,
    so that out at the sides they still meet the leather squarely as it curves away."""

    def ray(self, u, v):
        centre = Vector((0.0, 0.0, v))
        out = (Vector((u, -0.11, v)) - centre).normalized()
        return centre + out * 0.45, -out

    def settle(self, jacket, u, v, hit):
        """The rays' aim moved until they land at x = u, where the textures drew things (as far as the front goes)."""
        aim = u
        for _ in range(5):
            if hit is None or abs(hit.x - u) < 0.0004:
                break
            aim += (u - hit.x) * 0.9
            origin, direction = self.ray(aim, v)
            nearer = jacket.tree.ray_cast(origin, direction, 0.6)[0]
            if nearer is None or nearer.y > -0.045:
                break
            hit = nearer
        return hit

    def missed(self, u, v, hit):
        """Past the open front a ray goes on to the inside of the jacket: where to look instead."""
        if hit is None or (abs(u) < 0.09 and hit.y > -0.075):
            return Vector((u, -0.115, v))
        return None


class Edge(Front):
    """One front panel beside the opening: u = x where the opening is straight; higher up, where the jacket falls away
    towards the collar, everything shifts out with its edge."""

    def __init__(self, jacket, side):
        self.side = side
        self.z = np.linspace(0.975, 1.405, 87)
        edge = []
        for z in self.z:
            x = 0.040
            while x < 0.085:
                origin, direction = Front.ray(self, side * x, z)
                hit = self.settle(jacket, side * x, z, jacket.tree.ray_cast(origin, direction, 0.6)[0])
                if hit is not None and hit.y < -0.075 and abs(hit.x - side * x) < 0.0008:
                    break
                x += 0.0005
            edge.append(x if x < 0.085 else np.nan)
        edge = np.array(edge)
        found = ~np.isnan(edge)                     # (below the hem nothing is met: as at the nearest height that is)
        edge = np.interp(self.z, self.z[found], edge[found])
        out = np.maximum(edge + 0.0052 - jd.ZIP_X, 0.0)
        wide = np.max([np.roll(out, k) for k in range(-2, 3)], axis=0)            # (never inside the edge)
        wide[:2], wide[-2:] = out[:2], out[-2:]
        wide[self.z < 1.10] = 0.0                    # straight all the way up from the hem
        self.out = np.convolve(np.pad(wide, 3, mode="edge"), np.ones(7) / 7, mode="valid")

    def shifted(self, u, v):
        return u + self.side * float(np.interp(v, self.z, self.out))


class Back:
    def ray(self, u, v):
        return Vector((u, 0.45, v)), Vector((0.0, -1.0, 0.0))


class Round:
    """Round the body (the hem band): u = angle * 0.15, v = z."""

    def ray(self, u, v):
        angle = u / 0.15
        out = Vector((math.sin(angle), -math.cos(angle), 0.0))
        centre = Vector((0.0, 0.008, v))
        return centre + out * 0.40, -out


class Arm:
    """A sleeve: u = metres around from the pocket's side (`out`) or the back, v = metres along from the shoulder."""

    def __init__(self, rig, side, about="out", radius=0.058):
        bones = rig.data.bones
        self.sh = np.array(bones[f"upperarm.{side}"].head_local)
        self.el = np.array(bones[f"forearm.{side}"].head_local)
        self.wr = np.array(bones[f"hand.{side}"].head_local)
        self.upper = float(np.linalg.norm(self.el - self.sh))
        self.total = self.upper + float(np.linalg.norm(self.wr - self.el))
        axis = (self.wr - self.sh) / np.linalg.norm(self.wr - self.sh)
        frame = sd.frame_from(axis, (0, -1, 0))
        s = 1.0 if side == "L" else -1.0
        d = np.array({"out": (0.7 * s, -0.25, 0.7), "back": (0.0, 1.0, 0.0)}[about], float)
        self.angle = math.atan2(d @ frame[:, 2], d @ frame[:, 0])
        self.radius = radius

    def ray(self, u, v):
        a, b, base = (self.sh, self.el, 0.0) if v <= self.upper else (self.el, self.wr, self.upper)
        d = (b - a) / np.linalg.norm(b - a)
        frame = sd.frame_from(d, (0, -1, 0))
        angle = self.angle + u / self.radius
        out = frame[:, 0] * math.cos(angle) + frame[:, 2] * math.sin(angle)
        centre = a + d * (v - base)
        return Vector(centre + out * 0.16), Vector(-out)


class Patch:
    """A smooth bed over part of a layout: a grid of points and outward directions, found by casting rays onto the
    jacket, then smoothed (only ever raised, so nothing laid on it sinks into the leather)."""

    def __init__(self, jacket, layout, u0, u1, v0, v1, step=0.003, smooth=10):
        self.nu = max(int(math.ceil((u1 - u0) / step)) + 1, 2)
        self.nv = max(int(math.ceil((v1 - v0) / step)) + 1, 2)
        self.u0, self.v0 = u0, v0
        self.du, self.dv = (u1 - u0) / (self.nu - 1), (v1 - v0) / (self.nv - 1)
        points = np.zeros((self.nv, self.nu, 3))
        outs = np.zeros((self.nv, self.nu, 3))
        for j in range(self.nv):
            for i in range(self.nu):
                origin, direction = layout.ray(u0 + i * self.du, v0 + j * self.dv)
                hit, _, _, _ = jacket.tree.ray_cast(origin, direction, 0.6)
                depth = 0.0 if hit is None else (hit - origin).length
                if isinstance(layout, Front):
                    u, v = u0 + i * self.du, v0 + j * self.dv
                    if isinstance(layout, Edge):
                        u = layout.shifted(u, v)
                        origin, direction = layout.ray(u, v)
                        hit = jacket.tree.ray_cast(origin, direction, 0.6)[0]
                    hit = layout.settle(jacket, u, v, hit)
                    near = layout.missed(u, v, hit)
                    if near is not None:
                        hit = jacket.tree.find_nearest(near)[0]
                elif hit is None or (isinstance(layout, Arm) and depth > 0.16):        # a miss, or through to the inside
                    hit = jacket.tree.find_nearest(origin + direction * 0.10)[0]
                points[j, i] = hit
                outs[j, i] = -direction
        for _ in range(smooth):
            padded = np.pad(points, ((1, 1), (1, 1), (0, 0)), mode="edge")
            mean = (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]) / 4
            rise = np.maximum(((mean - points) * outs).sum(-1), 0.0)
            points = points + outs * (rise * 0.8)[..., None]
        # the surface's own normal, from the smoothed grid
        gu = np.gradient(points, axis=1)
        gv = np.gradient(points, axis=0)
        normals = np.cross(gu, gv)
        normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-9)
        normals *= np.where((normals * outs).sum(-1) < 0, -1.0, 1.0)[..., None]
        self.points, self.normals = points, normals

    def at(self, u, v):
        x = min(max((u - self.u0) / self.du, 0.0), self.nu - 1.000001)
        y = min(max((v - self.v0) / self.dv, 0.0), self.nv - 1.000001)
        i, j = int(x), int(y)
        fx, fy = x - i, y - j

        def blend(g):
            return (g[j, i] * (1 - fx) * (1 - fy) + g[j, i + 1] * fx * (1 - fy)
                    + g[j + 1, i] * (1 - fx) * fy + g[j + 1, i + 1] * fx * fy)

        n = blend(self.normals)
        return Vector(blend(self.points)), Vector(n / np.linalg.norm(n))

    def point(self, u, v, h=0.0):
        p, n = self.at(u, v)
        return p + n * h


# ====================================================================== what is being built
class Build:
    """Vertices, faces and, per vertex, where it takes its weights from; leather also where it takes its texture from."""

    def __init__(self, jacket):
        self.jacket = jacket
        self.leather = {"verts": [], "faces": [], "under": [], "weight": []}
        self.trim = {"verts": [], "faces": [], "mats": [], "weight": []}
        self.rng = np.random.default_rng(5)

    def skin(self, verts, faces, under):
        """A leather piece; `under` is for each vertex the point of the jacket whose texture it shows."""
        base = len(self.leather["verts"])
        self.leather["verts"] += verts
        self.leather["under"] += under
        self.leather["weight"] += [self.jacket.weights_at(p) for p in under]
        self.leather["faces"] += [tuple(base + i for i in f) for f in faces]

    def part(self, verts, faces, material, weight_from=None):
        """A trim piece; a small rigid one (a tooth, a snap) moves as one, with the weights at `weight_from`."""
        base = len(self.trim["verts"])
        self.trim["verts"] += verts
        shared = self.jacket.weights_at(weight_from) if weight_from is not None else None
        self.trim["weight"] += [shared if shared is not None else self.jacket.weights_at(p) for p in verts]
        self.trim["faces"] += [tuple(base + i for i in f) for f in faces]
        self.trim["mats"] += [material] * len(faces)


def oriented(verts, face, outward):
    a, b, c = verts[face[0]], verts[face[1]], verts[face[2]]
    d = verts[face[-1]]
    normal = (c - a).cross(d - b) if len(face) == 4 else (b - a).cross(c - a)
    return tuple(face) if normal.dot(outward) >= 0 else tuple(reversed(face))


# ---------------------------------------------------------------- leather shapes
def plate(build, bed, cu, cv, hu, hv, radius, height, base=0.0, bevel=0.0016, step=0.0045, crown=0.0004):
    """A rounded-rectangle piece of leather lying on the bed: `base` above it underneath its rim, `height` thick, with a
    rounded edge and a slightly domed face."""

    def samples(half):
        inner = max(half - radius, 0.0)
        mid = np.linspace(-inner, inner, max(int(2 * inner / step), 1) + 1)
        end = inner + (half - inner) * np.array([0.35, 0.7, 1.0])
        values = list(-end[::-1]) + list(mid) + list(end)
        return sorted(set(round(float(x), 6) for x in values))

    us, vs = samples(hu), samples(hv)

    def rounded(a, b, inset=0.0):
        """(a, b) pulled onto the rounded outline if past it, then `inset` towards the middle."""
        iu, iv = hu - radius, hv - radius
        qa, qb = abs(a) - iu, abs(b) - iv
        if qa > 0 and qb > 0:
            length = math.hypot(qa, qb)
            if length > radius:
                qa, qb = qa * radius / length, qb * radius / length
        a2 = math.copysign(iu + qa, a) if qa > 0 else a
        b2 = math.copysign(iv + qb, b) if qb > 0 else b
        if inset:
            a2 *= (hu - inset) / hu
            b2 *= (hv - inset) / hv
        return a2, b2

    verts, under, faces = [], [], []

    def add(a, b, h):
        p, n = bed.at(cu + a, cv + b)
        verts.append(p + n * h)
        under.append(p)
        return len(verts) - 1

    nu, nv = len(us), len(vs)
    grid = []
    for b in vs:
        for a in us:
            ra, rb = rounded(a, b, bevel)
            dome = crown * (1 - (ra / hu) ** 2) * (1 - (rb / hv) ** 2)
            grid.append(add(ra, rb, base + height + dome))
    for j in range(nv - 1):
        for i in range(nu - 1):
            k = j * nu + i
            faces.append(oriented(verts, (grid[k], grid[k + 1], grid[k + nu + 1], grid[k + nu]), bed.at(cu, cv)[1]))
    # the rim: round the outline, rounded over and down to the bed
    rim = [(i, 0) for i in range(nu - 1)] + [(nu - 1, j) for j in range(nv - 1)] \
        + [(i, nv - 1) for i in range(nu - 1, 0, -1)] + [(0, j) for j in range(nv - 1, 0, -1)]
    rings = [[grid[j * nu + i] for i, j in rim]]
    for inset, h in ((bevel * 0.3, base + height * 0.86), (0.0, base + height * 0.55), (0.0, -0.0008)):
        ring = []
        for i, j in rim:
            a, b = rounded(us[i], vs[j], inset)
            ring.append(add(a, b, h))
        rings.append(ring)
    centre = bed.point(cu, cv)
    count = len(rim)
    for upper, lower in zip(rings, rings[1:]):
        for k in range(count):
            f = (upper[k], upper[(k + 1) % count], lower[(k + 1) % count], lower[k])
            mid = sum((verts[x] for x in f), Vector()) / 4
            out = mid - centre
            normal = bed.at(cu, cv)[1]
            faces.append(oriented(verts, f, out - normal * out.dot(normal) * 0.7))
    build.skin(verts, faces, under)

    def top(u, v):
        a, b = (u - cu) / hu, (v - cv) / hv
        return base + height + crown * max(1 - a * a, 0.0) * max(1 - b * b, 0.0)

    return top


def path_points(path, spacing):
    """A polyline in (u, v) at even spacing: [((u, v), (du, dv)), ...]."""
    path = [np.array(p, float) for p in path]
    lengths = [np.linalg.norm(b - a) for a, b in zip(path, path[1:])]
    total = sum(lengths)
    count = max(int(round(total / spacing)), 1)
    out = []
    for k in range(count + 1):
        s = total * k / count
        for (a, b), length in zip(zip(path, path[1:]), lengths):
            if s <= length + 1e-9:
                d = (b - a) / length
                out.append((tuple(a + d * s), tuple(d)))
                break
            s -= length
    return out


def ridge(build, bed, path, half, height, base=0.0, spacing=0.006, taper=True):
    """A rolled edge of leather along a path: rounded in section, its ends tucked down."""
    samples = path_points(path, spacing)
    profile = ((-1.0, -0.6), (-0.82, 0.55), (-0.38, 0.96), (0.38, 0.96), (0.82, 0.55), (1.0, -0.6))
    verts, under, faces = [], [], []
    for k, ((u, v), (du, dv)) in enumerate(samples):
        end = min(k, len(samples) - 1 - k)
        fall = 1.0 if not taper or end > 0 else 0.25
        for x, y in profile:
            across = x * half
            p, n = bed.at(u - dv * across, v + du * across)
            h = base + height * y * fall if y > 0 else base - 0.0007
            verts.append(p + n * h)
            under.append(p)
    m = len(profile)
    for k in range(len(samples) - 1):
        (u, v), _ = samples[k]
        normal = bed.at(u, v)[1]
        axis = (bed.point(u, v, base) + bed.point(*samples[k + 1][0], base)) / 2
        for j in range(m - 1):
            a = k * m + j
            f = (a, a + 1, a + m + 1, a + m)
            mid = sum((verts[x] for x in f), Vector()) / 4
            out = mid - axis
            faces.append(oriented(verts, f, out + normal * 0.002))
    build.skin(verts, faces, under)


# ---------------------------------------------------------------- trim shapes
def box(build, centre, along, up, size, material, bevel=0.35, weight_from=None, bottom=False):
    """A chamfered block: `size` = (along, across, high), standing on `centre`."""
    along = along.normalized()
    across = up.cross(along).normalized()
    up = along.cross(across).normalized()
    la, wa, h = size[0] / 2, size[1] / 2, size[2]
    c = min(la, wa) * bevel
    rings = []
    verts = []
    for z, shrink in ((0.0, 0.0), (h * 0.6, 0.0), (h, c)):
        a, w = la - shrink, wa - shrink
        ring = []
        for x, y in ((-a, -w), (a, -w), (a, w), (-a, w)):
            ring.append(len(verts))
            verts.append(centre + along * x + across * y + up * z)
        rings.append(ring)
    middle = centre + up * (h / 2)
    faces = []
    for low, high in zip(rings, rings[1:]):
        for k in range(4):
            f = (low[k], low[(k + 1) % 4], high[(k + 1) % 4], high[k])
            faces.append(oriented(verts, f, sum((verts[x] for x in f), Vector()) / 4 - middle))
    faces.append(oriented(verts, rings[-1], up))
    if bottom:
        faces.append(oriented(verts, rings[0], -up))
    build.part(verts, faces, material, weight_from if weight_from is not None else centre)


def strip(build, bed, path, half, height, material, base=0.0, spacing=0.006):
    """A flat tape along a path."""
    samples = path_points(path, spacing)
    verts, faces = [], []
    for (u, v), (du, dv) in samples:
        for across, h in ((-half, -0.0006), (-half * 0.88, height), (half * 0.88, height), (half, -0.0006)):
            verts.append(bed.point(u - dv * across, v + du * across, base + h))
    for k in range(len(samples) - 1):
        normal = bed.at(*samples[k][0])[1]
        for j in range(3):
            a = k * 4 + j
            faces.append(oriented(verts, (a, a + 1, a + 5, a + 4), normal))
    build.part(verts, faces, material)


def frame_at(bed, uv, direction, base):
    (u, v), (du, dv) = uv, direction
    p, n = bed.at(u, v)
    ahead = bed.point(u + du * 0.002, v + dv * 0.002)
    behind = bed.point(u - du * 0.002, v - dv * 0.002)
    along = ahead - behind
    along = (along - n * along.dot(n)).normalized()
    return p + n * base, along, n


def zip_run(build, bed, path, base=0.0, pull_at=0.0, both=True):
    """A zip along a path: tape, two rows of interlocking teeth, end stops and, `pull_at` of the way along, a slider
    and its pull (none: `pull_at` None)."""
    strip(build, bed, path, 0.0052 if both else 0.0042, 0.0007, "tape", base)
    for k, (uv, d) in enumerate(path_points(path, 0.0023)):
        p, along, n = frame_at(bed, uv, d, base + 0.0006)
        side = 1.0 if k % 2 else -1.0
        across = n.cross(along).normalized()
        box(build, p + across * side * 0.0011, along, n, (0.00165, 0.0036, 0.00165), "brass", 0.45)
    samples = path_points(path, 0.004)
    for uv, d in (samples[0], samples[-1]):
        p, along, n = frame_at(bed, uv, d, base + 0.0006)
        box(build, p, along, n, (0.0034, 0.0068, 0.0022), "aged", 0.5)
    if pull_at is None:
        return
    # the slider, its pull hanging downhill from it
    uv, d = samples[min(int(round(pull_at * (len(samples) - 1))), len(samples) - 1)]
    p, along, n = frame_at(bed, uv, d, base + 0.0012)
    back = along if along.z < 0 else -along
    box(build, p, back, n, (0.0096, 0.0080, 0.0030), "aged", 0.45, weight_from=p)
    box(build, p + n * 0.0030, back, n, (0.0040, 0.0034, 0.0012), "brass", 0.4, weight_from=p)
    lift = n * 0.0040
    across = n.cross(back).normalized()
    tip = (back + n * 0.04).normalized()
    start = p + lift + back * 0.0010
    for side in (1.0, -1.0):                                                    # the pull: a looped tab
        box(build, start + tip * 0.0075 + across * side * 0.0021, tip, n, (0.0135, 0.0015, 0.0011), "brass",
            0.45, weight_from=p, bottom=True)
    box(build, start + tip * 0.0018, tip, n, (0.0028, 0.0056, 0.0012), "brass", 0.45, weight_from=p, bottom=True)
    box(build, start + tip * 0.0165, tip, n, (0.0075, 0.0060, 0.0012), "brass", 0.55, weight_from=p, bottom=True)


def stitches(build, bed, path, base=0.0, pitch=0.0044, length=0.0031):
    """Thread standing proud, stitch by stitch; `base` may be a function of (u, v)."""
    for uv, d in path_points(path, pitch):
        h = base(*uv) if callable(base) else base
        p, along, n = frame_at(bed, uv, d, h - 0.00015)
        box(build, p, along, n, (length, 0.0011, 0.00075), "thread", 0.7)


def rounded_outline(cu, cv, hu, hv, radius, sides=("bottom", "left", "right", "top"), corner=5):
    """The outline of a rounded rectangle as a path (all round, or starting down one side)."""
    def arc(x, y, a0, a1):
        return [(x + radius * math.cos(a0 + (a1 - a0) * k / corner), y + radius * math.sin(a0 + (a1 - a0) * k / corner))
                for k in range(corner + 1)]

    left, right, low, high = cu - hu, cu + hu, cv - hv, cv + hv
    path = [(left, high - radius)]
    path += arc(left + radius, low + radius, math.pi, 1.5 * math.pi)
    path += arc(right - radius, low + radius, 1.5 * math.pi, 2.0 * math.pi)
    path += [(right, high - radius)]
    if "top" in sides:
        path += arc(right - radius, high - radius, 0.0, 0.5 * math.pi)
        path += arc(left + radius, high - radius, 0.5 * math.pi, math.pi)
    return path


def snap(build, bed, uv, base):
    """A domed press stud on its collar."""
    p, n = bed.at(*uv)
    p = p + n * base
    side = n.orthogonal().normalized()
    other = n.cross(side)
    segments = 20
    profile = ((0.0062, -0.0004), (0.0062, 0.0011), (0.0052, 0.0019), (0.0040, 0.0013), (0.0033, 0.0022),
               (0.0020, 0.0031), (0.0008, 0.0034))
    materials = ("gunmetal", "aged", "gunmetal", "gunmetal", "gunmetal", "aged")
    rings, verts = [], []
    for radius, h in profile:
        rings.append([len(verts) + k for k in range(segments)])
        for k in range(segments):
            a = 2 * math.pi * k / segments
            verts.append(p + side * math.cos(a) * radius + other * math.sin(a) * radius + n * h)
    for material, low, high in zip(materials, rings, rings[1:]):
        faces = []
        for k in range(segments):
            faces.append(oriented(verts, (low[k], low[(k + 1) % segments], high[(k + 1) % segments], high[k]),
                                  verts[low[k]] - p + n * 0.003))
        used = sorted({i for f in faces for i in f})
        index = {old: new for new, old in enumerate(used)}
        build.part([verts[i] for i in used], [tuple(index[i] for i in f) for f in faces], material, p)
    cap = [verts[i] for i in rings[-1]]
    build.part(cap, [oriented(cap, tuple(range(segments)), n)], "aged", p)


# ====================================================================== the jacket's pieces
def torso_pieces(build, jacket):
    front = Front()
    for s in (1.0, -1.0):
        # the front zip, one half either side of the opening, and the placket's raised edge beside it
        a, b = sorted((s * 0.047, s * 0.078))
        edge = Patch(jacket, Edge(jacket, s), a, b, 0.990, 1.390, smooth=8)
        zip_run(build, edge, [(s * (jd.ZIP_X + 0.0006), 0.996), (s * (jd.ZIP_X + 0.0006), 1.372)],
                pull_at=0.03 if s > 0 else None, both=False)
        ridge(build, edge, [(s * 0.0600, jd.HEM_Z + 0.004), (s * 0.0600, 1.380)], 0.0022, 0.0018)
        stitches(build, edge, [(s * 0.0657, jd.HEM_Z + 0.006), (s * 0.0657, 1.378)])
        ridge(build, edge, [(s * 0.0712, jd.HEM_Z + 0.004), (s * 0.0712, 1.382)], 0.0017, 0.0015)

        # chest pocket: a welt of two rolled lips round the zip
        (x0, z0), (x1, z1) = jd.CHEST_ZIP
        a, b = np.array((s * x0, z0)), np.array((s * x1, z1))
        along = (b - a) / np.linalg.norm(b - a)
        across = np.array((-along[1], along[0]))
        chest = Patch(jacket, front, min(a[0], b[0]) - 0.025, max(a[0], b[0]) + 0.025, z1 - 0.025, z0 + 0.025, smooth=16)
        for side in (1.0, -1.0):
            lip = across * side * 0.0083
            ridge(build, chest, [tuple(a + lip - along * 0.004), tuple(b + lip + along * 0.004)], 0.0033, 0.0048)
            seam = across * side * 0.0132
            stitches(build, chest, [tuple(a + seam - along * 0.006), tuple(b + seam + along * 0.006)])
        for end, way in ((a, -1.0), (b, 1.0)):                                    # the welt's closed ends
            tip = end + along * way * 0.0070
            ridge(build, chest, [tuple(tip - across * 0.0105), tuple(tip + across * 0.0105)], 0.0032, 0.0052,
                  spacing=0.004)
        zip_run(build, chest, [tuple(a), tuple(b)], base=0.0004, pull_at=0.04)

        # lower pocket: a patch with its flap over the top, buttoned
        cx, cz, hx, hz = jd.POCKET
        fx, fz, gx, gz = jd.FLAP
        pocket = Patch(jacket, front, s * cx - gx - 0.012, s * cx + gx + 0.012, cz - hz - 0.012, fz + gz + 0.012, smooth=22)
        top = plate(build, pocket, s * cx, cz, hx, hz, 0.012, 0.0085, bevel=0.0028)
        stitches(build, pocket, rounded_outline(s * cx, cz, hx - 0.0045, hz - 0.0045, 0.009, sides=("bottom",)), top)
        stitches(build, pocket, rounded_outline(s * cx, cz, hx - 0.0085, hz - 0.0085, 0.006, sides=("bottom",)), top)
        for side in (-1.0, 1.0):                                                  # a pleat down its middle
            ridge(build, pocket, [(s * cx + side * 0.0045, cz - hz + 0.010), (s * cx + side * 0.0045, fz - gz)],
                  0.0018, 0.0016, base=0.0086)
        lid = plate(build, pocket, s * fx, fz, gx, gz, 0.008, 0.0042, base=0.0092, bevel=0.0020)
        plate(build, pocket, s * fx, fz + 0.006, gx - 0.003, gz - 0.008, 0.005, 0.0095, bevel=0.0025)     # what the flap folds over
        stitches(build, pocket, rounded_outline(s * fx, fz, gx - 0.0040, gz - 0.0040, 0.005), lid)
        snap(build, pocket, (s * 0.109, 1.138), lid(s * 0.109, 1.138))

        # the yoke seam across the chest: two folded edges
        yoke = Patch(jacket, front, min(s * 0.066, s * 0.176), max(s * 0.066, s * 0.176), 1.320, 1.372, smooth=4)
        for offset in (0.0030, -0.0030):
            ridge(build, yoke, [(s * 0.073, 1.3383 + offset), (s * 0.170, 1.3502 + offset)], 0.0019, 0.0012)
        stitches(build, yoke, [(s * 0.075, 1.3454), (s * 0.168, 1.3569)])

        # studs at the collar and the hem
        for x, z in ((0.064, 1.425), (0.064, 1.020)):
            stud = Patch(jacket, front, s * x - 0.010, s * x + 0.010, z - 0.010, z + 0.010, smooth=4)
            if s > 0:
                snap(build, stud, (s * x, z), 0.0006)

    # the hem band's two edges, all round but for the opening
    hem = Round()
    gap = 0.46                                                                    # radians either side of straight ahead
    around = Patch(jacket, hem, gap * 0.15, (2 * math.pi - gap) * 0.15, 0.984, 1.048, step=0.004, smooth=3)
    for z, high in ((jd.HEM_Z, 0.0020), (0.9945, 0.0016)):
        ridge(build, around, [(gap * 0.15 + 0.004, z), ((2 * math.pi - gap) * 0.15 - 0.004, z)], 0.0024, high, spacing=0.007)
    for z in (jd.HEM_Z - 0.0065, 1.0010):
        stitches(build, around, [(gap * 0.15 + 0.008, z), ((2 * math.pi - gap) * 0.15 - 0.008, z)])

    # the back's yoke
    back = Patch(jacket, Back(), -0.150, 0.150, 1.300, 1.385, smooth=3)
    curve = [(x, 1.372 - 0.10 * x * x / 0.17) for x in np.linspace(-0.140, 0.140, 21)]
    ridge(build, back, curve, 0.0022, 0.0013)
    stitches(build, back, [(x, z - 0.0055) for x, z in curve])


def sleeve_pieces(build, jacket, rig):
    for side in "LR":
        arm = Arm(rig, side)
        cuff = arm.total - jd.CUFF
        # the leather's end above the knitted cuff, and the seam into the shoulder
        ring = Patch(jacket, arm, -0.185, 0.185, cuff - 0.022, cuff + 0.006, step=0.004, smooth=3)
        ridge(build, ring, [(-0.176, cuff - 0.002), (0.176, cuff - 0.002)], 0.0030, 0.0024, spacing=0.007, taper=False)
        stitches(build, ring, [(-0.176, cuff - 0.0105), (0.176, cuff - 0.0105)])
        armhole = Patch(jacket, arm, -0.115, 0.115, 0.040, 0.068, step=0.004, smooth=3)
        ridge(build, armhole, [(-0.100, 0.052), (0.100, 0.052)], 0.0022, 0.0013, spacing=0.007)

    # the pocket on his left upper arm
    arm = Arm(rig, "L")
    bed = Patch(jacket, arm, -0.045, 0.045, 0.088, 0.192, smooth=20)
    top = plate(build, bed, 0.0, 0.140, 0.031, 0.040, 0.006, 0.0065, bevel=0.0024)
    stitches(build, bed, rounded_outline(0.0, 0.140, 0.0268, 0.0358, 0.004), top)
    for offset in (-0.0068, 0.0068):
        ridge(build, bed, [(-0.027, 0.118 + offset), (0.027, 0.118 + offset)], 0.0021, 0.0024, base=0.0066, spacing=0.004)
    zip_run(build, bed, [(-0.024, 0.118), (0.024, 0.118)], base=0.0065, pull_at=0.06)


# ====================================================================== into the character
def srgb(c):
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 1e-9), 1 / 2.4) - 0.055)


def palette_textures():
    rng = np.random.default_rng(11)
    width = SWATCH * len(PALETTE)
    maps = {k: np.zeros((SWATCH, width, 3)) for k in ("BaseColor", "Roughness", "Metallic")}
    for k, (colour, rough, metal) in enumerate(PALETTE.values()):
        # mottled, so metal looks handled and thread has some life
        coarse = np.kron(rng.random((8, 8)), np.ones((SWATCH // 8, SWATCH // 8)))
        shade = (0.78 + 0.44 * coarse)[..., None]
        cols = slice(k * SWATCH, (k + 1) * SWATCH)
        maps["BaseColor"][:, cols] = srgb(np.clip(np.array(colour) * shade, 0, 1))
        maps["Roughness"][:, cols] = np.clip(rough + (coarse - 0.5) * 0.16, 0, 1)[..., None]
        maps["Metallic"][:, cols] = metal
    images = {}
    for name, values in maps.items():
        label = f"Player_JacketTrim_{name}"
        old = bpy.data.images.get(label)
        if old:
            bpy.data.images.remove(old)
        image = bpy.data.images.new(label, width, SWATCH, alpha=True)
        if name != "BaseColor":
            image.colorspace_settings.name = "Non-Color"
        rgba = np.ones((SWATCH, width, 4), np.float32)
        rgba[..., :3] = values
        image.pixels.foreach_set(rgba.ravel())
        path = os.path.join(TEXTURES, label + ".png")
        image.filepath_raw, image.file_format = path, "PNG"
        image.save()
        image.filepath = bpy.path.relpath(path)
        images[name] = image
    return images


def trim_material(images):
    mat = bpy.data.materials.get("Player_JacketTrim") or bpy.data.materials.new("Player_JacketTrim")
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
    tree.links.new(shader.outputs[0], out.inputs["Surface"])
    for name, socket in (("BaseColor", "Base Color"), ("Roughness", "Roughness"), ("Metallic", "Metallic")):
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = images[name]
        node.interpolation = "Linear"
        tree.links.new(node.outputs["Color"], shader.inputs[socket])
    return mat


def remove_added(jacket_obj):
    mesh = jacket_obj.data
    if LAYER in mesh.attributes:
        bm = bmesh.new()
        bm.from_mesh(mesh)
        layer = bm.verts.layers.int.get(LAYER)
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if v[layer]], context="VERTS")
        bm.to_mesh(mesh)
        bm.free()
    old = bpy.data.objects.get("Player_JacketTrim")
    if old:
        data = old.data
        bpy.data.objects.remove(old)
        bpy.data.meshes.remove(data)


def join_leather(jacket, build):
    """Adds the leather pieces to the jacket's mesh, with texture coordinates, weights and smooth shading."""
    mesh = jacket.obj.data
    piece = build.leather
    bm = bmesh.new()
    bm.from_mesh(mesh)
    mark = bm.verts.layers.int.get(LAYER) or bm.verts.layers.int.new(LAYER)
    deform = bm.verts.layers.deform.verify()
    uv = bm.loops.layers.uv.active
    new = []
    for p, weights in zip(piece["verts"], piece["weight"]):
        v = bm.verts.new(p)
        v[mark] = 1
        for group, weight in weights.items():
            v[deform][group] = weight
        new.append(v)
    for f in piece["faces"]:
        try:
            face = bm.faces.new([new[i] for i in f])
        except ValueError:
            continue                    # (a face squeezed to nothing at a rounded corner)
        face.smooth = True
        face.material_index = 0
        middle = sum((piece["under"][i] for i in f), Vector()) / len(f)
        tri = jacket.tree.find_nearest(middle)[2]
        for loop, i in zip(face.loops, f):
            loop[uv].uv = jacket.uv_on(tri, piece["under"][i])
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def trim_object(jacket, build, rig, material):
    piece = build.trim
    mesh = bpy.data.meshes.new("Player_JacketTrim")
    mesh.from_pydata([tuple(v) for v in piece["verts"]], [], piece["faces"])
    mesh.materials.append(material)
    names = list(PALETTE)
    layer = mesh.uv_layers.new(name="UVMap")
    rng = np.random.default_rng(3)
    for poly, which in zip(mesh.polygons, piece["mats"]):
        k = names.index(which)
        # each face somewhere of its own within its material's swatch
        u = (k + 0.15 + 0.7 * rng.random()) / len(names)
        v = 0.15 + 0.7 * rng.random()
        for n, li in enumerate(poly.loop_indices):
            a = 2 * math.pi * n / poly.loop_total
            layer.data[li].uv = (u + 0.004 * math.cos(a), v + 0.02 * math.sin(a))
        poly.use_smooth = False
    mesh.update()
    obj = bpy.data.objects.new("Player_JacketTrim", mesh)
    jacket.obj.users_collection[0].objects.link(obj)
    groups = [obj.vertex_groups.new(name=g.name) for g in jacket.obj.vertex_groups]
    for i, weights in enumerate(piece["weight"]):
        for group, weight in weights.items():
            if weight > 1e-4:
                groups[group].add([i], weight, "REPLACE")
    obj.parent = jacket.obj.parent
    obj.matrix_parent_inverse = jacket.obj.matrix_parent_inverse.copy()
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = rig
    return obj


def strip_old_fittings():
    """Takes the jacket's old zip pulls and studs out of Player_Metal; the belt buckle and the watch stay."""
    obj = bpy.data.objects.get("Player_Metal")
    if obj is None:
        return 0
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    seen, doomed, islands = set(), [], 0
    for start in bm.verts:
        if start in seen:
            continue
        seen.add(start)
        todo, island = [start], []
        while todo:
            v = todo.pop()
            island.append(v)
            for e in v.link_edges:
                other = e.other_vert(v)
                if other not in seen:
                    seen.add(other)
                    todo.append(other)
        centre = sum((v.co for v in island), Vector()) / len(island)
        size = max(max(v.co[i] for v in island) - min(v.co[i] for v in island) for i in range(3))
        buckle = abs(centre.x) < 0.02 and size > 0.03
        watch = abs(centre.x) > 0.40
        if not buckle and not watch:
            doomed += island
            islands += 1
    bmesh.ops.delete(bm, geom=doomed, context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()
    return islands


def build_jacket_trim():
    obj = bpy.data.objects["Player_Jacket"]
    rig = next(m.object for m in obj.modifiers if m.type == "ARMATURE")
    remove_added(obj)
    jacket = Jacket(obj)
    build = Build(jacket)
    torso_pieces(build, jacket)
    sleeve_pieces(build, jacket, rig)
    join_leather(jacket, build)
    trim = trim_object(jacket, build, rig, trim_material(palette_textures()))
    removed = strip_old_fittings()
    triangles = lambda m: sum(len(p.vertices) - 2 for p in m.polygons)
    print(f"JACKET leather faces added {len(build.leather['faces'])}; trim triangles {triangles(trim.data)}; "
          f"old fittings removed {removed}; jacket triangles {triangles(obj.data)}")
    return triangles(obj.data), triangles(trim.data)


def main():
    leather, trim = build_jacket_trim()
    if __name__ == "__main__":
        bpy.ops.wm.save_mainfile()
        print("JACKET saved", bpy.data.filepath)
        if os.environ.get("PLAYER_NOTE") and os.path.dirname(bpy.data.filepath) == FOLDER:
            player_updates.note(FOLDER, os.environ["PLAYER_NOTE"], [
                ("Objects", f"new Player_JacketTrim ({trim} triangles, textures Player_JacketTrim_*); Player_Jacket now "
                            f"{leather} triangles (same textures); Player_Metal is only the buckle and watch"),
                ("Built by", "`make_player_jacket_trim.py`; `make_player_human.py` runs it too")])


main()
