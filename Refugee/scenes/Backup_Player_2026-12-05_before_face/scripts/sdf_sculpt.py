"""A small signed-distance sculpting kit for building organic models from code (used by make_player_character.py).

A Field is a grid of signed distances (negative inside). Forms are added, carved and blended with smooth unions and
subtractions (the way clay is pressed on and cut away), displaced by noise (wrinkles, folds, strands), and the surface is
taken out as a mesh through OpenVDB, which Blender bundles. No bpy: the meshes come out as numpy arrays.

All lengths are in metres. Primitive distance functions after Inigo Quilez.
"""

import math

import numpy as np

try:
    import openvdb
except ImportError:  # outside Blender
    openvdb = None


# ---------------------------------------------------------------- blending
def smin(a, b, k):
    if k <= 0.0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def _v(p):
    return np.asarray(p, dtype=np.float64)


def frame_from(forward, up_hint=(0.0, 0.0, 1.0)):
    """An orthonormal frame (3x3, columns x, y, z) whose y axis is `forward`."""
    y = _v(forward) / np.linalg.norm(forward)
    up = _v(up_hint)
    if abs(np.dot(up, y)) > 0.95:
        up = np.array([1.0, 0.0, 0.0])
    x = np.cross(y, up)
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=1)


def rotation(axis, degrees):
    axis = _v(axis) / np.linalg.norm(axis)
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    x, y, z = axis
    return np.array([
        [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
        [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
        [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
    ])


# ---------------------------------------------------------------- primitives
class Prim:
    """A form: its distance at points (broadcastable arrays X, Y, Z) and a box that holds it."""

    def bounds(self):
        raise NotImplementedError

    def dist(self, X, Y, Z):
        raise NotImplementedError


def _local(X, Y, Z, centre, axes):
    dx, dy, dz = X - centre[0], Y - centre[1], Z - centre[2]
    if axes is None:
        return dx, dy, dz
    m = axes
    return (dx * m[0, 0] + dy * m[1, 0] + dz * m[2, 0],
            dx * m[0, 1] + dy * m[1, 1] + dz * m[2, 1],
            dx * m[0, 2] + dy * m[1, 2] + dz * m[2, 2])


class Sphere(Prim):
    def __init__(self, c, r):
        self.c, self.r = _v(c), float(r)

    def bounds(self):
        return self.c - self.r, self.c + self.r

    def dist(self, X, Y, Z):
        return np.sqrt((X - self.c[0]) ** 2 + (Y - self.c[1]) ** 2 + (Z - self.c[2]) ** 2) - self.r


class Ellipsoid(Prim):
    """Radii along the frame's axes (the world's, or `axes`' columns)."""

    def __init__(self, c, radii, axes=None):
        self.c, self.r, self.axes = _v(c), _v(radii), None if axes is None else _v(axes)

    def bounds(self):
        m = self.r.max()
        return self.c - m, self.c + m

    def dist(self, X, Y, Z):
        x, y, z = _local(X, Y, Z, self.c, self.axes)
        r = self.r
        k0 = np.sqrt((x / r[0]) ** 2 + (y / r[1]) ** 2 + (z / r[2]) ** 2)
        k1 = np.sqrt((x / r[0] ** 2) ** 2 + (y / r[1] ** 2) ** 2 + (z / r[2] ** 2) ** 2)
        return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


class RoundCone(Prim):
    """A capsule from a (radius ra) to b (radius rb)."""

    def __init__(self, a, b, ra, rb=None):
        self.a, self.b = _v(a), _v(b)
        self.ra, self.rb = float(ra), float(ra if rb is None else rb)

    def bounds(self):
        r = max(self.ra, self.rb)
        return np.minimum(self.a, self.b) - r, np.maximum(self.a, self.b) + r

    def dist(self, X, Y, Z):
        a, b, r1, r2 = self.a, self.b, self.ra, self.rb
        ba = b - a
        l2 = float(np.dot(ba, ba))
        rr = r1 - r2
        a2 = l2 - rr * rr
        il2 = 1.0 / l2
        px, py, pz = X - a[0], Y - a[1], Z - a[2]
        y = px * ba[0] + py * ba[1] + pz * ba[2]
        z = y - l2
        qx, qy, qz = px * l2 - ba[0] * y, py * l2 - ba[1] * y, pz * l2 - ba[2] * y
        x2 = qx * qx + qy * qy + qz * qz
        y2 = y * y * l2
        z2 = z * z * l2
        k = math.copysign(1.0, rr) * rr * rr * x2
        end_b = np.sqrt(x2 + z2) * il2 - r2
        end_a = np.sqrt(x2 + y2) * il2 - r1
        side = (np.sqrt(np.maximum(x2 * a2 * il2, 0.0)) + y * rr) * il2 - r1
        return np.where(np.sign(z) * a2 * z2 > k, end_b, np.where(np.sign(y) * a2 * y2 < k, end_a, side))


def Capsule(a, b, r):
    return RoundCone(a, b, r, r)


class Box(Prim):
    """A box with rounded edges: half sizes along the frame's axes."""

    def __init__(self, c, half, axes=None, round_=0.0):
        self.c, self.h, self.axes, self.rr = _v(c), _v(half), None if axes is None else _v(axes), float(round_)

    def bounds(self):
        m = float(np.linalg.norm(self.h)) + self.rr
        return self.c - m, self.c + m

    def dist(self, X, Y, Z):
        x, y, z = _local(X, Y, Z, self.c, self.axes)
        qx, qy, qz = np.abs(x) - self.h[0] + self.rr, np.abs(y) - self.h[1] + self.rr, np.abs(z) - self.h[2] + self.rr
        outside = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2 + np.maximum(qz, 0) ** 2)
        return outside + np.minimum(np.maximum(np.maximum(qx, qy), qz), 0.0) - self.rr


class Chain(Prim):
    """Round cones through points with radii (a strand, a finger, a rim): their plain union."""

    def __init__(self, points, radii):
        pts = [_v(p) for p in points]
        self.parts = [RoundCone(pts[i], pts[i + 1], radii[i], radii[i + 1]) for i in range(len(pts) - 1)]

    def bounds(self):
        lo = np.min([p.bounds()[0] for p in self.parts], axis=0)
        hi = np.max([p.bounds()[1] for p in self.parts], axis=0)
        return lo, hi

    def dist(self, X, Y, Z):
        d = None
        for part in self.parts:
            e = part.dist(X, Y, Z)
            d = e if d is None else np.minimum(d, e)
        return d


class Func(Prim):
    """Any distance function of (X, Y, Z) over a box."""

    def __init__(self, fn, lo, hi):
        self.fn, self.lo, self.hi = fn, _v(lo), _v(hi)

    def bounds(self):
        return self.lo, self.hi

    def dist(self, X, Y, Z):
        return self.fn(X, Y, Z)


# ---------------------------------------------------------------- noise
def _hash(ix, iy, iz, seed):
    h = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791) ^ (seed * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(np.float64) / float(0xFFFFFF)


def value_noise(X, Y, Z, seed=0):
    """Smooth value noise in 0..1 at the points (unit cells)."""
    X, Y, Z = np.broadcast_arrays(X, Y, Z)
    ix, iy, iz = np.floor(X).astype(np.int64), np.floor(Y).astype(np.int64), np.floor(Z).astype(np.int64)
    fx, fy, fz = X - ix, Y - iy, Z - iz
    fx, fy, fz = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy), fz * fz * (3 - 2 * fz)
    out = 0.0
    for dx in (0, 1):
        wx = fx if dx else 1 - fx
        for dy in (0, 1):
            wy = fy if dy else 1 - fy
            for dz in (0, 1):
                wz = fz if dz else 1 - fz
                out = out + _hash(ix + dx, iy + dy, iz + dz, seed) * wx * wy * wz
    return out


def fbm(X, Y, Z, seed=0, octaves=4, lacunarity=2.0, gain=0.5):
    """Fractal noise centred on 0 (about -0.5..0.5)."""
    total, amp, norm, f = 0.0, 1.0, 0.0, 1.0
    for o in range(octaves):
        total = total + (value_noise(X * f, Y * f, Z * f, seed + o * 17) - 0.5) * amp
        norm += amp
        amp *= gain
        f *= lacunarity
    return total / norm


def ridged(X, Y, Z, seed=0, octaves=3):
    """Sharp creases (folds): 1 on the ridge lines, 0 between."""
    total, amp, norm, f = 0.0, 1.0, 0.0, 1.0
    for o in range(octaves):
        n = value_noise(X * f, Y * f, Z * f, seed + o * 29)
        total = total + (1.0 - np.abs(2.0 * n - 1.0)) ** 2 * amp
        norm += amp
        amp *= 0.5
        f *= 2.0
    return total / norm


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- the field
class Field:
    """Signed distances on a regular grid from `lo` to `hi`, `voxel` apart."""

    def __init__(self, lo, hi, voxel, margin=0.03):
        self.lo = _v(lo)
        self.voxel = float(voxel)
        self.shape = tuple(int(math.ceil((h - l) / voxel)) + 1 for l, h in zip(lo, hi))
        self.D = np.full(self.shape, 1.0, dtype=np.float32)
        self.margin = margin

    def _slices(self, lo, hi, pad):
        sl = []
        for axis in range(3):
            a = int(math.floor((lo[axis] - pad - self.lo[axis]) / self.voxel))
            b = int(math.ceil((hi[axis] + pad - self.lo[axis]) / self.voxel)) + 1
            a, b = max(a, 0), min(b, self.shape[axis])
            if a >= b:
                return None
            sl.append(slice(a, b))
        return tuple(sl)

    def coords(self, sl):
        v, lo = self.voxel, self.lo
        X = (np.arange(sl[0].start, sl[0].stop) * v + lo[0])[:, None, None]
        Y = (np.arange(sl[1].start, sl[1].stop) * v + lo[1])[None, :, None]
        Z = (np.arange(sl[2].start, sl[2].stop) * v + lo[2])[None, None, :]
        return X, Y, Z

    def all(self):
        return tuple(slice(0, n) for n in self.shape)

    def _apply(self, prim, k, op, margin=None):
        lo, hi = prim.bounds()
        sl = self._slices(lo, hi, k + (self.margin if margin is None else margin))
        if sl is None:
            return
        X, Y, Z = self.coords(sl)
        d = np.broadcast_to(prim.dist(X, Y, Z), self.D[sl].shape)
        cur = self.D[sl].astype(np.float64)
        self.D[sl] = op(cur, d).astype(np.float32)

    def add(self, prim, k=0.0, margin=None):
        self._apply(prim, k, lambda a, b: smin(a, b, k), margin)

    def cut(self, prim, k=0.0, margin=None):
        self._apply(prim, k, lambda a, b: smax(a, -b, k), margin)

    def keep(self, prim, k=0.0, everywhere=True):
        """Intersects with the form (everything outside it goes)."""
        if everywhere:
            sl = self.all()
            X, Y, Z = self.coords(sl)
            self.D[sl] = smax(self.D.astype(np.float64), np.broadcast_to(prim.dist(X, Y, Z), self.shape), k).astype(np.float32)
        else:
            self._apply(prim, k, lambda a, b: smax(a, b, k))

    def displace(self, fn, lo=None, hi=None):
        """Adds fn(X, Y, Z) to the distances (positive pushes the surface in) over a box, or everywhere."""
        sl = self.all() if lo is None else self._slices(_v(lo), _v(hi), 0.0)
        if sl is None:
            return
        X, Y, Z = self.coords(sl)
        self.D[sl] = (self.D[sl] + np.broadcast_to(fn(X, Y, Z), self.D[sl].shape)).astype(np.float32)

    def copy(self):
        other = Field.__new__(Field)
        other.lo, other.voxel, other.shape, other.margin = self.lo.copy(), self.voxel, self.shape, self.margin
        other.D = self.D.copy()
        return other

    def sample(self, p):
        """The distance at a point (trilinear)."""
        g = (_v(p) - self.lo) / self.voxel
        i = np.clip(np.floor(g).astype(int), 0, np.array(self.shape) - 2)
        f = np.clip(g - i, 0.0, 1.0)
        c = self.D[i[0]:i[0] + 2, i[1]:i[1] + 2, i[2]:i[2] + 2].astype(np.float64)
        c = c[0] * (1 - f[0]) + c[1] * f[0]
        c = c[0] * (1 - f[1]) + c[1] * f[1]
        return float(c[0] * (1 - f[2]) + c[1] * f[2])

    def surface(self, origin, direction, far=0.5):
        """Where a ray from `origin` first meets the surface (None if it does not)."""
        o, d = _v(origin), _v(direction) / np.linalg.norm(direction)
        t = 0.0
        while t < far:
            s = self.sample(o + d * t)
            if s < self.voxel * 0.25:
                return o + d * t
            t += min(max(s * 0.8, self.voxel * 0.5), 0.02)      # capped: far from every shape the field reads "far", not how far
        return None

    def mesh(self, adaptivity=0.0):
        """The zero surface: (points (n, 3), faces as a list of index tuples)."""
        grid = openvdb.FloatGrid(1.0)
        grid.copyFromArray(self.D)
        points, tris, quads = grid.convertToPolygons(isovalue=0.0, adaptivity=adaptivity)
        points = points.astype(np.float64) * self.voxel + self.lo
        faces = [tuple(q) for q in quads.tolist()] + [tuple(t) for t in tris.tolist()]
        return points, faces
