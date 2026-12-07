"""The city's flying car: one detailed hover craft, shared by the opening cinematic and the main menu.

`build(name)` returns a Blender mesh (with its materials) about 7 m long, nose towards +Y, up +Z, centred on the origin.
It draws nothing from the random numbers, so a scene's own sequence is unchanged by it.

What it has: a lofted pearl hull with panel seams, door lines, shoulder and belly trim, a glass bubble canopy with ribs, two
seats and a dashboard inside, swept wings with winglets and navigation lights, two wing pods with gold intake rings and
glowing exhaust discs, twin rear nozzles, a tail fin and tailplanes, four recessed lift fans under the hull, head and tail
lights, side light strips, intakes, vents, door handles, a mast and a beacon.
"""

import math

import bpy
from mathutils import Vector

FLANK_GLOW = (0.25, 0.9, 1.0)


def _material(name, colour, rough, metal=0.0, emission=None, strength=0.0, alpha=None):
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = next(n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    p.inputs["Base Color"].default_value = (*colour, 1.0)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    if emission is not None:
        p.inputs["Emission Color"].default_value = (*emission, 1.0)
        p.inputs["Emission Strength"].default_value = strength
    else:
        p.inputs["Emission Strength"].default_value = 0.0
    m.diffuse_color = (*colour, 1.0)
    return m


def materials():
    return {
        "body": _material("Car_Body", (0.78, 0.82, 0.86), 0.22, 0.45),
        "accent": _material("Car_Accent", (0.07, 0.30, 0.55), 0.25, 0.5),
        "trim": _material("Car_Trim", (0.035, 0.04, 0.05), 0.4, 0.7),
        "dark": _material("Car_Dark", (0.012, 0.014, 0.018), 0.55, 0.3),
        "glass": _material("Car_Glass", (0.03, 0.2, 0.3), 0.05, 0.9),
        "gold": _material("Car_Gold", (0.85, 0.52, 0.14), 0.22, 1.0),
        "seat": _material("Car_Seat", (0.30, 0.10, 0.07), 0.6),
        "glow": _material("Car_Glow", (0.02, 0.05, 0.06), 0.4, emission=FLANK_GLOW, strength=4.0),
        "exhaust": _material("Car_Exhaust", (0.05, 0.08, 0.1), 0.4, emission=(0.45, 0.8, 1.0), strength=9.0),
        "head": _material("Car_Head", (0.8, 0.8, 0.7), 0.3, emission=(1.0, 0.97, 0.85), strength=8.0),
        "tail": _material("Car_Tail", (0.2, 0.02, 0.02), 0.3, emission=(1.0, 0.08, 0.05), strength=6.0),
        "green": _material("Car_NavGreen", (0.02, 0.2, 0.05), 0.3, emission=(0.1, 1.0, 0.25), strength=6.0),
        "red": _material("Car_NavRed", (0.2, 0.02, 0.02), 0.3, emission=(1.0, 0.1, 0.06), strength=6.0),
        "screen": _material("Car_Screen", (0.02, 0.06, 0.08), 0.2, emission=(0.3, 0.9, 1.0), strength=3.0),
    }


class _Mesh:
    def __init__(self, mats):
        self.mats = mats
        self.verts, self.faces, self.face_mat, self.face_smooth, self.slots = [], [], [], [], []

    def slot(self, key):
        if key not in self.slots:
            self.slots.append(key)
        return self.slots.index(key)

    def poly(self, points, key, smooth=False):
        k = len(self.verts)
        self.verts.extend(Vector(p) for p in points)
        self.faces.append(list(range(k, k + len(points))))
        self.face_mat.append(self.slot(key))
        self.face_smooth.append(smooth)

    def grid(self, rows, key, closed=True, smooth=True, cap_start=False, cap_end=False):
        """Rows of points joined into a sheet; closed: each row is a loop. The ends can be capped flat."""
        k = len(self.verts)
        n = len(rows[0])
        for row in rows:
            self.verts.extend(Vector(p) for p in row)
        slot = self.slot(key)
        span = n if closed else n - 1
        for r in range(len(rows) - 1):
            for i in range(span):
                j = (i + 1) % n
                self.faces.append([k + r * n + i, k + r * n + j, k + (r + 1) * n + j, k + (r + 1) * n + i])
                self.face_mat.append(slot)
                self.face_smooth.append(smooth)
        if closed and cap_start:
            self.faces.append([k + i for i in reversed(range(n))])
            self.face_mat.append(slot)
            self.face_smooth.append(False)
        if closed and cap_end:
            last = k + (len(rows) - 1) * n
            self.faces.append([last + i for i in range(n)])
            self.face_mat.append(slot)
            self.face_smooth.append(False)

    def tube(self, path, radii, key, sides=6, caps=True):
        path = [Vector(p) for p in path]
        rows, ref = [], None
        for i, p in enumerate(path):
            d = (path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]).normalized()
            if ref is None:
                ref = d.orthogonal().normalized()
            ref = (ref - d * ref.dot(d)).normalized()
            other = d.cross(ref)
            r = radii[i] if isinstance(radii, (list, tuple)) else radii
            rows.append([p + (ref * math.cos(a) + other * math.sin(a)) * r
                         for a in (j / sides * math.tau for j in range(sides))])
        self.grid(rows, key, True, True, caps, caps)

    def box(self, centre, size, key, smooth=False):
        cx, cy, cz = centre
        sx, sy, sz = (s / 2 for s in size)
        c = [(cx + dx * sx, cy + dy * sy, cz + dz * sz) for dz in (-1, 1) for dy in (-1, 1) for dx in (-1, 1)]
        for quad in ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)):
            self.poly([c[i] for i in quad], key, smooth)

    def ellipsoid(self, centre, radii, key, segments=14, rings=8):
        c = Vector(centre)
        rows = []
        for r in range(rings + 1):
            t = math.pi * (r / rings) - math.pi / 2
            rows.append([c + Vector((math.cos(a) * math.cos(t) * radii[0], math.sin(a) * math.cos(t) * radii[1],
                                     math.sin(t) * radii[2]))
                         for a in (i / segments * math.tau for i in range(segments))])
        self.grid(rows, key)

    def revolve_y(self, profile, centre, key, segments=16, cap_end=False):
        """A surface of revolution about the Y axis (through `centre`) from (radius, y) pairs."""
        cx, cy, cz = centre
        rows = [[(cx + math.cos(a) * r, cy + y, cz + math.sin(a) * r)
                 for a in (i / segments * math.tau for i in range(segments))] for r, y in profile]
        self.grid(rows, key, True, True, False, cap_end)

    def revolve_z(self, profile, centre, key, segments=16, cap_end=False):
        """The same about a vertical axis, from (radius, z) pairs."""
        cx, cy, cz = centre
        rows = [[(cx + math.cos(a) * r, cy + math.sin(a) * r, cz + z)
                 for a in (i / segments * math.tau for i in range(segments))] for r, z in profile]
        self.grid(rows, key, True, True, False, cap_end)

    def to_bpy(self, name):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.verts, [], self.faces)
        for key in self.slots:
            mesh.materials.append(self.mats[key])
        layer = mesh.uv_layers.new(name="UVMap")
        for poly, slot, smooth in zip(mesh.polygons, self.face_mat, self.face_smooth):
            poly.material_index = slot
            poly.use_smooth = smooth
            for loop in poly.loop_indices:
                layer.data[loop].uv = (0.5, 0.5)
        mesh.update()
        return mesh


# ---------------------------------------------------------------- the hull
# (y, half width, bottom z, top z) from tail to nose
STATIONS = [
    (-3.45, 0.26, 0.00, 0.34), (-3.1, 0.62, -0.08, 0.52), (-2.4, 1.00, -0.14, 0.74), (-1.4, 1.14, -0.20, 0.82),
    (-0.2, 1.08, -0.22, 0.74), (1.0, 0.88, -0.20, 0.58), (2.1, 0.62, -0.12, 0.42), (2.9, 0.34, -0.04, 0.26),
    (3.3, 0.16, 0.02, 0.17), (3.5, 0.05, 0.06, 0.12),
]
EXPONENT = 2.7           # the cross-section's squareness (2 is an ellipse)


def _interp(y):
    ys = [s[0] for s in STATIONS]
    y = min(max(y, ys[0]), ys[-1])
    i = max(k for k in range(len(ys) - 1) if ys[k] <= y)
    t = (y - ys[i]) / (ys[i + 1] - ys[i])
    t = t * t * (3 - 2 * t)
    a, b = STATIONS[i], STATIONS[i + 1]
    return tuple(a[k] + (b[k] - a[k]) * t for k in range(1, 4))


def _sgn_pow(v, p):
    return math.copysign(abs(v) ** p, v)


def hull_point(y, angle, lift=0.0):
    """A point on the hull's skin: angle 0 is the right flank at its widest, pi/2 the roof, -pi/2 the belly."""
    hw, zb, zt = _interp(y)
    p = 2.0 / EXPONENT
    x = hw * _sgn_pow(math.cos(angle), p)
    zc = (zb + zt) / 2
    z = zc + (zt - zb) / 2 * _sgn_pow(math.sin(angle), p)
    return Vector((x, y, z)) + Vector((math.copysign(lift, x) if abs(x) > 1e-6 else 0, 0, 0))


def _hull(m):
    ys = []
    for (a, *_), (b, *_) in zip(STATIONS, STATIONS[1:]):
        steps = max(2, int((b - a) / 0.16))
        ys += [a + (b - a) * k / steps for k in range(steps)]
    ys.append(STATIONS[-1][0])
    sides = 28
    rows = [[tuple(hull_point(y, i / sides * math.tau)) for i in range(sides)] for y in ys]
    m.grid(rows, "body", True, True, True, True)
    return ys


def _seams(m):
    """Panel lines, door cuts, shoulder and belly trim, the glowing flank strips."""
    ys = [-2.9 + 0.2 * k for k in range(0, 30)]
    for s in (-1, 1):
        # a dark shoulder line and a belly line, and the lit strip along the flank
        for angle, key, r in ((0.95, "trim", 0.018), (-0.75, "trim", 0.018), (0.12, "glow", 0.03), (-0.2, "trim", 0.016)):
            pts = []
            for y in ys:
                p = hull_point(y, angle if s > 0 else math.pi - angle, 0.012)
                pts.append(p)
            lo, hi = 0, len(pts) if key != "glow" else 22
            m.tube(pts[lo:hi] if key != "glow" else pts[2:22], r, key, 5)
        # door: two cuts across the side, joined at the top, with a gold handle
        for y0, y1 in ((-1.45, 0.65),):
            for y in (y0, y1):
                arc = [hull_point(y, (a if s > 0 else math.pi - a), 0.012) for a in (-0.35 + k * 0.1 for k in range(13))]
                m.tube(arc, 0.014, "trim", 4)
            for a in (-0.35, 0.85):
                line = [hull_point(y0 + (y1 - y0) * k / 8, (a if s > 0 else math.pi - a), 0.012) for k in range(9)]
                m.tube(line, 0.014, "trim", 4)
            h = hull_point(y1 - 0.25, 0.28 if s > 0 else math.pi - 0.28, 0.03)
            m.box((h.x, h.y, h.z), (0.04, 0.3, 0.05), "gold")
        # a side intake with slats, ahead of the door
        base = hull_point(1.7, 0.1 if s > 0 else math.pi - 0.1, 0.0)
        m.box((base.x + s * 0.008, base.y, base.z), (0.04, 0.55, 0.24), "dark")
        for k in range(5):
            m.box((base.x + s * 0.03, base.y - 0.2 + k * 0.1, base.z), (0.03, 0.035, 0.22), "trim")
        # an accent stripe along the upper flank
        line = [hull_point(y, (0.55 if s > 0 else math.pi - 0.55), 0.008) for y in ys]
        m.tube(line, 0.05, "accent", 6)
    # ridge line down the roof's centre, aft of the canopy, and vents on the rear deck
    for y in (-2.9, -2.6, -2.3, -2.0):
        for s in (-1, 1):
            p = hull_point(y, math.pi / 2 - s * 0.35)
            m.box((p.x, p.y, p.z + 0.01), (0.22, 0.09, 0.04), "dark")
    m.tube([tuple(hull_point(y, math.pi / 2, 0.0) + Vector((0, 0, 0.012))) for y in (1.0 + 0.2 * k for k in range(10))],
           0.016, "trim", 4)


def _canopy(m):
    top = hull_point(-0.4, math.pi / 2).z
    m.ellipsoid((0.0, -0.45, top - 0.08), (0.64, 1.45, 0.66), "glass", 20, 10)
    # ribs over the bubble, and a frame around its base
    for y in (-1.5, -0.95, -0.45, 0.05, 0.5):
        k = math.sqrt(max(0.0, 1 - ((y + 0.45) / 1.45) ** 2))
        arc = [(math.cos(a) * 0.645 * k, y, top - 0.08 + math.sin(a) * 0.665 * k)
               for a in (0.0 + math.pi * i / 14 for i in range(15))]
        m.tube(arc, 0.016, "trim", 5)
    base = [(math.cos(a) * 0.645, -0.45 + math.sin(a) * 1.45, top - 0.08) for a in (i / 28 * math.tau for i in range(29))]
    m.tube(base, 0.022, "trim", 5)
    # inside: two seats and the dash
    for s in (-1, 1):
        x = s * 0.3
        m.box((x, -0.55, top + 0.06), (0.4, 0.42, 0.12), "seat", True)
        m.box((x, -0.78, top + 0.3), (0.38, 0.1, 0.46), "seat", True)
        m.box((x, -0.8, top + 0.5), (0.2, 0.08, 0.12), "trim")
    m.box((0.0, 0.35, top + 0.14), (1.0, 0.4, 0.1), "dark")
    m.box((0.0, 0.2, top + 0.2), (0.6, 0.03, 0.14), "screen")
    m.tube([(-0.2, 0.05, top + 0.2), (0.0, 0.0, top + 0.28), (0.2, 0.05, top + 0.2)], 0.02, "trim", 5)


def _wing(m, s):
    """A swept wing and its winglet: airfoil sections from the root to the tip, the tip swept back."""
    sections = 9
    foil = [(0.0, 0.0), (0.04, 0.55), (0.25, 0.9), (0.6, 0.6), (1.0, 0.1), (1.0, -0.1), (0.6, -0.4), (0.25, -0.55),
            (0.04, -0.4)]
    rows = []
    for k in range(sections):
        t = k / (sections - 1)
        x = s * (0.95 + 2.35 * t)
        chord = 2.2 - 1.45 * t
        lead = -0.1 - 1.55 * t
        thick = 0.2 - 0.12 * t
        z = 0.15 - 0.3 * t * t - 0.1 * t
        rows.append([(x, lead - chord * u, z + thick * w * 0.5) for u, w in foil])
    m.grid(rows, "body", True, False, True, True)
    # the leading-edge stripe and the tip winglet, standing up and slightly out
    edge = [(s * (0.95 + 2.35 * k / 8), -0.1 - 1.55 * k / 8 + 0.012, 0.15 - 0.3 * (k / 8) ** 2 - 0.1 * k / 8 + 0.005)
            for k in range(9)]
    m.tube(edge, 0.02, "glow", 5)
    tip_x = s * 3.3
    tip_y = -1.65
    m.poly([(tip_x, tip_y - 0.05, -0.28), (tip_x, tip_y - 0.7, -0.28), (tip_x + s * 0.18, tip_y - 0.95, 0.42),
            (tip_x + s * 0.14, tip_y - 0.55, 0.5)], "accent")
    m.poly([(tip_x + s * 0.03, tip_y - 0.05, -0.28), (tip_x + s * 0.17, tip_y - 0.55, 0.5),
            (tip_x + s * 0.21, tip_y - 0.95, 0.42), (tip_x + s * 0.03, tip_y - 0.7, -0.28)], "accent")
    m.ellipsoid((tip_x, tip_y - 0.04, -0.28), (0.07, 0.1, 0.06), "green" if s > 0 else "red", 8, 5)


def _pod(m, s):
    """A thruster pod under the wing: nacelle, gold intake ring, exhaust disc, and a lift fan below."""
    x, z = s * 2.05, -0.28
    y0 = -2.2
    m.revolve_y([(0.0, y0 + 1.95), (0.16, y0 + 1.9), (0.27, y0 + 1.6), (0.3, y0 + 1.0), (0.3, y0 + 0.2), (0.26, y0 - 0.1),
                 (0.22, y0 - 0.25)], (x, 0.0, z), "body", 18)
    m.revolve_y([(0.2, y0 + 1.9), (0.32, y0 + 1.82), (0.32, y0 + 1.7), (0.2, y0 + 1.62)], (x, 0.0, z), "gold", 18)
    m.revolve_y([(0.21, y0 - 0.25), (0.21, y0 - 0.33), (0.0, y0 - 0.31)], (x, 0.0, z), "exhaust", 18)
    m.revolve_y([(0.28, y0 - 0.06), (0.28, y0 - 0.26), (0.23, y0 - 0.26), (0.23, y0 - 0.06)], (x, 0.0, z), "trim", 18)
    m.tube([(x, y0 + 0.2, z), (x, y0 + 1.3, z)], 0.31, "accent", 14, False)
    # the pylon to the wing
    m.poly([(x - 0.07, y0 + 1.5, z + 0.25), (x + 0.07, y0 + 1.5, z + 0.25), (x + 0.07, y0 + 0.2, z + 0.28),
            (x - 0.07, y0 + 0.2, z + 0.28)], "trim")
    m.box((x, y0 + 0.8, z + 0.3), (0.12, 1.2, 0.18), "trim")


def _nozzles(m):
    for s in (-1, 1):
        x, y, z = s * 0.42, -3.32, 0.22
        m.revolve_y([(0.2, y + 0.3), (0.24, y + 0.0), (0.26, y - 0.2), (0.3, y - 0.35)], (x, 0.0, z), "trim", 16)
        m.revolve_y([(0.27, y - 0.34), (0.27, y - 0.44), (0.0, y - 0.42)], (x, 0.0, z), "exhaust", 16)
        m.revolve_y([(0.3, y - 0.35), (0.3, y - 0.4), (0.25, y - 0.4)], (x, 0.0, z), "gold", 16)
    # tail fin and tailplanes
    m.poly([(0.0, -1.7, 0.74), (0.0, -3.0, 0.55), (0.0, -3.5, 1.5), (0.0, -3.0, 1.55)], "body")
    m.poly([(0.05, -1.7, 0.74), (0.05, -3.0, 1.55), (0.05, -3.5, 1.5), (0.05, -3.0, 0.55)], "body")
    m.poly([(-0.025, -3.0, 1.2), (-0.025, -3.45, 1.5), (-0.025, -3.4, 1.6), (-0.025, -3.0, 1.55)], "accent")
    m.ellipsoid((0.0, -3.5, 1.56), (0.05, 0.08, 0.05), "red", 8, 5)
    for s in (-1, 1):
        m.poly([(s * 0.5, -2.9, 0.42), (s * 1.7, -3.55, 0.5), (s * 1.7, -3.9, 0.5), (s * 0.5, -3.4, 0.46)], "body")
        m.poly([(s * 0.5, -2.9, 0.37), (s * 0.5, -3.4, 0.41), (s * 1.7, -3.9, 0.46), (s * 1.7, -3.55, 0.46)], "body")
        m.box((s * 1.7, -3.72, 0.48), (0.06, 0.4, 0.08), "glow")
        # tail light bar
        m.box((s * 0.78, -3.0, 0.5), (0.5, 0.05, 0.07), "tail")


def _underside(m):
    """Lift fans in recessed housings, a skid plate and the belly lights."""
    for sx in (-1, 1):
        for y in (-1.9, 1.3):
            x, z = sx * 0.62, -0.19
            m.revolve_z([(0.4, 0.04), (0.4, -0.04), (0.33, -0.07), (0.33, -0.01)], (x, y, z), "trim", 20)
            m.revolve_z([(0.32, -0.04), (0.32, -0.05), (0.0, -0.05)], (x, y, z), "exhaust", 20, False)
            for k in range(6):
                a = k / 6 * math.pi
                m.tube([(x - math.cos(a) * 0.32, y - math.sin(a) * 0.32, z - 0.06),
                        (x + math.cos(a) * 0.32, y + math.sin(a) * 0.32, z - 0.06)], 0.012, "dark", 4)
    m.box((0.0, 0.0, -0.215), (0.5, 4.0, 0.03), "trim")
    m.box((0.0, 0.0, -0.235), (0.2, 3.6, 0.02), "glow")


def _lights(m):
    for s in (-1, 1):
        p = hull_point(3.0, 0.45 if s > 0 else math.pi - 0.45, 0.01)
        m.ellipsoid((p.x, p.y, p.z), (0.12, 0.17, 0.07), "head", 10, 6)
        q = hull_point(2.55, 0.2 if s > 0 else math.pi - 0.2, 0.01)
        m.box((q.x, q.y, q.z), (0.05, 0.3, 0.05), "glow")
    # a mast and its beacon
    m.tube([(0.0, -2.2, 0.85), (0.0, -2.25, 1.4)], 0.012, "trim", 4)
    m.ellipsoid((0.0, -2.25, 1.43), (0.04, 0.04, 0.04), "red", 6, 4)
    # a sensor blister under the nose
    m.ellipsoid((0.0, 2.7, -0.09), (0.12, 0.2, 0.07), "glass", 8, 5)


def build(name="Flyer"):
    m = _Mesh(materials())
    _hull(m)
    _seams(m)
    _canopy(m)
    for s in (-1, 1):
        _wing(m, s)
        _pod(m, s)
    _nozzles(m)
    _underside(m)
    _lights(m)
    return m.to_bpy(name)
