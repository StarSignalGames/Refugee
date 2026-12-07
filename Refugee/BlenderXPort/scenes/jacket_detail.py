"""The layout of the player's leather jacket: where its seams, stitched edges, zips, pockets, knit cuffs and wrinkles are.

One description serves both the sculpt (the displacement of the distance field) and the bake (per-vertex distances to
the nearest seam, edge and zip, from which the stitches and zip teeth are drawn at texture resolution).

Coordinates are the character's: metres, -Y in front, +X his left. The torso's layout is in (|x|, z) for the front and
back; the sleeves' in (metres along from the shoulder, angle around the arm).
"""

import numpy as np

import sdf_sculpt as sd

FAR = 1.0                       # "no line here"
CUFF = 0.062                    # length of the knitted cuff
HEM_Z = 1.040                   # top of the hem band
ZIP_X = 0.0515                  # the front zip, just in from the open edge (the opening's half width is 0.046)


class Lines:
    """The nearest line of each kind at each point: distance, and metres along it."""

    def __init__(self, shape):
        self.d = {k: np.full(shape, FAR) for k in ("seam", "edge", "zip")}
        self.s = {k: np.zeros(shape) for k in ("seam", "edge", "zip")}

    def put(self, kind, d, s, gate):
        d = np.where(gate, d, FAR)
        closer = d < self.d[kind]
        self.s[kind] = np.where(closer, s, self.s[kind])
        self.d[kind] = np.where(closer, d, self.d[kind])


def segment(u, v, a, b):
    """Distance from (u, v) to the segment a-b, and the metres along it."""
    au, av = a
    du, dv = b[0] - au, b[1] - av
    length = (du * du + dv * dv) ** 0.5
    t = np.clip(((u - au) * du + (v - av) * dv) / (length * length), 0.0, 1.0)
    return np.hypot(u - au - du * t, v - av - dv * t), t * length


def rect(u, v, cu, cv, hu, hv, r):
    """Signed distance to a rounded rectangle (negative inside)."""
    qu, qv = np.abs(u - cu) - hu + r, np.abs(v - cv) - hv + r
    return np.hypot(np.maximum(qu, 0), np.maximum(qv, 0)) + np.minimum(np.maximum(qu, qv), 0) - r


def inside(distance, soft=0.0022):
    return sd.smoothstep(soft * 0.5, -soft * 0.5, distance)


# ---------------------------------------------------------------- the collar
NECK_Y = 0.014                              # the neck's axis
COLLAR_GAP = 0.80                           # radians either side of straight ahead that stay open
COLLAR_TOP = (0.0745, 1.5265)               # where it folds over: radius from the neck's axis, z
COLLAR_THICK = 0.0036


def collar_coords(X, Y, Z):
    """For the turned-down collar: angle from straight ahead (0..pi), metres out along the leaf from the fold, the leaf's
    length there, and the distance from its middle surface."""
    angle = np.abs(np.arctan2(X, -(Y - NECK_Y)))
    radius = np.hypot(X, Y - NECK_Y)
    point = np.exp(-((angle - COLLAR_GAP - 0.08) / 0.46) ** 2)          # the pointed ends at the front
    r1 = 0.101 + 0.003 * sd.smoothstep(2.4, 1.2, angle) + 0.030 * point
    z1 = 1.490 - 0.014 * sd.smoothstep(2.6, 1.0, angle) - 0.030 * point
    dr, dz = r1 - COLLAR_TOP[0], z1 - COLLAR_TOP[1]
    length = np.hypot(dr, dz)
    t = np.clip(((radius - COLLAR_TOP[0]) * dr + (Z - COLLAR_TOP[1]) * dz) / (length * length), 0.0, 1.0)
    bow = 0.0045 * np.sin(np.pi * t)                                    # the leaf rolls over rather than lying flat
    v = np.hypot(radius - COLLAR_TOP[0] - dr * t, Z - bow - COLLAR_TOP[1] - dz * t)
    return angle, t * length, length, v


def collar_leaf(X, Y, Z):
    """Distance to the turned-down collar: a wedge from the fold to the leaf's edge, so nothing shows through under it."""
    X, Y, Z = np.broadcast_arrays(X, Y, Z)
    angle = np.abs(np.arctan2(X, -(Y - NECK_Y)))
    radius = np.hypot(X, Y - NECK_Y)
    _, _, length, v = collar_coords(X, Y, Z)
    point = np.exp(-((angle - COLLAR_GAP - 0.08) / 0.46) ** 2)
    r1 = 0.101 + 0.003 * sd.smoothstep(2.4, 1.2, angle) + 0.030 * point
    z1 = 1.490 - 0.014 * sd.smoothstep(2.6, 1.0, angle) - 0.030 * point
    corners = [(COLLAR_TOP[0], COLLAR_TOP[1] + 0 * r1), (r1, z1), (np.maximum(0.076, r1 - 0.020), z1 - 0.007)]
    sides, edge = [], None
    for k in range(3):
        (ar, az), (br, bz) = corners[k], corners[(k + 1) % 3]
        dr, dz = br - ar, bz - az
        t = np.clip(((radius - ar) * dr + (Z - az) * dz) / (dr * dr + dz * dz), 0.0, 1.0)
        d = np.hypot(radius - ar - dr * t, Z - az - dz * t)
        edge = d if edge is None else np.minimum(edge, d)
        sides.append(dr * (Z - az) - dz * (radius - ar))
    within = ((sides[0] <= 0) & (sides[1] <= 0) & (sides[2] <= 0)) | ((sides[0] >= 0) & (sides[1] >= 0) & (sides[2] >= 0))
    wedge = np.where(within, -edge, edge)
    ends = (COLLAR_GAP - angle) * radius
    return np.maximum(np.minimum(wedge, v) - COLLAR_THICK, ends)


# ---------------------------------------------------------------- torso
POCKET = (0.109, 1.100, 0.047, 0.050)      # lower patch pockets: centre |x|, z, half sizes
FLAP = (0.109, 1.150, 0.050, 0.022)
CHEST_ZIP = ((0.112, 1.352), (0.092, 1.236))
SNAPS = [(0.109, 1.138), (-0.109, 1.138), (0.064, 1.425), (0.064, 1.020)]       # (x, z), on the front


def torso(X, Y, Z):
    """(lines, raised height, wear-prone edge mask) for the body of the jacket."""
    X, Y, Z = np.broadcast_arrays(X, Y, Z)
    ax = np.abs(X)
    L = Lines(X.shape)
    body = (ax < 0.200) & (Z < 1.545)
    front, back = body & (Y < 0.004), body & (Y > 0.030)
    around = np.arctan2(X, -Y) * 0.15

    # front: the zip and the placket beside it
    L.put("zip", np.abs(ax - ZIP_X), Z, front & (Z > 0.988) & (Z < 1.432))
    L.put("edge", np.abs(ax - 0.0695), Z, front & (Z > HEM_Z) & (Z < 1.425))
    # the yoke seam across the chest, and the shoulder seam over the top
    d, s = segment(ax, Z, (0.069, 1.338), (0.185, 1.352))
    L.put("seam", d, s, front)
    L.put("seam", np.abs(Y - 0.020), ax, body & (Z > 1.425) & (ax > 0.080) & (ax < 0.185))
    # chest zip pockets: the zip in a raised, stitched welt
    d, s = segment(ax, Z, *CHEST_ZIP)
    L.put("zip", d, s, front & (d < 0.02))
    L.put("edge", np.abs(d - 0.0105), s, front & (d < 0.03))
    welt = np.where(front, inside(d - 0.0108), 0.0)
    # lower patch pockets with flaps
    pocket = rect(ax, Z, *POCKET, 0.012)
    flap = rect(ax, Z, *FLAP, 0.007)
    for sdf, inset in ((pocket, 0.0045), (flap, 0.0040)):
        L.put("edge", np.abs(sdf + inset), around + Z, front & (sdf < 0.02))
    raised = np.where(front, inside(pocket) * 0.0042 + inside(flap, 0.0018) * 0.0040, 0.0) + welt * 0.0018
    wear = np.where(front, np.maximum(np.exp(-(pocket / 0.003) ** 2), np.exp(-(flap / 0.003) ** 2)), 0.0)
    # the side seam, and the back: yoke and two panel seams
    L.put("seam", np.abs(Y - 0.018), Z, body & (ax > 0.112) & (Z > HEM_Z) & (Z < 1.270))
    L.put("seam", np.abs(Z - (1.372 - 0.10 * ax * ax / 0.17)), around, back)
    L.put("seam", np.abs(ax - (0.074 + (Z - HEM_Z) * 0.09)), Z, back & (Z > HEM_Z) & (Z < 1.372))
    # the hem band
    L.put("seam", np.abs(Z - HEM_Z), around, body)
    L.put("edge", np.abs(Z - 0.996), around, body)
    wear = np.maximum(wear, np.where(body, np.exp(-((Z - 0.988) / 0.004) ** 2), 0.0))
    # the collar: stitched round just inside its edge, and along the fold
    angle, u, length, v = collar_coords(X, Y, Z)
    collar = (v < 0.0070) & (Z > 1.43) & (angle > COLLAR_GAP - 0.02)
    ring = angle * 0.09
    for kind in ("seam", "zip", "edge"):                      # nothing else's lines show on it
        L.d[kind] = np.where(collar, FAR, L.d[kind])
    ends = (angle - COLLAR_GAP) * np.hypot(X, Y - NECK_Y)
    L.put("edge", np.minimum(np.abs(length - u - 0.0050), np.where(u > 0.004, np.abs(ends - 0.0050), FAR)), ring + u, collar)
    L.put("edge", np.abs(u - 0.010), ring, collar & (ends > 0.005))
    wear = np.maximum(wear, np.where(collar, np.maximum(np.exp(-((length - u) / 0.004) ** 2), 0.6 * np.exp(-(u / 0.006) ** 2)), 0.0))
    wear = np.maximum(wear, np.where(front, np.exp(-((ax - 0.047) / 0.003) ** 2), 0.0))
    return L, raised, wear


# ---------------------------------------------------------------- sleeves
def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Sleeve:
    def __init__(self, J, side, coords):
        sh, el, wr = J[f"shoulder{side}"], J[f"elbow{side}"], J[f"wrist{side}"]
        self.side, self.coords = side, coords
        self.upper = float(np.linalg.norm(el - sh))
        self.total = self.upper + float(np.linalg.norm(wr - el))
        axis = (wr - sh) / np.linalg.norm(wr - sh)
        frame = sd.frame_from(axis, (0, -1, 0))

        def angle(direction):
            direction = np.asarray(direction, float)
            return float(np.arctan2(direction @ frame[:, 2], direction @ frame[:, 0]))

        s = 1.0 if side == "L" else -1.0
        self.back = angle((0, 1, 0))
        self.out = angle((0.7 * s, -0.25, 0.7))       # the outer face of the upper arm, turned a little to the front
        self.inner = angle((-0.3 * s, -1.0, -0.3))    # the crook of the elbow
        sh_, wr_ = np.asarray(sh), np.asarray(wr)
        self.lo, self.hi = np.minimum(sh_, wr_) - 0.12, np.maximum(sh_, wr_) + 0.12

    def at(self, X, Y, Z):
        t, ang, dist = self.coords(X, Y, Z, self.side)
        X = np.broadcast_to(X, t.shape)
        s = 1.0 if self.side == "L" else -1.0
        near = (dist < 0.092) & (t > 0.028) & (t < self.total + 0.01) & (s * X > 0.140)
        return t, ang, dist, near

    def lines(self, X, Y, Z):
        """(lines, raised height, wear, knit mask)."""
        t, ang, dist, near = self.at(X, Y, Z)
        L = Lines(t.shape)
        cuff = self.total - CUFF
        leather = near & (t < cuff)
        L.put("seam", np.abs(t - 0.052), ang * 0.06, near & (dist < 0.085))                  # the armhole
        L.put("seam", np.abs(_wrap(ang - self.back)) * dist, t, leather & (t > 0.052))       # along the back of the arm
        L.put("seam", np.abs(t - cuff), ang * 0.045, near)
        L.put("edge", np.abs(t - (cuff - 0.011)), ang * 0.045, near)
        raised = np.zeros(t.shape)
        wear = np.where(leather, np.exp(-((t - self.upper - 0.01) / 0.05) ** 2) * sd.smoothstep(1.4, 0.5, np.abs(_wrap(ang - self.back))), 0.0)
        if self.side == "L":                                                                 # the pocket on his left arm
            across = _wrap(ang - self.out) * dist
            patch = rect(across, t, 0.0, 0.140, 0.031, 0.040, 0.006)
            gate = leather & (np.abs(_wrap(ang - self.out)) < 1.4)
            L.put("edge", np.abs(patch + 0.0042), across + t, gate & (patch < 0.02))
            d, s = segment(across, t, (-0.024, 0.118), (0.024, 0.118))
            L.put("zip", d, s, gate & (d < 0.02))
            raised = np.where(gate, inside(patch) * 0.0030, 0.0)
            wear = np.maximum(wear, np.where(gate, np.exp(-(patch / 0.003) ** 2), 0.0))
        knit = np.where(near, sd.smoothstep(cuff - 0.001, cuff + 0.002, t), 0.0)
        return L, raised, wear, knit

    def wrinkles(self, X, Y, Z):
        """Displacement of the sleeve (outer and inner surface alike): leather bunched above the cuff and at the elbow."""
        t, ang, dist, _ = self.at(X, Y, Z)
        near = sd.smoothstep(0.100, 0.070, dist)
        cuff = self.total - CUFF
        ramp = sd.smoothstep(0.045, 0.11, t) * sd.smoothstep(cuff - 0.002, cuff - 0.022, t)
        c, s_ = np.cos(ang), np.sin(ang)
        seed = 3 if self.side == "L" else 4
        warp = sd.fbm(t / 0.07, c * 1.4 + 5.0, s_ * 1.4, seed=seed + 10, octaves=2)
        bunch = np.exp(-((t - self.upper) / 0.075) ** 2) * (0.55 + 0.45 * np.cos(_wrap(ang - self.inner)))
        bunch += 0.75 * np.exp(-((t - (cuff - 0.040)) / 0.045) ** 2) + 0.35 * np.exp(-((t - 0.09) / 0.05) ** 2)
        wave = np.sin(2 * np.pi * (t / 0.034 + warp * 2.4 + 0.22 * np.sin(ang * 2 + t * 23)))
        crease = np.sign(wave) * np.abs(wave) ** 0.7
        ridge = sd.ridged(t / 0.040 + c * 0.8, c * 1.5 + 7.0, s_ * 1.5 + t / 0.11, seed=seed)
        puff = sd.smoothstep(cuff - 0.09, cuff - 0.025, t) * sd.smoothstep(cuff - 0.001, cuff - 0.020, t)
        return (crease * bunch * 0.0036 + (ridge - 0.45) * 0.0022 - puff * 0.0030) * ramp * near

    def knit_ribs(self, X, Y, Z):
        t, ang, dist, near = self.at(X, Y, Z)
        band = sd.smoothstep(self.total - CUFF - 0.001, self.total - CUFF + 0.005, t) * near
        # the knit is drawn in under the leather, and ribbed
        return band * (0.0034 + 0.0009 * np.sin(ang * 38))


def torso_wrinkles(X, Y, Z):
    ax = np.abs(X)
    low = sd.smoothstep(1.215, 1.075, Z) * sd.smoothstep(HEM_Z, HEM_Z + 0.03, Z)
    pit = np.exp(-((ax - 0.150) / 0.050) ** 2 - ((Z - 1.330) / 0.090) ** 2)
    crook = np.exp(-((ax - 0.075) / 0.05) ** 2 - ((Z - 1.20) / 0.05) ** 2)
    r = sd.ridged(X / 0.075, Y / 0.075, Z / 0.024, seed=6)
    r2 = sd.ridged((ax - Z * 0.6) / 0.030, Y / 0.05, (Z + ax) / 0.050, seed=7)
    r3 = sd.ridged((ax + Z * 0.5) / 0.028, Y / 0.06, (Z - ax * 0.5) / 0.07, seed=9)
    return (r - 0.45) * 0.0040 * low + (r2 - 0.45) * 0.0040 * pit + (r3 - 0.45) * 0.0026 * crook


# ---------------------------------------------------------------- put together
def features(X, Y, Z, sleeves):
    """(lines, raised, wear, knit) over any points, torso and both sleeves."""
    L, raised, wear = torso(X, Y, Z)
    knit = np.zeros(L.d["seam"].shape)
    for sleeve in sleeves:
        M, r, w, k = sleeve.lines(X, Y, Z)
        for kind in L.d:
            L.put(kind, M.d[kind], M.s[kind], True)
        raised, wear, knit = np.maximum(raised, r), np.maximum(wear, w), np.maximum(knit, k)
    return L, raised, wear, knit


def relief(L, raised, knit):
    """The displacement the layout makes (positive pushes the surface in)."""
    leather = 1.0 - knit
    out = -raised
    out += 0.0017 * np.exp(-(L.d["seam"] / 0.0024) ** 2) * leather
    out -= 0.0006 * np.exp(-((L.d["seam"] - 0.0048) / 0.0022) ** 2) * leather    # the rolled edges either side of a seam
    out += 0.0009 * np.exp(-(L.d["edge"] / 0.0016) ** 2) * leather
    out += 0.0014 * np.exp(-((L.d["zip"] - 0.0058) / 0.0018) ** 2) - 0.0013 * inside(L.d["zip"] - 0.0027, 0.0016)
    return out


def sculpt(F, inner, sleeves):
    """Cuts the layout into the outer field; wrinkles move the outer and inner surfaces together."""
    boxes = [((-0.22, -0.22, 0.975), (0.22, 0.20, 1.545), None)] + [(s.lo, s.hi, s) for s in sleeves]
    for lo, hi, sleeve in boxes:
        sl = F._slices(np.asarray(lo, float), np.asarray(hi, float), 0.0)
        X, Y, Z = F.coords(sl)
        if sleeve is None:
            L, raised, _ = torso(X, Y, Z)
            move = relief(L, raised, 0.0)
        else:
            L, raised, _, knit = sleeve.lines(X, Y, Z)
            move = relief(L, raised, knit) + sleeve.knit_ribs(X, Y, Z)
        del L, raised
        F.D[sl] = (F.D[sl] + move).astype(np.float32)
        del move
    for field in (F, inner):
        field.displace(torso_wrinkles, (-0.3, -0.3, 0.98), (0.3, 0.3, 1.45))
        for sleeve in sleeves:
            field.displace(sleeve.wrinkles, sleeve.lo, sleeve.hi)
        field.displace(lambda X, Y, Z: sd.fbm(X / 0.034, Y / 0.034, Z / 0.034, seed=8, octaves=3) * 0.0007)


def _trilinear(field, p):
    g = (p - field.lo) / field.voxel
    i = np.clip(np.floor(g).astype(int), 0, np.array(field.shape) - 2)
    f = np.clip(g - i, 0.0, 1.0)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + w * field.D[i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz]
    return out


def attributes(mesh, inner, sleeves):
    """Gives the sculpt's vertices what the leather's bake reads."""
    n = len(mesh.vertices)
    co = np.empty(n * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(n, 3).astype(np.float64)
    L, _, wear, knit = features(co[:, 0], co[:, 1], co[:, 2], sleeves)
    values = {"j_wear": wear, "j_knit": knit, "j_lining": sd.smoothstep(0.0030, 0.0014, np.abs(_trilinear(inner, co)))}
    for kind in L.d:
        values[f"j_{kind}_d"] = np.minimum(L.d[kind], 0.05)
        values[f"j_{kind}_s"] = L.s[kind]
    for name, v in values.items():
        a = mesh.attributes.get(name) or mesh.attributes.new(name, "FLOAT", "POINT")
        a.data.foreach_set("value", np.asarray(v, np.float32))
