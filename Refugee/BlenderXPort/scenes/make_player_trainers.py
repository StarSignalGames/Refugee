"""The player's footwear: high-top sci-fi trainers in place of the hiking boots. Replaces the mesh, textures and weights of
Player_Boots (the object keeps its name, so nothing that refers to it changes).

  blender-launcher -b scenes/Characters/Player/Player.blend --python BlenderXPort/scenes/make_player_trainers.py

make_player_human.py also runs it before it saves, so building the head again keeps the trainers.

One shoe is modelled (the left, as a signed-distance field), mirrored for the right. Every part of the design (sole layers,
heel shell, toe cap, side blade, ankle strap, velcro patches, light strip) is one function of the position, which both shapes the
surface and colours it, so the two cannot drift apart. The maps are worked out from a baked position map.
"""

import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sdf_sculpt as sd  # noqa: E402

FOLDER = os.path.abspath(os.path.join(HERE, "..", "..", "scenes", "Characters", "Player"))
TEXTURES = os.path.join(FOLDER, "textures")
SIZE = 2048
TRIANGLES = 20000             # both shoes
CENTRE = 0.118                # the foot's middle line, from the body's
GLOW_STRENGTH = 2.2
# the two velcro straps over the instep: where each lies along the shoe, and how far round it reaches (degrees from the
# top of the cross-section; negative: the inner side, where it is anchored)
STRAPS = (-0.108, -0.074)
STRAP_FROM, STRAP_TO = -50.0, 58.0
STRAP_WIDTH, STRAP_THICK = 0.024, 0.0022
STRAP_SLANT = 0.010          # the free end sits this much further back than the anchor

# ---------------------------------------------------------------- the design, along the shoe (y: toe -0.214, heel +0.094)
HEEL, TOE = 0.094, -0.214


def curve(y, points):
    p = np.array(points, dtype=np.float64)
    return np.interp(y, p[:, 0], p[:, 1])


def half_width(y):
    return curve(y, [(TOE, 0.0), (-0.210, 0.022), (-0.200, 0.036), (-0.175, 0.049), (-0.125, 0.056), (-0.060, 0.049),
                     (-0.010, 0.046), (0.040, 0.049), (0.072, 0.042), (0.088, 0.028), (HEEL, 0.0)])


def sole_bottom(y):
    return curve(y, [(TOE, 0.019), (-0.190, 0.008), (-0.150, 0.0), (0.066, 0.0), (HEEL, 0.008)])


def sole_top(y):
    return curve(y, [(TOE, 0.040), (-0.180, 0.033), (-0.125, 0.031), (-0.055, 0.037), (-0.005, 0.043), (0.040, 0.054), (HEEL, 0.054)])


def upper_top(y):
    return curve(y, [(TOE, 0.040), (-0.205, 0.056), (-0.180, 0.068), (-0.130, 0.079), (-0.085, 0.095), (-0.050, 0.122),
                     (-0.020, 0.140), (0.040, 0.128), (0.075, 0.108), (HEEL, 0.070)])


def band(v, lo, hi, soft=0.0012):
    """1 inside [lo, hi]."""
    return sd.smoothstep(lo - soft, lo + soft, v) * (1.0 - sd.smoothstep(hi - soft, hi + soft, v))


def around(u, y, z):
    """The angle round the shoe's cross-section (degrees from its top, outward positive)."""
    return np.degrees(np.arctan2(u, z - (sole_top(y) - 0.008)))


def strap_line(y0, t):
    """A strap's middle (along the shoe) at fraction t from its anchored end to its free end."""
    return y0 + STRAP_SLANT * (t - 0.5)


def segment(a, b, p, q):
    """Distance in a plane from (p, q) to the segment a-b."""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    t = np.clip(((p - ax) * dx + (q - ay) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
    return np.hypot(p - ax - dx * t, q - ay - dy * t)


def path(points, p, q):
    d = segment(points[0], points[1], p, q)
    for a, b in zip(points[1:], points[2:]):
        d = np.minimum(d, segment(a, b, p, q))
    return d


def parts(u, y, z):
    """The masks (0..1) of every part at points of the left shoe (u: from its middle line, outward positive)."""
    au = np.abs(u)
    top, bottom = sole_top(y), sole_bottom(y)
    m = {}
    m["outsole"] = 1.0 - sd.smoothstep(bottom + 0.0095, bottom + 0.0115, z)
    m["sole"] = 1.0 - sd.smoothstep(top - 0.001, top + 0.001, z)
    midsole = m["sole"] * (1.0 - m["outsole"])
    m["midsole"] = midsole
    upper = 1.0 - m["sole"]
    sides = sd.smoothstep(0.016, 0.024, au)
    # the light strip: set in a channel along the midsole's sides, rising round the heel
    line = curve(y, [(-0.150, 0.0215), (-0.060, 0.024), (0.000, 0.029), (0.045, 0.039), (HEEL, 0.040)])
    m["channel"] = midsole * band(y, -0.160, 0.100, 0.004) * band(z, line - 0.0042, line + 0.0042, 0.0008)
    m["light"] = midsole * band(y, -0.148, 0.100, 0.004) * band(z, line - 0.0022, line + 0.0022, 0.0006)
    # three slanted vents low in the heel
    slant = y - (z - 0.025) * 0.55
    m["vents"] = midsole * sides * band(z, 0.016, 0.031) * (band(slant, 0.018, 0.026) + band(slant, 0.034, 0.042) + band(slant, 0.050, 0.058))
    # heel shell: a hard cup behind, higher at the back
    edge = curve(z, [(0.04, 0.020), (0.08, 0.040), (0.12, 0.060), (0.15, 0.075)])
    m["heel"] = upper * sd.smoothstep(edge - 0.0012, edge + 0.0012, y) * (1.0 - sd.smoothstep(0.1165, 0.1185, z))
    m["toecap"] = upper * (1.0 - sd.smoothstep(-0.171, -0.168, y + (au / 0.05) ** 2 * -0.012))
    # the side blade: from low on the heel forward and up to the straps, tapering
    blade = path([(0.040, 0.066), (-0.030, 0.071), (-0.090, 0.060), (-0.140, 0.052)], y, z)
    blade_width = curve(y, [(-0.140, 0.0025), (-0.060, 0.010), (0.040, 0.012)])
    riser = path([(-0.012, 0.071), (-0.047, 0.108)], y, z)
    m["blade"] = upper * sides * np.maximum(1.0 - sd.smoothstep(blade_width - 0.001, blade_width + 0.001, blade),
                                            1.0 - sd.smoothstep(0.0055, 0.0072, riser)) * (1.0 - m["heel"])
    m["blade_line"] = upper * sides * (1.0 - sd.smoothstep(0.0009, 0.0018, path([(0.034, 0.066), (-0.030, 0.071), (-0.088, 0.060)], y, z))) * (u > 0)
    # the ankle strap, a little higher behind
    strap_z = 0.140 + (y - 0.022) * 0.16
    m["strap"] = band(z, strap_z - 0.0105, strap_z + 0.0105, 0.0008) * (1.0 - m["sole"])
    buckle = np.maximum(np.abs(y - 0.016) - 0.0105, np.abs(z - strap_z) - 0.0085)
    m["buckle"] = (u > 0.030) * (1.0 - sd.smoothstep(-0.0006, 0.0006, buckle))
    m["buckle_light"] = m["buckle"] * band(y, 0.0135, 0.0185, 0.0006) * band(z, strap_z - 0.0050, strap_z + 0.0050, 0.0006)
    m["collar"] = sd.smoothstep(0.171, 0.173, z)
    # the tongue
    on_top = sd.smoothstep(upper_top(y) - 0.022, upper_top(y) - 0.014, z) * (1.0 - sd.smoothstep(0.020, 0.023, au))
    tongue = on_top * band(y, -0.128, -0.036, 0.002) * upper
    m["tongue"] = tongue
    # the patches the straps' hooks fasten to: they show just past each free end
    angle = around(u, y, z)
    t_end = (angle - STRAP_FROM) / (STRAP_TO - STRAP_FROM)
    patch = sum(band(y - strap_line(row, 1.0), -STRAP_WIDTH * 0.40, STRAP_WIDTH * 0.40, 0.0008) for row in STRAPS)
    m["patch"] = upper * (u > 0) * band(t_end, 0.86, 1.055, 0.006) * np.clip(patch, 0, 1)
    # the pull tab at the back
    m["tab"] = sd.smoothstep(0.050, 0.054, y) * (1.0 - sd.smoothstep(0.0085, 0.0100, au)) * band(z, 0.124, 0.162)     # under the trouser hem
    # seams in the knit
    seam = np.minimum(path([(-0.168, 0.036), (-0.130, 0.060), (-0.075, 0.083), (-0.045, 0.118), (-0.030, 0.170)], y, z),
                      path([(0.040, 0.120), (-0.010, 0.095), (-0.055, 0.048)], y, z))
    m["seam"] = upper * sides * (1.0 - sd.smoothstep(0.0007, 0.0016, seam)) * (1.0 - m["blade"])
    return m


def tread(u, y, z):
    """Grooves across the outsole."""
    wave = np.sin((y + np.abs(u) * 0.55) * 2 * math.pi / 0.017)
    return (1.0 - sd.smoothstep(0.0045, 0.0070, z - sole_bottom(y))) * (wave > 0.55)


# ---------------------------------------------------------------- shape
def shoe_field():
    F = sd.Field((CENTRE - 0.068, -0.226, -0.004), (CENTRE + 0.068, 0.108, 0.196), 0.0013, margin=0.02)

    def sole(X, Y, Z):
        u = X - CENTRE
        # a little wider at the foot of the sole, so it flares
        flare = 0.0035 * np.clip((sole_top(Y) - Z) / 0.03, 0.0, 1.0)
        side = np.abs(u) - (half_width(Y) + flare)
        ends = np.maximum(TOE - Y, Y - HEEL - 0.002)
        upright = np.maximum(sole_bottom(Y) - Z, Z - sole_top(Y))
        return sd.smax(sd.smax(side, ends, 0.006), upright, 0.004)

    def upper(X, Y, Z):
        u = X - CENTRE
        base = sole_top(Y) - 0.008
        a = np.maximum(half_width(Y) - 0.0035, 0.001)
        b = np.maximum(upper_top(Y) - base, 0.001)
        r = (np.abs(u / a) ** 2.4 + np.abs(np.maximum(Z - base, 0.0) / b) ** 2.2) ** (1 / 2.3)
        # (never scaled down to nothing: the relief would push such near-zero distances inside, as floating scraps)
        body = (r - 1.0) * np.maximum(np.minimum(a, b), 0.018)
        return sd.smax(np.maximum(body, base - Z), np.maximum(TOE + 0.004 - Y, Y - HEEL + 0.008), 0.012)

    def collar(X, Y, Z):
        u = X - CENTRE - (-0.002)
        t = np.clip((Z - 0.060) / 0.120, 0.0, 1.0)
        cy = 0.026 - 0.004 * t
        rx = 0.049 + 0.002 * t + 0.004 * (1 - t)
        ry = 0.058 - 0.004 * t
        r = np.sqrt((u / rx) ** 2 + ((Y - cy) / ry) ** 2)
        round_ = (r - 1.0) * np.minimum(rx, ry)
        rim = 0.180 - (Y - cy) * -0.10            # a touch higher behind
        return sd.smax(round_, np.maximum(0.055 - Z, Z - rim), 0.007)

    lo, hi = (CENTRE - 0.066, -0.222, -0.002), (CENTRE + 0.066, 0.104, 0.194)
    F.add(sd.Func(upper, lo, hi))
    F.add(sd.Func(collar, lo, hi), 0.020)
    F.add(sd.Func(sole, lo, hi), 0.0025)
    F.cut(sd.Func(lambda X, Y, Z: np.sqrt((X - CENTRE + 0.002) ** 2 + (Y - 0.022) ** 2) - 0.040 + np.maximum(0.160 - Z, 0.0) * 9,
                  lo, hi), 0.004)                                       # the opening (the leg is inside it)

    def relief(X, Y, Z):
        u = X - CENTRE
        m = parts(u, Y, Z)
        out = (m["heel"] * 0.0030 + m["toecap"] * 0.0018 + m["blade"] * 0.0022 + m["strap"] * 0.0032 + m["buckle"] * 0.0030
               + m["collar"] * 0.0022 + m["patch"] * 0.0006 + m["tab"] * 0.0030 - m["tongue"] * 0.0006
               - m["seam"] * 0.0010 - m["blade_line"] * 0.0010 - m["channel"] * 0.0030 + m["light"] * 0.0016
               - m["vents"] * 0.0040 - m["buckle_light"] * 0.0008)
        out = out - tread(u, Y, Z) * 0.0028
        out = out - band(Z, sole_bottom(Y) + 0.0098, sole_bottom(Y) + 0.0120, 0.0006) * 0.0012       # outsole's seam
        return -out

    F.displace(relief)
    return F


def mesh_from(field):
    points, faces = field.mesh()
    mirrored = points.copy()
    mirrored[:, 0] *= -1
    n = len(points)
    points = np.vstack([points, mirrored])
    faces = faces + [tuple(i + n for i in reversed(f)) for f in faces]
    mesh = bpy.data.meshes.new("Trainers_HD")
    mesh.from_pydata(points.tolist(), [], faces)
    mesh.validate()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True
    return mesh


# ---------------------------------------------------------------- velcro straps
def strap_shape(t):
    """Half width along a strap: the free end is rounded off."""
    half = STRAP_WIDTH / 2
    if t > 0.90:
        half *= math.sqrt(max(1.0 - ((t - 0.90) / 0.115) ** 2, 0.0))
    return half


def strap_relief(t, v):
    """Raised styling on top of a strap (t along it, v across: -1..1)."""
    panel = float(band(t, 0.28, 0.62, 0.008) * band(v, -0.58, 0.58, 0.04))
    rib = 1.0 if math.sin((t * 0.125 - abs(v) * 0.004) * 2 * math.pi / 0.0085) > 0.2 else 0.0      # chevrons
    anchor = float(band(t, -0.1, 0.11, 0.008) * band(v, -0.75, 0.75, 0.04))
    tip = float(band(t, 0.86, 0.955, 0.006) * band(v, -0.62, 0.62, 0.05))
    return panel * (0.0006 + 0.0006 * rib) + anchor * 0.0011 + tip * 0.0007


def strap_mesh(surface):
    """Two flat straps with velcro beneath, laid round the instep (found by casting in towards the shoe's middle). The
    free end lifts a little, showing the hooks. The upper faces and the underside are separate shells, with all the upper
    vertices first (the bake holds the two at different heights, and tells them apart by it)."""
    tree = BVHTree.FromPolygons([v.co.copy() for v in surface.vertices], [tuple(p.vertices) for p in surface.polygons])

    def drop(angle, y):
        base = float(sole_top(y)) - 0.008
        out = Vector((math.sin(math.radians(angle)), 0.0, math.cos(math.radians(angle))))
        hit, normal, _, _ = tree.ray_cast(Vector((CENTRE, y, base)) + out * 0.25, -out)
        if hit is None:
            raise RuntimeError(f"TRAINERS: no surface under a strap at angle={angle:.0f} y={y:.3f}")
        return hit, out

    top, under, top_faces, under_faces = [], [], [], []
    steps, across = 64, (-1.0, -0.86, -0.58, -0.3, 0.0, 0.3, 0.58, 0.86, 1.0)
    n = len(across)
    for y0 in STRAPS:
        rows = []
        for k in range(steps + 1):
            t = k / steps
            angle = STRAP_FROM + (STRAP_TO - STRAP_FROM) * t
            half = max(strap_shape(t), 0.0025)
            row = [drop(angle, strap_line(y0, t) + v * half) for v in across]
            rows.append(row)
        # one smooth height per place: the strap is stiffer than the relief under it
        points = [[hit for hit, _ in row] for row in rows]
        for _ in range(14):
            for k in range(1, steps):
                for j in range(n):
                    middle = (points[k - 1][j] + points[k + 1][j]) / 2
                    if (middle - points[k][j]).dot(rows[k][j][1]) > 0:          # (only ever raised, never into the shoe)
                        points[k][j] = points[k][j].lerp(middle, 0.8)
        base_top, base_under = len(top), len(under)
        for k in range(steps + 1):
            t = k / steps
            lift = 0.0040 * float(sd.smoothstep(0.84, 1.0, t))                   # the free end peels up
            for j, v in enumerate(across):
                out = rows[k][j][1]
                edge = 0.0006 if abs(v) == 1.0 else 0.0                          # a bevelled rim
                low_point = points[k][j] + out * (0.0008 + lift)
                under.append(low_point)
                top.append(low_point + out * (STRAP_THICK - edge + strap_relief(t, v)))
            # the rim's lower line belongs to the upper shell: its side wall
            top.append(points[k][0] + rows[k][0][1] * (0.0008 + lift))
            top.append(points[k][-1] + rows[k][-1][1] * (0.0008 + lift))
        stride = n + 2

        def face(store, verts, ids, outward):
            normal = (verts[ids[2]] - verts[ids[0]]).cross(verts[ids[3]] - verts[ids[1]])
            store.append(tuple(ids) if normal.dot(outward) >= 0 else tuple(reversed(ids)))

        for k in range(steps):
            a, b = base_top + k * stride, base_top + (k + 1) * stride
            ua, ub = base_under + k * n, base_under + (k + 1) * n
            for j in range(n - 1):
                out = rows[k][j][1]
                face(top_faces, top, (a + j, a + j + 1, b + j + 1, b + j), out)
                face(under_faces, under, (ua + j, ua + j + 1, ub + j + 1, ub + j), -out)
            side = points[k][-1] - points[k][0]
            face(top_faces, top, (a + n, a, b, b + n), -side)
            face(top_faces, top, (a + n - 1, a + n + 1, b + n + 1, b + n - 1), side)
        for k, sign in ((0, -1.0), (steps, 1.0)):                               # the ends
            a = base_top + k * stride
            along = (points[steps][n // 2] - points[steps - 1][n // 2]) if k else (points[1][n // 2] - points[0][n // 2])
            lower = [a + n] + [None] * (n - 2) + [a + n + 1]
            for j in range(1, n - 1):
                lower[j] = len(top)
                top.append(points[k][j] + rows[k][j][1] * (top[a + n] - points[k][0]).length)
            for j in range(n - 1):
                face(top_faces, top, (lower[j], lower[j + 1], a + j + 1, a + j), along * sign)
        # (the end caps added vertices after this strap's rows: the next strap's rows start after them)

    def mirrored(verts, faces):
        count = len(verts)
        return (verts + [Vector((-v.x, v.y, v.z)) for v in verts],
                faces + [tuple(i + count for i in reversed(f)) for f in faces])

    top, top_faces = mirrored(top, top_faces)
    under, under_faces = mirrored(under, under_faces)
    mesh = bpy.data.meshes.new("Trainer_Straps")
    mesh.from_pydata(top + under, [], top_faces + [tuple(i + len(top) for i in f) for f in under_faces])
    for poly in mesh.polygons:
        poly.use_smooth = True
    mesh.set_sharp_from_angle(angle=math.radians(40))
    mesh["under_start"] = len(top)
    return mesh


def joined(obj, extra):
    """`extra`'s faces added to `obj`'s mesh."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.from_mesh(extra)
    bm.to_mesh(obj.data)
    bm.free()


# ---------------------------------------------------------------- maps
def to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def write_png(name, rgb, data=False):
    h, w = rgb.shape[:2]
    image = bpy.data.images.new(name, w, h, alpha=False)
    if data:
        image.colorspace_settings.name = "Non-Color"
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = rgb
    image.pixels.foreach_set(rgba.ravel())
    image.filepath_raw = os.path.join(TEXTURES, name + ".png")
    image.file_format = "PNG"
    image.save()
    return image


def surface_maps(position):
    """Colour (linear), roughness, metalness and glow at every texel."""
    h, w = position.shape[:2]
    x, y, z = (position[..., i].astype(np.float64) for i in range(3))
    strap = z > 0.5
    hooks = z > 0.5 + APART
    z = np.where(hooks, z - 2 * APART, np.where(strap, z - APART, z))
    u = np.abs(x) - CENTRE
    m = parts(u, y, z)
    colour = np.zeros((h, w, 3))
    rough = np.zeros((h, w))
    metal = np.zeros((h, w))
    glow = np.zeros((h, w, 3))

    def lay(mask, c, r, mt=0.0):
        k = np.clip(mask, 0, 1)[..., None]
        colour[...] = colour * (1 - k) + np.array(c) * k
        rough[...] = rough * (1 - k[..., 0]) + r * k[..., 0]
        metal[...] = metal * (1 - k[..., 0]) + mt * k[..., 0]

    knit = sd.fbm(x / 0.0022, y / 0.0022, z / 0.0022, seed=31, octaves=2)
    weave = np.sin(y * 2 * math.pi / 0.0032) * np.sin(z * 2 * math.pi / 0.0032)
    lay(np.ones((h, w)), (0.040, 0.044, 0.052), 0.86)                                  # graphite knit
    colour *= (1.0 + 0.30 * knit + 0.16 * weave)[..., None]
    lay(m["seam"], (0.014, 0.015, 0.018), 0.7)
    lay(m["tongue"], (0.022, 0.023, 0.027), 0.9)
    fuzz = sd.fbm(x / 0.0009, y / 0.0009, z / 0.0009, seed=33, octaves=2)
    lay(m["patch"], (0.022, 0.023, 0.027), 0.96)
    colour *= (1.0 + 0.9 * fuzz * m["patch"])[..., None]
    lay(m["blade"], (0.23, 0.25, 0.28), 0.42, 0.15)                                    # pale synthetic leather
    lay(m["toecap"], (0.028, 0.029, 0.032), 0.55)
    lay(m["heel"], (0.085, 0.095, 0.115), 0.50, 0.25)      # dark gunmetal shell (shinier, it mirrored in ragged patches)
    lay(m["collar"], (0.018, 0.019, 0.022), 0.92)
    lay(m["strap"], (0.016, 0.017, 0.020), 0.50)
    lay(m["buckle"], (0.34, 0.36, 0.40), 0.28, 1.0)
    lay(m["tab"], (0.52, 0.155, 0.018), 0.62)                                          # one warm accent
    lay(m["midsole"], (0.48, 0.49, 0.47), 0.58)
    lay(m["channel"], (0.030, 0.034, 0.040), 0.45)
    lay(m["vents"], (0.040, 0.043, 0.050), 0.50)
    lay(m["outsole"], (0.014, 0.014, 0.016), 0.80)
    lay(tread(u, y, z), (0.008, 0.008, 0.009), 0.90)
    # the straps: t along each (0 at the anchor), v across (-1..1)
    top = strap & ~hooks
    row = np.where(np.abs(y - STRAPS[0]) < np.abs(y - STRAPS[1]), STRAPS[0], STRAPS[1])
    t = np.clip((around(u, y, z) - STRAP_FROM) / (STRAP_TO - STRAP_FROM), 0.0, 1.0)
    v = np.clip((y - strap_line(row, t)) / (STRAP_WIDTH / 2), -1.0, 1.0)
    on = top.astype(np.float64)
    along = t * 0.125                                                          # metres, near enough
    lay(on, (0.215, 0.235, 0.265), 0.45, 0.15)                                  # the side blade's pale synthetic
    stitch = on * band(np.abs(v), 0.70, 0.80, 0.02) * (np.mod(along, 0.0046) < 0.0030) * band(t, 0.13, 0.84, 0.004)
    lay(stitch, (0.020, 0.022, 0.026), 0.80)
    panel = on * band(t, 0.28, 0.62, 0.008) * band(v, -0.58, 0.58, 0.04)
    lay(panel, (0.016, 0.017, 0.020), 0.62)
    lay(panel * (np.sin((along - np.abs(v) * 0.004) * 2 * math.pi / 0.0085) > 0.2), (0.060, 0.065, 0.075), 0.48)
    lay(on * band(t, -0.1, 0.11, 0.008) * band(v, -0.75, 0.75, 0.04), (0.085, 0.095, 0.115), 0.40, 0.7)   # anchor plate
    lay(on * band(t, 0.86, 0.955, 0.006) * band(v, -0.62, 0.62, 0.05), (0.52, 0.155, 0.018), 0.62)         # pull tip
    strip = on * band(t, 0.665, 0.815, 0.006) * band(v, -0.14, 0.14, 0.04)
    lay(on * band(t, 0.65, 0.83, 0.006) * band(v, -0.30, 0.30, 0.04), (0.016, 0.017, 0.020), 0.45)
    # underneath: the hooks
    under = hooks.astype(np.float64)
    lay(under, (0.018, 0.018, 0.021), 0.97)
    colour[hooks] *= (1.0 + 1.1 * fuzz[hooks])[..., None]
    colour = np.clip(colour, 0.0, 1.0)
    # wear: dust low down, uneven everywhere
    dirt = sd.fbm(x / 0.011, y / 0.011, z / 0.011, seed=32, octaves=4)
    low = 1.0 - sd.smoothstep(0.006, 0.060, z - sole_bottom(y))
    k = np.clip(low * (0.35 + 0.9 * dirt), 0.0, 0.55)[..., None]
    colour = colour * (1 - k) + np.array((0.115, 0.090, 0.062)) * k
    rough = np.clip(rough + k[..., 0] * 0.25 + dirt * 0.05, 0.2, 1.0)
    lit = np.clip(m["light"] * ~strap + m["buckle_light"] * ~strap + m["blade_line"] * 0.8 * ~strap + strip, 0, 1)
    lay(lit, (0.05, 0.30, 0.36), 0.25)
    glow[...] = np.array((0.06, 0.72, 1.0)) * lit[..., None]
    return colour, rough, metal, glow


APART = 1.0                      # how far up the straps are held while the position and normal maps are baked


def set_apart(low, velcro, by):
    """Moves the straps (in the low mesh from index `low["strap_start"]`, and the high ones) up by `by`, their undersides
    by twice that, so that no map's rays can catch another part and the position map tells them apart."""
    under = velcro.data["under_start"]
    for mesh, start in ((low.data, low["strap_start"]), (velcro.data, 0)):
        for i in range(start, len(mesh.vertices)):
            mesh.vertices[i].co.z += by if i - start < under else 2 * by
        mesh.update()


def bake(hd, velcro, low):
    """Position (from the high mesh) and tangent normals; AO of the finished low mesh."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = "HIP"
        prefs.get_devices()
        for device in prefs.devices:
            device.use = device.type == "HIP"
        scene.cycles.device = "GPU"
    except Exception as error:
        print("TRAINERS no GPU:", error)

    def select(*objs):
        for o in bpy.context.view_layer.objects:
            o.select_set(False)
        for o in objs:
            o.hide_set(False)
            o.select_set(True)
        bpy.context.view_layer.objects.active = objs[-1]

    source = bpy.data.materials.new("Bake_Trainers")
    source.use_nodes = True
    t = source.node_tree
    t.nodes.clear()
    out = t.nodes.new("ShaderNodeOutputMaterial")
    geo = t.nodes.new("ShaderNodeNewGeometry")
    emit = t.nodes.new("ShaderNodeEmission")
    t.links.new(geo.outputs["Position"], emit.inputs["Color"])
    noise = t.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 520.0
    t.links.new(geo.outputs["Position"], noise.inputs["Vector"])
    bump = t.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.00045
    t.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    diffuse = t.nodes.new("ShaderNodeBsdfDiffuse")
    t.links.new(bump.outputs["Normal"], diffuse.inputs["Normal"])
    hd.data.materials.append(source)
    velcro.data.materials.append(source)

    target = bpy.data.materials.new("Bake_Trainers_Target")
    target.use_nodes = True
    tex = target.node_tree.nodes.new("ShaderNodeTexImage")
    target.node_tree.nodes.active = tex
    low.data.materials.clear()
    low.data.materials.append(target)

    position = bpy.data.images.new("trainers_position", SIZE, SIZE, alpha=False, float_buffer=True)
    position.colorspace_settings.name = "Non-Color"
    tex.image = position
    t.links.new(emit.outputs[0], out.inputs["Surface"])
    select(hd, velcro, low)
    scene.cycles.samples = 1
    bpy.ops.object.bake(type="EMIT", use_selected_to_active=True, cage_extrusion=0.004, max_ray_distance=0.012, margin=8)
    pos = np.empty(SIZE * SIZE * 4, np.float32)
    position.pixels.foreach_get(pos)
    pos = pos.reshape(SIZE, SIZE, 4)[..., :3].copy()

    normal = bpy.data.images.new("trainers_normal", SIZE, SIZE, alpha=False)
    normal.colorspace_settings.name = "Non-Color"
    tex.image = normal
    t.links.new(diffuse.outputs[0], out.inputs["Surface"])
    scene.cycles.samples = 16
    bpy.ops.object.bake(type="NORMAL", use_selected_to_active=True, cage_extrusion=0.004, max_ray_distance=0.012, margin=8,
                        normal_space="TANGENT")
    px = np.empty(SIZE * SIZE * 4, np.float32)
    normal.pixels.foreach_get(px)
    px = px.reshape(SIZE, SIZE, 4)
    px[..., 1] = 1.0 - px[..., 1]                 # the engine's v runs the other way
    write_png("Player_Boots_Normal", px[..., :3], data=True)

    hd.hide_render = True
    velcro.hide_render = True
    set_apart(low, velcro, -APART)                # back in place for the occlusion
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.light_settings.distance = 0.05
    ao = bpy.data.images.new("trainers_ao", SIZE // 2, SIZE // 2)
    ao.colorspace_settings.name = "Non-Color"
    tex.image = ao
    select(low)
    scene.cycles.samples = 96
    bpy.ops.object.bake(type="AO", margin=8)
    ao.filepath_raw = os.path.join(TEXTURES, "Player_Boots_AO.png")
    ao.file_format = "PNG"
    ao.save()
    return pos


def final_material(low, images):
    old = bpy.data.materials.get("Player_Boots")
    if old:
        old.name = "Old_Player_Boots"
    mat = bpy.data.materials.new("Player_Boots")
    mat.use_nodes = True
    t = mat.node_tree
    p = next(n for n in t.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    p.inputs["Roughness"].default_value = 1.0            # (the exported factors scale the maps)
    p.inputs["Metallic"].default_value = 1.0
    p.inputs["Emission Color"].default_value = (1, 1, 1, 1)
    p.inputs["Emission Strength"].default_value = GLOW_STRENGTH

    def image(kind, socket):
        node = t.nodes.new("ShaderNodeTexImage")
        node.image = images[kind]
        t.links.new(node.outputs["Color"], p.inputs[socket])
        return node

    t.nodes.active = image("BaseColor", "Base Color")
    image("Roughness", "Roughness")
    image("Metallic", "Metallic")
    image("Emission", "Emission Color")
    nrm = t.nodes.new("ShaderNodeTexImage")
    nrm.image = bpy.data.images.load(os.path.join(TEXTURES, "Player_Boots_Normal.png"), check_existing=False)
    nrm.image.colorspace_settings.name = "Non-Color"
    flip = t.nodes.new("ShaderNodeVectorMath")
    flip.operation = "MULTIPLY_ADD"
    flip.inputs[1].default_value = (1, -1, 1)
    flip.inputs[2].default_value = (0, 1, 0)             # the file's green is the engine's: flipped back for Blender
    nmap = t.nodes.new("ShaderNodeNormalMap")
    t.links.new(nrm.outputs["Color"], flip.inputs[0])
    t.links.new(flip.outputs[0], nmap.inputs["Color"])
    t.links.new(nmap.outputs["Normal"], p.inputs["Normal"])
    low.data.materials.clear()
    low.data.materials.append(mat)


# ---------------------------------------------------------------- weights
def weigh(obj):
    """The shoe bends at the ankle (its collar follows the shin) and at the ball (the toe)."""
    pts = np.array([v.co[:] for v in obj.data.vertices])

    def step(a, b, v):
        u = np.clip((v - a) / (b - a), 0.0, 1.0)
        return u * u * (3 - 2 * u)

    shin = step(0.100, 0.175, pts[:, 2]) * step(-0.080, -0.005, pts[:, 1])
    toe = step(-0.100, -0.145, pts[:, 1]) * (1 - shin)
    obj.vertex_groups.clear()
    for side, here in (("L", pts[:, 0] > 0), ("R", pts[:, 0] <= 0)):
        for bone, w in (("shin", shin), ("foot", 1 - shin - toe), ("toe", toe)):
            group = obj.vertex_groups.new(name=f"{bone}.{side}")
            for i in np.nonzero(here & (w > 0.005))[0]:
                group.add([int(i)], float(w[i]), "REPLACE")


def build_trainers():
    boots = bpy.data.objects["Player_Boots"]
    layer = bpy.context.view_layer
    hd = bpy.data.objects.new("Trainers_HD", mesh_from(shoe_field()))
    layer.active_layer_collection.collection.objects.link(hd)

    low = bpy.data.objects.new("Trainers_Low", hd.data.copy())
    layer.active_layer_collection.collection.objects.link(low)
    velcro_data = strap_mesh(hd.data)
    velcro = bpy.data.objects.new("Trainer_Straps", velcro_data)
    layer.active_layer_collection.collection.objects.link(velcro)
    tris = sum(len(p.vertices) - 2 for p in low.data.polygons)
    mod = low.modifiers.new("Decimate", "DECIMATE")
    mod.ratio = TRIANGLES / tris
    mod.use_collapse_triangulate = True
    mesh = bpy.data.meshes.new_from_object(low.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    low.modifiers.clear()
    low.data = mesh
    for poly in mesh.polygons:
        poly.use_smooth = True
    low["strap_start"] = len(low.data.vertices)
    joined(low, velcro_data)               # after the decimation, which would round their edges off
    for o in layer.objects:
        o.select_set(False)
    low.select_set(True)
    layer.objects.active = low
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(62), island_margin=0.003, area_weight=0.0, correct_aspect=True,
                             scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    for file in os.listdir(TEXTURES):
        if file.startswith("Player_Boots_"):
            os.remove(os.path.join(TEXTURES, file))
    hidden = [o for o in bpy.context.scene.objects if o.type == "MESH" and o not in (hd, velcro, low) and not o.hide_render]
    for o in hidden:                                    # nothing else casts into the bakes
        o.hide_render = True
    set_apart(low, velcro, APART)
    position = bake(hd, velcro, low)
    colour, rough, metal, glow = surface_maps(position)
    grey = lambda a: np.repeat(a[..., None], 3, axis=2)
    images = {"BaseColor": write_png("Player_Boots_BaseColor", to_srgb(colour)),
              "Roughness": write_png("Player_Boots_Roughness", grey(rough), data=True),
              "Metallic": write_png("Player_Boots_Metallic", grey(metal), data=True),
              "Emission": write_png("Player_Boots_Emission", to_srgb(glow))}
    for o in hidden:
        o.hide_render = False

    # into the player's own object, which keeps its name, parent and armature
    new = low.data
    old = boots.data
    inverse = boots.matrix_world.inverted()
    new.transform(inverse)
    boots.data = new
    new.name = "Player_Boots"
    bpy.data.objects.remove(low)
    bpy.data.objects.remove(hd)
    bpy.data.objects.remove(velcro)
    if old.users == 0:
        bpy.data.meshes.remove(old)
    final_material(boots, images)
    weigh(boots)
    print(f"TRAINERS built: {len(boots.data.polygons)} faces")


build_trainers()
if __name__ == "__main__":
    bpy.ops.wm.save_as_mainfile(filepath=bpy.data.filepath, relative_remap=True)
    print(f"TRAINERS saved {bpy.data.filepath}")
