"""The level kit: parametric pieces that build level scenes to the style guide (LEVEL_STYLE.md). Every piece takes its size
and a seed, so no two placements look the same, and the play band's pieces can make their own collision.

A level script calls `setup(...)` once with its helpers (materials, collections, the mesh helpers), then builds with the
pieces. Coordinates are the spec's: metres, +X right, +Y up, +Z into the screen (the play plane is Z 0).

The register of pieces is the table in LEVEL_STYLE.md, section 6.1: add a piece there when it is added here.
"""

import math
import random
from types import SimpleNamespace

import bmesh
from mathutils import Vector, noise

H = SimpleNamespace()


def setup(**helpers):
    """at, mesh_object, tube, ellipsoid, place, collider, materials (a dict), collections (a dict)."""
    H.__dict__.update(helpers)


def smoothstep(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


# ====================================================================== the profile solid
# Ground, banks, outcrops and shelves are one shape swept along X: a cross-section in the (Z, Y) plane that runs from the
# back, over the top, round the near lip and down the face, which tucks back under and falls away into the depth. Its two
# ends are rounded off (a gap's eroded bank) or kept steep (a ledge he climbs). Nothing ends in a cut face.
def _catmull_path(points, spacing):
    """Points along a Catmull-Rom curve through `points` (each (z, y, role)), about `spacing` apart. A role "top" stretch
    stays straight (the walk line)."""
    out = []
    n = len(points)
    for i in range(n - 1):
        p1, p2 = points[i], points[i + 1]
        straight = p1[2] == "top" and p2[2] == "top"
        p0 = points[max(i - 1, 0)]
        p3 = points[min(i + 2, n - 1)]
        length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        steps = max(1, int(math.ceil(length / spacing)))
        for s in range(steps):
            t = s / steps
            if straight:
                z, y = p1[0] + (p2[0] - p1[0]) * t, p1[1] + (p2[1] - p1[1]) * t
            else:
                z, y = (0.5 * (2 * b + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (-a + 3 * b - 3 * c + d) * t ** 3)
                        for a, b, c, d in ((p0[0], p1[0], p2[0], p3[0]), (p0[1], p1[1], p2[1], p3[1])))
            role = p1[2] if t < 0.5 or p2[2] == p1[2] else p2[2]
            out.append((z, y, role if role == p1[2] else p2[2]))
    out.append(points[-1])
    return out


def ground_profile(lip=0.7, belly=0.5, bank_z=6.0, bank_h=1.8, bottom=-9.0, face_lean=1.0, shelf=1.3, hollow=3.0):
    """The cross-section of ground (relative to its top): walk line Z −1..+1; a rolled near lip of radius `lip`; under it the
    ground runs back as an overhang `shelf` m thick for `hollow` m (the camera, looking level, never sees an underside);
    then the deep face falls away in shadow ("deep" rows take the dark material). Behind, a bank rises `bank_h` at
    `bank_z`. `belly` and `face_lean` push the hollow's back face further in."""
    r = lip
    back = -1.0 + hollow + belly
    return [
        (bank_z + 3.0, bottom, "body"),
        (bank_z + 2.5, bank_h * 0.4, "body"),
        (bank_z + 1.2, bank_h, "moss"),
        (bank_z - 0.4, bank_h * 0.85, "moss"),
        (bank_z - 2.0, bank_h * 0.3, "moss"),
        (2.4, 0.06, "moss"),
        (1.0, 0.0, "top"),
        (-1.0, 0.0, "top"),
        (-1.0 - r * 0.55, -0.07, "moss"),
        (-1.0 - r * 0.95, -0.32, "moss"),
        (-1.0 - r * 1.05, -0.72, "lip"),
        (-1.0 - r * 0.85, -shelf * 0.85, "body"),
        (-1.0 - r * 0.2, -shelf * 1.02, "deep"),
        (-0.2, -shelf * 1.1, "deep"),
        (back - 0.6, -shelf * 1.3, "deep"),
        (back, -shelf * 1.7, "deep"),
        (back + 0.25 * face_lean, -3.5, "deep"),
        (back + 0.6 * face_lean, -6.0, "deep"),
        (back + 1.0 * face_lean, bottom, "deep"),
    ]


def rock_profile(lip=0.35, bank_z=5.0, bank_h=3.0, bottom=-9.0, shelf=1.0, hollow=2.4):
    """A stone shelf: a tighter, blockier roll, a short overhang and the deep face in shadow, and a rocky mass (or, with a
    negative `bank_h`, a fall) behind."""
    r = lip
    back = -1.0 + hollow
    return [
        (bank_z + 3.0, bottom, "body"),
        (bank_z + 2.4, bank_h * 0.6, "body"),
        (bank_z + 1.0, bank_h, "moss"),
        (bank_z - 0.8, bank_h * 0.7, "body"),
        (2.2, 0.08, "moss"),
        (1.0, 0.0, "top"),
        (-1.0, 0.0, "top"),
        (-1.0 - r * 0.6, -0.05, "moss"),
        (-1.0 - r, -0.3, "lip"),
        (-1.0 - r * 0.9, -shelf * 0.8, "body"),
        (-1.0 - r * 0.2, -shelf, "body"),
        (-0.4, -shelf * 1.15, "deep"),
        (back - 0.4, -shelf * 1.4, "deep"),
        (back, -shelf * 2.2, "deep"),
        (back + 0.4, -4.5, "deep"),
        (back + 0.8, bottom, "deep"),
    ]


def profile_solid(name, x0, x1, top, profile, body, moss, end0=("round", 1.2), end1=("round", 1.2), rough=0.18, seed=0,
                  spacing=0.3, col=None, bank_var=0.9, deep=None):
    """Sweeps `profile` (from ground_profile / rock_profile) along X from x0 to x1 at height `top`.

    Ends: ("round", r) rounds the end off by about r metres below and in front of the walk line (the top stays to the
    collision's corner); ("cliff", r) keeps the end steep (a ledge face he climbs); ("none", 0) leaves it open to join a
    neighbouring piece. The walk line (role "top") is kept exact; everything else is roughened by `rough`."""
    path = _catmull_path(profile, spacing)
    rows = len(path)
    rng = random.Random(seed)
    off = Vector((rng.uniform(0, 100), rng.uniform(0, 100), rng.uniform(0, 100)))

    def inset(kind, r, z, y, role):
        if kind == "none" or r <= 0:
            return 0.0
        if role == "top":
            return 0.0
        below = max(0.0, -y)
        front = max(0.0, -1.0 - z)
        behind = max(0.0, z - 1.0)
        if kind == "cliff":
            return r * min(1.0, below / 2.0) + 0.6 * front + 0.15 * behind
        return r * (min(1.0, math.sqrt(below / 1.6)) + min(1.0, front / 0.8)) + 0.35 * behind

    count = max(2, int(math.ceil((x1 - x0) / spacing)) + 1)
    # lobes: places where the overhang hangs lower (earth bound in roots), so its underside is never one straight line
    lobes = []
    lx = x0 + rng.uniform(0.5, 2.5)
    while lx < x1:
        lobes.append((lx, rng.uniform(0.5, 1.4), rng.uniform(0.3, 1.0)))
        lx += rng.uniform(2.0, 5.0)

    def sag(x):
        return sum(d * math.exp(-((x - c) / w) ** 2) for c, w, d in lobes) + 0.3 * (noise.noise(Vector((x * 0.3, 3.0, 9.0)) + off) + 0.5)

    def fold(kind, r, d):
        # 1 at a rounded end, 0 a little way in: the overhang thins and draws back toward the corner there
        if kind != "round" or r <= 0:
            return 0.0
        return 1.0 - smoothstep(d / (2.0 * r + 0.4))

    bm = bmesh.new()
    grid = []
    room = 0.9 * (x1 - x0)
    for j, (z, y, role) in enumerate(path):
        a = inset(*end0, z, y, role)
        b = inset(*end1, z, y, role)
        if a + b > room:                                  # a short piece: its two ends share what room there is
            a, b = a * room / (a + b), b * room / (a + b)
        keep = role == "top"
        near_top = 1.0 - smoothstep((abs(y) + max(0.0, -1.0 - z) + max(0.0, z - 1.0)) / 0.35)
        weight = 0.0 if keep else 1.0 - 0.8 * near_top
        row = []
        for i in range(count):
            u = i / (count - 1)
            x = x0 + a + (x1 - b - x0 - a) * u
            yy, zz = y, z
            if role != "top" and y < -0.5 and z < 3.0:
                under = smoothstep((-y - 0.5) / 0.7) * (1.0 - smoothstep((z - 1.5) / 1.5))
                yy -= sag(x) * under
            e = max(fold(*end0, x - x0), fold(*end1, x1 - x))
            if e > 0 and role != "top":
                if yy < 0:
                    yy *= 1.0 - 0.45 * e
                if zz < -0.6:
                    zz = zz + (-0.6 - zz) * 0.6 * e
            p = H.at(x, top + yy, zz)
            if weight > 0:
                n = noise.noise_vector(p * 0.55 + off) * rough * 2.2 + noise.noise_vector(p * 2.1 + off) * rough * 0.6
                # the big swell of the lip and face varies along the run, so the edge wanders
                swell = noise.noise(Vector((x * 0.18, j * 0.0, 3.0)) + off) * 0.35 * min(1.0, max(0.0, -y) + max(0.0, -1.0 - z))
                n += Vector((0.0, -swell, 0.0))
                p = p + n * weight
            if z > 1.5:
                # the bank behind rises and dips along the run, so its crest is never one straight line (R5)
                p.z += bank_var * noise.noise(Vector((x * 0.11, 7.0, 1.0)) + off) * smoothstep((z - 1.5) / 4.0)
            elif z < -1.0 and role != "top":
                p.z = min(p.z, top - 0.03)               # nothing in front of the walk line rises above it (E5)
            row.append(bm.verts.new(p))
        grid.append((row, role))
    faces_moss = []
    for j in range(rows - 1):
        ra, rolea = grid[j]
        rb, roleb = grid[j + 1]
        is_moss = rolea in ("top", "moss") and roleb in ("top", "moss", "lip")
        is_deep = rolea == "deep" and roleb == "deep"
        za, zb = path[j][0], path[j + 1][0]
        # the walk line and its lip get the light moss (the route pops, R1); the bank behind the darker one (B3)
        index = (3 if max(za, zb) < 1.8 else 4) if is_moss else (2 if is_deep else 0)
        for i in range(count - 1):
            f = bm.faces.new((ra[i], ra[i + 1], rb[i + 1], rb[i]))
            f.material_index = index
    # the bottom (unseen) and the two end caps
    first, last = grid[0][0], grid[-1][0]
    for i in range(count - 1):
        bm.faces.new((last[i], last[i + 1], first[i + 1], first[i]))
    for idx in (0, count - 1):
        loop = [grid[j][0][idx] for j in range(rows)]
        try:
            f = bm.faces.new(loop if idx == count - 1 else list(reversed(loop)))
            f.material_index = 2
        except ValueError:
            pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    walk = H.materials.get("MOSS_WALK", moss) if moss is H.materials.get("MOSS") else moss
    bank = H.materials.get("MOSS_BANK", moss) if moss is H.materials.get("MOSS") else moss
    return H.mesh_object(name, bm, [body, moss, deep or H.materials.get("DEEP", body), walk, bank], col or H.collections["terrain"],
                         smooth=True)


# ====================================================================== play band pieces
def ground_run(name, x0, x1, top, material="soil", end0=("round", 1.0), end1=("round", 1.0), lip=0.7, belly=0.5,
               bank_z=6.0, bank_h=1.8, collide=True, ledge="", seed=0, dress=True, bottom=-9.0, shelf=1.3, hollow=3.0):
    """Walkable ground whose near edge rolls over and tucks under, and whose far side runs back into a bank (E2, E3)."""
    m = H.materials
    body = {"soil": m["SOIL"], "stone": m["STONE"], "pebble": m["PEBBLE"]}[material]
    prof = ground_profile(lip=lip, belly=belly, bank_z=bank_z, bank_h=bank_h, bottom=bottom, shelf=shelf, hollow=hollow)
    obj = profile_solid(name, x0, x1, top, prof, body, m["MOSS"], end0, end1, seed=seed)
    if collide:
        H.collider(name, x0, x1, top + bottom, top, ledge)
    if dress:
        edge_dressing(name, x0 + (0.6 if end0[0] != "none" else 0.0), x1 - (0.6 if end1[0] != "none" else 0.0), top, lip,
                      seed=seed + 1)
        hollow_dressing(name, x0 + 0.5, x1 - 0.5, top, shelf, seed=seed + 2)
        for x, end, side in ((x0, end0, -1), (x1, end1, 1)):
            if end[0] == "round":
                corner_dressing(f"{name}_corner{side}", x, top, side, seed=seed + 3 + side)
    return obj


def ledge_outcrop(name, x0, x1, top, end0=("cliff", 0.25), end1=("round", 1.0), ledge="left", bank_z=5.0, bank_h=3.0,
                  collide=True, seed=0, dress=True, bottom=-9.0):
    """A stone shelf growing out of a rocky mass behind; its climbable ends stay steep with a clean corner (E5)."""
    m = H.materials
    prof = rock_profile(bank_z=bank_z, bank_h=bank_h, bottom=bottom)
    obj = profile_solid(name, x0, x1, top, prof, m["STONE"], m["MOSS"], end0, end1, rough=0.22, seed=seed)
    if collide:
        H.collider(name, x0, x1, top + bottom, top, ledge)
    if dress:
        edge_dressing(name, x0 + 0.5, x1 - 0.5, top, 0.35, seed=seed + 1, roots=0.5)
    return obj


def edge_dressing(name, x0, x1, top, lip=0.7, seed=0, roots=1.0, ferns=1.0):
    """Along a near lip: roots hanging over it, moss draping, ferns and grass leaning out over the edge into F1."""
    rng = random.Random(seed)
    m = H.materials
    zl = -1.0 - lip * 0.95
    x = x0 + rng.uniform(0.0, 0.8)
    i = 0
    while x < x1:
        if rng.random() < 0.4 * roots:
            # hanging from under the lip, not hooked over it
            drop = rng.uniform(0.8, 2.6)
            sway = rng.uniform(-0.3, 0.3)
            H.tube(f"{name}_hang{i}", [(x, top - 0.6, zl + 0.45), (x + sway * 0.3, top - 0.85, zl + 0.2),
                                       (x + sway, top - 0.8 - drop * 0.6, zl + 0.25), (x + sway * 1.3, top - 0.8 - drop, zl + 0.4)],
                   rng.uniform(0.025, 0.06), m["BARK"], sides=6, taper=0.25)
        if rng.random() < 0.3:
            H.ellipsoid(f"{name}_drape{i}", x + rng.uniform(-0.3, 0.3), top - 0.45, zl + 0.2, rng.uniform(0.3, 0.6), rng.uniform(0.25, 0.45),
                        0.15, m["MOSS"], detail=2, lumps=0.5)
        if rng.random() < 0.7 * ferns:
            kind = rng.choice(["Fern_A", "Fern_B", "Fern_C", "Grass_A", "Grass_B", "Broad_A"])
            plant = H.place(kind, x + rng.uniform(-0.3, 0.3), top - 0.06, -1.05 - rng.uniform(0.0, 0.3),
                            rng.uniform(0.4, 0.6) if kind.startswith("Broad") else rng.uniform(0.6, 1.0))
            plant.rotation_euler.x = math.radians(-rng.uniform(15, 35))      # leaning out toward the camera, over the edge
        x += rng.uniform(0.6, 1.3)
        i += 1


def hollow_dressing(name, x0, x1, top, shelf=1.3, seed=0):
    """What lives in the dark under an overhang: roots coming down out of it into the depth and a few rocks, lighter than
    the hollow so it reads as a space, not a hole."""
    rng = random.Random(seed)
    m = H.materials
    x = x0 + rng.uniform(0.3, 1.5)
    i = 0
    while x < x1 - 0.3:
        z = rng.uniform(0.2, 2.0)
        bend = rng.uniform(-0.8, 0.8)
        H.tube(f"{name}_root{i}", [(x, top - shelf * 0.9, z - 0.6), (x + bend * 0.3, top - shelf - 0.8, z),
                                   (x + bend, top - shelf - 2.2, z + 0.5), (x + bend * 1.4, top - shelf - 4.5, z + 1.2)],
               rng.uniform(0.07, 0.2), m["SOIL"], sides=7, taper=0.3)
        if rng.random() < 0.4:
            s = rng.uniform(0.4, 0.9)
            H.ellipsoid(f"{name}_rock{i}", x + rng.uniform(-0.5, 0.5), top - shelf - 3.0 - rng.uniform(0, 1.0), rng.uniform(0.8, 2.5),
                        s * 1.4, s, s, m["STONE"], detail=2, lumps=0.5)
        x += rng.uniform(1.0, 2.6)
        i += 1


def underworld(name, x0, x1, y_top=-1.9, z=5.0, bottom=-16.0, seed=0):
    """A dark earth wall behind the hollows and gaps (well below the walk line): whatever the camera sees under the play band
    is earth in shadow, never the far set showing through."""
    rng = random.Random(seed)
    bm = bmesh.new()
    cols = max(2, int((x1 - x0) / 0.8))
    rows = [[bm.verts.new(H.at(x0 + (x1 - x0) * i / cols, y, z + 0.6 * noise.noise(Vector((i * 0.4, y * 0.3, seed)))))
             for i in range(cols + 1)] for y in (y_top, (y_top + bottom) / 2, bottom)]
    for a, b in zip(rows, rows[1:]):
        for i in range(cols):
            bm.faces.new((a[i], a[i + 1], b[i + 1], b[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    obj = H.mesh_object(name, bm, H.materials["DEEP"], H.collections["terrain"])
    obj["rf_noshadow"] = True
    return obj


def corner_dressing(name, x, top, side, seed=0):
    """At a rounded ground end (side −1 at its left end, +1 at its right): a mossy stone wedged under the corner and roots
    curling over and down the end, so the end reads as eroded earth, not a cut."""
    rng = random.Random(seed)
    m = H.materials
    H.ellipsoid(f"{name}_stone", x - side * 0.45, top - 0.75, -1.0, 0.5, 0.42, 0.55, m["STONE"], detail=3, lumps=0.35)
    H.ellipsoid(f"{name}_stonemoss", x - side * 0.45, top - 0.42, -1.0, 0.42, 0.12, 0.45, m["MOSS"], detail=2, lumps=0.4)
    for i in range(3):
        z = -1.2 + i * 0.9 + rng.uniform(-0.2, 0.2)
        H.tube(f"{name}_curl{i}", [(x - side * 0.5, top - 0.35, z), (x - side * 0.1, top - 0.45, z), (x + side * 0.02, top - 0.8, z + 0.1),
                                   (x + side * rng.uniform(-0.05, 0.1), top - rng.uniform(1.3, 2.0), z + 0.2)],
               rng.uniform(0.05, 0.09), m["BARK"], sides=6, taper=0.35)


def fallen_trunk(name, x, top, diameter=1.5, z_near=-3.4, z_far=11.0, skew=0.35, rise=0.12, collide=True, ledge="both",
                 seed=0):
    """A fallen tree lying across the path and running back into the depth, its far end up on the bank among roots and its
    near end broken off and overhanging the lip into F1, splintered and mossy: no sawn end faces the camera (E1).
    `x` is its centre on the walk line; `skew` turns it in plan (metres of X per metre of Z); `rise` tilts it up going back."""
    rng = random.Random(seed)
    m = H.materials
    r = diameter / 2
    axis_y = top - r                                   # its top is the walk line's top at Z 0

    def centre(z):
        return (x + skew * z, axis_y + rise * z)

    pts = [(*centre(z), z) for z in (z_far, z_far * 0.66, z_far * 0.33, 0.0, z_near * 0.5, z_near)]
    H.tube(name, pts, r, m["BARK"], col=H.collections["terrain"], sides=18, taper=0.82)
    # the broken near end: splinters standing out of it, a pad of moss and rot over the stump
    cx, cy = centre(z_near)
    for i in range(7):
        a = rng.uniform(0, 2 * math.pi)
        rr = r * 0.8 * rng.uniform(0.35, 0.95)
        sx, sy = cx + math.cos(a) * rr * 0.9, cy + math.sin(a) * rr * 0.9
        length = rng.uniform(0.2, 0.6)
        H.tube(f"{name}_splinter{i}", [(sx + skew * 0.3, sy, z_near + 0.3), (sx, sy, z_near - length * 0.6),
                                       (sx + rng.uniform(-0.05, 0.05), sy + rng.uniform(-0.05, 0.05), z_near - length)],
               rng.uniform(0.05, 0.12), m["BARK"], sides=5, taper=0.05)
    H.ellipsoid(f"{name}_rot", cx, cy, z_near + 0.1, r * 0.78, r * 0.78, 0.28, m["SOIL"], detail=3, lumps=0.5)
    H.ellipsoid(f"{name}_endmoss", cx, cy + r * 0.55, z_near + 0.35, r * 0.7, r * 0.35, 0.45, m["MOSS"], detail=3, lumps=0.5)
    # moss along the top, branch stubs, the far end's roots on the bank
    for i, z in enumerate((-1.6, 0.0, 1.8, 4.5, 7.5)):
        mx, my = centre(z)
        H.ellipsoid(f"{name}_moss{i}", mx, my + r * 0.93, z, r * 0.55, 0.09, rng.uniform(0.8, 1.4), m["MOSS"], detail=3, lumps=0.35)
    for i, z in enumerate((3.0, 6.5)):
        bx, by = centre(z)
        side = rng.choice((-1, 1))
        H.tube(f"{name}_stub{i}", [(bx, by + r * 0.6, z), (bx + side * 0.6, by + r + 0.8, z + 0.3), (bx + side * 0.9, by + r + 1.8, z + 0.2)],
               0.14, m["BARK"], taper=0.3)
    fx, fy = centre(z_far)
    for i in range(6):
        a = 2 * math.pi * i / 6
        H.tube(f"{name}_root{i}", [(fx, fy, z_far), (fx + math.cos(a) * 1.2, fy + math.sin(a) * 1.2, z_far + 0.4),
                                   (fx + math.cos(a) * 2.2, fy + math.sin(a) * 1.6 - 0.6, z_far + 0.9)], 0.18, m["BARK"], taper=0.2)
    if collide:
        H.collider(name, x - r + 0.05, x + r - 0.05, top - diameter, top, ledge)


def trunk(name, x, z, base_y, height, diameter=1.2, lean=0.0, roots=5, seed=0, col=None):
    """A standing tree trunk with buttress roots, rising out of the frame (M1/M2; platforms may grow from it)."""
    rng = random.Random(seed)
    m = H.materials
    col = col or H.collections["set"]
    r = diameter / 2
    H.tube(name, [(x, base_y - 0.5, z), (x + lean * 0.3, base_y + height * 0.35, z), (x + lean * 0.7, base_y + height * 0.7, z + 0.3),
                  (x + lean, base_y + height, z + 0.5)], r, m["BARK"], col=col, sides=14, taper=0.7)
    for i in range(roots):
        a = 2 * math.pi * i / roots + rng.uniform(-0.3, 0.3)
        reach = rng.uniform(1.2, 2.2) * diameter
        H.tube(f"{name}_buttress{i}", [(x, base_y + diameter * 0.9, z), (x + math.cos(a) * r * 1.2, base_y + 0.3, z + math.sin(a) * r * 1.2),
                                       (x + math.cos(a) * reach, base_y - 0.3, z + math.sin(a) * reach)],
               r * 0.32, m["BARK"], col=col, taper=0.25)


# ====================================================================== water
def stream_channel(name, x0, x1, water_y, z_near=-3.0, z_far=16.0, bend=5.0, widen=2.5, seed=0):
    """The stream that cuts a gap: its water and its pebble bed wind back into the depth (D6) instead of stopping at the
    play band, with mossy rocks and ferns along both banks."""
    rng = random.Random(seed)
    m = H.materials
    steps = 28
    left, right = [], []
    for k in range(steps + 1):
        t = k / steps
        z = z_near + (z_far - z_near) * t
        cx = (x0 + x1) / 2 + bend * smoothstep(max(0.0, (z - 1.0) / (z_far - 1.0))) + 0.4 * math.sin(t * 7 + seed)
        half = (x1 - x0) / 2 + widen * t * t
        left.append((cx - half, z))
        right.append((cx + half, z))

    def surface_mesh(y, drop, name, mat, col, wavy, cross=10, subdiv=4):
        """A strip between the banks: `cross` points across, `subdiv` rows per channel step. With `wavy`, a gentle swell
        (noise, a few centimetres) so the vertex normals vary and reflections in it break up."""
        bm = bmesh.new()
        grid = []
        for k in range(steps * subdiv + 1):
            u = k / subdiv
            k0 = min(int(u), steps - 1)
            f = u - k0
            lx = left[k0][0] * (1 - f) + left[k0 + 1][0] * f
            rx = right[k0][0] * (1 - f) + right[k0 + 1][0] * f
            z = left[k0][1] * (1 - f) + left[k0 + 1][1] * f
            row = []
            for c in range(cross):
                x = lx - drop + (rx - lx + 2 * drop) * c / (cross - 1)
                yy = y
                if wavy:
                    yy += 0.014 * noise.noise(Vector((x * 1.7, z * 1.7, seed * 3.1))) + 0.008 * noise.noise(Vector((x * 5.0, z * 5.0, 9.0)))
                row.append(bm.verts.new(H.at(x, yy, z)))
            grid.append(row)
        for a, b in zip(grid, grid[1:]):
            for c in range(cross - 1):
                bm.faces.new((a[c], a[c + 1], b[c + 1], b[c]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        return H.mesh_object(name, bm, mat, col, smooth=wavy)

    surface_mesh(water_y, 0.0, f"{name}_water", m["WATER"], H.collections["set"], True)
    surface_mesh(water_y - 0.45, 0.6, f"{name}_bed", m["PEBBLE"], H.collections["terrain"], False, cross=2, subdiv=1)
    # the banks beyond the play band: mossy rocks and ferns following the water back
    for k in range(3, steps + 1, 2):
        for side, (bx, bz) in (("l", left[k]), ("r", right[k])):
            if bz < 1.5:
                continue
            s = rng.uniform(0.5, 1.1) * (1 + bz / 20)
            H.ellipsoid(f"{name}_bank{side}{k}", bx + (-0.4 if side == "l" else 0.4), water_y + 0.1, bz, s * 1.2, s * 0.55, s, m["STONE"],
                        detail=2, lumps=0.5)
            if rng.random() < 0.7:
                H.place(rng.choice(["Fern_A", "Fern_B", "Broad_A", "Grass_A"]), bx + (-0.9 if side == "l" else 0.9), water_y + 0.3, bz,
                        rng.uniform(0.7, 1.3))


def bed_profile(rim=0.4, bank_z=3.5, bottom=-9.0):
    """A stream or pool bed: the walk line at the bottom of the water, a pebble rim at the near side standing above the water
    (so the water's edge is hidden behind it) that rolls over into a dark hollow, and behind, the bed running back flat
    under the water and then falling away."""
    return [
        (bank_z + 1.5, bottom, "body"),
        (bank_z + 0.6, -0.6, "body"),
        (bank_z, -0.1, "moss"),
        (1.0, 0.0, "top"),
        (-1.0, 0.0, "top"),
        (-1.25, rim * 0.7, "moss"),
        (-1.5, rim, "moss"),
        (-1.8, rim * 0.5, "lip"),
        (-1.9, -0.3, "body"),
        (-1.4, -0.75, "deep"),
        (0.4, -0.95, "deep"),
        (1.2, -1.6, "deep"),
        (1.6, -4.0, "deep"),
        (2.0, bottom, "deep"),
    ]


def stream_bed(name, x0, x1, bed_y, water_depth=0.28, z_far=16.0, bend=5.0, widen=2.5, collide=True, seed=0, bottom=-9.0,
               overlap=0.5):
    """The floor of a gap with water in it: a pebble bed with a rim at the front and the water on it, the stream winding
    back into the depth (D6). Its art runs `overlap` m into the banks on either side; the collider is exactly x0..x1."""
    m = H.materials
    prof = bed_profile(rim=water_depth + 0.12, bottom=bottom)
    profile_solid(name, x0 - overlap, x1 + overlap, bed_y, prof, m["PEBBLE"], m["STONE"], ("round", 0.5), ("round", 0.5), rough=0.2,
                  seed=seed, bank_var=0.0)
    if collide:
        H.collider(name, x0, x1, bed_y + bottom, bed_y)
    stream_channel(name, x0 - overlap * 0.6, x1 + overlap * 0.6, bed_y + water_depth, z_near=-1.35, z_far=z_far, bend=bend,
                   widen=widen, seed=seed)


def stepping_stone(name, x0, x1, top, depth=1.1, seed=0):
    """A flat-topped stone standing in water: a step he can stand on (the collider is x0..x1 up to `top`)."""
    rng = random.Random(seed)
    m = H.materials
    w = (x1 - x0) / 2
    H.ellipsoid(name, (x0 + x1) / 2, top - 0.35, rng.uniform(-0.1, 0.2), w * 1.05, 0.35, depth, m["STONE"],
                col=H.collections["terrain"], detail=3, lumps=0.12)
    H.ellipsoid(f"{name}_moss", (x0 + x1) / 2, top - 0.03, 0.1, w * 0.8, 0.05, depth * 0.7, m["MOSS"], detail=2, lumps=0.2)
    H.collider(name, x0, x1, top - 9.0, top)


def surface(x, z, above=40.0):
    """The height of the terrain at (x, z): a ray straight down onto the Terrain collection (call after building it, and
    after `bpy.context.view_layer.update()`)."""
    import bpy
    scene = bpy.context.scene
    graph = bpy.context.evaluated_depsgraph_get()
    origin = H.at(x, above, z)
    down = Vector((0.0, 0.0, -1.0))
    terrain = H.collections["terrain"]
    for _ in range(12):
        hit, loc, _n, _i, obj, _m = scene.ray_cast(graph, origin, down)
        if not hit:
            return None
        if obj.name in terrain.objects:
            return loc.z
        origin = loc + down * 0.01
    return None


# ====================================================================== foreground (F1, F2)
def fg_plants(name, x0, x1, y, seed=0, density=1.0, z_range=(-6.5, -3.0), scale=(1.6, 2.6), below=True):
    """Big leaves and ferns in front of the play band, kept at the bottom of the frame (below the walk line) so they frame
    the action without hiding him; tagged as occluders so the engine can dither them near him."""
    rng = random.Random(seed)
    x = x0 + rng.uniform(0, 2)
    i = 0
    while x < x1:
        z = rng.uniform(*z_range)
        drop = rng.uniform(2.2, 3.4) if below else 0.0
        plant = H.place(rng.choice(["Broad_A", "Broad_B", "Broad_C", "Broad_A", "Fern_A", "Fern_C"]), x, y - drop, z,
                        rng.uniform(*scale), col=H.collections["foreground"], name=f"{name}_{i}", occluder=True)
        plant.rotation_euler.x = math.radians(rng.uniform(-12, 12))
        x += rng.uniform(2.2, 4.5) / density
        i += 1


def fg_vines(name, x0, x1, top_y, seed=0, density=1.0, z_range=(-5.0, -2.5)):
    """Vines hanging into the top of the frame in front of the play band, swaying ends well above his head."""
    rng = random.Random(seed)
    m = H.materials
    x = x0 + rng.uniform(0, 2)
    i = 0
    while x < x1:
        z = rng.uniform(*z_range)
        length = rng.uniform(1.5, 3.5)
        sway = rng.uniform(-0.4, 0.4)
        v = H.tube(f"{name}_{i}", [(x, top_y + 3.0, z), (x + sway * 0.4, top_y + 1.0, z), (x + sway, top_y - length * 0.6, z + 0.1),
                                    (x + sway * 1.2, top_y - length, z)], rng.uniform(0.03, 0.06), m["BARK"],
                   col=H.collections["foreground"], sides=6, taper=0.4)
        v["rf_occluder"] = True
        for k in range(int(length * 3)):
            leaf = H.place(rng.choice(["Fern_B", "Broad_C"]), x + sway * (k / (length * 3)), top_y - length * (k / (length * 3)), z,
                           rng.uniform(0.25, 0.45), col=H.collections["foreground"], name=f"{name}_{i}_leaf{k}", occluder=True)
            leaf.rotation_euler.x = math.radians(rng.uniform(-80, -40))
        x += rng.uniform(3.0, 7.0) / density
        i += 1


def fg_trunk(name, x, base_y, z=-6.5, diameter=1.6, height=16.0, seed=0):
    """A big trunk close to the camera (F2): it passes across the screen as he moves, the strongest depth cue. Place it
    where nothing in the play band needs to be seen (a plain stretch of path), never at a ledge, gap or prompt (F2)."""
    m = H.materials
    t = H.tube(name, [(x, base_y - 4.0, z), (x + 0.2, base_y + height * 0.5, z), (x - 0.1, base_y + height, z)], diameter / 2, m["BARK"],
               col=H.collections["foreground"], sides=14, taper=0.8)
    t["rf_occluder"] = True
    return t
