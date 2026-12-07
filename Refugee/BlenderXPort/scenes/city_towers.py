"""The utopian city's towers, shared by the opening cinematic (make_introcine_scene.py), which builds the near city in 3D, and
make_city_impostors.py, which renders the same towers into the impostor atlas for the city far off.

- Facade textures: five tileable PBR sets (colour, normal, roughness, metallic, emission), each a 16 m square of facade:
  glass curtain wall, ivory ceramic with ribbon windows, pearl scale panels with portholes, fluted gold, terrace gardens.
  Made with numpy; the normal maps are in the engine's convention (green along the texture's downward v).
- Tower designs: twelve, each a mesh whose texture coordinates are in metres of facade (a 16 m tile), so the floors and
  windows keep their size across a tower. No surface lies close in front of another (window bands are in the textures, rings
  and fins stand well proud), which a far tower's depth buffer could not separate.

Needs bpy and numpy (both in Blender).
"""

import math
import os

import bpy
import numpy as np

TILE = 16.0          # metres of facade in one texture tile
SIZE = 1024          # texture size
SETS = ("Glass", "Ivory", "Pearl", "Gold", "Garden", "Silver", "Sheer", "Mirror", "Teal")


# ====================================================================== textures
def _noise(cells, seed, size=SIZE):
    """Tileable value noise, size x size, `cells` cells across (0..1)."""
    rng = np.random.default_rng(seed)
    grid = rng.random((cells, cells))
    x = np.arange(size) * cells / size
    i = x.astype(int)
    f = x - i
    f = f * f * (3 - 2 * f)
    j = (i + 1) % cells
    a = grid[i][:, i] * (1 - f) + grid[i][:, j] * f
    b = grid[j][:, i] * (1 - f) + grid[j][:, j] * f
    return a * (1 - f[:, None]) + b * f[:, None]


def _fbm(cells, seed, octaves=4):
    total, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        total = total + _noise(cells * 2 ** o, seed + o) * amp
        norm += amp
        amp *= 0.5
    return total / norm


def _normal_map(height, strength):
    """The engine's tangent-space normals from a height field (rows bottom to top, as Blender stores images)."""
    d_col = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5 * strength
    d_row = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5 * strength
    n = np.stack([-d_col, d_row, np.ones_like(height)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5


def _save(folder, name, rgb, alpha=None):
    h, w = rgb.shape[:2]
    image = bpy.data.images.new(name, w, h, alpha=True)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., :3] = np.clip(rgb, 0.0, 1.0)
    if alpha is not None:
        rgba[..., 3] = np.clip(alpha, 0.0, 1.0)
    image.pixels.foreach_set(rgba.ravel())
    image.filepath_raw = os.path.join(folder, name + ".png")
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)


def _grey(a):
    return np.repeat(a[..., None], 3, axis=-1)


def _cells(X, Y, w, h, seed, count):
    """A random value per (w x h metre) cell, tileable over the 16 m tile; `count` values per cell."""
    nx, ny = int(round(TILE / w)), int(round(TILE / h))
    table = np.random.default_rng(seed).random((nx, ny, count))
    return table[(X // w).astype(int) % nx, (Y // h).astype(int) % ny]


def make_facades(folder):
    """Writes the five facade sets into `folder` as City_<Set>_<Map>.png. Returns {set: path of its colour map}."""
    os.makedirs(folder, exist_ok=True)
    coords = (np.arange(SIZE) + 0.5) / SIZE * TILE
    X, Y = np.meshgrid(coords, coords)          # metres across, metres up (row 0 at the bottom)
    grain = _fbm(16, 1)
    out = {}

    def write(set_name, colour, height, rough, metal, emit, strength=3.0):
        base = os.path.join(folder, f"City_{set_name}")
        _save(folder, f"City_{set_name}_BaseColor", colour)
        _save(folder, f"City_{set_name}_Normal", _normal_map(height, strength))
        _save(folder, f"City_{set_name}_Roughness", _grey(rough))
        _save(folder, f"City_{set_name}_Metallic", _grey(metal))
        _save(folder, f"City_{set_name}_Emission", emit)
        out[set_name] = base + "_BaseColor.png"

    # --- glass curtain wall: 2 m bays, 4 m floors, spandrels at each floor, a transom, panes tinted one by one, some lit
    bx, fy = X % 2.0, Y % 4.0
    frame = (bx < 0.14) | (bx > 1.86)
    slab = fy < 0.9
    pane = _cells(X, Y, 2.0, 4.0, 11, 4)
    glass = np.stack([0.10 + 0.05 * pane[..., 0], 0.38 + 0.10 * pane[..., 1], 0.62 + 0.10 * pane[..., 1]], -1)
    glass += np.array([0.10, 0.12, 0.12]) * (fy / 4.0)[..., None] * (1 - slab)[..., None]
    colour = np.where(slab[..., None], np.array([0.93, 0.94, 0.95]) * (0.95 + 0.08 * grain)[..., None], glass)
    colour = np.where(frame[..., None], np.array([0.82, 0.85, 0.88]), colour)
    lit = (pane[..., 2] < 0.3) & ~slab & ~frame & (fy > 1.0) & (fy < 1.0 + 0.8 + pane[..., 3] * 1.6)
    warm = pane[..., 3] < 0.12
    emit = np.where(lit[..., None], np.where(warm[..., None], np.array([1.0, 0.78, 0.50]), np.array([0.55, 0.82, 1.0])), 0.0)
    emit = emit * (0.6 + 0.4 * _noise(64, 12))[..., None]
    height = frame * 1.0 + slab * 0.55
    rough = np.where(frame, 0.35, np.where(slab, 0.55, 0.07 + 0.05 * pane[..., 0]))
    metal = np.where(frame, 0.9, np.where(slab, 0.0, 0.35))
    write("Glass", colour, height, rough, metal, emit)

    # --- ivory ceramic: 2 x 1.33 m panels with joints, a ribbon window on each floor, streaks under the sills
    px, py = X % 2.0, Y % (4.0 / 3.0)
    joint = (px < 0.04) | (py < 0.04)
    fy = Y % 4.0
    window = (fy > 1.6) & (fy < 2.9)
    sill = (fy > 1.5) & (fy <= 1.6)
    panel = _cells(X, Y, 2.0, 4.0 / 3.0, 21, 2)
    ivory = np.array([0.88, 0.88, 0.86]) * (0.92 + 0.12 * panel[..., 0] + 0.05 * grain)[..., None]
    streak = np.clip(_noise(128, 22)[:, :] * 1.4 - 0.6, 0, 1) * np.clip((1.5 - fy) / 1.5, 0, 1) * (fy < 1.5)
    ivory = ivory * (1 - 0.18 * streak)[..., None]
    mull = window & ((X % 1.0) < 0.05)
    wpane = _cells(X, Y, 1.0, 4.0, 23, 3)
    wglass = np.stack([0.14 + 0.04 * wpane[..., 0], 0.26 + 0.05 * wpane[..., 0], 0.34 + 0.05 * wpane[..., 1]], -1)
    colour = np.where(window[..., None], wglass, ivory)
    colour = np.where(mull[..., None], np.array([0.45, 0.46, 0.48]), colour)
    colour = np.where(joint[..., None] & ~window[..., None], ivory * 0.72, colour)
    lit = window & ~mull & (wpane[..., 2] < 0.22)
    emit = np.where(lit[..., None], np.array([1.0, 0.85, 0.62]), 0.0) * (0.7 + 0.3 * _noise(64, 24))[..., None]
    height = 1.0 - joint * 0.5 - window * 0.75 + sill * 0.35 + mull * 0.3
    rough = np.where(window & ~mull, 0.08, 0.42 + 0.12 * grain)
    metal = np.where(window & ~mull, 0.35, np.where(mull, 0.8, 0.0))
    write("Ivory", colour, height, rough, metal, emit)

    # --- pearl scale panels: diamonds 1.6 m across, each its own sheen, portholes every 4 m
    du, dv = (X + Y) / 1.6, (X - Y) / 1.6
    fu, fv = du - np.floor(du), dv - np.floor(dv)
    edge = np.minimum(np.minimum(fu, 1 - fu), np.minimum(fv, 1 - fv))
    cell = np.random.default_rng(31).random((40, 40, 2))[np.floor(du).astype(int) % 40, np.floor(dv).astype(int) % 40]
    pearl = np.array([0.66, 0.78, 0.90]) + (cell[..., 0:1] - 0.5) * np.array([0.10, 0.06, 0.02]) + (grain[..., None] - 0.5) * 0.05
    hx, hy = (X % 4.0) - 2.0, (Y % 4.0) - 2.0
    r = np.hypot(hx, hy)
    port = r < 0.42
    rim = (r >= 0.42) & (r < 0.55)
    colour = np.where(port[..., None], np.array([0.05, 0.10, 0.14]), pearl * (0.85 + 0.15 * np.clip(edge * 6, 0, 1))[..., None])
    colour = np.where(rim[..., None], np.array([0.80, 0.82, 0.84]), colour)
    plit = _cells(X, Y, 4.0, 4.0, 32, 1)[..., 0] < 0.3
    emit = np.where((port & plit)[..., None], np.array([0.62, 0.88, 1.0]), 0.0)
    height = np.clip(edge * 5, 0, 1) * 0.7 - port * 0.6 + rim * 0.9
    rough = np.where(port, 0.08, 0.22 + 0.12 * cell[..., 1])
    metal = np.where(port, 0.5, np.where(rim, 1.0, 0.8))
    write("Pearl", colour, height, rough, metal, emit)

    # --- fluted gold: vertical flutes every 0.5 m, brushed
    flute = 0.5 + 0.5 * np.cos(X / 0.5 * 2 * np.pi)
    brushed = _noise(256, 41)[:, :] * 0.6 + _noise(16, 42) * 0.4
    colour = np.array([0.80, 0.85, 0.90]) * (0.85 + 0.15 * flute + 0.08 * (brushed - 0.5))[..., None]
    band = (Y % 8.0) < 0.25
    colour = np.where(band[..., None], np.array([0.42, 0.50, 0.58]), colour)
    write("Gold", colour, flute * 0.6 - band * 0.4, 0.24 + 0.12 * brushed, np.ones_like(X), np.zeros_like(colour), 2.0)

    # --- terrace gardens: clumps of planting with paths
    leaves = _fbm(48, 51, 5)
    clumps = _fbm(8, 52)
    colour = np.stack([0.03 + 0.07 * leaves, 0.12 + 0.20 * leaves * (0.7 + 0.5 * clumps), 0.03 + 0.04 * leaves], -1)
    path = (np.abs((X % 8.0) - 4.0) < 0.35) | (np.abs((Y % 8.0) - 4.0) < 0.35)
    colour = np.where(path[..., None], np.array([0.55, 0.50, 0.42]), colour)
    flowers = (_noise(200, 53) > 0.83) & ~path
    colour = np.where(flowers[..., None], np.array([0.75, 0.30, 0.55]), colour)
    write("Garden", colour, leaves * (1 - path) + clumps * 0.5, 0.85 + 0.1 * leaves, np.zeros_like(X), np.zeros_like(colour), 4.0)

    # --- silver: fluted white metal with a thin glowing seam every 2 m and a band every 8 m (the picture's pale spires)
    flute = 0.5 + 0.5 * np.cos(X / 0.25 * 2 * np.pi)
    seam = (np.abs((X % 2.0) - 1.0) < 0.035)
    band = (Y % 8.0) < 0.3
    colour = np.array([0.90, 0.93, 0.96]) * (0.88 + 0.12 * flute + 0.05 * (grain - 0.5))[..., None]
    colour = np.where(seam[..., None], np.array([0.30, 0.65, 0.85]), colour)
    colour = np.where(band[..., None], np.array([0.62, 0.68, 0.74]), colour)
    emit = np.where(seam[..., None], np.array([0.35, 0.80, 1.0]), 0.0) * (0.7 + 0.3 * _noise(48, 61))[..., None]
    write("Silver", colour, flute * 0.5 - band * 0.5, 0.2 + 0.1 * grain, np.ones_like(X) * 0.95, emit, 2.0)

    # --- sheer: white fins with narrow deep-blue slits, full height; a few slits lit
    fin = (X % 1.0) < 0.72
    cellw = _cells(X, Y, 1.0, 4.0, 71, 3)
    slit = ~fin
    colour = np.where(fin[..., None], np.array([0.93, 0.94, 0.95]) * (0.94 + 0.06 * grain)[..., None], np.array([0.14, 0.24, 0.40]) * (0.8 + 0.4 * cellw[..., 0:1]))
    lit = slit & (cellw[..., 1] < 0.35) & ((Y % 4.0) > 0.6)
    emit = np.where(lit[..., None], np.array([0.6, 0.85, 1.0]), 0.0)
    write("Sheer", colour, fin * 1.0, np.where(slit, 0.08, 0.35), np.where(slit, 0.4, 0.0), emit, 3.0)

    # --- mirror: big dark-blue mirror panels in white frames, with a sky-lit gradient
    pw, ph = X % 8.0, Y % 8.0
    frame = (pw < 0.3) | (ph < 0.45)
    tint = _cells(X, Y, 8.0, 8.0, 81, 2)
    glass = np.stack([0.30 + 0.06 * tint[..., 0], 0.44 + 0.08 * tint[..., 1], 0.58 + 0.08 * tint[..., 1]], -1)
    colour = np.where(frame[..., None], np.array([0.85, 0.87, 0.9]), glass)
    emit = np.where(frame[..., None], 0.0, np.array([0.03, 0.12, 0.26])) * (0.5 + (ph / 8.0)[..., None])
    write("Mirror", colour, frame * 1.0, np.where(frame, 0.3, 0.04), np.where(frame, 0.9, 0.7), emit, 2.0)

    # --- teal: a curtain wall of green-blue glass with white spandrels
    bx, fy = X % 2.0, Y % 4.0
    frame = (bx < 0.1) | (bx > 1.9)
    slab = fy < 0.8
    pane = _cells(X, Y, 2.0, 4.0, 91, 4)
    glass = np.stack([0.10 + 0.05 * pane[..., 0], 0.50 + 0.1 * pane[..., 1], 0.52 + 0.1 * pane[..., 1]], -1)
    colour = np.where(slab[..., None], np.array([0.94, 0.95, 0.93]), glass)
    colour = np.where(frame[..., None], np.array([0.80, 0.84, 0.84]), colour)
    lit = (pane[..., 2] < 0.28) & ~slab & ~frame
    emit = np.where(lit[..., None], np.array([0.7, 1.0, 0.9]), 0.0) * (0.6 + 0.4 * _noise(64, 92))[..., None]
    write("Teal", colour, frame * 1.0 + slab * 0.5, np.where(frame, 0.3, np.where(slab, 0.5, 0.07)), np.where(frame, 0.9, np.where(slab, 0.0, 0.4)), emit)
    return out


# ====================================================================== materials
EMISSION = {"Glass": 1.0, "Ivory": 1.4, "Pearl": 1.8, "Gold": 0.0, "Garden": 0.0, "Silver": 2.2, "Sheer": 1.4, "Mirror": 1.0, "Teal": 1.2}


def materials(folder, prefix="City"):
    """The city's materials: one per facade set (its maps found by name beside its colour map in `folder`), and a plain
    glowing one for light strips. {key: material} with keys glass, ivory, pearl, gold, garden, light."""
    out = {}
    for set_name in SETS:
        m = bpy.data.materials.new(f"{prefix}_{set_name}")
        m.use_nodes = True
        t = m.node_tree
        p = next(n for n in t.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
        p.inputs["Base Color"].default_value = (1, 1, 1, 1)
        p.inputs["Roughness"].default_value = 1.0
        p.inputs["Metallic"].default_value = 1.0
        p.inputs["Emission Color"].default_value = (1, 1, 1, 1)
        p.inputs["Emission Strength"].default_value = EMISSION[set_name]

        def image(map_name, colour_data, socket, output="Color"):
            node = t.nodes.new("ShaderNodeTexImage")
            node.image = bpy.data.images.load(os.path.join(folder, f"City_{set_name}_{map_name}.png"), check_existing=True)
            if not colour_data:
                node.image.colorspace_settings.name = "Non-Color"
            t.links.new(node.outputs[output], p.inputs[socket])
            return node

        colour = image("BaseColor", True, "Base Color")
        t.nodes.active = colour
        image("Roughness", False, "Roughness")
        image("Metallic", False, "Metallic")
        image("Emission", True, "Emission Color")
        m.diffuse_color = (0.6, 0.6, 0.6, 1)
        out[set_name.lower()] = m
    light = bpy.data.materials.new(f"{prefix}_Light")
    light.use_nodes = True
    p = next(n for n in light.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    p.inputs["Base Color"].default_value = (0.3, 0.5, 0.6, 1)
    p.inputs["Roughness"].default_value = 0.3
    p.inputs["Emission Color"].default_value = (0.45, 0.85, 1.0, 1)
    p.inputs["Emission Strength"].default_value = 2.6
    out["light"] = light
    return out


# ====================================================================== mesh building
class Mesh:
    """Faces with a material key and texture coordinates per corner, in metres of facade / TILE."""

    def __init__(self):
        self.verts, self.faces, self.uvs, self.keys = [], [], [], []

    def quad_strip(self, rows, uvs, key):
        """Rows of points joined into quads (a closed surface repeats its first column at the end, with u carried on);
        `uvs` gives each point's (u, v); `key` is one material key, or one per row (from that row to the next)."""
        base = len(self.verts)
        n = len(rows[0])
        for row in rows:
            self.verts.extend(row)
        for r in range(len(rows) - 1):
            for i in range(n - 1):
                a, b = base + r * n + i, base + (r + 1) * n + i
                self.faces.append([a, a + 1, b + 1, b])
                self.uvs.append([uvs[r][i], uvs[r][i + 1], uvs[r + 1][i + 1], uvs[r + 1][i]])
                self.keys.append(key[r] if isinstance(key, list) else key)

    def lathe(self, profile, segments=24, twist=0.0, centre=(0.0, 0.0), squash=1.0):
        """A surface of revolution from (radius, height, key) rows: each row's key is the material from it to the next row."""
        mean_r = sum(p[0] for p in profile) / len(profile)
        reps = max(1, round(2 * math.pi * mean_r / TILE))
        rows, uvs, arc = [], [], 0.0
        for k, (r, z, _) in enumerate(profile):
            if k:
                arc += math.hypot(r - profile[k - 1][0], z - profile[k - 1][1])
            rows.append([(centre[0] + math.cos(a + z * twist) * r, centre[1] + math.sin(a + z * twist) * r * squash, z)
                         for a in (i / segments * 2 * math.pi for i in range(segments + 1))])
            uvs.append([(i / segments * reps, arc / TILE) for i in range(segments + 1)])
        self.quad_strip(rows, uvs, [p[2] for p in profile[:-1]])

    def tube(self, points, radii, key, sides=12):
        """A tube along a path of points (a leg, a strut), its radius per point."""
        pts = [np.array(p, dtype=float) for p in points]
        rows, uvs, ref, arc = [], [], None, 0.0
        for k, p in enumerate(pts):
            d = pts[min(k + 1, len(pts) - 1)] - pts[max(k - 1, 0)]
            d /= np.linalg.norm(d)
            if ref is None:
                ref = np.cross(d, [0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.cross(d, [1.0, 0.0, 0.0])
            ref = ref - d * np.dot(ref, d)
            ref /= np.linalg.norm(ref)
            other = np.cross(d, ref)
            if k:
                arc += float(np.linalg.norm(p - pts[k - 1]))
            rows.append([tuple(p + (ref * math.cos(a) + other * math.sin(a)) * radii[k]) for a in (i / sides * 2 * math.pi for i in range(sides + 1))])
            reps = max(1, round(2 * math.pi * radii[k] / TILE))
            uvs.append([(i / sides * reps, arc / TILE) for i in range(sides + 1)])
        self.quad_strip(rows, uvs, key)

    def ribbon(self, r_in, r_out, z0, z1, turns, key, edge_key, steps=96, thick=1.2):
        """A spiral ramp round the axis: its top, its underside and its outer edge."""
        top, under, edge, uv_t, uv_e = [], [], [], [], []
        for k in range(steps + 1):
            f = k / steps
            a, z = f * turns * 2 * math.pi, z0 + (z1 - z0) * f
            c, s = math.cos(a), math.sin(a)
            top.append([(c * r_in, s * r_in, z + thick), (c * r_out, s * r_out, z + thick)])
            under.append([(c * r_out, s * r_out, z), (c * r_in, s * r_in, z)])
            edge.append([(c * r_out, s * r_out, z), (c * r_out, s * r_out, z + thick)])
            v = f * turns * 2 * math.pi * r_out / TILE
            uv_t.append([(0, v), ((r_out - r_in) / TILE, v)])
            uv_e.append([(v, 0), (v, thick / TILE)])
        self.quad_strip(top, uv_t, key)
        self.quad_strip(under, uv_t, key)
        self.quad_strip(edge, uv_e, edge_key)

    def ring(self, r_in, r_out, z, thick, key, segments=32, centre=(0.0, 0.0), rim=None):
        """A solid disc ring (a balcony, a fin round the tower): top, rim (its own key if given) and underside."""
        self.lathe([(r_in, z, key), (r_out, z + 0.2 * thick, rim or key), (r_out, z + thick, key), (r_in, z + thick * 1.1, key)],
                   segments, centre=centre)

    def box(self, centre, size, key, yaw=0.0):
        cx, cy, cz = centre
        sx, sy, sz = (s / 2 for s in size)
        c, s = math.cos(yaw), math.sin(yaw)

        def p(x, y, z):
            return (cx + x * c - y * s, cy + x * s + y * c, cz + z)

        corners = [p(x, y, z) for z in (-sz, sz) for y in (-sy, sy) for x in (-sx, sx)]
        sides = [((0, 1, 3, 2), 2 * sx, 2 * sy), ((4, 6, 7, 5), 2 * sx, 2 * sy), ((0, 4, 5, 1), 2 * sx, 2 * sz),
                 ((2, 3, 7, 6), 2 * sx, 2 * sz), ((0, 2, 6, 4), 2 * sy, 2 * sz), ((1, 5, 7, 3), 2 * sy, 2 * sz)]
        for idx, w, h in sides:
            base = len(self.verts)
            self.verts.extend(corners[i] for i in idx)
            self.faces.append([base, base + 1, base + 2, base + 3])
            self.uvs.append([(0, 0), (w / TILE, 0), (w / TILE, h / TILE), (0, h / TILE)])
            self.keys.append(key)

    def torus(self, radius, tube, z, key, segments=48, sides=12):
        profile = [(radius + math.cos(t) * tube, z + math.sin(t) * tube, key) for t in (k / sides * 2 * math.pi for k in range(sides + 1))]
        self.lathe(profile, segments)

    def to_bpy(self, name, mats, smooth=True):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.verts, [], self.faces)
        keys = sorted(set(self.keys))
        for key in keys:
            mesh.materials.append(mats[key])
        layer = mesh.uv_layers.new(name="UVMap")
        for poly, key, uvs in zip(mesh.polygons, self.keys, self.uvs):
            poly.material_index = keys.index(key)
            poly.use_smooth = smooth
            for loop, uv in zip(poly.loop_indices, uvs):
                layer.data[loop].uv = uv
        mesh.validate()
        mesh.update()
        return mesh


# ====================================================================== the designs

# ---------------------------------------------------------------------- caps: the tops of the towers, each design its own
def _ball(m, r, z, key, centre=(0.0, 0.0), segments=20):
    """A sphere of radius r whose bottom is at z."""
    m.lathe([(math.sin(t) * r, z + r - math.cos(t) * r, key) for t in (k / 10 * math.pi for k in range(11))], segments, centre=centre)


def _hemi(m, r, z, key, centre=(0.0, 0.0), segments=20, squash=0.7):
    m.lathe([(math.cos(t) * r, z + math.sin(t) * r * squash, key) for t in (k / 8 * math.pi / 2 for k in range(9))], segments, centre=centre)


def _crown(m, r, z, key, glow="light", centre=(0.0, 0.0), segments=20, spire=0.0):
    """A flat crown: a lit rim, a roof garden, and optionally a thin spire from its middle."""
    m.lathe([(r * 0.92, z, key), (r * 1.1, z + 1.2, key), (r * 1.1, z + 2.4, glow), (r * 1.0, z + 3.0, key), (r * 0.9, z + 3.4, "garden"),
             (0.4, z + 3.6, "garden")], segments, centre=centre)
    if spire:
        m.lathe([(0.9, z + 3.4, key), (0.1, z + 3.4 + spire, key)], 6, centre=centre)


def _fins_top(m, r, z, key, height, count=4, centre=(0.0, 0.0)):
    """Blades rising from the roof and leaning in, like petals."""
    for k in range(count):
        a = k / count * 2 * math.pi
        m.tube([(centre[0] + math.cos(a) * r * (1 - 0.55 * (j / 6) ** 1.4), centre[1] + math.sin(a) * r * (1 - 0.55 * (j / 6) ** 1.4), z + height * j / 6)
                for j in range(7)], [1.6 - 0.2 * j for j in range(7)], key, 6)

def _needle(m):
    m.lathe([(12, 0, "ivory"), (10.5, 6, "glass"), (8.6, 42, "ivory"), (8.3, 46, "glass"), (6.9, 82, "ivory"), (6.6, 86, "glass"),
             (5.3, 118, "gold"), (4.2, 128, "gold")], 24)
    _ball(m, 6.0, 128, "pearl", segments=24)
    m.lathe([(0.8, 138, "gold"), (0.1, 190, "gold")], 6)
    for z, r, out in ((44, 8.5, 6.0), (84, 6.8, 5.0), (120, 5.0, 4.0)):
        m.ring(r - 1.0, r + out, z, 1.8, "pearl", rim="light")


def _twisted(m):
    profile = [(11 - 7 * (k / 20) ** 1.3 + math.sin(k / 20 * math.pi) * 2.5, k * 6.0, "glass") for k in range(21)]
    m.lathe(profile, 7, twist=0.017)
    for k in range(2, 20, 3):
        r, z, _ = profile[k]
        m.lathe([(r - 0.5, z, "ivory"), (r + 1.4, z + 0.2, "ivory"), (r + 1.4, z + 1.1, "ivory"), (r - 0.5, z + 1.3, "ivory")], 7, twist=0.017)
    _crown(m, profile[-1][0], 120, "pearl", segments=7, spire=18)


def _sail(m):
    for sign in (-1, 1):
        rows, uvs = [], []
        for k in range(17):
            t = k / 16
            w = 13 * (1 - t ** 2.2) + 0.4
            bulge = sign * (4.5 + math.sin(t * math.pi) * 3.0) * (1 - t * 0.8)
            rows.append([(w * math.cos(a), bulge + sign * math.sin(a) * 2.0 * (1 - t), t * 120) for a in (i / 18 * 2 * math.pi for i in range(19))])
            uvs.append([(i / 18 * 4, t * 120 / TILE) for i in range(19)])
        m.quad_strip(rows, uvs, "pearl")
    m.lathe([(2.4, 0, "glass"), (2.2, 90, "gold"), (0.2, 108, "gold")], 12)


def _mushroom(m):
    m.lathe([(9, 0, "ivory"), (4.2, 14, "glass"), (3.2, 66, "ivory"), (4.6, 80, "ivory")], 20)
    for z, r in ((36, 15), (58, 19), (80, 24)):
        m.lathe([(3.0, z - 7, "ivory"), (r * 0.6, z - 3, "ivory"), (r, z, "light"), (r, z + 1.6, "ivory"), (r - 1.5, z + 2.0, "garden"),
                 (r * 0.5, z + 2.6, "garden"), (0.5, z + 2.8, "garden")], 32)
    m.lathe([(7, 82, "glass"), (6, 88, "glass"), (3, 94, "gold"), (0.2, 97, "gold")], 20)


def _dome(m):
    pts = [(math.cos(t) * 20, math.sin(t) * 15, "glass") for t in (k / 10 * math.pi / 2 for k in range(10))] + [(0.3, 15.2, "glass")]
    m.lathe(pts, 32)
    m.lathe([(23, 0, "ivory"), (23, 1.0, "light"), (23, 1.8, "ivory"), (23, 2.6, "ivory"), (19.5, 3.0, "ivory")], 32)
    m.lathe([(1.0, 14.5, "gold"), (0.6, 22, "gold"), (0.1, 27, "gold")], 8)


def _stepped(m):
    z, r = 0.0, 14.0
    for step in range(5):
        h = 18 - step * 1.6
        m.lathe([(r, z, "ivory"), (r * 0.99, z + 2.0, "glass" if step % 2 else "ivory"), (r * 0.96, z + h - 1.0, "ivory"), (r * 0.96, z + h, "ivory"),
                 (r * 1.04, z + h + 0.8, "garden"), (r * 0.70, z + h + 1.4, "garden")], 8)
        z += h + 1.4
        r *= 0.76
    m.lathe([(r, z, "pearl"), (0.2, z + 18, "pearl")], 8)


def _twins(m):
    for x in (-14, 14):
        m.lathe([(8, 0, "ivory"), (7.6, 4, "glass"), (7.0, 126, "ivory")], 20, centre=(x, 0))
        _hemi(m, 7.0, 126, "pearl", centre=(x, 0))
        m.lathe([(0.7, 131, "pearl"), (0.1, 150 + 10 * (x > 0), "pearl")], 6, centre=(x, 0))
    for z in (40, 75, 108):
        m.box((0, 0, z), (16, 5, 4), "glass")
        m.box((0, 0, z - 2.6), (17, 6.0, 1.2), "ivory")


def _halo(m):
    m.lathe([(9, 0, "ivory"), (8.6, 4, "pearl"), (7.4, 110, "ivory"), (6.4, 116, "glass"), (5.5, 130, "gold"), (0.3, 160, "gold")], 24)
    m.torus(19, 1.6, 122, "gold")
    m.torus(19, 0.5, 119.2, "light")
    for a in range(4):
        t = a * math.pi / 2
        m.box((math.cos(t) * 13, math.sin(t) * 13, 121), (12, 1.0, 1.0), "gold", yaw=t)


def _slab(m):
    m.box((0, 0, 70), (34, 16, 140), "glass")
    for k in range(11):
        x = -15 + k * 3
        for y in (-8.9, 8.9):
            m.box((x, y, 70), (0.9, 1.8, 140), "ivory")
    m.box((0, 0, 140.8), (36, 18, 1.6), "ivory")
    m.box((0, 0, 141.8), (32, 14, 0.4), "garden")
    m.lathe([(2.0, 141.6, "pearl"), (0.2, 172, "pearl")], 8, centre=(10, 0))


def _cluster(m):
    m.box((0, 0, 7), (52, 44, 14), "ivory")
    m.box((0, 0, 14.4), (48, 40, 0.8), "garden")
    for (x, y, r, h) in ((-12, -8, 8, 130), (12, -6, 7, 100), (-6, 12, 6.5, 80), (14, 12, 6, 62)):
        m.lathe([(r, 14, "glass"), (r * 0.96, h - 6, "ivory"), (r * 0.9, h, "garden"), (r * 0.4, h + 0.5, "garden")], 20, centre=(x, y))
        m.lathe([(r * 0.5, h, "pearl"), (0.2, h + 14, "pearl")], 8, centre=(x, y))
    m.box((0, -7, 58), (24, 3, 3), "glass")
    m.box((3, 3, 72), (3, 20, 3), "glass")


def _antenna(m):
    m.lathe([(6, 0, "pearl"), (5.0, 30, "pearl"), (3.6, 120, "glass"), (2.4, 170, "gold"), (0.15, 215, "gold")], 16)
    for z in (30, 70, 110, 150):
        m.ring(2.0, 9 - z * 0.03, z, 1.2, "pearl", segments=24, rim="light")


def _terraced(m):
    rows = []
    for k in range(9):
        z = k * 12.0
        r = 30 - k * 3.2
        rows += [(r, z, "glass"), (r, z + 8.0, "ivory"), (r - 1.0, z + 9.0, "garden"), (r - 2.8, z + 9.2, "glass")]
    rows += [(0.3, 9 * 12.0 + 4, "gold")]
    m.lathe(rows, 6)


def _helix(m):
    m.lathe([(9, 0, "glass"), (8.2, 140, "ivory"), (7.6, 146, "gold")], 24)
    _ball(m, 7.0, 146, "glass", segments=24)
    m.torus(10.5, 0.7, 153, "light", segments=40, sides=6)
    m.ribbon(8.0, 15.0, 6, 136, 3.5, "garden", "light")
    m.ring(7.0, 16.0, 0.0, 3.0, "ivory", rim="ivory")


def _hourglass(m):
    m.lathe([(17, 0, "ivory"), (16, 4, "pearl"), (12, 34, "glass"), (7.5, 70, "pearl"), (7.5, 74, "glass"), (12, 104, "glass"),
             (14, 124, "ivory"), (14, 128, "garden"), (3, 130, "gold")], 28)
    _fins_top(m, 9.0, 130, "gold", 34, 5)
    m.ring(6.5, 13.0, 70.5, 2.0, "pearl", rim="light")


def _triad(m):
    for k, h in enumerate((150, 128, 108)):
        a = k * 2 * math.pi / 3
        c = (math.cos(a) * 11, math.sin(a) * 11)
        m.lathe([(5.5, 0, "pearl"), (5.2, 4, "glass"), (4.6, h - 8, "ivory"), (4.2, h, "gold")], 16, centre=c)
        if k == 0:
            _ball(m, 5.0, h, "pearl", centre=c)
        elif k == 1:
            _crown(m, 4.4, h, "gold", centre=c, spire=14)
        else:
            _hemi(m, 4.4, h, "pearl", centre=c)
    for z in (52, 96):
        m.torus(14, 1.2, z, "ivory", segments=40)
        m.torus(14, 0.45, z - 1.6, "light", segments=40)


def _arch(m):
    for s in (-1, 1):
        pts = [(s * (30 - 30 * (k / 10) ** 1.6), 0, k * 11.0) for k in range(11)]
        m.tube(pts, [6.5 - 0.3 * k for k in range(11)], "pearl")
    m.lathe([(9, 108, "ivory"), (10, 112, "glass"), (8, 124, "ivory"), (4, 130, "gold"), (0.3, 165, "gold")], 24)
    m.box((0, 0, 50), (40, 6, 3), "glass")
    m.box((0, 0, 48.0), (42, 7.5, 1.4), "ivory")


def _crystal(m):
    for (x, y, r, h, key) in ((0, 0, 9, 150, "glass"), (14, 4, 6, 110, "pearl"), (-12, 6, 7, 120, "glass"), (4, -13, 5.5, 92, "pearl"),
                              (-6, -10, 4.5, 72, "glass")):
        m.lathe([(r, 0, key), (r, h * 0.82, key), (0.15, h, "gold" if key == "glass" else "pearl")], 6, centre=(x, y))


def _pods(m):
    m.lathe([(6, 0, "ivory"), (5.5, 4, "glass"), (5.0, 132, "ivory"), (4.0, 138, "gold")], 20)
    _hemi(m, 4.0, 138, "glass", squash=1.2)
    m.lathe([(0.5, 146, "gold"), (0.1, 166, "gold")], 6)
    for k in range(9):
        a = k * 2.3
        z = 18 + k * 13
        c, s = math.cos(a), math.sin(a)
        m.box((c * 13, s * 13, z), (14, 9, 6), "glass", yaw=a)
        m.box((c * 13, s * 13, z + 3.4), (14.6, 9.6, 0.8), "garden", yaw=a)
        m.box((c * 7, s * 7, z - 2.2), (6, 3, 1.4), "ivory", yaw=a)


DESIGNS = [("Needle", _needle), ("Twisted", _twisted), ("Sail", _sail), ("Mushroom", _mushroom), ("Dome", _dome),
           ("Stepped", _stepped), ("Twins", _twins), ("Halo", _halo), ("Slab", _slab), ("Cluster", _cluster),
           ("Antenna", _antenna), ("Terraced", _terraced), ("Helix", _helix), ("Hourglass", _hourglass), ("Triad", _triad),
           ("Arch", _arch), ("Crystal", _crystal), ("Pods", _pods)]


# ---------------------------------------------------------------------- the second set: lower, wider, more varied
# (the city of the title picture: a great glass dome on the water, sweeping arches, slender glowing blades, terraced gardens)
def _loft(m, sections, key, sides=20):
    """A surface through elliptical sections: (centre, half width along x, half depth along y) from the bottom up."""
    rows, uvs, arc, last = [], [], 0.0, None
    reps = max(1, round(2 * math.pi * max(s[1] for s in sections) / TILE))
    for centre, rx, ry in sections:
        if last is not None:
            arc += math.dist(centre, last)
        last = centre
        rows.append([(centre[0] + math.cos(a) * rx, centre[1] + math.sin(a) * ry, centre[2])
                     for a in (i / sides * 2 * math.pi for i in range(sides + 1))])
        uvs.append([(i / sides * reps, arc / TILE) for i in range(sides + 1)])
    m.quad_strip(rows, uvs, key)


def _grand_dome(m):
    R, H = 62.0, 40.0
    pts = [(math.cos(t) * R, math.sin(t) * H, "glass") for t in (k / 14 * math.pi / 2 for k in range(14))] + [(0.4, H + 0.2, "glass")]
    m.lathe(pts, 48)
    for a in range(16):                                    # the ribs
        t = a / 16 * 2 * math.pi
        m.tube([(math.cos(u) * R * math.cos(t) * 1.012, math.cos(u) * R * math.sin(t) * 1.012, math.sin(u) * H * 1.012 + 0.2)
                for u in (k / 12 * math.pi / 2 * 0.985 for k in range(13))], [0.9] * 13, "ivory", 6)
    for z, r in ((13.0, R * 0.9), (27.0, R * 0.7)):
        m.torus(r * 0.995, 0.7, z, "light", segments=56, sides=6)
    m.lathe([(R + 6, 0, "ivory"), (R + 6, 3, "light"), (R + 6, 6, "ivory"), (R + 2, 7, "garden"), (R - 1, 7, "ivory")], 48)
    m.lathe([(R + 26, 0, "garden"), (R + 22, 3, "garden"), (R + 8, 4, "ivory"), (R + 6, 0, "ivory")], 48)
    for k in range(5):                                     # a ring of slim spires round it
        a = (k + 0.5) / 5 * 2 * math.pi
        c = (math.cos(a) * (R + 36), math.sin(a) * (R + 36))
        h = 70 + 26 * (k % 3)
        m.lathe([(5.0, 0, "ivory"), (4.4, 6, "glass"), (3.6, h, "glass"), (3.8, h + 2, "pearl"), (0.2, h + 26, "pearl")], 14, centre=c)
        m.torus(5.0, 0.35, h * 0.55, "light", segments=24, sides=5)
    m.lathe([(1.2, H, "gold"), (0.8, H + 14, "gold"), (0.1, H + 34, "gold")], 8)


def _blade(m):
    sec = []
    for k in range(22):
        t = k / 21
        sec.append(((20.0 * t ** 2.0, 0.0, t * 190.0), 7.5 * (1 - t ** 1.7) + 0.3, 2.8 * (1 - t ** 1.4) + 0.2))
    _loft(m, sec, "glass", 16)
    m.tube([(20.0 * t ** 2 + 7.2 * (1 - t ** 1.7) + 0.4, 0.0, t * 190) for t in (k / 21 for k in range(22))], [0.45] * 22, "light", 5)
    m.tube([(20.0 * t ** 2 - 7.2 * (1 - t ** 1.7) - 0.4, 0.0, t * 190) for t in (k / 21 for k in range(22))], [0.35] * 22, "ivory", 5)
    m.box((0, 0, 3), (24, 12, 6), "ivory")


def _crescent(m):
    span, rise = 62.0, 112.0
    def arch(x):
        return rise * (1 - (x / span) ** 2) ** 0.8
    for y, r in ((-3.0, 3.6), (3.0, 3.0)):
        pts = [(x, y, arch(x)) for x in (-span + 2 * span * k / 28 for k in range(29))]
        m.tube(pts, [r + 2.4 * abs(math.cos(k / 28 * math.pi)) for k in range(29)], "pearl", 8)
    m.tube([(x, 0, arch(x) + 3.4) for x in (-span + 2 * span * k / 28 for k in range(29))], [0.5] * 29, "light", 5)
    m.box((0, 0, 44), (112, 10, 2.4), "ivory")                                   # a deck hung from the arch
    m.box((0, 0, 45.4), (108, 6.4, 0.5), "light")
    for x in range(-48, 49, 12):
        m.tube([(x, 0, 45), (x, 0, arch(x))], [0.25, 0.25], "ivory", 4)
    for x in (-span, span):
        m.box((x, 0, 14), (18, 16, 28), "ivory")
        m.lathe([(7, 28, "glass"), (6, 60, "glass"), (0.3, 82, "gold")], 14, centre=(x, 0))


def _garden_hill(m):
    rows = []
    for k in range(7):
        r = 54 - k * 7.0
        z = k * 7.5
        rows += [(r, z, "ivory"), (r - 0.4, z + 5.0, "glass"), (r - 1.0, z + 5.8, "garden"), (r - 6.8, z + 6.4, "garden")]
    m.lathe(rows, 28)
    m.lathe([(8.0, 52, "pearl"), (6.5, 56, "glass"), (4.8, 84, "glass"), (0.2, 112, "pearl")], 18)
    m.torus(7.0, 0.5, 70, "light", segments=28, sides=5)


def _hall(m):
    sec = []
    for k in range(13):
        a = k / 12 * math.pi
        sec.append(((0, 0, 0), 0, 0))
    rows, uvs = [], []
    L, W, Hh = 96.0, 28.0, 17.0
    for i in range(17):
        x = -L / 2 + L * i / 16
        rows.append([(x, math.cos(a) * W / 2 * (1 - (x / (L / 2)) ** 4 * 0.5), 2 + math.sin(a) * Hh * (1 - (x / (L / 2)) ** 2 * 0.6))
                     for a in (k / 14 * math.pi for k in range(15))])
        uvs.append([(x / TILE, k / 14 * 2) for k in range(15)])
    m.quad_strip(rows, uvs, "glass")
    m.box((0, 0, 1), (L + 4, W + 4, 2.0), "ivory")
    m.box((0, 0, 2.3), (L + 5, W + 5, 0.4), "light")
    for i in range(1, 16, 2):
        x = -L / 2 + L * i / 16
        m.tube([(x, math.cos(a) * W / 2 * 1.01 * (1 - (x / (L / 2)) ** 4 * 0.5), 2 + math.sin(a) * Hh * 1.01 * (1 - (x / (L / 2)) ** 2 * 0.6))
                for a in (k / 10 * math.pi for k in range(11))], [0.35] * 11, "ivory", 5)
    for x in (-L / 2 - 8, L / 2 + 8):
        m.lathe([(4.5, 0, "ivory"), (3.8, 4, "glass"), (3.2, 46, "glass"), (0.2, 64, "pearl")], 12, centre=(x, 0))


def _fins(m):
    for k, (h, lean) in enumerate(((120, 0), (160, 1), (92, -1), (140, 2), (76, 3))):
        a = k / 5 * 2 * math.pi
        c = (math.cos(a) * 15, math.sin(a) * 15)
        d = (math.cos(a), math.sin(a))
        sec = []
        for j in range(14):
            t = j / 13
            out = 5.0 * t ** 2
            sec.append(((c[0] + d[0] * out, c[1] + d[1] * out, t * h), 4.6 * (1 - t ** 1.9) + 0.2, 1.9 * (1 - t ** 1.5) + 0.15))
        _loft(m, sec, "glass", 12)
    for z, r in ((38, 14), (66, 12.5), (92, 11)):
        m.torus(r + 2, 0.7, z, "ivory", segments=36, sides=6)
        m.torus(r + 2, 0.3, z + 1.2, "light", segments=36, sides=5)
    m.lathe([(18, 0, "garden"), (16, 5, "ivory"), (3, 8, "ivory")], 28)


def _platform(m):
    m.lathe([(2.5, 2, "pearl"), (4.0, 22, "pearl"), (9.0, 38, "ivory"), (42, 41, "ivory"), (44, 42.5, "light"), (45, 44, "ivory"),
             (43, 45, "garden"), (2.0, 46, "garden")], 40)
    m.lathe([(7.0, 46, "glass"), (6.2, 70, "glass"), (5.2, 92, "ivory"), (0.2, 116, "pearl")], 16)
    for k in range(6):
        a = k / 6 * 2 * math.pi
        m.box((math.cos(a) * 28, math.sin(a) * 28, 52), (9, 6, 12), "glass", yaw=a)
        m.box((math.cos(a) * 28, math.sin(a) * 28, 58.4), (9.6, 6.6, 0.8), "garden", yaw=a)


def _orbs(m):
    m.lathe([(7, 0, "ivory"), (3.4, 10, "pearl"), (3.0, 92, "pearl"), (0.5, 96, "pearl")], 14)
    for z, r in ((38, 17), (70, 13), (96, 9)):
        pts = [(math.cos(t) * r, z + math.sin(t) * r, "glass") for t in (-math.pi / 2 + k / 12 * math.pi for k in range(13))]
        m.lathe(pts, 24)
        m.torus(r + 0.5, 0.5, z, "light", segments=40, sides=5)
        m.torus(r * 0.92, 0.6, z + r * 0.45, "ivory", segments=40, sides=5)
    m.lathe([(1.0, 114, "gold"), (0.1, 150, "gold")], 8)


def _lattice(m):
    legs = []
    for k in range(3):
        a = k * 2 * math.pi / 3
        legs.append([(math.cos(a) * (16 * (1 - (j / 12) ** 0.8) + 0.5), math.sin(a) * (16 * (1 - (j / 12) ** 0.8) + 0.5), j * 20.0) for j in range(13)])
        m.tube(legs[-1], [1.9 - 0.12 * j for j in range(13)], "pearl", 8)
    for j in range(1, 12, 2):
        for k in range(3):
            m.tube([legs[k][j], legs[(k + 1) % 3][j + 1 if j < 12 else j]], [0.35, 0.35], "ivory", 5)
        m.torus(max(legs[0][j][0] * 1.0, 1.5) + 0.2, 0.4, j * 20.0, "light", segments=24, sides=5)
    m.lathe([(2.0, 230, "gold"), (0.1, 270, "gold")], 8)
    m.lathe([(8, 0, "ivory"), (7, 3, "garden"), (3.0, 4, "garden")], 20)


DESIGNS += [("GrandDome", _grand_dome), ("Blade", _blade), ("Crescent", _crescent), ("GardenHill", _garden_hill), ("Hall", _hall),
            ("Fins", _fins), ("Platform", _platform), ("Orbs", _orbs), ("Lattice", _lattice)]


# Each design's own skin: which facade set stands in for each of the keys its builder uses (the silver, sheer, mirror and teal
# sets are for variety: the picture's towers are mostly pale metal with deep-blue glass, a few in green-blue glass).
SKINS = {
    "Needle": {"ivory": "silver", "glass": "mirror", "gold": "silver"},
    "Twisted": {"glass": "teal", "ivory": "silver", "pearl": "silver"},
    "Sail": {"pearl": "sheer", "glass": "silver", "gold": "silver"},
    "Mushroom": {"ivory": "silver", "glass": "teal"},
    "Dome": {"glass": "teal"},
    "Stepped": {"ivory": "sheer", "glass": "silver", "pearl": "silver"},
    "Twins": {"ivory": "sheer", "glass": "silver", "pearl": "silver"},
    "Halo": {"ivory": "silver", "glass": "silver", "gold": "silver"},
    "Slab": {"glass": "silver", "ivory": "silver"},
    "Cluster": {"ivory": "silver", "glass": "teal", "pearl": "silver"},
    "Antenna": {"pearl": "silver", "glass": "sheer", "gold": "silver"},
    "Terraced": {"glass": "teal", "ivory": "silver"},
    "Helix": {"glass": "sheer", "ivory": "silver", "gold": "silver"},
    "Hourglass": {"ivory": "silver", "glass": "mirror"},
    "Triad": {"ivory": "sheer", "glass": "teal", "gold": "silver", "pearl": "silver"},
    "Arch": {"glass": "mirror", "gold": "silver"},
    "Crystal": {"glass": "silver", "pearl": "silver", "gold": "silver"},
    "Pods": {"ivory": "silver", "glass": "teal", "gold": "silver"},
    "GrandDome": {"ivory": "silver", "gold": "silver"},
    "Blade": {"glass": "silver", "ivory": "silver"},
    "Crescent": {"pearl": "silver"},
    "GardenHill": {"glass": "teal", "ivory": "silver"},
    "Hall": {"ivory": "silver", "glass": "teal"},
    "Fins": {"glass": "silver", "ivory": "silver"},
    "Platform": {"glass": "teal", "ivory": "silver"},
    "Orbs": {"glass": "mirror"},
    "Lattice": {"pearl": "silver"},
}


def build(index, mats, name=None):
    """Design `index`'s mesh (a bpy mesh, its base at z = 0)."""
    design_name, fn = DESIGNS[index]
    m = Mesh()
    fn(m)
    skin = SKINS.get(design_name, {})
    m.keys = [skin.get(k, k) for k in m.keys]
    return m.to_bpy(name or f"Tower_{design_name}", mats, smooth=design_name not in ("Slab", "Cluster", "Stepped", "Terraced", "Crystal", "Pods", "Hall"))
