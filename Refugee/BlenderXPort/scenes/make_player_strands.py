# Run by make_player_finish.py (exec'd in its namespace, after the bakes): the hair, beard and brows as strand cards, thin strips
# carrying a cut-out picture of hairs, combed along the head. One object, "Player_Strands", with one texture of eight strips:
# four of dark hair, four going grey, and two
# for the hairline (SOFT), whose hairs begin at different places, so the edge they make is feathered and not a straight cut.

STRIPS = 10
SOFT = (8, 9)                    # the hairline's strips
ATLAS = 1024                     # the height; each strip is 128 wide
ACROSS = 128 * STRIPS
rs = np.random.RandomState(29)


def strand_atlas():
    """Draws the strips: each a tuft of hairs from the root (top) to the tips, as colour with the hairs' coverage in alpha."""
    colour = np.zeros((ATLAS, ACROSS, 3))
    alpha = np.zeros((ATLAS, ACROSS))
    wide = ACROSS // STRIPS
    rows = np.arange(ATLAS)
    t = rows / (ATLAS - 1)
    for strip in range(STRIPS):
        soft = strip in SOFT
        grey_share = 0.01 if strip < 4 or soft else 0.12
        left = strip * wide
        colour[:, left:left + wide] = (0.022, 0.014, 0.009) if strip < 4 or soft else (0.040, 0.030, 0.023)
        clumps = rs.uniform(0.30, 0.70, 4) * wide
        for _ in range(90 if soft else 120):
            length = rs.uniform(0.55, 1.0)
            x0 = np.clip(rs.normal(0.5, 0.19), 0.06, 0.94) * wide
            to = clumps[np.argmin(np.abs(clumps - x0))]
            along = np.clip(t / length, 0, 1)
            x = x0 + (to - x0) * 0.75 * along ** 2 + rs.uniform(0.3, 1.6) * np.sin(rs.uniform(0, 6.3) + t * rs.uniform(3, 6)) * along
            width = rs.uniform(1.7, 2.7) * (1.0 - 0.7 * along ** 2)
            if soft:                      # each hair starts at its own place and fades in
                begin = 0.38 * rs.rand()
                live = (t <= length).astype(float) * np.clip((t - begin) / rs.uniform(0.04, 0.10), 0, 1)
                width *= 0.35 + 0.65 * np.clip((t - begin) / 0.20, 0, 1)         # a fine point where it leaves the skin
            else:
                live = (t <= length).astype(float) * np.clip((t + 0.004) / rs.uniform(0.01, 0.07), 0, 1)
            if rs.rand() < grey_share:
                shade = np.array((0.15, 0.130, 0.108)) * rs.uniform(0.7, 1.2)
            else:
                shade = np.array((0.034, 0.021, 0.012)) * rs.uniform(0.6, 1.6)
            base = np.floor(x).astype(int)
            for dx in range(-3, 4):
                px = base + dx
                cover = np.clip(width / 2 + 0.5 - np.abs(px + 0.5 - x), 0, 1) * live
                keep = (px >= 1) & (px < wide - 1) & (cover > 0)
                r, c, a = rows[keep], left + px[keep], cover[keep]
                colour[r, c] = colour[r, c] * (1 - a[:, None]) + shade * a[:, None]
                alpha[r, c] = alpha[r, c] + a * (1 - alpha[r, c])
    # darker towards the roots, where the hairs shade one another
    colour *= (0.62 + 0.38 * np.clip(t / 0.35, 0, 1))[:, None, None]
    image = bpy.data.images.new("Player_Strands_BaseColor", ACROSS, ATLAS, alpha=True)
    rgba = np.zeros((ATLAS, ACROSS, 4), np.float32)
    rgba[..., :3] = (np.clip(colour, 0, 1) ** (1 / 2.2))[::-1]          # Blender's rows run from the bottom
    rgba[..., 3] = np.clip(alpha * 1.15, 0, 1)[::-1]
    image.pixels.foreach_set(rgba.ravel())
    save_image(image, os.path.join(TEXTURES, "Player_Strands_BaseColor.png"))
    return image


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


class Cards:
    def __init__(self):
        self.points, self.normals, self.faces, self.uvs = [], [], [], []

    def add(self, line, ups, widths, strip, roll=0.0):
        """A strip along `line`, lying flat to `ups` (turned by `roll`), `widths` wide at each point."""
        first = len(self.points)
        n = len(line)
        u0, u1 = (strip + 0.03) / STRIPS, (strip + 0.97) / STRIPS
        for k in range(n):
            heading = unit(line[min(k + 1, n - 1)] - line[max(k - 1, 0)])
            up = unit(ups[k] - heading * np.dot(ups[k], heading))
            side = unit(np.cross(heading, up))
            side = side * math.cos(roll) + up * math.sin(roll)
            for sign, u in ((-0.5, u0), (0.5, u1)):
                self.points.append(line[k] + side * widths[k] * sign)
                self.normals.append(unit(ups[k] + side * sign * 0.5))        # rounded, like a lock
                self.uvs.append((u, 1.0 - k / (n - 1)))
        for k in range(n - 1):
            a = first + 2 * k
            self.faces.append((a, a + 1, a + 3, a + 2))

    def make(self, name, image):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([tuple(p) for p in self.points], [], self.faces)
        layer = mesh.uv_layers.new(name="UVMap")
        for poly in mesh.polygons:
            poly.use_smooth = True
            for li in poly.loop_indices:
                layer.data[li].uv = self.uvs[mesh.loops[li].vertex_index]
        mesh.normals_split_custom_set_from_vertices([tuple(n) for n in self.normals])
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        p = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
        p.inputs["Roughness"].default_value = 0.55          # combed back with a little product: a soft sheen
        p.inputs["Metallic"].default_value = 0.0
        p.inputs["Specular IOR Level"].default_value = 0.30
        tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = image
        mat.node_tree.links.new(tex.outputs["Color"], p.inputs["Base Color"])
        mat.node_tree.links.new(tex.outputs["Alpha"], p.inputs["Alpha"])     # a cut-out (the exporter writes its cutoff)
        mesh.materials.append(mat)
        obj = bpy.data.objects.new(name, mesh)
        GAME.objects.link(obj)
        return obj


def resample(line, count):
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    at = np.linspace(0, d[-1], count)
    return np.stack([np.interp(at, d, line[:, i]) for i in range(3)], axis=1)


cards = Cards()
skull = V(0, 0.012, 1.712)


def pick_strip(grey):
    return int(rs.randint(4, 8) if rs.rand() < grey else rs.randint(0, 4))


# the hairline's height by azimuth (degrees from the front)
HAIRLINE = ([0, 12, 24, 36, 48, 60, 72, 86, 100, 112, 118], [1.760, 1.762, 1.767, 1.779, 1.770, 1.735, 1.716, 1.708, 1.708, 1.692, 1.680])


def at_hairline(p):
    """Whether a card that starts at `p` shows its root end on the skin."""
    theta = abs(math.degrees(math.atan2(p[0], -(p[1] - 0.012))))
    return theta < 118 and p[2] - float(np.interp(theta, *HAIRLINE)) < 0.015


# ---- the hair: two or three cards along each lock, spread, lifted and turned a little differently
for line, width, layer, theta in GUIDES:
    line = resample(line, 9)
    ups = [unit(p - skull) for p in line]
    temple = 48 < abs(theta) < 95 and line[0][2] < 1.735
    for k in range(3 if layer == 2 else 2):
        across = unit(np.cross(line[-1] - line[0], ups[0]))
        shift, lift = rs.uniform(-0.6, 0.6) * width, rs.uniform(-0.0003, 0.0005) * (1 + 0.2 * k)
        moved = np.array([line[i] + across * shift * (1 - 0.4 * i / 8) + ups[i] * lift * math.sin(i / 8 * 2.4) for i in range(9)])
        wide = width * rs.uniform(0.95, 1.30)
        strip, root = pick_strip(0.10 if temple else 0.02), (0.75, 0.95)
        if at_hairline(moved[0]):
            strip, root = SOFT[k % 2], (0.55, 0.85)
        cards.add(moved, ups, [wide * w for w in root + (1.0, 1.0, 0.95, 0.85, 0.70, 0.50, 0.30)], strip, rs.uniform(-0.07, 0.07))
# the hairline: short fine hairs, so the edge is soft
for i in range(260):
    theta = rs.uniform(-118, 118)
    z = float(np.interp(abs(theta), *HAIRLINE))
    a = math.radians(theta)
    from_ = V(math.sin(a) * 0.14, 0.012 - math.cos(a) * 0.14, z + rs.uniform(-0.001, 0.006))
    root = head.surface(from_, V(0, 0.012, from_[2]) - from_)
    if root is None:
        continue
    up = unit(root - skull)
    way = V(0.05 * np.sign(root[0]), 1.0, 0.08) if abs(theta) < 50 else V(0.0, 0.8, -0.45)
    way = unit(way - up * np.dot(way, up))
    length = rs.uniform(0.010, 0.018)
    line = np.array([root + up * 0.0004, root + way * length * 0.5 + up * 0.0011, root + way * length + up * 0.0010])
    cards.add(line, [up] * 3, [0.0040, 0.0036, 0.0022], SOFT[i % 2], rs.uniform(-0.2, 0.2))


# ---- the beard: short hairs scattered over its base
def scatter(obj, count, field):
    """Points and normals spread evenly (by area) over the outward faces of `obj` that stand clear of the head."""
    mesh = obj.data
    centres = np.array([p.center[:] for p in mesh.polygons])
    normals = np.array([p.normal[:] for p in mesh.polygons])
    areas = np.array([p.area for p in mesh.polygons])
    clear = np.array([field.sample(c) > 0.0004 for c in centres])
    chance = areas * clear
    picked = rs.choice(len(areas), size=count, p=chance / chance.sum())
    return centres[picked], normals[picked]


for p, n in (zip(*scatter(low["Beard"], 2300, head)) if "Beard" in low else ()):
    x, z = p[0], p[2]
    tache = z > 1.628 and abs(x) < 0.030 and p[1] < -0.075
    chin = abs(x) < 0.030 and z < 1.603
    if tache:
        way = V(math.copysign(1.0, x), 0.15, -0.55)
        length = rs.uniform(0.0065, 0.0095)
    else:
        way = V(x * 2.0, -0.10, -1.0)
        length = rs.uniform(0.0065, 0.0105) if chin else rs.uniform(0.0038, 0.0068)
    way = unit(way - n * np.dot(way, n) + V(*rs.uniform(-0.3, 0.3, 3)))
    line = np.array([p - n * 0.0004, p + way * length * 0.5 + n * 0.0016, p + way * length + n * 0.0022])
    if tache:
        line[2][2] = max(line[2][2], 1.6285)          # clear of the lips
    cards.add(line, [n] * 3, [0.0030, 0.0027, 0.0013], pick_strip(0.80 if chin else 0.32), rs.uniform(-0.5, 0.5))

# ---- the crown, the back and the nape: short locks over the whole cap, so none of it shows bare
for p, n in zip(*scatter(low["Hair"], 900, head)):
    n = unit(p - skull)
    back = min(max((p[1] + 0.02) / 0.08, 0.0), 1.0)
    way = V(0.08 * np.sign(p[0]), 1.0, 0.05 - 1.5 * back)
    if abs(p[0]) > 0.055:
        way = V(0.0, 0.7, -0.75)
    way = unit(way - n * np.dot(way, n) + V(*rs.uniform(-0.10, 0.10, 3)))
    length = rs.uniform(0.022, 0.036)
    line = np.array([p - way * length * 0.35 + n * 0.0002, p + way * length * 0.15 + n * 0.0009, p + way * length * 0.65 + n * 0.0006])
    temple = abs(p[0]) > 0.055 and p[1] < 0.012 and p[2] < 1.735
    strip, root = pick_strip(0.06 if temple else 0.02), 0.0068
    if at_hairline(line[0]):                       # these reach forward to the hairline: their square ends drew a zigzag
        strip, root = SOFT[int(rs.randint(2))], 0.0048
    cards.add(line, [n] * 3, [root, 0.0072, 0.0030], strip, rs.uniform(-0.08, 0.08))

# ---- the brows: many fine hairs lying out along the ridge, thick near the nose, thinning to the tail
for side in (1.0, -1.0):
    for i in range(120):
        u = (i + rs.rand()) / 120
        x = 0.0095 + 0.0455 * u
        spread = 0.0031 * (1 - 0.65 * u)
        z = 1.7078 + 0.0034 * math.sin(min(u * 1.35, 1.0) * math.pi * 0.72) + rs.uniform(-spread, spread)
        root = head.surface(V(x * side, -0.2, z), V(0, 1, 0))
        if root is None:
            continue
        n = unit(root - V(0, 0.0, 1.700))
        way = V(side, 0.15, 1.05 - 1.35 * min(u * 1.8, 1.0) + rs.uniform(-0.25, 0.25))
        way = unit(way - n * np.dot(way, n))
        length = rs.uniform(0.0050, 0.0085) * (1.0 - 0.25 * u)
        line = np.array([root + n * 0.0002, root + way * length * 0.5 + n * 0.0009, root + way * length + n * 0.0008])
        cards.add(line, [n] * 3, [0.0008, 0.0007, 0.0003], pick_strip(0.08), rs.uniform(-0.5, 0.5))

# ---- the lashes: short hairs from the edges of the lids (the opening's shape as in eye_opening), curling away
for side, name in ((1.0, "eyeL"), (-1.0, "eyeR")):
    centre = V(*J["eyeL"]) * V(side, 1, 1)
    for upper, count in ((True, 42),):        # (the lower lashes are too fine to draw as cards: they read as dots)
        for i in range(count):
            h = -40.0 + 112.0 * (i + rs.rand()) / count                 # degrees, positive towards the temple
            u = h / 78.0
            if upper:
                v = 20.0 * max(1 - u * u, 0) ** 0.62 * (1 - 0.20 * u) + 3.5 * u
            else:
                v = -22.0 * max(1 - u * u, 0) ** 0.70 * (1 + 0.14 * u) + 3.5 * u
            a, b = math.radians(h), math.radians(v)
            out = V(math.sin(a) * math.cos(b) * side, -math.cos(a) * math.cos(b), math.sin(b))
            root = centre + out * 0.0132
            lift = V(0, 0, 1.0 if upper else -1.0)
            way = unit(out + V(0.25 * u * side, 0, -0.15 if upper else -0.35))
            length = rs.uniform(0.0050, 0.0068) * (0.75 + 0.35 * max(u, 0)) if upper else rs.uniform(0.0022, 0.0034)
            line = np.array([root, root + way * length * 0.55, root + way * length * 0.92 + lift * length * 0.30])
            ups = [unit(lift - out * 0.2)] * 3
            cards.add(line, ups, [0.0009, 0.0007, 0.0003], int(rs.randint(0, 4)), rs.uniform(-0.2, 0.2))

low["Strands"] = cards.make("Player_Strands", strand_atlas())
print(f"PLAYER strands: {len(cards.faces)} card faces")
