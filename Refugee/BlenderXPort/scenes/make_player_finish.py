# Run by make_player_character.py (exec'd in its namespace once the sculpts exist): previews, game meshes, bakes, rig, save.

PREVIEW_COLOURS = {
    "Head": (0.32, 0.17, 0.11), "Hand_L": (0.32, 0.17, 0.11), "Hand_R": (0.32, 0.17, 0.11), "Hair": (0.07, 0.062, 0.056),
    "Beard": (0.08, 0.07, 0.063), "Jacket": (0.13, 0.06, 0.03), "Shirt": (0.03, 0.03, 0.032), "Pants": (0.035, 0.037, 0.04),
    "Belt": (0.03, 0.02, 0.015), "Boots": (0.04, 0.035, 0.03), "Metal": (0.3, 0.3, 0.3), "Eye": (0.6, 0.6, 0.6),
}


def plain_material(name, colour, rough=0.6, metal=0.0):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    p = next(n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    p.inputs["Base Color"].default_value = (*colour, 1.0)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    return m


def use_gpu():
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = "HIP"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == "HIP"
        scene.cycles.device = "GPU"
    except Exception as error:  # no GPU: the CPU does it
        print("PLAYER no GPU:", error)
        scene.cycles.device = "CPU"


def preview(objects, folder, tag):
    """Renders the objects from the front, three-quarter and close on the face."""
    scene.render.engine = "CYCLES"
    use_gpu()
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = 900, 900
    scene.view_settings.view_transform = "AgX"
    world = bpy.data.worlds.new("Preview")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.05, 0.055, 0.06, 1)
    scene.world = world
    made = []

    def light(name, kind, loc, energy, size=1.0, colour=(1, 1, 1)):
        data = bpy.data.lights.new(name, kind)
        data.energy = energy
        data.color = colour
        if kind == "AREA":
            data.size = size
        obj = bpy.data.objects.new(name, data)
        obj.location = loc
        obj.rotation_euler = (Vector((0, 0, 1.5)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(obj)
        made.append(obj)

    light("Key", "AREA", (-1.4, -2.0, 2.4), 130, 1.5, (1.0, 0.92, 0.82))
    light("Fill", "AREA", (1.8, -1.6, 1.4), 35, 2.0, (0.8, 0.88, 1.0))
    light("Rim", "AREA", (0.8, 1.8, 2.2), 110, 1.0)
    cam_data = bpy.data.cameras.new("PreviewCam")
    cam = bpy.data.objects.new("PreviewCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    made.append(cam)
    hidden = [o for o in scene.objects if o.type == "MESH" and o not in objects]
    for o in hidden:
        o.hide_render = True
    shots = [("front", (0, -4.6, 1.0), (0, 0, 0.93), 50), ("face", (-0.30, -0.55, 1.70), (0, -0.02, 1.68), 85),
             ("face_front", (0, -0.75, 1.69), (0, 0, 1.68), 85),
             ("face_side", (0.55, -0.18, 1.70), (0, 0.0, 1.69), 85), ("profile", (0.80, 0.0, 1.69), (0, 0.0, 1.69), 85), ("hand", (0.95, -0.55, 1.10), (0.62, 0.0, 1.02), 70),
             ("three_quarter", (-2.2, -3.4, 1.35), (0, 0, 1.0), 60)]
    only = os.environ.get("PLAYER_SHOTS")
    for label, eye, target, lens in shots:
        if only and label not in only.split(","):
            continue
        cam.location = eye
        cam.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
        cam_data.lens = lens
        cam_data.clip_start = 0.01
        scene.render.filepath = os.path.join(folder, f"{tag}_{label}.png")
        bpy.ops.render.render(write_still=True)
    for o in hidden:
        o.hide_render = False
    for o in made:
        bpy.data.objects.remove(o, do_unlink=True)


for key, obj in hi.items():
    base = key.split("_")[0] if key.startswith("Hand") else key
    obj.data.materials.clear()
    obj.data.materials.append(plain_material(f"Preview_{key}", PREVIEW_COLOURS.get(key, (0.5, 0.5, 0.5)),
                                             0.35 if key == "Metal" else 0.6, 1.0 if key == "Metal" else 0.0))
for e in eyes:
    e.data.materials.append(plain_material("Preview_Eye", PREVIEW_COLOURS["Eye"], 0.2))

if PREVIEW:
    os.makedirs(PREVIEW, exist_ok=True)
    preview(list(hi.values()) + eyes, PREVIEW, "sculpt")

if os.environ.get("PLAYER_STOP") == "sculpt":
    raise SystemExit(0)


# ====================================================================== game meshes
TARGETS = {"Head": 26000, "Hair": 3000, "Beard": 11000, "Hand_L": 7000, "Hand_R": 7000, "Jacket": 56000, "Shirt": 4000,
           "Pants": 14000, "Belt": 1500, "Boots": 8000, "Metal": 2500}
TEXTURE_SIZE = {"Head": 4096, "Hair": 1024, "Beard": 1024, "Hand_L": 1024, "Hand_R": 1024, "Jacket": 4096, "Shirt": 1024,
                "Pants": 2048, "Belt": 512, "Boots": 1024}


def select_only(*objs, active=None):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or objs[-1]


def game_mesh(key, hd):
    tris = sum(len(p.vertices) - 2 for p in hd.data.polygons)
    obj = bpy.data.objects.new(f"Player_{key}", hd.data.copy())
    GAME.objects.link(obj)
    mod = obj.modifiers.new("Decimate", "DECIMATE")
    mod.ratio = min(1.0, TARGETS[key] / max(tris, 1))
    mod.use_collapse_triangulate = True
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph))
    obj.modifiers.clear()
    old = obj.data
    obj.data = mesh
    bpy.data.meshes.remove(old)
    mesh.name = f"Player_{key}"
    for poly in mesh.polygons:
        poly.use_smooth = True
    return obj


def unwrap(obj):
    select_only(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(62), island_margin=0.003, area_weight=0.0, correct_aspect=True,
                             scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")


# ====================================================================== procedural surfaces (baked from the sculpts)
class Nodes:
    def __init__(self, name):
        self.mat = bpy.data.materials.new(name)
        self.mat.use_nodes = True
        self.t = self.mat.node_tree
        self.t.nodes.clear()
        self.out = self.n("ShaderNodeOutputMaterial")
        tc = self.n("ShaderNodeTexCoord")
        self.co = tc.outputs["Object"]
        sep = self.n("ShaderNodeSeparateXYZ", Vector=self.co)
        ax = self.math("ABSOLUTE", sep.outputs[0])
        self.sym = self.n("ShaderNodeCombineXYZ", X=ax, Y=sep.outputs[1], Z=sep.outputs[2]).outputs[0]   # mirrored |x|
        self.x, self.y, self.z = sep.outputs[0], sep.outputs[1], sep.outputs[2]
        geo = self.n("ShaderNodeNewGeometry")
        self.pointiness = geo.outputs["Pointiness"]

    def n(self, kind, **inputs):
        node = self.t.nodes.new(kind)
        for key, value in inputs.items():
            if key.startswith("_"):
                setattr(node, key[1:], value)
                continue
            socket = node.inputs[key] if not isinstance(key, int) else node.inputs[key]
            self.set(socket, value)
        return node

    def set(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.t.links.new(value, socket)
        elif isinstance(value, (tuple, list)) and len(value) == 3 and socket.type == "RGBA":
            socket.default_value = (*value, 1.0)
        else:
            socket.default_value = value

    def math(self, op, a, b=0.0, clamp=False):
        node = self.t.nodes.new("ShaderNodeMath")
        node.operation = op
        node.use_clamp = clamp
        self.set(node.inputs[0], a)
        self.set(node.inputs[1], b)
        return node.outputs[0]

    def vmath(self, op, a, b=(0, 0, 0)):
        node = self.t.nodes.new("ShaderNodeVectorMath")
        node.operation = op
        self.set(node.inputs[0], a)
        if isinstance(b, bpy.types.NodeSocket):
            self.t.links.new(b, node.inputs[1])
        else:
            node.inputs[1].default_value = b
        return node.outputs["Value" if op in ("LENGTH", "DOT_PRODUCT", "DISTANCE") else "Vector"]

    def ramp(self, value, lo, hi):
        node = self.t.nodes.new("ShaderNodeMapRange")
        self.set(node.inputs["Value"], value)
        node.inputs["From Min"].default_value = lo
        node.inputs["From Max"].default_value = hi
        node.interpolation_type = "SMOOTHSTEP"
        return node.outputs["Result"]

    def noise(self, scale, detail=4.0, rough=0.5, stretch=(1, 1, 1), vector=None):
        vec = self.vmath("MULTIPLY", vector or self.co, stretch)
        node = self.n("ShaderNodeTexNoise", Vector=vec, Scale=scale, Detail=detail, Roughness=rough)
        return node.outputs["Fac"]

    def voronoi_edge(self, scale):
        node = self.n("ShaderNodeTexVoronoi", Vector=self.co, Scale=scale, _feature="DISTANCE_TO_EDGE")
        return node.outputs["Distance"]

    def ellipsoid(self, centre, radii, soft=0.35, mirrored=True):
        """1 inside the ellipsoid, fading to 0 over `soft` of its size."""
        p = self.vmath("SUBTRACT", self.sym if mirrored else self.co, centre)
        q = self.vmath("DIVIDE", p, radii)
        return self.ramp(self.vmath("LENGTH", q), 1.0, 1.0 - soft)

    def mix(self, factor, a, b):
        node = self.t.nodes.new("ShaderNodeMix")
        node.data_type = "RGBA"
        self.set(node.inputs[0], factor)
        self.set(node.inputs[6], a)
        self.set(node.inputs[7], b)
        return node.outputs[2]

    def mixf(self, factor, a, b):
        node = self.t.nodes.new("ShaderNodeMix")
        node.data_type = "FLOAT"
        self.set(node.inputs[0], factor)
        self.set(node.inputs[2], a)
        self.set(node.inputs[3], b)
        return node.outputs[0]

    def finish(self, colour, rough, height, bump_distance=0.0005, metal=None):
        bump = self.n("ShaderNodeBump", Height=height, Distance=bump_distance, Strength=1.0)
        self.bsdf = self.n("ShaderNodeBsdfPrincipled", **{"Base Color": colour, "Roughness": rough, "Normal": bump.outputs[0]})
        self.emit_colour = self.n("ShaderNodeEmission", Color=colour, Strength=1.0)
        rgb = self.n("ShaderNodeCombineColor", Red=rough, Green=rough, Blue=rough)
        self.emit_rough = self.n("ShaderNodeEmission", Color=rgb.outputs[0], Strength=1.0)
        if metal is not None:
            grey = self.n("ShaderNodeCombineColor", Red=metal, Green=metal, Blue=metal)
            self.emit_metal = self.n("ShaderNodeEmission", Color=grey.outputs[0], Strength=1.0)
        self.show(self.bsdf.outputs[0])
        return self.mat

    def show(self, socket):
        for link in list(self.out.inputs["Surface"].links):
            self.t.links.remove(link)
        self.t.links.new(socket, self.out.inputs["Surface"])


def add(nb, a, b):
    return nb.math("ADD", a, b)


def mul(nb, a, b):
    return nb.math("MULTIPLY", a, b)


# The pore-scale detail: the CC0 set in BlenderXPort/scenes/skin (see its LICENSE.txt), laid over the head from three sides.
SKIN_SET = os.path.join(ROOT, "BlenderXPort", "scenes", "skin")
SKIN_TILE = 0.170                       # metres the 1K tile covers: finer, and its pores average away on screen


def skin_detail(nb, name, data=True):
    image = bpy.data.images.load(os.path.join(SKIN_SET, name), check_existing=True)
    if data:
        image.colorspace_settings.name = "Non-Color"
    node = nb.n("ShaderNodeTexImage", Vector=nb.vmath("MULTIPLY", nb.co, (1 / SKIN_TILE,) * 3))
    node.image = image
    node.projection = "BOX"
    node.projection_blend = 0.35
    return node.outputs["Color"]


def skin_material(base_thinness=0.04):
    nb = Nodes("Bake_Skin")
    mottle = nb.noise(28.0, 6.0, 0.6)
    fine = nb.noise(160.0, 3.0)
    # one even, weathered tan: the zones below are slight shifts of it (strong ones read as flushed and patchy)
    colour = nb.mix(nb.ramp(mottle, 0.35, 0.68), (0.240, 0.142, 0.095), (0.262, 0.156, 0.104))
    colour = nb.mix(mul(nb, nb.ramp(fine, 0.3, 0.75), 0.10), colour, (0.240, 0.138, 0.092))

    def tint_zone(zone, shade, amount):
        return nb.mix(mul(nb, zone, amount), colour, shade)

    # the face's three bands: a yellower forehead, a redder middle, a greyer jaw
    colour = tint_zone(nb.ellipsoid((0, -0.080, 1.748), (0.075, 0.060, 0.045), 0.7), (0.265, 0.170, 0.103), 0.12)
    red = add(nb, add(nb, nb.ellipsoid((0, -0.108, 1.656), (0.018, 0.020, 0.022), 0.6),
                      nb.ellipsoid((0.043, -0.076, 1.660), (0.028, 0.028, 0.022), 0.8)),
              nb.ellipsoid((0.086, 0.008, 1.680), (0.014, 0.024, 0.036), 0.6))
    broken = nb.ramp(nb.noise(330.0, 4.0, 0.7), 0.42, 0.66)                                     # blotches and fine veins
    colour = tint_zone(mul(nb, red, add(nb, 0.35, mul(nb, broken, 0.55))), (0.262, 0.122, 0.090), 0.18)
    colour = tint_zone(nb.ellipsoid((0, -0.072, 1.612), (0.065, 0.055, 0.035), 0.6), (0.172, 0.122, 0.098), 0.22)
    # round the eyes: the lids pinker, the sockets and the bags darker and bluer
    socket = nb.ellipsoid((0.030, -0.080, 1.690), (0.022, 0.024, 0.017), 0.8)
    colour = tint_zone(socket, (0.178, 0.100, 0.078), 0.25)
    colour = tint_zone(nb.ellipsoid((0.031, -0.082, 1.6795), (0.016, 0.014, 0.0055), 0.7), (0.165, 0.095, 0.085), 0.22)
    colour = tint_zone(nb.ellipsoid((0.0322, -0.086, 1.6965), (0.015, 0.012, 0.005), 0.6), (0.250, 0.128, 0.090), 0.15)
    # the lips: their own colour, creased from top to bottom, darker where they meet
    lips = nb.ellipsoid((0, -0.092, 1.6220), (0.0290, 0.020, 0.0128), 0.30)        # both lips, down to the lower one's underside
    crease = nb.ramp(nb.noise(700.0, 2.0, stretch=(1.0, 0.25, 0.12)), 0.40, 0.66)
    lip_colour = nb.mix(crease, (0.222, 0.100, 0.083), (0.165, 0.070, 0.060))
    colour = nb.mix(mul(nb, lips, 0.80), colour, lip_colour)
    seam = nb.ellipsoid((0, -0.094, 1.6231), (0.0262, 0.020, 0.0016), 0.7)
    colour = tint_zone(seam, (0.070, 0.022, 0.020), 0.85)
    # stubble: where the beard grows thin, each hair a dot, some of them grey
    stubble_zone = nb.math("MULTIPLY", nb.ellipsoid((0, -0.045, 1.600), (0.085, 0.080, 0.060), 0.4),
                           nb.ramp(nb.z, 1.668, 1.644))
    stubble_zone = nb.math("MAXIMUM", stubble_zone, nb.ellipsoid((0.070, -0.016, 1.668), (0.016, 0.024, 0.050), 0.5))
    stubble_zone = mul(nb, stubble_zone, nb.math("SUBTRACT", 1.0, lips))
    speck = nb.ramp(nb.noise(1400.0, 1.0), 0.50, 0.66)
    colour = tint_zone(mul(nb, stubble_zone, add(nb, 0.22, mul(nb, speck, 0.30))), (0.105, 0.088, 0.082), 1.0)
    # the brows' roots: a thin shade broken into hairs (the hairs themselves are strand cards)
    brows = add(nb, nb.ellipsoid((0.0235, -0.092, 1.7098), (0.016, 0.030, 0.0052), 0.7), nb.ellipsoid((0.0420, -0.086, 1.7108), (0.017, 0.030, 0.0042), 0.7))
    brows = nb.math("MINIMUM", brows, 1.0)
    lean = nb.n("ShaderNodeCombineXYZ", X=nb.math("SUBTRACT", nb.math("ABSOLUTE", nb.x), mul(nb, nb.z, 0.9)), Y=nb.y, Z=nb.z).outputs[0]
    brow_hairs = nb.ramp(nb.noise(1500.0, 1.0, stretch=(1.0, 1.0, 0.16), vector=lean), 0.44, 0.60)
    colour = tint_zone(mul(nb, brows, add(nb, 0.30, mul(nb, brow_hairs, 0.68))), (0.034, 0.023, 0.016), 1.0)
    # the lash line: a dark rim at the edge of the lids, and the wet pink of the inner corner
    eye = nb.vmath("LENGTH", nb.vmath("SUBTRACT", nb.sym, tuple(J["eyeL"])))
    front = nb.ramp(nb.y, -0.076, -0.080)
    rim = mul(nb, mul(nb, nb.ramp(eye, 0.0142, 0.0128), front), add(nb, 0.35, mul(nb, nb.ramp(nb.z, 1.690, 1.694), 0.55)))
    colour = tint_zone(rim, (0.075, 0.032, 0.026), 0.85)
    colour = tint_zone(nb.ellipsoid((0.0188, -0.0792, 1.6914), (0.0030, 0.0045, 0.0026), 0.5), (0.34, 0.085, 0.080), 0.85)
    # a few moles, each its own
    for centre, size in (((0.041, -0.079, 1.652), 0.0016), ((-0.052, -0.066, 1.683), 0.0011), ((0.058, -0.040, 1.628), 0.0013), ((-0.033, -0.083, 1.634), 0.0009)):
        mole = nb.ellipsoid(centre, (size, 0.012, size), 0.5, mirrored=False)
        colour = tint_zone(mole, (0.115, 0.052, 0.034), 0.75)
    # ridges catch a little more colour, folds hold shadow and blood
    folds = nb.ramp(nb.pointiness, 0.497, 0.455)
    colour = nb.mix(mul(nb, folds, 0.22), colour, nb.vmath("MULTIPLY", colour, (0.70, 0.52, 0.48)))
    # the set's colour variation around its own average, and its pores as cavities a little darker and redder
    tint = nb.vmath("DIVIDE", skin_detail(nb, "skin_0001_color_1k.jpg", False), (0.637, 0.296, 0.188))
    colour = nb.mix(0.30, colour, nb.vmath("MULTIPLY", colour, tint))
    cavity = skin_detail(nb, "skin_0001_ao_1k.jpg")
    pit = nb.ramp(cavity, 0.96, 0.72)
    colour = nb.mix(mul(nb, pit, 0.28), colour, nb.vmath("MULTIPLY", colour, (0.72, 0.55, 0.50)))
    # sun spots and uneven colour of a man in his forties
    spots = nb.ramp(nb.noise(210.0, 2.0, 0.5), 0.66, 0.76)
    colour = nb.mix(mul(nb, spots, 0.06), colour, (0.16, 0.085, 0.052))
    # matte skin: the nose and forehead oilier, the lids and lips wetter, stubble rougher
    oily = add(nb, nb.ellipsoid((0, -0.105, 1.662), (0.024, 0.032, 0.034), 0.7), nb.ellipsoid((0, -0.090, 1.742), (0.045, 0.040, 0.032), 0.8))
    rough = add(nb, 0.62, mul(nb, oily, -0.08))
    rough = add(nb, rough, mul(nb, socket, -0.05))
    rough = add(nb, rough, mul(nb, lips, -0.10))          # soft, not glossy: a wet lip reads as plastic
    rough = add(nb, rough, mul(nb, stubble_zone, 0.08))
    rough = add(nb, rough, mul(nb, nb.math("SUBTRACT", mottle, 0.5), 0.06))
    grain = nb.math("DIVIDE", skin_detail(nb, "skin_0001_roughness_1k.jpg"), 0.392)
    rough = nb.math("MINIMUM", mul(nb, rough, grain), 0.92)
    wrinkle = nb.noise(70.0, 3.0, 0.6, stretch=(1.0, 1.0, 3.0))
    height = add(nb, mul(nb, cavity, 1.1), mul(nb, skin_detail(nb, "skin_0001_height_1k.png"), 0.8))
    height = add(nb, height, mul(nb, wrinkle, 0.35))
    height = add(nb, height, mul(nb, mul(nb, lips, crease), -0.9))
    height = add(nb, height, mul(nb, nb.ramp(nb.noise(420.0, 2.0), 0.35, 0.65), 0.22))
    mat = nb.finish(colour, rough, height, 0.00065)
    # how thin the flesh is (for light shining through): the ears, the wings of the nose, the lips
    ear = nb.ellipsoid((0.0815, 0.012, 1.680), (0.012, 0.024, 0.034), 0.45)
    nose = nb.ellipsoid((0.010, -0.104, 1.650), (0.012, 0.012, 0.010), 0.6)
    thin = add(nb, base_thinness, add(nb, mul(nb, ear, 0.95), add(nb, mul(nb, nose, 0.45), mul(nb, lips, 0.15))))
    thin = nb.math("MINIMUM", thin, 1.0)
    grey = nb.n("ShaderNodeCombineColor", Red=thin, Green=thin, Blue=thin)
    nb.emit_thin = nb.n("ShaderNodeEmission", Color=grey.outputs[0], Strength=1.0)
    nb.show(nb.bsdf.outputs[0])
    return nb, mat


def leather_material():
    """The jacket: matte, waxed brown leather that has been worn for years, with its stitching, zips, knit cuffs and
    lining. Where each of those lies comes from the sculpt's vertex attributes (jacket_detail.py); the stitches and zip teeth
    are drawn here, at the texture's resolution."""
    nb = Nodes("Bake_Leather")

    def attr(name):
        return nb.n("ShaderNodeAttribute", _attribute_name=name).outputs["Fac"]

    def below(value, edge, soft):
        return nb.ramp(value, edge + soft, edge - soft)          # 1 where value < edge

    def inv(value):
        return nb.math("SUBTRACT", 1.0, value)

    def dashes(s, period, duty):
        phase = nb.math("FRACT", nb.math("DIVIDE", s, period))
        return mul(nb, nb.ramp(phase, 0.0, 0.10), nb.ramp(phase, duty, duty - 0.10))

    knit, lining, worn = attr("j_knit"), attr("j_lining"), attr("j_wear")
    seam_d, seam_s = attr("j_seam_d"), attr("j_seam_s")
    edge_d, edge_s = attr("j_edge_d"), attr("j_edge_s")
    zip_d, zip_s = attr("j_zip_d"), attr("j_zip_s")

    # ---------------- the hide
    mottle = nb.noise(11.0, 6.0, 0.64)
    patches = nb.noise(31.0, 5.0, 0.6)
    speckle = nb.noise(260.0, 3.0, 0.6)
    grain = nb.ramp(nb.voronoi_edge(640.0), 0.0, 0.16)                      # the pebbled grain, ~1.5 mm
    creases = nb.ramp(nb.voronoi_edge(105.0), 0.0, 0.055)                   # the network of fine creases
    crease_mask = nb.ramp(nb.noise(24.0, 3.0), 0.42, 0.62)
    cracks = mul(nb, inv(creases), crease_mask)
    crumple = nb.noise(55.0, 4.0, 0.55)
    scratch = mul(nb, nb.ramp(nb.noise(70.0, 2.0, 0.5, stretch=(1.0, 1.0, 5.5)), 0.66, 0.74), nb.ramp(nb.noise(9.0, 3.0), 0.48, 0.64))
    convex = nb.ramp(nb.pointiness, 0.495, 0.535)
    concave = nb.ramp(nb.pointiness, 0.488, 0.445)

    colour = nb.mix(nb.ramp(mottle, 0.36, 0.68), (0.0205, 0.0100, 0.0054), (0.062, 0.0305, 0.0150))
    rubbed = nb.ramp(patches, 0.54, 0.74)
    colour = nb.mix(mul(nb, rubbed, 0.55), colour, (0.092, 0.048, 0.024))
    edge_wear = nb.math("MINIMUM", mul(nb, add(nb, mul(nb, worn, 0.68), mul(nb, convex, 0.5)), nb.ramp(nb.noise(75.0, 4.0, 0.65), 0.34, 0.68)), 1.0)
    colour = nb.mix(edge_wear, colour, (0.150, 0.083, 0.042))
    colour = nb.mix(mul(nb, scratch, 0.55), colour, (0.165, 0.098, 0.054))
    colour = nb.mix(mul(nb, concave, 0.65), colour, (0.0100, 0.0052, 0.0030))
    colour = nb.mix(mul(nb, cracks, 0.38), colour, (0.012, 0.0060, 0.0035))
    colour = nb.mix(mul(nb, inv(grain), 0.28), colour, (0.014, 0.0070, 0.0040))
    colour = nb.mix(mul(nb, nb.ramp(speckle, 0.58, 0.72), 0.35), colour, (0.012, 0.0065, 0.0040))

    rough = add(nb, 0.76, mul(nb, nb.math("SUBTRACT", mottle, 0.5), 0.14))
    rough = add(nb, rough, mul(nb, rubbed, -0.08))
    rough = add(nb, rough, mul(nb, edge_wear, -0.07))
    rough = add(nb, rough, add(nb, mul(nb, concave, 0.08), mul(nb, inv(grain), 0.09)))
    rough = add(nb, rough, mul(nb, nb.math("SUBTRACT", speckle, 0.5), 0.10))
    rough = nb.math("MINIMUM", nb.math("MAXIMUM", rough, 0.60), 0.93)

    height = add(nb, mul(nb, grain, 0.28), mul(nb, creases, mul(nb, crease_mask, 0.42)))
    height = add(nb, height, add(nb, mul(nb, crumple, 0.55), mul(nb, nb.noise(1300.0, 2.0), 0.10)))
    height = add(nb, height, mul(nb, scratch, -0.18))

    # ---------------- seams and stitching
    leather = mul(nb, inv(knit), inv(lining))
    seam_line = mul(nb, below(seam_d, 0.0013, 0.0007), leather)
    colour = nb.mix(mul(nb, seam_line, 0.85), colour, (0.0045, 0.0025, 0.0015))
    height = add(nb, height, mul(nb, seam_line, -0.7))
    halo = mul(nb, below(seam_d, 0.0085, 0.0035), leather)                    # seams rub paler either side
    colour = nb.mix(mul(nb, halo, mul(nb, nb.ramp(nb.noise(120.0, 3.0), 0.45, 0.65), 0.22)), colour, (0.125, 0.070, 0.036))

    def row(distance, along, at):
        line = below(nb.math("ABSOLUTE", nb.math("SUBTRACT", distance, at)), 0.00066, 0.00022)
        groove = below(nb.math("ABSOLUTE", nb.math("SUBTRACT", distance, at)), 0.0012, 0.0004)
        return mul(nb, line, dashes(along, 0.0044, 0.78)), groove

    stitch_a, groove_a = row(seam_d, seam_s, 0.0044)
    stitch_b, groove_b = row(edge_d, edge_s, 0.0)
    stitch = mul(nb, nb.math("MAXIMUM", stitch_a, stitch_b), leather)
    groove = mul(nb, nb.math("MAXIMUM", groove_a, groove_b), leather)
    colour = nb.mix(mul(nb, groove, 0.45), colour, (0.009, 0.0048, 0.0028))
    thread = nb.mix(nb.ramp(nb.noise(900.0, 2.0), 0.4, 0.6), (0.125, 0.074, 0.038), (0.190, 0.118, 0.062))
    colour = nb.mix(stitch, colour, thread)
    rough = nb.mixf(stitch, rough, 0.80)
    height = add(nb, height, add(nb, mul(nb, groove, -0.35), mul(nb, stitch, 0.85)))

    # ---------------- knit cuffs and the lining
    weave = add(nb, nb.noise(900.0, 2.0), mul(nb, nb.noise(300.0, 2.0), 0.6))
    knit_colour = nb.mix(nb.ramp(nb.noise(420.0, 3.0), 0.35, 0.65), (0.0075, 0.0045, 0.0030), (0.021, 0.0125, 0.0080))
    colour = nb.mix(knit, colour, knit_colour)
    rough = nb.mixf(knit, rough, 0.93)
    height = nb.mixf(knit, height, mul(nb, weave, 0.75))
    colour = nb.mix(lining, colour, nb.mix(nb.ramp(weave, 0.65, 0.95), (0.0085, 0.0072, 0.0062), (0.0150, 0.0128, 0.0108)))
    rough = nb.mixf(lining, rough, 0.90)
    height = nb.mixf(lining, height, mul(nb, weave, 0.35))

    # ---------------- zips: a dark tape, and brass teeth gone dull
    tape = mul(nb, below(zip_d, 0.0050, 0.0004), inv(lining))
    teeth_band = mul(nb, below(zip_d, 0.0027, 0.0003), inv(lining))
    teeth = mul(nb, teeth_band, dashes(zip_s, 0.0036, 0.66))
    colour = nb.mix(tape, colour, (0.0080, 0.0066, 0.0054))
    rough = nb.mixf(tape, rough, 0.86)
    height = nb.mixf(tape, height, mul(nb, weave, 0.25))
    brass = nb.mix(nb.ramp(nb.noise(55.0, 3.0), 0.4, 0.65), (0.150, 0.110, 0.060), (0.400, 0.300, 0.160))
    colour = nb.mix(teeth, colour, brass)
    rough = nb.mixf(teeth, rough, 0.42)
    height = add(nb, height, mul(nb, teeth, 1.3))
    return nb, nb.finish(colour, rough, height, 0.0008, metal=teeth)


def cloth_material(name, dark, light, rough_value, scale, twill=False):
    nb = Nodes(name)
    wear = nb.noise(6.0, 6.0, 0.55)
    convex = nb.ramp(nb.pointiness, 0.49, 0.535)
    colour = nb.mix(nb.ramp(wear, 0.35, 0.8), dark, light)
    colour = nb.mix(mul(nb, convex, 0.55), colour, tuple(c * 1.9 for c in light))
    if twill:
        wave = nb.n("ShaderNodeTexWave", Vector=nb.co, Scale=scale, Distortion=1.5, _wave_type="BANDS", _bands_direction="DIAGONAL").outputs["Fac"]
    else:
        wave = nb.noise(scale, 2.0, 0.5)
    fibres = nb.noise(scale * 2.5, 2.0)
    height = add(nb, mul(nb, wave, 0.5), mul(nb, fibres, 0.3))
    rough = add(nb, rough_value, mul(nb, wear, 0.06))
    return nb, nb.finish(colour, rough, height, 0.0004)


def boot_material():
    nb = Nodes("Bake_Boots")
    wear = nb.noise(9.0, 6.0)
    convex = nb.ramp(nb.pointiness, 0.49, 0.54)
    upper = nb.mix(nb.ramp(wear, 0.35, 0.75), (0.030, 0.026, 0.021), (0.062, 0.054, 0.044))
    upper = nb.mix(mul(nb, convex, 0.6), upper, (0.10, 0.09, 0.075))
    sole = nb.ramp(nb.z, 0.034, 0.028)
    colour = nb.mix(sole, upper, (0.014, 0.013, 0.012))
    rough = add(nb, 0.72, mul(nb, sole, 0.18))
    height = add(nb, mul(nb, nb.noise(250.0, 3.0), 0.5), mul(nb, nb.voronoi_edge(40.0), 0.3))
    return nb, nb.finish(colour, rough, height, 0.0005)


def hair_material(name, beard=False):
    nb = Nodes(name)
    stretch = (1.0, 0.04, 1.0) if not beard else (1.0, 1.0, 0.18)
    strands = nb.noise(900.0, 2.0, 0.5, stretch=stretch)
    clumps = nb.noise(120.0, 2.0, 0.5, stretch=stretch)
    grey = nb.ramp(nb.noise(25.0, 3.0), 0.3, 0.7)
    temples = nb.ramp(nb.vmath("LENGTH", nb.vmath("MULTIPLY", nb.vmath("SUBTRACT", nb.sym, (0.07, -0.02, 1.70)), (1, 1, 1))), 0.06, 0.02)
    whiteness = mul(nb, add(nb, mul(nb, grey, 0.3), mul(nb, temples, 0.75)), 0.15 if not beard else 1.0)
    pick = nb.ramp(add(nb, strands, mul(nb, whiteness, 0.25)), 0.55, 0.75)
    dark, light = ((0.016, 0.010, 0.007), (0.036, 0.023, 0.014)) if not beard else ((0.020, 0.014, 0.010), (0.075, 0.055, 0.040))
    colour = nb.mix(pick, dark, light)
    if beard:
        whiteness = add(nb, whiteness, mul(nb, nb.ellipsoid((0, -0.095, 1.582), (0.034, 0.045, 0.030), 0.3), 1.1))
    greys = nb.ramp(nb.noise(1100.0, 1.0, 0.5, stretch=stretch), 0.58, 0.72)
    colour = nb.mix(nb.math("MINIMUM", mul(nb, greys, mul(nb, whiteness, 2.4)), 0.92), colour, (0.17, 0.155, 0.14) if beard else (0.14, 0.122, 0.102))
    colour = nb.mix(mul(nb, nb.ramp(clumps, 0.6, 0.3), 0.35), colour, (0.008, 0.006, 0.005))
    colour = nb.mix(mul(nb, nb.ramp(nb.pointiness, 0.47, 0.42), 0.5), colour, (0.006, 0.005, 0.004))   # the creases between locks
    rough = add(nb, 0.55 if not beard else 0.80, mul(nb, strands, 0.12))
    height = add(nb, mul(nb, strands, 0.6), mul(nb, clumps, 0.4))
    return nb, nb.finish(colour, rough, height, 0.0006)


BAKE_MATERIALS = {
    "Head": skin_material, "Hand_L": lambda: skin_material(0.22), "Hand_R": lambda: skin_material(0.22), "Jacket": leather_material,
    "Shirt": lambda: cloth_material("Bake_Shirt", (0.018, 0.018, 0.020), (0.030, 0.030, 0.033), 0.88, 520.0),
    "Pants": lambda: cloth_material("Bake_Pants", (0.020, 0.021, 0.023), (0.040, 0.041, 0.043), 0.85, 420.0, twill=True),
    "Belt": lambda: cloth_material("Bake_Belt", (0.020, 0.011, 0.006), (0.045, 0.026, 0.014), 0.5, 300.0),
    "Boots": boot_material, "Hair": lambda: hair_material("Bake_Hair"), "Beard": lambda: hair_material("Bake_Beard", True),
}


def save_image(image, path, data=False):
    image.filepath_raw = path
    image.file_format = "PNG"
    image.save()      # (the colour space is set when the image is made: changing it later reloads the image, losing the bake)


def bake_part(key, hd, low):
    size = TEXTURE_SIZE[key]
    nb, mat = BAKE_MATERIALS[key]()
    hd.data.materials.clear()
    hd.data.materials.append(mat)
    target = bpy.data.materials.new(f"Player_{key}")
    target.use_nodes = True
    tex = target.node_tree.nodes.new("ShaderNodeTexImage")
    target.node_tree.nodes.active = tex
    low.data.materials.clear()
    low.data.materials.append(target)
    images = {}
    kinds = [("BaseColor", False), ("Roughness", True), ("Normal", True)]
    if hasattr(nb, "emit_thin"):
        kinds.append(("Subsurface", False))          # (read as colour: sRGB in the file, linear thinness in the shader)
    if hasattr(nb, "emit_metal"):
        kinds.append(("Metallic", True))
    for kind, data in kinds:
        image = bpy.data.images.new(f"Player_{key}_{kind}", size, size, alpha=False, float_buffer=False)
        if data:
            image.colorspace_settings.name = "Non-Color"
        tex.image = image
        if kind == "BaseColor":
            nb.show(nb.emit_colour.outputs[0])
            bake_type = "EMIT"
            scene.cycles.samples = 4
        elif kind == "Subsurface":
            nb.show(nb.emit_thin.outputs[0])
            bake_type = "EMIT"
            scene.cycles.samples = 4
        elif kind == "Roughness":
            nb.show(nb.emit_rough.outputs[0])
            bake_type = "EMIT"
            scene.cycles.samples = 4
        elif kind == "Metallic":
            nb.show(nb.emit_metal.outputs[0])
            bake_type = "EMIT"
            scene.cycles.samples = 4
        else:
            nb.show(nb.bsdf.outputs[0])
            bake_type = "NORMAL"
            scene.cycles.samples = 8
        select_only(hd, low, active=low)
        # thin parts (the ears' rims) need a short reach, or the rays start past the far side and find nothing
        reach = 0.0025 if key == "Head" else 0.006
        bpy.ops.object.bake(type=bake_type, use_selected_to_active=True, cage_extrusion=reach, max_ray_distance=reach * 3,
                            margin=8, normal_space="TANGENT")
        if kind == "Normal":
            # The engine's tangent frame runs along its v, which is Blender's v upside down: green is flipped to match.
            px = np.array(image.pixels[:], dtype=np.float32).reshape(-1, 4)
            px[:, 1] = 1.0 - px[:, 1]
            image.pixels.foreach_set(px.ravel())
        save_image(image, os.path.join(TEXTURES, f"Player_{key}_{kind}.png"), data)
        images[kind] = image
    nb.show(nb.bsdf.outputs[0])
    return target, images


def finish_material(target, images, rough=1.0):
    """The game material: the baked colour on a Principled BSDF (the other maps are found by name), and the normal and
    roughness wired in for Blender's own view."""
    t = target.node_tree
    for node in list(t.nodes):
        if node.bl_idname != "ShaderNodeOutputMaterial":
            t.nodes.remove(node)
    out = next(n for n in t.nodes if n.bl_idname == "ShaderNodeOutputMaterial")
    p = t.nodes.new("ShaderNodeBsdfPrincipled")
    p.inputs["Base Color"].default_value = (1, 1, 1, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Emission Strength"].default_value = 0.0
    col = t.nodes.new("ShaderNodeTexImage")
    col.image = images["BaseColor"]
    t.links.new(col.outputs["Color"], p.inputs["Base Color"])
    rgh = t.nodes.new("ShaderNodeTexImage")
    rgh.image = images["Roughness"]
    t.links.new(rgh.outputs["Color"], p.inputs["Roughness"])
    if "Metallic" in images:
        p.inputs["Metallic"].default_value = 1.0              # the exported factor: it scales the map
        met = t.nodes.new("ShaderNodeTexImage")
        met.image = images["Metallic"]
        t.links.new(met.outputs["Color"], p.inputs["Metallic"])
    nrm = t.nodes.new("ShaderNodeTexImage")
    nrm.image = images["Normal"]
    nmap = t.nodes.new("ShaderNodeNormalMap")
    sep = t.nodes.new("ShaderNodeSeparateColor")
    inv = t.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    comb = t.nodes.new("ShaderNodeCombineColor")
    t.links.new(nrm.outputs["Color"], sep.inputs["Color"])
    t.links.new(sep.outputs[0], comb.inputs[0])
    t.links.new(sep.outputs[1], inv.inputs[1])
    t.links.new(inv.outputs[0], comb.inputs[1])
    t.links.new(sep.outputs[2], comb.inputs[2])
    t.links.new(comb.outputs[0], nmap.inputs["Color"])      # the file's green is the engine's (flipped): flipped back here
    t.links.new(nmap.outputs["Normal"], p.inputs["Normal"])
    t.links.new(p.outputs[0], out.inputs["Surface"])
    t.nodes.active = col


def eye_texture():
    size = 512
    u, v = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size))
    r = np.sqrt(u * u + v * v) / 0.98 * 0.0118        # metres from the front pole
    ang = np.arctan2(v, u)
    sclera = np.stack([0.40 + 0 * r, 0.345 + 0 * r, 0.31 + 0 * r], -1)
    veins = (np.sin(ang * 23 + r * 900) * 0.5 + 0.5) ** 12 * np.clip((r - 0.007) / 0.005, 0, 1)
    sclera = sclera * (1 - veins[..., None] * np.array([0.1, 0.35, 0.4]))
    fibres = 0.7 + 0.3 * np.sin(ang * 60 + np.sin(ang * 7) * 2) * np.sin(ang * 31)
    iris = np.stack([0.070 * fibres, 0.068 * fibres, 0.034 * fibres], -1) * (0.75 + 0.6 * (r / 0.0058))[..., None]
    iris = iris + np.array([0.10, 0.065, 0.02]) * np.clip(1 - r / 0.0032, 0, 1)[..., None]       # warm ring round the pupil
    sclera = sclera * (1.0 - 0.45 * np.clip((r - 0.0065) / 0.0050, 0, 1))[..., None] ** np.array([0.7, 1.0, 1.05])
    out = np.where((r < 0.0058)[..., None], iris * 0.92, sclera)
    limbal = np.exp(-((r - 0.0058) / 0.0006) ** 2)
    out = out * (1 - 0.8 * limbal[..., None])
    out = np.where((r < 0.0021)[..., None], np.array([0.008, 0.008, 0.008]), out)
    up = v * 0.0118 / 0.98                                    # metres above the middle (v runs up, as the rows)
    out = out * (1.0 - 0.55 * np.clip((up - 0.0006) / 0.0038, 0, 1))[..., None]
    out = out * (1.0 - 0.20 * np.clip((-up - 0.0030) / 0.0030, 0, 1))[..., None]
    image = bpy.data.images.new("Player_Eye_BaseColor", size, size)
    rgba = np.ones((size, size, 4), np.float32)
    rgba[..., :3] = np.clip(out, 0, 1) ** (1 / 2.2)
    image.pixels.foreach_set(rgba.ravel())
    save_image(image, os.path.join(TEXTURES, "Player_Eye_BaseColor.png"))
    return image


scene.render.engine = "CYCLES"
use_gpu()
scene.render.bake.margin = 8
low = {}
for key, hd in hi.items():
    if key not in TARGETS:
        continue
    obj = game_mesh(key, hd)
    low[key] = obj
    if key == "Metal":
        obj.data.materials.clear()
        obj.data.materials.append(plain_material("Player_Metal", (0.20, 0.19, 0.18), 0.32, 0.9))
        continue
    unwrap(obj)
    target, images = bake_part(key, hd, obj)
    finish_material(target, images)
    print(f"PLAYER baked {key}: {len(obj.data.polygons)} faces")

eye_image = eye_texture()
eye_mat = bpy.data.materials.new("Player_Eye")
eye_mat.use_nodes = True
finish_material(eye_mat, {"BaseColor": eye_image, "Roughness": eye_image, "Normal": eye_image}, 0.15)
for link in list(eye_mat.node_tree.links):
    if link.to_socket.name in ("Roughness", "Color") and link.to_node.bl_idname in ("ShaderNodeBsdfPrincipled", "ShaderNodeNormalMap"):
        if link.to_socket.name == "Roughness" or link.to_node.bl_idname == "ShaderNodeNormalMap":
            eye_mat.node_tree.links.remove(link)
for e in eyes:
    e.data.materials.clear()
    e.data.materials.append(eye_mat)

# ambient occlusion: the folds, the ears, under the collar, between the fingers
for o in SCULPT.objects:
    o.hide_render = True
scene.cycles.samples = 96
for key, obj in low.items():
    if key not in TEXTURE_SIZE:
        continue
    size = min(TEXTURE_SIZE[key], 2048)                 # occlusion is soft: it needs no more
    image = bpy.data.images.new(f"Player_{key}_AO", size, size)
    image.colorspace_settings.name = "Non-Color"
    tex = obj.data.materials[0].node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = image
    obj.data.materials[0].node_tree.nodes.active = tex
    select_only(obj)
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.light_settings.distance = 0.08
    bpy.ops.object.bake(type="AO", margin=8)
    save_image(image, os.path.join(TEXTURES, f"Player_{key}_AO.png"), True)
    obj.data.materials[0].node_tree.nodes.remove(tex)
    obj.data.materials[0].node_tree.nodes.active = next(n for n in obj.data.materials[0].node_tree.nodes if n.bl_idname == "ShaderNodeTexImage")
# the eyeballs' occlusion: dark under the lids, so only the open slit is lit (without it the whites look pasted on).
# One map serves both eyes, so the baked left eye's front half is mirrored onto the other half (that half's UVs hold the
# eyeball's back, which overlaps it).
scene.world.light_settings.distance = 0.03
scene.cycles.samples = 256
size = 512
image = bpy.data.images.new("Player_Eye_AO", size, size)
image.colorspace_settings.name = "Non-Color"
tex = eye_mat.node_tree.nodes.new("ShaderNodeTexImage")
tex.image = image
eye_mat.node_tree.nodes.active = tex
select_only(eyes[0])                                  # Player_Eye_L
bpy.ops.object.bake(type="AO", margin=16)
px = np.empty(size * size * 4, np.float32)
image.pixels.foreach_get(px)
px = px.reshape(size, size, 4)
px[:, : size // 2] = px[:, size // 2:][:, ::-1]
image.pixels.foreach_set(px.ravel())
save_image(image, os.path.join(TEXTURES, "Player_Eye_AO.png"), True)
eye_mat.node_tree.nodes.remove(tex)
for o in SCULPT.objects:
    o.hide_render = False

exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_player_strands.py")).read())
# the strand-direction maps that make the game light the cap and the cards as hair
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_player_hair_flow.py")).read())
# the head, its hair and eyes go down to their place on the neck (they were sculpted HEAD_DROP higher)
for obj in [o for k, o in low.items() if k in ("Head", "Hair", "Beard", "Strands")] + eyes + [hi[k] for k in ("Head", "Hair") if k in hi]:
    obj.data.transform(Matrix.Translation((0.0, 0.0, -HEAD_DROP)))
for key in ("eyeL", "eyeR", "head", "crown"):
    J[key] = J[key] - V(0.0, 0.0, HEAD_DROP)
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_player_rig.py")).read())
