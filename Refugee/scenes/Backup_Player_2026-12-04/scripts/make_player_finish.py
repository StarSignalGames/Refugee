# Run by make_player_character.py (exec'd in its namespace once the sculpts exist): previews, game meshes, bakes, rig, save.

PREVIEW_COLOURS = {
    "Head": (0.32, 0.17, 0.11), "Hand_L": (0.32, 0.17, 0.11), "Hand_R": (0.32, 0.17, 0.11), "Hair": (0.12, 0.11, 0.10),
    "Beard": (0.16, 0.15, 0.14), "Jacket": (0.13, 0.06, 0.03), "Shirt": (0.03, 0.03, 0.032), "Pants": (0.035, 0.037, 0.04),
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
             ("face_side", (0.55, -0.18, 1.70), (0, 0.0, 1.69), 85), ("hand", (0.95, -0.55, 1.10), (0.62, 0.0, 1.02), 70),
             ("three_quarter", (-2.2, -3.4, 1.35), (0, 0, 1.0), 60)]
    for label, eye, target, lens in shots:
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
TARGETS = {"Head": 26000, "Hair": 10000, "Beard": 6000, "Hand_L": 7000, "Hand_R": 7000, "Jacket": 24000, "Shirt": 4000,
           "Pants": 14000, "Belt": 1500, "Boots": 8000, "Metal": 2500}
TEXTURE_SIZE = {"Head": 2048, "Hair": 1024, "Beard": 1024, "Hand_L": 1024, "Hand_R": 1024, "Jacket": 2048, "Shirt": 1024,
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

    def finish(self, colour, rough, height, bump_distance=0.0005):
        bump = self.n("ShaderNodeBump", Height=height, Distance=bump_distance, Strength=1.0)
        self.bsdf = self.n("ShaderNodeBsdfPrincipled", **{"Base Color": colour, "Roughness": rough, "Normal": bump.outputs[0]})
        self.emit_colour = self.n("ShaderNodeEmission", Color=colour, Strength=1.0)
        rgb = self.n("ShaderNodeCombineColor", Red=rough, Green=rough, Blue=rough)
        self.emit_rough = self.n("ShaderNodeEmission", Color=rgb.outputs[0], Strength=1.0)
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


def skin_material():
    nb = Nodes("Bake_Skin")
    mottle = nb.noise(28.0, 6.0, 0.6)
    fine = nb.noise(160.0, 3.0)
    colour = nb.mix(nb.ramp(mottle, 0.35, 0.68), (0.21, 0.10, 0.065), (0.31, 0.155, 0.10))
    colour = nb.mix(mul(nb, nb.ramp(fine, 0.3, 0.75), 0.25), colour, (0.25, 0.11, 0.075))
    red = add(nb, add(nb, nb.ellipsoid((0, -0.112, 1.652), (0.016, 0.016, 0.022), 0.6),
                      nb.ellipsoid((0.045, -0.075, 1.652), (0.022, 0.022, 0.020), 0.8)),
              nb.ellipsoid((0.086, 0.008, 1.680), (0.014, 0.024, 0.036), 0.6))
    colour = nb.mix(mul(nb, red, 0.45), colour, (0.33, 0.11, 0.075))
    lips = nb.ellipsoid((0, -0.096, 1.624), (0.024, 0.014, 0.0105), 0.35)
    colour = nb.mix(mul(nb, lips, 0.75), colour, (0.24, 0.085, 0.065))
    stubble_zone = nb.math("MULTIPLY", nb.ellipsoid((0, -0.045, 1.600), (0.085, 0.080, 0.060), 0.4),
                           nb.ramp(nb.z, 1.660, 1.640))
    speck = nb.ramp(nb.noise(900.0, 1.0), 0.45, 0.62)
    colour = nb.mix(mul(nb, stubble_zone, mul(nb, speck, 0.65)), colour, (0.035, 0.026, 0.020))
    brows = nb.ellipsoid((0.036, -0.0835, 1.7125), (0.026, 0.026, 0.0068), 0.45)
    brow_hairs = nb.ramp(nb.noise(600.0, 2.0, stretch=(0.25, 1.0, 1.0)), 0.35, 0.7)
    colour = nb.mix(nb.math("MINIMUM", mul(nb, brows, add(nb, 0.6, mul(nb, brow_hairs, 0.4))), 0.95), colour, (0.016, 0.011, 0.008))
    under = nb.ellipsoid((0.032, -0.081, 1.680), (0.016, 0.012, 0.007), 0.7)
    colour = nb.mix(mul(nb, under, 0.35), colour, (0.16, 0.08, 0.065))
    # the lash line: a dark rim at the edge of the lids
    eye = nb.vmath("LENGTH", nb.vmath("SUBTRACT", nb.sym, tuple(J["eyeL"])))
    rim = mul(nb, nb.ramp(eye, 0.0130, 0.0134), nb.ramp(eye, 0.0141, 0.0137))
    front = nb.ramp(nb.y, -0.080, -0.084)
    rough = add(nb, 0.50, mul(nb, add(nb, red, lips), -0.12))
    rough = add(nb, rough, mul(nb, stubble_zone, 0.08))
    pores = nb.noise(700.0, 2.0, 0.5)
    wrinkle = nb.noise(70.0, 3.0, 0.6, stretch=(1.0, 1.0, 3.0))
    height = add(nb, mul(nb, pores, 0.5), mul(nb, wrinkle, 0.25))
    return nb, nb.finish(colour, rough, height, 0.00035)


def leather_material():
    nb = Nodes("Bake_Leather")
    wear = nb.noise(5.0, 8.0, 0.6)
    crinkle = nb.voronoi_edge(150.0)
    lines = nb.ramp(crinkle, 0.0, 0.045)
    grain = nb.noise(380.0, 3.0)
    convex = nb.ramp(nb.pointiness, 0.49, 0.54)
    concave = nb.ramp(nb.pointiness, 0.48, 0.44)
    colour = nb.mix(nb.ramp(wear, 0.4, 0.75), (0.072, 0.032, 0.015), (0.15, 0.072, 0.034))
    colour = nb.mix(mul(nb, convex, 0.65), colour, (0.21, 0.11, 0.055))
    colour = nb.mix(mul(nb, concave, 0.6), colour, (0.03, 0.014, 0.007))
    colour = nb.mix(mul(nb, nb.math("SUBTRACT", 1.0, lines), 0.18), colour, (0.045, 0.02, 0.01))
    cuffs = add(nb, nb.ellipsoid(tuple(J["wristL"] + V(0, 0, 0.03)), (0.07, 0.07, 0.07), 0.25), nb.ramp(nb.z, 1.036, 1.030))
    colour = nb.mix(nb.math("MINIMUM", cuffs, 1.0), colour, (0.05, 0.026, 0.014))
    rough = add(nb, 0.48, add(nb, mul(nb, wear, 0.22), mul(nb, convex, 0.15)))
    height = add(nb, mul(nb, lines, 0.35), mul(nb, grain, 0.35))
    return nb, nb.finish(colour, rough, height, 0.0005)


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
    whiteness = add(nb, mul(nb, grey, 0.3), mul(nb, temples, 0.25))
    pick = nb.ramp(add(nb, strands, mul(nb, whiteness, 0.25)), 0.55, 0.75)
    dark, light = ((0.016, 0.011, 0.008), (0.060, 0.042, 0.030)) if not beard else ((0.020, 0.014, 0.010), (0.075, 0.055, 0.040))
    colour = nb.mix(pick, dark, light)
    greys = nb.math("GREATER_THAN", nb.noise(1400.0, 1.0, 0.5, stretch=stretch), 0.80 if not beard else 0.76)
    colour = nb.mix(mul(nb, greys, mul(nb, whiteness, 0.8)), colour, (0.20, 0.19, 0.18))
    colour = nb.mix(mul(nb, nb.ramp(clumps, 0.6, 0.3), 0.35), colour, (0.008, 0.006, 0.005))
    colour = nb.mix(mul(nb, nb.ramp(nb.pointiness, 0.47, 0.42), 0.5), colour, (0.006, 0.005, 0.004))   # the creases between locks
    rough = add(nb, 0.52 if not beard else 0.68, mul(nb, strands, 0.15))
    height = add(nb, mul(nb, strands, 0.6), mul(nb, clumps, 0.4))
    return nb, nb.finish(colour, rough, height, 0.0006)


BAKE_MATERIALS = {
    "Head": skin_material, "Hand_L": skin_material, "Hand_R": skin_material, "Jacket": leather_material,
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
    for kind, data in (("BaseColor", False), ("Roughness", True), ("Normal", True)):
        image = bpy.data.images.new(f"Player_{key}_{kind}", size, size, alpha=False, float_buffer=False)
        if data:
            image.colorspace_settings.name = "Non-Color"
        tex.image = image
        if kind == "BaseColor":
            nb.show(nb.emit_colour.outputs[0])
            bake_type = "EMIT"
            scene.cycles.samples = 4
        elif kind == "Roughness":
            nb.show(nb.emit_rough.outputs[0])
            bake_type = "EMIT"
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
    sclera = np.stack([0.62 + 0 * r, 0.57 + 0 * r, 0.52 + 0 * r], -1)
    veins = (np.sin(ang * 23 + r * 900) * 0.5 + 0.5) ** 12 * np.clip((r - 0.007) / 0.005, 0, 1)
    sclera = sclera * (1 - veins[..., None] * np.array([0.1, 0.35, 0.4]))
    fibres = 0.7 + 0.3 * np.sin(ang * 60 + np.sin(ang * 7) * 2) * np.sin(ang * 31)
    iris = np.stack([0.11 * fibres, 0.13 * fibres, 0.10 * fibres], -1) * (0.75 + 0.6 * (r / 0.0058))[..., None]
    iris = iris + np.array([0.12, 0.07, 0.02]) * np.clip(1 - r / 0.0032, 0, 1)[..., None]       # warm ring round the pupil
    out = np.where((r < 0.0058)[..., None], iris, sclera)
    limbal = np.exp(-((r - 0.0058) / 0.0006) ** 2)
    out = out * (1 - 0.8 * limbal[..., None])
    out = np.where((r < 0.0021)[..., None], np.array([0.008, 0.008, 0.008]), out)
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
    size = TEXTURE_SIZE[key]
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
for o in SCULPT.objects:
    o.hide_render = False

exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_player_rig.py")).read())
