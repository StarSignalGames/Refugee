# Run by make_player_finish.py (exec'd in the same namespace): the skeleton, its IK controls, the weights, a pose test, the save.

from mathutils import interpolate as mu_interpolate

FORWARD, UP = (0, -1, 0), (0, 0, 1)
FINGER_NAMES = ["index", "middle", "ring", "pinky"]


def bone_plan():
    """(name, head, tail, parent, z axis, deform, connected)."""
    plan = [("root", V(0, 0, 0), V(0, -0.25, 0), None, UP, False, False),
            ("pelvis", J["pelvis"], J["spine1"], "root", FORWARD, True, False),
            ("spine1", J["spine1"], J["spine2"], "pelvis", FORWARD, True, True),
            ("spine2", J["spine2"], J["spine3"], "spine1", FORWARD, True, True),
            ("chest", J["spine3"], J["neck"], "spine2", FORWARD, True, True),
            ("neck", J["neck"], J["head"], "chest", FORWARD, True, True),
            ("head", J["head"], J["crown"], "neck", FORWARD, True, True)]
    for side in "LR":
        a, p, n = hand_frame(side)
        f = FINGER_PTS[side]
        plan += [
            (f"eye.{side}", J[f"eye{side}"], J[f"eye{side}"] + V(0, -0.025, 0), "head", UP, True, False),
            (f"clavicle.{side}", J[f"clavicle{side}"], J[f"shoulder{side}"], "chest", FORWARD, True, False),
            (f"upperarm.{side}", J[f"shoulder{side}"], J[f"elbow{side}"], f"clavicle.{side}", FORWARD, True, True),
            (f"forearm.{side}", J[f"elbow{side}"], J[f"wrist{side}"], f"upperarm.{side}", FORWARD, True, True),
            (f"hand.{side}", J[f"wrist{side}"], J[f"wrist{side}"] + a * 0.085, f"forearm.{side}", tuple(n), True, True),
            (f"thigh.{side}", J[f"hip{side}"], J[f"knee{side}"], "pelvis", FORWARD, True, False),
            (f"shin.{side}", J[f"knee{side}"], J[f"ankle{side}"], f"thigh.{side}", FORWARD, True, True),
            (f"foot.{side}", J[f"ankle{side}"], J[f"ball{side}"], f"shin.{side}", UP, True, True),
            (f"toe.{side}", J[f"ball{side}"], J[f"toe{side}"], f"foot.{side}", UP, True, True),
            # controls (not deforming): the feet and hands move these, the knees and elbows point at the poles
            (f"foot_ik.{side}", J[f"ankle{side}"], J[f"ball{side}"], "root", UP, False, False),
            (f"knee_pole.{side}", J[f"knee{side}"] + V(0, -0.45, 0), J[f"knee{side}"] + V(0, -0.50, 0), "root", UP, False, False),
            (f"hand_ik.{side}", J[f"wrist{side}"], J[f"wrist{side}"] + a * 0.085, "root", tuple(n), False, False),
            (f"elbow_pole.{side}", J[f"elbow{side}"] + V(0, 0.40, 0), J[f"elbow{side}"] + V(0, 0.45, 0), "root", UP, False, False),
        ]
        for name in FINGER_NAMES + ["thumb"]:
            pts = f[name]
            for k in range(3):
                parent = f"hand.{side}" if k == 0 else f"{name}_{k:02d}.{side}"
                plan.append((f"{name}_{k + 1:02d}.{side}", pts[k], pts[k + 1], parent, tuple(n), True, k > 0))
    return plan


PLAN = bone_plan()

arm_data = bpy.data.armatures.new("PlayerRig")
rig = bpy.data.objects.new("Player", arm_data)
GAME.objects.link(rig)
select_only(rig)
bpy.ops.object.mode_set(mode="EDIT")
for name, head_pt, tail_pt, parent, z_axis, deform, connected in PLAN:
    b = arm_data.edit_bones.new(name)
    b.head, b.tail = Vector(head_pt), Vector(tail_pt)
    b.align_roll(Vector(z_axis))
    b.use_deform = deform
    if parent:
        b.parent = arm_data.edit_bones[parent]
        b.use_connect = connected
bpy.ops.object.mode_set(mode="OBJECT")
DEFORM = [name for name, *_, deform, _c in PLAN if deform]

for side in "LR":
    pb = rig.pose.bones
    ik = pb[f"shin.{side}"].constraints.new("IK")
    ik.target, ik.subtarget = rig, f"foot_ik.{side}"
    ik.pole_target, ik.pole_subtarget = rig, f"knee_pole.{side}"
    ik.chain_count = 2
    rot = pb[f"foot.{side}"].constraints.new("COPY_ROTATION")
    rot.target, rot.subtarget = rig, f"foot_ik.{side}"
    ik = pb[f"forearm.{side}"].constraints.new("IK")
    ik.target, ik.subtarget = rig, f"hand_ik.{side}"
    ik.pole_target, ik.pole_subtarget = rig, f"elbow_pole.{side}"
    ik.chain_count = 2
    ik.influence = 0.0
    rot = pb[f"hand.{side}"].constraints.new("COPY_ROTATION")
    rot.target, rot.subtarget = rig, f"hand_ik.{side}"
    rot.influence = 0.0


def calibrate_pole(chain_top, chain_end):
    """The pole angle that leaves the chain as it is at rest (its bones' rolls decide it)."""
    con = rig.pose.bones[chain_end].constraints["IK"]
    saved = con.influence
    con.influence = 1.0
    best = None
    rest = rig.data.bones[chain_top].matrix_local.to_quaternion()
    for degrees in range(-180, 180, 5):
        con.pole_angle = math.radians(degrees)
        bpy.context.view_layer.update()
        q = rig.pose.bones[chain_top].matrix.to_quaternion()
        err = rest.rotation_difference(q).angle
        if best is None or err < best[0]:
            best = (err, degrees)
    con.pole_angle = math.radians(best[1])
    con.influence = saved
    return best


for side in "LR":
    print("PLAYER pole", side, calibrate_pole(f"thigh.{side}", f"shin.{side}"), calibrate_pole(f"upperarm.{side}", f"forearm.{side}"))
bpy.context.view_layer.update()


# ---------------------------------------------------------------- weights
def heat_weights():
    proxy.data.materials.clear()
    for poly in proxy.data.polygons:
        poly.use_smooth = True
    select_only(proxy, rig, active=rig)
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    index = {name: i for i, name in enumerate(DEFORM)}
    W = np.zeros((len(proxy.data.vertices), len(DEFORM)), np.float32)
    groups = {g.index: index.get(g.name) for g in proxy.vertex_groups}
    for v in proxy.data.vertices:
        for g in v.groups:
            j = groups.get(g.group)
            if j is not None:
                W[v.index, j] = g.weight
    missing = int((W.sum(1) < 1e-4).sum())
    print(f"PLAYER heat weights: {missing} of {len(W)} proxy vertices without a weight")
    return W


def segment_distance(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / float(ab @ ab), 0, 1)
    return np.linalg.norm(p - (a + np.outer(t, ab)), axis=1)


def analytic_weights(points, bones, power=8.0):
    """Weights from the distance to each bone (as a segment), scaled by its thickness."""
    heads = {name: V(*h) for name, h, *_ in PLAN}
    tails = {name: V(*t) for name, _h, t, *_ in PLAN}
    D = np.stack([segment_distance(points, heads[b], tails[b]) / r for b, r in bones], 1)
    W = np.maximum(D, 0.15) ** -power
    return W / W.sum(1, keepdims=True)


PROXY_W = heat_weights()
proxy_mesh = proxy.data
proxy_pts = np.array([v.co[:] for v in proxy_mesh.vertices])
# vertices bone heat missed take the analytic weights of the bones near them
holes = PROXY_W.sum(1) < 1e-4
if holes.any():
    body_bones = [(b, 0.06) for b in DEFORM if not b.startswith(("eye", "index", "middle", "ring", "pinky", "thumb"))]
    W2 = analytic_weights(proxy_pts[holes], body_bones)
    for k, (b, _) in enumerate(body_bones):
        PROXY_W[holes, DEFORM.index(b)] = W2[:, k]
bvh = BVHTree.FromPolygons([v.co for v in proxy_mesh.vertices], [p.vertices[:] for p in proxy_mesh.polygons])

UPPER = {"pelvis", "spine1", "spine2", "chest", "neck"} | {f"{b}.{s}" for b in ("clavicle", "upperarm", "forearm") for s in "LR"}
LOWER = {"pelvis", "spine1"} | {f"{b}.{s}" for b in ("thigh", "shin", "foot", "toe") for s in "LR"}
ALLOW = {
    "Head": {"head", "neck", "chest", "spine2"} | {f"clavicle.{s}" for s in "LR"},
    "Hair": {"head"}, "Beard": {"head", "neck"}, "Strands": {"head", "neck"},
    "Jacket": UPPER | {"spine2", "chest"}, "Shirt": UPPER, "Metal": UPPER | LOWER | {"hand.L", "hand.R"},
    "Pants": LOWER, "Belt": {"pelvis", "spine1"}, "Boots": {f"{b}.{s}" for b in ("shin", "foot", "toe") for s in "LR"},
}


def write_weights(obj, W, names):
    obj.vertex_groups.clear()
    groups = {}
    order = np.argsort(-W, axis=1)[:, :4]
    for vi in range(W.shape[0]):
        top = order[vi]
        w = W[vi, top]
        total = float(w.sum())
        if total <= 0:
            continue
        for j, value in zip(top, w / total):
            if value < 0.01:
                continue
            name = names[j]
            if name not in groups:
                groups[name] = obj.vertex_groups.new(name=name)
            groups[name].add([vi], float(value), "REPLACE")


def transfer(obj, allow):
    mask = np.array([name in allow for name in DEFORM], np.float32)
    W = np.zeros((len(obj.data.vertices), len(DEFORM)), np.float32)
    for v in obj.data.vertices:
        loc, _n, face, _d = bvh.find_nearest(v.co)
        if face is None:
            continue
        verts = proxy_mesh.polygons[face].vertices
        bary = mu_interpolate.poly_3d_calc([proxy_mesh.vertices[i].co for i in verts], loc)
        W[v.index] = sum(b * PROXY_W[i] for b, i in zip(bary, verts))
    W *= mask
    empty = W.sum(1) < 1e-5
    if empty.any():          # nothing allowed nearby: the nearest allowed bone
        allowed = [(b, 0.06) for b in DEFORM if b in allow]
        A = analytic_weights(np.array([obj.data.vertices[i].co[:] for i in np.nonzero(empty)[0]]), allowed)
        for k, (b, _) in enumerate(allowed):
            W[empty, DEFORM.index(b)] = A[:, k]
    write_weights(obj, W, DEFORM)


def hand_weights(obj, side):
    bones = [(f"forearm.{side}", 0.032), (f"hand.{side}", 0.026)]
    for name in FINGER_NAMES + ["thumb"]:
        for k in range(3):
            bones.append((f"{name}_{k + 1:02d}.{side}", 0.0095))
    pts = np.array([v.co[:] for v in obj.data.vertices])
    W = analytic_weights(pts, bones, power=6.0)
    full = np.zeros((len(pts), len(DEFORM)), np.float32)
    for k, (b, _) in enumerate(bones):
        full[:, DEFORM.index(b)] = W[:, k]
    write_weights(obj, full, DEFORM)


def boot_weights(obj):
    """A boot bends in two places only: the ankle (the shaft follows the shin) and the ball (the toe)."""
    pts = np.array([v.co[:] for v in obj.data.vertices])

    def step(a, b, v):
        u = np.clip((v - a) / (b - a), 0.0, 1.0)
        return u * u * (3 - 2 * u)

    shin = step(0.115, 0.195, pts[:, 2]) * step(-0.080, -0.005, pts[:, 1])
    toe = step(-0.100, -0.145, pts[:, 1]) * (1 - shin)
    full = np.zeros((len(pts), len(DEFORM)), np.float32)
    for side, here in (("L", pts[:, 0] > 0), ("R", pts[:, 0] <= 0)):
        for bone, w in (("shin", shin), ("toe", toe), ("foot", 1 - shin - toe)):
            full[here, DEFORM.index(f"{bone}.{side}")] = w[here]
    write_weights(obj, full, DEFORM)


for key, obj in low.items():
    if key == "Boots":
        boot_weights(obj)
    elif key.startswith("Hand"):
        hand_weights(obj, key[-1])
    else:
        transfer(obj, ALLOW[key])
for e, side in zip(eyes, "LR"):
    e.vertex_groups.clear()
    e.vertex_groups.new(name=f"eye.{side}").add(list(range(len(e.data.vertices))), 1.0, "REPLACE")

for obj in list(low.values()) + eyes:
    obj.parent = rig
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = rig
proxy.parent = None
for mod in list(proxy.modifiers):
    proxy.modifiers.remove(mod)
print("PLAYER rigged:", len(DEFORM), "deforming bones,", len(PLAN), "in all")


# ---------------------------------------------------------------- a pose test, then back to rest
def local_rot(name, x=0.0, y=0.0, z=0.0):
    pb = rig.pose.bones[name]
    pb.rotation_mode = "XYZ"
    pb.rotation_euler = (math.radians(x), math.radians(y), math.radians(z))


def reset_pose():
    for pb in rig.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)


if PREVIEW:
    for o in low.values():
        o.hide_render = False
    test = list(low.values()) + eyes
    preview(test, PREVIEW, "rest")
    # arms down, one knee raised, head turned, fingers curled
    local_rot("upperarm.L", 0, 0, -40)
    local_rot("upperarm.R", 20, 0, 40)
    local_rot("forearm.R", 70)
    local_rot("forearm.L", 15)
    for name in FINGER_NAMES:
        for k in range(1, 4):
            local_rot(f"{name}_{k:02d}.R", 45)
    rig.pose.bones["foot_ik.L"].location = (0, 0.25, 0.12)       # bone space: along the foot is y
    local_rot("head", 0, 0, 25)
    local_rot("spine2", 8)
    bpy.context.view_layer.update()
    preview(test, PREVIEW, "posed")
    reset_pose()

SCULPT.hide_render = True
SCULPT.hide_viewport = True
bpy.context.view_layer.layer_collection.children["Sculpt"].exclude = True
for o in [o for o in scene.objects if o.type in ("LIGHT", "CAMERA")]:
    bpy.data.objects.remove(o, do_unlink=True)
bpy.ops.outliner.orphans_purge(do_recursive=True) if bpy.context.area else None
bpy.ops.wm.save_as_mainfile(filepath=BLEND, relative_remap=True)
tris = sum(len(p.vertices) - 2 for o in list(low.values()) + eyes for p in o.data.polygons)
print(f"PLAYER saved {BLEND}: {tris} triangles")

# the update log, so the character's users know to refresh (player_updates.py)
import player_updates  # noqa: E402

_bones = rig.data.bones
_facts = [("Triangles", tris),
          ("Parts", ", ".join(f"{o.name} {len(o.data.polygons)}" for o in list(low.values()) + eyes)),
          ("Bones", f"{sum(b.use_deform for b in _bones)} deforming, {len(_bones)} in all"),
          ("Height", f"{max((o.matrix_world @ Vector(c)).z for o in low.values() for c in o.bound_box):.3f} m")]
for _name in ("head", "eye.L", "eye.R"):
    if _name in _bones:
        _p = rig.matrix_world @ _bones[_name].head_local
        _facts.append((f"Joint {_name}", f"({_p.x:.4f}, {_p.y:.4f}, {_p.z:.4f})"))
_log = player_updates.note(os.path.dirname(BLEND), os.environ.get("PLAYER_NOTE", ""), _facts)
print(f"PLAYER update noted in {_log}")
