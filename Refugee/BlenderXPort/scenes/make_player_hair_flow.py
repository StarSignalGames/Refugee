"""The player's hair direction maps (Player_Hair_Flow.png, Player_Strands_Flow.png), which make the game light those
materials as hair (NanoEngine: textures.rs, deferred.frag).

Red and green: the direction from root to tip in the engine's texture space (v downwards), 0.5 meaning zero. Blue: a shift of
the two highlights that varies from strand to strand. The files are sRGB encoded, because the engine reads this slot as
colour. The strand cards run down their strip, so their direction is one constant; the cap's is the way the hair is combed,
carried into its unwrap triangle by triangle.

Run by make_player_finish.py, or on its own:
  blender-launcher -b scenes/Characters/Player/Player.blend --python BlenderXPort/scenes/make_player_hair_flow.py
"""

import os

import bpy
import numpy

FLOW_SIZE = 1024
_folder = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")),
                       "scenes", "Characters", "Player", "textures")


def _save_flow(name, du, dv, shift):
    rgba = numpy.ones((FLOW_SIZE, FLOW_SIZE, 4), numpy.float32)
    linear = numpy.clip(numpy.stack([du * 0.5 + 0.5, dv * 0.5 + 0.5, shift], axis=2), 0, 1)
    rgba[..., :3] = numpy.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    image = bpy.data.images.new(name, FLOW_SIZE, FLOW_SIZE, alpha=False)
    image.pixels.foreach_set(rgba.ravel())
    image.filepath_raw = os.path.join(_folder, name + ".png")
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)
    print(f"PLAYER flow: {name}.png")


def _noise(x, seed):
    """Smooth value noise along one axis."""
    table = numpy.random.RandomState(seed).rand(4096)
    i = numpy.floor(x).astype(int)
    f = x - i
    f = f * f * (3 - 2 * f)
    return table[i % 4096] * (1 - f) + table[(i + 1) % 4096] * f


def _strand_cards():
    column = numpy.arange(FLOW_SIZE)
    shift = numpy.tile(_noise(column / 5.0, 5) * 0.7 + _noise(column / 1.7, 6) * 0.3, (FLOW_SIZE, 1))
    zero, one = numpy.zeros((FLOW_SIZE, FLOW_SIZE)), numpy.ones((FLOW_SIZE, FLOW_SIZE))
    _save_flow("Player_Strands_Flow", zero, one, shift)


def _comb(p):
    """The way the hair lies at points `p` (n x 3, the face towards -Y): back and a little down, steeply at the sides."""
    back = numpy.clip((p[:, 1] + 0.02) / 0.08, 0, 1)
    way = numpy.stack([0.08 * numpy.sign(p[:, 0]), numpy.ones(len(p)), 0.05 - 1.5 * back], axis=1)
    side = numpy.clip((numpy.abs(p[:, 0]) - 0.048) / 0.014, 0, 1)[:, None]
    return way * (1 - side) + numpy.array((0.0, 0.7, -0.75)) * side


def _cap(obj):
    mesh = obj.data
    mesh.calc_loop_triangles()
    uvs = mesh.uv_layers.active.data
    du, dv = numpy.zeros((FLOW_SIZE, FLOW_SIZE)), numpy.ones((FLOW_SIZE, FLOW_SIZE))
    shift = numpy.full((FLOW_SIZE, FLOW_SIZE), 0.5)
    done = numpy.zeros((FLOW_SIZE, FLOW_SIZE), bool)
    for tri in mesh.loop_triangles:
        p = numpy.array([mesh.vertices[i].co for i in tri.vertices])
        t = numpy.array([uvs[i].uv for i in tri.loops])
        edges = numpy.stack([p[1] - p[0], p[2] - p[0]], axis=1)
        normal = numpy.array(tri.normal)
        way = _comb(p.mean(axis=0)[None])[0]
        way -= normal * way.dot(normal)
        along = numpy.linalg.lstsq(edges, way, rcond=None)[0]
        direction = (t[1] - t[0]) * along[0] + (t[2] - t[0]) * along[1]
        direction /= numpy.linalg.norm(direction) + 1e-12
        # the triangle's pixels (and a margin of two, so filtering at the seams reads the same direction)
        q = t * FLOW_SIZE - 0.5
        low = numpy.clip(numpy.floor(q.min(axis=0)).astype(int) - 2, 0, FLOW_SIZE - 1)
        high = numpy.clip(numpy.ceil(q.max(axis=0)).astype(int) + 2, 0, FLOW_SIZE - 1)
        xs, ys = numpy.meshgrid(numpy.arange(low[0], high[0] + 1), numpy.arange(low[1], high[1] + 1))
        m = numpy.stack([q[1] - q[0], q[2] - q[0]], axis=1)
        if abs(numpy.linalg.det(m)) < 1e-9:
            continue
        w = (numpy.stack([xs - q[0, 0], ys - q[0, 1]], axis=-1)) @ numpy.linalg.inv(m).T
        w1, w2 = w[..., 0], w[..., 1]
        margin = 2.0 / (numpy.sqrt(abs(numpy.linalg.det(m))) + 1e-6)
        inside = (w1 >= 0) & (w2 >= 0) & (w1 + w2 <= 1)
        near = (w1 >= -margin) & (w2 >= -margin) & (w1 + w2 <= 1 + margin)
        keep = inside | (near & ~done[ys, xs])
        r, c = ys[keep], xs[keep]
        du[r, c], dv[r, c] = direction[0], -direction[1]             # the engine's v runs down
        done[r, c] = inside[keep] | done[r, c]
        at = p[0] + numpy.outer(w1[keep], p[1] - p[0]) + numpy.outer(w2[keep], p[2] - p[0])
        # streaks along the comb: noise across it (over the top that is x; at the sides, height)
        across = numpy.where(numpy.abs(at[:, 0]) > 0.055, at[:, 2] + at[:, 1] * 0.6, at[:, 0])
        shift[r, c] = _noise((across + 1.0) * 700.0, 11) * 0.7 + _noise((across + 1.0) * 2100.0, 12) * 0.3
    _save_flow("Player_Hair_Flow", du, dv, shift)


_strand_cards()
_cap(bpy.data.objects["Player_Hair"])
