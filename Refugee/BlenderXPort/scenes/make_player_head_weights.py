"""Binds the player's face and skull rigidly to the head bone, so the head keeps its shape when it turns.

The head's weights were carried over from the sculpted head, which shared the face with the neck (the nose tip was a
quarter neck, the chin and mouth about half), so the nose and lower face lagged behind and bent as the head turned,
while the eyes, hair and brows (all head) did not. Now everything above the line from under the chin to the base of the
skull is the head's alone, and the share passes to the neck only over the few centimetres below that line.

  blender-launcher -b scenes/Characters/Player/Player.blend --python BlenderXPort/scenes/make_player_head_weights.py

Safe to run again. make_player_human.py runs it before it saves.
"""

import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import player_updates  # noqa: E402

FOLDER = os.path.abspath(os.path.join(HERE, "..", "..", "scenes", "Characters", "Player"))

CHIN = (-0.090, 1.556)          # (y, z) under the tip of the chin
NAPE = (0.070, 1.592)           # (y, z) the base of the skull
BLEND = 0.052                   # how far below that line the neck takes over entirely


def head_share(y, z):
    """How much of a vertex belongs to the head bone, from where it is."""
    line = CHIN[1] + (y - CHIN[0]) * (NAPE[1] - CHIN[1]) / (NAPE[0] - CHIN[0])
    t = min(max((z - line + BLEND) / BLEND, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_head_weights():
    obj = bpy.data.objects["Player_Head"]
    bones = {b.name for b in obj.find_armature().data.bones}
    groups = obj.vertex_groups
    head = groups.get("head") or groups.new(name="head")
    neck = groups.get("neck") or groups.new(name="neck")
    rigid = 0
    for v in obj.data.vertices:
        # (groups that are not bones, left from the base mesh, are left alone)
        others = {g.group: g.weight for g in v.groups
                  if groups[g.group].name in bones and g.group != head.index and g.weight > 0.0}
        share = head_share(v.co.y, v.co.z)
        total = sum(others.values())
        for index in others:
            groups[index].remove([v.index])
        if share > 0.999:
            head.add([v.index], 1.0, "REPLACE")
            rigid += 1
            continue
        if share > 0.001:
            head.add([v.index], share, "REPLACE")
        else:
            head.remove([v.index])
        # the rest as it was shared among the neck, chest and shoulders
        if total < 1e-4:
            neck.add([v.index], 1.0 - share, "REPLACE")
        else:
            for index, weight in others.items():
                groups[index].add([v.index], (1.0 - share) * weight / total, "REPLACE")
    print(f"HEADWEIGHTS {rigid} of {len(obj.data.vertices)} head vertices follow the head bone alone")
    return rigid


def main():
    rigid = build_head_weights()
    if __name__ == "__main__":
        bpy.ops.wm.save_mainfile()
        print("HEADWEIGHTS saved", bpy.data.filepath)
        if os.environ.get("PLAYER_NOTE") and os.path.dirname(bpy.data.filepath) == FOLDER:
            player_updates.note(FOLDER, os.environ["PLAYER_NOTE"], [
                ("Object", f"Player_Head weights only ({rigid} vertices now follow the `head` bone alone); no change to "
                           "shape, textures or bones"),
                ("Built by", "`make_player_head_weights.py`; `make_player_human.py` runs it too")])


main()
