"""The player character's update log: every build of Player.blend adds an entry to scenes/Characters/Player/UPDATES.md,
so whoever uses the character (the cinematic export, game code, other tasks) can see that it changed, what changed, and
what to redo. make_player_rig.py calls note() right after it saves.

Say what changed with PLAYER_NOTE when building, e.g.
    PLAYER_NOTE="Smaller cheekbones" blender-launcher -b --python BlenderXPort/scenes/make_player_character.py

The newest entry is on top. Each entry lists the things that use the character and must be refreshed by hand.
"""

import datetime
import os

HEADER = """# Player character updates

Every build of `Player.blend` (`BlenderXPort/scenes/make_player_character.py`) adds an entry here, newest first.
**If you use the player character, check the entries newer than your last look and update your usage**: re-export the
scenes that contain him, and re-check anything that depends on his shape, bones, materials or proportions (camera
framing, attachments, collisions, animations).
"""

# what has to be redone after a rebuild: (what, how)
USERS = [
    ("Intro cinematic export (RefugeeGame/assets/scenes/IntroCine)",
     "`blender-launcher -b --python BlenderXPort/scenes/make_introcine_scene.py`"),
    ("Intro cinematic close-up framing",
     "`REFUGEE_CINE=1 REFUGEE_CINE_SHOTS=\"23,47,50,53\"` and look at the shots"),
    ("Gameplay character (RefugeeGame/assets/gameplay/characters/player, own textures)",
     "`blender-launcher -b --python BlenderXPort/scenes/make_player_gameplay.py`, then "
     "`REFUGEE_LEVEL=level1_verdant REFUGEE_LEVEL_SHOTS=\"6,36:0:crawl,28\"` and look at the shots"),
]


def note(folder, summary, facts):
    """Prepend an entry to <folder>/UPDATES.md. `facts` is a list of (label, value) lines to record."""
    path = os.path.join(folder, "UPDATES.md")
    old = ""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old = f.read()
        old = old[len(HEADER):] if old.startswith(HEADER) else old
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [f"## {stamp}: {summary.strip() or '(no description given: set PLAYER_NOTE when building)'}", ""]
    lines += [f"- {label}: {value}" for label, value in facts]
    lines += ["", "To update:"]
    lines += [f"- [ ] {what}: {how}" for what, how in USERS]
    entry = "\n".join(lines) + "\n\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(HEADER + "\n" + entry + old.lstrip("\n"))
    return path
