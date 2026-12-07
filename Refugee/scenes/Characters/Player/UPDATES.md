# Player character updates

Every build of `Player.blend` (`BlenderXPort/scenes/make_player_character.py`) adds an entry here, newest first.
**If you use the player character, check the entries newer than your last look and update your usage**: re-export the
scenes that contain him, and re-check anything that depends on his shape, bones, materials or proportions (camera
framing, attachments, collisions, animations).

## 2026-12-06 16:58: Crawl clip, second pass: hands now lie flat (palm down, fingers forward) instead of pointing sideways; shoulders lowered so planted hands reach the floor

- Clip: Crawl in RefugeeGame/assets/gameplay/characters/player/player.rfskel only; no change to mesh, bones or textures
- Built by: `make_player_gameplay.py` (crawl_cycle, lay_hand_flat)

To update:
- [ ] Intro cinematic export (RefugeeGame/assets/scenes/IntroCine): `blender-launcher -b --python BlenderXPort/scenes/make_introcine_scene.py`
- [ ] Intro cinematic close-up framing: `REFUGEE_CINE=1 REFUGEE_CINE_SHOTS="23,47,50,53"` and look at the shots
- [ ] Gameplay character (RefugeeGame/assets/gameplay/characters/player, own textures): `blender-launcher -b --python BlenderXPort/scenes/make_player_gameplay.py`, then `REFUGEE_LEVEL=level1_verdant REFUGEE_LEVEL_SHOTS="6,36:0:crawl,28"` and look at the shots

## 2026-12-06 16:52: Crawl clip: arms/hands no longer fold back under the chest; hand stroke +-21 cm about the shoulder, softer lift and wrist flip; clip 0.8 s (was 1.0 s)

- Clip: Crawl in RefugeeGame/assets/gameplay/characters/player/player.rfskel only; no change to mesh, bones or textures
- Built by: `make_player_gameplay.py` (crawl_cycle)

To update:
- [ ] Intro cinematic export (RefugeeGame/assets/scenes/IntroCine): `blender-launcher -b --python BlenderXPort/scenes/make_introcine_scene.py`
- [ ] Intro cinematic close-up framing: `REFUGEE_CINE=1 REFUGEE_CINE_SHOTS="23,47,50,53"` and look at the shots
- [ ] Gameplay character (RefugeeGame/assets/gameplay/characters/player, own textures): `blender-launcher -b --python BlenderXPort/scenes/make_player_gameplay.py`, then `REFUGEE_LEVEL=level1_verdant REFUGEE_LEVEL_SHOTS="6,36:0:crawl,28"` and look at the shots

## 2026-12-05 16:47: The face no longer bends when the head turns: face and skull now follow the head bone alone, blending into the neck only below the jaw line and skull base

- Object: Player_Head weights only (15636 vertices now follow the `head` bone alone); no change to shape, textures or bones
- Built by: `make_player_head_weights.py`; `make_player_human.py` runs it too

To update:
- [x] Intro cinematic export (RefugeeGame/assets/scenes/IntroCine): `blender-launcher -b --python BlenderXPort/scenes/make_introcine_scene.py`
- [x] Intro cinematic close-up framing: `REFUGEE_CINE=1 REFUGEE_CINE_SHOTS="23,47,50,53"` and look at the shots

## 2026-12-05 16:38: The jacket's zips, pockets, flaps, welts, stitching, studs, cuff edges and seams are now real 3D geometry, not just drawn in its textures

- Objects: new Player_JacketTrim (34094 triangles, textures Player_JacketTrim_*); Player_Jacket now 72692 triangles (same textures); Player_Metal is only the buckle and watch
- Built by: `make_player_jacket_trim.py`; `make_player_human.py` runs it too

To update:
- [x] Intro cinematic export (RefugeeGame/assets/scenes/IntroCine): `blender-launcher -b --python BlenderXPort/scenes/make_introcine_scene.py`
- [x] Intro cinematic close-up framing: `REFUGEE_CINE=1 REFUGEE_CINE_SHOTS="23,47,50,53"` and look at the shots

## 2026-12-05 16:16: Trainer laces replaced by two velcro straps: pale synthetic with stitched edges, ribbed chevron grip, glow strip, orange pull tip, velcro underneath

- Object: Player_Boots: 24672 faces (was 21120); new UVs, all Player_Boots_* textures rebaked
- Built by: `make_player_trainers.py`

To update:
- [x] Intro cinematic export (RefugeeGame/assets/scenes/IntroCine): `blender-launcher -b --python BlenderXPort/scenes/make_introcine_scene.py`
- [x] Intro cinematic close-up framing: `REFUGEE_CINE=1 REFUGEE_CINE_SHOTS="23,47,50,53"` and look at the shots (checked 19.6 and 21.5, where the feet are)

## 2026-12-05 16:09: Trainer laces are now flat crisp strips, criss-crossed between eyelets, in place of the padded bands

- Object: Player_Boots: 21120 faces (was 20000); new UVs, all Player_Boots_* textures rebaked
- Built by: `make_player_trainers.py`

To update:
- [x] Intro cinematic export (RefugeeGame/assets/scenes/IntroCine): `blender-launcher -b --python BlenderXPort/scenes/make_introcine_scene.py`
- [x] Intro cinematic close-up framing: `REFUGEE_CINE=1 REFUGEE_CINE_SHOTS="23,47,50,53"` and look at the shots (checked 19.6 and 21.5, where the feet are)

## 2026-12-05 16:03: New footwear: high-top sci-fi trainers (graphite knit, pale side blade, gunmetal heel shell, ankle strap, orange pull tab, glowing cyan strips) in place of the hiking boots

- Object: Player_Boots keeps its name and bones (shin, foot, toe); 20000 triangles, was 8000; new UVs
- Textures: all Player_Boots_* are new (2048), now with Player_Boots_Metallic and Player_Boots_Emission (the glow, strength 2.2)
- Built by: `make_player_trainers.py`; `make_player_human.py` runs it too

To update:
- [x] Intro cinematic export (RefugeeGame/assets/scenes/IntroCine): `blender-launcher -b --python BlenderXPort/scenes/make_introcine_scene.py`
- [x] Intro cinematic close-up framing: `REFUGEE_CINE=1 REFUGEE_CINE_SHOTS="23,47,50,53"` and look at the shots

## 2026-12-05 15:47: New head from a real human base (MakeHuman/MPFB, photo skin) in place of the sculpted one, then refined section by section: brows, lashes, lips, stubble shade, warmer skin, neck kept inside the collar

- Replaced: Player_Head, Player_Hair, brows and lashes; Player_Strands is gone; the eyeballs are the old ones, resized and moved to the new lids
- Objects: Player_Head, Player_Hair, Player_Brows, Player_Lashes (same rig and bone names)
- Textures: all Player_Head_*, Player_Hair_*, Player_Brows_*, Player_Lashes_* are new, on new UVs: drop cached copies
- Built by: `blender-launcher -b scenes/Characters/Player/Player_sculpt.blend --python BlenderXPort/scenes/make_player_human.py` (not yet part of the full rebuild)

To update:
- [x] Intro cinematic export (RefugeeGame/assets/scenes/IntroCine): `blender-launcher -b --python BlenderXPort/scenes/make_introcine_scene.py`
- [x] Intro cinematic close-up framing: `REFUGEE_CINE=1 REFUGEE_CINE_SHOTS="23,47,50,53"` and look at the shots

## 2026-12-05 14:15: Skin darker, much more even and far less red, with pores big enough to see (head and hands); hairline feathered (Player_Strands_BaseColor now 1280x1024). Replaces the day's intermediate builds after 13:29

- Triangles: 150104
- Parts: Player_Head 26000, Player_Hair 3000, Player_Hand_L 7000, Player_Hand_R 7000, Player_Jacket 56000, Player_Shirt 4000, Player_Pants 14000, Player_Belt 1500, Player_Boots 8000, Player_Metal 2500, Player_Strands 8712, Player_Eye_L 960, Player_Eye_R 960
- Bones: 54 deforming, 63 in all
- Height: 1.786 m
- Joint head: (0.0000, 0.0140, 1.5750)
- Joint eye.L: (0.0322, -0.0690, 1.6620)
- Joint eye.R: (-0.0322, -0.0690, 1.6620)
- Also changed outside the character: the cinematic's face light (softer, less orange, 160 W) and close-up focus; the engine's sky light on skin (soft, weak reflection), which needs a game build from 14:00 on 2026-12-05 or later

To update:
- [x] Intro cinematic export (RefugeeGame/assets/scenes/IntroCine): `blender-launcher -b --python BlenderXPort/scenes/make_introcine_scene.py`
- [x] Intro cinematic close-up framing: `REFUGEE_CINE=1 REFUGEE_CINE_SHOTS="23,47,50,53"` and look at the shots

## 2026-12-05 13:29: Hair now uses the engine's new hair shader: two direction maps added (Player_Hair_Flow.png, Player_Strands_Flow.png). No change to mesh, rig or colour textures.

- Needs: a game build from 2026-12-05 or later (a material is hair when a _Flow map sits beside its colour map)
- Cinematic: the two maps were copied into its textures folder by hand, no re-export; close-ups at 47 s and 53 s checked

To update:
- [x] Intro cinematic export (RefugeeGame/assets/scenes/IntroCine): `blender-launcher -b --python BlenderXPort/scenes/make_introcine_scene.py`
- [x] Intro cinematic close-up framing: `REFUGEE_CINE=1 REFUGEE_CINE_SHOTS="23,47,50,53"` and look at the shots

## 2026-12-05 12:37: Less uncanny face: eyeball occlusion map (Player_Eye_AO), lip colour covers the whole lower lip and lips less glossy, redder nose/cheeks/ears

- Triangles: 150104
- Parts: Player_Head 26000, Player_Hair 3000, Player_Hand_L 7000, Player_Hand_R 7000, Player_Jacket 56000, Player_Shirt 4000, Player_Pants 14000, Player_Belt 1500, Player_Boots 8000, Player_Metal 2500, Player_Strands 8712, Player_Eye_L 960, Player_Eye_R 960
- Bones: 54 deforming, 63 in all
- Height: 1.785 m
- Joint head: (0.0000, 0.0140, 1.5750)
- Joint eye.L: (0.0322, -0.0690, 1.6620)
- Joint eye.R: (-0.0322, -0.0690, 1.6620)

To update:
- [x] Intro cinematic export (RefugeeGame/assets/scenes/IntroCine): `blender-launcher -b --python BlenderXPort/scenes/make_introcine_scene.py`
- [x] Intro cinematic close-up framing: `REFUGEE_CINE=1 REFUGEE_CINE_SHOTS="23,47,50,53"` and look at the shots

## 2026-12-05 12:23: Smaller cheekbones: the cheekbone form shrunk and set back, the cheeks below the eyes narrowed

- Triangles: 150104
- Parts: Player_Belt 1500, Player_Boots 8000, Player_Eye_L 960, Player_Eye_R 960, Player_Hair 3000, Player_Hand_L 7000, Player_Hand_R 7000, Player_Head 26000, Player_Jacket 56000, Player_Metal 2500, Player_Pants 14000, Player_Shirt 4000, Player_Strands 8712
- Bones: 54 deforming, 63 in all
- Height: 1.785 m
- Joint head: (0.0000, 0.0140, 1.5750)
- Joint eye.L: (0.0322, -0.0690, 1.6620)
- Joint eye.R: (-0.0322, -0.0690, 1.6620)

To update:
- [x] Intro cinematic export (RefugeeGame/assets/scenes/IntroCine): `blender-launcher -b --python BlenderXPort/scenes/make_introcine_scene.py`
- [x] Intro cinematic close-up framing: `REFUGEE_CINE=1 REFUGEE_CINE_SHOTS="23,47,50,53"` and look at the shots

## 2026-12-05 12:23: Head rework toward the realistic reference: beard removed (stubble shadow only), hair dark and slicked back, head reshaped (chin, jaw, brow, nose, lips), neck shortened (head, hair and eyes 3 cm lower), hazel-green eyes

- Triangles: 150104
- Parts: Player_Belt 1500, Player_Boots 8000, Player_Eye_L 960, Player_Eye_R 960, Player_Hair 3000, Player_Hand_L 7000, Player_Hand_R 7000, Player_Head 26000, Player_Jacket 56000, Player_Metal 2500, Player_Pants 14000, Player_Shirt 4000, Player_Strands 8712
- Bones: 54 deforming, 63 in all
- Height: 1.785 m
- Joint head: (0.0000, 0.0140, 1.5750)
- Joint eye.L: (0.0322, -0.0690, 1.6620)
- Joint eye.R: (-0.0322, -0.0690, 1.6620)

To update:
- [x] Intro cinematic export (RefugeeGame/assets/scenes/IntroCine): `blender-launcher -b --python BlenderXPort/scenes/make_introcine_scene.py`
- [x] Intro cinematic close-up framing: `REFUGEE_CINE=1 REFUGEE_CINE_SHOTS="23,47,50,53"` and look at the shots

