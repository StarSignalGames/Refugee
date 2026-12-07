# Level art style guide

How every level scene is built (`make_level*.py`). The goal: **a level is a place, not a cross-section.** The camera looks
at a thin strip where the game is played, but the world must read as carrying on in every direction: toward the camera,
away from it, above and below. Nothing the camera can see may end in a flat cut face.

Reference: Flashback's jungle (1992). Mossy branches round off and droop instead of stopping; big leaves and a trunk pass in
front of the action; the trees behind continue up and back into haze.

Sources this is built on: Frozenbyte's level art guidelines for Trine
([Composition](https://wiki.frozenbyte.com/index.php/Level_Art:_Composition),
[Color and Lighting](https://wiki.frozenbyte.com/index.php/Level_Art:_Color_and_Lighting),
[Gameplay issues](https://wiki.frozenbyte.com/index.php/Level_Art:_Level_Art_Related_Gameplay_Issues)), and the
fade/dither/silhouette survey for foreground occluders
([Automaton](https://automaton-media.com/en/news/do-you-make-the-tree-fade-or-show-the-characters-silhouette-game-developers-discuss-best-way-to-depict-foreground-objects/)).

Coordinates are the design spec's: metres, +X right (progress), +Y up, **+Z into the screen** (the play plane is Z 0; the
camera sits at negative Z, about 16 m out).

---

## 1. Depth bands

Every object belongs to one band (the spec's gameplay plane is the P band). The band says how close it is, what it may do and how it is lit and coloured.

The ranges follow the Level 1 design spec's depth layers (foreground −8 to −2, gameplay −1 to +1, near midground +2 to
+15, far midground +15 to +80, backdrop +80 to +2000), with the foreground split in two.

| Band | Z (m) | What lives here | Detail | Value / contrast |
|---|---|---|---|---|
| **F2 near foreground** | −8 … −5 | Huge silhouettes: leaf fronds, a trunk, hanging vines, the curl of a root. Seen big and partly cropped by the frame. | Low (shape only) | Darkest, low saturation, almost silhouette |
| **F1 foreground** | −5 … −2 | Leaves, vines, branch tips, ferns on the near lip, roots and logs spilling over edges. May cross in front of the player briefly. | Medium | Darker than the play band, cooler |
| **P play band** | −1 … +1 (art may spill to ±2) | Everything he stands on, grabs or touches (all collision lives here, Z −1 to +1), and the dressing right on it. | Highest | Highest contrast in the frame: the route must pop |
| **M1 near set** | +2 … +15 | The play band's continuation: the trunk a platform grows from, the ground going back into a bank, roots, rocks, the far side of the stream. | High | A step lower contrast than P |
| **M2 mid set** | +15 … +80 | Canopy layers, other trees, cliffs, waterfalls, ruins: things that tie the level into a world. | Medium | Lower contrast, picking up the fog colour |
| **B far** | +80 … +2000 | Spires, floating islands, sky, suns, the planetary ring. Impostors and cards are allowed here (spec). | Low | Lowest contrast; in the sky's hue (haze) |

Rules:

- **B1. Every screen has all six bands.** A shot with nothing in F1/F2 or nothing in M1 is unfinished.
- **B2. Bands stay separate.** Nothing in M1/M2 may look as if it sits on the play plane (a background rock at the same
  value and size as a platform is a lie the player will try to stand on). Separate them by value, scale and fog.
- **B3. Contrast falls with distance.** Each band back has less contrast and more of the fog/sky colour than the one in
  front. Fog may hide structure that must not read as gameplay (a branch that looks like a ledge).
- **B4. Distant scale.** Things in M2/B read smaller than expected: up to about 20% oversize is fine; more only if fog
  hides the texel stretch and the silhouette still reads.

## 2. Edges: nothing ends in a cut face

- **E1. No flat face toward the camera.** Ground, platforms, logs, rocks, walls: the camera never sees a flat end, a
  sawn ring or a box front. (The current log with its heartwood rings, and the stone block's front, are exactly what this
  rule forbids.)
- **E2. The near edge curves away and overhangs.** The walkable top runs to about Z −1.2, then the form **rolls over and
  down, and tucks back under** (a belly), so its lowest visible part is further from the camera than its top lip. Radius of
  the roll at least 0.4 m (0.8 m for ground). Dress the roll: moss drapes, roots, ferns and vines spilling over it into F1.
  **The camera looks level** (16 m out, 1.5 m above him), so a face that merely leans back is still seen full on. The tuck
  must be a real overhang: under the lip the ground runs back as a shelf about 1.3 m thick, and below it is a dark hollow
  (the `DEEP` material) with roots and stones in it. The light walk line between the dark bank behind and the dark hollow
  below is what makes the route pop (R1).
- **E3. The far edge continues.** Behind the play band the form keeps going into M1: ground rises or falls into the
  bank behind, a platform is a branch of a trunk that stands in M1, a log runs back and is half buried. **Ask "where does
  this come from?" for every piece**, and build that.
- **E4. Organic outlines.** No 90° corners and no long straight lines in big shapes, seen from the camera or from above.
  Vary the edge: lumps, dips, roots, a broken lip.
- **E5. Art matches collision where it matters.** Exactly on the walk line and the grab corners (art smaller than the
  collision floats him, larger swallows his feet). Everywhere else the art may bulge and wander. A ledge he can grab gets a
  clean, readable corner; if rock cannot give one, use a man-made or wooden piece (a beam, a lip of the pod's hull).
- **E6. Material follows shape.** Long thin spans are wood or root; heavy masses are rock and sit on something; nothing
  heavy floats unsupported overhead.
- **E7. Walls do not run toward the camera.** A long straight wall perpendicular to the plane looks like a stage flat.
  Break it with openings, roots, holes the camera can see (and pass) through.

## 3. Foreground (F1, F2): Flashback-heavy, never hiding play

- **F1. Use it a lot.** Big leaves, trunks, hanging vines and roots in front of the action on most screens, passing
  across as he moves (they parallax fastest, which sells the depth).
- **F2. The player is always readable.** He may be crossed by foreground only briefly (a stride or two) and never at a
  ledge, a gap edge, a hazard or a prompt. Ledges, triggers and hazards are never covered.
- **F3. The safety net.** Foreground meshes near the line from the camera to him dither out in a soft circle around him
  to 30% opacity, as the spec asks (engine feature to add: `rf_occluder` on F1/F2 objects). This is a net, not a licence: placement (F2) comes first. Fully
  fading foreground is reserved for secrets.
- **F4. Darker and quieter than the play band.** Foreground is dark, low saturation and low detail, so it frames rather
  than competes. It never uses gameplay colours (the cyan of tech, the bloom's glow).
- **F5. Framing.** Use foreground to frame the start and end of a section and to point along the route (leaves arching
  toward where he should go).

## 4. Background (M1, M2, B): layered 3D sets

- **D1. Real 3D layers** in M1 and M2, each a set of meshes, not painted cards; cards and impostors only in B (past 80 m).
- **D2. Continuations first.** M1 is mostly the play band's own continuation (trunks, banks, roots): build it before
  adding anything new.
- **D3. Big shapes first.** Compose with the large value shapes (sky, canopy masses, cliff faces) before small ones.
- **D4. Low noise.** Background is calm and low contrast; busy detail behind him steals the eye from the route.
- **D5. Tie the layers together.** Vines that hang from B into M1, a trunk that rises from M1 into the canopy in B, a path
  that bends from the play band into M2: the layers belong to one world.
- **D6. Paths bend away.** At a section's start and end, the way (a path, a stream, a root) turns into the depth instead
  of stopping at the screen edge.

## 5. Readability

- **R1. The route pops by value.** The walkable surface and grab edges are the strongest value contrast in their part of
  the screen: light route against dark surroundings or the reverse. Where he cannot go is darker at the edges.
- **R2. Greyscale test.** Every section is checked in greyscale (`level_value_check.py`). If the route does not read in
  greys it will not read in colour.
- **R3. Squint test.** Blurred and shrunk, the shape of the level (where the ground is, where the gaps are, which way to
  go) must still be obvious.
- **R4. Focal points** at each section's beginning and end (a light, an opening, a landmark).
- **R5. Variety without grids.** Mix large, medium and small; primary, secondary and tertiary shapes; leave quiet areas.
  No piece repeats so that a pattern shows.

## 6. The kit, and unique sections

Levels are built from a kit of parametric pieces in `BlenderXPort/scenes/level_kit.py`, so the rules
above are built in rather than re-done by hand. Each piece takes its size and a seed and makes a variant, so repeats never
look the same.

### 6.1 Piece list

Pieces marked ✓ are built; the rest are planned.

| Piece | Band | Parameters | What it makes |
|---|---|---|---|
| ✓ `ground_run(x0, x1, top)` | P → M1 | lip radius, belly depth, bank rise behind, material (soil, pebble, stone) | Walkable ground whose near edge rolls over and tucks under (E2) and whose far side runs back into a bank in M1 (E3) |
| `ground_drop(x, top, bottom, side)` | P | radius, roots | The end of a ground run at a gap or a drop: a rounded, root-hung lip, not a wall face |
| ✓ `ledge_outcrop(x0, x1, top)` | P → M1 | rock/earth, moss cover, grab corners | A raised platform that grows out of a mass behind (rock, bank), clean grab corners (E5) |
| `branch_platform(x0, x1, top, trunk_z)` | P → M1 | thickness, droop, moss | A walkable branch growing from a trunk standing in M1, the tip curving and drooping toward the camera |
| ✓ `fallen_trunk(x0, x1, top)` | P → M1 | diameter, buried end, broken branches | A log that runs back into the depth at an angle and is half buried there: no sawn end ever faces the camera |
| `root_tangle(x0, x1, ...)` | P / F1 | count, thickness | Roots over edges, step roots, arches (as the crawl arch) |
| ✓ `stream_bed(x0, x1, bed_y)` + `stream_channel` | P → M2 | water depth, bend, widen | The floor of a water gap: a pebble bed with a rim hiding the water's edge, the stream winding back into the depth (D6) |
| ✓ `stepping_stone(x0, x1, top)` | P | depth | A flat-topped stone in water with its collider |
| ✓ `hollow_dressing(x0, x1, top)` | P | shelf | Roots and stones in the dark hollow under an overhang |
| ✓ `corner_dressing(x, top, side)` | P / F1 | | A wedged stone and roots at a rounded ground end |
| ✓ `underworld(x0, x1)` | M1 | depth | Dark earth behind the hollows and gaps, so nothing far shows through beneath the play band |
| ✓ `surface(x, z)` | (tool) | | Height of the built terrain at a point: planting goes onto the ground as built |
| `bank(x0, x1)` | M1 | height, profile | The slope or wall behind the play band, broken by roots and openings (E7) |
| ✓ `trunk(x, z, height)` | M1 / M2 | diameter, buttress roots, lean | Trees that platforms grow from, rising into the canopy (D5) |
| `canopy_mass(x, z, size)` | M2 / B | density | Big soft leaf masses: the large value shapes |
| `cliff(x0, x1, z)` | M2 / B | height, ledges | Far cliff faces |
| ✓ `fg_plants / fg_trunk / fg_vines` (planned: `fg_root_curl`) | F1 / F2 | lean, crop | Foreground silhouettes, tagged `rf_occluder` (F3) |
| ✓ `edge_dressing(path)` | P / F1 | density | Moss drape, ferns and vines along a lip so they spill over into F1 |
| `haze_card(z)` | B | colour | Fog/haze planes where the engine fog alone is not enough |

Every piece puts its meshes in the right collection (Terrain, Set, Plants, Foreground, Backdrop), and the ones in the play
band can also make their own collider (`collider=True`), so art and collision come from one call.

### 6.2 Unique sections, and how they join the kit

- **K1. A section may need something the kit does not have** (the pod, the archive grate, a one-off ruin, an unusual
  cave). Build it as a **unique section** in the level script: a function named for what it is
  (`def pod(...)`, `def root_arch(...)`), following every rule above.
- **K2. Once it is built and approved, it joins the kit.** Move it into `level_kit.py` as a parametric piece (sizes and
  seed as arguments, nothing tied to its old X position), add it to the piece list above with a line on what it makes, and
  make the level call it from the kit.
- **K3. Then it is reused, not copied.** Later sections and levels use the kit piece with new parameters (a second, longer
  root arch; the pod's hull as wreckage elsewhere). Nobody pastes the old code.
- **K4. If a reuse needs a new option, add the option to the kit piece**, keeping the old call working, rather than
  forking a copy.
- **K5. Keep the register.** The table in 6.1 is the register: a piece that is not listed there is not in the kit.

## 7. Checklist for a section

Before a section is done, look at it in game (`REFUGEE_LEVEL_SHOTS`, or a film) and run `level_value_check.py` on the
shots:

1. No flat face toward the camera anywhere on screen (E1).
2. Every near edge rolls over and tucks under; every far edge continues into M1 (E2, E3).
3. All six depth bands present; nothing in M1/M2 can be mistaken for a platform (B1, B2).
4. Foreground crosses the player only briefly and never at a ledge, gap, hazard or prompt (F2).
5. The route reads in the greyscale and the squint images (R2, R3).
6. Anything unique that was built has been added to the kit and its register (K2, K5).
