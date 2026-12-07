# PlayerHuman: problems the old player had, and how this one avoids them

The old player (`scenes/Characters/Player`, an SDF sculpt) looked like a mannequin. Each item below is a cause found on it.
Every change to this head is checked against the whole list, at the close renders and (once in the game) the
cinematic close-ups.

| # | Old problem | Cause | Rule here |
|---|-------------|-------|-----------|
| 1 | Rubbery, inflated "dummy" shapes | the face was built from blended ellipsoids and cones | change the shape only with MakeHuman's anatomical targets or light sculpt corrections on the real mesh; no added blobs |
| 2 | Skin read as paint or as nothing | colour from layered procedural noise | colour from photographic skin textures only; any extra (stubble shadow) comes from photo texture too, never noise |
| 3 | "Sticker" eyes | eyeballs lit fully under the lids, no lid shadow, no visible lash line | real lid shapes; eyeball occlusion baked; check the lash line and catchlight in every close render |
| 4 | Plastic lips | too glossy, colour zone missing the lower lip | lips from the skin photo; roughness at least 0.45 |
| 5 | Spiky / helmet hair that looked plastic or clay | thick lifted cards with a generic surface shader, sharp edge | real strands (curves) with a dedicated hair shader: Blender's Principled Hair BSDF for renders, and an anisotropic hair model (two shifted highlights along the strand, Marschner/Kajiya-Kay style) in the engine; soft hairline; compare outline and sheen with the reference |
| 6 | One flat skin tone | weak colour zoning | keep the photo's natural redness (nose, cheeks, ears) and the stubble shadow |
| 7 | Flat mask in the game's shade | no shaped light on the face | the cinematic's face key keeps its soft shadows; check in the game, not only in Blender |
| 8 | Drifting from the reference | many changes at once | one change at a time, rendered beside the reference and the previous step |
