#!/usr/bin/env python3
"""Cuts the face into sections (forehead, brows and eyes, nose, mouth, jaw and cheek, ear and hairline) from an in-game
close-up and from the reference picture, and sets them side by side, so each can be worked on and judged by itself.

  python3 BlenderXPort/scenes/face_sections.py <game frame.png> <reference.png> <out.png>

The game frame is the cinematic at 53 s (REFUGEE_CINE=1 REFUGEE_CINE_SHOTS="53"), 1440x960. Sections are boxes in each
picture's own pixels, found by eye on that framing and on the reference: if the shot or the reference changes, so must they.
The reference faces the other way, so it is mirrored first.
"""

import sys

from PIL import Image, ImageDraw, ImageOps

GAME = {"forehead": (745, 205, 965, 325), "eyes and brows": (785, 320, 965, 390), "nose": (845, 360, 945, 460),
        "mouth": (830, 455, 935, 530), "jaw and cheek": (690, 420, 870, 580), "ear and hairline": (640, 260, 780, 430)}
# fractions of the mirrored reference
REFERENCE = {"forehead": (0.40, 0.17, 0.74, 0.34), "eyes and brows": (0.46, 0.32, 0.74, 0.43), "nose": (0.56, 0.38, 0.72, 0.54),
             "mouth": (0.52, 0.52, 0.70, 0.64), "jaw and cheek": (0.30, 0.46, 0.60, 0.72), "ear and hairline": (0.22, 0.27, 0.43, 0.55)}
CELL = (480, 300)


def main(game_path, reference_path, out):
    game = Image.open(game_path).convert("RGB")
    reference = ImageOps.mirror(Image.open(reference_path).convert("RGB"))
    sheet = Image.new("RGB", (CELL[0] * 4, CELL[1] * 3), (30, 30, 30))
    for i, name in enumerate(GAME):
        x, y = (i % 2) * CELL[0] * 2, (i // 2) * CELL[1]
        l, t, r, b = REFERENCE[name]
        crops = (game.crop(GAME[name]), reference.crop((int(l * reference.width), int(t * reference.height), int(r * reference.width), int(b * reference.height))))
        for k, crop in enumerate(crops):
            sheet.paste(ImageOps.pad(crop, CELL, color=(30, 30, 30)), (x + k * CELL[0], y))
        ImageDraw.Draw(sheet).text((x + 6, y + 4), f"{name}: game | reference", fill=(255, 255, 0))
    sheet.save(out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
