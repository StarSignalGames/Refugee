"""The readability check of the level style guide (LEVEL_STYLE.md, rules R1-R3): does a level shot read by value alone?

For each screenshot it writes a sheet of four panels: the shot, its greyscale, the squint (shrunk and blurred: the big
shapes only) and the value bands (the greys cut into five steps). Look at the greyscale and the squint: the route (where he
walks, the edges he grabs) must stand out, and the shape of the level must still be obvious.

It also prints, per shot, how the greys spread over the five bands (a shot crowded into one band is flat), and, for any
regions you name, how strongly each stands out from what is around it.

Run (plain Python 3 with Pillow, no Blender):
    python3 -I BlenderXPort/scenes/level_value_check.py SHOT.png [SHOT2.png ...] [--out DIR]
        [--route x0,y0,x1,y1 ...]

    --route  a region that should pop (fractions of the image, 0..1, from the top left), e.g. the ground he walks on or a
             ledge he must see. Its contrast against a ring around it is reported: at least 0.15 (on a 0..1 grey scale)
             passes. Give it once per region; the same regions are checked on every shot.

Game shots: `REFUGEE_LEVEL=level1_verdant REFUGEE_LEVEL_SHOTS="6,36:0:crawl"` saves them (see RefugeeGame's gameplay state).
"""

import argparse
import os
import sys

from PIL import Image, ImageFilter, ImageOps

BANDS = 5
ROUTE_PASS = 0.15
CROWDED = 0.6          # more than this share of the shot in one band reads flat


def luminance(image):
    """Perceived grey (Rec. 709 weights on the sRGB values, as a painter's value)."""
    return image.convert("RGB").convert("L", (0.2126, 0.7152, 0.0722, 0))


def squint(grey):
    w, h = grey.size
    small = grey.resize((max(w // 16, 1), max(h // 16, 1)), Image.BOX).filter(ImageFilter.GaussianBlur(1.2))
    return small.resize((w, h), Image.BILINEAR)


def banded(grey):
    step = 256 // BANDS
    return grey.point(lambda v: min(v // step, BANDS - 1) * (255 // (BANDS - 1)))


def band_shares(grey):
    hist = grey.histogram()
    total = sum(hist)
    step = 256 // BANDS
    shares = [0.0] * BANDS
    for v, n in enumerate(hist):
        shares[min(v // step, BANDS - 1)] += n / total
    return shares


def mean(grey, box):
    region = grey.crop(box)
    hist = region.histogram()
    n = sum(hist)
    return sum(v * c for v, c in enumerate(hist)) / max(n, 1) / 255.0


def route_contrast(grey, frac):
    """The region's mean grey against a ring around it (as wide as half the region, inside the image)."""
    w, h = grey.size
    x0, y0, x1, y1 = int(frac[0] * w), int(frac[1] * h), int(frac[2] * w), int(frac[3] * h)
    pad_x, pad_y = max((x1 - x0) // 2, 4), max((y1 - y0) // 2, 4)
    outer = (max(x0 - pad_x, 0), max(y0 - pad_y, 0), min(x1 + pad_x, w), min(y1 + pad_y, h))
    inner = mean(grey, (x0, y0, x1, y1))
    o = grey.crop(outer)
    hist_o = o.histogram()
    hist_i = grey.crop((x0, y0, x1, y1)).histogram()
    ring = [a - b for a, b in zip(hist_o, hist_i)]
    n = sum(ring)
    around = sum(v * c for v, c in enumerate(ring)) / max(n, 1) / 255.0
    return inner, around


def sheet(shot, grey):
    panels = [shot.convert("RGB"), ImageOps.grayscale(grey).convert("RGB"), squint(grey).convert("RGB"), banded(grey).convert("RGB")]
    w, h = panels[0].size
    scale = min(1.0, 900 / w)
    size = (int(w * scale), int(h * scale))
    panels = [p.resize(size, Image.LANCZOS) for p in panels]
    out = Image.new("RGB", (size[0] * 2, size[1] * 2))
    for i, p in enumerate(panels):
        out.paste(p, ((i % 2) * size[0], (i // 2) * size[1]))
    return out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("shots", nargs="+")
    ap.add_argument("--out", default=None, help="where the sheets go (default: beside each shot)")
    ap.add_argument("--route", action="append", default=[], help="x0,y0,x1,y1 as fractions")
    args = ap.parse_args(argv)
    routes = [tuple(float(v) for v in r.split(",")) for r in args.route]
    failed = False
    for path in args.shots:
        shot = Image.open(path)
        grey = luminance(shot)
        out_dir = args.out or os.path.dirname(os.path.abspath(path))
        os.makedirs(out_dir, exist_ok=True)
        name = os.path.splitext(os.path.basename(path))[0]
        target = os.path.join(out_dir, f"{name}_values.png")
        sheet(shot, grey).save(target)
        shares = band_shares(grey)
        print(f"{name}: sheet {target}")
        print("  value bands (dark..light): " + "  ".join(f"{s * 100:4.0f}%" for s in shares))
        if max(shares) > CROWDED:
            print(f"  FLAT: {max(shares) * 100:.0f}% of the shot is in one value band")
            failed = True
        for i, r in enumerate(routes):
            inner, around = route_contrast(grey, r)
            diff = abs(inner - around)
            verdict = "ok" if diff >= ROUTE_PASS else "WEAK"
            failed |= diff < ROUTE_PASS
            print(f"  route {i + 1} {r}: {inner:.2f} against {around:.2f} around it, contrast {diff:.2f} {verdict}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
