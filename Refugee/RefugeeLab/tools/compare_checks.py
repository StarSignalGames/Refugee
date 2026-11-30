"""Compares a traced render with the rasteriser's reference for the Raytracing Checks scene.

Usage: python compare_checks.py <traced.png> <raster.png>

The rasteriser (RT_OFF=1) is the reference. For each feature's region (in the 1280 x 720 shot) the
script prints the mean absolute difference per channel (0-255) and the mean luminance of each render,
then checks each against a tolerance. Pure Python: it decodes 8-bit RGB and RGBA PNGs itself, so it
needs no packages.
"""

import struct
import sys
import zlib

# Regions as (name, x0, y0, x1, y1, tolerance). The tolerance is the largest mean difference
# (0-255 per channel) the region may show and still match the rasteriser.
REGIONS = [
    ("alpha mask (holes and panel)", 255, 158, 502, 392, 12.0),
    ("glass pane over the brick cube", 776, 168, 1056, 440, 12.0),
    ("emissive panel", 558, 18, 722, 188, 12.0),
    ("floor lit by the emitter and the sphere light", 0, 450, 1280, 700, 12.0),
    ("whole frame", 0, 0, 1280, 720, 8.0),
]


def read_png(path):
    """Returns (width, height, channels, rows) for an 8-bit RGB or RGBA PNG."""
    with open(path, 'rb') as f:
        data = f.read()
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError(f'{path} is not a PNG')
    pos = 8
    width = height = channels = None
    idat = []
    while pos < len(data):
        length, = struct.unpack('>I', data[pos:pos + 4])
        tag = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if tag == b'IHDR':
            width, height, depth, colour, _, _, interlace = struct.unpack('>IIBBBBB', body)
            if depth != 8 or interlace != 0 or colour not in (2, 6):
                raise ValueError(f'{path}: only 8-bit RGB/RGBA, non-interlaced PNGs are read')
            channels = 3 if colour == 2 else 4
        elif tag == b'IDAT':
            idat.append(body)
        elif tag == b'IEND':
            break
    raw = zlib.decompress(b''.join(idat))
    stride = width * channels
    rows = []
    prev = bytearray(stride)
    offset = 0
    for _ in range(height):
        kind = raw[offset]
        line = bytearray(raw[offset + 1:offset + 1 + stride])
        offset += 1 + stride
        for i in range(stride):
            left = line[i - channels] if i >= channels else 0
            up = prev[i]
            upleft = prev[i - channels] if i >= channels else 0
            if kind == 1:
                line[i] = (line[i] + left) & 0xFF
            elif kind == 2:
                line[i] = (line[i] + up) & 0xFF
            elif kind == 3:
                line[i] = (line[i] + (left + up) // 2) & 0xFF
            elif kind == 4:
                p = left + up - upleft
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - upleft)
                pred = left if pa <= pb and pa <= pc else (up if pb <= pc else upleft)
                line[i] = (line[i] + pred) & 0xFF
        rows.append(line)
        prev = line
    return width, height, channels, rows


def region_stats(image, box):
    width, _, channels, rows = image
    x0, y0, x1, y1 = box
    sums = [0.0, 0.0, 0.0]
    lum = 0.0
    count = 0
    for y in range(y0, y1):
        row = rows[y]
        for x in range(x0, x1):
            i = x * channels
            r, g, b = row[i], row[i + 1], row[i + 2]
            sums[0] += r
            sums[1] += g
            sums[2] += b
            lum += 0.2126 * r + 0.7152 * g + 0.0722 * b
            count += 1
    return [s / count for s in sums], lum / count


def diff_stats(a, b, box):
    x0, y0, x1, y1 = box
    total = [0.0, 0.0, 0.0]
    count = 0
    for y in range(y0, y1):
        ra, rb = a[3][y], b[3][y]
        for x in range(x0, x1):
            i = x * a[2]
            j = x * b[2]
            for c in range(3):
                total[c] += abs(ra[i + c] - rb[j + c])
            count += 1
    return sum(total) / (3 * count)


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    traced = read_png(sys.argv[1])
    raster = read_png(sys.argv[2])
    if (traced[0], traced[1]) != (raster[0], raster[1]):
        print(f'size differs: traced {traced[0]}x{traced[1]}, raster {raster[0]}x{raster[1]}')
        return 2
    failures = 0
    print(f'{"region":46} {"mean |diff|":>12} {"lum traced":>11} {"lum raster":>11}  result')
    for name, x0, y0, x1, y1, tolerance in REGIONS:
        box = (x0, y0, x1, y1)
        mean_diff = diff_stats(traced, raster, box)
        _, lum_t = region_stats(traced, box)
        _, lum_r = region_stats(raster, box)
        ok = mean_diff <= tolerance
        failures += 0 if ok else 1
        print(f'{name:46} {mean_diff:12.2f} {lum_t:11.1f} {lum_r:11.1f}  {"PASS" if ok else "FAIL"} (<= {tolerance})')
    print(f'{len(REGIONS) - failures} of {len(REGIONS)} regions match the rasteriser')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
