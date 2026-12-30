# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Deterministic synthetic PNG fixtures with known answers (S5 vision, plan §C-EXPECT E1).

Usage: make_fixtures.py --out DIR [--geometry]

Squares (each side a multiple of patch*merge = 40, so the pad rule adds no rows):
  img256   solid red             320x320  n_merged  64 (257 ViT rows with CLS)
  img576   large digit "7"       480x480  n_merged 144 (577)
  img1024  blue circle on white  640x640  n_merged 256 (1025)
With --geometry (RT-42) it also writes the pad / RGBA fixtures:
  img_pad   RGB colour gradient  300x220  ceil grid 6x8 -> n_merged 48 (193), pixels 3x240x320
  img_rgba  RGBA alpha gradient  100x60   ceil grid 2x3 -> n_merged  6 (25),  pixels 3x80x120
Writes fixtures.json (`[{name, prompt, expect_regex}]`, the 3 squares only) and, with --geometry,
geometry.json (`[{name, w, h, n_merged}]`, no answer regex). Standard library only (zlib PNG writer, no
PIL: the cases run it with the box's system python under -I), no random state: two runs write identical bytes.
"""

import argparse
import json
import math
import os
import struct
import sys
import zlib

PATCH_MERGE = 40

# (name, side px, prompt, expect_regex); prompts equal manifests/inkling2_mini.json `vision.prompts`.
SQUARES = [
    ("img256", 320, "What colour is this image? Answer with one word.", "(?i)\\bred\\b"),
    ("img576", 480, "Which digit is shown in this image? Answer with the digit only.", "\\b7\\b"),
    ("img1024", 640, "What shape is drawn in this image, and what colour is it?", "(?is)(?=.*circle)(?=.*blue)"),
]
GEOMETRY = [("img_pad", 300, 220), ("img_rgba", 100, 60)]


def n_merged(w, h):
    """Post-merge image tokens of a w x h image: ceil grid of 40 px tiles (pad, no resize)."""
    return math.ceil(h / PATCH_MERGE) * math.ceil(w / PATCH_MERGE)


class Img:
    """Minimal 8-bit RGB / RGBA raster: (w, h, channels, rows of pixel tuples)."""

    def __init__(self, w, h, px):
        self.w, self.h = w, h
        self.rows = [[px(x, y) for x in range(w)] for y in range(h)]
        self.channels = len(self.rows[0][0])


def inside_convex(poly, x, y):
    """Point (x, y) inside or on the convex polygon `poly` (any winding)."""
    sign = 0
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        c = (x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)
        if c:
            if sign and (c > 0) != (sign > 0):
                return False
            sign = c
    return True


def draw_red(side):
    return Img(side, side, lambda x, y: (220, 20, 20))


def draw_seven(side):
    s = side / 480.0

    def p(x, y):
        return (round(x * s), round(y * s))

    # top bar and a thick diagonal stem: a "7" built from two polygons (no font dependency)
    polys = [[p(120, 80), p(360, 80), p(360, 140), p(120, 140)], [p(300, 80), p(365, 80), p(215, 400), p(150, 400)]]
    return Img(side, side, lambda x, y: (0, 0, 0) if any(inside_convex(q, x, y) for q in polys) else (255, 255, 255))


def draw_circle(side):
    m = side // 5
    c, r = side / 2.0, (side - 2 * m) / 2.0
    return Img(side, side, lambda x, y: (30, 60, 220) if (x + 0.5 - c) ** 2 + (y + 0.5 - c) ** 2 <= r * r else (255, 255, 255))


def draw_pad(w, h):
    return Img(w, h, lambda x, y: ((x * 255) // (w - 1), (y * 255) // (h - 1), ((x + y) * 255) // (w + h - 2)))


def draw_rgba(w, h):
    return Img(w, h, lambda x, y: (200, 60, 60, (x * 255) // (w - 1)))


def png_bytes(img):
    """PNG of `img`: 8-bit truecolour (RGB, colour type 2) or truecolour+alpha (RGBA, 6), filter 0, zlib level 6."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ctype = {3: 2, 4: 6}[img.channels]
    raw = b"".join(b"\x00" + bytes(v for px in row for v in px) for row in img.rows)
    ihdr = struct.pack(">IIBBBBB", img.w, img.h, 8, ctype, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


def save_png(img, path):
    with open(path, "wb") as f:
        f.write(png_bytes(img))


def write_fixtures(out, geometry=False):
    os.makedirs(out, exist_ok=True)
    draws = {"img256": draw_red, "img576": draw_seven, "img1024": draw_circle}
    fixtures = []
    for name, side, prompt, rx in SQUARES:
        save_png(draws[name](side), os.path.join(out, f"{name}.png"))
        fixtures.append({"name": name, "prompt": prompt, "expect_regex": rx})
    with open(os.path.join(out, "fixtures.json"), "w", encoding="utf-8") as f:
        json.dump(fixtures, f, indent=1)
        f.write("\n")
    rows = []
    if geometry:
        for name, w, h in GEOMETRY:
            save_png(draw_pad(w, h) if name == "img_pad" else draw_rgba(w, h), os.path.join(out, f"{name}.png"))
            rows.append({"name": name, "w": w, "h": h, "n_merged": n_merged(w, h)})
        with open(os.path.join(out, "geometry.json"), "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)
            f.write("\n")
    return fixtures, rows


VIDEO_FRAMES = 4  # two temporal groups at temporal_patch_size 2 (Qwen4 / Qwen3.6 video_frames fixture)
MAX_VIDEO_FRAMES = 768  # laiath-api schema.rs MAX_VIDEO_FRAMES
VIDEO_SIDE = 320  # multiple of patch*merge for both families (40 and 32)
VIDEO_PROMPT = "What colour is this video? Answer with one word."
VIDEO_REGEX = "(?i)\\bred\\b"


def write_q4v_fixtures(out, frames=VIDEO_FRAMES):
    """Qwen4 vision extras: `vid0..vid<n-1>.png` (solid red, shade drifts per frame so frames differ and the two
    temporal groups hash differently), `blank.png` (white, the blank-image control) and `video.json`
    (`{name, prompt, expect_regex, frames, fps}`). Deterministic like write_fixtures."""
    os.makedirs(out, exist_ok=True)
    names = []
    for k in range(frames):
        name = f"vid{k}"
        save_png(Img(VIDEO_SIDE, VIDEO_SIDE, lambda x, y, k=k: (220 - 6 * (k % 8), 20 + 4 * (k % 8), 20 + (k // 8) % 200)), os.path.join(out, name + ".png"))
        names.append(name)
    save_png(Img(VIDEO_SIDE, VIDEO_SIDE, lambda x, y: (255, 255, 255)), os.path.join(out, "blank.png"))
    video = {"name": "video4", "prompt": VIDEO_PROMPT, "expect_regex": VIDEO_REGEX, "frames": names, "fps": 2.0}
    with open(os.path.join(out, "video.json"), "w", encoding="utf-8") as f:
        json.dump(video, f, indent=1)
        f.write("\n")
    return video


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--q4v", action="store_true", help="also write the 4-frame video list, video.json and blank.png (Qwen4 vision legs)")
    ap.add_argument("--frames", type=int, default=VIDEO_FRAMES, help="frame count of the --q4v video (1..768, the API limit)")
    ap.add_argument("--geometry", action="store_true", help="also write img_pad.png, img_rgba.png and geometry.json (RT-42)")
    a = ap.parse_args(argv)
    fixtures, rows = write_fixtures(a.out, a.geometry)
    if a.q4v:
        if not 1 <= a.frames <= MAX_VIDEO_FRAMES:
            ap.error(f"--frames must be in 1..{MAX_VIDEO_FRAMES}")
        write_q4v_fixtures(a.out, a.frames)
    total = sum(n_merged(s, s) for _, s, _, _ in SQUARES) + sum(r["n_merged"] for r in rows)
    print(f"FIXTURES dir={a.out} images={len(fixtures) + len(rows)} n_merged_total={total} ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
