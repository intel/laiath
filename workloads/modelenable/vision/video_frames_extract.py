# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Turn local mp4 clips into `video_frames` frame lists: PNG frames plus `manifest.json` (schema `vl-video-fixtures/v1`).

Runs locally only (PyAV + Pillow), as `python -I video_frames_extract.py --src <dir> --out <dir>`.
`<dir>` holds `video/*.mp4` and `caption_prompt/*.txt`. The media are untrusted data: they are only read through PyAV,
nothing from the input directory is imported or executed.

Profiles (plan.md 5.1): `short` = 8 frames, longer side 448 px, every clip; `long` = 32 frames, longer side 640 px, the
first 2 clips by name. Frames are sampled uniformly over the decoded frame count, width and height are rounded down to a
multiple of 32. Output bytes are deterministic (fixed PNG settings, no metadata).

Last line: `VIDEO-FIXTURES clips=<n> short=<n> long=<n> ok` only when every clip decoded and the manifest validates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCHEMA = "vl-video-fixtures/v1"
PROFILES = {"short": {"frames": 8, "side": 448, "clips": None}, "long": {"frames": 32, "side": 640, "clips": 2}}
ALIGN = 32
CAPTION_FILE = "prompt_video_concrete.txt"
DETAIL_FILE = "prompt_detail_description.txt"


def sample_indices(total, n):
    """`n` non-decreasing source indices, uniform over [0, total - 1] (repeats only when total < n)."""
    if total <= 0:
        raise ValueError("no decoded frames")
    if n == 1:
        return [0]
    return [int(round(i * (total - 1) / (n - 1))) for i in range(n)]


def target_size(w, h, side):
    """(w, h) with the longer side scaled to `side`, aspect kept, each dimension rounded down to a multiple of 32."""
    m = max(w, h)
    tw = max(ALIGN, w * side // m // ALIGN * ALIGN)
    th = max(ALIGN, h * side // m // ALIGN * ALIGN)
    return tw, th


def decode(path, indices_for):
    """(fps, total, {source index: PIL image}) of the video stream; two passes so a long clip is never held whole.
    `indices_for(total)` returns the source indices to keep."""
    import av  # PyAV, local only

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate) if s.average_rate else 0.0
        total = sum(1 for _ in c.decode(video=0))
    want = set(indices_for(total))
    kept = {}
    with av.open(str(path)) as c:
        for k, fr in enumerate(c.decode(video=0)):
            if k in want:
                kept[k] = fr.to_image()
    return fps, total, kept


def write_clip(path, name, profile, out_dir):
    """Decode one clip into PNG frames under `out_dir`; the manifest row of that (clip, profile)."""
    from PIL import Image

    spec = PROFILES[profile]
    picked = {}

    def pick(total):
        picked["idx"] = sample_indices(total, spec["frames"])
        return picked["idx"]

    fps, total, kept = decode(path, pick)
    idx = picked["idx"]
    w0, h0 = next(iter(kept.values())).size
    tw, th = target_size(w0, h0, spec["side"])
    names = []
    for k, src in enumerate(idx):
        fname = f"{name}_{profile}_{k:02d}.png"
        img = kept[src].convert("RGB").resize((tw, th), Image.LANCZOS)
        img.save(Path(out_dir) / fname, format="PNG", compress_level=6, optimize=False)
        names.append(fname)
    return {"name": name, "profile": profile, "frames": names, "fps": fps, "frames_indices": idx,
            "total_num_frames": total, "width": tw, "height": th}


def validate(manifest, out_dir):
    """Reasons the manifest is not valid (empty list = valid)."""
    bad = []
    if manifest.get("schema") != SCHEMA:
        bad.append("schema")
    for c in manifest.get("clips", []):
        n = len(c["frames"])
        if n == 0 or n % 2:
            bad.append(f"{c['name']}/{c['profile']}: odd or empty frame count {n}")
        if list(c["frames_indices"]) != sorted(c["frames_indices"]) or len(c["frames_indices"]) != n:
            bad.append(f"{c['name']}/{c['profile']}: frames_indices")
        if c["width"] % ALIGN or c["height"] % ALIGN:
            bad.append(f"{c['name']}/{c['profile']}: size not a multiple of {ALIGN}")
        if not c["fps"] > 0:
            bad.append(f"{c['name']}/{c['profile']}: fps")
        for f in c["frames"]:
            p = Path(out_dir) / f
            if not p.is_file() or p.stat().st_size == 0:
                bad.append(f"missing frame {f}")
    if not manifest.get("prompts", {}).get("caption") or not manifest.get("prompts", {}).get("detail"):
        bad.append("prompts")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", required=True, help="dir with video/*.mp4 and caption_prompt/*.txt")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    src, out = Path(a.src), Path(a.out)
    clips_src = sorted((src / "video").glob("*.mp4"), key=lambda p: p.name)
    if not clips_src:
        print(f"VIDEO-FIXTURES FAIL no mp4 under {src / 'video'}", flush=True)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    clips, failed = [], 0
    for rank, p in enumerate(clips_src):
        for profile, spec in PROFILES.items():
            if spec["clips"] is not None and rank >= spec["clips"]:
                continue
            try:
                clips.append(write_clip(p, p.stem, profile, out))
            except Exception as e:  # noqa: BLE001 - one undecodable clip fails the run, reported by name
                failed += 1
                print(f"VIDEO-FIXTURES decode failed clip={p.stem} profile={profile}: {type(e).__name__}: {e}", flush=True)
    prompts = {}
    for key, fname in (("caption", CAPTION_FILE), ("detail", DETAIL_FILE)):
        f = src / "caption_prompt" / fname
        prompts[key] = f.read_text(encoding="utf-8").strip() if f.is_file() else ""
    manifest = {"schema": SCHEMA, "clips": clips, "prompts": prompts}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    bad = validate(manifest, out)
    short = sum(1 for c in clips if c["profile"] == "short")
    long_ = sum(1 for c in clips if c["profile"] == "long")
    if failed or bad:
        print(f"VIDEO-FIXTURES FAIL failed={failed} invalid={bad[:5]}", flush=True)
        return 1
    print(f"VIDEO-FIXTURES clips={len(clips)} short={short} long={long_} ok", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
