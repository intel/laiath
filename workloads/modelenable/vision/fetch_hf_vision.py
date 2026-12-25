# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Fetch only the `model.visual.*` tensors of the HF Inkling-2-Mini shard (S5 vision, §C-ORACLE).

Reads the safetensors header of the shard with an HTTP Range request (bytes 0..8+len), selects the
`model.visual.*` tensors (one contiguous byte range of the shard), fetches that range with one more
Range request and writes `--out/vision.safetensors` (a header with the offsets rebased to 0, then the
range). It never downloads the whole 19.5 GB shard. Hosts: huggingface.co, fallback hf-mirror.com
(`HF_ENDPOINT` first when set); the environment proxy is honoured by urllib.

It skips the fetch when `vision.safetensors` exists with 422 BF16 `model.visual.*` keys and its full
sha256 equals the staged file's (RT-35: size and key count alone never skip).
Prints `HF-VISION tensors=<n> bytes=<b> ok`.
"""

import argparse
import hashlib
import json
import os
import struct
import sys
import urllib.request

REPO = "thinkingmachines/Inkling-2-Mini"
DEFAULT_SHARD = "model-00001-of-00001.safetensors"
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                           ".laiath", "tmp", "hf-vit")  # bulk-download scratch: <repo root>/.laiath/tmp
PREFIX = "model.visual."
EXPECT_KEYS = 422
EXPECT_SHA256 = "2d1341e9933ac4821c9b1665892f8f7bf55acde532e5704dc5dd0f5f804e9027"


def read_header(read_range):
    """`read_range(start, end_inclusive) -> bytes`. Returns (header_len, header_dict)."""
    hlen = struct.unpack("<Q", read_range(0, 7))[0]
    if hlen <= 0 or hlen > 64 * 1024 * 1024:
        raise ValueError(f"implausible safetensors header length {hlen}")
    return hlen, json.loads(read_range(8, 8 + hlen - 1))


def select_range(header, prefix=PREFIX):
    """Names under `prefix` sorted by offset and the (lo, hi) data-relative byte range; the tensors
    must tile that range with no gap (one contiguous slice)."""
    names = sorted((k for k in header if k != "__metadata__" and k.startswith(prefix)), key=lambda k: header[k]["data_offsets"][0])
    if not names:
        raise ValueError(f"no tensor starts with {prefix!r}")
    lo = header[names[0]]["data_offsets"][0]
    cur = lo
    for k in names:
        s, e = header[k]["data_offsets"]
        if s != cur:
            raise ValueError(f"{prefix}* tensors are not one contiguous range: gap before {k} ({cur} != {s})")
        cur = e
    return names, lo, cur


def rebased_header(header, names, lo):
    """The slice file's header bytes: the selected tensors with offsets minus `lo`, padded to 8 bytes."""
    out = {"__metadata__": {"format": "pt"}}
    for k in names:
        t = header[k]
        out[k] = {"dtype": t["dtype"], "shape": t["shape"], "data_offsets": [t["data_offsets"][0] - lo, t["data_offsets"][1] - lo]}
    raw = json.dumps(out, separators=(",", ":")).encode("utf-8")
    return raw + b" " * (-len(raw) % 8)


def write_slice(read_range, out_path, prefix=PREFIX):
    hlen, header = read_header(read_range)
    names, lo, hi = select_range(header, prefix)
    data = read_range(8 + hlen + lo, 8 + hlen + hi - 1)
    if len(data) != hi - lo:
        raise ValueError(f"short range read: {len(data)} != {hi - lo}")
    hdr = rebased_header(header, names, lo)
    tmp = out_path + ".part"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        f.write(data)
    os.replace(tmp, out_path)
    return len(names), hi - lo


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def staged_ok(path, expect_keys=EXPECT_KEYS, expect_sha=EXPECT_SHA256, prefix=PREFIX):
    """True only when the file's header holds `expect_keys` BF16 `prefix*` tensors AND its sha256 equals `expect_sha`."""
    if not os.path.isfile(path):
        return False
    try:
        with open(path, "rb") as f:
            _, header = read_header(lambda a, b: (f.seek(a), f.read(b - a + 1))[1])
    except (OSError, ValueError, struct.error):
        return False
    keys = [k for k in header if k != "__metadata__"]
    if len(keys) != expect_keys or not all(k.startswith(prefix) and header[k]["dtype"] == "BF16" for k in keys):
        return False
    return sha256_file(path) == expect_sha


def http_reader(url):
    def read_range(a, b):
        req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}", "User-Agent": "laiath-s5q-fetch"})
        with urllib.request.urlopen(req, timeout=300) as r:
            if r.status != 206:
                raise ValueError(f"{url}: Range request answered HTTP {r.status}, not 206 (refusing a whole-file download)")
            body = r.read()
        if len(body) != b - a + 1:
            raise ValueError(f"{url}: asked {b - a + 1} bytes, got {len(body)}")
        return body
    return read_range


def hosts():
    env = os.environ.get("HF_ENDPOINT", "").rstrip("/")
    return [h for h in dict.fromkeys([env, "https://huggingface.co", "https://hf-mirror.com"]) if h]


def shard_name(host):
    """The shard holding the visual tensors, from the repo's index (small JSON); the single-shard default otherwise."""
    try:
        with urllib.request.urlopen(f"{host}/{REPO}/resolve/main/model.safetensors.index.json", timeout=60) as r:
            wm = json.load(r)["weight_map"]
        return next(v for k, v in wm.items() if k.startswith(PREFIX))
    except Exception:
        return DEFAULT_SHARD


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hf-cfg", default="", help="HF cfg dir (accepted for the T01 command line; the shard comes from the hub)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    dst = os.path.join(a.out, "vision.safetensors")
    if staged_ok(dst):
        print(f"HF-VISION skip=sha256-match path={dst}")
        n = EXPECT_KEYS
        print(f"HF-VISION tensors={n} bytes={os.path.getsize(dst)} ok")
        return 0
    last = None
    for host in hosts():
        try:
            url = f"{host}/{REPO}/resolve/main/{shard_name(host)}"
            n, nbytes = write_slice(http_reader(url), dst)
            if n != EXPECT_KEYS:
                raise ValueError(f"{n} visual tensors, expected {EXPECT_KEYS}")
            print(f"HF-VISION host={host} sha256={sha256_file(dst)}")
            print(f"HF-VISION tensors={n} bytes={nbytes} ok")
            return 0
        except Exception as e:  # try the next host
            last = f"{host}: {e}"
            print(f"HF-VISION host failed {last}", file=sys.stderr)
    print(f"HF-VISION FAIL {last}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
