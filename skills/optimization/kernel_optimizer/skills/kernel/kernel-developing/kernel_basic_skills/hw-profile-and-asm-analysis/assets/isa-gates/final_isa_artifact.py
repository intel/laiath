# SPDX-License-Identifier: Apache-2.0
"""Bind a dumped ISA attempt to the kernel code actually selected in zebin.

IGC can dump a spilling allocation and a retry with the same kernel name and
GRF count. File-name suffix or the mere absence of '(spilled)' is not proof.
"""

import gzip
import hashlib
import re
import struct
from pathlib import Path


def read_artifact(path):
    path = Path(path)
    return (
        path.read_bytes()
        if path.exists()
        else gzip.decompress(path.with_name(path.name + ".gz").read_bytes())
    )


def elf_sections(blob):
    assert blob[:6] == b"\x7fELF\x02\x01", "expected ELF64 little-endian zebin"
    table = struct.unpack_from("<Q", blob, 40)[0]
    stride, count, string_index = struct.unpack_from("<HHH", blob, 58)
    headers = [
        struct.unpack_from("<IIQQQQIIQQ", blob, table + i * stride)
        for i in range(count)
    ]
    strings = headers[string_index]
    names = blob[strings[4] : strings[4] + strings[5]]
    return {
        names[h[0] :].split(b"\0")[0].decode(): blob[h[4] : h[4] + h[5]]
        for h in headers
    }


def asm_binary_match(asm_path, kernel=None):
    asm_path = Path(asm_path)
    if kernel is None:
        kernel = asm_path.read_text().splitlines()[0].removeprefix("//.kernel ")
    root = re.match(r"^(OCL_asm[0-9a-f]+)", asm_path.name)
    assert root, asm_path
    program = asm_path.with_name(root[1] + ".progbin")
    blob = read_artifact(program)
    section_name = ".text." + kernel
    sections = elf_sections(blob)
    assert section_name in sections, (program, kernel)
    text = sections[section_name]
    dat_path = asm_path.with_suffix(".dat")
    data = read_artifact(dat_path)
    # IGC pads text sections after the final instruction. Relocations remain in
    # their original (unapplied) form in both the dump and the saved zebin.
    match = len(data) <= len(text) and text[: len(data)] == data
    return dict(
        matches_selected_zebin=match,
        program=str(program),
        program_sha256=hashlib.sha256(blob).hexdigest(),
        text_section=section_name,
        text_sha256=hashlib.sha256(text).hexdigest(),
        text_bytes=len(text),
        isa_binary=str(dat_path),
        isa_binary_sha256=hashlib.sha256(data).hexdigest(),
        isa_binary_bytes=len(data),
    )


def select_final_asm(directory, program_stem, kernel):
    directory = Path(directory)
    candidates = []
    for path in directory.glob(program_stem + "*simd*_entry_*.asm"):
        if (
            path.read_text().splitlines()[0].removeprefix("//.kernel ")
            != kernel
        ):
            continue
        evidence = asm_binary_match(path, kernel)
        if evidence["matches_selected_zebin"]:
            candidates.append((path, evidence))
    assert candidates, (
        "no dumped ISA matches selected zebin",
        program_stem,
        kernel,
    )
    # Identical code can be dumped twice. Do not silently pick between distinct
    # binary encodings that merely share a kernel name.
    assert len({v["isa_binary_sha256"] for _, v in candidates}) == 1, candidates
    return sorted(candidates, key=lambda v: str(v[0]))[0]
