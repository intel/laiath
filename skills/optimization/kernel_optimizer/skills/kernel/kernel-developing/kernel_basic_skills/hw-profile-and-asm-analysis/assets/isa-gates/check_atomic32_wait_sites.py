# SPDX-License-Identifier: Apache-2.0
"""Atomic waits of the full kernel: global IR -> vISA -> final d32/a64, checked site by site."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from check_wait_load_isa import kernel_body
from final_isa_artifact import read_artifact

p = argparse.ArgumentParser()
p.add_argument("directory", type=Path)
p.add_argument("--gate", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument(
    "--atomic64-gate",
    type=Path,
    help=(
        "Separately proven payload64 sites; required to inspect "
        "mixed32/64 kernels."
    ),
)
a = p.parse_args()
gate = json.loads(a.gate.read_text())
assert gate["passed"] and gate["kernels"]
payload64 = {}
if a.atomic64_gate:
    proof = json.loads(a.atomic64_gate.read_text())
    assert proof["passed"] and proof["kernels"]
    payload64 = {v["kernel"]: v for v in proof["kernels"]}
records = []
for k in gate["kernels"]:
    asm_path = Path(k["asm"])
    stem = asm_path.name.split("_simd")[0]
    ir_path = a.directory / (stem + "_codegen.ll")
    ir = kernel_body(read_artifact(ir_path).decode(), k["kernel"])
    visa_path = asm_path.with_suffix(".visaasm")
    visa, asm = (
        read_artifact(visa_path).decode(),
        read_artifact(asm_path).decode(),
    )
    prior64 = payload64.get(k["kernel"])
    if prior64:
        assert prior64["passed"] and prior64["asm_sha256"] == k["asm_sha256"]
    definitions = dict(re.findall(r"^\s*(%[\w.]+) = (.+)$", ir, re.M))
    ir_sites = []
    for value, expression in definitions.items():
        if not re.search(
            r"call i32 @llvm.genx.GenISA.intatomicrawA64.i32.p1.p1\(",
            expression,
        ):
            continue
        if not re.search(r", i32 0, i32 9\)", expression):
            continue  # stores/CAS/exchange are not atomic load(OR zero).
        pointers = re.findall(r"ptr addrspace\(1\) (%[\w.]+)", expression)
        assert len(pointers) == 2 and pointers[0] == pointers[1], expression
        # Preserve the address expression separately for EVERY IR wait site;
        # a repeated polling-loop load is not collapsed into a single count.
        ir_sites.append(
            dict(
                value=value,
                global_pointer=pointers[0],
                address_definition=definitions.get(pointers[0]),
                expression=expression,
            )
        )
    machine = {}
    for line in asm.splitlines():
        m = re.search(r"// \$(\d+)\s*$", line)
        if m and "atomic_or.ugm" in line:
            if "atomic_or.ugm.d64.a64" in line:
                assert prior64, (k["kernel"], "unproven64bit payload wait")
                assert any(
                    line.strip() in v["isa"] for v in prior64["final_sites"]
                )
                continue
            machine.setdefault(int(m[1]), []).append(line.strip())
    sites = []
    for line in visa.splitlines():
        m = re.search(r"lsc_atomic_or\.ugm .*?/// \$(\d+)\s*$", line)
        if not m:
            continue
        identifier = int(m[1])
        if ":d64" in line:
            assert prior64 and any(
                v["visa_id"] == identifier and v["visa"] == line.strip()
                for v in prior64["final_sites"]
            )
            continue
        assert ":d32" in line and ":a64" in line, line
        final = machine.get(identifier)
        assert final, (k["kernel"], identifier, "missing final atomic send")
        assert all("atomic_or.ugm.d32.a64" in v for v in final), final
        sites.append(dict(visa_id=identifier, visa=line.strip(), isa=final))
    assert ir_sites and len(ir_sites) == len(sites), (
        k["kernel"],
        len(ir_sites),
        len(sites),
    )
    assert sum(map(len, machine.values())) == sum(len(v["isa"]) for v in sites)
    records.append(
        dict(
            kernel=k["kernel"],
            passed=True,
            ir_wait_sites=ir_sites,
            final_wait_sites=sites,
            point_mapping=(
                "IR completeness by count; each actual vISA ID "
                "maps to final send"
            ),
            semantics=(
                "all atomic loads explicit global-space d32/a64 OR-zero; "
                "no ordinary cached payload wait"
            ),
            ir_sha256=hashlib.sha256(read_artifact(ir_path)).hexdigest(),
            asm_sha256=k["asm_sha256"],
        )
    )
result = dict(passed=True, kernels=records)
a.output.write_text(json.dumps(result, indent=2) + "\n")
for v in records:
    print(
        v["kernel"],
        len(v["ir_wait_sites"]),
        "global atomic32 wait sends checked",
    )
