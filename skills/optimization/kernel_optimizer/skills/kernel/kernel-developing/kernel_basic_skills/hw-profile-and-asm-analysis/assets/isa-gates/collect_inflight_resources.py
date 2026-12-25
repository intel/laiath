# SPDX-License-Identifier: Apache-2.0
"""Resource and static instruction inventory; private_size is not spill."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import yaml
from final_isa_artifact import select_final_asm

p = argparse.ArgumentParser()
p.add_argument("directory", type=Path)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
records = []
for path in sorted(a.directory.glob("*.zeinfo")):
    for kernel in yaml.safe_load(path.read_text()).get("kernels", []):
        name = kernel["name"]
        if not any(
            x in name
            for x in (
                "LiteralArI",
                "mono_decode8launch_tI",
                "HcDownGemvI",
                "SharedKernelI",
                "QkvHelperKernelI",
                "DownKernelI",
                "BankKernelI",
                "GemvI",
                "UpKernelI",
                "TileKernelI",
                "ReadKernelI",
                "S6KernelI",
                "Fp8KernelI",
                "GdnLayerKernel",
                "QsaLayerKernel",
            )
        ):
            continue
        # With a spilled real kernel, IGC can emit an additional symbol-table
        # pseudo-kernel and suffix the real ISA stem with _1.
        # Match by actual name.
        final_path, binary_match = select_final_asm(
            a.directory, path.stem, name
        )
        machine = final_path.read_text()
        env = kernel["execution_env"]
        code = [
            s.split("//")[0]
            for s in machine.splitlines()
            if s.strip() and not s.lstrip().startswith((".", "//"))
        ]
        patterns = {
            "global_payload_load": (
                r"\bload(?:_block2d)?\.ugm\S*\s+"
                r"\([^)]*\)\s+r\d+"
            ),
            "global_null_destination_prefetch": (
                r"\bload(?:_block2d)?\.ugm\S*\s+"
                r"\([^)]*\)\s+null"
            ),
            "SLM_load": r"\bload\.slm",
            "SLM_store": r"\bstore\.slm",
            "FMA_or_MAD": r"\b(?:fma|mad)\s",
            "MOV": r"\bmov\s",
            "bitwise_or_shift": r"\b(?:and|or|xor|shl|shr|asr|bfn)\s",
            "sync": r"\bsync\.",
            "branch": r"\b(?:if|else|endif|goto|jmpi|while)\s",
        }
        counts = {
            k: sum(bool(re.search(pattern, line)) for line in code)
            for k, pattern in patterns.items()
        }
        spills = [
            s
            for s in machine.splitlines()
            if re.search(r"rf=r\s.*\(spilled", s)
        ]
        match = re.search(r"//\.instCount (\d+)", machine)
        records.append(
            dict(
                kernel=name,
                asm=str(final_path),
                selected_binary=binary_match,
                asm_sha256=hashlib.sha256(machine.encode()).hexdigest(),
                zeinfo_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                GRF=env["grf_count"],
                SLM=env.get("slm_size", 0),
                private_size=env.get("private_size", 0),
                spill_size=env.get("spill_size", 0),
                GRF_spilled_declarations=spills,
                static_instruction_count=int(match[1]) if match else None,
                static_opcode_inventory=counts,
            )
        )
assert records
a.output.write_text(
    json.dumps(
        dict(
            scope=(
                "static whole standalone kernel inventory; "
                "not dynamic instructions per16weights "
                "or a wait ISA deployment gate"
            ),
            kernels=records,
        ),
        indent=2,
    )
    + "\n"
)
print(
    "kernels",
    len(records),
    "GRF spills",
    sum(bool(x["GRF_spilled_declarations"]) for x in records),
)
