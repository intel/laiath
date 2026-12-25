# SPDX-License-Identifier: Apache-2.0
"""Post-build/JIT gate for UC wait loads: LLVM intent -> vISA id -> final LSC send.

Pass the complete dump of the kernel actually used; a missing kernel, IR, send or UC encoding fails.
Only loads declared L1 UC / L3 cached (IGC cache code 2) are counted; never pass on the number of .uc in the whole file.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path


def kernel_body(text, name):
    start = re.search(
        r"^define spir_kernel void @" + re.escape(name) + r"\(", text, re.M
    )
    if not start:
        raise ValueError("IR is missing the kernel function: " + name)
    end = text.find("\n}", start.start())
    if end < 0:
        raise ValueError("IR function incomplete: " + name)
    return text[start.start() : end + 2]


def intended_loads(text, name=None):
    nodes = dict(re.findall(r"^!(\d+) = !\{i32 (\d+)\}", text, re.M))
    result = {}
    body = kernel_body(text, name) if name else text
    for line in body.splitlines():
        match = re.match(r"\s*(%[\w.]+) = load .*?!lsc.cache.ctrl !(\d+)", line)
        if match and nodes.get(match[2]) == "2":
            result[match[1]] = line.strip()
        explicit = re.match(
            r"\s*(%[\w.]+) = call .*@llvm\.genx\.GenISA\.LSCLoad\.[^(]+"
            r"\(.*?, i32 2\)",
            line,
        )
        if explicit:
            result[explicit[1]] = line.strip()
    return result


def inspect(
    directory,
    kernel_regex,
    require_atomic64,
    require_uc32=False,
    no_uc_kernel_regex=None,
    require_prefetch=False,
):
    reports = []
    for visa_path in sorted(directory.glob("*_simd*_entry_*.visa.ll")):
        visa = visa_path.read_text()
        name_match = re.search(r"define spir_kernel void @([^ (]+)", visa)
        if not name_match or not re.search(kernel_regex, name_match[1]):
            continue
        name = name_match[1]
        stem = visa_path.name.split("_simd")[0]
        early_path = directory / (stem + "_optimized.ll")
        late_path = directory / (stem + "_codegen.ll")
        asm_path = visa_path.with_name(
            visa_path.name.replace(".visa.ll", ".asm")
        )
        errors = []
        missing = [
            str(p) for p in (early_path, late_path, asm_path) if not p.exists()
        ]
        if missing:
            reports.append(
                dict(
                    kernel=name,
                    passed=False,
                    errors=["missing artifacts: " + ", ".join(missing)],
                )
            )
            continue
        early, late, asm = [
            p.read_text() for p in (early_path, late_path, asm_path)
        ]
        early_loads, loads = (
            intended_loads(early, name),
            intended_loads(late, name),
        )
        # A generic-AS load can lose the decoration before codegen altogether.
        no_uc_expected = bool(
            no_uc_kernel_regex and re.search(no_uc_kernel_regex, name)
        )
        if no_uc_expected and (early_loads or loads):
            errors.append("kernel declared without UC shows UC intent; review its wait sites again")
        if not no_uc_expected and (not early_loads or not loads):
            errors.append(
                f"UC load intent / final IR missing: early={len(early_loads)}, "
                f"late={len(loads)}"
            )
        early_volatile = sum(
            "load volatile " in line for line in early_loads.values()
        )
        late_volatile = sum("load volatile " in line for line in loads.values())
        if late_volatile < early_volatile:
            errors.append(
                f"volatile UC load lost its hint: early={early_volatile}, "
                f"late={late_volatile}"
            )
        # LLVM's commented vISA ids drift around inline-asm/expanded loads.
        # Use actual vISA assembly ids for the final-send mapping instead.
        # Completeness gate: EVERY intended UC load must have one vISA UC
        # message, and EVERY such message must retain UC in final machine ISA.
        visa_asm_path = visa_path.with_name(
            visa_path.name.replace(".visa.ll", ".visaasm")
        )
        if not visa_asm_path.exists():
            errors.append("missing vISA assembly; do not guess from unstable LLVM comment ids")
            visa_asm = ""
        else:
            visa_asm = visa_asm_path.read_text()
        virtual_loads, virtual_prefetches = [], []
        for line in visa_asm.splitlines():
            match = re.search(r"lsc_load\.ugm\.uc\.ca .*?/// \$(\d+)\s*$", line)
            if match:
                target = (
                    virtual_prefetches if "%null:" in line else virtual_loads
                )
                target.append((int(match[1]), line.strip()))
        # A null destination is a prefetch, not a mailbox/counter read.
        # Account for it independently, with the same IR-to-final-ISA gate.
        prefetch_ir = [
            line.strip()
            for line in kernel_body(late, name).splitlines()
            if "call void @llvm.genx.GenISA.LSCPrefetch." in line
        ]
        if len(prefetch_ir) != len(virtual_prefetches):
            errors.append(
                f"prefetch count mismatch: IR={len(prefetch_ir)}, "
                f"vISA={len(virtual_prefetches)}"
            )
        if require_prefetch and not prefetch_ir:
            errors.append("kernel that requires prefetch is missing the final prefetch IR/send")
        for line in prefetch_ir:
            if "ptr addrspace(1)" not in line or not re.search(
                r", i32 2\)", line
            ):
                errors.append(
                    "prefetch lacks explicit global address space / L1UC-L2cached: " + line
                )
        if len(virtual_loads) != len(loads):
            errors.append(
                f"UC count mismatch: final IR={len(loads)}, "
                f"vISA UC send={len(virtual_loads)}"
            )
        sends = {}
        for line in asm.splitlines():
            match = re.search(r"// \$(\d+)\s*$", line)
            if match and "load.ugm" in line:
                sends.setdefault(int(match[1]), []).append(line.strip())
        checked = []
        for identifier, virtual in virtual_loads:
            instructions = sends.get(identifier, [])
            if not instructions:
                errors.append(
                    f"vISA UC send not mapped to a final send: visa={identifier}"
                )
                continue
            for instruction in instructions:
                if ".uc.ca" not in instruction:
                    errors.append(
                        f"UC encoding lost: visa={identifier}: {instruction}"
                    )
            checked.append(
                dict(visa_id=identifier, visa=virtual, isa=instructions)
            )
        checked_prefetches = []
        for identifier, virtual in virtual_prefetches:
            instructions = sends.get(identifier, [])
            if not instructions:
                errors.append(f"prefetch not mapped to a final send: visa={identifier}")
            for instruction in instructions:
                if ".uc.ca" not in instruction or not re.search(
                    r"\bnull:0\b", instruction
                ):
                    errors.append(
                        f"prefetch final encoding / null destination mismatch: {instruction}"
                    )
            checked_prefetches.append(
                dict(visa_id=identifier, visa=virtual, isa=instructions)
            )
        atomic64 = [
            line.strip()
            for line in asm.splitlines()
            if re.search(r"atomic_\w+\.ugm\.d64\.a64", line)
        ]
        atomic32 = [
            line.strip()
            for line in asm.splitlines()
            if "atomic_or.ugm.d32.a64" in line
        ]
        if no_uc_expected and not atomic32:
            errors.append("original atomic32-wait kernel is missing the global d32 atomic load")
        if require_atomic64 and not atomic64:
            errors.append("no 64-bit global atomic payload load/send found")
        if require_uc32:
            if atomic64:
                errors.append("UC32 payload candidate contains a 64-bit atomic instruction")
            if not any(
                "load.ugm.d32x4" in line and ".uc.ca" in line
                for entry in checked
                for line in entry["isa"]
            ):
                errors.append("no d32x4 UC payload send for the original 256 B/SG mapping found")
        reports.append(
            dict(
                kernel=name,
                passed=not errors,
                early_uc_loads=len(early_loads),
                late_uc_loads=len(loads),
                checked_sends=sum(len(v["isa"]) for v in checked),
                atomic64_instructions=len(atomic64),
                errors=errors,
                atomic32_loads=len(atomic32),
                no_uc_expected=no_uc_expected,
                prefetch_ir=prefetch_ir,
                prefetch_sites=checked_prefetches,
                asm=str(asm_path),
                asm_sha256=hashlib.sha256(asm.encode()).hexdigest(),
                sites=checked,
            )
        )
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--kernel-regex", default="GdnLayerKernel|QsaLayerKernel"
    )
    parser.add_argument("--require-kernel", action="append", default=[])
    parser.add_argument("--require-payload-atomic64", action="store_true")
    parser.add_argument("--require-payload-uc32", action="store_true")
    parser.add_argument("--require-prefetch", action="store_true")
    parser.add_argument(
        "--no-uc-kernel-regex",
        help="only for shapes whose original protocol used atomic32 throughout; still checks the actual kernel/IR and atomic reads",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = inspect(
        args.directory,
        args.kernel_regex,
        args.require_payload_atomic64,
        args.require_payload_uc32,
        args.no_uc_kernel_regex,
        args.require_prefetch,
    )
    errors = []
    if not reports:
        errors.append("no kernel to check found; an empty check must not pass")
    for pattern in args.require_kernel:
        if not any(re.search(pattern, report["kernel"]) for report in reports):
            errors.append("missing required kernel: " + pattern)
    passed = (
        bool(reports)
        and not errors
        and all(report["passed"] for report in reports)
    )
    output = dict(
        passed=passed,
        directory=str(args.directory),
        errors=errors,
        kernels=reports,
    )
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n"
    )
    for report in reports:
        print(
            report["kernel"],
            "PASS" if report["passed"] else "FAIL",
            "UC",
            report.get("checked_sends", 0),
            "atomic64",
            report.get("atomic64_instructions", 0),
        )
        for error in report["errors"][:5]:
            print(" ", error)
    sys.exit(0 if passed else 1)
