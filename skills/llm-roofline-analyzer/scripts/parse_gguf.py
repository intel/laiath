# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import struct
from pathlib import Path
import sys

# GGML quantization types (bytes per element, ggml-quants.h block layouts)
# Sizes are precise per-block physical bytes / per-block elements (256 for K-quants,
# 32 for legacy quants). All downstream BW math uses DECIMAL MB (×10^-6 bytes) to
# match the GB/s convention (1 GB/s = 10^9 bytes/s) — DO NOT switch to MiB here
# without updating every consumer (skill.md and any downstream roofline consumers).
GGML_TYPE = {
    0: ("F32", 4),
    1: ("F16", 2),
    2: ("Q4_0", 0.5625),    # block 32 + 1 scale (FP16) → (16+2)/32
    3: ("Q4_1", 0.625),     # (16+2+2)/32
    6: ("Q5_0", 0.6875),    # block 32 + 1 scale + 4-byte mask
    7: ("Q5_1", 0.75),      # (16+4+2+2)/32
    8: ("Q8_0", 1.0625),    # block 32 + scale (FP16) → (32+2)/32
    9: ("Q8_1", 1.125),     # (32+2+2)/32
    10: ("Q2_K", 0.328125), # 84/256
    11: ("Q3_K", 0.4296875),# 110/256
    12: ("Q4_K", 0.5625),   # 144/256
    13: ("Q5_K", 0.6875),   # 176/256
    14: ("Q6_K", 0.8203125),# 210/256 (128 ql + 64 qh + 16 sc + 2 d)
    15: ("Q8_K", 1.140625), # 292/256
}

def read_gguf_metadata_only(filename):
    """Read GGUF metadata and tensor info without loading tensor data"""

    with open(filename, 'rb') as f:
        # Read header
        magic = f.read(4)
        if magic != b'GGUF':
            return None

        version = struct.unpack('<I', f.read(4))[0]
        tensor_count = struct.unpack('<Q', f.read(8))[0]
        metadata_count = struct.unpack('<Q', f.read(8))[0]

        print(f"GGUF Version: {version}")
        print(f"Tensor Count: {tensor_count}")
        print(f"Metadata Count: {metadata_count}\n")

        # Read metadata
        def read_string():
            length = struct.unpack('<Q', f.read(8))[0]
            if length > 1000000:
                raise ValueError(f"String length too large: {length}")
            return f.read(length).decode('utf-8', errors='replace')

        def skip_value(vtype):
            if vtype in [0, 1, 7]:
                f.read(1)
            elif vtype in [2, 3]:
                f.read(2)
            elif vtype in [4, 5, 6]:
                f.read(4)
            elif vtype == 8:
                read_string()
            elif vtype == 9:
                arr_type = struct.unpack('<I', f.read(4))[0]
                arr_len = struct.unpack('<Q', f.read(8))[0]
                for _ in range(arr_len):
                    skip_value(arr_type)
            elif vtype in [10, 11, 12]:
                f.read(8)

        # Skip all metadata
        print("Reading metadata...")
        for i in range(metadata_count):
            try:
                key = read_string()
                vtype = struct.unpack('<I', f.read(4))[0]
                skip_value(vtype)
            except Exception as e:
                print(f"Error at metadata {i}: {e}")
                return None

        # Read tensor info
        print("Reading tensor information...\n")
        tensors = []

        for i in range(tensor_count):
            try:
                name = read_string()
                n_dims = struct.unpack('<I', f.read(4))[0]

                if n_dims > 4:
                    print(f"Warning: tensor {i} has {n_dims} dimensions, skipping...")
                    break

                dims = []
                for _ in range(n_dims):
                    dim = struct.unpack('<Q', f.read(8))[0]
                    dims.append(dim)

                ggml_type = struct.unpack('<I', f.read(4))[0]
                offset = struct.unpack('<Q', f.read(8))[0]

                # Calculate size
                n_elements = 1
                for d in dims:
                    n_elements *= d

                type_info = GGML_TYPE.get(ggml_type, ("UNKNOWN", 4))
                type_name = type_info[0]
                bytes_per_elem = type_info[1]
                size_bytes = n_elements * bytes_per_elem

                tensors.append({
                    'name': name,
                    'type': type_name,
                    'type_id': ggml_type,
                    'dims': list(reversed(dims)),
                    'size_mb': size_bytes / 1e6,  # decimal MB (matches GB/s = 10^9 bytes/s)
                    'offset': offset
                })

            except Exception as e:
                print(f"Error reading tensor {i}: {e}")
                break

        return tensors

# Main
if __name__ == "__main__":
    import sys

    filename = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[3] / ".laiath" / "tmp" / "gguf_analysis" / "qwen_larger.gguf")

    print("="*80)
    print(f"Parsing GGUF file: {filename}")
    print("="*80 + "\n")

    tensors = read_gguf_metadata_only(filename)

    if tensors:
        print("="*80)
        print(f"SUCCESS! Parsed {len(tensors)} tensors")
        print("="*80 + "\n")

        # Analyze quantization distribution
        type_counts = {}
        type_sizes = {}

        for t in tensors:
            ttype = t['type']
            type_counts[ttype] = type_counts.get(ttype, 0) + 1
            type_sizes[ttype] = type_sizes.get(ttype, 0) + t['size_mb']

        print("Quantization Type Distribution:")
        print("-" * 60)
        print(f"{'Type':<15} {'Count':>6} {'Total Size (MB)':>15} {'% of Total':>12}")
        print("-" * 60)

        total_size = sum(type_sizes.values())
        for ttype in sorted(type_counts.keys()):
            count = type_counts[ttype]
            size = type_sizes[ttype]
            pct = (size / total_size * 100) if total_size > 0 else 0
            print(f"{ttype:<15} {count:>6} {size:>15.2f} {pct:>11.1f}%")

        print("-" * 60)
        print(f"{'TOTAL':<15} {len(tensors):>6} {total_size:>15.2f} {100.0:>11.1f}%")

        # Save detailed list
        with open('tensor_list_parsed.txt', 'w') as f:
            f.write("="*100 + "\n")
            f.write("COMPLETE TENSOR LIST - Qwen3.6-35B-A3B Q4_K_M\n")
            f.write("="*100 + "\n\n")
            f.write(f"{'Tensor Name':<65} {'Type':<10} {'Dimensions':<25} {'Size (MB)':>10}\n")
            f.write("-"*110 + "\n")

            for t in tensors:
                dims_str = ' x '.join(map(str, t['dims']))
                f.write(f"{t['name']:<65} {t['type']:<10} {dims_str:<25} {t['size_mb']:>10.2f}\n")

            f.write("\n" + "="*100 + "\n")
            f.write("QUANTIZATION SUMMARY\n")
            f.write("="*100 + "\n\n")

            for ttype in sorted(type_counts.keys()):
                count = type_counts[ttype]
                size = type_sizes[ttype]
                pct = (size / total_size * 100) if total_size > 0 else 0
                f.write(f"{ttype:<15} {count:>6} tensors, {size:>10.2f} MB ({pct:>5.1f}%)\n")

        print(f"\nFull tensor list saved to: tensor_list_parsed.txt")

        # Print sample tensors by category
        print("\n" + "="*80)
        print("SAMPLE TENSORS BY CATEGORY")
        print("="*80)

        print("\n--- Embeddings ---")
        for t in tensors:
            if 'embd' in t['name'] or 'token' in t['name']:
                print(f"{t['name']:<50} {t['type']:<10} {t['size_mb']:>8.2f} MB")

        print("\n--- Layer 0 (Attention) ---")
        for t in tensors:
            if 'blk.0.attn' in t['name']:
                print(f"{t['name']:<50} {t['type']:<10} {t['size_mb']:>8.2f} MB")

        print("\n--- Layer 0 (MoE) ---")
        count = 0
        for t in tensors:
            if 'blk.0.ffn' in t['name']:
                print(f"{t['name']:<50} {t['type']:<10} {t['size_mb']:>8.2f} MB")
                count += 1
                if count >= 10:
                    print("  ... (more experts)")
                    break

        print("\n--- Output/LM Head ---")
        for t in tensors:
            if 'output' in t['name']:
                print(f"{t['name']:<50} {t['type']:<10} {t['size_mb']:>8.2f} MB")

    else:
        print("Failed to parse GGUF file")
