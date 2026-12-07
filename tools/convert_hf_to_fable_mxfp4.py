#!/usr/bin/env python3
"""
Конвертер весов HuggingFace (.safetensors BF16/FP16/FP32) в нативный блочный формат
OCP MXFP4_E2M1 (32 числа -> 1 байт общей экспоненты E8M0 + 16 байт нибблов E2M1 = 17 байт)
для боевого C++23 + CUDA Blackwell рантайма fable-infer v1.0.0 (NVIDIA RTX 5050 8 GB VRAM).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
from pathlib import Path
from typing import Dict, List, Tuple


E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def encode_e2m1_nibble(scaled_val: float) -> int:
    sign_bit = 8 if scaled_val < 0.0 else 0
    a = abs(scaled_val)
    if a < 0.25:
        mag = 0
    elif a < 0.75:
        mag = 1
    elif a < 1.25:
        mag = 2
    elif a < 1.75:
        mag = 3
    elif a < 2.50:
        mag = 4
    elif a < 3.50:
        mag = 5
    elif a < 5.00:
        mag = 6
    else:
        mag = 7
    return sign_bit | mag


def decode_e8m0(exp_byte: int) -> float:
    if exp_byte == 0:
        return 0.0
    bits = (exp_byte & 0xFF) << 23
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def pack_row_f32_to_mxfp4(row: List[float]) -> bytes:
    cols = len(row)
    num_blocks = (cols + 31) // 32
    out = bytearray(num_blocks * 17)

    for b in range(num_blocks):
        base = b * 32
        block = row[base : min(cols, base + 32)]
        max_abs = max((abs(v) for v in block), default=0.0)
        if max_abs < 1e-30:
            continue

        _, exp2 = math.frexp(max_abs / 6.0)
        exp_byte = max(1, min(254, exp2 + 127))
        scale = decode_e8m0(exp_byte)
        inv_scale = 1.0 / scale

        blk_off = b * 17
        out[blk_off] = exp_byte
        for p in range(16):
            i0 = base + p * 2
            i1 = i0 + 1
            v0 = (row[i0] * inv_scale) if i0 < cols else 0.0
            v1 = (row[i1] * inv_scale) if i1 < cols else 0.0
            lo = encode_e2m1_nibble(v0)
            hi = encode_e2m1_nibble(v1)
            out[blk_off + 1 + p] = lo | (hi << 4)

    return bytes(out)


def should_quantize_mxfp4(tensor_name: str, shape: List[int]) -> bool:
    if len(shape) != 2 or (shape[1] % 32) != 0:
        return False
    skip_substrings = ("embed_tokens", "layernorm", "norm", "router.weight")
    return not any(s in tensor_name for s in skip_substrings)


def convert_safetensors_file(src_st: Path, dst_st: Path) -> Tuple[int, int]:
    with src_st.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        payload_start = 8 + header_len

        new_header: Dict[str, object] = {
            "__metadata__": {
                "format": "fable_omega_v1",
                "quantization": "OCP_MXFP4_E2M1",
            }
        }
        chunks: List[bytes] = []
        offset = 0
        quantized_count = 0
        passthrough_count = 0

        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype = meta["dtype"]
            shape = meta["shape"]
            begin, end = meta["data_offsets"]
            f.seek(payload_start + begin)
            raw = f.read(end - begin)

            if should_quantize_mxfp4(name, shape) and dtype in ("F32", "BF16", "F16"):
                rows, cols = shape
                if dtype == "F32":
                    vals = list(struct.unpack(f"<{rows * cols}f", raw))
                elif dtype == "BF16":
                    u16 = struct.unpack(f"<{rows * cols}H", raw)
                    vals = [
                        struct.unpack("<f", struct.pack("<I", h << 16))[0] for h in u16
                    ]
                else:
                    vals = [v[0] for v in struct.iter_unpack("<e", raw)]

                packed_rows = bytearray()
                for r in range(rows):
                    packed_rows.extend(
                        pack_row_f32_to_mxfp4(vals[r * cols : (r + 1) * cols])
                    )
                data_bytes = bytes(packed_rows)
                out_dtype = "MXFP4_E2M1"
                quantized_count += 1
            else:
                data_bytes = raw
                out_dtype = dtype
                passthrough_count += 1

            new_end = offset + len(data_bytes)
            new_header[name] = {
                "dtype": out_dtype,
                "shape": shape,
                "data_offsets": [offset, new_end],
            }
            chunks.append(data_bytes)
            offset = new_end

    hdr_bytes = json.dumps(new_header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad

    with dst_st.open("wb") as out_f:
        out_f.write(struct.pack("<Q", len(hdr_bytes)))
        out_f.write(hdr_bytes)
        for ch in chunks:
            out_f.write(ch)

    return quantized_count, passthrough_count


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert HuggingFace checkpoint to Fable-Omega MXFP4_E2M1")
    ap.add_argument("--input-dir", type=Path, required=True, help="Input HF directory (config.json, tokenizer.json, model.safetensors)")
    ap.add_argument("--output-dir", type=Path, required=True, help="Target directory for fable_cli")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "tokenizer.json"):
        src = args.input_dir / fname
        if src.exists():
            shutil.copy2(src, args.output_dir / fname)

    q_cnt, p_cnt = convert_safetensors_file(
        args.input_dir / "model.safetensors",
        args.output_dir / "model.safetensors",
    )
    print(f"[OK] Конвертация завершена: MXFP4_E2M1 матриц = {q_cnt}, без изменений = {p_cnt}")
    print(f"     Готово к запуску: ./build/fable_cli --model {args.output_dir} --chat")


if __name__ == "__main__":
    main()
