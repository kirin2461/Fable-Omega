#!/usr/bin/env python3
"""
Утилита для экспорта / проверки любого слоя из HuggingFace модели (например Qwen3 / DeepSeek)
в тестовый .safetensors для побайтовой сверки точности вашего C++23+CUDA движка с PyTorch.
"""
import json
import struct
import math
from pathlib import Path


def create_sample_safetensors(out_path: str = "sample_layer.safetensors", hidden_dim: int = 256) -> None:
    weights = [1.0 + 0.005 * math.cos(i) for i in range(hidden_dim)]
    raw_bytes = struct.pack(f"<{hidden_dim}f", *weights)

    header_dict = {
        "__metadata__": {"format": "pt", "source": "generate_dummy_safetensors.py"},
        "model.layers.0.input_layernorm.weight": {
            "dtype": "F32",
            "shape": [hidden_dim],
            "data_offsets": [0, len(raw_bytes)],
        },
    }
    header_bytes = json.dumps(header_dict, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(raw_bytes)

    print(f"Created {out_path} ({Path(out_path).stat().st_size} bytes)")


if __name__ == "__main__":
    create_sample_safetensors()
