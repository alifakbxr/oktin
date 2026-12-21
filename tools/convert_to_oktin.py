#!/usr/bin/env python3
"""
Offline Multi-Format Non-GGUF Converter -> Native .oktin v1
Supports:
  - SafeTensors (.safetensors / .safetensors.index.json) [pure stdlib, zero dependencies]
  - PyTorch checkpoints (.bin / .pt / .pth) via torch.load(..., weights_only=True)
  - ONNX (.onnx + optional .onnx_data) via onnx.numpy_helper

GGUF is intentionally excluded per Oktin v0.1 specification (Section 33).
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Iterable

HEADER_MAGIC = b"OKTIN0\0\0"
DIR_MAGIC = b"INFDIR0\0"
SUPPORTED_VERSION = 1
PAGE_ALIGN = 4096

DTYPE_MAP = {
    "F32": 0,
    "float32": 0,
    "F16": 1,
    "float16": 1,
    "BF16": 2,
    "bfloat16": 2,
    "I8": 3,
    "int8": 3,
    "Q8_0": 3,
    "U8": 4,
    "uint8": 4,
    "Q4_0": 4,
    "I32": 5,
    "int32": 5,
}


def align_up(value: int, alignment: int = PAGE_ALIGN) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def read_config_metadata(model_dir: Path) -> tuple[int, int, int]:
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        return (0, 0, 0)
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        hidden = int(cfg.get("hidden_size", 0))
        layers = int(cfg.get("num_hidden_layers", 0))
        vocab = int(cfg.get("vocab_size", 0))
        return (hidden, layers, vocab)
    except Exception:
        return (0, 0, 0)


def iter_safetensors(path: Path) -> Iterable[tuple[str, int, list[int], bytes]]:
    if path.name.endswith(".safetensors.index.json"):
        idx = json.loads(path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = idx.get("weight_map", {})
        shard_files: list[Path] = []
        for fname in weight_map.values():
            sp = path.parent / fname
            if sp not in shard_files:
                shard_files.append(sp)
    else:
        shard_files = [path]

    for sp in shard_files:
        with sp.open("rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len).decode("utf-8"))
            data_base = 8 + header_len
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                dtype_str = meta["dtype"]
                if dtype_str not in DTYPE_MAP:
                    raise ValueError(f"Unsupported SafeTensors dtype '{dtype_str}' for {name}")
                shape = [int(d) for d in meta["shape"]]
                start, end = meta["data_offsets"]
                f.seek(data_base + start)
                raw = f.read(end - start)
                yield (name, DTYPE_MAP[dtype_str], shape, raw)


def iter_pytorch(path: Path) -> Iterable[tuple[str, int, list[int], bytes]]:
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise RuntimeError("PyTorch (.bin/.pt/.pth) conversion requires 'torch' installed") from exc

    state_dict = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    for name, tensor in state_dict.items():
        if not hasattr(tensor, "numpy"):
            continue
        arr = tensor.detach().cpu().contiguous()
        dtype_name = str(arr.dtype).replace("torch.", "")
        if dtype_name not in DTYPE_MAP:
            arr = arr.to(torch.float16)
            dtype_name = "float16"
        raw = bytes(arr.untyped_storage()) if hasattr(arr, "untyped_storage") else arr.numpy().tobytes()
        yield (name, DTYPE_MAP[dtype_name], list(arr.shape), raw)


def iter_onnx(path: Path) -> Iterable[tuple[str, int, list[int], bytes]]:
    try:
        import onnx  # type: ignore
        from onnx import numpy_helper  # type: ignore
    except ImportError as exc:
        raise RuntimeError("ONNX (.onnx) conversion requires 'onnx' installed") from exc

    model = onnx.load(str(path), load_external_data=True)
    for init in model.graph.initializer:
        arr = numpy_helper.to_array(init)
        dtype_name = str(arr.dtype)
        if dtype_name not in DTYPE_MAP:
            arr = arr.astype("float32")
            dtype_name = "float32"
        yield (init.name, DTYPE_MAP[dtype_name], list(arr.shape), arr.tobytes())


def write_oktin(
    tensors: list[tuple[str, int, list[int], bytes]],
    out_path: Path,
    hidden_size: int,
    layer_count: int,
    vocab_size: int,
) -> None:
    dir_offset = 64

    # First calculate directory byte length so payload starts at 4096-byte page boundary
    dir_header_size = 8 + 4  # DIR_MAGIC + entry_count
    entries_meta_size = 0
    for name, _, shape, _ in tensors:
        name_bytes = name.encode("utf-8")
        entries_meta_size += 2 + len(name_bytes) + 1 + 1 + (len(shape) * 8) + 8 + 8 + 1

    payload_cursor = align_up(dir_offset + dir_header_size + entries_meta_size, PAGE_ALIGN)

    dir_buf = bytearray()
    dir_buf.extend(DIR_MAGIC)
    dir_buf.extend(struct.pack("<I", len(tensors)))

    payload_chunks: list[tuple[int, bytes]] = []
    for name, dtype_code, shape, raw in tensors:
        aligned_off = align_up(payload_cursor, PAGE_ALIGN)
        name_bytes = name.encode("utf-8")
        dir_buf.extend(struct.pack("<H", len(name_bytes)))
        dir_buf.extend(name_bytes)
        dir_buf.append(dtype_code)
        dir_buf.append(len(shape))
        for dim in shape:
            dir_buf.extend(struct.pack("<Q", dim))
        dir_buf.extend(struct.pack("<Q", aligned_off))
        dir_buf.extend(struct.pack("<Q", len(raw)))
        dir_buf.append(0)  # no quant_meta

        payload_chunks.append((aligned_off, raw))
        payload_cursor = aligned_off + len(raw)

    with out_path.open("wb") as out:
        # 32-byte fixed header
        out.write(HEADER_MAGIC)
        out.write(
            struct.pack(
                "<IIIIII",
                SUPPORTED_VERSION,
                len(tensors),
                hidden_size,
                layer_count,
                vocab_size,
                dir_offset,
            )
        )
        # Pad to dir_offset
        out.write(b"\x00" * (dir_offset - 32))
        out.write(dir_buf)

        # Write aligned payloads
        for offset, raw in payload_chunks:
            cur = out.tell()
            if offset > cur:
                out.write(b"\x00" * (offset - cur))
            out.write(raw)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert non-GGUF models (SafeTensors, PyTorch, ONNX) to native .oktin format"
    )
    parser.add_argument("input", type=Path, help="Input model file (.safetensors, .index.json, .bin/.pt/.pth, .onnx)")
    parser.add_argument("output", type=Path, help="Output .oktin file path")
    parser.add_argument("--hidden-size", type=int, default=0)
    parser.add_argument("--layer-count", type=int, default=0)
    parser.add_argument("--vocab-size", type=int, default=0)
    args = parser.parse_args()

    inp: Path = args.input
    lower = inp.name.lower()

    if lower.endswith(".gguf"):
        print("Error: GGUF format is intentionally excluded in Oktin v0.1.", file=sys.stderr)
        sys.exit(1)

    if lower.endswith(".safetensors") or lower.endswith(".safetensors.index.json"):
        tensors = list(iter_safetensors(inp))
    elif lower.endswith((".bin", ".pt", ".pth")):
        tensors = list(iter_pytorch(inp))
    elif lower.endswith(".onnx"):
        tensors = list(iter_onnx(inp))
    else:
        print(f"Error: unsupported input extension for '{inp}'", file=sys.stderr)
        sys.exit(1)

    cfg_h, cfg_l, cfg_v = read_config_metadata(inp.parent)
    hidden = args.hidden_size or cfg_h
    layers = args.layer_count or cfg_l
    vocab = args.vocab_size or cfg_v

    write_oktin(tensors, args.output, hidden, layers, vocab)
    print(f"Converted {len(tensors)} tensors from '{inp.name}' -> '{args.output}' (page-aligned 4KB)")


if __name__ == "__main__":
    main()
