#!/usr/bin/env python3
"""Read a GGUF header/metadata without touching tensor data.

Useful when a model is still downloading or when only the architecture keys are
needed (``llama-gguf`` / GGUFReader read tensor payloads eagerly).

Usage: python scripts/gguf-metadata-peek.py MODEL.gguf [--all]
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

GGUF_MAGIC = 0x46554747
TYPE_NAMES = {
    0: "uint8", 1: "int8", 2: "uint16", 3: "int16", 4: "uint32", 5: "int32",
    6: "float32", 7: "bool", 8: "string", 9: "array", 10: "uint64", 11: "int64",
    12: "float64",
}
SCALAR = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B",
    10: "<Q", 11: "<q", 12: "<d",
}


def read_exact(f, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise EOFError(f"expected {n} bytes, got {len(data)}")
    return data


def read_string(f) -> str:
    (n,) = struct.unpack("<Q", read_exact(f, 8))
    return read_exact(f, n).decode("utf-8", errors="replace")


def read_value(f, vtype: int):
    if vtype == 8:
        return read_string(f)
    if vtype == 9:
        item_type, count = struct.unpack("<IQ", read_exact(f, 12))
        if item_type == 8:
            return [read_string(f) for _ in range(count)]
        fmt = SCALAR.get(item_type)
        if fmt is None:
            raise ValueError(f"unsupported array item type {item_type}")
        size = struct.calcsize(fmt)
        raw = read_exact(f, size * count)
        return list(struct.unpack("<" + fmt[1] * count, raw))
    fmt = SCALAR.get(vtype)
    if fmt is None:
        raise ValueError(f"unsupported value type {vtype}")
    return struct.unpack(fmt, read_exact(f, struct.calcsize(fmt)))[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--all", action="store_true", help="print every key, not just architecture metadata")
    ap.add_argument("--tensors", action="store_true", help="also print tensor names, shapes and types")
    args = ap.parse_args()

    path = Path(args.model)
    with path.open("rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<IIQQ", read_exact(f, 24))
        if magic != GGUF_MAGIC:
            raise SystemExit(f"not a GGUF file: magic=0x{magic:08x}")
        print(f"file={path}")
        print(f"version={version} tensors={n_tensors} metadata_kv={n_kv} size={path.stat().st_size}")

        for _ in range(n_kv):
            key = read_string(f)
            (vtype,) = struct.unpack("<I", read_exact(f, 4))
            value = read_value(f, vtype)
            if not args.all and not (key.startswith(("aion.", "general.architecture", "general.name"))):
                continue
            if isinstance(value, list) and len(value) > 64:
                shown = value[:64] + ["..."]
            else:
                shown = value
            print(f"{key} ({TYPE_NAMES.get(vtype, vtype)}) = {shown}")

        if args.tensors:
            for _ in range(n_tensors):
                name = read_string(f)
                (n_dims,) = struct.unpack("<I", read_exact(f, 4))
                dims = struct.unpack("<" + "Q" * n_dims, read_exact(f, 8 * n_dims))
                ttype, _offset = struct.unpack("<IQ", read_exact(f, 12))
                print(f"tensor {name} dims={dims} type={ttype}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
