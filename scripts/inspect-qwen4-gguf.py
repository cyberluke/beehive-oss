#!/usr/bin/env python3
"""Inspect a Qwen4 / MoE / hybrid GGUF (single file, full set, or partial shard 1).

Reports architecture, context limits, QSA compression/indexer parameters,
MTP tensors, PLE/vocab metadata, and exact per-tensor quantization type mix
for ``ffn_*_exps`` (P5 CPU-offloaded expert audit) using the repo's ``gguf-py``.

Usage:
  python scripts/inspect-qwen4-gguf.py MODEL.gguf [--json] [--follow-splits] [--per-layer]
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
GGUF_PY = REPO_ROOT / "gguf-py"
if str(GGUF_PY) not in sys.path:
    sys.path.insert(0, str(GGUF_PY))

import gguf  # noqa: E402


EXPS_RE = re.compile(r"(?:^|\.)ffn_([a-z0-9_]+?_(?:ch)?exps)\.weight$")
BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        return _to_jsonable(value.tolist())
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _field_val(reader: gguf.GGUFReader, key: str, default: Any = None) -> Any:
    f = reader.get_field(key)
    if f is None:
        return default
    try:
        return _to_jsonable(f.contents())
    except Exception:
        return default


def _discover_shards(path: Path, follow_splits: bool) -> list[Path]:
    if not follow_splits:
        return [path]
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", path.name)
    if not m:
        return [path]
    prefix, _, total_s = m.groups()
    total = int(total_s)
    found: list[Path] = []
    for idx in range(1, total + 1):
        cand = path.with_name(f"{prefix}-{idx:05d}-of-{total:05d}.gguf")
        if cand.is_file():
            found.append(cand)
        else:
            alt = sorted(path.parent.glob(f"*-{idx:05d}-of-{total:05d}.gguf"))
            if alt:
                found.append(alt[0])
    return found or [path]


def _quant_name(qtype: gguf.GGMLQuantizationType | int) -> str:
    try:
        return gguf.GGMLQuantizationType(qtype).name
    except ValueError:
        return f"UNKNOWN_{int(qtype)}"


def _mib(nbytes: int) -> float:
    return round(nbytes / (1024.0 * 1024.0), 2)


def inspect_gguf(path: Path, follow_splits: bool = False) -> dict[str, Any]:
    shards = _discover_shards(path, follow_splits)
    readers = [(s, gguf.GGUFReader(str(s), mode="r")) for s in shards]
    primary_path, r0 = readers[0]

    arch = _field_val(r0, "general.architecture", "unknown")
    p = f"{arch}." if arch and arch != "unknown" else ""

    # Context & RoPE
    context_info = {
        "context_length": _field_val(r0, f"{p}context_length"),
        "block_count": _field_val(r0, f"{p}block_count"),
        "embedding_length": _field_val(r0, f"{p}embedding_length"),
        "feed_forward_length": _field_val(r0, f"{p}feed_forward_length"),
        "full_attention_interval": _field_val(r0, f"{p}full_attention_interval"),
        "recurrent_layers": _field_val(r0, f"{p}attention.recurrent_layers"),
        "rope_freq_base": _field_val(r0, f"{p}rope.freq_base"),
        "rope_dimension_count": _field_val(r0, f"{p}rope.dimension_count"),
        "rope_dimension_sections": _field_val(r0, f"{p}rope.dimension_sections"),
        "rope_scaling_type": _field_val(r0, f"{p}rope.scaling.type"),
        "rope_scaling_factor": _field_val(r0, f"{p}rope.scaling.factor"),
        "rope_scaling_original_context_length": _field_val(r0, f"{p}rope.scaling.original_context_length"),
    }

    # Attention / QSA / Indexer / HC / MoE params
    compress_ratios = _field_val(r0, f"{p}attention.compress_ratios")
    qsa_info = {
        "head_count": _field_val(r0, f"{p}attention.head_count"),
        "head_count_kv": _field_val(r0, f"{p}attention.head_count_kv"),
        "key_length": _field_val(r0, f"{p}attention.key_length"),
        "value_length": _field_val(r0, f"{p}attention.value_length"),
        "dsv4_compress_ratios": compress_ratios,
        "compress_ratios_nonzero_layers": (
            [i for i, v in enumerate(compress_ratios) if v]
            if isinstance(compress_ratios, list)
            else None
        ),
        "indexer_head_count": _field_val(r0, f"{p}attention.indexer.head_count"),
        "indexer_head_size": _field_val(r0, f"{p}attention.indexer.key_length"),
        "indexer_top_k": _field_val(r0, f"{p}attention.indexer.top_k"),
        "hc_count": _field_val(r0, f"{p}hyper_connection.count"),
        "hc_low_rank": _field_val(r0, f"{p}hyper_connection.low_rank"),
        "ssm_conv_kernel": _field_val(r0, f"{p}ssm.conv_kernel"),
        "ssm_state_size": _field_val(r0, f"{p}ssm.state_size"),
        "ssm_group_count": _field_val(r0, f"{p}ssm.group_count"),
        "ssm_inner_size": _field_val(r0, f"{p}ssm.inner_size"),
        "ssm_time_step_rank": _field_val(r0, f"{p}ssm.time_step_rank"),
        "expert_count": _field_val(r0, f"{p}expert_count"),
        "expert_used_count": _field_val(r0, f"{p}expert_used_count"),
        "expert_feed_forward_length": _field_val(r0, f"{p}expert_feed_forward_length"),
        "expert_shared_feed_forward_length": _field_val(r0, f"{p}expert_shared_feed_forward_length"),
    }

    # PLE & Vocab metadata
    tokens_field = r0.get_field("tokenizer.ggml.tokens")
    token_count = len(tokens_field.data) if tokens_field is not None else None
    ple_info = {
        "vocab_size_kv": _field_val(r0, f"{p}vocab_size"),
        "tokenizer_tokens_len": token_count,
        "tokenizer_model": _field_val(r0, "tokenizer.ggml.model"),
        "tokenizer_pre": _field_val(r0, "tokenizer.ggml.pre"),
        "eos_token_id": _field_val(r0, "tokenizer.ggml.eos_token_id"),
        "padding_token_id": _field_val(r0, "tokenizer.ggml.padding_token_id"),
        "embedding_length_per_layer_input": _field_val(r0, f"{p}embedding_length_per_layer_input"),
        "ple_layers": _field_val(r0, f"{p}ple.layers"),
        "ple_ngram_size": _field_val(r0, f"{p}ple.ngram_size"),
        "ple_heads_per_ngram": _field_val(r0, f"{p}ple.heads_per_ngram"),
        "ple_conv_kernel": _field_val(r0, f"{p}ple.conv_kernel"),
        "ple_head_offsets": _field_val(r0, f"{p}ple.head_offsets"),
        "ple_head_vocab_sizes": _field_val(r0, f"{p}ple.head_vocab_sizes"),
        "ple_layer_multipliers": _field_val(r0, f"{p}ple.layer_multipliers"),
        "ple_eos_token_id": _field_val(r0, f"{p}ple.eos_token_id"),
        "ple_image_token_id": _field_val(r0, f"{p}ple.image_token_id"),
        "has_chat_template": r0.get_field("tokenizer.chat_template") is not None,
    }

    # Split metadata
    split_info = {
        "split_no": _field_val(r0, "split.no"),
        "split_count": _field_val(r0, "split.count"),
        "split_tensors_count": _field_val(r0, "split.tensors.count"),
        "inspected_shards": [
            {"path": str(s), "size_bytes": s.stat().st_size, "tensors": len(rd.tensors)}
            for s, rd in readers
        ],
    }

    # Tensor scan
    nextn_layers = _field_val(r0, f"{p}nextn_predict_layers")
    block_count = context_info["block_count"]
    trunk_blocks = (
        int(block_count) - int(nextn_layers or 0)
        if isinstance(block_count, int)
        else None
    )

    all_quant_counts: Counter[str] = Counter()
    all_quant_bytes: Counter[str] = Counter()
    exps_by_qtype: Counter[str] = Counter()
    exps_bytes_by_qtype: Counter[str] = Counter()
    exps_elems_by_qtype: Counter[str] = Counter()
    exps_by_role_qtype: dict[str, Counter[str]] = defaultdict(Counter)
    exps_bytes_by_role_qtype: dict[str, Counter[str]] = defaultdict(Counter)
    exps_per_layer: list[dict[str, Any]] = []
    mtp_tensors: list[dict[str, Any]] = []
    ple_tensors: list[dict[str, Any]] = []
    non_exps_quant: dict[str, Counter[str]] = defaultdict(Counter)

    total_tensor_bytes = 0
    total_tensors = 0

    for shard_path, rd in readers:
        for t in rd.tensors:
            total_tensors += 1
            qname = _quant_name(t.tensor_type)
            nbytes = int(t.n_bytes)
            nelems = int(t.n_elements)
            shape = [int(x) for x in t.shape.tolist()]
            total_tensor_bytes += nbytes
            all_quant_counts[qname] += 1
            all_quant_bytes[qname] += nbytes

            m_exp = EXPS_RE.search(t.name)
            m_blk = BLK_RE.match(t.name)
            blk_idx = int(m_blk.group(1)) if m_blk else None
            subname = m_blk.group(2) if m_blk else t.name

            is_mtp = (
                "nextn" in t.name
                or "mtp." in t.name
                or (trunk_blocks is not None and blk_idx is not None and blk_idx >= trunk_blocks)
            )
            if is_mtp:
                mtp_tensors.append({
                    "name": t.name,
                    "type": qname,
                    "shape": shape,
                    "n_bytes": nbytes,
                    "shard": shard_path.name,
                })

            if "per_layer_token_embd" in t.name or ".ple_" in t.name or subname.startswith("ple_"):
                ple_tensors.append({
                    "name": t.name,
                    "type": qname,
                    "shape": shape,
                    "n_bytes": nbytes,
                    "shard": shard_path.name,
                })

            if m_exp:
                role = f"ffn_{m_exp.group(1)}"
                exps_by_qtype[qname] += 1
                exps_bytes_by_qtype[qname] += nbytes
                exps_elems_by_qtype[qname] += nelems
                exps_by_role_qtype[role][qname] += 1
                exps_bytes_by_role_qtype[role][qname] += nbytes
                exps_per_layer.append({
                    "layer": blk_idx,
                    "role": role,
                    "name": t.name,
                    "type": qname,
                    "shape": shape,
                    "n_bytes": nbytes,
                    "is_mtp": is_mtp,
                    "shard": shard_path.name,
                })
            else:
                # Bucket dense / attention / router / shared-expert / embd tensors
                bucket = subname.split(".")[0] if "." in subname else subname
                non_exps_quant[bucket][qname] += 1

    exps_summary = {
        "total_exps_tensors": sum(exps_by_qtype.values()),
        "total_exps_bytes": sum(exps_bytes_by_qtype.values()),
        "total_exps_mib": _mib(sum(exps_bytes_by_qtype.values())),
        "by_quant_type": {
            qt: {
                "count": exps_by_qtype[qt],
                "bytes": exps_bytes_by_qtype[qt],
                "mib": _mib(exps_bytes_by_qtype[qt]),
                "elements": exps_elems_by_qtype[qt],
                "share_bytes_pct": round(
                    100.0 * exps_bytes_by_qtype[qt] / max(1, sum(exps_bytes_by_qtype.values())), 2
                ),
            }
            for qt, _ in exps_by_qtype.most_common()
        },
        "by_role": {
            role: {
                qt: {
                    "count": cnt,
                    "bytes": exps_bytes_by_role_qtype[role][qt],
                    "mib": _mib(exps_bytes_by_role_qtype[role][qt]),
                }
                for qt, cnt in counts.most_common()
            }
            for role, counts in sorted(exps_by_role_qtype.items())
        },
        "per_layer": sorted(
            exps_per_layer,
            key=lambda x: (x["layer"] if x["layer"] is not None else -1, x["role"]),
        ),
    }

    return {
        "file": str(primary_path),
        "general": {
            "architecture": arch,
            "name": _field_val(r0, "general.name"),
            "quantized_by": _field_val(r0, "general.quantized_by"),
            "file_type": _field_val(r0, "general.file_type"),
            "quantization_version": _field_val(r0, "general.quantization_version"),
            "size_label": _field_val(r0, "general.size_label"),
            "nextn_predict_layers": nextn_layers,
            "trunk_blocks": trunk_blocks,
            "total_tensors_inspected": total_tensors,
            "total_tensor_bytes": total_tensor_bytes,
            "total_tensor_mib": _mib(total_tensor_bytes),
        },
        "split": split_info,
        "context": context_info,
        "qsa": qsa_info,
        "ple_and_vocab": ple_info,
        "ple_tensors_present": ple_tensors,
        "mtp": {
            "nextn_predict_layers": nextn_layers,
            "tensor_count": len(mtp_tensors),
            "total_bytes": sum(t["n_bytes"] for t in mtp_tensors),
            "total_mib": _mib(sum(t["n_bytes"] for t in mtp_tensors)),
            "tensors": mtp_tensors,
        },
        "ffn_exps_p5": exps_summary,
        "all_tensors_by_quant": {
            qt: {
                "count": all_quant_counts[qt],
                "bytes": all_quant_bytes[qt],
                "mib": _mib(all_quant_bytes[qt]),
            }
            for qt, _ in all_quant_counts.most_common()
        },
        "non_exps_quant_by_role": {
            k: dict(v.most_common()) for k, v in sorted(non_exps_quant.items())
        },
    }


def print_human(report: dict[str, Any], show_per_layer: bool) -> None:
    g = report["general"]
    sp = report["split"]
    ctx = report["context"]
    qsa = report["qsa"]
    ple = report["ple_and_vocab"]
    mtp = report["mtp"]
    exps = report["ffn_exps_p5"]

    print(f"=== GGUF Inspection: {report['file']} ===")
    print(f"Architecture     : {g['architecture']} | name={g['name']} | size_label={g['size_label']} | quantized_by={g['quantized_by']}")
    print(f"Split            : shard {sp['split_no']} / {sp['split_count']} (split.tensors.count={sp['split_tensors_count']}), inspected_shards={len(sp['inspected_shards'])}")
    print(f"Blocks           : total={ctx['block_count']} | nextn_predict_layers={g['nextn_predict_layers']} | trunk={g['trunk_blocks']}")
    print(f"Context & RoPE   : context_length={ctx['context_length']} | full_attn_interval={ctx['full_attention_interval']} | rope_freq_base={ctx['rope_freq_base']} | rope_dim={ctx['rope_dimension_count']} | sections={ctx['rope_dimension_sections']}")
    print(f"QSA / Indexer    : heads={qsa['head_count']}/{qsa['head_count_kv']} (k={qsa['key_length']}, v={qsa['value_length']}) | indexer_heads={qsa['indexer_head_count']} | indexer_head_size={qsa['indexer_head_size']} | indexer_top_k={qsa['indexer_top_k']}")
    print(f"QSA Compress     : ratios={qsa['dsv4_compress_ratios']}")
    print(f"HC / SSM / MoE   : hc={qsa['hc_count']} (lr={qsa['hc_low_rank']}) | ssm=(conv={qsa['ssm_conv_kernel']}, state={qsa['ssm_state_size']}, groups={qsa['ssm_group_count']}, inner={qsa['ssm_inner_size']}, dt={qsa['ssm_time_step_rank']}) | experts={qsa['expert_used_count']}/{qsa['expert_count']} (ff={qsa['expert_feed_forward_length']}, shared_ff={qsa['expert_shared_feed_forward_length']})")
    print(f"PLE & Vocab      : vocab_kv={ple['vocab_size_kv']} | tokens_len={ple['tokenizer_tokens_len']} | pre={ple['tokenizer_pre']} | embd_per_layer={ple['embedding_length_per_layer_input']} | ple_layers={ple['ple_layers']} | ple_ngram={ple['ple_ngram_size']}x{ple['ple_heads_per_ngram']} | conv={ple['ple_conv_kernel']}")
    print(f"PLE Tensors Here : {len(report['ple_tensors_present'])} (per_layer_token_embd present: {any(t['name']=='per_layer_token_embd.weight' for t in report['ple_tensors_present'])})")
    print(f"MTP Tensors      : {mtp['tensor_count']} tensors ({mtp['total_mib']:.2f} MiB)")
    if mtp["tensors"]:
        mtp_q = Counter(t["type"] for t in mtp["tensors"])
        print(f"  MTP quant mix  : {dict(mtp_q.most_common())}")

    print(f"\n--- P5: CPU-Offloaded Expert (`ffn_*_exps`) Quant Type Mix ({exps['total_exps_tensors']} tensors, {exps['total_exps_mib']:.2f} MiB) ---")
    for qt, info in exps["by_quant_type"].items():
        print(f"  {qt:<10s}: {info['count']:4d} tensors | {info['mib']:9.2f} MiB ({info['share_bytes_pct']:5.2f}% bytes) | {info['elements']:,} elems")
    print("  By role:")
    for role, qmap in exps["by_role"].items():
        summary = ", ".join(f"{qt}={d['count']} ({d['mib']:.1f} MiB)" for qt, d in qmap.items())
        print(f"    {role:<20s}: {summary}")

    if show_per_layer and exps["per_layer"]:
        print("\n  Per-layer ffn_*_exps:")
        by_l: dict[int, list[str]] = defaultdict(list)
        for row in exps["per_layer"]:
            by_l[row["layer"] if row["layer"] is not None else -1].append(f"{row['role']}={row['type']}")
        for layer_idx in sorted(by_l):
            tag = "MTP" if (g["trunk_blocks"] is not None and layer_idx >= g["trunk_blocks"]) else "TRK"
            print(f"    blk.{layer_idx:02d} [{tag}]: " + ", ".join(by_l[layer_idx]))

    print("\n--- All Tensors Quant Mix ---")
    for qt, info in report["all_tensors_by_quant"].items():
        print(f"  {qt:<10s}: {info['count']:4d} tensors | {info['mib']:9.2f} MiB")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gguf", type=Path, help="Path to GGUF file (full or split shard 1)")
    ap.add_argument("--follow-splits", action="store_true", help="Also read sibling shards if present on disk")
    ap.add_argument("--per-layer", action="store_true", help="Print per-layer ffn_*_exps quant types")
    ap.add_argument("--json", action="store_true", help="Emit JSON instead of human summary")
    args = ap.parse_args()

    if not args.gguf.is_file():
        ap.error(f"file not found: {args.gguf}")

    report = inspect_gguf(args.gguf, follow_splits=args.follow_splits)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_human(report, show_per_layer=args.per_layer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
