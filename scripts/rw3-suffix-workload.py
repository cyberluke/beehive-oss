#!/usr/bin/env python3
"""
RW3 Round 2 Screening Workload Suite for draft-suffix + LLGuidance + Hybrid GDN.

Covers five realistic LUSI-style workload classes (plus negative prose control):
  1. tool_call_json     - LUSI host/model provisioning & structured tool-call JSON (with json_schema)
  2. multi_turn         - Multi-turn Beehive/LUSI engineering session with recurrent state reuse
  3. code_editing       - C++/CMake code review & incremental patch editing
  4. repeated_templates - Realistic LUSI node/inventory/benchmark card generation
  5. ordinary_prose     - Non-repetitive architectural prose (negative control for L_spec cost model)

Usage:
  python3 scripts/rw3-suffix-workload.py --mode dry-run
  python3 scripts/rw3-suffix-workload.py --mode bench --url http://127.0.0.1:8080 --out results.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class WorkloadCase:
    name: str
    category: str
    messages: List[Dict[str, str]]
    max_tokens: int = 256
    temperature: float = 0.0
    seed: int = 42
    json_schema: Optional[Dict[str, Any]] = None
    notes: str = ""


LUSI_TOOL_CALL_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "tool": {
            "type": "string",
            "enum": [
                "lusi_probe_host",
                "lusi_select_backend",
                "lusi_launch_server",
                "lusi_verify_inference",
            ],
        },
        "arguments": {
            "type": "object",
            "properties": {
                "host_id": {"type": "string"},
                "backend": {"type": "string", "enum": ["cpu_piledriver", "cpu_avx2", "cuda", "vulkan"]},
                "model_alias": {"type": "string"},
                "port": {"type": "integer"},
                "cache_type_k": {"type": "string", "enum": ["f16", "q8_0", "q4_0", "kvarn4"]},
                "cache_type_v": {"type": "string", "enum": ["f16", "q8_0", "kvarn4"]},
                "spec_type": {"type": "string", "enum": ["none", "draft-suffix", "ngram-mod"]},
            },
            "required": ["host_id", "backend", "model_alias", "port"],
            "additionalProperties": False,
        },
        "reason": {"type": "string"},
    },
    "required": ["tool", "arguments", "reason"],
    "additionalProperties": False,
}


def build_workloads() -> List[WorkloadCase]:
    cases: List[WorkloadCase] = []

    # 1. LUSI Tool-Call JSON (LLGuidance constrained)
    tool_history = (
        "Previously executed LUSI provisioning steps on this host:\n"
        'Step 1: {"tool": "lusi_probe_host", "arguments": {"host_id": "opteron-6328-node0", '
        '"backend": "cpu_piledriver", "model_alias": "bonsai2-2b-pq2", "port": 8080, '
        '"cache_type_k": "q4_0", "cache_type_v": "q8_0", "spec_type": "draft-suffix"}, '
        '"reason": "Probe NUMA topology and CPUID flags before launching Beehive."}\n'
        'Step 2: {"tool": "lusi_select_backend", "arguments": {"host_id": "opteron-6328-node0", '
        '"backend": "cpu_piledriver", "model_alias": "bonsai2-2b-pq2", "port": 8080, '
        '"cache_type_k": "q4_0", "cache_type_v": "q8_0", "spec_type": "draft-suffix"}, '
        '"reason": "Select bdver2 Piledriver backend without AVX2."}\n'
    )
    cases.append(
        WorkloadCase(
            name="lusi_tool_call_json",
            category="tool_call_json",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are the LUSI local AI orchestrator. Emit the next provisioning tool "
                        "call strictly matching the required JSON schema."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        tool_history
                        + "\nNow emit Step 3 to launch the Beehive server on host_id "
                        '"opteron-6328-node0" with backend "cpu_piledriver", model_alias '
                        '"bonsai2-2b-pq2", port 8080, cache_type_k "q4_0", cache_type_v "q8_0", '
                        'and spec_type "draft-suffix".'
                    ),
                },
            ],
            max_tokens=160,
            temperature=0.0,
            json_schema=LUSI_TOOL_CALL_SCHEMA,
            notes="Tests LLGuidance forced tokens + schema-filtered suffix matches.",
        )
    )

    # 2. Multi-turn conversation (preserving session continuity across turns)
    cases.append(
        WorkloadCase(
            name="lusi_multi_turn_config",
            category="multi_turn",
            messages=[
                {
                    "role": "system",
                    "content": "You are a concise BeeLlama systems engineer helping configure LUSI on Dual Opteron 6328.",
                },
                {
                    "role": "user",
                    "content": (
                        "Here is our baseline launch command:\n"
                        "`beehive-server -m ~/beellama-bench-models/Ternary-Bonsai-2-2B-PQ2_0.gguf "
                        "-c 8192 -t 8 -tb 16 --cache-type-k q4_0 --cache-type-v q8_0 --port 8080`\n"
                        "List the exact flags to enable draft-suffix speculative decoding and explain why NUMA threads are 8/16."
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "Add `--spec-type draft-suffix --spec-draft-n-max 16` to the command:\n"
                        "`beehive-server -m ~/beellama-bench-models/Ternary-Bonsai-2-2B-PQ2_0.gguf "
                        "-c 8192 -t 8 -tb 16 --cache-type-k q4_0 --cache-type-v q8_0 "
                        "--spec-type draft-suffix --spec-draft-n-max 16 --port 8080`\n"
                        "Dual Opteron 6328 has 8 shared-FPU Bulldozer/Piledriver modules (16 integer cores): "
                        "`-t 8` avoids decode FPU contention across siblings while `-tb 16` saturates prefill."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Great. Now output the updated command for the 4B PQ2_0 model on port 8090 with "
                        "`-c 16384`, keeping all other flags identical, followed by the curl health check."
                    ),
                },
            ],
            max_tokens=192,
            temperature=0.0,
            notes="Tests multi-turn suffix reuse + checkpointed assistant seam continuity.",
        )
    )

    # 3. Code editing (incremental C++ struct/method patch)
    cpp_snippet = """struct common_suffix_cost_params {
    int32_t max_spec_tokens           = 16;
    int32_t min_spec_tokens           = 0;
    int32_t max_depth                 = 64;
    float   verify_cost_per_token     = 0.08f;
    float   rollback_cost             = 0.12f;
    float   checkpoint_cost           = 0.50f;
    float   min_net_gain              = 0.05f;
    uint32_t rs_rollback_limit        = 0;
    bool    rollback_always_checkpoints = false;
};"""
    cases.append(
        WorkloadCase(
            name="cpp_struct_refactor_edit",
            category="code_editing",
            messages=[
                {
                    "role": "system",
                    "content": "Output only the updated C++ struct preserving exact field ordering and comments.",
                },
                {
                    "role": "user",
                    "content": (
                        "Update the following C++ struct to change `max_spec_tokens` default from `16` to `24` "
                        "and `min_net_gain` from `0.05f` to `0.04f`, keeping every other field verbatim:\n\n"
                        f"```cpp\n{cpp_snippet}\n```"
                    ),
                },
            ],
            max_tokens=180,
            temperature=0.0,
            notes="Tests suffix tree code-editing continuation across verbatim copied lines.",
        )
    )

    # 4. Repeated structured inventory / benchmark cards
    inventory_examples = (
        "Host Inventory Entries:\n"
        "- node: opteron-node0 | cpu: AMD Opteron 6328 | isa: avx,fma4,xop,f16c | numa_node: 0 | ram_gib: 15.5 | status: online\n"
        "- node: opteron-node1 | cpu: AMD Opteron 6328 | isa: avx,fma4,xop,f16c | numa_node: 1 | ram_gib: 15.5 | status: online\n"
        "- node: opteron-node2 | cpu: AMD Opteron 6328 | isa: avx,fma4,xop,f16c | numa_node: 2 | ram_gib: 15.5 | status: online\n"
    )
    cases.append(
        WorkloadCase(
            name="lusi_inventory_templates",
            category="repeated_templates",
            messages=[
                {
                    "role": "system",
                    "content": "Continue the host inventory list in the exact pipe-delimited format.",
                },
                {
                    "role": "user",
                    "content": (
                        inventory_examples
                        + "Generate entries for `opteron-node3` (numa_node 3, online) and summarize total RAM."
                    ),
                },
            ],
            max_tokens=160,
            temperature=0.0,
            notes="Tests variable-length template continuations with numeric variations.",
        )
    )

    # 5. Ordinary prose (negative control: cost model should avoid harmful over-speculation)
    cases.append(
        WorkloadCase(
            name="ordinary_architecture_prose",
            category="ordinary_prose",
            messages=[
                {
                    "role": "system",
                    "content": "You are a clear, concise systems architect.",
                },
                {
                    "role": "user",
                    "content": (
                        "Explain in two concise paragraphs why memory bandwidth saturation and shared "
                        "floating-point front-ends create distinct bottlenecks between prefill and "
                        "autoregressive token decoding on multi-socket NUMA servers."
                    ),
                },
            ],
            max_tokens=220,
            temperature=0.0,
            notes="Negative control: low suffix repetition; adaptive L_spec should stay near 0.",
        )
    )

    return cases


def post_chat_completion(
    url: str,
    case: WorkloadCase,
    model_name: str,
    timeout_s: float = 120.0,
) -> Dict[str, Any]:
    endpoint = url.rstrip("/") + "/v1/chat/completions"
    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": case.messages,
        "max_tokens": case.max_tokens,
        "temperature": case.temperature,
        "seed": case.seed,
        "stream": False,
    }
    if case.json_schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": case.name,
                "strict": True,
                "schema": case.json_schema,
            },
        }

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    wall_s = time.perf_counter() - t0
    data = json.loads(raw)

    choices = data.get("choices") or []
    content = choices[0]["message"]["content"] if choices else ""
    timings = data.get("timings") or {}

    schema_valid: Optional[bool] = None
    if case.json_schema is not None:
        try:
            parsed = json.loads(content)
            schema_valid = (
                isinstance(parsed, dict)
                and "tool" in parsed
                and "arguments" in parsed
                and "reason" in parsed
            )
        except Exception:
            schema_valid = False

    draft_n = timings.get("draft_n", 0)
    draft_acc = timings.get("draft_n_accepted", 0)
    return {
        "name": case.name,
        "category": case.category,
        "wall_s": round(wall_s, 4),
        "prompt_n": timings.get("prompt_n", 0),
        "predicted_n": timings.get("predicted_n", 0),
        "prompt_per_second": round(timings.get("prompt_per_second", 0.0), 2),
        "predicted_per_second": round(timings.get("predicted_per_second", 0.0), 2),
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "draft_accept_rate": round(draft_acc / draft_n, 4) if draft_n else 0.0,
        "schema_valid": schema_valid,
        "output_preview": content[:160],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="RW3 LUSI suffix-decoding screening workloads")
    parser.add_argument("--mode", choices=["dry-run", "bench"], default="dry-run")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="default")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    workloads = build_workloads()

    if args.mode == "dry-run":
        summary = {
            "count": len(workloads),
            "categories": [w.category for w in workloads],
            "cases": [asdict(w) for w in workloads],
        }
        text = json.dumps(summary, indent=2)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(text)
        else:
            print(f"Loaded {len(workloads)} RW3 suffix screening workloads: {', '.join(w.name for w in workloads)}")
        return 0

    results = []
    for case in workloads:
        try:
            res = post_chat_completion(args.url, case, args.model)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            res = {"name": case.name, "category": case.category, "error": str(exc)}
        results.append(res)
        print(json.dumps(res))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"url": args.url, "model": args.model, "results": results}, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
