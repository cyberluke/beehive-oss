#!/usr/bin/env python3
"""BEEHIVE: PILEDRIVER RACING WEEKEND II (RW2) Adjudication Harness.

Builds on scripts/opteron-bench-harness.py to adjudicate all four RW2 matrices
under strict /tmp/opteron_bench.lock, env-gate, and audit-bdver2-isa.py (disallowed=0):
  1. compiler-race    : Source-built Piledriver Clang vs AMD Open64 (C-ABI kernels)
                        vs Clang 23.1.7 vs GCC 13.3 (-fschedule-insns -fsched-pressure),
                        including PGO-trained Beehive builds.
  2. layout-matrix    : N-D Physical Tensor Layout Matrix (row/bank/channel/hugepage/
                        colored layouts vs Weekend I 143f5f5e9 baseline) measuring BOTH
                        synthetic DRAM row/bank conflict rates & E2E Aion + Bonsai 2B/4B.
  3. ternary-c14-c27  : Geometric C-14 vs C-27 Matrix across PTQ1_0, TQ1_0, TQ2_0
                        (M=1, M=16, M=64), LUT build cost, L1D footprint, and E2E
                        Bonsai-2 2B/4B tok/s + KLD <= 0.001.
  4. bonsai-multiturn : P1-A Bonsai Multi-Turn Acceptance Suite wrapper
                        (scripts/rw2-bonsai-multiturn-test.py) under bench lock & ISA gate.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
DEFAULT_MODELS_DIR = Path.home() / "beellama-bench-models"
DEFAULT_REF_BIN = Path.home() / "beellama-campaign" / "ref-bin"
DEFAULT_RW2_RESULTS_DIR = REPO_ROOT / "benches" / "rw2-campaign" / "results"
DEFAULT_RW2_CACHE_DIR = REPO_ROOT / "benches" / "rw2-campaign" / "cache"
MULTITURN_SCRIPT = SCRIPTS_DIR / "rw2-bonsai-multiturn-test.py"
QUALITY_SCRIPT = SCRIPTS_DIR / "opteron-quality-gates.py"


def _load_base_harness() -> Any:
    hp = SCRIPTS_DIR / "opteron-bench-harness.py"
    spec = importlib.util.spec_from_file_location("opteron_bench_harness", hp)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BASE = _load_base_harness()

RW2_CONTRACT: dict[str, Any] = {
    "campaign": "BEEHIVE: PILEDRIVER RACING WEEKEND II",
    "baseline_sha": "143f5f5e9",
    "host_lock": "/tmp/opteron_bench.lock",
    "env_gate": {
        "loadavg1_warn": 2.0,
        "loadavg1_abort": 4.0,
        "max_foreign_cpu_cores": 1.5,
        "max_k10temp_c": 60.0,
        "cpu_mhz_idle_min": 3600.0,
        "cpu_mhz_boost_max": 4100.0,
        "min_node_free_reclaimable_mib": 1024.0,
    },
    "isa_gate": {
        "disallowed_avx2_avx512_vnni_bmi2_amx": 0,
        "require_xop": True,
        "elf_note_x86_64_v3_v4": 0,
    },
    "statistics": {
        "warmup_min": 1,
        "rounds_screen_min": 3,
        "rounds_final_min": 5,
        "schedule": "balanced_latin_or_abba",
        "required_fields": ["median", "iqr", "mad", "min", "max", "raw"],
    },
    "quality_thresholds": {
        "lossless_ternary_roundtrip": "exact_0_diff (test-prism-quants)",
        "kernel_parity_rel_rmse": "<= 2e-3 vs use_ref=true",
        "kld_mean_lossless_or_layout_or_c14": "<= 0.001 (--ppl-full vs ref-bin)",
        "top1_agreement": ">= 0.995",
        "kld_mean_lossy_kv": "<= 0.025 (kvarn4) / <= 0.028 (q4_0/q8_0)",
    },
    "bonsai_multiturn_acceptance": {
        "turn2_3_4_cache_n": "> 0 and >= 70% of turn1 prompt_tokens",
        "turn2_ttft_vs_turn1_ttft": "strictly faster (ttft_turn2 < ttft_turn1)",
        "divergence_rollback": "partial cache_n > 0, zero stale pre-edit leakage, exact match vs cache_prompt=false oracle",
        "json_schema_tool_call": "100% schema valid + cache_n > 0",
        "slot_migration_and_save_restore": "cache_n > 0 across slot eviction/RAM reload & /slots save/restore",
        "concurrent_interleaved_sessions": "zero cross-session secret leakage + monotonic cache_n",
        "telemetry_required": [
            "cache_n", "cache_reprocessed_n", "prompt_n", "ttft_ms", "wall_ms",
            "cache_checkpoint_restore_ms", "cache_ram_load_ms", "peak_rss_mib",
        ],
    },
}

RW2_MODELS: dict[str, dict[str, Any]] = {
    "aion-q4": {
        "file": "Aion-1.0-Instruct-2.3B-Abliterated-Q4_K_M.gguf",
        "kv_args": [],
        "bench_args": ["-p", "128", "-n", "32,128"],
    },
    "bonsai2b-ptq1": {
        "file": "Ternary-Bonsai-2-2B-PTQ1_0.gguf",
        "kv_args": [],
        "bench_args": ["-p", "128", "-n", "32,128"],
    },
    "bonsai2b-pq2": {
        "file": "Ternary-Bonsai-2-2B-PQ2_0.gguf",
        "kv_args": [],
        "bench_args": ["-p", "128", "-n", "32,128"],
    },
    "bonsai4b-ptq1": {
        "file": "Ternary-Bonsai-2-4B-PTQ1_0.gguf",
        "kv_args": [],
        "bench_args": ["-p", "128", "-n", "32,128"],
    },
    "bonsai4b-pq2": {
        "file": "Ternary-Bonsai-2-4B-PQ2_0.gguf",
        "kv_args": [],
        "bench_args": ["-p", "128", "-n", "32,128"],
    },
}


def resolve_bin(bin_dir: Path, name: str) -> Path:
    for cand in (bin_dir / name, bin_dir / f"{name}.exe"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Binary {name} not found in {bin_dir}")


def wait_environment_gate(skip: bool) -> dict[str, Any]:
    if skip:
        return {"passed": True, "skipped": True}
    import time as _t
    gate = BASE.check_environment_gate()
    for _ in range(18):
        if gate.get("passed"):
            return gate
        _t.sleep(10.0)
        gate = BASE.check_environment_gate()
    return gate


def with_bin_ld_path(bin_dir: Path, env_overrides: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    if platform.system() == "Linux":
        cur_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{bin_dir}:{cur_ld}" if cur_ld else str(bin_dir)
    return env


def discover_isa_targets(bin_dir: Path) -> list[Path]:
    names = [
        "libggml-cpu.so",
        "libggml-cpu-piledriver.so",
        "libggml.so",
        "libggml-base.so",
        "libllama.so",
        "libbeehive-bench-impl.so",
        "libbeehive-server-impl.so",
        "libbeehive-perplexity-impl.so",
        "beehive-bench",
        "llama-bench",
        "beehive-server",
        "beehive-perplexity",
        "beehive-numa-matrix",
    ]
    found: list[Path] = []
    for n in names:
        for cand in (bin_dir / n, bin_dir / f"{n}.exe"):
            if cand.exists() and cand not in found:
                found.append(cand)
    return found


def audit_bdver2_bin_dir(bin_dir: Path, require_xop: bool = True) -> dict[str, Any]:
    targets = discover_isa_targets(bin_dir)
    if not targets:
        raise FileNotFoundError(f"No auditable binaries found in {bin_dir}")
    cmd = [sys.executable, str(BASE.ISA_AUDITOR), "--json", *[str(t) for t in targets]]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    report = json.loads(proc.stdout) if proc.stdout.strip() else {"passed": False, "stderr": proc.stderr}
    passed = (proc.returncode == 0) and bool(report.get("passed"))

    if require_xop:
        xop_targets = [t for t in targets if "ggml-cpu" in t.name]
        if xop_targets:
            xcmd = [sys.executable, str(BASE.ISA_AUDITOR), "--require-xop", "--json", *[str(t) for t in xop_targets]]
            xproc = subprocess.run(xcmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            xrep = json.loads(xproc.stdout) if xproc.stdout.strip() else {"passed": False}
            if xproc.returncode != 0 or not xrep.get("passed"):
                passed = False
                report["xop_cpu_audit"] = xrep

    # On Linux, also verify zero x86-64-v3 / x86-64-v4 ELF GNU properties (conda sysroot trap)
    elf_notes: list[dict[str, Any]] = []
    if platform.system() == "Linux":
        for t in targets:
            r = subprocess.run(["readelf", "-n", str(t)], capture_output=True, text=True, errors="replace")
            bad = [
                ln.strip()
                for ln in r.stdout.splitlines()
                if any(tok in ln for tok in ("x86-64-v3", "x86-64-v4", "AVX2", "AVX512"))
            ]
            elf_notes.append({"target": str(t), "bad_notes": bad})
            if bad:
                passed = False

    return {
        "bin_dir": str(bin_dir),
        "passed": passed,
        "isa_report": report,
        "elf_notes": elf_notes,
    }


def build_latin_rotation_schedule(arm_labels: list[str], rounds: int) -> list[list[str]]:
    n = len(arm_labels)
    if n == 0:
        return []
    if n == 2:
        return [
            [arm_labels[0], arm_labels[1]] if r % 2 == 0 else [arm_labels[1], arm_labels[0]]
            for r in range(rounds)
        ]
    sched: list[list[str]] = []
    for r in range(rounds):
        shift = r % n
        row = [arm_labels[(i + shift) % n] for i in range(n)]
        if r % 2 == 1:
            row = list(reversed(row))
        sched.append(row)
    return sched


def parse_arm_spec(spec: str) -> dict[str, Any]:
    """Parse 'label=bin_dir[:KEY=VAL,KEY2=VAL2]'."""
    if "=" not in spec:
        raise ValueError(f"Invalid --arm spec '{spec}'; expected label=bin_dir[:K=V,...]")
    label, rest = spec.split("=", 1)
    env: dict[str, str] = {}
    if ":" in rest:
        # Careful on Windows drive letters like C:\...
        parts = rest.split(":")
        if len(parts[0]) == 1 and parts[0].isalpha():
            bin_part = f"{parts[0]}:{parts[1]}"
            env_parts = parts[2:]
        else:
            bin_part = parts[0]
            env_parts = parts[1:]
        for chunk in env_parts:
            for item in chunk.split(","):
                item = item.strip()
                if not item:
                    continue
                k, v = item.split("=", 1)
                env[k.strip()] = v.strip()
    else:
        bin_part = rest
    return {"label": label.strip(), "bin_dir": Path(bin_part.strip()), "env": env}


def parse_llama_bench_json(stdout_text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    rows = json.loads(stdout_text)
    if not isinstance(rows, list):
        return out
    for row in rows:
        np = int(row.get("n_prompt", 0))
        ng = int(row.get("n_gen", 0))
        ts = float(row.get("avg_ts", 0.0))
        if np > 0 and ng == 0:
            out[f"pp{np}"] = ts
        elif ng > 0 and np == 0:
            out[f"tg{ng}"] = ts
        else:
            out[f"p{np}_g{ng}"] = ts
    return out


def run_bench_arm_once(
    bin_dir: Path,
    env_overrides: dict[str, str],
    model_path: Path,
    bench_args: list[str],
    capture_trace: bool,
    inspect_numa: bool,
) -> dict[str, Any]:
    bench_bin = None
    for name in ("beehive-bench", "llama-bench"):
        try:
            bench_bin = resolve_bin(bin_dir, name)
            break
        except FileNotFoundError:
            continue
    if bench_bin is None:
        raise FileNotFoundError(f"Neither beehive-bench nor llama-bench found in {bin_dir}")

    env = with_bin_ld_path(bin_dir, env_overrides)
    if capture_trace:
        env["BEEHIVE_TRACE"] = "1"
    cmd = [str(bench_bin), "-m", str(model_path), *bench_args, "-r", "1", "--poll", "0", "-o", "json"]

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    numa_snap: dict[str, Any] = {}
    if inspect_numa and platform.system() == "Linux":
        # Sample numa_maps while process is running (after brief load)
        import time as _t
        _t.sleep(0.5)
        if proc.poll() is None:
            numa_snap = BASE.summarize_numa_maps(proc.pid)
    stdout_txt, stderr_txt = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"beehive-bench failed (rc={proc.returncode}): {stderr_txt[-1000:]}")
    metrics = parse_llama_bench_json(stdout_txt)
    traces = BASE.parse_beehive_trace(stderr_txt) if capture_trace else []
    return {
        "metrics": metrics,
        "trace_last": traces[-1] if traces else None,
        "numa_maps": numa_snap,
    }


def write_report_pair(out_dir: Path, stem: str, payload: dict[str, Any], md_text: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = BASE.utc_now_iso().replace(":", "").replace("-", "").replace("T", "-").rstrip("Z")
    jpath = out_dir / f"{stamp}-{stem}.json"
    mpath = out_dir / f"{stamp}-{stem}.md"
    jpath.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    mpath.write_text(md_text, encoding="utf-8")
    return jpath, mpath


# ---------------------------------------------------------------------------
# Deliverable 1: Compiler Race Matrix
# ---------------------------------------------------------------------------

def cmd_compiler_race(args: argparse.Namespace) -> int:
    arms = [parse_arm_spec(s) for s in args.arm]
    if len(arms) < 2:
        raise ValueError("compiler-race requires at least 2 --arm specifications")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in RW2_MODELS:
            raise ValueError(f"Unknown model key '{m}'. Valid: {list(RW2_MODELS.keys())}")

    fp = BASE.compute_fingerprint({
        "suite": "compiler-race",
        "git_sha": BASE.git_head_sha(REPO_ROOT),
        "arms": [{"label": a["label"], "bin": str(a["bin_dir"]), "env": a["env"]} for a in arms],
        "models": models,
        "rounds": args.rounds,
        "warmup": args.warmup,
        "run_numa_shapes": args.run_numa_shapes,
    })
    if not args.no_cache:
        cached = BASE.load_cached_result(args.cache_dir, fp)
        if cached is not None:
            print(json.dumps({"cache_hit": True, "fingerprint": fp, **cached}, indent=2))
            return 0

    with BASE.exclusive_bench_lock(args.lock_path, "agent-h-rw2", "compiler-race", args.lock_timeout):
        gate_pre = wait_environment_gate(args.skip_env_gate)
        if not gate_pre["passed"]:
            raise RuntimeError(f"Pre-run env-gate failed: {gate_pre['failures']}")

        isa_audits = []
        for a in arms:
            if not args.skip_isa_audit:
                aud = audit_bdver2_bin_dir(a["bin_dir"], require_xop=True)
                isa_audits.append(aud)
                if not aud["passed"]:
                    raise RuntimeError(f"ISA audit failed for compiler arm {a['label']}: {aud}")

        arm_map = {a["label"]: a for a in arms}
        labels = [a["label"] for a in arms]
        sched = build_latin_rotation_schedule(labels, args.rounds)

        model_results: dict[str, Any] = {}
        for mkey in models:
            mcfg = RW2_MODELS[mkey]
            mpath = args.models_dir / mcfg["file"]
            if not mpath.exists():
                raise FileNotFoundError(f"Model file missing: {mpath}")

            for _ in range(args.warmup):
                for lbl in labels:
                    run_bench_arm_once(arm_map[lbl]["bin_dir"], arm_map[lbl]["env"], mpath, mcfg["bench_args"], False, False)

            per_arm_metrics: dict[str, dict[str, list[float]]] = {lbl: {} for lbl in labels}
            per_arm_traces: dict[str, list[Any]] = {lbl: [] for lbl in labels}

            for r_idx, order in enumerate(sched, start=1):
                for lbl in order:
                    res = run_bench_arm_once(
                        arm_map[lbl]["bin_dir"],
                        arm_map[lbl]["env"],
                        mpath,
                        [*mcfg["kv_args"], *mcfg["bench_args"]],
                        args.trace,
                        False,
                    )
                    for k, v in res["metrics"].items():
                        per_arm_metrics[lbl].setdefault(k, []).append(v)
                    if res["trace_last"] is not None:
                        per_arm_traces[lbl].append({"round": r_idx, **res["trace_last"]})

            summary_by_arm: dict[str, Any] = {}
            for lbl in labels:
                summary_by_arm[lbl] = {
                    k: BASE.summarize_samples(vals)
                    for k, vals in per_arm_metrics[lbl].items()
                }
            model_results[mkey] = {
                "model_file": mcfg["file"],
                "schedule": sched,
                "arms": summary_by_arm,
                "traces": per_arm_traces if args.trace else {},
            }

        gate_post = {"passed": True, "skipped": True} if args.skip_env_gate else BASE.check_environment_gate()

    payload = {
        "suite": "rw2_compiler_race",
        "timestamp_utc": BASE.utc_now_iso(),
        "git_sha": BASE.git_head_sha(REPO_ROOT),
        "fingerprint": fp,
        "rounds": args.rounds,
        "warmup": args.warmup,
        "gate_pre": gate_pre,
        "gate_post": gate_post,
        "isa_audits": isa_audits,
        "models": model_results,
    }
    if not args.no_cache:
        BASE.save_cached_result(args.cache_dir, fp, payload)

    md_lines = [
        f"# RW2 Compiler Race Matrix ({payload['timestamp_utc']})",
        "",
        f"- **Git SHA**: `{payload['git_sha']}`",
        f"- **Arms**: {', '.join(labels)}",
        f"- **Rounds**: {args.rounds} (warmup={args.warmup}, Latin-rotated)",
        "",
    ]
    for mkey, mdata in model_results.items():
        md_lines.append(f"## {mkey} (`{mdata['model_file']}`)")
        md_lines.append("| Arm | Metric | Median | IQR | MAD | Min | Max |")
        md_lines.append("|---|---|---:|---:|---:|---:|---:|")
        for lbl in labels:
            for mk, st in sorted(mdata["arms"][lbl].items()):
                md_lines.append(
                    f"| `{lbl}` | `{mk}` | {st['median']:.2f} | {st['iqr']:.2f} | "
                    f"{st['mad']:.2f} | {st['min']:.2f} | {st['max']:.2f} |"
                )
        md_lines.append("")

    md_text = "\n".join(md_lines)
    jpath, mpath = write_report_pair(args.out_dir, "rw2-compiler-race", payload, md_text)
    print(md_text)
    print(f"Saved: {jpath} and {mpath}")
    return 0


# ---------------------------------------------------------------------------
# Deliverable 2: N-D Physical Tensor Layout Matrix
# ---------------------------------------------------------------------------

def cmd_layout_matrix(args: argparse.Namespace) -> int:
    arms = [parse_arm_spec(s) for s in args.arm]
    if not arms:
        raise ValueError("layout-matrix requires at least 1 --arm specification")
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    with BASE.exclusive_bench_lock(args.lock_path, "agent-h-rw2", "layout-matrix", args.lock_timeout):
        gate_pre = wait_environment_gate(args.skip_env_gate)
        if not gate_pre["passed"]:
            raise RuntimeError(f"Pre-run env-gate failed: {gate_pre['failures']}")

        isa_audits = []
        if not args.skip_isa_audit:
            for a in arms:
                aud = audit_bdver2_bin_dir(a["bin_dir"], require_xop=True)
                isa_audits.append(aud)
                if not aud["passed"]:
                    raise RuntimeError(f"ISA audit failed for layout arm {a['label']}: {aud}")

        # 1. Synthetic DRAM row/bank conflict rates & multi-node BW via beehive-numa-matrix --rw2-dram-lab
        dram_labs: dict[str, Any] = {}
        for a in arms:
            nm_bin = resolve_bin(a["bin_dir"], "beehive-numa-matrix")
            env = with_bin_ld_path(a["bin_dir"], a["env"])
            p = subprocess.run(
                [str(nm_bin), "--rw2-dram-lab", "--json", "--reps", str(args.rounds), "--warmup", str(args.warmup)],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if p.returncode != 0:
                raise RuntimeError(f"beehive-numa-matrix --rw2-dram-lab failed for {a['label']}: {p.stderr}")
            dram_labs[a["label"]] = json.loads(p.stdout)

        # 2. End-to-end Aion + Bonsai 2B/4B inference across layout arms
        labels = [a["label"] for a in arms]
        arm_map = {a["label"]: a for a in arms}
        sched = build_latin_rotation_schedule(labels, args.rounds)
        e2e_results: dict[str, Any] = {}
        for mkey in models:
            mcfg = RW2_MODELS[mkey]
            mpath = args.models_dir / mcfg["file"]
            if not mpath.exists():
                raise FileNotFoundError(f"Model file missing: {mpath}")
            for _ in range(args.warmup):
                for lbl in labels:
                    run_bench_arm_once(arm_map[lbl]["bin_dir"], arm_map[lbl]["env"], mpath, mcfg["bench_args"], False, False)

            per_arm_metrics: dict[str, dict[str, list[float]]] = {lbl: {} for lbl in labels}
            numa_samples: dict[str, Any] = {}
            for order in sched:
                for lbl in order:
                    res = run_bench_arm_once(
                        arm_map[lbl]["bin_dir"],
                        arm_map[lbl]["env"],
                        mpath,
                        mcfg["bench_args"],
                        args.trace,
                        inspect_numa=(lbl not in numa_samples),
                    )
                    for k, v in res["metrics"].items():
                        per_arm_metrics[lbl].setdefault(k, []).append(v)
                    if res["numa_maps"] and lbl not in numa_samples:
                        numa_samples[lbl] = res["numa_maps"]

            e2e_results[mkey] = {
                "arms": {
                    lbl: {k: BASE.summarize_samples(v) for k, v in per_arm_metrics[lbl].items()}
                    for lbl in labels
                },
                "numa_maps": numa_samples,
            }

        gate_post = {"passed": True, "skipped": True} if args.skip_env_gate else BASE.check_environment_gate()

    payload = {
        "suite": "rw2_layout_matrix",
        "timestamp_utc": BASE.utc_now_iso(),
        "git_sha": BASE.git_head_sha(REPO_ROOT),
        "rounds": args.rounds,
        "warmup": args.warmup,
        "gate_pre": gate_pre,
        "gate_post": gate_post,
        "isa_audits": isa_audits,
        "dram_lab": dram_labs,
        "e2e_models": e2e_results,
    }
    md = [
        f"# RW2 N-D Physical Tensor Layout Matrix ({payload['timestamp_utc']})",
        "",
        f"- **Arms**: {', '.join(labels)}",
        f"- **Models**: {', '.join(models)}",
        "",
        "## Synthetic DRAM Conflict Lab",
    ]
    for lbl, dl in dram_labs.items():
        md.append(f"### Arm `{lbl}`")
        md.append("| Latency Case | Median ns | Conflict Ratio | Overhead % |")
        md.append("|---|---:|---:|---:|")
        for lc in dl.get("latency_cases", []):
            md.append(
                f"| `{lc['name']}` | {lc['median_ns']:.2f} | {lc['conflict_ratio_vs_seq']:.3f}x | {lc['conflict_overhead_pct']:+.1f}% |"
            )
        md.append("")
    md_text = "\n".join(md)
    jpath, mpath = write_report_pair(args.out_dir, "rw2-layout-matrix", payload, md_text)
    print(md_text)
    print(f"Saved: {jpath} and {mpath}")
    return 0


# ---------------------------------------------------------------------------
# Deliverable 3: Geometric C-14 vs C-27 Matrix
# ---------------------------------------------------------------------------

def cmd_ternary_c14_c27(args: argparse.Namespace) -> int:
    arms = [parse_arm_spec(s) for s in args.arm]
    if not arms:
        raise ValueError("ternary-c14-c27 requires at least 1 --arm specification")
    labels = [a["label"] for a in arms]
    arm_map = {a["label"]: a for a in arms}
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    with BASE.exclusive_bench_lock(args.lock_path, "agent-h-rw2", "ternary-c14-c27", args.lock_timeout):
        gate_pre = wait_environment_gate(args.skip_env_gate)
        if not gate_pre["passed"]:
            raise RuntimeError(f"Pre-run env-gate failed: {gate_pre['failures']}")

        isa_audits = []
        if not args.skip_isa_audit:
            for a in arms:
                aud = audit_bdver2_bin_dir(a["bin_dir"], require_xop=True)
                isa_audits.append(aud)
                if not aud["passed"]:
                    raise RuntimeError(f"ISA audit failed for ternary arm {a['label']}: {aud}")

        # 1. Shape latency (M=1, 16, 64), LUT build cost, L1D footprint, and use_ref parity
        ternary_labs: dict[str, Any] = {}
        for a in arms:
            nm_bin = resolve_bin(a["bin_dir"], "beehive-numa-matrix")
            env = with_bin_ld_path(a["bin_dir"], a["env"])
            p = subprocess.run(
                [str(nm_bin), "--rw2-ternary-lab", "--verify", "--json", "--reps", str(args.rounds), "--warmup", str(args.warmup)],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if p.returncode != 0:
                raise RuntimeError(f"beehive-numa-matrix --rw2-ternary-lab failed for {a['label']}: {p.stderr}")
            ternary_labs[a["label"]] = json.loads(p.stdout)

        # 2. End-to-end Bonsai-2 2B/4B tok/s
        sched = build_latin_rotation_schedule(labels, args.rounds)
        e2e_results: dict[str, Any] = {}
        for mkey in models:
            mcfg = RW2_MODELS[mkey]
            mpath = args.models_dir / mcfg["file"]
            if not mpath.exists():
                raise FileNotFoundError(f"Model file missing: {mpath}")
            for _ in range(args.warmup):
                for lbl in labels:
                    run_bench_arm_once(arm_map[lbl]["bin_dir"], arm_map[lbl]["env"], mpath, mcfg["bench_args"], False, False)
            per_arm_metrics: dict[str, dict[str, list[float]]] = {lbl: {} for lbl in labels}
            for order in sched:
                for lbl in order:
                    res = run_bench_arm_once(
                        arm_map[lbl]["bin_dir"], arm_map[lbl]["env"], mpath, mcfg["bench_args"], args.trace, False
                    )
                    for k, v in res["metrics"].items():
                        per_arm_metrics[lbl].setdefault(k, []).append(v)
            e2e_results[mkey] = {
                lbl: {k: BASE.summarize_samples(v) for k, v in per_arm_metrics[lbl].items()}
                for lbl in labels
            }

        # 3. Stage-7 KLD gate (KLD <= 0.001) for non-baseline candidate arms
        kld_reports: dict[str, Any] = {}
        if not args.skip_kld:
            for a in arms:
                cmd = [
                    sys.executable,
                    str(QUALITY_SCRIPT),
                    "--candidate-id", f"rw2-ternary-{a['label']}",
                    "--cand-bin", str(a["bin_dir"]),
                    "--ref-bin", str(args.ref_bin),
                    "--models-dir", str(args.models_dir),
                    "--profiles", "bonsai2b-ptq1",
                    "--kld-limit", "0.001",
                    "--skip-lusi",
                    "--skip-env-gate",
                ]
                for k, v in a["env"].items():
                    cmd.extend(["--env", f"{k}={v}"])
                # Note: opteron-quality-gates acquires the lock; run with inner subprocess only if lock is re-entrant?
                # Wait: fcntl flock on Linux is NOT re-entrant across child processes!
                # So call quality gate helpers directly in-process instead of re-acquiring /tmp/opteron_bench.lock!
                spec = importlib.util.spec_from_file_location("opteron_quality_gates", QUALITY_SCRIPT)
                assert spec and spec.loader
                qmod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(qmod)
                kld_reports[a["label"]] = qmod.run_kld_profile(
                    profile_name="bonsai2b-ptq1",
                    ref_bin_dir=args.ref_bin,
                    cand_bin_dir=a["bin_dir"],
                    models_dir=args.models_dir,
                    kld_dir=qmod.DEFAULT_KLD_DIR,
                    corpus=qmod.DEFAULT_CORPUS,
                    ctx_len=512,
                    batch=512,
                    ubatch=256,
                    chunks=args.kld_chunks,
                    cand_env=a["env"],
                    force_regen_ref=False,
                    kld_limit_override=0.001,
                )

        gate_post = {"passed": True, "skipped": True} if args.skip_env_gate else BASE.check_environment_gate()

    payload = {
        "suite": "rw2_ternary_c14_vs_c27",
        "timestamp_utc": BASE.utc_now_iso(),
        "git_sha": BASE.git_head_sha(REPO_ROOT),
        "rounds": args.rounds,
        "warmup": args.warmup,
        "gate_pre": gate_pre,
        "gate_post": gate_post,
        "isa_audits": isa_audits,
        "ternary_lab": ternary_labs,
        "e2e_models": e2e_results,
        "kld_reports": kld_reports,
    }
    md = [
        f"# RW2 Geometric C-14 vs C-27 Matrix ({payload['timestamp_utc']})",
        "",
        f"- **Arms**: {', '.join(labels)}",
        f"- **KLD Gate**: `<= 0.001`",
        "",
    ]
    md_text = "\n".join(md)
    jpath, mpath = write_report_pair(args.out_dir, "rw2-ternary-c14-c27", payload, md_text)
    print(json.dumps(payload, indent=2))
    print(f"Saved: {jpath} and {mpath}")
    all_kld_ok = all(r.get("passed", True) for r in kld_reports.values())
    all_verify_ok = all(tl.get("all_verify_ok", True) for tl in ternary_labs.values())
    return 0 if (all_kld_ok and all_verify_ok) else 1


# ---------------------------------------------------------------------------
# Deliverable 4: P1-A Bonsai Multi-Turn Acceptance Wrapper
# ---------------------------------------------------------------------------

def cmd_bonsai_multiturn(args: argparse.Namespace) -> int:
    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")
    with BASE.exclusive_bench_lock(args.lock_path, "agent-h-rw2", f"bonsai-multiturn-{args.model.name}", args.lock_timeout):
        gate_pre = wait_environment_gate(args.skip_env_gate)
        if not gate_pre["passed"]:
            raise RuntimeError(f"Pre-run env-gate failed: {gate_pre['failures']}")

        isa_audit = None
        if not args.skip_isa_audit:
            isa_audit = audit_bdver2_bin_dir(args.cand_bin, require_xop=True)
            if not isa_audit["passed"]:
                raise RuntimeError(f"ISA audit failed for {args.cand_bin}: {isa_audit}")

        stamp = BASE.utc_now_iso().replace(":", "").replace("-", "").replace("T", "-").rstrip("Z")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_json = args.out_dir / f"{stamp}-rw2-bonsai-multiturn-{args.candidate_id}.json"

        cmd = [
            sys.executable,
            str(MULTITURN_SCRIPT),
            "--cand-bin", str(args.cand_bin),
            "--model", str(args.model),
            "--ctx", str(args.ctx),
            "--n-slots", str(args.n_slots),
            "--cache-ram", str(args.cache_ram),
            "--ctx-checkpoints", str(args.ctx_checkpoints),
            "--checkpoint-min-step", str(args.checkpoint_min_step),
            "--kv-args", args.kv_args,
            "--out-json", str(out_json),
        ]
        for item in args.env:
            cmd.extend(["--env", item])
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(proc.stdout)
        if proc.stderr.strip():
            print(proc.stderr, file=sys.stderr)
        return proc.returncode


# ---------------------------------------------------------------------------
# Contract & Local Self-Test
# ---------------------------------------------------------------------------

def cmd_contract(_args: argparse.Namespace) -> int:
    print(json.dumps(RW2_CONTRACT, indent=2))
    return 0


def cmd_self_test(_args: argparse.Namespace) -> int:
    # 1. Verify Latin rotation schedule covers every arm fairly
    s4 = build_latin_rotation_schedule(["llvm-bdver2", "open64", "clang-23.1.7", "gcc-13.3"], 5)
    assert len(s4) == 5 and all(len(row) == 4 and len(set(row)) == 4 for row in s4)
    # 2. Verify parse_arm_spec on Windows & Linux paths with env overrides
    p_win = parse_arm_spec(r"gcc13=C:\Temp\bin:BEEHIVE_TEST=1,OMP_NUM_THREADS=8")
    assert p_win["label"] == "gcc13" and str(p_win["bin_dir"]) == r"C:\Temp\bin"
    assert p_win["env"] == {"BEEHIVE_TEST": "1", "OMP_NUM_THREADS": "8"}
    p_lin = parse_arm_spec("llvm=/home/nai-os/build-llvm/bin:BEEHIVE_LAYOUT=thp")
    assert p_lin["label"] == "llvm" and p_lin["env"] == {"BEEHIVE_LAYOUT": "thp"}
    # 3. Verify summarize_samples + check_quality_gates from base harness
    st = BASE.summarize_samples([10.0, 12.0, 11.0, 13.0, 10.5])
    assert abs(st["median"] - 11.0) < 1e-9 and st["n"] == 5
    qg_ok = BASE.check_quality_gates(kld_mean=0.0004, top1_agree=0.998, lossy_kv_mode=False)
    assert qg_ok["passed"] is True
    qg_bad = BASE.check_quality_gates(kld_mean=0.0015, top1_agree=0.998, lossy_kv_mode=False)
    assert qg_bad["passed"] is False
    # 4. Run multiturn offline mock-server self-test
    mt_proc = subprocess.run([sys.executable, str(MULTITURN_SCRIPT), "--self-test"], capture_output=True, text=True)
    if mt_proc.returncode != 0:
        raise RuntimeError(f"multiturn self-test failed:\n{mt_proc.stdout}\n{mt_proc.stderr}")
    print(mt_proc.stdout.strip())
    print("rw2-bench-harness self-test: PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="RW2 Piledriver Adjudication Harness")
    sub = ap.add_subparsers(dest="subcmd", required=True)

    sub.add_parser("contract", help="Print RW2 measurement contract & acceptance thresholds JSON")
    sub.add_parser("self-test", help="Run local offline harness + multiturn mock-server self-test")

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--arm", action="append", default=[], help="label=bin_dir[:K=V,...]")
        p.add_argument("--rounds", type=int, default=5)
        p.add_argument("--warmup", type=int, default=1)
        p.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
        p.add_argument("--lock-path", type=Path, default=BASE.DEFAULT_LOCK_PATH)
        p.add_argument("--lock-timeout", type=float, default=0.0)
        p.add_argument("--cache-dir", type=Path, default=DEFAULT_RW2_CACHE_DIR)
        p.add_argument("--out-dir", type=Path, default=DEFAULT_RW2_RESULTS_DIR)
        p.add_argument("--no-cache", action="store_true")
        p.add_argument("--skip-env-gate", action="store_true")
        p.add_argument("--skip-isa-audit", action="store_true")
        p.add_argument("--trace", action="store_true")

    p_cr = sub.add_parser("compiler-race", help="Run RW2 Compiler Race Matrix")
    add_common(p_cr)
    p_cr.add_argument("--models", default="aion-q4,bonsai2b-ptq1,bonsai2b-pq2,bonsai4b-ptq1,bonsai4b-pq2")
    p_cr.add_argument("--run-numa-shapes", action="store_true")

    p_lm = sub.add_parser("layout-matrix", help="Run RW2 N-D Physical Tensor Layout Matrix")
    add_common(p_lm)
    p_lm.add_argument("--models", default="aion-q4,bonsai2b-ptq1,bonsai4b-ptq1")

    p_tc = sub.add_parser("ternary-c14-c27", help="Run RW2 Geometric C-14 vs C-27 Matrix")
    add_common(p_tc)
    p_tc.add_argument("--models", default="bonsai2b-ptq1,bonsai4b-ptq1")
    p_tc.add_argument("--ref-bin", type=Path, default=DEFAULT_REF_BIN)
    p_tc.add_argument("--skip-kld", action="store_true")
    p_tc.add_argument("--kld-chunks", type=int, default=None)

    p_mt = sub.add_parser("bonsai-multiturn", help="Run RW2 P1-A Bonsai Multi-Turn Acceptance Suite under lock+ISA gate")
    p_mt.add_argument("--candidate-id", required=True)
    p_mt.add_argument("--cand-bin", type=Path, required=True)
    p_mt.add_argument("--model", type=Path, required=True)
    p_mt.add_argument("--ctx", type=int, default=8192)
    p_mt.add_argument("--n-slots", type=int, default=2)
    p_mt.add_argument("--cache-ram", type=int, default=1024)
    p_mt.add_argument("--ctx-checkpoints", type=int, default=32)
    p_mt.add_argument("--checkpoint-min-step", type=int, default=128)
    p_mt.add_argument("--kv-args", default="-ctk f16 -ctv f16 -fa on")
    p_mt.add_argument("--env", action="append", default=[])
    p_mt.add_argument("--lock-path", type=Path, default=BASE.DEFAULT_LOCK_PATH)
    p_mt.add_argument("--lock-timeout", type=float, default=0.0)
    p_mt.add_argument("--out-dir", type=Path, default=DEFAULT_RW2_RESULTS_DIR)
    p_mt.add_argument("--skip-env-gate", action="store_true")
    p_mt.add_argument("--skip-isa-audit", action="store_true")

    args = ap.parse_args()
    if args.subcmd == "contract":
        return cmd_contract(args)
    if args.subcmd == "self-test":
        return cmd_self_test(args)
    if args.subcmd == "compiler-race":
        return cmd_compiler_race(args)
    if args.subcmd == "layout-matrix":
        return cmd_layout_matrix(args)
    if args.subcmd == "ternary-c14-c27":
        return cmd_ternary_c14_c27(args)
    if args.subcmd == "bonsai-multiturn":
        return cmd_bonsai_multiturn(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
