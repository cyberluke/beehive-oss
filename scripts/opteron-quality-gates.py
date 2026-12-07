#!/usr/bin/env python3
"""Stage-7 Quality Gate Runner for the Opteron Piledriver Campaign.

Automates:
  1. Matched (-c, -b, -ub) `--ppl-full` KLD comparison against `~/beellama-campaign/ref-bin`
     baselines on Aion 2.3B (f16, q4_0/q8_0, kvarn4) and Bonsai-2 2B (PTQ1_0, PQ2_0, Q2_0).
  2. Strict LUSI `json_schema` validity via `beehive-server`.
  3. 25K / 32K long-context needle + JSON retrieval via `scripts/verify-opteron-32k.py`.

All Opteron runs acquire `/tmp/opteron_bench.lock` and enforce `env-gate`.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
VERIFY_32K_SCRIPT = Path(__file__).resolve().parent / "verify-opteron-32k.py"
DEFAULT_REF_BIN = Path.home() / "beellama-campaign" / "ref-bin"
DEFAULT_MODELS_DIR = Path.home() / "beellama-bench-models"
DEFAULT_KLD_DIR = Path.home() / "beellama-campaign" / "kld-refs"
_WIKI_CORPUS = Path.home() / "beellama-bench-models" / "wikitext-2-test-8chunks.txt"
DEFAULT_CORPUS = _WIKI_CORPUS if _WIKI_CORPUS.exists() else (Path.home() / "beellama-bench-models" / "campaign-eval-512.txt")
DEFAULT_RESULTS_DIR = REPO_ROOT / "benches" / "piledriver-campaign" / "results"


def _load_harness() -> Any:
    harness_path = Path(__file__).resolve().parent / "opteron-bench-harness.py"
    spec = importlib.util.spec_from_file_location("opteron_bench_harness", harness_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PROFILES: dict[str, dict[str, Any]] = {
    "aion-f16": {
        "model_file": "Aion-1.0-Instruct-2.3B-Abliterated-Q4_K_M.gguf",
        "kv_args": ["-ctk", "f16", "-ctv", "f16", "-fa", "on"],
        "base_profile": "aion-f16",
        "kld_limit": 0.001,
        "top1_limit": 0.995,
    },
    "aion-q4-q8": {
        "model_file": "Aion-1.0-Instruct-2.3B-Abliterated-Q4_K_M.gguf",
        "kv_args": ["-ctk", "q4_0", "-ctv", "q8_0", "-fa", "on"],
        "base_profile": "aion-f16",
        "kld_limit": 0.028,
        "top1_limit": 0.985,
    },
    "aion-kvarn4": {
        "model_file": "Aion-1.0-Instruct-2.3B-Abliterated-Q4_K_M.gguf",
        "kv_args": ["-ctk", "kvarn4", "-ctv", "kvarn4", "-fa", "on"],
        "base_profile": "aion-f16",
        "kld_limit": 0.025,
        "top1_limit": 0.985,
    },
    "bonsai2b-ptq1": {
        "model_file": "Ternary-Bonsai-2-2B-PTQ1_0.gguf",
        "kv_args": ["-ctk", "f16", "-ctv", "f16", "-fa", "on"],
        "base_profile": "bonsai2b-ptq1",
        "kld_limit": 0.001,
        "top1_limit": 0.995,
    },
    "bonsai2b-pq2": {
        "model_file": "Ternary-Bonsai-2-2B-PQ2_0.gguf",
        "kv_args": ["-ctk", "f16", "-ctv", "f16", "-fa", "on"],
        "base_profile": "bonsai2b-pq2",
        "kld_limit": 0.001,
        "top1_limit": 0.995,
    },
    "bonsai2b-q2": {
        "model_file": "Ternary-Bonsai-2-2B-Q2_0.gguf",
        "kv_args": ["-ctk", "f16", "-ctv", "f16", "-fa", "on"],
        "base_profile": "bonsai2b-q2",
        "kld_limit": 0.001,
        "top1_limit": 0.995,
    },
}

PPL_BASE_RE = re.compile(r"Full-corpus\s+base\s+PPL:\s*([0-9eE.+_-]+)")
PPL_CAND_RE = re.compile(r"Full-corpus\s+candidate\s+PPL:\s*([0-9eE.+_-]+)")
TOP1_RE = re.compile(r"top1\s+agreement:\s*([0-9eE.+_-]+)")
KLD_RE = re.compile(
    r"Full-vocabulary\s+KL\(ref\|\|candidate\):\s*"
    r"mean=([0-9eE.+_-]+)\s+median=([0-9eE.+_-]+)\s+P95=([0-9eE.+_-]+)\s+"
    r"P99=([0-9eE.+_-]+)\s+P99\.9=([0-9eE.+_-]+)\s+max=([0-9eE.+_-]+)"
)


def parse_ppl_full_output(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if m := PPL_BASE_RE.search(text):
        out["base_ppl"] = float(m.group(1))
    if m := PPL_CAND_RE.search(text):
        out["candidate_ppl"] = float(m.group(1))
    if m := TOP1_RE.search(text):
        out["top1_agreement"] = float(m.group(1))
    if m := KLD_RE.search(text):
        out["kld_mean"] = float(m.group(1))
        out["kld_median"] = float(m.group(2))
        out["kld_p95"] = float(m.group(3))
        out["kld_p99"] = float(m.group(4))
        out["kld_p999"] = float(m.group(5))
        out["kld_max"] = float(m.group(6))
    return out


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def resolve_bin(bin_dir: Path, name: str) -> Path:
    for cand in (bin_dir / name, bin_dir / f"{name}.exe"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Binary {name} not found in {bin_dir}")


def run_kld_profile(
    profile_name: str,
    ref_bin_dir: Path,
    cand_bin_dir: Path,
    models_dir: Path,
    kld_dir: Path,
    corpus: Path,
    ctx_len: int,
    batch: int,
    ubatch: int,
    chunks: int | None,
    cand_env: dict[str, str],
    force_regen_ref: bool,
    kld_limit_override: float | None,
) -> dict[str, Any]:
    prof = PROFILES[profile_name]
    base_prof = PROFILES[prof["base_profile"]]
    model_path = models_dir / prof["model_file"]
    base_model_path = models_dir / base_prof["model_file"]
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not corpus.exists():
        raise FileNotFoundError(f"Corpus not found: {corpus}")

    kld_dir.mkdir(parents=True, exist_ok=True)
    ref_file = kld_dir / f"{prof['base_profile']}-c{ctx_len}-b{batch}-ub{ubatch}.kld"
    chunk_args = ["--chunks", str(chunks)] if chunks is not None else []

    if force_regen_ref or not ref_file.exists() or ref_file.stat().st_size == 0:
        ref_ppl_bin = resolve_bin(ref_bin_dir, "beehive-perplexity")
        ref_env = os.environ.copy()
        if os.name == "posix":
            cur_ld = ref_env.get("LD_LIBRARY_PATH", "")
            ref_env["LD_LIBRARY_PATH"] = f"{ref_bin_dir}:{cur_ld}" if cur_ld else str(ref_bin_dir)
        cmd_ref = [
            str(ref_ppl_bin),
            "-m", str(base_model_path),
            "-f", str(corpus),
            "-c", str(ctx_len),
            "-b", str(batch),
            "-ub", str(ubatch),
            "--ppl-full",
            "--kl-divergence-base", str(ref_file),
            *base_prof["kv_args"],
            *chunk_args,
        ]
        p_ref = subprocess.run(cmd_ref, env=ref_env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if p_ref.returncode != 0 or not ref_file.exists() or ref_file.stat().st_size == 0:
            raise RuntimeError(
                f"Reference KLD generation failed ({p_ref.returncode}) for {profile_name}:\n"
                f"{p_ref.stderr[-1500:]}"
            )

    cand_ppl_bin = resolve_bin(cand_bin_dir, "beehive-perplexity")
    env = os.environ.copy()
    env.update(cand_env)
    if os.name == "posix":
        cur_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{cand_bin_dir}:{cur_ld}" if cur_ld else str(cand_bin_dir)
    cmd_cand = [
        str(cand_ppl_bin),
        "-m", str(model_path),
        "-f", str(corpus),
        "-c", str(ctx_len),
        "-b", str(batch),
        "-ub", str(ubatch),
        "--ppl-full",
        "--kl-divergence",
        "--kl-divergence-base", str(ref_file),
        *prof["kv_args"],
        *chunk_args,
    ]
    p_cand = subprocess.run(cmd_cand, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    parsed = parse_ppl_full_output(p_cand.stdout + "\n" + p_cand.stderr)
    if p_cand.returncode != 0 or "kld_mean" not in parsed:
        return {
            "profile": profile_name,
            "passed": False,
            "returncode": p_cand.returncode,
            "parsed": parsed,
            "stderr_tail": p_cand.stderr.splitlines()[-20:],
        }

    kld_limit = kld_limit_override if kld_limit_override is not None else float(prof["kld_limit"])
    top1_limit = float(prof["top1_limit"])
    ok = (parsed["kld_mean"] <= kld_limit) and (parsed.get("top1_agreement", 0.0) >= top1_limit)
    return {
        "profile": profile_name,
        "passed": ok,
        "ctx": ctx_len,
        "batch": batch,
        "ubatch": ubatch,
        "ref_file": str(ref_file),
        "kld_limit": kld_limit,
        "top1_limit": top1_limit,
        **parsed,
    }


def wait_server_health(port: int, timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200 and b"ok" in r.read():
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"beehive-server failed to become healthy on port {port} within {timeout_s}s")


def run_lusi_and_longctx_gate(
    cand_bin_dir: Path,
    model_path: Path,
    kv_args: list[str],
    cand_env: dict[str, str],
    ctx_len: int,
    run_32k: bool,
    repeats: int,
) -> dict[str, Any]:
    server_bin = resolve_bin(cand_bin_dir, "beehive-server")
    port = find_free_port()
    env = os.environ.copy()
    env.update(cand_env)
    if os.name == "posix":
        cur_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{cand_bin_dir}:{cur_ld}" if cur_ld else str(cand_bin_dir)
    cmd = [
        str(server_bin),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(ctx_len),
        "--beehive-model", f"aion={model_path}",
        *kv_args,
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        wait_server_health(port, timeout_s=180.0)

        # 1. Strict LUSI json_schema test
        schema = {
            "type": "object",
            "properties": {
                "tool": {"type": "string", "enum": ["sensors", "status", "bench"]},
                "node": {"type": "integer"},
                "kernel": {"type": "string"},
            },
            "required": ["tool", "node", "kernel"],
            "additionalProperties": False,
        }
        payload = json.dumps({
            "model": "aion",
            "messages": [{"role": "user", "content": "Emit a JSON tool call to check sensors on node 2 using kernel q4_k_4x4."}],
            "max_tokens": 48,
            "temperature": 0.0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "lusi", "strict": True, "schema": schema},
            },
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            resp = json.loads(r.read())
        txt = resp["choices"][0]["message"]["content"]
        parsed = json.loads(txt)
        lusi_ok = (
            isinstance(parsed, dict)
            and parsed.get("tool") in ("sensors", "status", "bench")
            and isinstance(parsed.get("node"), int)
            and isinstance(parsed.get("kernel"), str)
            and set(parsed.keys()) == {"tool", "node", "kernel"}
        )

        # 2. Optional 25K/32K long-context needle + JSON test via scripts/verify-opteron-32k.py
        longctx_res: dict[str, Any] = {"skipped": not run_32k}
        if run_32k:
            p32 = subprocess.run(
                [sys.executable, str(VERIFY_32K_SCRIPT), "--port", str(port), "--repeats", str(repeats)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            longctx_res = {
                "skipped": False,
                "passed": p32.returncode == 0,
                "repeats": repeats,
                "stdout": p32.stdout.splitlines(),
                "stderr_tail": p32.stderr.splitlines()[-10:],
            }

        overall = lusi_ok and (True if not run_32k else bool(longctx_res.get("passed")))
        return {
            "passed": overall,
            "lusi_json_ok": lusi_ok,
            "lusi_reply": parsed,
            "lusi_timings": resp.get("timings", {}),
            "longctx": longctx_res,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage-7 Quality Gate Runner (KLD + LUSI JSON + 25K/32K retrieval)")
    ap.add_argument("--candidate-id", required=True)
    ap.add_argument("--cand-bin", type=Path, required=True, help="Candidate bin directory (beehive-perplexity, beehive-server)")
    ap.add_argument("--ref-bin", type=Path, default=DEFAULT_REF_BIN, help="Baseline reference bin directory")
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    ap.add_argument("--kld-dir", type=Path, default=DEFAULT_KLD_DIR)
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument(
        "--profiles",
        default="aion-f16,bonsai2b-ptq1,bonsai2b-pq2",
        help="Comma-separated KLD profiles from: " + ",".join(PROFILES.keys()),
    )
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--ubatch", type=int, default=256)
    ap.add_argument("--chunks", type=int, default=None, help="Optional --chunks limit for fast KLD screen")
    ap.add_argument("--kld-limit", type=float, default=None, help="Override KLD mean threshold")
    ap.add_argument("--force-regen-ref", action="store_true")
    ap.add_argument("--env", action="append", default=[], help="KEY=VAL candidate environment override")
    ap.add_argument("--skip-kld", action="store_true")
    ap.add_argument("--skip-lusi", action="store_true")
    ap.add_argument("--run-32k", action="store_true", help="Also run scripts/verify-opteron-32k.py")
    ap.add_argument("--repeats-32k", type=int, default=1750, help="1750 (~25K) or 2250 (~32K)")
    ap.add_argument("--server-ctx", type=int, default=32768)
    ap.add_argument("--server-kv", default="-ctk q4_0 -ctv q8_0 -fa on")
    ap.add_argument("--skip-env-gate", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = ap.parse_args()

    harness = _load_harness()
    cand_env = dict(item.split("=", 1) for item in args.env)

    with harness.exclusive_bench_lock(harness.DEFAULT_LOCK_PATH, "agent-h-quality", args.candidate_id):
        gate_pre = (
            {"passed": True, "skipped": True}
            if args.skip_env_gate
            else harness.check_environment_gate()
        )
        if not gate_pre["passed"]:
            raise RuntimeError(f"Pre-run env-gate failed: {gate_pre['failures']}")

        kld_results = []
        if not args.skip_kld:
            for pname in [p.strip() for p in args.profiles.split(",") if p.strip()]:
                if pname not in PROFILES:
                    raise ValueError(f"Unknown profile '{pname}'. Valid: {list(PROFILES.keys())}")
                kld_results.append(
                    run_kld_profile(
                        profile_name=pname,
                        ref_bin_dir=args.ref_bin,
                        cand_bin_dir=args.cand_bin,
                        models_dir=args.models_dir,
                        kld_dir=args.kld_dir,
                        corpus=args.corpus,
                        ctx_len=args.ctx,
                        batch=args.batch,
                        ubatch=args.ubatch,
                        chunks=args.chunks,
                        cand_env=cand_env,
                        force_regen_ref=args.force_regen_ref,
                        kld_limit_override=args.kld_limit,
                    )
                )

        lusi_res: dict[str, Any] = {"skipped": True, "passed": True}
        if not args.skip_lusi:
            aion_path = args.models_dir / PROFILES["aion-f16"]["model_file"]
            lusi_res = run_lusi_and_longctx_gate(
                cand_bin_dir=args.cand_bin,
                model_path=aion_path,
                kv_args=args.server_kv.split(),
                cand_env=cand_env,
                ctx_len=args.server_ctx if args.run_32k else max(4096, args.ctx),
                run_32k=args.run_32k,
                repeats=args.repeats_32k,
            )

    overall_passed = all(r["passed"] for r in kld_results) and bool(lusi_res.get("passed"))
    report = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "candidate_id": args.candidate_id,
        "git_sha": harness.git_head_sha(),
        "cand_bin": str(args.cand_bin),
        "ref_bin": str(args.ref_bin),
        "cand_env": cand_env,
        "gate_pre": gate_pre,
        "passed": overall_passed,
        "kld_results": kld_results,
        "lusi_and_longctx": lusi_res,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_json = args.out_dir / f"{stamp}-quality-{args.candidate_id}.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
