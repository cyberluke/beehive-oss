#!/usr/bin/env python3
"""Integrated CUDA + KVarN + F1 Tiered KV Smoke & Parity Suite.

Exercises the integrated `build-win-ext-full/bin/beehive-server.exe` (CUDA + KVarN ON)
against Qwen4-35B-A3B-UD-IQ4_XS across:
  1. KVarN4 (`-ctk kvarn4 -ctv kvarn4`) prefill, decode, and checkpoint restore parity.
  2. F1 `--kv-resident 256` (`q8_0` and `f8_e4m3`) vs `--kv-resident 0` reference:
     - Exact 16-token boundary (`n_tokens == 16`, non-staged writeback + CLOCK)
     - Exact 17-token boundary (`n_tokens == 17`, staged async writeback + batched submode=3 gather)
     - First decode step immediately after prefill (`n_tokens == 1`)
     - Multi-ubatch ping-pong stage buffer reuse (`-ub 32`, `128` tokens -> 4 ubatches x 10 QSA layers)
     - Checkpoint restore (`cache_source == "checkpoint"`) followed by `>16` token continuation + decode
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def ensure_hardlinks(model_path: Path, links_dir: Path) -> dict[str, Any]:
    """Create zero-copy NTFS hardlinks in links_dir so split shards share shard 1's prefix."""
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", model_path.name)
    if not m:
        return {"effective_model": str(model_path), "shards": []}
    prefix, _, total_s = m.groups()
    total = int(total_s)
    links_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for idx in range(1, total + 1):
        exact = model_path.with_name(f"{prefix}-{idx:05d}-of-{total:05d}.gguf")
        if exact.is_file():
            src = exact
        else:
            alt = sorted(model_path.parent.glob(f"*-{idx:05d}-of-{total:05d}.gguf"))
            if not alt:
                raise FileNotFoundError(f"Missing shard {idx} of {total} in {model_path.parent}")
            src = alt[0]
        dst = links_dir / f"{prefix}-{idx:05d}-of-{total:05d}.gguf"
        if dst.exists():
            if os.stat(src).st_ino != os.stat(dst).st_ino:
                dst.unlink()
                os.link(src, dst)
        else:
            os.link(src, dst)
        records.append({"index": idx, "source": str(src), "link": str(dst)})
    return {
        "effective_model": str(links_dir / f"{prefix}-00001-of-{total:05d}.gguf"),
        "shards": records,
    }


def supports_no_beehive(server_exe: Path) -> bool:
    try:
        out = subprocess.run(
            [str(server_exe), "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return "--no-beehive" in (out.stdout + out.stderr)
    except Exception:
        return False

DEFAULT_MODEL = Path(r"C:\_MODELS\models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
DEFAULT_LINKS_DIR = Path(r"C:\Users\lukes.COREI9\AppData\Local\Temp\kilo\b512-links")
DEFAULT_SERVER_EXE = REPO_ROOT / "build-win-ext-full" / "bin" / "beehive-server.exe"
DEFAULT_OUT_DIR = REPO_ROOT / "tmp" / "smoke-cuda-kvarn-f1"


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 300.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} {url}: {body[:500]}") from e


def wait_for_health(base_url: str, proc: subprocess.Popen[str], timeout_s: float = 240.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            res = http_json(f"{base_url}/health", None, timeout=3.0)
            if res.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"server failed health check within {timeout_s}s")


def tokenize_exact(base_url: str, text: str, target_len: int) -> list[int]:
    res = http_json(f"{base_url}/tokenize", {"content": text, "add_special": False})
    toks = list(res["tokens"])
    if len(toks) < target_len:
        pad = tokenize_exact(base_url, text + " " + text, target_len)
        return pad[:target_len]
    return toks[:target_len]


def run_completion(
    base_url: str,
    prompt_tokens: list[int],
    *,
    n_predict: int = 16,
    cache_prompt: bool = True,
    id_slot: int = 0,
) -> dict[str, Any]:
    return http_json(
        f"{base_url}/completion",
        {
            "prompt": prompt_tokens,
            "n_predict": n_predict,
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "seed": 42,
            "cache_prompt": cache_prompt,
            "id_slot": id_slot,
            "stream": False,
        },
        timeout=300.0,
    )


def start_server(
    server_exe: Path,
    model_path: Path,
    log_path: Path,
    *,
    ctk: str,
    ctv: str,
    kv_resident: int,
    ctx_size: int = 8192,
    batch_size: int = 64,
    ubatch_size: int = 32,
    moe_cache_mib: int = 8192,
    use_no_beehive: bool = True,
) -> tuple[subprocess.Popen[str], str, Any]:
    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [str(server_exe)]
    if use_no_beehive:
        cmd.append("--no-beehive")
    cmd.extend([
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--device", "CUDA0",
        "-c", str(ctx_size),
        "-b", str(batch_size),
        "-ub", str(ubatch_size),
        "-np", "1",
        "-fa", "on",
        "-ctk", ctk,
        "-ctv", ctv,
        "-ngl", "all",
        "--load-mode", "none",
        "--kv-unified",
        "-cmoe",
        "--moe-cache-mib", str(moe_cache_mib),
        "--spec-type", "none",
        "--fit", "off",
        "--ctx-checkpoints", "16",
        "--checkpoint-min-step", "16",
        "--cache-ram", "0",
        "--reasoning-budget", "0",
        "--slots",
        "--offline",
        "-lv", "4",
    ])
    if kv_resident > 0:
        cmd.extend(["--kv-resident", str(kv_resident)])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_path, "w", encoding="utf-8", errors="replace")
    env = os.environ.copy()
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        cmd,
        stdout=fh,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        creationflags=creationflags,
    )
    try:
        wait_for_health(base_url, proc)
    except Exception:
        stop_server(proc, fh)
        raise
    return proc, base_url, fh


def stop_server(proc: subprocess.Popen[str], fh: Any) -> None:
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    finally:
        try:
            fh.close()
        except Exception:
            pass


def build_prompts(base_url: str) -> dict[str, list[int]]:
    base_text = (
        "def merge_sorted_intervals(intervals):\n"
        "    if not intervals:\n"
        "        return []\n"
        "    intervals.sort(key=lambda x: (x[0], x[1]))\n"
        "    out = [list(intervals[0])]\n"
        "    for s, e in intervals[1:]:\n"
        "        if s <= out[-1][1]:\n"
        "            out[-1][1] = max(out[-1][1], e)\n"
        "        else:\n"
        "            out.append([s, e])\n"
        "    return out\n\n"
    )
    branch_text = (
        "def binary_search_left(arr, target):\n"
        "    lo, hi = 0, len(arr)\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid\n"
        "    return lo\n"
    )
    p16 = tokenize_exact(base_url, base_text, 16)
    p17 = tokenize_exact(base_url, base_text, 17)
    p128 = tokenize_exact(base_url, base_text * 4, 128)
    p160 = tokenize_exact(base_url, base_text * 5, 160)
    p256 = tokenize_exact(base_url, base_text * 8, 256)
    branch_tail = tokenize_exact(base_url, branch_text, 24)
    p_ckpt_branch = p128[:64] + branch_tail  # shares 64-tok prefix, diverges by 24 (>16) tokens
    p_ckpt_branch_k4 = p160[:136] + branch_tail  # shares 136-tok prefix (>128 KVarN block), diverges by 24 tokens
    assert len(p16) == 16 and len(p17) == 17 and len(p128) == 128 and len(p160) == 160 and len(p256) == 256
    return {
        "p16": p16,
        "p17": p17,
        "p128": p128,
        "p160": p160,
        "p256": p256,
        "p_ckpt_branch": p_ckpt_branch,
        "p_ckpt_branch_k4": p_ckpt_branch_k4,
    }


def summarize_resp(r: dict[str, Any]) -> dict[str, Any]:
    t = r.get("timings") or {}
    return {
        "content": r.get("content", ""),
        "tokens_predicted": r.get("tokens_predicted"),
        "cache_n": t.get("cache_n"),
        "prompt_n": t.get("prompt_n"),
        "predicted_n": t.get("predicted_n"),
        "cache_source": t.get("cache_source"),
        "cache_checkpoint_restore_ms": t.get("cache_checkpoint_restore_ms"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Smoke-test integrated CUDA + KVarN + F1 tiered KV build")
    ap.add_argument("--server", type=Path, default=DEFAULT_SERVER_EXE)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--links-dir", type=Path, default=DEFAULT_LINKS_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    if not args.server.is_file():
        raise FileNotFoundError(f"server not found: {args.server}")

    links = ensure_hardlinks(args.model, args.links_dir)
    eff_model = Path(links["effective_model"])
    use_no_beehive = supports_no_beehive(args.server)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "server_exe": str(args.server),
        "model": str(eff_model),
        "checks": {},
    }

    # 1. Reference resident Q8_0 (kv_resident=0)
    ref_log = args.out_dir / "ref_q8_0.log"
    proc, url, fh = start_server(args.server, eff_model, ref_log, ctk="q8_0", ctv="q8_0", kv_resident=0, use_no_beehive=use_no_beehive)
    try:
        prompts = build_prompts(url)
        ref_16 = summarize_resp(run_completion(url, prompts["p16"], cache_prompt=False))
        ref_17 = summarize_resp(run_completion(url, prompts["p17"], cache_prompt=False))
        ref_128_cold = summarize_resp(run_completion(url, prompts["p128"], cache_prompt=False))
        # Also test checkpoint-restored p128 + branch on ref for apples-to-apples comparison
        _ = summarize_resp(run_completion(url, prompts["p17"], cache_prompt=True))
        ref_128_ckpt = summarize_resp(run_completion(url, prompts["p128"], cache_prompt=True))
        ref_branch_ckpt = summarize_resp(run_completion(url, prompts["p_ckpt_branch"], cache_prompt=True))
        ref_branch_cold = summarize_resp(run_completion(url, prompts["p_ckpt_branch"], cache_prompt=False))
        results["checks"]["ref_q8_0"] = {
            "p16": ref_16,
            "p17": ref_17,
            "p128_cold": ref_128_cold,
            "p128_ckpt": ref_128_ckpt,
            "branch_ckpt": ref_branch_ckpt,
            "branch_cold": ref_branch_cold,
        }
    finally:
        stop_server(proc, fh)

    # 2. Tiered Q8_0 (kv_resident=256)
    q8_log = args.out_dir / "tier_q8_0.log"
    proc, url, fh = start_server(args.server, eff_model, q8_log, ctk="q8_0", ctv="q8_0", kv_resident=256, use_no_beehive=use_no_beehive)
    try:
        # 16 -> 17 boundary + first decode steps (cache_prompt=False)
        t_16 = summarize_resp(run_completion(url, prompts["p16"], cache_prompt=False))
        t_17 = summarize_resp(run_completion(url, prompts["p17"], cache_prompt=False))
        # Ping-pong multi-ubatch (128 tok = 4 x 32 ubatches) cold + first decode step
        t_128_cold = summarize_resp(run_completion(url, prompts["p128"], cache_prompt=False))
        # Now with checkpoint save & restore: p17 (cache) -> p128 (ckpt/live) -> branch (ckpt restore + 24 tok > 16)
        _ = summarize_resp(run_completion(url, prompts["p17"], cache_prompt=True))
        t_128_ckpt = summarize_resp(run_completion(url, prompts["p128"], cache_prompt=True))
        t_branch_ckpt = summarize_resp(run_completion(url, prompts["p_ckpt_branch"], cache_prompt=True))
    finally:
        stop_server(proc, fh)

    q8_log_txt = q8_log.read_text(encoding="utf-8", errors="replace")
    q8_ok = (
        "QSA tiered KV residency enabled" in q8_log_txt
        and "QSA tiered prefill workspace" in q8_log_txt
        and t_16["content"] == ref_16["content"]
        and t_17["content"] == ref_17["content"]
        and t_128_cold["content"] == ref_128_cold["content"]
        and t_128_ckpt["content"] == ref_128_ckpt["content"]
        and t_branch_ckpt["content"] == ref_branch_ckpt["content"]
        and t_branch_ckpt["cache_source"] == "checkpoint"
    )
    results["checks"]["tier_q8_0"] = {
        "pass": q8_ok,
        "tiered_enabled_in_log": "QSA tiered KV residency enabled" in q8_log_txt,
        "workspace_in_log": "QSA tiered prefill workspace" in q8_log_txt,
        "p16_match": t_16["content"] == ref_16["content"],
        "p17_match": t_17["content"] == ref_17["content"],
        "p128_cold_match": t_128_cold["content"] == ref_128_cold["content"],
        "p128_ckpt_match": t_128_ckpt["content"] == ref_128_ckpt["content"],
        "ckpt_restore_match": t_branch_ckpt["content"] == ref_branch_ckpt["content"],
        "p16": t_16,
        "p17": t_17,
        "p128_cold": t_128_cold,
        "p128_ckpt": t_128_ckpt,
        "branch_ckpt": t_branch_ckpt,
    }

    # 3. Tiered F8_E4M3 (kv_resident=256)
    fp8_log = args.out_dir / "tier_f8_e4m3.log"
    proc, url, fh = start_server(args.server, eff_model, fp8_log, ctk="f8_e4m3", ctv="f8_e4m3", kv_resident=256, use_no_beehive=use_no_beehive)
    try:
        f_16 = summarize_resp(run_completion(url, prompts["p16"], cache_prompt=False))
        f_17 = summarize_resp(run_completion(url, prompts["p17"], cache_prompt=False))
        f_128 = summarize_resp(run_completion(url, prompts["p128"], cache_prompt=True))
        f_branch_ckpt = summarize_resp(run_completion(url, prompts["p_ckpt_branch"], cache_prompt=True))
    finally:
        stop_server(proc, fh)

    fp8_ok = (
        len(f_16["content"]) > 0
        and len(f_17["content"]) > 0
        and len(f_128["content"]) > 0
        and len(f_branch_ckpt["content"]) > 0
        and f_branch_ckpt["cache_source"] == "checkpoint"
    )
    results["checks"]["tier_f8_e4m3"] = {
        "pass": fp8_ok,
        "p16": f_16,
        "p17": f_17,
        "p128": f_128,
        "branch_ckpt": f_branch_ckpt,
    }

    # 4. KVarN4 (CUDA KVarN ON) prefill + decode + checkpoint restore parity
    kv4_log = args.out_dir / "kvarn4.log"
    proc, url, fh = start_server(args.server, eff_model, kv4_log, ctk="kvarn4", ctv="kvarn4", kv_resident=0, use_no_beehive=use_no_beehive)
    try:
        # KVarN aligns checkpoints to 128-token descriptor boundaries; prompt=160 creates a 128-tok checkpoint
        k4_160 = summarize_resp(run_completion(url, prompts["p160"], cache_prompt=True))
        k4_branch_ckpt = summarize_resp(run_completion(url, prompts["p_ckpt_branch_k4"], cache_prompt=True))
        k4_branch_cold = summarize_resp(run_completion(url, prompts["p_ckpt_branch_k4"], cache_prompt=False))
    finally:
        stop_server(proc, fh)

    kv4_log_txt = kv4_log.read_text(encoding="utf-8", errors="replace")
    k4_ok = (
        "kvarn" in kv4_log_txt.lower()
        and len(k4_160["content"]) > 0
        and k4_branch_ckpt["cache_source"] == "checkpoint"
        and k4_branch_ckpt["content"] == k4_branch_cold["content"]
    )
    results["checks"]["kvarn4"] = {
        "pass": k4_ok,
        "kvarn_in_log": "kvarn" in kv4_log_txt.lower(),
        "ckpt_restore_match": k4_branch_ckpt["content"] == k4_branch_cold["content"],
        "p160": k4_160,
        "branch_ckpt": k4_branch_ckpt,
        "branch_cold": k4_branch_cold,
    }

    all_pass = q8_ok and fp8_ok and k4_ok
    results["all_pass"] = all_pass
    out_json = args.out_dir / "smoke-report.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
