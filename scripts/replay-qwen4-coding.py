#!/usr/bin/env python3
"""P3.1 + P3.2: Multi-Turn Coding Session Replay & Trace Tuner.

Supports /v1/chat/completions (streaming SSE) + /slots state save/restore,
hybrid memory + GDN + QSA index rollback across tool outputs, branch switch /
prefix rollback, optional multimodal image turn (--mmproj / --image),
deterministic coding-fixture patch verification, and optional LLAMA_MOE_CACHE_TRACE
+ moe-cache-tune.py replay analysis.

Can attach to a running server (--url http://127.0.0.1:PORT) or launch and manage
beehive-server (--server PATH --model PATH).

Usage:
  python scripts/replay-qwen4-coding.py --self-test
  python scripts/replay-qwen4-coding.py --url http://127.0.0.1:8080 --out replay.json
  python scripts/replay-qwen4-coding.py --server build-win-ext-full/bin/beehive-server.exe ^
      --model path/to/model.gguf --slot-save-dir tmp/slots --moe-trace tmp/moe.trace
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict, dataclass, field
import difflib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
import zlib
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
STOP_SIGNAL = signal.CTRL_BREAK_EVENT if sys.platform == "win32" else signal.SIGINT
NEW_GROUP = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0


# ---------------------------------------------------------------------------
# Deterministic Coding Fixture (patch generation + unittest verification)
# ---------------------------------------------------------------------------

FIXTURE_BUGGY_PY = '''"""Bounded LRU token-window index used by coding replay verification."""

from __future__ import annotations


class WindowIndex:
    """Tracks up to `capacity` unique integer keys with LRU eviction."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._order: list[int] = []
        self._values: dict[int, str] = {}

    def put(self, key: int, value: str) -> int | None:
        """Insert or update `key`. Returns evicted key if eviction occurred, else None."""
        evicted: int | None = None
        if key in self._values:
            self._values[key] = value
            # BUG 1: fails to promote `key` to MRU position on update.
            return None
        if len(self._order) >= self.capacity:
            # BUG 2: pops MRU (-1) instead of LRU (0).
            evicted = self._order.pop()
            del self._values[evicted]
        self._order.append(key)
        self._values[key] = value
        return evicted

    def get(self, key: int) -> str | None:
        if key not in self._values:
            return None
        self._order.remove(key)
        self._order.append(key)
        return self._values[key]

    def keys_lru_to_mru(self) -> list[int]:
        return list(self._order)
'''

FIXTURE_TESTS_PY = '''import unittest
from window_index import WindowIndex


class TestWindowIndex(unittest.TestCase):
    def test_lru_eviction_order(self) -> None:
        idx = WindowIndex(2)
        self.assertIsNone(idx.put(1, "a"))
        self.assertIsNone(idx.put(2, "b"))
        # Promote key 1 via put update, so key 2 becomes LRU.
        self.assertIsNone(idx.put(1, "a2"))
        evicted = idx.put(3, "c")
        self.assertEqual(evicted, 2)
        self.assertEqual(idx.get(1), "a2")
        self.assertIsNone(idx.get(2))
        self.assertEqual(idx.keys_lru_to_mru(), [3, 1])

    def test_get_promotes_and_evicts_oldest(self) -> None:
        idx = WindowIndex(3)
        idx.put(10, "x")
        idx.put(20, "y")
        idx.put(30, "z")
        self.assertEqual(idx.get(10), "x")
        evicted = idx.put(40, "w")
        self.assertEqual(evicted, 20)
        self.assertEqual(idx.keys_lru_to_mru(), [30, 10, 40])


if __name__ == "__main__":
    unittest.main()
'''


def verify_patch_against_fixture(response_text: str) -> dict[str, Any]:
    """Extract a Python file replacement or unified diff from `response_text` and run unittest."""
    code = _extract_python_code(response_text)
    diff_text = _extract_unified_diff(response_text)
    method = "none"
    candidate_src: str | None = None

    if code and "class WindowIndex" in code:
        candidate_src = code
        method = "python_block"
    elif diff_text:
        patched = _apply_simple_unified_diff(FIXTURE_BUGGY_PY, diff_text)
        if patched is not None and "class WindowIndex" in patched:
            candidate_src = patched
            method = "unified_diff"

    if candidate_src is None:
        return {
            "passed": False,
            "method": method,
            "error": "could not extract valid WindowIndex implementation or unified diff",
            "stdout": "",
            "stderr": "",
        }

    with tempfile.TemporaryDirectory(prefix="qwen4-coding-fixture-") as tmp:
        root = Path(tmp)
        (root / "window_index.py").write_text(candidate_src, encoding="utf-8")
        (root / "test_window_index.py").write_text(FIXTURE_TESTS_PY, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "test_window_index.py", "-v"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=30,
        )
        return {
            "passed": proc.returncode == 0,
            "method": method,
            "returncode": proc.returncode,
            "stdout": proc.stdout[-2000:],
            "stderr": proc.stderr[-2000:],
        }


def _extract_python_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for blk in blocks:
        if "class WindowIndex" in blk:
            return blk.strip() + "\n"
    if "class WindowIndex" in text and "def put(" in text:
        idx = text.find("class WindowIndex")
        return '"""Patched WindowIndex."""\n\nfrom __future__ import annotations\n\n\n' + text[idx:].strip() + "\n"
    return None


def _extract_unified_diff(text: str) -> str | None:
    blocks = re.findall(r"```(?:diff|patch)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for blk in blocks:
        if "@@" in blk and ("-" in blk or "+" in blk):
            return blk
    if "@@" in text and ("--- " in text or "+++ " in text):
        return text
    return None


def _apply_simple_unified_diff(original: str, diff_text: str) -> str | None:
    orig_lines = original.splitlines()
    hunks = list(re.finditer(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", diff_text, re.MULTILINE))
    if not hunks:
        return None
    diff_lines = diff_text.splitlines()
    out: list[str] = []
    orig_pos = 0
    i = 0
    while i < len(diff_lines):
        m = re.match(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", diff_lines[i])
        if not m:
            i += 1
            continue
        start_old = max(0, int(m.group(1)) - 1)
        out.extend(orig_lines[orig_pos:start_old])
        orig_pos = start_old
        i += 1
        while i < len(diff_lines) and not diff_lines[i].startswith("@@"):
            ln = diff_lines[i]
            if ln.startswith("\\"):
                i += 1
                continue
            if ln.startswith("+"):
                out.append(ln[1:])
            elif ln.startswith("-"):
                orig_pos += 1
            elif ln.startswith(" ") or ln == "":
                if orig_pos < len(orig_lines):
                    out.append(orig_lines[orig_pos])
                    orig_pos += 1
            else:
                break
            i += 1
    out.extend(orig_lines[orig_pos:])
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Pure-Python Synthetic PNG Helper (for optional --mmproj / --image turn)
# ---------------------------------------------------------------------------

def make_synthetic_png_b64(width: int = 64, height: int = 64) -> str:
    """Create a valid RGB PNG image without external libraries."""
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # filter type 0
        for x in range(width):
            # High-contrast quadrant pattern
            if x < width // 2 and y < height // 2:
                rows.extend((220, 40, 40))
            elif x >= width // 2 and y < height // 2:
                rows.extend((40, 180, 60))
            elif x < width // 2:
                rows.extend((40, 90, 220))
            else:
                rows.extend((240, 220, 40))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=6)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


# ---------------------------------------------------------------------------
# Metrics / Stats / Log Parsers
# ---------------------------------------------------------------------------

def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(len(s) * (pct / 100.0)) - 1))
    return round(float(s[idx]), 3)


def resolve_split_model_path(model_path: Path, work_dir: Path) -> Path:
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", model_path.name)
    if not m:
        return model_path
    prefix, _, total_s = m.groups()
    total = int(total_s)
    missing = False
    shards: list[tuple[int, Path]] = []
    for idx in range(1, total + 1):
        exact = model_path.with_name(f"{prefix}-{idx:05d}-of-{total:05d}.gguf")
        if exact.is_file():
            shards.append((idx, exact))
            continue
        alt = sorted(model_path.parent.glob(f"*-{idx:05d}-of-{total:05d}.gguf"))
        if alt:
            shards.append((idx, alt[0]))
            missing = True
        else:
            return model_path
    if not missing:
        return model_path
    link_dir = work_dir / "gguf-links"
    link_dir.mkdir(parents=True, exist_ok=True)
    for idx, src in shards:
        dst = link_dir / f"{prefix}-{idx:05d}-of-{total:05d}.gguf"
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                os.symlink(src, dst)
    return link_dir / f"{prefix}-00001-of-{total:05d}.gguf"


_SERVER_HELP_CACHE: dict[str, str] = {}


def server_supports_flag(server_exe: Path | None, flag: str) -> bool:
    """Detect whether a server executable advertises `flag` in its `--help` output."""
    if server_exe is None or not server_exe.is_file():
        return False
    key = str(server_exe.resolve())
    help_text = _SERVER_HELP_CACHE.get(key)
    if help_text is None:
        try:
            proc = subprocess.run(
                [key, "--help"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            help_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        except Exception:
            help_text = ""
        _SERVER_HELP_CACHE[key] = help_text
    return flag in help_text


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json(url: str, body: dict[str, Any] | None = None, timeout: float = 120.0, api_key: str = "") -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_server_ready(base_url: str, proc: subprocess.Popen[str] | None, log_path: Path | None, timeout: float, api_key: str = "") -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:] if log_path and log_path.is_file() else ""
            raise RuntimeError(f"server exited early with code {proc.returncode}\n{tail}")
        for ep in ("/health", "/v1/models"):
            try:
                req = urllib.request.Request(base_url + ep, headers=headers)
                with urllib.request.urlopen(req, timeout=3.0) as r:
                    if r.status == 200:
                        raw = r.read().decode("utf-8", errors="replace")
                        try:
                            return json.loads(raw)
                        except json.JSONDecodeError:
                            return {"status": "ok"}
            except Exception:
                pass
        time.sleep(0.5)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:] if log_path and log_path.is_file() else ""
    raise TimeoutError(f"server did not become ready within {timeout}s\n{tail}")


def stream_chat_completion(
    base_url: str,
    messages: list[dict[str, Any]],
    *,
    model: str = "qwen4",
    max_tokens: int = 512,
    temperature: float = 0.0,
    seed: int = 42,
    reasoning_effort: str | None = "off",
    slot_id: int | None = 0,
    cache_prompt: bool = True,
    timeout: float = 600.0,
    api_key: str = "",
) -> dict[str, Any]:
    """Stream /v1/chat/completions via SSE and capture TTFT, ITL gaps, timings, and usage."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "cache_prompt": cache_prompt,
    }
    if slot_id is not None:
        payload["id_slot"] = slot_id
    if reasoning_effort is not None:
        if reasoning_effort in ("off", "none"):
            payload["reasoning_effort"] = "none"
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        else:
            payload["reasoning_effort"] = reasoning_effort

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(base_url + "/v1/chat/completions", data=json.dumps(payload).encode("utf-8"), headers=headers)

    t_start = time.perf_counter()
    t_first: float | None = None
    t_prev: float | None = None
    itl_gaps_ms: list[float] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] | None = None
    timings: dict[str, Any] | None = None
    err: str | None = None
    chunks_with_text = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if obj.get("error"):
                    err = str(obj["error"])
                if obj.get("usage"):
                    usage = obj["usage"]
                if obj.get("timings"):
                    timings = obj["timings"]
                for ch in obj.get("choices") or []:
                    delta = ch.get("delta") or {}
                    c = delta.get("content") or ""
                    r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if c or r:
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        elif t_prev is not None:
                            itl_gaps_ms.append((now - t_prev) * 1000.0)
                        t_prev = now
                        chunks_with_text += 1
                        if c:
                            content_parts.append(c)
                        if r:
                            reasoning_parts.append(r)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:500]
        err = f"HTTP {e.code}: {body}"
    except Exception as exc:
        err = repr(exc)

    wall_ms = (time.perf_counter() - t_start) * 1000.0
    ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else None
    timings = timings or {}
    usage = usage or {}
    cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached_tokens is None:
        cached_tokens = timings.get("cache_n")
    prompt_tokens = usage.get("prompt_tokens")
    if prompt_tokens is None and timings.get("prompt_n") is not None and cached_tokens is not None:
        prompt_tokens = int(timings["prompt_n"]) + int(cached_tokens)

    completion_tokens = usage.get("completion_tokens")
    if completion_tokens is None:
        completion_tokens = timings.get("predicted_n") or chunks_with_text

    prompt_n = timings.get("prompt_n")
    if prompt_n is None and prompt_tokens is not None and cached_tokens is not None:
        prompt_n = max(0, int(prompt_tokens) - int(cached_tokens))

    return {
        "ok": err is None and t_first is not None,
        "error": err,
        "wall_ms": round(wall_ms, 2),
        "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
        "p50_inter_token_ms": percentile(itl_gaps_ms, 50.0),
        "p95_inter_token_ms": percentile(itl_gaps_ms, 95.0),
        "max_inter_token_ms": round(max(itl_gaps_ms), 3) if itl_gaps_ms else None,
        "itl_samples": len(itl_gaps_ms),
        "prompt_tokens": prompt_tokens,
        "cache_n": cached_tokens,
        "prompt_n": prompt_n,
        "cache_reprocessed_n": timings.get("cache_reprocessed_n"),
        "cache_source": timings.get("cache_source"),
        "cache_reason": timings.get("cache_reason"),
        "completion_tokens": completion_tokens,
        "prompt_ms": timings.get("prompt_ms"),
        "prompt_per_second": timings.get("prompt_per_second"),
        "predicted_ms": timings.get("predicted_ms"),
        "predicted_per_second": timings.get("predicted_per_second"),
        "draft_n": timings.get("draft_n"),
        "draft_n_accepted": timings.get("draft_n_accepted"),
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "timings": timings,
        "usage": usage,
    }


def parse_moe_cache_log(log_text: str) -> dict[str, Any]:
    """Extract Beehive llama_moe_cache host<->device telemetry from server logs."""
    hits = misses = cpu = 0
    up_mib = 0.0
    copy_experts = 0
    copy_mib = 0.0
    moe_cache_mib = None
    host_experts_mib = 0.0

    for m in re.finditer(
        r"llama_moe_cache: ubatch [^:]+: hits = (\d+), misses = (\d+)(?: \((\d+) on the CPU\))?, "
        r"hit rate = [0-9.]+%, uploaded = ([0-9.]+) MiB",
        log_text,
    ):
        hits += int(m.group(1))
        misses += int(m.group(2))
        cpu += int(m.group(3) or 0)
        up_mib += float(m.group(4))

    for m in re.finditer(r"llama_moe_cache: large batches: (\d+) experts copied from the cache, ([0-9.]+) MiB", log_text):
        copy_experts += int(m.group(1))
        copy_mib += float(m.group(2))

    for m in re.finditer(r"MoE cache size =\s+([0-9.]+) MiB for ([0-9.]+) MiB of host experts", log_text):
        moe_cache_mib = (moe_cache_mib or 0.0) + float(m.group(1))
        host_experts_mib += float(m.group(2))

    return {
        "moe_cache_mib": moe_cache_mib,
        "host_experts_mib": round(host_experts_mib, 2) if host_experts_mib else None,
        "hits": hits,
        "misses": misses,
        "cpu_misses": cpu,
        "hit_rate_pct": round(100.0 * hits / max(1, hits + misses), 2) if (hits + misses) else None,
        "uploaded_mib": round(up_mib, 3),
        "large_batch_copied_experts": copy_experts,
        "large_batch_copied_mib": round(copy_mib, 3),
    }


def analyze_moe_trace(trace_path: Path) -> dict[str, Any] | None:
    """Replay LLAMA_MOE_CACHE_TRACE via scripts/moe-cache-tune.py if available."""
    if not trace_path.is_file() or trace_path.stat().st_size < 16:
        return None
    tuner_path = REPO_ROOT / "scripts" / "moe-cache-tune.py"
    if not tuner_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("moe_cache_tune", str(tuner_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    trace = mod.read_trace(str(trace_path))
    n_layer, n_used, groups, records = trace
    total_toks = mod.trace_tokens(trace)
    skip = total_toks // 2
    full_0 = mod.full_mib(trace, 0.0)
    grid = []
    for frac in (0.10, 0.25, 0.50):
        mib = max(64, int(full_0 * frac) // 64 * 64)
        up_gib, cpu_gib = mod.replay(trace, mib, 0.0, skip)
        grid.append({"cache_mib": mib, "share": 0.0, "up_gib_per_tok": round(up_gib, 6), "cpu_gib_per_tok": round(cpu_gib, 6)})
    return {
        "trace_file": str(trace_path),
        "n_layer": n_layer,
        "n_expert_used": n_used,
        "n_groups": len(groups),
        "records": len(records),
        "trace_tokens": total_toks,
        "full_cache_mib": full_0,
        "replay_grid": grid,
    }


# ---------------------------------------------------------------------------
# Coding Replay Session Runner
# ---------------------------------------------------------------------------

def build_context_filler(target_chars: int) -> str:
    if target_chars <= 0:
        return ""
    unit = (
        "// Module context block: hybrid Gated DeltaNet + Quasi-Sparse Attention + MoE expert cache.\n"
        "static inline float qsa_clamp_scale(float x, float lo, float hi) {\n"
        "    return x < lo ? lo : (x > hi ? hi : x);\n"
        "}\n"
    )
    reps = max(1, target_chars // len(unit))
    return (unit * reps)[:target_chars]


def try_slot_action(base_url: str, slot_id: int, action: str, filename: str, timeout: float = 120.0, api_key: str = "") -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        res = http_json(f"{base_url}/slots/{slot_id}?action={action}", {"filename": filename}, timeout=timeout, api_key=api_key)
        return {"supported": True, "ok": True, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2), "response": res}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:300]
        return {"supported": e.code not in (404, 405, 501), "ok": False, "status": e.code, "error": body, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
    except Exception as exc:
        return {"supported": False, "ok": False, "error": repr(exc), "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


def run_coding_replay(
    base_url: str,
    *,
    model: str = "qwen4",
    context_fill_chars: int = 0,
    max_tokens: int = 512,
    reasoning_effort: str | None = "off",
    slot_id: int = 0,
    test_slots_save: bool = False,
    test_image: bool = False,
    image_path: Path | None = None,
    timeout: float = 600.0,
    api_key: str = "",
) -> dict[str, Any]:
    """Execute the multi-turn coding replay with branch rollback and patch verification."""
    t_session_start = time.perf_counter()
    filler = build_context_filler(context_fill_chars)

    system_msg = {
        "role": "system",
        "content": (
            "You are a precise software engineering agent. Follow instructions exactly. "
            "When asked for a fix, return the complete corrected Python file inside a single ```python ... ``` code block."
        ),
    }

    turn1_user = (
        (f"Repository context excerpt:\n```c\n{filler}\n```\n\n" if filler else "")
        + "File `window_index.py`:\n```python\n"
        + FIXTURE_BUGGY_PY
        + "```\n\n"
        + "File `test_window_index.py`:\n```python\n"
        + FIXTURE_TESTS_PY
        + "```\n\n"
        + "Initial failing test output:\n"
        + "FAIL: test_lru_eviction_order -> AssertionError: 1 != 2\n"
        + "FAIL: test_get_promotes_and_evicts_oldest -> AssertionError: 30 != 20\n\n"
        + "Diagnose the two bugs in `WindowIndex.put` concisely in 2-3 bullet points (do NOT write code yet)."
    )

    turns: list[dict[str, Any]] = []
    messages_main: list[dict[str, Any]] = [system_msg, {"role": "user", "content": turn1_user}]

    # Turn 1: Cold context + diagnosis
    t1 = stream_chat_completion(
        base_url, messages_main, model=model, max_tokens=min(max_tokens, 256),
        reasoning_effort=reasoning_effort, slot_id=slot_id, timeout=timeout, api_key=api_key,
    )
    turns.append({"name": "turn1_cold_diagnose", **t1})
    messages_main.append({"role": "assistant", "content": t1["content"] or "Bug 1: put() does not promote existing keys. Bug 2: pop() evicts MRU instead of LRU."})

    # Optional slot save checkpoint right after Turn 1
    slot_save_res = None
    if test_slots_save:
        slot_save_res = try_slot_action(base_url, slot_id, "save", "coding_turn1.slot.bin", timeout=timeout, api_key=api_key)

    # Turn 2: Append tool output (tests prefix reuse without full-context re-read!)
    tool_output_turn2 = (
        "Tool output from `python -m unittest test_window_index.py -v`:\n"
        "test_get_promotes_and_evicts_oldest (test_window_index.TestWindowIndex.test_get_promotes_and_evicts_oldest) ... FAIL\n"
        "test_lru_eviction_order (test_window_index.TestWindowIndex.test_lru_eviction_order) ... FAIL\n"
        "In `put()`, notice `self._order[0]` is LRU and `self._order[-1]` is MRU.\n"
        "Confirm which line numbers in `window_index.py` must change (1 sentence, no code yet)."
    )
    messages_turn2 = messages_main + [{"role": "user", "content": tool_output_turn2}]
    t2 = stream_chat_completion(
        base_url, messages_turn2, model=model, max_tokens=min(max_tokens, 160),
        reasoning_effort=reasoning_effort, slot_id=slot_id, timeout=timeout, api_key=api_key,
    )
    turns.append({"name": "turn2_tool_append", **t2})

    # Turn 3: Branch switch / prefix rollback (rewind back to Turn 1 prefix, diverge with alternate tool output)
    alt_branch_msg = (
        "Alternate branch check: ignore the previous question. Verify `WindowIndex.get` already removes and appends "
        "to `_order`, so only `WindowIndex.put` needs updating. Reply with `READY_TO_PATCH`."
    )
    messages_branch = messages_main + [{"role": "user", "content": alt_branch_msg}]
    t3 = stream_chat_completion(
        base_url, messages_branch, model=model, max_tokens=min(max_tokens, 96),
        reasoning_effort=reasoning_effort, slot_id=slot_id, timeout=timeout, api_key=api_key,
    )
    turns.append({"name": "turn3_branch_rollback", **t3})

    # Optional slot restore verification
    slot_restore_res = None
    if test_slots_save and slot_save_res and slot_save_res.get("ok"):
        slot_restore_res = try_slot_action(base_url, slot_id, "restore", "coding_turn1.slot.bin", timeout=timeout, api_key=api_key)

    # Turn 4: Generate complete corrected window_index.py & verify against unittest fixture
    messages_patch = messages_branch + [
        {"role": "assistant", "content": t3["content"] or "READY_TO_PATCH"},
        {
            "role": "user",
            "content": (
                "Now output the complete, fixed `window_index.py` inside a single ```python ... ``` block. "
                "Keep the exact public API (`WindowIndex`, `put`, `get`, `keys_lru_to_mru`) and fix both bugs."
            ),
        },
    ]
    t4 = stream_chat_completion(
        base_url, messages_patch, model=model, max_tokens=max_tokens,
        reasoning_effort=reasoning_effort, slot_id=slot_id, timeout=timeout, api_key=api_key,
    )
    turns.append({"name": "turn4_patch_emit", **t4})
    patch_check = verify_patch_against_fixture(t4["content"])
    time_to_correct_patch_ms = round((time.perf_counter() - t_session_start) * 1000.0, 2)

    # Retry once if patch failed (simulating test-failure tool feedback loop)
    if not patch_check["passed"] and t4["ok"]:
        messages_retry = messages_patch + [
            {"role": "assistant", "content": t4["content"]},
            {
                "role": "user",
                "content": (
                    f"Unit tests failed:\n{patch_check.get('stderr') or patch_check.get('error')}\n"
                    "Fix the failure and output the complete corrected `window_index.py` inside a single ```python ... ``` block."
                ),
            },
        ]
        t4_retry = stream_chat_completion(
            base_url, messages_retry, model=model, max_tokens=max_tokens,
            reasoning_effort=reasoning_effort, slot_id=slot_id, timeout=timeout, api_key=api_key,
        )
        turns.append({"name": "turn4_retry_patch_emit", **t4_retry})
        patch_check = verify_patch_against_fixture(t4_retry["content"])
        time_to_correct_patch_ms = round((time.perf_counter() - t_session_start) * 1000.0, 2)

    # Optional Turn 5: Multimodal image turn
    image_turn = None
    if test_image or image_path is not None:
        if image_path is not None and image_path.is_file():
            img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        else:
            img_b64 = make_synthetic_png_b64(64, 64)
        messages_img = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                    {"type": "text", "text": "Briefly describe the colored quadrants in this image in one sentence."},
                ],
            }
        ]
        t5 = stream_chat_completion(
            base_url, messages_img, model=model, max_tokens=min(max_tokens, 96),
            reasoning_effort=reasoning_effort, slot_id=slot_id, timeout=timeout, api_key=api_key,
        )
        image_turn = {"name": "turn5_image", **t5}
        turns.append(image_turn)

    warm_turns = [t for t in turns[1:] if t.get("name") != "turn5_image" and t.get("ok")]
    warm_ttfts = [t["ttft_ms"] for t in warm_turns if t.get("ttft_ms") is not None]
    all_p95_itls = [t["p95_inter_token_ms"] for t in warm_turns if t.get("p95_inter_token_ms") is not None]
    draft_n = sum(int(t["draft_n"]) for t in turns if t.get("draft_n"))
    draft_acc = sum(int(t["draft_n_accepted"]) for t in turns if t.get("draft_n_accepted"))
    cache_reprocessed_total = sum(int(t.get("cache_reprocessed_n") or 0) for t in turns)
    lost_trunk_cache_slots = 0
    for t in turns:
        timings = t.get("timings") if isinstance(t.get("timings"), dict) else {}
        lcp_n = timings.get("cache_lcp_n")
        cache_n = t.get("cache_n")
        if lcp_n is not None and cache_n is not None:
            lost_trunk_cache_slots += max(0, int(lcp_n) - int(cache_n))

    summary = {
        "cold_turn1_ttft_ms": t1.get("ttft_ms"),
        "cold_turn1_prompt_tokens": t1.get("prompt_tokens"),
        "turn2_cache_n": t2.get("cache_n"),
        "turn2_prompt_n": t2.get("prompt_n"),
        "turn2_zero_full_reread": (
            t2.get("cache_n") is not None
            and t2.get("prompt_n") is not None
            and int(t2["cache_n"]) > int(t2["prompt_n"])
        ),
        "turn3_rollback_cache_n": t3.get("cache_n"),
        "turn3_rollback_prompt_n": t3.get("prompt_n"),
        "turn3_cache_reprocessed_n": t3.get("cache_reprocessed_n"),
        "turn3_cache_source": t3.get("cache_source"),
        "cache_reprocessed_total": cache_reprocessed_total,
        "lost_trunk_cache_slots": lost_trunk_cache_slots,
        "warm_p50_ttft_ms": percentile(warm_ttfts, 50.0),
        "warm_p95_ttft_ms": percentile(warm_ttfts, 95.0),
        "warm_p95_inter_token_ms": max(all_p95_itls) if all_p95_itls else None,
        "patch_passed": patch_check["passed"],
        "patch_method": patch_check["method"],
        "time_to_correct_patch_ms": time_to_correct_patch_ms if patch_check["passed"] else None,
        "mtp_draft_n": draft_n,
        "mtp_draft_accepted": draft_acc,
        "mtp_draft_rejected": max(0, draft_n - draft_acc),
        "mtp_accept_rate": round(draft_acc / draft_n, 4) if draft_n > 0 else None,
        "slot_save": slot_save_res,
        "slot_restore": slot_restore_res,
        "image_turn_ok": image_turn.get("ok") if image_turn else None,
    }
    return {"summary": summary, "patch_verification": patch_check, "turns": turns}


# ---------------------------------------------------------------------------
# Self-test (no GPU/model required)
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    fixed = FIXTURE_BUGGY_PY.replace(
        "            # BUG 1: fails to promote `key` to MRU position on update.\n            return None",
        "            self._order.remove(key)\n            self._order.append(key)\n            return None",
    ).replace(
        "            # BUG 2: pops MRU (-1) instead of LRU (0).\n            evicted = self._order.pop()",
        "            evicted = self._order.pop(0)",
    )
    res_ok = verify_patch_against_fixture(f"```python\n{fixed}```")
    assert res_ok["passed"], f"expected passing fixture patch, got {res_ok}"

    res_bad = verify_patch_against_fixture(f"```python\n{FIXTURE_BUGGY_PY}```")
    assert not res_bad["passed"], "expected buggy code to fail fixture tests"

    diff = "\n".join(difflib.unified_diff(
        FIXTURE_BUGGY_PY.splitlines(), fixed.splitlines(), fromfile="a/window_index.py", tofile="b/window_index.py", lineterm=""
    ))
    res_diff = verify_patch_against_fixture(f"```diff\n{diff}\n```")
    assert res_diff["passed"], f"expected unified diff patch to pass, got {res_diff}"

    png_b64 = make_synthetic_png_b64(16, 16)
    raw_png = base64.b64decode(png_b64)
    assert raw_png.startswith(b"\x89PNG\r\n\x1a\n")

    moe = parse_moe_cache_log(
        "ggml_cuda: CUDA0 MoE cache size = 4096.00 MiB for 16384.00 MiB of host experts\n"
        "llama_moe_cache: ubatch <= 8: hits = 1200, misses = 400 (100 on the CPU), hit rate = 75.00%, uploaded = 192.50 MiB\n"
    )
    assert moe["hits"] == 1200 and moe["misses"] == 400 and moe["cpu_misses"] == 100 and moe["uploaded_mib"] == 192.5
    print("self-test PASS: fixture (python_block + unified_diff + negative), PNG generator, MoE log parser")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Run offline unit self-test and exit")
    ap.add_argument("--url", help="Attach to already-running OpenAI/llama-server URL (e.g. http://127.0.0.1:8080)")
    ap.add_argument("--api-key", default="", help="Optional Bearer API key")
    ap.add_argument("--server", type=Path, help="Path to beehive-server(.exe) when launching managed server")
    ap.add_argument("--model", type=Path, help="Path to GGUF model when launching managed server")
    ap.add_argument("--mmproj", type=Path, help="Optional mmproj GGUF when launching managed server")
    ap.add_argument("--device", default="CUDA0", help="Server device (default CUDA0)")
    ap.add_argument("--ctx-size", type=int, default=16384)
    ap.add_argument("--ngl", default="all")
    ap.add_argument("--ctk", default="kvarn4")
    ap.add_argument("--ctv", default="kvarn4")
    ap.add_argument("--cmoe", action="store_true")
    ap.add_argument("--moe-cache-mib", type=int, default=0)
    ap.add_argument("--moe-cache-cpu-share", type=float, default=0.0)
    ap.add_argument("--spec-type", default="none")
    ap.add_argument("--spec-draft-n-max", type=int, default=4)
    ap.add_argument("--slot-save-dir", type=Path, help="Directory for --slot-save-path and /slots save/restore checks")
    ap.add_argument("--moe-trace", type=Path, help="Capture LLAMA_MOE_CACHE_TRACE and run moe-cache-tune replay")
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra CLI arg passed to managed server")
    ap.add_argument("--context-fill-chars", type=int, default=0, help="Synthetic repo filler chars on Turn 1")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--reasoning-effort", default="off")
    ap.add_argument("--test-image", action="store_true", help="Include multimodal image turn")
    ap.add_argument("--image-path", type=Path, help="Optional PNG path for image turn")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--out", type=Path, help="Write JSON report to this path")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    proc: subprocess.Popen[str] | None = None
    log_path: Path | None = None
    base_url = args.url.rstrip("/") if args.url else ""

    if not base_url:
        if not args.server or not args.model:
            ap.error("Provide --url OR both --server and --model")
        port = free_port()
        base_url = f"http://127.0.0.1:{port}"
        run_dir = (args.out.parent if args.out else Path(tempfile.gettempdir())) / f"replay-srv-{port}"
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "server.log"
        model_for_srv = resolve_split_model_path(args.model, run_dir)
        cmd = [
            str(args.server),
        ]
        if server_supports_flag(args.server, "--no-beehive"):
            cmd.append("--no-beehive")
        cmd += [
            "-m", str(model_for_srv),
            "--host", "127.0.0.1", "--port", str(port),
            "--device", args.device, "-ngl", str(args.ngl),
            "-c", str(args.ctx_size), "-np", "1",
            "-fa", "on", "-ctk", args.ctk, "-ctv", args.ctv,
            "--cache-ram", "8192", "--ctx-checkpoints", "32",
            "--slots", "--metrics", "--offline", "-lv", "4",
        ]
        if args.mmproj:
            cmd += ["--mmproj", str(args.mmproj)]
        if args.cmoe:
            cmd.append("-cmoe")
        if args.moe_cache_mib > 0:
            cmd += ["--moe-cache-mib", str(args.moe_cache_mib), "--moe-cache-cpu-share", str(args.moe_cache_cpu_share)]
        if args.spec_type and args.spec_type != "none":
            cmd += ["--spec-type", args.spec_type, "--spec-draft-n-max", str(args.spec_draft_n_max)]
        if args.slot_save_dir:
            args.slot_save_dir.mkdir(parents=True, exist_ok=True)
            cmd += ["--slot-save-path", str(args.slot_save_dir)]
        cmd += args.extra_arg

        env = dict(os.environ)
        if args.moe_trace:
            args.moe_trace.parent.mkdir(parents=True, exist_ok=True)
            env["LLAMA_MOE_CACHE_TRACE"] = str(args.moe_trace)

        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, env=env, creationflags=NEW_GROUP)

    try:
        wait_server_ready(base_url, proc, log_path, timeout=min(args.timeout, 900.0), api_key=args.api_key)
        report = run_coding_replay(
            base_url,
            context_fill_chars=args.context_fill_chars,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            test_slots_save=bool(args.slot_save_dir),
            test_image=args.test_image or bool(args.mmproj),
            image_path=args.image_path,
            timeout=args.timeout,
            api_key=args.api_key,
        )
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.send_signal(STOP_SIGNAL)
                proc.wait(timeout=30)
            except Exception:
                proc.kill()
                proc.wait(timeout=10)

    if log_path and log_path.is_file():
        report["moe_cache_log"] = parse_moe_cache_log(log_path.read_text(encoding="utf-8", errors="replace"))
    if args.moe_trace:
        report["moe_trace_analysis"] = analyze_moe_trace(args.moe_trace)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report["summary"], indent=2))
    return 0 if report["summary"]["patch_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
