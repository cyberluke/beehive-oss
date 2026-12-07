#!/usr/bin/env python3
"""RW2 P1-A Bonsai Multi-Turn Acceptance Suite.

Exercises a live `beehive-server` instance (managed or external) on Bonsai-2 2B/4B
and measures:
  1. cache_n (reused prompt tokens), cache_lcp_n, cache_planned_n,
     cache_reprocessed_n, prompt_n (newly evaluated tokens), predicted_n
  2. Turn 1 TTFT vs Turn 2/3/4 TTFT (true streaming SSE first-token latency)
     and end-to-end wall-clock latency
  3. History extension (Turns 1 -> 2 -> 3 -> 4)
  4. Edited history / prompt divergence rollback + cold oracle parity check
  5. Tool calls (strict `json_schema`) inside multi-turn history
  6. Slot changes (cross-slot RAM cache migration + optional /slots save/restore)
  7. Concurrent interleaved sessions (verifying ZERO cross-session leakage)
  8. Checkpoint creation/restore cost (cache_checkpoint_*_ms, cache_ram_*_ms,
     cache_slot_ms, slot save/restore wall ms)
  9. Peak RSS memory (VmHWM/VmRSS on Linux, PeakWorkingSetSize on Windows)

Usage:
  python3 scripts/rw2-bonsai-multiturn-test.py \\
      --cand-bin ~/build-p4/bin \\
      --model ~/beellama-bench-models/Ternary-Bonsai-2-2B-PTQ1_0.gguf

  python3 scripts/rw2-bonsai-multiturn-test.py --self-test
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import json
import os
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def resolve_bin(bin_dir: Path, name: str) -> Path:
    for cand in (bin_dir / name, bin_dir / f"{name}.exe"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Binary {name} not found in {bin_dir}")


# ---------------------------------------------------------------------------
# Cross-platform Peak RSS Sampler
# ---------------------------------------------------------------------------

def sample_process_rss_mib(pid: int) -> tuple[float | None, float | None]:
    """Return (current_rss_mib, peak_rss_mib) for `pid`, or (None, None)."""
    if pid <= 0:
        return None, None
    sysname = platform.system()
    if sysname == "Linux":
        status_path = Path(f"/proc/{pid}/status")
        if not status_path.exists():
            return None, None
        cur_kb = None
        hwm_kb = None
        for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmRSS:"):
                m = re.search(r"(\d+)\s+kB", line)
                if m:
                    cur_kb = int(m.group(1))
            elif line.startswith("VmHWM:"):
                m = re.search(r"(\d+)\s+kB", line)
                if m:
                    hwm_kb = int(m.group(1))
        return (
            round(cur_kb / 1024.0, 2) if cur_kb is not None else None,
            round(hwm_kb / 1024.0, 2) if hwm_kb is not None else None,
        )
    if sysname == "Windows":
        try:
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            PROCESS_VM_READ = 0x0010
            k32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, int(pid))
            if not h:
                h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not h:
                return None, None
            try:
                pmc = PROCESS_MEMORY_COUNTERS()
                pmc.cb = ctypes.sizeof(pmc)
                if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                    return (
                        round(pmc.WorkingSetSize / (1024.0 * 1024.0), 2),
                        round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 2),
                    )
            finally:
                k32.CloseHandle(h)
        except Exception:
            return None, None
    return None, None


class RssMonitor:
    def __init__(self, pid: int, interval_s: float = 0.25) -> None:
        self.pid = pid
        self.interval_s = interval_s
        self.peak_rss_mib: float = 0.0
        self.peak_hwm_mib: float = 0.0
        self.samples: int = 0
        self._stop = threading.Event()
        self._th: threading.Thread | None = None

    def start(self) -> None:
        if self.pid <= 0:
            return
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            cur, hwm = sample_process_rss_mib(self.pid)
            if cur is not None:
                self.samples += 1
                self.peak_rss_mib = max(self.peak_rss_mib, cur)
            if hwm is not None:
                self.peak_hwm_mib = max(self.peak_hwm_mib, hwm)
            self._stop.wait(self.interval_s)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=2.0)
        cur, hwm = sample_process_rss_mib(self.pid)
        if cur is not None:
            self.peak_rss_mib = max(self.peak_rss_mib, cur)
        if hwm is not None:
            self.peak_hwm_mib = max(self.peak_hwm_mib, hwm)
        return {
            "pid": self.pid,
            "samples": self.samples,
            "final_rss_mib": cur,
            "peak_rss_mib": round(max(self.peak_rss_mib, self.peak_hwm_mib), 2),
            "os_hwm_mib": round(self.peak_hwm_mib, 2) if self.peak_hwm_mib > 0 else None,
        }


# ---------------------------------------------------------------------------
# HTTP / SSE Client Helpers
# ---------------------------------------------------------------------------

def wait_server_health(base_url: str, timeout_s: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"{base_url.rstrip('/')}/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200 and b"ok" in r.read():
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"beehive-server failed /health check at {url} within {timeout_s}s")


def post_json(base_url: str, path: str, body: dict[str, Any], timeout_s: float = 180.0) -> tuple[dict[str, Any], float]:
    url = f"{base_url.rstrip('/')}{path}"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        raw = r.read().decode("utf-8", errors="replace")
    wall_ms = (time.monotonic() - t0) * 1000.0
    return json.loads(raw), wall_ms


def extract_timing_metrics(timings: dict[str, Any], usage: dict[str, Any], ttft_ms: float | None, wall_ms: float) -> dict[str, Any]:
    cache_n = int(timings.get("cache_n", 0))
    prompt_n = int(timings.get("prompt_n", 0))
    cache_reprocessed_n = int(timings.get("cache_reprocessed_n", prompt_n))
    return {
        "ttft_ms": round(ttft_ms if ttft_ms is not None else wall_ms, 2),
        "wall_ms": round(wall_ms, 2),
        "prompt_tokens_total": int(usage.get("prompt_tokens", cache_n + prompt_n)),
        "completion_tokens": int(usage.get("completion_tokens", timings.get("predicted_n", 0))),
        "cache_n": cache_n,
        "cache_lcp_n": int(timings.get("cache_lcp_n", 0)),
        "cache_planned_n": int(timings.get("cache_planned_n", 0)),
        "cache_reprocessed_n": cache_reprocessed_n,
        "prompt_n": prompt_n,
        "predicted_n": int(timings.get("predicted_n", 0)),
        "cache_source": timings.get("cache_source", ""),
        "cache_reason": timings.get("cache_reason", ""),
        "cache_slot_ms": round(float(timings.get("cache_slot_ms", 0.0)), 3),
        "cache_ram_save_ms": round(float(timings.get("cache_ram_save_ms", 0.0)), 3),
        "cache_ram_load_ms": round(float(timings.get("cache_ram_load_ms", 0.0)), 3),
        "cache_ram_restore_prepare_ms": round(float(timings.get("cache_ram_restore_prepare_ms", 0.0)), 3),
        "cache_ram_restore_commit_ms": round(float(timings.get("cache_ram_restore_commit_ms", 0.0)), 3),
        "cache_ram_update_ms": round(float(timings.get("cache_ram_update_ms", 0.0)), 3),
        "cache_checkpoint_restore_ms": round(float(timings.get("cache_checkpoint_restore_ms", 0.0)), 3),
        "cache_checkpoint_prepare_ms": round(float(timings.get("cache_checkpoint_prepare_ms", 0.0)), 3),
        "cache_checkpoint_commit_ms": round(float(timings.get("cache_checkpoint_commit_ms", 0.0)), 3),
        "prompt_ms": round(float(timings.get("prompt_ms", 0.0)), 2),
        "prompt_per_second": round(float(timings.get("prompt_per_second", 0.0)), 2),
        "predicted_ms": round(float(timings.get("predicted_ms", 0.0)), 2),
        "predicted_per_second": round(float(timings.get("predicted_per_second", 0.0)), 2),
    }


def stream_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 48,
    id_slot: int | None = None,
    cache_prompt: bool = True,
    schema: dict[str, Any] | None = None,
    disable_thinking: bool = True,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 12345,
        "stream": True,
        "stream_options": {"include_usage": True},
        "timings_per_token": True,
        "cache_prompt": cache_prompt,
    }
    if id_slot is not None:
        body["id_slot"] = id_slot
    if disable_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if schema is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "rw2_tool", "strict": True, "schema": schema},
        }

    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    chunks_text: list[str] = []
    reasoning_text: list[str] = []
    last_timings: dict[str, Any] = {}
    last_usage: dict[str, Any] = {}
    ttft_ms: float | None = None
    t0 = time.monotonic()

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            evt = json.loads(payload)
            if "timings" in evt and isinstance(evt["timings"], dict):
                last_timings = evt["timings"]
            if "usage" in evt and isinstance(evt["usage"], dict):
                last_usage = evt["usage"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                rc = delta.get("reasoning_content") or ""
                tc = delta.get("tool_calls")
                if (c or rc or tc) and ttft_ms is None:
                    ttft_ms = (time.monotonic() - t0) * 1000.0
                if c:
                    chunks_text.append(c)
                if rc:
                    reasoning_text.append(rc)

    wall_ms = (time.monotonic() - t0) * 1000.0
    text = "".join(chunks_text)
    metrics = extract_timing_metrics(last_timings, last_usage, ttft_ms, wall_ms)
    return {
        "text": text,
        "reasoning": "".join(reasoning_text),
        "metrics": metrics,
        "raw_timings": last_timings,
        "raw_usage": last_usage,
    }


# ---------------------------------------------------------------------------
# Acceptance Suite Scenarios
# ---------------------------------------------------------------------------

def build_long_system_prefix(tag: str, filler_repeats: int = 36) -> str:
    # Produces ~650-800 tokens so checkpointing (>=128/256/512) and prefix reuse are meaningful.
    filler = (
        "The AMD Opteron 6328 server uses four NUMA nodes across two sockets with eight Piledriver "
        "compute units sharing 2 MiB L2 caches and 16 KiB per-core L1 data caches. "
    ) * filler_repeats
    return f"Session-Anchor: {tag}.\n{filler}\nAlways reply concisely and accurately."


def run_acceptance_suite(
    base_url: str,
    model_name: str,
    *,
    server_pid: int = 0,
    enable_slot_save: bool = True,
    max_tokens: int = 40,
    filler_repeats: int = 36,
) -> dict[str, Any]:
    rss_mon = RssMonitor(server_pid)
    rss_mon.start()
    failures: list[str] = []

    try:
        # -------------------------------------------------------------------
        # Scenario 1: History Extension (Turns 1..4 on id_slot=0)
        # -------------------------------------------------------------------
        sys_prefix = build_long_system_prefix("ALPHA-4291", filler_repeats=filler_repeats)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prefix},
            {"role": "user", "content": "Remember the session anchor code ALPHA-4291 and the project codename KESTREL-19. Reply ONLY: ACK ALPHA-4291 KESTREL-19."},
        ]
        t1 = stream_chat_completion(base_url, model_name, messages, max_tokens=max_tokens, id_slot=0)
        messages.append({"role": "assistant", "content": t1["text"]})

        messages.append({"role": "user", "content": "What is the exact Session-Anchor code from the system message? Reply with only the code."})
        t2 = stream_chat_completion(base_url, model_name, messages, max_tokens=max_tokens, id_slot=0)
        messages.append({"role": "assistant", "content": t2["text"]})

        messages.append({"role": "user", "content": "What was the project codename from turn 1? Reply with only the codename."})
        t3 = stream_chat_completion(base_url, model_name, messages, max_tokens=max_tokens, id_slot=0)
        messages.append({"role": "assistant", "content": t3["text"]})

        messages.append({"role": "user", "content": "Confirm both the Session-Anchor and codename separated by a space."})
        t4 = stream_chat_completion(base_url, model_name, messages, max_tokens=max_tokens, id_slot=0)
        messages.append({"role": "assistant", "content": t4["text"]})

        turns = [t1, t2, t3, t4]
        for idx, tr in enumerate(turns[1:], start=2):
            if tr["metrics"]["cache_n"] <= 0:
                failures.append(f"Turn {idx} cache_n == 0 (full prompt reprocess!)")
            if tr["metrics"]["cache_n"] < t1["metrics"]["prompt_tokens_total"] * 0.7:
                failures.append(
                    f"Turn {idx} cache_n={tr['metrics']['cache_n']} < 70% of Turn 1 prompt "
                    f"({t1['metrics']['prompt_tokens_total']})"
                )
        if "ALPHA-4291" not in t2["text"] and "4291" not in t2["text"]:
            failures.append(f"Turn 2 failed recall of ALPHA-4291: {t2['text']!r}")
        if "KESTREL-19" not in t3["text"] and "KESTREL" not in t3["text"]:
            failures.append(f"Turn 3 failed recall of KESTREL-19: {t3['text']!r}")
        if t2["metrics"]["ttft_ms"] >= t1["metrics"]["ttft_ms"]:
            failures.append(
                f"Turn 2 TTFT ({t2['metrics']['ttft_ms']}ms) not faster than Turn 1 TTFT ({t1['metrics']['ttft_ms']}ms)"
            )

        # -------------------------------------------------------------------
        # Scenario 2: Edited History / Prompt Divergence Rollback + Cold Parity
        # -------------------------------------------------------------------
        edited_messages = [
            {"role": "system", "content": sys_prefix},
            {"role": "user", "content": "Forget earlier values. The new session anchor is BETA-7712 and codename is FALCON-88. Reply ONLY: ACK BETA-7712."},
            {"role": "assistant", "content": "ACK BETA-7712"},
            {"role": "user", "content": "What is the new session anchor from your previous turn? Reply with only the code."},
        ]
        div_cached = stream_chat_completion(base_url, model_name, edited_messages, max_tokens=max_tokens, id_slot=0, cache_prompt=True)
        div_cold = stream_chat_completion(base_url, model_name, edited_messages, max_tokens=max_tokens, id_slot=0, cache_prompt=False)
        if div_cached["metrics"]["cache_n"] <= 0:
            failures.append("Divergence rollback cache_n == 0 (expected shared system prefix reuse)")
        if div_cached["metrics"]["cache_n"] >= div_cached["metrics"]["prompt_tokens_total"]:
            failures.append("Divergence rollback claimed 100% cache_n without evaluating edited suffix")
        if "BETA-7712" not in div_cached["text"] and "7712" not in div_cached["text"]:
            failures.append(f"Divergence rollback stale/wrong answer: {div_cached['text']!r}")
        if "ALPHA-4291" in div_cached["text"]:
            failures.append(f"Divergence rollback leaked stale pre-edit value ALPHA-4291: {div_cached['text']!r}")
        if div_cached["text"].strip() != div_cold["text"].strip():
            failures.append(
                f"Divergence rollback output mismatch vs cold oracle: cached={div_cached['text']!r} vs cold={div_cold['text']!r}"
            )

        # -------------------------------------------------------------------
        # Scenario 3: Multi-Turn Tool Call (strict json_schema)
        # -------------------------------------------------------------------
        tool_schema = {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["check_cache", "bench_slot"]},
                "anchor": {"type": "string"},
                "turn_index": {"type": "integer"},
            },
            "required": ["action", "anchor", "turn_index"],
            "additionalProperties": False,
        }
        tool_messages = list(messages) + [
            {"role": "user", "content": "Call action check_cache with anchor ALPHA-4291 and turn_index 5."}
        ]
        # Re-warm slot 0 with original history first or run directly to verify prefix reuse + schema
        tool_res = stream_chat_completion(
            base_url, model_name, tool_messages, max_tokens=64, id_slot=0, schema=tool_schema
        )
        tool_json_ok = False
        tool_parsed: Any = None
        try:
            tool_parsed = json.loads(tool_res["text"])
            tool_json_ok = (
                isinstance(tool_parsed, dict)
                and tool_parsed.get("action") == "check_cache"
                and isinstance(tool_parsed.get("anchor"), str)
                and isinstance(tool_parsed.get("turn_index"), int)
                and set(tool_parsed.keys()) == {"action", "anchor", "turn_index"}
            )
        except Exception:
            tool_json_ok = False
        if not tool_json_ok:
            failures.append(f"Multi-turn json_schema tool call invalid: {tool_res['text']!r}")
        if tool_res["metrics"]["cache_n"] <= 0:
            failures.append("Multi-turn tool call cache_n == 0")

        # -------------------------------------------------------------------
        # Scenario 4: Slot Changes & RAM/File Checkpoint Save/Restore Cost
        # -------------------------------------------------------------------
        # 4a. Evict slot 0 via unrelated prompt on id_slot=0 so original history moves to RAM prompt cache,
        #     then replay original history onto id_slot=1 to measure cross-slot restore + cache_n.
        unrelated = [
            {"role": "system", "content": "Unrelated eviction context. " * max(12, filler_repeats // 2)},
            {"role": "user", "content": "Say EVICTED."},
        ]
        evict_res = stream_chat_completion(base_url, model_name, unrelated, max_tokens=16, id_slot=0)
        slot_migrate_msgs = list(messages) + [
            {"role": "user", "content": "Repeat only the Session-Anchor code ALPHA-4291."}
        ]
        slot1_restore = stream_chat_completion(base_url, model_name, slot_migrate_msgs, max_tokens=24, id_slot=1)
        if slot1_restore["metrics"]["cache_n"] <= 0:
            failures.append("Slot migration (slot 0 -> RAM -> slot 1) cache_n == 0")

        # 4b. Explicit /slots/1?action=save -> /slots/0?action=restore (if --slot-save-path is active)
        slot_file_bench: dict[str, Any] = {"skipped": not enable_slot_save}
        if enable_slot_save:
            fname = "rw2_bonsai_slot_ckpt.bin"
            try:
                saved_body, save_ms = post_json(base_url, "/slots/1?action=save", {"filename": fname})
                restored_body, restore_ms = post_json(base_url, "/slots/0?action=restore", {"filename": fname})
                post_restore_msgs = list(slot_migrate_msgs) + [
                    {"role": "assistant", "content": slot1_restore["text"]},
                    {"role": "user", "content": "Reply with ONLY: RESTORED_OK."},
                ]
                post_restore = stream_chat_completion(base_url, model_name, post_restore_msgs, max_tokens=24, id_slot=0)
                slot_file_bench = {
                    "skipped": False,
                    "save_wall_ms": round(save_ms, 2),
                    "restore_wall_ms": round(restore_ms, 2),
                    "n_saved": saved_body.get("n_saved"),
                    "n_written": saved_body.get("n_written"),
                    "n_restored": restored_body.get("n_restored"),
                    "n_read": restored_body.get("n_read"),
                    "post_restore_cache_n": post_restore["metrics"]["cache_n"],
                    "post_restore_ttft_ms": post_restore["metrics"]["ttft_ms"],
                }
                if post_restore["metrics"]["cache_n"] <= 0:
                    failures.append("Post /slots restore cache_n == 0 on slot 0")
            except urllib.error.HTTPError as exc:
                err_txt = exc.read().decode("utf-8", errors="replace")
                if exc.code == 503 and "not available in beehive mode" in err_txt:
                    slot_file_bench = {"skipped": True, "reason": "beehive_mode_no_slot_file"}
                else:
                    slot_file_bench = {"skipped": False, "error": f"HTTP {exc.code}: {err_txt}"}
                    failures.append(f"/slots save/restore failed: HTTP {exc.code} {err_txt}")

        # -------------------------------------------------------------------
        # Scenario 5: Concurrent Interleaved Sessions (Zero Leakage)
        # -------------------------------------------------------------------
        def run_session_chain(slot_id: int, secret: str, wrong_secret: str) -> dict[str, Any]:
            s_sys = build_long_system_prefix(f"ISOLATE-{secret}", filler_repeats=max(16, filler_repeats // 2))
            hist: list[dict[str, Any]] = [
                {"role": "system", "content": s_sys},
                {"role": "user", "content": f"Your private token is {secret}. Reply ONLY: STORED {secret}."},
            ]
            r1 = stream_chat_completion(base_url, model_name, hist, max_tokens=24, id_slot=slot_id)
            hist.append({"role": "assistant", "content": r1["text"]})
            hist.append({"role": "user", "content": "What is your private token? Reply with only the token."})
            r2 = stream_chat_completion(base_url, model_name, hist, max_tokens=24, id_slot=slot_id)
            hist.append({"role": "assistant", "content": r2["text"]})
            hist.append({"role": "user", "content": "Repeat your private token one final time."})
            r3 = stream_chat_completion(base_url, model_name, hist, max_tokens=24, id_slot=slot_id)

            leaked = any(wrong_secret in x["text"] for x in (r1, r2, r3))
            recalled = (secret in r2["text"]) and (secret in r3["text"])
            cache_ok = (r2["metrics"]["cache_n"] > 0) and (r3["metrics"]["cache_n"] > r2["metrics"]["cache_n"])
            return {
                "slot_id": slot_id,
                "secret": secret,
                "leaked": leaked,
                "recalled": recalled,
                "cache_ok": cache_ok,
                "turns": [r1["metrics"], r2["metrics"], r3["metrics"]],
                "outputs": [r1["text"], r2["text"], r3["text"]],
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut_a = pool.submit(run_session_chain, 0, "ORCHID-108", "COBALT-904")
            fut_b = pool.submit(run_session_chain, 1, "COBALT-904", "ORCHID-108")
            conc_a = fut_a.result()
            conc_b = fut_b.result()

        for sess in (conc_a, conc_b):
            if sess["leaked"]:
                failures.append(f"Cross-session leakage detected in slot {sess['slot_id']} ({sess['secret']})")
            if not sess["recalled"]:
                failures.append(f"Concurrent session failed recall on slot {sess['slot_id']}: {sess['outputs']}")
            if not sess["cache_ok"]:
                failures.append(f"Concurrent session failed monotonic cache_n on slot {sess['slot_id']}: {sess['turns']}")

        # Aggregate TTFT speedup and checkpoint metrics
        t1_ttft = t1["metrics"]["ttft_ms"]
        warm_ttfts = [t["metrics"]["ttft_ms"] for t in turns[1:]]
        ttft_speedup_median = round(t1_ttft / max(1e-3, statistics.median(warm_ttfts)), 3)

        rss_summary = rss_mon.stop()
        return {
            "timestamp_utc": utc_now_iso(),
            "model": model_name,
            "passed": len(failures) == 0,
            "failures": failures,
            "summary": {
                "turn1_ttft_ms": t1_ttft,
                "turn2_ttft_ms": turns[1]["metrics"]["ttft_ms"],
                "turn3_ttft_ms": turns[2]["metrics"]["ttft_ms"],
                "turn4_ttft_ms": turns[3]["metrics"]["ttft_ms"],
                "warm_ttft_median_ms": round(statistics.median(warm_ttfts), 2),
                "ttft_speedup_turn1_vs_warm": ttft_speedup_median,
                "turn2_cache_n": turns[1]["metrics"]["cache_n"],
                "turn3_cache_n": turns[2]["metrics"]["cache_n"],
                "turn4_cache_n": turns[3]["metrics"]["cache_n"],
                "turn2_reprocessed_n": turns[1]["metrics"]["cache_reprocessed_n"],
                "divergence_cache_n": div_cached["metrics"]["cache_n"],
                "divergence_reprocessed_n": div_cached["metrics"]["cache_reprocessed_n"],
                "slot_migration_cache_n": slot1_restore["metrics"]["cache_n"],
                "peak_rss_mib": rss_summary["peak_rss_mib"],
            },
            "rss": rss_summary,
            "scenarios": {
                "history_extension": [
                    {"turn": i + 1, "text": tr["text"], **tr["metrics"]}
                    for i, tr in enumerate(turns)
                ],
                "divergence_rollback": {
                    "cached": {"text": div_cached["text"], **div_cached["metrics"]},
                    "cold_oracle": {"text": div_cold["text"], **div_cold["metrics"]},
                },
                "tool_call": {
                    "valid_json_schema": tool_json_ok,
                    "parsed": tool_parsed,
                    "text": tool_res["text"],
                    **tool_res["metrics"],
                },
                "slot_changes": {
                    "eviction": evict_res["metrics"],
                    "migrated_to_slot1": slot1_restore["metrics"],
                    "slot_file_checkpoint": slot_file_bench,
                },
                "concurrent_sessions": [conc_a, conc_b],
            },
        }
    except Exception:
        rss_mon.stop()
        raise


def run_self_test() -> int:
    """Offline mock-server unit test verifying SSE TTFT, divergence, tool schema, and concurrent checks."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    state_lock = threading.Lock()
    slot_prefixes: dict[int, list[str]] = {}
    ram_cache: list[list[str]] = []

    def tokenize_words(msgs: list[dict[str, Any]]) -> list[str]:
        toks: list[str] = []
        for m in msgs:
            toks.append(f"<{m.get('role', '')}>")
            toks.extend(str(m.get("content", "")).split())
        return toks

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw) if raw else {}

            if self.path.startswith("/slots/"):
                slot_id = int(self.path.split("/")[2].split("?")[0])
                action = self.path.split("action=")[-1]
                with state_lock:
                    if action == "save":
                        n = len(slot_prefixes.get(slot_id, []))
                        resp = {"id_slot": slot_id, "n_saved": n, "n_written": n * 1024}
                    else:
                        resp = {"id_slot": slot_id, "n_restored": len(slot_prefixes.get(1, [])), "n_read": len(slot_prefixes.get(1, [])) * 1024}
                        slot_prefixes[slot_id] = list(slot_prefixes.get(1, []))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(resp).encode("utf-8"))
                return

            if self.path == "/v1/chat/completions":
                msgs = body.get("messages", [])
                slot_id = int(body.get("id_slot", 0))
                cache_prompt = bool(body.get("cache_prompt", True))
                toks = tokenize_words(msgs)
                with state_lock:
                    best_lcp = 0
                    cache_src = "none"
                    if cache_prompt:
                        cand = slot_prefixes.get(slot_id, [])
                        lcp = 0
                        while lcp < len(cand) and lcp < len(toks) and cand[lcp] == toks[lcp]:
                            lcp += 1
                        if lcp > best_lcp:
                            best_lcp = lcp
                            cache_src = "slot"
                        for rc in ram_cache:
                            rlcp = 0
                            while rlcp < len(rc) and rlcp < len(toks) and rc[rlcp] == toks[rlcp]:
                                rlcp += 1
                            if rlcp > best_lcp:
                                best_lcp = rlcp
                                cache_src = "ram"
                        if slot_id in slot_prefixes and slot_prefixes[slot_id]:
                            ram_cache.append(list(slot_prefixes[slot_id]))
                        slot_prefixes[slot_id] = list(toks)

                prompt_n = max(1, len(toks) - best_lcp)
                # Simulate proportional prefill delay so TTFT reflects cache hits
                time.sleep(0.0004 * prompt_n)

                joined = " ".join(str(m.get("content", "")) for m in msgs)
                if body.get("response_format"):
                    reply = json.dumps({"action": "check_cache", "anchor": "ALPHA-4291", "turn_index": 5})
                elif "COBALT-904" in joined:
                    reply = "COBALT-904"
                elif "ORCHID-108" in joined:
                    reply = "ORCHID-108"
                elif "BETA-7712" in joined:
                    reply = "BETA-7712"
                elif "codename" in str(msgs[-1].get("content", "")).lower():
                    reply = "ALPHA-4291 KESTREL-19"
                else:
                    reply = "ALPHA-4291"

                timings = {
                    "cache_n": best_lcp,
                    "cache_lcp_n": best_lcp,
                    "cache_planned_n": best_lcp,
                    "cache_reprocessed_n": prompt_n,
                    "cache_source": cache_src,
                    "cache_reason": "mock",
                    "cache_slot_ms": 0.2,
                    "cache_ram_save_ms": 0.5 if cache_src == "ram" else 0.0,
                    "cache_ram_load_ms": 0.7 if cache_src == "ram" else 0.0,
                    "cache_checkpoint_restore_ms": 1.1 if best_lcp > 0 and best_lcp < len(toks) else 0.0,
                    "cache_checkpoint_prepare_ms": 0.4,
                    "cache_checkpoint_commit_ms": 0.7,
                    "prompt_n": prompt_n,
                    "prompt_ms": prompt_n * 0.4,
                    "prompt_per_second": 2500.0,
                    "predicted_n": 4,
                    "predicted_ms": 4.0,
                    "predicted_per_second": 1000.0,
                }
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                evt1 = {"choices": [{"delta": {"content": reply}}]}
                evt2 = {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": len(toks), "completion_tokens": 4},
                    "timings": timings,
                }
                self.wfile.write(f"data: {json.dumps(evt1)}\n\n".encode("utf-8"))
                self.wfile.write(f"data: {json.dumps(evt2)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                return

            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        res = run_acceptance_suite(
            f"http://127.0.0.1:{port}",
            "bonsai",
            server_pid=os.getpid(),
            enable_slot_save=True,
            filler_repeats=24,
        )
        print(json.dumps(res["summary"], indent=2))
        assert res["passed"], f"Self-test failed: {res['failures']}"
        assert res["summary"]["peak_rss_mib"] > 0.0, "RSS monitor returned 0"
        print("rw2-bonsai-multiturn-test self-test: PASS")
        return 0
    finally:
        srv.shutdown()
        srv.server_close()


def main() -> int:
    ap = argparse.ArgumentParser(description="RW2 P1-A Bonsai Multi-Turn Acceptance Suite")
    ap.add_argument("--self-test", action="store_true", help="Run offline mock-server acceptance self-test")
    ap.add_argument("--cand-bin", type=Path, default=None, help="Directory containing beehive-server")
    ap.add_argument("--model", type=Path, default=None, help="Path to Bonsai-2 GGUF model")
    ap.add_argument("--url", default=None, help="Attach to already running beehive-server URL (e.g. http://127.0.0.1:18080)")
    ap.add_argument("--port", type=int, default=0, help="Port to bind or attach")
    ap.add_argument("--server-pid", type=int, default=0, help="Optional PID when attaching externally for RSS tracking")
    ap.add_argument("--model-name", default="bonsai")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--n-slots", type=int, default=2)
    ap.add_argument("--cache-ram", type=int, default=1024)
    ap.add_argument("--ctx-checkpoints", type=int, default=32)
    ap.add_argument("--checkpoint-min-step", type=int, default=128)
    ap.add_argument("--kv-args", default="-ctk f16 -ctv f16 -fa on")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--env", action="append", default=[], help="KEY=VAL for beehive-server")
    ap.add_argument("--no-slot-save", action="store_true", help="Skip /slots save/restore file checkpoint step")
    ap.add_argument("--max-tokens", type=int, default=40)
    ap.add_argument("--filler-repeats", type=int, default=36)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    proc: subprocess.Popen[str] | None = None
    slot_dir: Path | None = None
    try:
        if args.url:
            base_url = args.url.rstrip("/")
            server_pid = args.server_pid
        elif args.port > 0 and args.cand_bin is None:
            base_url = f"http://127.0.0.1:{args.port}"
            server_pid = args.server_pid
        else:
            if args.cand_bin is None or args.model is None:
                ap.error("Provide --cand-bin and --model (or --url / --self-test)")
            if not args.model.exists():
                raise FileNotFoundError(f"Model not found: {args.model}")
            server_bin = resolve_bin(args.cand_bin, "beehive-server")
            port = args.port if args.port > 0 else find_free_port()
            base_url = f"http://127.0.0.1:{port}"
            slot_dir = Path(tempfile.mkdtemp(prefix="rw2_slots_"))
            env = os.environ.copy()
            for item in args.env:
                k, v = item.split("=", 1)
                env[k] = v
            if platform.system() == "Linux":
                cur_ld = env.get("LD_LIBRARY_PATH", "")
                env["LD_LIBRARY_PATH"] = f"{args.cand_bin}:{cur_ld}" if cur_ld else str(args.cand_bin)
            cmd = [
                str(server_bin),
                "--host", "127.0.0.1",
                "--port", str(port),
                "-c", str(args.ctx),
                "-np", str(args.n_slots),
                "--cache-ram", str(args.cache_ram),
                "--ctx-checkpoints", str(args.ctx_checkpoints),
                "--checkpoint-min-step", str(args.checkpoint_min_step),
                "--slots",
                "--slot-save-path", str(slot_dir),
                "--beehive-model", f"{args.model_name}={args.model}",
                *args.kv_args.split(),
            ]
            if args.threads > 0:
                cmd.extend(["-t", str(args.threads)])
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            server_pid = proc.pid
            wait_server_health(base_url, timeout_s=180.0)

        report = run_acceptance_suite(
            base_url,
            args.model_name,
            server_pid=server_pid,
            enable_slot_save=not args.no_slot_save,
            max_tokens=args.max_tokens,
            filler_repeats=args.filler_repeats,
        )
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if slot_dir is not None and slot_dir.exists():
            shutil.rmtree(slot_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
