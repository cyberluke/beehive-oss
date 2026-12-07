#!/usr/bin/env python3
"""Reusable Opteron Tournament, 7-Stage Elimination Funnel & Adjudication Harness.

Designed for dual-socket AMD Opteron 6328 (Piledriver / bdver2, 4 NUMA nodes,
8 CUs, 16 cores, perf_event_paranoid=4). Enforces:
  - Exclusive fcntl.flock on /tmp/opteron_bench.lock
  - Pre-run gate (loadavg <= 2.0 / abort > 4.0, foreign CPU <= 1.5 cores,
    k10temp < 60 C, cpu MHz within +-2% of 4020 MHz, per-node free+reclaimable
    RAM check with node0 bottleneck awareness)
  - Alternating A/B/B/A round ordering with warmup discard (N>=3 screen, N>=5 finalists)
  - Robust statistics: median, IQR, MAD, min, max, all raw runs
  - BEEHIVE_TRACE=1 extraction (BarrierPost, ImbalSum, SchedWaitMax, ivcw)
  - /proc/<pid>/numa_maps balance inspection helper
  - Content-addressed SHA-256 fingerprint caching in benches/piledriver-campaign/cache/
  - 7-stage candidate elimination funnel (Compile -> ISA Audit -> Correctness ->
    Short Microbench -> Extended Microbench -> Model Tensor-Shape Bench -> E2E + Quality)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import shlex
import socket
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

try:
    import fcntl  # type: ignore
except ImportError:
    fcntl = None  # Windows fallback for syntax/unit tests

DEFAULT_LOCK_PATH = Path("/tmp/opteron_bench.lock")
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = REPO_ROOT / "benches" / "piledriver-campaign" / "cache"
DEFAULT_RESULTS_DIR = REPO_ROOT / "benches" / "piledriver-campaign" / "results"
ISA_AUDITOR = Path(__file__).resolve().parent / "audit-bdver2-isa.py"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    if not path.exists() or not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def git_head_sha(repo: Path = REPO_ROOT) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


@contextmanager
def exclusive_bench_lock(lock_path: Path, agent: str, candidate_id: str, timeout_sec: float = 0.0) -> Iterator[None]:
    if fcntl is None:
        # Windows host: only allow dry-run or local self-tests without Linux flock
        yield
        return

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o664)
    start = time.monotonic()
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if timeout_sec > 0 and (time.monotonic() - start) < timeout_sec:
                    time.sleep(1.0)
                    continue
                holder = ""
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    holder = os.read(fd, 4096).decode("utf-8", errors="replace").strip()
                except Exception:
                    pass
                raise RuntimeError(
                    f"Exclusive benchmark lock held at {lock_path}. Holder: {holder or '<unknown>'}"
                )

        meta = {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "agent": agent,
            "candidate_id": candidate_id,
            "git_sha": git_head_sha(),
            "acquired_utc": utc_now_iso(),
        }
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, (json.dumps(meta, indent=2) + "\n").encode("utf-8"))
        os.fsync(fd)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def read_cpuinfo_mhz() -> list[float]:
    p = Path("/proc/cpuinfo")
    if not p.exists():
        return []
    freqs: list[float] = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.lower().startswith("cpu mhz"):
            _, val = line.split(":", 1)
            freqs.append(float(val.strip()))
    return freqs


def read_k10temp_celsius() -> list[dict[str, Any]]:
    temps: list[dict[str, Any]] = []
    hwmon_root = Path("/sys/class/hwmon")
    if hwmon_root.exists():
        for hdir in sorted(hwmon_root.iterdir()):
            name_file = hdir / "name"
            if not name_file.exists():
                continue
            name = name_file.read_text(encoding="utf-8", errors="replace").strip()
            if name in ("k10temp", "fam15h_power"):
                for tf in sorted(hdir.glob("temp*_input")):
                    try:
                        c = float(tf.read_text().strip()) / 1000.0
                        temps.append({"sensor": name, "input": tf.name, "celsius": c})
                    except Exception:
                        pass
    if not temps:
        try:
            out = subprocess.check_output(["sensors"], stderr=subprocess.DEVNULL, text=True)
            cur_adapter = ""
            for line in out.splitlines():
                if line and not line.startswith(" ") and ":" not in line:
                    cur_adapter = line.strip()
                elif "k10temp" in cur_adapter and "temp1:" in line:
                    m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*°?C", line)
                    if m:
                        temps.append({"sensor": cur_adapter, "input": "temp1", "celsius": float(m.group(1))})
        except Exception:
            pass
    return temps


def read_numa_meminfo() -> dict[str, Any]:
    nodes: dict[str, dict[str, float]] = {}
    node_root = Path("/sys/devices/system/node")
    if node_root.exists():
        for ndir in sorted(node_root.glob("node[0-9]*")):
            mi = ndir / "meminfo"
            if not mi.exists():
                continue
            parsed: dict[str, float] = {}
            for line in mi.read_text(encoding="utf-8", errors="replace").splitlines():
                m = re.search(r"Node\s+\d+\s+([A-Za-z0-9_()]+):\s+(\d+)\s+kB", line)
                if m:
                    parsed[m.group(1)] = float(m.group(2)) / 1024.0
            free_mb = parsed.get("MemFree", 0.0)
            reclaim_mb = (
                parsed.get("Inactive(file)", 0.0)
                + parsed.get("KReclaimable", parsed.get("SReclaimable", 0.0))
            )
            nodes[ndir.name] = {
                "total_mb": round(parsed.get("MemTotal", 0.0), 1),
                "free_mb": round(free_mb, 1),
                "free_plus_reclaimable_mb": round(free_mb + reclaim_mb, 1),
            }

    global_mem: dict[str, float] = {}
    pmi = Path("/proc/meminfo")
    if pmi.exists():
        for line in pmi.read_text(encoding="utf-8", errors="replace").splitlines():
            for key in ("MemTotal", "MemFree", "MemAvailable", "SwapTotal", "SwapFree"):
                if line.startswith(key + ":"):
                    val_kb = float(line.split(":", 1)[1].strip().split()[0])
                    global_mem[key] = round(val_kb / 1024.0, 1)
    return {"global_mb": global_mem, "nodes": nodes}


def read_foreign_cpu_cores(exclude_pids: set[int] | None = None) -> float:
    exclude = exclude_pids or {os.getpid()}
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid=,pcpu="],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        total_pct = 0.0
        for line in out.splitlines():
            parts = line.split()
            if len(parts) != 2:
                continue
            pid = int(parts[0])
            if pid in exclude:
                continue
            total_pct += float(parts[1])
        return total_pct / 100.0
    except Exception:
        return 0.0


def measure_active_cpu_mhz(spin_ms: float = 20.0) -> list[float]:
    """Run a brief busy spin to wake idle P0-base cores (3680->4020 MHz) before reading /proc/cpuinfo."""
    end = time.monotonic() + (spin_ms / 1000.0)
    x = 1.000001
    while time.monotonic() < end:
        x = (x * 1.0000001) + 0.0000001
    if x < 0.0:
        raise AssertionError("unreachable")
    return read_cpuinfo_mhz()


def check_environment_gate(
    max_load_warn: float = 2.0,
    max_load_abort: float = 4.0,
    max_foreign_cores: float = 1.5,
    max_temp_c: float = 60.0,
    min_idle_mhz: float = 3600.0,
    max_boost_mhz: float = 4100.0,
    throttle_mhz: float = 3500.0,
    probe_active_mhz: bool = False,
    min_node_free_mb: float = 1024.0,
    min_total_avail_mb: float = 4096.0,
    wait_load_sec: float = 0.0,
) -> dict[str, Any]:
    if platform.system() != "Linux":
        return {
            "passed": True,
            "platform": platform.system(),
            "note": "Non-Linux host; Linux sysfs/proc gates bypassed.",
        }

    deadline = time.monotonic() + wait_load_sec
    while True:
        load1, load5, load15 = os.getloadavg()
        foreign_cores = read_foreign_cpu_cores()
        if load1 <= max_load_warn and foreign_cores <= max_foreign_cores:
            break
        if load1 > max_load_abort or time.monotonic() >= deadline:
            break
        time.sleep(2.0)

    freqs = read_cpuinfo_mhz()
    active_freqs = measure_active_cpu_mhz(20.0) if (probe_active_mhz and freqs) else []
    temps = read_k10temp_celsius()
    mem = read_numa_meminfo()

    failures: list[str] = []
    warnings: list[str] = []

    if load1 > max_load_abort:
        failures.append(f"loadavg1={load1:.2f} > abort threshold {max_load_abort:.2f}")
    elif load1 > max_load_warn:
        warnings.append(f"loadavg1={load1:.2f} > target {max_load_warn:.2f} (<= {max_load_abort:.2f})")

    if foreign_cores > max_foreign_cores:
        failures.append(f"foreign_cpu={foreign_cores:.2f} cores > {max_foreign_cores:.2f}")

    if temps:
        max_seen_temp = max(t["celsius"] for t in temps)
        if max_seen_temp >= max_temp_c:
            failures.append(f"k10temp={max_seen_temp:.1f}C >= {max_temp_c:.1f}C")

    if freqs:
        throttled = [f for f in freqs if f < throttle_mhz]
        if throttled:
            failures.append(
                f"thermal/power throttling detected: {len(throttled)}/{len(freqs)} cores < {throttle_mhz:.0f} MHz "
                f"(min={min(freqs):.1f} MHz)"
            )
        else:
            out_of_range = [f for f in freqs if f < min_idle_mhz or f > max_boost_mhz]
            if out_of_range:
                failures.append(
                    f"{len(out_of_range)}/{len(freqs)} cores outside idle/boost range "
                    f"[{min_idle_mhz:.0f}, {max_boost_mhz:.0f}] MHz "
                    f"(min={min(freqs):.1f}, max={max(freqs):.1f})"
                )
        if active_freqs:
            if max(active_freqs) < 3900.0:
                warnings.append(
                    f"active 20ms spin peak {max(active_freqs):.1f} MHz did not reach 4.02 GHz boost"
                )

    avail_mb = mem.get("global_mb", {}).get("MemAvailable", 0.0)
    if avail_mb and avail_mb < min_total_avail_mb:
        failures.append(f"MemAvailable={avail_mb:.1f} MiB < {min_total_avail_mb:.1f} MiB")

    for node_name, info in mem.get("nodes", {}).items():
        if info["free_plus_reclaimable_mb"] < min_node_free_mb:
            failures.append(
                f"{node_name} free+reclaimable={info['free_plus_reclaimable_mb']:.1f} MiB < {min_node_free_mb:.1f} MiB "
                f"(raw_free={info['free_mb']:.1f} MiB)"
            )

    return {
        "passed": len(failures) == 0,
        "timestamp_utc": utc_now_iso(),
        "loadavg": [load1, load5, load15],
        "foreign_cpu_cores": round(foreign_cores, 3),
        "cpu_mhz_min": round(min(freqs), 2) if freqs else None,
        "cpu_mhz_max": round(max(freqs), 2) if freqs else None,
        "cpu_mhz_all": [round(f, 2) for f in freqs],
        "cpu_mhz_active_max": round(max(active_freqs), 2) if active_freqs else None,
        "temps": temps,
        "memory": mem,
        "warnings": warnings,
        "failures": failures,
    }


def summarize_samples(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "raw": []}
    s = sorted(values)
    n = len(s)
    med = statistics.median(s)
    if n >= 4:
        qs = statistics.quantiles(s, n=4, method="inclusive")
        q25, q75 = qs[0], qs[2]
        iqr = q75 - q25
    else:
        q25 = s[0]
        q75 = s[-1]
        iqr = q75 - q25
    mad = statistics.median([abs(x - med) for x in s])
    mean = statistics.mean(s)
    stdev = statistics.stdev(s) if n >= 2 else 0.0
    return {
        "n": n,
        "median": med,
        "iqr": iqr,
        "q25": q25,
        "q75": q75,
        "mad": mad,
        "min": s[0],
        "max": s[-1],
        "mean": mean,
        "stdev": stdev,
        "raw": list(values),
    }


TRACE_RE = re.compile(
    r"TRACE\[(?P<kind>DEC|PP )\s+nth=(?P<nth>\d+)\s+nodes=(?P<nodes>\d+)\s+ops=(?P<ops>\d+)\]:\s*"
    r"wall=(?P<wall>[\d.]+)ms\s*\|\s*Q4_K\(\d+\)=(?P<q4k>[\d.]+)ms\s*\|\s*"
    r"Q6_K_layer\(\d+\)=(?P<q6kl>[\d.]+)ms\s*\|\s*Q6_K_lmhead\(\d+\)=(?P<q6kh>[\d.]+)ms\s*\|"
    r".*?FA/SM=(?P<fasm>[\d.]+)ms\s*\|"
    r".*?BarrierPost\((?P<gbar>\d+)\+loc(?P<lbar>\d+)\)=(?P<barms>[\d.]+)ms\s*\|\s*"
    r"ImbalSum=(?P<imbal>[\d.]+)ms\s*\|"
    r".*?SchedWaitMax=(?P<wait>[\d.]+)ms\s+vcw=(?P<vcw>\d+)\s+ivcw=(?P<ivcw>\d+)"
)


def parse_beehive_trace(stderr_text: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in stderr_text.splitlines():
        m = TRACE_RE.search(line)
        if not m:
            continue
        records.append({
            "kind": m.group("kind").strip(),
            "nth": int(m.group("nth")),
            "ops": int(m.group("ops")),
            "wall_ms": float(m.group("wall")),
            "q4k_ms": float(m.group("q4k")),
            "q6k_layer_ms": float(m.group("q6kl")),
            "q6k_lmhead_ms": float(m.group("q6kh")),
            "fa_sm_ms": float(m.group("fasm")),
            "global_barriers": int(m.group("gbar")),
            "local_barriers": int(m.group("lbar")),
            "barrier_post_ms": float(m.group("barms")),
            "imbal_sum_ms": float(m.group("imbal")),
            "sched_wait_max_ms": float(m.group("wait")),
            "vcw": int(m.group("vcw")),
            "ivcw": int(m.group("ivcw")),
        })
    return records


def summarize_numa_maps(pid: int) -> dict[str, dict[str, int]]:
    p = Path(f"/proc/{pid}/numa_maps")
    if not p.exists():
        return {}
    per_node: dict[str, int] = {}
    anon_pages = 0
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if "anon=" in line:
            am = re.search(r"anon=(\d+)", line)
            if am:
                anon_pages += int(am.group(1))
        for nm in re.finditer(r"N(\d+)=(\d+)", line):
            node_key = f"node{nm.group(1)}"
            per_node[node_key] = per_node.get(node_key, 0) + int(nm.group(2))
    return {"pages_by_node": per_node, "anon_pages": {"total": anon_pages}}


def build_alternating_schedule(rounds: int, mode: str = "abba", seed: int = 42) -> list[list[str]]:
    if mode == "abba":
        # Strictly balanced A/B/B/A per pair of slots
        return [["A", "B"] if (r % 2 == 0) else ["B", "A"] for r in range(rounds)]
    rng = random.Random(seed)
    sched = []
    for _ in range(rounds):
        pair = ["A", "B"]
        rng.shuffle(pair)
        sched.append(pair)
    return sched


def compute_fingerprint(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:24]


def load_cached_result(cache_dir: Path, fp: str) -> dict[str, Any] | None:
    p = cache_dir / f"{fp}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def save_cached_result(cache_dir: Path, fp: str, data: dict[str, Any]) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / f"{fp}.json"
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return p


def parse_metric_from_output(stdout_text: str, metric_mode: str) -> dict[str, float]:
    """Extract numeric metrics from llama-bench JSON, numa-matrix JSON, or key=val lines."""
    txt = stdout_text.strip()
    if not txt:
        return {}
    # Try JSON array (llama-bench -o json) or JSON object (numa-matrix --json)
    try:
        obj = json.loads(txt)
        out: dict[str, float] = {}
        if isinstance(obj, list):
            for row in obj:
                if not isinstance(row, dict):
                    continue
                if int(row.get("n_prompt", 0)) > 0 and int(row.get("n_gen", 0)) == 0:
                    out["pp_ts"] = float(row["avg_ts"])
                elif int(row.get("n_gen", 0)) > 0 and int(row.get("n_prompt", 0)) == 0:
                    out["tg_ts"] = float(row["avg_ts"])
                elif "avg_ts" in row:
                    out[f"p{row.get('n_prompt', 0)}_g{row.get('n_gen', 0)}_ts"] = float(row["avg_ts"])
            if metric_mode in out:
                out["primary"] = out[metric_mode]
            elif "tg_ts" in out:
                out["primary"] = out["tg_ts"]
            elif out:
                out["primary"] = next(iter(out.values()))
            return out
        if isinstance(obj, dict):
            if "cases" in obj and isinstance(obj["cases"], list):
                for c in obj["cases"]:
                    if isinstance(c, dict) and "name" in c and "median_gib_s" in c:
                        out[c["name"]] = float(c["median_gib_s"])
                if metric_mode in out:
                    out["primary"] = out[metric_mode]
                elif out:
                    vals = list(out.values())
                    out["primary"] = math.exp(sum(math.log(max(v, 1e-12)) for v in vals) / len(vals))
                return out
            if metric_mode in obj:
                return {"primary": float(obj[metric_mode])}
    except json.JSONDecodeError:
        pass

    # Fallback regex: "metric_name=123.45" or "123.45 tok/s"
    m = re.search(rf"{re.escape(metric_mode)}\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", txt)
    if m:
        return {"primary": float(m.group(1))}
    return {}


def run_single_arm(
    cmd: list[str],
    env_overrides: dict[str, str],
    cwd: Path | None,
    capture_trace: bool,
    metric_mode: str,
) -> dict[str, Any]:
    env = os.environ.copy()
    env.update(env_overrides)
    if capture_trace:
        env["BEEHIVE_TRACE"] = "1"
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    wall_s = time.monotonic() - t0
    metrics = parse_metric_from_output(proc.stdout, metric_mode) if proc.returncode == 0 else {}
    trace = parse_beehive_trace(proc.stderr) if capture_trace else []
    return {
        "returncode": proc.returncode,
        "wall_s": round(wall_s, 4),
        "metrics": metrics,
        "trace_count": len(trace),
        "trace_last": trace[-1] if trace else None,
        "stderr_tail": proc.stderr.splitlines()[-10:] if proc.returncode != 0 else [],
    }


def run_ab_tournament(
    arm_a_cmd: list[str],
    arm_b_cmd: list[str],
    arm_a_env: dict[str, str],
    arm_b_env: dict[str, str],
    rounds: int,
    warmup: int,
    schedule_mode: str,
    metric_mode: str,
    higher_is_better: bool,
    capture_trace: bool,
    cwd: Path | None,
    env_gate_kwargs: dict[str, Any],
    skip_env_gate: bool,
) -> dict[str, Any]:
    gate_pre = (
        {"passed": True, "skipped": True}
        if skip_env_gate
        else check_environment_gate(**env_gate_kwargs)
    )
    if not gate_pre["passed"]:
        raise RuntimeError(f"Pre-run environment gate failed: {gate_pre['failures']}")

    for w in range(warmup):
        run_single_arm(arm_a_cmd, arm_a_env, cwd, False, metric_mode)
        run_single_arm(arm_b_cmd, arm_b_env, cwd, False, metric_mode)

    schedule = build_alternating_schedule(rounds, mode=schedule_mode)
    raw_runs: list[dict[str, Any]] = []
    vals_a: list[float] = []
    vals_b: list[float] = []

    for r_idx, order in enumerate(schedule, start=1):
        for arm in order:
            cmd = arm_a_cmd if arm == "A" else arm_b_cmd
            env_ov = arm_a_env if arm == "A" else arm_b_env
            res = run_single_arm(cmd, env_ov, cwd, capture_trace, metric_mode)
            if res["returncode"] != 0 or "primary" not in res["metrics"]:
                raise RuntimeError(
                    f"Arm {arm} failed at round {r_idx}: rc={res['returncode']} "
                    f"metrics={res['metrics']} stderr={res['stderr_tail']}"
                )
            val = res["metrics"]["primary"]
            if arm == "A":
                vals_a.append(val)
            else:
                vals_b.append(val)
            raw_runs.append({"round": r_idx, "arm": arm, **res})

    gate_post = (
        {"passed": True, "skipped": True}
        if skip_env_gate
        else check_environment_gate(**env_gate_kwargs)
    )

    stat_a = summarize_samples(vals_a)
    stat_b = summarize_samples(vals_b)
    med_a = stat_a["median"]
    med_b = stat_b["median"]
    speedup = (med_b / med_a) if higher_is_better else (med_a / med_b)
    paired_ratios = [
        (b / a if higher_is_better else a / b)
        for a, b in zip(vals_a, vals_b)
    ]

    return {
        "timestamp_utc": utc_now_iso(),
        "rounds": rounds,
        "warmup": warmup,
        "schedule_mode": schedule_mode,
        "schedule": schedule,
        "metric": metric_mode,
        "higher_is_better": higher_is_better,
        "gate_pre": gate_pre,
        "gate_post": gate_post,
        "arm_a": stat_a,
        "arm_b": stat_b,
        "speedup_b_over_a": speedup,
        "paired_round_ratios": summarize_samples(paired_ratios),
        "raw_runs": raw_runs,
    }


def check_quality_gates(
    kld_mean: float | None = None,
    top1_agree: float | None = None,
    wklg_cosine: float | None = None,
    lossy_kv_mode: bool = False,
) -> dict[str, Any]:
    kld_limit = 0.025 if lossy_kv_mode else 0.001
    top1_limit = 0.990 if lossy_kv_mode else 0.995
    cosine_limit = 0.995 if lossy_kv_mode else 0.9999

    checks: list[dict[str, Any]] = []
    passed = True
    if kld_mean is not None:
        ok = kld_mean <= kld_limit
        passed &= ok
        checks.append({"metric": "kld_mean", "value": kld_mean, "limit": f"<= {kld_limit}", "passed": ok})
    if top1_agree is not None:
        ok = top1_agree >= top1_limit
        passed &= ok
        checks.append({"metric": "top1_agree", "value": top1_agree, "limit": f">= {top1_limit}", "passed": ok})
    if wklg_cosine is not None:
        ok = wklg_cosine >= cosine_limit
        passed &= ok
        checks.append({"metric": "wklg_cosine", "value": wklg_cosine, "limit": f">= {cosine_limit}", "passed": ok})
    return {"passed": passed, "lossy_kv_mode": lossy_kv_mode, "checks": checks}


def run_funnel_stage(stage: int, cfg: dict[str, Any], workdir: Path) -> dict[str, Any]:
    """Execute one stage (1..7) of the Candidate Elimination Funnel."""
    if stage == 1:
        cmd = shlex.split(cfg["compile_cmd"])
        proc = subprocess.run(cmd, cwd=str(workdir), capture_output=True, text=True)
        return {
            "stage": 1,
            "name": "compile",
            "passed": proc.returncode == 0,
            "returncode": proc.returncode,
            "stderr_tail": proc.stderr.splitlines()[-20:],
        }

    if stage == 2:
        targets = cfg.get("isa_targets", [])
        if not targets:
            return {"stage": 2, "name": "isa_audit", "passed": False, "error": "No isa_targets configured"}
        cmd = [sys.executable, str(ISA_AUDITOR), "--require-xop", "--json", *targets]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        report = json.loads(proc.stdout) if proc.stdout.strip() else {"passed": False, "stderr": proc.stderr}
        return {"stage": 2, "name": "isa_audit", "passed": proc.returncode == 0, "report": report}

    if stage == 3:
        tests = cfg.get("correctness_cmds", [])
        results = []
        all_ok = True
        for tcmd_str in tests:
            tcmd = shlex.split(tcmd_str)
            p = subprocess.run(tcmd, cwd=str(workdir), capture_output=True, text=True)
            ok = p.returncode == 0
            all_ok &= ok
            results.append({
                "cmd": tcmd_str,
                "passed": ok,
                "returncode": p.returncode,
                "stdout_tail": p.stdout.splitlines()[-10:],
                "stderr_tail": p.stderr.splitlines()[-10:],
            })
        return {"stage": 3, "name": "correctness", "passed": all_ok, "tests": results}

    if stage in (4, 5, 6, 7):
        key = f"stage{stage}"
        scfg = cfg.get(key)
        if not scfg:
            return {"stage": stage, "name": key, "passed": False, "error": f"Missing '{key}' in funnel config"}
        rounds = int(scfg.get("rounds", 3 if stage == 4 else 5))
        res = run_ab_tournament(
            arm_a_cmd=shlex.split(scfg["arm_a_cmd"]),
            arm_b_cmd=shlex.split(scfg["arm_b_cmd"]),
            arm_a_env=scfg.get("arm_a_env", {}),
            arm_b_env=scfg.get("arm_b_env", {}),
            rounds=rounds,
            warmup=int(scfg.get("warmup", 1)),
            schedule_mode=scfg.get("schedule", "abba"),
            metric_mode=scfg.get("metric", "tg_ts"),
            higher_is_better=bool(scfg.get("higher_is_better", True)),
            capture_trace=bool(scfg.get("trace", stage >= 6)),
            cwd=workdir,
            env_gate_kwargs=cfg.get("env_gate", {}),
            skip_env_gate=bool(cfg.get("skip_env_gate", False)),
        )
        min_speedup = float(scfg.get("min_speedup", 1.0))
        passed = res["speedup_b_over_a"] >= min_speedup
        quality_res = None
        if stage == 7 and scfg.get("quality_cmd"):
            qproc = subprocess.run(
                shlex.split(scfg["quality_cmd"]),
                cwd=str(workdir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            quality_res = {
                "cmd": scfg["quality_cmd"],
                "passed": qproc.returncode == 0,
                "returncode": qproc.returncode,
                "stdout_tail": qproc.stdout.splitlines()[-25:],
                "stderr_tail": qproc.stderr.splitlines()[-15:],
            }
            passed = passed and quality_res["passed"]
        out_stage: dict[str, Any] = {"stage": stage, "name": key, "passed": passed, "min_speedup": min_speedup, "tournament": res}
        if quality_res is not None:
            out_stage["quality_gate"] = quality_res
        return out_stage

    raise ValueError(f"Unsupported stage: {stage}")


def format_markdown_summary(report: dict[str, Any]) -> str:
    lines = [
        f"# Opteron Adjudication Summary ({report.get('timestamp_utc', utc_now_iso())})",
        "",
        f"- **Candidate**: `{report.get('candidate_id', 'ab-run')}`",
        f"- **Git SHA**: `{report.get('git_sha', git_head_sha())}`",
        f"- **Metric**: `{report.get('metric', '')}` (`higher_is_better={report.get('higher_is_better', True)}`)",
        f"- **Rounds**: {report.get('rounds', 0)} (warmup={report.get('warmup', 0)}, order={report.get('schedule_mode', 'abba')})",
        "",
        "| Arm | N | Median | IQR | MAD | Min | Max | Mean |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in (("A (Baseline)", "arm_a"), ("B (Candidate)", "arm_b")):
        s = report[key]
        lines.append(
            f"| {label} | {s['n']} | {s['median']:.4f} | {s['iqr']:.4f} | {s['mad']:.4f} | "
            f"{s['min']:.4f} | {s['max']:.4f} | {s['mean']:.4f} |"
        )
    lines.extend([
        "",
        f"- **Median Speedup (B vs A)**: **{report['speedup_b_over_a']:.4f}x**",
        f"- **Raw A**: {report['arm_a']['raw']}",
        f"- **Raw B**: {report['arm_b']['raw']}",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Opteron Tournament & 7-Stage Adjudication Harness")
    sub = ap.add_subparsers(dest="subcmd", required=True)

    p_gate = sub.add_parser("env-gate", help="Run read-only pre-run Opteron environment gate")
    p_gate.add_argument("--min-idle-mhz", type=float, default=3600.0)
    p_gate.add_argument("--max-boost-mhz", type=float, default=4100.0)
    p_gate.add_argument("--throttle-mhz", type=float, default=3500.0)
    p_gate.add_argument("--probe-active-mhz", action="store_true")
    p_gate.add_argument("--min-node-free-mb", type=float, default=1024.0)
    p_gate.add_argument("--json", action="store_true")

    p_ab = sub.add_parser("ab", help="Run alternating A/B tournament between two commands")
    p_ab.add_argument("--candidate-id", required=True)
    p_ab.add_argument("--agent", default="agent-h")
    p_ab.add_argument("--arm-a", required=True, help="Baseline command string")
    p_ab.add_argument("--arm-b", required=True, help="Candidate command string")
    p_ab.add_argument("--env-a", action="append", default=[], help="KEY=VAL for arm A")
    p_ab.add_argument("--env-b", action="append", default=[], help="KEY=VAL for arm B")
    p_ab.add_argument("--rounds", type=int, default=5)
    p_ab.add_argument("--warmup", type=int, default=1)
    p_ab.add_argument("--schedule", choices=["abba", "random"], default="abba")
    p_ab.add_argument("--metric", default="tg_ts")
    p_ab.add_argument("--lower-is-better", action="store_true")
    p_ab.add_argument("--trace", action="store_true")
    p_ab.add_argument("--lock-path", type=Path, default=DEFAULT_LOCK_PATH)
    p_ab.add_argument("--lock-timeout", type=float, default=0.0)
    p_ab.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p_ab.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    p_ab.add_argument("--no-cache", action="store_true")
    p_ab.add_argument("--skip-env-gate", action="store_true")

    p_fun = sub.add_parser("funnel", help="Run 7-stage candidate elimination funnel from JSON config")
    p_fun.add_argument("--config", type=Path, required=True)
    p_fun.add_argument("--start-stage", type=int, default=1)
    p_fun.add_argument("--end-stage", type=int, default=7)
    p_fun.add_argument("--agent", default="agent-h")
    p_fun.add_argument("--lock-path", type=Path, default=DEFAULT_LOCK_PATH)
    p_fun.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p_fun.add_argument("--no-cache", action="store_true")

    args = ap.parse_args()

    if args.subcmd == "env-gate":
        res = check_environment_gate(
            min_idle_mhz=args.min_idle_mhz,
            max_boost_mhz=args.max_boost_mhz,
            throttle_mhz=args.throttle_mhz,
            probe_active_mhz=args.probe_active_mhz,
            min_node_free_mb=args.min_node_free_mb,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    if args.subcmd == "ab":
        if args.rounds < 3:
            print("ERROR: --rounds must be >= 3 (>=5 for finalists)", file=sys.stderr)
            return 2
        env_a = dict(item.split("=", 1) for item in args.env_a)
        env_b = dict(item.split("=", 1) for item in args.env_b)
        fp = compute_fingerprint({
            "git_sha": git_head_sha(),
            "candidate_id": args.candidate_id,
            "arm_a": args.arm_a,
            "arm_b": args.arm_b,
            "env_a": env_a,
            "env_b": env_b,
            "rounds": args.rounds,
            "warmup": args.warmup,
            "metric": args.metric,
        })
        if not args.no_cache:
            cached = load_cached_result(args.cache_dir, fp)
            if cached is not None:
                print(json.dumps({"cache_hit": True, "fingerprint": fp, **cached}, indent=2))
                return 0

        with exclusive_bench_lock(args.lock_path, args.agent, args.candidate_id, args.lock_timeout):
            res = run_ab_tournament(
                arm_a_cmd=shlex.split(args.arm_a),
                arm_b_cmd=shlex.split(args.arm_b),
                arm_a_env=env_a,
                arm_b_env=env_b,
                rounds=args.rounds,
                warmup=args.warmup,
                schedule_mode=args.schedule,
                metric_mode=args.metric,
                higher_is_better=not args.lower_is_better,
                capture_trace=args.trace,
                cwd=REPO_ROOT,
                env_gate_kwargs={},
                skip_env_gate=args.skip_env_gate,
            )

        res["candidate_id"] = args.candidate_id
        res["git_sha"] = git_head_sha()
        res["fingerprint"] = fp
        if not args.no_cache:
            save_cached_result(args.cache_dir, fp, res)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        (args.out_dir / f"{stamp}-{args.candidate_id}.json").write_text(
            json.dumps(res, indent=2) + "\n", encoding="utf-8"
        )
        md = format_markdown_summary(res)
        (args.out_dir / f"{stamp}-{args.candidate_id}.md").write_text(md, encoding="utf-8")
        print(md)
        return 0

    if args.subcmd == "funnel":
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        cand_id = cfg["candidate_id"]
        fp = compute_fingerprint({
            "git_sha": git_head_sha(),
            "compiler_id": cfg.get("compiler_id", ""),
            "flags": cfg.get("flags", ""),
            "candidate_id": cand_id,
            "config": cfg,
            "stages": [args.start_stage, args.end_stage],
        })
        if not args.no_cache:
            cached = load_cached_result(args.cache_dir, fp)
            if cached is not None:
                print(json.dumps({"cache_hit": True, "fingerprint": fp, **cached}, indent=2))
                return 0 if cached.get("passed") else 1

        stage_results = []
        overall_ok = True
        with exclusive_bench_lock(args.lock_path, args.agent, cand_id):
            for st in range(args.start_stage, args.end_stage + 1):
                st_res = run_funnel_stage(st, cfg, REPO_ROOT)
                stage_results.append(st_res)
                if not st_res["passed"]:
                    overall_ok = False
                    break

        out = {
            "candidate_id": cand_id,
            "git_sha": git_head_sha(),
            "fingerprint": fp,
            "timestamp_utc": utc_now_iso(),
            "passed": overall_ok,
            "stages": stage_results,
        }
        if not args.no_cache:
            save_cached_result(args.cache_dir, fp, out)
        print(json.dumps(out, indent=2))
        return 0 if overall_ok else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
