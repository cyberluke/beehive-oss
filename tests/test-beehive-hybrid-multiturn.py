#!/usr/bin/env python3
"""End-to-end regression test for persistent hybrid/recurrent state in beehive-server.

Builds a tiny synthetic Qwen3.5 (hybrid Gated DeltaNet + full attention) GGUF
using the real Qwen3.5 vocabulary and Qwen3.5-4B.jinja chat template, then
exercises beehive-server in both --beehive-model mode and standalone mode across:
  1. Multi-turn prefix reuse (enable_thinking=False and True)
  2. Edited history divergence rollback
  3. Tool-call multi-turn reuse
  4. Identical prompt re-send ([TAG_PROMPT_LOGITS])
  5. Concurrent slots & strict session isolation (-np 2, kv_unified, cache_ram)
  6. Bounded checkpoint retention (--ctx-checkpoints 3 across 7 turns)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))

import gguf  # noqa: E402


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def add_reader_kv(writer: gguf.GGUFWriter, field: gguf.ReaderField) -> None:
    key = field.name
    vtype = field.types[0]
    if vtype == gguf.GGUFValueType.ARRAY:
        if len(field.types) < 2 or not field.data:
            writer.add_array(key, [])
            return
        sub_type = field.types[1]
        if sub_type == gguf.GGUFValueType.STRING:
            vals = [bytes(field.parts[idx]).decode("utf-8") for idx in field.data]
            writer.add_array(key, vals)
        else:
            vals = [field.parts[idx][0].item() for idx in field.data]
            writer.add_array(key, vals)
        return

    raw = field.parts[field.data[0]]
    if vtype == gguf.GGUFValueType.STRING:
        writer.add_string(key, bytes(raw).decode("utf-8"))
    elif vtype == gguf.GGUFValueType.BOOL:
        writer.add_bool(key, bool(raw[0]))
    elif vtype == gguf.GGUFValueType.UINT8:
        writer.add_uint8(key, int(raw[0]))
    elif vtype == gguf.GGUFValueType.INT8:
        writer.add_int8(key, int(raw[0]))
    elif vtype == gguf.GGUFValueType.UINT16:
        writer.add_uint16(key, int(raw[0]))
    elif vtype == gguf.GGUFValueType.INT16:
        writer.add_int16(key, int(raw[0]))
    elif vtype == gguf.GGUFValueType.UINT32:
        writer.add_uint32(key, int(raw[0]))
    elif vtype == gguf.GGUFValueType.INT32:
        writer.add_int32(key, int(raw[0]))
    elif vtype == gguf.GGUFValueType.FLOAT32:
        writer.add_float32(key, float(raw[0]))
    elif vtype == gguf.GGUFValueType.UINT64:
        writer.add_uint64(key, int(raw[0]))
    elif vtype == gguf.GGUFValueType.INT64:
        writer.add_int64(key, int(raw[0]))
    elif vtype == gguf.GGUFValueType.FLOAT64:
        writer.add_float64(key, float(raw[0]))
    else:
        raise RuntimeError(f"Unsupported GGUFValueType {vtype} for key {key}")


def build_qwen35_synth_gguf(arch_test: Path, out_dir: Path, arch: str = "qwen35") -> Path:
    synth_dir = out_dir / "arch_out"
    synth_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(arch_test), "-a", f"^{arch}$", "-o", str(synth_dir)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base_path = synth_dir / f"{arch}-dense.gguf"
    vocab_path = ROOT / "models" / "ggml-vocab-qwen35.gguf"
    tmpl_path = ROOT / "models" / "templates" / "Qwen3.5-4B.jinja"
    out_path = out_dir / f"{arch}-bonsai-synth.gguf"

    base_reader = gguf.GGUFReader(base_path, "r")
    vocab_reader = gguf.GGUFReader(vocab_path, "r")
    writer = gguf.GGUFWriter(out_path, arch)
    try:
        tok_list = vocab_reader.fields["tokenizer.ggml.tokens"]
        n_vocab_real = len(tok_list.data)

        skip_prefixes = ("GGUF.", "general.architecture", "tokenizer.")
        for name, field in base_reader.fields.items():
            if any(name.startswith(p) for p in skip_prefixes):
                continue
            if name == f"{arch}.vocab_size":
                writer.add_uint32(name, n_vocab_real)
                continue
            if name == f"{arch}.context_length":
                writer.add_uint32(name, 4096)
                continue
            add_reader_kv(writer, field)

        for name, field in vocab_reader.fields.items():
            if name.startswith("tokenizer.") and name != "tokenizer.chat_template":
                add_reader_kv(writer, field)

        writer.add_string("tokenizer.chat_template", tmpl_path.read_text(encoding="utf-8"))

        rng = np.random.default_rng(12345)
        for tensor in base_reader.tensors:
            arr = np.array(tensor.data, copy=True)
            if tensor.name in ("token_embd.weight", "output.weight"):
                old_vocab, n_embd = arr.shape
                if n_vocab_real > old_vocab:
                    extra = rng.normal(0.0, 0.1, size=(n_vocab_real - old_vocab, n_embd)).astype(np.float32)
                    full = np.concatenate([arr.astype(np.float32), extra], axis=0)
                else:
                    full = arr[:n_vocab_real, :].astype(np.float32)
                writer.add_tensor(tensor.name, full.astype(np.float16), raw_dtype=gguf.GGMLQuantizationType.F16)
            else:
                writer.add_tensor(tensor.name, arr, raw_dtype=tensor.tensor_type)

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
        del base_reader
        del vocab_reader
    return out_path


class ServerHandle:
    def __init__(self, cmd: list[str], port: int, log_path: Path):
        self.cmd = cmd
        self.port = port
        self.log_path = log_path
        self.proc: subprocess.Popen[str] | None = None
        self.log_fh = None

    def __enter__(self) -> "ServerHandle":
        self.log_fh = self.log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            self.cmd,
            cwd=str(self.log_path.parent),
            stdout=self.log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self.log_fh.flush()
                raise RuntimeError(
                    f"Server exited early ({self.proc.returncode}):\n{self.log_path.read_text(encoding='utf-8', errors='replace')[-4000:]}"
                )
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2.0) as r:
                    if r.status == 200:
                        data = json.loads(r.read())
                        if data.get("status") == "ok":
                            return self
            except Exception:
                time.sleep(0.25)
        raise RuntimeError("Timed out waiting for server /health")

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
        if self.log_fh is not None:
            self.log_fh.close()


def chat(
    port: int,
    model: str,
    messages: list[dict],
    max_tokens: int = 24,
    enable_thinking: bool = False,
    tools: list[dict] | None = None,
) -> dict:
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if tools is not None:
        body["tools"] = tools
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120.0) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} on /v1/chat/completions: {detail}") from exc


def completion(port: int, model: str, prompt: str, max_tokens: int = 8) -> dict:
    body = {
        "model": model,
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "seed": 42,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120.0) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} on /completion: {detail}") from exc


def run_tests(server_bin: Path, arch_test: Path, stress_concurrent: int = 1, arch: str = "qwen35") -> None:
    with tempfile.TemporaryDirectory(prefix="rw2g-hybrid-", ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp)
        model_path = build_qwen35_synth_gguf(arch_test, tmp_dir, arch)
        print(f"[fixture] built {model_path} ({model_path.stat().st_size / (1024*1024):.1f} MiB)", flush=True)

        # ------------------------------------------------------------------
        # Mode 1: --beehive-model bonsai=<gguf> (the exact Weekend I mode!)
        # ------------------------------------------------------------------
        port_bh = free_port()
        cmd_bh = [
            str(server_bin),
            "--beehive-model", f"bonsai={model_path}",
            "--port", str(port_bh),
            "-t", "1",
            "-ub", "1",
            "-c", "2048",
            "-np", "2",
            "--cache-ram", "512",
            "--no-warmup",
            "--jinja",
        ]
        if stress_concurrent > 1:
            cmd_bh.append("--verbose")
        with ServerHandle(cmd_bh, port_bh, tmp_dir / "beehive.log"):
            # 1a. Multi-turn prefix reuse (enable_thinking=False, matching opteron-real-workloads.py)
            prefix = "System rule: Always answer concisely. " + ("Background detail about Opteron 6328 Piledriver cache lines. " * 25)
            m1 = [{"role": "user", "content": prefix + " What CPU family is mentioned?"}]
            r1 = chat(port_bh, "bonsai", m1, max_tokens=20, enable_thinking=False)
            t1 = r1["timings"]
            p1_tokens = r1["usage"]["prompt_tokens"]
            c1 = r1["choices"][0]["message"].get("content", "")
            print(f"[beehive] TURN1: prompt={p1_tokens} cache_n={t1.get('cache_n', 0)}", flush=True)

            m2 = m1 + [
                {"role": "assistant", "content": c1},
                {"role": "user", "content": "And what model number?"},
            ]
            r2 = chat(port_bh, "bonsai", m2, max_tokens=20, enable_thinking=False)
            t2 = r2["timings"]
            c2 = r2["choices"][0]["message"].get("content", "")
            print(f"[beehive] TURN2: prompt={r2['usage']['prompt_tokens']} cache_n={t2.get('cache_n', 0)} reprocessed={t2.get('cache_reprocessed_n', 0)}", flush=True)
            assert t2.get("cache_n", 0) >= p1_tokens - 12, f"Expected Turn 2 cache_n >= {p1_tokens - 12}, got {t2}"

            m3 = m2 + [
                {"role": "assistant", "content": c2},
                {"role": "user", "content": "Summarize in one word."},
            ]
            r3 = chat(port_bh, "bonsai", m3, max_tokens=20, enable_thinking=False)
            t3 = r3["timings"]
            print(f"[beehive] TURN3: prompt={r3['usage']['prompt_tokens']} cache_n={t3.get('cache_n', 0)} reprocessed={t3.get('cache_reprocessed_n', 0)}", flush=True)
            assert t3.get("cache_n", 0) >= r2["usage"]["prompt_tokens"] - 12, f"Expected Turn 3 cache_n >= {r2['usage']['prompt_tokens'] - 12}, got {t3}"

            # 1b. Edited history divergence: edit user2 inside m3 -> must roll back to Turn 1/2 seam (NOT 0!)
            m3_edited = m2[:2] + [
                {"role": "user", "content": "Completely different edited question about NUMA nodes?"},
            ]
            r3_edit = chat(port_bh, "bonsai", m3_edited, max_tokens=20, enable_thinking=False)
            t3_edit = r3_edit["timings"]
            print(f"[beehive] EDITED_USER2: prompt={r3_edit['usage']['prompt_tokens']} cache_n={t3_edit.get('cache_n', 0)}", flush=True)
            assert t3_edit.get("cache_n", 0) >= p1_tokens - 12, f"Expected edited Turn 2 rollback cache_n >= {p1_tokens - 12}, got {t3_edit}"

            # 1c. Identical prompt re-send ([TAG_PROMPT_LOGITS]) -> must NOT wipe to cache_n = 0
            raw_prompt = "Opteron 6328 Piledriver cache line verification " * 12
            rc1 = completion(port_bh, "bonsai", raw_prompt, max_tokens=1)
            rc2 = completion(port_bh, "bonsai", raw_prompt, max_tokens=1)
            tc2 = rc2["timings"]
            print(f"[beehive] IDENTICAL_RESEND: cache_n={tc2.get('cache_n', 0)}", flush=True)
            assert tc2.get("cache_n", 0) > 0, f"Identical prompt re-send wiped cache_n to 0: {tc2}"
            assert rc1["content"] == rc2["content"], "Identical prompt resend output mismatch"

            # 1d. Tool calls multi-turn reuse
            tools = [{
                "type": "function",
                "function": {
                    "name": "get_cpu_info",
                    "description": "Read CPU family info",
                    "parameters": {"type": "object", "properties": {"node": {"type": "integer"}}, "required": ["node"]},
                },
            }]
            mt1 = [{"role": "user", "content": ("Context: " + "alpha beta gamma delta " * 30) + "Call get_cpu_info for node 0."}]
            rt1 = chat(port_bh, "bonsai", mt1, max_tokens=16, enable_thinking=False, tools=tools)
            mt2 = mt1 + [
                {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_cpu_info", "arguments": "{\"node\": 0}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "name": "get_cpu_info", "content": "{\"family\": \"bdver2\"}"},
            ]
            rt2 = chat(port_bh, "bonsai", mt2, max_tokens=16, enable_thinking=False, tools=tools)
            tt2 = rt2["timings"]
            print(f"[beehive] TOOL_CALL_TURN2: prompt={rt2['usage']['prompt_tokens']} cache_n={tt2.get('cache_n', 0)}", flush=True)
            assert tt2.get("cache_n", 0) >= rt1["usage"]["prompt_tokens"] - 12, f"Tool call Turn 2 cache_n too low: {tt2}"

            # 1e. Concurrent slots & strict session isolation (-np 2, kv_unified=true)
            sess_a_1 = [{"role": "user", "content": "SESSION_ALPHA: " + ("unique alpha token stream " * 30) + "Question A1?"}]
            sess_b_1 = [{"role": "user", "content": "SESSION_BETA: " + ("completely disjoint beta stream " * 30) + "Question B1?"}]

            ra1 = chat(port_bh, "bonsai", sess_a_1, max_tokens=16, enable_thinking=True)
            rb1 = chat(port_bh, "bonsai", sess_b_1, max_tokens=16, enable_thinking=True)
            # Interleaved + concurrent Turn 2 for A and B (verify cache_n & zero crashes)
            sess_a_2 = sess_a_1 + [
                {"role": "assistant", "content": ra1["choices"][0]["message"].get("content", "")},
                {"role": "user", "content": "Followup A2?"},
            ]
            sess_b_2 = sess_b_1 + [
                {"role": "assistant", "content": rb1["choices"][0]["message"].get("content", "")},
                {"role": "user", "content": "Followup B2?"},
            ]
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fa = pool.submit(chat, port_bh, "bonsai", sess_a_2, 16, True)
                fb = pool.submit(chat, port_bh, "bonsai", sess_b_2, 16, True)
                ra2 = fa.result()
                rb2 = fb.result()

            print(
                f"[beehive] CONCURRENT_ISOLATION: A2 cache_n={ra2['timings'].get('cache_n', 0)}/{ra2['usage']['prompt_tokens']}, "
                f"B2 cache_n={rb2['timings'].get('cache_n', 0)}/{rb2['usage']['prompt_tokens']}",
                flush=True,
            )
            assert ra2["timings"].get("cache_n", 0) >= ra1["usage"]["prompt_tokens"] - 12, f"Session A2 missed cache: {ra2['timings']}"
            assert rb2["timings"].get("cache_n", 0) >= rb1["usage"]["prompt_tokens"] - 12, f"Session B2 missed cache: {rb2['timings']}"

        # ------------------------------------------------------------------
        # Mode 2: Standalone --no-beehive (-np 2, kv_unified=false) bit-exact
        #         parity + concurrent stress + bounded --ctx-checkpoints 3
        # ------------------------------------------------------------------
        port_cold = free_port()
        cmd_cold = [
            str(server_bin),
            "--no-beehive",
            "-m", str(model_path),
            "--alias", "local",
            "--port", str(port_cold),
            "-fa", "on",
            "-t", "1",
            "-ub", "1",
            "-c", "4096",
            "-np", "2",
            "--cache-ram", "512",
            "--ctx-checkpoints", "3",
            "--no-warmup",
            "--jinja",
            "--slots",
        ]
        if stress_concurrent > 1:
            cmd_cold.append("--verbose")
        with ServerHandle(cmd_cold, port_cold, tmp_dir / "cold.log"):
            with urllib.request.urlopen(f"http://127.0.0.1:{port_cold}/v1/models", timeout=5.0) as r:
                models_json = json.loads(r.read())
            cold_model = models_json["data"][0]["id"]
            # Cold Session B1 must match --beehive B1 bit-exactly (zero cross-session leak!)
            rb1_cold = chat(port_cold, cold_model, sess_b_1, max_tokens=16, enable_thinking=True)
            assert rb1_cold["choices"][0]["message"] == rb1["choices"][0]["message"], (
                f"Session B1 isolation/parity mismatch!\ncold={rb1_cold['choices'][0]['message']}\nwarm={rb1['choices'][0]['message']}"
            )
            # Cold edited Turn 2 must match --beehive checkpoint-rolled-back edited Turn 2!
            r3_edit_cold = chat(port_cold, cold_model, m3_edited, max_tokens=20, enable_thinking=False)
            assert r3_edit_cold["choices"][0]["message"] == r3_edit["choices"][0]["message"], (
                f"Edited history rollback parity mismatch!\ncold={r3_edit_cold['choices'][0]['message']}\nwarm={r3_edit['choices'][0]['message']}"
            )
            # Cold Session A2 & B2 baselines
            ra2_cold = chat(port_cold, cold_model, sess_a_2, max_tokens=16, enable_thinking=True)
            rb2_cold = chat(port_cold, cold_model, sess_b_2, max_tokens=16, enable_thinking=True)
            # Sequential repeats of A2 & B2 (restores checkpoint without concurrent overlap)
            ra2_seq = chat(port_cold, cold_model, sess_a_2, max_tokens=16, enable_thinking=True)
            rb2_seq = chat(port_cold, cold_model, sess_b_2, max_tokens=16, enable_thinking=True)
            assert ra2_seq["choices"][0]["message"] == ra2_cold["choices"][0]["message"], (
                f"Sequential A2 parity mismatch!\ncold={ra2_cold['choices'][0]['message']}\nseq={ra2_seq['choices'][0]['message']}"
            )
            assert rb2_seq["choices"][0]["message"] == rb2_cold["choices"][0]["message"], (
                f"Sequential B2 parity mismatch!\ncold={rb2_cold['choices'][0]['message']}\nseq={rb2_seq['choices'][0]['message']}"
            )
            print("[standalone] SEQUENTIAL_A2_B2_PARITY_OK!", flush=True)
            # Concurrent stress in non-unified mode (-np 2): must be 100% bit-exact across all iterations!
            for i in range(stress_concurrent):
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    fa = pool.submit(chat, port_cold, cold_model, sess_a_2, 16, True)
                    fb = pool.submit(chat, port_cold, cold_model, sess_b_2, 16, True)
                    ra2_s = fa.result()
                    rb2_s = fb.result()
                if ra2_s["choices"][0]["message"] != ra2_cold["choices"][0]["message"] or rb2_s["choices"][0]["message"] != rb2_cold["choices"][0]["message"]:
                    fail_log = Path(tempfile.gettempdir()) / "rw2g-cold-fail.log"
                    shutil.copyfile(tmp_dir / "cold.log", fail_log)
                    print(f"Saved cold failure log to {fail_log}", flush=True)
                assert ra2_s["choices"][0]["message"] == ra2_cold["choices"][0]["message"], (
                    f"Concurrent A2 parity mismatch on iter {i}!\ncold={ra2_cold['choices'][0]['message']}\ncur={ra2_s['choices'][0]['message']}"
                )
                assert rb2_s["choices"][0]["message"] == rb2_cold["choices"][0]["message"], (
                    f"Concurrent B2 parity mismatch on iter {i}!\ncold={rb2_cold['choices'][0]['message']}\ncur={rb2_s['choices'][0]['message']}"
                )
            print(f"[standalone:{cold_model}] PARITY_OK ({stress_concurrent}x concurrent): cold vs checkpoint-restored & isolated outputs match identically!", flush=True)

            # Bounded checkpoint retention: 7 multi-turn requests with --ctx-checkpoints 3
            msgs = [{"role": "user", "content": ("Bounded retention test prompt. " * 20) + "Turn 0?"}]
            for turn in range(7):
                res = chat(port_cold, cold_model, msgs, max_tokens=12, enable_thinking=False)
                t = res["timings"]
                if turn > 0:
                    assert t.get("cache_n", 0) > 0, f"Turn {turn} lost prefix cache: {t}"
                msgs.append({"role": "assistant", "content": res["choices"][0]["message"].get("content", "")})
                msgs.append({"role": "user", "content": f"Followup turn {turn + 1}?"})
            print("[standalone] BOUNDED_7TURNS_OK: all 6 follow-up turns reused recurrent checkpoints under --ctx-checkpoints 3", flush=True)

        # ------------------------------------------------------------------
        # Mode 3: Production default -ub 512, -t 4 in --beehive-model mode
        # ------------------------------------------------------------------
        port_prod = free_port()
        cmd_prod = [
            str(server_bin),
            "--beehive-model", f"bonsai={model_path}",
            "--port", str(port_prod),
            "-t", "4",
            "-c", "4096",
            "-np", "2",
            "--cache-ram", "512",
            "--no-warmup",
            "--jinja",
        ]
        with ServerHandle(cmd_prod, port_prod, tmp_dir / "prod.log"):
            r1p = chat(port_prod, "bonsai", m1, max_tokens=20, enable_thinking=False)
            p1p = r1p["usage"]["prompt_tokens"]
            m2p = m1 + [
                {"role": "assistant", "content": r1p["choices"][0]["message"].get("content", "")},
                {"role": "user", "content": "And what model number?"},
            ]
            r2p = chat(port_prod, "bonsai", m2p, max_tokens=20, enable_thinking=False)
            assert r2p["timings"].get("cache_n", 0) >= p1p - 12, f"Prod -ub 512 Turn 2 cache_n too low: {r2p['timings']}"
            m2p_edit = m2p[:2] + [{"role": "user", "content": "Edited question at -ub 512?"}]
            r2p_edit = chat(port_prod, "bonsai", m2p_edit, max_tokens=12, enable_thinking=False)
            assert r2p_edit["timings"].get("cache_n", 0) >= p1p - 12, f"Prod -ub 512 edited Turn 2 cache_n too low: {r2p_edit['timings']}"
            print(
                f"[beehive-prod -t4 -ub512] TURN2 cache_n={r2p['timings'].get('cache_n', 0)}/{r2p['usage']['prompt_tokens']}, "
                f"EDITED cache_n={r2p_edit['timings'].get('cache_n', 0)}/{r2p_edit['usage']['prompt_tokens']}",
                flush=True,
            )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", type=Path, required=True, help="Path to beehive-server / llama-server binary")
    ap.add_argument("--arch-test", type=Path, required=True, help="Path to test-llama-archs binary")
    ap.add_argument("--stress-concurrent", type=int, default=1, help="Concurrent isolation stress iterations")
    ap.add_argument("--arch", type=str, default="qwen35", help="Model arch to test (qwen35 or qwen3)")
    args = ap.parse_args()
    run_tests(args.server.resolve(), args.arch_test.resolve(), args.stress_concurrent, args.arch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
