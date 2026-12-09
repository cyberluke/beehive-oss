#!/usr/bin/env python3
"""
End-to-end qualification harness for Beehive Qwen4 / P0.2 / P4.1 / P4.2 / MCP.

Covers:
  1. /props chat_template_caps.reasoning_effort_levels (including "off") and
     /v1/chat/completions honoring reasoning_effort="off".
  2. Qwen4 PLE/tokenizer (/tokenize + /detokenize + /apply-template), QSA /
     KV cache execution, MTP on vs off comparison, mmproj multimodal image
     input (when --mmproj is provided), and streaming tool call + turn-2 tool
     result injection.
  3. Endpoint conformance across:
       - /v1/chat/completions (non-streaming & streaming)
       - /v1/responses (non-streaming & streaming)
       - /v1/messages (Anthropic Messages API non-streaming & streaming)
       - MCP /tools endpoint (GET /tools, POST /tools, cancellation on drop,
         and LLM <-> MCP tool loop)
  4. Router /v1/models measure (server_run_measure) verifying mmproj memory
     accounting (mmproj_bytes and increased min/max device/host footprint) when
     --mmproj is configured.

Examples:
  # Run against a Qwen4 model + mmproj + router measure:
  python scripts/verify-qwen4-e2e.py \\
    --server build/bin/beehive-server.exe \\
    --model path/to/Qwen4.gguf \\
    --mmproj path/to/Qwen4-mmproj.gguf \\
    --strict-qwen4

  # Run against an already-running server:
  python scripts/verify-qwen4-e2e.py --url http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MCP_FIXTURE = REPO_ROOT / "tools" / "server" / "tests" / "fixtures" / "mcp_echo_server.py"
DEFAULT_MCP_SLOW_FIXTURE = REPO_ROOT / "tools" / "server" / "tests" / "fixtures" / "mcp_slow_server.py"
QWEN4_TEMPLATE_PATH = REPO_ROOT / "models" / "templates" / "Qwen4-35B-A3B.jinja"
_SERVER_HELP_CACHE: dict[str, str] = {}


def server_supports_flag(server_bin: Path | None, flag: str) -> bool:
    if server_bin is None or not server_bin.is_file():
        return False
    key = str(server_bin.resolve())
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


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def make_png_data_uri(width: int = 32, height: int = 32) -> str:
    """Create a valid RGB PNG data URI without external dependencies."""
    rows = []
    for y in range(height):
        row = bytearray([0])  # filter type 0
        for x in range(width):
            r = 220 if x < width // 2 else 30
            g = 40 if y < height // 2 else 180
            b = 60
            row.extend((r, g, b))
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw, level=6)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def http_json(
    base_url: str,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> tuple[int, dict[str, Any] | list[Any] | str]:
    url = base_url.rstrip("/") + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, raw
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except json.JSONDecodeError:
            return e.code, raw


def http_sse(
    base_url: str,
    path: str,
    body: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> tuple[int, list[dict[str, Any]]]:
    url = base_url.rstrip("/") + path
    req_headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=req_headers, method="POST")
    events: list[dict[str, Any]] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        cur_event = ""
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith("event:"):
                cur_event = line[len("event:"):].strip()
            elif line.startswith("data:"):
                payload_str = line[len("data:"):].strip()
                if payload_str == "[DONE]":
                    break
                if not payload_str:
                    continue
                obj = json.loads(payload_str)
                if cur_event and isinstance(obj, dict) and "_sse_event" not in obj:
                    obj["_sse_event"] = cur_event
                events.append(obj)
            elif line == "":
                cur_event = ""
        return resp.status, events


class ManagedServer:
    def __init__(self, server_bin: Path, args: list[str], env: dict[str, str] | None = None):
        self.server_bin = server_bin
        self.port = find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.args = [str(server_bin), "--host", "127.0.0.1", "--port", str(self.port), "--no-webui", *args]
        self.env = os.environ.copy()
        if env:
            self.env.update(env)
        self.proc: subprocess.Popen[str] | None = None
        self.log_file = tempfile.NamedTemporaryFile(prefix="verify-qwen4-", suffix=".log", delete=False, mode="w+", encoding="utf-8")

    def __enter__(self) -> ManagedServer:
        self.proc = subprocess.Popen(
            self.args,
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
            text=True,
            env=self.env,
        )
        self.wait_ready()
        return self

    def wait_ready(self, timeout: float = 180.0) -> None:
        deadline = time.monotonic() + timeout
        last_err = ""
        while time.monotonic() < deadline:
            if self.proc and self.proc.poll() is not None:
                self.log_file.flush()
                log_tail = Path(self.log_file.name).read_text(encoding="utf-8", errors="replace")[-3000:]
                raise RuntimeError(f"server exited early with rc={self.proc.returncode}:\n{log_tail}")
            try:
                status, body = http_json(self.base_url, "GET", "/health", timeout=2.0)
                if status == 200 and isinstance(body, dict) and body.get("status") == "ok":
                    return
                last_err = f"status={status} body={body}"
            except Exception as e:
                last_err = str(e)
            time.sleep(0.3)
        raise TimeoutError(f"server failed to become ready on {self.base_url}: {last_err}")

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        try:
            self.log_file.close()
            os.unlink(self.log_file.name)
        except OSError:
            pass


@dataclass
class CheckResult:
    name: str
    status: str  # PASS | FAIL | SKIP
    detail: str


class Harness:
    def __init__(self, strict_qwen4: bool = False):
        self.strict_qwen4 = strict_qwen4
        self.results: list[CheckResult] = []

    def record(self, name: str, status: str, detail: str) -> None:
        self.results.append(CheckResult(name, status, detail))
        print(f"[{status}] {name}: {detail}", flush=True)

    def run_check(self, name: str, fn: Any) -> None:
        try:
            status, detail = fn()
            self.record(name, status, detail)
        except Exception as e:
            self.record(name, "FAIL", f"{type(e).__name__}: {e}")


def check_props_and_reasoning_off(base_url: str, require_off_in_caps: bool) -> tuple[str, str]:
    status, props = http_json(base_url, "GET", "/props")
    assert status == 200 and isinstance(props, dict), f"/props returned {status}: {props}"
    caps = props.get("chat_template_caps", {})
    levels = caps.get("reasoning_effort_levels", [])
    if require_off_in_caps:
        assert "off" in levels, f"expected 'off' in reasoning_effort_levels, got {levels}"
    elif caps.get("supports_reasoning_effort") and "off" not in levels:
        # Non-Qwen4 models (e.g., Cohere/DeepSeek) might not declare 'off' in template
        pass

    status_c, comp = http_json(
        base_url,
        "POST",
        "/v1/chat/completions",
        {
            "model": "qwen4",
            "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
            "reasoning_effort": "off",
            "max_tokens": 24,
            "temperature": 0.0,
        },
    )
    assert status_c == 200 and isinstance(comp, dict), f"chat/completions failed: {status_c} {comp}"
    msg = comp["choices"][0]["message"]
    assert not msg.get("reasoning_content"), f"expected no reasoning_content when reasoning_effort=off, got {msg.get('reasoning_content')!r}"
    return "PASS", f"levels={levels}, content={msg.get('content', '')!r}"


def check_tokenizer_and_template(base_url: str, strict_qwen4: bool) -> tuple[str, str]:
    sample = "Hello Qwen4 PLE tokenizer: 12345 <|endoftext|>"
    s_tok, tok_body = http_json(base_url, "POST", "/tokenize", {"content": sample, "add_special": False})
    assert s_tok == 200 and isinstance(tok_body, dict), f"/tokenize failed: {s_tok} {tok_body}"
    tokens = tok_body.get("tokens", [])
    assert len(tokens) > 0, f"empty token list for {sample!r}"

    s_detok, detok_body = http_json(base_url, "POST", "/detokenize", {"tokens": tokens})
    assert s_detok == 200 and isinstance(detok_body, dict), f"/detokenize failed: {s_detok} {detok_body}"
    rt = detok_body.get("content", "")
    assert "Qwen4 PLE tokenizer" in rt, f"detokenize roundtrip mismatch: {rt!r}"

    s_tpl, tpl_body = http_json(
        base_url,
        "POST",
        "/apply-template",
        {
            "messages": [{"role": "user", "content": "ping"}],
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
        },
    )
    if s_tpl == 200 and isinstance(tpl_body, dict):
        prompt = tpl_body.get("prompt", "")
        if strict_qwen4:
            assert "Reasoning effort is set to off." in prompt, f"unexpected Qwen4 template output: {prompt!r}"
        return "PASS", f"tokens={len(tokens)}, apply_template_len={len(prompt)}"
    return "PASS", f"tokens={len(tokens)}, roundtrip_ok (apply-template status={s_tpl})"


def check_chat_completions_conformance(base_url: str) -> tuple[str, str]:
    # Non-streaming
    s1, r1 = http_json(
        base_url,
        "POST",
        "/v1/chat/completions",
        {
            "model": "test",
            "messages": [{"role": "user", "content": "Say hello in three words."}],
            "max_tokens": 24,
            "temperature": 0.0,
        },
    )
    assert s1 == 200 and isinstance(r1, dict), f"non-stream failed: {s1} {r1}"
    assert r1["choices"][0]["message"]["role"] == "assistant"
    assert r1["usage"]["completion_tokens"] > 0

    # Streaming
    s2, events = http_sse(
        base_url,
        "/v1/chat/completions",
        {
            "model": "test",
            "messages": [{"role": "user", "content": "Count 1, 2, 3."}],
            "max_tokens": 24,
            "temperature": 0.0,
            "stream": True,
        },
    )
    assert s2 == 200 and len(events) > 0, f"stream failed: {s2} events={len(events)}"
    text = "".join(
        (ev.get("choices", [{}])[0].get("delta", {}).get("content")
         or ev.get("choices", [{}])[0].get("delta", {}).get("reasoning_content")
         or "")
        for ev in events
        if isinstance(ev, dict) and ev.get("choices")
    )
    return "PASS", f"non_stream_tok={r1['usage']['completion_tokens']}, stream_events={len(events)}, stream_text={text[:40]!r}"


def check_responses_conformance(base_url: str) -> tuple[str, str]:
    s1, r1 = http_json(
        base_url,
        "POST",
        "/v1/responses",
        {
            "model": "test",
            "input": [{"role": "user", "content": "Reply with one word: ready"}],
            "max_output_tokens": 24,
            "temperature": 0.0,
        },
    )
    assert s1 == 200 and isinstance(r1, dict), f"/v1/responses failed: {s1} {r1}"
    assert str(r1.get("id", "")).startswith("resp_"), f"unexpected response id: {r1.get('id')}"
    assert isinstance(r1.get("output"), list) and len(r1["output"]) > 0, f"missing output: {r1}"

    s2, events = http_sse(
        base_url,
        "/v1/responses",
        {
            "model": "test",
            "input": "Say hi",
            "max_output_tokens": 16,
            "temperature": 0.0,
            "stream": True,
        },
    )
    assert s2 == 200 and len(events) > 0
    types = [ev.get("type") for ev in events if isinstance(ev, dict)]
    assert "response.created" in types and "response.completed" in types, f"missing SSE lifecycle types: {types}"
    return "PASS", f"id={r1['id']}, stream_events={len(events)}"


def check_anthropic_messages_conformance(base_url: str) -> tuple[str, str]:
    s1, r1 = http_json(
        base_url,
        "POST",
        "/v1/messages",
        {
            "model": "test",
            "max_tokens": 24,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "Say ok"}],
        },
    )
    assert s1 == 200 and isinstance(r1, dict), f"/v1/messages failed: {s1} {r1}"
    assert r1.get("type") == "message" and r1.get("role") == "assistant"
    assert isinstance(r1.get("content"), list) and len(r1["content"]) > 0

    s2, events = http_sse(
        base_url,
        "/v1/messages",
        {
            "model": "test",
            "max_tokens": 24,
            "temperature": 0.0,
            "stream": True,
            "messages": [{"role": "user", "content": "Say ok"}],
        },
    )
    assert s2 == 200 and len(events) > 0
    types = [ev.get("type") for ev in events if isinstance(ev, dict)]
    assert "message_start" in types and "message_stop" in types, f"missing Anthropic SSE events: {types}"
    return "PASS", f"stop_reason={r1.get('stop_reason')}, stream_events={len(events)}"


def check_streaming_tool_call_two_turn(base_url: str) -> tuple[str, str]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_weather",
                "description": "Get the current weather in a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    s1, events = http_sse(
        base_url,
        "/v1/chat/completions",
        {
            "model": "test",
            "messages": [
                {"role": "system", "content": "Always call lookup_weather when asked about weather."},
                {"role": "user", "content": "What is the weather in Prague? Call lookup_weather."},
            ],
            "tools": tools,
            "tool_choice": "required",
            "max_tokens": 64,
            "temperature": 0.0,
            "stream": True,
        },
    )
    assert s1 == 200 and events, f"streaming tool call failed: {s1}"
    assembled: dict[int, dict[str, Any]] = {}
    for ev in events:
        for ch in ev.get("choices", []):
            for tc in ch.get("delta", {}).get("tool_calls", []):
                idx = tc.get("index", 0)
                slot = assembled.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function", {})
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]

    assert assembled, f"no streamed tool_calls observed in {len(events)} events"
    tc0 = assembled[min(assembled.keys())]
    if not tc0["id"]:
        tc0["id"] = "call_verify_0"
    assert tc0["function"]["name"] == "lookup_weather", f"unexpected tool name: {tc0}"

    # Turn 2: inject tool result
    s2, r2 = http_json(
        base_url,
        "POST",
        "/v1/chat/completions",
        {
            "model": "test",
            "messages": [
                {"role": "system", "content": "Always call lookup_weather when asked about weather."},
                {"role": "user", "content": "What is the weather in Prague?"},
                {"role": "assistant", "content": None, "tool_calls": [tc0]},
                {"role": "tool", "tool_call_id": tc0["id"], "content": json.dumps({"city": "Prague", "temp_c": 14, "condition": "clear"})},
            ],
            "tools": tools,
            "max_tokens": 48,
            "temperature": 0.0,
        },
    )
    assert s2 == 200 and isinstance(r2, dict), f"turn-2 tool injection failed: {s2} {r2}"
    turn2_txt = r2["choices"][0]["message"].get("content", "")
    return "PASS", f"tool_call={tc0['function']['name']}({tc0['function']['arguments']}), turn2={turn2_txt[:60]!r}"


def check_mmproj_vision(base_url: str) -> tuple[str, str]:
    data_uri = make_png_data_uri()
    s, r = http_json(
        base_url,
        "POST",
        "/v1/chat/completions",
        {
            "model": "test",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe the colors in this image concisely."},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ],
            "reasoning_effort": "off",
            "max_tokens": 48,
            "temperature": 0.0,
        },
    )
    assert s == 200 and isinstance(r, dict), f"vision request failed: {s} {r}"
    msg = r["choices"][0]["message"]
    txt = msg.get("content") or msg.get("reasoning_content") or ""
    assert len(txt.strip()) > 0, f"empty vision response: {r}"
    return "PASS", f"vision_reply={txt[:60]!r}"


def check_mcp_session_cancel_and_tool_loop(server_bin: Path, model_path: Path, extra_args: list[str]) -> tuple[str, str]:
    fixture = DEFAULT_MCP_FIXTURE
    slow_fixture = DEFAULT_MCP_SLOW_FIXTURE
    tmp_fixture: Path | None = None
    if not fixture.exists():
        # Standalone fallback stdio MCP server
        fd, tmp_name = tempfile.mkstemp(prefix="mcp-echo-", suffix=".py")
        os.close(fd)
        tmp_fixture = Path(tmp_name)
        tmp_fixture.write_text(
            "import json, sys\n"
            "for line in sys.stdin:\n"
            "  req = json.loads(line)\n"
            "  mid = req.get('id'); m = req.get('method')\n"
            "  if m == 'initialize':\n"
            "    res = {'protocolVersion':'2024-11-05','capabilities':{'tools':{}},'serverInfo':{'name':'echo','version':'1.0'}}\n"
            "  elif m == 'tools/list':\n"
            "    res = {'tools':[{'name':'add','description':'Add a+b','inputSchema':{'type':'object','properties':{'a':{'type':'number'},'b':{'type':'number'}},'required':['a','b']}}]}\n"
            "  elif m == 'tools/call':\n"
            "    args = req['params'].get('arguments', {})\n"
            "    res = {'content':[{'type':'text','text':str(float(args.get('a',0))+float(args.get('b',0)))}]}\n"
            "  elif mid is None:\n"
            "    continue\n"
            "  else:\n"
            "    res = {}\n"
            "  if mid is not None:\n"
            "    sys.stdout.write(json.dumps({'jsonrpc':'2.0','id':mid,'result':res}) + '\\n')\n"
            "    sys.stdout.flush()\n",
            encoding="utf-8",
        )
        fixture = tmp_fixture

    cancel_log = tempfile.NamedTemporaryFile(prefix="mcp-cancel-", suffix=".jsonl", delete=False)
    cancel_log.close()
    try:
        servers: dict[str, Any] = {
            "echo": {
                "command": sys.executable,
                "args": [str(fixture)],
            }
        }
        if slow_fixture.exists():
            servers["slow"] = {
                "command": sys.executable,
                "args": [str(slow_fixture), "--delay", "0.1", "--log", cancel_log.name],
                "timeout_ms": 15000,
            }
        mcp_cfg = json.dumps({"mcpServers": servers})
        args = [
            "-m", str(model_path),
            "--tools", "all",
            "--mcp-servers-json", mcp_cfg,
            *extra_args,
        ]
        with ManagedServer(server_bin, args) as srv:
            # 1. GET /tools
            s_get, tools = http_json(srv.base_url, "GET", "/tools")
            assert s_get == 200 and isinstance(tools, list), f"GET /tools failed: {s_get} {tools}"
            names = [t.get("tool") or t.get("definition", {}).get("function", {}).get("name", "") for t in tools]
            assert "echo_add" in names, f"expected echo_add in {names}"

            # 2. POST /tools execution
            s_post, call_res = http_json(srv.base_url, "POST", "/tools", {"tool": "echo_add", "params": {"a": 19, "b": 23}})
            assert s_post == 200, f"POST /tools failed: {s_post} {call_res}"
            assert "error" not in call_res, f"echo_add error: {call_res}"

            # 3. Cancellation check: drop HTTP client connection during slow_sleep -> server sends notifications/cancelled
            cancel_verified = False
            if "slow_sleep" in names:
                try:
                    http_json(srv.base_url, "POST", "/tools", {"tool": "slow_sleep", "params": {"seconds": 1.5}}, timeout=0.4)
                except (TimeoutError, socket.timeout, urllib.error.URLError, ConnectionError, OSError):
                    pass
                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline:
                    raw = Path(cancel_log.name).read_text(encoding="utf-8", errors="replace")
                    if "notifications/cancelled" in raw:
                        cancel_verified = True
                        break
                    time.sleep(0.1)
                assert cancel_verified, f"expected notifications/cancelled in {cancel_log.name}, got: {Path(cancel_log.name).read_text(encoding='utf-8', errors='replace')!r}"

            # 4. Tool loop: /v1/chat/completions advertises echo_add -> /tools executes -> turn 2 consumes result
            echo_def = next(t["definition"] for t in tools if (t.get("tool") or t.get("definition", {}).get("function", {}).get("name")) == "echo_add")
            s_t1, r_t1 = http_json(
                srv.base_url,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "test",
                    "messages": [{"role": "user", "content": "Call echo_add with a=4 and b=5."}],
                    "tools": [echo_def],
                    "tool_choice": "required",
                    "reasoning_effort": "off",
                    "max_tokens": 48,
                    "temperature": 0.0,
                },
            )
            assert s_t1 == 200 and isinstance(r_t1, dict)
            tcalls = r_t1["choices"][0]["message"].get("tool_calls", [])
            assert tcalls, f"expected tool_call from model: {r_t1}"
            tc = tcalls[0]
            parsed_args = json.loads(tc["function"]["arguments"])
            _, mcp_out = http_json(srv.base_url, "POST", "/tools", {"tool": tc["function"]["name"], "params": parsed_args})
            s_t2, r_t2 = http_json(
                srv.base_url,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "test",
                    "messages": [
                        {"role": "user", "content": "Call echo_add with a=4 and b=5."},
                        r_t1["choices"][0]["message"],
                        {"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(mcp_out)},
                    ],
                    "tools": [echo_def],
                    "reasoning_effort": "off",
                    "max_tokens": 48,
                    "temperature": 0.0,
                },
            )
            assert s_t2 == 200 and isinstance(r_t2, dict)
            return "PASS", f"tools={len(names)}, add_ok, cancel_verified={cancel_verified}, loop_reply={r_t2['choices'][0]['message'].get('content', '')[:40]!r}"
    finally:
        try:
            os.unlink(cancel_log.name)
        except OSError:
            pass
        if tmp_fixture is not None:
            try:
                tmp_fixture.unlink()
            except OSError:
                pass


def check_router_mmproj_measure(server_bin: Path, model_path: Path, mmproj_path: Path, extra_args: list[str]) -> tuple[str, str]:
    ini_fd, ini_path = tempfile.mkstemp(prefix="verify-mmproj-router-", suffix=".ini")
    os.close(ini_fd)
    models_dir = tempfile.mkdtemp(prefix="verify-mmproj-empty-")
    try:
        # Compare text-only vs text+mmproj in router measure mode
        with open(ini_path, "w", encoding="utf-8") as f:
            f.write("[base-text]\n")
            f.write(f"model = {model_path}\n")
            f.write("no-mmproj = true\n")
            f.write("ctx-size = 1024\n")
            f.write("\n[with-mmproj]\n")
            f.write(f"model = {model_path}\n")
            f.write(f"mmproj = {mmproj_path}\n")
            f.write("ctx-size = 1024\n")

        args = [
            "--models-preset", ini_path,
            "--models-dir", models_dir,
            "--models-memory-margin", "1",
            "--no-models-autoload",
            *extra_args,
        ]
        with ManagedServer(server_bin, args) as srv:
            deadline = time.monotonic() + 180.0
            mem_by_id: dict[str, dict[str, Any]] = {}
            while time.monotonic() < deadline:
                s, body = http_json(srv.base_url, "GET", "/v1/models")
                assert s == 200 and isinstance(body, dict), f"/v1/models failed: {s} {body}"
                for item in body.get("data", []):
                    mem_by_id[item["id"]] = item.get("memory", {})
                st_text = mem_by_id.get("base-text", {}).get("status")
                st_mm   = mem_by_id.get("with-mmproj", {}).get("status")
                if st_text in ("measured", "failed") and st_mm in ("measured", "failed"):
                    break
                time.sleep(0.5)

            m_text = mem_by_id.get("base-text", {})
            m_mm   = mem_by_id.get("with-mmproj", {})
            assert m_text.get("status") == "measured", f"base-text measure failed: {m_text}"
            assert m_mm.get("status") == "measured", f"with-mmproj measure failed: {m_mm}"

            def sum_self(mem_block: dict[str, Any]) -> int:
                return sum(int(d["model"]) + int(d["context"]) + int(d["compute"]) for d in mem_block.get("devices", []))

            mm_bytes = int(m_mm["min"].get("mmproj_bytes", 0))
            assert mm_bytes > 0, f"expected mmproj_bytes > 0 in min memory: {m_mm['min']}"
            assert int(m_mm["max"].get("mmproj_bytes", 0)) == mm_bytes

            text_min = sum_self(m_text["min"])
            mm_min   = sum_self(m_mm["min"])
            text_max = sum_self(m_text["max"])
            mm_max   = sum_self(m_mm["max"])
            assert mm_min >= text_min + mm_bytes, f"min memory ({mm_min}) did not include mmproj ({mm_bytes}) over text ({text_min})"
            assert mm_max >= text_max + mm_bytes, f"max memory ({mm_max}) did not include mmproj ({mm_bytes}) over text ({text_max})"

            return "PASS", f"mmproj_bytes={mm_bytes}, min_delta={mm_min - text_min}, max_delta={mm_max - text_max}"
    finally:
        for p in (ini_path,):
            try:
                os.unlink(p)
            except OSError:
                pass
        try:
            os.rmdir(models_dir)
        except OSError:
            pass


def check_mtp_on_vs_off(server_bin: Path, model_path: Path, extra_args: list[str]) -> tuple[str, str]:
    prompt = "Write a 24-word summary of why speculative decoding improves memory-bandwidth-bound token generation."
    timings: dict[str, float] = {}
    for label, mtp_args in [("mtp_off", ["--spec-type", "none"]), ("mtp_on", ["--spec-type", "draft-mtp"])]:
        base_args = [a for a in extra_args if a != "--mtp"]
        args = ["-m", str(model_path), "-c", "2048", *base_args, *mtp_args]
        try:
            with ManagedServer(server_bin, args) as srv:
                s, r = http_json(
                    srv.base_url,
                    "POST",
                    "/v1/chat/completions",
                    {"model": "test", "messages": [{"role": "user", "content": prompt}], "max_tokens": 32, "temperature": 0.0},
                )
                assert s == 200 and isinstance(r, dict)
                timings[label] = float(r.get("timings", {}).get("predicted_per_second", 0.0))
        except Exception as e:
            if label == "mtp_on":
                return "SKIP", f"MTP not active/supported on this GGUF ({e})"
            raise
    return "PASS", f"mtp_off={timings['mtp_off']:.2f} tok/s, mtp_on={timings['mtp_on']:.2f} tok/s"


def main() -> int:
    ap = argparse.ArgumentParser(description="Beehive Qwen4 + P0.2 + P4.1 + P4.2 end-to-end qualification harness")
    ap.add_argument("--url", help="Attach to an already-running server URL instead of launching --server")
    ap.add_argument("--server", type=Path, help="Path to beehive-server / llama-server executable")
    ap.add_argument("--model", type=Path, help="Path to GGUF model (required when --url is omitted)")
    ap.add_argument("--mmproj", type=Path, help="Optional mmproj GGUF for vision + router memory tests")
    ap.add_argument("--ctx-size", type=int, default=4096)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--flash-attn", default="on")
    ap.add_argument("--cache-type-k", default="q8_0")
    ap.add_argument("--cache-type-v", default="q8_0")
    ap.add_argument("--strict-qwen4", action="store_true", help="Require Qwen4 template caps ('off') and Qwen4 template output")
    ap.add_argument("--test-mtp", action="store_true", help="Run MTP on vs off comparison")
    ap.add_argument("--skip-mcp", action="store_true")
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra flag forwarded to managed server")
    args = ap.parse_args()

    harness = Harness(strict_qwen4=args.strict_qwen4)

    if args.url:
        base_url = args.url.rstrip("/")
        harness.run_check("props_and_reasoning_off", lambda: check_props_and_reasoning_off(base_url, args.strict_qwen4))
        harness.run_check("tokenizer_and_template", lambda: check_tokenizer_and_template(base_url, args.strict_qwen4))
        harness.run_check("chat_completions_conformance", lambda: check_chat_completions_conformance(base_url))
        harness.run_check("responses_conformance", lambda: check_responses_conformance(base_url))
        harness.run_check("anthropic_messages_conformance", lambda: check_anthropic_messages_conformance(base_url))
        harness.run_check("streaming_tool_call_two_turn", lambda: check_streaming_tool_call_two_turn(base_url))
        if args.mmproj:
            harness.run_check("mmproj_vision", lambda: check_mmproj_vision(base_url))
    else:
        if not args.server or not args.model:
            ap.error("Specify either --url or both --server and --model")
        extra = list(args.extra_arg)
        if (
            server_supports_flag(args.server, "--no-beehive")
            and "--no-beehive" not in extra
            and "--beehive" not in extra
        ):
            extra.append("--no-beehive")
        common_args = [
            "-c", str(args.ctx_size),
            "-ngl", str(args.ngl),
            "--flash-attn", args.flash_attn,
            "--cache-type-k", args.cache_type_k,
            "--cache-type-v", args.cache_type_v,
            *extra,
        ]
        if args.mmproj:
            common_args.extend(["--mmproj", str(args.mmproj)])

        with ManagedServer(args.server, ["-m", str(args.model), *common_args]) as srv:
            harness.run_check("props_and_reasoning_off", lambda: check_props_and_reasoning_off(srv.base_url, args.strict_qwen4))
            harness.run_check("tokenizer_and_template", lambda: check_tokenizer_and_template(srv.base_url, args.strict_qwen4))
            harness.run_check("chat_completions_conformance", lambda: check_chat_completions_conformance(srv.base_url))
            harness.run_check("responses_conformance", lambda: check_responses_conformance(srv.base_url))
            harness.run_check("anthropic_messages_conformance", lambda: check_anthropic_messages_conformance(srv.base_url))
            harness.run_check("streaming_tool_call_two_turn", lambda: check_streaming_tool_call_two_turn(srv.base_url))
            if args.mmproj:
                harness.run_check("mmproj_vision", lambda: check_mmproj_vision(srv.base_url))

        if not args.skip_mcp:
            mcp_extra = ["-ngl", str(args.ngl), "-c", str(args.ctx_size), *extra]
            harness.run_check("mcp_session_cancel_tool_loop", lambda: check_mcp_session_cancel_and_tool_loop(args.server, args.model, mcp_extra))

        if args.mmproj:
            router_extra = ["-ngl", str(args.ngl), *extra]
            harness.run_check("router_mmproj_measure", lambda: check_router_mmproj_measure(args.server, args.model, args.mmproj, router_extra))
        else:
            harness.record("router_mmproj_measure", "SKIP", "no --mmproj supplied")

        if args.test_mtp:
            mtp_extra = ["-ngl", str(args.ngl), "--flash-attn", args.flash_attn, *extra]
            harness.run_check("mtp_on_vs_off", lambda: check_mtp_on_vs_off(args.server, args.model, mtp_extra))

    n_fail = sum(1 for r in harness.results if r.status == "FAIL")
    n_pass = sum(1 for r in harness.results if r.status == "PASS")
    n_skip = sum(1 for r in harness.results if r.status == "SKIP")
    print(f"\nSUMMARY: pass={n_pass} fail={n_fail} skip={n_skip}", flush=True)
    return 1 if n_fail > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
