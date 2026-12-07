#!/usr/bin/env python3
import argparse
import json
import time
import urllib.request


def chat(port: int, model: str, messages, max_tokens: int = 256, schema=None, disable_thinking: bool = False):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if disable_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if schema is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "tool_call", "strict": True, "schema": schema},
        }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=300) as r:
        res = json.loads(r.read())
    return res, time.monotonic() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18193)
    ap.add_argument("--model", default="bonsai")
    args = ap.parse_args()

    r1, d1 = chat(
        args.port,
        args.model,
        [{"role": "user", "content": "Explain in 3 concise sentences why NUMA locality matters for LLM decoding."}],
        256,
        disable_thinking=True,
    )
    t1 = r1.get("timings", {})
    c1 = r1["choices"][0]["message"].get("content", "")
    print(f"PROSE: gen={r1['usage']['completion_tokens']} tg_tps={t1.get('predicted_per_second', 0):.2f} wall={d1:.2f}s ok={len(c1) > 20}", flush=True)

    r2, d2 = chat(
        args.port,
        args.model,
        [{"role": "user", "content": "Write a C function int popcount64(uint64_t x) using Kernighan bit-clearing."}],
        256,
        disable_thinking=True,
    )
    t2 = r2.get("timings", {})
    txt2 = r2["choices"][0]["message"].get("content", "")
    print(f"CODING: gen={r2['usage']['completion_tokens']} tg_tps={t2.get('predicted_per_second', 0):.2f} wall={d2:.2f}s has_code={('while' in txt2 or 'popcount' in txt2)}", flush=True)

    r3, d3 = chat(
        args.port,
        args.model,
        [{"role": "user", "content": "A dual-socket server has 4 NUMA nodes with 4 cores each. Two cores share one FPU per module. How many total modules exist? Reason step by step and give the final integer."}],
        768,
    )
    t3 = r3.get("timings", {})
    msg3 = r3["choices"][0]["message"]
    txt3 = msg3.get("content", "") or ""
    rtxt3 = msg3.get("reasoning_content", "") or ""
    print(f"REASONING: gen={r3['usage']['completion_tokens']} tg_tps={t3.get('predicted_per_second', 0):.2f} wall={d3:.2f}s has_8={('8' in txt3)} reason_len={len(rtxt3)}", flush=True)

    schema = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["read", "bench"]},
            "threads": {"type": "integer"},
        },
        "required": ["action", "threads"],
        "additionalProperties": False,
    }
    r4, d4 = chat(
        args.port,
        args.model,
        [{"role": "user", "content": "Run a benchmark using 8 threads."}],
        64,
        schema=schema,
        disable_thinking=True,
    )
    t4 = r4.get("timings", {})
    c4 = r4["choices"][0]["message"].get("content", "")
    parsed = json.loads(c4)
    print(f"LUSI_JSON_TOOL: gen={r4['usage']['completion_tokens']} tg_tps={t4.get('predicted_per_second', 0):.2f} wall={d4:.2f}s json={parsed}", flush=True)

    prefix = "System rule: Always answer concisely. " + ("Background detail about Opteron 6328 Piledriver cache lines. " * 40)
    m_turn1 = [{"role": "user", "content": prefix + " What CPU family is mentioned?"}]
    r5a, d5a = chat(args.port, args.model, m_turn1, 64, disable_thinking=True)
    t5a = r5a.get("timings", {})
    m_turn2 = m_turn1 + [
        {"role": "assistant", "content": r5a["choices"][0]["message"].get("content", "")},
        {"role": "user", "content": "And what model number?"},
    ]
    r5b, d5b = chat(args.port, args.model, m_turn2, 64, disable_thinking=True)
    t5b = r5b.get("timings", {})
    print(
        f"MULTITURN_1: prompt={r5a['usage']['prompt_tokens']} pp_tps={t5a.get('prompt_per_second', 0):.2f} "
        f"cache_n={t5a.get('cache_n', 0)} wall={d5a:.2f}s",
        flush=True,
    )
    print(
        f"MULTITURN_2: prompt={r5b['usage']['prompt_tokens']} cache_n={t5b.get('cache_n', 0)} "
        f"reprocessed={t5b.get('cache_reprocessed_n', 0)} tg_tps={t5b.get('predicted_per_second', 0):.2f} "
        f"wall={d5b:.2f}s out={r5b['choices'][0]['message'].get('content', '')!r}",
        flush=True,
    )


if __name__ == "__main__":
    main()
