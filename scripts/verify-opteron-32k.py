#!/usr/bin/env python3
import argparse
import json
import time
import urllib.request


def call(port: int, messages, max_tokens: int = 32, schema=None):
    body = {
        "model": "aion",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if schema is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "lusi", "strict": True, "schema": schema},
        }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=800) as r:
        res = json.loads(r.read())
    dt = time.monotonic() - t0
    txt = res["choices"][0]["message"]["content"]
    tim = res.get("timings", {})
    usg = res.get("usage", {})
    return txt, tim, usg, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18092)
    ap.add_argument("--repeats", type=int, default=1750)
    args = ap.parse_args()

    hay = (
        "Secret project code: FALCON-7391.\n\n"
        + ("The archive catalog records seasonal river measurements and timber shipments across valley settlements. " * args.repeats)
    )
    prompt_needle = hay + "\n\nQuestion: What is the exact secret project code mentioned at the very beginning? Reply with only the code."
    txt, tim, usg, dt = call(args.port, [{"role": "user", "content": prompt_needle}], max_tokens=24)
    print(
        f"25K_NEEDLE: prompt_tok={usg.get('prompt_tokens')} gen_tok={usg.get('completion_tokens')} "
        f"pp_tps={tim.get('prompt_per_second', 0):.2f} tg_tps={tim.get('predicted_per_second', 0):.2f} "
        f"wall={dt:.2f}s out={txt!r}",
        flush=True,
    )
    assert "FALCON-7391" in txt, f"Needle failed: {txt}"

    schema = {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "enum": ["sensors", "status", "bench"]},
            "node": {"type": "integer"},
        },
        "required": ["tool", "node"],
        "additionalProperties": False,
    }
    prompt_json = hay + "\n\nDispatch a tool call to check CPU sensors on node 2."
    txt2, tim2, usg2, dt2 = call(args.port, [{"role": "user", "content": prompt_json}], max_tokens=32, schema=schema)
    parsed = json.loads(txt2)
    print(
        f"25K_LUSI_JSON: prompt_tok={usg2.get('prompt_tokens')} gen_tok={usg2.get('completion_tokens')} "
        f"pp_tps={tim2.get('prompt_per_second', 0):.2f} tg_tps={tim2.get('predicted_per_second', 0):.2f} "
        f"wall={dt2:.2f}s json={parsed}",
        flush=True,
    )


if __name__ == "__main__":
    main()
