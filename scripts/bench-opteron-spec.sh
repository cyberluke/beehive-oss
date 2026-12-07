#!/usr/bin/env bash
set -euo pipefail

BIN="${BEEHIVE_BIN:-$HOME/build-opt-full/bin/beehive-server}"
MODEL="${BEEHIVE_MODEL:-$HOME/beellama-bench-models/Aion-1.0-Instruct-2.3B-Abliterated-Q4_K_M.gguf}"
PORT="${BEEHIVE_PORT:-18091}"

pkill -x beehive-server 2>/dev/null || true
sleep 0.5

run_srv_test() {
    local tag="$1"
    shift
    "$BIN" --no-beehive -m "$MODEL" -c 2048 --port "$PORT" --host 127.0.0.1 "$@" > "/tmp/srv_${tag}.log" 2>&1 &
    local spid=$!
    trap "kill $spid 2>/dev/null || true" RETURN

    for _ in $(seq 1 60); do
        if curl -sf "http://127.0.0.1:${PORT}/health" | grep -q ok; then
            break
        fi
        sleep 0.5
    done

    python3 - "$tag" "$PORT" << 'PYEOF'
import json, sys, time, urllib.request

tag, port = sys.argv[1], sys.argv[2]
prompts = [
    ("prose", "Explain how memory controllers work in dual-socket NUMA systems.", None),
    ("code", "Repeat and extend this Python function 6 times with incrementing ids:\ndef handler_0(x):\n    return x * 2 + 1\ndef handler_1(x):\n    return x * 2 + 1\ndef handler_2(x):\n", None),
    ("lusi_json", "Dispatch a tool call to search CPU temperature sensors.", {
        "type": "object",
        "properties": {"tool": {"type": "string", "enum": ["sensors", "status", "bench"]}, "node": {"type": "integer"}},
        "required": ["tool", "node"],
        "additionalProperties": False,
    }),
]
for name, prompt, schema in prompts:
    body = {
        "model": "aion",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 64,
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
    with urllib.request.urlopen(req, timeout=120) as r:
        res = json.loads(r.read())
    dt = time.monotonic() - t0
    t = res.get("timings", {})
    u = res.get("usage", {})
    tok = u.get("completion_tokens", 0)
    tps = t.get("predicted_per_second", 0.0)
    print(f"{tag:18s} | {name:9s} | tok={tok:3d} | pred_tps={tps:6.2f} | wall={dt:5.2f}s", flush=True)
PYEOF

    kill "$spid" 2>/dev/null || true
    wait "$spid" 2>/dev/null || true
    trap - RETURN
}

run_srv_test "dense_none"
run_srv_test "ngram_mod_dm2" --spec-type ngram-mod --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-max 2 --spec-ngram-mod-n-min 1 --spec-dm-controller off
run_srv_test "ngram_mod_dm4" --spec-type ngram-mod --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-max 4 --spec-ngram-mod-n-min 1 --spec-dm-controller off
run_srv_test "ngram_mod_dm8" --spec-type ngram-mod --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-max 8 --spec-ngram-mod-n-min 1 --spec-dm-controller off
run_srv_test "ngram_mod_dm16" --spec-type ngram-mod --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-max 16 --spec-ngram-mod-n-min 1 --spec-dm-controller off
run_srv_test "ngram_mod_adapt" --spec-type ngram-mod --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-max 16 --spec-ngram-mod-n-min 1 --spec-dm-controller profit
run_srv_test "ngram_cache_adapt" --spec-type ngram-cache --spec-dm-controller profit
run_srv_test "ngram_sim_adapt" --spec-type ngram-simple --spec-ngram-simple-size-n 8 --spec-ngram-simple-size-m 8 --spec-dm-controller profit
run_srv_test "ngram_mapk4v_adapt" --spec-type ngram-map-k4v --spec-ngram-map-k4v-size-n 8 --spec-ngram-map-k4v-size-m 8 --spec-dm-controller profit

echo "--- Adaptive DM log excerpt (ngram_mod_adapt) ---"
grep -E "adaptive draft-max" /tmp/srv_ngram_mod_adapt.log | tail -n 15 || true
