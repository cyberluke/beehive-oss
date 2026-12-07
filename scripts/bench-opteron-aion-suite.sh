#!/usr/bin/env bash
set -euo pipefail

BIN="${HOME}/build-opt-full/bin"
MODEL="${HOME}/beellama-bench-models/Aion-1.0-Instruct-2.3B-Abliterated-Q4_K_M.gguf"

echo "=== 1. STANDARD TEXT BENCHMARK (zero flags: Q4_K 4x4 + auto load_mode=none + NUMA shard + poll=0) ==="
"${BIN}/beehive-bench" -m "$MODEL" -p 128 -n 32 -r 3

echo "=== 2. GRAMMAR SPARSE PROJECTION & LLG FF_TOKENS (beehive-server JSON tool call) ==="
run_json_bench() {
    local label="$1"
    local sparse="$2"
    local ff="$3"
    local port=18131
    BEEHIVE_SPARSE_GRAMMAR="$sparse" BEEHIVE_LLG_FF="$ff" \
        "${BIN}/beehive-server" --host 127.0.0.1 --port "$port" -c 1024 > "/tmp/bh_${label}.log" 2>&1 &
    local sp=$!
    trap "kill $sp 2>/dev/null || true" RETURN
    for _ in $(seq 1 40); do
        if curl -sf "http://127.0.0.1:${port}/health" | grep -q "ok"; then break; fi
        sleep 0.5
    done
    curl -sf -X POST "http://127.0.0.1:${port}/v1/beehive/assemblies" \
        -H "Content-Type: application/json" \
        -d "{\"models\":[{\"id\":\"aion\",\"path\":\"${MODEL}\"}],\"context_length\":1024}" > /dev/null

    python3 - << PY
import json, time, urllib.request
payload = json.dumps({
    "model": "aion",
    "messages": [{"role": "user", "content": "Emit a valid tool call JSON with tool, path, threads, kernel, and status fields."}],
    "max_tokens": 64,
    "temperature": 0,
    "response_format": {
        "type": "json_schema",
        "json_schema": {
            "name": "tool_call",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "tool": {"type": "string"},
                    "path": {"type": "string"},
                    "threads": {"type": "integer"},
                    "kernel": {"type": "string"},
                    "status": {"type": "string"}
                },
                "required": ["tool", "path", "threads", "kernel", "status"],
                "additionalProperties": False
            }
        }
    }
}).encode()

for run in range(1, 4):
    t0 = time.monotonic()
    req = urllib.request.Request("http://127.0.0.1:${port}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=60).read())
    dt = time.monotonic() - t0
    tm = r.get("timings", {})
    txt = r["choices"][0]["message"]["content"]
    print(f"  [$label] run={run} wall={dt:.2f}s pp={tm.get('prompt_per_second',0):.2f} tg={tm.get('predicted_per_second',0):.2f} n_gen={tm.get('predicted_n',0)} reply={txt}")
PY
    kill "$sp" 2>/dev/null || true
    wait "$sp" 2>/dev/null || true
    rm -f "/tmp/bh_${label}.log"
}

run_json_bench "BASE_OFF"   0 0
run_json_bench "SPARSE_ON"  1 0
run_json_bench "SPARSE_FF"  1 1

echo "=== 3. DRAFTLESS SPECULATIVE DECODING (ngram-mod draft_max=2,4,8,16) ==="
run_spec_bench() {
    local dm="$1"
    local port=18132
    local extra=()
    if [ "$dm" != "0" ]; then
        extra=(--spec-type ngram-mod --spec-draft-n-max "$dm")
    fi
    "${BIN}/beehive-server" --host 127.0.0.1 --port "$port" -c 1024 "${extra[@]}" > "/tmp/bh_spec_${dm}.log" 2>&1 &
    local sp=$!
    trap "kill $sp 2>/dev/null || true" RETURN
    for _ in $(seq 1 40); do
        if curl -sf "http://127.0.0.1:${port}/health" | grep -q "ok"; then break; fi
        sleep 0.5
    done
    curl -sf -X POST "http://127.0.0.1:${port}/v1/beehive/assemblies" \
        -H "Content-Type: application/json" \
        -d "{\"models\":[{\"id\":\"aion\",\"path\":\"${MODEL}\"}],\"context_length\":1024}" > /dev/null

    python3 - << PY
import json, time, urllib.request
prompt = (
    "Here is the worker config template:\n"
    "worker_0: cpu=0 numa=0 cu=0 kernel=q4_k_4x4 poll=0\n"
    "worker_1: cpu=4 numa=1 cu=2 kernel=q4_k_4x4 poll=0\n"
    "Continue listing worker_2, worker_3, worker_4, worker_5, worker_6, worker_7 in the exact same format."
)
payload = json.dumps({
    "model": "aion",
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 96,
    "temperature": 0
}).encode()

for run in range(1, 3):
    t0 = time.monotonic()
    req = urllib.request.Request("http://127.0.0.1:${port}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=60).read())
    dt = time.monotonic() - t0
    tm = r.get("timings", {})
    n_gen = tm.get("predicted_n", 0)
    print(f"  [ngram-mod dm=$dm] run={run} wall={dt:.2f}s eff_tok_s={n_gen/dt:.2f} reported_tg={tm.get('predicted_per_second',0):.2f} n_gen={n_gen}")
PY
    grep -iE "draft|accept" "/tmp/bh_spec_${dm}.log" | tail -n 3 || true
    kill "$sp" 2>/dev/null || true
    wait "$sp" 2>/dev/null || true
    rm -f "/tmp/bh_spec_${dm}.log"
}

for dm in 0 2 4 8 16; do
    run_spec_bench "$dm"
done

echo "=== 4. STRICT LUSI TOOL-DISPATCH JSON SCHEMA (enum + int + bool: OFF vs SPARSE+FF) ==="
run_lusi_bench() {
    local label="$1"
    local sparse="$2"
    local ff="$3"
    local port=18133
    BEEHIVE_SPARSE_GRAMMAR="$sparse" BEEHIVE_LLG_FF="$ff" \
        "${BIN}/beehive-server" --host 127.0.0.1 --port "$port" -c 1024 > "/tmp/bh_lusi_${label}.log" 2>&1 &
    local sp=$!
    trap "kill $sp 2>/dev/null || true" RETURN
    for _ in $(seq 1 40); do
        if curl -sf "http://127.0.0.1:${port}/health" | grep -q "ok"; then break; fi
        sleep 0.5
    done
    curl -sf -X POST "http://127.0.0.1:${port}/v1/beehive/assemblies" \
        -H "Content-Type: application/json" \
        -d "{\"models\":[{\"id\":\"aion\",\"path\":\"${MODEL}\"}],\"context_length\":1024}" > /dev/null
    python3 - << PY
import json, time, urllib.request
payload = json.dumps({
    "model": "aion",
    "messages": [{"role": "user", "content": "Select cpu_piledriver backend with 8 threads and q4_k_m quant, confirm true."}],
    "max_tokens": 64,
    "temperature": 0,
    "response_format": {
        "type": "json_schema",
        "json_schema": {
            "name": "lusi_launch",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["start_inference", "stop_inference", "benchmark", "status"]},
                    "backend": {"type": "string", "enum": ["cpu_piledriver", "cpu_avx2", "cuda", "vulkan"]},
                    "threads": {"type": "integer"},
                    "quant": {"type": "string", "enum": ["q4_k_m", "q8_0", "q6_k", "kvarn4"]},
                    "confirm": {"type": "boolean"}
                },
                "required": ["action", "backend", "threads", "quant", "confirm"],
                "additionalProperties": False
            }
        }
    }
}).encode()
for run in range(1, 4):
    t0 = time.monotonic()
    req = urllib.request.Request("http://127.0.0.1:${port}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=60).read())
    dt = time.monotonic() - t0
    tm = r.get("timings", {})
    n_gen = tm.get("predicted_n", 0)
    print(f"  [$label] run={run} wall={dt:.2f}s eff_tok_s={n_gen/dt:.2f} tg={tm.get('predicted_per_second',0):.2f} n_gen={n_gen} reply={r['choices'][0]['message']['content']}")
PY
    kill "$sp" 2>/dev/null || true
    wait "$sp" 2>/dev/null || true
    rm -f "/tmp/bh_lusi_${label}.log"
}
run_lusi_bench "LUSI_OFF"    0 0
run_lusi_bench "LUSI_SPARSE" 1 0
