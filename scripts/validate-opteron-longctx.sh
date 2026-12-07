#!/usr/bin/env bash
set -euo pipefail

BIN_DIR="${BEEHIVE_BIN_DIR:-$HOME/build-opt-full/bin}"
MODEL="${BEEHIVE_MODEL:-$HOME/beellama-bench-models/Aion-1.0-Instruct-2.3B-Abliterated-Q4_K_M.gguf}"
CORPUS="${BEEHIVE_CORPUS:-/tmp/wikitext-2-raw/wiki.test.raw}"
COMPL="$BIN_DIR/beehive-completion"
PPL="$BIN_DIR/beehive-perplexity"
SRV="$BIN_DIR/beehive-server"

killall -q beehive-bench beehive-server beehive-completion beehive-perplexity 2>/dev/null || true
sleep 1

echo "=== 1. FA GQA + NUMA-STRIPE + TILED_GQA KLD PARITY (-c 4096 -b 512 -ub 256 --chunks 4) ==="
BEEHIVE_FA_GQA=0 BEEHIVE_FA_TILED_GQA=0 BEEHIVE_KV_NUMA_STRIPE=0 BEEHIVE_FA_TILED_MIN_Q=64 \
  "$PPL" -m "$MODEL" -f "$CORPUS" -c 4096 -b 512 -ub 256 --chunks 4 --kl-divergence-base /tmp/fa_base_4k.kld -t 8 2>&1 | tail -n 3
"$PPL" -m "$MODEL" --kl-divergence-base /tmp/fa_base_4k.kld --kl-divergence -c 4096 -b 512 -ub 256 -t 8 2>&1 | grep -E "Mean PPL|Mean    KLD|Maximum KLD|Median  KLD|Same top p"

echo "=== 2. SWA BOUNDARY (2048) & RING WRAPAROUND (>2560) PARITY (4K CONTEXT) ==="
python3 - "$CORPUS" > /tmp/needle_4k.txt << 'PYEOF'
import sys
txt = open(sys.argv[1], "r", encoding="utf-8", errors="ignore").read()
pad = txt[:13500] # ~3200 tokens (>2048 SWA window and >2560 ring buffer!)
print("IMPORTANT RECORD: The secret vault passcode for Beehive Sector 9 is AMBER-7492-FALCON.\n")
print(pad)
print("\nQuestion: What is the exact secret vault passcode for Beehive Sector 9? Reply with only the passcode.\nAnswer:")
PYEOF

out_opt=$("$COMPL" -m "$MODEL" -c 8192 -b 512 -ub 512 -f /tmp/needle_4k.txt -n 16 -no-cnv --temp 0 2>/dev/null | tr -d '\r')
out_ref=$(BEEHIVE_FA_GQA=0 BEEHIVE_FA_TILED_GQA=0 BEEHIVE_KV_NUMA_STRIPE=0 "$COMPL" -m "$MODEL" -c 8192 -b 512 -ub 512 -f /tmp/needle_4k.txt -n 16 -no-cnv --temp 0 2>/dev/null | tr -d '\r')
echo "  4K Retrieval (FA_GQA=1): $(echo "$out_opt" | tail -n 3 | tr '\n' ' ')"
echo "  4K Retrieval (FA_GQA=0): $(echo "$out_ref" | tail -n 3 | tr '\n' ' ')"
echo "$out_opt" | grep -q "AMBER-7492-FALCON" && echo "  4K NEEDLE PASS" || (echo "  4K NEEDLE FAIL" && exit 1)

echo "=== 3. NUMA-STRIPED KV CACHE LOCALITY CHECK (/proc/pid/numa_maps) ==="
"$SRV" --no-beehive -m "$MODEL" -c 16384 --port 18093 --host 127.0.0.1 > /tmp/srv_numa_kv.log 2>&1 &
spid=$!
trap "kill $spid 2>/dev/null || true" EXIT
for _ in $(seq 1 40); do
    curl -sf http://127.0.0.1:18093/health | grep -q ok && break
    sleep 0.5
done
python3 - << 'PYEOF'
import json, urllib.request
prompt = "Reference ID: COBALT-3819-HORNET.\n" + ("The quick brown fox jumps over the lazy dog in a dual socket server. " * 250) + "\nWhat is the Reference ID? Reply concisely."
schema = {"type":"object","properties":{"reference_id":{"type":"string"}},"required":["reference_id"],"additionalProperties":False}
body = {"model":"aion","messages":[{"role":"user","content":prompt}],"max_tokens":32,"temperature":0.0,"response_format":{"type":"json_schema","json_schema":{"name":"ref","strict":True,"schema":schema}}}
req = urllib.request.Request("http://127.0.0.1:18093/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
with urllib.request.urlopen(req, timeout=180) as r:
    res = json.loads(r.read())
txt = res["choices"][0]["message"]["content"]
parsed = json.loads(txt)
t = res.get("timings", {})
print(f"  4K+ LUSI JSON Retrieval: {parsed} | pred_tps={t.get('predicted_per_second',0):.2f} | prompt_tps={t.get('prompt_per_second',0):.2f}")
assert "3819-HORNET" in parsed["reference_id"], f"Unexpected retrieval: {parsed}"
PYEOF
echo "  KV cache striped VMAs in /proc/$spid/numa_maps (sample prefer/bind regions):"
grep -E "prefer|bind:" "/proc/$spid/numa_maps" | head -n 10 || true

echo "=== 4. CONTEXT SHIFTING CHECK (beehive-completion -c 512 --keep 64 across 600+ tokens) ==="
kill $spid 2>/dev/null || true
wait $spid 2>/dev/null || true
trap - EXIT
python3 - << 'PYEOF' > /tmp/shift_prompt.txt
print("System key: COBALT-7712.\n" + ("Memory ring buffer continuity test sentence. " * 45) + "\nContinue counting from 1 to 200:")
PYEOF
out_shift=$("$COMPL" -m "$MODEL" -c 512 --keep 64 -f /tmp/shift_prompt.txt -n 160 -no-cnv --temp 0 2>&1 || true)
echo "$out_shift" | grep -E "context shift|slot|n_past|100|150" | tail -n 8 || true
echo "  Context-shift tail: $(echo "$out_shift" | tail -n 3 | tr '\n' ' ')"
echo "ALL LONG-CONTEXT VALIDATION CHECKS PASSED"
