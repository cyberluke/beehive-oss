#!/usr/bin/env bash
set -euo pipefail

BENCH="${BEEHIVE_BENCH:-$HOME/build-opt-full/bin/beehive-bench}"
COMPL="${BEEHIVE_COMPLETION:-$HOME/build-opt-full/bin/beehive-completion}"
MODELS="$HOME/beellama-bench-models"
AION_Q4M="$MODELS/Aion-1.0-Instruct-2.3B-Abliterated-Q4_K_M.gguf"
AION_Q3M="$MODELS/Aion-1.0-Instruct-2.3B-Abliterated-Q3_K_M.gguf"

echo "=== HARDWARE & LOAD SNAPSHOT ==="
uptime
lscpu | grep -E "Model name|CPU\(s\)|NUMA|Flags|MHz" || true
numactl --hardware 2>/dev/null | head -n 12 || true

echo ""
echo "=== ISOLATED & CUMULATIVE ABLATION ON AION 2.3B Q4_K_M (pp128, tg32) ==="
run_cfg() {
    local label="$1"
    shift
    echo "--- $label ---"
    env "$@" "$BENCH" -m "$AION_Q4M" -p 128 -n 32 -r 3 2>&1 | grep -E "pp128|tg32"
}

run_cfg "0_baseline_native_flat" \
    GGML_WUKONG_Q4K=off GGML_WUKONG_Q6K=off \
    BEEHIVE_HIER_BARRIER=0 BEEHIVE_INTRA_NUMA_STEAL=0 \
    BEEHIVE_BARRIER_ELISION=0 BEEHIVE_SRC1_CACHE=0 BEEHIVE_NUMA_TP=0
run_cfg "1_plus_track1_hier_steal" \
    GGML_WUKONG_Q4K=off GGML_WUKONG_Q6K=off \
    BEEHIVE_HIER_BARRIER=1 BEEHIVE_INTRA_NUMA_STEAL=1 \
    BEEHIVE_BARRIER_ELISION=0 BEEHIVE_SRC1_CACHE=0 BEEHIVE_NUMA_TP=0
run_cfg "2_plus_track2_elision_src1_tp" \
    GGML_WUKONG_Q4K=off GGML_WUKONG_Q6K=off \
    BEEHIVE_HIER_BARRIER=1 BEEHIVE_INTRA_NUMA_STEAL=1 \
    BEEHIVE_BARRIER_ELISION=1 BEEHIVE_SRC1_CACHE=1 BEEHIVE_NUMA_TP=1
run_cfg "3_plus_q4k4x4_only" \
    GGML_WUKONG_Q4K=4x4 GGML_WUKONG_Q6K=off \
    BEEHIVE_HIER_BARRIER=1 BEEHIVE_INTRA_NUMA_STEAL=1 \
    BEEHIVE_BARRIER_ELISION=1 BEEHIVE_SRC1_CACHE=1 BEEHIVE_NUMA_TP=1
run_cfg "4_full_auto_default" \
    BEEHIVE_PREFETCH=nta

echo ""
echo "=== FULL TRACE BREAKDOWN (FULL AUTO DEFAULT) ==="
BEEHIVE_TRACE=1 "$COMPL" -m "$AION_Q4M" -p "Explain NUMA:" -n 6 -no-cnv --temp 0 2>&1 | grep "TRACE\[" || true

echo ""
echo "=== CONTEXT SCALING (Aion Q4_K_M: c=512, 4096, 8192, 32768) ==="
for d in 0 4096 8192 32768; do
    echo "--- depth=$d ---"
    "$BENCH" -m "$AION_Q4M" -p 128 -n 32 -d "$d" -r 2 2>&1 | grep -E "pp128|tg32"
done

echo ""
echo "=== MULTI-MODEL SUITE (pp128, tg32, tg128) ==="
for m in \
    "$AION_Q4M" \
    "$AION_Q3M" \
    "$MODELS/qwen2.5-0.5b-instruct-q8_0.gguf" \
    "$MODELS/qwen2.5-1.5b-instruct-q8_0.gguf" \
    "$MODELS/Qwen3.5-4B-3D-Coder-MTP.Q4_K_S.gguf"; do
    if [ -f "$m" ]; then
        echo "--- $(basename "$m") ---"
        "$BENCH" -m "$m" -p 128,512 -n 32,128 -r 2 2>&1 | grep -E "pp128|pp512|tg32|tg128"
    fi
done
