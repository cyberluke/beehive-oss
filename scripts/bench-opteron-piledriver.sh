#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

BASE_BIN="${HOME}/build-base-dl/bin/llama-bench"
BDVER2_BASE_BIN="${HOME}/build-base-bdver2/bin/llama-bench"
OPT_DL_BIN="${HOME}/build-opt-dl/bin/beehive-bench"
MODEL_05B="${HOME}/beellama-bench-models/qwen2.5-0.5b-instruct-q8_0.gguf"
MODEL_15B="${HOME}/beellama-bench-models/qwen2.5-1.5b-instruct-q8_0.gguf"
MODEL_4B="${HOME}/beellama-bench-models/Qwen3.5-4B-3D-Coder-MTP.Q4_K_S.gguf"

echo "=== 0. SYSTEM & THERMAL SNAPSHOT ==="
uptime
lscpu | grep -E "Model name|Socket|NUMA|Core|CPU\(s\)|Flags"
numactl --hardware
sensors 2>/dev/null | head -n 20 || true

echo "=== 1. ISA BINARY VERIFICATION (libggml-cpu-piledriver.so) ==="
PILED_SO="${HOME}/build-opt-dl/bin/libggml-cpu-piledriver.so"
echo "XOP / FMA4 / FMA3 / F16C instruction counts:"
for pat in "vpmadcswd" "vfmadd" "vcvtph2ps" "vpmaddubsw" "vpsignb" "vfmacc"; do
    cnt=$(objdump -d "$PILED_SO" | grep -c "$pat" || true)
    echo "  $pat: $cnt"
done
echo "Disallowed AVX2/AVX512/VNNI/AMX instruction check:"
bad=$(objdump -d "$PILED_SO" | grep -E "vpermd|vpdpbusd|vpmaddubsw.*%ymm|vpmaddwd.*%ymm|vpaddd.*%ymm|tdpb|zmm" | wc -l || true)
echo "  disallowed_avx2_avx512_vnni_amx_count=$bad"

echo "=== 2. WORKER MATRIX ON OPT-DL (0.5B Q8_0, repack4x4, --poll 0) ==="
"$OPT_DL_BIN" -m "$MODEL_05B" -p 128 -n 32 -r 3 -t 1,2,4,8,12,16 --poll 0

echo "=== 3. 4-WORKER SOCKET SPREAD vs SINGLE SOCKET (0.5B Q8_0) ==="
echo "--- 4 workers single socket (0x55 = cpus 0,2,4,6) ---"
"$OPT_DL_BIN" -m "$MODEL_05B" -p 128 -n 32 -r 3 -t 4 -C 0x55 --cpu-strict 1 --poll 0
echo "--- 4 workers dual socket NUMA spread (0x1111 = cpus 0,4,8,12) ---"
"$OPT_DL_BIN" -m "$MODEL_05B" -p 128 -n 32 -r 3 -t 4 -C 0x1111 --cpu-strict 1 --poll 0

echo "=== 4. 8-WORKER CMT SPREAD vs 4-CU COLLISION vs UNPINNED (0.5B Q8_0) ==="
echo "--- 8 workers across 8 CUs (default policy) ---"
"$OPT_DL_BIN" -m "$MODEL_05B" -p 128 -n 32 -r 3 --poll 0
echo "--- 8 workers across only 4 CUs (0x0F0F = both siblings on CUs 0,1,4,5) ---"
"$OPT_DL_BIN" -m "$MODEL_05B" -p 128 -n 32 -r 3 -t 8 -C 0x0F0F --cpu-strict 1 --poll 0
echo "--- 8 workers unpinned (BEEHIVE_PILEDRIVER_CMT=0) ---"
BEEHIVE_PILEDRIVER_CMT=0 "$OPT_DL_BIN" -m "$MODEL_05B" -p 128 -n 32 -r 3 -t 8 --poll 0

echo "=== 5. NUMA MEMORY POLICY (1.5B Q8_0) ==="
echo "--- Default (auto interleave + cmt_spread) ---"
"$OPT_DL_BIN" -m "$MODEL_15B" -p 128 -n 32 -r 2 --poll 0
echo "--- numactl --membind=0 (single-node memory bottleneck) ---"
numactl --membind=0 "$OPT_DL_BIN" -m "$MODEL_15B" -p 128 -n 32 -r 2 --poll 0
echo "--- numactl --interleave=all ---"
numactl --interleave=all "$OPT_DL_BIN" -m "$MODEL_15B" -p 128 -n 32 -r 2 --poll 0

echo "=== 6. KERNEL MATRIX (0.5B Q8_0 & 1.5B Q8_0: off vs repack4x4 vs repack4x8) ==="
for m in "$MODEL_05B" "$MODEL_15B"; do
    echo ">>> Model: $(basename "$m")"
    GGML_WUKONG_CPU=off       "$OPT_DL_BIN" -m "$m" -p 128 -n 32 -r 2 --poll 0
    GGML_WUKONG_CPU=repack4x4 "$OPT_DL_BIN" -m "$m" -p 128 -n 32 -r 2 --poll 0
    GGML_WUKONG_CPU=repack4x8 "$OPT_DL_BIN" -m "$m" -p 128 -n 32 -r 2 --poll 0
done

echo "=== 7. Q4_K_S WORKLOAD (4B) & LONGER CONTEXT (pp512 tg64 on 0.5B) ==="
"$OPT_DL_BIN" -m "$MODEL_4B" -p 128 -n 32 -r 2 --poll 0
"$OPT_DL_BIN" -m "$MODEL_05B" -p 512 -n 64 -r 2 --poll 0

echo "=== 8. XOP vs NO_XOP vs FMA4 KERNEL A/B ==="
for cfg in "XOP_FMA3:" "NO_XOP_FMA3:-DGGML_WUKONG_NO_XOP" "XOP_FMA4:-DGGML_WUKONG_USE_FMA4"; do
    name="${cfg%%:*}"
    flag="${cfg#*:}"
    bdir="/tmp/ab_${name}"
    cmake -S ~/beellama-opt -B "$bdir" \
        -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_VULKAN=OFF \
        -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
        -DLLAMA_LLGUIDANCE=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
        -DCMAKE_CXX_FLAGS="$flag" -DCMAKE_C_FLAGS="$flag" >/dev/null
    cmake --build "$bdir" -j8 --target ggml-cpu-piledriver llama-bench >/dev/null
    echo "--- $name ---"
    GGML_WUKONG_CPU=repack4x4 "${bdir}/bin/beehive-bench" -m "$MODEL_05B" -p 128 -n 32 -r 3 --poll 0
    rm -rf "$bdir"
done
