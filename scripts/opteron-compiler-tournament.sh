#!/usr/bin/env bash
# ==============================================================================
# opteron-compiler-tournament.sh
#
# Reusable Pass II / Pass III compiler tournament, scheduler-flag ablation
# sweep, per-TU tuning, and Piledriver ASM microkernel benchmark harness for
# AMD Opteron 6328 (bdver2).
#
# Safety & invariants:
#   - Never alters system default /usr/bin/gcc or /usr/bin/g++.
#   - Verifies every staged compiler runs on Piledriver WITHOUT AVX2/BMI2.
#   - Passes -B/usr/lib/x86_64-linux-gnu for conda toolchains so system baseline
#     crt1.o is linked instead of x86-64-v3-stamped CRT objects.
#   - Audits every compiled libggml-cpu-piledriver.so and binary via objdump &
#     readelf (0 disallowed AVX2/AVX512/VNNI/BMI2/AMX; 0 x86-64-v3 ELF notes).
#   - Acquires /tmp/opteron_bench.lock (flock) before any benchmark run.
#   - Records loadavg, k10temp, frequency, and per-node free RAM before runs.
#
# Usage:
#   bash scripts/opteron-compiler-tournament.sh --stage-compilers
#   bash scripts/opteron-compiler-tournament.sh --build-matrix
#   bash scripts/opteron-compiler-tournament.sh --run-tournament
#   bash scripts/opteron-compiler-tournament.sh --sched-sweep gcc-13
#   bash scripts/opteron-compiler-tournament.sh --sched-sweep gcc-16
#   bash scripts/opteron-compiler-tournament.sh --sched-sweep conda-gcc-16
#   bash scripts/opteron-compiler-tournament.sh --sched-sweep clang-23
#   bash scripts/opteron-compiler-tournament.sh --per-tu-sweep gcc-13
#   bash scripts/opteron-compiler-tournament.sh --audit-only ~/build-tourney-gcc-13
# ==============================================================================
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
TOOLCHAIN_DIR="${TOOLCHAIN_DIR:-$HOME/toolchains}"
BUILD_ROOT="${BUILD_ROOT:-$HOME/tourney-builds}"
OUT_DIR="${OUT_DIR:-$HOME/tourney-results}"
LOCK_FILE="${LOCK_FILE:-/tmp/opteron_bench.lock}"
JOBS="${JOBS:-8}"
REPS="${REPS:-5}"

MODELS_DIR="${MODELS_DIR:-$HOME/beellama-bench-models}"
MODEL_AION_Q4="${MODEL_AION_Q4:-$MODELS_DIR/Aion-1.0-Instruct-2.3B-Abliterated-Q4_K_M.gguf}"
MODEL_AION_Q3="${MODEL_AION_Q3:-$MODELS_DIR/Aion-1.0-Instruct-2.3B-Abliterated-Q3_K_M.gguf}"
MODEL_QWEN_Q8="${MODEL_QWEN_Q8:-$MODELS_DIR/qwen2.5-0.5b-instruct-q8_0.gguf}"

MODE=""
SWEEP_COMPILER="gcc-13"
AUDIT_TARGET=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --stage-compilers) MODE="stage"; shift ;;
        --build-matrix)    MODE="build"; shift ;;
        --run-tournament)  MODE="run"; shift ;;
        --sched-sweep)     MODE="sweep"; SWEEP_COMPILER="${2:-gcc-13}"; shift 2 ;;
        --per-tu-sweep)    MODE="tu_sweep"; SWEEP_COMPILER="${2:-gcc-13}"; shift 2 ;;
        --audit-only)      MODE="audit"; AUDIT_TARGET="${2:-}"; shift 2 ;;
        --reps)            REPS="${2:-5}"; shift 2 ;;
        --jobs)            JOBS="${2:-8}"; shift 2 ;;
        -h|--help)
            sed -n '2,31p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -z "$MODE" ]]; then
    echo "Specify one of: --stage-compilers | --build-matrix | --run-tournament | --sched-sweep <cc> | --per-tu-sweep <cc> | --audit-only <dir>" >&2
    exit 2
fi

mkdir -p "$TOOLCHAIN_DIR" "$BUILD_ROOT" "$OUT_DIR"

# ------------------------------------------------------------------------------
# ISA Binary Audit (strict bdver2 + ELF note safety gate)
# ------------------------------------------------------------------------------
audit_binary_isa() {
    local bin="$1"
    if [[ ! -f "$bin" ]]; then
        echo "  [ISA-AUDIT] MISSING: $bin" >&2
        return 1
    fi

    if [[ -f "$REPO_DIR/scripts/audit-bdver2-isa.py" ]] && command -v python3 >/dev/null 2>&1; then
        python3 "$REPO_DIR/scripts/audit-bdver2-isa.py" "$bin" || return 1
    fi

    local bad_avx2 bad_bmi2 bad_avx512 bad_vnni bad_elf_v3
    bad_avx2=$(objdump -d "$bin" | grep -E "vpermd|vpermps|vpermq|vpermpd|vpgather|vpmaskmovd|vpmaddubsw.*%ymm|vpmaddwd.*%ymm|vpaddd.*%ymm|vpsignb.*%ymm|vmovdqu.*%ymm" | wc -l || true)
    bad_bmi2=$(objdump -d "$bin" | grep -E "\b(bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx)\b" | wc -l || true)
    bad_avx512=$(objdump -d "$bin" | grep -E "%zmm|kmov[bwqd]|vpternlog|vpopcntd" | wc -l || true)
    bad_vnni=$(objdump -d "$bin" | grep -E "vpdpbusd|vpdpbssd|vpdpwssd|tdpb" | wc -l || true)
    bad_elf_v3=$(readelf -n "$bin" 2>/dev/null | grep -Ec "x86-64-v3|x86-64-v4|AVX2" || true)

    local cnt_xop cnt_fma3 cnt_fma4 cnt_f16c cnt_vzero
    cnt_xop=$(objdump -d "$bin" | grep -cE "vpmadcswd|vpmacsdd|vpcmov|vprot|vpperm" || true)
    cnt_fma3=$(objdump -d "$bin" | grep -cE "vfmadd[123]{3}" || true)
    cnt_fma4=$(objdump -d "$bin" | grep -cE "vfmadd(ps|pd|ss|sd)\b" || true)
    cnt_f16c=$(objdump -d "$bin" | grep -cE "vcvtph2ps|vcvtps2ph" || true)
    cnt_vzero=$(objdump -d "$bin" | grep -c "vzeroupper" || true)

    echo "  [ISA-AUDIT] $(basename "$bin"): disallowed(avx2=$bad_avx2 bmi2=$bad_bmi2 avx512=$bad_avx512 vnni=$bad_vnni elf_v3=$bad_elf_v3) | used(xop=$cnt_xop fma3=$cnt_fma3 fma4=$cnt_fma4 f16c=$cnt_f16c vzeroupper=$cnt_vzero)"
    if (( bad_avx2 > 0 || bad_bmi2 > 0 || bad_avx512 > 0 || bad_vnni > 0 || bad_elf_v3 > 0 )); then
        echo "  [ISA-AUDIT] FAIL: disallowed instruction(s) or x86-64-v3 ELF note detected in $bin" >&2
        return 1
    fi
}

# ------------------------------------------------------------------------------
# Compiler discovery & non-AVX2 self-test
# ------------------------------------------------------------------------------
probe_compiler_pair() {
    local cc="$1"
    local cxx="$2"
    local label="$3"
    if [[ ! -x "$cc" ]] && ! command -v "$cc" >/dev/null 2>&1; then
        return 1
    fi
    if [[ ! -x "$cxx" ]] && ! command -v "$cxx" >/dev/null 2>&1; then
        return 1
    fi
    local ver
    if ! ver=$("$cc" --version 2>/dev/null | head -n 1); then
        echo "  [PROBE] $label ($cc) FAILED to execute (possible AVX2/BMI2 in compiler binary)" >&2
        return 1
    fi
    local crt_flag=""
    if [[ "$cc" == *"conda"* || "$cc" == *"mamba"* ]] && [[ -f /usr/lib/x86_64-linux-gnu/crt1.o ]]; then
        crt_flag="-B/usr/lib/x86_64-linux-gnu"
    fi
    if ! echo "int main(){return 0;}" | "$cxx" -x c++ - $crt_flag -march=bdver2 -mtune=bdver2 -mno-avx2 -mno-lwp -mprefer-vector-width=128 -o /tmp/bdver2_probe_$$ && /tmp/bdver2_probe_$$; then
        rm -f /tmp/bdver2_probe_$$
        echo "  [PROBE] $label ($cxx) failed -march=bdver2 compile/run test" >&2
        return 1
    fi
    rm -f /tmp/bdver2_probe_$$
    echo "  [PROBE] OK: $label -> $ver"
    return 0
}

discover_compilers() {
    local -n out_ref=$1
    out_ref=()

    # Format: label|cc|cxx|extra_cmake_flags
    local conda_crt=""
    if [[ -f /usr/lib/x86_64-linux-gnu/crt1.o ]]; then
        conda_crt="-B/usr/lib/x86_64-linux-gnu"
    fi

    local candidates=(
        "gcc-13|/usr/bin/gcc-13|/usr/bin/g++-13|"
        "gcc-14|/usr/bin/gcc-14|/usr/bin/g++-14|"
        "gcc-15|/usr/bin/gcc-15|/usr/bin/g++-15|"
        "gcc-16|/usr/bin/gcc-16|/usr/bin/g++-16|"
        "xpack-gcc-15|$TOOLCHAIN_DIR/xpack-gcc-15.2.0-1/bin/gcc|$TOOLCHAIN_DIR/xpack-gcc-15.2.0-1/bin/g++|"
        "conda-gcc-15|$TOOLCHAIN_DIR/mamba/envs/gcc15/bin/x86_64-conda-linux-gnu-gcc|$TOOLCHAIN_DIR/mamba/envs/gcc15/bin/x86_64-conda-linux-gnu-g++|$conda_crt"
        "conda-gcc-16|$TOOLCHAIN_DIR/mamba/envs/gcc16/bin/x86_64-conda-linux-gnu-gcc|$TOOLCHAIN_DIR/mamba/envs/gcc16/bin/x86_64-conda-linux-gnu-g++|$conda_crt"
        "clang-20|/usr/bin/clang-20|/usr/bin/clang++-20|"
        "clang-22|/usr/bin/clang-22|/usr/bin/clang++-22|"
        "clang-23|/usr/bin/clang-23|/usr/bin/clang++-23|"
        "llvm-23.1.7|$TOOLCHAIN_DIR/llvm-23.1.7/bin/clang|$TOOLCHAIN_DIR/llvm-23.1.7/bin/clang++|"
        "conda-clang-23|$TOOLCHAIN_DIR/mamba/envs/clang23/bin/clang|$TOOLCHAIN_DIR/mamba/envs/clang23/bin/clang++|$conda_crt"
    )

    for entry in "${candidates[@]}"; do
        IFS='|' read -r label cc cxx extra <<< "$entry"
        if probe_compiler_pair "$cc" "$cxx" "$label"; then
            out_ref+=("$entry")
        fi
    done
}

# ------------------------------------------------------------------------------
# Stage compilers (isolated, without touching system default gcc/g++)
# ------------------------------------------------------------------------------
stage_compilers() {
    echo "=== Staging Non-AVX2 Compilers for Ubuntu 24.04 Piledriver ==="
    echo "1) Apt candidates (gcc-14, clang-20):"
    if command -v sudo >/dev/null 2>&1; then
        sudo apt-get update -qq || true
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y gcc-14 g++-14 clang-20 lld-20 || true
    fi

    echo "2) Checking ppa:ubuntu-toolchain-r/test (gcc-15, gcc-16):"
    if command -v sudo >/dev/null 2>&1 && [[ ! -f /etc/apt/sources.list.d/ubuntu-toolchain-r-ubuntu-test-noble.sources ]]; then
        sudo add-apt-repository -y ppa:ubuntu-toolchain-r/test || true
        sudo apt-get update -qq || true
    fi
    if command -v sudo >/dev/null 2>&1; then
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y gcc-15 g++-15 || true
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y gcc-16 g++-16 || true
    fi

    echo "3) Checking apt.llvm.org (clang-23) or GitHub LLVM-23.1.7-Linux-X64:"
    if command -v sudo >/dev/null 2>&1 && apt-cache show clang-23 >/dev/null 2>&1; then
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y clang-23 lld-23 || true
    elif [[ ! -x "$TOOLCHAIN_DIR/llvm-23.1.7/bin/clang++" ]]; then
        local llvm_url="https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.7/LLVM-23.1.7-Linux-X64.tar.xz"
        local llvm_tar="$TOOLCHAIN_DIR/LLVM-23.1.7-Linux-X64.tar.xz"
        echo "  Downloading $llvm_url ..."
        curl -fL "$llvm_url" -o "$llvm_tar"
        mkdir -p "$TOOLCHAIN_DIR/llvm-23.1.7"
        tar -xf "$llvm_tar" -C "$TOOLCHAIN_DIR/llvm-23.1.7" --strip-components=1
        rm -f "$llvm_tar"
    fi

    echo "4) Checking xPack GCC 15.2.0 fallback if apt gcc-15 unavailable:"
    if ! command -v gcc-15 >/dev/null 2>&1 && [[ ! -x "$TOOLCHAIN_DIR/xpack-gcc-15.2.0-1/bin/gcc" ]]; then
        local xpack_url="https://github.com/xpack-dev-tools/gcc-xpack/releases/download/v15.2.0-1/xpack-gcc-15.2.0-1-linux-x64.tar.gz"
        local xpack_tar="$TOOLCHAIN_DIR/xpack-gcc-15.2.0-1-linux-x64.tar.gz"
        echo "  Downloading $xpack_url ..."
        curl -fL "$xpack_url" -o "$xpack_tar"
        mkdir -p "$TOOLCHAIN_DIR/xpack-gcc-15.2.0-1"
        tar -xzf "$xpack_tar" -C "$TOOLCHAIN_DIR/xpack-gcc-15.2.0-1" --strip-components=1
        rm -f "$xpack_tar"
    fi

    echo "=== Probing all staged compilers ==="
    local found=()
    discover_compilers found
    echo "Total usable compilers: ${#found[@]}"
}

# ------------------------------------------------------------------------------
# Build one tournament arm (DL piledriver variant + optional per-TU + ASM test)
# ------------------------------------------------------------------------------
build_arm() {
    local arm_name="$1"
    local cc="$2"
    local cxx="$3"
    local sched_flags="$4"
    local bdver2_asm="$5"
    local repack_flags="${6:-}"
    local ops_flags="${7:-}"
    local extra_sys_flags="${8:-}"

    local bdir="$BUILD_ROOT/$arm_name"
    local test_bdir="$BUILD_ROOT/${arm_name}-test"
    echo "=== Building arm: $arm_name (cc=$cc, sched='$sched_flags', repack='$repack_flags', ops='$ops_flags', bdver2_asm=$bdver2_asm) ==="

    local cmake_extra=()
    if [[ "$cc" == *"clang"* ]]; then
        if command -v lld >/dev/null 2>&1 || [[ -x "$(dirname "$cc")/lld" ]]; then
            cmake_extra+=(-DCMAKE_LINKER_TYPE=LLD)
        fi
    fi
    if [[ -n "$extra_sys_flags" ]]; then
        cmake_extra+=(
            "-DCMAKE_C_FLAGS=$extra_sys_flags"
            "-DCMAKE_CXX_FLAGS=$extra_sys_flags"
            "-DCMAKE_EXE_LINKER_FLAGS=$extra_sys_flags"
            "-DCMAKE_SHARED_LINKER_FLAGS=$extra_sys_flags"
        )
    fi

    cmake -S "$REPO_DIR" -B "$bdir" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER="$cc" \
        -DCMAKE_CXX_COMPILER="$cxx" \
        -DGGML_CUDA=OFF -DGGML_VULKAN=OFF \
        -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
        -DGGML_WUKONG_BDVER2_ASM="$bdver2_asm" \
        -DGGML_BDVER2_SCHED_FLAGS="$sched_flags" \
        -DGGML_BDVER2_REPACK_FLAGS="$repack_flags" \
        -DGGML_BDVER2_OPS_FLAGS="$ops_flags" \
        -DLLAMA_LLGUIDANCE=OFF -DLLAMA_CURL=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
        "${cmake_extra[@]}" >/dev/null

    cmake --build "$bdir" -j"$JOBS" --target ggml-cpu-piledriver llama-bench

    audit_binary_isa "$bdir/bin/libggml-cpu-piledriver.so"
    if [[ -f "$bdir/bin/beehive-bench" ]]; then
        audit_binary_isa "$bdir/bin/beehive-bench"
    elif [[ -f "$bdir/bin/llama-bench" ]]; then
        audit_binary_isa "$bdir/bin/llama-bench"
    fi

    if [[ "$bdver2_asm" == "ON" ]]; then
        cmake -S "$REPO_DIR" -B "$test_bdir" \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_C_COMPILER="$cc" \
            -DCMAKE_CXX_COMPILER="$cxx" \
            -DBUILD_SHARED_LIBS=OFF -DGGML_BACKEND_DL=OFF -DGGML_NATIVE=ON \
            -DGGML_CUDA=OFF -DGGML_VULKAN=OFF \
            -DGGML_WUKONG_BDVER2_ASM=ON \
            -DGGML_BDVER2_SCHED_FLAGS="$sched_flags" \
            -DGGML_BDVER2_REPACK_FLAGS="$repack_flags" \
            -DGGML_BDVER2_OPS_FLAGS="$ops_flags" \
            -DLLAMA_LLGUIDANCE=OFF -DLLAMA_CURL=OFF \
            -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
            "${cmake_extra[@]}" >/dev/null
        cmake --build "$test_bdir" -j"$JOBS" --target test-wukong-q8-kernels
        audit_binary_isa "$test_bdir/bin/test-wukong-q8-kernels"
    fi
}

# ------------------------------------------------------------------------------
# Health gate + locked benchmark execution
# ------------------------------------------------------------------------------
pre_bench_gate() {
    echo "=== Pre-benchmark Host Snapshot ==="
    uptime
    sensors 2>/dev/null | grep -E "temp1|power" | head -n 8 || true
    numactl --hardware 2>/dev/null | grep -E "node [0-9]+ free:" || true
    git -C "$REPO_DIR" rev-parse HEAD
}

bench_arm_models() {
    local arm_name="$1"
    local bdir="$BUILD_ROOT/$arm_name"
    local bench_bin="$bdir/bin/beehive-bench"
    if [[ ! -x "$bench_bin" ]]; then
        bench_bin="$bdir/bin/llama-bench"
    fi
    local csv_out="$OUT_DIR/results_${arm_name}.csv"
    : > "$csv_out"

    local test_bin="$BUILD_ROOT/${arm_name}-test/bin/test-wukong-q8-kernels"
    if [[ -x "$test_bin" ]]; then
        echo "  [TEST] $test_bin"
        "$test_bin" | tail -n 5
    fi

    for m in "$MODEL_AION_Q4" "$MODEL_AION_Q3" "$MODEL_QWEN_Q8"; do
        if [[ ! -f "$m" ]]; then
            echo "  [SKIP] missing model $m"
            continue
        fi
        local mbase
        mbase="$(basename "$m")"
        echo "  [BENCH] $arm_name | $mbase | pp128 tg32,128 r=$REPS"
        "$bench_bin" -m "$m" -p 128 -n 32,128 -r "$REPS" --poll 0 -o csv >> "$csv_out"

        if [[ "$arm_name" == *"bdver2asm"* ]]; then
            echo "  [BENCH] $arm_name | $mbase | GGML_WUKONG_CPU=bdver2_asm4x4"
            GGML_WUKONG_CPU=bdver2_asm4x4 "$bench_bin" -m "$m" -p 128 -n 32,128 -r "$REPS" --poll 0 -o csv >> "${csv_out%.csv}_asm.csv"
        fi
    done
}

resolve_compiler() {
    local want="$1"
    local -n out_cc=$2
    local -n out_cxx=$3
    local -n out_extra=$4
    local compilers=()
    discover_compilers compilers
    for entry in "${compilers[@]}"; do
        IFS='|' read -r label cc cxx extra <<< "$entry"
        if [[ "$label" == "$want" ]]; then
            out_cc="$cc"
            out_cxx="$cxx"
            out_extra="$extra"
            return 0
        fi
    done
    return 1
}

# ------------------------------------------------------------------------------
# Main dispatch
# ------------------------------------------------------------------------------
case "$MODE" in
    audit)
        if [[ -z "$AUDIT_TARGET" ]]; then
            echo "--audit-only requires a build directory or .so/.exe path" >&2
            exit 2
        fi
        if [[ -d "$AUDIT_TARGET" ]]; then
            for f in "$AUDIT_TARGET"/bin/libggml-cpu-piledriver.so "$AUDIT_TARGET"/bin/beehive-bench "$AUDIT_TARGET"/bin/llama-bench; do
                [[ -f "$f" ]] && audit_binary_isa "$f"
            done
        else
            audit_binary_isa "$AUDIT_TARGET"
        fi
        ;;

    stage)
        stage_compilers
        ;;

    build)
        compilers=()
        discover_compilers compilers
        if [[ ${#compilers[@]} -eq 0 ]]; then
            echo "No valid non-AVX2 compilers found." >&2
            exit 1
        fi
        for entry in "${compilers[@]}"; do
            IFS='|' read -r label cc cxx extra <<< "$entry"
            build_arm "$label" "$cc" "$cxx" "" "OFF" "" "" "$extra"
        done
        build_arm "gcc-13-bdver2asm" "/usr/bin/gcc-13" "/usr/bin/g++-13" "" "ON"
        ;;

    run)
        exec 9>"$LOCK_FILE"
        echo "Acquiring $LOCK_FILE ..."
        flock 9
        pre_bench_gate
        for bdir in "$BUILD_ROOT"/*; do
            [[ -d "$bdir" ]] || continue
            [[ "$bdir" == *-test ]] && continue
            arm_name="$(basename "$bdir")"
            bench_arm_models "$arm_name"
        done
        ;;

    sweep)
        target_cc=""
        target_cxx=""
        target_extra=""
        if ! resolve_compiler "$SWEEP_COMPILER" target_cc target_cxx target_extra; then
            echo "Compiler '$SWEEP_COMPILER' not found/usable." >&2
            exit 1
        fi

        declare -a SWEEP_PRESETS=()
        if [[ "$SWEEP_COMPILER" == *"clang"* ]]; then
            SWEEP_PRESETS=(
                "base|-mprefer-vector-width=128"
                "unroll150|-mprefer-vector-width=128 -mllvm -unroll-threshold=150"
                "unroll300|-mprefer-vector-width=128 -mllvm -unroll-threshold=300"
                "unroll600|-mprefer-vector-width=128 -mllvm -unroll-threshold=600"
                "postmisched|-mprefer-vector-width=128 -mllvm -enable-post-misched=true"
                "fma_fast|-mprefer-vector-width=128 -ffp-contract=fast"
            )
        else
            # Isolated single-flag & incremental ablation isolating pp32/pp128 win vs tg32 dip
            SWEEP_PRESETS=(
                "base|"
                "sched_only|-fschedule-insns"
                "sched_pres|-fschedule-insns -fsched-pressure"
                "disp_only|-mdispatch-scheduler"
                "rename_only|-frename-registers"
                "varexp_only|-fvariable-expansion-in-unroller"
                "sched_pres_disp|-fschedule-insns -fsched-pressure -mdispatch-scheduler"
                "sched_pres_ren|-fschedule-insns -fsched-pressure -frename-registers"
                "sched_pres_var|-fschedule-insns -fsched-pressure -fvariable-expansion-in-unroller"
                "combo_all|-mdispatch-scheduler -fschedule-insns -fsched-pressure -frename-registers -fvariable-expansion-in-unroller"
                "combo_sms|-mdispatch-scheduler -fschedule-insns -fsched-pressure -frename-registers -fvariable-expansion-in-unroller -fmodulo-sched -fmodulo-sched-allow-regmoves"
            )
        fi

        for p in "${SWEEP_PRESETS[@]}"; do
            pname="${p%%|*}"
            pflags="${p#*|}"
            build_arm "${SWEEP_COMPILER}_sweep_${pname}" "$target_cc" "$target_cxx" "$pflags" "OFF" "" "" "$target_extra"
        done

        exec 9>"$LOCK_FILE"
        echo "Acquiring $LOCK_FILE for sweep benchmark ..."
        flock 9
        pre_bench_gate
        for p in "${SWEEP_PRESETS[@]}"; do
            pname="${p%%|*}"
            if [[ -d "$BUILD_ROOT/${SWEEP_COMPILER}_sweep_${pname}" ]]; then
                bench_arm_models "${SWEEP_COMPILER}_sweep_${pname}"
            fi
        done
        ;;

    tu_sweep)
        target_cc=""
        target_cxx=""
        target_extra=""
        if ! resolve_compiler "$SWEEP_COMPILER" target_cc target_cxx target_extra; then
            echo "Compiler '$SWEEP_COMPILER' not found/usable." >&2
            exit 1
        fi

        # Per-TU tuning presets: isolate repack.cpp (prefill GEMM) vs ops.cpp (FA/KVarN4)
        declare -a TU_PRESETS=()
        if [[ "$SWEEP_COMPILER" == *"clang"* ]]; then
            TU_PRESETS=(
                "tu_base|||"
                "tu_repack_unroll600||-mllvm -unroll-threshold=600|"
                "tu_repack_unroll150||-mllvm -unroll-threshold=150|"
                "tu_ops_unroll300|||-mllvm -unroll-threshold=300"
            )
        else
            local_sched="-fschedule-insns -fsched-pressure -mdispatch-scheduler -frename-registers -fvariable-expansion-in-unroller"
            TU_PRESETS=(
                "tu_base|||"
                "tu_repack_sched||${local_sched}|"
                "tu_ops_sched|||${local_sched}"
                "tu_repack_sched_pres||-fschedule-insns -fsched-pressure|"
                "tu_repack_sched_ops_disp||-fschedule-insns -fsched-pressure|-mdispatch-scheduler"
            )
        fi

        for p in "${TU_PRESETS[@]}"; do
            IFS='|' read -r pname gflags rflags oflags <<< "$p"
            build_arm "${SWEEP_COMPILER}_${pname}" "$target_cc" "$target_cxx" "$gflags" "OFF" "$rflags" "$oflags" "$target_extra"
        done

        exec 9>"$LOCK_FILE"
        echo "Acquiring $LOCK_FILE for per-TU sweep benchmark ..."
        flock 9
        pre_bench_gate
        for p in "${TU_PRESETS[@]}"; do
            IFS='|' read -r pname _ _ _ <<< "$p"
            if [[ -d "$BUILD_ROOT/${SWEEP_COMPILER}_${pname}" ]]; then
                bench_arm_models "${SWEEP_COMPILER}_${pname}"
            fi
        done
        ;;
esac
