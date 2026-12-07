#!/usr/bin/env bash
# ==============================================================================
# opteron-build-llvm.sh
#
# Reproducible native AMD Piledriver (bdver2) LLVM/Clang/LLD/Polly/BOLT build
# and install script for Dual AMD Opteron 6328 (bdver2).
#
# Installs into isolated prefix: ~/toolchains/llvm-bdver2
# Preserves system GCC 13.3, ~/build-p4, ~/test-p4-c23, and ~/toolchains/clang23.
# Serializes CMake/Ninja builds under flock -x /tmp/opteron_build.lock.
#
# Usage:
#   bash opteron-build-llvm.sh --all
#   bash opteron-build-llvm.sh --configure
#   bash opteron-build-llvm.sh --build
#   bash opteron-build-llvm.sh --install
#   bash opteron-build-llvm.sh --verify
# ==============================================================================
set -euo pipefail

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

LLVM_PINNED_SHA="${LLVM_PINNED_SHA:-5637c33f47e99609468b29711cfd860826b32b0c}"
LLVM_ROOT="${LLVM_ROOT:-$HOME/llvm-rw2}"
LLVM_SRC="${LLVM_SRC:-$LLVM_ROOT/src}"
LLVM_BUILD="${LLVM_BUILD:-$LLVM_ROOT/build}"
LLVM_PREFIX="${LLVM_PREFIX:-$HOME/toolchains/llvm-bdver2}"
HOST_CC_DIR="${HOST_CC_DIR:-$LLVM_ROOT/host-cc}"
LOCK_FILE="${LOCK_FILE:-/tmp/opteron_build.lock}"

HOST_CLANG23_BIN="${HOST_CLANG23_BIN:-$HOME/toolchains/clang23/bin}"
AUDIT_SCRIPT="${AUDIT_SCRIPT:-$HOME/beellama-campaign/scripts/audit-bdver2-isa.py}"

JOBS="${JOBS:-12}"
LINK_JOBS="${LINK_JOBS:-2}"
ACTION="all"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --all)       ACTION="all"; shift ;;
        --configure) ACTION="configure"; shift ;;
        --build)     ACTION="build"; shift ;;
        --install)   ACTION="install"; shift ;;
        --verify)    ACTION="verify"; shift ;;
        --jobs)      JOBS="$2"; shift 2 ;;
        --link-jobs) LINK_JOBS="$2"; shift 2 ;;
        --sha)       LLVM_PINNED_SHA="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,22p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

HOST_FLAGS="-O3 -DNDEBUG -march=bdver2 -mtune=bdver2 -mno-avx2 -mno-lwp"

prepare_host_wrappers() {
    mkdir -p "$HOST_CC_DIR"
    if [[ ! -x "$HOST_CLANG23_BIN/clang" || ! -x "$HOST_CLANG23_BIN/ld.lld" ]]; then
        echo "ERROR: Expected clang23 + ld.lld under $HOST_CLANG23_BIN" >&2
        exit 1
    fi

    cat > "$HOST_CC_DIR/clang" <<EOF
#!/usr/bin/env bash
exec "$HOST_CLANG23_BIN/clang" --no-default-config --sysroot=/ --target=x86_64-linux-gnu "\$@"
EOF
    cat > "$HOST_CC_DIR/clang++" <<EOF
#!/usr/bin/env bash
exec "$HOST_CLANG23_BIN/clang++" --no-default-config --sysroot=/ --target=x86_64-linux-gnu -isystem /usr/include/c++/13 -isystem /usr/include/x86_64-linux-gnu/c++/13 "\$@"
EOF
    chmod +x "$HOST_CC_DIR/clang" "$HOST_CC_DIR/clang++"
    ln -sf "$HOST_CLANG23_BIN/ld.lld" "$HOST_CC_DIR/ld.lld"
    ln -sf "$HOST_CLANG23_BIN/ld.lld" "$HOST_CC_DIR/lld"
}

ensure_source() {
    mkdir -p "$LLVM_ROOT"
    if [[ ! -d "$LLVM_SRC/.git" ]]; then
        git clone --depth 50 --branch main https://github.com/llvm/llvm-project.git "$LLVM_SRC"
    fi
    local head_sha
    head_sha="$(git -C "$LLVM_SRC" rev-parse HEAD)"
    if [[ "$head_sha" != "$LLVM_PINNED_SHA" ]]; then
        echo "WARNING: $LLVM_SRC HEAD is $head_sha (pinned $LLVM_PINNED_SHA)" >&2
    else
        echo "[SRC] Verified pinned LLVM SHA: $head_sha"
    fi
}

do_configure() {
    ensure_source
    prepare_host_wrappers
    export PATH="$HOST_CC_DIR:$PATH"
    mkdir -p "$LLVM_BUILD"

    echo "[CFG] Configuring LLVM Stage 1 native bdver2 -> $LLVM_PREFIX"
    cmake -S "$LLVM_SRC/llvm" -B "$LLVM_BUILD" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$LLVM_PREFIX" \
        -DCMAKE_C_COMPILER="$HOST_CC_DIR/clang" \
        -DCMAKE_CXX_COMPILER="$HOST_CC_DIR/clang++" \
        -DCMAKE_AR="/usr/bin/ar" \
        -DCMAKE_RANLIB="/usr/bin/ranlib" \
        -DCMAKE_NM="/usr/bin/nm" \
        -DCMAKE_C_FLAGS="$HOST_FLAGS" \
        -DCMAKE_CXX_FLAGS="$HOST_FLAGS" \
        -DLLVM_TARGETS_TO_BUILD="X86" \
        -DBOLT_TARGETS_TO_BUILD="X86" \
        -DLLVM_DEFAULT_TARGET_TRIPLE="x86_64-unknown-linux-gnu" \
        -DLLVM_ENABLE_PROJECTS="clang;lld;polly;bolt" \
        -DCLANG_ENABLE_CIR=OFF \
        -DLLVM_ENABLE_RUNTIMES="compiler-rt;openmp" \
        -DLLVM_USE_LINKER=lld \
        -DLLVM_PARALLEL_LINK_JOBS="$LINK_JOBS" \
        -DLLVM_ENABLE_RTTI=OFF \
        -DLLVM_ENABLE_EH=OFF \
        -DLLVM_ENABLE_ZLIB=OFF \
        -DLLVM_ENABLE_ZSTD=OFF \
        -DLLVM_ENABLE_LIBXML2=OFF \
        -DLLVM_ENABLE_LIBEDIT=OFF \
        -DLLVM_ENABLE_FFI=OFF \
        -DLLVM_DISABLE_ASSEMBLY_FILES=ON \
        -DLLVM_INCLUDE_TESTS=OFF \
        -DLLVM_INCLUDE_EXAMPLES=OFF \
        -DLLVM_INCLUDE_BENCHMARKS=OFF \
        -DLLVM_INCLUDE_DOCS=OFF \
        -DCOMPILER_RT_DEFAULT_TARGET_ONLY=ON \
        -DCOMPILER_RT_BUILD_BUILTINS=ON \
        -DCOMPILER_RT_BUILD_PROFILE=ON \
        -DCOMPILER_RT_BUILD_SANITIZERS=ON \
        -DCOMPILER_RT_BUILD_XRAY=OFF \
        -DCOMPILER_RT_BUILD_LIBFUZZER=OFF \
        -DCOMPILER_RT_BUILD_MEMPROF=OFF \
        -DCOMPILER_RT_BUILD_CTX_PROFILE=OFF \
        -DCOMPILER_RT_BUILD_COPYPROF=OFF \
        -DCOMPILER_RT_BUILD_ORC=OFF \
        -DCOMPILER_RT_BUILD_GWP_ASAN=OFF \
        -DOPENMP_ENABLE_LIBOMPTARGET=OFF
}

do_build() {
    prepare_host_wrappers
    export PATH="$HOST_CC_DIR:$PATH"
    echo "[BLD] Building LLVM/Clang/LLD/Polly/BOLT + runtimes (-j $JOBS, link-jobs=$LINK_JOBS)..."
    cmake --build "$LLVM_BUILD" -j "$JOBS"
}

do_install() {
    prepare_host_wrappers
    export PATH="$HOST_CC_DIR:$PATH"
    echo "[INS] Installing to $LLVM_PREFIX..."
    cmake --install "$LLVM_BUILD"
}

do_verify() {
    echo "[VER] Verifying installed toolchain at $LLVM_PREFIX..."
    local req_bins=(
        clang
        clang++
        lld
        ld.lld
        llvm-mca
        llvm-objdump
        llvm-profdata
        llvm-bolt
        opt
        llc
    )
    for b in "${req_bins[@]}"; do
        local p="$LLVM_PREFIX/bin/$b"
        if [[ ! -x "$p" ]]; then
            echo "ERROR: Missing expected binary: $p" >&2
            return 1
        fi
        echo "  [OK] $b: $("$p" --version 2>&1 | head -n 1)"
    done

    local tmpdir
    tmpdir="$(mktemp -d /tmp/llvm_bdver2_verify.XXXXXX)"
    trap 'rm -rf "$tmpdir"' RETURN

    cat > "$tmpdir/hello.cpp" <<'EOF'
#include <iostream>
#include <vector>
#include <numeric>
int main() {
    std::vector<double> a(64, 1.5), b(64, 2.0);
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i] + 0.5;
    std::cout << "sum=" << s << "\n";
    return 0;
}
EOF
    "$LLVM_PREFIX/bin/clang++" -O3 -march=bdver2 -mtune=bdver2 -mno-avx2 -mno-lwp \
        -fuse-ld="$LLVM_PREFIX/bin/ld.lld" "$tmpdir/hello.cpp" -o "$tmpdir/hello"
    "$tmpdir/hello"

    cat > "$tmpdir/omp_test.cpp" <<'EOF'
#include <omp.h>
#include <iostream>
int main() {
    int n = 0;
    #pragma omp parallel reduction(+:n) num_threads(2)
    { n += 1; }
    std::cout << "omp=" << n << "\n";
    return (n == 2) ? 0 : 1;
}
EOF
    "$LLVM_PREFIX/bin/clang++" -O3 -march=bdver2 -mtune=bdver2 -mno-avx2 -mno-lwp \
        -fopenmp -Wl,-rpath,"$LLVM_PREFIX/lib/x86_64-unknown-linux-gnu" \
        -fuse-ld="$LLVM_PREFIX/bin/ld.lld" "$tmpdir/omp_test.cpp" -o "$tmpdir/omp_test"
    "$tmpdir/omp_test"

    "$LLVM_PREFIX/bin/clang++" -O3 -march=bdver2 -mtune=bdver2 -mno-avx2 -mno-lwp \
        -mllvm -polly -fuse-ld="$LLVM_PREFIX/bin/ld.lld" "$tmpdir/hello.cpp" -o "$tmpdir/hello_polly"
    "$tmpdir/hello_polly"

    if [[ -f "$AUDIT_SCRIPT" ]]; then
        echo "[AUD] Running bdver2 ISA audit on installed binaries and hello artifacts..."
        local audit_targets=(
            "$tmpdir/hello"
            "$tmpdir/hello_polly"
            "$tmpdir/omp_test"
            "$LLVM_PREFIX/lib/x86_64-unknown-linux-gnu/libomp.so"
            "$LLVM_PREFIX/lib/LLVMPolly.so"
        )
        for cand in \
            "$LLVM_PREFIX/bin/clang" \
            "$LLVM_PREFIX/bin/lld" \
            "$LLVM_PREFIX/bin/llvm-mca" \
            "$LLVM_PREFIX/bin/llvm-objdump" \
            "$LLVM_PREFIX/bin/llvm-profdata" \
            "$LLVM_PREFIX/bin/llvm-bolt" \
            "$LLVM_PREFIX/bin/opt"; do
            local real_cand
            real_cand="$(readlink -f "$cand")"
            audit_targets+=("$real_cand")
        done
        # Deduplicate resolved paths
        local uniq_targets=()
        local seen=""
        for t in "${audit_targets[@]}"; do
            if [[ " $seen " != *" $t "* ]]; then
                uniq_targets+=("$t")
                seen="$seen $t"
            fi
        done
        printf '%s\n' "${uniq_targets[@]}" | xargs -P "${AUDIT_JOBS:-8}" -n 1 python3 "$AUDIT_SCRIPT" --objdump "$LLVM_PREFIX/bin/llvm-objdump"
    fi
}

case "$ACTION" in
    configure)
        exec 9>"$LOCK_FILE"
        flock -x 9
        do_configure
        ;;
    build)
        exec 9>"$LOCK_FILE"
        flock -x 9
        do_build
        ;;
    install)
        exec 9>"$LOCK_FILE"
        flock -x 9
        do_install
        ;;
    verify)
        do_verify
        ;;
    all)
        exec 9>"$LOCK_FILE"
        flock -x 9
        do_configure
        do_build
        do_install
        flock -u 9
        do_verify
        ;;
esac
