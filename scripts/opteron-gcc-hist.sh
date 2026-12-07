#!/usr/bin/env bash
# ==============================================================================
# opteron-gcc-hist.sh
#
# Recover and build isolated C-only historical GCC toolchains (4.7.4, 4.8.5, 4.9.4)
# on Dual AMD Opteron 6328 (bdver2) for the C-ABI compiler race.
#
# Installs into isolated prefix: ~/hist-gcc-rw3/prefix/gcc-<ver>
# Does NOT modify system GCC 13.3, ~/toolchains, or any existing build dir.
# Serializes builds under /tmp/opteron_build.lock.
# ==============================================================================
set -euo pipefail

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

HIST_ROOT="${HIST_ROOT:-$HOME/hist-gcc-rw3}"
TAR_DIR="$HIST_ROOT/tarballs"
SRC_DIR="$HIST_ROOT/src"
BLD_DIR="$HIST_ROOT/build"
PFX_DIR="$HIST_ROOT/prefix"
LOG_DIR="$HIST_ROOT/logs"
LOCK_FILE="${LOCK_FILE:-/tmp/opteron_build.lock}"
JOBS="${JOBS:-12}"
VERSIONS="${VERSIONS:-4.7.4 4.8.5 4.9.4}"

mkdir -p "$TAR_DIR" "$SRC_DIR" "$BLD_DIR" "$PFX_DIR" "$LOG_DIR"

# Re-exec under flock if not already holding the build lock
if [[ "${_HIST_GCC_LOCKED:-0}" != "1" ]]; then
    export _HIST_GCC_LOCKED=1
    exec flock -x "$LOCK_FILE" "$0" "$@"
fi

download_and_prepare() {
    local ver="$1"
    local tar_name="gcc-${ver}.tar.bz2"
    local tar_path="$TAR_DIR/$tar_name"
    local src_path="$SRC_DIR/gcc-${ver}"

    if [[ ! -f "$tar_path" ]]; then
        echo "[hist-gcc] Downloading $tar_name from ftp.gnu.org..."
        curl -fL --retry 3 --connect-timeout 15 -o "${tar_path}.part" \
            "https://ftp.gnu.org/gnu/gcc/gcc-${ver}/${tar_name}"
        mv "${tar_path}.part" "$tar_path"
    fi

    if [[ ! -d "$src_path" ]]; then
        echo "[hist-gcc] Extracting $tar_name..."
        tar -xjf "$tar_path" -C "$SRC_DIR"
    fi

    # Fix contrib/download_prerequisites URL (ftp:// -> https://) and download gmp/mpfr/mpc/isl
    if [[ ! -e "$src_path/gmp" ]]; then
        echo "[hist-gcc] Fetching prerequisites for gcc-$ver..."
        pushd "$src_path" >/dev/null
        sed -i 's|ftp://gcc.gnu.org/pub/gcc/infrastructure/|https://gcc.gnu.org/pub/gcc/infrastructure/|g' contrib/download_prerequisites
        sed -i 's|wget |wget -q --tries=3 |g' contrib/download_prerequisites
        ./contrib/download_prerequisites
        popd >/dev/null
    fi

    # Apply minimal host GCC 13 + glibc 2.39 compatibility fixes
    # 1. glibc >= 2.26 replaced `struct ucontext` with `ucontext_t`
    local unwind_h="$src_path/libgcc/config/i386/linux-unwind.h"
    if [[ -f "$unwind_h" ]] && grep -q 'struct ucontext' "$unwind_h"; then
        echo "[hist-gcc] Patching $unwind_h (struct ucontext -> ucontext_t)..."
        sed -i 's/struct ucontext \*/ucontext_t */g; s/struct ucontext/ucontext_t/g' "$unwind_h"
    fi

    # 2. GCC 4.7/4.8/4.9 reload/cfns/gcc-13 fixes if present
    local cfns_h="$src_path/gcc/cp/cfns.h"
    if [[ -f "$cfns_h" ]]; then
        sed -i 's/__inline/inline/g' "$cfns_h" || true
    fi

    # 3. GCC 4.7.4/4.8.5: fix `asm/ustat.h` / `sys/ustat.h` or `struct sigaltstack` if touched (not built with --disable-libsanitizer)
    # 4. GCC 4.7/4.8: gengtype / vec / graphite / makeinfo guard
    # Ensure .info regeneration is skipped cleanly
    find "$src_path" -name "*.info" -exec touch {} + || true
}

build_one() {
    local ver="$1"
    local src_path="$SRC_DIR/gcc-${ver}"
    local bld_path="$BLD_DIR/gcc-${ver}"
    local pfx_path="$PFX_DIR/gcc-${ver}"
    local log_path="$LOG_DIR/build-gcc-${ver}.log"

    if [[ -x "$pfx_path/bin/gcc" ]]; then
        echo "[hist-gcc] gcc-$ver already built at $pfx_path/bin/gcc"
        "$pfx_path/bin/gcc" --version | head -n1
        return 0
    fi

    download_and_prepare "$ver"

    rm -rf "$bld_path"
    mkdir -p "$bld_path"

    echo "[hist-gcc] Configuring gcc-$ver (C-only, non-bootstrap)..."
    pushd "$bld_path" >/dev/null

    local extra_cfg=()
    # GCC 4.7 lacks libcilkrts / libvtv / libsanitizer
    case "$ver" in
        4.7.*)
            extra_cfg+=(--disable-libmudflap --disable-libgomp --disable-libssp --disable-libquadmath --disable-libitm)
            ;;
        4.8.*)
            extra_cfg+=(--disable-libsanitizer --disable-libmudflap --disable-libgomp --disable-libssp --disable-libquadmath --disable-libitm)
            ;;
        4.9.*)
            extra_cfg+=(--disable-libsanitizer --disable-libvtv --disable-libcilkrts --disable-libgomp --disable-libssp --disable-libquadmath --disable-libitm)
            ;;
    esac

    # Host GCC 13 defaults to -std=gnu++17 and -Werror/-Wformat-security; use -std=gnu++98 -fpermissive
    local host_cc="gcc -O2 -fgnu89-inline"
    local host_cxx="g++ -O2 -std=gnu++98 -fpermissive -Wno-narrowing -Wno-unused-local-typedefs -Wno-literal-suffix -Wno-deprecated-declarations"

    if ! CC="$host_cc" CXX="$host_cxx" MAKEINFO=missing \
        "$src_path/configure" \
        --prefix="$pfx_path" \
        --enable-languages=c \
        --disable-bootstrap \
        --disable-multilib \
        --disable-nls \
        --disable-shared \
        --disable-plugin \
        --with-arch=bdver2 \
        --with-tune=bdver2 \
        "${extra_cfg[@]}" > "$log_path" 2>&1; then
        echo "[hist-gcc] ERROR: configure failed for gcc-$ver (see $log_path)"
        tail -n 30 "$log_path" || true
        popd >/dev/null
        return 1
    fi

    echo "[hist-gcc] Building all-gcc all-target-libgcc for gcc-$ver (-j $JOBS)..."
    if ! make -j "$JOBS" MAKEINFO=missing STAGE1_CXXFLAGS="-O2 -std=gnu++98 -fpermissive -Wno-narrowing" all-gcc all-target-libgcc >> "$log_path" 2>&1; then
        echo "[hist-gcc] ERROR: build failed for gcc-$ver (see $log_path)"
        tail -n 40 "$log_path" || true
        popd >/dev/null
        return 1
    fi

    echo "[hist-gcc] Installing gcc-$ver -> $pfx_path..."
    if ! make MAKEINFO=missing install-gcc install-target-libgcc >> "$log_path" 2>&1; then
        echo "[hist-gcc] ERROR: install failed for gcc-$ver (see $log_path)"
        tail -n 30 "$log_path" || true
        popd >/dev/null
        return 1
    fi

    popd >/dev/null
    echo "[hist-gcc] SUCCESS: $("$pfx_path/bin/gcc" --version | head -n1)"
    return 0
}

failures=0
for ver in $VERSIONS; do
    if ! build_one "$ver"; then
        echo "[hist-gcc] WARNING: gcc-$ver failed; continuing to remaining versions..."
        failures=$((failures + 1))
    fi
done

echo "[hist-gcc] Summary:"
for ver in $VERSIONS; do
    if [[ -x "$PFX_DIR/gcc-${ver}/bin/gcc" ]]; then
        echo "  OK   gcc-${ver}: $($PFX_DIR/gcc-${ver}/bin/gcc --version | head -n1)"
    else
        echo "  FAIL gcc-${ver}: see $LOG_DIR/build-gcc-${ver}.log"
    fi
done

exit 0
