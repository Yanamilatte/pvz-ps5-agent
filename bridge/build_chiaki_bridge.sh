#!/usr/bin/env bash
# Build a separate, opt-in chiaki binary. Do not edit a user's existing checkout.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
rev=def191b43e20712294dea77eab97b6696a145924
repo=https://github.com/chiaki-ng/chiaki-ng.git
cache="${PVZ_BUILD_ROOT:-$HOME/Library/Caches/pvz-ps5-agent}/$rev"
src="$cache/chiaki-ng"
out="$cache/build"
patch="$here/chiaki_hook.patch"

fail() { echo "pvz-bridge: $*" >&2; exit 1; }
verify() {
    [[ $(git -C "$1" rev-parse HEAD) == "$rev" ]] || fail "expected chiaki-ng $rev"
    git -C "$1" apply --check "$patch"
    echo "Patch applies to chiaki-ng $rev"
}

case "${1:-}" in
    --check)
        [[ $# == 2 ]] || fail "usage: $0 --check CLEAN_CHIAKI_SOURCE"
        verify "$2"
        exit 0 ;;
    --help|-h)
        echo "Usage: $0 [--check CLEAN_CHIAKI_SOURCE]"
        echo "Override the dedicated build cache with PVZ_BUILD_ROOT."
        exit 0 ;;
    "") ;;
    *) fail "unknown option: $1" ;;
esac

[[ "$(uname -s)/$(uname -m)" == Darwin/arm64 ]] || fail "run natively on Apple Silicon"
for tool in git brew cmake ninja pkg-config python3; do
    command -v "$tool" >/dev/null || fail "missing $tool; see bridge/README.md"
done
prefix="$(brew --prefix)"
ssl="$prefix/opt/openssl@3"
qt="$prefix/opt/qt@6"
proto="$prefix/opt/protobuf@29"
export PATH="$proto/bin:$PATH"
export PKG_CONFIG_PATH="$ssl/lib/pkgconfig:$prefix/opt/ffmpeg/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
pkg-config --print-errors --exists libavcodec libavformat libavutil libswscale 'libplacebo >= 7.349.0' opus sdl2
python3 -c 'import google.protobuf' || fail "install protobuf in the active venv"
[[ -e "$qt/lib/cmake/Qt6/Qt6Config.cmake" ]] || fail "Qt 6 not found under $qt"
[[ -e "$ssl/lib/libssl.dylib" ]] || fail "OpenSSL 3 not found under $ssl"

mkdir -p "$cache"
if [[ ! -d "$src/.git" ]]; then
    git clone --no-checkout --depth 1 "$repo" "$src"
    if ! git -C "$src" cat-file -e "$rev^{commit}" 2>/dev/null; then
        git -C "$src" fetch --depth 1 origin "$rev"
    fi
    git -C "$src" checkout --detach "$rev"
fi
[[ $(git -C "$src" rev-parse HEAD) == "$rev" ]] || fail "unexpected cached checkout; change PVZ_BUILD_ROOT"
git -C "$src" submodule update --init --recursive -- third-party
if git -C "$src" apply --reverse --check "$patch" 2>/dev/null; then
    echo "Already patched: $src"
else
    verify "$src"
    git -C "$src" apply "$patch"
fi

cmake -S "$src" -B "$out" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DPVZ_BRIDGE_DIR="$here" -DCHIAKI_ENABLE_TESTS=OFF -DCHIAKI_ENABLE_CLI=OFF \
    -DCHIAKI_ENABLE_STEAMDECK_NATIVE=OFF -DCHIAKI_ENABLE_STEAM_SHORTCUT=OFF \
    -DCHIAKI_ENABLE_FFMPEG_DECODER=ON -DPYTHON_EXECUTABLE="$(command -v python3)" \
    -DOPENSSL_ROOT_DIR="$ssl" -DOPENSSL_INCLUDE_DIR="$ssl/include" \
    -DOPENSSL_CRYPTO_LIBRARY="$ssl/lib/libcrypto.dylib" \
    -DOPENSSL_SSL_LIBRARY="$ssl/lib/libssl.dylib" \
    -DCMAKE_PREFIX_PATH="$ssl;$qt;$proto"
CPATH="$prefix/opt/ffmpeg/include${CPATH:+:$CPATH}" cmake --build "$out" --target chiaki
printf 'Run on this Mac:\nPVZ_BRIDGE_ENABLE=1 "%s/gui/chiaki.app/Contents/MacOS/chiaki"\n' "$out"
