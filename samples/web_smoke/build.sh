#!/bin/sh
# Builds the web smoke test with Emscripten directly (wasm64, threads):
#
#     samples/web_smoke/build.sh <out-dir> <emdawnwebgpu_pkg dir> [em++]
#
# `em++` defaults to the one on PATH; it is given -m64 here (a wrapper that
# adds it itself is fine too). Loom's sources come from $LOOM (default: the
# checkout a Kiln build of Hearth links at .kiln/deps/loom). The page uses
# threads, so it must be served cross-origin isolated
# (Cross-Origin-Opener-Policy: same-origin, Cross-Origin-Embedder-Policy:
# require-corp) to a browser with WebGPU.
set -eu
OUT=$1
PKG=$2
EMXX=${3:-em++}
HEARTH=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
LOOM=${LOOM:-$HEARTH/.kiln/deps/loom}
mkdir -p "$OUT/obj"

FLAGS="-m64 -pthread -std=c++20 -O2 -DHEARTH_PLATFORM_WEB -DHEARTH_ENABLE_ASSERTS -DHEARTH_GPU_DEBUG -I$HEARTH/include -isystem $LOOM/include -isystem $PKG/webgpu/include"
OBJS=""
for src in "$HEARTH"/src/core/*.cpp "$HEARTH"/src/default_host/*.cpp "$HEARTH"/src/platform/web/*.cpp \
	"$HEARTH"/src/rhi/*.cpp "$HEARTH"/src/rhi/webgpu/*.cpp "$HEARTH"/samples/web_smoke/WebSmoke.cpp; do
	obj="$OUT/obj/$(echo "${src#$HEARTH/}" | tr / _).o"
	"$EMXX" $FLAGS -Wall -Wextra -Wpedantic -Werror -c "$src" -o "$obj"
	OBJS="$OBJS $obj"
done
for src in "$LOOM"/src/*.cpp; do
	obj="$OUT/obj/loom_$(basename "$src").o"
	"$EMXX" -m64 -pthread -std=c++20 -O2 -I"$LOOM/include" -c "$src" -o "$obj"
	OBJS="$OBJS $obj"
done
# Dawn's webgpu.h implementation, as its port file builds it.
"$EMXX" -m64 -pthread -std=c++20 -O2 -DNDEBUG -fno-exceptions -isystem "$PKG/webgpu/include" \
	-c "$PKG/webgpu/src/webgpu.cpp" -o "$OUT/obj/webgpu.o"

JS="$PKG/webgpu/src"
"$EMXX" -m64 -pthread -O2 $OBJS "$OUT/obj/webgpu.o" -o "$OUT/web_smoke.js" \
	-sALLOW_MEMORY_GROWTH=1 -sPTHREAD_POOL_SIZE=4 \
	--js-library="$JS/library_webgpu_enum_tables.js" \
	--js-library="$JS/library_webgpu_generated_struct_info.js" \
	--js-library="$JS/library_webgpu_generated_sig_info.js" \
	--js-library="$JS/library_webgpu.js" \
	--js-library="$HEARTH/samples/web_smoke/library_webgpu_sigs.js"
cp "$HEARTH/samples/web_smoke/index.html" "$OUT/index.html"
