#!/bin/bash
# Builds the engine to WebAssembly for the website (docs/).
# Needs Emscripten (https://emscripten.org, or `sudo apt install emscripten`).
#
#   cd web && ./build.sh        -> ../docs/engine.js + ../docs/engine.wasm
#
# The weights in ../engine/nnue_weights.bin (and the architecture in
# ../engine/nnue_dims.hpp) are baked into engine.wasm.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ENGINE="$HERE/../engine"
OUT="$HERE/../docs"
mkdir -p "$OUT"
cd "$ENGINE"
em++ -std=c++17 -O3 -ffast-math -msimd128 -I. -DTT_BITS=20 engine.cpp \
  -o "$OUT/engine.js" \
  --embed-file nnue_weights.bin@/nnue_weights.bin \
  -sENVIRONMENT=worker,node \
  -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=64MB -sTOTAL_STACK=8MB \
  -sEXIT_RUNTIME=0 \
  -sEXPORTED_FUNCTIONS=_main,_uci_command \
  -sEXPORTED_RUNTIME_METHODS=ccall
ls -la "$OUT/engine.js" "$OUT/engine.wasm"
