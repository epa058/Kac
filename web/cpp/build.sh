#!/usr/bin/env bash
# Builds the compiled core of the viewer (kac_eigs.cpp, kac_embed.cpp, kac_kernels.cpp)
# into the files the site loads. Run from anywhere; needs Eigen 3.4 (header only):
#   Ubuntu/Debian: sudo apt install libeigen3-dev        (then EIGEN=/usr/include/eigen3)
#   or download eigen-3.4.0 from https://eigen.tuxfamily.org and set EIGEN to its folder.
#
#   ./build.sh wasm      -> ../js/kac_core.{js,wasm} and, with WebAssembly SIMD,
#                           ../js/kac_core_simd.{js,wasm}   (needs Emscripten: https://emscripten.org,
#                           or apt install emscripten; the files in the repo came from 3.1.6)
#   ./build.sh native    -> ../libkac_core.so (Linux) or ../libkac_core.dylib (macOS), for serve.py
#   ./build.sh windows   -> ../kac_core.dll for serve.py on Windows, cross-compiled with MinGW-w64
#                           (apt install g++-mingw-w64-x86-64-posix); needs no runtime DLLs
#
# On Windows itself, from an "x64 Native Tools Command Prompt" (Visual Studio Build Tools), in this folder:
#   cl /O2 /EHsc /DNDEBUG /LD /I C:\path\to\eigen-3.4.0 kac_eigs.cpp kac_embed.cpp kac_kernels.cpp /Fe:..\kac_core.dll
#
# The Python and JavaScript sides are ../kac_core.py and ../js/kac_core_api.js, kac_pool.js,
# kac_helper.js. Everything is optional: without the compiled files the site uses numpy/scipy.
set -euo pipefail
cd "$(dirname "$0")"
EIGEN=${EIGEN:-/usr/include/eigen3}
SRC="kac_eigs.cpp kac_embed.cpp kac_kernels.cpp"
EXPORTS='["_kac_eigs_csc","_kac_glue","_kac_smacof","_kac_lambda_rows","_kac_matmul_rows","_kac_power_iterate","_kac_core_version","_malloc","_free"]'

what=${1:-all}
case "$what" in wasm|native|windows|all) ;; *) echo "usage: $0 [wasm|native|windows|all]"; exit 1 ;; esac

if [ "$what" = wasm ] || [ "$what" = all ]; then
  for variant in plain simd; do
    name=kac_core; flags=""
    if [ $variant = simd ]; then name=kac_core_simd; flags="-msimd128"; fi
    emcc -O3 -DNDEBUG -std=c++17 -fno-exceptions $flags -I"$EIGEN" $SRC -o ../js/$name.js \
      -s MODULARIZE=1 -s EXPORT_NAME=createKacCore -s ALLOW_MEMORY_GROWTH=1 -s MAXIMUM_MEMORY=4GB \
      -s ENVIRONMENT=worker -s EXPORTED_FUNCTIONS="$EXPORTS" \
      -s EXPORTED_RUNTIME_METHODS='["HEAPF64","HEAP32"]'
  done
  echo "built ../js/kac_core.{js,wasm} and ../js/kac_core_simd.{js,wasm}"
fi
if [ "$what" = native ] || [ "$what" = all ]; then
  ext=so; [ "$(uname)" = Darwin ] && ext=dylib
  c++ -O3 -DNDEBUG -std=c++17 -fPIC -shared -I"$EIGEN" $SRC -o ../libkac_core.$ext
  echo "built ../libkac_core.$ext"
fi
if [ "$what" = windows ] || [ "$what" = all ]; then
  x86_64-w64-mingw32-g++ -O3 -march=x86-64-v2 -DNDEBUG -std=c++17 -shared -static \
    -static-libgcc -static-libstdc++ -I"$EIGEN" $SRC -o ../kac_core.dll
  echo "built ../kac_core.dll"
fi
