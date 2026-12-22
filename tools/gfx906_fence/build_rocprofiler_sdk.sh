#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build rocprofiler-sdk into a PRIVATE prefix against the Debian ROCm stack, without touching
# /usr/local/lib (which holds the 16 KB stub that made kineto silently return nothing).
#
# See docs/gfx906/glm53-flash.md: this builds successfully and STILL yields
# zero kernel records, because Debian's libhsa-runtime64 exports no aqlprofile entry points.
# Keep this script so that when an AQL-profiling-capable HSA runtime exists, the SDK side is a
# one-liner rather than an afternoon.
set -euo pipefail
PREFIX=${PREFIX:-$HOME/local/rocprofiler-sdk}
SRC=${SRC:-$HOME/build}
TAG=${TAG:-rocm-7.2.4}
mkdir -p "$SRC" "$PREFIX/include/hsakmt" "$PREFIX/lib/cmake/hsakmt"
[ -f "$SRC/rsdk/CMakeLists.txt" ] || git clone --depth 1 --branch "$TAG" https://github.com/ROCm/rocprofiler-sdk.git "$SRC/rsdk"
[ -f "$PREFIX/include/hsakmt/hsakmttypes.h" ] || cp "$(python3 -c 'import triton,os;print(os.path.dirname(triton.__file__))')/backends/amd/include/hsakmt/hsakmttypes.h" "$PREFIX/include/hsakmt/"
cat > "$PREFIX/lib/cmake/hsakmt/hsakmtConfig.cmake" <<'EOF'
# Debian ships libhsakmt1 with no -dev package and no CMake config; import the SYSTEM runtime
# lib so nothing here changes what a running process loads.
if(NOT TARGET hsakmt::hsakmt)
  add_library(hsakmt::hsakmt SHARED IMPORTED)
  set_target_properties(hsakmt::hsakmt PROPERTIES
    IMPORTED_LOCATION "/usr/lib/x86_64-linux-gnu/libhsakmt.so.1"
    INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_LIST_DIR}/../../include")
endif()
set(hsakmt_FOUND TRUE)
EOF
cmake -G Ninja -S "$SRC/rsdk" -B "$SRC/rsdk-build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" -DAMDROCM_PATH=/usr \
  -DPROFILER_BUILD_PYTHON=OFF -DPROFILER_BUILD_TESTS=OFF -DPROFILER_BUILD_DEMO=OFF \
  -DCMAKE_PREFIX_PATH="$PREFIX;/usr" \
  -DCMAKE_CXX_FLAGS="-I$PREFIX/include -include cstdint"   # -include cstdint: vendored yaml-cpp/elfio need it under GCC 16
cmake --build "$SRC/rsdk-build" -j "$(nproc)"
cmake --install "$SRC/rsdk-build"
echo "Installed to $PREFIX. Try it WITHOUT touching the system stub:"
echo "  LD_LIBRARY_PATH=$PREFIX/lib HIP_VISIBLE_DEVICES=0 $PREFIX/bin/rocprofv3 --kernel-trace -f csv -d /tmp/roctest -- <cmd>"
echo "Expect zero records until libhsa-runtime64 exports hsa_ext_amd_aqlprofile_*."
