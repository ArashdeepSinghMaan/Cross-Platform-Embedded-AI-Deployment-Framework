# Cross-compile for 64-bit ARM Linux (e.g. Jetson, Qualcomm Linux boards).
#
#   cmake -S . -B build-arm64 -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/aarch64-linux-gnu.cmake
#
# For the TensorRT backend, point CMAKE_SYSROOT at a copy of the target's root
# filesystem (headers + libs from JetPack) and add -DENABLE_TENSORRT=ON.
# Building natively on the Jetson is usually simpler for the TensorRT backend.

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

set(CROSS_PREFIX aarch64-linux-gnu- CACHE STRING "Cross toolchain prefix")
set(CMAKE_C_COMPILER   ${CROSS_PREFIX}gcc)
set(CMAKE_CXX_COMPILER ${CROSS_PREFIX}g++)

if(DEFINED ENV{TARGET_SYSROOT})
  set(CMAKE_SYSROOT $ENV{TARGET_SYSROOT})
endif()

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
