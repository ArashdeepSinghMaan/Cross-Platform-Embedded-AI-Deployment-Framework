cmake_minimum_required(VERSION 3.18)
project(cross_platform_embedded_ai VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(ENABLE_TENSORRT "Build the TensorRT backend (requires CUDA + TensorRT)" OFF)
option(BUILD_TESTING   "Build unit and integration tests" ON)
option(EDGEAI_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
set(TENSORRT_ROOT "" CACHE PATH "TensorRT install prefix (optional; Jetson uses system paths)")

# ---------------------------------------------------------------------------
# Core library: SDK-free, builds on any C++17 toolchain (x86_64, aarch64, QNX).
# ---------------------------------------------------------------------------
add_library(edgeai_core
  src/core/types.cpp
  src/core/backend_factory.cpp
  src/preprocessing/image_preprocess.cpp
  src/postprocessing/classification.cpp
  src/benchmarking/latency_stats.cpp
)
add_library(edgeai::core ALIAS edgeai_core)
target_include_directories(edgeai_core
  PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(edgeai_core PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
  $<$<AND:$<BOOL:${EDGEAI_WARNINGS_AS_ERRORS}>,$<CXX_COMPILER_ID:GNU,Clang,AppleClang>>:-Werror>)

# ---------------------------------------------------------------------------
# TensorRT backend
# ---------------------------------------------------------------------------
if(ENABLE_TENSORRT)
  find_package(CUDAToolkit REQUIRED)
  find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS ${TENSORRT_ROOT} ENV TENSORRT_ROOT
    PATH_SUFFIXES include include/aarch64-linux-gnu include/x86_64-linux-gnu)
  find_library(NVINFER_LIB nvinfer
    HINTS ${TENSORRT_ROOT} ENV TENSORRT_ROOT
    PATH_SUFFIXES lib lib64 lib/aarch64-linux-gnu lib/x86_64-linux-gnu)
  find_library(NVONNXPARSER_LIB nvonnxparser
    HINTS ${TENSORRT_ROOT} ENV TENSORRT_ROOT
    PATH_SUFFIXES lib lib64 lib/aarch64-linux-gnu lib/x86_64-linux-gnu)
  if(NOT TENSORRT_INCLUDE_DIR OR NOT NVINFER_LIB OR NOT NVONNXPARSER_LIB)
    message(FATAL_ERROR "TensorRT not found. Set -DTENSORRT_ROOT=/path/to/TensorRT "
                        "(include=${TENSORRT_INCLUDE_DIR} nvinfer=${NVINFER_LIB} parser=${NVONNXPARSER_LIB})")
  endif()
  message(STATUS "TensorRT headers: ${TENSORRT_INCLUDE_DIR}")

  target_sources(edgeai_core PRIVATE src/backends/tensorrt/tensorrt_backend.cpp)
  target_include_directories(edgeai_core SYSTEM PRIVATE ${TENSORRT_INCLUDE_DIR})
  target_compile_definitions(edgeai_core PUBLIC EDGEAI_WITH_TENSORRT=1)
  target_link_libraries(edgeai_core PUBLIC CUDA::cudart ${NVINFER_LIB} ${NVONNXPARSER_LIB})
endif()

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
add_executable(inference_app src/app/inference_app.cpp)
target_link_libraries(inference_app PRIVATE edgeai::core)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(BUILD_TESTING)
  enable_testing()
  add_subdirectory(tests)
endif()

include(GNUInstallDirs)
install(TARGETS inference_app RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
