cmake_minimum_required(VERSION 3.22 FATAL_ERROR)
project(sycl-kernels LANGUAGES CXX)

# Require C++20 for PyTorch headers (std::strong_ordering, requires, etc.)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(IntelSYCL REQUIRED)

# Python (scikit-build-core injects paths; this finds Interpreter + Development.Module)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

# ── ur_api.h shim ─────────────────────────────────────────────────────────────
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/includes")
file(WRITE "${CMAKE_BINARY_DIR}/includes/ur_api.h"
    "#pragma once\n// Shim: redirect to the compiler-matched ur_api.h\n#include \"${SYCL_INCLUDE_DIR}/ur_api.h\"\n"
)
if(WIN32)
    set(CMAKE_CXX_FLAGS "/I\"${CMAKE_BINARY_DIR}/includes\" ${CMAKE_CXX_FLAGS}")
else()
    # clang-family driver on Linux: /I is treated as a file path, use -I
    set(CMAKE_CXX_FLAGS "-I\"${CMAKE_BINARY_DIR}/includes\" ${CMAKE_CXX_FLAGS}")
endif()
message(STATUS "ur_api.h shim -> ${SYCL_INCLUDE_DIR}/ur_api.h")

find_package(Torch REQUIRED)

# ── Extension target: _ext ────────────────────────────────────────────────────
set(MODULE_NAME _ext)

# Standard-GRF SYCL sources (vector_add is standard GRF, compiled into PYD)
# DoubleGRF kernel (fma_reduce) requires separate DLL - not yet integrated
set(SYCL_SRCS csrc/sdp.cpp)
set(ALL_SRCS ${SYCL_SRCS} csrc/entry.cpp)

Python_add_library(${MODULE_NAME} MODULE WITH_SOABI ${ALL_SRCS})

target_compile_definitions(${MODULE_NAME} PRIVATE TORCH_EXTENSION_NAME=${MODULE_NAME})

add_sycl_to_target(TARGET ${MODULE_NAME} SOURCES ${SYCL_SRCS})

if(WIN32)
    target_compile_options(${MODULE_NAME} PRIVATE -Wno-ignored-attributes /std:c++20)
else()
    target_compile_options(${MODULE_NAME} PRIVATE -std=c++20)
endif()

# Force oneAPI compiler headers before conda's conflicting headers
if(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
    target_include_directories(${MODULE_NAME} BEFORE PRIVATE
        "${SYCL_INCLUDE_DIR}/sycl"
        "${SYCL_INCLUDE_DIR}"
    )
endif()

target_include_directories(${MODULE_NAME} PRIVATE "${CMAKE_BINARY_DIR}/includes")
target_include_directories(${MODULE_NAME} PRIVATE ${TORCH_INCLUDE_DIRS})
target_include_directories(${MODULE_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/csrc")
target_include_directories(${MODULE_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/lgrf_uni")

find_library(TORCH_PYTHON_LIBRARY torch_python PATH "${TORCH_INSTALL_PREFIX}/lib")

target_link_libraries(${MODULE_NAME} PRIVATE
    ${TORCH_LIBRARIES}
    ${TORCH_PYTHON_LIBRARY}
)

# ── Install targets for wheel assembly ────────────────────────────────────────
install(TARGETS ${MODULE_NAME} LIBRARY DESTINATION sycl_kernels)
