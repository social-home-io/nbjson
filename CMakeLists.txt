cmake_minimum_required(VERSION 3.24)
project(nbjson LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)

execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE NB_DIR
    RESULT_VARIABLE NB_DIR_RESULT
)
if(NOT NB_DIR_RESULT EQUAL 0)
    message(FATAL_ERROR "Could not locate nanobind's CMake package via "
        "'${Python_EXECUTABLE} -m nanobind --cmake_dir'.")
endif()
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)

# --- yyjson (upstream, unmodified; see vendor/yyjson/VERSION.txt) ----------------
add_library(yyjson STATIC vendor/yyjson/yyjson.c)
target_include_directories(yyjson PUBLIC vendor/yyjson)
target_compile_definitions(yyjson PRIVATE
    YYJSON_DISABLE_WRITER=1
    YYJSON_DISABLE_UTILS=1
    YYJSON_DISABLE_INCR_READER=1
    YYJSON_DISABLE_NON_STANDARD=1
    YYJSON_READER_DEPTH_LIMIT=1024
)
if(NOT MSVC)
    target_compile_options(yyjson PRIVATE -O3)
endif()
# GCC on aarch64: with the depth counter in play, loop-invariant motion over
# yyjson's goto-driven reader pushes its cursor out of a register, and every
# value then pays a store/load round trip. Without that pass the same source
# parses about twice as fast (measured with GCC 14: [null, ...] 61 -> 28 us,
# small ints 98 -> 47 us, [[1,2,3], ...] 191 -> 76 us). Only set where it was
# measured.
if(CMAKE_C_COMPILER_ID STREQUAL "GNU" AND
   CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    target_compile_options(yyjson PRIVATE -fno-tree-loop-im)
endif()

# --- extension -----------------------------------------------------------------
nanobind_add_module(
    _nbjson
    NB_STATIC LTO
    csrc/module.cpp
    csrc/serialize.cpp
    csrc/deserialize.cpp
    csrc/numpy.cpp
    csrc/fragment.cpp
    vendor/zmij/zmij.cc
)
target_link_libraries(_nbjson PRIVATE yyjson)
# zmij (float -> shortest decimal), header-only use; see vendor/zmij/VERSION.txt
target_include_directories(_nbjson PRIVATE vendor/zmij)
if(DEFINED SKBUILD_PROJECT_VERSION)
    target_compile_definitions(_nbjson PRIVATE
        NBJSON_VERSION="${SKBUILD_PROJECT_VERSION_FULL}")
endif()
if(NOT MSVC)
    target_compile_options(_nbjson PRIVATE -O3 -Wall -Wextra -Wno-missing-field-initializers)
endif()
if(APPLE)
    # The module uses a few CPython symbols (PyUnicode_New, _PyBytes_Resize,
    # _PyDict_NewPresized, …) that are not in nanobind's curated macOS
    # undefined-symbol list. Resolve all CPython symbols from the host
    # interpreter at load time, as Python extension modules traditionally do.
    target_link_options(_nbjson PRIVATE -Wl,-undefined,dynamic_lookup)
endif()

install(TARGETS _nbjson LIBRARY DESTINATION nbjson)
