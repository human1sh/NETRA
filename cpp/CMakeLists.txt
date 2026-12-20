cmake_minimum_required(VERSION 3.16)
project(netra_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-O3 -Wall -Wextra -Wpedantic)

add_library(netra_core STATIC
    src/netra_engine.cpp
)
target_include_directories(netra_core PUBLIC src)
set_target_properties(netra_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Standalone CLI + benchmark runner
add_executable(netra_bench src/netra_bench.cpp)
target_link_libraries(netra_bench PRIVATE netra_core)

# CTest self-test executable
enable_testing()
add_executable(netra_test src/netra_test.cpp)
target_link_libraries(netra_test PRIVATE netra_core)
add_test(NAME netra_physics_test COMMAND netra_test)

# Optional pybind11 extension for direct zero-copy Python calls
find_package(Python3 COMPONENTS Interpreter Development QUIET)
if(Python3_FOUND)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(PYBIND11_CMAKE_DIR)
        list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
        find_package(pybind11 CONFIG QUIET)
    endif()
endif()

if(pybind11_FOUND)
    message(STATUS "Building pybind11 module: netra_cpp")
    pybind11_add_module(netra_cpp src/netra_pybind.cpp)
    target_link_libraries(netra_cpp PRIVATE netra_core)
    target_compile_options(netra_cpp PRIVATE -O3)
else()
    message(STATUS "pybind11 not found; building C++ core + CLI + tests only.")
endif()
