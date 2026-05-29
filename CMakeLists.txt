cmake_minimum_required(VERSION 3.24)

# ==============================================================================
# 1. TOOLCHAIN OVERRIDE
# ==============================================================================
set(CMAKE_CXX_COMPILER "/usr/local/opt/llvm/bin/clang++")
set(CMAKE_C_COMPILER "/usr/local/opt/llvm/bin/clang")

project(InferenceEngine VERSION 1.0 LANGUAGES CXX)

# ==============================================================================
# 2. LANGUAGE STANDARDS
# ==============================================================================
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ==============================================================================
# 3. COMPILER FLAGS
# ==============================================================================
add_compile_options(
    -O3 
    -Wall 
    -Wextra 
    -Wpedantic 
    -Werror 
    -march=native
    -Wno-error=dtor-name
    -Wno-error=gnu-anonymous-struct
    -Wno-error=nested-anon-types
)

# ==============================================================================
# 4. EXECUTABLE & DIRECTORIES
# ==============================================================================
add_executable(engine src/main.cpp)

target_include_directories(engine SYSTEM PRIVATE 
    ${CMAKE_SOURCE_DIR}/third_party/metal-cpp
)

target_include_directories(engine PRIVATE 
    ${CMAKE_SOURCE_DIR}/include
)

# ==============================================================================
# 5. AUTOMATED SHADER DEPLOYMENT (New "Best of the Best" Addition)
# ==============================================================================
# This automatically clones kernels.metal into your build directory at compile time.
# No manual copying, no broken file paths at runtime.
configure_file(
    ${CMAKE_SOURCE_DIR}/src/kernels.metal 
    ${CMAKE_CURRENT_BINARY_DIR}/kernels.metal 
    COPYONLY
)

# ==============================================================================
# 6. HARDWARE LINKING
# ==============================================================================
target_link_libraries(engine PRIVATE
    "-framework Metal"
    "-framework Foundation"
    "-framework QuartzCore"
)