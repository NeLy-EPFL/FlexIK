# Builds the C++ bindings' benchmark. From the repository root:
#   cmake -S benchmark/quickik_cpp -B benchmark/quickik_cpp/build -DCMAKE_BUILD_TYPE=Release
#   cmake --build benchmark/quickik_cpp/build -j

cmake_minimum_required(VERSION 3.21)
project(quickik_cpp_benchmark LANGUAGES CXX)

add_subdirectory(../../cpp quickik)

# For reading the fixtures and writing results
include(FetchContent)
FetchContent_Declare(
  json
  URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
)
FetchContent_MakeAvailable(json)

add_executable(quickik_cpp_benchmark bench.cpp)
target_link_libraries(quickik_cpp_benchmark PRIVATE quickik nlohmann_json::nlohmann_json)
target_compile_definitions(quickik_cpp_benchmark PRIVATE BENCHMARK_DIR="${CMAKE_CURRENT_SOURCE_DIR}/..")
