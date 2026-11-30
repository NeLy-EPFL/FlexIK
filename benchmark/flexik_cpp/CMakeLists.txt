# Builds the C++ bindings' benchmark. From the repository root:
#   cmake -S benchmark/flexik_cpp -B benchmark/flexik_cpp/build -DCMAKE_BUILD_TYPE=Release
#   cmake --build benchmark/flexik_cpp/build -j

cmake_minimum_required(VERSION 3.21)
project(flexik_cpp_benchmark LANGUAGES CXX)

add_subdirectory(../../cpp flexik)

# For reading the fixtures and writing results
include(FetchContent)
FetchContent_Declare(
  json
  URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
)
FetchContent_MakeAvailable(json)

add_executable(flexik_cpp_benchmark bench.cpp)
target_link_libraries(flexik_cpp_benchmark PRIVATE flexik nlohmann_json::nlohmann_json)
target_compile_definitions(flexik_cpp_benchmark PRIVATE BENCHMARK_DIR="${CMAKE_CURRENT_SOURCE_DIR}/..")
