# Builds FlexIK's C++ bindings as the CMake target `flexik` (a static library
# plus headers), and, if this is the top-level project, their tests. To use
# FlexIK from another CMake project, add this directory with `add_subdirectory`
# and link `flexik`, as examples/cpp/CMakeLists.txt does.
#
# The library itself is built by cargo (`cargo build -p flexik-cpp`), which
# also generates the headers in include/flexik/ (see build.rs).

cmake_minimum_required(VERSION 3.21)
project(flexik_cpp LANGUAGES CXX)

option(FLEXIK_CPP_RELEASE "Build the Rust side in release mode" ON)
option(FLEXIK_CPP_BUILD_TESTS "Build the C++ bindings' tests" ${PROJECT_IS_TOP_LEVEL})

if(FLEXIK_CPP_RELEASE)
  set(FLEXIK_CARGO_ARGS --release)
  set(FLEXIK_CARGO_PROFILE release)
else()
  set(FLEXIK_CARGO_ARGS "")
  set(FLEXIK_CARGO_PROFILE debug)
endif()
set(FLEXIK_REPO_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)
set(FLEXIK_LIBRARY ${FLEXIK_REPO_DIR}/target/${FLEXIK_CARGO_PROFILE}/libflexik_cpp.a)

# Always runs, leaving it to cargo to decide whether anything needs rebuilding.
add_custom_target(
  flexik_cargo_build
  COMMAND cargo build -p flexik-cpp ${FLEXIK_CARGO_ARGS}
  WORKING_DIRECTORY ${FLEXIK_REPO_DIR}
  BYPRODUCTS ${FLEXIK_LIBRARY}
  USES_TERMINAL
)

# The Rust standard library needs threads, dynamic loading and libm.
find_package(Threads REQUIRED)
add_library(flexik STATIC IMPORTED GLOBAL)
set_target_properties(
  flexik PROPERTIES
  IMPORTED_LOCATION ${FLEXIK_LIBRARY}
  INTERFACE_INCLUDE_DIRECTORIES ${CMAKE_CURRENT_SOURCE_DIR}/include
  INTERFACE_LINK_LIBRARIES "Threads::Threads;${CMAKE_DL_LIBS};m"
  INTERFACE_COMPILE_FEATURES cxx_std_20
)
add_dependencies(flexik flexik_cargo_build)

if(FLEXIK_CPP_BUILD_TESTS)
  add_executable(flexik_cpp_tests tests/test_main.cpp)
  target_link_libraries(flexik_cpp_tests PRIVATE flexik)
endif()
