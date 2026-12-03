#!/usr/bin/env bash
# Fetches, builds, and sets up the third-party libraries that
# `run_all_benchmarks.sh` compares FlexIK against (KDL, RBDL, Pinocchio), all
# under benchmark/extern/<library>/ at pinned versions. Needs git, cmake, a C++17
# compiler, and uv; no sudo. Nothing built here embeds an absolute path into the
# repository, so moving or renaming the checkout doesn't break it.
#
# Usage: benchmark/scripts/setup_extern.sh [kdl|rbdl|pinocchio ...]
# (default: all three). Re-running it rebuilds from scratch, reusing only the
# fetched sources. Pinocchio's C++ benchmark reuses RBDL's Eigen, so set up RBDL
# first (the default order does).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXTERN="$REPO_ROOT/benchmark/extern"
JOBS="$(nproc)"

EIGEN_URL=https://gitlab.com/libeigen/eigen.git
EIGEN_REV=3147391d946bb4b6c68edd901f2add6ac1f31f8c # 3.4.0
KDL_URL=https://github.com/orocos/orocos_kinematics_dynamics.git
KDL_REV=c73370f06c4183eb5d96806affb4fa52eda5ce5b
RBDL_URL=https://github.com/rbdl/rbdl.git
RBDL_REV=e9af3bb013eedf25328332e340027e41da53a6bc # v3.3.1 + 7 commits
# Pinocchio's wheels don't support Python 3.13+. RBDL's Cython wrapper also
# needs Python's headers and libpython, which uv's standalone builds include.
PYTHON_VERSION=3.12.12
RBDL_PYTHON_PACKAGES=(cython==3.2.8 numpy==2.5.1)
PINOCCHIO_PYTHON_PACKAGES=(pin==4.1.0 numpy==2.5.1)

# Checks out `rev` of the repository at `url` into `dir`, fetching only that
# commit, unless `dir` already holds it.
fetch() {
    local dir="$1" url="$2" rev="$3"
    if [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null)" = "$rev" ]; then
        return
    fi
    rm -rf "$dir"
    git init -q "$dir"
    git -C "$dir" remote add origin "$url"
    git -C "$dir" fetch -q --depth 1 origin "$rev"
    git -C "$dir" -c advice.detachedHead=false checkout -q FETCH_HEAD
}

# Creates a fresh Python venv at `dir` with the given packages.
make_venv() {
    local dir="$1"
    shift
    rm -rf "$dir"
    uv venv -q --python "$PYTHON_VERSION" "$dir"
    uv pip install -q --python "$dir/bin/python" "$@"
}

setup_kdl() {
    echo "== KDL =="
    cd "$EXTERN/kdl"
    fetch eigen-src "$EIGEN_URL" "$EIGEN_REV"
    fetch okd-src "$KDL_URL" "$KDL_REV"
    rm -rf install eigen-src/build okd-src/orocos_kdl/build

    # Eigen is header-only, but KDL's CMake finds it through its installed
    # package config, so install both into the local prefix.
    cmake -S eigen-src -B eigen-src/build -DCMAKE_INSTALL_PREFIX="$PWD/install" \
        -DBUILD_TESTING=OFF
    cmake --install eigen-src/build
    cmake -S okd-src/orocos_kdl -B okd-src/orocos_kdl/build \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PWD/install" \
        -DCMAKE_PREFIX_PATH="$PWD/install" -DENABLE_TESTS=OFF \
        -DENABLE_EXAMPLES=OFF -DBUILD_MODELS=OFF
    cmake --build okd-src/orocos_kdl/build -j"$JOBS"
    cmake --install okd-src/orocos_kdl/build

    g++ -O3 -DNDEBUG -std=c++17 -pthread -DFLEXIK_ASSETS_DIR='"../../assets"' \
        -I install/include -I install/include/eigen3 -I install/include/kdl \
        -o bench_kdl bench_kdl.cpp \
        -L install/lib -lorocos-kdl -Wl,-rpath,'$ORIGIN/install/lib'
}

setup_rbdl() {
    echo "== RBDL =="
    cd "$EXTERN/rbdl"
    fetch eigen-src "$EIGEN_URL" "$EIGEN_REV"
    fetch rbdl-src "$RBDL_URL" "$RBDL_REV"
    rm -rf rbdl-src/build rbdl-src/build-python

    # RBDL's own find_package(Eigen3) doesn't find a source tree, so point it
    # at the headers directly. All addons off: only the core library is used.
    local common_flags=(
        -DCMAKE_BUILD_TYPE=Release
        -DCMAKE_DISABLE_FIND_PACKAGE_Eigen3=ON
        -DEIGEN3_INCLUDE_DIR="$PWD/eigen-src"
        -DRBDL_BUILD_ADDON_BALANCE=OFF -DRBDL_BUILD_ADDON_BENCHMARK=OFF
        -DRBDL_BUILD_ADDON_GEOMETRY=OFF -DRBDL_BUILD_ADDON_LUAMODEL=OFF
        -DRBDL_BUILD_ADDON_MUSCLE=OFF -DRBDL_BUILD_ADDON_MUSCLE_FITTING=OFF
        -DRBDL_BUILD_ADDON_URDFREADER=OFF -DRBDL_BUILD_CASADI=OFF
        -DRBDL_BUILD_EXECUTABLES=OFF -DRBDL_BUILD_TESTS=OFF
    )

    # Static library for the C++ benchmark.
    cmake -S rbdl-src -B rbdl-src/build "${common_flags[@]}" -DRBDL_BUILD_STATIC=ON
    cmake --build rbdl-src/build -j"$JOBS"
    g++ -O3 -DNDEBUG -std=c++17 -pthread -DFLEXIK_ASSETS_DIR='"../../assets"' \
        -I rbdl-src/include -I rbdl-src/build/include -I eigen-src \
        -o bench_rbdl bench_rbdl.cpp rbdl-src/build/librbdl.a

    # Cython wrapper for the Python benchmark, in a second build tree with a
    # shared library: the wrapper's CMake links against a target named `rbdl`,
    # which only exists with RBDL_BUILD_STATIC=OFF. Python's library and
    # headers are passed explicitly, since CMake's legacy FindPythonLibs
    # otherwise picks the system-wide Python regardless of PYTHON_EXECUTABLE.
    make_venv .venv312 "${RBDL_PYTHON_PACKAGES[@]}"
    local pyroot
    pyroot="$(.venv312/bin/python -c 'import sys; print(sys.base_prefix)')"
    PATH="$PWD/.venv312/bin:$PATH" cmake -S rbdl-src -B rbdl-src/build-python \
        "${common_flags[@]}" -DRBDL_BUILD_STATIC=OFF \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON \
        -DRBDL_BUILD_PYTHON_WRAPPER=ON \
        -DPYTHON_EXECUTABLE="$PWD/.venv312/bin/python" \
        -DPYTHON_LIBRARY="$pyroot/lib/libpython3.12.so" \
        -DPYTHON_INCLUDE_DIR="$pyroot/include/python3.12"
    PATH="$PWD/.venv312/bin:$PATH" cmake --build rbdl-src/build-python \
        -j"$JOBS" --target rbdl-python
}

setup_pinocchio() {
    echo "== Pinocchio =="
    cd "$EXTERN/pinocchio"
    [ -d ../rbdl/eigen-src ] || {
        echo "Pinocchio's C++ benchmark needs ../rbdl/eigen-src; set up rbdl first" >&2
        exit 1
    }

    # The pip wheels also ship Pinocchio's C++ headers and libraries, plus
    # Boost, under cmeel.prefix, so the C++ benchmark builds against those.
    make_venv .venv312 "${PINOCCHIO_PYTHON_PACKAGES[@]}"
    local cmeel=.venv312/lib/python3.12/site-packages/cmeel.prefix
    # Pinocchio's joint-model variant has more alternatives than Boost's
    # default limits allow; these match pinocchioTargets.cmake. -DNDEBUG matters
    # most here: Pinocchio and Eigen are header-only, so without it their
    # runtime assertions run inside the timed solve loop.
    g++ -O3 -DNDEBUG -std=c++17 -pthread \
        -DBOOST_MPL_LIMIT_LIST_SIZE=30 -DBOOST_MPL_LIMIT_VECTOR_SIZE=30 \
        -DBOOST_MPL_CFG_NO_PREPROCESSED_HEADERS -DBOOST_FUSION_INVOKE_MAX_ARITY=12 \
        -I "$cmeel/include" -I ../rbdl/eigen-src \
        -L "$cmeel/lib" -Wl,-rpath,"\$ORIGIN/$cmeel/lib" \
        -o bench_pinocchio_cpp bench_pinocchio_cpp.cpp -lpinocchio_default
}

libraries=("$@")
[ "${#libraries[@]}" -gt 0 ] || libraries=(kdl rbdl pinocchio)
for library in "${libraries[@]}"; do
    case "$library" in
    kdl | rbdl | pinocchio) "setup_$library" ;;
    *)
        echo "unknown library '$library', expected kdl, rbdl, or pinocchio" >&2
        exit 1
        ;;
    esac
done
echo "Done."
