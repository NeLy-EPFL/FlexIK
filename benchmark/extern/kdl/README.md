# KDL benchmark

Benchmarks Orocos KDL's tree-based inverse kinematics against FlexIK, on both bodies (see `../../README.md`). See the [Benchmarks docs page](../../../docs/technical/benchmarks.md) for KDL's modeling compromises and results; `bench_kdl.cpp`'s header comment has the full write-up.

## Build and run

`../../scripts/setup_extern.sh kdl` builds KDL and Eigen from source into a local prefix at `install/` (no sudo needed) and compiles `bench_kdl`. Then:

```sh
cd benchmark/extern/kdl
./bench_kdl
```

`json.hpp` and `forward_kinematics.hpp` are verbatim copies of `../../flexik_cpp/`'s (dependency-free JSON reader + FK replica), kept local so this directory builds standalone.
