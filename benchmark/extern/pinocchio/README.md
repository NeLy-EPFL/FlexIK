# Pinocchio benchmark

Benchmarks [Pinocchio](https://github.com/stack-of-tasks/pinocchio) against FlexIK, on both bodies (see `../../README.md`). Methodology mirrors `../../flexik_python/bench.py` and `../../flexik_rust/src/perf.rs` exactly (same fixtures, same metrics, same config values) so the numbers are directly comparable. See the [Benchmarks docs page](../../../docs/technical/benchmarks.md) for Pinocchio's modeling compromises and results.

## Running

`../../scripts/setup_extern.sh pinocchio` creates a Python 3.12 venv at `.venv312` (Pinocchio's pip wheels don't support Python 3.13+) and builds the native C++ benchmark below. Then:

```sh
cd benchmark/extern/pinocchio
.venv312/bin/python bench_pinocchio.py
```

Prints a correctness cross-check (synthetic exact-fit frames) followed by the 3 performance numbers, and writes one `../../plot/results/pinocchio-<body>.json` per body.

## Native C++ benchmark

`bench_pinocchio_cpp.cpp` is a native C++ port of `bench_pinocchio.py`: same model construction and Gauss-Newton/LM math, with the outer-loop linear algebra done in Eigen instead of numpy. It exists to measure Pinocchio's own C++ speed on this workload without Python/numpy overhead, so it is written the way an efficient C++ user would write it: it forms the normal equations from the stacked keypoint Jacobian in one product, solves them by LDLT (they are symmetric positive definite), allocates nothing per iteration, and is compiled with `-DNDEBUG` (Pinocchio and Eigen are header-only, so their runtime assertions would otherwise run inside the timed loop). It runs every body twice: in double precision (`pinocchio-cpp-<body>.json`, Pinocchio's default) and in single precision (`pinocchio-cpp-f32-<body>.json`, FlexIK's precision), by casting the model with `ModelTpl::cast<float>()`.

### Build

Pinocchio's C++ headers/libs and Boost are already available inside the Python venv's `cmeel.prefix` (no separate C++ install needed); Eigen (header-only) is reused from `../rbdl/eigen-src`, so `setup_extern.sh` needs RBDL set up first. Pinocchio's joint-model `boost::variant` has more alternatives (25) than Boost's default `BOOST_MPL_LIMIT_LIST_SIZE` (20), so the build passes the same defines Pinocchio's own `pinocchioTargets.cmake` uses for downstream consumers. Run it with `./bench_pinocchio_cpp`.

`json.hpp` is a verbatim copy of `../rbdl/json.hpp` (dependency-free JSON reader), kept local so this directory builds standalone. Unlike the RBDL/KDL benchmarks, the JSON body plan is parsed directly in double precision here (not via `../rbdl/forward_kinematics.hpp`'s float-based `BodyPlan`), to match Python's float64 arrays exactly.

`compile_flags.txt` mirrors the same include paths/defines for clangd (or any other compile_flags.txt-aware IDE) – without it, `pin::JointModel`/`ModelTpl::addJoint` calls show up as unresolved-overload errors, since the editor can't find Pinocchio's headers or the widened `BOOST_MPL_LIMIT_LIST_SIZE` the joint-model variant needs.
