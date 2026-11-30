# Examples

Tutorial-style examples fitting a body plan to a recorded keypoint trajectory, for two bodies: NeuroMechFly (a fly) and Unitree G1 (a humanoid robot).

| Example | Input |
| --- | --- |
| `from_3d` | 3D keypoint positions |
| `ortho2d` | 2D keypoints from one orthographic camera below the body |
| `from_cameras` | 2D keypoints from two pinhole cameras, 45° to the front left and front right, looking horizontally |

The 2D inputs are simulated by projecting the recorded 3D positions.

## Layout

- `assets/<body>/`: `body_plan.json` (the body plan) and `example_trajectory.json` (the recording: `fps`, `units`, `joint_names`, and `positions[frame][keypoint]`). `assets/make_example_trajectories.py` derives the trajectories from the benchmark fixtures.
- `rust/`, `python/`, `cpp/`: the examples in each language, each with a small `util` module for loading the trajectory and saving results, and an `output/` folder (not tracked by git) for the results.
- `plot_results.py`: renders any example's output as a video and compares results across languages.

## Running

```sh
cargo run --release -p quickik --example from_3d -- neuromechfly  # Rust; or g1, likewise for the other examples
uv run examples/python/from_3d.py neuromechfly                    # Python
./examples/cpp/build/from_3d neuromechfly                         # C++, after building (below)
uv run examples/plot_results.py                                   # plot every */output/*.json
uv run examples/plot_results.py --pdf-frame 0 <file.json> ...     # also save frame 0 as PDF
```

The C++ examples are built with CMake, which also builds QuickIK's C++ bindings (needs a Rust toolchain and a C++20 compiler) and downloads [nlohmann/json](https://github.com/nlohmann/json) for reading and writing JSON:

```sh
cmake -S examples/cpp -B examples/cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build examples/cpp/build -j
```

The Python examples declare their dependencies inline, including QuickIK's Python bindings by path, so `uv run` builds the bindings from source (needs a Rust toolchain) and rebuilds them when the Rust code changes. Alternatively, install the bindings into your own environment (see `docs/getting-started/installation.md`) and use `python` instead of `uv run`.

Every example writes numbers rounded to 3 decimal places to `<language>/output/<example>_<body>.json`, with the same fields in every language: `example`, `body`, `language`, `units`, `fps`, `joint_names`, `parents`, `observations` (`joint_indices`, `positions`), `fit` (`root_pos`, `root_quat_wxyz`, `dof_values`, `keypoint_positions`, all per frame), `views` (per camera: `name`, `image_size`, `projection` parameters, and `observed` 2D positions per frame), and `solve_time_s`.
