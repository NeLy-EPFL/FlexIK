"""Correctness cross-check and latency/throughput benchmark for quickik's Python
bindings, mirroring `../quickik_rust` and `../quickik_cpp/bench.cpp`.

Needs quickik's Python extension (built in release mode), numpy, and scipy; e.g.
with `devtools-pyenv/`:

    cd devtools-pyenv && uv sync && source .venv/bin/activate
    cd ../python && maturin develop --release
    python ../benchmark/quickik_python/bench.py

Writes `../plot/results/quickik-python-<body>.json` per body.

Unlike the Rust and C++ benchmarks, the correctness checks compute solved
keypoint positions with an independent forward kinematics implementation, read
straight from the JSON body plan, rather than with quickik's own.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import quickik
from scipy.spatial.transform import Rotation as R

BENCHMARK_DIR = Path(__file__).resolve().parents[1]

# Each body's name, body plan, and fixtures, relative to `BENCHMARK_DIR`.
BODIES = [
    (
        "neuromechfly",
        "../examples/assets/neuromechfly/body_plan.json",
        "assets/fixtures.json",
    ),
    ("g1", "../examples/assets/g1/body_plan.json", "assets/fixtures_g1.json"),
]

# Weight of the DOF neutral prior, matching the Rust and C++ benchmarks.
NEUTRAL_WEIGHT = 1e-3
# Frames per worker for the multi-thread throughput metric.
SEGMENT_LEN = 200
# Worker count for the multi-thread throughput metric: fixed rather than
# detected, so the number doesn't depend on the machine's core count.
MULTITHREAD_N_THREADS = 8
# Frame count for the single-thread throughput metric.
SINGLE_THREAD_N_FRAMES = 1000
N_LATENCY_CALLS = 10_000
N_WARMUP_CALLS = 500
# Throughput metrics report the median of this many timed runs.
N_THROUGHPUT_RUNS = 5


@dataclass
class Body:
    name: str
    tree: quickik.KinematicTree
    fixtures: dict
    # The body plan's joints, as parsed from JSON.
    joints: list
    # Index of each joint's first DOF in `State.dof_values`, by joint name.
    dof_offsets: dict

    @classmethod
    def load(cls, name, body_plan, fixtures):
        body_plan_path = BENCHMARK_DIR / body_plan
        fixtures = json.loads((BENCHMARK_DIR / fixtures).read_text())
        joints = json.loads(body_plan_path.read_text())["joints"]
        assert [j["name"] for j in joints[1:]] == fixtures["leg_joint_names"]
        n_dofs = np.cumsum([0] + [len(j["dofs"]) for j in joints])
        dof_offsets = {
            j["name"]: int(n) for j, n in zip(joints, n_dofs[:-1], strict=True)
        }
        tree = quickik.KinematicTree.from_json_file(str(body_plan_path))
        return cls(name, tree, fixtures, joints, dof_offsets)


def forward_kinematics(body, state):
    """Keypoint positions of every joint but the root, independently of quickik."""
    world_pos, world_rot = {}, {}
    for j in body.joints:
        name, parent = j["name"], j["parent"]
        if parent is None:
            w, x, y, z = state.root_quat
            pos, rot = np.array(state.root_pos, dtype=float), R.from_quat([x, y, z, w])
        else:
            pos = world_pos[parent] + world_rot[parent].apply(j["offset_pos"])
            w, x, y, z = j["offset_quat"]
            rot = world_rot[parent] * R.from_quat([x, y, z, w])
        dof_start = body.dof_offsets[name]
        for i, dof in enumerate(j["dofs"]):
            angle = state.dof_values[dof_start + i]
            rot = rot * R.from_rotvec(np.array(dof["axis"]) * angle)
        world_pos[name], world_rot[name] = pos, rot
    return np.array([world_pos[j["name"]] for j in body.joints[1:]])


def solver_config(neutral_weight=NEUTRAL_WEIGHT, early_stop=True):
    """The default config plus a DOF neutral prior of weight `neutral_weight`.
    `early_stop=False` sets both tolerances to 0, so every solve runs the full
    `n_iterations`."""
    if early_stop:
        config = quickik.SolverConfig()
    else:
        config = quickik.SolverConfig(position_tolerance=0.0, angle_tolerance=0.0)
    config.add_dof_neutral_prior(neutral_weight)
    return config


def observations(target_ego):
    """One frame's observations, skipping the root (joint 0), which has no
    keypoint of its own."""
    return [
        quickik.KeypointObservation.position_3d(i + 1, p)
        for i, p in enumerate(target_ego)
    ]


def sequence(n_joints, frames, length=None):
    """One frame per entry of `frames`, tiled up to `length` frames. Built from
    arrays, which is much faster than one `KeypointObservation` per keypoint."""
    length = len(frames) if length is None else length
    targets = np.array([f["target_ego"] for f in frames], dtype=np.float32)
    targets = targets[np.arange(length) % len(frames)]
    positions = np.zeros((length, n_joints, 3), dtype=np.float32)
    positions[:, 1:] = targets
    # The root has weight 0, i.e. it's missing.
    weights = np.zeros((length, n_joints), dtype=np.float32)
    weights[:, 1:] = 1.0
    return quickik.ObservationSequence.from_arrays(positions, weights)


def residual_stats(solved, target):
    """Per-frame RMS and max 3D distance between keypoint arrays."""
    dists = np.linalg.norm(solved - np.asarray(target), axis=1)
    return np.sqrt((dists**2).mean()), dists.max()


def angle_error_deg(solved, ground_truth):
    """Largest absolute angle difference in degrees, modulo 2 pi."""
    wrapped = (np.asarray(solved) - ground_truth + np.pi) % (2 * np.pi) - np.pi
    return np.degrees(np.abs(wrapped)).max()


# -----------------------------------------------------------------------------
# Correctness
# -----------------------------------------------------------------------------
def run_synthetic_frames(body):
    """Bug hunt: targets that are *exactly* reachable (generated from this same
    model's forward kinematics, driven by recorded ground-truth joint angles),
    so the solver should converge to near-zero residual and, without the neutral
    prior, recover the known angles."""
    print("== Synthetic exact-fit frames (bug hunt), 3D ==")
    header = ["frame", "kpt rms", "kpt max", "angle err deg", "angle err deg (w=0)"]
    print(
        " ".join(f"{h:>{w}}" for h, w in zip(header, [6, 16, 16, 18, 20], strict=True))
    )
    default_solver = quickik.SingleFrameSolver(body.tree, solver_config())
    zero_reg_solver = quickik.SingleFrameSolver(body.tree, solver_config(0.0))
    for i, frame in enumerate(body.fixtures["synthetic_frames"]):
        obs = observations(frame["target_ego"])
        ground_truth = np.concatenate(frame["ground_truth_dof_angles_per_leg"])

        state = quickik.State.neutral_pose(body.tree)
        result = default_solver.solve(state, obs)
        solved = forward_kinematics(body, result.state)
        rms, max_ = residual_stats(solved, frame["target_ego"])
        angle_err = angle_error_deg(result.state.dof_values, ground_truth)

        state = quickik.State.neutral_pose(body.tree)
        result = zero_reg_solver.solve(state, obs)
        angle_err0 = angle_error_deg(result.state.dof_values, ground_truth)

        print(
            f"{i:>6} {rms:>16.6f} {max_:>16.6f} {angle_err:>18.4f} {angle_err0:>20.6f}"
        )
    print(
        "(kpt rms/max: 3D distance to target, model units. angle err: max abs "
        f'error over all {body.tree.n_dofs} DOFs, degrees, mod 2*pi. "w=0" = no '
        "neutral prior, isolating solver/FK correctness from the intentional "
        "regularization bias.)\n"
    )


def run_real_frames(body):
    """Real (noisy) mocap frames, warm-started frame to frame like real usage.
    Reports quickik's fit residual and, where the fixtures carry flygym.ik's
    reconstruction, the distance to it."""
    print("== Real mocap frames (cross-solver vs. flygym.ik), 3D ==")
    frames = body.fixtures["real_frames"]
    solver = quickik.SequentialSolver(body.tree, solver_config())
    results = solver.solve(sequence(len(body.joints), frames))

    fit, cross = [], []
    for result, frame in zip(results, frames, strict=True):
        solved = forward_kinematics(body, result.state)
        fit.append(residual_stats(solved, frame["target_ego"]))
        if "flygym_ik_reconstructed_ego" in frame:
            cross.append(residual_stats(solved, frame["flygym_ik_reconstructed_ego"]))

    def summary(stats):
        rms, max_ = np.array(stats).T
        rms_of_rms = np.sqrt((rms**2).mean())
        return f"rms={rms_of_rms:.5f}  mean={rms.mean():.5f}  max={max_.max():.5f}"

    print(f"over {len(frames)} frames:")
    print(f"  quickik fit residual to target:        {summary(fit)}")
    if cross:
        print(f"  cross-solver agreement (vs flygym.ik): {summary(cross)}\n")
    else:
        print(
            "  cross-solver agreement (vs flygym.ik): n/a (no reference in fixtures)\n"
        )


# -----------------------------------------------------------------------------
# Performance
# -----------------------------------------------------------------------------
def summarize(label, samples_s):
    """Prints a latency summary and returns the mean in microseconds."""
    samples_us = np.sort(samples_s) * 1e6
    mean = samples_us.mean()
    median, p95, p99 = np.percentile(samples_us, [50, 95, 99])
    print(
        f"{label:<32} n={len(samples_us):<7} mean={mean:>9.3f}us  "
        f"median={median:>9.3f}us  p95={p95:>9.3f}us  p99={p99:>9.3f}us  "
        f"min={samples_us[0]:>9.3f}us  max={samples_us[-1]:>9.3f}us"
    )
    return mean


def bench_single_frame_latency(tree, obs, early_stop):
    """Single-frame latency: a fresh neutral pose solved against a fixed target
    every call (no warm start). Returns one sample per call, in seconds."""
    solver = quickik.SingleFrameSolver(tree, solver_config(early_stop=early_stop))
    samples = []
    for i in range(N_WARMUP_CALLS + N_LATENCY_CALLS):
        state = quickik.State.neutral_pose(tree)
        start = time.perf_counter()
        solver.solve(state, obs)
        if i >= N_WARMUP_CALLS:
            samples.append(time.perf_counter() - start)
    return samples


def median_elapsed(run):
    """Median elapsed time in seconds of `N_THROUGHPUT_RUNS` calls of `run`, after
    one warm-up call."""
    run()
    times = []
    for _ in range(N_THROUGHPUT_RUNS):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def bench_single_thread_throughput(tree, seq):
    """Single-thread throughput: one `SequentialSolver.solve` call, each frame
    warm-started from the previous one, starting from the neutral pose like a
    fresh recording. Returns the elapsed time in seconds."""
    solver = quickik.SequentialSolver(tree, solver_config())

    def run():
        solver.reset()
        solver.solve(seq)

    return median_elapsed(run)


def bench_multithread_throughput(tree, seq, n_workers):
    """Multi-thread throughput: `SequentialSolver.solve_parallel` with exactly
    `n_workers` workers and no overlap between chunks. Returns the elapsed time
    in seconds."""
    solver = quickik.SequentialSolver(tree, solver_config())
    return median_elapsed(lambda: solver.solve_parallel(seq, n_workers))


def run_performance(body):
    """Runs every metric and writes `../plot/results/quickik-python-<body>.json`."""
    print("== Performance, 3D ==")
    tree, n_joints = body.tree, len(body.joints)

    # The same target as the Rust and C++ benchmarks.
    obs = observations(body.fixtures["synthetic_frames"][0]["target_ego"])
    print("-- single-frame latency, early stopping --")
    latency_us = summarize(
        "SingleFrameSolver.solve", bench_single_frame_latency(tree, obs, True)
    )
    print("-- single-frame latency, no early stopping --")
    latency_max_us = summarize(
        "SingleFrameSolver.solve", bench_single_frame_latency(tree, obs, False)
    )

    print("-- single-thread throughput (native-rate frames) --")
    frames = body.fixtures["native_rate_frames"]
    seq = sequence(n_joints, frames, SINGLE_THREAD_N_FRAMES)
    elapsed = bench_single_thread_throughput(tree, seq)
    single_thread_fps = len(seq) / elapsed
    print(
        f"{'SequentialSolver.solve':<32} n_frames={len(seq):<6} "
        f"median elapsed={elapsed * 1e3:>9.3f}ms  "
        f"throughput={single_thread_fps:>10.1f} frames/s"
    )

    print(
        f"-- multi-thread throughput (native-rate frames, "
        f"{MULTITHREAD_N_THREADS} threads) --"
    )
    seq = sequence(n_joints, frames, SEGMENT_LEN * MULTITHREAD_N_THREADS)
    elapsed = bench_multithread_throughput(tree, seq, MULTITHREAD_N_THREADS)
    multi_thread_fps = len(seq) / elapsed
    print(
        f"{'SequentialSolver.solve_parallel':<32} n_frames={len(seq):<6} "
        f"median elapsed={elapsed * 1e3:>9.3f}ms  "
        f"throughput={multi_thread_fps:>10.1f} frames/s\n"
    )

    results = {
        "name": "quickik-python",
        "body": body.name,
        "language": "python",
        "formulation": "whole-tree",
        "single_frame_latency_us": latency_us,
        "single_frame_latency_max_us": latency_max_us,
        "single_thread_throughput_fps": single_thread_fps,
        "multi_thread_throughput_fps": multi_thread_fps,
        "multi_thread_n_threads": MULTITHREAD_N_THREADS,
        "notes": None,
    }
    path = BENCHMARK_DIR / "plot" / "results" / f"quickik-python-{body.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    for name, body_plan, fixtures in BODIES:
        print(f"===== body: {name} =====\n")
        body = Body.load(name, body_plan, fixtures)
        run_synthetic_frames(body)
        run_real_frames(body)
        run_performance(body)
