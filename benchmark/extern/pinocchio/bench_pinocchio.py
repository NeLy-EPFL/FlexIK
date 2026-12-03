"""Correctness cross-check and throughput/latency benchmark for Pinocchio,
mirroring `benchmark/flexik_python/bench.py` / `benchmark/flexik_rust/src/perf.rs`
so all three are directly comparable.

Pinocchio has no built-in general-purpose IK solver, so this script:

  1. Builds the full neuromechfly body plan (thorax free-flyer + 6 legs x 7
     DOFs each = 42 DOFs) directly via Pinocchio's `model.addJoint`/`addFrame`
     API (no URDF), generalizing `poc_one_leg.py` to all 6 legs. See
     `build_full_model` below.
  2. Implements its own Gauss-Newton/Levenberg-Marquardt IK loop on top of
     `pin.computeJointJacobians`, matching FlexIK's
     own solver (`src/solver.rs`) as closely as possible: position-only 3-row
     residuals per keypoint, LM diagonal damping, the same DOF neutral and
     smoothness priors as FlexIK's benchmarks (which use the examples'
     settings), and the same early-stopping rule (position/angle delta
     tolerances), capped at `n_iterations`. See `solve_ik` below.

Run with the dedicated Python 3.12 venv (Pinocchio's wheels don't support
3.13+):

    cd /path/to/flexik/benchmark/extern/pinocchio
    .venv312/bin/python bench_pinocchio.py

Runs against every body in `BODIES` below (currently the neuromechfly fly and
a Unitree G1 humanoid) and writes one results file per body.

See README.md for modeling compromises (mirrored-leg axis handling,
multiprocessing standing in for FlexIK's in-process thread pool) and the
numbers from the last run.
"""

import json
import multiprocessing
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pinocchio as pin

HERE = Path(__file__).resolve().parent
BENCHMARK_DIR = HERE.parents[1]
ASSETS_DIR = BENCHMARK_DIR / "assets"

# One body to benchmark: its body plan, matching fixtures file, and the weight
# of the DOF neutral and smoothness priors (same as FlexIK's benchmarks).
BODIES = [
    {
        "name": "neuromechfly",
        "body_plan": "../../examples/assets/neuromechfly/body_plan.json",
        "fixtures": "fixtures.json",
        "prior_weight": 1e-3,
    },
    {
        "name": "g1",
        "body_plan": "../../examples/assets/g1/body_plan.json",
        "fixtures": "fixtures_g1.json",
        "prior_weight": 1e-2,
    },
]

# Gauss-Newton/LM config, matching FlexIK's SolverConfig::default() exactly
# (src/solver.rs) for a fair comparison.
N_ITERATIONS = 10
DAMPING = 1e-6
POSITION_TOLERANCE = 1e-3
ANGLE_TOLERANCE = 1e-3

# -----------------------------------------------------------------------------
# Model construction: thorax free-flyer + 6 legs x (3+2+1+1) revolute DOFs,
# generalizing poc_one_leg.py to all 6 legs and handling mirrored (right-side)
# legs' signed axes (e.g. [-1, 0, 0]).
# -----------------------------------------------------------------------------
_AXIS_JOINTS = [pin.JointModelRX, pin.JointModelRY, pin.JointModelRZ]


def _axis_to_joint(axis):
    """Maps a (possibly negative) unit axis like [-1, 0, 0] to a Pinocchio
    RX/RY/RZ joint (always defined about the *positive* axis) plus a sign.

    Rotating by `sign * theta` about the positive axis is identical to
    rotating by `theta` about `sign * (positive axis)`, since
    R(-n, -t) = R(n, t). So a mirrored-leg DOF with axis [-1, 0, 0] and
    JSON angle `theta` is reproduced exactly by a `JointModelRX` driven with
    angle `-theta` - no extra rotation needs to be baked into the joint
    placement.
    """
    axis = np.asarray(axis, dtype=float)
    idx = int(np.argmax(np.abs(axis)))
    sign = float(np.sign(axis[idx]))
    return _AXIS_JOINTS[idx](), sign


class Keypoints(NamedTuple):
    """The keypoints' operational frames, plus what's needed to compute all
    their Jacobians at once in `solve_ik`."""

    frame_ids: list[int]
    # (n_keypoints, 1, nv): 1 where velocity index j moves keypoint k (j is in
    # the support of k's parent joint), else 0.
    support_mask: np.ndarray

    @classmethod
    def from_model(cls, model, frame_ids):
        mask = np.zeros((len(frame_ids), 1, model.nv))
        for k, fid in enumerate(frame_ids):
            for joint_id in model.supports[model.frames[fid].parentJoint]:
                joint = model.joints[joint_id]
                if joint.nv > 0:  # skips the universe joint
                    mask[k, 0, joint.idx_v : joint.idx_v + joint.nv] = 1.0
        return cls(list(frame_ids), mask)


def build_full_model(body_plan_path):
    """Builds the full root + limb-chain Pinocchio model from the JSON body
    plan (a free-flyer root plus one chain of single-DOF revolute joints per
    named JSON node, generalizing poc_one_leg.py to an arbitrary body plan -
    e.g. the fly's thorax + 6 legs or the G1 humanoid's pelvis + 29 DOFs).

    Returns:
        model: the `pin.Model`.
        keypoints: the `Keypoints`, one per non-root body-plan joint node, in
            the same order as the matching fixtures file's `leg_joint_names` /
            `target_ego` - verified by an assertion in the caller.
        q_neutral: `model.nq`-sized neutral configuration (root at the
            origin/identity orientation, each DOF at its own JSON
            `neutral`, sign-adjusted per `_axis_to_joint`).
        dof_signs: array of +-1, one per DOF, in JSON DOF-flatten order
            (matches `state.dof_angles` / `ground_truth_dof_angles_per_leg`
            convention used by FlexIK's own benchmarks) - needed to convert
            a solved Pinocchio angle back to the JSON's signed-axis
            convention for cross-checks.
        dof_names: DOF names, same order as `dof_signs`.
    """
    with open(body_plan_path) as f:
        body_plan = json.load(f)
    joints = body_plan["joints"]
    root_name = joints[0]["name"]

    model = pin.Model()
    root_id = model.addJoint(
        0, pin.JointModelFreeFlyer(), pin.SE3.Identity(), root_name
    )
    model.appendBodyToJoint(root_id, pin.Inertia.Zero(), pin.SE3.Identity())

    parent_joint_id = {root_name: root_id}
    keypoint_frame_ids = []
    keypoint_names = []
    dof_signs = []
    dof_neutral_json = []
    dof_names = []

    for node in joints[1:]:
        name = node["name"]
        parent_id = parent_joint_id[node["parent"]]
        qw, qx, qy, qz = node["offset_quat"]
        offset = pin.SE3(
            pin.Quaternion(qw, qx, qy, qz).matrix(),
            np.array(node["offset_pos"], dtype=float),
        )

        if not node["dofs"]:
            # Leaf keypoint with no DOFs (claw tip): fixed operational frame.
            frame = pin.Frame(name, parent_id, 0, offset, pin.FrameType.OP_FRAME)
            keypoint_frame_ids.append(model.addFrame(frame))
            keypoint_names.append(name)
            continue

        # One single-DOF revolute joint per scalar DOF; only the first
        # carries the translational offset from the parent keypoint, the
        # rest are collocated (identity placement).
        current_parent = parent_id
        placement = offset
        last_joint_id = None
        for dof in node["dofs"]:
            joint_model, sign = _axis_to_joint(dof["axis"])
            joint_id = model.addJoint(
                current_parent, joint_model, placement, dof["name"]
            )
            model.appendBodyToJoint(joint_id, pin.Inertia.Zero(), pin.SE3.Identity())
            dof_signs.append(sign)
            dof_neutral_json.append(dof["neutral"])
            dof_names.append(dof["name"])
            current_parent = joint_id
            placement = pin.SE3.Identity()
            last_joint_id = joint_id

        parent_joint_id[name] = last_joint_id
        # Operational frame at this node's own keypoint (tip of its DOF
        # chain - position is independent of that chain's own rotations).
        frame = pin.Frame(
            name, last_joint_id, 0, pin.SE3.Identity(), pin.FrameType.OP_FRAME
        )
        keypoint_frame_ids.append(model.addFrame(frame))
        keypoint_names.append(name)

    dof_signs = np.array(dof_signs)
    dof_neutral_pin = dof_signs * np.array(dof_neutral_json)
    q_neutral = pin.neutral(model)
    q_neutral[7:] = dof_neutral_pin

    keypoints = Keypoints.from_model(model, keypoint_frame_ids)
    return model, keypoints, q_neutral, dof_signs, dof_names


# -----------------------------------------------------------------------------
# Gauss-Newton/LM inverse kinematics, matching src/solver.rs's math shape.
# -----------------------------------------------------------------------------
def solve_ik(
    model,
    data,
    keypoints,
    target,
    q0,
    neutral_q,
    prior_weight,
    prev_q=None,
    disable_early_stop=False,
):
    """Runs up to `N_ITERATIONS` Gauss-Newton steps from `q0` toward `target`
    (an (n_keypoints, 3) array of world positions, one per
    `keypoints.frame_ids` entry - the thorax has no residual term, matching
    FlexIK's `Missing` convention for the root keypoint).

    Like FlexIK's DOF priors, `prior_weight` pulls the leg DOFs toward
    `neutral_q` and, if given, toward the previous frame's solution `prev_q`.

    `disable_early_stop=True` always runs the full `N_ITERATIONS`, ignoring
    `POSITION_TOLERANCE`/`ANGLE_TOLERANCE` - the worst case if a frame never
    converges early.

    Returns the converged configuration `q` (size `model.nq`).
    """
    q = q0.copy()
    nv = model.nv
    idx_root = np.arange(6)
    idx_dofs = np.arange(6, nv)

    for _ in range(N_ITERATIONS):
        pin.computeJointJacobians(model, data, q)
        pin.updateFramePlacements(model, data)

        # All keypoints' position Jacobians at once, rather than one
        # `pin.getFrameJacobian` call per keypoint (whose Python call overhead
        # would dominate). `data.J` holds every joint's world-frame Jacobian,
        # i.e. the spatial velocity at the world origin, so a keypoint at `p`
        # moves with linear velocity `v + w x p`, restricted to the joints
        # that move it. Equal to `getFrameJacobian(..., LOCAL_WORLD_ALIGNED)`.
        points = np.array([data.oMf[fid].translation for fid in keypoints.frame_ids])
        lin, ang = data.J[:3], data.J[3:]
        cross = np.cross(ang.T[None], points[:, None, :]).transpose(0, 2, 1)
        jac = ((lin[None] + cross) * keypoints.support_mask).reshape(-1, nv)
        residual = (target - points).reshape(-1)
        jtj = jac.T @ jac
        jtr = jac.T @ residual

        # DOF neutral and smoothness priors on the leg DOFs only (not the
        # root), matching src/priors.rs.
        jtj[idx_dofs, idx_dofs] += prior_weight
        jtr[idx_dofs] += prior_weight * (neutral_q[7:] - q[7:])
        if prev_q is not None:
            jtj[idx_dofs, idx_dofs] += prior_weight
            jtr[idx_dofs] += prior_weight * (prev_q[7:] - q[7:])

        # Levenberg-Marquardt relative damping on the full diagonal.
        diag = np.diagonal(jtj)
        jtj[np.diag_indices(nv)] += DAMPING * np.maximum(diag, 1.0)

        try:
            delta = np.linalg.solve(jtj, jtr)
        except np.linalg.LinAlgError:
            delta = np.zeros(nv)

        q = pin.integrate(model, q, delta)

        if disable_early_stop:
            continue
        max_pos = np.abs(delta[idx_root[:3]]).max()
        max_ang = np.abs(delta[idx_root[3:].tolist() + idx_dofs.tolist()]).max()
        if max_pos <= POSITION_TOLERANCE and max_ang <= ANGLE_TOLERANCE:
            break

    return q


# -----------------------------------------------------------------------------
# Correctness cross-check (mirrors bench.py's run_correctness, abbreviated).
# -----------------------------------------------------------------------------
def run_correctness(
    model, data, keypoints, q_neutral, dof_signs, fixtures, prior_weight
):
    print("== Synthetic exact-fit frames (bug hunt) ==")
    print(f"{'frame':>6} {'kpt rms':>16} {'kpt max':>16} {'angle err deg':>18}")
    for i, frame in enumerate(fixtures["synthetic_frames"]):
        target = np.array(frame["target_ego"])
        # Groups (e.g. one per fly leg, or per G1 limb) may have differing
        # lengths, so concatenate rather than np.array(...).flatten() (which
        # errors on a ragged list of lists).
        ground_truth = np.concatenate(
            [
                np.asarray(group, dtype=float)
                for group in frame["ground_truth_dof_angles_per_leg"]
            ]
        )

        q = solve_ik(model, data, keypoints, target, q_neutral, q_neutral, prior_weight)
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        solved_pts = np.array(
            [data.oMf[fid].translation for fid in keypoints.frame_ids]
        )
        residual = np.linalg.norm(solved_pts - target, axis=1)

        solved_angles_json = dof_signs * q[7:]
        wrapped = (solved_angles_json - ground_truth + np.pi) % (2 * np.pi) - np.pi
        angle_err_deg = np.degrees(np.abs(wrapped)).max()

        print(
            f"{i:>6} {np.sqrt((residual**2).mean()):>16.6f} {residual.max():>16.6f} "
            f"{angle_err_deg:>18.4f}"
        )
    print(
        f"(kpt rms/max: 3D distance to target, model units. angle err: max abs "
        f"error over all {len(dof_signs)} DOFs, degrees, mod 2*pi, converted "
        f"back to the JSON's signed-axis convention via dof_signs.)\n"
    )


# -----------------------------------------------------------------------------
# Performance (mirrors perf.rs / flexik_python/bench.py).
# -----------------------------------------------------------------------------
def summarize(label, samples_sec):
    """Prints a latency summary and returns every statistic, in microseconds."""
    samples_us = np.sort(np.array(samples_sec) * 1e6)
    n = len(samples_us)
    median, p95, p99 = np.percentile(samples_us, [50, 95, 99])
    stats = {
        "mean": float(samples_us.mean()),
        "median": float(median),
        "p95": float(p95),
        "p99": float(p99),
        "min": float(samples_us[0]),
        "max": float(samples_us[-1]),
    }
    print(
        f"{label:<42} n={n:<7} mean={stats['mean']:>9.3f}us  median={median:>9.3f}us  "
        f"p95={p95:>9.3f}us  p99={p99:>9.3f}us  "
        f"min={stats['min']:>9.3f}us  max={stats['max']:>9.3f}us  "
        f"throughput={1e6 / stats['mean']:>10.1f} calls/s"
    )
    return stats


def solve_sequence(
    model,
    data,
    keypoints,
    q_neutral,
    prior_weight,
    targets,
    disable_early_stop=False,
    samples=None,
):
    """Warm-started sequence solve from the neutral pose: frame i+1's initial q
    is frame i's converged q, and the smoothness prior pulls toward it, matching
    FlexIK's `SequentialSolver`. Appends each frame's solve time in seconds to
    `samples`, if given."""
    q, prev_q = q_neutral.copy(), None
    for target in targets:
        t0 = time.perf_counter()
        q = solve_ik(
            model,
            data,
            keypoints,
            target,
            q,
            q_neutral,
            prior_weight,
            prev_q,
            disable_early_stop,
        )
        if samples is not None:
            samples.append(time.perf_counter() - t0)
        prev_q = q


def bench_single_thread_sequence(
    model,
    data,
    keypoints,
    q_neutral,
    prior_weight,
    targets,
    disable_early_stop=False,
):
    """Times one warm-started sequence solve after an untimed warm-up pass.
    Returns one sample per frame, in seconds: both the single-frame latency and
    the single-thread throughput come from these."""
    args = (model, data, keypoints, q_neutral, prior_weight, targets)
    solve_sequence(*args, disable_early_stop)
    samples = []
    solve_sequence(*args, disable_early_stop, samples)
    return samples


# Multi-thread ("multi-process") sequence throughput -----------------------
# Python's GIL means CPU-bound numpy/Pinocchio code can't run in real
# parallel threads, so this uses multiprocessing (separate processes)
# instead of FlexIK's in-process thread pool - see README.md.
MULTITHREAD_N_PROCESSES = 8
CHUNK_LEN = 300  # frames per process, tiled from native_rate_frames if needed
# Frame count for the single-thread sequence-throughput metric, tiled from
# the 300-frame native-rate fixture - larger than the multi-thread metric's
# per-worker chunk since this one has no worker count to divide by.
SINGLE_THREAD_N_FRAMES = 1000

_worker_state = {}


def _init_worker(body_plan_path, prior_weight):
    model, keypoints, q_neutral, _, _ = build_full_model(body_plan_path)
    _worker_state["model"] = model
    _worker_state["data"] = model.createData()
    _worker_state["keypoints"] = keypoints
    _worker_state["q_neutral"] = q_neutral
    _worker_state["prior_weight"] = prior_weight


def _solve_chunk(chunk_targets):
    # Cold start at the chunk's beginning.
    solve_sequence(
        _worker_state["model"],
        _worker_state["data"],
        _worker_state["keypoints"],
        _worker_state["q_neutral"],
        _worker_state["prior_weight"],
        chunk_targets,
    )


def bench_multithread_sequence_throughput(chunks, body_plan_path, prior_weight):
    """Solves `len(chunks)` chunks in parallel processes, each warm-started
    within itself but cold at its own start. Measures wall-clock time from
    dispatch to all chunks done."""
    with multiprocessing.Pool(
        MULTITHREAD_N_PROCESSES,
        initializer=_init_worker,
        initargs=(body_plan_path, prior_weight),
    ) as pool:
        pool.map(_solve_chunk, chunks)  # warm up (spawns + JITs numpy, etc.)
        t0 = time.perf_counter()
        pool.map(_solve_chunk, chunks)
        elapsed = time.perf_counter() - t0
    return elapsed


def write_results_json(
    body,
    latency,
    latency_max,
    multi_thread_throughput_fps,
):
    results = {
        "name": "pinocchio",
        "body": body,
        "language": "python",
        "formulation": "whole-tree",
        "single_frame_latency_us": latency["mean"],
        "single_frame_latency_max_us": latency_max["mean"],
        "single_frame_latency_stats_us": latency,
        "single_thread_throughput_fps": 1e6 / latency["mean"],
        "multi_thread_throughput_fps": multi_thread_throughput_fps,
        "multi_thread_n_threads": MULTITHREAD_N_PROCESSES,
        "notes": (
            "Pinocchio has no built-in IK solver; this benchmarks a hand-written "
            "Gauss-Newton/LM loop (position-only residuals, LM damping, DOF "
            "neutral and smoothness priors, early stopping) on top of "
            "pin.computeJointJacobians, with all keypoint Jacobians computed "
            "at once in numpy, matching FlexIK's SolverConfig::default() math "
            "shape. 'multi-thread' throughput uses multiprocessing (8 separate "
            "processes), not an in-process thread pool, since Python's GIL "
            "prevents real multi-threaded parallelism for CPU-bound numpy/"
            "Pinocchio code - not directly comparable to FlexIK's in-process "
            "segmented solve."
        ),
    }
    out_dir = BENCHMARK_DIR / "plot" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"pinocchio-{body}.json").write_text(json.dumps(results, indent=2))


def run_performance(
    body_name,
    body_plan_path,
    model,
    data,
    keypoints,
    q_neutral,
    fixtures,
    prior_weight,
):
    print(f"Pinocchio benchmark (nq={model.nq}, nv={model.nv})\n")

    native_targets = [np.array(f["target_ego"]) for f in fixtures["native_rate_frames"]]
    single_thread_targets = [
        native_targets[i % len(native_targets)] for i in range(SINGLE_THREAD_N_FRAMES)
    ]
    print(
        "-- single-frame latency and single-thread throughput (native-rate frames, "
        "warm-started) --"
    )
    args = (model, data, keypoints, q_neutral, prior_weight)
    latency = summarize(
        "solve_ik() (warm-started)",
        bench_single_thread_sequence(*args, single_thread_targets),
    )

    # Early stop disabled, so every call runs the full N_ITERATIONS - the
    # worst case if a frame never converges early.
    print(
        f"\n-- single-frame latency (native-rate frames, warm-started), early stop "
        f"disabled ({N_ITERATIONS} iterations) --"
    )
    latency_max = summarize(
        "solve_ik() (forced max iterations)",
        bench_single_thread_sequence(
            *args, single_thread_targets, disable_early_stop=True
        ),
    )

    print(
        f"\n-- multi-thread sequence throughput (multiprocessing, "
        f"{MULTITHREAD_N_PROCESSES} processes x {CHUNK_LEN} frames each) --"
    )
    chunks = [
        [
            native_targets[i % len(native_targets)]
            for i in range(p * CHUNK_LEN, (p + 1) * CHUNK_LEN)
        ]
        for p in range(MULTITHREAD_N_PROCESSES)
    ]
    total_frames = sum(len(c) for c in chunks)
    elapsed = bench_multithread_sequence_throughput(
        chunks, body_plan_path, prior_weight
    )
    multithread_fps = total_frames / elapsed
    print(
        f"solve (multiprocess)                n_frames={total_frames:<6} elapsed={elapsed * 1e3:>9.3f}ms  "
        f"throughput={multithread_fps:>10.1f} frames/s"
    )

    write_results_json(body_name, latency, latency_max, multithread_fps)
    print(f"\nWrote ../../plot/results/pinocchio-{body_name}.json")


if __name__ == "__main__":
    for body in BODIES:
        print(f"\n########## body: {body['name']} ##########\n")

        body_plan_path = ASSETS_DIR / body["body_plan"]
        fixtures_path = ASSETS_DIR / body["fixtures"]

        fixtures = json.loads(fixtures_path.read_text())
        assert [j["name"] for j in json.loads(body_plan_path.read_text())["joints"]][
            1:
        ] == fixtures["leg_joint_names"], (
            f"joint order must match {fixtures_path.name}'s leg_joint_names for target_ego indexing to line up"
        )

        model, keypoints, q_neutral, dof_signs, dof_names = build_full_model(
            body_plan_path
        )
        data = model.createData()

        prior_weight = body["prior_weight"]
        run_correctness(
            model,
            data,
            keypoints,
            q_neutral,
            dof_signs,
            fixtures,
            prior_weight,
        )
        run_performance(
            body["name"],
            body_plan_path,
            model,
            data,
            keypoints,
            q_neutral,
            fixtures,
            prior_weight,
        )
