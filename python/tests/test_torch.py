"""Tests for `flexik.torch` (the PyTorch `SolveIK` autograd.Function and its
`FlexIKSolve` nn.Module wrapper), on the planar arm built by `planar_arm`.

Skips entirely if PyTorch isn't installed (it's an optional dependency; see
pyproject.toml's `[torch]` extra).

Run with FlexIK's Python extension built for this interpreter (see
docs/getting-started/installation.md):

    cd python && maturin develop --release
    pytest tests/
"""

import functools
import math
import subprocess
import sys

import flexik
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import flexik.torch as qtorch  # noqa: E402

# gradcheck needs double precision to distinguish a real analytical-gradient
# bug from finite-difference roundoff.
torch.set_default_dtype(torch.float64)


def planar_arm(joint_weight_multipliers=(1, 1, 1, 1), joint2_fixed_angle=None):
    """An arm in the xy plane: `root` -> `joint1` -> `joint2` -> `tip`, with
    unit-length links along x. `joint1` and `joint2` each rotate about z, and
    `joint2` is limited to [-0.5, 0.5]. `joint_weight_multipliers` sets each
    joint's `weight_multiplier`.

    If `joint2_fixed_angle` is given, `joint2` has no DOF and is instead fixed
    at that angle (via its `offset_quat`). A `joint2` stuck at its limit should
    behave exactly like an arm with `joint2` fixed at that limit."""
    hinge = flexik.Dof(axis=(0, 0, 1))
    hinge_with_limits = flexik.Dof(axis=(0, 0, 1), limits=(-0.5, 0.5))
    names = ["root", "joint1", "joint2", "tip"]
    dofs = [[], [hinge], [hinge_with_limits], []]
    offset_quats = [(1, 0, 0, 0)] * 4
    if joint2_fixed_angle is not None:
        dofs[2] = []
        half = joint2_fixed_angle / 2
        offset_quats[2] = (math.cos(half), 0, 0, math.sin(half))
    joints = [
        flexik.Joint(
            name,
            parent=None if i == 0 else i - 1,
            offset_pos=(0, 0, 0) if i == 0 else (1, 0, 0),
            offset_quat=offset_quat,
            dofs=joint_dofs,
            weight_multiplier=multiplier,
        )
        for i, (name, joint_dofs, offset_quat, multiplier) in enumerate(
            zip(names, dofs, offset_quats, joint_weight_multipliers, strict=True)
        )
    ]
    return flexik.KinematicTree(joints)


def batched_solver(tree, neutral_weight=0.0, **kwargs):
    kwargs = {
        "n_iterations": 20,
        "position_tolerance": 0,
        "angle_tolerance": 0,
    } | kwargs
    config = flexik.SolverConfig(**kwargs)
    config.add_dof_neutral_prior(neutral_weight)
    return flexik.BatchedSolver(tree, config)


def arm_keypoint_positions(angles):
    """`(len(angles), 4, 3)` keypoint positions of `planar_arm()` with DOF values
    `angles[i]` in sample `i`."""
    return torch.tensor(
        [
            [
                (0, 0, 0),
                (1, 0, 0),
                (1 + math.cos(a1), math.sin(a1), 0),
                (
                    1 + math.cos(a1) + math.cos(a1 + a2),
                    math.sin(a1) + math.sin(a1 + a2),
                    0,
                ),
            ]
            for a1, a2 in angles
        ]
    )


def cameras():
    """Two pinhole cameras 5 units above the arm, looking down, offset along
    x. A pinhole projection depends on depth, unlike an orthographic one."""
    rot = np.diag([1.0, -1.0, -1.0])
    return [
        flexik.PinholeCamera(500, 500, 320, 240, (x, 0, 5), rot) for x in (-1.0, 1.0)
    ]


def project(positions, projections):
    """`(batch, n_views, 4, 2)` projections of `(batch, 4, 3)` positions."""
    projected = [
        [[projection.project(p)[0] for p in item] for projection in projections]
        for item in positions.numpy()
    ]
    return torch.tensor(np.array(projected), dtype=torch.float64)


ANGLES = [(0.3, 0.2), (0.35, 0.15), (0.25, 0.25)]


def test_forward_recovers_pose():
    positions = arm_keypoint_positions([(0.4, 0.3)])
    dof_values, root_pos, root_quat = qtorch.SolveIK.apply(
        batched_solver(planar_arm()), positions, torch.ones(1, 4)
    )
    assert dof_values[0].tolist() == pytest.approx([0.4, 0.3], abs=1e-3)
    assert root_pos[0].tolist() == pytest.approx([0, 0, 0], abs=1e-3)
    assert root_quat[0].tolist() == pytest.approx([1, 0, 0, 0], abs=1e-3)


def gradcheck(solver, positions, weights, projections=None, eps=1e-3):
    positions = positions.clone().requires_grad_(True)

    def func(positions):
        return qtorch.SolveIK.apply(solver, positions, weights, projections)

    # Looser than gradcheck's defaults: flexik computes in f32 regardless of
    # these float64 tensors, so a much smaller eps would just measure
    # quantization noise.
    return torch.autograd.gradcheck(func, (positions,), eps=eps, atol=2e-2, rtol=2e-2)


def test_gradcheck_3d():
    weights = torch.ones(len(ANGLES), 4)
    assert gradcheck(
        batched_solver(planar_arm()), arm_keypoint_positions(ANGLES), weights
    )


def test_gradcheck_rotated_root():
    """Non-identity root rotation, so `root_quat`'s gradient conversion to the
    rotation tangent space is exercised in full (it partly vanishes at the
    identity)."""
    rot_z = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    c, s = math.cos(0.7), math.sin(0.7)
    rot_x = torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    positions = arm_keypoint_positions(ANGLES) @ (rot_x @ rot_z).T
    weights = torch.ones(len(ANGLES), 4)
    assert gradcheck(batched_solver(planar_arm()), positions, weights)


def test_gradcheck_with_nonuniform_weights_and_multipliers():
    """Both the observation weights and the joints' `weight_multiplier`s must
    be folded into the gradient."""
    tree = planar_arm(joint_weight_multipliers=(1.0, 2.5, 1.0, 0.3))
    weights = torch.ones(len(ANGLES), 4)
    weights[:, 0] = 0.7
    weights[:, 2] = 1.3
    assert gradcheck(batched_solver(tree), arm_keypoint_positions(ANGLES), weights)


def test_gradcheck_two_cameras():
    projections = cameras()
    positions = project(arm_keypoint_positions(ANGLES), projections)
    weights = torch.ones(len(ANGLES), len(projections), 4)
    # Pixel observations are about 100 times larger than world positions, so
    # this eps is a comparable perturbation.
    solver = batched_solver(planar_arm())
    assert gradcheck(solver, positions, weights, projections, eps=1e-1)


def solve_and_differentiate(tree, positions):
    """Solves for one sample observed at `positions` (shape `(1, 4, 3)`, all
    weights 1). Returns `(dof_values, root_pos, root_quat)` and each one's
    Jacobian w.r.t. `positions`, from `SolveIK`'s backward pass."""

    def solve(positions):
        return qtorch.SolveIK.apply(batched_solver(tree), positions, torch.ones(1, 4))

    return solve(positions), torch.autograd.functional.jacobian(solve, positions)


def test_dof_at_limit_acts_as_fixed_joint():
    """The observations ask for a `joint2` angle beyond its limit, so the solve
    holds `joint2` at the limit. A small change to the observations then can't
    move `joint2`, so the arm must behave exactly like one whose `joint2` is
    fixed at that angle: same solution, same Jacobians, and a zero Jacobian
    for `joint2` itself.

    Finite differences can't check this: the backward pass drops the
    Gauss-Newton second-order term, which is exact only when the observations
    can be fit perfectly, and here they can't."""
    for joint2_target, joint2_limit in [(0.7, 0.5), (-0.6, -0.5)]:
        positions = arm_keypoint_positions([(0.3, joint2_target)])
        (dofs, pos, quat), (dofs_jac, pos_jac, quat_jac) = solve_and_differentiate(
            planar_arm(), positions
        )
        fixed_arm = planar_arm(joint2_fixed_angle=joint2_limit)
        (fixed_dofs, fixed_pos, fixed_quat), fixed_jacobians = solve_and_differentiate(
            fixed_arm, positions
        )
        fixed_dofs_jac, fixed_pos_jac, fixed_quat_jac = fixed_jacobians

        assert dofs[0, 1].item() == joint2_limit
        assert torch.all(dofs_jac[0, 1] == 0)
        # The arm's DOFs are `(joint1, joint2)`; the fixed arm's are `(joint1,)`.
        close = functools.partial(torch.testing.assert_close, atol=1e-4, rtol=0)
        close(dofs[:, :1], fixed_dofs)
        close(dofs_jac[:, :1], fixed_dofs_jac)
        close(pos, fixed_pos)
        close(pos_jac, fixed_pos_jac)
        close(quat, fixed_quat)
        close(quat_jac, fixed_quat_jac)


def test_mixed_batch_matches_samples_solved_alone():
    """`backward` re-solves only the samples with a DOF at a limit. In a batch
    mixing them with other samples, each sample must get the same gradient as
    when solved alone."""
    target_angles = [(0.3, 0.2), (0.3, 0.52), (0.25, 0.25), (0.3, -0.53)]
    solver, weights = batched_solver(planar_arm()), torch.ones(1, 4)

    def grad(positions):
        positions = positions.clone().requires_grad_(True)
        dof_values, root_pos, root_quat = qtorch.SolveIK.apply(
            solver, positions, weights.expand(len(positions), -1)
        )
        (dof_values.sum() + root_pos.sum() + root_quat.sum()).backward()
        return positions.grad

    positions = arm_keypoint_positions(target_angles)
    alone = torch.cat([grad(positions[i : i + 1]) for i in range(len(target_angles))])
    torch.testing.assert_close(grad(positions), alone)


def test_invalid_item_gets_zero_gradient_not_nan():
    """An item with no observed keypoints has no positive-definite
    linearization to differentiate through; its gradient should be exactly
    zero (not NaN/Inf), while a well-posed item in the same batch still gets
    a real gradient."""
    positions = torch.zeros(2, 4, 3)
    positions[1] = arm_keypoint_positions([(0.3, 0.2)])[0]
    positions.requires_grad_(True)
    weights = torch.zeros(2, 4)
    weights[1] = 1.0  # only item 1 is observed

    solver = batched_solver(planar_arm())
    dof_values, root_pos, root_quat = qtorch.SolveIK.apply(solver, positions, weights)
    (dof_values.sum() + root_pos.sum() + root_quat.sum()).backward()

    assert torch.all(positions.grad[0] == 0)
    assert torch.isfinite(positions.grad).all()
    assert positions.grad[1].abs().sum().item() > 0


def test_weights_requires_grad_raises():
    weights = torch.ones(1, 4, requires_grad=True)
    with pytest.raises(ValueError, match="weights"):
        qtorch.SolveIK.apply(
            batched_solver(planar_arm()), arm_keypoint_positions(ANGLES[:1]), weights
        )


def test_flexiksolve_module_matches_solveik():
    solver, projections = batched_solver(planar_arm()), cameras()
    positions = project(arm_keypoint_positions([(0.4, 0.3)]), projections)
    weights = torch.ones(1, len(projections), 4)

    from_module = qtorch.FlexIKSolve(solver, projections)(positions, weights)
    from_function = qtorch.SolveIK.apply(solver, positions, weights, projections)

    assert from_module[0][0].tolist() == pytest.approx([0.4, 0.3], abs=1e-3)
    for a, b in zip(from_module, from_function, strict=True):
        assert torch.equal(a, b)


def test_torch_py_raises_informative_error_without_pytorch():
    """flexik.torch should fail with an actionable message if PyTorch isn't
    installed, not an opaque ModuleNotFoundError. Runs in a subprocess with
    `torch` hidden via sys.modules, so it doesn't disturb the real torch
    import every other test in this file relies on."""
    script = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "try:\n"
        "    import flexik.torch\n"
        "except ImportError as e:\n"
        "    assert 'torch' in str(e).lower()\n"
        "    assert 'install' in str(e).lower()\n"
        "    print('OK')\n"
        "    sys.exit(0)\n"
        "print('FAIL: did not raise ImportError')\n"
        "sys.exit(1)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout
