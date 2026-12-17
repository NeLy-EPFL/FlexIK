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
import gc
import math
import subprocess
import sys
import weakref

import flexik
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import flexik.torch as qtorch  # noqa: E402

# gradcheck needs double precision to distinguish a real analytical-gradient
# bug from finite-difference roundoff.
torch.set_default_dtype(torch.float64)


def planar_arm(
    joint_weight_multipliers=(1, 1, 1, 1), joint2_fixed_angle=None, neutrals=(0, 0)
):
    """An arm in the xy plane: `root` -> `joint1` -> `joint2` -> `tip`, with
    unit-length links along x. `joint1` and `joint2` each rotate about z, with
    neutral angles `neutrals`, and `joint2` is limited to [-0.5, 0.5].
    `joint_weight_multipliers` sets each joint's `weight_multiplier`.

    If `joint2_fixed_angle` is given, `joint2` instead has no DOF and is rigidly
    bent at that angle."""
    joint2 = {
        "dofs": [flexik.Dof(axis=(0, 0, 1), neutral=neutrals[1], limits=(-0.5, 0.5))]
    }
    if joint2_fixed_angle is not None:
        half = joint2_fixed_angle / 2
        joint2 = {"offset_quat": (math.cos(half), 0, 0, math.sin(half))}
    link, multipliers = (1, 0, 0), joint_weight_multipliers
    joints = [
        flexik.Joint("root", weight_multiplier=multipliers[0]),
        flexik.Joint(
            "joint1",
            parent=0,
            offset_pos=link,
            dofs=[flexik.Dof(axis=(0, 0, 1), neutral=neutrals[0])],
            weight_multiplier=multipliers[1],
        ),
        flexik.Joint(
            "joint2",
            parent=1,
            offset_pos=link,
            weight_multiplier=multipliers[2],
            **joint2,
        ),
        flexik.Joint(
            "tip", parent=2, offset_pos=link, weight_multiplier=multipliers[3]
        ),
    ]
    return flexik.KinematicTree(joints)


def batched_solver(tree, neutral_weight=0.0, upright_weight=0.0, **kwargs):
    kwargs = {
        "n_iterations": 20,
        "position_tolerance": 0,
        "angle_tolerance": 0,
    } | kwargs
    config = flexik.SolverConfig(**kwargs)
    config.add_dof_neutral_prior(hinge_weight=neutral_weight)
    if upright_weight > 0:
        # The arm lies in the xy plane, so its root is upright along z.
        config.add_root_upright_prior(upright_weight, (0, 0, 1), (0, 0, 1))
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


@pytest.mark.parametrize("angles", ANGLES)
def test_gradcheck_with_priors_at_zero_residual(angles):
    """With every DOF's neutral value at the observed pose and the root upright,
    the observations are fit exactly with every prior satisfied, so the
    backward pass's Gauss-Newton linearization is exact. The priors stiffen the
    solve, so its gradient differs from the prior-free one, and must still match
    finite differences."""
    solver = batched_solver(
        planar_arm(neutrals=angles), neutral_weight=1.0, upright_weight=1.0
    )
    assert gradcheck(solver, arm_keypoint_positions([angles]), torch.ones(1, 4))


def test_gradient_near_solution_with_priors():
    """When the observations can't be fit exactly, the backward pass is only
    approximate: it drops the Gauss-Newton second-order term, whose size grows
    with the residuals. For small residuals, the Jacobian of the solved state
    w.r.t. the observations stays within a few percent of finite differences
    (here, with residuals around 0.3% of a link's length, ~1%). `gradcheck` is
    elementwise, too strict for an approximation, so compare whole Jacobians.
    """
    torch.manual_seed(0)
    positions = arm_keypoint_positions(ANGLES)
    positions = positions + 0.003 * torch.randn_like(positions)
    solver = batched_solver(planar_arm(), neutral_weight=0.01, upright_weight=0.1)
    weights = torch.ones(len(ANGLES), 4)

    def solve(positions):
        outputs = qtorch.SolveIK.apply(solver, positions, weights)
        return torch.cat([output.flatten() for output in outputs])

    analytical = torch.autograd.functional.jacobian(solve, positions).flatten(1)
    eps, flat = 1e-3, positions.flatten()
    numerical = torch.stack(
        [
            (
                solve((flat + step).view_as(positions))
                - solve((flat - step).view_as(positions))
            )
            / (2 * eps)
            for step in eps * torch.eye(len(flat))
        ],
        dim=1,
    )
    error = (analytical - numerical).norm() / numerical.norm()
    assert error < 0.02


def test_outputs_not_kept_alive_by_reference_cycle():
    """Outputs, and through them the autograd graph upstream of the solve (e.g.
    a network's activations), must be freed as soon as they're unreferenced,
    not only when Python's cyclic garbage collector runs: storing an output on
    `ctx` instead of saving it with `ctx.save_for_backward` creates such a
    cycle (output -> its `grad_fn`, the ctx -> output)."""
    gc.disable()
    try:
        positions = arm_keypoint_positions(ANGLES).requires_grad_(True)
        outputs = qtorch.SolveIK.apply(
            batched_solver(planar_arm()), positions, torch.ones(len(ANGLES), 4)
        )
        refs = [weakref.ref(output) for output in outputs]
        del outputs
        assert all(ref() is None for ref in refs)
    finally:
        gc.enable()


def solve_flat(tree, positions):
    """Solves for one sample observed at `positions` (shape `(1, 4, 3)`, all
    weights 1). Returns the DOF values, root position and root quaternion,
    concatenated into one vector."""
    outputs = qtorch.SolveIK.apply(batched_solver(tree), positions, torch.ones(1, 4))
    return torch.cat([output.flatten() for output in outputs])


@pytest.mark.parametrize("joint2_target, joint2_limit", [(0.7, 0.5), (-0.6, -0.5)])
def test_dof_at_limit_acts_as_fixed_joint(joint2_target, joint2_limit):
    """The observations ask for a `joint2` angle beyond its limit, so the solve
    holds `joint2` at the limit. Small changes to the observations can't move
    it, so the solution and its Jacobian w.r.t. the observations must match an
    arm whose `joint2` is rigidly bent at the limit.

    Finite differences can't check this: the backward pass drops the
    Gauss-Newton second-order term, which is exact only when the observations
    can be fit perfectly, and here they can't."""

    def solve_arm(positions):
        return solve_flat(planar_arm(), positions)

    def solve_fixed_arm(positions):
        # Insert `joint2`'s angle, a constant, after `joint1`'s.
        out = solve_flat(planar_arm(joint2_fixed_angle=joint2_limit), positions)
        return torch.cat([out[:1], torch.tensor([joint2_limit]), out[1:]])

    positions = arm_keypoint_positions([(0.3, joint2_target)])
    jacobian = torch.autograd.functional.jacobian
    close = functools.partial(torch.testing.assert_close, atol=1e-4, rtol=0)
    close(solve_arm(positions), solve_fixed_arm(positions))
    close(jacobian(solve_arm, positions), jacobian(solve_fixed_arm, positions))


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
