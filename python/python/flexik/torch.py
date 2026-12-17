"""PyTorch integration for FlexIK.

`SolveIK` is a `torch.autograd.Function` wrapping `BatchedSolver.solve`: it
differentiates through the *converged* pose of the batched Gauss-Newton solve
via implicit differentiation of the fixed point (adjoint solve against the
solve's own Cholesky factor), rather than unrolling the solver's iterations.
`FlexIKSolve` is a thin `nn.Module` wrapper around it.

Observations are either 3D positions, or 2D positions in any number of views
(e.g. calibrated cameras), laid out as in `ObservationSequence.from_arrays`.
`BatchedSolver.solve` returns the *residual* Jacobian, already mapped through
each observation's projection, so the adjoint solve below never needs to know
which projections were used.

Constraints inherited from `BatchedSolver`:
- The kinematic tree must be free-floating (not fixed-base), and the solver
  config can't have smoothness priors. `BatchedSolver(...)` raises `ValueError`
  otherwise.
- Gradients are only computed for positions, not weights (that would need the
  solve's residual vector, which isn't exposed) and not a projection's own
  parameters.
- Items whose last Gauss-Newton iteration wasn't positive-definite get a
  zeroed gradient (their forward values are still meaningful; there just
  isn't a usable linearization to differentiate through).
- A DOF that ends exactly at one of its limits is treated as a constant: no
  gradient flows through it, and it doesn't couple the other DOFs' gradients.

Accuracy: the gradient is exact only where the solve fits the observations
exactly (zero residual), priors included. Implicit differentiation needs the
Hessian of the solve's objective, and this uses the Gauss-Newton matrix
`J^T W J` (plus the priors' terms), which drops a second-order term
proportional to the residuals. So the gradient is approximate when the
observations can't be fit exactly, and the error grows with the residuals. It
grows faster along directions that the observations barely constrain, such as
depth for 2D observations from one view, where only the priors' (possibly
small) weights hold the solve in place. For example, fitting the legs of a fly
model (42 DOFs) to top-down 2D keypoints with residuals around 4% of a leg's
length, the gradient's error is under 10% with a DOF neutral prior weight of
0.2, but with a weight of 0.01, it is uncorrelated with the true gradient.
Check it against finite differences for your own model and data when residuals
are large.
"""

try:
    import torch
except ImportError as e:
    # PyTorch is an optional dependency (the `torch` extra), so users can install
    # whichever build they need (e.g. for their CUDA version). Anyone importing
    # flexik.torch already uses PyTorch anyway.
    raise ImportError(
        "flexik.torch requires PyTorch, which isn't installed in this environment. "
        "Install it with `pip install flexik[torch]`, or install PyTorch yourself."
    ) from e

import numpy as np

import flexik

__all__ = ["FlexIKSolve", "SolveIK"]


def _to_tensor(array, device, dtype):
    return torch.from_numpy(array).to(device=device, dtype=dtype)


class SolveIK(torch.autograd.Function):
    """Differentiable batched inverse-kinematics solve.

    `forward(batched_solver, positions, weights, projections=None)` returns
    `(dof_values, root_pos, root_quat)`:
    - `dof_values`: `(batch_size, n_dofs)`.
    - `root_pos`: `(batch_size, 3)`.
    - `root_quat`: `(batch_size, 4)`, `(w, x, y, z)`.

    Inputs, with every joint of `batched_solver.kinematic_tree` in joint order:
    - 3D observations (`projections=None`): `positions` is
      `(batch_size, n_joints, 3)` and `weights` is `(batch_size, n_joints)`.
    - 2D observations: `projections` is a list of `n_views` projections (e.g.
      `flexik.PinholeCamera`), `positions` is
      `(batch_size, n_views, n_joints, 2)` and `weights` is
      `(batch_size, n_views, n_joints)`.

    A weight that isn't positive (including NaN) marks a missing keypoint.
    `batched_solver` and `projections` are treated as constants (no gradient);
    only `positions` gets one back.
    """

    @staticmethod
    def forward(ctx, batched_solver, positions, weights, projections=None):
        if weights.requires_grad:
            raise ValueError(
                "SolveIK doesn't support gradients w.r.t. weights (only positions): "
                "pass weights.detach(), or a tensor that never had requires_grad set"
            )

        positions_np = positions.detach().cpu().numpy()
        weights_np = weights.detach().cpu().numpy()
        if projections is None:
            batch = flexik.ObservationSequence.from_arrays(
                pos_3d=positions_np, weights_3d=weights_np
            )
        else:
            batch = flexik.ObservationSequence.from_arrays(
                projections=projections, pos_2d=positions_np, weights_2d=weights_np
            )
        result = batched_solver.solve(batch, with_grad=True)

        device, dtype = positions.device, positions.dtype

        # The weight the solve actually used for each observation: missing
        # keypoints count as 0, and every weight is multiplied by its joint's
        # `weight_multiplier`. Joints are the last axis in both layouts.
        tree = batched_solver.kinematic_tree
        multipliers = _to_tensor(tree.joint_weight_multipliers, device, dtype)
        effective_weights = torch.where(weights > 0, weights, 0) * multipliers

        # `is_free` marks the state entries that `backward` differentiates through:
        # all root entries, plus every DOF that isn't at one of its limits. A DOF
        # at a limit stays there when the observations change slightly, so its
        # gradient is 0. The solver clamps DOFs to exactly the limit value, so
        # `==` finds them.
        limits = tree.dof_limits  # (n_dofs, 2)
        at_limit = (result.dof_values == limits[:, 0]) | (
            result.dof_values == limits[:, 1]
        )
        root_is_free = np.ones((len(at_limit), tree.n_root_dofs), dtype=bool)
        is_free = np.concatenate([root_is_free, ~at_limit], axis=1)

        root_quat = _to_tensor(result.root_quat, device, dtype)
        # One entry per observation, in the solve's (and Jacobian rows') order.
        ctx.effective_weights = effective_weights.reshape(weights.shape[0], -1)
        ctx.positions_shape = positions.shape
        ctx.jacobian = _to_tensor(result.jacobian, device, dtype)
        ctx.cholesky_l = _to_tensor(result.cholesky_l, device, dtype)
        ctx.cholesky_valid = torch.from_numpy(result.cholesky_valid).to(device=device)
        ctx.is_free = torch.from_numpy(is_free).to(device=device)
        # An output must be saved with `save_for_backward`, not stored on `ctx`
        # directly: that would create a reference cycle (output -> its
        # `grad_fn`, i.e. `ctx` -> output) keeping the whole upstream graph
        # alive until Python's cyclic garbage collector runs.
        ctx.save_for_backward(root_quat)

        return (
            _to_tensor(result.dof_values, device, dtype),
            _to_tensor(result.root_pos, device, dtype),
            root_quat,
        )

    @staticmethod
    def backward(ctx, grad_dof_values, grad_root_pos, grad_root_quat):
        weights = ctx.effective_weights  # (batch, n_observations)
        # (batch, obs_dim * n_observations, state_dim), already projected through
        # each observation's projection for 2D observations.
        jacobian = ctx.jacobian
        cholesky_l = ctx.cholesky_l  # (batch, state_dim, state_dim)
        valid = ctx.cholesky_valid  # (batch,) bool
        (root_quat,) = ctx.saved_tensors  # (batch, 4), (w, x, y, z)

        batch_size, n_rows, state_dim = jacobian.shape
        n_observations = weights.shape[1]
        obs_dim = n_rows // n_observations

        # The incoming gradient is w.r.t. the 4 quaternion components, but the
        # solver's state (and thus `jacobian` and `cholesky_l`) represents the
        # root rotation as a 3-dim world-frame rotation vector `delta`, applied
        # as `q_new = exp(delta) * q` (see `State::apply_delta`). Convert with
        # the chain rule, `d(Loss)/d(delta) = (dq/d(delta))^T @ grad_q`, where
        # for `q = (w, vec)`, `dq/d(delta)` at `delta = 0` is
        # `0.5 * [-vec^T; w*I - skew(vec)]`.
        qw, qvec = root_quat[..., 0], root_quat[..., 1:4]
        gw, gvec = grad_root_quat[..., 0], grad_root_quat[..., 1:4]
        v_rot_tangent = 0.5 * (
            qw.unsqueeze(-1) * gvec
            - gw.unsqueeze(-1) * qvec
            + torch.linalg.cross(qvec, gvec, dim=-1)
        )

        # `v = dLoss/dx`, where `x` is the solved state (root position, root
        # rotation, then every DOF) and `Loss` is whatever the caller computes
        # from it. (batch, state_dim)
        v = torch.cat([grad_root_pos, v_rot_tangent, grad_dof_values], dim=-1)

        # Samples whose solve failed have no usable factor. Use the identity
        # instead to avoid NaNs; their gradient is zeroed below anyway.
        eye = torch.eye(state_dim, dtype=cholesky_l.dtype, device=cholesky_l.device)
        safe_cholesky_l = torch.where(valid.view(-1, 1, 1), cholesky_l, eye)

        # The solver stops where its objective's gradient is 0. Differentiating
        # that condition gives `dx/d(obs_pos_k) = jtj^-1 @ J_k^T * weight_k`, so
        # by the chain rule `dLoss/d(obs_pos_k) = weight_k * J_k @ jtj^-1 @ v`.
        # `mu = jtj^-1 @ v` is the same for every observation `k`: compute it
        # once. `jtj` is the matrix `cholesky_l` factors. (batch, state_dim, 1)
        mu = torch.cholesky_solve(v.unsqueeze(-1), safe_cholesky_l, upper=False)

        # A DOF at a limit stays there when the observations change slightly,
        # so its `dx/d(obs_pos_k)` is 0. For each sample (entry along the batch
        # dimension) with such a DOF, redo `mu` with that DOF removed from `jtj`
        # and overwrite the sample's row of `mu`.
        sample_has_clamped_dofs = (~ctx.is_free).any(dim=-1)  # (batch,) bool
        if sample_has_clamped_dofs.any():
            is_free = ctx.is_free[sample_has_clamped_dofs]  # (n, state_dim) bool
            # (n, state_dim, state_dim)
            chol_l = safe_cholesky_l[sample_has_clamped_dofs]
            jtj = chol_l @ chol_l.mT
            # Zero the clamped DOFs' rows and columns (`are_both_free[b, i, j]` is
            # True only if state entries `i` and `j` are both free), then put 1.0
            # on their diagonal entries so the matrix stays invertible.
            are_both_free = is_free.unsqueeze(-1) & is_free.unsqueeze(-2)
            is_clamped = (~is_free).to(jtj.dtype)
            jtj_with_clamped_held = jtj * are_both_free + torch.diag_embed(is_clamped)
            v_with_clamped_zeroed = (v[sample_has_clamped_dofs] * is_free).unsqueeze(-1)
            mu[sample_has_clamped_dofs] = torch.cholesky_solve(
                v_with_clamped_zeroed,
                torch.linalg.cholesky(jtj_with_clamped_held),
                upper=False,
            )
        # (batch, state_dim), zero for invalid samples.
        mu = mu.squeeze(-1) * valid.unsqueeze(-1).to(mu.dtype)

        # d(Loss)/d(obs_pos_k) = weight_k * J_k @ mu, per observation.
        jac_per_obs = jacobian.view(batch_size, n_observations, obs_dim, state_dim)
        grad_positions = weights.unsqueeze(-1) * torch.einsum(
            "bnij,bj->bni", jac_per_obs, mu
        )

        return None, grad_positions.reshape(ctx.positions_shape), None, None


class FlexIKSolve(torch.nn.Module):
    """Thin `nn.Module` wrapper around `SolveIK`, for dropping into a model.

    Holds `batched_solver` and `projections` (fixed for this module's lifetime;
    `None` for 3D observations). `forward(positions, weights)` returns
    `(dof_values, root_pos, root_quat)`. See `SolveIK` for the input layout and
    constraints.
    """

    def __init__(self, batched_solver, projections=None):
        super().__init__()
        self.batched_solver = batched_solver
        self.projections = projections

    def forward(self, positions, weights):
        return SolveIK.apply(self.batched_solver, positions, weights, self.projections)
