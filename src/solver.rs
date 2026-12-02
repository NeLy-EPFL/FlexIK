//! Solver configuration, per-frame results, the Gauss-Newton core shared by all
//! solvers, and [`SingleFrameSolver`].

use std::sync::Arc;

use nalgebra::linalg::Cholesky;
use nalgebra::{DMatrix, DVector, Dyn, SVector, Vector2, Vector3};

use crate::body_plan::{DofType, KinematicTree};
use crate::error::{Result, bail};
use crate::forward::{ForwardKinematicsWorkspace, forward_kinematics_unchecked};
use crate::observation::{KeypointObservation, ObservationSequence, ObservedPosition};
use crate::priors::{
    DofNeutralPrior, DofSmoothnessPrior, Priors, RootSmoothnessPrior, RootUprightPrior,
};
use crate::state::State;
use crate::utils::is_valid_weight;

// =============================================================================
//  Configuration
// =============================================================================

/// Iteration settings (fixed at construction) plus priors (added with the
/// `add_*` methods, each at most once). No priors by default.
///
/// Copied into each solver on construction. Checked there too: root priors
/// on a fixed-base tree, DOF priors missing a weight for a DOF type the tree
/// has, and smoothness priors in [`SingleFrameSolver`] or
/// [`BatchedSolver`](crate::batched_solver::BatchedSolver), are errors.
#[derive(Clone, Debug)]
pub struct SolverConfig {
    n_iterations: usize,
    position_tolerance: f32,
    angle_tolerance: f32,
    damping: f32,
    pub(crate) priors: Priors,
}

impl Default for SolverConfig {
    /// `n_iterations = 10`, `position_tolerance = 1e-3`,
    /// `angle_tolerance = 1e-3`, `damping = 1e-6`, no priors.
    fn default() -> Self {
        Self::new(10, 1e-3, 1e-3, 1e-6)
    }
}

impl SolverConfig {
    /// - `n_iterations`: maximum number of Gauss-Newton steps per frame.
    /// - `position_tolerance`, `angle_tolerance`: stop early once a step's
    ///   largest length component (root position and slide DOFs) is at most
    ///   `position_tolerance` *and* its largest angle component (root rotation
    ///   and hinge DOFs) is at most `angle_tolerance` (radians). Set both to 0
    ///   to always run `n_iterations` steps.
    /// - `damping`: Levenberg-Marquardt damping, relative to the normal
    ///   equations' diagonal (floored at 1). Only for numerical stability, so
    ///   keep it very small (e.g. 1e-6).
    pub fn new(
        n_iterations: usize,
        position_tolerance: f32,
        angle_tolerance: f32,
        damping: f32,
    ) -> Self {
        Self {
            n_iterations,
            position_tolerance,
            angle_tolerance,
            damping,
            priors: Priors::default(),
        }
    }

    pub fn n_iterations(&self) -> usize {
        self.n_iterations
    }

    pub fn position_tolerance(&self) -> f32 {
        self.position_tolerance
    }

    pub fn angle_tolerance(&self) -> f32 {
        self.angle_tolerance
    }

    pub fn damping(&self) -> f32 {
        self.damping
    }

    /// Pulls each DOF toward its [`neutral`](crate::body_plan::Dof::neutral)
    /// value, with per-DOF weight `hinge_weight` or `slide_weight` (by DOF
    /// type) times `Dof::weight_multiplier`. Improves robustness to missing or
    /// noisy keypoints, but biases the solution toward the neutral pose.
    ///
    /// The two weights are separate since hinge values are angles and slide
    /// values are lengths. Each is optional, but building a solver fails if
    /// the tree has a DOF type whose weight is `None`. Pass `Some(0.0)` to
    /// leave a DOF type unregularized.
    pub fn add_dof_neutral_prior(
        &mut self,
        hinge_weight: Option<f32>,
        slide_weight: Option<f32>,
    ) -> Result<()> {
        check_dof_weights(hinge_weight, slide_weight)?;
        let prior = DofNeutralPrior {
            hinge_weight,
            slide_weight,
        };
        set_once(&mut self.priors.dof_neutral, prior, "DOF neutral")
    }

    /// Pulls the root's local `body_up` axis toward the world-frame `world_up`
    /// (e.g. +z, or a tilted vector on a slope), leaving rotation about the up
    /// axis free. Both vectors are normalized.
    pub fn add_root_upright_prior(
        &mut self,
        weight: f32,
        body_up: Vector3<f32>,
        world_up: Vector3<f32>,
    ) -> Result<()> {
        check_weight(weight)?;
        let (Some(body_up), Some(world_up)) =
            (body_up.try_normalize(0.0), world_up.try_normalize(0.0))
        else {
            bail!("body_up and world_up must be nonzero");
        };
        let prior = RootUprightPrior {
            weight,
            body_up,
            world_up,
        };
        set_once(&mut self.priors.root_upright, prior, "root upright")
    }

    /// Pulls each DOF toward its value in the previous frame, with per-DOF
    /// weight `hinge_weight` or `slide_weight` (by DOF type) times
    /// `Dof::weight_multiplier`. Inactive on a sequence's first frame. The
    /// weights follow the same rules as in
    /// [`add_dof_neutral_prior`](Self::add_dof_neutral_prior).
    pub fn add_dof_smoothness_prior(
        &mut self,
        hinge_weight: Option<f32>,
        slide_weight: Option<f32>,
    ) -> Result<()> {
        check_dof_weights(hinge_weight, slide_weight)?;
        let prior = DofSmoothnessPrior {
            hinge_weight,
            slide_weight,
        };
        set_once(&mut self.priors.dof_smoothness, prior, "DOF smoothness")
    }

    /// Pulls the root position and rotation toward the previous frame's, with
    /// separate weights since their units differ (length vs radians). Inactive
    /// on a sequence's first frame.
    pub fn add_root_smoothness_prior(
        &mut self,
        position_weight: f32,
        rotation_weight: f32,
    ) -> Result<()> {
        check_weight(position_weight)?;
        check_weight(rotation_weight)?;
        let prior = RootSmoothnessPrior {
            position_weight,
            rotation_weight,
        };
        set_once(&mut self.priors.root_smoothness, prior, "root smoothness")
    }
}

fn check_weight(weight: f32) -> Result<()> {
    if !is_valid_weight(weight) {
        bail!("prior weights must be finite and non-negative, got {weight}");
    }
    Ok(())
}

fn check_dof_weights(hinge_weight: Option<f32>, slide_weight: Option<f32>) -> Result<()> {
    if hinge_weight.is_none() && slide_weight.is_none() {
        bail!("a DOF prior needs a hinge weight, a slide weight, or both");
    }
    for weight in [hinge_weight, slide_weight].into_iter().flatten() {
        check_weight(weight)?;
    }
    Ok(())
}

fn set_once<T>(slot: &mut Option<T>, value: T, name: &str) -> Result<()> {
    if slot.is_some() {
        bail!("a {name} prior was already added");
    }
    *slot = Some(value);
    Ok(())
}

// =============================================================================
//  Results
// =============================================================================

/// One frame's converged pose and, optionally, its linearization.
#[derive(Clone, Debug)]
pub struct SolverResult {
    pub state: State,
    /// World-frame keypoint positions at `state`, in joint order. `Some` if
    /// and only if the solve had `with_fk: true`.
    pub keypoint_pos: Option<Vec<Vector3<f32>>>,
    /// Residual Jacobian `(n_rows, state_dim)`: one row block per observation,
    /// in the frame's input order, 3 rows for a 3D observation and 2 for a 2D
    /// one (already mapped through its projection). Weight-0 observations get
    /// rows too. Evaluated at the returned `state`. `Some` if and only if the
    /// solve had `with_grad: true`.
    pub jacobian: Option<DMatrix<f32>>,
    /// Cholesky factorization of the normal-equations matrix (priors and
    /// damping included) at the same linearization as `jacobian`. `Some` if
    /// and only if the solve had `with_grad: true` and that matrix was
    /// positive-definite. It covers every DOF, including those at one of
    /// their limits. For implicit differentiation, treat those as constants
    /// (drop their rows and columns) as `flexik.torch` does, since they don't
    /// move when the observations change slightly.
    pub cholesky_l: Option<Cholesky<f32, Dyn>>,
}

// =============================================================================
//  Gauss-Newton core
// =============================================================================

/// The Gauss-Newton solver shared by all public solvers: one per thread, since
/// it owns its scratch buffers.
#[derive(Clone)]
pub(crate) struct SolverCore {
    tree: Arc<KinematicTree>,
    config: SolverConfig,
    fk: ForwardKinematicsWorkspace,
    jtj: DMatrix<f32>,
    jtr: DVector<f32>,
    delta: DVector<f32>,
    /// Scratch for one 2D observation's projected compact Jacobian.
    jacobian_2d: Vec<Vector2<f32>>,
}

impl SolverCore {
    pub fn new(tree: &Arc<KinematicTree>, config: &SolverConfig) -> Result<Self> {
        config.priors.check_tree(tree)?;
        let state_dim = tree.state_dim();
        Ok(Self {
            tree: Arc::clone(tree),
            config: config.clone(),
            fk: ForwardKinematicsWorkspace::new(tree),
            jtj: DMatrix::zeros(state_dim, state_dim),
            jtr: DVector::zeros(state_dim),
            delta: DVector::zeros(state_dim),
            jacobian_2d: vec![Vector2::zeros(); tree.max_n_upstream()],
        })
    }

    pub fn tree(&self) -> &Arc<KinematicTree> {
        &self.tree
    }

    pub fn config(&self) -> &SolverConfig {
        &self.config
    }

    pub fn check_state(&self, state: &State) -> Result<()> {
        state.check_tree(&self.tree, "solver")
    }

    pub fn check_observations(&self, observations: &[KeypointObservation]) -> Result<()> {
        let max_joint_idx = observations.iter().map(|o| o.joint_idx).max();
        if let Some(idx) = max_joint_idx
            && idx >= self.tree.n_joints()
        {
            bail!(
                "observation of joint {idx}, but the tree has {} joints",
                self.tree.n_joints()
            );
        }
        // A negative or NaN weight would make `jtj` indefinite or NaN, so the
        // Cholesky solve would fail and the solve stop silently.
        if let Some(obs) = observations.iter().find(|o| !is_valid_weight(o.weight)) {
            bail!(
                "observation of joint {} has weight {}, but weights must be finite \
                 and non-negative",
                obs.joint_idx,
                obs.weight
            );
        }
        Ok(())
    }

    pub fn check_sequence(&self, sequence: &ObservationSequence) -> Result<()> {
        for frame in sequence.frames() {
            self.check_observations(frame)?;
        }
        Ok(())
    }

    /// Runs up to `n_iterations` Gauss-Newton steps on `state` in place.
    /// Arguments must already be checked against the tree.
    pub fn solve_frame(
        &mut self,
        state: &mut State,
        prev_state: Option<&State>,
        observations: &[KeypointObservation],
        with_grad: bool,
        with_fk: bool,
    ) -> SolverResult {
        for _ in 0..self.config.n_iterations {
            forward_kinematics_unchecked(&mut self.fk, state);
            self.build_normal_equations(state, prev_state, observations);
            self.hold_dofs_at_limits(state);
            self.solve_normal_equations();
            state.apply_delta(&self.delta);
            if self.has_converged() {
                break;
            }
        }

        // Both outputs below are evaluated at the returned state.
        if with_fk || with_grad {
            forward_kinematics_unchecked(&mut self.fk, state);
        }
        let keypoint_pos = with_fk.then(|| self.fk.keypoint_positions().to_vec());
        let (jacobian, cholesky_l) = if with_grad {
            self.linearize(state, prev_state, observations)
        } else {
            (None, None)
        };
        SolverResult {
            state: state.clone(),
            keypoint_pos,
            jacobian,
            cholesky_l,
        }
    }

    #[inline(never)]
    fn linearize(
        &mut self,
        state: &State,
        prev_state: Option<&State>,
        observations: &[KeypointObservation],
    ) -> (Option<DMatrix<f32>>, Option<Cholesky<f32, Dyn>>) {
        self.build_normal_equations(state, prev_state, observations);
        let jacobian = self.residual_jacobian(observations);
        (Some(jacobian), Cholesky::new(self.jtj.clone()))
    }

    fn build_normal_equations(
        &mut self,
        state: &State,
        prev_state: Option<&State>,
        observations: &[KeypointObservation],
    ) {
        // `fill` on the contiguous slice is much faster than the generic
        // `Matrix::fill`.
        self.jtj.as_mut_slice().fill(0.0);
        self.jtr.as_mut_slice().fill(0.0);

        let tree = &*self.tree;
        for obs in observations {
            let j = obs.joint_idx;
            let weight = obs.weight * tree.joint_weight_multipliers()[j];
            if weight == 0.0 {
                continue;
            }
            let state_indices = tree.upstream_state_indices(j);
            let jacobian_3d = self.fk.keypoint_jacobian(j);
            let keypoint_pos = self.fk.keypoint_positions()[j];
            match &obs.position {
                ObservedPosition::Position3D(obs_pos) => {
                    let residual = obs_pos - keypoint_pos;
                    accumulate_observation(
                        jacobian_3d,
                        &residual,
                        weight,
                        state_indices,
                        &mut self.jtj,
                        &mut self.jtr,
                    );
                }
                ObservedPosition::Position2D(obs_pos, projection) => {
                    let (pos_2d, d_pos2d_d_pos3d) = projection.project(&keypoint_pos);
                    let jacobian_2d = &mut self.jacobian_2d[..jacobian_3d.len()];
                    for (column_2d, column_3d) in jacobian_2d.iter_mut().zip(jacobian_3d) {
                        *column_2d = d_pos2d_d_pos3d * column_3d;
                    }
                    let residual = obs_pos - pos_2d;
                    accumulate_observation(
                        jacobian_2d,
                        &residual,
                        weight,
                        state_indices,
                        &mut self.jtj,
                        &mut self.jtr,
                    );
                }
            }
        }

        let priors = &self.config.priors;
        priors.accumulate(tree, state, prev_state, &mut self.jtj, &mut self.jtr);

        // Relative Levenberg-Marquardt damping. `max(1.0)` both scales damping
        // up when the diagonal is large (e.g. pixel units), so it isn't
        // swamped, and floors it when a DOF is weakly or not at all
        // constrained, so it doesn't vanish when it's needed most.
        let damping = self.config.damping;
        for i in 0..self.jtj.nrows() {
            self.jtj[(i, i)] += damping * self.jtj[(i, i)].max(1.0);
        }
    }

    /// Holds every DOF that is at one of its limits and pushed further past it
    /// (`jtr` is the descent direction) fixed for this step, by turning its row
    /// and column of `jtj` into the identity's and its `jtr` entry into 0. The
    /// other DOFs' step then accounts for it staying put. Clamping alone, after
    /// a step that assumed it could move, would converge the other DOFs to the
    /// wrong pose: not the optimum within the limits.
    fn hold_dofs_at_limits(&mut self, state: &State) {
        let n_root_dofs = self.tree.n_root_dofs();
        let dofs = state.dof_values.iter().zip(self.tree.dof_limits());
        for (i, (&value, limits)) in dofs.enumerate() {
            let Some([min, max]) = *limits else {
                continue;
            };
            let s = n_root_dofs + i;
            if (value <= min && self.jtr[s] < 0.0) || (value >= max && self.jtr[s] > 0.0) {
                self.jtj.row_mut(s).fill(0.0);
                self.jtj.column_mut(s).fill(0.0);
                self.jtj[(s, s)] = 1.0;
                self.jtr[s] = 0.0;
            }
        }
    }

    /// Solves the normal equations into `self.delta` via an in-place Cholesky
    /// decomposition, overwriting `self.jtj`. If `jtj` isn't positive-definite,
    /// `self.delta` is zero (no update).
    fn solve_normal_equations(&mut self) {
        // `Cholesky::new` takes the matrix by value, so move `jtj` out and put
        // the factor back afterwards (both without allocating).
        let jtj = std::mem::replace(&mut self.jtj, DMatrix::zeros(0, 0));
        match Cholesky::new(jtj) {
            Some(cholesky) => {
                self.delta.copy_from(&self.jtr);
                cholesky.solve_mut(&mut self.delta);
                self.jtj = cholesky.unpack();
            }
            None => {
                // Can happen e.g. when nothing is observed and no prior
                // constrains the state.
                let state_dim = self.tree.state_dim();
                self.jtj = DMatrix::zeros(state_dim, state_dim);
                self.delta.as_mut_slice().fill(0.0);
            }
        }
    }

    fn has_converged(&self) -> bool {
        // `delta` is `[root position, root rotation]` (absent for a fixed
        // base) followed by the DOFs. Root position and slides are lengths;
        // root rotation and hinges are angles.
        let n_root_dofs = self.tree.n_root_dofs();
        let mut max_position_step = self.delta.rows_range(..n_root_dofs / 2).amax();
        let mut max_angle_step = self.delta.rows_range(n_root_dofs / 2..n_root_dofs).amax();
        let dof_steps = self.delta.rows_range(n_root_dofs..);
        for (&step, &dof_type) in dof_steps.iter().zip(self.tree.dof_types()) {
            let max_step = match dof_type {
                DofType::Hinge => &mut max_angle_step,
                DofType::Slide => &mut max_position_step,
            };
            *max_step = max_step.max(step.abs());
        }
        max_position_step <= self.config.position_tolerance
            && max_angle_step <= self.config.angle_tolerance
    }

    /// The dense residual Jacobian at the current FK evaluation: one row block
    /// per observation, in input order, including weight-0 ones.
    fn residual_jacobian(&self, observations: &[KeypointObservation]) -> DMatrix<f32> {
        let n_rows = observations.iter().map(|o| o.n_rows()).sum();
        let mut jacobian = DMatrix::zeros(n_rows, self.tree.state_dim());
        let mut row = 0;
        for obs in observations {
            let j = obs.joint_idx;
            let state_indices = self.tree.upstream_state_indices(j);
            let columns = self.fk.keypoint_jacobian(j).iter().zip(state_indices);
            match &obs.position {
                ObservedPosition::Position3D(_) => {
                    for (column, &s) in columns {
                        for axis in 0..3 {
                            jacobian[(row + axis, s)] = column[axis];
                        }
                    }
                }
                ObservedPosition::Position2D(_, projection) => {
                    let keypoint_pos = self.fk.keypoint_positions()[j];
                    let (_, d_pos2d_d_pos3d) = projection.project(&keypoint_pos);
                    for (column, &s) in columns {
                        let column_2d = d_pos2d_d_pos3d * column;
                        for axis in 0..2 {
                            jacobian[(row + axis, s)] = column_2d[axis];
                        }
                    }
                }
            }
            row += obs.n_rows();
        }
        jacobian
    }
}

/// Adds one observation's `w J^T J` (lower triangle only) and `w J^T r` into
/// the normal equations. `columns` is the observation's compact Jacobian, one
/// column per (ascending) state index in `state_indices`.
#[inline]
fn accumulate_observation<const R: usize>(
    columns: &[SVector<f32, R>],
    residual: &SVector<f32, R>,
    weight: f32,
    state_indices: &[usize],
    jtj: &mut DMatrix<f32>,
    jtr: &mut DVector<f32>,
) {
    let dim = jtj.nrows();
    let jtj = jtj.as_mut_slice();
    for (i, (deriv_col, &col)) in columns.iter().zip(state_indices).enumerate() {
        let weighted_deriv_col = deriv_col * weight;
        jtr[col] += weighted_deriv_col.dot(residual);
        // Column `col` of the column-major `jtj`, rows `row >= col` since the
        // state indices are ascending.
        let jtj_col = &mut jtj[col * dim..(col + 1) * dim];
        for (deriv_row, &row) in columns[i..].iter().zip(&state_indices[i..]) {
            jtj_col[row] += weighted_deriv_col.dot(deriv_row);
        }
    }
}

// =============================================================================
//  Single-frame solver
// =============================================================================

/// Solves one frame at a time, with the caller managing the state.
pub struct SingleFrameSolver {
    core: SolverCore,
}

impl SingleFrameSolver {
    /// Returns an error if `config` has smoothness priors (there is no
    /// previous frame) or root priors on a fixed-base tree.
    pub fn new(kinematic_tree: &Arc<KinematicTree>, config: &SolverConfig) -> Result<Self> {
        if config.priors.has_temporal() {
            bail!("SingleFrameSolver doesn't support smoothness priors (no previous frame)");
        }
        Ok(Self {
            core: SolverCore::new(kinematic_tree, config)?,
        })
    }

    pub fn kinematic_tree(&self) -> &Arc<KinematicTree> {
        self.core.tree()
    }

    pub fn config(&self) -> &SolverConfig {
        self.core.config()
    }

    /// Refines `state` in place, starting from its current value, and returns
    /// the result. `with_grad` and `with_fk` request
    /// [`SolverResult::jacobian`]/[`SolverResult::cholesky_l`] and
    /// [`SolverResult::keypoint_pos`] respectively; each costs a little extra.
    pub fn solve(
        &mut self,
        state: &mut State,
        observations: &[KeypointObservation],
        with_grad: bool,
        with_fk: bool,
    ) -> Result<SolverResult> {
        self.core.check_state(state)?;
        self.core.check_observations(observations)?;
        Ok(self
            .core
            .solve_frame(state, None, observations, with_grad, with_fk))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::UnitQuaternion;

    use crate::body_plan::{Dof, Joint};

    #[test]
    fn has_converged_checks_slides_against_position_tolerance() {
        // Fixed base, so `delta` is just `[hinge, slide]`.
        let joint = |name: &str, parent, dofs| Joint {
            name: name.to_string(),
            parent,
            offset_pos: Vector3::x(),
            offset_quat: UnitQuaternion::identity(),
            dofs,
            weight_multiplier: 1.0,
        };
        let dofs = vec![
            Dof::new(DofType::Hinge, Vector3::z(), 0.0, None, 1.0),
            Dof::new(DofType::Slide, Vector3::z(), 0.0, None, 1.0),
        ];
        let joints = vec![joint("root", None, vec![]), joint("tip", Some(0), dofs)];
        let tree = KinematicTree::new(joints, true).unwrap();
        let config = SolverConfig::new(10, 1.0, 0.1, 0.0);
        let mut core = SolverCore::new(&Arc::new(tree), &config).unwrap();
        // A slide step within the position tolerance but above the angle one.
        core.delta = DVector::from_vec(vec![0.0, 0.5]);
        assert!(core.has_converged());
        // A hinge step above the angle tolerance.
        core.delta = DVector::from_vec(vec![0.5, 0.0]);
        assert!(!core.has_converged());
    }
}
