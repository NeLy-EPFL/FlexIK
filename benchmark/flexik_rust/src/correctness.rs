//! Correctness checks: exactly reachable synthetic targets, and real mocap
//! frames cross-checked against flygym.ik where the fixtures carry its
//! reconstruction. Fit quality is always measured in 3D, even when the solver
//! only sees 2D projections of the targets.

use std::sync::Arc;

use flexik::body_plan::KinematicTree;
use flexik::sequential_solver::SequentialSolver;
use flexik::solver::SingleFrameSolver;
use flexik::state::State;
use nalgebra::Vector3;

use crate::fixtures::{RealFrame, SyntheticFrame};
use crate::observations::ObservationMode;
use crate::{Body, solver_config};

/// 3D distance between each solved keypoint in `solved` (one per joint, root
/// included) and its target in `target` (root excluded).
pub(crate) fn keypoint_distances(solved: &[Vector3<f32>], target: &[[f32; 3]]) -> Vec<f32> {
    let pairs = solved[1..].iter().zip(target);
    pairs.map(|(p, &t)| (p - Vector3::from(t)).norm()).collect()
}

/// Per-frame RMS and max of [`keypoint_distances`].
fn residual_stats(solved: &[Vector3<f32>], target: &[[f32; 3]]) -> (f32, f32) {
    let dists = keypoint_distances(solved, target);
    let rms = (dists.iter().map(|d| d * d).sum::<f32>() / dists.len() as f32).sqrt();
    let max = dists.iter().copied().fold(0.0, f32::max);
    (rms, max)
}

/// Largest absolute angle difference in degrees, modulo 2 pi.
fn angle_error_deg(solved: &[f32], ground_truth: &[f32]) -> f32 {
    use std::f32::consts::PI;
    solved
        .iter()
        .zip(ground_truth)
        .map(|(&s, &g)| ((s - g + PI).rem_euclid(2.0 * PI) - PI).abs().to_degrees())
        .fold(0.0, f32::max)
}

/// Bug hunt: targets that are *exactly* reachable (generated from this same
/// model's forward kinematics, driven by recorded ground-truth joint angles),
/// so the solver should converge to near-zero residual and, without the
/// neutral prior, recover the known angles.
fn run_synthetic_frames(
    tree: &Arc<KinematicTree>,
    frames: &[SyntheticFrame],
    mode: &ObservationMode,
    neutral_weight: f32,
) -> flexik::Result<()> {
    println!(
        "== Synthetic exact-fit frames (bug hunt), {} ==",
        mode.label()
    );
    println!(
        "{:>6} {:>16} {:>16} {:>18} {:>20}",
        "frame", "kpt rms", "kpt max", "angle err deg", "angle err deg (w=0)"
    );
    let config = solver_config(neutral_weight, 0.0, true);
    let mut default_solver = SingleFrameSolver::new(tree, &config)?;
    let mut zero_reg_solver = SingleFrameSolver::new(tree, &solver_config(0.0, 0.0, true))?;

    for (i, frame) in frames.iter().enumerate() {
        let observations = mode.observations(&frame.target_ego);
        let ground_truth = frame.ground_truth_dof_angles_flat();

        let mut state = State::neutral_pose(tree.clone());
        let result = default_solver.solve(&mut state, &observations, false, true)?;
        let (rms, max) = residual_stats(&result.keypoint_pos.unwrap(), &frame.target_ego);
        let angle_err = angle_error_deg(&result.state.dof_values, &ground_truth);

        let mut state = State::neutral_pose(tree.clone());
        let result = zero_reg_solver.solve(&mut state, &observations, false, false)?;
        let angle_err0 = angle_error_deg(&result.state.dof_values, &ground_truth);

        println!("{i:>6} {rms:>16.6} {max:>16.6} {angle_err:>18.4} {angle_err0:>20.6}");
    }
    println!(
        "(kpt rms/max: 3D distance to target, model units. angle err: max abs error over all \
         {} DOFs, degrees, mod 2*pi. \"w=0\" = no neutral prior, isolating solver/FK \
         correctness from the intentional regularization bias.)\n",
        tree.n_dofs()
    );
    Ok(())
}

/// Real (noisy) mocap frames, warm-started frame to frame like real usage.
/// Reports flexik's fit residual and, where the fixtures carry flygym.ik's
/// reconstruction, the distance to it. No smoothness prior: these frames are
/// ~91 ms apart, so the previous frame isn't a good guess of the pose.
fn run_real_frames(
    tree: &Arc<KinematicTree>,
    frames: &[RealFrame],
    mode: &ObservationMode,
    neutral_weight: f32,
) -> flexik::Result<()> {
    println!(
        "== Real mocap frames (cross-solver vs. flygym.ik), {} ==",
        mode.label()
    );
    let sequence = mode.sequence(frames.iter().map(|f| f.target_ego.as_slice()));
    let config = solver_config(neutral_weight, 0.0, true);
    let mut solver = SequentialSolver::new(tree, &config, None)?;
    let results = solver.solve(&sequence, false, true)?;

    let mut fit_rms = Vec::new();
    let mut fit_max = Vec::new();
    let mut cross_rms = Vec::new();
    let mut cross_max = Vec::new();
    for (result, frame) in results.iter().zip(frames) {
        let keypoint_pos = result.keypoint_pos.as_ref().unwrap();
        let (rms, max) = residual_stats(keypoint_pos, &frame.target_ego);
        fit_rms.push(rms);
        fit_max.push(max);
        if let Some(reference) = &frame.flygym_ik_reconstructed_ego {
            let (rms, max) = residual_stats(keypoint_pos, reference);
            cross_rms.push(rms);
            cross_max.push(max);
        }
    }

    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    let rms_of = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt();
    let max_of = |v: &[f32]| v.iter().copied().fold(0.0, f32::max);
    println!("over {} frames:", frames.len());
    println!(
        "  flexik fit residual to target:        rms={:.5}  mean={:.5}  max={:.5}",
        rms_of(&fit_rms),
        mean(&fit_rms),
        max_of(&fit_max)
    );
    if cross_rms.is_empty() {
        println!("  cross-solver agreement (vs flygym.ik): n/a (no reference in fixtures)\n");
    } else {
        println!(
            "  cross-solver agreement (vs flygym.ik): rms={:.5}  mean={:.5}  max={:.5}\n",
            rms_of(&cross_rms),
            mean(&cross_rms),
            max_of(&cross_max)
        );
    }
    Ok(())
}

pub fn run(body: &Body, mode: &ObservationMode) -> flexik::Result<()> {
    let neutral_weight = mode.neutral_weight(body.prior_weight);
    let fixtures = &body.fixtures;
    run_synthetic_frames(&body.tree, &fixtures.synthetic_frames, mode, neutral_weight)?;
    run_real_frames(&body.tree, &fixtures.real_frames, mode, neutral_weight)
}
