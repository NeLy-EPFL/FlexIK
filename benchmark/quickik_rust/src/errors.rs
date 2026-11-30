//! Per-frame fit residuals from 3D and from orthographic XY observations of the
//! same real mocap frames, for `../plot/plot_2d_comparison.py`'s distribution
//! panel. Computed from the Rust API only: every binding runs the same
//! compiled solver, so the distribution doesn't depend on which one ran it.

use std::sync::Arc;

use quickik::body_plan::KinematicTree;
use quickik::sequential_solver::SequentialSolver;

use crate::correctness::residual_stats;
use crate::fixtures::{Fixtures, RealFrame};
use crate::observations::ObservationMode;
use crate::{NEUTRAL_WEIGHT, solver_config, write_results_json};

/// Per-frame RMS 3D distance from the solved keypoints to the original 3D
/// target, solving `frames` as one warm-started sequence.
fn per_frame_rms(
    tree: &Arc<KinematicTree>,
    frames: &[RealFrame],
    mode: &ObservationMode,
) -> quickik::Result<Vec<f32>> {
    let sequence = mode.sequence(frames.iter().map(|f| f.target_ego.as_slice()));
    let mut solver = SequentialSolver::new(tree, &solver_config(NEUTRAL_WEIGHT, true), None)?;
    let results = solver.solve(&sequence, false, true)?;
    let rms = results.iter().zip(frames).map(|(result, frame)| {
        residual_stats(result.keypoint_pos.as_ref().unwrap(), &frame.target_ego).0
    });
    Ok(rms.collect())
}

/// Writes `../plot/results/errors-<body>.json`.
pub fn write_errors_json(
    tree: &Arc<KinematicTree>,
    fixtures: &Fixtures,
    body: &str,
) -> quickik::Result<()> {
    let frames = &fixtures.real_frames;
    let results = serde_json::json!({
        "body": body,
        "source": "quickik-rust",
        "note": "Per-frame RMS 3D distance (model units) from the solved keypoints to \
                 the original 3D target, one value per real mocap frame (warm-started \
                 sequence, early stopping).",
        "3d": per_frame_rms(tree, frames, &ObservationMode::Position3D)?,
        "xyview": per_frame_rms(tree, frames, &ObservationMode::orthographic_xy())?,
    });
    write_results_json(&format!("errors-{body}"), &results);
    Ok(())
}
