//! Per-frame fit residuals from 3D and from orthographic XY observations of the
//! same real mocap recording, for `../plot/plot_2d_comparison.py`'s
//! distribution panel. Computed from the Rust API only: every binding runs the
//! same compiled solver, so the distribution doesn't depend on which one ran
//! it.

use flexik::sequential_solver::SequentialSolver;

use crate::correctness::keypoint_distances;
use crate::observations::ObservationMode;
use crate::{Body, sequence_config, write_results_json};

/// Per-frame mean 3D distance from the solved keypoints to the original 3D
/// targets, solving the native-rate frames as one warm-started sequence.
fn per_frame_mean_error(body: &Body, mode: &ObservationMode) -> flexik::Result<Vec<f32>> {
    let frames = &body.fixtures.native_rate_frames;
    let sequence = mode.sequence(frames.iter().map(|f| f.target_ego.as_slice()));
    let mut solver = SequentialSolver::new(&body.tree, &sequence_config(body, mode, true), None)?;
    let results = solver.solve(&sequence, false, true)?;
    let errors = results.iter().zip(frames).map(|(result, frame)| {
        let dists = keypoint_distances(result.keypoint_pos.as_ref().unwrap(), &frame.target_ego);
        dists.iter().sum::<f32>() / dists.len() as f32
    });
    Ok(errors.collect())
}

/// Writes `../plot/results/errors-<body>.json`.
pub fn write_errors_json(body: &Body) -> flexik::Result<()> {
    let results = serde_json::json!({
        "body": body.name,
        "source": "flexik-rust",
        "note": "Per-frame mean 3D distance (model units) from the solved keypoints to \
                 the original 3D targets, one value per frame of a contiguous \
                 native-rate recording (warm-started sequence, early stopping).",
        "3d": per_frame_mean_error(body, &ObservationMode::Position3D)?,
        "xyview": per_frame_mean_error(body, &ObservationMode::orthographic_xy())?,
    });
    write_results_json(&format!("errors-{}", body.name), &results);
    Ok(())
}
