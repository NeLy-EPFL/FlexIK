//! Per-keypoint fit residuals from 3D and from orthographic XY observations of
//! the same real mocap recording, for `../plot/plot_2d_comparison.py`'s
//! distribution panel. Computed from the Rust API only: every binding runs the
//! same compiled solver, so the distribution doesn't depend on which one ran
//! it.

use flexik::sequential_solver::SequentialSolver;

use crate::correctness::keypoint_distances;
use crate::observations::ObservationMode;
use crate::{Body, sequence_config, write_results_json};

/// 3D distance from each solved keypoint to its original 3D target, one row
/// per frame, solving the native-rate frames as one warm-started sequence
/// with the performance benchmark's config (early stopping included).
fn keypoint_residuals(body: &Body, mode: &ObservationMode) -> flexik::Result<Vec<Vec<f32>>> {
    let frames = &body.fixtures.native_rate_frames;
    let sequence = mode.sequence(frames.iter().map(|f| f.target_ego.as_slice()));
    let mut solver = SequentialSolver::new(&body.tree, &sequence_config(body, mode, true), None)?;
    let results = solver.solve(&sequence, false, true)?;
    let residuals = results.iter().zip(frames).map(|(result, frame)| {
        keypoint_distances(result.keypoint_pos.as_ref().unwrap(), &frame.target_ego)
    });
    Ok(residuals.collect())
}

/// Writes `../plot/results/errors-<body>.json`.
pub fn write_errors_json(body: &Body) -> flexik::Result<()> {
    let results = serde_json::json!({
        "body": body.name,
        "source": "flexik-rust",
        "note": "3D distance (model units) from each solved keypoint to its original \
                 3D target, one row per frame of a contiguous native-rate recording \
                 (warm-started sequence, early stopping).",
        "3d": keypoint_residuals(body, &ObservationMode::Position3D)?,
        "xyview": keypoint_residuals(body, &ObservationMode::orthographic_xy())?,
    });
    write_results_json(&format!("errors-{}", body.name), &results);
    Ok(())
}
