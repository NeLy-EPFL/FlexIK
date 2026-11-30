//! Weak-scaling sweep for `SequentialSolver::solve_parallel` on NeuroMechFly:
//! each worker gets one `SEGMENT_LEN`-frame chunk, so total work grows with
//! the worker count and ideal scaling keeps the elapsed time constant. Sweeps
//! 1/2/4/8/16 workers in one run and writes
//! `../plot/results/quickik-scaling.json` for `../plot/plot_scaling.py`.

use std::sync::Arc;

use quickik::body_plan::KinematicTree;
use quickik_benchmark::observations::ObservationMode;
use quickik_benchmark::perf::{
    SEGMENT_LEN, bench_multithread_throughput, tiled_native_rate_sequence,
};
use quickik_benchmark::{assets_dir, fixtures, write_results_json};

const N_WORKERS_SWEEP: [usize; 5] = [1, 2, 4, 8, 16];

fn main() -> quickik::Result<()> {
    let body_plan = assets_dir().join("../../examples/assets/neuromechfly/body_plan.json");
    let tree = Arc::new(KinematicTree::from_json_file(body_plan)?);
    let fixtures = fixtures::load(assets_dir().join("fixtures.json"));

    let mut points = Vec::new();
    for n_workers in N_WORKERS_SWEEP {
        let n_frames = SEGMENT_LEN * n_workers;
        let sequence = tiled_native_rate_sequence(
            &fixtures.native_rate_frames,
            n_frames,
            &ObservationMode::Position3D,
        );
        let elapsed = bench_multithread_throughput(&tree, &sequence, n_workers)?;
        let throughput_fps = n_frames as f64 / elapsed.as_secs_f64();
        println!(
            "n_workers={n_workers:<3} n_frames={n_frames:<6} elapsed={elapsed:>9.3?}  \
             throughput={throughput_fps:>10.1} frames/s",
        );
        points.push(serde_json::json!({
            "n_threads": n_workers,
            "total_frames": n_frames,
            "elapsed_s": elapsed.as_secs_f64(),
            "throughput_fps": throughput_fps,
        }));
    }
    write_results_json("quickik-scaling", &points.into());
    Ok(())
}
