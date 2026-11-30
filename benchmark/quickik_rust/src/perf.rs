//! Latency and throughput: single-frame latency (with and without early
//! stopping), single-thread sequence throughput, and multi-thread sequence
//! throughput. The weak-scaling sweep lives in `../../quickik_scaling`, reusing
//! this module's tiling and multi-thread throughput helpers.

use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

use quickik::body_plan::KinematicTree;
use quickik::observation::{KeypointObservation, ObservationSequence};
use quickik::sequential_solver::SequentialSolver;
use quickik::solver::SingleFrameSolver;
use quickik::state::State;

use crate::fixtures::{Fixtures, NativeRateFrame};
use crate::observations::ObservationMode;
use crate::{NEUTRAL_WEIGHT, solver_config, write_results_json};

/// Frames per worker for the multi-thread throughput metric and
/// `quickik_scaling`'s weak-scaling sweep.
pub const SEGMENT_LEN: usize = 200;
/// Worker count for the multi-thread throughput metric: fixed rather than
/// detected, so the number doesn't depend on the machine's core count.
const MULTITHREAD_N_THREADS: usize = 8;
/// Frame count for the single-thread throughput metric.
const SINGLE_THREAD_N_FRAMES: usize = 1000;
const N_LATENCY_CALLS: usize = 10_000;
const N_WARMUP_CALLS: usize = 500;
/// Throughput metrics report the median of this many timed runs.
const N_THROUGHPUT_RUNS: usize = 5;

fn percentile(sorted: &[Duration], p: f64) -> Duration {
    sorted[((sorted.len() as f64 - 1.0) * p).round() as usize]
}

/// Prints a latency summary and returns the mean.
fn summarize(label: &str, mut samples: Vec<Duration>) -> Duration {
    samples.sort();
    let n = samples.len();
    let mean = samples.iter().sum::<Duration>() / n as u32;
    println!(
        "{label:<32} n={n:<7} mean={mean:>9.3?}  median={:>9.3?}  p95={:>9.3?}  \
         p99={:>9.3?}  min={:>9.3?}  max={:>9.3?}",
        percentile(&samples, 0.50),
        percentile(&samples, 0.95),
        percentile(&samples, 0.99),
        samples[0],
        samples[n - 1],
    );
    mean
}

/// The native-rate fixture (real, contiguous frame-to-frame motion) tiled up
/// to `len` frames.
pub fn tiled_native_rate_sequence(
    frames: &[NativeRateFrame],
    len: usize,
    mode: &ObservationMode,
) -> ObservationSequence {
    let targets = frames.iter().cycle().take(len);
    mode.sequence(targets.map(|f| f.target_ego.as_slice()))
}

/// Single-frame latency: a fresh neutral pose solved against a fixed target
/// every call (no warm start).
fn bench_single_frame_latency(
    tree: &Arc<KinematicTree>,
    observations: &[KeypointObservation],
    early_stop: bool,
) -> quickik::Result<Vec<Duration>> {
    let config = solver_config(NEUTRAL_WEIGHT, early_stop);
    let mut solver = SingleFrameSolver::new(tree, &config)?;
    let mut samples = Vec::with_capacity(N_LATENCY_CALLS);
    for i in 0..N_WARMUP_CALLS + N_LATENCY_CALLS {
        let mut state = State::neutral_pose(tree.clone());
        let start = Instant::now();
        black_box(solver.solve(&mut state, black_box(observations), false, false)?);
        if i >= N_WARMUP_CALLS {
            samples.push(start.elapsed());
        }
    }
    Ok(samples)
}

/// Median elapsed time of `N_THROUGHPUT_RUNS` calls of `run`, after one
/// warm-up call.
fn median_elapsed(mut run: impl FnMut() -> quickik::Result<()>) -> quickik::Result<Duration> {
    run()?;
    let mut times = Vec::with_capacity(N_THROUGHPUT_RUNS);
    for _ in 0..N_THROUGHPUT_RUNS {
        let start = Instant::now();
        run()?;
        times.push(start.elapsed());
    }
    times.sort();
    Ok(times[N_THROUGHPUT_RUNS / 2])
}

/// Single-thread throughput: one `SequentialSolver::solve` call, each frame
/// warm-started from the previous one, starting from the neutral pose like a
/// fresh recording.
fn bench_single_thread_throughput(
    tree: &Arc<KinematicTree>,
    sequence: &ObservationSequence,
) -> quickik::Result<Duration> {
    let mut solver = SequentialSolver::new(tree, &solver_config(NEUTRAL_WEIGHT, true), None)?;
    median_elapsed(|| {
        solver.reset(None)?;
        black_box(solver.solve(black_box(sequence), false, false)?);
        Ok(())
    })
}

/// Multi-thread throughput: `SequentialSolver::solve_parallel` with exactly
/// `n_workers` workers and no overlap between chunks.
pub fn bench_multithread_throughput(
    tree: &Arc<KinematicTree>,
    sequence: &ObservationSequence,
    n_workers: usize,
) -> quickik::Result<Duration> {
    let solver = SequentialSolver::new(tree, &solver_config(NEUTRAL_WEIGHT, true), None)?;
    median_elapsed(|| {
        let results =
            solver.solve_parallel(black_box(sequence), n_workers as isize, 0, false, false);
        black_box(results?);
        Ok(())
    })
}

/// Runs every metric and writes them to `../plot/results/`, named by
/// [`ObservationMode::results_name`].
pub fn run(
    tree: &Arc<KinematicTree>,
    fixtures: &Fixtures,
    mode: &ObservationMode,
    body: &str,
) -> quickik::Result<()> {
    println!("== Performance, {} ==", mode.label());

    // The same target as the Python and C++ benchmarks.
    let observations = mode.observations(&fixtures.synthetic_frames[0].target_ego);
    println!("-- single-frame latency, early stopping --");
    let latency = summarize(
        "SingleFrameSolver::solve",
        bench_single_frame_latency(tree, &observations, true)?,
    );
    println!("-- single-frame latency, no early stopping --");
    let latency_max = summarize(
        "SingleFrameSolver::solve",
        bench_single_frame_latency(tree, &observations, false)?,
    );

    println!("-- single-thread throughput (native-rate frames) --");
    let frames = &fixtures.native_rate_frames;
    let sequence = tiled_native_rate_sequence(frames, SINGLE_THREAD_N_FRAMES, mode);
    let elapsed = bench_single_thread_throughput(tree, &sequence)?;
    let single_thread_fps = sequence.len() as f64 / elapsed.as_secs_f64();
    println!(
        "SequentialSolver::solve          n_frames={:<6} median elapsed={elapsed:>9.3?}  \
         throughput={single_thread_fps:>10.1} frames/s",
        sequence.len()
    );

    println!("-- multi-thread throughput (native-rate frames, {MULTITHREAD_N_THREADS} threads) --");
    let n_frames = SEGMENT_LEN * MULTITHREAD_N_THREADS;
    let sequence = tiled_native_rate_sequence(frames, n_frames, mode);
    let elapsed = bench_multithread_throughput(tree, &sequence, MULTITHREAD_N_THREADS)?;
    let multi_thread_fps = n_frames as f64 / elapsed.as_secs_f64();
    println!(
        "SequentialSolver::solve_parallel n_frames={n_frames:<6} median elapsed={elapsed:>9.3?}  \
         throughput={multi_thread_fps:>10.1} frames/s\n"
    );

    let mut results = serde_json::json!({
        "name": "quickik-rust",
        "body": body,
        "language": "rust",
        "formulation": "whole-tree",
        "single_frame_latency_us": latency.as_secs_f64() * 1e6,
        "single_frame_latency_max_us": latency_max.as_secs_f64() * 1e6,
        "single_thread_throughput_fps": single_thread_fps,
        "multi_thread_throughput_fps": multi_thread_fps,
        "multi_thread_n_threads": MULTITHREAD_N_THREADS,
        "notes": null,
    });
    // Lets `plot_comparison.py` tell the 2D results apart from the 3D ones.
    if let ObservationMode::OrthographicXY(_) = mode {
        results["observation"] = "xyview".into();
    }
    write_results_json(&mode.results_name(body), &results);
    Ok(())
}
