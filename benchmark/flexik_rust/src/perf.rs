//! Latency and throughput: single-frame latency (with and without early
//! stopping), single-thread sequence throughput, and multi-thread sequence
//! throughput, all on the native-rate recording, solved with the examples'
//! priors. The weak-scaling sweep lives in `../../flexik_scaling`, reusing this
//! module's tiling and multi-thread throughput helpers.

use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

use flexik::body_plan::KinematicTree;
use flexik::observation::ObservationSequence;
use flexik::sequential_solver::SequentialSolver;
use flexik::solver::SolverConfig;

use crate::fixtures::NativeRateFrame;
use crate::observations::ObservationMode;
use crate::{Body, sequence_config, write_results_json};

/// Frames per worker for the multi-thread throughput metric and
/// `flexik_scaling`'s weak-scaling sweep.
pub const SEGMENT_LEN: usize = 200;
/// Worker count for the multi-thread throughput metric: fixed rather than
/// detected, so the number doesn't depend on the machine's core count.
const MULTITHREAD_N_THREADS: usize = 8;
/// Frame count for the single-frame latency and single-thread throughput
/// metrics.
const SINGLE_THREAD_N_FRAMES: usize = 1000;
/// Throughput metrics report the median of this many timed runs.
const N_THROUGHPUT_RUNS: usize = 5;

/// Summary of a latency distribution.
struct LatencyStats {
    mean: Duration,
    median: Duration,
    p95: Duration,
    p99: Duration,
    min: Duration,
    max: Duration,
}

impl LatencyStats {
    /// Computes the summary and prints it after `label`.
    fn new(label: &str, mut samples: Vec<Duration>) -> Self {
        samples.sort();
        let n = samples.len();
        let percentile = |p: f64| samples[((n as f64 - 1.0) * p).round() as usize];
        let stats = Self {
            mean: samples.iter().sum::<Duration>() / n as u32,
            median: percentile(0.50),
            p95: percentile(0.95),
            p99: percentile(0.99),
            min: samples[0],
            max: samples[n - 1],
        };
        println!(
            "{label:<32} n={n:<7} mean={:>9.3?}  median={:>9.3?}  p95={:>9.3?}  \
             p99={:>9.3?}  min={:>9.3?}  max={:>9.3?}",
            stats.mean, stats.median, stats.p95, stats.p99, stats.min, stats.max,
        );
        stats
    }

    /// Every statistic, in microseconds.
    fn to_json(&self) -> serde_json::Value {
        let us = |d: Duration| d.as_secs_f64() * 1e6;
        serde_json::json!({
            "mean": us(self.mean),
            "median": us(self.median),
            "p95": us(self.p95),
            "p99": us(self.p99),
            "min": us(self.min),
            "max": us(self.max),
        })
    }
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

/// Single-frame latency: one `SequentialSolver::step` call per frame of
/// `sequence`, each warm-started from the previous frame's solution, as in a
/// real-time tracking loop. Times one pass after an untimed warm-up pass, both
/// starting from the neutral pose. Returns one sample per frame.
fn bench_single_frame_latency(
    tree: &Arc<KinematicTree>,
    config: &SolverConfig,
    sequence: &ObservationSequence,
) -> flexik::Result<Vec<Duration>> {
    let mut solver = SequentialSolver::new(tree, config, None)?;
    for observations in sequence.frames() {
        black_box(solver.step(observations, false, false)?);
    }
    solver.reset(None)?;
    let mut samples = Vec::with_capacity(sequence.len());
    for observations in sequence.frames() {
        let start = Instant::now();
        black_box(solver.step(black_box(observations), false, false)?);
        samples.push(start.elapsed());
    }
    Ok(samples)
}

/// Median elapsed time of `N_THROUGHPUT_RUNS` calls of `run`, after one
/// warm-up call.
fn median_elapsed(mut run: impl FnMut() -> flexik::Result<()>) -> flexik::Result<Duration> {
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
    config: &SolverConfig,
    sequence: &ObservationSequence,
) -> flexik::Result<Duration> {
    let mut solver = SequentialSolver::new(tree, config, None)?;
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
    config: &SolverConfig,
    sequence: &ObservationSequence,
    n_workers: usize,
) -> flexik::Result<Duration> {
    let solver = SequentialSolver::new(tree, config, None)?;
    median_elapsed(|| {
        let results =
            solver.solve_parallel(black_box(sequence), n_workers as isize, 0, false, false);
        black_box(results?);
        Ok(())
    })
}

/// Runs every metric and writes them to `../plot/results/`, named by
/// [`ObservationMode::results_name`].
pub fn run(body: &Body, mode: &ObservationMode) -> flexik::Result<()> {
    println!("== Performance, {} ==", mode.label());
    let tree = &body.tree;
    let config = sequence_config(body, mode, true);
    let frames = &body.fixtures.native_rate_frames;
    let sequence = tiled_native_rate_sequence(frames, SINGLE_THREAD_N_FRAMES, mode);

    println!("-- single-frame latency (native-rate frames, warm-started), early stopping --");
    let latency = LatencyStats::new(
        "SequentialSolver::step",
        bench_single_frame_latency(tree, &config, &sequence)?,
    );
    println!("-- single-frame latency (native-rate frames, warm-started), no early stopping --");
    let no_early_stop_config = sequence_config(body, mode, false);
    let latency_max = LatencyStats::new(
        "SequentialSolver::step",
        bench_single_frame_latency(tree, &no_early_stop_config, &sequence)?,
    );

    println!("-- single-thread throughput (native-rate frames) --");
    let elapsed = bench_single_thread_throughput(tree, &config, &sequence)?;
    let single_thread_fps = sequence.len() as f64 / elapsed.as_secs_f64();
    println!(
        "SequentialSolver::solve          n_frames={:<6} median elapsed={elapsed:>9.3?}  \
         throughput={single_thread_fps:>10.1} frames/s",
        sequence.len()
    );

    println!("-- multi-thread throughput (native-rate frames, {MULTITHREAD_N_THREADS} threads) --");
    let n_frames = SEGMENT_LEN * MULTITHREAD_N_THREADS;
    let sequence = tiled_native_rate_sequence(frames, n_frames, mode);
    let elapsed = bench_multithread_throughput(tree, &config, &sequence, MULTITHREAD_N_THREADS)?;
    let multi_thread_fps = n_frames as f64 / elapsed.as_secs_f64();
    println!(
        "SequentialSolver::solve_parallel n_frames={n_frames:<6} median elapsed={elapsed:>9.3?}  \
         throughput={multi_thread_fps:>10.1} frames/s\n"
    );

    let mut results = serde_json::json!({
        "name": "flexik-rust",
        "body": body.name,
        "language": "rust",
        "formulation": "whole-tree",
        "single_frame_latency_us": latency.mean.as_secs_f64() * 1e6,
        "single_frame_latency_max_us": latency_max.mean.as_secs_f64() * 1e6,
        "single_frame_latency_stats_us": latency.to_json(),
        "single_thread_throughput_fps": single_thread_fps,
        "multi_thread_throughput_fps": multi_thread_fps,
        "multi_thread_n_threads": MULTITHREAD_N_THREADS,
        "notes": null,
    });
    // Lets `plot_comparison.py` tell the 2D results apart from the 3D ones.
    if let ObservationMode::OrthographicXY(_) = mode {
        results["observation"] = "xyview".into();
    }
    write_results_json(&mode.results_name(body.name.as_str()), &results);
    Ok(())
}
