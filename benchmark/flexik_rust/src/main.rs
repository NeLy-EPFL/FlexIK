//! Correctness cross-check and latency/throughput benchmark for flexik's Rust
//! API, mirroring `../flexik_python/bench.py` and `../flexik_cpp/bench.cpp`.
//! Run from anywhere in the repository with
//!
//!     cargo run --release -p flexik-benchmark -- [<body>...]
//!
//! where each `<body>` is "neuromechfly" or "g1" (default: both). Writes
//! `../plot/results/flexik-rust-<body>.json` per body, plus the 2D
//! (orthographic XY) results and error distributions for NeuroMechFly that
//! `../plot/plot_2d_comparison.py` reads.

use flexik_benchmark::observations::ObservationMode;
use flexik_benchmark::{Body, bodies_from_args, correctness, errors, perf};

fn main() -> flexik::Result<()> {
    for name in bodies_from_args() {
        println!("===== body: {name} =====\n");
        let body = Body::load(&name)?;

        let mut modes = vec![ObservationMode::Position3D];
        // 2D only for NeuroMechFly: G1's more symmetric limbs make it even more
        // prone to the mirror ambiguity of fitting a single 2D view.
        if name == "neuromechfly" {
            modes.push(ObservationMode::orthographic_xy());
        }
        for mode in &modes {
            correctness::run(&body, mode)?;
            perf::run(&body, mode)?;
        }
        if name == "neuromechfly" {
            errors::write_errors_json(&body)?;
        }
    }
    Ok(())
}
