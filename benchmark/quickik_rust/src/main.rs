//! Correctness cross-check and latency/throughput benchmark for quickik's Rust
//! API, mirroring `../quickik_python/bench.py` and `../quickik_cpp/bench.cpp`.
//! Run from anywhere in the repository with
//!
//!     cargo run --release -p quickik-benchmark
//!
//! Writes `../plot/results/quickik-rust-<body>.json` per body, plus the 2D
//! (orthographic XY) results and error distributions for NeuroMechFly that
//! `../plot/plot_2d_comparison.py` reads.

use std::sync::Arc;

use quickik::body_plan::KinematicTree;
use quickik_benchmark::observations::ObservationMode;
use quickik_benchmark::{assets_dir, correctness, errors, fixtures, perf};

/// Each body's name, body plan, and fixtures, relative to `benchmark/assets/`.
const BODIES: [(&str, &str, &str); 2] = [
    (
        "neuromechfly",
        "../../examples/assets/neuromechfly/body_plan.json",
        "fixtures.json",
    ),
    (
        "g1",
        "../../examples/assets/g1/body_plan.json",
        "fixtures_g1.json",
    ),
];

fn main() -> quickik::Result<()> {
    for (body, body_plan, fixtures) in BODIES {
        println!("===== body: {body} =====\n");
        let tree = Arc::new(KinematicTree::from_json_file(assets_dir().join(body_plan))?);
        let fixtures = fixtures::load(assets_dir().join(fixtures));
        let joint_names: Vec<&str> = tree.joint_names().skip(1).collect();
        assert_eq!(
            joint_names, fixtures.leg_joint_names,
            "fixtures don't match the body plan's joints; regenerate them"
        );

        let mut modes = vec![ObservationMode::Position3D];
        // 2D only for NeuroMechFly: G1's more symmetric limbs make it even more
        // prone to the mirror ambiguity of fitting a single 2D view.
        if body == "neuromechfly" {
            modes.push(ObservationMode::orthographic_xy());
        }
        for mode in &modes {
            correctness::run(&tree, &fixtures, mode)?;
            perf::run(&tree, &fixtures, mode, body)?;
        }
        if body == "neuromechfly" {
            errors::write_errors_json(&tree, &fixtures, body)?;
        }
    }
    Ok(())
}
