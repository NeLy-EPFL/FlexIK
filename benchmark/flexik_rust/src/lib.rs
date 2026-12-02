//! Helpers shared by the Rust benchmark binary (`src/main.rs`) and
//! `../flexik_scaling` (which reuses `perf`'s tiling and multi-thread
//! throughput helpers for its weak-scaling sweep).

pub mod correctness;
pub mod errors;
pub mod fixtures;
pub mod observations;
pub mod perf;

use std::path::PathBuf;

use flexik::solver::SolverConfig;

/// Weight of the DOF neutral prior, matching the Python and C++ benchmarks.
pub const NEUTRAL_WEIGHT: f32 = 1e-3;

/// The default config plus a DOF neutral prior of hinge weight `neutral_weight`.
/// `early_stop = false` sets both tolerances to 0, so every solve runs the full
/// `n_iterations`.
pub fn solver_config(neutral_weight: f32, early_stop: bool) -> SolverConfig {
    let mut config = SolverConfig::default();
    if !early_stop {
        config = SolverConfig::new(config.n_iterations(), 0.0, 0.0, config.damping());
    }
    let dof_neutral_prior_weight_hinge = Some(neutral_weight);
    let dof_neutral_prior_weight_slide = None; // the benchmark bodies have no slide DOFs
    config
        .add_dof_neutral_prior(
            dof_neutral_prior_weight_hinge,
            dof_neutral_prior_weight_slide,
        )
        .expect("a DOF neutral prior is always valid");
    config
}

/// `benchmark/assets/`, holding the fixtures.
pub fn assets_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../assets")
}

/// Writes `value` to `benchmark/plot/results/<name>.json`, for the plotting
/// scripts under `benchmark/plot/` to pick up.
pub fn write_results_json(name: &str, value: &serde_json::Value) {
    let out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../plot/results");
    std::fs::create_dir_all(&out_dir).expect("failed to create plot/results");
    let out_path = out_dir.join(format!("{name}.json"));
    std::fs::write(&out_path, serde_json::to_string_pretty(value).unwrap())
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", out_path.display()));
}
