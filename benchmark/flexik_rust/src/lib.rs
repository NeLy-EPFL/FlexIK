//! Helpers shared by the Rust benchmark binary (`src/main.rs`) and
//! `../flexik_scaling` (which reuses `perf`'s tiling and multi-thread
//! throughput helpers for its weak-scaling sweep).

pub mod correctness;
pub mod errors;
pub mod fixtures;
pub mod observations;
pub mod perf;

use std::path::PathBuf;
use std::sync::Arc;

use flexik::body_plan::KinematicTree;
use flexik::solver::SolverConfig;

use crate::fixtures::Fixtures;
use crate::observations::ObservationMode;

/// The benchmarked bodies.
pub const BODIES: [&str; 2] = ["neuromechfly", "g1"];

/// A body plan, its fixtures, and its prior weight.
pub struct Body {
    pub name: String,
    pub tree: Arc<KinematicTree>,
    pub fixtures: Fixtures,
    /// Weight of the DOF neutral and smoothness priors. Depends on the units,
    /// so it differs between bodies. Same values as in the examples.
    pub prior_weight: f32,
}

impl Body {
    /// Loads the body plan from `examples/assets/<name>/` (shared with the
    /// examples) and the body's fixtures from `benchmark/assets/`.
    pub fn load(name: &str) -> flexik::Result<Self> {
        let (fixtures, prior_weight) = match name {
            "neuromechfly" => ("fixtures.json", 1e-3),
            "g1" => ("fixtures_g1.json", 1e-2),
            _ => panic!("unknown body {name:?}, expected one of {BODIES:?}"),
        };
        let body_plan = format!("../../examples/assets/{name}/body_plan.json");
        let tree = Arc::new(KinematicTree::from_json_file(assets_dir().join(body_plan))?);
        let fixtures = fixtures::load(assets_dir().join(fixtures));
        let joint_names: Vec<&str> = tree.joint_names().skip(1).collect();
        assert_eq!(
            joint_names, fixtures.leg_joint_names,
            "fixtures don't match the body plan's joints; regenerate them"
        );
        Ok(Self {
            name: name.to_string(),
            tree,
            fixtures,
            prior_weight,
        })
    }
}

/// The bodies named on the command line, or all of them if none are.
pub fn bodies_from_args() -> Vec<String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        BODIES.map(String::from).to_vec()
    } else {
        args
    }
}

/// The default config plus DOF neutral and smoothness priors (hinge weights),
/// each left out if its weight is 0. `early_stop = false` sets both tolerances
/// to 0, so every solve runs the full `n_iterations`.
pub fn solver_config(
    neutral_weight: f32,
    smoothness_weight: f32,
    early_stop: bool,
) -> SolverConfig {
    let mut config = SolverConfig::default();
    if !early_stop {
        config = SolverConfig::new(config.n_iterations(), 0.0, 0.0, config.damping());
    }
    // The benchmark bodies have no slide DOFs, so no slide weights.
    if neutral_weight > 0.0 {
        config
            .add_dof_neutral_prior(Some(neutral_weight), None)
            .expect("the weight is valid");
    }
    if smoothness_weight > 0.0 {
        config
            .add_dof_smoothness_prior(Some(smoothness_weight), None)
            .expect("the weight is valid");
    }
    config
}

/// The config the examples use for a contiguous recording observed through
/// `mode`: DOF neutral and smoothness priors, both weighted by the body's
/// prior weight (neutral adjusted by [`ObservationMode::neutral_weight`]).
pub fn sequence_config(body: &Body, mode: &ObservationMode, early_stop: bool) -> SolverConfig {
    let neutral_weight = mode.neutral_weight(body.prior_weight);
    solver_config(neutral_weight, body.prior_weight, early_stop)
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
