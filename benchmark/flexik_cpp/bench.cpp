// Correctness cross-check and latency/throughput benchmark for flexik's C++
// bindings, mirroring ../flexik_rust and ../flexik_python/bench.py. From the
// repository root:
//
//   cmake -S benchmark/flexik_cpp -B benchmark/flexik_cpp/build \
//     -DCMAKE_BUILD_TYPE=Release
//   cmake --build benchmark/flexik_cpp/build -j
//   ./benchmark/flexik_cpp/build/flexik_cpp_benchmark
//
// Writes ../plot/results/flexik-cpp-<body>.json per body.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <numbers>
#include <numeric>
#include <string>
#include <vector>

#include "flexik.hpp"

namespace {

using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;
// One frame's targets, for every joint but the root.
using Targets = std::vector<flexik::Vec3>;

// Directory of the benchmark (set by CMakeLists.txt).
const std::filesystem::path kBenchmarkDir = BENCHMARK_DIR;

// Weight of the DOF neutral prior, matching the Rust and Python benchmarks.
constexpr float kNeutralWeight = 1e-3f;
// Frames per worker for the multi-thread throughput metric.
constexpr size_t kSegmentLen = 200;
// Worker count for the multi-thread throughput metric: fixed rather than
// detected, so the number doesn't depend on the machine's core count.
constexpr size_t kMultithreadNThreads = 8;
// Frame count for the single-thread throughput metric.
constexpr size_t kSingleThreadNFrames = 1000;
constexpr int kNLatencyCalls = 10000;
constexpr int kNWarmupCalls = 500;
// Throughput metrics report the median of this many timed runs.
constexpr int kNThroughputRuns = 5;

// The default config plus a DOF neutral prior of hinge weight
// `neutral_weight`.
// `early_stop = false` sets both tolerances to 0, so every solve runs the full
// `n_iterations`.
std::unique_ptr<flexik::SolverConfig> solver_config(float neutral_weight,
                                                     bool early_stop) {
  auto config = flexik::SolverConfig::create();
  if (!early_stop) {
    config = flexik::SolverConfig::create(config->n_iterations(), 0, 0,
                                           config->damping());
  }
  float dof_neutral_prior_weight_hinge = neutral_weight;
  // The benchmark bodies have no slide DOFs
  std::optional<float> dof_neutral_prior_weight_slide = std::nullopt;
  flexik::unwrap(config->add_dof_neutral_prior(dof_neutral_prior_weight_hinge,
                                               dof_neutral_prior_weight_slide));
  return config;
}

Targets to_targets(const Json& points) {
  Targets targets;
  for (const auto& p : points) targets.push_back({p[0], p[1], p[2]});
  return targets;
}

// Adds one frame's observations of `targets`, skipping the root (joint 0),
// which has no keypoint of its own.
void add_observations(flexik::KeypointObservationList& observations,
                      const Targets& targets) {
  for (size_t i = 0; i < targets.size(); i++) {
    observations.add_position_3d(i + 1, targets[i], 1.0f);
  }
}

// One frame per target in `frames`, tiled up to `length` frames.
std::unique_ptr<flexik::ObservationSequence> tiled_sequence(const Json& frames,
                                                             size_t length) {
  auto observations = flexik::KeypointObservationList::create();
  std::vector<size_t> frame_lengths;
  for (size_t i = 0; i < length; i++) {
    auto frame_targets = to_targets(frames[i % frames.size()]["target_ego"]);
    add_observations(*observations, frame_targets);
    frame_lengths.push_back(frame_targets.size());
  }
  return flexik::unwrap(
      flexik::ObservationSequence::from_flat(*observations, frame_lengths));
}

// Per-frame RMS and max 3D distance between the solved keypoints in `result`
// (one per joint, root included) and `targets` (root excluded).
std::pair<float, float> residual_stats(const flexik::SolverResult& result,
                                       const Targets& targets) {
  auto solved = result.keypoint_pos().value();
  float sum_sq = 0, max = 0;
  for (size_t i = 0; i < targets.size(); i++) {
    const float* p = &solved[3 * (i + 1)];
    float dist = std::hypot(p[0] - targets[i].x, p[1] - targets[i].y,
                            p[2] - targets[i].z);
    sum_sq += dist * dist;
    max = std::max(max, dist);
  }
  return {std::sqrt(sum_sq / targets.size()), max};
}

// Largest absolute angle difference in degrees, modulo 2 pi.
float angle_error_deg(flexik::diplomat::span<const float> solved,
                      const std::vector<float>& ground_truth) {
  constexpr float pi = std::numbers::pi_v<float>;
  float worst = 0;
  for (size_t i = 0; i < solved.size(); i++) {
    float wrapped = std::fmod(solved[i] - ground_truth[i] + pi, 2 * pi);
    if (wrapped < 0) wrapped += 2 * pi;
    worst = std::max(worst, std::abs(wrapped - pi) * 180 / pi);
  }
  return worst;
}

// =============================================================================
//  Correctness
// =============================================================================

// Bug hunt: targets that are *exactly* reachable (generated from this same
// model's forward kinematics, driven by recorded ground-truth joint angles), so
// the solver should converge to near-zero residual and, without the neutral
// prior, recover the known angles.
void run_synthetic_frames(const flexik::KinematicTree& tree,
                          const Json& frames) {
  std::printf("== Synthetic exact-fit frames (bug hunt), 3D ==\n");
  std::printf("%6s %16s %16s %18s %20s\n", "frame", "kpt rms", "kpt max",
              "angle err deg", "angle err deg (w=0)");
  auto default_solver = flexik::unwrap(flexik::SingleFrameSolver::create(
      tree, *solver_config(kNeutralWeight, true)));
  auto zero_reg_solver = flexik::unwrap(
      flexik::SingleFrameSolver::create(tree, *solver_config(0, true)));

  for (size_t i = 0; i < frames.size(); i++) {
    auto frame_targets = to_targets(frames[i]["target_ego"]);
    std::vector<float> ground_truth;
    for (const auto& limb : frames[i]["ground_truth_dof_angles_per_leg"]) {
      for (float angle : limb) ground_truth.push_back(angle);
    }
    auto observations = flexik::KeypointObservationList::create();
    add_observations(*observations, frame_targets);

    auto state = flexik::State::neutral_pose(tree);
    auto result = flexik::unwrap(
        default_solver->solve(*state, *observations, false, true));
    auto [rms, max] = residual_stats(*result, frame_targets);
    float angle_err =
        angle_error_deg(result->state().dof_values(), ground_truth);

    state = flexik::State::neutral_pose(tree);
    result = flexik::unwrap(
        zero_reg_solver->solve(*state, *observations, false, false));
    float angle_err0 =
        angle_error_deg(result->state().dof_values(), ground_truth);

    std::printf("%6zu %16.6f %16.6f %18.4f %20.6f\n", i, rms, max, angle_err,
                angle_err0);
  }
  std::printf(
      "(kpt rms/max: 3D distance to target, model units. angle err: max abs "
      "error over all %zu DOFs, degrees, mod 2*pi. \"w=0\" = no neutral prior, "
      "isolating solver/FK correctness from the intentional regularization "
      "bias.)\n\n",
      tree.n_dofs());
}

// Real (noisy) mocap frames, warm-started frame to frame like real usage.
// Reports flexik's fit residual and, where the fixtures carry flygym.ik's
// reconstruction, the distance to it.
void run_real_frames(const flexik::KinematicTree& tree, const Json& frames) {
  std::printf("== Real mocap frames (cross-solver vs. flygym.ik), 3D ==\n");
  auto sequence = tiled_sequence(frames, frames.size());
  auto solver = flexik::unwrap(flexik::SequentialSolver::create(
      tree, *solver_config(kNeutralWeight, true), nullptr));
  auto results = flexik::unwrap(solver->solve(*sequence, false, true));

  std::vector<float> fit_rms, fit_max, cross_rms, cross_max;
  for (size_t i = 0; i < frames.size(); i++) {
    const auto& result = *(*results)[i];
    auto [rms, max] =
        residual_stats(result, to_targets(frames[i]["target_ego"]));
    fit_rms.push_back(rms);
    fit_max.push_back(max);
    if (frames[i].contains("flygym_ik_reconstructed_ego")) {
      auto reference = to_targets(frames[i]["flygym_ik_reconstructed_ego"]);
      auto [rms, max] = residual_stats(result, reference);
      cross_rms.push_back(rms);
      cross_max.push_back(max);
    }
  }

  auto mean = [](const std::vector<float>& v) {
    return std::accumulate(v.begin(), v.end(), 0.0f) / v.size();
  };
  auto rms_of = [](const std::vector<float>& v) {
    return std::sqrt(std::inner_product(v.begin(), v.end(), v.begin(), 0.0f) /
                     v.size());
  };
  auto max_of = [](const std::vector<float>& v) {
    return *std::max_element(v.begin(), v.end());
  };
  std::printf("over %zu frames:\n", frames.size());
  std::printf(
      "  flexik fit residual to target:        rms=%.5f  mean=%.5f  "
      "max=%.5f\n",
      rms_of(fit_rms), mean(fit_rms), max_of(fit_max));
  if (cross_rms.empty()) {
    std::printf(
        "  cross-solver agreement (vs flygym.ik): n/a (no reference in "
        "fixtures)\n\n");
  } else {
    std::printf(
        "  cross-solver agreement (vs flygym.ik): rms=%.5f  mean=%.5f  "
        "max=%.5f\n\n",
        rms_of(cross_rms), mean(cross_rms), max_of(cross_max));
  }
}

// =============================================================================
//  Performance
// =============================================================================

double elapsed_s(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

// Prints a latency summary and returns the mean in microseconds.
double summarize(const char* label, std::vector<double> samples_us) {
  std::sort(samples_us.begin(), samples_us.end());
  size_t n = samples_us.size();
  double mean = std::accumulate(samples_us.begin(), samples_us.end(), 0.0) / n;
  auto percentile = [&](double p) {
    return samples_us[static_cast<size_t>(std::round((n - 1) * p))];
  };
  std::printf(
      "%-32s n=%-7zu mean=%9.3fus  median=%9.3fus  p95=%9.3fus  p99=%9.3fus  "
      "min=%9.3fus  max=%9.3fus\n",
      label, n, mean, percentile(0.50), percentile(0.95), percentile(0.99),
      samples_us.front(), samples_us.back());
  return mean;
}

// Single-frame latency: a fresh neutral pose solved against a fixed target
// every call (no warm start). Returns one sample per call, in microseconds.
std::vector<double> bench_single_frame_latency(
    const flexik::KinematicTree& tree,
    const flexik::KeypointObservationList& observations, bool early_stop) {
  auto solver = flexik::unwrap(flexik::SingleFrameSolver::create(
      tree, *solver_config(kNeutralWeight, early_stop)));
  std::vector<double> samples;
  for (int i = 0; i < kNWarmupCalls + kNLatencyCalls; i++) {
    auto state = flexik::State::neutral_pose(tree);
    auto start = Clock::now();
    auto result = solver->solve(*state, observations, false, false);
    if (i >= kNWarmupCalls) samples.push_back(elapsed_s(start) * 1e6);
  }
  return samples;
}

// Median elapsed time in seconds of `kNThroughputRuns` calls of `run`, after
// one warm-up call.
template <typename F>
double median_elapsed_s(F run) {
  run();
  std::vector<double> times;
  for (int i = 0; i < kNThroughputRuns; i++) {
    auto start = Clock::now();
    run();
    times.push_back(elapsed_s(start));
  }
  std::sort(times.begin(), times.end());
  return times[kNThroughputRuns / 2];
}

// Single-thread throughput: one `SequentialSolver::solve` call, each frame
// warm-started from the previous one, starting from the neutral pose like a
// fresh recording. Returns the elapsed time in seconds.
double bench_single_thread_throughput(
    const flexik::KinematicTree& tree,
    const flexik::ObservationSequence& sequence) {
  auto solver = flexik::unwrap(flexik::SequentialSolver::create(
      tree, *solver_config(kNeutralWeight, true), nullptr));
  return median_elapsed_s([&] {
    flexik::unwrap(solver->reset(nullptr));
    flexik::unwrap(solver->solve(sequence, false, false));
  });
}

// Multi-thread throughput: `SequentialSolver::solve_parallel` with exactly
// `n_workers` workers and no overlap between chunks. Returns the elapsed time
// in seconds.
double bench_multithread_throughput(
    const flexik::KinematicTree& tree,
    const flexik::ObservationSequence& sequence, size_t n_workers) {
  auto solver = flexik::unwrap(flexik::SequentialSolver::create(
      tree, *solver_config(kNeutralWeight, true), nullptr));
  return median_elapsed_s([&] {
    flexik::unwrap(
        solver->solve_parallel(sequence, n_workers, 0, false, false));
  });
}

// Runs every metric and writes ../plot/results/flexik-cpp-<body>.json.
void run_performance(const std::string& body,
                     const flexik::KinematicTree& tree, const Json& fixtures) {
  std::printf("== Performance, 3D ==\n");

  // The same target as the Rust and Python benchmarks.
  auto observations = flexik::KeypointObservationList::create();
  add_observations(*observations,
                   to_targets(fixtures["synthetic_frames"][0]["target_ego"]));
  std::printf("-- single-frame latency, early stopping --\n");
  double latency_us =
      summarize("SingleFrameSolver::solve",
                bench_single_frame_latency(tree, *observations, true));
  std::printf("-- single-frame latency, no early stopping --\n");
  double latency_max_us =
      summarize("SingleFrameSolver::solve",
                bench_single_frame_latency(tree, *observations, false));

  std::printf("-- single-thread throughput (native-rate frames) --\n");
  const auto& frames = fixtures["native_rate_frames"];
  auto sequence = tiled_sequence(frames, kSingleThreadNFrames);
  double elapsed = bench_single_thread_throughput(tree, *sequence);
  double single_thread_fps = kSingleThreadNFrames / elapsed;
  std::printf(
      "SequentialSolver::solve          n_frames=%-6zu median elapsed=%9.3fms  "
      "throughput=%10.1f frames/s\n",
      kSingleThreadNFrames, elapsed * 1e3, single_thread_fps);

  std::printf(
      "-- multi-thread throughput (native-rate frames, %zu threads) --\n",
      kMultithreadNThreads);
  size_t n_frames = kSegmentLen * kMultithreadNThreads;
  sequence = tiled_sequence(frames, n_frames);
  elapsed = bench_multithread_throughput(tree, *sequence, kMultithreadNThreads);
  double multi_thread_fps = n_frames / elapsed;
  std::printf(
      "SequentialSolver::solve_parallel n_frames=%-6zu median elapsed=%9.3fms  "
      "throughput=%10.1f frames/s\n\n",
      n_frames, elapsed * 1e3, multi_thread_fps);

  Json results = {
      {"name", "flexik-cpp"},
      {"body", body},
      {"language", "cpp"},
      {"formulation", "whole-tree"},
      {"single_frame_latency_us", latency_us},
      {"single_frame_latency_max_us", latency_max_us},
      {"single_thread_throughput_fps", single_thread_fps},
      {"multi_thread_throughput_fps", multi_thread_fps},
      {"multi_thread_n_threads", kMultithreadNThreads},
      {"notes", nullptr},
  };
  auto path =
      kBenchmarkDir / "plot/results" / ("flexik-cpp-" + body + ".json");
  std::filesystem::create_directories(path.parent_path());
  std::ofstream(path) << results.dump(2) << "\n";
}

}  // namespace

int main() {
  // Each body's name, body plan, and fixtures, relative to benchmark/.
  const std::array<std::array<std::string, 3>, 2> bodies = {{
      {"neuromechfly", "../examples/assets/neuromechfly/body_plan.json",
       "assets/fixtures.json"},
      {"g1", "../examples/assets/g1/body_plan.json", "assets/fixtures_g1.json"},
  }};
  for (const auto& [body, body_plan, fixtures_file] : bodies) {
    std::printf("===== body: %s =====\n\n", body.c_str());
    auto tree = flexik::unwrap(flexik::KinematicTree::from_json_file(
        (kBenchmarkDir / body_plan).string()));
    Json fixtures = Json::parse(std::ifstream(kBenchmarkDir / fixtures_file));

    run_synthetic_frames(*tree, fixtures["synthetic_frames"]);
    run_real_frames(*tree, fixtures["real_frames"]);
    run_performance(body, *tree, fixtures);
  }
}
