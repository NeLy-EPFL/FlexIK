// Correctness cross-check and latency/throughput benchmark for flexik's C++
// bindings, mirroring ../flexik_rust and ../flexik_python/bench.py. From the
// repository root:
//
//   cmake -S benchmark/flexik_cpp -B benchmark/flexik_cpp/build \
//     -DCMAKE_BUILD_TYPE=Release
//   cmake --build benchmark/flexik_cpp/build -j
//   ./benchmark/flexik_cpp/build/flexik_cpp_benchmark [<body>...]
//
// where each <body> is "neuromechfly" or "g1" (default: both). Writes
// ../plot/results/flexik-cpp-<body>.json per body.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <numbers>
#include <numeric>
#include <optional>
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

// Frames per worker for the multi-thread throughput metric.
constexpr size_t kSegmentLen = 200;
// Worker count for the multi-thread throughput metric: fixed rather than
// detected, so the number doesn't depend on the machine's core count.
constexpr size_t kMultithreadNThreads = 8;
// Frame count for the single-frame latency and single-thread throughput
// metrics.
constexpr size_t kSingleThreadNFrames = 1000;
// Throughput metrics report the median of this many timed runs.
constexpr int kNThroughputRuns = 5;

// The default config plus DOF neutral and smoothness priors (hinge weights),
// each left out if its weight is 0. `early_stop = false` sets both tolerances
// to 0, so every solve runs the full `n_iterations`.
std::unique_ptr<flexik::SolverConfig> solver_config(float neutral_weight,
                                                    float smoothness_weight,
                                                    bool early_stop) {
  auto config = flexik::SolverConfig::create();
  if (!early_stop) {
    config = flexik::SolverConfig::create(config->n_iterations(), 0, 0,
                                          config->damping());
  }
  // The benchmark bodies have no slide DOFs, so no slide weights.
  if (neutral_weight > 0) {
    flexik::unwrap(config->add_dof_neutral_prior(neutral_weight, std::nullopt));
  }
  if (smoothness_weight > 0) {
    flexik::unwrap(
        config->add_dof_smoothness_prior(smoothness_weight, std::nullopt));
  }
  return config;
}

// The config the examples use for a contiguous recording: DOF neutral and
// smoothness priors, both weighted by the body's prior weight.
std::unique_ptr<flexik::SolverConfig> sequence_config(float prior_weight,
                                                      bool early_stop) {
  return solver_config(prior_weight, prior_weight, early_stop);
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

// Same as `tiled_sequence`, but as one observation list per frame, for
// `SequentialSolver::step`.
std::vector<std::unique_ptr<flexik::KeypointObservationList>> tiled_frames(
    const Json& frames, size_t length) {
  std::vector<std::unique_ptr<flexik::KeypointObservationList>> lists;
  for (size_t i = 0; i < length; i++) {
    lists.push_back(flexik::KeypointObservationList::create());
    add_observations(*lists.back(),
                     to_targets(frames[i % frames.size()]["target_ego"]));
  }
  return lists;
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
void run_synthetic_frames(const flexik::KinematicTree& tree, const Json& frames,
                          float neutral_weight) {
  std::printf("== Synthetic exact-fit frames (bug hunt), 3D ==\n");
  std::printf("%6s %16s %16s %18s %20s\n", "frame", "kpt rms", "kpt max",
              "angle err deg", "angle err deg (w=0)");
  auto default_solver = flexik::unwrap(flexik::SingleFrameSolver::create(
      tree, *solver_config(neutral_weight, 0, true)));
  auto zero_reg_solver = flexik::unwrap(
      flexik::SingleFrameSolver::create(tree, *solver_config(0, 0, true)));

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
// reconstruction, the distance to it. No smoothness prior: these frames are
// ~91 ms apart, so the previous frame isn't a good guess of the pose.
void run_real_frames(const flexik::KinematicTree& tree, const Json& frames,
                     float neutral_weight) {
  std::printf("== Real mocap frames (cross-solver vs. flygym.ik), 3D ==\n");
  auto sequence = tiled_sequence(frames, frames.size());
  auto solver = flexik::unwrap(flexik::SequentialSolver::create(
      tree, *solver_config(neutral_weight, 0, true), nullptr));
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

// Prints a latency summary and returns every statistic, in microseconds.
Json summarize(const char* label, std::vector<double> samples_us) {
  std::sort(samples_us.begin(), samples_us.end());
  size_t n = samples_us.size();
  double mean = std::accumulate(samples_us.begin(), samples_us.end(), 0.0) / n;
  auto percentile = [&](double p) {
    return samples_us[static_cast<size_t>(std::round((n - 1) * p))];
  };
  Json stats = {
      {"mean", mean},
      {"median", percentile(0.50)},
      {"p95", percentile(0.95)},
      {"p99", percentile(0.99)},
      {"min", samples_us.front()},
      {"max", samples_us.back()},
  };
  std::printf(
      "%-32s n=%-7zu mean=%9.3fus  median=%9.3fus  p95=%9.3fus  p99=%9.3fus  "
      "min=%9.3fus  max=%9.3fus\n",
      label, n, mean, percentile(0.50), percentile(0.95), percentile(0.99),
      samples_us.front(), samples_us.back());
  return stats;
}

// Single-frame latency: one `SequentialSolver::step` call per frame, each
// warm-started from the previous frame's solution, as in a real-time tracking
// loop. Times one pass after an untimed warm-up pass, both starting from the
// neutral pose. Returns one sample per frame, in microseconds.
std::vector<double> bench_single_frame_latency(
    const flexik::KinematicTree& tree, const flexik::SolverConfig& config,
    const std::vector<std::unique_ptr<flexik::KeypointObservationList>>&
        frames) {
  auto solver =
      flexik::unwrap(flexik::SequentialSolver::create(tree, config, nullptr));
  for (const auto& observations : frames) {
    flexik::unwrap(solver->step(*observations, false, false));
  }
  flexik::unwrap(solver->reset(nullptr));
  std::vector<double> samples;
  for (const auto& observations : frames) {
    auto start = Clock::now();
    auto result = solver->step(*observations, false, false);
    samples.push_back(elapsed_s(start) * 1e6);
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
    const flexik::KinematicTree& tree, const flexik::SolverConfig& config,
    const flexik::ObservationSequence& sequence) {
  auto solver =
      flexik::unwrap(flexik::SequentialSolver::create(tree, config, nullptr));
  return median_elapsed_s([&] {
    flexik::unwrap(solver->reset(nullptr));
    flexik::unwrap(solver->solve(sequence, false, false));
  });
}

// Multi-thread throughput: `SequentialSolver::solve_parallel` with exactly
// `n_workers` workers and no overlap between chunks. Returns the elapsed time
// in seconds.
double bench_multithread_throughput(const flexik::KinematicTree& tree,
                                    const flexik::SolverConfig& config,
                                    const flexik::ObservationSequence& sequence,
                                    size_t n_workers) {
  auto solver =
      flexik::unwrap(flexik::SequentialSolver::create(tree, config, nullptr));
  return median_elapsed_s([&] {
    flexik::unwrap(
        solver->solve_parallel(sequence, n_workers, 0, false, false));
  });
}

// Runs every metric and writes ../plot/results/flexik-cpp-<body>.json.
void run_performance(const std::string& body, const flexik::KinematicTree& tree,
                     const Json& fixtures, float prior_weight) {
  std::printf("== Performance, 3D ==\n");
  auto config = sequence_config(prior_weight, true);
  const auto& frames = fixtures["native_rate_frames"];

  std::printf(
      "-- single-frame latency (native-rate frames, warm-started), early "
      "stopping --\n");
  auto latency_frames = tiled_frames(frames, kSingleThreadNFrames);
  Json latency =
      summarize("SequentialSolver::step",
                bench_single_frame_latency(tree, *config, latency_frames));
  std::printf(
      "-- single-frame latency (native-rate frames, warm-started), no early "
      "stopping --\n");
  Json latency_max = summarize(
      "SequentialSolver::step",
      bench_single_frame_latency(tree, *sequence_config(prior_weight, false),
                                 latency_frames));

  std::printf("-- single-thread throughput (native-rate frames) --\n");
  auto sequence = tiled_sequence(frames, kSingleThreadNFrames);
  double elapsed = bench_single_thread_throughput(tree, *config, *sequence);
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
  elapsed = bench_multithread_throughput(tree, *config, *sequence,
                                         kMultithreadNThreads);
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
      {"single_frame_latency_us", latency["mean"]},
      {"single_frame_latency_max_us", latency_max["mean"]},
      {"single_frame_latency_stats_us", latency},
      {"single_thread_throughput_fps", single_thread_fps},
      {"multi_thread_throughput_fps", multi_thread_fps},
      {"multi_thread_n_threads", kMultithreadNThreads},
      {"notes", nullptr},
  };
  auto path = kBenchmarkDir / "plot/results" / ("flexik-cpp-" + body + ".json");
  std::filesystem::create_directories(path.parent_path());
  std::ofstream(path) << results.dump(2) << "\n";
}

// A benchmarked body: its fixtures file (relative to benchmark/assets/) and
// the weight of its DOF neutral and smoothness priors, which depends on the
// units. Same weights as in the examples.
struct BodyConfig {
  const char* name;
  const char* fixtures;
  float prior_weight;
};

constexpr std::array<BodyConfig, 2> kBodies = {{
    {"neuromechfly", "fixtures.json", 1e-3f},
    {"g1", "fixtures_g1.json", 1e-2f},
}};

}  // namespace

int main(int argc, char** argv) {
  // The bodies named on the command line, or all of them if none are.
  std::vector<BodyConfig> bodies;
  for (int i = 1; i < argc; i++) {
    auto it = std::find_if(kBodies.begin(), kBodies.end(), [&](const auto& b) {
      return std::strcmp(b.name, argv[i]) == 0;
    });
    if (it == kBodies.end()) {
      std::fprintf(stderr, "unknown body \"%s\"\n", argv[i]);
      return 1;
    }
    bodies.push_back(*it);
  }
  if (bodies.empty()) bodies.assign(kBodies.begin(), kBodies.end());

  for (const auto& body : bodies) {
    std::printf("===== body: %s =====\n\n", body.name);
    auto body_plan =
        kBenchmarkDir / "../examples/assets" / body.name / "body_plan.json";
    auto tree = flexik::unwrap(
        flexik::KinematicTree::from_json_file(body_plan.string()));
    Json fixtures =
        Json::parse(std::ifstream(kBenchmarkDir / "assets" / body.fixtures));

    run_synthetic_frames(*tree, fixtures["synthetic_frames"],
                         body.prior_weight);
    run_real_frames(*tree, fixtures["real_frames"], body.prior_weight);
    run_performance(body.name, *tree, fixtures, body.prior_weight);
  }
}
