# FlexIK C++ bindings

The C++ bindings of FlexIK, a fast and flexible whole-body inverse kinematics library written in Rust. They are generated from the Rust API by [Diplomat](https://github.com/rust-diplomat/diplomat), with the same types, methods and argument names, so the [Rust](../../rust/flexik/index.html) and [Python](../../python/) docs apply too. See the [FlexIK documentation](https://nely-epfl.github.io/FlexIK/) for installation, and `examples/cpp/` for complete programs.

Include `flexik.hpp` to get every type, all in namespace `flexik`. C++-specific conventions:

- **Ownership:** objects are created with static functions (`create`, or named like the Rust constructor, e.g. `KinematicTree::from_json_file`) and returned as `std::unique_ptr`. Functions that take an object don't keep a reference to it, so it can be destroyed right after.
- **Errors:** fallible functions return a `diplomat::result` holding either the value or a `flexik::Error`. `flexik::unwrap` returns the value or throws the error as a `flexik::Exception`.
- **Arrays:** passed and returned as flat, row-major `float` spans (`std::span`), e.g. keypoint positions as `n_joints * 3` floats. Returned spans point into the object they came from, so they're valid as long as it is.
- **Lists:** a frame's observations are a `KeypointObservationList` (Rust and Python: a list of `KeypointObservation`s). For many frames, concatenate their observations in one list and pass each frame's length to `ObservationSequence::from_flat`. A sequence solve returns a `SolverResultList`, which supports indexing and range-based `for`.

```cpp
#include "flexik.hpp"

auto tree = flexik::unwrap(flexik::KinematicTree::from_json_file("body_plan.json"));
auto config = flexik::SolverConfig::create();
float dof_neutral_prior_weight_hinge = 1e-3f;
std::optional<float> dof_neutral_prior_weight_slide = std::nullopt;  // body has no slide DOFs
flexik::unwrap(config->add_dof_neutral_prior(dof_neutral_prior_weight_hinge,
                                             dof_neutral_prior_weight_slide));
auto solver = flexik::unwrap(flexik::SingleFrameSolver::create(*tree, *config));

auto observations = flexik::KeypointObservationList::create();
observations->add_position_3d(tree->joint_index("tip").value(), {1.0f, 0.5f, 0.0f}, 1.0f);
auto state = flexik::State::neutral_pose(*tree);
auto result = flexik::unwrap(solver->solve(*state, *observations, false, false));
for (float value : result->state().dof_values()) { /* ... */ }
```
