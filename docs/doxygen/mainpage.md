# QuickIK C++ bindings

The C++ bindings of QuickIK, a fast forward and inverse kinematics library written in Rust. They are generated from the Rust API by [Diplomat](https://github.com/rust-diplomat/diplomat), with the same types, methods and argument names, so the [Rust](../../rust/quickik/index.html) and [Python](../../python/) docs apply too. See the [QuickIK documentation](https://nely-epfl.github.io/quickik/) for installation, and `examples/cpp/` for complete programs.

Include `quickik.hpp` to get every type, all in namespace `quickik`. C++-specific conventions:

- **Ownership:** objects are created with static functions (`create`, or named like the Rust constructor, e.g. `KinematicTree::from_json_file`) and returned as `std::unique_ptr`. Functions that take an object don't keep a reference to it, so it can be destroyed right after.
- **Errors:** fallible functions return a `diplomat::result` holding either the value or a `quickik::Error`. `quickik::unwrap` returns the value or throws the error as a `quickik::Exception`.
- **Arrays:** passed and returned as flat, row-major `float` spans (`std::span`), e.g. keypoint positions as `n_joints * 3` floats. Returned spans point into the object they came from, so they're valid as long as it is.
- **Lists:** a frame's observations are a `KeypointObservationList` (Rust and Python: a list of `KeypointObservation`s). For many frames, concatenate their observations in one list and pass each frame's length to `ObservationSequence::from_flat`. A sequence solve returns a `SolverResultList`, which supports indexing and range-based `for`.

```cpp
#include "quickik.hpp"

auto tree = quickik::unwrap(quickik::KinematicTree::from_json_file("body_plan.json"));
auto config = quickik::SolverConfig::create();
quickik::unwrap(config->add_dof_neutral_prior(1e-3f));
auto solver = quickik::unwrap(quickik::SingleFrameSolver::create(*tree, *config));

auto observations = quickik::KeypointObservationList::create();
observations->add_position_3d(tree->joint_index("tip").value(), {1.0f, 0.5f, 0.0f}, 1.0f);
auto state = quickik::State::neutral_pose(*tree);
auto result = quickik::unwrap(solver->solve(*state, *observations, false, false));
for (float value : result->state().dof_values()) { /* ... */ }
```
