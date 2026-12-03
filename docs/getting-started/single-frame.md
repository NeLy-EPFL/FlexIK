# Solve pose for a single frame

## Setting up a solver

A solver is built once from a kinematic tree (loaded from a [body plan](body-plan.md)) and a `SolverConfig`, then reused across every frame you solve.

The solver config holds the iteration settings, fixed at construction:

- **`n_iterations`:** the maximum number of Gauss-Newton steps per frame (default `10`).
- **`position_tolerance`/`angle_tolerance`:** stop iterating early once an update step's largest length component (root position and slide DOFs) and largest angle component (root rotation and hinge DOFs, in radians) both drop below these (default `1e-3`). Set both to `0` to always run `n_iterations` steps.
- **`damping`:** Levenberg-Marquardt damping added to the normal equations' diagonal, for numerical stability only. Keep it very small (default `1e-6`).

### Priors

On top of the keypoint observations, the solver config can hold optional **priors** that pull the solution toward "natural" poses. Each is added with its own `add_*` method, at most once, and no priors are active by default:

- **`add_dof_neutral_prior(hinge_weight, slide_weight)`:** pulls each DOF toward its neutral value, with per-DOF weight `hinge_weight` or `slide_weight` (by DOF type) times the DOF's `weight_multiplier` from the body plan. This keeps unobserved and under-constrained DOFs from drifting to arbitrary values, at the cost of some bias toward the neutral pose where they *are* observed. The two weights are separate because hinges are in radians and slides in length units. Both are optional, but building a solver fails if the body has a DOF type whose weight is missing; pass `0` to leave a DOF type unregularized.
- **`add_root_upright_prior(weight, body_up, world_up)`:** pulls the root's local `body_up` axis toward the world-frame `world_up` axis, leaving rotation about the up axis free.
- **`add_dof_smoothness_prior(hinge_weight, slide_weight)`/`add_root_smoothness_prior(position_weight, rotation_weight)`:** pull the DOFs/root pose toward the previous frame's. These only make sense for [sequences of frames](sequences.md), so a single-frame solver rejects them.

!!! tip
    The right prior weights depend on the units of the body plan (an error of 1 in meters is very different from 1 in millimeters). In the [examples](https://github.com/NeLy-EPFL/FlexIK/tree/main/examples), `1e-2` works well for a humanoid robot in meters and `1e-3` for a fly in millimeters.

The example below loads a body plan, then creates a solver with the default iteration settings plus a neutral pose prior, and a state initialized to the neutral pose:

=== "Rust"

    ```rust
    use std::sync::Arc;
    use nalgebra::Vector3;
    use flexik::body_plan::KinematicTree;
    use flexik::observation::KeypointObservation;
    use flexik::solver::{SingleFrameSolver, SolverConfig};
    use flexik::state::State;

    let tree = Arc::new(KinematicTree::from_json_file("body_plan.json")?);
    let mut config = SolverConfig::default();  // or SolverConfig::new(...)
    let dof_neutral_prior_weight_hinge = Some(1e-3);
    let dof_neutral_prior_weight_slide = None;  // body has no slide DOFs
    config.add_dof_neutral_prior(dof_neutral_prior_weight_hinge, dof_neutral_prior_weight_slide)?;
    let mut solver = SingleFrameSolver::new(&tree, &config)?;

    // Construct a mutable state once, reuse across many solves (to be used later)
    let mut state = State::neutral_pose(Arc::clone(&tree));
    ```

=== "Python"

    ```python
    import flexik

    tree = flexik.KinematicTree.from_json_file("body_plan.json")
    config = flexik.SolverConfig()  # every iteration setting has a default
    config.add_dof_neutral_prior(hinge_weight=1e-3)
    solver = flexik.SingleFrameSolver(tree, config)

    # Initiate a state object once, reuse across many solves (to be used later)
    state = flexik.State.neutral_pose(tree)
    ```

=== "C++"

    ```cpp
    #include "flexik.hpp"

    // Fallible calls return a result; flexik::unwrap gets its value or throws
    auto tree = flexik::unwrap(flexik::KinematicTree::from_json_file("body_plan.json"));
    auto config = flexik::SolverConfig::create();  // every iteration setting has a default
    float dof_neutral_prior_weight_hinge = 1e-3f;
    std::optional<float> dof_neutral_prior_weight_slide = std::nullopt;  // body has no slide DOFs
    flexik::unwrap(config->add_dof_neutral_prior(dof_neutral_prior_weight_hinge,
                                                 dof_neutral_prior_weight_slide));
    auto solver = flexik::unwrap(flexik::SingleFrameSolver::create(*tree, *config));

    // Initiate a state object once, reuse across many solves (to be used later)
    auto state = flexik::State::neutral_pose(*tree);
    ```

    !!! note "C++ conventions"
        See the [C++ API reference](../api/cpp/html/index.html) for how the C++ bindings handle ownership, errors, and arrays.

## Solving a frame

To fit a pose, call the solver's `solve` method with the state to update and a list of keypoint observations. Each observation names the joint it observes (by its index in the body plan's joint order), its observed position, and a weight. The list can be in any order: keypoints that weren't observed (e.g., occluded) are simply left out, and a keypoint can also be observed more than once (e.g., by several cameras). FlexIK supports keypoint observations in both 3D and 2D (see ["From 2D keypoint positions"](2d-keypoints.md)). For now, we will use 3D keypoints.

The solve method jointly fits every joint angle, plus the root pose (unless the root is fixed in the body plan), against all of the observations at once. This is what differentiates FlexIK from inverse kinematics in its <abbr title="&quot;The inverse kinematics problem consists of the determination of the joint variables corresponding to a given end-effector position and orientation.&quot; Siciliano, Bruno, et al. Robotics: modelling, planning and control. Springer, 2009.">traditional definition</abbr>: instead of solving for only the end effector (e.g., hand or foot), and doing so independently for each kinematic chain (e.g., limb), we take all keypoints on the whole body into consideration in a single solve.[^1] This way, the keypoints help constrain one another and make FlexIK more robust to missing and 2D observations.

[^1]:
    Though FlexIK is not the only library that does this: for example, see [Pinocchio](https://stack-of-tasks.github.io/pinocchio/) and [RBDL](https://github.com/rbdl/rbdl) in our [benchmark tests](../technical/benchmarks.md).

Continuing the example above with the three joints of the [example body plan](body-plan.md#json-body-plan-format) (`root`, `elbow`, `wrist`, in this order):

=== "Rust"

    ```rust
    let observations = vec![
        KeypointObservation::position_3d(0, Vector3::new(0.0, 0.0, 0.0), 1.0),
        KeypointObservation::position_3d(1, Vector3::new(1.0, 0.0, 0.0), 1.0),
        KeypointObservation::position_3d(2, Vector3::new(1.0, 1.0, 0.0), 1.0),
    ];
    let result = solver.solve(&mut state, &observations, false, false)?;
    println!("{:?}", result.state.dof_values);
    ```

=== "Python"

    ```python
    observations = [
        flexik.KeypointObservation.position_3d(0, (0.0, 0.0, 0.0), weight=1.0),
        flexik.KeypointObservation.position_3d(1, (1.0, 0.0, 0.0), weight=1.0),
        flexik.KeypointObservation.position_3d(2, (1.0, 1.0, 0.0), weight=1.0),
    ]
    result = solver.solve(state, observations)
    print(result.state.dof_values)
    ```

=== "C++"

    ```cpp
    auto observations = flexik::KeypointObservationList::create();
    observations->add_position_3d(0, {0.0f, 0.0f, 0.0f}, 1.0f);
    observations->add_position_3d(1, {1.0f, 0.0f, 0.0f}, 1.0f);
    observations->add_position_3d(2, {1.0f, 1.0f, 0.0f}, 1.0f);
    auto result = flexik::unwrap(solver->solve(*state, *observations, false, false));

    for (float value : result->state().dof_values()) {
        std::cout << value << " ";
    }
    std::cout << std::endl;
    ```

Use `tree.joint_index(name)` to look up a joint's index by name. `solve` updates the state passed in place, starting from its current value, so the next call starts from this frame's solution. The returned `SolverResult` carries a copy of the same pose as `state` (`root_pos`, `root_quat`, `dof_values`), which is often more convenient since it's a self-contained snapshot rather than a handle you keep mutating.

`with_grad`/`with_fk` (both `false` above) each gate extra output that costs a little more work per solve, so only turn on what you'll actually use:

- **`with_fk`:** returns the converged pose's world-space keypoint positions; see ["Checking fit quality"](#checking-fit-quality) below.
- **`with_grad`:** returns the residual Jacobian and its Cholesky factor at (approximately) the converged pose, as `SolverResult`'s `jacobian`/`cholesky_l`. Most solves don't need this; it exists for differentiating through the solve, as [`BatchedSolver`](sequences.md#solving-independent-batches-no-warm-start) does for training with an autodiff framework.

## Checking fit quality

Pass `with_fk` to have `solve` return the world-space keypoint positions it converged to, in the body plan's joint order. This is the easiest way to check fit quality (e.g., residual error against your original observations) without recomputing forward kinematics yourself.

=== "Rust"

    ```rust
    let result = solver.solve(&mut state, &observations, false, true)?;
    for pos in result.keypoint_pos.unwrap() {
        println!("{:?}", pos);
    }
    ```

=== "Python"

    ```python
    result = solver.solve(state, observations, with_fk=True)
    print(result.keypoint_pos)  # (n_joints, 3) NumPy array
    ```

=== "C++"

    ```cpp
    auto result = flexik::unwrap(solver->solve(*state, *observations, false, true));
    auto positions = result->keypoint_pos().value();  // flat, n_joints * 3 long
    for (size_t k = 0; k < tree->n_joints(); k++) {
        std::cout << positions[k * 3] << " " << positions[k * 3 + 1] << " " << positions[k * 3 + 2] << std::endl;
    }
    ```

To compute keypoint positions for an arbitrary state without solving (e.g., to render a known pose), use `forward_kinematics` with a `ForwardKinematicsWorkspace` (see the API references).
