# Solve sequences of frames

Real tracking data is typically a sequence of frames depicting continuous motion, so the previous frame's solved pose is almost always an excellent starting guess for the next one. FlexIK's `SequentialSolver` automates this warm-starting, so the solver almost always converges faster. Knowing the previous frame also enables the smoothness priors (`add_dof_smoothness_prior`/`add_root_smoothness_prior`, see ["Priors"](single-frame.md#priors)), which favor smooth motion over frame-to-frame jitter.

Complete programs fitting a recorded trajectory in each language are available in [`examples/`](https://github.com/NeLy-EPFL/FlexIK/tree/main/examples).

## Solving a whole sequence in one call

A sequence of frames is given as an `ObservationSequence`. Each frame is a list of keypoint observations as in ["Solving a frame"](single-frame.md#solving-a-frame), and frames may differ in which and how many keypoints they observe. Assuming you already have the whole recording upfront, the example below solves it in one call:

=== "Rust"

    ```rust
    use std::sync::Arc;
    use flexik::body_plan::KinematicTree;
    use flexik::observation::{KeypointObservation, ObservationSequence};
    use flexik::sequential_solver::SequentialSolver;
    use flexik::solver::SolverConfig;

    let tree = Arc::new(KinematicTree::from_json_file("body_plan.json")?);
    let mut config = SolverConfig::default();
    // Favor natural poses
    let dof_neutral_prior_weight_hinge = Some(1e-3);
    let dof_neutral_prior_weight_slide = None;  // body has no slide DOFs
    config.add_dof_neutral_prior(dof_neutral_prior_weight_hinge, dof_neutral_prior_weight_slide)?;
    // Favor smooth motion
    let dof_smoothness_prior_weight_hinge = Some(1e-3);
    let dof_smoothness_prior_weight_slide = None;  // body has no slide DOFs
    config.add_dof_smoothness_prior(dof_smoothness_prior_weight_hinge, dof_smoothness_prior_weight_slide)?;
    let mut solver = SequentialSolver::new(&tree, &config, None)?;  // None: start at neutral pose

    // frames: Vec<Vec<KeypointObservation>>, one inner Vec per frame
    let frames = ...;

    let results = solver.solve(&ObservationSequence::from_lists(frames), false, false)?;
    ```

=== "Python"

    ```python
    import flexik

    tree = flexik.KinematicTree.from_json_file("body_plan.json")
    config = flexik.SolverConfig()
    config.add_dof_neutral_prior(hinge_weight=1e-3)
    config.add_dof_smoothness_prior(hinge_weight=1e-3)
    solver = flexik.SequentialSolver(tree, config)  # starts at neutral pose by default

    # frames: list of lists of KeypointObservation, one inner list per frame
    frames = ...

    results = solver.solve(flexik.ObservationSequence.from_lists(frames))
    ```

    !!! note "Building sequences from arrays"
        Constructing one Python `KeypointObservation` per keypoint per frame dominates the call overhead for long recordings. If every frame observes the same keypoints, `ObservationSequence.from_arrays` builds the sequence directly from NumPy arrays instead: `pos_3d` of shape `(n_frames, n_joints, 3)` and `weights_3d` of shape `(n_frames, n_joints)`, both in the body plan's joint order. A weight that isn't positive (including NaN) marks a missing keypoint.

        ```python
        sequence = flexik.ObservationSequence.from_arrays(pos_3d=positions, weights_3d=weights)
        ```

=== "C++"

    ```cpp
    #include "flexik.hpp"

    auto tree = flexik::unwrap(flexik::KinematicTree::from_json_file("body_plan.json"));
    auto config = flexik::SolverConfig::create();
    // Favor natural poses
    float dof_neutral_prior_weight_hinge = 1e-3f;
    std::optional<float> dof_neutral_prior_weight_slide = std::nullopt;  // body has no slide DOFs
    flexik::unwrap(config->add_dof_neutral_prior(dof_neutral_prior_weight_hinge,
                                                 dof_neutral_prior_weight_slide));
    // Favor smooth motion
    float dof_smoothness_prior_weight_hinge = 1e-3f;
    std::optional<float> dof_smoothness_prior_weight_slide = std::nullopt;  // body has no slide DOFs
    flexik::unwrap(config->add_dof_smoothness_prior(dof_smoothness_prior_weight_hinge,
                                                    dof_smoothness_prior_weight_slide));
    // nullptr: start at neutral pose
    auto solver = flexik::unwrap(flexik::SequentialSolver::create(*tree, *config, nullptr));

    // One list holding every frame's observations back to back, and how many
    // of them belong to each frame
    auto observations = flexik::KeypointObservationList::create();
    std::vector<size_t> frame_lengths;
    ...

    auto sequence = flexik::unwrap(
        flexik::ObservationSequence::from_flat(*observations, frame_lengths));
    auto results = flexik::unwrap(solver->solve(*sequence, false, false));
    for (const auto& result : *results) {
        auto dof_values = result.state().dof_values();
    }
    ```

    `ObservationSequence::from_arrays` builds a sequence from flat arrays instead, like Python's `from_arrays` (see the Python tab).

`solve` returns one `SolverResult` per frame. As with a single-frame solver, pass `with_fk` to get each frame's fitted keypoint positions as its `keypoint_pos` (see ["Checking fit quality"](single-frame.md#checking-fit-quality)).

## Solving frame by frame (real-time)

When frames arrive one at a time (e.g., from a live camera), call `step` with each frame's observations instead. The solver keeps a running state across calls, so `step` and `solve` can be mixed freely: `solve` is just `step` for every frame of the sequence in order.

=== "Rust"

    ```rust
    let result = solver.step(&observations, false, false)?;
    ```

=== "Python"

    ```python
    result = solver.step(observations)
    ```

=== "C++"

    ```cpp
    auto result = flexik::unwrap(solver->step(*observations, false, false));
    ```

The running state is available as `state`. To start a new, unrelated stream, call `reset` with a new initial state (or none for the neutral pose); this also deactivates the smoothness priors for the next frame, since there is no previous frame to be smooth with. Independent streams (e.g., one per tracked subject) should each get their own `SequentialSolver`.

## Solving long sequences in parallel

A plain `solve` only ever uses one thread, and each frame has to finish before the next can start, since every frame warm-starts from the last. For a long recording, `solve_parallel` gets around that: it splits the sequence into up to `n_workers` contiguous chunks of near-equal length, and solves each on its own thread. Each chunk starts at the neutral pose, and every chunk but the first starts `n_overlap` frames early and discards the results of those warm-up frames, so its first real frame is warm-started and has a previous frame for the smoothness priors. `solve_parallel` never reads or writes the running state of `step`/`solve`.

- **`n_workers`:** a positive value is used directly, clipped down (with a warning) if it exceeds the available core count. A negative value counts backward from all available cores: `-1` uses all, `-2` uses all but one, etc. `0` is invalid.
- **`n_overlap`:** the number of warm-up frames per chunk. `0` makes chunks fully independent.

The example below solves a long recording on all cores, with 10 warm-up frames per chunk:

=== "Rust"

    ```rust
    let results = solver.solve_parallel(&sequence, -1, 10, false, false)?;
    ```

=== "Python"

    ```python
    results = solver.solve_parallel(sequence, n_workers=-1, n_overlap=10)
    ```

=== "C++"

    ```cpp
    auto results = flexik::unwrap(solver->solve_parallel(*sequence, -1, 10, false, false));
    ```

Independent sequences (e.g., one per subject or one per camera) don't need this machinery. Just solve each with its own `SequentialSolver` and parallelize however you like (a thread pool, Rust's [Rayon](https://docs.rs/rayon/latest/rayon/), Python's [multiprocessing](https://docs.python.org/3/library/multiprocessing.html) or [Joblib](https://joblib.readthedocs.io/), etc.).

## Solving independent batches (no warm start)

Some workloads solve many *independent* frames rather than a continuous stream, e.g., shuffled minibatches when training a pose model with an autodiff framework. `BatchedSolver` covers this: every `solve` call starts each item fresh at the neutral pose (no warm start) and solves the whole batch in parallel on its own thread pool. The batch is given as an `ObservationSequence`, one frame per item. Since items are independent, smoothness priors are not allowed, and since results always report the root pose, the body plan must have a free-floating base. `BatchedSolver` is available in Rust and Python only.

=== "Rust"

    ```rust
    use flexik::batched_solver::BatchedSolver;

    let batched_solver = BatchedSolver::new(&tree, &config, -1)?;  // n_workers = -1: all cores
    let result = batched_solver.solve(&batch, true, false)?;  // with_grad = true
    ```

=== "Python"

    ```python
    batched_solver = flexik.BatchedSolver(tree, config)  # n_workers=-1: all cores

    # positions: (batch_size, n_joints, 3); weights: (batch_size, n_joints)
    batch = flexik.ObservationSequence.from_arrays(pos_3d=positions, weights_3d=weights)
    result = batched_solver.solve(batch, with_grad=True)
    print(result.dof_values.shape)  # (batch_size, n_dofs)
    ```

    `flexik.torch.SolveIK` (or its `nn.Module` wrapper, `FlexIKSolve`) wraps this in a differentiable PyTorch function: it uses the Jacobian and Cholesky factor returned with `with_grad=True` to differentiate the solved pose with respect to the observed positions (via implicit differentiation). The gradient is exact where the observations are fit exactly, and approximate otherwise: its error grows with the residuals, and faster where the observations barely constrain the pose (e.g. depth, for 2D observations from one view) and only weak priors hold the solve in place. See `flexik.torch`'s docstring for details.

Unlike the other solvers, `BatchedSolver.solve` returns a single `BatchedSolverResult` with per-item arrays stacked together (`dof_values`, `root_pos`, `root_quat`, etc.). See the [API references](../api/python.md) for details.
