# From 2D keypoint positions

Not every tracking source gives 3D positions directly: a camera view only gives 2D pixel coordinates, and recovering the underlying 3D pose is itself part of what the solve needs to do. For this, a keypoint observation can be a 2D position together with the **projection** that maps 3D world positions to that 2D space. QuickIK projects each candidate 3D keypoint position through it before comparing to the observed 2D position. Two kinds of projections are supported:

- **`PinholeCamera`:** a pinhole camera model with focal lengths `fx`, `fy`, principal point `cx`, `cy`, and the camera's pose relative to the body plan's world frame (`world2cam_pos`, `world2cam_rot_mat`). A world position `p` is mapped to `p_cam = world2cam_rot_mat @ p + world2cam_pos`, then to pixel coordinates `(fx * x / z + cx, fy * y / z + cy)`.
- **`OrthographicViewXY`:** an orthographic view along the world Z axis (e.g., an overhead or bottom-view tracking setup), mapping `(x, y, z)` to `scale * (x, y) + offset`.

Define each projection (e.g., each camera) once and pass it to every observation made with it. Since every observation carries its own projection, a single frame can mix observations from several cameras, and even 3D observations. The example below builds one frame's observations from two cameras:

=== "Rust"

    ```rust
    use std::sync::Arc;
    use nalgebra::Vector2;
    use quickik::observation::{KeypointObservation, PinholeCamera, Projection};

    let left = Arc::new(Projection::from(PinholeCamera::new(fx, fy, cx, cy, pos_l, rot_mat_l)));
    let right = Arc::new(Projection::from(PinholeCamera::new(fx, fy, cx, cy, pos_r, rot_mat_r)));

    let observations = vec![
        // Arguments: joint index, observed 2D position, projection, weight
        KeypointObservation::position_2d(0, Vector2::new(320.0, 240.0), Arc::clone(&left), 1.0),
        KeypointObservation::position_2d(0, Vector2::new(300.0, 250.0), Arc::clone(&right), 1.0),
        ...
    ];
    ```

=== "Python"

    ```python
    left = quickik.PinholeCamera(fx, fy, cx, cy, pos_l, rot_mat_l)
    right = quickik.PinholeCamera(fx, fy, cx, cy, pos_r, rot_mat_r)

    observations = [
        # Arguments: joint index, observed 2D position, projection, weight
        quickik.KeypointObservation.position_2d(0, (320.0, 240.0), left, weight=1.0),
        quickik.KeypointObservation.position_2d(0, (300.0, 250.0), right, weight=1.0),
        ...
    ]
    ```

    `ObservationSequence.from_arrays` also accepts 2D observations as arrays: `projections` (a list of `n_views` projections), `pos_2d` of shape `(n_frames, n_views, n_joints, 2)`, and `weights_2d` of shape `(n_frames, n_views, n_joints)`.

=== "C++"

    ```cpp
    auto left = quickik::Projection::from_pinhole_camera({fx, fy, cx, cy, pos_l, rot_mat_l});
    auto right = quickik::Projection::from_pinhole_camera({fx, fy, cx, cy, pos_r, rot_mat_r});

    auto observations = quickik::KeypointObservationList::create();
    // Arguments: joint index, observed 2D position, projection, weight
    observations->add_position_2d(0, {320.0f, 240.0f}, *left, 1.0f);
    observations->add_position_2d(0, {300.0f, 250.0f}, *right, 1.0f);
    ...
    ```

These observations are then passed to any solver, exactly like 3D ones. See the `from_cameras` and `ortho2d` programs in [`examples/`](https://github.com/NeLy-EPFL/quickik/tree/main/examples) for complete examples.

!!! tip "Weighting 2D observations"
    Residuals of 2D observations are in pixels rather than world units, so they are typically much larger than 3D residuals for the same pose error. To keep the same balance with the priors as for 3D observations, scale their weights down accordingly: roughly by `(distance / focal_length) ** 2` for a pinhole camera at `distance` from the body, or `1 / scale ** 2` for an orthographic view.

!!! note "Absolute height from an orthographic view"
    An `OrthographicViewXY` gives no information about the body's absolute height (Z position), so the root stays at the height of the initial state. Set the initial state accordingly (e.g., via the `initial_state` argument of `SequentialSolver`).

!!! warning "Inverse kinematics from 2D keypoint positions is fundamentally underconstrained"
    Fitting 3D kinematic states from only 2D keypoints is fundamentally a degenerate, underconstrained problem. QuickIK's 2D capability doesn't magically solve that. The user must take the inverse kinematics from 2D poses with a grain of salt and validate it more rigorously.

    !!! tip
        Increasing the weight for the neutral pose prior generally improves the quality of inverse kinematics from 2D data. Better camera angles also make a huge difference.


## 2D vs. 3D fit

In the following video, the blue lines show the result of inverse kinematics based on 3D keypoint positions, shown as gray dots in 3D.

On the floor "X-Y projection" pane, the same observed keypoint positions are projected to 2D. QuickIK attempts another inverse kinematics reconstruction, this time given only these 2D observations. From these reconstructed joint angles, albeit based on 2D data, one can nevertheless recover a 3D pose, shown in green.

Of course, limitations exist: The green fit matches the observations about as well as blue on the X-Y plane (see projections on the floor), but the green keypoints deviate from their ground truth more noticeably in 3D. This comes from a fundamental limitation in data.

<video style="width: 70%" autoplay loop muted controls>
  <source src="https://datasets.epfl.ch/nely-public-share/quickik_assets/docs/example_clip_2d_xyview.mp4" type="video/mp4">
</video>

The figure below shows a comparison of the throughput and error (from ground-truth 3D keypoint positions) of the 2D and 3D inverse kinematics solutions.

![2D vs. 3D solutions](../assets/benchmarks/comparison-2d.svg)
