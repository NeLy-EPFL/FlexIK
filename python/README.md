# FlexIK

FlexIK is a fast and flexible inverse kinematics library. It fits a kinematic model of a human, animal or robot to keypoints tracked by motion capture or pose estimation (in 3D, or in 2D from one or more cameras), giving you the model's joint angles and body position and orientation. This package provides Python bindings to FlexIK's Rust core, including a PyTorch interface for differentiating through the solve.

```sh
pip install flexik          # NumPy interface
pip install "flexik[torch]" # also the PyTorch interface
```

See the [documentation](https://nely-epfl.github.io/flexik/) for usage and the [GitHub repository](https://github.com/NeLy-EPFL/flexik) for the source.
