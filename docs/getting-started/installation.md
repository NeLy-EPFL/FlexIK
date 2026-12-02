# Installation

## Python, from PyPI

```sh
pip install flexik            # NumPy interface
pip install "flexik[torch]"   # also the PyTorch interface (flexik.torch)
```

PyTorch is an optional extra, so if you need a specific build (e.g. for your CUDA version), you can install it yourself first and then use plain `pip install flexik`.

## From local clone

```sh
git clone https://github.com/NeLy-EPFL/FlexIK
```

=== "Rust"

    Reference the clone by path in your `Cargo.toml`:

    ```toml
    [dependencies]
    flexik = { path = "../FlexIK" }
    ```

=== "Python"

    The Python bindings (`python/`) are a [PyO3](https://pyo3.rs)/[maturin](https://www.maturin.rs/) extension module, so they build from source and require a Rust toolchain plus Python >= 3.10.

    ```sh
    cd FlexIK/python
    pip install maturin  # or use uv etc. if you're in a managed virtual env
    maturin develop --release

    # To run unit tests for the Python bindings:
    # Run `pip install pytest` if you don't have it already
    pytest tests/
    ```

    `maturin develop` builds the Rust extension and installs it into your active environment in editable mode, so it rebuilds in place as you change the Rust source. For linting or benchmark plotting rather than the bindings themselves, see `devtools-pyenv/` instead.

=== "C++"

    The C++ bindings (`cpp/`) are generated from the Rust API by [Diplomat](https://github.com/rust-diplomat/diplomat), so they also build from source and require a Rust toolchain, plus CMake (3.21 or newer) and a C++20 compiler.

    ```sh
    cmake -S FlexIK/cpp -B FlexIK/cpp/build -DCMAKE_BUILD_TYPE=Release
    cmake --build FlexIK/cpp/build -j

    # To run unit tests for the C++ bindings:
    ./FlexIK/cpp/build/flexik_cpp_tests
    ```

    To use FlexIK in your own CMake project, add the bindings' directory and link the `flexik` target, then `#include "flexik.hpp"`. Building it runs `cargo build`, which also generates the headers.

    ```cmake
    add_subdirectory(path/to/FlexIK/cpp flexik)
    target_link_libraries(my_app PRIVATE flexik)
    ```

    `examples/cpp/CMakeLists.txt` is a complete example. See the [C++ API reference](../api/cpp/html/index.html) for how the bindings differ from the Rust API.
