# cuTrack

cuTrack is a GPU-native particle tracking toolkit inspired by the excellent [`trackpy`](https://soft-matter.github.io/trackpy/v0.6.1/). The project is designed around RAPIDS and CuPy primitives so that feature finding and linking scale to modern NVIDIA GPUs.

## Project Layout

The repository follows a standard Python package structure using the `src/` layout:

```
.
├── pyproject.toml          # Project metadata and dependency management
├── README.md               # Project overview and usage notes
├── examples/               # Jupyter notebooks demonstrating workflows
├── src/
│   └── cutrack/            # Package source code
│       ├── __init__.py
│       ├── locate.py       # GPU-based feature finding utilities
│       └── link.py         # Trajectory linking algorithms
└── tests/                  # Automated test suite (pytest)
```

* `src/cutrack/` contains the library implementation.
* `tests/` houses unit tests that validate the GPU feature-finding and linking routines.
* `examples/` provides notebooks illustrating end-to-end workflows, including particle generation, localization, and trajectory analysis.

## Development Environment

Create an isolated environment (for example with `conda` or `venv`) and install the project in editable mode:

```bash
pip install -e .[dev]
```

This installs the runtime dependencies (`cupy-cuda12x`, `cudf-cu12`, `cucim`, `numba`, and `scikit-image`) along with development tools (`pytest`, `jupyter`).

## GPU Installation & Test Drive

Follow these steps to set up cuTrack on a machine with an NVIDIA GPU and verify that everything is working:

1. **Install CUDA and RAPIDS prerequisites**
   - Install the latest NVIDIA driver that matches your GPU.
   - Install [CUDA 12](https://developer.nvidia.com/cuda-downloads) (cuTrack targets the CUDA 12 family through the `-cu12` wheels).
   - Install [conda](https://docs.conda.io/en/latest/miniconda.html) (Miniconda or Anaconda) if you do not already have it.

2. **Create an isolated conda environment**
   ```bash
   conda create -n cutrack python=3.10 -y
   conda activate cutrack
   ```

3. **Install cuTrack and its GPU dependencies**
   ```bash
   pip install -e .[dev]
   ```
   The `[dev]` extra installs CuPy, cuDF, cuCIM, Numba, scikit-image, pytest, and Jupyter. The RAPIDS wheels are large; allow a few minutes for the download to complete.

4. **Run the automated GPU test**
   ```bash
   pytest tests/test_locate.py -vv
   ```
   This command generates synthetic 3D image data, runs the GPU localization pipeline, and asserts subpixel accuracy on the detected peaks.

5. **(Optional) Launch the example notebook**
   ```bash
   jupyter notebook examples/brownian_tracking.ipynb
   ```
   Inside the notebook, execute the cells to simulate Brownian motion, localize particles with `cutrack.locate`, link trajectories with `cutrack.link`, and visualise the paths with Matplotlib.

## Running the Tests

```bash
pytest
```

The test suite generates synthetic data on the fly and verifies that the GPU-accelerated localization pipeline recovers ground-truth particle positions.
