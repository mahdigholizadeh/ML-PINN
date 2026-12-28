# ML-PINN

Physics-informed neural network (PINN) examples implemented in PyTorch for solving a one-dimensional heat equation and a damped harmonic oscillator.

## Table of Contents

- [Overview](#overview)
- [Examples](#examples)
- [Architecture](#architecture)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
- [Training Details](#training-details)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [License](#license)

## Overview

ML-PINN provides small, standalone research and learning examples that train neural networks by minimizing the residual of a differential equation together with initial and boundary condition losses. The scripts use PyTorch automatic differentiation to compute derivatives required by each governing equation.

The repository contains implementations for:

- A one-dimensional heat equation with initial and Dirichlet boundary conditions.
- A second-order damped harmonic oscillator with initial displacement and velocity conditions.

## Examples

| Script | Problem | Configuration |
|---|---|---|
| [`heat_equation_1d_pinn.py`](./heat_equation_1d_pinn.py) | Heat equation `u_t = u_xx` on `x in [0, 1]` | 20-neuron, 4-hidden-layer network; 5,000 epochs |
| [`damped_oscillator_pinn.py`](./damped_oscillator_pinn.py) | Damped harmonic oscillator on `t in [0, 10]` | 20-neuron, 3-hidden-layer network; 5,000 epochs |
| [`damped_oscillator_pinn_extended.py`](./damped_oscillator_pinn_extended.py) | Damped harmonic oscillator on `t in [0, 10]` | 40-neuron, 3-hidden-layer network; 10,000 epochs; 4,000 collocation points |
| [`damped_oscillator_pinn_gpu.py`](./damped_oscillator_pinn_gpu.py) | Damped harmonic oscillator on `t in [0, 10]` | Automatic CUDA selection; 20-neuron, 3-hidden-layer network |

The oscillator scripts solve:

```text
d²y/dt² + dy/dt + 9.25y = 0
y(0) = 2
dy/dt(0) = 8
```

with the exact solution:

```text
y(t) = exp(-0.5t) * (2 cos(3t) + 3 sin(3t))
```

## Architecture

Each script follows the same general process:

```mermaid
flowchart LR
    A[Generate domain points] --> B[Neural network]
    B --> C[Automatic differentiation]
    C --> D[Equation residual]
    C --> E[Initial condition loss]
    C --> F[Boundary condition loss]
    D --> G[Weighted total loss]
    E --> G
    F --> G
    G --> H[Adam optimization]
    H --> B
```

The heat equation script computes `u_t` and `u_xx` with PyTorch autograd, while the oscillator scripts compute `dy/dt` and `d²y/dt²`. The boundary-condition terms in the heat equation example enforce `u(0, t) = 0` and `u(1, t) = 0`.

## Technology Stack

| Category | Technology | Purpose |
|---|---|---|
| Language | Python | Script implementation |
| Machine learning | PyTorch | Neural networks and automatic differentiation |
| Scientific computing | NumPy | Exact solutions and numerical error calculations |
| Visualization | Matplotlib | Loss and solution plots |

No dependency manifest or Python version constraint is currently provided by the repository.

## Repository Structure

```text
ML-PINN/
├── heat_equation_1d_pinn.py
├── damped_oscillator_pinn.py
├── damped_oscillator_pinn_extended.py
├── damped_oscillator_pinn_gpu.py
├── LICENSE
├── .gitignore
└── README.md
```

## Prerequisites

- Python 3
- PyTorch
- NumPy
- Matplotlib
- Optional: CUDA-capable GPU for the GPU-oriented script

## Installation

Clone the repository and install the required Python packages:

```bash
git clone https://github.com/mahdigholizadeh/ML-PINN.git
cd ML-PINN
python -m pip install torch numpy matplotlib
```

The GPU script will automatically fall back to the CPU when CUDA is unavailable.

## Usage

Run an example from the repository root:

```bash
python heat_equation_1d_pinn.py
```

For the oscillator:

```bash
python damped_oscillator_pinn.py
```

To run the larger oscillator experiment:

```bash
python damped_oscillator_pinn_extended.py
```

To run the CUDA-aware oscillator experiment:

```bash
python damped_oscillator_pinn_gpu.py
```

The scripts print the training epoch and loss while training. After training, they display Matplotlib figures for the loss history and, for the oscillator examples, a comparison with the exact solution.

## Training Details

The oscillator scripts use:

- Adam optimizer with learning rate `1e-3`
- PyTorch hyperbolic tangent activations
- Step learning-rate decay by `0.7` every `2,000` epochs
- Mean squared equation residual loss
- Mean squared initial-condition losses
- Periodic resampling of collocation points

The heat equation script uses random interior points, initial-condition points, and boundary points to minimize the heat equation residual and condition losses.

Training behavior and runtime depend on the selected script, CPU or GPU hardware, and PyTorch configuration.

## Testing

The repository does not currently contain an automated test suite or test configuration.

No build or test command has been defined in the repository.

## Troubleshooting

### Matplotlib window does not appear

In a headless environment, use a Matplotlib backend that supports your execution mode, or run the scripts in an environment with graphical display support.

### CUDA is unavailable

Confirm that the installed PyTorch build includes CUDA support and that compatible NVIDIA drivers are available. The GPU-oriented script prints a CPU fallback message when CUDA is unavailable.

### Training is slow

Use `damped_oscillator_pinn_gpu.py` on a CUDA-enabled system, or reduce the number of epochs and collocation points in a standalone copy of the script.

## Contributing

Contributions can use the following workflow:

```bash
git checkout -b descriptive-change-name
# Make changes
git add .
git commit -m "Describe the change"
git push origin descriptive-change-name
```

Open a pull request on GitHub for review.

## License

This project is licensed under the [MIT License](./LICENSE).