# Forward Kinematics of a Franka Emika Panda

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-required-013243.svg)](https://numpy.org/)
[![License](https://img.shields.io/badge/license-academic-lightgrey.svg)](#license)

An educational implementation of the forward kinematics and Jacobian analysis of a **7-degree-of-freedom Franka Emika Panda**. The project compares four independent calculation routes against 3,814 recorded end-effector poses from a pick-and-place dataset.

**Course:** Intelligent Autonomous Robotics - Group A4

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Quick Start](#quick-start)
- [Dataset](#dataset)
- [Running the Analysis](#running-the-analysis)
- [Interactive Visualisation](#interactive-visualisation)
- [Implementation Guide](#implementation-guide)
- [Results](#results)
- [License](#license)

## Features

- Denavit-Hartenberg matrix chain and all intermediate link frames
- Geometric and algebraic forward-kinematics derivations
- Analytical 6 x 7 Jacobian and numerical finite-difference Jacobian
- Joint velocity to end-effector velocity mapping
- Numerical path reconstruction from joint velocities
- Manipulability and condition-number measurements
- Dataset loading, validation, plots and result export
- Interactive, self-contained browser visualisation

## Project Structure

| Path | Description |
| --- | --- |
| `code/franka_model.py` | Panda parameters, DH constants, limits and rotation helpers |
| `code/fk_dh.py` | Modified-DH matrix implementation |
| `code/fk_geometric.py` | Geometric vector implementation |
| `code/fk_algebraic.py` | Scalar algebraic implementation |
| `code/fk_jacobian.py` | Jacobian and numerical integration |
| `code/dataset_analysis.py` | Dataset loading and validation |
| `code/fk_experiments.py` | Accuracy, performance and Jacobian experiments |
| `analysis_walkthrough.ipynb` | Step-by-step Jupyter notebook |
| `franka_interactive.html` | Standalone browser visualisation |
| `report/report.pdf` | Project report |
| `figures/` | Generated figures |
| `results/` | Generated JSON and CSV results |
| `web/` | Interactive-page source files |

## Requirements

- Python **3.10 or newer**
- NumPy
- h5py
- Matplotlib
- Jupyter and ipykernel

The interactive HTML page has no Python dependency and runs directly in a modern browser. Python dependencies are listed in `requirements.txt`.

## Quick Start

### 1. Create a virtual environment

From the project root:

**Windows (PowerShell):**

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name franka-fk --display-name "Python (Franka FK)"
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name franka-fk --display-name "Python (Franka FK)"
```

Confirm the environment is active:

```bash
python --version
python -c "import numpy, h5py, matplotlib; print('Environment ready')"
```

### 2. Download the dataset

The `source_demos.hdf5` file (about 307 MB) is not included in the repository. Download it from:

<https://huggingface.co/datasets/Ekshan267/franka-place-cube-in-box-mimic-dataset>

Place the file in the project root, beside this README:

```text
robotics_fk_project/
|-- source_demos.hdf5
|-- README.md
|-- requirements.txt
|-- code/
`-- analysis_walkthrough.ipynb
```

## Running the Analysis

Run the scripts from the project root:

| Command | Output |
| --- | --- |
| `python code/fk_dh.py` | DH worked example and home-pose frames |
| `python code/fk_geometric.py` | Geometric result and comparison with DH |
| `python code/fk_algebraic.py` | Algebraic result and comparison with DH |
| `python code/fk_jacobian.py` | Analytical and numerical Jacobian comparison |
| `python code/dataset_analysis.py` | Dataset figures and validation tables |
| `python code/fk_experiments.py` | Accuracy, performance and trajectory experiments |
| `python code/build_interactive.py` | Rebuild `franka_interactive.html` |

The route files can be run independently and do not require the HDF5 dataset.

## Jupyter Notebook

Open the already-executed notebook:

```bash
jupyter notebook analysis_walkthrough.ipynb
```

Select the **Python (Franka FK)** kernel if it is not selected automatically. The notebook can be rerun in order after the dataset is installed.

## Interactive Visualisation

Open `franka_interactive.html` directly in a modern browser. It contains the three.js library, styles, application code and dataset extract in one file.

To rebuild it from the source and current dataset:

```bash
python code/build_interactive.py
```

## Implementation Guide

### Shared robot model

`code/franka_model.py` defines the DH table, flange and tool offsets, joint limits and elementary transform helpers. It is the shared source of robot parameters for every route.

### Forward-kinematics routes

- `code/fk_dh.py` - multiplies link transforms to return intermediate frames, end-effector pose and joint positions.
- `code/fk_geometric.py` - constructs link vectors and sums them geometrically.
- `code/fk_algebraic.py` - expresses the kinematics as scalar radial, lateral and vertical terms.
- `code/fk_jacobian.py` - computes analytical and finite-difference Jacobians, velocity relationships and integration-based trajectories.

### Analysis scripts

- `code/dataset_analysis.py` validates all closed-form routes against recorded poses and exports figures and summaries.
- `code/fk_experiments.py` compares route agreement, call cost, Jacobian behaviour and integrated paths.
- `code/viz_style.py` provides the shared plotting and robot-drawing style.

## Results

Generated reports and data are stored in:

- `results/` - JSON summaries and CSV tables
- `figures/` - plots used by the report
- `report/report.pdf` - final written report
- `demo_playback.mp4` - demonstration playback

## License

This repository is an academic course project. Confirm dataset and third-party asset terms before redistribution.
