# Rising Bubble FEM Solver

This repository contains a body-fitted finite element implementation for the
two-dimensional rising bubble benchmark. The code was developed for the Hysing
Case 1 benchmark and includes the main solver, basic verification tests,
post-processing utilities, and selected diagnostic routines used to investigate
the moving-interface pipeline.

## Overview

The code is based on FEniCSx/DOLFINx and uses phase-wise Taylor--Hood finite
element spaces for the two incompressible fluids. The interface is represented
by a fitted mesh and is updated with a level-set based reconstruction and
remeshing step. The two fluid subproblems are coupled weakly at the interface
with Nitsche terms.

The main benchmark script is

```bash
benchmarks/benchmark_rising_bubble.py
```

Running this script generates ParaView-readable `.pvd/.vtu` output and stores
the integrated benchmark quantities in a `.npz` file. The default configuration
corresponds to Hysing Case 1 with

- final time `T = 3`,
- `NUM_STEPS = 400`,
- uniform mesh target size `h = 0.025`,
- Nitsche penalty parameter `alpha = 50`,
- angular curvature reconstruction,
- geometric area correction enabled.

The initial body-fitted mesh is generated with Gmsh. During the time-stepping
simulation, the updated level-set field is remeshed with the two-dimensional
Mmg wrapper provided in `mmg/`.

## Installation

The code should be run inside a Python environment with FEniCSx/DOLFINx,
PETSc, Gmsh, and Mmg available. A typical setup is an official DOLFINx
environment or container with the remaining Python dependencies installed from
`requirements.txt`.

The repository was last checked with the following package versions:

```text
dolfinx  0.10.0.post2
basix    0.10.0
ufl      2025.2.0.post0
petsc4py 3.24.0
mpi4py   4.1.1
gmsh     4.14.0
numpy    2.2.6
scipy    1.16.3
```

```bash
python -m pip install -r requirements.txt
```

The requirements file lists the Python packages used by the scripts. Depending
on the FEniCSx installation method, packages such as `dolfinx`, `petsc4py`,
`mpi4py`, `basix`, and `ufl` may already be provided by the environment.

The default benchmark uses the local Mmg C wrapper. After installing the Mmg
shared libraries, build the wrapper once from the repository root:

```bash
cd mmg
make
cd ..
```

This creates `mmg/libmmg2d_interface.so`, which is loaded by
`src/moving_mesh.py` during the remeshing step.

## Running the Benchmark

From the repository root, run

```bash
python benchmarks/benchmark_rising_bubble.py
```

The default run writes field output to

```text
output_risingBubble_default/risingBubble.pvd
```

and stores the integrated benchmark quantities in

```text
results/benchmark_case1_h0.0250_n400_alpha50.npz
```

The `.pvd` file can be opened directly in ParaView to inspect the time series.
The output interval is controlled inside the benchmark script by
`FIELD_OUTPUT_INTERVAL`.

### Spline Curvature Variant

The benchmark uses the angular curvature reconstruction by default. To run the
spline-based curvature variant while keeping the remaining settings unchanged,
use

```bash
CURVATURE_MODE=spline python benchmarks/benchmark_rising_bubble.py
```

This writes to `output_risingBubble_spline/` and saves the corresponding
benchmark quantities with `_spline` in the result-file name.

## Verification Tests

The basic component verification scripts are located in `verification/`.

```bash
python verification/verify_single_phase_poiseuille.py
python verification/verify_single_phase_mms.py
python verification/verify_split_domain_mms.py
python verification/verify_two_layer_couette.py
```

These tests check the bulk Navier--Stokes discretization, static split-domain
Nitsche coupling, and viscous traction transfer across a viscosity jump. A
small report helper is also provided:

```bash
python verification/make_static_verification_report.py
```

## Post-Processing

Reference data for Hysing Case 1 is stored in `reference/`. The plotting
utilities in `postprocessing/` load the saved `.npz` files and generate the
three-panel benchmark figures used for rise velocity, center of mass, and
circularity.

```bash
python postprocessing/plot_three_panel_figures.py
```

The script expects the relevant `.npz` result files to exist in `results/`.

## Diagnostic Runs

The folder `src/diagnostics/` contains reusable diagnostic functions for local
interface-motion checks, field-transfer checks, and bottom-response analysis.
Example runners are placed in `diagnostic_runs/`.

```bash
python diagnostic_runs/run_bottom_diagnostics_case1.py
```

These diagnostics are not part of the minimal benchmark workflow. They are
included to document how the moving-interface and transfer behavior was checked
during the thesis work.

## Repository Layout

```text
benchmarks/        Main benchmark runner.
diagnostic_runs/   Example diagnostic entry points.
docs/              Short workflow notes.
postprocessing/    Plotting scripts and reference-data loaders.
reference/         Selected Hysing reference data.
scripts/           Benchmark-quantity helper routines.
src/               Solver, mesh, curvature, and diagnostic modules.
verification/      Static and component-level verification tests.
```

Generated output folders, figures, log files, Python caches, and local result
archives are ignored by git.

## Notes and Troubleshooting

- Run the prepared scripts as serial Python programs unless the parallel setup
  has been checked explicitly.
- Field output can produce many `.vtu` files. Increase
  `FIELD_OUTPUT_INTERVAL` if only sparse ParaView output is needed.
- If a DOLFINx/UFL form compilation is interrupted and the JIT cache becomes
  inconsistent, remove the local FEniCS cache and rerun the script.
- The file `benchmarks/hysing_case1_default.py` is a local legacy runner and is
  ignored by git. The maintained benchmark entry point is
  `benchmarks/benchmark_rising_bubble.py`.

## License

This project is distributed under the GNU General Public License v3.0. See
`LICENSE` for details.
