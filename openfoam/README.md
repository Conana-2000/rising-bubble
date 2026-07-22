# OpenFOAM rising bubble diagnostics

This folder contains the OpenFOAM part of the rising-bubble benchmark study. It
is meant to be copied into the main thesis/code repository as a self-contained
OpenFOAM handoff folder.

The case follows Hysing et al. Case 1 and was used as an independent
Volume-of-Fluid (VOF) comparison for the body-fitted finite element solver.
Large generated outputs are intentionally not included.

## Requirements

The case was developed with

```text
OpenFOAM 11
Docker image: openfoam/openfoam11-paraview510
```

Python post-processing scripts use standard packages such as `numpy`,
`pandas`, and `matplotlib`.

## Folder contents

```text
0/                 Initial OpenFOAM fields
constant/          Gravity, phase properties, transport properties
system/            Mesh, numerical schemes, solver control, setFields setup
customSolvers/     Optional custom OpenFOAM solver/library source
scripts/           Post-processing and plotting scripts
reference/         Hysing/MooNMD reference data used by plotting scripts
hysing_reference.py
```

The generated mesh `constant/polyMesh/`, OpenFOAM time directories, logs,
compiled solver products, and large local result folders are excluded.

## Case setup

The default setup is Hysing Case 1:

```text
Domain:                  [0,1] x [0,2]
Initial bubble center:   (0.5, 0.5)
Initial bubble radius:   0.25
rho_water:               1000
rho_air:                 100
nu_water:                1e-2
nu_air:                  1e-2
sigma:                   24.5
gravity:                 (0, -0.98, 0)
mesh:                    160 x 320 x 1
```

The thin third direction is marked as `empty`, so the calculation is
effectively two-dimensional.

## Run the baseline case

The baseline run uses the standard OpenFOAM solver `interFoam`.  In this setup,
`interFoam` provides the main time loop and reads the case dictionaries in
`0/`, `constant/`, and `system/` for the initial fields, material properties,
discretization schemes, and time-stepping controls.

Inside the OpenFOAM container:

```bash
cd openfoam
blockMesh
setFields
interFoam | tee log.interFoam
```

The default time stepping in `system/controlDict` is adaptive:

```text
endTime       3.0
adjustTimeStep yes
maxCo         0.2
maxAlphaCo    0.1
maxDeltaT     1e-3
writeInterval 0.02
```

## First-order and higher-order interface transport

The OpenFOAM interface-order diagnostic is controlled through
`system/fvSchemes`.

Higher-order/baseline VOF transport:

```foam
div(phi,alpha)          Gauss vanLeer;
```

First-order diagnostic VOF transport:

```foam
div(phi,alpha)          Gauss upwind;
```

Only this numerical scheme is changed for the interface-order diagnostic. The
solver, mesh, time stepping, material properties, and geometry are otherwise
kept fixed.

## Optional custom solver

The custom solver/library source is in

```text
customSolvers/incompressibleVoFInterfaceBias/
```

This custom source is included for diagnostic/development continuity.  It is
not required for the baseline run above, which uses the standard `interFoam`
solver.  The files to keep under version control are the source files and
`Make/files`, `Make/options`. Generated folders such as `lnInclude/` and
`Make/linux64GccDPInt32Opt/` should not be committed.

To compile inside the OpenFOAM environment:

```bash
cd customSolvers/incompressibleVoFInterfaceBias
wmake
```

## Post-processing

Useful scripts include

```text
scripts/postprocess_hysing_case1.py
scripts/plot_openfoam_interface_order_vertical.py
scripts/plot_sigma0_fem_openfoam_comparison.py
scripts/openfoam_bottom_wake_pressure_scan.py
scripts/openfoam_bottom_traction_audit.py
```

Some plotting scripts expect generated results in local ignored folders such as
`result/`. Recreate those outputs locally or transfer large results separately.

## Notes

This folder stores the reproducible OpenFOAM case and analysis scripts, not the
full generated data archive. To keep the main repository lightweight, large
result folders and ParaView exports should be shared outside git if exact
output data are required.
