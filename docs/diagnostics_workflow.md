# Diagnostic Workflow

This note summarizes the diagnostic utilities used for local rising-bubble
analysis.

## Relation to the benchmark runner

The maintained benchmark entry point is

```bash
python benchmarks/benchmark_rising_bubble.py
```

It is kept focused on the reproducible Hysing Case 1 run. Local analysis is run
through separate diagnostic scripts.

To see how the diagnostic functions are called inside a time loop, use

```bash
python diagnostic_runs/run_bottom_diagnostics_case1.py
```

This script mirrors the default Case 1 loop but records local bottom diagnostic
rows at selected times.

The default benchmark script avoids optional audit branches. Additional checks
are kept in `diagnostic_runs/` and `src/diagnostics/`.

## Diagnostic modules

The reusable diagnostic definitions live in `src/diagnostics/`.  The
DOLFINx-level routines are split by diagnostic purpose so that each file answers
one concrete question.

### Interface motion

`interface_motion.py` contains the array-level quantities used to compare the
predicted interface displacement with the actual remeshed interface position.
The key operation is projection of predicted and actual point displacements onto
the old interface normal.

```text
Does the level-set/remeshing step move the interface consistently with the
velocity used for advection?
```

### Field-transfer gradient preservation

The original DOLFINx implementation is in
`transfer_gradient_diagnostics.summarize_bottom_gradient_transfer_row`.  It
samples the old bottom interface, places fixed physical points at prescribed
normal offsets into the outer fluid, and evaluates the before-transfer,
after-transfer, and after-solve velocity-gradient fields at the same points.

`transfer_gradient.py` contains the patch-gradient measures

```text
G_grad_u = mean |grad u|^2
G_eps    = mean |epsilon(u)|^2
G_omega  = mean |omega|^2
```

These quantities were used to compare velocity-gradient content before and
after remeshing/field transfer in a liquid patch near the lower bubble
interface.

```text
Does transfer directly smooth the bottom-wake velocity gradients?
```

### Bottom response

The DOLFINx implementations are in
`bottom_traction.summarize_bottom_traction_row` and
`wake_pressure.summarize_bottom_wake_pressure_row`.  These functions evaluate
pressure, viscous normal stress, total normal stress, normal velocity, and wake
pressure scans directly from `system.sol`.

`bottom_response.py` contains the quantities used to compare bottom deformation
response between the FEM solver and the OpenFOAM comparison:

```text
u_n = u dot n
A(u_n') = max(u_n - mean(u_n)) - min(u_n - mean(u_n))
sigma_nn_rgh = -p_rgh + 2 mu n^T epsilon(u) n
R_response = A(u_n') / A(sigma_nn_rgh)
```

It also provides the center-minus-side contrast used on the bottom interface.

```text
Is the available bottom pressure/stress contrast converted into local
deformation velocity?
```

## Legacy audit code

`benchmark_audits.py` contains larger DOLFINx-dependent routines. New checks are
usually easier to maintain as focused modules or standalone scripts.
