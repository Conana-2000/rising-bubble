# Diagnostics

This folder collects the diagnostic routines that were used while checking the
rising-bubble simulation. They are not required for a normal benchmark run.
Use them when you want to inspect how the interface moves, how fields are
transferred after remeshing, or how the bottom wake responds locally.

The usual benchmark entry point is still:

```bash
python benchmarks/benchmark_rising_bubble.py
```

For a runnable diagnostic example, see:

```bash
python diagnostic_runs/run_bottom_diagnostics_case1.py
```

## Module Overview

### Interface sampling

`interface_sampling.py`

Helpers for extracting interface polygons and selecting points on the lower
part of the bubble. Several bottom diagnostics use this file to make sure that
they sample the same part of the interface.

### Interface motion

`interface_motion.py`

Array-level checks for comparing a predicted normal displacement with the
actual interface displacement after the update/remeshing step. This is useful
for checking whether the interface follows the velocity field used in the
level-set update.

### Bottom field traces

`bottom_field.py`

Evaluates quantities along the bottom interface, such as normal velocity,
pressure-related values, vorticity, and strain-rate measures.

### Transfer-gradient checks

`transfer_gradient.py`

Small NumPy helpers for computing patch-averaged gradient measures such as
`G_grad_u`, `G_eps`, and `G_omega`.

`transfer_gradient_diagnostics.py`

DOLFINx-level routines that evaluate these measures before transfer, after
transfer, and after the next solve. The sampling points are placed in the
liquid near the lower bubble interface at fixed offsets such as `0.5h`, `1h`,
and `2h`.

### Bottom traction and response

`bottom_traction.py`

Evaluates the bottom normal-stress diagnostics used in the later analysis:
pressure contribution, viscous normal contribution, total
`sigma_nn_rgh`, raw stress jumps, and response ratios.

`bottom_response.py`

NumPy helpers for center/side contrasts and response-ratio calculations once
the sampled arrays have already been extracted.

### Wake pressure

`wake_pressure.py`

Samples pressure-like quantities on horizontal lines below the bubble. This was
used to compare the pressure structure in the lower wake with corresponding
OpenFOAM data.

### Shared utilities

`diagnostic_utils.py`

Shared projection, evaluation, phase-combination, and aggregation helpers.

### Optional benchmark audits

`benchmark_audits.py` and `audit_flags.py`

Older audit hooks that can be enabled from a benchmark script through
environment variables. These are heavier than the focused diagnostic runner and
are kept mainly for reproducibility.

Common flags include:

```text
KIN_AUDIT=1
TRANSFER_AUDIT=1
TRANSFER_IDENTITY_AUDIT=1
TRANSFER_MY_DECOMP=1
REMAP_ONLY_AUDIT=1
TRANSFER_VERBOSE=1
WRITE_LEVELSET_DIAG=1
```

## Notes

- Most files here are helpers, not standalone scripts.
- DOLFINx-dependent functions expect a constructed `RisingBubble` system and
  the corresponding phase-wise solution fields.
- The lightweight modules operate on NumPy arrays and can also be used for
  post-processing data exported from other solvers.
- Diagnostic output is usually stored in `.npz` files under `results/`.
