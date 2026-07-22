# Diagnostic Runs

This folder contains runnable examples for the diagnostic routines in
`src/diagnostics/`. These scripts are separate from the default benchmark
runner because they collect extra local data and are slower than a normal
simulation.

The standard benchmark should be run with:

```bash
python benchmarks/benchmark_rising_bubble.py
```

## Bottom Diagnostics

```bash
python diagnostic_runs/run_bottom_diagnostics_case1.py
```

This script follows the Hysing Case 1 setup and records local data near the
bottom of the bubble at selected times. It calls:

- `bottom_field.summarize_bottom_field_row`
- `transfer_gradient_diagnostics.summarize_bottom_gradient_transfer_row`
- `bottom_traction.summarize_bottom_traction_row`
- `wake_pressure.summarize_bottom_wake_pressure_row`

The default output file is:

```text
results/bottom_diagnostics_case1_h0.025_n400.npz
```

The saved arrays contain dictionaries. Some entries include sampled curves or
pointwise arrays, so the `.npz` file is meant for Python post-processing rather
than direct tabular loading.
