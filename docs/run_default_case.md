# Running The Default Case

The default workflow is the Hysing Case 1 rising-bubble simulation.

## Expected Command

```bash
python benchmarks/benchmark_rising_bubble.py
```

The important default parameters are defined near the top of the benchmark
script:

- `h = 0.025`
- `n = 400`
- final time `T = 3.0`
- side-wall condition `freeslip`
- curvature mode `angular` by default; set `CURVATURE_MODE=spline` for the
  spline-curvature comparison run
- Nitsche penalty parameter `alpha = 50`
- area correction enabled
- Navier--Stokes advection velocity for the level-set update via
  `DONAT_ADV_VELOCITY=ns`
- initial mesh generated with Gmsh
- time-step remeshing performed through the local Mmg wrapper

The spline-curvature comparison can be generated with:

```bash
CURVATURE_MODE=spline python benchmarks/benchmark_rising_bubble.py
```

The default angular run writes
`results/benchmark_case1_h0.0250_n400_alpha50.npz` and ParaView output under
`output_risingBubble_default/`. The spline run writes
`results/benchmark_case1_h0.0250_n400_spline_alpha50.npz` and ParaView output
under `output_risingBubble_spline/`, which avoids overwriting the default field
output.

Before running the default case, make sure the local Mmg wrapper has been built:

```bash
cd mmg
make
cd ..
```

For quick smoke tests, temporarily reduce `NUM_STEPS`, `END_TIME`, and the mesh
size constants at the top of `benchmark_rising_bubble.py`.

The benchmark writes ParaView output through `mm.Writer` and benchmark
quantities to a `.npz` file under `results/`. To suppress field output in a
lightweight run, set `FIELD_OUTPUT_INTERVAL` to a value larger than `NUM_STEPS`
or remove/comment the `writer.write(...)` calls in a local copy.

Recommended check sequence:

1. run a very short smoke case,
2. inspect the generated `.npz` result,
3. run the full default case only after the smoke case succeeds.
