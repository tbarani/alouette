# W06: mixed-boundary pore initialization

The local slice separates initialization from time integration. `analytic`
remains the default, with the same tanh pore, linear temperature, equilibrium
potential, reconstructed concentration and initial histories. The existing
`--prepare-heat 1` option remains a joint-test6 demonstration: solve steady
heat at fixed phase without latent heat, update equilibrium potential and
reconstruct concentration. Retain the analytic temperature as the temperature
history and the updated potential as the potential history. Neither path
advances time, performs phase iterations, constrains volume, or rescales the pore.

`test5-precalc` is an explicit refusal until W01 provides a frozen reference
fixture and the executed stopping rule, state and histories. The audited raw
tolerance parameters are insufficient to determine whether phase preparation
iterates. Do not substitute a large transient step or claim the heat-only
demonstration reproduces the reference.

The CLI writes `initialization.json` with the resolved stages, phase-iteration
count, and (when heat is solved) solver residual, iterations and reservoir
fluxes. `--initialization-frames 1` additionally writes named time-zero frames
and measures thresholded area, diffuse centroid and equilibrium-potential
departure at each executed stage. The fixed-phase heat leg emits `analytic_ic`,
`after_steady_heat` (before updating potential), and `after_potential_update`.
No `after_phase_prepare` frame or phase residual is fabricated. Contour
metrics belong to W07. Restarts read accepted fields and histories from the
checkpoint, do not run initialization, and report that provenance explicitly.

To inspect the local demonstration without advancing:

```bash
build/src/alouette boundary_pore_run --scheme joint-test6 --steps 0 \
  --prepare-heat 1 --initialization analytic --initialization-frames 1 \
  --out out_boundary_initialization
```

`bc.initialization_local` checks the stage order, identical phase values at
every stage, equilibrium-potential update, checkpoint continuation against
an uninterrupted run, and refusal of unavailable reference preparation.
