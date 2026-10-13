# 09 — A data-driven run (configured by the JSON alone)

**Teaches:** the pattern that makes "adding a free energy is only adding a JSON"
pay off — a driver that resolves the model by name, and takes the grid **and the
initial condition** from the declaration. It is the skeleton the shipped CLI
(`src/cli/main.cxx`) uses.

## The physics

Whatever the JSON declares. The example ships with two demonstrations:

* `free_energies/kks_two_phase.json` — the grand-potential (KKS/Plapp) model of
  example 03, with a **declared** `initial_condition` block
  ($\phi = 0.5 + \text{noise}$, $c = 0.75$ uniform — the common-tangent
  composition for *that* model's parameters);
* `free_energies/spinodal_ch.json` — the Cahn–Hilliard model of example 01,
  which declares no initial condition, so the generic noise fallback applies.

## The three things that are data-driven

1. **the model, by name, through the generated registry.**
   `alouette::generated::make_model(name)` is regenerated from
   `free_energies/*.json` at build time, so a new declaration is selectable
   *because it exists* — the old hand-written registry had drifted, and five of
   nine declarations were unreachable from the command line. An unknown name
   prints the available list.
2. **the grid**, from the spec's `grid` object (`Nx`, `Ny`, `Lx`, `Ly`; defaults
   `64×64` on `2π × 2π`).
3. **the initial condition**, from the spec's per-field block:

   ```json
   "initial_condition": {
     "phi": {"kind": "noise",   "mean": 0.5, "amplitude": 0.05},
     "c":   {"kind": "uniform", "value": 0.75}
   }
   ```

   with a field that has no entry falling back to noise around 0.

### Why the initial condition is in the declaration

The generic fallback fills every field with noise around 0. For a
grand-potential model whose physical composition is 0.75, starting at
$c \approx 0$ **runs, converges and simulates nothing**. The initial condition is
physics, so it belongs with the physics — see example 03's two-phase window.

## Run it

```bash
./build/examples/data_driven_run <model.json> [steps] [dt]
# from the repository root:

./build/examples/data_driven_run free_energies/kks_two_phase.json 500
./build/examples/data_driven_run free_energies/spinodal_ch.json 500 0.05
paraview out_kks_two_phase/kks_two_phase.pvd
```

Measured (200 steps each):

```
  kks_two_phase:  F 32.619 -> 10.857     (frames carry u0, u1 and the derived mu)
  spinodal_ch:    F 15.239 ->  6.277
```

The output directory is `out_<name>`, derived from the declaration; the frame
arrays are `u0..un` plus every derived name the model provides (`mu`, `c`, `T`,
`alpha` are probed, and only the ones the model answers to are registered — a
name it does not provide is skipped here, so it never becomes an empty array).

## Python mirror

`data_driven_run.py` is the same declaration-driven run through the binding:

```bash
source /tmp/alouette_env.sh          # the spack-env Python (see AGENTS.md)
export PYTHONPATH=$PWD/build/python
OMP_NUM_THREADS=1 python examples/09_data_driven_run/data_driven_run.py 500
OMP_NUM_THREADS=1 python examples/09_data_driven_run/data_driven_run.py \
    500 free_energies/spinodal_ch.json
paraview out_kks_two_phase/kks_two_phase.pvd
```

Same JSON, same three data-driven things (model by name, grid from the `grid`
block, IC from `initial_condition`), same output layout (`out_<name>`,
`u0..un` plus derived). **Needs the spack-env Python** (source the env, then
export `PYTHONPATH=$PWD/build/python`).

What differs, and why — stated rather than hidden:

* **argument order.** The mirrors keep one convention, `argv[1] = steps`
  (default 500, the C++ default), so this script is
  `data_driven_run.py [steps] [model.json]`, and `dt` is fixed at the C++
  default 0.05;
* **the mechanism.** The C++ example is compiled against the registry header
  and calls `make_model(name)`. Python has no compiled-in driver: the script
  reads the SAME JSON with `json`, takes `name` from it and calls
  `alouette.Model(name)`, which resolves through the same generated registry
  and refuses an unknown name the same way (listing the available models);
  the grid and IC are then set directly from the spec's values;
* **the IC kind evaluation.** `noise` is `mean + amplitude * U[-1, 1)` from a
  seeded numpy generator on the GLOBAL grid (the C++ helper hashes the global
  index over each rank's slab); the values are not bit-identical, the
  np-independence is the same;
* **the derived probe.** `Model::derived_field` returns `bool` in C++ and
  raises `ValueError` in Python, so the probe is a `try/except`; a name the
  model does not provide is still skipped, never registered as an empty array.

Measured (`... data_driven_run.py 200`, mirroring the pair above):

```
  kks_two_phase:  F 33.214 -> 10.857     (frames carry u0, u1 and the derived mu)
  spinodal_ch:    F 15.388 ->  6.279
```

The KKS run settles on the same equilibrium value as the C++ one (the
two-phase window is physics); the noise-fed `F` values differ at the seed
level.

## Adapt it

* **Your own driver** — copy this file: it is the same seven-step skeleton as
  examples 01–08 with steps 1, 2 and 4 made data-driven.
* **A new model to run** — declare it (`examples/10_new_free_energy/`) and it is
  immediately selectable here by name, with no recompilation of the driver.
* **CLI parity** — `--restart`, `--checkpoint-every` and the derived-field probes
  in `src/cli/main.cxx` are the production version of these same choices.

## Go deeper

* `tools/codegen_registry.py` — the generated registry, and the drift it exists
  to prevent.
* `tests/test_io_derived_field.cxx` — the gated check that a frame's derived
  array matches the frame's state (a stale `mu` was a real bug class here).
* `scripts/check_initial_condition.sh` — the gate on the declaration schema.
