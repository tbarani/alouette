# Example 17: Composable equations (closed and driven Cahn–Hilliard)

This example demonstrates building and solving both a closed Cahn–Hilliard
equation and a driven Cahn–Hilliard equation with a state-dependent production
term directly from the composable C++ equation API — without writing a custom
`Model` subclass or editing any recipe:

- `EquationSystem`, `BulkEnergyLaw` (`doubleWellSymmetric`)
- `cahnHilliard(...)` expanded into biharmonic dissipation and a scaled
  Laplacian bulk-derivative group (`-M |k|^2`)
- Adding `reaction("rate * (T - c)")` to the returned `Equation`, which stays
  in its own identity multiplier group (`1`) instead of being differentiated by
  `M lap(...)`
- `assembleSpectral(...)` feeding the standard `StabilizedSemiImplicit` solver
- Changing the frozen input field `T` between steps

## Run

```bash
./build-equations/examples/composable_equations
OMP_NUM_THREADS=1 mpirun -np 2 ./build-equations/examples/composable_equations
```

## Compare the three frontends

`equation_frontends.cxx` constructs two systems directly. `equation_frontends.py`
passes the inner `model.equationSystem` object from each JSON file to the C++
converter. `alouette run` reads the whole file, including the grid, initial
conditions, time loop and output settings. From the repository root:

```bash
source ./envAlouette.sh build
ex=examples/17_composable_equations
build/examples/equation_frontends > comparison.json
python3 "$ex/equation_frontends.py"
build/src/alouette run "$ex/heat.json" --out out_heat
build/src/alouette run "$ex/driven.json" --dry-run
build/src/alouette run "$ex/driven.json" --out out_driven
ctest --test-dir build -R '^eq.frontend_parity$' --output-on-failure
```

The comparison uses one rank and a 16 × 16 periodic grid. Heat diffusion
preserves the mean of `u` (0.2) while damping its cosine mode. The driven
case holds `T` at 0.8. Only the local reaction changes the mean of `c`:
after step `n` it is `0.8 - 0.6 (1 - 0.01 × 0.02)ⁿ`. Applying the CH
Laplacian to that reaction by mistake would leave the mean unchanged.
The comparison checks the full normalized physics definition and every field
at initialization and after each of four steps. The CLI writes these five
frames because both examples request `outputs.vti.initial` and `every: 1`.

To change the rate without modifying the input, append
`--set problems.0.model.equationSystem.parameters.rate=0.04` to the driven
command. The two other frontends still use the original rate.
