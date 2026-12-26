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
