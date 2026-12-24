# 08: Three-dimensional runs

**Teaches:** 3D is the general case; `host(i, j, k)`; the 2D-accessor trap; and
running 3D on the composable `FieldState` + `NoiseCoefficient` +
`SpectralEvolutionProblem` + `VtiPostProcessing` workflow.

## The physics

The same binary Cahn–Hilliard spinodal as example 01, on a genuine 3D box:
`48³` cells over `[0, 24)³`, so $\mathrm{d}x = 0.5$ resolves both the spinodal
wavelength ($\pi \approx 3.14$) and the interface.

$$\frac{\partial \phi}{\partial t} = M \nabla^2\!\left(\phi^3-\phi\right),
\qquad
f(\phi) = \tfrac14(\phi^2-1)^2,\quad \kappa = 0.125,\ M = 1 .$$

## What is actually different in 3D

Very little, and that is the design: one `FieldState`, one `Coefficient`
hierarchy, one `SpectralEvolutionProblem`, and one `VtiPostProcessing` serve
both dimensionalities.

| | 2D | 3D |
|---|---|---|
| grid | `SpectralGrid2D(Nx, Ny, Lx, Ly)` | `SpectralGrid2D(Nx, Ny, Nz, Lx, Ly, Lz)` |
| element access | `host(i, j)` | `host(i, j, k)`, **and only this** |
| analytic inclusion IC | `TanhCircleCoefficient` | `TanhSphereCoefficient` |
| frame | one `.vti` plane | one `.vti` volume |
| rank ceiling (`np`, r2c) | `min(Ny, Nx/2+1)` | `min(Ny·Nz, (Nx/2+1)·Nz, (Nx/2+1)·Ny)` |

The model does not change at all: it only ever sees `ksq()` at this rank's
global modes, and for $N_z = 1$ the $k_z$ term is identically zero.

### The trap this example triggers on purpose

`host(i, j)` is the 2D accessor and it is **guarded**: on a field with
$N_z > 1$ it **throws** rather than silently addressing the $k = 0$ plane. The
example calls `state.current("phi").host(0, 0)` once, catches the
`std::logic_error`, and prints it:

```
  host(i,j) on a 3D field refuses, as documented: Field::host(i, j): this field has Nz=48, so the 2-argument form would silently address the k = 0 plane. Use host(i, j, k) instead.
```

## Run it

```bash
./build/examples/three_dimensional [out_dir] [steps]
# defaults: out_3d, 400 steps of dt = 0.05
paraview out_3d/three_dimensional.pvd
```

Measured (`... out_3d 80`):

```
  F(0) = 3478.619819  ->  F(80) = 2872.747481  (decreased)
  wrote 2 frames + out_3d/three_dimensional.pvd
```

In parallel: `mpirun -np 4` takes the single-axis `z` split (`np <= Nz = 48`)
and writes a 3D `.pvti` mosaic.

## Python mirror

[`three_dimensional.py`](three_dimensional.py) runs inside
`with alouette.session():` (with all live handles inside `_run_body` so they
die before `finalize()`), using `FieldState.periodic`, `NoiseCoefficient`,
`SpectralEvolutionProblem`, and `VtiPostProcessing`:

```bash
source ./envAlouette.sh build
OMP_NUM_THREADS=1 python examples/08_three_dimensional/three_dimensional.py 400
paraview out_3d/three_dimensional.pvd

# in parallel (z-split, 3D .pvti mosaic)
OMP_NUM_THREADS=1 mpirun -x OMP_NUM_THREADS=1 -np 4 \
    python examples/08_three_dimensional/three_dimensional.py 400
```

Because both C++ and Python use `NoiseCoefficient(0.0, 0.05, 48)`, both start
from the **exact same** 3D global-index hash field and agree to all printed
digits across `np = 1` and `np = 4`. In Python snapshots are always 3-shaped
`(Nz, Ny, Nx)`, so the `host(i, j)`-on-3D trap is designed out:

Measured (`... three_dimensional.py 80`):

```
  np=1: field snapshot shape = (48, 48, 48), F(0) = 3478.619819 -> F(80) = 2872.747481 (decreased)
  np=4: field snapshot shape = (12, 48, 48), F(0) = 3478.619819 -> F(80) = 2872.747481 (decreased)
```

## Adapt it

* **Spherical inclusion IC**: replace `NoiseCoefficient` with
  `TanhSphereCoefficient(0.5 * L, 0.5 * L, 0.5 * L, radius, width, 1.0, -1.0)`
  in C++ or Python.
* **Interface resolution**: keep at least ~3 cells across $\sqrt{2\kappa/W}$,
  and remember that the spectral grid pays for resolution on all three axes.

## Go deeper

* `tests/test_m2_3d.cxx`, `tests/test_m2_3d_ac.cxx`, the checked 3D CH/AC runs.
* `tests/test_io_output_3d.cxx`, the 3D writer at `np = 1` and `np = 4`.
* `tests/test_field_contract.cxx`, the `host(i,j)`-on-3D refusal, pinned.
