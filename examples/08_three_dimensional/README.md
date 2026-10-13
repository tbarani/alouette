# 08 — Three-dimensional runs

**Teaches:** 3D is the general case; `host(i, j, k)`; and the 2D-accessor trap
that used to return a wrong answer.

## The physics

The same binary Cahn–Hilliard spinodal as example 01, on a genuine 3D box:
`48³` cells over `[0, 24)³`, so $\mathrm{d}x = 0.5$ resolves both the spinodal
wavelength ($\pi \approx 3.14$) and the interface.

$$\frac{\partial \phi}{\partial t} = M \nabla^2\!\left(\phi^3-\phi\right),
\qquad
f(\phi) = \tfrac14(\phi^2-1)^2,\quad \kappa = 0.125,\ M = 1 .$$

## What is actually different in 3D

Very little, and that is the design: one integrator, one code generator and one
FFT layer serve both dimensionalities.

| | 2D | 3D |
|---|---|---|
| grid | `SpectralGrid2D(Nx, Ny, Lx, Ly)` | `SpectralGrid2D(Nx, Ny, Nz, Lx, Ly, Lz)` |
| element access | `host(i, j)` | `host(i, j, k)` — **and only this** |
| frame | one `.vti` plane | one `.vti` volume |
| rank ceiling (`np`) | `min(Nx, Ny)` | `min(Ny·Nz, Nx·Nz, Nx·Ny)` |

The model does not change at all: it only ever sees `ksq()` at this rank's
global modes, and for $N_z = 1$ the $k_z$ term is identically zero.

### The trap this example triggers on purpose

`host(i, j)` is the 2D accessor and it is **guarded**: on a field with
$N_z > 1$ it **throws** rather than silently addressing the $k = 0$ plane.
Silently returning the wrong number was the old behaviour, and it survived
because an `assert` is compiled out in the Release build that is actually
tested. The example calls it once, catches the refusal, and prints it, so the
failure mode is recognisable in your own code:

```
  host(i,j) on a 3D field refuses, as documented: ...
```

## Run it

```bash
./build/examples/three_dimensional [out_dir] [steps]
# defaults: out_3d, 400 steps of dt = 0.05
paraview out_3d/three_dimensional.pvd
```

Measured (`... out_3d 80`):

```
  F(0) = 3478.639   ->   F(80) = 2882.036   (decreased)
  wrote 2 frames + out_3d/three_dimensional.pvd
```

In parallel: `mpirun -np 4` on this grid takes the single-axis `z` split
(`np <= Nz = 48`) and writes a 3D `.pvti` mosaic. The three parallel rules are in
example 07; the two-axis case and the writer's current refusal are in
`docs/HEFFTE_LIMITATION.md`.

## Python mirror

`three_dimensional.py` is the same `48³` run through the Python binding:

```bash
source /tmp/alouette_env.sh          # the spack-env Python (see AGENTS.md)
export PYTHONPATH=$PWD/build/python
OMP_NUM_THREADS=1 python examples/08_three_dimensional/three_dimensional.py 400
paraview out_3d/three_dimensional.pvd

# in parallel (z-split, 3D .pvti mosaic -- the rules are in example 07)
OMP_NUM_THREADS=1 mpirun -x OMP_NUM_THREADS=1 -np 4 \
    python examples/08_three_dimensional/three_dimensional.py 400
```

Same grid, same noise amplitude (0.05 around 0) and same seed (48), same
diagnostics; the IC is one global `(48, 48, 48)` numpy array scattered with
`set_field` instead of the `support.h` index hash — the noise *values*
differ from the C++ hash (this example prints, it does not compare), and
the run is np-independent either way. **Needs the spack-env Python.**
`argv[1]` is the step count (default 400, the C++ default).

The `host(i, j)` trap cannot be reproduced from Python: the binding's views
have no 2D accessor — `solver.field(a)` is always `(Nz, Ny, Nx)`, for a 3D
field and for a 2D one (`(1, ny, nx)`) — so the mirror prints the view shape
where the C++ example catches the refusal. The trap is *designed out*
rather than caught:

```
  field view shape = (48, 48, 48) (always (Nz, Ny, Nx); the host(i,j)-on-3D trap is designed out)
```

Measured (`... three_dimensional.py 80`):

```
  F(0) = 3478.675   ->   F(80) = 2875.584   (decreased)
  wrote 2 frames + out_3d/three_dimensional.pvd
```

## Adapt it

* **Interface resolution** — keep at least ~3 cells across
  $\sqrt{2\kappa/W}$, and remember that the spectral grid pays for resolution in
  all three axes at once.
* **A 3D initial condition** — `fill_noise_3d` (in `examples/support.h`) loops
  the local slab in `k, j, i` with GLOBAL coordinates on all three axes.
* **Memory** — the solver holds ~8 scratch arrays per field at this rank's slab;
  at large `Nz` the z-split keeps them small per rank.

## Go deeper

* `tests/test_m2_3d.cxx`, `tests/test_m2_3d_ac.cxx` — the gated 3D CH/AC runs,
  serial vs distributed.
* `tests/test_io_output_3d.cxx` — the 3D writer, at np=1 and np=4.
* `tests/test_field_contract.cxx` — the `host(i,j)`-on-3D refusal, pinned.
