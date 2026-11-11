# 16: pore migration in a temperature gradient

A gas-filled pore in a UO2 matrix under an imposed temperature gradient
migrates up the gradient: it evaporates on its hot face, the vapour diffuses
through the pore, and it condenses on the cold face, so the pore translates
toward the hot side. This example runs the hand-written `PoreMigration` model
in SI units on the periodic translation of PoroMigration's
`tests/ThermalCoupling/2D_amr/test1`. The temperature is frozen: the transient
temperature equation is milestone M-d, not this example.

## The equations

With `phi` (1 = solid, 0 = pore), the frozen temperature `T`, the molar
concentration `rho`, and `p(phi) = phi^3 (6 phi^2 - 15 phi + 10)`:

```
d_t phi  = M_phi [ lambda lap phi - W'(phi) + p'(phi) rho_s T (psi - psi_eq(T)) ]
d_t T    = 0
d_t rho  = div( M_psi(phi,T) grad psi ) + (rho_phi - b) d_t phi
psi      = psi_eq(T) + (rho - rho_eq(phi,T)) / (T chi(phi,T))
rho_phi  = p'(phi) (rhos_tilde - rho_vap_eq(T))
b        = p'(phi) xi rhos_tilde
```

with `lambda = 3 sigma eps/2`, `omega = 12 sigma/eps`,
`W = omega phi^2 (1 - phi)^2`, `M_phi = mob/T`, and
`M_psi = (1 - q(phi)) xi D_v rho_vap_eq(T)/R` with `q` CLAMPED to `[0, 1]`
(SLOTH's `PotentialMobility.hpp` clamp), so `M_psi` pins to the phase values
outside the physical range and cannot go negative. The constitutive law
(`rho_eq`, `chi`, `rho_phi`) uses the clamped interpolation
`p_c = clamp(p, 0, 1)`; the dynamics keep the unclamped polynomial. So
`rho_phi` is `p_c'(phi) (rhos_tilde - rho_vap_eq(T))`, the clamped law's
derivative: it equals the polynomial's inside `[0, 1]` and is zero outside,
where the clamp pins the law to the phase's own branch. The
`(lambda, omega)` pair makes the planar interface energy exactly `sigma`
(design note D-4), which is why the initial `tanh` profile is the exact
equilibrium one at this width.

The `rho` equation is the faithful transform of the reference's potential
equation, not SLOTH's raw latent source. SLOTH evolves
`C d_t psi + b d_t phi = div(M_psi grad psi)` with `C = T chi`, while this
model evolves the conserved `rho`. Differentiating the constitutive law
`rho = rho_eq + C (psi - psi_eq)` at the frozen temperature gives
`d_t rho = C d_t psi + rho_phi d_t phi`, hence the source
`(rho_phi - b) d_t phi`: `rho_phi` is what the equilibrium branch absorbs as
`phi` moves, and `b` is SLOTH's approximate latent coefficient. The two do not
cancel, so the source does not conserve total `rho` exactly (with `xi = 1`
inside `[0, 1]`, `rho_phi - b = -p'(phi) rho_vap_eq(T)`); that is the
reference's own behaviour, carried over deliberately.

`psi = mu/T` is not a field. The model recovers it pointwise from
`(phi, rho, T)` and exposes it as a derived array, the same way the
grand-potential models expose `mu`. The frames carry `phi`, `T`, `rho` and the
derived `psi`, `mu`, `rho_eq`, `chi`, `M_psi`.

The sign of the source is the physical one: a vapour potential above
`psi_eq(T)` grows the solid. On the hot face the local equilibrium value is
higher, so `psi < psi_eq` there and the solid recedes (evaporation); on the
cold face the opposite happens (condensation). That interface asymmetry is the
migration mechanism.

## The configuration

| quantity | value | provenance |
|---|---|---|
| box | `Lx = Ly = 1.0e-4` m, pore centred | periodic port, design note section 5 |
| pore radius `R` | 2.5e-5 m | PoroMigration default |
| interface width `eps` | 1.0e-6 m | run line `-eps 1e-6` |
| interface energy `sigma` | 0.57 J/m2 | PoroMigration default |
| `M_phi` | 0.125 m3/(J s) | run line `-mob 250` at 2000 K |
| `rho_s` | 3.91e4 mol/m3 | the AC SolidGas driving force only |
| `rhos_tilde` | 5.0e-6 mol/m3 | run line `-rhos_tilde 5.0e-6`: the constitutive solid branch and the source coefficient `b` (SLOTH's latent coefficient) |
| `D_v`, `xi`, `k` | 1e-3 m2/s, 1, 1e4 | PoroMigration defaults |
| `T_ref`, `gradT` | 2000 K, 1e5 K/m | PoroMigration defaults |
| grid | 320 x 640 | dx = 3.125e-7 m, dy = 1.5625e-7 m |
| `eps/dx`, `eps/dy` | 3.2, 6.4 | the eps/3 criterion, refined along the gradient |
| `dt` | 1e-12 s, 4 substeps, 40 steps | inside the measured explicit window, t = 4e-11 s |

SLOTH's `lx = 5e-5 m` holds a HALF pore whose centre plane is the x symmetry
wall. A periodic box with a centred pore needs the full width, so `Lx` doubles
and the pore sits at `(Lx/2, Ly/2)`. With `2R = Lx/2` the collar between the
pore and its own periodic image is exactly `R = 2.5e-5 m` on every side.

The initial condition is `phi = 0.5 + 0.5 tanh(2 (r - R)/eps)` (phi = 0 inside
the pore), `T = T0(y)` below, and `rho = rho_eq(phi, T0(y))`, evaluated with
the model's own callable. The last choice puts `psi = psi_eq(T0)` everywhere,
so the run starts on the local equilibrium of the frozen profile rather than
on an arbitrary vapour distribution.

## The periodic translation of the boundary conditions

SLOTH's test1 imposes `T_hot` at `y = 0` and `T_cold` at `y = ly`, Dirichlet
`psi_eq(T)` on `psi`, Dirichlet `rho_s_tilde` on `rho`, and Neumann in `x`
everywhere. alouette is periodic only, so each piece is re-expressed rather
than imposed:

* `phi` Neumann becomes periodic. A no-flux condition is what periodicity
  gives.
* `T` becomes a FROZEN, smooth, exactly periodic profile carried as field 1:
  `T0(y) = T_ref - (dT/2) sin(2 pi (y - Ly/2)/Ly)` with `dT = gradT Ly / pi`,
  chosen so the CENTRE gradient is exactly `-gradT`. A linear ramp with a seam
  has `1/k` Fourier coefficients, and the spectral derivative of that seam
  rings; the sine is infinitely differentiable and periodic, so it has no
  seam artifact. The `psi` and `rho` Dirichlet data are exactly
  `psi_eq(T0(y))` and `rho_eq(1, T0(y))`, which the initial condition
  reproduces through the model's own callables: the representation changes,
  the starting state does not.
* The `x` Neumann condition becomes periodic, with the centred pore above.

One consequence matters when reading the measured rate. The sine turns around
at `y = Ly/4` and `3 Ly/4`, exactly the pore's bottom and top (`R = Ly/4`), so
the imposed gradient is ZERO at those two tips and equals the centre value
`gradT` on the horizontal line through the pore centre, i.e. at the pore's left
and right extremes (`x = Lx/2 +/- R`). The chord average over the vertical
diameter is `2/pi = 0.64` of `gradT`. (The `cos(1) = 0.54` factor quoted in
`docs/DESIGN_PORE_MIGRATION.md` section 5 belongs to its `R = Ly/(2 pi)`
illustration; at this example's `R = Ly/4` the tip value is
`cos(pi/2) = 0`.) A rate below `v*` is expected from this profile alone, before
any dynamics.

### The ramp alternative (CLI only)

The `pore_migration_run` CLI's params JSON accepts `"t_profile": "ramp"`, which
replaces the sine with the design note's section 5 linear ramp: slope exactly
`-gradT` across the pore, a quintic-smoothstep turnaround inside the solid
collar, `T0(0) = T0(Ly)` and `T0'(0) = T0'(Ly) = 0`. Its pole-to-pole contrast
across the pore is exactly `2 R gradT = 5 K`, against the sine's `3.18 K` here
(the sine's turnarounds sit on the pore tips), i.e. the reference run's
thermal loading instead of 64% of it. The mean temperature stays exactly
`T_ref`, and the gate that pins the identities and one ramp-driven migration
leg is `pore_migration.loading` (`docs/DESIGN_PORE_MIGRATION.md` section 9,
G6-loading). The default is `"sine"`, byte-identical to every pinned driver
and to this example, which builds its own sine IC and has no profile switch.

## From AMR to a uniform grid

SLOTH resolves `phi` with Kelly AMR: `max_level = 4` on a 10 x 20 base over
`5e-5 x 1e-4 m`, so `dx_finest = 5e-6/16 = 3.125e-7 m` and `eps/dx = 3.2`,
the "three cells across the interface" criterion its runs rely on. alouette
has no AMR, so the example is uniform at that finest spacing: 320 x 640 keeps
`dx` and halves `dy`, so the gradient direction is resolved at
`eps/dy = 6.4`.

The `x` axis is the coarser one for a physical reason: the gradient direction
carries the migration and the interface's `y`-profile, so it gets twice the
resolution (design note section 6). The transform kind is not a resolution
choice: the default r2c transform stores the SAME real field through Hermitian
symmetry, `Nx/2 + 1` stored modes along `x` in place of `Nx` complex ones, and
its 2/3 dealias band is identical to c2c's. At `Nx = 320` the 2/3 dealias keeps
wavelengths down to `9.4e-7 m = 0.94 eps`, so the relaxed interface energy
moves slightly with resolution; the checked G4 sample records it on 320 x 640
and on 448 x 896 rather than pinning one grid.

## Time step and substepping

SLOTH integrates this case with an **implicit Newton solve** at `dt = 1e-9 s`.
This scheme treats the `phi`-`rho` coupling **explicitly**, and at this grid
that step is outside its bound: `dt = 1e-9 s` refuses at step 2. The `dt` scan
below is the 2026-11-10 post-fix-9 measurement (`d3de8b4`: the `rho` source is
`(rho_phi - b) d_t phi`, restoring: the pre-fix double-counted version closed a
growing mode at `8.78e8 1/s` at 2000 K). The measurement, 40 steps each at
this `320 x 640` grid (`eps/dx = 3.2`):

| `dt` | substeps 4 | substeps 8 and up |
|---|---|---|
| 1e-11 | refuses at step 11 | refuses at step 12-13 |
| 5e-12 | refuses at step 25 | |
| 3e-12 | refuses at step 42 | |
| 1e-12 | survives 136, refuses at 137 | |
| 1e-12, 40 steps (the default) | **passes**, `t = 4e-11 s` | |

**Re-measured 2026-11-11 at 49f540f+, superseding the `d3de8b4` record:** at
`dt = 1e-12 s` this grid is last-finite at **40 steps** (`t = 4.0e-11 s`) and
non-finite at step 41, confirmed three ways by the design note's window scan,
this example (40 steps pass) and an independent np=1 Python probe. The 40-step
default therefore sits **AT the grid's edge**, not at the 3.3x margin the
table's 1e-12 row implies. `fix-10` (`a4c6725`, the full `rho_phi` source) is
the hypothesised cause; no bisect was run, so that is a hypothesis, not
established causality. The default is kept as the documented machinery window,
one step short of the non-finite state.

The 2026-11-10 scan's two facts are still the mechanism. First, **substepping
does not widen the window**: the growth is per unit *time* (the step factor
tends to `exp(lambda dt)`), so that scan's `dt = 1e-11 s` with 32 substeps
still died at step 13. Second, in that scan the refusal time was ~`1.3e-10 s`
**independent of `dt`**; it survived a zero temperature gradient and disappeared
when `eps` was raised to `2e-6 m` (`eps/dx = 6.4`) at the same grid: the
trigger is the initial condition's discretisation transient at three cells
across the interface, not the migration drive. The resolution dependence points
at the ported formulation's unclamped `p'(phi)` outside `[0, 1]` (a cell pushed
past the interface is amplified rather than restored), not at a step-size
artifact: in that scan no `dt` made the design note's `t = 2e-7 s` window
reachable here.

The example therefore runs `dt = 1e-12 s` with 4 substeps and **40 steps**,
`t = 4e-11 s`: at this HEAD that is AT the window's edge, not a margin. That
window is a **machinery demonstration**, not a migration measurement: the
centroid displacement over it is far below one cell of `dy`. The quasi-steady
migration time is `R/v* ~ 1.2e-4 s`, and reaching it needs the implicit step
SLOTH uses.

## What the run prints

Per frame: the mean `phi`, the mean `rho`, and the pore's y centroid (a
seam-correct trapezoidal first moment on NODE coordinates `i dx`, the same
convention as the initial condition, the C++ example and
`tests/test_pore_migration_relax.cxx`; the periodic seam node is weighted at
`L/2`).

The final report (rank 0, every reduction collective) adds:

* the x and y centroid displacements; the x centroid is a symmetry canary and
  must stay at `Lx/2`;
* the centroid velocity over the run;
* the quasi-steady estimate from the model's own bookkeeping,

  ```
  v* = M_psi(0, T_ref) |d psi_eq/dT(T_ref)| |grad T| / (xi rhos_tilde) ~ 0.21 m/s
  ```

  with `M_psi` at `phi = 0`, the gas, where it is the full `D_v rho_vap/R`;
* `lyapunov()`, the model's interface energy. It is a DIAGNOSTIC here: the
  concentration coupling and the non-conservative latent source mean the
  coupled system is not a gradient flow of that functional, so it is not
  expected to be monotone;
* the frame and collector paths.

Expected observation: over a migration window the pore moves toward the hot
side, `y < Ly/2`, that is a NEGATIVE y displacement, at a rate of order `v*`.
The default `4e-11 s` window is more than six orders below the migration time
`R/v* ~ 1.2e-4 s`, so the printed centroid excursion (a few `1e-11 m`, either
sign depending on the grid) is the initial condition's sub-cell transient: it
does not establish the direction or the rate. The run is a machinery
demonstration (the fields evolve, the frames and `psi`/`mu` derive correctly),
not a migration measurement, and the compensated sum is what keeps such a
sub-cell number meaningful at all.

## Run it

```bash
# C++, from the repository root so out_* lands there:
./build/examples/pore_migration                    # 40 steps, t = 4e-11 s
./build/examples/pore_migration out_try 20 10      # 20 steps, a frame every 10
OMP_NUM_THREADS=1 mpirun -np 4 ./build/examples/pore_migration out_np4
./scripts/verify_vti.sh out_pore_migration         # the REAL VTK reader

# Python mirror (spack-env Python and the built module), optional step count:
PYTHONPATH=$PWD/build/python python examples/16_pore_migration/pore_migration.py
```

The executable takes `[out_dir] [steps] [snapshot_every]`. Under `mpirun`,
`OMP_NUM_THREADS=1` is not optional on a small box, and every rank must call
the same collectives: the driver does, and it prints only on rank 0. The 2D
r2c rank ceiling at 320 x 640 is `min(Ny, Nx/2 + 1) = 161` ranks. The writer
chooses `.vti` (np = 1) or the `.pvti` mosaic (np > 1) by itself.

## What to change

* `kRadius`: the box is sized so the collar is exactly `R`; a larger pore
  needs a larger `Lx`/`Ly` too, or the periodic images interact.
* `kWidth`: keep at least about 3 cells on the coarser axis
  (`eps/dx >= 3`). At a fixed grid, a thinner interface is under-resolved and
  the 2/3 dealias moves it.
* `kGradTemp`: the drive. At this coefficient set `v*` is linear in it.
* `kDt`/`kSubsteps`: do NOT raise `dt` toward SLOTH's `1e-9 s`; this
  configuration refuses at the first step there. Substeps do not widen the
  window (the growth is per unit time), and the measured scan in "Time step
  and substepping" is what sets `1e-12 s`. The lever that widens it is the
  interface resolution `eps/dx` (`eps/dx = 6.4` at the same grid survives
  `1e-11 s`; refining the grid at fixed `eps` also widens it, per the design
  note's window scan).
* `steps`/`snapshot_every`: the migration time `R/v* ~ 1.2e-4 s` is many
  orders above the default window, and raising `steps` does not reach it: the
  measured refusal (4.0e-11 s at this HEAD, `1.3e-10 s` in the `d3de8b4`-era
  record) comes first. A real migration window needs the implicit step SLOTH
  uses.

## Provenance

PoroMigration `tests/ThermalCoupling/2D_amr/test1`, run line at
`main.cpp:48-49`:

```
-mob 250 -rhos_tilde 5.0e-6 -eps 1e-6 -nx 400 -tend 1e-6
```

with the class defaults `dt = 1e-9 s`, `lx = 5e-5 m`, `ly = 1e-4 m`,
`R = 2.5e-5 m`, `sigma = 0.57`, `temp = 2000 K`, `gradt = 1e5 K/m`. The
periodic translation and the coefficient-set decisions are
`docs/DESIGN_PORE_MIGRATION.md` sections 2, 3 and 5.

One caveat from that note (section 2.3), recorded rather than hidden: the
PoroMigration checkout does not compile as is, because its
`tests/ThermalCoupling/*` mains include the since-deleted `LatentPotential`
integrator. The physics above was read from its git history and the SLOTH
kernel; nothing in this port depends on the stale references.

## What this is not

Not a reproduction of the SLOTH result and not a validation. There is no AMR,
the temperature is frozen (M-d adds the transient `T` equation and the latent
heat), and the run uses the reference's scaled inventory `rhos_tilde = 5e-6`
rather than the physical solid concentration, which is what makes the
migration observable on a microsecond window. The step is the explicit
scheme's own `1e-12 s`, not SLOTH's implicit `1e-9 s`, so the default window
is `4e-11 s` and a real migration window is out of reach (see "Time step and
substepping"). The rate is compared with the model's own `v*`, not with the
Nichols-Sens closed form (design note section 3.2 records why that is a
separate configuration).
