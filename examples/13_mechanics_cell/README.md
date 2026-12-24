# 13: Steady elastic cell (M5 homogenization)

**Teaches:** the M5 steady tensor solver, no `Model`, no `dt`, no time loop: a
stiffness field $C(x)$ (per-voxel $(\lambda,\mu)$) goes in, the effective
stiffness $C^\*$ comes out, one column per applied unit strain, five of them in
2D. The fixture is the m5 characterization disk (64², contrast 10). The optional
`--mgis` flag runs the **same** solve through a compiled MFront behaviour
(`MgisLaw`) and prints the two $C^\*$ tables side by side with an entry-wise
comparison; under `ALOUETTE_WITH_MGIS=OFF` it is refused informatively and the
built-in path runs unchanged (the same both-builds contract as example 12's
`--conductivity`). `--help` prints the command-line usage and exits 0.

## The physics

The steady periodic tensor cell problem for a voxel stiffness $C(x)$:

$$\nabla\cdot\big(C(x):\varepsilon(x)\big) = 0,
  \qquad \langle\varepsilon\rangle = E,$$

$$C^\*_{ij,kl} = \big\langle \sigma_{ij}\big\rangle
  \quad\text{at } \bar\varepsilon = e_{kl},$$

one solve per unit strain load. In **2D** the problem is the
**generalized-plane-strain** set: the in-plane components $\{xx, yy, xy\}$ with
$\varepsilon_{zz} \equiv 0$ as a *constraint*, $\sigma_{zz}$ is a reaction, not
an unknown of the homogenization, plus the anti-plane block $\{xz, yz\}$. At
$k_z = 0$ the two blocks decouple automatically (the reference acoustic tensor's
third row is degenerate), so five components and five unit loads. The $zz$
**column** of $C^\*$ has no 2D load and prints `--`; the $zz$ **row** is
measured, it is the plane-strain reaction.

The solver is the direct Lippmann–Schwinger fixed point in the **strain** form
(Willot 2015 eq. 9):

$$\sigma^k = C(x):\varepsilon^k,\qquad
  \tau^k = \sigma^k - C^0:\varepsilon^k,\qquad
  \varepsilon^{k+1} = E - G'^0 * \tau^k,$$

one FFT pair per iteration, accelerated with **Anderson AA(5)** on the
fixed-point residual (`core::Anderson`, the accelerator M4 and M5 contractually
share). Four design decisions are load-bearing and each is visible in the
printed numbers:

* **The Green operator is Willot's HEX1**: the forward/backward discrete
  symbol $k_i = e^{\mathrm{i}q_i} - 1$ (Willot 2015 eq. 21), the exact inverse
  of the 7-point scheme, so the fixed point **is** the discrete network. The
  continuum symbol ($k_i = \mathrm{i}q_i$) is kept as the documented negative
  control (`GreenOperatorKind::Continuum`), checked by
  `m5.classical_negative_control`: at moderate contrast it stalls at its own
  residual floor (measured $\eta \approx 0.158 \ldots 1.566$ across the
  contrast scan) while HEX1 converges.
* **The constitutive product is sampled at voxel centres**, not on faces
  (Willot 2015 eq. 19). The M4-derived harmonic-face structure fails the tensor
  *coupling* loads at $O(1/N)$ (`m5.laminate_teeth`, and its blindness
  condition is itself measured and checked: the deviation vanishes identically
  when both phases share a Poisson ratio, so the check runs a mixed-$\nu$ leg);
  full-laminate exactness forces the voxel-centered sampling, and the free
  entries a face structure would leave never exist (design note §3(b)).
  Consequence: no face precompute, no setup halo exchange, no stored symbol
  table, the per-mode reference acoustic tensor is assembled on the fly.
* **$C^0$ is the per-component midpoint of the voxel extremes** (design note
  D4): $(\lambda_0, \mu_0) = \tfrac12(\min + \max)$ per component, here
  $(2.2, 2.2)$. Willot's §6 measures this $\beta = 1/2$ choice as the direct
  scheme's optimum, operator-independently. (What does **not** transfer from
  M4 is its scalar stability proof: here the mode map is a 6×6 amplification,
  so stability is anchored by Willot's measurements and re-measured by the
  checks, including an opposite-contrast-sign fixture the scalar heuristic
  cannot speak to.)
* **The stopping monitor is the spectral stress divergence**, in physical
  units and **kind-independent**: it always uses the HEX1 backward symbols, so
  the Continuum control's pathology shows up as a residual instead of being
  hidden by judging the control against its own continuum equilibrium. There is
  **no dealiasing**: the fixed point *is* the definition of the discrete
  problem (D5).

## The fixture

| quantity | value |
|---|---|
| grid | 64 × 64 cells, $h = 1$ (`SpectralGrid2D(64, 64, 64, 64)`) |
| geometry | disk, radius $64\sqrt{0.25/\pi} \approx 18.054067$ cells at $(32,32)$, **cell-centre raster** |
| phases | matrix $(\lambda,\mu) = (0.4, 0.4)$; inclusion $(4,4)$, $\nu = 0.25$ on both, contrast 10 |
| realised fraction | $1020/4096 = 0.2490234375$ inclusion; the radius is not voxel-aligned, so the nominal 0.25 is *not* what is solved |
| loads | $e_{xx}, e_{yy}, e_{xy}$ (in-plane) and $e_{xz}, e_{yz}$ (anti-plane) |

The realised fraction is **measured by the example itself**, a global
`MPI_Allreduce` over the voxel slab (house rule 8), not claimed from the
nominal target: the reference must come from the same bookkeeping as the thing
measured (the M4 lesson, applied here to a count). The raster is re-implemented
inline (a `tests/` header is not includable from `examples/`) and reproduces
the `m5` characterization fixture voxel-for-voxel; the checked copy lives in
`tests/reference/m5_fixtures.h`.

## The skeleton in `mechanics_cell.cxx`

The seven steps of `examples/README.md`, adapted to a steady tensor solve, the
three that do not apply are marked and explained in the file header:

1. **model**: *N/A* in the JSON sense: the "model" is the stiffness field
   $C(x)$. The built-in path takes per-voxel $(\lambda, \mu)$ fields; the
   `--mgis` path takes a `LocalLaw` implementation. Neither is a codegen free
   energy.
2. **grid & state**: `SpectralGrid2D(64, 64, 64, 64)` paired with
   `alouette_examples::make_periodic_state(grid, ExecutionKind::Host, FftKind::R2C, comm)`
   and typed `alouette::Parameters` bookkeeping for the fixture moduli and
   solver tolerances. The `FieldState` owns `lambda_disk` and `mu_disk` on the
   exact heFFTe pencil slab (`local_nx`, `local_ny`, `ox0`, `oy0`).
3. **solver**: `MechanicsCell(grid, comm, lambda, mu)`: `WillotHEX1`
   operator, midpoint reference, Anderson on. It owns its own FFT backend (as
   the integrator and the M4 `ThermalCell` do) and does not touch `time/`.
4. **initial state**: `set_applied_strain(E)` resets the iterate to
   $\varepsilon = E$; a deterministic zero-mean perturbation (amplitude 0.3,
   the m5 fixtures' convention) then puts it **off** the answer, so the
   iteration has to *find* the solution. Same discipline as example 12, same
   reason: at contrast 10 a clean start is nearly the answer already.
5. **output**: *N/A*: the example prints and writes no files. There is no
   time axis to write frames along, and the interesting object is the 6×6
   table, which ParaView cannot show.
6. **time loop**: *N/A*: `solve(max_iter, eta_tol)` runs the fixed-point
   iteration until the monitor reaches `eta_tol`. The iteration count is this
   example's clock.
7. **final report**: the 6×6 $C^\*$, the per-load convergence evidence, and,
   under `--mgis`, both tables with their entry-wise differences and the worst
   deviation.

The loads are swept explicitly: for the applied unit load along component $kl$,
`solve()` writes **column $kl$** of $C^\*$ (every row $ij$ becomes
$\langle\sigma_{ij}\rangle$), so the matrix is five solves and a read. Every
solve is collective (FFT pairs and global reductions): all ranks call it; only
the printing is rank-0-guarded.

## Run it

```bash
# one-time per shell (AGENTS.md, "Build / test"):
source /tmp/alouette_env.sh
export CMAKE_PREFIX_PATH=$PWD/.spack-env/view:$CMAKE_PREFIX_PATH

cmake --build build --target mechanics_cell     # after the one-time configure
./build/examples/mechanics_cell                 # prints only, no output directory
```

Measured (`./build/examples/mechanics_cell`, np = 1, about a second at 64²;
the Kokkos `OMP_PROC_BIND` advisory on stderr is harmless):

```
mechanics_cell: M5 steady elastic cell problem, 64x64 cells (2D), Lx = Ly = 64 (h = 1), np = 1
   solver: MechanicsCell, WillotHEX1 Green operator, C0 = midpoint of the voxel extremes (D4), Anderson AA(5)
   this rank's slab: 64 x 64 cells, local origin (x0 = 0, y0 = 0)

-- Fixture: two-phase disk (cell-centre rule)
   dims: 64 x 64 voxels, h = 1; disk r = 18.0540667 cells at (32, 32), nominal area fraction 0.25
   phases (2): 1 (matrix) (lambda, mu) = (0.4, 0.4);  2 (inclusion) (lambda, mu) = (4, 4), contrast 10
   measured fractions (global voxel counts): f1 = 3076/4096 = 0.7509765625, f2 = 1020/4096 = 0.2490234375
   operator: WillotHEX1;  C0 = (lambda0, mu0) = (2.2, 2.2)  [the D4 midpoint of the voxel extremes]
   load E = e_xx  iterations = 38      eta = 9.008e-09  converged = yes
   load E = e_yy  iterations = 37      eta = 7.325e-09  converged = yes
   load E = e_xy  iterations = 37      eta = 6.202e-09  converged = yes
   load E = e_xz  iterations = 36      eta = 9.772e-09  converged = yes
   load E = e_yz  iterations = 36      eta = 9.360e-09  converged = yes
   C* (direct path, built-in IsotropicLaw) =
        load:              xx             yy             zz             xy             xz             yz
        xx         1.72408145    0.529658765             -- -0.00257755901 3.27975667e-11 3.21195015e-11
        yy        0.529658765     1.72408145             -- -0.00257755901 1.81521923e-11 1.49778877e-11
        zz        0.563435053    0.563435053             --  -0.0012887795 1.27374398e-11 1.17743473e-11
        xy     -0.00128877955  -0.0012887795             --      1.0861367 1.76310961e-11 1.52517969e-11
        xz     2.83188212e-13 8.24039848e-13             --  7.8954469e-13     1.21550911 -0.00373454196
        yz     1.31170175e-12 6.96602266e-13             -- 5.77591987e-13 -0.00373454196     1.21550911
```

Reading the table: rows are the stress components, columns the unit strain
loads, both in the TFEL order $(xx, yy, zz, xy, xz, yz)$. The diagonal in-plane
entries $C^\*_{xx,xx} = C^\*_{yy,yy} = 1.72408145$ are the disk's stiffer
response to extension; $C^\*_{xz,xz} = C^\*_{yz,yz} = 1.21550911$ is the
anti-plane shear; $C^\*_{zz,xx} = C^\*_{zz,yy} = 0.563435053$ is the
plane-strain reaction; and the anti-plane/normal cross block sits at
$10^{-11}$–$10^{-13}$, the blocks have decoupled, as they must at $k_z = 0$.

## The MFront/MGIS path (`--mgis`)

The same fixture is solved a second time through `alouette::materials::MgisLaw`:
one MFront behaviour library, one MGIS manager per rank whose **integration
points are the slab's voxels** (1:1, borrowed buffers, no copies), driven
through the `LocalLaw` seam:

```bash
LD_LIBRARY_PATH=$PWD/.spack-env/view/lib \
./build/examples/mechanics_cell --mgis \
    build/behaviours/Elasticity/src/libBehaviour.so:Elasticity
```

The behaviour name is the one **declared inside** the library (`Elasticity`);
the path is whatever `mfront` wrote, the build tree's
`build/behaviours/<Name>/src/libBehaviour.so` (design note D11). If the loader
cannot find the MFront/MGIS shared objects, prefix
`LD_LIBRARY_PATH=$PWD/.spack-env/view/lib` (same D11 note).

Four things about the path, and why each is pinned rather than conventional:

* **The material properties come from the SAME $(\lambda,\mu)$ slab** the
  direct path solved: per voxel, $\text{YoungModulus} = \mu(3\lambda +
  2\mu)/(\lambda+\mu)$ and $\text{PoissonRatio} = \lambda/(2(\lambda+\mu))$,
  both phases give exactly $\nu = 0.25$, $E \in \{1, 10\}$ (the Willot table's
  own values). The two parameterisations describe the same isotropic medium
  exactly, so the comparison's left side is the reference's own bookkeeping.
* **The hypothesis is `Tridimensional`**, which on a 2D slab is the
  generalized-plane-strain carrier the cell uses: the anti-plane loads stay
  expressible. MGIS's `PlaneStrain` hypothesis carries the 4-component set
  $(xx, yy, zz, xy)$ and **cannot** express the anti-plane `13`/`23`
  components, a permanent interface limitation, refused by the adapter
  (design note §9), not a deferral.
* **The pseudo-time step is 1** (the Elasticity behaviour is
  rate-independent; the adapter refuses to default a time step, so the
  frontend states it) and **`Temperature` is a constant 293.15 K** on every
  voxel (MFront declares it as an external state variable on every behaviour;
  MGIS throws at the first integration without it).
* **$C^0$ is explicit** on this path, $(2.2, 2.2)$, and pinned to the same
  midpoint the direct path derives automatically. A law has no voxel moduli to
  read one from (design note D4), so the constructor requires it; with both
  paths on the same reference, the tables differ by floating-point only.

The same run first prints **byte-identically** the direct output above, then:

```
-- MFront/MGIS path: --mgis build/behaviours/Elasticity/src/libBehaviour.so:Elasticity
   library:   build/behaviours/Elasticity/src/libBehaviour.so
   behaviour: Elasticity (MgisHypothesis::Tridimensional, the 2D generalized-plane-strain carrier)
   material properties per voxel, from the SAME (lambda, mu) slab: YoungModulus = mu (3 lambda + 2 mu)/(lambda + mu), PoissonRatio = lambda/(2 (lambda + mu))
   pseudo-time step 1 (rate-independent behaviour), Temperature 293.15 K
   C0 explicit (a law has no voxel moduli to derive the midpoint from): (lambda0, mu0) = (2.2, 2.2)
   load E = e_xx  iterations = 38      eta = 9.008e-09  converged = yes
   load E = e_yy  iterations = 37      eta = 7.325e-09  converged = yes
   load E = e_xy  iterations = 37      eta = 6.202e-09  converged = yes
   load E = e_xz  iterations = 36      eta = 9.772e-09  converged = yes
   load E = e_yz  iterations = 36      eta = 9.360e-09  converged = yes
   C* (--mgis path) =
        load:              xx             yy             zz             xy             xz             yz
        xx         1.72408145    0.529658765             -- -0.00257755901 3.27975666e-11 3.21195018e-11
        yy        0.529658765     1.72408145             -- -0.00257755901 1.81521931e-11 1.49778879e-11
        zz        0.563435053    0.563435053             --  -0.0012887795 1.27374399e-11 1.17743474e-11
        xy     -0.00128877955  -0.0012887795             --      1.0861367 1.76310969e-11 1.52517971e-11
        xz      2.8318823e-13 8.24039825e-13             -- 7.89544682e-13     1.21550911 -0.00373454196
        yz     1.31170174e-12 6.96602269e-13             -- 5.77591975e-13 -0.00373454196     1.21550911
   entry-wise comparison (direct vs --mgis; the 6 measured rows x 5 load columns):
        entry               direct path          --mgis path     abs diff
        C*_xx,xx          1.72408144898        1.72408144898    0.000e+00
        C*_xx,yy         0.529658764731       0.529658764731    3.331e-16
        C*_xx,xy      -0.00257755900501    -0.00257755900501    4.770e-18
        C*_xx,xz      3.27975667281e-11    3.27975666416e-11    8.651e-20
        C*_xx,yz      3.21195015498e-11    3.21195017876e-11    2.377e-19
        C*_yy,xx         0.529658764691       0.529658764691    0.000e+00
        C*_yy,yy          1.72408144909        1.72408144909    6.661e-16
        C*_yy,xy      -0.00257755901481    -0.00257755901481    6.939e-18
        C*_yy,xz      1.81521922791e-11    1.81521930548e-11    7.757e-19
        C*_yy,yz      1.49778876533e-11     1.4977887895e-11    2.417e-19
        C*_zz,xx         0.563435053419       0.563435053419    0.000e+00
        C*_zz,yy         0.563435053456       0.563435053456    2.220e-16
        C*_zz,xy      -0.00128877950495    -0.00128877950495    8.023e-18
        C*_zz,xz      1.27374397518e-11    1.27374399241e-11    1.723e-19
        C*_zz,yz      1.17743473008e-11    1.17743474207e-11    1.199e-19
        C*_xy,xx      -0.00128877955189    -0.00128877955189    4.575e-17
        C*_xy,yy      -0.00128877949954    -0.00128877949954    6.505e-18
        C*_xy,xy          1.08613670353        1.08613670353    2.220e-16
        C*_xy,xz      1.76310960786e-11    1.76310968639e-11    7.853e-19
        C*_xy,yz      1.52517969213e-11      1.525179708e-11    1.586e-19
        C*_xz,xx       2.8318821187e-13    2.83188229917e-13    1.805e-20
        C*_xz,yy      8.24039848164e-13    8.24039825314e-13    2.285e-20
        C*_xz,xy      7.89544689896e-13    7.89544682158e-13    7.738e-21
        C*_xz,xz           1.2155091126         1.2155091126    4.441e-16
        C*_xz,yz      -0.00373454195562    -0.00373454195562    6.505e-18
        C*_yz,xx       1.3117017517e-12    1.31170173741e-12    1.429e-20
        C*_yz,yy      6.96602266049e-13     6.9660226873e-13    2.682e-21
        C*_yz,xy      5.77591986635e-13    5.77591974833e-13    1.180e-20
        C*_yz,xz      -0.00373454195706    -0.00373454195706    3.339e-17
        C*_yz,yz           1.2155091126         1.2155091126    4.441e-16
   worst |C*_mgis - C*_direct| = 6.661e-16; table scale (max |C*|) = 1.72408144909
   worst deviation / scale = 3.864e-16  vs eta_tol = 1e-08: within the solve tolerance
```

What this says: with mathematically identical laws and the same reference, the
two tables agree **to the solve's own tolerance**, worst deviation
$6.7\times10^{-16}$ against a scale of $1.72$, i.e. $3.9\times10^{-16}$
relative, more than seven orders of magnitude below `eta_tol = 1e-8`. The five
iteration counts are
**identical** (38/37/37/36/36): the law path converges on the same trajectory
the built-in path does. The deviation normalisation is the dedicated-scheme
dimensioning `m5.symmetry` uses, an absolute bound alone is meaningless when
the entries span orders of magnitude, and a pure relative bound is ill-posed on
the structural zeros (the $\sim10^{-13}$ decoupled entries), so the example
prints the worst absolute deviation, the table's own scale, and their ratio
beside the tolerance.

## The refusals (both builds)

The flag's grammar is validated in **either** build, grammar first, feature
second, so an OFF build diagnoses the same typo the ON build would. A
malformed value is a *usage* error (exit 2):

```
mechanics_cell: --mgis expects <library.so>:<behaviour> (e.g. /path/to/libBehaviour.so:Elasticity); got 'nomad'
```

A well-formed `--mgis` on an `ALOUETTE_WITH_MGIS=OFF` build is **not** an
error: the refusal names the flag and the build option, the built-in path runs
unchanged, and the process exits 0:

```
mechanics_cell: --mgis build/behaviours/Elasticity/src/libBehaviour.so:Elasticity was given, but this build was configured with MFront/MGIS support OFF (ALOUETTE_WITH_MGIS=OFF; reconfigure with -DALOUETTE_WITH_MGIS=ON for the behaviour path). Continuing on the built-in isotropic path.
```

The printed tables on that run are exactly the direct output above. Exit codes
are the house split: **0** success (refusal included), **2** usage error, **1**
runtime failure (a library that fails to load, a failed integration, a solve
that throws; `main` catches and prints the message instead of
`std::terminate`).

## The storage convention (why the table is not literally symmetric)

The 6×6 table is the map from the **true-component** strain vector to the
stress vector, $\sigma_A = \sum_B C^\*_{\text{at}}(A,B)\,\varepsilon_B$.
Contracting the 4th-order tensor with a *symmetric* strain counts every
off-diagonal pair twice, so

$$C^\*_{\text{at}}(A,B) = \nu_B\, C^\*_{\text{tensor}}(A,B),\qquad
  \nu_B = 2 \text{ for the shear slots } B \in \{3,4,5\},\ \nu_B = 1
  \text{ otherwise},$$

and the tensor's **major symmetry** $C(A,B) = C(B,A)$ reads
$C^\*_{\text{at}}(A,B)/\nu_B = C^\*_{\text{at}}(B,A)/\nu_A$; *not*
$C^\*_{\text{at}}(A,B) = C^\*_{\text{at}}(B,A)$. In this example's table,
$C^\*_{xx,xy} = -2.5776\times10^{-3}$ is exactly twice $C^\*_{xy,xx} =
-1.2888\times10^{-3}$ to the solve tolerance (corrected pair:
$4.9\times10^{-11}$ apart here; the `m5.symmetry` check pins the corrected form
at $5.03\times10^{-12}$ on the contrast-100 fixture, where the **raw** spread of
that pair measures $6.47\times10^{-4}$, the factor 2 is the convention, not
physics). The naive raw asymmetry is printed in `m5.symmetry` as a recorded
line and deliberately **not** checked: checking it would turn a convention into
a check.

## What the numbers say, and what they do not

* The disk is **p4m-symmetric, but p4m is not isotropic**. The equalities the
  square's symmetry group forces hold, $C^\*_{xx,xx} = C^\*_{yy,yy}$,
  $C^\*_{xx,yy} = C^\*_{yy,xx}$, and the anti-plane
  $C^\*_{xz,xz} = C^\*_{yz,yz}$, while the two *isotropic-case* in-plane shear
  extractions differ: $C^\*_{xy,xy}/2 = 0.543068352$ and
  $(C^\*_{xx,xx} - C^\*_{xx,yy})/2 = 0.597211342$ differ by **9.07 %**, exactly
  the spread `m5.hs_bounds` measures at contrast 10. The isotropic shear
  bounds are optimal among *isotropic* composites only, so neither extraction
  can be checked against them on this fixture; the check instead asserts strictly
  inside the envelope for the two universal quantities (the plane-strain bulk
  $(C^\*_{xx,xx}+C^\*_{xx,yy})/2 = 1.126870107$ and the anti-plane
  $C^\*_{xz,xz}/2 = 0.607754556$, a scalar conductivity problem) and pins the
  in-plane statements to what is defensible, with an exact laminate witness
  proving the bound genuinely does not apply to the anisotropic shear mode.
* **Some p4m-forbidden entries are not at roundoff.** The table's
  $C^\*_{xx,xy}$/$C^\*_{yy,xy}$ block ($\approx -2.6\times10^{-3}$) and
  $C^\*_{xz,yz}$ ($\approx -3.7\times10^{-3}$) are entries the fixture's mirror
  symmetry forces to zero; `m5.hs_bounds` prints and records every one of them
  and raises FINDING lines above a $10^{-6}$ threshold (measured across its
  four fixtures: the $\{xx,yy\}\times\{xy\}$ block runs
  $6.3\times10^{-4}$–$4.3\times10^{-3}$, the $zz$ row
  $3.2\times10^{-4}$–$4.8\times10^{-3}$, the shear block
  $1.6\times10^{-3}$–$5.3\times10^{-3}$). This is
  an **open solver question with numbers attached**, reported rather than
  absorbed; it is deliberately not checked in the bounds check (whose charter is
  the bounds), and the design note's executed outcome records it.
* **The iteration counts are recorded, not checked.** This fixture converges in
  36–38 iterations, far below the 20000 budget; the count is the printout's
  evidence that the solve was real, and the checked versions of the same
  comparisons are `m5.rank_invariance_*`, `m5.symmetry`, `m5.mean_strain` and
  the MGIS entries.
* **`<varepsilon> = E` is exact at every iteration**: the $k = 0$ mode carries
  the mean constraint, and the check `m5.mean_strain` pins it.

## Parallel (`mpirun`)

The example is **SPMD-safe at any np** up to the 2D ceiling
$\min(N_y, \lfloor N_x/2 \rfloor + 1) = 33$ for default `r2c` (it was run at
np = 1 and np = 4 while this README was written). The driver obtains this
rank's pencil slab via `alouette_examples::make_periodic_state(...)` (wrapping
`make_heffte_backend` with the cell's own transform kind, `FftKind::R2C`), and
the `MechanicsCell` constructor compares the fields' local extents with its
own backend's box and throws on a mismatch, so a decomposition drift is loud,
never a silently misindexed solve. Every value is a function of the **global**
index, and the inclusion count is one `MPI_Allreduce`.

```bash
OMP_NUM_THREADS=1 mpirun -np 4 ./build/examples/mechanics_cell
```

Measured at np = 4 (slab `64 x 16` per rank): the **same** iteration counts
(38/37/37/36/36, the disk is symmetric enough that the count did not move,
and at this contrast Anderson's `MPI_Allreduce` mixing weights do not perturb
it) and the same $C^\*$ at the printed precision. `OMP_NUM_THREADS=1` is not
optional on a small box (see `examples/README.md`).

## Adapt it

* **A different microstructure**: replace `fill_disk` with any rule for the
  voxel fields $(\lambda, \mu)$. It is **data**, not a declaration: no JSON, no
  codegen. (The Mérope/PNG voxel input of example 12 is the M4 scalar path;
  building $C(\phi)$ from a phase field is M6's bridge, deliberately out of
  scope here.)
* **The contrast**: the constants at the top (`kMatrixLambda`, `kInclusionLambda`,
  `kMatrixMu`, `kInclusionMu`). The disk checks run the scaled ladder
  10 / 100 / 10⁴ plus an opposite-sign fixture (`m5.hs_bounds`); leave
  `nu = 0.25` on both phases if you want the characterization fixture's
  degeneracies to keep matching the check references.
* **The operator kind**: `GreenOperatorKind::Continuum` (M4's Classical
  symbol) is the documented **negative control**: moderate contrast already
  exposes its discrete-equilibrium violation and at high contrast it stalls.
  `MechanicsCell` takes it as a constructor argument in place of `WillotHEX1`;
  `m5.classical_negative_control` is the checked version.
* **The reference `C0`**: the direct path derives the midpoint automatically;
  the law path requires it explicitly (D4). Move it to a different value and
  both paths still converge, to a different iteration count.
* **Other loads**: the 2D set is fixed by the constraint ($\varepsilon_{zz}
  \equiv 0$); a *3D* run (`Nz > 1`) has the six loads and the general operator,
  and the checked 3D extension is `m5.three_d`/`m5.three_d_2`.
* **Tolerance and budget**: `kEtaTol` is the knob that trades iterations for
  accuracy; the checked disk value is `1e-8` (Willot's own trade-off), the
  laminate checks use `1e-10`. Do not ask for roundoff: the monitor floors out
  in double precision.
* **A different behaviour**: `--mgis` takes any library MFront compiled;
  the spec is `<library.so>:<behaviour>`, split at the **last** colon (a path
  may contain one, a behaviour name cannot).

## Go deeper

* The checked versions of this example's solves: `tests/test_m5_laminate.cxx`
  (`m5.laminate_exact`, `m5.laminate_teeth`, `m5.antiplane_reduction`,
  `m5.monitor_equilibrium`), `test_m5_bounds.cxx` (`m5.hs_bounds`,
  `m5.contrast_1e4`, `m5.classical_negative_control`, `m5.symmetry`,
  `m5.mean_strain`), `test_m5_eshelby.cxx` (`m5.eshelby`, `m5.checkerboard`),
  `test_m5_three_d.cxx`, `test_m5_rank.cxx` (the rank-invariance entries),
  and, under `ALOUETTE_WITH_MGIS=ON`, `tests/test_m5_mgis.cxx`
  (`mgis.adapter_contract`, `m5.mgis_elastic`, `m5.mgis_conductivity`,
  `m5.nonlinear_laminate`, `m5.newton_quadratic`, `m5.j2_uniaxial`). This
  example prints, the tests assert.
* `docs/DESIGN_M5_ELASTICITY.md`: §2 the problem and the fixed point; §3(a)
  the symbol tables (and the paper's eq. (24) transposition catch); §3(b) why
  voxel-centred, and the teeth's measured blindness condition; §3(c) the
  Nyquist convention and the kind-independent monitor; §3(d) the C0 midpoint
  and what does not transfer from the scalar stability proof; §3(e)–(f) the
  Eshelby and Hashin–Shtrikman references and the dimension trap; §3(g) the
  MGIS conventions (true tensor shear, the 6×6 tangent, `update`'s verified
  direction); §5 decisions D1–D14; §6 the full check table; §9 what M5
  explicitly does not do.
* `include/alouette/homogenization/mechanics/MechanicsCell.h`,
  `GreenOperator.h`, `LocalLaw.h`, the API and the seam; the MGIS side is
  `include/alouette/materials/MgisLaw.h` (and `MgisProperty.h` for the M4
  thermal consumption, example 12's `--conductivity`).
* `examples/12_thermal_cell/`, the scalar (M4) sibling: same skeleton, same
  probe discipline, and the `--conductivity` flag that consumes an MFront
  **material property** where this example consumes a **behaviour**.

## Python mirror

`mechanics_cell.py` runs the same 2D 25%-area Willot disk problem through
`with alouette.session():`, `Grid`, `FieldState.periodic(grid, fft="r2c")`,
`IsotropicLaw`, and `MechanicsCell.effective_stiffness(...)`.

```bash
source ./envAlouette.sh build
OMP_NUM_THREADS=1 python3 examples/13_mechanics_cell/mechanics_cell.py
OMP_NUM_THREADS=1 python3 examples/13_mechanics_cell/mechanics_cell.py 5   # smoke override
```

`argv[1]` overrides `max_iter` (default `20000`) for `examples.python_smoke`.
When `max_iter` is too small for convergence (such as `5`), the script catches
the solver's non-convergence `RuntimeError`, prints `converged=False`, and exits
`0`. The `--mgis` path remains C++-only because `MgisLaw` is Host-only C++.
