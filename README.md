# Alouette

A **Fourier-spectral solver for phase-field microstructure evolution and FFT-based
homogenization**, with MFront/MGIS constitutive behaviours.

Alouette is built for one job: simulate how microstructure evolves in a **periodic** domain,
fast, at scale, and with **evidence** that the numbers are right. Free energies are declared
in JSON and differentiated symbolically by sympy — no derivative is ever hand-coded, because
a hand-coded derivative is a silent bug that produces plausible-looking physics.

- **Physics** — Cahn–Hilliard, multi-phase grain growth (multi-order-parameter Allen–Cahn),
  grand-potential (KKS/Plapp); then steady thermal homogenization and elastic homogenization.
- **Method** — pseudospectral (FFT) in space, stabilized semi-implicit in time, 2/3-rule
  dealiasing, finite-difference Green operators for mechanics.
- **Stack** — C++20 · MPI with heFFTe pencil decomposition · Kokkos for portability ·
  heFFTe + FFTW3 · sympy codegen · MFront/MGIS behaviours.
- **Output** — ParaView `.vti` / parallel `.pvti` / `.pvd`, plus parallel-HDF5
  checkpoint/restart.

---

## What it solves

**Cahn–Hilliard** (conserved order parameter, e.g. spinodal decomposition):

```
dc/dt = div( M grad( f'(c) - kappa lap c ) )
```

**Allen–Cahn** (non-conserved, e.g. grain growth with several order parameters):

```
dphi_a/dt = -M_a ( f'(phi_a) - kappa_a lap phi_a )
```

**Grand-potential** (alloy solidification without artificial solute trapping, M3): the
dynamical variable is the chemical potential `mu` rather than the composition, and the
interface is a mixture of phases tied by local equilibrium
`mu_alpha(c_alpha) = mu_beta(c_beta)`. See `docs/DESIGN_M3_GRAND_POTENTIAL.md`.

The declared Lyapunov functional is the Helmholtz free energy

```
F = integral [ f(u) + sum_a (kappa_a / 2) |grad u_a|^2 ] dV
```

evaluated **spectrally** (Parseval), so it is exact for a periodic band-limited field rather
than a finite-difference approximation with a wrap-around seam.

Time integration is the **stabilized semi-implicit** scheme, the default:

```
phi_hat^{n+1} = [ (1 + S dt) phi_hat^n + dt N_hat^n ] / [ 1 + dt (S - L_hat) ]
```

`S` damps the **nonlinear** term; it is a heuristic, *not* an unconditional stability
switch — increasing `S` actually weakens the linear damping. `AdamsBashforthMoulton`
(Marlin's scheme) is available and is first order in practice, regardless of its
`predictor_order`.

---

## Quick start

```bash
# 1. Activate the spack environment and point CMake at its view (see AGENTS.md).
source /tmp/alouette_env.sh
export CMAKE_PREFIX_PATH=$PWD/.spack-env/view:$CMAKE_PREFIX_PATH

# 2. Configure, build, test.
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build --output-on-failure      # 51 tests, ~5 min
```

Run a simulation and look at it:

```bash
./build/src/alouette phase_field_run --model free_energies/spinodal_ch.json \
    --steps 2000 --dt 0.05 --snapshot-every 50 --out out

./scripts/verify_vti.sh out        # independent check with the REAL VTK reader
paraview out/spinodal_ch.pvd       # then open it
```

One test, verbosely:

```bash
ctest --test-dir build -R fft.roundtrip -V
```

Multi-rank runs need `OMP_NUM_THREADS=1` (otherwise Kokkos spawns `nproc` threads in every
rank), and `--oversubscribe` beyond the physical core count:

```bash
OMP_NUM_THREADS=1 mpirun --oversubscribe -np 4 ./build/src/alouette phase_field_run \
    --model free_energies/spinodal_ch.json --steps 200 --dt 0.05 --out out_np4
```

Long runs can checkpoint and restart, portably across rank counts:

```bash
./build/src/alouette phase_field_run --model free_energies/spinodal_ch.json \
    --steps 1000 --dt 0.05 --checkpoint-every 100 --checkpoint run.h5 --out out
./build/src/alouette phase_field_run --model free_energies/spinodal_ch.json \
    --steps 1000 --dt 0.05 --restart run.h5 --out out2
```

---

## Adding a free energy

This is the intended extension path, and it does not require writing physics code. Drop a
JSON into `free_energies/` and add one line to `src/CMakeLists.txt`:

```json
{
  "name": "spinodal_ch",
  "nonconserved": [],
  "conserved": ["phi"],
  "parameters": { "kappa": 1.0, "M": 1.0, "S": 4.0 },
  "helmholtz": "(phi**2 - 1)**2 / 4",
  "gradient_coeff": { "phi": "kappa" },
  "mobility": { "phi": "M" },
  "stabilization": { "phi": "S" }
}
```

The codegen (`tools/codegen_free_energy.py`) differentiates `helmholtz` with sympy, applies
common-subexpression elimination, and emits a `Model` subclass implementing the interface in
`include/alouette/models/Model.h`. It **refuses** what it cannot verify — an undeclared
symbol in `helmholtz` is a typo that would otherwise compile into a model with no driving
force, so it is an error, not a warning.

Validate a declaration without building:

```bash
python3 tools/codegen_free_energy.py free_energies/kks_two_phase.json --check
```

---

## Architecture

```
core  ->  fft  ->  models | thermal | mechanics  ->  time  ->  io  ->  cli
```

- **`core/`** — `Field<T>` (owning 3D storage behind a pimpl, so no backend type leaks),
  `SpectralGrid` (wave numbers and the spectral derivative), `Runtime` (MPI/Kokkos lifecycle
  with ownership tracking).
- **`fft/`** — `FftBackend`, an abstract c2c transform interface, and `HeffteBackendC2C`, the
  only place that knows about heFFTe. Pencil decomposition, split along y for 2D and along
  **two axes** for 3D when a single axis is too short.
- **`models/`** — the `Model` interface, plus **generated** implementations. One integrator,
  one codegen and one FFT layer serve both 2D and 3D: 3D is the general case and 2D is
  `Nz = 1`.
- **`time/`** — `StabilizedSemiImplicit` (default, and the base class holding the FFT
  plumbing, dealiasing and the spectral Lyapunov) and `AdamsBashforthMoulton`.
- **`io/`** — `OutputSeries` (the user-facing snapshot API), hand-written VTK writers,
  parallel-HDF5 checkpoints.
- **`cli/`** — the `alouette` executable.

Adding a *kind* of PDE is a new class behind the interface — never a change to the
integrator or the FFT layer.

---

## How correctness is established

This is the part that distinguishes the project, so it is worth stating plainly.

**Every physically significant test prints what it computed**, not just PASS/FAIL. A gate
that only prints PASS hides a slow drift or a sign error behind a loose tolerance:

```
GOLD spinodal.peak_rate_sigma   computed=1.99900044847  reference=2  rel=5.00e-04 ok
GOLD ac_shrink.r2_slope         computed=-2.03615437241 reference=-2 rel=1.81e-02 ok
GOLD pfhub_bm1.F_at_t5_M5       computed=316.431334113  reference=316.434 rel=8.42e-06 ok
```

**Every reference must be defensible** — an analytic result, an independently recomputed
number, or a published benchmark. "What the code printed last time" is not a reference; where
it is used anyway, it says so and the tolerance is tied to the discretisation error that
justifies it.

**Negative controls.** A test that only checks the code does the right thing cannot detect a
test that checks nothing. Where a property is claimed, something is made to fail it: the
Lyapunov monotonicity gate is paired with an Allen–Cahn run at `S = 0` that *must* increase;
the parallel decomposition is paired with a deliberately broken offset that *must* differ;
the VTK verification script is paired with a corrupted mosaic that *must* be rejected.

**Claims that can rot are gates.** `scripts/check_docs.sh` fails on any Doxygen warning.
`scripts/check_codegen_baseline.sh` fails if the codegen output changes for existing
declarations. `scripts/check_codegen_refusals.sh` fails if a refusal stops firing.

---

## Status

**M0–M2 closed; M3 in progress.** `ctest` is **51/51** (~5 min), warning-free under
`-Wall -Wextra`.

| | |
|---|---|
| M0–M1 | 2D serial Cahn–Hilliard and multi-OP Allen–Cahn, free energies generated from JSON; PFHub BM1(a) regression |
| M2 | heFFTe pencil decomposition — `np ∈ {1,2,4,8}` reproduce the serial anchors **bit-for-bit**; 3D CH/AC; parallel `.pvti`; HDF5 checkpoint/restart |
| M2 (amended) | two-axis 3D decomposition lifted the rank ceiling from `np ≤ Nz` to `np ≤ min(Ny·Nz, Nx·Nz, Nx·Ny)` |
| M3 | grand-potential — design approved, schema and codegen refusals landed; Model emission next |
| M4–M8 | thermal homogenization, elasticity + MGIS, effective properties, GPU, Python interface |

**Explicitly not claimed.** There is no GPU on the development machine and only 4 physical
cores, so the GPU path (M7) and the thousands-of-cores weak-scaling gate are **open and
unclaimed**. Two further gaps are documented rather than hidden: a two-axis decomposition
cannot yet be written to `.pvti`, and a 2D run is capped at `min(Nx, Ny)` ranks
(`docs/HEFFTE_LIMITATION.md`).

**Licence.** GPL-3.0-or-later — `LICENSE` at the root, and every source file carries an
`SPDX-License-Identifier` line. FFTW3 (GPLv2+), the default heFFTe CPU backend, is what
forces the GPL family; Kokkos (Apache-2.0) is GPLv3-compatible but not GPLv2, which pins
the version. If the license ever changes to permissive, the heFFTe backend must switch to
`stock`/`+mkl` and drop FFTW.

---

## Benchmarks

Cross-validation against **other codes** lives in `benchmarks/`, separate from the gates in
`tests/`. These are not gates: the reference is another code's published output, which is
exactly what makes them worth having and also what makes them noisy.

```bash
# 01a — Marlin's 01_spinodal_decomposition (= PFHub Benchmark 1a), gated
./build/benchmarks/alouette_1a alouette_1a.csv 0.01 100
python3 benchmarks/01_spinodal_decomposition/compare.py alouette_1a.csv

# 02a — Ostwald ripening, runnable but not gated (coarsening is chaotic)
./build/benchmarks/alouette_2a alouette_2a.csv 0.005 10 abm
python3 benchmarks/02_ostwald_ripening/compare_2a.py alouette_2a.csv
```

See `benchmarks/README.md` for how agreement is judged — early-time tight, late-time "inside
the spread of the reference codes".

---

## Documentation

Every source file opens with a Doxygen header recording *why* the code is the way it is,
usually including the failure that motivated it. Build the API docs with:

```bash
doxygen Doxyfile                          # -> build/doxygen/html/
doxygen Doxyfile 2>&1 | grep -i warning   # the intent is zero; scripts/check_docs.sh gates it
```

| Document | What it is |
|---|---|
| [`docs/README.md`](docs/README.md) | **The map** — which document is authoritative for what, and which findings are open |
| [`docs/DEVELOPMENT_PLAN.md`](docs/DEVELOPMENT_PLAN.md) | **The implementation contract** — milestones M0–M8 with numbered exit gates |
| [`AGENTS.md`](AGENTS.md) | Orientation: environment facts, build/test commands, conventions, measured gotchas |
| [`docs/DESIGN_M3_GRAND_POTENTIAL.md`](docs/DESIGN_M3_GRAND_POTENTIAL.md) | The M3 design note and validation strategy |
| [`docs/HEFFTE_LIMITATION.md`](docs/HEFFTE_LIMITATION.md) | The rank ceiling, measured, with its residual gaps |
| [`docs/CODE_AUDIT.md`](docs/CODE_AUDIT.md) | Code audit — findings and their current status |
| [`docs/AUDIT_FFT_AND_PHYSICS.md`](docs/AUDIT_FFT_AND_PHYSICS.md) | Physics/FFT/deployment audit, with the reproduced baseline |
| [`docs/PLAN_REVIEW.md`](docs/PLAN_REVIEW.md) | Historical review; not a contract |

---

## References

The formulation and the cross-validation targets, all of them other people's work:

- **KKS** — S. G. Kim, W. T. Kim, T. Suzuki, *Phase-field model for binary alloys*,
  Phys. Rev. E **60**, 7186 (1999).
- **Plapp** — M. Plapp, *Unified derivation of phase-field models for alloy solidification
  from a grand-potential functional*, Phys. Rev. E **84**, 031601 (2011).
- **Aagesen et al.** — *Grand-potential-based phase-field model for multiple phases, grains,
  and chemical components*, Phys. Rev. E **98**, 023309 (2018).
- **Aagesen, Schwen & Tonks** — *Phase-field modeling of fission gas bubble growth on grain
  boundaries and triple junctions in UO₂ nuclear fuel*, Comput. Mater. Sci. **161**, 35 (2019).
- **Zhang, Warren & Voorhees** — *Nonequilibrium thermodynamic foundation of the
  grand-potential phase field model*, Phys. Rev. E **111**, L022104 (2025).
- **Marlin** (formerly Swift, `idaholab/marlin`) — source of the benchmark cases and the ABM
  scheme. LGPL-2.1. Not a dependency.
- **PFHub / CHiMaD** — the NIST-coordinated phase-field benchmark problems, and the
  community *Phase Field Method Recommended Practices* guide.

This project is standalone: it does not link MOOSE, libTorch, MFEM or AMITEX.
