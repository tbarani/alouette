# Alouette

<p align="center">
  <img src="assets/alouette-logo-ocean.png" alt="Alouette, a lark with phase-field domains in Ocean colors" width="420">
</p>

Alouette is a C++ and Python toolkit for simulating microstructure evolution
and computing effective material properties. It uses distributed FFTs on
periodic grids and a separate finite-volume solver for heat conduction and
thermally driven pore migration with mixed boundary conditions.

It does one job: simulate how microstructure evolves in a periodic domain, in parallel, and
with evidence that the numbers are right. Analytical free-energy models are declared
in JSON and differentiated symbolically by sympy. Coupled PDE models also have
handwritten assembly and constitutive algebra, covered by dedicated checks.

- **Physics.** Cahn–Hilliard, multi-phase grain growth (multi-order-parameter Allen–Cahn),
  grand-potential (KKS/Plapp), coupled thermal/phase-field with latent heat. Steady
  thermal homogenization ships: the effective conductivity of periodic voxel cells,
  with the exact discrete answer on laminates and Hashin–Shtrikman–bounded inclusions.
  Elastic homogenization (built-in isotropic laws and optional MFront/MGIS) and
  the microstructure-to-effective-properties pipeline are also implemented.
  Fission-gas and pore-migration models have dedicated drivers and validation notes.
- **Method.** Pseudospectral (FFT) in space, stabilized semi-implicit in time, 2/3-rule
  legacy 2/3 truncation/filtering, finite-difference Green operators for mechanics.
  The legacy filter is not alias-free cubic evaluation; its retained alias is tested.
- **Stack.** C++20, MPI (heFFTe pencil decomposition over FFTW3), Kokkos for portability,
  sympy codegen, MFront/MGIS behaviours.
- **Output.** ParaView `.vti`, parallel `.pvti` and `.pvd`, plus parallel-HDF5
  checkpoint/restart.

---

## What it solves

| Workflow | Capabilities | Start here |
|---|---|---|
| **Periodic phase-field evolution** | 2D and 3D FFT-based solvers for Cahn–Hilliard, multi-order-parameter Allen–Cahn grain growth, and grand-potential models. Also includes coupled thermal phase-field, fission-gas, and periodic pore-migration models. | [Spinodal decomposition](examples/01_spinodal_decomposition/README.md), [phase-field theory](docs/THEORY_PHASE_FIELD.md) |
| **Mixed-boundary heat and pore migration** | Cell-centered Cartesian finite volumes, with a 2D pore driver for insulated side faces and temperature and equilibrium-potential reservoirs at the ends. The `joint-test6` scheme solves phase and potential together, then updates steady heat with latent heating and reconstructs density. | [Boundary pore example](examples/18_boundary_pore/README.md), [boundary solver status](docs/STATUS_NONPERIODIC_BC_2026-11-16.md) |
| **Periodic homogenization** | Compute effective thermal conductivity and elastic stiffness on voxel grids. Use measured or generated voxel structures, or map evolving phase fields to local properties and track the effective response. Built-in laws do not require MGIS; optional MFront/MGIS support adds constitutive behaviours and material properties. | [Thermal cell](examples/12_thermal_cell/README.md), [mechanics cell](examples/13_mechanics_cell/README.md), [effective properties](examples/14_effective_properties/README.md) |

```
dc/dt = div( M grad( f'(c) - kappa lap c ) )
```

**Allen–Cahn** (non-conserved, e.g. grain growth with several order parameters):

```
dphi_a/dt = -M_a ( f'(phi_a) - kappa_a lap phi_a )
```

**Grand-potential** (M3): the conserved dynamical variable is the composition;
the chemical potential `mu` is recovered from the local constitutive law. The
interface is a mixture of phases tied by local equilibrium
`mu_alpha(c_alpha) = mu_beta(c_beta)`. See
`docs/DESIGN_M3_GRAND_POTENTIAL.md`.

**Coupled thermal / phase-field** (solidification with latent heat): the order parameter
relaxes at fixed temperature while the heat equation transports an enthalpy `H`, and the
temperature is recovered from it pointwise:

```
d_phi/dt = -L_phi ( df/dphi|_T - kappa lap phi )
d_H/dt   = div( alpha(phi) grad T ),    T = (H + S_L h(phi)) / c_p
```

`alpha(phi)` interpolates the per-phase conductivities with `h(phi) = phi^2(3-2phi)`. The
latent sign is derived rather than guessed. The conserved energy is `e = f - T df/dT`, so
`H = c_p T - S_L h(phi)` and freezing releases heat. The first implementation carried the
opposite sign, and the feedback loop it created was documented as a model property, a
"mobility ceiling", until the derivation said otherwise
(`docs/DESIGN_THERMAL_LATENT_SIGN.md`).

Energy diagnostics assemble the model's bulk and gradient terms:

```
F = integral [ f(u) + sum_a (kappa_a / 2) |grad u_a|^2 ] dV
```

evaluated **spectrally** (Parseval), so it is exact for a periodic band-limited field rather
than a finite-difference approximation with a wrap-around seam.
Energy decrease is checked for the applicable closed gradient-flow models, not
promised for every coupled or externally forced formulation.

Time integration is the **stabilized semi-implicit** scheme, the default:

```
phi_hat^{n+1} = [ (1 + S dt) phi_hat^n + dt N_hat^n ] / [ 1 + dt (S - L_hat) ]
```

`S` damps the **nonlinear** term. It is a heuristic, *not* an unconditional stability switch.
Increasing `S` actually weakens the linear damping. `AdamsBashforthMoulton` (Marlin's scheme)
is available and is first order in practice, regardless of its `predictor_order`.

---

## Quick start

```bash
# With the repository's Spack environment installed (see AGENTS.md):
# activate it and set view-first dependency discovery / the env Python.
source ./envAlouette.sh
export OMP_NUM_THREADS=1

### Build

Use [Spack](https://spack.io/) with the provided [environment](spack.yaml).
If `spack` is not on `PATH`, add its `bin` directory first. Install the
environment once per checkout, then source `envAlouette.sh` in each new shell
to set up the dependency paths and the build-tree Python module:

```bash
spack -e . install
source ./envAlouette.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
cmake --build build --target run-ctest           # serial bulk, then MPI checks
```

Use `-DALOUETTE_BUILD_PYTHON=OFF` for a C++-only build (SymPy is still
needed). MGIS integration is off by default, even though the supplied Spack
environment includes TFEL and MGIS. To enable it, configure a separate build
with `-DALOUETTE_WITH_MGIS=ON`; see the [build notes](AGENTS.md#build--test-verified)
for CMake package discovery.

### Run periodic spinodal decomposition

```bash
./build/src/alouette --help
./build/src/alouette --version
./build/src/alouette phase_field_run --model free_energies/spinodal_ch.json \
    --steps 2000 --dt 0.05 --snapshot-every 50 --out out

./scripts/verify_vti.sh out        # independent check with the REAL VTK reader
paraview out/spinodal_ch.pvd
```

Open `out_spinodal/spinodal_ch.pvd` in ParaView. For MPI, put `mpirun -np 4`
before `./build/src/alouette`, use a separate output directory, and keep
`OMP_NUM_THREADS=1` to avoid launching a full team of threads on each rank.

### Run periodic CH/AC on one CUDA device

With an `ALOUETTE_WITH_GPU=ON` build and a visible device:

```bash
source envAlouette.sh build-gpu
./build-gpu/src/alouette phase_field_run --model free_energies/spinodal_ch.json \
    --execution cuda --steps 20 --dt 0.01 --snapshot-every 10 \
    --snapshot-bulk-energy --out out_cuda --checkpoint out_cuda/state.h5
```

`--execution host` remains the default. CUDA in `phase_field_run` supports
single-rank stabilized periodic CH/AC with either FFT kind; it does not yet
support distributed FFTs, ABM, or CUDA execution from Python. To restart,
pass `--restart out_cuda/state.h5` and use the same model, grid and timestep.
The checkpoint can be read by either execution backend. For a 3D run, set
`Nz` and `Lz` in the model declaration's `grid` object. See the
[G6 validation record](docs/evidence/gpu_2026-11-18/G6_PROGRESS.md).

Distributed CUDA runs reuse the same Host pencil decomposition. On one shared GPU
(correctness testing only, no scaling claim), prefix with `mpirun -np 4` and add
`--execution cuda --cuda-share-device`; `--cuda-transport staged|aware` selects the
heFFTe reshape buffer policy (default `staged`). See the
[G7 validation record](docs/evidence/gpu_2026-11-18/G7_PROGRESS.md).

### Try the mixed-boundary pore solver

```bash
OMP_NUM_THREADS=1 ./build/src/alouette boundary_pore_run \
  --scheme joint-test6 --steps 2 --out out_pore
```

This is a quick check of the solver and output, not a resolved migration
calculation. Inspect `out_pore/pore_bc.pvd` and `out_pore/diagnostics.csv`.
For geometry, restart settings, and a longer runnable setup, see the
[boundary pore example](examples/18_boundary_pore/README.md).

## Python

Use the same Python environment that built the extension. If you did not
source `envAlouette.sh`, add the module directory to `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD/build/python${PYTHONPATH:+:$PYTHONPATH}"
OMP_NUM_THREADS=1 python3 examples/11_python_bindings/run.py
```

Runs can checkpoint and restart across supported rank counts:

```bash
OMP_NUM_THREADS=1 ctest --test-dir build -R '^fft\.roundtrip$' --output-on-failure
cmake --build build --target run-ctest
```

Restart requires matching physics, scheme/filter and timestep settings. Supported
changes require explicit permissions; ABM restart additionally requires an
acknowledged history reset. See [checkpoint identity](docs/DESIGN_PHYSICS_IDENTITY.md).
All three CLI drivers write `<output-directory>/run_manifest.json`, recording
resolved settings and limited embedded build provenance—not a reproducible-build
certificate ([contract](docs/DESIGN_RUN_MANIFEST.md)).

Numeric CLI flags consume the entire token and check range/domain. Counts are
non-negative decimal integers; `--dt` is positive and finite; pore `--substeps`
is a positive `int`; `--seed` must fit `unsigned`. Trailing junk, whitespace,
overflow, NaN/Inf and silent integer wrapping are refused with exit code 2.
`--help` and `--version` also work after any of the three command names and do
not initialize MPI/Kokkos. An allocation-free `--dry-run` is not implemented.

The same solver runs from Python (env interpreter; see "Python interface" below):

In the [November 2026 performance comparison](docs/evidence/performance_2026-11-17/FULL_CASE_C082C45_VALIDATION.md),
both builds completed **10,000 steps** of the **25 µm-diameter** mixed-boundary
pore case on a **200 × 2400** grid with **32 MPI ranks**. Elapsed time fell from
**6,978 s to 4,412 s (1.58× observed)**. The baseline experienced more host
contention, so this is not a matched-load speedup. All seven final checkpoint
fields agreed within **8.24 × 10⁻¹³** relative to their respective baseline field
maxima. This is numerical agreement between builds, not bitwise identity or
physical validation. The regression retry passed **277/277** tests in the
default build and **289/289** with MGIS.

## Developer resources

- [Documentation index](docs/README.md): numerical methods, design decisions,
  verification records, and limitations.
- [Unified theory](docs/THEORY_ALOUETTE.md) and [user manual](docs/USER_MANUAL.md):
  the whole code in two pages, linking the detailed notes.
- [Adding a free energy](examples/10_new_free_energy/README.md): declare a
  model in [`free_energies/`](free_energies/) and rebuild. SymPy generates the
  derivatives for these JSON-defined models.
- [C++ public headers](include/alouette/), [implementation](src/), and
  [developer build notes](AGENTS.md). Run `doxygen Doxyfile` to generate the
  local API reference.

Runnable, documented drivers live in `examples/`, one directory each with a
`README.md` presenting the physics, the equations solved, and what to change.
Dedicated physics checks live in `tests/`; some examples are also smoke-tested.
`examples/README.md` is the index and the seven-step
skeleton they all share. Python mirrors and Python-only examples are listed there;
the thermal cell solver is exposed to Python too.

```bash
./build/examples/spinodal_decomposition            # the minimal complete workflow
./build/examples/coupled_thermal                   # a seed that grows, with T in the frames
OMP_NUM_THREADS=1 mpirun -np 4 ./build/examples/parallel_output out_np4 600
./scripts/verify_vti.sh out_np4                   # the real VTK reader, not a text scan

export PYTHONPATH=$PWD/build/python                # the same example from Python
python examples/01_spinodal_decomposition/spinodal_decomposition.py
```

---

## Python interface

The same solver is importable: `import alouette` from the interpreter selected by
CMake (the Spack-environment Python in this build). Its ABI and NumPy must match
the built extension; mixing interpreters is unsupported. Live, zero-copy numpy views of
every field, initial conditions built in numpy, per-step analysis without touching disk
or rebuilding. The binding adds no arithmetic: its equivalence checks are bit-identical
against the C++ solver.

```python
import alouette, numpy as np
alouette.init()
model  = alouette.Model("spinodal_ch")
grid   = alouette.Grid(nx=64, ny=64, lx=2*np.pi, ly=2*np.pi)
solver = alouette.Solver(grid, model, dt=0.05)     # or ThermalPhaseField(**params)
solver.set_field(0, np.full((1, 64, 64), 0.3))     # global (Nz, Ny, Nx)
for _ in range(100):
    solver.step()
print(solver.lyapunov())
out = alouette.OutputSeries("out_py", "run", solver)
out.add("phi", 0)
out.write(solver.time())
del out, solver                                 # release runtime-owning objects
alouette.finalize()
```

`examples/11_python_bindings/run.py` is the guided tour. What matters when writing
scripts:

- **SPMD**: `mpirun -x OMP_NUM_THREADS=1 -np 4 python script.py` runs one interpreter per
  rank; `step`, `lyapunov`, `gather`, `write` and `save_checkpoint` are collective. Branch
  only around the use of results, never around the calls.
- **One array convention, `(Nz, Ny, Nx)`**, for `field()` views, `set_field`, `gather` and
  checkpoints; a 2D problem is `Nz = 1`.
- **`finalize()` is strict**. It refuses while a solver or an output series is still alive.
- The checked surface is `tests/python/` (ctest `m8.*`): bit-exact np-invariance, cross-np
  checkpoint restart, the real VTK reader on Python-written frames, the Python-vs-CLI
  comparison, and the embedding/shutdown contract.

Python-defined free energies are deliberately out of scope, adding a free energy stays
"drop a JSON in `free_energies/`, rebuild", and so is pip packaging: run from the build
tree.

---

## Adding a free energy

This is the intended extension path, and it does not require writing physics code. Drop a
JSON into `free_energies/` and rebuild. `src/CMakeLists.txt` globs the directory and the
model registry is regenerated from it, so no CMake edit is needed.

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
`include/alouette/models/Model.h`. It **refuses** what it cannot verify. An undeclared symbol in
`helmholtz` is a typo that would otherwise compile into a model with no driving force, so it is
an error rather than a warning.

Validate a declaration without building:

```bash
python3 tools/codegen_free_energy.py free_energies/kks_two_phase.json --check
```

---

## Architecture

```
core  ->  fft  ->  models | thermal | mechanics  ->  time  ->  io  ->  cli
```

- **`core/`.** `Field<T>` (owning 3D storage behind a pimpl, so no backend type leaks),
  `SpectralGrid` (wave numbers and the spectral derivative), `Runtime` (MPI/Kokkos lifecycle
  with ownership tracking).
- **`fft/`.** `FftBackend`, an abstract c2c transform interface, and `HeffteBackendC2C`, the
  only place that knows about heFFTe. Pencil decomposition, split along y for 2D and along
  **two axes** for 3D when a single axis is too short.
- **`models/`.** The `Model` interface, **generated** implementations, and
  `ThermalPhaseField`, the first hand-written model. One integrator, one codegen and one FFT
  layer serve both 2D and 3D: 3D is the general case and 2D is `Nz = 1`.
- **`time/`.** `StabilizedSemiImplicit` (the default, and the base class holding the FFT
  plumbing, dealiasing and the spectral Lyapunov) and `AdamsBashforthMoulton`.
- **`io/`.** `OutputSeries` (the user-facing snapshot API), hand-written VTK writers,
  parallel-HDF5 checkpoints.
- **`cli/`.** The `alouette` executable.
- **`python/`** (M8). The pybind11 binding: a leaf that links the whole core and never the
  reverse (no `pybind11.h` outside `src/python/`). It adds no arithmetic: the same C++
  objects, driven from scripts.

Adding a *kind* of PDE is a new class behind the interface. Never a change to the integrator or
the FFT layer.

---

## How correctness is established

**Every physically significant test prints what it computed**, not just PASS/FAIL. A check that
only prints PASS hides a slow drift or a sign error behind a loose tolerance:

```
GOLD spinodal.peak_rate_sigma   computed=1.99900044847  reference=2  rel=5.00e-04 ok
GOLD ac_shrink.r2_slope         computed=-2.03615437241 reference=-2 rel=1.81e-02 ok
GOLD pfhub_bm1.F_at_t5_M5       computed=316.431334113  reference=316.434 rel=8.42e-06 ok
```

**Every reference must be defensible**: an analytic result, an independently recomputed number,
or a published benchmark. "What the code printed last time" is not a reference. Where it is used
anyway, the comment says so and the tolerance is tied to the discretisation error that justifies
it.

**Negative controls.** A check that cannot fail is not evidence. Where a property is claimed,
something is made to fail it. The Lyapunov monotonicity check is paired with an Allen–Cahn run
at `S = 0` that *must* increase; the parallel decomposition is paired with a deliberately
broken offset that *must* differ; the VTK verification script is paired with a corrupted
mosaic that *must* be rejected.

**Claims that can rot are checks.** `scripts/check_docs.sh` fails on any Doxygen warning.
`scripts/check_codegen_baseline.sh` fails if the codegen output changes for existing
declarations. `scripts/check_codegen_refusals.sh` fails if a refusal stops firing.

---

## Status

**M0–M2 closed; M3–M6, M8, voxel input and the coupled-model implementations have
dedicated checks.** Consult [the documentation index](docs/README.md) for the
measured scope, historical suite records and unresolved findings. Test counts and
timings depend on configuration/revision; historical green totals are not a claim
that the current full suite was re-run. The audit branch's targeted results and
pre-existing archive-hash qualification are recorded in
[the identity contract](docs/DESIGN_PHYSICS_IDENTITY.md).

| | |
|---|---|
| M0–M1 | 2D serial Cahn–Hilliard and multi-OP Allen–Cahn, free energies generated from JSON; PFHub BM1(a) regression |
| M2 | heFFTe pencil decomposition, where `np ∈ {1,2,4,8}` reproduce the serial anchors **bit-for-bit**; 3D CH/AC; parallel `.pvti`; HDF5 checkpoint/restart |
| M2 (amended) | two-axis 3D decomposition lifted the rank ceiling from `np ≤ Nz` to `np ≤ min(Ny·Nz, Nx·Nz, Nx·Ny)` |
| M3 | grand-potential, checked 2D first, audited against an external test-suite specification; what is established and what remains (CLI diagnostics, two conformance items, the spatial half of TI-04, the CI tiers) are recorded in `docs/M3_CONFORMANCE_AUDIT.md` |
| Thermal / phase-field | coupled thermal/phase-field with latent heat and a phase-dependent conductivity, checked by its own tests; the 1D Stefan case closes as a machinery validation, its physical closing recorded as an open item |
| M8 | the Python interface: live zero-copy numpy views, SPMD collectives, bit-exact rank invariance, the real VTK reader on Python-written frames |
| M4 | steady thermal homogenization: the Willot FD Green operator (the exact inverse of the 5/7-point scheme), the derived harmonic face rule (laminate-exact), Anderson acceleration; checks include the classical-operator negative control and the anisotropic monitor |
| Voxel input | Mérope voxelizations AND grayscale PNG label images load into the cell solver (`Zone.vtk` + `Coeffs.txt`, the AMITEX thermal workflow; `.png` for segmented microstructures): both formats specified from the real sources, the readers cross-validated against the real VTK reader and PIL, the pipeline checks landing on the pinned laminate physics, and the whole path also runs from Python with a per-phase characteristics summary |
| M5–M6 | elastic homogenization with optional MGIS; microstructure-to-effective-properties pipeline |
| M7 | GPU implementation and runtime validation remain open |

**Explicitly not claimed.** There is no GPU on the development machine and only 4 physical
cores, so the GPU path (M7) and the thousands-of-cores weak-scaling check are **open and
unclaimed**. Two further gaps are documented rather than hidden: a two-axis decomposition cannot
yet be written to `.pvti`, and a 2D run has a representation-dependent rank ceiling:
`min(Ny, Nx/2+1)` for default r2c, `min(Nx, Ny)` for c2c
(`docs/DESIGN_R2C.md`, `docs/HEFFTE_LIMITATION.md`).

**Licence.** GPL-3.0-or-later: `LICENSE` at the root, and every source file carries an
`SPDX-License-Identifier` line. FFTW3 (GPLv2+), the default heFFTe CPU backend, is what forces
the GPL family. Kokkos (Apache-2.0) is GPLv3-compatible but not GPLv2, which pins the version.
If the license ever changes to permissive, the heFFTe backend must switch to `stock`/`+mkl` and
drop FFTW.

---

## Benchmarks

Cross-validation against **other codes** lives in `benchmarks/`, separate from the checks in
`tests/`. These are not checks. The reference is another code's published output, which is
exactly what makes them worth having and also what makes them noisy.

```bash
# 01a (checked): Marlin's 01_spinodal_decomposition, which is PFHub Benchmark 1a
./build/benchmarks/alouette_1a alouette_1a.csv 0.01 100
python3 benchmarks/01_spinodal_decomposition/compare.py alouette_1a.csv

# 02a (runnable, not checked): Ostwald ripening, where coarsening is chaotic
./build/benchmarks/alouette_2a alouette_2a.csv 0.005 10 abm
python3 benchmarks/02_ostwald_ripening/compare_2a.py alouette_2a.csv
```

See `benchmarks/README.md` for how agreement is judged: early-time tight, late-time "inside the
spread of the reference codes".

---

## Documentation

Every source file opens with a Doxygen header recording *why* the code is the way it is,
usually including the failure that motivated it. Build the API docs with:

```bash
doxygen Doxyfile                          # -> build/doxygen/html/
doxygen Doxyfile 2>&1 | grep -i warning   # the intent is zero; scripts/check_docs.sh checks it
```

| Document | What it is |
|---|---|
| [`docs/README.md`](docs/README.md) | **The map.** Which document is authoritative for what, and which findings are open |
| [`docs/DEVELOPMENT_PLAN.md`](docs/DEVELOPMENT_PLAN.md) | **The implementation contract.** Milestones M0–M8 with numbered exit checks |
| [`AGENTS.md`](AGENTS.md) | Orientation: environment facts, build/test commands, conventions, measured gotchas |
| [`docs/DESIGN_M3_GRAND_POTENTIAL.md`](docs/DESIGN_M3_GRAND_POTENTIAL.md) | The M3 design note and validation strategy |
| [`docs/M3_CONFORMANCE_AUDIT.md`](docs/M3_CONFORMANCE_AUDIT.md) | **The M3 authority.** What is and is not established, every open item with its reason |
| [`docs/DESIGN_THERMAL_LATENT_SIGN.md`](docs/DESIGN_THERMAL_LATENT_SIGN.md) | The latent-heat sign: derivation, the "mobility ceiling" it explained, and the executed fix |
| [`docs/HEFFTE_LIMITATION.md`](docs/HEFFTE_LIMITATION.md) | The rank ceiling, measured, with its residual gaps |
| [`docs/AUDIT_FFT_AND_PHYSICS.md`](docs/AUDIT_FFT_AND_PHYSICS.md) | Physics/FFT/deployment audit, with the reproduced baseline |

---

## References

The formulation and the cross-validation targets, all of them other people's work:

- **KKS.** S. G. Kim, W. T. Kim, T. Suzuki, *Phase-field model for binary alloys*, Phys. Rev. E
  **60**, 7186 (1999).
- **Plapp.** M. Plapp, *Unified derivation of phase-field models for alloy solidification from a
  grand-potential functional*, Phys. Rev. E **84**, 031601 (2011).
- **Aagesen et al.** *Grand-potential-based phase-field model for multiple phases, grains, and
  chemical components*, Phys. Rev. E **98**, 023309 (2018).
- **Aagesen, Schwen & Tonks.** *Phase-field modeling of fission gas bubble growth on grain
  boundaries and triple junctions in UO₂ nuclear fuel*, Comput. Mater. Sci. **161**, 35 (2019).
- **Zhang, Warren & Voorhees.** *Nonequilibrium thermodynamic foundation of the grand-potential
  phase field model*, Phys. Rev. E **111**, L022104 (2025).
- **Marlin** (formerly Swift, `idaholab/marlin`). Source of the benchmark cases and the ABM
  scheme. LGPL-2.1. Not a dependency.
- **PFHub / CHiMaD.** The NIST-coordinated phase-field benchmark problems, and the community
  *Phase Field Method Recommended Practices* guide.

This project is standalone: it does not link MOOSE, libTorch, MFEM or AMITEX.
