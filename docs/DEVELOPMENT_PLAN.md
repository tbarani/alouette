# Alouette — Development Plan

Fourier-spectral solver for **phase-field microstructure evolution** (binary
Cahn–Hilliard, multi-phase grain growth, and **grand-potential** KKS/Plapp formulations)
and **FFT-based homogenization** (thermal, then elastic), with MFront/MGIS constitutive
behaviours. Free energies are **declared symbolically (JSON) and code-generated (sympy)**,
so new analytical free energies never require hand-coding derivatives.

This is the implementation contract. Read `AGENTS.md` first for environment constraints.

Structure: a **protected core** (M0–M2: verified 2D→3D MPI phase-field solver) plus
**research extensions** (M3+). Every milestone is gated; do not treat M0–M8 as one push.

## 1. Locked decisions

| Item | Decision |
|---|---|
| Language | C++20 (g++ 13.3) |
| Distribution | **MPI**, pencil decomposition, **target scale: thousands of cores** |
| FFT / pencils | **heFFTe** (spack, `+fftw`), FFTW3 (spack, `+mpi +openmp`) |
| Portability | **Kokkos from M0** (field containers + elementwise ops) |
| Time integration | **Stabilized semi-implicit** (S damps the *nonlinear* term — see §5; **not** "unconditionally stable"), AD/codegen-friendly |
| Free energies | **sympy codegen from JSON** → compiled C++; no hand-coded derivatives |
| Phase-field scope | Binary **Cahn–Hilliard**, **multi-phase grain growth** (multi-OP Allen–Cahn), and **grand-potential** (KKS/Plapp). No fracture/damage |
| Grand-potential sequencing | **Interface designed now; implemented as its own milestone (M3) after the core CH/AC is validated** |
| Mechanics role | **Post-hoc homogenization** of snapshots — not coupled into the PF time loop |
| Green operator | **Finite-difference based** (Willot HEX1 rotated staggered); classical MS kept only as a cross-check switch |
| Acceleration | **Anderson on `div τ`**, with **global** `MPI_Allreduce` inner products |
| Thermal | **Steady-state thermal homogenization**, done **before** elasticity (scalar pilot) |
| Behaviours | **MFront via MGIS**, installed via spack **in M0** (fail early) |
| Boundary conditions | **Periodic only** |
| Output | **ParaView**: `.vti` / `.pvti` / `.pvd` from M0; scalable I/O path for thousands of cores |
| Prereqs | **Managed by spack to the maximum extent** |
| License | **Open-source GPL** → FFTW3 acceptable as default backend |
| Dimensions | 2D gated before 3D at every milestone |
| Python | Optional final milestone (pybind11; heFFTe `+python` is a hook) |

## 2. Verified environment constraints

- `libfftw3-dev` absent; `sudo` needs a password. Never plan on apt — **spack is the
  dependency manager**.
- MKL exists and its single-node FFTW3 API works, but exports **zero `fftw_mpi_*`**
  symbols. With heFFTe + spack FFTW3 as the FFT stack, **MKL is not needed for FFT**
  (optional heFFTe backend only).
- **No GPU** of any kind; M7's GPU gate stays open until hardware exists.
- **This box has 8 cores**; the thousands-of-cores target can only be validated on HPC.
- spack 1.0.1 at `/home/tommy/project_bis/spack`; builtin repo has `kokkos`, `heffte`,
  `fftw`, `mgis`, `tfel`, `py-sympy`, `openmpi`. **Not in spack: `kokkos-fft`,
  `kokkos-kernels`.**
- `/opt/moose` is a legacy MOOSE/Trilinos tree (Kokkos far too old). Ignore it.
- OpenMPI 4.1.6, g++ 13.3, cmake 3.28.3, Python 3.12.

## 3. Prerequisites — spack environment (single source of truth)

```yaml
# spack.yaml  (spack env create alouette spack.yaml)
spack:
  specs:
    - cmake@3.28:
    - openmpi@4.1
    - kokkos@4.5: +openmp ~cuda ~hip ~sycl
    - fftw@3.3.10 +mpi +openmp
    - heffte@2.4.1 +fftw ~cuda ~mkl
    - tfel@5:            # MFront code generator
    - mgis@3:            # MFrontGenericInterfaceSupport (needs C++20)
    - nlohmann-json      # runtime input parsing
    - py-sympy           # free-energy codegen (build-time)
  view: true
```

```bash
spack env create alouette spack.yaml
spack env activate alouette
spack install -j8        # TFEL/MFront is the long pole; run as an M0 background workstream
```

**License:** project is **GPL** → FFTW3 (GPLv2+) as the default heFFTe backend is
consistent. heFFTe BSD-3, Kokkos Apache-2.0+LLVM, MGIS/TFEL LGPL, sympy BSD. If the
license ever changes to permissive, switch the heFFTe backend to `stock`/`+mkl`.

## 4. Free-energy definition: sympy codegen from JSON (no hand-coded derivatives)

The user declares a free energy once, symbolically; a build-time pipeline differentiates
it and emits optimized C++. This is the MFront philosophy applied to the phase-field
bulk energy, and it is what makes **grand-potential** and arbitrary analytical free
energies cheap to add.

**Input** (`free_energies/<name>.json`):
```json
{
  "name": "double_well_ch",
  "nonconserved": [],
  "conserved": ["phi"],
  "concentrations": [],
  "parameters": {"kappa": 1.0, "M": 1.0, "S": 4.0},
  "helmholtz": "(phi**2 - 1)**2 / 4",
  "gradient_coeff": {"phi": "kappa"},
  "stabilization": "S"
}
```
Grand-potential example:
```json
{
  "name": "grand_potential_binary",
  "nonconserved": ["phi"],
  "conserved": ["mu"],
  "concentrations": ["c"],
  "parameters": {"kappa": 1.0, "M_phi": 1.0, "M_c": 1.0, "S": 4.0},
  "helmholtz": "h(phi)*f_A(c) + (1-h(phi))*f_B(c) + w*g(phi)",
  "notes": "mu = d(f)/dc ; omega = f - mu*c ; dc/dmu = 1 / d2f/dc2"
}
```

**Pipeline** (`tools/codegen_free_energy.py`, run at build time via CMake custom
command): parse with sympy → compute the needed derivatives (`∂f/∂φᵢ`, `μ = ∂f/∂c`,
`f_cc = ∂²f/∂c²`, …) → CSE-optimize → emit `src/models/generated/<name>.{h,cpp}`
implementing the `Model` interface. Generated files are cached in the build dir; the
build requires `py-sympy` (spack). Gradient/`κ` terms stay **analytic/spectral** (they
are the linear operator) — codegen only handles the local bulk density.

## 5. Architecture

```
src/
  core/        grid, Field (Kokkos::View), reductions, units
  fft/         FftBackend iface, HeffteBackend (+ KokkosFftBackend later)
  models/      Model iface, generated/ (sympy output), model factory
  thermal/     steady_homogenization (scalar FD Green operator + Anderson)
  mechanics/   green_operator (tensor FD), lippmann_schwinger, mgis_adapter
  time/        stabilized_semi_implicit, (bdf2 optional)
  io/          vti/pvti/pvd writers, microstructure reader (VTK legacy), checkpoint
  cli/         main.cpp
tools/         codegen_free_energy.py
free_energies/ *.json
tests/         ctest, one named test per gate
```

### Model interface (multi-physics, codegen-driven)

Supports mixed conserved + non-conserved fields. Adding a free energy = adding a JSON;
adding a *kind* of PDE (e.g. grand-potential's local-equilibrium solve) = a new class
behind this interface, never touching the integrator or FFT layer.

```cpp
struct Model {
  virtual ~Model() = default;
  virtual int  n_nonconserved() const = 0;   // order params (AC-type, ~k^2)
  virtual int  n_conserved()   const = 0;     // conserved fields (CH phi, or GP mu)
  virtual void linear_symbol(int field, SpectralView L) const = 0; // -Mκk^2 / -Mκk^4
  virtual void explicit_rhs(ConstFields u, Fields N) const = 0;      // generated ∂f/∂·
  virtual Real stabilization() const = 0;                            // S
  virtual Real lyapunov(ConstFields u) const = 0;   // the *decreasing* functional
  virtual bool conserves_mass(int field) const = 0;
};
```

### Physics and the per-model Lyapunov functional

- **Binary Cahn–Hilliard** (spinodal): `∂φ/∂t = M∇²(f'(φ)−κ∇²φ)`, `L(k)=−Mκk⁴`,
  conserved. Decreasing functional: **Helmholtz F**.
- **Multi-phase Allen–Cahn** (grain growth, Fan–Chen): `∂φᵢ/∂t = −Mᵢ(∂f/∂φᵢ−κᵢ∇²φᵢ)`,
  `Lᵢ(k)=−Mᵢκᵢk²`, non-conserved, `p` order parameters (runtime param; memory ~ `p·N`).
  Decreasing functional: **Helmholtz F**.
- **Grand-potential** (KKS/Plapp): conserved variable is the diffusion potential `μ`;
  `ω(μ,φ)=f(c,φ)−μc`, `c=−∂ω/∂μ`, `μ=∂f/∂c`. Phase field: `∂φ/∂t=−M_φ(∂ω/∂φ−κ∇²φ)`;
  conserved: `∂c/∂t=∇·(M_c∇μ)` with susceptibility `∂c/∂μ=1/f_cc`. Decreasing functional:
  **NOT the grand potential Ω** — in a closed system it is the **Helmholtz F** (or a
  specific Lyapunov `L`). The model declares which; the gate uses that.

### Stabilized semi-implicit update (per component)

```
(φⁿ⁺¹ − φⁿ)/dt = L·φⁿ⁺¹ + N(φⁿ) + S·(φⁿ⁺¹ − φⁿ)
φ̂ⁿ⁺¹ = [ (1 + S·dt)·φ̂ⁿ + dt·N̂ⁿ ] / [ 1 + dt·(S − L̂) ]      (note L̂ ≤ 0 ⇒ S−L̂ = S+|L̂|)
```
**How S actually stabilises (corrected M1).** Write the homogeneous amplification
`G = (1+S·dt)/(1+dt·(S−L̂))` with `L̂ = −λ`, `λ ≥ 0`. Then `G−1 = −dt·λ/(1+dt·(S+λ))`,
so **increasing S makes the linear damping *weaker*, not stronger** (measured: λ=1,
dt=0.05 → |G−1| = 0.0476 at S=0 vs 0.0400 at S=4). S is therefore *not* a linear
stability switch: it damps the **nonlinear** term by shrinking G, which is what
prevents overshoot blow-up when the explicit evaluation of f′ is large. The earlier
"unconditionally stable when S meets the curvature bound" claim is imprecise — treat
`S ≳ ½·max|f″|` as a *heuristic* for choosing S, not a proof of stability. Empirically
(negative-control tests) the minimum viable S is **0.10 for grain-growth AC** on the
shipped models. The figure formerly quoted here — **4.0 for CH** — was an artefact of
the *old central-difference Lyapunov*, whose wrap-around seam made F rise even on a
decaying solution; it was never a property of the scheme. With the exact spectral
functional (`Model::bulk_density` + `Model::gradient_coeff`, assembled by Parseval in
`StabilizedSemiImplicit::lyapunov()`), **CH is monotone at S = 0** for every dt tested
up to 1.0, so CH imposes no S requirement at all and the negative control's teeth come
from Allen–Cahn alone (S=0 rises; S ≥ 0.10 monotone). Pinned by
`tests/test_lyapunov_negative_control.cxx`.
**Trade-off to document:** larger `S` reduces the nonlinear damping margin;
pick `S` at/above the empirically measured minimum with modest margin.

### Data layout
- Fields: `Kokkos::View<Real***>`, local **owned brick**, component index for N fields.
- **No ghost layers** for spectral operators. Halos become necessary **only** if a
  real-space stencil or neighbor-based composite voxel appears (M6) — scope it.
- Spectral: Hermitian r2c, `Nx/2+1` fastest; **never double the Nyquist column**.
- Normalize every inverse by `1/(Nx·Ny·Nz)`. **2/3-rule dealiasing** on nonlinear terms.

## 6. Milestones and gates

**Do not proceed past a red gate. Report gate numbers at each milestone.**

### M0 — Toolchain, skeleton, and codegen pipeline
- spack env (§3) building; CMake ≥ 3.22; ctest; **git initialized**; CI stub.
- `Field`/`SpectralGrid` (Kokkos), heFFTe `FftBackend`, `.vti`/`.pvd` writer.
- **sympy codegen pipeline working**: one JSON → compiled C++ → `Model`.
- MFront/MGIS spack build running in background.
- **Gate:** FFT round-trip + Parseval < 1e-13; spectral `∂x` exact to machine precision;
  a generated double-well `Model` produces derivatives matching a hand check; a `.vti`
  opens in ParaView.

### M1 — 2D phase field (serial): CH + multi-OP AC, stabilized semi-implicit
- Binary CH and multi-OP grain growth via codegen free energies; 2/3 dealiasing.
- **Gate (all must pass):**
  1. CH conserves mass < 1e-12 relative over 10k steps.
  2. Declared Lyapunov functional **non-increasing every step** (S adequate).
  3. CH early spinodal growth matches analytic `σ(k)=−Mk²(f''(φ₀)+κk²)`; peak within 2%.
  4. Multi-OP AC: shrinking circular grain satisfies `R²(t)=R₀²−2Mκt` within
     discretization error; flat interface stationary.
  5. dt-halving gives first-order convergence (stabilized semi-implicit is 1st-order).

### M2 — MPI pencils and 3D (heFFTe)
- heFFTe pencil decomposition; 3D CH/AC; parallel `.pvti`; checkpoint/restart.
- **Gate:**
  1. `np=1` matches M1 serial (short horizon) < 1e-12.
  2. `np ∈ {1,2,4,8}`: short fixed-horizon pointwise < 1e-10 **and** long-run statistical
     match (structure factor, energy, mean) — **not** long-run pointwise (coarsening is
     chaotic).
  3. Strong scaling 1→8 cores here. **Thousands-of-cores weak-scaling gate (≥ 70% at
     1024 ranks, 1024³) deferred to HPC — cannot be verified here; do not claim it.**
  4. Parallel `.pvti` tiles without seams.

- **Status: gates 1, 2, 3, 4 achieved.** Evidence, per gate:
  1. `m2.np_match_serial_{1,2,4,8}` (`tests/test_m2_np_invariance.cxx`). The check is
     against **fixed anchors measured from the M1 serial path**, not against a second
     solver — an earlier revision compared two distributed solvers and passed on a
     deliberately broken decomposition. Anchors include a position-sensitive moment, which
     is what catches layout/transposition bugs. A negative control (forcing `oy0 = 0`)
     makes every anchor fail.
  2. Same test: np ∈ {1,2,4,8} reproduce the anchors **bit-for-bit** (mean to 1e-14, L2 to
     1e-13, Lyapunov to 1e-9) at both a 40-step horizon and 2000 steps. Long-run pointwise
     agreement is *not* gated (coarsening is chaotic), per the gate's own wording.
  3. `m2.strong_scale` (`tests/test_m2_strong_scale.cxx`): 256², 200 steps — 1.84× at 2
     ranks, 2.90× at 4, 1.47× at 8. **This box has 4 physical cores (8 hyperthreads)**, so
     the 8-rank point is hyperthread contention; the ≥1024-rank gate remains unmeasured
     and unclaimed.
  4. `m2.pvti_mosaic_{1,3,4}` (`tests/test_m2_pvti.cxx`). Note the measured VTK
     convention: adjacent `.pvti` pieces must **share one point layer** (a disjoint
     partition makes `vtkXMLPImageDataReader` fail), so `write_pvti_mosaic` performs a
     one-row halo exchange. Verified with the real `vtkXMLPImageDataReader`: correct 64×64
     at every np and identical neighbour-jump statistics across np (no seam artifacts).
- **M2 is complete.** 3D CH/AC and checkpoint/restart are both done (checkpoint is a
  parallel-HDF5 file, `io/Checkpoint.h`; `tests/test_checkpoint.cxx`).

#### Rank ceiling: heFFTe's reshape bound (amended after M2)

`np` is capped by the number of 1-D lines heFFTe can distribute before each reshape:

```
np <= min(Ny·Nz, Nx·Nz, Nx·Ny)
```

This is a **heFFTe limitation, not a design choice**. It was previously documented here as
`np <= Ny` (2D) / `np <= Nz` (3D) and attributed to the empty pencil. That was the wrong
reason: `np <= Nz` is only the no-empty-box condition for the z-only split, and the real 3D
bound is much weaker. `HeffteBackendC2C` now keeps the historical single-axis z-split while
it fits and otherwise splits y **and** z, which took a `64x64x4` grid from 4 ranks to 256.
For **2D** the expression collapses to `min(Nx, Ny)` — exactly the old guard, and
unbeatable: a single plane offers only `Ny` lines, so no layout can improve on it.

The empty pencil is a separate, still-real hazard: heFFTe's `compute_transform`
**segfaults** on a rank whose pencil has 0 cells (measured: np=4 with Ny=2 gives ranks 2
and 3 `local=(64,0,1)` and the transform crashes inside `libheffte`). Everything on our side
can *represent* an idle rank — `Field` accepts a zero extent, `for_each_*` is a no-op on an
empty slab, the writers and the checkpoint skip it, and `lyapunov()` reduces zero
contributions — but representing one is not transforming one, so the decomposition must
never create one.

**Full write-up: [`docs/HEFFTE_LIMITATION.md`](HEFFTE_LIMITATION.md)** — reproduction,
measured bounds, residual gaps. Pinned by `tests/test_heffte_rank_ceiling.cxx`
(`m2.rank_ceiling_refused`) and `tests/test_m2_multiaxis.cxx` (`m2.multiaxis`).

**Two residual gaps**, both in the write-up: a two-axis run cannot yet write `.pvti` (the
one-layer halo assumes a single split axis, so the writer refuses rather than emit a mosaic
with a hole), and 2D remains capped at `min(Nx, Ny)`.

**Consequence for the ≥1024-rank weak-scaling gate:** it stays open for the hardware reason
alone, and still must not be claimed — this box has 4 physical cores.

### M3 — Grand-potential (KKS/Plapp), 2D then 3D
- Grand-potential `Model` (Legendre transform, `μ`-diffusion, susceptibility from
  `f_cc`), codegen free energy with `c`/`μ`. Local equilibrium enforced by construction.
- **Restriction (decided):** the two phases have **equal susceptibility** (`χ_α = χ_β`). This
  is what makes the μ operator exactly diagonal in Fourier space and removes the per-point
  root find — and it is what mature implementations ship (MOOSE's `GrandPotentialPFM` uses
  equal-curvature parabolas with unequal offsets). **M3 gates on this case only**; the general
  case is M3b, below, so that M3 cannot close green while the variable-coefficient operator
  has never been exercised.
- **Units (decided):** `f` and `kappa` are **non-dimensional by convention** — the user
  supplies a consistent set, as the existing nine declarations implicitly assume. Real units
  (J/m², m²/s) are a prerequisite for any real-material application layer, which is not
  currently a milestone; introducing them is a schema-wide change and must be planned as one.
- **Gate:**
  1. Equilibrium: two-phase coexistence recovers the common-tangent compositions and a
     uniform `μ`; interface profile matches the 1D analytic/numerical reference.
     For matched parabolas with unequal offsets the exact equilibrium is
     `μ* = (K_α − K_β)/(c_α − c_β)`, a non-trivial constant — gate on that, not on `μ = 0`.
  2. Closed-system Helmholtz F non-increasing; Ω explicitly **not** required to decrease
     (document, don't gate on it). Ω is the wrong functional here because it describes an
     open system — see Zhang, Warren & Voorhees, *PRE* 111, L022104 (2025).
  3. Quantitative check: solute-trapping-free growth at a chosen interface width vs a
     thin-interface benchmark (or published KKS/Plapp reference). **Requires a second method
     that can FAIL it** — the KKS Newton route (as MOOSE's `KKSPhaseChemicalPotential`), not
     a stored output. A δ-insensitivity test with nothing that fails it proves very little.
  4. 3D run reproduces 2D statistics.
- Design and full validation strategy: [`docs/DESIGN_M3_GRAND_POTENTIAL.md`](DESIGN_M3_GRAND_POTENTIAL.md).

### M3b — Grand-potential: unmatched susceptibilities (`χ_α ≠ χ_β`)

> **AMENDED (measured, 2026-10). The premise below was wrong, and M3b needed no work.**
> The two bullets marked **superseded** are kept rather than deleted, because the mistake
> is instructive and the same reasoning recurs for variable mobility.
>
> The claim was that "the existing constant-coefficient `linear_symbol` split cannot
> represent it". The split *is* diagonal — but the framework applies a **diagonal symbol to
> a POINTWISE function**, and `μ = μ_eq + (c − c_eq(φ))/χ(φ)` is pointwise in the evolved
> fields. So
>
> ```text
> L_c = -D_ref k^2 ,   n_c = M·μ − D_ref·c ,   P_c = -k^2
>   =>  dc/dt = -D_ref k^2 ĉ − k^2 FT(M·μ − D_ref·c)
>             = -k^2 FT(M·μ) = div( M grad μ )
> ```
>
> **exactly**, for any constant per-phase χ, and **independently of `D_ref`**: the added and
> subtracted reference operators cancel term by term. There is no lagged coefficient, no
> operator splitting and no real-space correction to choose between, and no numerical study
> to run. `D_ref` is a numerical choice for stability, not a physical parameter.
>
> Verified symbolically first, then by spec TI-03 (`scripts/check_reference_split.sh`,
> `ctest m3.reference_split`): two declarations identical except `D_ref`, 8× apart, give
> `|dF|` of 1.64e-2, 6.21e-3, 1.56e-3, 4.27e-4 at dt = 0.1, 0.05, 0.025, 0.0125 — shrinking
> under refinement, both converging to the same `F`, with the composition zero mode
> untouched. Matched and unmatched χ are now **one code path**.
>
> **Where the treatment actually belongs.** Not here: with **variable mobility `M(x)`**
> (spec SP-03), `−k²FT(Mμ) = ∇²(Mμ)` whereas the physics is
> `∇·(M∇μ) = M∇²μ + ∇M·∇μ`, and the difference `∇M·∇μ` is a real-space product of two
> gradients, which no diagonal symbol expresses. That is a genuine variable-coefficient
> problem, and it is the one this milestone was mistakenly scoped for. It is tracked as
> audit finding **O2** and reported `untested` in `build/m3_results.json`.
>
> **Still here:** non-parabolic `f` (needing a runtime root find), which is unaffected by
> any of the above.
>
> **Gate:** unchanged — the M3 δ-independence test still passes (`m3.grand_potential`,
> `m3.reference_split`).

- **Named so it cannot be forgotten.** M3 gates on matched χ, which means it can close green
  without ever exercising a variable-coefficient μ operator; this milestone exists to make
  that debt explicit rather than implied.
- ~~The μ equation becomes `(1/χ̄) ∇·(M∇μ)` with `χ̄ = Σ_α h_α χ_α` varying across the
  interface. The existing constant-coefficient `linear_symbol` split cannot represent it.~~
  — **superseded** (see the amendment above).
- ~~**First deliverable is a numerical study, not code:** lagged coefficient vs operator
  splitting vs a real-space correction for `∇χ̄·∇μ`. Each has a different error signature;
  measure before choosing.~~ — **superseded**: none of the three is needed.
- Non-parabolic `f` (needing a runtime root find) lands here too, for the same reason.
- **Gate:** the M3 δ-independence test still passes, and the study's predicted error scaling
  is reproduced.

### M4 — Scalar steady thermal homogenization (Green-operator pilot)
- `∇·(λ(x)(∇θ+E))=0`; effective `λ*_{ij}=⟨λ(∇θ_j+e_j)⟩_i`. FD Green operator default;
  classical behind a switch; Anderson on `div`(flux) with **global** reductions.
- **Gate:** laminate series/parallel exact; Hashin–Shtrikman respected; Anderson ≥ 3×
  fewer iterations at contrast 100; **no degradation at contrast 10⁴** with the FD
  operator (document the classical operator failing).

### M5 — Tensor elasticity homogenization + MGIS behaviours
- Tensor Lippmann–Schwinger (Willot HEX1; TETRA2 stretch). Linear, then **nonlinear via
  MGIS** (`MaterialDataManager` over local voxels, borrow buffers, no copying).
- **Gate:** Eshelby inclusion matches analytic (no checkerboarding); moduli inside
  Hashin–Shtrikman and agree with µSpectre/Cast3M; MFront elastic reproduces linear
  result; Norton/J2 matches MFEM-MGIS or literature; tangent `K` gives quadratic Newton.

### M6 — Microstructure → effective-properties pipeline
- Post-hoc coupling: `λ(φ)`/`C(φ)` from the phase field → homogenized properties.
  **Composite voxels** for interface-crossing cells (removes spurious interface
  resistance; may need a scoped halo).
- **Gate:** end-to-end CH spinodal → snapshots → thermal homogenization → effective
  conductivity vs time; composite voxels measurably improve convergence vs thresholding.

### M7 — GPU path (heFFTe backends) — blocked on hardware
- heFFTe `+cuda`/`+rocm`; Kokkos CUDA/HIP for elementwise ops; audit host-pointer escapes.
- **Gate (open until hardware):** CPU Kokkos backend reproduces M2; with hardware, GPU
  matches CPU < 1e-10, speedup reported. **Never claim GPU support before this runs.**

### M8 — Python interface (optional)
- pybind11 (setup, `solve`, field access, ParaView export). heFFTe `+python` is a hook.
- **Gate:** a Python script reproduces one C++ CLI run and plots the energy curve.

## 7. Cross-cutting

- **Scalable I/O:** `.pvti`+per-rank `.vti` to a few hundred ranks. At thousands, use an
  aggregated path (parallel HDF5/XDMF or ADIOS2 via spack); put I/O behind an interface
  now. Checkpoint/restart shares it.
- **Units:** phase field nondimensional (state the convention once); mechanics/thermal SI.
- **Testing:** ctest, one test per gate, single-rank runnable; MPI via `mpirun -np 4`.
  Raise the time cap only for the M2 scaling test.
- **Reproducibility:** `--reproduce` fixes RNG seeds. Point-in-time signals only.
- **Input:** runtime config = JSON (nlohmann-json); free energies = JSON → codegen (§4).
  Not MOOSE-`.i`.

## 8. Risks

| Risk | Sev | Mitigation |
|---|---|---|
| No GPU; 1000s-of-cores untestable here | High | M7 + large-scale gates explicitly open; never claim them |
| Stabilization `S` mis-set → dissipation or instability | Med | Curvature bound in JSON; sympy emits `f″`; gate on Lyapunov decay |
| Grand-potential energy bookkeeping (Ω not monotone) | Med | Gate on the declared Lyapunov/Helmholtz functional, not Ω |
| codegen adds a Python/sympy build dependency | Med | spack `py-sympy`; cache generated files; codegen is a small isolated tool |
| Anderson conditioning / MPI reductions | Med | Global Allreduce specified; basic+CG first; Anderson additive and gated |
| Scalable I/O at 1000s of ranks | Med | I/O behind interface; aggregated path planned |
| heFFTe API drift / r2c layout asymmetry | Med | Pin spack version; verify layout in M0 gate |
| MGIS/TFEL spack build long / fragile | Med | M0 background workstream; not on critical path until M5 |
| Composite voxels hard; large-`p` memory | Low | M6 stretch + smooth fallback; note reduced-OP methods as future work |

## 9. Regression test references

Phase-field code comparison needs *published* baselines, not just our own analytic
checks. The following suites are the canonical references; pull from them when
filling the milestone gates and as long-term regression tests.

- **PFHub** (`https://pages.nist.gov/pfhub/`) — community benchmark suite:
  - **BM1 / BM2: solute diffusion and conserved + non-conserved dynamics**
    → M1 regression (CH spinodal / AC grain growth).
  - **BM3: solidification and dendritic growth in a single component**
    → M3 (grand-potential) regression once the M3 solver lands.
  - **BM4: linear elasticity via evolution of a constrained precipitate**
    → M5 (tensor elasticity + MFront) regression.
  - **BM7: Method of Manufactured Solutions (MMS) Allen–Cahn** and the MMS
    Cahn–Hilliard companion → add as M1 *code-verification* baselines. MMS
    gives a manufactured closed-form solution against which the *order of
    accuracy* can be measured unambiguously; a CH/AC code that passes MMS
    but fails BM1 has a stability or formulation bug, not a numerics bug.
  - Stokes flow, electrostatics-CH, homogeneous nucleation: out of scope.

- **Church & Promislow (2019), "High Accuracy Benchmark Problems for
  Allen–Cahn and Cahn–Hilliard Equations"** — a Fourier-based set with
  manufactured-source solutions and explicit convergence-rate targets.
  Strong complement to PFHub for code verification.

Every M1+ test that touches CH or AC should record the PFHub/Church-Promislow
reference it draws from, including the exact benchmark number and the
tolerance. The PFHub wiki is the *single source of truth* for the benchmark
inputs, initial conditions, and analytic answers.

### BM1(a) findings from M1 (verified, keep these facts)

| Quantity | Value | Status |
|---|---|---|
| Bulk free-energy integral (κ=0) | **318.9726449** | independently computed, converged to 7 digits |
| No-seam F₀ (bulk + interior gradient 0.0706308) | **319.0432757** | the task brief's 319.0222169 was **wrong** (dropped non-orthogonal cosine cross-terms) |
| Published F₀ (`free_energy_1a.csv`) | 319.0337102 | authors' own periodic, grid-dependent |
| Published F(t=5) | 318.8273928 | **reproduced by effective M=1** (rel 8.6e-5), not the tabulated M=5 |
| F(t=5) at tabulated M=5 | 316.4313341 | independent Python re-implementation gives 316.411 — a benchmark/reference inconsistency, not a solver bug |
| F(t=10000) | 40.81065093 | not run (cost); late-time coarsening is scheme/resolution-sensitive |

Three structural gotchas about BM1(a) that any implementer must handle:
1. **The IC is discontinuous at the periodic boundary.** The wavenumbers
   (0.105, 0.11, 0.13, 0.087, 0.025, 0.15, 0.07, 0.02) are not integer multiples
   of 2π/200, so c(0,y) ≠ c(200,y). Any periodic gradient (spectral or
   central-difference) picks up a wrap-around "seam" whose contribution grows
   as 1/dx and does not converge. Gate the *bulk* integral tightly (via a κ=0
   model) and the total F₀ only with a band that documents the seam.
2. **"High" texture:** the IC is anisotropic (different x and y wavenumbers),
   so an isotropic-dynamics bug can hide. Cross-check σ(k) separately.
3. **M enters only as M·t.** A test at the wrong M is indistinguishable from a
   wrong mobility implementation unless you compare against a reference whose M
   is independently confirmed. Ours now runs both M=1 (tight vs published) and
   M=5 (documented inconsistency) so the ambiguity cannot hide.


## 10. Suggested build order

1. M0 spack env + CMake + Kokkos + heFFTe + `.vti` + **codegen pipeline**. Prove FFT + codegen gates.
2. M1 2D CH/AC (stabilized semi-implicit). Prove mass / Lyapunov / dispersion / shrinkage / dt-order.
3. M2 heFFTe pencils + 3D + parallel I/O + checkpoint. Prove np-equivalence + scaling.
4. M3 grand-potential (2D→3D). Prove coexistence / Helmholtz decay / quantitative growth.
5. M4 scalar thermal homogenization. Prove Green operator + Anderson + contrast robustness.
6. M5 tensor elasticity + MGIS.
7. M6 microstructure → effective-properties pipeline.
8. M7 GPU (blocked on hardware). 9. M8 Python (optional).

Stop at each gate and report the numbers. A skipped gate silently corrupts everything above it.
