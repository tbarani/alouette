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
| License | **GPL-3.0-or-later** (enacted: `LICENSE` + SPDX headers) — FFTW3 (GPLv2+) forces GPL; Kokkos (Apache-2.0) is GPLv3-compatible but not GPLv2, which pins the version |
| Dimensions | 2D gated before 3D at every milestone |
| Python | **M8, pulled forward to the next active milestone** (amended 2026-10): pybind11 bindings over the closed M0–M3 core; spack `py-pybind11@3` + `py-numpy`, spack-env interpreter. heFFTe `+python` stays an unused hook — we wrap our own interface, not heFFTe's |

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
- g++ 13.3, cmake 3.28.6, OpenMPI 4.1.8, Python 3.14.5 in the spack env (the
  system 3.12 exists but has no numpy), sympy 1.14. Re-measured per `AGENTS.md` —
  the 4.1.6 / 3.28.3 / 3.12 previously listed here were never re-measured.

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
    - py-pybind11@3      # M8 Python bindings; 3.x because the env Python is 3.14
    - py-numpy           # M8 array boundary (2.x)
    - py-mpi4py          # M8 embedding gate: brings MPI up before us, like a host app
  view: true
```

```bash
spack env create alouette spack.yaml
spack env activate alouette
spack install -j8        # TFEL/MFront is the long pole; run as an M0 background workstream
```

**License:** project is **GPL-3.0-or-later** — `LICENSE` at the root plus SPDX headers;
never bare "GPL". FFTW3 (GPLv2+) as the default heFFTe backend is what forces the GPL
family, and Kokkos Apache-2.0+LLVM is GPLv3-compatible but **GPLv2-incompatible**, which
is why the version is pinned to 3-or-later. The other deps impose nothing: heFFTe BSD-3,
MGIS/TFEL LGPL, HDF5/OpenMPI BSD-style, nlohmann-json MIT, sympy BSD (build-time only).
If the license ever changes to permissive, switch the heFFTe backend to `stock`/`+mkl`
and drop FFTW.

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

### M8 — Python interface — **pulled forward to the next active milestone** (amended 2026-10)

> **Amendment.** M8 was scoped as the optional final milestone. It is now the next
> active milestone, executed after M3 and before M4. Safe to reorder because:
> 1. It wraps **only the closed core** (M0–M3): the model registry, the solver, the
>    fields, the snapshot series, the checkpoint. M4–M6 add physics *behind* those
>    interfaces; the binding does not change when they land, it grows with them.
> 2. Its historical prerequisite is already closed: `Runtime::init/finalize` are
>    idempotent and **ownership-tracked** exactly for the embedded case
>    (`CODE_AUDIT.md` §2.3, pinned by `runtime.init_contract`) — a Python process
>    that already has MPI up (mpi4py) is the scenario that guard was built for.
> 3. It is independent of both blocked tracks — M7 (no GPU here) and M4–M6 (not
>    started) — so no blocked work is reordered.
> 4. It removes the largest research friction in the workflow today: a new initial
>    condition or a new observed quantity means a C++ edit and a rebuild. Live
>    numpy access to the fields converts that into a script, which also pays for
>    every M4+ numerical study.
>
> The number is kept rather than renumbering the milestone list: "M8 = Python" is
> what the audit findings and the historical documents already say, and the house
> precedent (M3b) is to name things, not renumber them.

- **Bindings.** pybind11 from spack (`py-pybind11@3`; the env Python is 3.14.5 and
  pybind11 2.13.x supports at most Python 3.13 — **verify the version pairing at
  M8.0, do not assume it**). numpy (spack `py-numpy`, 2.x) is the array boundary.
  These are the only new dependencies, both through spack. Target interpreter:
  **the spack-env Python**, the same one that already runs the build-time codegen;
  the system Python (3.12, no numpy) is explicitly not supported.
- **Embedding model (decided): SPMD, mirroring the C++ tests.**
  `mpirun -np 4 python script.py` runs one interpreter per rank over the same
  script, exactly like a multi-rank ctest entry. The module does not hide MPI —
  it exposes `rank()`, `size()` and the same collective contract the C++ API has
  (`step()`, `lyapunov()`, `write()`, `save_checkpoint()` are collective; every
  rank must call them, idle ranks included). A single-process master/slave
  launcher (one Python process driving workers) is a deliberate non-goal: it
  would reimplement `mpirun` and the collective contract as request routing.
  `alouette.init()` is a no-op when MPI is already up (mpi4py first, then
  `alouette` — we take nothing we do not own and finalize nothing we did not
  start). To keep user scripts free of rank branches, `set_field` is given the
  **same global array on every rank** and the binding scatters each rank's slab;
  `gather` returns the global array on rank 0 and `None` elsewhere.
- **Module surface (v1):**

```python
import alouette
alouette.init()                                # MPI+Kokkos; no-op if already up
alouette.rank(), alouette.size()
model  = alouette.Model("spinodal_ch")          # compiled registry (build-time codegen)
grid   = alouette.Grid(nx=64, ny=64, lx=..., ly=...)   # nz=1 default; 3D via nz
solver = alouette.Solver(grid, model, dt=0.01)  # default stabilized scheme
view   = solver.field(0)        # LIVE zero-copy numpy view of THIS RANK'S slab,
                                # shape (nz, ny, nx) always -- no 2D accessor to misuse
solver.set_field(0, u)          # scatter a GLOBAL array (same on every rank) into slabs
u      = solver.gather(0)        # global array on rank 0, None elsewhere
for _ in range(n): solver.step() # or advance(h, t); set_dt/set_substeps supported
F      = solver.lyapunov()      # collective
mu     = model.derived_field("mu", solver)     # recovered fields (grand-potential)
solver.save_checkpoint(path)     # collective; load_checkpoint likewise
out    = alouette.OutputSeries("out", "run", solver)  # .add / .add_derived / .write
alouette.finalize()            # finalises only what init() actually started
```

- **The only core-side changes are small and additive** (if the binding seems to
  need a physics, FFT or integrator change, that is a design smell, not a to-do):
  1. `Runtime::init()` — a no-argument overload synthesizing `argc = 0,
     argv = nullptr` (a Python process has no argv to forward), calling the
     existing implementation, so C++ behaviour is unchanged. Pinned by extending
     `tests/test_runtime_contract.cxx`.
  2. A guarded raw-pointer accessor on `Field` (e.g. `host_data()`): `data()` is
     a device pointer on a device build, so the binding must apply the same
     refusal `host()` applies to non-host-accessible storage — never hand Python
     a device pointer. Pinned by extending `tests/test_field_contract.cxx`.
  3. Nothing else.
- **Object lifetime is a named gate, not an accident.** The `Model`, and the
  fields handed to `OutputSeries`, are borrowed in C++ and must outlive their
  users; the binding must enforce that with `keep_alive` policies so a numpy view
  cannot outlive the solver and a solver cannot outlive its model. Tested by
  dropping references and continuing.
- **Deliberate non-goals (v1).** No wrapping of the FFT backend, heFFTe internals,
  Kokkos, or `Runtime::for_each` (numpy views over the fields are the user-kernel
  extension point). Models stay build-time codegen: adding a free energy remains
  "drop a JSON in `free_energies/`, rebuild" — Python-*defined* models are M8b. No
  pip/PyPI packaging (import from the build tree via `PYTHONPATH`; packaging is
  M8b). No GPU awareness — the binding must **refuse** non-host-accessible
  storage, and the M7 `Field` host-mirror rewrite will revisit the zero-copy
  story. No new C++ physics; thermal/mechanics extend the module when they land.

#### Phasing (serial gated before parallel, like 2D before 3D)

- **M8.0 — environment + build wiring (measure first).** Add `py-pybind11@3`,
  `py-numpy`, `py-mpi4py` to the spack env; concretize; build and import a
  hello-world module under the env Python. CMake: `option(ALOUETTE_BUILD_PYTHON
  "Build the Python bindings" ON)`, `find_package(pybind11 CONFIG)` and
  `find_package(Python3 COMPONENTS Interpreter Development.Module)`. The option
  **degrades gracefully** (STATUS message, Python tests not registered) when
  pybind11 is absent, so a C++-only checkout stays green — but an explicit
  `-DALOUETTE_BUILD_PYTHON=ON` that cannot find it is a **hard error**, so
  "silently skipped" can never masquerade as "passed". Module sources in
  `src/python/` and test scripts in `tests/python/`, under the house file rules
  (Doxygen headers, `.cxx` not `.cpp`, `m8.*` ctest names).
  **Gate:** the hello-world module imports and round-trips a numpy array under
  the env Python, AND the full C++ suite is green with the option OFF and with
  pybind11 absent.
- **M8.1 — serial bindings.** init/finalize, rank/size, model registry, Grid,
  Solver (the default stabilized scheme; ABM is one line once the hierarchy is
  exposed — include it or defer it explicitly, do not leave it ambiguous), live
  field views, set_field/gather, step/advance, dt/substeps, lyapunov, derived
  fields. **Gates:**
  1. `m8.binding_contract` — import; `model_names()` matches `free_energies/`; an
     unknown model name raises and lists the available ones; the view is genuinely
     zero-copy (writing through it changes the solver state) with the right
     shape/strides; set→gather round trip is **bit-exact**; a wrong-shape
     `set_field` is **refused** (negative control); dropping the model before the
     solver, and the solver before a view, keeps working (keep-alive).
  2. `m8.serial_equivalence` — a Python driver of CH and of the grand-potential
     fixture at np=1, vs its own small C++ anchor driver with the SAME uniform
     initial condition: final mean, L2 and Lyapunov **hex-identical**. The binding
     adds no arithmetic, so anything looser than bit-exact hides a transfer bug.
     Mirrors the `m2.np_match_serial` anchor pattern, position-sensitive moment
     included.
  3. `m8.cli_reproduction` — the original M8 gate, made concrete: a Python script
     reproduces a `phase_field_run` (same declaration with a deterministic uniform
     `initial_condition`, same grid/dt/steps) and matches the CLI's final
     Lyapunov and field means. The energy curve is recorded as CSV and checked
     against the same gold values at sampled points; matplotlib stays an optional
     demo, not a gate dependency.
- **M8.2 — parallel and persistence.** SPMD under mpirun; `OutputSeries`;
  checkpoints. **Gates:**
  4. `m8.rank_invariance_{2,4}` — the M8.1 script under `${ALOUETTE_MPIRUN}`
     (`OMP_NUM_THREADS=1`, the house rule — Kokkos' OpenMP threads otherwise
     multiply inside every rank): `gather()` at np>1 equals the np=1 global field
     bit-for-bit; set/gather identity; lyapunov invariant across np (the
     collective path exercised from Python).
  5. `m8.io_from_python` — frames written from Python at np=1 and np=4, accepted
     by `scripts/verify_vti.sh` (the real VTK reader — the verifier that is
     itself tested), with a derived `mu` present and **fresh in every frame**
     (mirrors `io.derived_field`).
  6. `m8.checkpoint_from_python` — save at np=1, continue at np=1: identical
     continuation; a checkpoint written at np=4 from Python reads back at np=1
     (the test shells out to mpirun, like `tests/test_checkpoint.cxx`).
  7. `m8.embedding_contract` — mpi4py initialises MPI, then `alouette.init()`
     no-ops (we do not own it); interpreter exit without an explicit finalize is
     clean (no hang, no double-finalize); `import → init → finalize → init`
     cycles are clean. The Python-side end-to-end of `runtime.init_contract`.
- **M8b — named stretch, so it cannot be forgotten (mirrors M3b).** Python-defined
  models: a pybind11 trampoline over `Model` with **vectorized numpy callbacks**
  — the per-stage cost is one call per field, not per cell — which is also the
  doorway to sympy-declared free energies without a rebuild; the AGENTS.md
  kernel-vs-callable comparison rule applies to anything built that way. Plus:
  pip-installable packaging (scikit-build-core); type stubs
  (`py-pybind11-stubgen`); moving the CLI's `init_from_spec` into the library so
  Python and the CLI share one initial-condition path. None of these block M8
  closure; M8 closes green without them and records them as follow-ups rather
  than silently absorbing them.
- **Exit gate:** all of `m8.*` green with the option ON; the full pre-M8 suite
  green with the option OFF **and** ON; Doxygen warning-clean with the new files
  (enforced by the existing `docs.doxygen_clean`); a Python script reproduces one
  C++ CLI run (gate 3).
- Design note (the embedding/shutdown contract, the transfer layer, the type
  surface, the per-gate references): [`DESIGN_M8_PYTHON.md`](DESIGN_M8_PYTHON.md) —
  **proposed**; its §6 decisions 3–6 refine this milestone without changing its
  gates.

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
| pybind11 / numpy / Python ABI drift (env Python 3.14 needs pybind11 3.x) | Med | spack pins the versions; M8.0 builds and imports a hello-world module before any binding work |
| Binding object-lifetime bugs (borrowed `Model`; numpy views outliving the solver) | Med | `keep_alive` policies + `m8.binding_contract` drop-the-reference checks |
| Kokkos OpenMP threads oversubscribe under `mpirun`, from Python too | Med | `OMP_NUM_THREADS=1` in every Python mpirun test entry, same convention as the C++ tests |
| Collective misuse from Python deadlocks (rank-branched scripts); interpreter-shutdown ordering | Med | SPMD contract documented in the module; `set_field` replicated-global design avoids the common branch; `m8.embedding_contract` pins the ownership/exit path |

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
5. **M8 Python bindings (pulled forward).** Wrap the closed core; prove serial
   bit-equivalence, rank invariance, output/checkpoint, embedding ownership.
6. M4 scalar thermal homogenization. Prove Green operator + Anderson + contrast robustness.
7. M5 tensor elasticity + MGIS.
8. M6 microstructure → effective-properties pipeline.
9. M7 GPU (blocked on hardware).

Stop at each gate and report the numbers. A skipped gate silently corrupts everything above it.
