# Plan Review — `docs/DEVELOPMENT_PLAN.md`

Status: **CLOSED**. All questions answered; agreed changes are folded into
`docs/DEVELOPMENT_PLAN.md`. This file is the historical record of the critical review
and the decisions taken. The **plan is the contract**, not this file.

## Verdict (as recorded)

The architecture (pluggable FFT backend, `Model` interface, milestone gating) was sound.
Weaknesses: two internal inconsistencies, infrastructure choices carrying more risk than
admitted, and scope larger than one handoff could absorb.

## What was kept

Verified environment findings; the two-interface design; 2D-before-3D gating; the
Gélébart specifics (FD Green operator, Anderson on `div τ`, composite voxels,
`X⁰=(min+max)/2` reference material).

## Problems found and how they were resolved

| # | Problem | Resolution |
|---|---|---|
| P1 | Energy-decay gate contradicted plain IMEX-1 | Replaced with **stabilized semi-implicit** (also AD/codegen-friendly) |
| P2 | MPI np-invariance gate unachievable (chaotic coarsening) | Gate = short-horizon pointwise + long-run **statistical** match |
| P3 | `Model` too narrow (scalar only) | Generalized to **mixed conserved + non-conserved** fields |
| P4 | Hand-rolled pencils highest-risk infra | Switched to **heFFTe** (+ spack FFTW3) |
| P5 | "No ghost layers" overgeneralized | Scoped to spectral ops; halos only for real-space/neighbor ops |
| P6 | Anderson inner products must be global | Specified **global `MPI_Allreduce`** |
| P7 | 60s test cap vs scaling test; no restart/units/size target | Fixed: raised cap for scaling test; restart from M2; units + perf target added |

Scope/structure: reframed as **protected core (M0–M2) + extensions**; thermal
homogenization moved **before** tensor elasticity (scalar pilot); MGIS installed in M0
as a background workstream (fail early).

## Decisions taken

Round 1:
- Q1 phase field target → **multi-phase grain growth** (multi-OP Allen–Cahn) + binary CH.
- Q2 mechanics → **post-hoc homogenization** (not coupled into the PF loop).
- Q3 pencil layer → **heFFTe** (spack `+fftw`) + FFTW3 (spack `+mpi +openmp`).
- Q4 CH integrator → (later superseded, see round 2) convex splitting.
- Q5 reorder → **thermal before elasticity**.
- Q6 license → **open-source GPL** (FFTW3 acceptable).
- Q7 MPI test realism → statistical equivalence accepted.
- Q8 Kokkos → **from M0** (kept, despite heFFTe superseding the original reason).
- Q9 MGIS timing → **install in M0** (fail early).
- Q10 performance target → **thousands of cores**.
- Q11 → git init M0, CI stub, vendored JSON input.

Round 2 (grand-potential + free-energy requirement):
- Integrator → **stabilized semi-implicit** (replaces convex splitting; convex splitting
  would force re-deriving the convex/concave split for every new free energy).
- Free-energy derivatives → **sympy codegen from JSON** (no hand-coded derivatives).
- Grand-potential (KKS/Plapp) → **interface now, implement in M3** after core CH/AC.

## Final state
- Contract: `docs/DEVELOPMENT_PLAN.md` (M0–M8 with exit gates).
- Orientation: `AGENTS.md`.