# Alouette

A Fourier-spectral solver for **phase-field microstructure evolution** and
**FFT-based homogenization**, with MFront/MGIS constitutive behaviours.

- **Physics:** Cahn–Hilliard, multi-phase grain growth (multi-order-parameter
  Allen–Cahn), grand-potential (KKS/Plapp); steady thermal homogenization; elastic
  homogenization.
- **Method:** periodic-domain pseudospectral (FFT) formulation; stabilized
  semi-implicit time integration; 2/3 dealiasing; finite-difference Green operators.
- **Stack:** C++20 · MPI (pencil decomposition, target thousands of cores) · Kokkos
  (portability) · heFFTe + FFTW3 (FFT) · sympy (free-energy codegen) · MFront/MGIS
  (behaviours).
- **Free energies are declared in JSON and code-generated** — derivatives are never
  hand-coded.
- **Output:** ParaView (`.vti` / `.pvti` / `.pvd`).

## Status

**Pre-scaffold — no code yet.** This repository currently contains planning documents
only. Implementation begins at milestone M0.

## Documents

- `AGENTS.md` — how to work in this repo; environment facts; conventions.
- `docs/DEVELOPMENT_PLAN.md` — **the implementation contract**: milestones M0–M8 with
  numbered exit gates. Start here before writing any code.
- `docs/PLAN_REVIEW.md` — historical critical review and the decisions taken.

## Quick start (once M0 exists)

```bash
spack env create alouette spack.yaml && spack env activate alouette && spack install -j8
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build --output-on-failure
```