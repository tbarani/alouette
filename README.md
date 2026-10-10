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

**M0–M2 closed; M2 gates 1–4 green (`ctest` 43/43, ~290s).**

- 2D serial Cahn–Hilliard and multi-OP Allen–Cahn, on free energies generated from JSON.
- heFFTe pencil decomposition: `np ∈ {1,2,4,8}` reproduce the serial anchors bit-for-bit.
- 3D CH/AC, parallel `.pvti` mosaics (verified with a real VTK reader).
- Checkpoint/restart on parallel HDF5, portable across rank counts.
- Marlin/PFHub cross-validation benchmarks under `benchmarks/`.
- **Next:** M3 (grand-potential). See `docs/CODE_AUDIT.md` for open findings and
  `docs/HEFFTE_LIMITATION.md` for the `np` ceiling.

No GPU on this machine and only 4 physical cores, so the thousands-of-cores scaling gate
and the GPU path (M7) are explicitly open and unclaimed.

## Quick start

```bash
# Activate the spack environment and point CMake at its view (see AGENTS.md).
source /tmp/alouette_env.sh          # written by `spack env activate ... --sh`
export CMAKE_PREFIX_PATH=$PWD/.spack-env/view:$CMAKE_PREFIX_PATH

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

Run a phase-field simulation and open it in ParaView:

```bash
./build/src/alouette phase_field_run --model free_energies/spinodal_ch.json \
    --steps 2000 --dt 0.05 --snapshot-every 50 --out out
paraview out/spinodal_ch.pvd      # one frame per snapshot, all fields inside
```

The CLI can also checkpoint and restart a long run:

```bash
./build/src/alouette phase_field_run --model free_energies/spinodal_ch.json \
    --steps 1000 --dt 0.05 --checkpoint-every 100 --checkpoint run.ckpt --out out
./build/src/alouette phase_field_run --model free_energies/spinodal_ch.json \
    --steps 1000 --dt 0.05 --restart run.ckpt --out out2
```

## Documents

- `AGENTS.md` — how to work in this repo; environment facts; conventions; gotchas.
- `docs/DEVELOPMENT_PLAN.md` — **the implementation contract**: milestones M0–M8 with
  numbered exit gates. Start here before writing any code.
- `docs/PLAN_REVIEW.md` — historical critical review and the decisions taken.
- `docs/CODE_AUDIT.md` — critical audit of the code, with open findings and their priority.
- `docs/AUDIT_FFT_AND_PHYSICS.md` — physics/FFT/deployment audit with the reproduced baseline.
- `docs/HEFFTE_LIMITATION.md` — the `np` ceiling: what it is, why, and the options.
- `benchmarks/README.md` — cross-validation cases and how agreement is judged.