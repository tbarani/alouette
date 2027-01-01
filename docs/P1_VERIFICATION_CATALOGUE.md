# P1 Numerical Verification Catalogue

**Revision:** `7aff7d1` (branch `docs/single-node-qualification-plan`)  
**Machine-readable tables:** [p1_refinement_tables.json](p1_refinement_tables.json)  
**Qualification plan:** [SINGLE_NODE_QUALIFICATION_PLAN.md §4](SINGLE_NODE_QUALIFICATION_PLAN.md#4-p1--numerical-verification)

This catalogue pins the governing equations, domains, initial and boundary
conditions, parameters, integrators, independent references, norms, tolerances,
negative controls, and measured refinement tables for Phase P1 across all six
physics families and the P1.2 long-run/restart protocol. Numerical verification
does not constitute experimental validation of a material model.

## 1. Case Catalogue (Six Physics Families + P1.2)

| Case ID / CTest | Family | Governing equation | Domain & grids | IC / BC & parameters | Integrator / solver & final time | Independent reference | Norm, tolerance & negative control |
|---|---|---|---|---|---|---|---|
| `p1.nonfinite_precheck` (`p1.accuracy_protocol[_mpi]`) | Protocol | Collective reduction contract | Synthetic 16 cells/rank (`np=1,2`) | Uniform `1.0` clean; `quiet_NaN()` on last rank | `computeGlobalNorms` pre-check | Exact `0.0` | Rejects non-finite values via `MPI_LAND` before sum/max reductions; NaN negative control required |
| `p1.spectral_decay_2d_{r2c,c2c}`, `p1.spectral_decay_3d_r2c` (`p1.accuracy_protocol[_mpi]`, `fft.*`, `m2.r2c_*`) | FFT & operators | Spectral Laplacian `Δu = FFT⁻¹(-|k|² FFT(u))` | Periodic `[0,2π]^d`: 2D `N=16,32,64,128`, 3D `N=8,16,32` | Analytic Poisson kernel `P_r`, `r=0.5`, periodic | Direct heFFTe/PocketFFT `R2C` & `C2C` | Exact closed-form `P_r''` sum | Global volume-weighted `L2`/`L∞`; decay ratios reported, `floor=true` at `1e-12` (no bogus polynomial slope); neg: `+1%` scale perturbation fails bound |
| `p1.mms_ch_ssi_temporal` (`p1.accuracy_protocol[_mpi]`, `test_ch_dt_convergence`, `test_ch_linear_mode`, `test_ch_mass_conservation`) | Periodic PF (conserved) | `∂_t φ = Δ(φ³ - φ - Δφ) + S` (`FreeEnergy_mms_ch`) | Periodic `[0,2π]^2`, `N=32` (`N=64` floor check) | `φ(x,y,t)=e^{-t}sin(x)sin(y)` | `StabilizedSemiImplicit`, `T=0.2`, `dt=4e-3,2e-3,1e-3,5e-4` | Analytic MMS | Global `L2`/`L∞`, `p∈[0.90,1.10]`, `E_L2(5e-4)≤1e-3`, spatial floor `<1e-3`; neg: `+1e-2` IC offset fails bound |
| `p1.mms_ac_{ssi,abm}_temporal` (`p1.accuracy_protocol[_mpi]`, `test_regression_mms_ac`, `test_abm_lyapunov`) | Periodic PF (non-conserved) | `∂_t φ = Δφ - (φ³ - φ) + S` (`FreeEnergy_mms_ac`) | Periodic `[0,2π]^2`, `N=32` | `φ(x,y,t)=e^{-t}sin(x)sin(y)` | `SSI` & `ABM(2,2,1)` incl. startup, `T=0.5`, `dt=2e-2..2.5e-3` | Analytic MMS | Global `L2`/`L∞`, `p∈[0.90,1.15]` (backward-Euler linear term caps order at 1) |
| `p1.abm_explicit_order3` (`p1.accuracy_protocol[_mpi]`, `test_abm`) | Periodic PF (integrator) | `∂_t u = 1 - 2t + 0.5t² + 0.25t³` (`L=0`) | Periodic `[0,1]^2`, `N=8` | `u(0)=0`, uniform | `ABM(3,3,1)` incl. AB1/AM2 startup, `T=0.8`, `dt=0.1..0.0125` | Exact polynomial integral | Global `L2`/`L∞`, `p≥2.5` (measured `3.0000`); neg: `+1e-3` endpoint perturbation fails `1e-4` bound |
| `p1.energy_policies` (`p1.accuracy_protocol[_mpi]`, `test_lyapunov_negative_control`) | Energy laws | Closed AC/CH, driven AC (`src=0.2`), driven CH, `reactionDiffusion` | Periodic `[0,8]^2`, `N=16` | Smooth cos/sin ICs | `SSI`, 10 steps (dissipation), `T=0.04`, `dt=4e-3..1e-3` (budget) | Continuum energy/work law & analytic `|∇c|²` quadrature | `Dissipation`: monotone drop; driven AC: residual shrinks at `O(dt)`; `Diagnostic`: quadrature rel err `≤1e-12`; `None`: `lyapunov()` throws `"EnergyPolicy::None"` |
| `p1.gp_mms_temporal` (`p1.accuracy_protocol[_mpi]`, `m3.mms`, `m3.transport_conservation`, `stefan.validation`, `fission_gas.*`) | Coupled models | Unequal-`χ` grand potential `(φ, c)` (`FreeEnergy_gp_mms`) | Periodic `[0,2π]^2`, `N=32` (`N=64` floor check) | `φ* = 0.5 + 0.05 sin(x) cos(t)`, `μ* = 0.1 + 0.02 cos(x) sin(t)` | `SSI`, `T=0.5`, `dt=T/64..T/512` | Analytic `φ*, c*, μ*` | Global `L2`/`L∞` for `φ,c,μ`, `p∈[0.90,1.15]`, spatial floor `<1e-3`; neg: `+5e-3` `φ` IC perturbation fails bound |
| Runtime equation suite (`eq.host_{2d,3d}_qualification`, `eq.ch_production`, `eq.frontend_parity`) | Runtime equations | Assembled `EquationSystem` AC/CH/multi-group | 2D & 3D periodic, `np=1,2` | Smooth profiles, frozen inputs, grouped densities | `SSI` & `ABM` | Hand-written / generated parity & discrete Fourier sum | Field parity `≤1e-12`, transform count exact, frozen inputs immutable |
| `p1.boundary_fv_2d_refinement` (`p1.accuracy_protocol[_mpi]`, `bc.transform_eigenpairs`, `bc.distributed_conduction_*`, `wave3.generic_boundary_fv*`) | Mixed boundaries | `-∇·(k ∇T) = S`, `k=3.1` | `[0,1.7]×[0,2.3]`, `8×16, 16×32, 32×64, 64×128` | Insulated x, Dirichlet y (`500`/`300`), `T=T_lin+12 sin(πy/Ly)cos(2πx/Lx)` | `BoundaryConduction` PCG (`rtol=1e-12`) | Exact continuum MMS | Global `L2`/`L∞`, `p∈[1.90,2.10]`, flux balance normalized by `max(|q_i|, |∫S|, 1)`; neg: `+5%` `k` perturbation fails `0.1` bound |
| `p1.homogenization_contrast_sweep` (`p1.accuracy_protocol[_mpi]`, `m4.laminate_2d`, `m5.laminate_exact`, `m5.eshelby`, `m6.pipeline_endtoend`) | Homogenization | Periodic steady conduction & linear elasticity | `32×32`, 50/50 x₁-aligned laminate | Thermal `k₂/k₁∈{10,100,1000}`; elastic `λ=μ∈{1,c}`, `c∈{4,16,64}` | `ThermalCell` / `MechanicsCell` (`η≤1e-10`) | Exact series/parallel & `laminateStiffnessX1` closed forms | Rel err `≤1e-8`, symmetry, `η≤1e-10`; neg: `+5%` phase-2 conductivity fails `1e-3` bound |
| `p1.restart_protocol` & `gpu.p1_restart_host_device` | P1.2 long runs & restart | `double_well_ch`, `grain_growth` (4 fields), `gp_fixture` (2 fields), `spinodal_ch` | `32×32` Host (`np=1,2,4`); `16×16` H↔D (T400) | Splits at steps `{1,5,25}` of `40`; `OutputSeries` every 5 steps | `SSI` & `ABM(3,3,1)`; direct & `FieldState` | Continuous reference & untouched twin solver | Field `L∞,L2≤1e-13` (H↔D `≤1e-12`), mass drift `≤1e-12`, 9 unique PVD frames, `FieldState` ABM explicit refusal, 5 late/rank-local refusals byte-exact (incl. live ABM history) |

## 2. Measured Refinement Tables (`np=1`, Host)

All values below are reproduced from [p1_refinement_tables.json](p1_refinement_tables.json) (revision `7aff7d1`, `OMP_NUM_THREADS=1`). `np=2` results passed all identical checks.

### Temporal refinement & spatial-floor checks

| Case | Level (`dt`) | Steps | Global `L2` | Global `L∞` | `p(L2)` | `p(L∞)` | Note |
|---|---:|---:|---:|---:|---:|---:|---|
| `p1.mms_ch_ssi_temporal` | `4.0e-3` | 50 | `1.7417e-03` | `3.2019e-03` | — | — | spatial floor `2.48e-11` |
| | `2.0e-3` | 100 | `8.7748e-04` | `1.6129e-03` | `0.9891` | `0.9893` | |
| | `1.0e-3` | 200 | `4.4042e-04` | `8.0949e-04` | `0.9945` | `0.9946` | |
| | `5.0e-4` | 400 | `2.2063e-04` | `4.0551e-04` | `0.9972` | `0.9973` | |
| `p1.mms_ac_ssi_temporal` | `2.0e-2` | 25 | `1.2707e-02` | `2.4149e-02` | — | — | |
| | `1.0e-2` | 50 | `6.5574e-03` | `1.2465e-02` | `0.9544` | `0.9540` | |
| | `5.0e-3` | 100 | `3.3324e-03` | `6.3362e-03` | `0.9766` | `0.9763` | |
| | `2.5e-3` | 200 | `1.6800e-03` | `3.1947e-03` | `0.9881` | `0.9879` | |
| `p1.mms_ac_abm_temporal` | `2.0e-2` | 25 | `2.4296e-03` | `4.6211e-03` | — | — | backward-Euler linear caps `p=1` |
| | `1.0e-2` | 50 | `1.2233e-03` | `2.3267e-03` | `0.9899` | `0.9900` | |
| | `5.0e-3` | 100 | `6.1382e-04` | `1.1674e-03` | `0.9949` | `0.9949` | |
| | `2.5e-3` | 200 | `3.0746e-04` | `5.8475e-04` | `0.9974` | `0.9974` | |
| `p1.abm_explicit_order3` | `1.0e-1` | 8 | `1.3333e-04` | `1.3333e-04` | — | — | `L=0` cubic-forced ODE |
| | `5.0e-2` | 16 | `1.6667e-05` | `1.6667e-05` | `3.0000` | `3.0000` | |
| | `2.5e-2` | 32 | `2.0833e-06` | `2.0833e-06` | `3.0000` | `3.0000` | |
| | `1.25e-2` | 64 | `2.6042e-07` | `2.6042e-07` | `3.0000` | `3.0000` | |
| `p1.gp_mms_temporal` | `T/64` | 64 | `8.4242e-05` | `1.1901e-04` | — | — | spatial floor `3.74e-11` |
| | `T/128` | 128 | `4.2198e-05` | `5.9611e-05` | `0.9974` | `0.9974` | |
| | `T/256` | 256 | `2.1118e-05` | `2.9833e-05` | `0.9987` | `0.9987` | |
| | `T/512` | 512 | `1.0564e-05` | `1.4923e-05` | `0.9993` | `0.9993` | |

### Spatial decay (spectral) & FV refinement

| Case | Grid | Global `L2` | Global `L∞` | Decay ratio / `p(L2)` | Floor / Flux balance |
|---|---|---:|---:|---:|---|
| `p1.spectral_decay_2d_r2c` | `16²` | `2.8510e-01` | `3.0000e+00` | — | — |
| | `32²` | `2.1701e-03` | `2.3438e-02` | `131.37×` | — |
| | `64²` | `6.6228e-08` | `7.1526e-07` | `32767.83×` | — |
| | `128²` | `3.1967e-12` | `2.8678e-11` | floor reached | `floorL2=true` |
| `p1.spectral_decay_2d_c2c` | `128²` | `2.3134e-12` | `2.2652e-11` | floor reached | `floorL2=true` |
| `p1.spectral_decay_3d_r2c` | `8³` | `6.8101e+00` | `1.0842e+02` | — | — |
| | `16³` | `4.5905e-01` | `1.3500e+01` | `14.84×` | — |
| | `32³` | `3.4313e-03` | `1.0547e-01` | `133.78×` | — |
| `p1.boundary_fv_2d_refinement` | `8×16` | `2.8070e-01` | `5.1617e-01` | — | `bal=2.22e-15` (1 it) |
| | `16×32` | `6.8853e-02` | `1.3490e-01` | `p=2.0275` | `bal=3.16e-14` (1 it) |
| | `32×64` | `1.7132e-02` | `3.4089e-02` | `p=2.0068` | `bal=2.20e-15` (1 it) |
| | `64×128` | `4.2779e-03` | `8.5449e-03` | `p=2.0017` | `bal=1.16e-13` (1 it) |

### Homogenization contrast sweep & energy policies

| Check | Result |
|---|---|
| Thermal laminate `c=10, 100, 1000` | rel err `7.57e-15`, `4.45e-12`, `9.90e-13` (6–7 iters) |
| Elastic laminate `c=4, 16, 64` | rel err `1.91e-14`, `2.49e-14`, `4.96e-15` (10 iters) |
| Closed AC / CH (`Dissipation`) | monotone energy drop `0.1398` / `0.3081` over 10 steps |
| Driven AC source-work budget (`Diagnostic`) | residual `7.72e-5` (`dt=4e-3`) → `3.87e-5` (`2e-3`) → `1.94e-5` (`1e-3`) |
| Driven CH diagnostic energy (`Diagnostic`) | quadrature rel err `5.20e-16` |
| `reactionDiffusion` (`None`) | `lyapunov()` explicitly throws `"EnergyPolicy::None"` |

## 3. P1.2 Long-Run, Cross-Rank, Host↔Device & Refusal Summary

| Leg | Coverage | Worst observed metric |
|---|---|---|
| Long runs (`np=1`) | 3 models × `{SSI, ABM(3,3,1)}` × splits `{1, 5, 25}` of 40 (18 checks) | `L∞=4.02e-16`, mass drift `9.99e-16`, energy rel diff `0`, 9/9 PVD frames |
| Long runs (`np=2`) | Same 18 checks distributed | `L∞=4.02e-16`, mass drift `6.11e-16`, energy rel diff `0`, 9/9 PVD frames |
| Cross-rank Host restarts | `SSI`, `ABM(3,3,1)`, `FieldState SSI` across `1→2`, `2→1`, `2→4` (9 checks) | Direct `L∞=0.0`, `FieldState` `≤1e-12`, `FieldState` ABM explicitly refused |
| CUDA Host↔Device (T400) | `direct_ssi`, `direct_abm3`, `fieldstate_ssi` both directions (6 checks) | `L∞∈[1.67e-16, 3.33e-16]`, `FieldState` ABM explicitly refused on Device |
| Late & rank-local refusals (`np=2`) | `late_missing_u3`, `late_nan_u3`, `late_missing_abm_hist`, `rank_local_dt_mismatch`, `rank_local_history_reset_mismatch` | 5/5 refused on all ranks; fields, clock & 3-step ABM history byte-identical |

## 4. Reproduction Commands

Run Host and CUDA in **separate shells** (never mix Spack views):

```bash
# Host shell (alouette view)
export PATH="<host-spack-view>/bin:$PATH"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
ctest --test-dir out/p03-host -j1 -V -R '^p1\.(accuracy_protocol|accuracy_protocol_mpi|restart_protocol)$' --no-tests=error

# CUDA shell (alouette-gpu view, single T400)
export PATH="<cuda-spack-view>/bin:$PATH"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
ctest --test-dir out/p03-cuda -j1 -V -R '^gpu\.p1_restart_host_device$' --no-tests=error
./out/p03-cuda/tests/test_p1_restart_protocol worker host_device out/p03-cuda/tests/p1_hd_json_scratch \
  --json out/qualification/p1_cuda_host_device.json

# Combine in Host shell (never mixes views)
python3 scripts/report_p1.py --build out/p03-host \
  --merge-cuda-json out/qualification/p1_cuda_host_device.json \
  --summary-out docs/p1_refinement_tables.json
```
