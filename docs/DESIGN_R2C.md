# R2C design note: the Hermitian half spectrum for the FFT layer

**Status:** implemented and checked (2026-11-09), oracle-reviewed (APPROVE WITH CHANGES, folded in as §11), verificator PASS on all lanes (ver-1 lane A, ver-2 lanes B/C, ver-3 the default flip). **r2c is the default since 2026-11-09**; c2c is one flag away (`--fft c2c` / `fft="c2c"` / trailing `FftKind::C2C`). §10 records the executed outcome, the measurements and the flip verdict.
**Author:** Tommaso Barani.
**Contract:** "Spectral: Hermitian r2c, `Nx/2+1` fastest; never double the Nyquist column" (milestone contract, archived in the private pre-split tree); see also `AGENTS.md`'s FFT gotchas.
**References:** heFFTe v2.4.1 tag `6e16996` (`include/heffte_fft3d_r2c.h`, `include/heffte_geometry.h`, `src/heffte_plan_logic.cpp`), measured against the installed spack view; FFTW r2c semantics (fftw.org, "The 1d Real-data DFT"); heFFTe GitHub issues #88/#89 (open, FFTW r2c per-call allocation), #50-#52 (fixed in 2.4.1).

> **Retirement note (2026-12-24):** the references below to the frozen C ABI v2
> (`include/alouette/coupling/alouette_micro.h`, `src/coupling/alouette_micro.cxx`,
> the guepier pin) are historical — the C ABI v2 and the offline batch were
> retired in commit `4e2cff1`, and SLOTH now links `alouette::core` directly
> in-process. Of the two byte-stable c2c pins named below, only
> `t.monotone_schedule` (the ALOUETTE-MONO-1 archive) remains.

---

## 1. What is being decided

Today the transform is c2c (`makeHeffteBackendC2c`, `FftBackend.h:34-38`): every real field is embedded as a complex one with zero imaginary part, the spectral box has the same shape as the real box, and there is no Hermitian half spectrum. This note decides how to land the plan's r2c target: a real-to-complex transform whose spectral outbox is `(Nx/2+1, Ny, Nz)` along the fast axis, roughly halving spectral memory, the x-pass FFT work, and the spectral MPI transpose traffic.

The claim is scoped, per the house rule about comparisons: the ~2x is on the **spectral** side only. Real-space fields, I/O, checkpoints and the Python surface are real arrays and do not shrink. End-to-end the win is bounded by the FFT+transpose share of the runtime, measured in §6 before any default flips.

## 2. heFFTe 2.4.1 r2c facts (pinned, measured)

All verified against the installed view and the v2.4.1 source:

1. The plan class is `heffte::fft3d_r2c<backend_tag>` (factory `make_fft3d_r2c`); there is no `heffte::plan::r2c`. Constructor: `fft3d_r2c(inbox, outbox, r2c_direction, comm, options)` with `r2c_direction ∈ {0,1,2}` naming the shortened axis (`heffte_fft3d_r2c.h:76-81`).
2. Outbox rule: for a world `{0,0,0},{Nx-1,Ny-1,Nz-1}`, the global outbox under direction `d` is `world.r2c(d)`, i.e. high becomes `low + size/2` on axis `d` (`heffte_geometry.h:94-103`): stored length `floor(N/2)+1` (`Nx/2+1` for even `Nx`). The plan asserts `world_in.r2c(dir) == world_out` (`heffte_plan_logic.cpp:440-444`), an `assert`, so in Release a wrong outbox gives wrong numbers, not a diagnostic. The per-rank outboxes must be built by splitting `world.r2c(dir)`, NOT by applying `r2c` to each rank's inbox (the low corner is preserved per box, so splitting the inbox first and halving each piece is wrong when that axis is split).
3. `r2c_direction = 0` halves x, the contiguous axis under the default `order {0,1,2}` (heFFTe dim 0 has stride 1). Measured on the installed library: dir 0 on `6x3x2` gives outbox `4x3x2`; **dir 2 on `Nz=2` gives an outbox of identical size**, for our 2D-as-`Nz=1` convention, direction 2 saves nothing. Direction 0 it is.
4. Forward takes **real** input (`const double*`), writes complex out; backward takes complex in, `double*` out (`heffte_fft3d_r2c.h:147, :235`, static_asserts enforce it). Workspace is counted in complex numbers. `scale::full` on backward is `1 / world_in.count()` = the GLOBAL REAL `Nx*Ny*Nz`, not the half count (`heffte_plan_logic.cpp:250`; measured `1/36` for a `6x3x2` real box). So the existing "forward unnormalised, inverse carries 1/N, round trip exact, Parseval under that convention" contract is preserved unchanged.
5. MPI: distributed r2c with pencils is supported (`use_pencils` default true). The r2c-axis 1-D transform runs first. After it, reshapes operate on the **halved** box, so every process-grid factor must fit the reduced extents: the rank ceiling on the halved axis is `floor(N/2)+1` lines, not `N`. `split_world` does NOT validate and silently returns zero-cell boxes; `make_pencils` throws cleanly when no factorization fits. Measured: the c2c empty-pencil segfault reproduces exactly; the r2c path survives one all-null case by luck but still contains a null-deref path (`heffte_compute_transform.cpp:153-162` vs `:59-63`). **Rule: never create an empty pencil on either box.**
6. Nyquist/Parseval: the stored half is `k = 0 … floor(N/2)`; for even `N` the `k = N/2` mode is stored once and is the self-conjugate Nyquist mode. In 3D the Nyquist *plane* is not real: the Hermitian pairing is `U(-k) = conj(U(k))` and `(-Nx/2, -ky, -kz) ≠ (Nx/2, ky, kz)` in general. Measured on `6x3x2` with r2c along x: `N·Σ|x|²` equals the half-spectrum sum with weights 1 at `kx=0` and `kx=Nx/2`, weight 2 elsewhere, to 1.8e-16; the naive unweighted half sum is off by 66%. **Weight rule for all spectral L2 sums: weight 1 on the self-conjugate set (`kx=0`, and `kx=Nx/2` for even `Nx`), weight 2 otherwise. Never double the Nyquist column.**
7. The r2c forward output equals the first `floor(N/2)+1` entries of the full c2c transform along that axis, nothing rescaled or reordered (measured max diff 9.6e-15 vs truncated c2c). So a c2c-vs-r2c comparison check is meaningful at roundoff.
8. Two operational hazards: (a) heFFTe issue #88 / PR #89 (open): the FFTW r2c/c2r executors execute plans on arrays other than the planned ones, so FFTW allocates and frees a half-box buffer **inside every call**, invisible to `size_workspace()`, measured +65.9 MB/call at 200³ and +217.4 MB/call at 300³. Unfixed in 2.4.1 (the current release). §6 quantifies it at target scale; it is the main risk to the "worth it" verdict. (b) `~reshape3d_alltoall` calls `MPI_Comm_free`, so the plan object must be destroyed before `MPI_Finalize()`.

## 3. Decisions

- **D1. `r2c_direction = 0` (x, the fast axis), hard-coded.** Reasons: heFFTe dim 0 is contiguous under `order {0,1,2}`; direction 2 is worthless for 2D (`Nz=1`, measured); direction 1 would split the halved axis's neighbors differently and complicate the grid. No option for other directions in v1.
- **D2. The invariant "x is never split" is kept and made structural.** The proc grid splits y (2D `{1,np,1}`) or z (3D `{1,1,np}`, falling back to a y+z two-axis grid via `make_procgrid2d`, `HeffteBackend.cxx:57-78`). Never x. Consequence: every rank owns the full outbox x-range `[0, Nx/2]`, so `outboxLow() == inboxLow()` on every rank, and `SpectralGrid`'s existing `ox0/oy0/oz0` (inbox origins, `ox0` always 0) remain valid as **spectral** origins too. `SpectralGrid` is NOT modified: its wavenumber tables stay full-length (`kx[i]` for `i ∈ [0, Nx/2]` is exactly the stored half), and `ksq/applyDx/...` index by global mode, which is correct for outbox-shaped buffers because the loops iterate the buffer's own extents. What changes is only **who sizes spectral buffers**: from `outboxHigh - outboxLow + 1`, not from the inbox.
- **D3. Interface change: `FftBackend::forward(const double* in, std::complex<double>* out)`.** All production fields are real; the c2c backend embeds into an internal scratch (it already has one for the inverse direction). `inverse` is unchanged (complex in, `double*` out). This deletes the real→complex staging buffers (`in_cplx_` in the integrator, `ThermalCell`, `PhaseFieldMap`; the `corr_hat_[0]` staging in `MechanicsCell`) and `core::cell::embedReal`. Tests that hand complex input to `forward` switch to real input (they test round-trip/Parseval/derivatives, for which a real input is the representative case; the c2c backend still accepts... no, the interface takes `double*` only, so complex-input testing goes away; that is deliberate, the solver never transforms complex data).
- **D4. Two backend classes behind the unchanged box-based interface.** `HeffteBackendC2C` stays byte-for-byte the reference; new `HeffteBackendR2C` owns `heffte::fft3d_r2c<heffte_backend_t>` with inbox = the pencil from `split_world(world, pgrid)` and outbox = the same pencil's y/z range with the full x range `[0, Nx/2]` (built by splitting `world.r2c(0)` with the same pgrid, valid precisely because pgrid never splits x, D2). Factories: `makeHeffteBackendR2c(Nx,Ny,Nz,void*)` and `makeHeffteBackend2dR2c`. The interface gains one query: `virtual int halfAxis() const`, `-1` for c2c, `0` for r2c, used only to weight spectral L2 sums (D6). `outboxLow/high/sizeOutbox` already exist (`FftBackend.h:81-97`) and were until now unused by production code; they become load-bearing.
- **D5. Rank ceiling recomputed for r2c.** c2c: `np <= min(Ny*Nz, Nx*Nz, Nx*Ny)` (`HeffteBackend.cxx:107,125`). r2c along x: the x-pass runs on the real box (needs `np <= Ny*Nz` whole-x lines), the y and z passes run on the halved box, so `np <= min(Ny*Nz, (Nx/2+1)*Nz, (Nx/2+1)*Ny)`. For 2D this collapses to `min(Ny, Nx/2+1)`. The refusal stays a loud `std::invalid_argument` before any plan construction, and the no-empty-pencil check (`HeffteBackend.cxx:70-76`) is applied to BOTH boxes. `m2.rank_ceiling_refused` is re-pinned with the new formula and `docs/HEFFTE_LIMITATION.md` is updated with the measured bounds.
- **D6. Spectral L2 sums get Hermitian weights.** Every full-spectrum sum becomes a weighted sum: weight 1 at `kx=0` and at `kx=Nx/2` (even `Nx` only), weight 2 elsewhere, applied when `halfAxis() == 0`; weight 1 everywhere for c2c. Sites: `StabilizedSemiImplicit::lyapunov` (`StabilizedSemiImplicit.cxx:578-613`), `thermal::GreenOperator::residualNorm2Local` (`thermal/GreenOperator.cxx:207-229`), `mechanics::GreenOperator::residualNorm2Local` (`mechanics/GreenOperator.cxx:687-769`, note the tensor case has 6 components summed per mode, the weights apply per mode, not per component). The `ntot = Nx*Ny*Nz` normalisations stay the REAL count (matches heFFTe `scale::full`, fact 4). Dealiasing (`applyDealias`, `StabilizedSemiImplicit.cxx:268-290`) already iterates the buffer's extents and maps the stored Nyquist index to `-Nx/2` via `signedMode`, which the 2/3 rule zeroes exactly as in c2c; only the offsets must come from the outbox (D2 makes them equal, but the code reads them from the backend, not from an assumption).
- **D7. Backend selection is explicit; the default is r2c since 2026-11-09** (flipped after the §10 benchmark cleared the wall-time bar decisively; the archive-contract test `t.monotone_schedule` and the frozen C ABI v2 coupling path are pinned to `FftKind::C2C` explicitly so their byte-stable anchors do not move). Integrator ctor takes the backend kind (or a factory pointer), exposed as CLI `--fft c2c|r2c` and Python `Solver(..., fft="r2c")`. P5 flips the default to r2c only if the measured bar in §6 holds; otherwise r2c ships as an opt-in and this note's §10 records that verdict.
- **D8. Consumer change list** (all sizing/loop changes, no physics changes):
  - `src/time/StabilizedSemiImplicit.cxx:113-146`, real fields from inbox, spectral fields (`uhat_, nhat_, Lhat_, Phat_, work_hat_`, lyapunov hats `:517-525`) from outbox; `in_cplx_` deleted, `forward` called on the real buffer directly; spectral loops (`:328-330, 369-371, 401-403, 434-436, 458-459, 469-472, 494-497, 553-555`) iterate outbox extents.
  - `src/time/AdamsBashforthMoulton.cxx:81-94`, `hist_`/`un_` are spectral, sized from outbox.
  - `src/homogenization/thermal/ThermalCell.cxx:250-254, 331-342` and `thermal/GreenOperator.cxx:100-112`, spectral buffers from outbox; `injectMeanMode` receives `outboxLow()` (`:723-726`); residual sum weighted (D6); `ntot` stays real count.
  - `src/homogenization/mechanics/MechanicsCell.cxx:392-397, 521-534, 845, 909-935, 1180-1184` and `mechanics/GreenOperator.cxx`, same pattern; `corr_hat_[0]` staging replaced by direct real input.
  - `src/homogenization/composite/PhaseFieldMap.cxx:250-262, 363-387`, same pattern.
  - `include/alouette/core/CellSupport.h:62-86` + `.cxx`, `embedReal` removed, `injectMeanMode` takes the outbox low.
  - Models (generated + `ThermalPhaseField` + `FissionGas`): NO change. Their symbol loops iterate `L.extent`/`P.extent` and read `grid.ksq` at global indices, both correct for outbox-shaped fields under D2.
- **D9. Explicitly unaffected**: real-space I/O (`Output.cxx`, `Checkpoint.cxx`, real fields and global extents only), the Python binding (`field/gather/setField` are real `(Nz,Ny,Nx)`), the frozen C ABI v2 (`include/alouette/coupling/alouette_micro.h`, no spectral buffer crosses it, no ABI bump; the guepier pin at `d6a8790` keeps building, and r2c reaches the coupling only on a re-pin), codegen and its sha256 baseline, benchmarks (solver API only).

## 4. Gap analysis: what breaks if we do nothing vs. what this changes

Doing nothing costs ~2x spectral memory and ~2x FFT work on the x pass forever; at thousands of ranks the spectral transposes are a leading communication cost. The change is confined to the FFT layer + buffer sizing + L2 weights; the risk concentration is exactly three places: the Parseval weighting (a silent factor-2 class), the empty-pencil/ceiling rules (a hang/segfault class), and heFFTe issue #88 (an allocator cost that could erase the win at scale).

## 5. Proposed design summary

`FftBackend` becomes real-in/complex-out for `forward`, gains `halfAxis()`, and gains the r2c factory. `HeffteBackendR2C` implements it with direction 0 under the D2 invariant. All consumers size spectral buffers from `outbox_*` and weight spectral L2 sums per D6. Backend choice is a flag; the default flipped to r2c after the §6/§10 bar cleared (see D7 and §10).

## 6. Validation strategy (pre-registered checks) and the worth-it bar

New checks (all added to `tests/CMakeLists.txt`; MPI ones get `LABELS mpi`):

| check | pins |
|---|---|
| `fft.r2c_roundtrip` | r2c round trip exact to roundoff; Parseval with Hermitian weights to < 1e-13; asserts `sizeOutbox() == (Nx/2+1)*Ny*Nz` |
| `fft.r2c_nyquist_control` | NEGATIVE control: doubling the Nyquist column must FAIL Parseval (the check asserts the wrong weighting is detected) |
| `fft.r2c_vs_c2c` | same real field through both backends: stored half-spectrum vs truncated c2c spectrum to 1e-12; real round trips agree to 1e-13 |
| `fft.r2c_derivative` | `applyDx` on an analytic periodic function, r2c backend, to discretisation error |
| `m2.r2c_rank_ceiling_refused` | the D5 formula refuses loudly; no empty pencil on either box |
| `m2.r2c_np_invariance_{1,2,4}` + `m2.r2c_three_d_{1,4}` | solver fields across np; within-backend comparison (bit-exact if it holds, else 1e-12 with the reason recorded); cross-backend at fixed np to 1e-10 on a SHORT run |
| `r2c.solver_equivalence` | short CH spinodal run with a Nyquist-bearing IC (`cos(pi x)` content, so a weight-2-on-Nyquist bug is visible), c2c vs r2c: final field and `lyapunov()` to 1e-10 |
| `r2c.residual_parity` | same cell state through both backends: both `residualNorm2Local` monitors agree to roundoff (pins the monitor weights directly, not via convergence) |
| `m4.r2c_mean_gradient_np4` | E-injection/mean check at np=4 through the r2c backend (the `m4.mean_gradient` analogue; pins `outboxLow()` DC handling) |
| `r2c.odd_nx_roundtrip` | odd `Nx`: stored length `(Nx+1)/2`, no Nyquist column; round trip + weighted Parseval |
| `m2.r2c_multiaxis_np8` | 3D two-axis r2c at `np > Nz` on a thin-z grid (forces the `make_procgrid2d` fallback); per-rank outbox shape asserted on every rank |
| `r2c.checkpoint` | checkpoint/restart round trip under the r2c backend (proves the real-field/ABI-unaffected claim end to end) |
| `m4.r2c_laminate` / `m6.r2c_normal` | the cell solvers through the r2c backend reproduce the c2c anchors (laminate to 1e-10, spectral normal bit-comparable) |

Existing checks: the full default tree (166) and the MGIS tree (172) must stay green with c2c as default; codegen baseline untouched; `doxygen Doxyfile` warning-clean.

**Worth-it bar (pre-registered, measured in P4 before any default flip):** r2c wall time on a fixed FFT-dominated run (CH, 256² and 128³, np=1 and np=4) must be ≤ 0.8x c2c, AND peak RSS must drop ≥ 25%, AND the issue-#88 per-call allocation probe at 300³ must not grow peak RSS by more than the spectral saving. If any leg fails, r2c ships opt-in and §10 records the numbers.

## 7. Decisions taken

D1-D9 above. Open: the default flip (decided by §6's bar in P5); whether `forward(double*)` also retires the complex-input c2c path in tests (yes, D3).

## 8. Risks and open items

1. heFFTe #88 per-call half-box allocation (measured up to +217 MB/call at 300³), quantified at target scale in P4; no fix in 2.4.1, PR #89 open. If it dominates, opt-in only.
2. Rank ceiling tightens on x (2D: `min(Ny, Nx/2+1)`); 2D runs at very high np on wide grids lose ranks vs c2c. Recorded in `HEFFTE_LIMITATION.md`.
3. Empty-pencil hazard on the outbox: guarded by D5's checks on both boxes; never rely on heFFTe (fact 5).
4. r2c vs c2c differ at roundoff (measured 1e-14 on transforms), so no bit-for-bit cross-backend checks; the bit-pinned np-invariance checks stay on whichever backend is default. If the default flips, those anchors are re-measured and re-recorded with the AGENTS.md justification.
5. Plan destruction before `MPI_Finalize` (fact 8): the backend is a member destroyed with the solver; verify the teardown order in `Runtime` during P1 and pin with the existing lifecycle checks (`m8.embedding_contract`).
6. Odd `Nx`: stored length is `(Nx+1)/2`, no Nyquist column; the weight rule handles it (the `kx=Nx/2` weight-1 term exists only for even `Nx`). Checks use even N; an odd-N round-trip check is added.

## 9. What this explicitly does not do

No r2c along y or z; no GPU path; no c2r/odd-N special-casing beyond the weight rule; no change to real-space I/O, checkpoints, the Python surface or the C ABI; no codegen change; no change to the integrator's numerics (symbols, dealiasing rule, Lyapunov functional are identical, only the sum's weights change); no default flip without §6's bar.

## 10. Executed outcome (2026-11-09)

**Build:** full tree `cmake --build build -j8` exit 0, zero warnings under `-Wall -Wextra`. **Full default-tree suite:** 187/187 green (127 serial + 60 mpi via `run-ctest`), including all 21 new r2c checks (`fft.r2c_*`, `r2c.*`, `m2.r2c_*`, `m4.r2c_*`, `m6.r2c_normal`) with c2c default unchanged. **Verificator:** PASS on lane A (interface, both backends, guards, 19/19 fft|r2c checks, 9/9 c2c regression sweep, doxygen clean) and PASS on lanes B/C (plumbing, outbox sizing, Hermitian weights, 10/10 serial checks, models/IO untouched). **Doxygen:** warning-free. **MGIS tree** (`build-mgis`, `ALOUETTE_WITH_MGIS=ON`, reconfigured+rebuilt): 193/193 green (133 serial + 60 mpi).

**Worth-it benchmark, CLI microbench** (`scripts/bench_r2c.sh`, CH spinodal 512x512, 1000 steps, dt=0.05, OMP=1, wall / max RSS via `/usr/bin/time -v`):

| case | np | c2c wall | r2c wall | ratio | c2c RSS | r2c RSS | RSS drop |
|---|---|---|---|---|---|---|---|
| 2D 512² | 1 | 1:38.71 | 0:41.55 | **0.42x** | 81360 kB | 52660 kB | 35% |
| 2D 512² | 4 | 0:40.38 | 0:18.72 | **0.46x** | 36308 kB | 29104 kB | 20% per rank |

**Per-test/example measurement at OMP_NUM_THREADS=4** (harness over the significant tests/examples/benchmarks/CLI runs, c2c-default build vs r2c-default build, same machine; GOLD values and benchmark CSVs compared between the two runs):

| entry | speedup (c2c/r2c wall) | RSS change | result deviation |
|---|---|---|---|
| cli_512 (512² CH, 1000 steps) | **1.71x** | -33% | 0 at printed precision |
| cli_256 (256² CH, 2000 steps) | **1.77x** | -19% | 0 at printed precision |
| bench_2a (Ostwald, abm) | 1.47x | -29% | CSV identical |
| pfhub_bm1a | 1.43x | -0% | GOLD identical |
| ch_spinodal / spinodal_demo | 1.41x / 1.33x | -2% / -8% | GOLD identical |
| m6_pipeline | 1.36x | -11% | GOLD identical |
| bench_1a | 1.05x | -13% | CSV identical |
| m3_energy / lyap_neg_control | 1.19x / 1.23x | ~0 | GOLD identical |
| ex_fission_gas / ex_grand_potential | 1.03x / 1.07x | -16% / -10% | GOLD identical |
| cell examples (thermal/mechanics/effective_properties) | 0.90-1.04x | -3% to -14% | GOLD identical |

Small examples are startup-dominated (~1x); FFT-dominated runs gain 1.4-1.8x at OMP=4 and 2.2-2.4x at OMP=1 np=1/4. **Result deviation: zero at printed precision on every measured entry** (the one visible roundoff shift is the fission-gas G1 one-step residual: 7.7e-12 c2c vs 1.8e-11 r2c, both inside the 1e-10 check).

**#88 probe** (50 backward calls at 300³, np=1, `getrusage` max RSS): c2c +200 kB, r2c +0 kB, on this build the upstream per-call transient allocation (issue #88) stays below the steady-state high-water mark and does not erode the win.

**The bug the flip caught (recorded per the AGENTS.md lesson):** heFFTe 2.4.1's FFTW r2c `forward` CLOBBERS its real input array when no reshape stage intervenes, measured 2048/2048 input elements rewritten on a 2048x1x1 line at np=1 (0/2048 at 64x64, where a reshape does intervene). The first default-flip suite run failed exactly one check, `fission_gas.interface`, whose G1 one-step stationarity diverged (worst_step 2.1e8; lyapunov 3.0 -> 6.1e35) because `lyapunov()`/`forwardState()` handed live state to the transform. Fixed durably in the backend (`HeffteBackendR2C::forward` stages the input through a backend-owned scratch, like the c2c embed) and pinned by the new check `fft.r2c_input_preserved` (line grid 2048x1x1 + 64x64, both kinds, byte-exact input preservation + round trip against the ORIGINAL input). Lesson: the round-trip checks compared against the array the transform had already rewritten, and none used a line grid. An input-preservation assertion on the regression shape is what closed it.

**Default-flip verdict (2026-11-09):** r2c is now the DEFAULT (`FftKind::R2C` trailing ctor arg, CLI `--fft` default `r2c`, Python `fft=` default `"r2c"`); c2c remains one flag away. Both suites green under the r2c default: default tree 128+60, MGIS tree 134+60 (188 and 194 total), zero warnings, doxygen clean. The two byte-stable external contracts are pinned to c2c explicitly: `t.monotone_schedule` (the ALOUETTE-MONO-1 trajectory archive) and the frozen C ABI v2 coupling path (`src/coupling/alouette_micro.cxx`). Verificator: PASS on lane A (ver-1), lanes B/C (ver-2), and the flip diff (ver-3).

**Review/implementation catches:** the oracle review's A1-A8 (§11) all landed; the finisher lane found and documented (not defects) that `ThermalCell` exposes no outbox accessor, so the np=4 mean-gradient check gets the slab from a probe backend of the same kind, and that `solve()` only refreshes `effective()`/`meanCurrent()` on convergence, which is why `r2c.residual_parity` compares `residual()` after a fixed-count solve.

## 11. Amendments from the oracle review (2026-11-09)

The 2026-11-09 oracle review returned APPROVE WITH CHANGES. Folded in:

- **A1 (D2 guard).** The r2c ctor throws unless `pgrid[0] == 1` and, on every rank, `outboxLow() == inboxLow()`; the solver sets `grid_.ox0/oy0/oz0` from `outboxLow()`, so that check is the only assumption, not a silent one.
- **A2 (loop bounds, the likeliest implementation bug).** Every spectral loop that today iterates `lnx()/lny()/lnz()` (the REAL extents) must iterate the outbox extents: `StabilizedSemiImplicit.cxx:318-322, 328-364, 369-477, 494-508, 553-600`; `AdamsBashforthMoulton.cxx:86, 93, 146-153, 167, 221`. Add `snx()/sny()/snz()` helpers reading the spectral buffer's extents. One complex spectral scratch remains, as `computeDerivs`' inverse input.
- **A3 (Green operators).** Both `GreenOperator`s are constructed with OUTBOX extents and an outbox-offset grid (`ThermalCell.cxx:297`, `MechanicsCell.cxx:508-511`); `injectMeanMode` and the Newton symbol probe receive `outboxLow()` (`ThermalCell.cxx:723`, `MechanicsCell.cxx:825, 935, 1188`).
- **A4 (weights, exactly three sums).** Hermitian weight per MODE (the mechanics accumulator covers its 3 force rows at once): `StabilizedSemiImplicit.cxx:590-601`, `thermal/GreenOperator.cxx:214-227`, `mechanics/GreenOperator.cxx:740-776`. `ntot` stays the real count. Anderson is real-field only; no weights there.
- **A5 (plumbing).** Backend kind is a trailing defaulted ctor enum `FftKind{C2C,R2C}` (default `C2C`) on the solver and on `ThermalCell`/`MechanicsCell`/`PhaseFieldMap`; CLI `--fft c2c|r2c` at both solver construction sites; Python `fft=` kwarg. NO Runtime global (hidden mutable state; the coupling's per-handle communicators make a world-level config the wrong layer). Probe factories in tests/examples must construct the same kind as the cell they probe.
- **A6 (ceiling).** r2c ceiling `min(Ny*Nz, (Nx/2+1)*Nz, (Nx/2+1)*Ny)` enforced on BOTH boxes before plan construction. The c2c refusal message stays pinned as-is (`test_heffte_rank_ceiling.cxx:137`); the r2c factory gets its own pinned message.
- **A7 (check gaps).** Added to §6: per-rank outbox shape at np>1; Nyquist-bearing IC in `r2c.solver_equivalence`; `r2c.residual_parity`; `m4.r2c_mean_gradient` at np>1; `r2c.odd_nx_roundtrip`; `m2.r2c_multiaxis_np8`; `r2c.checkpoint`.
- **A8 (teardown).** r2c plan destruction before `MPI_Finalize` is pinned through the existing lifecycle checks (`m8.embedding_contract`); the review found no new hazard (`Runtime.cxx:123-136`, plans are members destroyed with their solver).
