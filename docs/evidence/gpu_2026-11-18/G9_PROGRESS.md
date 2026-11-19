# G9 exit record — CUDA Adams-Bashforth-Moulton

G9 is closed for opt-in CUDA ABM stepping. Host remains the default through
the existing constructor; a new trailing `ExecutionKind`/`CudaTransport`
constructor selects CUDA. The multistep history and the `u^n` copy are
allocated once in device `Field<std::complex<double>>` storage. Device updates
copy weights and materialize history views into fixed-size `Kokkos::Array`s
before launch, so no host `std::vector<Field>` is captured by a kernel.
History shifts use existing-storage `copy_from`, not Field assignment, so a
warm step allocates no Field.

Preserved policies: AB1–AB5 predictor cap, corrector cap, the unchanged
coefficient tables, the same implicit denominator, stage-end source time in
correctors, complete history invalidation when the effective h changes, and
the omitted-history checkpoint reset policy.

## Evidence (build-gpu, 2026-11-19)

- `gpu.abm_2d`, `gpu.abm_3d`: **2/2 PASS** for r2c and c2c. Each case runs
  AB1–AB5 plus a corrector/substep case, mid-run dt and substep changes,
  resident-step transfer checks and an allocation gate. Worst Host/CUDA
  scaled field error: `9.99201e-16` in both dimensions. The 2D case also
  checks that strict ABM restart refuses without `allow_history_reset`, that
  the explicit permission reports the reset, and that the restored evolved
  bytes and clock are unchanged.
- Host regression, GPU option OFF: `test_abm`, `test_abm_lyapunov`,
  `checkpoint.integration` and `checkpoint.integration_np2`: **4/4 PASS**.
  These cover the pinned constant-forcing/coefficient, manufactured
  time-dependent source, substep, dt/substep-change and corrector gates.

## Not established

The scheme remains first order regardless of predictor order; G9 does not
claim higher-order full stiff integration. CUDA ABM is validated for the
supported periodic models in these serial cases. No multi-GPU, cross-rank ABM
bitwise identity or performance claim is made.
