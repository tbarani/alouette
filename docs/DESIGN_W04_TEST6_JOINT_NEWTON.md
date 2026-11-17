# W04: opt-in test6 joint Newton driver

Authorized by the user after W03 review, 2026-11-16. This is an alouette-only
implementation, not reference-run acceptance. The source/equation authority is
`DESIGN_PORE_TEST6_DISCRETE_MATCH.md` §§2–5; W03's independent oracle remains
the constitutive/spatial check. The old phase-only W04/test5 work order in
`ROADMAP_PORE_SLOTH_ALIGNMENT.md` is superseded for this implementation.

## Frozen implementation contract (before acceptance runs)

- `BoundaryPoreScheme::{LaggedV1,JointTest6}`, default LaggedV1. Early dispatch
  into a separate translation unit leaves the old step arithmetic unchanged.
- At entry: accepted `phi_n,psi_n,T_a`; temperature history `T_b` is explicit
  in the seven-field snapshot. Joint solve → steady heat → raw-mixture rho.
  Capacity is `C(phi_n,T_a)`; all other joint coefficients use trial phi/psi.
  Thermal history is `(T_a-T_b)/dt`. No additional potential solve after heat.
- Joint residual and four derivatives are exactly audit §4, with harmonic
  FV faces, no periodic wraps, phase Neumann and potential y Dirichlet.
  The derivative of each Dirichlet face coefficient is included in J10.
  Local derivatives and harmonic-rule derivatives are SymPy generated;
  no change to existing periodic/test5 constitutive arithmetic.
- Newton unknowns are **increments** `u,v`: trial `phi=phi_n+u`,
  `psi=psi_n+v`, time rates `u/dt,v/dt`. This is the reference rate-variable
  convention with a constant rescaling. It avoids losing tiny SI increments
  by subtracting two rounded O(1) states inside Newton. After convergence,
  heat uses the *stored* `phi_new-phi_n`, as the reference heat stage does.
  Tests report the difference between increment- and stored-state residuals.
- SI exploratory checks exposed cancellation at pure solid when evaluating
  `1-h(phi)` as a subtraction of expanded fifth-order polynomials. The new
  generated path uses the exact identity `1-h(phi)=h(1-phi)` near solid;
  clamped fractions and their complements are evaluated separately. It also
  splits affine psi terms into accepted psi plus increment before diffusion/
  local evaluation. These are algebraic identities, not coefficient retuning
  or tolerance relaxation. Legacy arithmetic stays unchanged. Failed pilot
  logs are retained under `/tmp/opencode/w04-demo-refinement-{01,02}/`.
- New code uses finite-state guards and coordinated input refusals. No phase
  clipping, no coefficient retuning, no automatic timestep retries.
- Damped Newton, Armijo `1e-4`, at most 20 iterations and 12 halvings.
  Right-preconditioned **flexible** restarted GMRES (restart 30, cap 300);
  two-pass modified Gram–Schmidt, global dot products, true residual check.
  Inner block solves may be inexact, hence FGMRES rather than fixed GMRES.
- Scale each equation by a fixed positive per-cell diagonal before Krylov:
  phase `1/dt`; potential `C_n/dt` plus homogeneous diffusion diagonal.
  Keep scales fixed throughout the step. Each equation's normalized RMS
  residual must pass separately: absolute `1e-12` plus relative `1e-9` times
  its own initial normalized RMS. A phase residual cannot hide a psi error.
  These are numerical controls, not the source's FE absolute tolerance.
- Preconditioner approximates block elimination: local J00, local J01/J10,
  approximate Schur mass plus variable-mobility diffusion. Only the
  *positive approximation* is approximately PCG-solved. Negative
  diagonals are replaced by their magnitudes in the preconditioner only;
  the actual residual/Jacobian retains its sign. **Pre-acceptance design
  amendment:** use the actual positive Schur diagonal (Jacobi), not a
  constant transform inverse: test6 mobility vanishes in pure solid and a
  constant mobility inverse does not represent these disconnected cells.
  Cap this inexact PCG at 100 iterations, relative 1e-2; FGMRES independently
  checks the actual joint system. No claim that the joint Jacobian is SPD.
- New mode refuses scalar stabilization and non-test6 interpolation (`q!=5`).
  A distinct fingerprint suffix includes the scheme, increment/history/rho
  conventions and all nonlinear/linear controls. Legacy fingerprint unchanged.
  Restarts reconstruct rho by the scheme's law, not silently by another law.
- Every failed nonlinear, Krylov, line-search or heat solve preserves all
  accepted fields, histories, time and last-accepted diagnostics.
- Report accepted Newton/Krylov iterations and normalized residuals.

## Acceptance ladder

1. Generated local laws vs model inside [0,1], raw rho outside; generated
   derivatives vs residual differences. Compare production spatial residual
   and all four production Jacobian actions with an independent face-once
   oracle on nonuniform states; use W03's `2e-8` term and `2e-4` SI Jv bounds.
2. Generic FGMRES nonsymmetric dense-system anchor, happy breakdown, cap
   refusal and true residual. Tiny O(1) joint Newton endpoint vs independent
   dense FV Newton: normalized residual <=1e-9, endpoint <=1e-8.
3. Nonzero implicit barrier/driving fixtures, both thermal histories active,
   multi-step previous-heat schedule, forced failures, restart continuation
   and wrong-scheme refusal.
4. np=1/2/3/4 including uneven/single-row slabs: full-field discrepancy <=1e-8
   on O(1) data; rank-local invalid input refused collectively under timeout.
5. Existing boundary/periodic regression, full default suite, docs/whitespace.

## Executed outcome (2026-11-16)

Implemented as specified, with two pre-acceptance algebraic corrections found
by the SI pilot: the exact complement identity `1-h(phi)=h(1-phi)` near pure
solid, and separate evaluation of accepted `psi` plus increment instead of
differencing a tiny increment against a large `psi_eq`. Both are identities,
not coefficient/tolerance changes; the failed pilot logs are retained.

Executed checks, all green: `bc.joint_test6` serial, `bc.joint_test6_mpi_2/3/4`,
and `bc.joint_test6_si_oracle`; the focused `bc.*` suite is **28/28**. The
production residual and four Jacobian blocks match the W03 independent
face-once/symbolic oracle; the joint endpoint matches an independent dense
Newton at `1e-8`; heat matches dense heat at `1e-10`; raw rho matches at
`1e-12`; forced Newton/Krylov/heat/Armijo/history failures are transactional;
same-rank restart continues bit-identically; wrong-scheme restart and
rank-disagreeing controls are refused. The near-solid generated
mobility/capacity/derivative match an 80-digit oracle at `5e-13`.

At fixed final time `1e-7 s` on 200×400, the phase-field difference is
`3.686e-5` (`dt=1e-8` vs `5e-9`) and `1.840e-5` (`5e-9` vs `2.5e-9`), ratio
**2.00** (first order). At `dt=2.5e-9`, 24×2 versus 8×1 full fields agree to
`phi 4.985e-14`, `T 2.274e-13`, `psi 2.274e-13`, `rho 2.600e-19`; median step
wall is `0.079352 s` versus `0.172092 s` (**2.17×**). Evidence:
`evidence/pore_sloth_alignment/w04_joint/`.

The full default suite passed **273/273** (171 serial in 238.11 s, 102 MPI in
987.80 s); the build is warning-free and Doxygen/whitespace checks pass. The
MGIS tree was not re-run.

## User-requested long demonstration

Only after the solver gates pass. Preserve the frozen 10x20 W03 fixture as an
assembly test; use a separately named interface-resolved demonstration.
Measure timestep sensitivity and cost on short windows first. Benchmark the
requested 24 MPI ranks x 2 OpenMP threads with explicit binding, versus a
smaller placement; this machine has 32 physical cores/64 logical CPUs, so
48 threads necessarily use SMT. Do not call it 48 physical cores.
Use distinct output directories, checkpointing and ParaView frames, and record
parameters/commands. Report measured motion and deformation (or absence);
never adjust mobility/density merely to manufacture a moving movie. Long
trajectory/shape accuracy and source-default visibility remain to be measured.
No SLOTH build/run, no AMR/GPU/3D/physical-validation claim.

**Executed (2026-11-16).** The 200×400, `dt=2.5e-9`, 20,000-step run to
`5e-5 s` completed on 24×2 with Newton 3 / FGMRES 15 at every step. The
reflected contour moved `14.15 µm` downward; area changed `-0.156%`,
circularity `-1.52e-3`, width/height `-2.32e-2` (height `50.48 µm` vs width
`49.31 µm`). The final checkpoint restarted serially and on 24 ranks with
`phi` agreement `2.887e-15` and bit-identical histories. The source-default
density (`rhos_tilde=39100`) still shows no measurable motion in the short
window; the moving demonstration is the separately named script-density case.
Full record, movie and limits:
`evidence/pore_sloth_alignment/joint_demo_2026-11-16/`.

A second, longer-in-y demonstration used a 50×200 µm box with the pore
centered at `y=100 µm`, `dt=5e-9`, 20,000 steps to `1e-4 s`, 24×2. It moved
`31.79 µm` downward (1.27 radii); width/height went `1.000 -> 0.905`
(height `52.57 µm` vs width `47.57 µm`), circularity `0.99999 -> 0.99294`,
area `-0.413%`. The final checkpoint restarted serially and on 24 ranks with
`phi` agreement `8.549e-15` and bit-identical histories. Record and movie:
`evidence/pore_sloth_alignment/joint_demo_200um_2026-11-16/`. The 50×300 µm
geometry was refused by the steady-heat PCG at the verified `1e-12`
tolerance (roundoff stagnation at `1e-6` against an `8.04e-7` stop), so it
was not run.

