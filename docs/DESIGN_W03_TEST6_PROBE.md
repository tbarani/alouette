# W03 test6 prescribed-step probe: frozen verification protocol

This protocol is recorded before implementing/running its acceptance tests.
It extends the reviewed pointwise probe, without introducing the W04
production joint Newton solver or running SLOTH.

## Inputs and semantics

Use `test6-uniform-defaults-v1` in `DESIGN_PORE_TEST6_DISCRETE_MATCH.md` §6:
10 x 20 Cartesian cell centres on 50 x 100 µm; dt=1e-9 s; source-default
thermodynamic/transport data, computed phase mobility, AMR off.
The executable prescribes accepted and trial `(phi,psi)` endpoints. It probes
the joint residual, then passes the prescribed phase increment to the real
`BoundaryConduction` steady heat solver and reconstructs rho. It does not
solve the joint nonlinear equations. This is the “probe exactly one step”
option of W03, not a monolithic evolution implementation.

Four cases, using normalized cell-centre coordinates X=x/Lx, Y=y/Ly:

| Case | Prescribed endpoint/state |
|---|---|
| equilibrium | phi_n=phi=0; T_a=T_b=2000; psi_n=psi=psi_eq(2000) |
| barrier | phi_n=phi=0.25; otherwise equilibrium values |
| driving | phi_n=phi=0.5; T_a=T_b=2000; psi=psi_eq(2000)+sin²(pi Y)*(1+0.2 cos(pi X)); psi_n=psi_eq(2000) |
| coupled | phi_n=0.5+0.2 cos(pi X)cos(2pi Y); phi=phi_n+1e-10 cos(pi X)cos(2pi Y); T_a=2005-10Y+0.1 cos(pi X)sin(pi Y); T_b=T_a-0.5 sin(pi Y); psi_n=psi_eq(T_a); psi=psi_n+sin²(pi Y)*(1+0.2 cos(pi X)) |

Phase normal gradients vanish at every face. Potential perturbations vanish
at the hot/cold faces and have zero x-normal gradients; boundary values are
psi_eq(2005/1995) for coupled, psi_eq(2000) otherwise. Temperature perturbations
vanish at the Dirichlet faces. These are analytic traces; the FV closure is
still its own discrete approximation. The prescribed states need not solve
the joint equations, except the no-driving equilibrium.

## Independent checks and criteria

- C++ model callables plus a cell-by-cell FV stencil export separate
  homogeneous diffusion and boundary RHS terms for phase, potential and heat.
- A Python oracle independently evaluates the JSON-audited constitutive
  laws, raw concentration mixture and **one flux per undirected interior
  face**. It must match each export term with
  `max_abs_error <= 2e-8*max_abs(reference_term)`; an exactly zero term uses
  exact-zero comparison. This is a per-term norm, never a combined residual
  dominated by a large capacity/latent term.
- The production steady-heat residual must be <=2e-10 relative to the
  sum of the maximum absolute diffusion, boundary RHS and source terms.
- SymPy differentiates the local coefficient expressions and harmonic face
  coefficient. No new constitutive derivatives are hand-coded in production.
  Four spatial/local Jacobian blocks are checked term-by-term on coupled
  data by phi-only and psi-only central differences. Directions are
  `delta_phi=1e-7 cos(pi X)cos(2pi Y)` and
  `delta_psi=sin²(pi Y)*(1+0.2 cos(pi X))`. Steps are 0.002 and 0.001.
  Per-term directional errors must be <=2e-4 relative; this includes the
  roundoff amplification from differencing O(1) phi by O(1e-10).
- Non-vacuity: coupled history, thermal-history and diffusion terms must be
  nonzero; barrier and driving cases must activate their respective terms.
  Deliberately omit each history term; change capacity to trial phi; use
  `(T_new-T_a)/dt` instead of `(T_a-T_b)/dt`; omit nonzero Jacobian terms:
  each comparison must detect the discrepancy.
- Export comparison must reject missing fields, nonfinite values, wrong
  schema, changed metadata, mismatched array lengths and altered term data.
- Source manifests use the pinned revisions and existing source-identity
  evidence; an independently supplied reference export is required for a
  real cross-code verdict. Never compare FE and FV spatial arrays as if the
  discretizations were identical. The initial comparator accepts only the
  identical FV layout/convention.

## Deliverables and exit boundary

`tests/test_boundary_pore_reference_step.cxx`,
`scripts/compare_pore_sloth_step.py`, and their CTest chain.
Exports carry schema, fixture and source identities; coordinates, accepted,
trial and temperature-history fields; per-equation terms; post-heat T/rho;
and phi/psi directional perturbation data. All floating-point output uses
17 digits. Whole-domain arrays are confined to this explicitly serial test.

W03 alouette-only tooling is done when these probes, independent checks,
negative controls and import refusals pass, with durable commands/results.
**Cross-code W03 acceptance is deferred:** no reference executable/export
is available under the user's no-SLOTH-build/run restriction. W04 and
physical/reference-trajectory claims are not authorized by passing this
probe.
