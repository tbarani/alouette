# Frozen coupled schedule and test5 fixture candidate (2026-11-16)

This note freezes the **source-audited** staggered schedule for the new
non-periodic path. It is a design record, not a claim that the coupled solver
is implemented: alouette `e579a4f` has the distributed heat machinery only.
That is the freeze-time status; the subsequent implementation and review
corrections are recorded in `STATUS_NONPERIODIC_BC_2026-11-16.md`.

**Subsequent target decision:** the user selected **test6**, not test5, as
the physical comparison reference. The staggered schedule frozen here is
the existing alouette path and historical test5 evidence; it must remain
available but is not a test6 match. A test6 block-solve/history design must
be audited before implementation. See `ROADMAP_PORE_SLOTH_ALIGNMENT.md` §1.

## Exact external pairing

- PoroMigration branch: `dev-ci-11_26`, commit
  `026b99b737ecd733ef6d2dc3b9f7c9561ad7f71f`.
- SLOTH: upstream commit `46e7b11` ("Extension points ... (#215)"). The later
  `c577345` does not compile this PoroMigration revision; the pre-existing local
  install `e5e39b0...` is older and lacks the extension points.
- Proof of pairing: `/tmp` build of PoroMigration `026b99b` against SLOTH
  `46e7b11`; one-step test5 run (`nx=4 ny=8 lx=2e-5 ly=4e-5 dt=tend=1e-9`, no
  AMR) returned rc=0 and wrote `Simulation_params` + PreCalc/FullCoupling.

## Resolved §3.3 facts

1. **Mobility is direct.** At SLOTH `46e7b11`, the Allen–Cahn mobility
   coefficient is evaluated and used as supplied; the time integrator's default
   mass coefficients are one. Therefore `-mob 250` means `M_phi = 250`, not
   `250/T`. Alouette's `PoreMigrationParams::mobility = 0.125` matches the
   test5 **default** formula at 2000 K (`0.12446586378694859`), so it is a
   different run from an explicit `-mob 250` script. Do not "correct" either
   side from the old factor-2000 note.
2. **History schedule.** `Coupling::execute` solves a problem and immediately
   calls that problem's `update()`, which shifts its own history
   (`Variable::saveBeforeUpdate`) before the next problem runs. Auxiliary
   integrator arguments are `[aux_current..., aux_old...]`; latent terms use
   `(aux_current - aux_old)/physical_dt`. For Euler implicit, physical and
   stage dt coincide.
3. Therefore the accepted alouette schedule is:
   1. solve `phi^{n+1}` with aux `T^n`, `psi^n`; then promote `phi` history so
      `phi_old = phi^n`;
   2. steady-solve `T^{n+1}` with current aux `phi^{n+1}` and old aux `phi^n`
      for the latent increment `(phi^{n+1}-phi^n)/dt`; then promote `T`;
   3. solve `psi^{n+1}` with current aux `phi^{n+1}, T^{n+1}` and old
      `phi^n, T^n`, using `b (phi^{n+1}-phi^n)/dt` and
      `theta_ref (T^{n+1}-T^n)/dt`;
   4. reconstruct `rho` algebraically; promote time only after all three
      subsolves succeed on every rank.
4. **Heat latent source has no `p'`:** `S = -H_EVAP xi rho_s_tilde
   (phi^{n+1}-phi^n)/dt` in the positive-stiffness convention
   (`-div(k grad T) = +H_EVAP xi rho_s_tilde phi_t`). The potential latent
   coefficient `b` does carry `p' = 30 phi^2 (1-phi)^2`.
5. **Loading convention changed on the reference branch:** test5 now uses
   `T_hot = temp + gradt Ly/2`, `T_cold = temp - gradt Ly/2`, and
   `T_IC(y) = temp - gradt (y - Ly/2)`, i.e. referenced to the box midpoint,
   not the pore centre. The old 50×300 µm candidate must not be reused
   silently.

## Fixture candidate (unstabilized test5, default `-no_semi_imp`)

```text
Lx=50e-6 m, Ly=300e-6 m
centre=(50e-6, 250e-6) m, R=25e-6 m, ax=ay=1, eps=1e-6 m
temp=2000 K, gradt=1e5 K/m
=> T_hot=2015 K, T_cold=1985 K, T_IC(250e-6)=1990 K
xi=1, kappa_s=2.25, kappa_g=0.63
rhos=3.91e4 mol/m^3, rhos_tilde=5e-6 mol/m^3, diffu=1e-3
mobility: freeze one of {default (mob=0 -> 0.12446586378694859),
explicit -mob 250}; record which. The cluster script uses -mob 250 but is
not a test5 command.
dt=1e-9 s, tend=5e-4 s
BC: phi Neumann all; T Dirichlet y=0/Ly, Neumann x; psi Dirichlet y with
psi_eq(T_hot/T_cold), Neumann x; rho algebraic.
```

The pore is a half-pore on the reflecting right wall; contour comparisons must
reflect it across `x=Lx` first.

## Next implementation gate

Implement `BoundaryPoreSolver` (new `time/` class, not a subclass of the
periodic `StabilizedSemiImplicit`) holding accepted
`(phi^n, T^n, psi^n, t^n, dt)` plus old-aux fields, with the transaction rule
that a failed subsolve leaves every accepted field unchanged. First checks:
nonzero uniform phase increment with barrier-only and potential-only driving;
thermal latent sign reversal; potential reservoir budget with actual FV boundary
flux; dt-halving at fixed final time; np=1/2/3/4 with restart across rank
counts. Only after those pass may a migration displacement be compared to the
reference.
