# Fission gas stage 4: the interface, its energy and the dihedral angle

Base: tbarani/alouette, branch `aagesen-uo2`. Date: 2026-10-19. Status:
design, before implementation.

The contract is `docs/DESIGN_AAGESEN_UO2.md`. This note is the stage-4
design it asks for (planar interface, interface energies, bubble on a
grain boundary, dihedral convention, width convergence, third-phase check)
and the record of what the source verification of 2026-10-19 found when it
was redone against the typeset pages of both papers.

## The finding: the barrier form in the branch is a misreading

Stage 2 changed the barrier from the plan's original `m g` to a PER-PHASE
barrier coefficient multiplying the single-term sum only, with the pair
terms carrying their own `gamma` and a per-phase pure-phase offset
`1/4 - m_i/4`. `docs/DESIGN_AAGESEN_UO2.md` records that as a correction of
the plan's transcription, and the generated header, the stage-2 check, the
stage-3 assembly check and `AGENTS.md` all carry it.

The 2019 original and Kim et al. (2022) say otherwise, and the pages are
unambiguous at 450 dpi:

* **Eq. (1) of the 2019 original** is
  `Omega = int_V ( m [ sum_alpha sum_i (eta^4/4 - eta^2/2) + sum_alpha sum_i
  ( sum_beta sum_j (gamma/2) eta^2 eta^2 ) + 1/4 ] + (kappa/2) sum |grad
  eta|^2 + sum_alpha h_alpha omega_alpha ) dV`.
  The `[` opens after `m` and closes after the `1/4`; the pair sum is
  INSIDE the `m` bracket, the `1/4` is `m/4`, and the paper's own prose says
  so: "the first and second terms ensure that a minimum in the free energy
  exists within the interior of each grain ... The third term (m/4) is added
  to make the homogeneous free energy density equal to 0 within grain
  interiors." There is ONE `m`, described as "a constant free energy barrier
  coefficient". Table 1 lists `m = 3.00e8 J/m^3`, a scalar.
* **Eq. (7) of Kim et al. (2022)** is the same object, with the `1/4` inside
  the `m` bracket and "where m is a scalar weight". Table 1 lists one `m`.
* **Eq. (23) of the 2019 original** differentiates that same bracket:
  `deta/dt = -L [ m ( eta^3 - eta + 2 eta sum_beta sum_j gamma eta_beta^2 )
  - kappa lap eta + sum_alpha (dh_alpha/deta) omega_alpha ]`. The
  `m (eta^3 - eta + 2 eta sum gamma eta^2)` form is Eq. (1)'s derivative
  INCLUDING the pair term inside `m`; it is not `m_i (3 phi_i^2 - phi_i)/2`.
* **Table 1** lists `gamma_mimj = 1.5` (not `m_ij/2 = 1.5`) and
  `gamma_mib0 = 0.922, 1.5, 11.2`. Kim's Eq. (12a-b) gives the same two
  numbers, `gamma_ij = 1.5` and `gamma_0i = 0.922`. There is no factor 2
  between the papers: the stage-2 note's "factor-2 question" came from
  reading the table's `gamma_mimj` as if the `m` in the subscript were the
  barrier coefficient.
* **kappa is a scalar too.** Eq. (1) has `(kappa/2)` outside the double sum
  and Table 1 one `kappa`; Kim's Eq. (12c) one `kappa`. The per-phase
  `kappa` vector in the model is the same over-reading as the per-phase
  `m`.

Three independent checks close the argument, and they are the reason this
is a finding and not an interpretation:

1. **Eq. (23) is Eq. (1)'s derivative** with the pair term inside `m`, which
   the code's current algebra does not reproduce.
2. **The interface energy of Eq. (15) comes out EXACTLY.** For
   `gamma = 3/2` the two-order-parameter Euler-Lagrange system has the exact
   solution `eta_1 + eta_2 = 1` with
   `eta_1 = 1/(1+exp(sqrt(2m/kappa)(x-x0)))`, and its energy is
   `(sqrt(2)/3) sqrt(kappa m)`, which is Eq. (15) with the paper's
   `g(1.5) = sqrt(2)/3`. With the branch's current form the same
   construction does not exist: at a pure phase the transverse Hessian of
   the barrier is `2 gamma - m`, which is `2 gamma - 1.875e7 < 0` for every
   physical `gamma`, so each pure phase is a SADDLE, not a minimum. (The
   branch's midpoint along the straight path is higher, by
   `(m + 3)/32`; it is the transverse direction that is unstable, which is
   exactly the direction an interface excites.)
3. **The 2019 Table 1's three interactions reproduce its three angles.**
   Solving the two-order-parameter BVP independently gives
   `g(0.922) = 0.366769983`, `g(1.5) = 0.471404521`,
   `g(11.2) = 0.692272053`. Through Eq. (15) and Young's relation
   `sigma_mm = 2 sigma_mb cos(theta/2)` these give semi-dihedral angles
   `50.0108`, `60.0000`, `70.0941` degrees against the table's `50, 60, 70`.
   That correspondence cannot be a coincidence and it depends on the pair
   terms being inside `m`.

What the branch's stage-2 check pinned was therefore a self-consistent
wrong algebra: a hand transcription of the same misreading. That is the
house's own pattern ("the reference must be derived from the same
bookkeeping as the thing measured") one level up, and it is why stage 4's
check is an ENERGY against the source's analytic value rather than another
derivative check.

### Consequence for the earlier stages

The corrected barrier changes the homogeneous energy: with one `m`, the
barrier is zero at every pure phase, `B(0,0) = m/4`, and along the
`gamma = 3/2` minimal path the midpoint is `m(1+2 gamma)/32 = m/8` (the
straight-path midpoint is `m(1+2 gamma)/32` for any `gamma`; it is the
minimal path only at `gamma = 3/2`). The stage-3 TRANSPORT checks
do not depend on the barrier and their numbers stand, because they freeze
the order parameters (`mobility = 0`) and the transport is the species and
flux path; the diffusion rate, the budgets, the MMS and the reference split
are unaffected.
The stage-3 dissipation check's NUMBERS move, because the functional it
measures contains the barrier; it must be re-measured, and the check's
assertion (per-step decrease) is unchanged. The stage-2 check's barrier
values, its pure-phase offset pin and its hand reference are replaced by
the source's form. The stage-2 NaN-prefill regression and the model-level
assembly check are unaffected in structure and are kept.

## The corrected barrier, and the API it forces

    B = m [ sum_i (eta_i^4/4 - eta_i^2/2) + sum_{i<j} gamma_ij eta_i^2 eta_j^2
            + 1/4 ]
    dB/deta_k = m [ eta_k^3 - eta_k + 2 eta_k sum_{j != k} gamma_kj eta_j^2 ]

One scalar `m` [J/m^3], one scalar `kappa` [J/m], a symmetric interaction
table `gamma` [dimensionless]. The ordered-pair form of Kim with `gamma/2`
is the same as the unordered-once form for a symmetric table, so the table
stays unordered-once.

The generated kernel's signature changes from `const double* barrier_coeff`
to `double barrier_coeff`, and the accumulation emits `m * (...)` around the
inner barrier sum (the `dbarrier_deta` buffer keeps its assign semantics:
the single-term pass assigns, the pair pass accumulates). The model's
`FissionGasParams` gets `double barrier_coeff`, `double kappa` and
`std::size_t phases` (the order-parameter count, bubble included, which used
to be the length of `barrier_coeff`). `kim_parameters(grains)` sets
`m = 6 sigma_GB/l = 1.875e7 J/m^3` and `kappa = (3/4) sigma_GB l = 5.4e-7
J/m` from `sigma_GB = 1.5 J/m^2`, `l = 480 nm`.

The generated header is re-recorded in `tests/reference/fission_gas_baseline.txt`
with `--update`, and the commit says why (the barrier form is corrected
against the sources). The doc comments in the generator and the header stop
calling the pure-phase barrier nonzero.

## The interface energy, exactly

### gamma = 3/2: the exact planar solution

With only two order parameters active (a grain-grain boundary), the
functional is one-dimensional across the interface. For `gamma = 3/2` the
Euler-Lagrange system reduces to the logistic kink

    eta_1(x) = 1/(1+exp(sqrt(2m/kappa)(x-x0))),  eta_2 = 1 - eta_1,

with the barrier `B = 2 m eta_1^2 eta_2^2 = (m/8) sin^4(2 theta)` along the
straight path `eta_1 = cos^2 theta`, `eta_2 = sin^2 theta`, and the exact
energy

    sigma_mm = (sqrt(2)/3) sqrt(kappa m) = sigma_GB

by Eqs. (16)-(17). This is Eq. (15) at `gamma = 1.5`, exact to the last
digit, and it is the stage-4 primary anchor: the model's own force at that
state must be `kappa eta''` cell by cell, the model's own `lyapunov()` must
be `sigma_GB` times the interface area, and one step must leave the state
unchanged.

### general gamma: g(gamma) from the Euler-Lagrange BVP

For `gamma != 3/2` the minimal path leaves the straight line
`eta_1 + eta_2 = 1` (the `gamma = 3/2` path is the straight line, not the
`Q = 1` circle), and no closed-form profile is known. The interface energy is the geodesic integral

    sigma(gamma) = sqrt(kappa m) * G(gamma),
    G(gamma) = min over paths from (1,0) to (0,1) of
               int sqrt(2 b(eta)) |d eta|,

with `b = B/m`. `G(gamma)` is computed by solving the two coupled
Euler-Lagrange equations with `scipy.integrate.solve_bvp` in
`tools/fission_gas_interface_reference.py` (a new development tool, not
wired into the build), and cross-checked by direct relaxation of the
functional on a grid. The two methods agree to their discretisation error;
the BVP values are:

| gamma | G(gamma) = sigma/sqrt(kappa m) | semi-dihedral angle (deg) |
|---|---|---|
| 0.922 | 0.366769983 | 50.0108 |
| 1.500 | 0.471404521 | 60.0000 |
| 11.200 | 0.692272053 | 70.0941 |

The third column is Young's relation with the same `sqrt(kappa m)`, and it
is the direct check against Table 1. The paper's Eq. (22) polynomial is NOT
used, and it is recorded here in full so that no later reader reaches for
it:

    gamma = (-5.288 g^8 - 0.09364 g^6 + 9.965 g^4 - 8.813 g^2 + 2.007)^(-1)

(the leading minus and the `-1` exponent are both lost to plain text
extraction; the 2020 paper's cleaner PDF preserves them and agrees). It
does not invert the paper's own table at ANY of the three points: it
returns `gamma = 1.000` for `g(0.922)`, `1.899` for `g(1.5)` and `-4.61`
for `g(11.2)`, against the table's 0.922, 1.5 and 11.2. The BVP and the
table's angles are the reference.

### Young's relation and the dihedral convention

For an intergranular bubble the grain-boundary tension and the two
bubble-matrix tensions balance at the triple line:

    sigma_mm = 2 sigma_mb cos(theta/2),

where `theta` is the FULL dihedral angle and `theta/2` is the 2019's
"semi-dihedral angle". The 2020 paper (the same equations, a different
material) states it explicitly: `sigma_mm = 1.0 J/m^2`,
`sigma_mb = 1.7 J/m^2` gives `theta = 146` degrees, and
`cos(146/2) = 1.0/(2*1.7)`. The relation is checked from the
model's own measured `sigma_mm` and `sigma_mb`, not assumed.

## The checks

Two new executables, in the default suite, in the house's style: each check
prints the computed and reference values, the references are analytic or
independently recomputed with the method recorded, and nothing is loosened
until it means nothing. Every tolerance below is stated with the check and
is tied to a measured discretisation level, not to comfort.

### `fission_gas.interface` (`tests/test_fission_gas_interface.cxx`)

The check runs in SI with `kim_parameters`, because the point is the
material's own interface energy: `kappa = 5.4e-7 J/m`,
`m = 1.875e7 J/m^3`, `sqrt(kappa m) = 3.18198 J/m^2`. The `sigma_mm = 1.5`
anchor is EXACT by construction: Eqs. (16)-(17) give
`(sqrt(2)/3) sqrt(kappa m) = sigma_GB` identically, which is what makes it a
defensible gold reference rather than a measured one.

1. **The exact grain-grain interface.** A periodic `2048 x 1` grid with
   `Lx = 40 l` and TWO interfaces, one 1 -> 2 and one 2 -> 1, placed at
   `+/- 10 l`: a single kink is not periodic (its two ends differ by one),
   and the spectral derivative would see the wrap-around jump. The two
   interfaces are 20 l = 80 decay lengths apart, so their tails do not
   interact, and the measured `lyapunov()` is twice the interface energy.
   The species fields are the matrix coexistence values `c_g = c_v = 0`
   (`h = 0` everywhere, the species Helmholtz is zero). Checks: (a) the
   model's force, recovered from `explicit_rhs` and divided by `-L`, equals
   `kappa eta''` analytically at every cell to `1e-10` relative; (b)
   `lyapunov()/2` equals `sigma_GB = 1.5 J/m^2` to `1e-9` relative (the
   tails and the spectral roundoff put the floor there at 2048 points);
   (c) one step at `dt = 1 s` and `S = 2` changes every eta by less than
   `1e-10` absolute (the same floor; the fixed point is independent of `S`,
   and the measured change is 7.7e-12). Gold:
   `fission_gas.sigma_mm computed=... reference=1.5`.
2. **The bubble-grain interface at `gamma = 0.922`.** The same grid with
   `eta_b` in place of one grain. The species fields are set to the
   coexistence value `c_s = c_eq(h) = (1-h) c_ms + h c_bs` at every cell,
   so `mu_s = 0`, and re-projected to it after every relaxation step. That
   is the paper's "the chemical energy does not contribute to the
   interfacial energy": at `mu = 0` both phase grand potentials vanish and
   `mu c/va = 0`, so the composite's `helmholtz_density` reduces to `B`
   exactly (the stage-1 kernel's `helmholtz = (1-h) omega_m + h omega_b +
   mu c/va`, pinned transitively by the stage-2 G8 Legendre identity and
   the `mu = 0` canary). The profile is relaxed with the model's own eta
   dynamics: `S = 2`, `dt = 1e-8 s`, stopping when the largest per-step
   eta change falls below `1e-14` (188 steps measured; the count moved by two
   when the factory's vacancy equilibrium was corrected, because the
   projected `c_v = fl(h*0.546)` leaves a roundoff residue that the
   `omega` prefactors amplify by `c_b k_b ~ 5e10`; the checked energies are
   bit-identical). The measured
   `sigma_mb` is compared with `g(0.922) sqrt(kappa m) = 1.1670549395
   J/m^2` to `1e-6` relative; the measured agreement is 9.4e-10 relative,
   and the gold records both. The Young semi-dihedral angle 50.0108
   degrees is checked to `1e-3`; the measured 50.010795 matches it to
   5e-6. The check also verifies that the Helmholtz decreases at EVERY
   relaxation step (a relaxation that climbs the functional is a sign or
   scaling error in the force) and that the state is stationary: the stop
   is the largest per-step eta change falling below `1e-14` (measured
   9.8e-15 at 188 steps).
3. **The third-phase indexing.** With `P = 3` (the bubble and two grains),
   the bubble interacts with grain 1 and with grain 2 through the same
   `gamma_0i = 0.922`, and the grain-grain interface keeps `sigma_GB`. The
   check measures the bubble-grain energy for BOTH grains, requires them
   EQUAL to each other to `1e-12` relative (they are bit-identical: the
   second relaxation is the same problem with the two grain fields
   swapped, and both runs are deterministic) and EACH against the
   reference `g(0.922) sqrt(kappa m)` (an asymmetric table typo must not
   average out). The third-phase contamination of a grain-grain interface
   is pinned at the algebra level by the stage-2 G3 anchor (three distinct
   pair values at a fully-mixed state) and by these two equal energies;
   the check does not repeat the grain-grain measurement with a distant
   nonzero third field, because a constant third field breaks the
   pure-phase barrier zero and the check would need its own analytic
   correction for what it adds.
4. **Width convergence.** The exact interface at four resolutions
   (128, 256, 512, 1024 points over the same `Lx = 40 l`). Each error
   against `sigma_GB` must be no larger than the previous one OR below the
   roundoff floor (`1e-13` relative); the finest must be below `1e-6`.
   The floor clause is load-bearing: the spectral error is exponential, so
   the last step of a monotone sequence compares two roundoff-level
   numbers, and a bare "must decrease" clause would false-fail there. The
   coarsest case (0.8 points per decay length) is deliberately
   under-resolved so the sequence is a measurement, not a formality.
5. **The `gamma = 11.2` case** at the same resolution, against
   `0.692272053 sqrt(kappa m) = 2.202796 J/m^2`, as the second
   general-gamma point (the 70-degree case).

### `fission_gas.bubble_gb` (`tests/test_fission_gas_bubble.cxx`)

A 2D periodic cell with a flat grain boundary along the middle and a bubble
on it, in SI with Kim's constants. The cell is `0.125 l = 0.5 xi`, two
points per logistic decay length, the knee of the width check's convergence.
The bubble starts as a CIRCLE of radius `1.5 l` centred on the boundary, so
its surfaces meet the boundary at 90 degrees: the wrong angle by
construction. The order parameters relax and the angle is measured.

**The chemical potential must be imposed, and the first design was wrong.**
At `mu = 0` a curved bubble is not in equilibrium: the Allen-Cahn curvature
flow contracts it on the same `R^2/(L kappa)` time scale as the shape
relaxes, and the measured run lost a 90-degree cap of radius `1.5 l` before
the lens formed (the half-height went 1.5 l -> 0.94 l in 100 steps and the
bubble was gone by 200). The closure is the model's own Gibbs-Thomson
condition, derived by multiplying the radial Euler-Lagrange equation by
`eta'` and integrating across the interface: the boundary term leaves
`kappa int eta'^2/r dr`, the flat kink gives `int eta'^2 dr = sigma/kappa`,
so

    omega_b - omega_m = -sigma_mb / R_curv

(one principal curvature, 2D), which at small `mu` is
`mu = sigma_mb Va / (R_curv sum_s (c_bs - c_ms))`. The curvature is
re-measured from the lens every five steps (`R_arc = (a^2+b^2)/(2b)`) and
the species fields are set to `c_s = c_eq(h) + mu H_s(h)/Va`, which the
stage-1 kernel inverts to exactly that `mu`. Pinning `mu` instead would sit
at the unstable fixed-`mu` equilibrium; following the shape holds the
bubble while the angle relaxes. The observed lens does still grow (the area
roughly doubles over the run) as its curvature falls, which is why the
angle is read from the ratio and checked at two sizes rather than from a
size.

**The angle, measured.** The primary reading is a least-squares circle
through the `eta_b = 1/2` contour of the upper surface away from the tip:
`alpha = acos(|y_c|/R)`, free of the triple-line core. The tip geometry
`alpha = 2 atan(b/a)` is recorded as a cross-check. The measured values:

| run | radius | circle fit | tip geometry | steps |
|---|---|---|---|---|
| primary | 1.5 l | 51.072 deg | 53.885 deg | 900 |
| larger | 2.0 l | 51.699 deg | 53.919 deg | 900 |

Against Young's `acos(sigma_mm/(2 sigma_mb)) = 50.011` degrees from the
model's own two interface energies. The two sizes agree within 0.63
degrees, and the check requires 2 degrees from Young: the measured
systematic (about +1 degree for the circle fit) is the diffuse triple-line
core, and the tip reading is biased a further +2.8 degrees by the same
core, which is why it is cross-checked and not the primary. The relaxation
budget is 900 steps at `dt = 4e-9 s` (the explicit nonlinear stability
limit is about `8e-9 s`); the check runs in about 40 seconds.

### What the checks do not claim

No nucleation, no gas release, no elastic coupling, no reproduction of the
2019's 3D polycrystal. The bubble is held at the Gibbs-Thomson chemical
potential of its own curvature, not at a fixed gas content; the check is
about the interface energies and the angle. At the closure's `mu` the
`h_eta (omega_b - omega_m)` coupling is a uniform curvature term, not zero,
so the interface checks do not exercise the chemical coupling of a moving
interface: that is pinned by the stage-2 G5/G8 and the stage-3 assembly
check instead. The 70.09-degree angle of the `gamma = 11.2` case is checked
through the reference arithmetic, not through the model's own lens (the 2D
check runs at `gamma = 0.922` only).

## The corrections the branch needs, in order

1. `tools/codegen_fission_gas_interpolation.py`: the barrier's m form and
   the emitted signature; its self-proofs gain the source's derivative
   identity `dB/deta = m (eta^3 - eta + 2 eta sum gamma eta^2)` and keep
   the two-route switching proof and the fixed-mu identity (whose barrier
   expression is corrected).
2. `include/alouette/models/FissionGas.h` and `src/models/FissionGas.cxx`:
   the scalar `m`, the scalar `kappa`, the explicit phase count, the
   `kim_parameters` values, and the five call sites.
3. `tests/fission_gas/test_interpolation.cxx`: the hand reference to the
   source's form, the pure-phase pin becomes `B = 0` exactly (every phase,
   any `gamma`), and the G3 pair anchor to the `m gamma` product. The G1/G2
   fixtures' RATIONALE inverts: they were built to catch a per-phase kernel,
   and a per-phase kernel no longer exists, so the discrimination moves to
   the interaction table and to the scalar `m` itself. They are rewritten,
   not mechanically translated.
4. `tests/test_fission_gas.cxx`: the Config's scalar `m`/`kappa`, the
   assembly check's kernel call, and the assembly fixture rewritten: its
   `barrier_coeff = {1, 2, 3.5}` and `kappa = {0.4, 0.9, 1.3}` no longer
   exist, so the teeth (non-uniform state, unequal interaction entries)
   stay and the per-phase part goes. The stage-3 DISSIPATION numbers are
   re-measured in this same commit, not a later one: the check's assertion
   (per-step decrease) does not change, but the functional it measures
   does, and the design note's quoted trace `6.554 -> 4.877` describes a
   functional that will no longer exist. A document quoting numbers the
   corrected code does not produce is exactly what this house forbids.
5. `tests/reference/fission_gas_baseline.txt` re-recorded with `--update`,
   with the reason in the commit (the barrier form is corrected against the
   sources, and the change is not additive because the emitted signature
   changes).
6. The documents: `docs/DESIGN_AAGESEN_UO2.md`'s "Stage 2 amendments" and
   "source verification" sections get a dated erratum (this note is the
   correction), `docs/DESIGN_FISSION_GAS_PDE.md`'s open list loses the
   per-phase items and the "factor-2" item, and `AGENTS.md`'s fission-gas
   section stops saying the per-phase offset is real. The council record is
   a historical transcript and is NOT rewritten; a dated erratum at its
   head points here.

## Open items carried past stage 4

* The coupled dissipation RATE (the sign is checked) and the spatial
  reference of the eta equation.
* The production's dealiasing: `1 - h` is not band-limited, so only its
  mean is exact.
* The manufactured source's spatially varying case.
* The performance pass recorded by the council's perf seat (the
  density-to-flux fusion cache, the `Field::host()` slab pointer hoist, the
  kernel hot variant), now with one less per-phase validation to do.
* Stage 5: CLI/Python registration, checkpoint/restart for the many-field
  model, one-plane 3D slabs, output.
* Stage 6: the 2019's own parameter set, the Eq. (1) versus Eq. (23)
  discrepancy (which this note resolves in Eq. (1)'s favour: Eq. (23) is
  its derivative), the coverage and saturation cases.

## Reproduce the reference

    python3 tools/fission_gas_interface_reference.py

(the SYSTEM python3: the tool needs numpy and scipy; the spack-env python
ships numpy but not scipy ship; it refuses with a message rather than a traceback).
It prints the `g(gamma)` table, the exact `gamma = 3/2` anchor and the Young
angles. The BVP is solved on `[-15, 15]` in units of `sqrt(kappa/m)` with
1201 nodes and `tol = 1e-10`; the tool also runs the direct relaxation on a
grid and prints both so the two methods are compared in the output.
