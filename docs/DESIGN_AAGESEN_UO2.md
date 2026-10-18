# Aagesen UO2: stage-1 thermodynamics and integration contract

Base: tbarani/alouette, 87a7e2457ac5dd61b0bbd46cdc966afc57105cda.
Branch: aagesen-uo2. Date: 2026-10-18. Status: standalone kernel only.

## Source and scope

Target: Aagesen, Schwen, Tonks and Zhang, Computational Materials Science 161
(2019), 35--45, Phase-field modeling of fission gas bubble growth on grain
boundaries and triple junctions in UO2 nuclear fuel.

Verified equation source: Kim et al., Materials Theory 6:7 (2022),
https://doi.org/10.1186/s41313-021-00030-8, pp. 6--9, Eqs. (6)--(12), which
explicitly summarizes the Aagesen model. The original 2019 full article has not
been retrieved; its exact equations and parameter table remain to be checked.
Do not silently import Kim's Xolotl coupling or source assumptions into 2019.

This slice provides a SymPy-generated local kernel and independent C++ tests.
It is NOT a registered Model, a PDE implementation or a calibrated UO2 run.
It adds no sources, release, nucleation, grain tracking, MPI or Python binding.

## Thermodynamics and units

Proposed PDE state: [eta_b, eta_1, ..., eta_N, c_g, c_v]. Evolve total site
fractions; derive densities rho_s=c_s/Va with constant atomic volume Va.
For phase p and species s, using separable parabolas without energy offsets:

    f_p = sum_s k_ps*(c_ps-c_ps_eq)^2/2
    mu_s = Va*df_p/dc_ps
    c_ps = c_ps_eq + mu_s/(Va*k_ps)
    omega_ps = -mu_s*c_ps_eq/Va - mu_s^2/(2*Va^2*k_ps)
    H_s = (1-h)/k_ms+h/k_bs
    c_eq_s = (1-h)*c_ms_eq+h*c_bs_eq
    mu_s = Va*(c_s-c_eq_s)/H_s
    chi_s = H_s/Va^2
    F_bulk = sum_s [(1-h)*omega_ms+h*omega_bs+mu_s*c_s/Va]

SI: Va [m^3], k/f/omega [J/m^3], mu [J/defect], chi [1/(J m^3)],
D [m^2/s], L [m^3/(J s)], kappa [J/m], m [J/m^3]. Site fractions are
dimensionless. mu is conjugate to NUMBER DENSITY, not site fraction.
Define explicit reference scales before production time integration; this
slice does not change the existing Alouette nondimensional convention.

The generator symbolically derives inverses, Legendre transforms, chi, mu_c
and mu_h. Evaluate the same species kernel separately for gas and vacancy.
There is no off-diagonal susceptibility in this approximation. Generated
headers belong in the build directory, not the source tree. Inputs and outputs
must be finite, h in [0,1], Va and curvatures positive. Never silently clip c
or impose c_g+c_v=1; physical admissibility needs an explicit later policy.

## Next equation-to-code mapping

Kim Eq. (8): Q=sum_i eta_i^2; h=eta_b^2/Q. Generate all derivatives and reject
Q=0 collectively. Do not hide it with undocumented denominator regularization.

Kim Eq. (7), counting unordered pairs ONCE:

    g=sum_i(eta_i^4/4-eta_i^2/2)+sum_(i<j)gamma_ij*eta_i^2*eta_j^2+1/4
    Omega=int[m*g+kappa/2*sum_i|grad eta_i|^2+(1-h)*omega_m+h*omega_b]dV
    eta_dot_i=L*kappa*lap eta_i-L*[m*g_eta_i+h_eta_i*(omega_b-omega_m)]

omega_p sums both species. The eta variation is at FIXED mu; differentiating
recovered omega(eta,c) at fixed c would give a different, incorrect force.
Cross-check against the fixed-c Helmholtz variation.

Kim Eqs. (6b,c), rewritten in the conservative inventory representation:

    c_dot_s=div(Va*D_s*chi_s*grad mu_s)+Va*S_rho_s
    grad mu_s=mu_c_s*grad c_s+mu_h_s*grad h

Use D_s*chi_s, NOT D_s alone. Convert a number-density source exactly once.
Existing Model hooks suffice for the proposed constant-kappa/mobility eta case:

* eta linear_symbol=-L*kappa*k^2; nonlinear_symbol=1; generated local force.
* c_s linear_symbol=-Dref_s*k^2; nonlinear_symbol=1.
* needs_gradients=true; has_flux enabled for both conserved fields.
* flux_density(c_s)=Va*D_s*chi_s*grad mu_s-Dref_s*grad c_s.
* The flux divergence is added AFTER the density multiplier by the integrator.
* bulk_density=F_bulk+m*g; gradient_coeff(eta)=kappa; gradient_coeff(c_s)=0.
* derived_field: mu_g, mu_v, chi_g, chi_v, h, rho_g, rho_v.

The reference diffusion cancels at the PDE level; finite-step dependence must
converge away as dt decreases. Use flux divergence, not its pointwise expanded
form, to preserve both zero modes. Prescribed space/time sources fit source();
state-local reactions require explicit_rhs or a separately specified contract.

## Gates and implementation sequence

1. Local kernel: exact nonzero fixture, equal/unequal curvature, inventory round
   trip, common mu, Legendre identity, chi, finite-difference step sweeps,
   atomic-volume scaling, and refusal tests. Implemented in this slice.
2. Generated interpolation/barrier: pair counting, pure phases, Q=0 refusal,
   derivatives, kernel-versus-callable comparisons.
3. 2D PDE: frozen-eta analytic diffusion rates, gas/vacancy inventory budgets,
   manufactured coupled solution, mesh/dt convergence, reference-split study,
   source-free Helmholtz dissipation with its numerical assumptions stated.
4. Planar interface, interface energies, bubble on GB, dihedral convention,
   width convergence, and third-phase check.
5. 3D/MPI decomposition equivalence, one-plane local slabs, restart/output.
6. Original 2019 equation/parameter verification and coverage/saturation cases.

Do not pass a red gate. Later MPI CTest entries require LABELS mpi. No GPU,
HPC scaling, experimental validation or original-paper reproduction is claimed.
Periodic connectivity does not itself release gas from a periodic cell.

## Reproduce stage 1

From the repository root with a Python interpreter providing SymPy:

    cmake -S tests/fission_gas -B build-fission-gas \
      -DPython3_EXECUTABLE="$(command -v python3)"
    cmake --build build-fission-gas -j2
    ctest --test-dir build-fission-gas -V

Sandbox evidence: symbolic generation succeeded; direct g++ -std=c++20 -O2
-Wall -Wextra -Wpedantic compilation produced no diagnostics; 2180 C++ checks
passed. Max absolute inventory round-trip error: 1.44329e-15. Max reported
relative derivative error: 1.88367e-10. The initial hand-computed golden mu
contained an incorrect Va factor; the independent derivation exposed it and
the fixture was corrected before acceptance. Retain the dimensional checks.

CMake/CTest are unavailable in the assistant sandbox, so the CMake recipe has
NOT been executed. Production Alouette, Doxygen, the full regression suite,
MPI and restart have NOT been built/run for this slice. No existing source or
model baseline is changed. Main-suite registration is deferred to integration.
