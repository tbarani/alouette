# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""
\file
\brief Verify test6 source identities and symbolic block-Jacobian bookkeeping.
\author Tommaso Barani
"""
import hashlib
import json
from pathlib import Path
import subprocess

import sympy as s


def main():
    """Write source identity and symbolic results without compiling either code."""
    out = Path(__file__).resolve().parent
    poro = Path("/home/tb263902/projects/PoroMigration")
    sloth_repo = Path("/home/tb263902/projects/SLOTH")
    sloth = Path("/tmp/opencode/sloth-audit-46e7b11")
    sources = {}
    groups = (
        (poro, poro, "026b99b737ecd733ef6d2dc3b9f7c9561ad7f71f", [
            "tests/ThermalCoupling/2D_amr/test6/main.cpp",
            "tests/ThermalCoupling/2D_amr/test6/coefficients.json",
            "tests/ThermalCoupling/2D_amr/test5/coefficients.json",
            "src/Integrators/PoreMigrationNLFormIntegrator.hpp",
            "src/Integrators/PoreMigrationNLFormIntegrator.tpp",
            "src/Integrators/LatentConcentrationNLFormIntegrator.tpp",
            "src/Coefficients/TwoPhaseConductivity.hpp",
            "src/Property/ConcUpdate.hpp", "src/Physics/UO2.hpp",
            "src/TestParameters/TestParameters.hpp",
        ]),
        (sloth, sloth_repo, "46e7b1179f9652074ec12a23a149221ae4f07929", [
            "kernel/include/Integrators/SlothNLFormIntegrator.tpp",
            "kernel/include/Integrators/TimeNLFormIntegrator.tpp",
            "kernel/include/Operators/OperatorBase.tpp",
            "kernel/include/Operators/TransientOperator.tpp",
            "kernel/include/Couplings/Coupling.tpp",
            "kernel/include/Time/Time.tpp",
            "kernel/include/Variables/Variable.tpp",
            "kernel/include/Problems/ProblemBase.tpp",
            "kernel/include/Problems/PropertyProblem.tpp",
            "kernel/include/Coefficients/CommonCoefficients.hpp",
            "kernel/src/Operators/ReducedOperator.cpp",
        ]),
    )
    for tree, repo, revision, files in groups:
        for name in files:
            data = (tree / name).read_bytes()
            reference = subprocess.check_output(
                ["git", "-C", str(repo), "show", revision + ":" + name])
            equal = data == reference
            sources[str(tree / name)] = {
                "revision": revision, "sha256": hashlib.sha256(data).hexdigest(),
                "matches_git_object": equal,
            }
            if not equal:
                raise RuntimeError("Source identity mismatch: " + name)
    five = json.loads((poro / "tests/ThermalCoupling/2D_amr/test5/coefficients.json").read_text())
    six = json.loads((poro / "tests/ThermalCoupling/2D_amr/test6/coefficients.json").read_text())
    checks = {}
    for suffix in ("Susceptibility", "ThetaPsi", "PotentialMobility", "LatentConcentration"):
        a = next(c for c in five if c["class_name"] == "Staggered" + suffix)
        b = next(c for c in six if c["class_name"] == "Monolithic" + suffix)
        checks["same_law_" + suffix] = all(
            a.get(key) == b.get(key) for key in
            ("constants", "range_variable", "expression", "expressions"))

    # Interior branch, one quadrature-point weak residual in a 1D element.
    # The values/gradients of trial functions vary independently. Cn is held
    # fixed because the reference explicitly lags its primary phi argument.
    f, psi, fn, psin, T, Told, dt, R, rv, k, xi, D, rs, rsl, M, lam, omega = s.symbols(
        "f psi fn psin T Told dt R rv k xi D rs rsl M lam omega", nonzero=True)
    gf, gp, v, gv, z, gz, peq, Cn = s.symbols("gf gp v gv z gz peq Cn")
    p = f**3 * (6*f**2 - 15*f + 10)
    W = omega * f**2 * (1-f)**2
    alpha = -rs*T*(psi-peq)
    mob = xi*D*(1-p)*rv/R
    latent = xi*rsl*s.diff(p, f)
    theta = s.Rational(3, 2)*(1-p)*rv/T + psi*p*rv/(k*R*T)
    df = (f-fn)/dt
    dtemp = (T-Told)/dt
    r0 = df*v + M*(lam*gf*gv + (s.diff(W, f)+s.diff(p, f)*alpha)*v)
    r1 = Cn*(psi-psin)/dt*z + mob*gp*gz + (latent*df+theta*dtemp)*z
    a, ga, b, gb = s.symbols("a ga b gb")
    expected = (
        a*v/dt + M*(lam*ga*gv+(s.diff(W, f, 2)+s.diff(p, f, 2)*alpha)*a*v),
        -M*rs*T*s.diff(p, f)*b*v,
        s.diff(mob, f)*a*gp*gz +
        (latent/dt+s.diff(latent, f)*df+s.diff(theta, f)*dtemp)*a*z,
        Cn*b*z/dt+mob*gb*gz+s.diff(theta, psi)*dtemp*b*z,
    )
    actual = (
        s.diff(r0, f)*a+s.diff(r0, gf)*ga,
        s.diff(r0, psi)*b,
        s.diff(r1, f)*a,
        s.diff(r1, psi)*b+s.diff(r1, gp)*gb,
    )
    for name, got, want in zip(("J00", "J01", "J10", "J11"), actual, expected):
        checks[name] = s.simplify(got-want) == 0
    checks["theta_affine"] = s.diff(theta, psi, 2) == 0
    checks["theta_slope"] = s.simplify(s.diff(theta, psi)-p*rv/(k*R*T)) == 0
    (out / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    (out / "results.json").write_text(json.dumps({
        "checks": checks, "inspected_files": len(sources),
        "scope": "Source identity and transcribed symbolic weak forms only; no FE assembly or run."
    }, indent=2) + "\n")
    print("Source identities:", len(sources), "matched")
    print("Checks:", sum(checks.values()), "/", len(checks))
    if not all(checks.values()):
        raise RuntimeError("Verification failed")


if __name__ == "__main__":
    main()
