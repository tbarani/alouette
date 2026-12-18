#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file codegen_fission_gas_thermodynamics.py
# \brief Generate the separable parabolic fission-gas thermodynamics kernel.
# \author Tommaso Barani

import argparse
from pathlib import Path
import sympy as sp
from sympy.printing.cxx import CXX11CodePrinter
from sympy.printing.precedence import PRECEDENCE


def species_expressions():
    """Return the symbolic species thermodynamics and their symbols.

    The expressions are functions of (h, c, va, km, kb, cm, cb) and carry
    every derivative symbolically: the chemical potential, the susceptibility,
    the phase site fractions, the phase grand potentials, the mixture
    Helmholtz density and the two partials mu_c and mu_h.

    Stage 2 reuses THIS function rather than transcribing the thermodynamics
    a second time. Two copies of a thermodynamics are two chances to
    disagree, and the disagreement would stay invisible until the force is
    compared against a derivative of the energy.

    :return: A tuple of the expression dictionary and the symbol dictionary.
    """
    h, c, va, km, kb, cm, cb, mu, x = sp.symbols(
        'h c va km kb cm cb mu x', real=True)
    fm = km * (x - cm)**2 / 2
    fb = kb * (x - cb)**2 / 2
    xm = sp.solve(sp.Eq(sp.diff(fm, x), mu / va), x)[0]
    xb = sp.solve(sp.Eq(sp.diff(fb, x), mu / va), x)[0]
    wm = sp.expand(fm.subs(x, xm) - mu * xm / va)
    wb = sp.expand(fb.subs(x, xb) - mu * xb / va)
    mixture = (1 - h) * xm + h * xb
    recovered = sp.solve(sp.Eq(c, mixture), mu)[0]
    susceptibility = sp.diff(mixture / va, mu)
    helmholtz = (1 - h) * wm + h * wb + mu * c / va
    derived = [recovered, susceptibility, xm, xb, wm, wb, helmholtz,
               sp.diff(recovered, c), sp.diff(recovered, h)]
    derived = [sp.factor(e.subs(mu, recovered)) for e in derived]
    names = ['mu', 'chi', 'matrix_c', 'bubble_c', 'matrix_omega',
             'bubble_omega', 'helmholtz', 'mu_c', 'mu_h']
    symbols = {'h': h, 'c': c, 'va': va, 'km': km, 'kb': kb, 'cm': cm, 'cb': cb}
    return dict(zip(names, derived)), symbols


class _FissionGasCodePrinter(CXX11CodePrinter):
    """C++ expression printer expanding small integer powers to products."""

    _ns = ""

    def __init__(self, settings=None):
        """Wrap known math functions in ALOUETTE_FG_MATH(...).

        :param settings: Optional SymPy printer settings.
        """
        super().__init__(settings)
        for name, entry in list(self.known_functions.items()):
            if isinstance(entry, str):
                self.known_functions[name] = f"ALOUETTE_FG_MATH({entry})"
            elif isinstance(entry, list):
                self.known_functions[name] = [
                    (cond, f"ALOUETTE_FG_MATH({fn})" if isinstance(fn, str) else fn)
                    for cond, fn in entry
                ]

    def _print_Pow(self, expr):
        """Render integer powers in [-8, 8] without calling pow().

        :param expr: SymPy power expression.
        :return: C++ source text for the power expression.
        """
        base, exp = expr.as_base_exp()
        if exp.is_Integer:
            n = int(exp)
            if n == 0:
                return "1.0"
            if 1 <= n <= 8:
                b = self.parenthesize(base, PRECEDENCE["Mul"])
                return "(" + " * ".join(b for _ in range(n)) + ")"
            if -8 <= n <= -1:
                b = self.parenthesize(base, PRECEDENCE["Mul"])
                denom = " * ".join(b for _ in range(-n))
                return f"(1.0 / ({denom}))" if -n > 1 else f"(1.0 / {b})"
        if exp == sp.Rational(1, 2) or exp == 0.5:
            return f"ALOUETTE_FG_MATH(sqrt)({self._print(base)})"
        if exp == sp.Rational(1, 3):
            return f"ALOUETTE_FG_MATH(cbrt)({self._print(base)})"
        return f"ALOUETTE_FG_MATH(pow)({self._print(base)}, {self._print(exp)})"

    def _print_Max(self, expr):
        """Render Max via ALOUETTE_FG_MATH(max).

        :param expr: SymPy Max expression.
        :return: C++ source text.
        """
        if len(expr.args) == 1:
            return self._print(expr.args[0])
        return (f"ALOUETTE_FG_MATH(max)({self._print(expr.args[0])}, "
                f"{self._print(sp.Max(*expr.args[1:]))})")

    def _print_Min(self, expr):
        """Render Min via ALOUETTE_FG_MATH(min).

        :param expr: SymPy Min expression.
        :return: C++ source text.
        """
        if len(expr.args) == 1:
            return self._print(expr.args[0])
        return (f"ALOUETTE_FG_MATH(min)({self._print(expr.args[0])}, "
                f"{self._print(sp.Min(*expr.args[1:]))})")


def print_cxx(expression):
    """Render a SymPy expression to C++ with small integer powers expanded.

    :param expression: The SymPy expression to print.
    :return: The C++ source text.
    """
    return _FissionGasCodePrinter().doprint(expression)


def generate(device=False):
    """Return a unified Host/Device C++20 header; all derivatives are symbolic.

    :param device: Compatibility flag; the generated header always defines both
        the Host throwing API and the Device non-throwing API.
    :return: The header text.
    """
    _ = device
    expressions, _ = species_expressions()
    ordered = [expressions[name] for name in
               ['mu', 'chi', 'matrix_c', 'bubble_c', 'matrix_omega',
                'bubble_omega', 'helmholtz', 'mu_c', 'mu_h']]
    temporaries, values = sp.cse(ordered, symbols=sp.numbered_symbols('t'))
    body = '\n'.join(f'  const double {s} = {print_cxx(e)};'
                     for s, e in temporaries)
    result = ',\n    '.join(print_cxx(e) for e in values)
    return HEADER.replace('@BODY@', body).replace('@RESULT@', result)


HEADER = r'''// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file fission_gas_thermodynamics.h
 * \brief GENERATED parabolic thermodynamics; do not edit by hand.
 * \author Tommaso Barani
 */
#pragma once
#include <cmath>
#include <stdexcept>

#ifdef ALOUETTE_HAVE_GPU
#include <Kokkos_Core.hpp>
#include <Kokkos_MathematicalFunctions.hpp>
#define ALOUETTE_FG_INLINE KOKKOS_INLINE_FUNCTION
#define ALOUETTE_FG_MATH(fn) Kokkos::fn
#else
#define ALOUETTE_FG_INLINE inline
#define ALOUETTE_FG_MATH(fn) std::fn
#endif

namespace alouette::fission_gas {
/** \brief Thermodynamic state of ONE species (evaluate for gas and vacancy).
 * SI convention: mu [J/defect], chi [1/(J m^3)], c [site fraction],
 * omega and helmholtz [J/m^3]. mu_c and mu_h are partials at fixed h and c.
 */
struct SpeciesState {
  double mu; ///< Chemical potential per defect.
  double chi; ///< Derivative of number density with respect to mu.
  double matrix_c; ///< Matrix phase site fraction at common mu.
  double bubble_c; ///< Bubble phase site fraction at common mu.
  double matrix_omega; ///< Matrix grand-potential density.
  double bubble_omega; ///< Bubble grand-potential density.
  double helmholtz; ///< Mixture Helmholtz density (without interface energy).
  double mu_c; ///< Partial derivative of mu with respect to total site fraction.
  double mu_h; ///< Partial derivative of mu with respect to bubble weight.
};

namespace detail {
/** \brief Outcome code for single-source species evaluation. */
enum class SpeciesStatus {
  Ok, ///< Evaluation succeeded and wrote output.
  NonFiniteInput, ///< At least one input argument is non-finite.
  InvalidCoefficient, ///< Weight out of [0, 1] or non-positive coefficient.
  NonFiniteResult, ///< At least one computed output quantity is non-finite.
  LostSusceptibility ///< Computed chi <= 0 or mu_c <= 0.
};

/**
 * \brief Single-source Host/Device core for one-species parabolic thermodynamics.
 * \param h Bubble interpolation weight, in [0,1].
 * \param c Total species site fraction.
 * \param va Reference atomic volume [m^3].
 * \param km Matrix parabola curvature [J/m^3].
 * \param kb Bubble parabola curvature [J/m^3].
 * \param cm Matrix equilibrium site fraction.
 * \param cb Bubble equilibrium site fraction.
 * \param out Recovered state; left untouched when returning false.
 * \param status_out Optional failure classification on refusal.
 * \return Whether inputs and computed quantities are admissible.
 */
ALOUETTE_FG_INLINE bool evaluate_species_core(
    double h, double c, double va, double km, double kb, double cm, double cb,
    SpeciesState& out, SpeciesStatus* status_out = nullptr) {
  const double inputs[]{h, c, va, km, kb, cm, cb};
  for (double value : inputs) {
    if (!ALOUETTE_FG_MATH(isfinite)(value)) {
      if (status_out != nullptr) *status_out = SpeciesStatus::NonFiniteInput;
      return false;
    }
  }
  if (h < 0 || h > 1 || va <= 0 || km <= 0 || kb <= 0) {
    if (status_out != nullptr) *status_out = SpeciesStatus::InvalidCoefficient;
    return false;
  }
@BODY@
  const SpeciesState state{
    @RESULT@
  };
  const double results[]{state.mu, state.chi, state.matrix_c, state.bubble_c,
                         state.matrix_omega, state.bubble_omega, state.helmholtz,
                         state.mu_c, state.mu_h};
  for (double value : results) {
    if (!ALOUETTE_FG_MATH(isfinite)(value)) {
      if (status_out != nullptr) *status_out = SpeciesStatus::NonFiniteResult;
      return false;
    }
  }
  if (state.chi <= 0 || state.mu_c <= 0) {
    if (status_out != nullptr) *status_out = SpeciesStatus::LostSusceptibility;
    return false;
  }
  out = state;
  if (status_out != nullptr) *status_out = SpeciesStatus::Ok;
  return true;
}

/**
 * \brief Translate a species evaluation failure code into the Host exception.
 * \param status Non-Ok status produced by evaluate_species_core.
 */
[[noreturn]] inline void throw_species_error(SpeciesStatus status) {
  switch (status) {
    case SpeciesStatus::NonFiniteInput:
      throw std::invalid_argument("fission-gas thermodynamics: non-finite input");
    case SpeciesStatus::InvalidCoefficient:
      throw std::invalid_argument(
          "fission-gas thermodynamics: invalid weight or coefficient");
    case SpeciesStatus::NonFiniteResult:
      throw std::overflow_error("fission-gas thermodynamics: non-finite result");
    case SpeciesStatus::LostSusceptibility:
    case SpeciesStatus::Ok:
      throw std::overflow_error(
          "fission-gas thermodynamics: lost positive susceptibility");
  }
  throw std::overflow_error(
      "fission-gas thermodynamics: lost positive susceptibility");
}
}  // namespace detail

/**
 * \brief Recover one species state from its total site fraction.
 * \param h Bubble interpolation weight, in [0,1].
 * \param c Total species site fraction (finite; never silently clipped).
 * \param va Reference atomic volume [m^3].
 * \param km Matrix parabola curvature [J/m^3].
 * \param kb Bubble parabola curvature [J/m^3].
 * \param cm Matrix equilibrium site fraction.
 * \param cb Bubble equilibrium site fraction.
 * \return State satisfying c=(1-h)*matrix_c+h*bubble_c.
 * \throws std::invalid_argument For non-finite inputs or invalid h/va/curvatures.
 * \throws std::overflow_error For a non-finite result.
 * Mathematical parabolas are defined beyond physical site-fraction bounds.
 * Physical admissibility is an application-level decision, not a clipping step.
 */
inline SpeciesState evaluate_species(double h, double c, double va, double km,
                                     double kb, double cm, double cb) {
  SpeciesState state{};
  detail::SpeciesStatus status = detail::SpeciesStatus::Ok;
  if (!detail::evaluate_species_core(h, c, va, km, kb, cm, cb, state, &status))
    detail::throw_species_error(status);
  return state;
}

namespace device {
/**
 * \brief Recover the species state without throwing or mutating output on refusal.
 * \param h Bubble weight in [0,1].
 * \param c Total species site fraction.
 * \param va Reference atomic volume.
 * \param km Matrix curvature.
 * \param kb Bubble curvature.
 * \param cm Matrix equilibrium fraction.
 * \param cb Bubble equilibrium fraction.
 * \param out Recovered state on success.
 * \return Whether inputs and computed quantities are admissible.
 */
ALOUETTE_FG_INLINE bool evaluate_species(
    double h, double c, double va, double km, double kb, double cm, double cb,
    SpeciesState& out) {
  return detail::evaluate_species_core(h, c, va, km, kb, cm, cb, out);
}
}  // namespace device
}  // namespace alouette::fission_gas

#undef ALOUETTE_FG_INLINE
#undef ALOUETTE_FG_MATH
'''


def main():
    """Write the generated header to the explicitly requested build location."""
    parser = argparse.ArgumentParser(
        description="Generate the separable parabolic fission-gas "
                    "thermodynamics kernel.")
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', action='store_true')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generate(device=args.device), encoding='utf-8')


if __name__ == '__main__':
    main()
