#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""\file codegen_fission_gas_thermodynamics.py
\brief Generate the separable parabolic fission-gas thermodynamics kernel.
\author Tommaso Barani

Equations: Kim et al., Materials Theory 6:7 (2022), Eqs. 8--11,
summarizing Aagesen et al. (2019). No fitted material constants are embedded.
This is a local thermodynamics kernel, not a phase-field Model.
"""
import argparse
from pathlib import Path
import sympy as sp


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


def generate():
    """Return a C++20 header; all thermodynamic derivatives are symbolic."""
    expressions, _ = species_expressions()
    ordered = [expressions[name] for name in
               ['mu', 'chi', 'matrix_c', 'bubble_c', 'matrix_omega',
                'bubble_omega', 'helmholtz', 'mu_c', 'mu_h']]
    temporaries, values = sp.cse(ordered, symbols=sp.numbered_symbols('t'))
    body = '\n'.join('  const double %s = %s;' % (s, sp.ccode(e))
                     for s, e in temporaries)
    result = ',\n    '.join(sp.ccode(e) for e in values)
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
#include <initializer_list>
#include <stdexcept>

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
  for (double value : {h, c, va, km, kb, cm, cb}) {
    if (!std::isfinite(value))
      throw std::invalid_argument("fission-gas thermodynamics: non-finite input");
  }
  if (h < 0 || h > 1 || va <= 0 || km <= 0 || kb <= 0)
    throw std::invalid_argument("fission-gas thermodynamics: invalid weight or coefficient");
@BODY@
  const SpeciesState state{
    @RESULT@
  };
  for (double value : {state.mu, state.chi, state.matrix_c, state.bubble_c,
                      state.matrix_omega, state.bubble_omega, state.helmholtz,
                      state.mu_c, state.mu_h}) {
    if (!std::isfinite(value))
      throw std::overflow_error("fission-gas thermodynamics: non-finite result");
  }
  if (state.chi <= 0 || state.mu_c <= 0)
    throw std::overflow_error("fission-gas thermodynamics: lost positive susceptibility");
  return state;
}
}  // namespace alouette::fission_gas
'''


def main():
    """Write the generated header to the explicitly requested build location."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generate(), encoding='utf-8')


if __name__ == '__main__':
    main()
