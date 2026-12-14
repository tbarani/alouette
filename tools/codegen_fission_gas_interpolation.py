#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file codegen_fission_gas_interpolation.py
# \brief Generate the fission-gas switching function, barrier and pointwise force.
# \author Tommaso Barani

import argparse
import os
import sys
from pathlib import Path
import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codegen_fission_gas_thermodynamics as thermodynamics


class CodegenError(RuntimeError):
    """Raised when the symbolic self-check of the generator fails."""


def _require(condition, message):
    """Fail loudly when a symbolic self-check does not hold.

    :param condition The truth value the check produced.
    :param message What the check was, for the failure message.
    :raises CodegenError If the condition is false.
    """
    if not condition:
        raise CodegenError('fission-gas codegen: ' + message)


def derive_switching():
    """Derive the switching weight and its partials by two independent routes.

    The switching weight is Kim's Eq. (8) as reduced by the 2019 original to
    the two thermodynamic phases: h = eta_b^2 / Q with Q the sum of the
    squared order parameters, the bubble included. The partial with respect
    to an order parameter is derived twice: once from the sum rule on Q, and
    once from the chain rule through h(eta_b, Q). The two must agree
    identically.

    :return: A tuple of the emitted expressions, the bubble partial, the
        other partial, the homogeneity check and the pure-phase checks.
    """
    index = sp.Symbol('cg_index', integer=True)
    other = sp.Symbol('cg_other', integer=True)
    count = sp.Symbol('cg_count', integer=True, positive=True)
    eta = sp.IndexedBase('eta')
    q_sum = sp.Sum(eta[index]**2, (index, 0, count - 1))
    q = sp.Symbol('cg_q', positive=True)
    eta_b = sp.Symbol('cg_eta_b', real=True)
    eta_k = sp.Symbol('cg_eta_k', real=True)

    # Route A: the sum rule. Differentiating the sum with respect to one of
    # its own elements picks that element out of the sum, and the derivative
    # of eta_b^2 with respect to a general element is a Kronecker delta.
    #
    # The three substitutions below REPAIR what SymPy leaves in an
    # inconvenient form, and they are the fragile part of this file: if a
    # future SymPy evaluates the delta sum differently, a substitution
    # becomes a silent no-op. The failure mode is a REFUSAL, not a false
    # pass, because the two-route check below compares the results and
    # refuses to emit when they disagree.
    kron = sp.KroneckerDelta(0, index)
    raw_bubble = sp.diff(eta[0]**2 / q_sum, eta[0])
    raw_other = sp.diff(eta[0]**2 / q_sum, eta[index])
    # The two sums the differentiation produced: the denominator, and the
    # derivative of the denominator with respect to the summed element.
    sum_eta2 = sp.Sum(2 * eta[index], (index, 0, count - 1))
    kron_sum = sp.Sum(2 * kron * eta[index], (index, 0, count - 1))
    route_a_bubble = sp.simplify(
        raw_bubble.subs(kron_sum, 2 * eta[0]).subs(q_sum, q))
    route_a_other = sp.simplify(
        raw_other.subs(kron, 0).subs(sum_eta2, 2 * eta[other])
        .subs(q_sum, q))
    # The sum rule works on the indexed quantities; the chain rule on plain
    # symbols. Put both in the same symbol space before comparing them.
    route_a_bubble = route_a_bubble.subs(eta[0], eta_b)
    route_a_other = route_a_other.subs({eta[0]: eta_b, eta[other]: eta_k})

    # Route B: the chain rule. h depends on the order parameters only
    # through (eta_b, Q), and dQ/deta_k = 2 eta_k.
    probe = sp.Symbol('cg_probe', real=True)
    h_of = eta_b**2 / q
    dh_deta_b = sp.diff(h_of, eta_b)
    dh_dq = sp.diff(h_of, q)
    dq_deta = sp.diff(probe**2, probe)
    route_b_bubble = sp.simplify(dh_deta_b + dh_dq * dq_deta.subs(probe,
                                                                   eta_b))
    route_b_other = sp.simplify(dh_dq * dq_deta.subs(probe, eta_k))

    _require(sp.simplify(route_a_bubble - route_b_bubble) == 0,
             'the two switching-derivative routes disagree for the bubble')
    _require(sp.simplify(route_a_other - route_b_other) == 0,
             'the two switching-derivative routes disagree for a grain')

    # The homogeneity of h: h is degree zero in the order parameters, so the
    # weighted sum of its partials vanishes. The check is made on a concrete
    # three-phase configuration, where every term can be written out.
    phases = sp.symbols('cg_e0 cg_e1 cg_e2', real=True)
    q_three = phases[0]**2 + phases[1]**2 + phases[2]**2
    h_three = phases[0]**2 / q_three
    homogeneity = sp.simplify(
        sum(phases[i] * sp.diff(h_three, phases[i]) for i in range(3)))
    _require(homogeneity == 0,
             'the switching weight is not homogeneous of degree zero')

    # The pure phases: a single unit order parameter gives Q = 1 and h = 1
    # for the bubble and h = 0 for a grain, with no switching derivative.
    pure = {phases[0]: 1, phases[1]: 0, phases[2]: 0}
    _require(sp.simplify(h_three.subs(pure)) == 1,
             'the switching weight is not 1 in the pure bubble')
    _require(sp.simplify(h_three.subs({phases[0]: 0, phases[1]: 1,
                                        phases[2]: 0})) == 0,
             'the switching weight is not 0 in a pure grain')
    for index in range(3):
        _require(sp.simplify(sp.diff(h_three, phases[index]).subs(pure)) == 0,
                 'the switching derivative is not 0 in the pure bubble')
        _require(sp.simplify(sp.diff(h_three, phases[index]).subs(
            {phases[0]: 0, phases[1]: 1, phases[2]: 0})) == 0,
            'the switching derivative is not 0 in a pure grain')

    h_expr = sp.expand_power_base(eta_b**2 / q, force=True)
    bubble = sp.expand_power_base(route_b_bubble, force=True)
    other = sp.expand_power_base(route_b_other, force=True)
    # The emitted form is the FACTORED one, which never squares Q: for order
    # parameters of 1e-150, Q is 1e-300 and Q*Q underflows to zero, which
    # would turn the derivative into an infinity and make the kernel refuse
    # a perfectly finite state. The factorisation is proved here, not
    # assumed: the two forms are symbolically identical.
    bubble_factored = sp.Mul(2 * eta_b / q, 1 - h_expr, evaluate=False)
    other_factored = sp.Mul(-2 * eta_k / q, h_expr, evaluate=False)
    _require(sp.simplify(bubble_factored - route_b_bubble) == 0,
             'the factored bubble derivative is not the derived one')
    _require(sp.simplify(other_factored - route_b_other) == 0,
             'the factored grain derivative is not the derived one')
    return h_expr, bubble_factored, other_factored


def derive_barrier():
    """Derive the barrier terms and their partials.

    The barrier is the 2019 original's Eq. (1), which Kim's Eq. (7)
    reproduces:

        B = m [ sum_i (eta_i^4/4 - eta_i^2/2)
                + sum_{i<j} gamma_ij eta_i^2 eta_j^2 + 1/4 ]

    ONE scalar m multiplies the WHOLE bracket, pair terms and 1/4
    included; `m` is "a constant free energy barrier coefficient" (2019
    p. 36) and "a scalar weight" (Kim Eq. 7), and gamma is dimensionless.
    The bracket is what the sources print: the 2019 Eq. (1)'s '[' opens
    after m and closes after the 1/4, and Eq. (23) is its derivative,
    m (eta^3 - eta + 2 eta sum gamma eta^2). The stage-2 reading that put
    the pair terms outside m and gave every phase its own coefficient was
    wrong; docs/DESIGN_STAGE4_INTERFACE.md records the evidence.

    The inner terms are emitted WITHOUT m, accumulated into one inner
    barrier and then multiplied by m once (and the partials likewise), so
    the emitted arithmetic matches the bracket.

    :return: A tuple of the inner term expressions and their partials.
    """
    eta_x = sp.Symbol('cg_eta_x', real=True)
    eta_y = sp.Symbol('cg_eta_y', real=True)
    interaction = sp.Symbol('cg_interaction', real=True)

    single = eta_x**4 * 0.25 - eta_x**2 * 0.5
    single_d = sp.simplify(sp.diff(single, eta_x))
    pair = interaction * eta_x**2 * eta_y**2
    pair_dx = sp.simplify(sp.diff(pair, eta_x))
    pair_dy = sp.simplify(sp.diff(pair, eta_y))
    _require(sp.simplify(single_d - (eta_x**3 - eta_x)) == 0,
             'the barrier single-term derivative is not what the algebra says')
    _require(sp.simplify(pair_dx - 2 * interaction * eta_x * eta_y**2) == 0,
             'the barrier pair derivative is not what the algebra says')
    # The source's own derivative form, checked as a whole: the partial of
    # the two-field barrier is eta_x^3 - eta_x + 2 eta_x gamma eta_y^2.
    barrier_two = (single + 0.25
                   + interaction * eta_x**2 * eta_y**2
                   + eta_y**4 * 0.25 - eta_y**2 * 0.5)
    _require(sp.simplify(sp.diff(barrier_two, eta_x)
                         - (eta_x**3 - eta_x
                            + 2 * interaction * eta_x * eta_y**2)) == 0,
             'the barrier partial is not the source derivative form')
    return (sp.expand_power_base(single, force=True),
            sp.expand_power_base(single_d, force=True),
            sp.expand_power_base(pair, force=True),
            sp.expand_power_base(pair_dx, force=True),
            sp.expand_power_base(pair_dy, force=True))


def derive_composite():
    """Derive the pointwise force and the two energy densities.

    The force is the 2019 original's Eq. (23) reduced to the two
    thermodynamic phases: the barrier partial plus the switching derivative
    times the grand-potential gap. The two densities are the grand-potential
    density and the Helmholtz density of the same pointwise functional.

    :return: A tuple of the emitted expressions.
    """
    barrier_partial = sp.Symbol('cg_barrier_partial', real=True)
    switching_partial = sp.Symbol('cg_switching_partial', real=True)
    omega_gap = sp.Symbol('cg_omega_gap', real=True)
    barrier = sp.Symbol('cg_barrier', real=True)
    switching = sp.Symbol('cg_h_weight', real=True)
    omega_matrix = sp.Symbol('cg_omega_matrix', real=True)
    omega_bubble = sp.Symbol('cg_omega_bubble', real=True)
    helmholtz_gas = sp.Symbol('cg_helmholtz_gas', real=True)
    helmholtz_vacancy = sp.Symbol('cg_helmholtz_vacancy', real=True)

    force = barrier_partial + switching_partial * omega_gap
    omega_density = (barrier + (1 - switching) * omega_matrix
                      + switching * omega_bubble)
    helmholtz_density = barrier + helmholtz_gas + helmholtz_vacancy
    return (sp.expand_power_base(force, force=True),
            sp.expand_power_base(omega_density, force=True),
            sp.expand_power_base(helmholtz_density, force=True))


def check_fixed_mu_identity():
    """Check that the fixed-c Helmholtz route reproduces the fixed-mu force.

    This is the identity the plan's cross-check rests on, and the one whose
    expected outcome is easy to get wrong: the two routes are EQUAL. The
    check is done on a concrete three-phase configuration (the bubble and
    two grains) with a symmetric interaction table, using the thermodynamics
    of stage 1 rather than a second transcription of it.

    :raises CodegenError If the identity does not hold.
    """
    expressions, symbols = thermodynamics.species_expressions()
    phases = sp.symbols('cg_e0 cg_e1 cg_e2', real=True)
    barrier_coeff = sp.Symbol('cg_m', positive=True)
    interaction = sp.symbols('cg_g01 cg_g02 cg_g12', real=True)
    va = sp.Symbol('cg_va', positive=True)
    c_gas = sp.Symbol('cg_c_gas', real=True)
    c_vacancy = sp.Symbol('cg_c_vacancy', real=True)
    k_matrix = sp.Symbol('cg_k_matrix', positive=True)
    k_bubble = sp.Symbol('cg_k_bubble', positive=True)
    c_matrix_eq = sp.Symbol('cg_c_matrix_eq', real=True)
    c_bubble_eq = sp.Symbol('cg_c_bubble_eq', real=True)

    q = phases[0]**2 + phases[1]**2 + phases[2]**2
    h = phases[0]**2 / q
    barrier = barrier_coeff * (
        sp.Rational(1, 4)
        + sum(phases[i]**4 / 4 - phases[i]**2 / 2 for i in range(3))
        + interaction[0] * phases[0]**2 * phases[1]**2
        + interaction[1] * phases[0]**2 * phases[2]**2
        + interaction[2] * phases[1]**2 * phases[2]**2)

    def species(c):
        """Return the stage-1 quantities of one species at the state."""
        subs = {symbols['h']: h, symbols['c']: c, symbols['va']: va,
                symbols['km']: k_matrix, symbols['kb']: k_bubble,
                symbols['cm']: c_matrix_eq, symbols['cb']: c_bubble_eq}
        return {name: expr.subs(subs) for name, expr in expressions.items()}

    gas = species(c_gas)
    vacancy = species(c_vacancy)
    energy = (barrier + gas['helmholtz'] + vacancy['helmholtz'])
    omega_gap = ((gas['bubble_omega'] - gas['matrix_omega'])
                 + (vacancy['bubble_omega'] - vacancy['matrix_omega']))

    for index in range(3):
        fixed_mu = (sp.diff(barrier, phases[index])
                    + sp.diff(h, phases[index]) * omega_gap)
        fixed_c = sp.diff(energy, phases[index])
        difference = sp.simplify(sp.together(fixed_c - fixed_mu))
        _require(difference == 0,
                 'the fixed-c Helmholtz route does not reproduce the fixed-mu '
                 'force at phase %d' % index)


def cxx(expression, mapping):
    """Return the C++ text of a SymPy expression.

    The placeholders are SymPy symbols whose names appear verbatim in the
    emitted code; the mapping gives the C++ text each one stands for. The
    integer powers are expanded into products, so the emitted arithmetic is
    plain multiplication and the compiler has nothing to optimise away.

    :param expression: The SymPy expression to print.
    :param mapping: The placeholder name to C++ text mapping.
    :return: The C++ text.
    """
    code = thermodynamics.expand_powers(sp.ccode(expression))
    # A leading 1.0 factor is noise from the float coefficients, and a
    # "1.0/" is a rational that reads better as the decimal it is.
    code = code.replace('1.0*', '').replace('(1.0/4.0)', '0.25')
    code = code.replace('(1.0/2.0)', '0.5')
    # Longest first: no placeholder may be a prefix of another one.
    for name in sorted(mapping, key=len, reverse=True):
        code = code.replace(name, mapping[name])
    return code


def generate(device=False):
    """Return the C++20 header for the switching, barrier and force.

    The Host and device headers are two renderings of ONE symbolic
    derivation: the emitted expressions, their order and their arithmetic
    are identical, and only the validation/status plumbing differs. The
    device variant is emitted only into a separate CUDA header, so the
    Host header's bytes and API are unchanged.

    :param device Select the device (Kokkos) header instead of the Host one.
    :return: The header text.
    """
    h_expr, h_bubble, h_other = derive_switching()
    (single, single_d, pair, pair_dx, pair_dy) = derive_barrier()
    force, omega_density, helmholtz_density = derive_composite()
    check_fixed_mu_identity()

    eta_b = 'eta[kBubbleIndex]'
    eta_k = 'eta[k]'
    mapping = {
        'cg_eta_b': eta_b,
        'cg_eta_k': eta_k,
        'cg_q': 'q',
        'cg_eta_x': 'eta[i]',
        'cg_eta_y': 'eta[j]',
        'cg_interaction': 'interaction',
        'cg_barrier_partial': 'dbarrier_deta[k]',
        'cg_switching_partial': 'h_eta[k]',
        'cg_omega_gap': 'omega_gap',
        'cg_barrier': 'state.barrier',
        'cg_h_weight': 'state.h',
        'cg_omega_matrix': 'result.omega_matrix',
        'cg_omega_bubble': 'result.omega_bubble',
        'cg_helmholtz_gas': 'gas_state.helmholtz',
        'cg_helmholtz_vacancy': 'vacancy_state.helmholtz',
    }
    def _render_pair(is_device):
        m = dict(mapping)
        if is_device:
            m['cg_barrier_partial'] = 'dbarrier_local[k]'
            m['cg_switching_partial'] = 'h_local[k]'
            b_tpl = DEVICE_INTERPOLATION_BODY
            c_tpl = DEVICE_COMPOSITE_BODY
        else:
            b_tpl = INTERPOLATION_BODY
            c_tpl = COMPOSITE_BODY
        b = b_tpl
        for name, text in (('H', h_expr), ('H_BUBBLE', h_bubble),
                           ('H_OTHER', h_other), ('SINGLE', single),
                           ('SINGLE_D', single_d), ('PAIR', pair),
                           ('PAIR_DX', pair_dx), ('PAIR_DY', pair_dy)):
            b = b.replace('@' + name + '@', cxx(text, m))
        c = c_tpl
        for name, text in (('FORCE', force), ('OMEGA_DENSITY', omega_density),
                           ('HELMHOLTZ_DENSITY', helmholtz_density)):
            c = c.replace('@' + name + '@', cxx(text, m))
        return b, c

    if device:
        body, composite = _render_pair(True)
        return DEVICE_HEADER.replace('@INTERPOLATION@', body).replace('@COMPOSITE@', composite)
    body, composite = _render_pair(False)
    dev_body, dev_composite = _render_pair(True)
    host_text = HEADER.replace('@INTERPOLATION@', body).replace('@COMPOSITE@', composite)
    dev_section = DEVICE_HEADER.split('namespace alouette::fission_gas::device {', 1)[1]
    dev_block = (
        '\n#ifdef ALOUETTE_HAVE_GPU\n'
        '#include <Kokkos_Core.hpp>\n'
        '#include <Kokkos_MathematicalFunctions.hpp>\n\n'
        'namespace alouette::fission_gas::device {'
        + dev_section
        + '#endif\n'
    ).replace('@INTERPOLATION@', dev_body).replace('@COMPOSITE@', dev_composite)
    return host_text + dev_block


INTERPOLATION_BODY = r'''  if (count < 2)
    throw std::invalid_argument(
        "fission-gas interpolation: at least two order parameters are "
        "required (the bubble and one grain)");
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(eta[i]))
      throw std::invalid_argument(
          "fission-gas interpolation: non-finite order parameter");
  }
  if (!std::isfinite(barrier_coeff))
    throw std::invalid_argument(
        "fission-gas interpolation: non-finite barrier coefficient");
  double q = 0.0;
  for (std::size_t i = 0; i < count; ++i)
    q += eta[i] * eta[i];
  if (q == 0.0)
    throw std::invalid_argument(
        "fission-gas interpolation: Q = 0, every order parameter vanishes "
        "and the switching weight is undefined");
  InterpolationState state;
  state.q = q;
  state.h = @H@;
  for (std::size_t k = 0; k < count; ++k)
    h_eta[k] = (k == kBubbleIndex) ? (@H_BUBBLE@) : (@H_OTHER@);
  // The bracket of Eq. (1): the inner barrier with no m in it. The single
  // and pair terms are accumulated here, then multiplied by the scalar m
  // ONCE, so the emitted arithmetic matches the printed bracket. The
  // single-term pass ASSIGNS dbarrier_deta, so a caller may hand over
  // uninitialised storage: the pair pass then accumulates on written
  // values. (The stage-2 defect was exactly an accumulating single pass
  // over an uninitialised buffer; the stage-2 gate's NaN prefill pins it.)
  double barrier_inner = kBarrierConstant;
  for (std::size_t i = 0; i < count; ++i) {
    barrier_inner += @SINGLE@;
    dbarrier_deta[i] = @SINGLE_D@;
  }
  for (std::size_t i = 0; i < count; ++i) {
    for (std::size_t j = i + 1; j < count; ++j) {
      const double interaction = gamma[i * count + j];
      barrier_inner += @PAIR@;
      dbarrier_deta[i] += @PAIR_DX@;
      dbarrier_deta[j] += @PAIR_DY@;
    }
  }
  state.barrier = barrier_coeff * barrier_inner;
  for (std::size_t k = 0; k < count; ++k)
    dbarrier_deta[k] *= barrier_coeff;
  if (!std::isfinite(state.h) || !std::isfinite(state.barrier))
    throw std::overflow_error(
        "fission-gas interpolation: non-finite result");
  for (std::size_t k = 0; k < count; ++k) {
    if (!std::isfinite(h_eta[k]))
      throw std::overflow_error(
          "fission-gas interpolation: non-finite switching derivative");
    if (!std::isfinite(dbarrier_deta[k]))
      throw std::overflow_error(
          "fission-gas interpolation: non-finite barrier derivative");
  }
  return state;'''


COMPOSITE_BODY = r'''  const InterpolationState state =
      evaluate_interpolation_unchecked(eta, count, gamma, barrier_coeff,
                                       h_eta, dbarrier_deta);
  const SpeciesState gas_state =
      evaluate_species(state.h, c_gas, va, gas.k_matrix, gas.k_bubble,
                       gas.c_matrix_eq, gas.c_bubble_eq);
  const SpeciesState vacancy_state =
      evaluate_species(state.h, c_vacancy, va, vacancy.k_matrix,
                      vacancy.k_bubble, vacancy.c_matrix_eq,
                      vacancy.c_bubble_eq);
  CompositeState result;
  result.q = state.q;
  result.h = state.h;
  result.barrier = state.barrier;
  result.omega_matrix = gas_state.matrix_omega + vacancy_state.matrix_omega;
  result.omega_bubble = gas_state.bubble_omega + vacancy_state.bubble_omega;
  const double omega_gap = (gas_state.bubble_omega - gas_state.matrix_omega)
                           + (vacancy_state.bubble_omega
                              - vacancy_state.matrix_omega);
  for (std::size_t k = 0; k < count; ++k)
    eta_force[k] = @FORCE@;
  result.omega_density = @OMEGA_DENSITY@;
  result.helmholtz_density = @HELMHOLTZ_DENSITY@;
  result.gas = gas_state;
  result.vacancy = vacancy_state;
  if (!std::isfinite(result.omega_matrix)
      || !std::isfinite(result.omega_bubble)
      || !std::isfinite(result.omega_density)
      || !std::isfinite(result.helmholtz_density))
    throw std::overflow_error(
        "fission-gas composite: non-finite energy density");
  for (std::size_t k = 0; k < count; ++k)
    if (!std::isfinite(eta_force[k]))
      throw std::overflow_error("fission-gas composite: non-finite force");
  return result;'''


HEADER = r'''// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file fission_gas_interpolation.h
 * \brief GENERATED fission-gas switching, barrier and force; do not edit.
 * \author Tommaso Barani
 *
 * The switching weight, the barrier and their partials, and the pointwise
 * force of the fission-gas model. Equations: Kim et al., Materials Theory
 * 6:7 (2022), Eqs. (7) and (8), verified against Aagesen et al. (2019),
 * Comput. Mater. Sci. 161, 35-45, Eqs. (1)-(4) and (23).
 *
 * Two conventions, both fixed by the sources and NOT free choices:
 *
 *   * the BUBBLE is the order parameter at index 0. Kim's `phi_0` is the
 *     void, the 2019 original's `b0` is the bubble, and the plan's `eta_b`
 *     is the same field. The grains follow.
 *   * the switching weight is `h = eta_b^2 / Q` with `Q` the sum of the
 *     squares of ALL the order parameters, the bubble included. The matrix
 *     weight is `1 - h`, identically.
 *
 * The barrier is
 *
 *   B = m [ sum_i (eta_i^4/4 - eta_i^2/2)
 *           + sum_{i<j} gamma_ij eta_i^2 eta_j^2 + 1/4 ]
 *
 * with ONE scalar barrier coefficient m [J/m^3] and a dimensionless
 * interaction coefficient per pair. This is the sources' bracket: the
 * 2019 Eq. (1) opens '[' after m and closes it after the 1/4, Kim's
 * Eq. (7) is the same object, and the 2019 Eq. (23) differentiates it as
 * m (eta^3 - eta + 2 eta sum gamma eta^2). The stage-2 revision that put
 * the pair terms outside m and gave each phase its own coefficient was a
 * misreading; docs/DESIGN_STAGE4_INTERFACE.md has the page-level evidence.
 *
 * Because m multiplies the 1/4 too, the barrier is EXACTLY zero at every
 * pure phase, for any interaction table: B(pure) = m (1/4 - 1/2 + 1/4) = 0.
 */
#pragma once
#include "fission_gas_thermodynamics.h"
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace alouette::fission_gas {
/**
 * \brief The index of the bubble order parameter.
 */
inline constexpr std::size_t kBubbleIndex = 0;

/**
 * \brief The additive constant INSIDE the barrier bracket, Eq. (1).
 *
 * It is m/4, not 1/4: the 2019 Eq. (1) and Kim's Eq. (7) put it inside the
 * bracket that m multiplies, and the 2020 paper's prose says so ("the third
 * term (m/4) is added to make the homogeneous free energy density equal to
 * 0 within grain interiors"). It is what makes the barrier vanish at every
 * pure phase; it drops out of every barrier derivative.
 */
inline constexpr double kBarrierConstant = 0.25;

/**
 * \brief The switching and barrier state at one point.
 *
 * The DERIVATIVES are not in this struct: they are one entry per order
 * parameter, and the model evaluates this kernel once per cell, so the
 * caller owns the buffers. A std::vector member would allocate once per
 * cell, which is a per-cell heap allocation in the innermost loop of the
 * solver.
 */
struct InterpolationState {
  double q; ///< Sum of the squared order parameters.
  double h; ///< Bubble switching weight, in [0,1] by construction.
  double barrier; ///< The barrier B, with the scalar m and the pair weights.
};

/**
 * \brief The parabolic parameters of ONE species (gas or vacancy).
 */
struct SpeciesParameters {
  double k_matrix; ///< Matrix phase curvature [J/m^3].
  double k_bubble; ///< Bubble phase curvature [J/m^3].
  double c_matrix_eq; ///< Matrix phase equilibrium site fraction.
  double c_bubble_eq; ///< Bubble phase equilibrium site fraction.
};

/**
 * \brief The composite pointwise state: the force and the two densities.
 */
struct CompositeState {
  double q; ///< Sum of the squared order parameters.
  double h; ///< Bubble switching weight.
  double barrier; ///< The barrier B.
  double omega_matrix; ///< Species-summed grand potential of the matrix phase.
  double omega_bubble; ///< Species-summed grand potential of the bubble phase.
  double omega_density; ///< B + (1-h) omega_m + h omega_b.
  double helmholtz_density; ///< B + the species Helmholtz densities.
  SpeciesState gas; ///< The stage-1 state of the gas species.
  SpeciesState vacancy; ///< The stage-1 state of the vacancy species.
};

/**
 * \brief Validate the interaction table before an unchecked kernel call.
 * \param gamma The interaction table, count x count, row major, symmetric
 *        with a zero diagonal.
 * \param count The number of order parameters, at least two.
 * \throws std::invalid_argument If count < 2 or the interaction table is
 *         non-finite, asymmetric, or has a non-zero diagonal.
 */
inline void validate_interaction_table(const double* gamma, std::size_t count) {
  if (count < 2)
    throw std::invalid_argument(
        "fission-gas interpolation: at least two order parameters are "
        "required (the bubble and one grain)");
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(gamma[i * count + i]))
      throw std::invalid_argument(
          "fission-gas interpolation: non-finite interaction coefficient");
    if (gamma[i * count + i] != 0.0)
      throw std::invalid_argument(
          "fission-gas interpolation: the interaction table must have a zero "
          "diagonal");
    for (std::size_t j = 0; j < i; ++j) {
      if (!std::isfinite(gamma[i * count + j]))
        throw std::invalid_argument(
            "fission-gas interpolation: non-finite interaction coefficient");
      if (gamma[i * count + j] != gamma[j * count + i])
        throw std::invalid_argument(
            "fission-gas interpolation: the interaction table must be "
            "symmetric");
    }
  }
}

/**
 * \brief The switching weight, the barrier and their partials without
 *        re-validating a previously checked interaction table.
 *
 * Callers that already validated `gamma` at model construction use this entry
 * point to avoid repeating the `O(P^2)` table validation on every cell.
 *
 * \param eta The order parameters, the bubble at index 0.
 * \param count The number of order parameters, at least two.
 * \param gamma The pre-validated interaction table, count x count, row major,
 *        symmetric with a zero diagonal.
 * \param barrier_coeff The scalar barrier coefficient m [J/m^3].
 * \param h_eta Output: the partial derivative dh/deta_k, count entries.
 * \param dbarrier_deta Output: the partial derivative dB/deta_k, count
 *        entries.
 * \return The switching and barrier state.
 * \throws std::invalid_argument For a non-finite input, fewer than two
 *         order parameters, or Q = 0.
 * \throws std::overflow_error For a non-finite result.
 */
inline InterpolationState evaluate_interpolation_unchecked(
    const double* eta, std::size_t count, const double* gamma,
    double barrier_coeff, double* h_eta, double* dbarrier_deta) {
@INTERPOLATION@
}

/**
 * \brief The switching weight, the barrier and their partials.
 *
 * The pointwise algebra of the fission-gas model, with no spatial operator
 * and no time step: this is the local kernel, and the PDE is assembled on
 * top of it.
 *
 * THE DERIVATIVE BUFFERS ARE WRITTEN, NOT ACCUMULATED. The caller's
 * `h_eta` and `dbarrier_deta` receive every entry: the single-term pass
 * ASSIGNS each index and the pair pass adds its two contributions to those
 * assigned values. A caller therefore passes UNINITIALIZED storage safely.
 * (The kernel once accumulated into `dbarrier_deta` and the model passed an
 * uninitialized stack array, so the order-parameter force carried the
 * previous cell's derivative. The stage-2 gate missed it because the gate
 * pre-zeroed its buffers and the stage-3 gates freeze the order parameters.
 * The regression is in the gate: a case that pre-fills the buffers with NaN
 * and requires the correct output.)
 *
 * \param eta The order parameters, the bubble at index 0.
 * \param count The number of order parameters, at least two.
 * \param gamma The interaction table, count x count, row major, symmetric
 *        with a zero diagonal.
 * \param barrier_coeff The scalar barrier coefficient m [J/m^3].
 * \param h_eta Output: the partial derivative dh/deta_k, count entries.
 * \param dbarrier_deta Output: the partial derivative dB/deta_k, count
 *        entries.
 * \return The switching and barrier state.
 * \throws std::invalid_argument For a non-finite input, fewer than two
 *         order parameters, a malformed interaction table, or Q = 0.
 * \throws std::overflow_error For a non-finite result.
 */
inline InterpolationState evaluate_interpolation(
    const double* eta, std::size_t count, const double* gamma,
    double barrier_coeff, double* h_eta, double* dbarrier_deta) {
  validate_interaction_table(gamma, count);
  return evaluate_interpolation_unchecked(eta, count, gamma, barrier_coeff,
                                          h_eta, dbarrier_deta);
}

/**
 * \brief The pointwise force and the two energy densities without
 *        re-validating a previously checked interaction table.
 *
 * \param eta The order parameters, the bubble at index 0.
 * \param count The number of order parameters, at least two.
 * \param gamma The pre-validated interaction table, count x count, row major,
 *        symmetric with a zero diagonal.
 * \param barrier_coeff The scalar barrier coefficient m [J/m^3].
 * \param gas The parameters of the gas species.
 * \param vacancy The parameters of the vacancy species.
 * \param c_gas The gas site fraction.
 * \param c_vacancy The vacancy site fraction.
 * \param va The atomic volume [m^3].
 * \param h_eta Output: the partial derivative dh/deta_k, count entries.
 * \param dbarrier_deta Output: the partial derivative dB/deta_k, count
 *        entries.
 * \param eta_force Output: the pointwise force, count entries.
 * \return The composite pointwise state.
 * \throws std::invalid_argument For the reasons of
 *         evaluate_interpolation_unchecked() and of the stage-1 species kernel.
 * \throws std::overflow_error For a non-finite result.
 */
inline CompositeState evaluate_composite_unchecked(
    const double* eta, std::size_t count, const double* gamma,
    double barrier_coeff, const SpeciesParameters& gas,
    const SpeciesParameters& vacancy, double c_gas, double c_vacancy,
    double va, double* h_eta, double* dbarrier_deta, double* eta_force) {
@COMPOSITE@
}

/**
 * \brief The pointwise force and the two energy densities.
 *
 * The force is the 2019 original's Eq. (23) reduced to the two
 * thermodynamic phases: the barrier partial plus the switching derivative
 * times the grand-potential gap, with the phase grand potentials taken at
 * FIXED chemical potential.
 *
 * \param eta The order parameters, the bubble at index 0.
 * \param count The number of order parameters, at least two.
 * \param gamma The interaction table, count x count, row major, symmetric
 *        with a zero diagonal.
 * \param barrier_coeff The scalar barrier coefficient m [J/m^3].
 * \param gas The parameters of the gas species.
 * \param vacancy The parameters of the vacancy species.
 * \param c_gas The gas site fraction.
 * \param c_vacancy The vacancy site fraction.
 * \param va The atomic volume [m^3].
 * \param h_eta Output: the partial derivative dh/deta_k, count entries.
 * \param dbarrier_deta Output: the partial derivative dB/deta_k, count
 *        entries.
 * \param eta_force Output: the pointwise force, count entries.
 * \return The composite pointwise state.
 * \throws std::invalid_argument For the reasons of evaluate_interpolation()
 *         and of the stage-1 species kernel.
 * \throws std::overflow_error For a non-finite result.
 */
inline CompositeState evaluate_composite(
    const double* eta, std::size_t count, const double* gamma,
    double barrier_coeff, const SpeciesParameters& gas,
    const SpeciesParameters& vacancy, double c_gas, double c_vacancy,
    double va, double* h_eta, double* dbarrier_deta, double* eta_force) {
  validate_interaction_table(gamma, count);
  return evaluate_composite_unchecked(eta, count, gamma, barrier_coeff, gas,
                                      vacancy, c_gas, c_vacancy, va, h_eta,
                                      dbarrier_deta, eta_force);
}
}  // namespace alouette::fission_gas
'''


DEVICE_INTERPOLATION_BODY = r'''  // The cap is checked BEFORE any pointer is dereferenced: a caller that
  // hands a count above the cap cannot make the kernel read past its own
  // scratch. The local derivative arrays are filled only by this function,
  // and the outputs are committed after every check, so a refusal leaves
  // the caller's buffers untouched. (The Host kernel throws instead; the
  // arithmetic between the checks is the same generated text.)
  if (count < 2 || count > kDeviceMaxPhases)
    return false;
  for (std::size_t i = 0; i < count; ++i)
    if (!Kokkos::isfinite(eta[i]))
      return false;
  if (!Kokkos::isfinite(barrier_coeff))
    return false;
  double q = 0.0;
  for (std::size_t i = 0; i < count; ++i)
    q += eta[i] * eta[i];
  if (q == 0.0)
    return false;
  InterpolationState state;
  state.q = q;
  state.h = @H@;
  double h_local[kDeviceMaxPhases];
  double dbarrier_local[kDeviceMaxPhases];
  for (std::size_t k = 0; k < count; ++k)
    h_local[k] = (k == kBubbleIndex) ? (@H_BUBBLE@) : (@H_OTHER@);
  // The bracket of Eq. (1), exactly as on Host: the single-term pass
  // ASSIGNS dbarrier_local, the pair pass accumulates on written values.
  double barrier_inner = kBarrierConstant;
  for (std::size_t i = 0; i < count; ++i) {
    barrier_inner += @SINGLE@;
    dbarrier_local[i] = @SINGLE_D@;
  }
  for (std::size_t i = 0; i < count; ++i) {
    for (std::size_t j = i + 1; j < count; ++j) {
      const double interaction = gamma[i * count + j];
      barrier_inner += @PAIR@;
      dbarrier_local[i] += @PAIR_DX@;
      dbarrier_local[j] += @PAIR_DY@;
    }
  }
  state.barrier = barrier_coeff * barrier_inner;
  for (std::size_t k = 0; k < count; ++k)
    dbarrier_local[k] *= barrier_coeff;
  if (!Kokkos::isfinite(state.h) || !Kokkos::isfinite(state.barrier))
    return false;
  for (std::size_t k = 0; k < count; ++k)
    if (!Kokkos::isfinite(h_local[k]) || !Kokkos::isfinite(dbarrier_local[k]))
      return false;
  out_state = state;
  for (std::size_t k = 0; k < count; ++k) {
    out_h_eta[k] = h_local[k];
    out_dbarrier_deta[k] = dbarrier_local[k];
  }
  return true;'''


DEVICE_COMPOSITE_BODY = r'''  InterpolationState state;
  double h_local[kDeviceMaxPhases];
  double dbarrier_local[kDeviceMaxPhases];
  if (!evaluate_interpolation_unchecked(eta, count, gamma, barrier_coeff, state,
                                        h_local, dbarrier_local))
    return false;
  SpeciesState gas_state;
  SpeciesState vacancy_state;
  if (!evaluate_species(state.h, c_gas, va, gas.k_matrix, gas.k_bubble,
                        gas.c_matrix_eq, gas.c_bubble_eq, gas_state))
    return false;
  if (!evaluate_species(state.h, c_vacancy, va, vacancy.k_matrix,
                        vacancy.k_bubble, vacancy.c_matrix_eq,
                        vacancy.c_bubble_eq, vacancy_state))
    return false;
  CompositeState result;
  result.q = state.q;
  result.h = state.h;
  result.barrier = state.barrier;
  result.omega_matrix = gas_state.matrix_omega + vacancy_state.matrix_omega;
  result.omega_bubble = gas_state.bubble_omega + vacancy_state.bubble_omega;
  const double omega_gap = (gas_state.bubble_omega - gas_state.matrix_omega)
                           + (vacancy_state.bubble_omega
                              - vacancy_state.matrix_omega);
  double force_local[kDeviceMaxPhases];
  for (std::size_t k = 0; k < count; ++k)
    force_local[k] = @FORCE@;
  result.omega_density = @OMEGA_DENSITY@;
  result.helmholtz_density = @HELMHOLTZ_DENSITY@;
  result.gas = gas_state;
  result.vacancy = vacancy_state;
  if (!Kokkos::isfinite(result.omega_matrix)
      || !Kokkos::isfinite(result.omega_bubble)
      || !Kokkos::isfinite(result.omega_density)
      || !Kokkos::isfinite(result.helmholtz_density))
    return false;
  for (std::size_t k = 0; k < count; ++k)
    if (!Kokkos::isfinite(force_local[k]))
      return false;
  out_result = result;
  for (std::size_t k = 0; k < count; ++k) {
    out_h_eta[k] = h_local[k];
    out_dbarrier_deta[k] = dbarrier_local[k];
    out_eta_force[k] = force_local[k];
  }
  return true;'''


DEVICE_HEADER = r'''// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file cuda_fission_gas_interpolation.h
 * \brief GENERATED device switching, barrier, force and densities; do not edit.
 * \author Tommaso Barani
 *
 * The device companions of `fission_gas_interpolation.h`. Both headers are
 * rendered from the SAME symbolic derivation and carry the same emitted
 * arithmetic; only the failure channel differs: the Host kernel throws,
 * the device kernels return a status and leave every output untouched on
 * refusal (no exception crosses a Kokkos parallel region).
 *
 * The caller owns the per-cell scratch. `eta` must hold `count` entries,
 * the interaction table `count * count`, and `out_h_eta`,
 * `out_dbarrier_deta` and `out_eta_force` at least `count` entries each.
 * `count` above kDeviceMaxPhases is refused before any read, so the
 * bounded scratch of the device function cannot be overrun through it.
 */
#pragma once
#include "fission_gas_interpolation.h"
#include "cuda_fission_gas_thermodynamics.h"
#include <cstddef>
#include <Kokkos_Core.hpp>
#include <Kokkos_MathematicalFunctions.hpp>

namespace alouette::fission_gas::device {
/**
 * \brief The largest order-parameter count the device scratch carries.
 *
 * It mirrors `FissionGas::max_phases`; the gate pins the equality with a
 * static assertion, so a model-cap change that forgets this constant fails
 * to compile rather than truncating a kernel's scratch.
 */
inline constexpr std::size_t kDeviceMaxPhases = 64;

/**
 * \brief Validate the device interaction table before an unchecked kernel call.
 * \param gamma The interaction table, count x count, row major, symmetric
 *        with a zero diagonal.
 * \param count The number of order parameters, in [2, kDeviceMaxPhases].
 * \return True when count is in range and gamma is finite, symmetric, with a
 *         zero diagonal.
 */
KOKKOS_INLINE_FUNCTION bool validate_interaction_table(const double* gamma,
                                                       std::size_t count) {
  if (count < 2 || count > kDeviceMaxPhases)
    return false;
  for (std::size_t i = 0; i < count; ++i) {
    if (!Kokkos::isfinite(gamma[i * count + i]))
      return false;
    if (gamma[i * count + i] != 0.0)
      return false;
    for (std::size_t j = 0; j < i; ++j) {
      if (!Kokkos::isfinite(gamma[i * count + j]))
        return false;
      if (gamma[i * count + j] != gamma[j * count + i])
        return false;
    }
  }
  return true;
}

/**
 * \brief Device switching weight, barrier and their partials without
 *        re-validating a previously checked interaction table.
 *
 * \param eta The order parameters, the bubble at index 0.
 * \param count The number of order parameters, in [2, kDeviceMaxPhases].
 * \param gamma The pre-validated interaction table, count x count, row major,
 *        symmetric with a zero diagonal.
 * \param barrier_coeff The scalar barrier coefficient m [J/m^3].
 * \param out_state Output: the switching and barrier state.
 * \param out_h_eta Output: the partial derivative dh/deta_k, count entries.
 * \param out_dbarrier_deta Output: the partial derivative dB/deta_k, count
 *        entries.
 * \return True on success; false for a non-finite input, an out-of-range
 *         count, Q = 0 or a non-finite result, with every output left untouched.
 */
KOKKOS_INLINE_FUNCTION bool evaluate_interpolation_unchecked(
    const double* eta, std::size_t count, const double* gamma,
    double barrier_coeff, InterpolationState& out_state, double* out_h_eta,
    double* out_dbarrier_deta) {
@INTERPOLATION@
}

/**
 * \brief Device switching weight, barrier and their partials.
 *
 * The same pointwise algebra as the Host `evaluate_interpolation`, with a
 * status instead of exceptions and no output mutation on refusal.
 *
 * \param eta The order parameters, the bubble at index 0.
 * \param count The number of order parameters, in [2, kDeviceMaxPhases].
 * \param gamma The interaction table, count x count, row major, symmetric
 *        with a zero diagonal.
 * \param barrier_coeff The scalar barrier coefficient m [J/m^3].
 * \param out_state Output: the switching and barrier state.
 * \param out_h_eta Output: the partial derivative dh/deta_k, count entries.
 * \param out_dbarrier_deta Output: the partial derivative dB/deta_k, count
 *        entries.
 * \return True on success; false for a non-finite input, an out-of-range
 *         count, a malformed interaction table, Q = 0 or a non-finite
 *         result, with every output left untouched.
 */
KOKKOS_INLINE_FUNCTION bool evaluate_interpolation(
    const double* eta, std::size_t count, const double* gamma,
    double barrier_coeff, InterpolationState& out_state, double* out_h_eta,
    double* out_dbarrier_deta) {
  if (!validate_interaction_table(gamma, count))
    return false;
  return evaluate_interpolation_unchecked(eta, count, gamma, barrier_coeff,
                                          out_state, out_h_eta,
                                          out_dbarrier_deta);
}

/**
 * \brief Device pointwise force and the two energy densities without
 *        re-validating a previously checked interaction table.
 *
 * \param eta The order parameters, the bubble at index 0.
 * \param count The number of order parameters, in [2, kDeviceMaxPhases].
 * \param gamma The pre-validated interaction table, count x count, row major,
 *        symmetric with a zero diagonal.
 * \param barrier_coeff The scalar barrier coefficient m [J/m^3].
 * \param gas The parameters of the gas species.
 * \param vacancy The parameters of the vacancy species.
 * \param c_gas The gas site fraction.
 * \param c_vacancy The vacancy site fraction.
 * \param va The atomic volume [m^3].
 * \param out_result Output: the composite pointwise state.
 * \param out_h_eta Output: the partial derivative dh/deta_k, count entries.
 * \param out_dbarrier_deta Output: the partial derivative dB/deta_k, count
 *        entries.
 * \param out_eta_force Output: the pointwise force, count entries.
 * \return True on success; false for any refusal of the interpolation or
 *         species kernels or a non-finite result, with every output left
 *         untouched.
 */
KOKKOS_INLINE_FUNCTION bool evaluate_composite_unchecked(
    const double* eta, std::size_t count, const double* gamma,
    double barrier_coeff, const SpeciesParameters& gas,
    const SpeciesParameters& vacancy, double c_gas, double c_vacancy,
    double va, CompositeState& out_result, double* out_h_eta,
    double* out_dbarrier_deta, double* out_eta_force) {
@COMPOSITE@
}

/**
 * \brief Device pointwise force and the two energy densities.
 *
 * The same pointwise algebra as the Host `evaluate_composite`: the barrier
 * partial plus the switching derivative times the grand-potential gap, with
 * the phase grand potentials at fixed chemical potential. The species
 * states come from the device `evaluate_species`.
 *
 * \param eta The order parameters, the bubble at index 0.
 * \param count The number of order parameters, in [2, kDeviceMaxPhases].
 * \param gamma The interaction table, count x count, row major, symmetric
 *        with a zero diagonal.
 * \param barrier_coeff The scalar barrier coefficient m [J/m^3].
 * \param gas The parameters of the gas species.
 * \param vacancy The parameters of the vacancy species.
 * \param c_gas The gas site fraction.
 * \param c_vacancy The vacancy site fraction.
 * \param va The atomic volume [m^3].
 * \param out_result Output: the composite pointwise state.
 * \param out_h_eta Output: the partial derivative dh/deta_k, count entries.
 * \param out_dbarrier_deta Output: the partial derivative dB/deta_k, count
 *        entries.
 * \param out_eta_force Output: the pointwise force, count entries.
 * \return True on success; false for any refusal of the interpolation or
 *         species kernels or a non-finite result, with every output left
 *         untouched.
 */
KOKKOS_INLINE_FUNCTION bool evaluate_composite(
    const double* eta, std::size_t count, const double* gamma,
    double barrier_coeff, const SpeciesParameters& gas,
    const SpeciesParameters& vacancy, double c_gas, double c_vacancy,
    double va, CompositeState& out_result, double* out_h_eta,
    double* out_dbarrier_deta, double* out_eta_force) {
  if (!validate_interaction_table(gamma, count))
    return false;
  return evaluate_composite_unchecked(eta, count, gamma, barrier_coeff, gas,
                                      vacancy, c_gas, c_vacancy, va,
                                      out_result, out_h_eta, out_dbarrier_deta,
                                      out_eta_force);
}
}  // namespace alouette::fission_gas::device
'''


def main():
    """Write the generated header to the explicitly requested build location."""
    parser = argparse.ArgumentParser(
        description="Generate the fission-gas switching function, barrier and "
                    "pointwise force.")
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', action='store_true')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generate(device=args.device), encoding='utf-8')


if __name__ == '__main__':
    main()
