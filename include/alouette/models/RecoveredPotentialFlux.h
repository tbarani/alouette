// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file RecoveredPotentialFlux.h
 * \brief Optional model capability: flux from full-stage recovered-potential gradients.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/models/Model.h"

#include <string>

namespace alouette {

/**
 * \brief Optional capability, independent of Model: a flux evaluated from the
 *        FULL stage state and the filtered spectral gradient of a derived
 *        potential recovered from that same state.
 *
 * WHY THIS IS NOT A Model VIRTUAL. Model is implemented by dynamically loaded
 * plugins compiled against this header set; adding a virtual to Model would
 * shift its vtable and break every previously built plugin binary. This
 * separate interface leaves Model's vtable untouched: a model that does not
 * inherit it simply does not provide the capability, and the integrator's
 * dynamic_cast yields nullptr -- the pre-capability behaviour, byte-identical.
 *
 * THE PROBLEM IT SOLVES. A flux built by the chain rule from the BAND-LIMITED
 * state -- `grad mu = muC grad c + mu_h grad h` with every factor sampled from
 * the dealiased copy -- is not the gradient of the potential the state actually
 * carries: filtering `c` and `eta` separately and then applying the nonlinear
 * `mu(c, eta)` relation does not commute, so a raw initial condition at uniform
 * `mu` (equilibrium) recovers a non-uniform band-limited `mu` and drifts.
 * This capability recovers the potential POINTWISE from the full stage state
 * first (through the model's existing derivedField hook, Host and Device), and
 * only then differentiates its spectrum: a state whose full-state potential is
 * uniform recovers a uniform potential field (up to the pointwise kernel's
 * roundoff), whose spectral gradient vanishes instead of drifting.
 *
 * INTEGRATOR CONTRACT (StabilizedSemiImplicit::computeNhat, general model path
 * only; the assembled grouped-density path never consults this capability and
 * the integrator refuses the combination at construction):
 *
 *   * once per stage the full stage state is re-inverted from uhat_ into the
 *     band-limited scratch (the real state u_ can be stale here: ABM corrector
 *     re-entry, hoisted R2C substeps);
 *   * for each opting field the named derived potential is recovered into the
 *     field's own density scratch (already transformed into nhat_), transformed,
 *     2/3-filtered, and its spectral gradient is written into the field's own
 *     raw-gradient slots -- which are therefore NOT computed for opting fields
 *     (the model must not read its own raw gradients on this path);
 *   * recoveredFluxDensity is then called with the full state and that gradient
 *     view; the flux divergence keeps its own per-component 2/3 filter and its
 *     structural k = 0 conservation;
 *   * every non-frozen hasFlux() field of a providing model MUST name a
 *     potential and must declare needs_gradient (the integrator refuses the
 *     configuration at construction otherwise); fields without hasFlux() must
 *     name none;
 *   * recoveredFluxDensity is called on HOST execution only, with Host-resident
 *     fields; on Device execution the integrator routes the flux through the
 *     model's existing device flux hook instead, which must implement the same
 *     recovered semantics and use its RESIDENT interaction table (a host
 *     pointer captured here would be an illegal device access).
 *
 * The public Model::fluxDensity entry is untouched: it keeps its raw-gradient
 * meaning for direct callers (the G7b-style kernel mirrors).
 */
class RecoveredPotentialFlux {
 public:
  /// Polymorphic base of the optional capability.
  virtual ~RecoveredPotentialFlux() = default;

  /**
   * \brief The derived potential whose recovered gradient feeds a field's flux.
   * \param field Index of the field in the fixed field layout.
   * \return The derived-field name (as accepted by Model::derivedField), or an
   *         empty string when the field's flux uses no recovered potential.
   */
  virtual std::string fluxPotentialName(int field) const = 0;

  /**
   * \brief The flux of the opting fields from the full stage state.
   * \param full_state The FULL stage state fields, in the fixed field layout.
   * \param potential_grad Gradient view in the flat `a * dim + c` layout; the
   *        opting fields' slots carry the filtered spectral gradient of their
   *        recovered potential, the other slots are not read.
   * \param J Output: the flux densities in the `a * dim + c` layout; only the
   *        opting fields' slabs are written.
   */
  virtual void recoveredFluxDensity(const ConstFields& full_state,
                                    const ConstFields& potential_grad,
                                    Fields& J) const = 0;
};

}  // namespace alouette
