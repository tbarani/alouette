// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file thermal.cxx
 * \brief The `alouette.ThermalPhaseField` binding: the hand-written coupled
 *        thermal / phase-field model, constructible from Python.
 * \author Tommaso Barani
 *
 * WHY THIS EXISTS. `ThermalPhaseField` is the project's one HAND-WRITTEN
 * model (AGENTS.md: adding a free energy is a JSON; adding a KIND of PDE
 * is a class behind the interface). It is not in the JSON registry, so
 * `alouette.Model(name)` cannot reach it -- which also means the CLI
 * cannot run it. The example-04 Python mirror needs it, so this binding
 * exposes the constructor directly with the parameter struct's fields as
 * keyword arguments (defaults = the C++ struct's defaults).
 *
 * The model surface is the same as every other model: it derives from
 * `Model`, so `name()`, `n_fields()`, `derived_field(name, solver)` and
 * the Solver integration all work through the base-class bindings. Its
 * derived fields are `"T"` (the recovered temperature) and `"alpha"`
 * (the conductivity actually in force).
 *
 * `lyapunov()` on this model returns `int [W g(phi) + (kappa/2)|grad phi|^2]`,
 * which is NOT the system's Lyapunov functional (the temperature equation
 * is a diffusion, not a gradient flow) -- see the model's header. Scripts
 * showing it should say so; nothing here changes that.
 */
#include "alouette/models/ThermalPhaseField.h"

#include "bindings.h"

#include <pybind11/pybind11.h>

#include <memory>

namespace py = pybind11;

namespace alouette {
namespace python {

/**
 * \brief Register the `alouette.ThermalPhaseField` class with pybind11.
 * \param m The pybind11 module to register the class on (Model must be
 *          registered first: this class derives from it).
 */
void bind_thermal_phase_field(py::module_& m) {
  py::class_<alouette::ThermalPhaseField, alouette::Model>(
      m, "ThermalPhaseField",
      "The coupled thermal / phase-field model, fields (phi, H). The "
      "temperature is NOT a field: recover it with "
      "derived_field('T', solver); the conductivity in force with "
      "derived_field('alpha', solver). Not in the JSON registry (it is "
      "the one hand-written model), hence this direct constructor.")
      .def(py::init([](double alpha_alpha, double alpha_beta, double latent,
                       double melting, double cp, double W, double kappa,
                       double L_phi, double stabilization) {
             alouette::ThermalPhaseFieldParams p;
             p.alpha_alpha = alpha_alpha;
             p.alpha_beta = alpha_beta;
             p.latent = latent;
             p.melting = melting;
             p.cp = cp;
             p.W = W;
             p.kappa = kappa;
             p.L_phi = L_phi;
             p.stabilization = stabilization;
             return std::make_unique<alouette::ThermalPhaseField>(p);
           }),
           py::arg("alpha_alpha") = 1.0, py::arg("alpha_beta") = 1.0,
           py::arg("latent") = 0.0, py::arg("melting") = 1.0,
           py::arg("cp") = 1.0, py::arg("W") = 1.0, py::arg("kappa") = 0.02,
           py::arg("L_phi") = 1.0, py::arg("stabilization") = 0.0,
           "Construct the model. Defaults match the C++ parameter struct. "
           "The C++ constructor's refusals (negative diffusivity, bad "
           "kappa/L_phi/cp/melting) surface as ValueError.");
}

}  // namespace python
}  // namespace alouette
