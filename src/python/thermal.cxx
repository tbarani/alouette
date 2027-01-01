// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file thermal.cxx
 * \brief The `alouette.ThermalPhaseField` binding: the hand-written coupled
 *        thermal / phase-field model, constructible from Python.
 * \author Tommaso Barani
 */
#include "alouette/models/ThermalPhaseField.h"

#include "python/bindings.h"

#include <pybind11/pybind11.h>

#include <memory>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace alouette {
namespace python {

namespace {

alouette::ThermalInterpolation parseInterpolation(const std::string& name) {
  if (name == "cubic") return alouette::ThermalInterpolation::Cubic;
  if (name == "quintic") return alouette::ThermalInterpolation::Quintic;
  throw std::invalid_argument(
      "ThermalPhaseField: interpolation must be 'cubic' or 'quintic'");
}

}  // namespace

/**
 * \brief Register the `alouette.ThermalPhaseField` class with pybind11.
 * \param m The pybind11 module to register the class on (Model must be
 *          registered first: this class derives from it).
 */
void bindThermalPhaseField(py::module_& m) {
  py::class_<alouette::ThermalPhaseField, alouette::Model>(
      m, "ThermalPhaseField",
      "The coupled thermal / phase-field model, fields (phi, H). The "
      "temperature is NOT a field: recover it with "
      "derivedField('T', state, ['phi', 'H']) (or derivedField('T', solver)); "
      "the conductivity in force with derivedField('alpha', state, "
      "['phi', 'H']) (or derivedField('alpha', solver)). Not in the JSON "
      "registry (it is the one hand-written model), hence this direct "
      "constructor.")
      .def(py::init([](double alpha_alpha, double alpha_beta, double latent,
                       double melting, double cp, double W, double kappa,
                       double L_phi, double stabilization,
                       const std::string& interpolation) {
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
             p.interpolation = parseInterpolation(interpolation);
             return std::make_unique<alouette::ThermalPhaseField>(p);
           }),
           py::arg("alpha_alpha") = 1.0, py::arg("alpha_beta") = 1.0,
           py::arg("latent") = 0.0, py::arg("melting") = 1.0,
           py::arg("cp") = 1.0, py::arg("W") = 1.0, py::arg("kappa") = 0.02,
           py::arg("L_phi") = 1.0, py::arg("stabilization") = 0.0,
           py::arg("interpolation") = std::string("cubic"),
           "Construct the model. Defaults match the C++ parameter struct. "
           "`interpolation` selects 'cubic' (default) or 'quintic'. "
           "The C++ constructor's refusals surface as ValueError.")
      .def("interfaceWidth", &alouette::ThermalPhaseField::interfaceWidth,
           "Diffuse-interface width eps = sqrt(2 * kappa / W).")
      .def("effectiveKineticCoeff",
           &alouette::ThermalPhaseField::effectiveKineticCoeff,
           "Effective thin-interface kinetic coefficient beta_eff.")
      .def_static(
          "thinInterfaceConstant",
          [](double alpha_ratio, const std::string& interpolation) {
            return alouette::ThermalPhaseField::thinInterfaceConstant(
                alpha_ratio, parseInterpolation(interpolation));
          },
          py::arg("alpha_ratio"),
          py::arg("interpolation") = std::string("cubic"),
          "Dimensionless thin-interface constant |C_TI(alpha_alpha/alpha_beta)|.")
      .def_static(
          "thinInterfaceMobility",
          [](double alpha_alpha, double alpha_beta, double latent,
             double melting, double cp, double W, double kappa,
             const std::string& interpolation) {
            alouette::ThermalPhaseFieldParams p;
            p.alpha_alpha = alpha_alpha;
            p.alpha_beta = alpha_beta;
            p.latent = latent;
            p.melting = melting;
            p.cp = cp;
            p.W = W;
            p.kappa = kappa;
            p.interpolation = parseInterpolation(interpolation);
            return alouette::ThermalPhaseField::thinInterfaceMobility(p);
          },
          py::arg("alpha_alpha"), py::arg("alpha_beta"), py::arg("latent"),
          py::arg("melting") = 1.0, py::arg("cp") = 1.0, py::arg("W") = 1.0,
          py::arg("kappa") = 0.02,
          py::arg("interpolation") = std::string("cubic"),
          "Calibrated thin-interface mobility L_phi* cancelling first-order "
          "kinetic undercooling.");
}

}  // namespace python
}  // namespace alouette
