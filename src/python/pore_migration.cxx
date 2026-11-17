// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file pore_migration.cxx
 * \brief The `alouette.PoreMigration` binding: the hand-written pore-migration
 *        model and its parameter struct, constructible from Python.
 * \author Tommaso Barani
 */
#include "alouette/models/PoreMigration.h"

#include "bindings.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace alouette {
namespace python {

namespace {

/// A C-contiguous float64 view: pybind11 copies only when the argument is not
/// already contiguous float64, so a numpy array crosses without a copy.
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

/**
 * \brief An array's shape as text, for an error message.
 * \param a The array.
 * \return Text such as "(1, 640, 320)" (a 1-D "(" "n," ")" form included).
 */
std::string shape_text(const Array& a) {
  std::string text = "(";
  for (py::ssize_t d = 0; d < a.ndim(); ++d) {
    if (d > 0) {
      text += ", ";
    }
    text += std::to_string(a.shape(d));
  }
  if (a.ndim() == 1) {
    text += ",";
  }
  text += ")";
  return text;
}

/**
 * \brief Refuse shapes the elementwise thermodynamics maps cannot pair up.
 *
 * The rule the getters' docstrings state: identical shapes, or one side
 * holding a single value (a Python scalar becomes a 0-D array, and a
 * one-element array is the same case) which is broadcast. numpy-style
 * broadcasting would turn `rho_eq(phi_column, T_row)` into a matrix nobody
 * asked for, so it is refused rather than guessed.
 *
 * \param a    The first operand.
 * \param b    The second operand.
 * \param what The getter's name, for the message.
 * \throws std::invalid_argument If neither shapes nor sizes pair up.
 */
void require_pairable(const Array& a, const Array& b, const char* what) {
  if (a.size() == 1 || b.size() == 1) {
    return;
  }
  bool same = a.ndim() == b.ndim();
  for (py::ssize_t d = 0; same && d < a.ndim(); ++d) {
    same = a.shape(d) == b.shape(d);
  }
  if (!same) {
    throw std::invalid_argument(
        std::string(what) + ": shapes " + shape_text(a) + " and " +
        shape_text(b) +
        " differ; pass identical shapes, or a scalar/one-element array on one "
        "side (the only broadcast this map supports)");
  }
}

/**
 * \brief Apply a scalar function elementwise, preserving the input's shape.
 * \tparam Fn The callable type, `double(double)`.
 * \param input The array to map.
 * \param fn The scalar function.
 * \return A new C-contiguous array of the input's shape.
 */
template <typename Fn>
py::array_t<double> map_unary(const Array& input, Fn fn) {
  const std::vector<py::ssize_t> shape(input.shape(),
                                       input.shape() + input.ndim());
  py::array_t<double> out(shape);
  const double* src = input.data();
  double* dst = out.mutable_data();
  for (py::ssize_t n = 0; n < out.size(); ++n) {
    dst[n] = fn(src[n]);
  }
  return out;
}

/**
 * \brief Apply a two-argument scalar function elementwise.
 *
 * The broadcast rule is require_pairable's: identical shapes, or one side a
 * single value. The output takes the shape of the larger operand.
 *
 * \tparam Fn The callable type, `double(double, double)`.
 * \param a  The first operand.
 * \param b  The second operand.
 * \param fn The scalar function.
 * \return A new C-contiguous array with the non-scalar operand's shape.
 */
template <typename Fn>
py::array_t<double> map_binary(const Array& a, const Array& b, Fn fn) {
  const Array& shape_source = (a.size() == 1 && b.size() != 1) ? b : a;
  const std::vector<py::ssize_t> shape(shape_source.shape(),
                                       shape_source.shape() +
                                           shape_source.ndim());
  py::array_t<double> out(shape);
  const double* pa = a.data();
  const double* pb = b.data();
  const bool a_scalar = a.size() == 1;
  const bool b_scalar = b.size() == 1;
  double* dst = out.mutable_data();
  for (py::ssize_t n = 0; n < out.size(); ++n) {
    dst[n] = fn(a_scalar ? pa[0] : pa[n], b_scalar ? pb[0] : pb[n]);
  }
  return out;
}

}  // namespace

/**
 * \brief Register the `alouette.PoreMigration` and
 *        `alouette.PoreMigrationParams` classes with pybind11.
 * \param m The pybind11 module to register the classes on (Model must be
 *          registered first: PoreMigration derives from it).
 */
void bind_pore_migration(py::module_& m) {
  py::class_<alouette::PoreMigrationParams>(
      m, "PoreMigrationParams",
      "The pore-migration model's parameters (a plain value struct). Every "
      "field is writable; pass an instance to PoreMigration. The defaults ARE "
      "PoreMigration.sloth_parameters(), the SLOTH/PoroMigration test1 "
      "coefficient set, so `PoreMigration()` and "
      "`PoreMigration(PoreMigrationParams())` are that run.")
      .def(py::init<>(),
           "Construct the struct with the SLOTH/PoroMigration test1 defaults "
           "(the same set PoreMigration.sloth_parameters() returns).")
      // -- physical constants --------------------------------------------
      .def_readwrite("gas_constant",
                     &alouette::PoreMigrationParams::gas_constant,
                     "Molar gas constant R [J/(mol K)] (SLOTH Physical::R).")
      .def_readwrite("avogadro", &alouette::PoreMigrationParams::avogadro,
                     "Avogadro constant N_A [1/mol] (SLOTH Physical::NA).")
      .def_readwrite("planck", &alouette::PoreMigrationParams::planck,
                     "Planck constant h [J s] (SLOTH Physical::H).")
      .def_readwrite("molar_mass_uo2",
                     &alouette::PoreMigrationParams::molar_mass_uo2,
                     "Molar mass of UO2 [kg/mol] (SLOTH Physical::M_UO2).")
      // -- phase field ----------------------------------------------------
      .def_readwrite("thickness", &alouette::PoreMigrationParams::thickness,
                     "Interface width epsilon [m].")
      .def_readwrite("sigma", &alouette::PoreMigrationParams::sigma,
                     "Interface energy sigma [J/m^2].")
      .def_readwrite("mobility", &alouette::PoreMigrationParams::mobility,
                     "Order-parameter mobility M_phi [m^3/(J s)]: SLOTH's "
                     "-mob 250 divided by T = 2000 K.")
      .def_readwrite("stabilization",
                     &alouette::PoreMigrationParams::stabilization,
                     "Stabilization S of the order parameter's nonlinear "
                     "term.")
      // -- mass transport and thermodynamics ------------------------------
      .def_readwrite("diffusivity_vapor",
                     &alouette::PoreMigrationParams::diffusivity_vapor,
                     "Vapor diffusivity D_v [m^2/s].")
      .def_readwrite("xi", &alouette::PoreMigrationParams::xi,
                     "Diffusivity scaling xi: D_v(phi) = (1 - q(phi)) xi D_v.")
      .def_readwrite("curvature_ratio",
                     &alouette::PoreMigrationParams::curvature_ratio,
                     "Curvature ratio k = a_s/a_v (the solid/vapor "
                     "susceptibility ratio).")
      .def_readwrite("rhos", &alouette::PoreMigrationParams::rhos,
                     "Solid molar concentration rho_s [mol/m^3]; enters ONLY "
                     "the Allen-Cahn phase-change driving force.")
      .def_readwrite("rhos_tilde",
                     &alouette::PoreMigrationParams::rhos_tilde,
                     "The SCALED solid concentration rho_s_tilde [mol/m^3] of "
                     "the concentration law and its latent source (SLOTH's "
                     "-rhos_tilde 5.0e-6, not the physical 3.91e4).")
      .def_readwrite("p0", &alouette::PoreMigrationParams::p0,
                     "Saturation-pressure prefactor p0 [Pa] (SLOTH: "
                     "exp(32.5081)).")
      .def_readwrite("evap_enthalpy",
                     &alouette::PoreMigrationParams::evap_enthalpy,
                     "Evaporation enthalpy DeltaH [J/mol].")
      .def_readwrite("q_order", &alouette::PoreMigrationParams::q_order,
                     "Order of the diffusion interpolation q(phi): 1, 3 or 5 "
                     "(5 means q = p).")
      // -- the thermal block (M-b/M-d) ------------------------------------
      .def_readwrite("temp_ref", &alouette::PoreMigrationParams::temp_ref,
                     "Reference temperature of the SLOTH initial profile [K]. "
                     "The frozen model carries whatever T the caller supplies; "
                     "the evolving model requires a POSITIVE field, because the "
                     "thermodynamics is evaluated on it.")
      .def_readwrite("grad_temp", &alouette::PoreMigrationParams::grad_temp,
                     "Amplitude gradient of the SLOTH initial profile [K/m] (an "
                     "initial-condition parameter, distinct from "
                     "imposed_gradient, which is the mean gradient the "
                     "conduction holds).")
      .def_readwrite("imposed_gradient",
                     &alouette::PoreMigrationParams::imposed_gradient,
                     "Imposed MEAN temperature gradient along y [K/m] held by "
                     "the E form of the conduction. Requires "
                     "evolve_temperature=True; zero (the default) is the free "
                     "periodic problem. With a non-zero value the coupled "
                     "(affine) mode needs set_geometry, which is C++/CLI-only "
                     "for now, so from Python a non-zero value is only usable "
                     "in the conduction configuration (mobility=0 and "
                     "diffusivity_vapor=0). Field 1 is then T_periodic and "
                     "the physical temperature is Theta = T_periodic - "
                     "imposed_gradient*(y - ly/2).")
      .def_readwrite("kappa_s", &alouette::PoreMigrationParams::kappa_s,
                     "Solid thermal conductivity [W/(m K)].")
      .def_readwrite("kappa_g", &alouette::PoreMigrationParams::kappa_g,
                     "Gas thermal conductivity [W/(m K)].")
      .def_readwrite("cp_s", &alouette::PoreMigrationParams::cp_s,
                     "Solid volumetric heat capacity [J/(m^3 K)].")
      .def_readwrite("cp_g", &alouette::PoreMigrationParams::cp_g,
                     "Gas volumetric heat capacity [J/(m^3 K)].")
      // -- the M-d switch and the numerical references ---------------------
      .def_readwrite(
          "evolve_temperature",
          &alouette::PoreMigrationParams::evolve_temperature,
          "Whether to evolve the temperature (the M-d conduction equation). "
          "False (the default) freezes T at its initial profile and leaves "
          "every density bit-identical to the frozen model; True enables "
          "c(phi) d_t T = div(k(phi)(grad T + E)) + S_lat. REFUSED "
          "combinations are only the ones involving a non-zero "
          "imposed_gradient (see that field).")
      .def_readwrite("reference_diffusivity_rho",
                     &alouette::PoreMigrationParams::reference_diffusivity_rho,
                     "Reference diffusivity D_ref of the conserved "
                     "concentration. A NEGATIVE value means 0.5 xi D_v (the "
                     "midpoint reference split); zero disables the implicit "
                     "reference half.")
      .def_readwrite("reference_diffusivity_T",
                     &alouette::PoreMigrationParams::reference_diffusivity_T,
                     "Reference diffusivity A_T of the temperature equation. A "
                     "NEGATIVE value means the midpoint "
                     "0.5 (kappa_s xi/cp_s + kappa_g xi/cp_g); zero is fully "
                     "explicit; a positive override below a_max/2 loses the "
                      "homogeneous stability guarantee.")
      .def_readwrite("evolve_potential",
                      &alouette::PoreMigrationParams::evolve_potential,
                      "Evolve field 2 as psi rather than rho. 2D frozen periodic "
                      "T, q_order=5 only; rho is then a derived field. Uses a distinct "
                      "checkpoint model name. Default False preserves rho.");

  py::class_<alouette::PoreMigration, alouette::Model>(
      m, "PoreMigration",
      "Pore migration in UO2 under a periodic temperature gradient. Fields: "
      "phi (order parameter, 1 = solid, 0 = gas), T (frozen by default, "
      "conduction when evolve_temperature is on), rho (conserved molar "
      "concentration). Derived: psi, mu, T, rho_eq, chi, M_psi (through "
      "Model.derived_field / OutputSeries.add_derived). Not in the JSON "
      "registry (a KIND of PDE, not a free energy), hence this direct "
       "constructor. With params.evolve_potential=True the layout is phi/T/psi "
       "and rho is reconstructed by derived_field('rho', solver).")
      .def(py::init([](const alouette::PoreMigrationParams& params) {
             return std::make_unique<alouette::PoreMigration>(params);
           }),
           py::arg("params") = alouette::PoreMigrationParams{},
           "Construct the model. The constructor validates the set: a "
           "non-positive R, N_A, h, M_UO2, epsilon, k, rho_s, rho_s_tilde or "
           "p0, a negative sigma, M_phi, D_v or xi, a non-finite S, DeltaH, "
           "gradT, imposed_gradient or reference_diffusivity_T, or a q_order "
           "outside 1/3/5 all raise ValueError. evolve_temperature=True is "
           "supported (the M-d conduction equation); a NON-ZERO "
           "imposed_gradient is refused unless it is the pure conduction "
           "problem (evolve_temperature=True with mobility=0 and "
           "diffusivity_vapor=0).")
      .def_static(
          "sloth_parameters",
          []() { return alouette::PoreMigration::sloth_parameters(); },
          "The SLOTH/PoroMigration test1 coefficient set (SI), which is also "
          "the parameter struct's defaults.")
      .def_static("nondim_parameters",
                  []() { return alouette::PoreMigration::nondim_parameters(); },
                  "An O(1) coefficient set that makes the thermodynamics "
                  "testable (the set the kernel-vs-callable gates run in).")
      .def("params",
           [](const alouette::PoreMigration& self) { return self.params(); },
           "The parameters the model was built with (a copy, so mutating it "
           "does not touch the model).")
      // -- the model's own thermodynamics, callable -----------------------
      .def("a_vap", &alouette::PoreMigration::a_vap, py::arg("T"),
           "Vapor free-energy curvature R*T/rho_vap_eq(T); used for the native test6 mobility.")
      .def("rho_eq",
           [](const alouette::PoreMigration& self, double phi, double T) {
             return self.rho_eq(phi, T);
           },
           py::arg("phi"), py::arg("T"),
           "Equilibrium concentration rho_eq = p rhos_tilde + (1-p) "
           "rho_vap_eq(T) [mol/m^3]; scalar form.")
      .def("rho_eq",
           [](const alouette::PoreMigration& self, const Array& phi,
              const Array& T) {
             require_pairable(phi, T, "PoreMigration.rho_eq");
             return map_binary(phi, T, [&self](double phi_value,
                                              double temperature) {
               return self.rho_eq(phi_value, temperature);
             });
           },
           py::arg("phi"), py::arg("T"),
           "Array form of rho_eq: elementwise over identical shapes, or with "
           "a scalar/one-element array on one side. Returns a new array of "
           "the same shape.")
      .def("psi_eq",
           [](const alouette::PoreMigration& self, double T) {
             return self.psi_eq(T);
           },
           py::arg("T"),
           "Equilibrium potential psi_eq(T) = mu_eq/T [J/(mol K)]; scalar "
           "form.")
      .def("psi_eq",
           [](const alouette::PoreMigration& self, const Array& T) {
             return map_unary(T, [&self](double t) { return self.psi_eq(t); });
           },
           py::arg("T"),
           "Array form of psi_eq: elementwise, returning an array of the same "
           "shape.")
      .def("dpsi_eq_dT",
           [](const alouette::PoreMigration& self, double T) {
             return self.dpsi_eq_dT(T);
           },
           py::arg("T"),
           "d psi_eq/dT = DeltaH/T^2 - 2.5 R/T [J/(mol K^2)]; scalar. The "
           "example's v* evaluates it at the reference temperature.")
      .def("potential_mobility",
           [](const alouette::PoreMigration& self, double phi, double T) {
             return self.potential_mobility(phi, T);
           },
           py::arg("phi"), py::arg("T"),
           "Potential mobility M_psi = (1 - q(phi)) xi D_v rho_vap_eq(T)/R "
           "[mol^2/(J m s)]; scalar. The example's v* evaluates it at the "
           "gas-side state (phi = 0).");
}

}  // namespace python
}  // namespace alouette
