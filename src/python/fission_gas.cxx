// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file fission_gas.cxx
 * \brief The `alouette.FissionGas` binding: the hand-written coupled
 *        Allen-Cahn / grand-potential fission-gas model.
 * \author Tommaso Barani
 *
 * WHY THIS EXISTS. `FissionGas` is the second HAND-WRITTEN model (after
 * `ThermalPhaseField`): AGENTS.md's rule is that adding a free energy is
 * adding a JSON, and adding a KIND of PDE is a class behind the interface.
 * It is not in the JSON registry, so `alouette.Model(name)` cannot reach it,
 * and the example-15 Python mirror needs it. The constructor is exposed
 * directly, with the parameter struct's fields as keyword arguments.
 *
 * THE FIELD LAYOUT (fixed by the model, non-conserved first):
 *
 *   index 0            eta_b, the bubble order parameter
 *   index 1 .. P-1     the grains
 *   index P            c_g, the gas site fraction (conserved)
 *   index P+1          c_v, the vacancy site fraction (conserved)
 *
 * `phases` is P, the order-parameter count, bubble included. The derived
 * fields are `h` (the bubble switching weight), `mu_g`, `mu_v` (the recovered
 * chemical potentials), `chi_g`, `chi_v` (the susceptibilities) and `rho_g`,
 * `rho_v` (the number densities, c/Va); read them with
 * `Model.derived_field(name, solver)`.
 *
 * THE INTERACTION TABLE is a `phases x phases` list of lists, row-major,
 * symmetric, with a zero diagonal (the model refuses anything else; the
 * refusal surfaces as ValueError). Kim et al.'s Table 1 gives 0.922 for a
 * bubble-grain pair and 1.5 for a grain-grain pair; the default below is the
 * two-phase case. There is deliberately ONE way to pass the table: a second,
 * two-coefficient shorthand would be a second transfer path. The model's
 * refusals catch an asymmetric or wrongly sized table; what they cannot catch
 * is a wrong-but-SYMMETRIC one, which the source's two distinct pair values
 * (0.922 and 1.5) make visible.
 *
 * THE REFERENCE DIFFUSIVITIES default to `None`, which means "follow the
 * physical diffusivity of the same species". The stage-3 design's default is
 * the drag-only split `D_ref = D_s` (no explicit Laplacian ceiling); passing
 * a different number is a numerical experiment, not a material choice, and
 * the None form makes the recommended value the easy one.
 *
 * THE MANUFACTURED SOURCE IS NOT EXPOSED. It is an MMS hook for the C++ gate
 * (`Model::source`), evaluated per cell inside a Kokkos parallel loop; a
 * Python callback cannot cross that boundary, and the gate that needs it runs
 * in C++ (`fission_gas.gates`). The omission is stated rather than hidden.
 *
 * The model's own refusals (`std::invalid_argument`) surface as ValueError;
 * an unknown derived-field name is ValueError from the base binding; a bad
 * field index is IndexError.
 */
#include "alouette/models/FissionGas.h"

#include "bindings.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace alouette {
namespace python {

namespace {

/**
 * \brief Flatten and validate a `phases x phases` interaction table.
 *
 * The model keeps the symmetry and zero-diagonal refusals; this function
 * checks only the SHAPE (a ragged or wrongly sized list is a construction
 * error that would otherwise be read as a wrong table), and flattens
 * row-major, the model's layout.
 *
 * \param interaction The Python-side table.
 * \param phases      The order-parameter count it must match.
 * \return The flat table, `phases * phases` entries.
 * \throws std::invalid_argument If the shape is wrong.
 */
std::vector<double> flatten_interaction(
    const std::vector<std::vector<double>>& interaction, std::size_t phases) {
  if (interaction.size() != phases) {
    throw std::invalid_argument(
        "FissionGas: interaction must be a phases x phases table, got " +
        std::to_string(interaction.size()) + " rows for " +
        std::to_string(phases) + " order parameters");
  }
  std::vector<double> flat;
  flat.reserve(phases * phases);
  for (const auto& row : interaction) {
    if (row.size() != phases) {
      throw std::invalid_argument(
          "FissionGas: interaction must be a phases x phases table, a row "
          "has " + std::to_string(row.size()) + " entries for " +
          std::to_string(phases) + " order parameters");
    }
    flat.insert(flat.end(), row.begin(), row.end());
  }
  return flat;
}

}  // namespace

/**
 * \brief Register the `alouette.FissionGas` class with pybind11.
 * \param m The pybind11 module to register the class on (Model must be
 *          registered first: this class derives from it).
 */
void bind_fission_gas(py::module_& m) {
  // The defaults ARE the factory: `alouette.FissionGas()` must be
  // `FissionGas::kim_parameters(1)`, so the C++ factory gate (G0 in
  // fission_gas.gates, which pins Kim's Table 1) also guards this surface.
  // A hand-typed copy of the constants here is exactly the twin that drifts
  // silently, and no gate can see the drift because the test passes its own
  // values.
  const alouette::FissionGasParams kim =
      alouette::FissionGas::kim_parameters(1);
  std::vector<std::vector<double>> kim_table(
      kim.phases, std::vector<double>(kim.phases));
  for (std::size_t i = 0; i < kim.phases; ++i)
    for (std::size_t j = 0; j < kim.phases; ++j)
      kim_table[i][j] = kim.interaction[i * kim.phases + j];

  py::class_<alouette::FissionGas, alouette::Model>(
      m, "FissionGas",
      "The coupled Allen-Cahn / grand-potential fission-gas model: the "
      "bubble and grain order parameters (non-conserved), then the gas and "
      "vacancy site fractions (conserved). Fields: eta_b, eta_1 .. "
      "eta_{P-1}, c_g, c_v. Derived: h, mu_g, mu_v, chi_g, chi_v, rho_g, "
      "rho_v. Not in the JSON registry (a KIND of PDE, not a free energy), "
      "hence this direct constructor.")
      .def(py::init([](std::size_t phases, double barrier_coeff, double kappa,
                       std::vector<std::vector<double>> interaction,
                       double mobility, double stabilization,
                       double atomic_volume,
                       double gas_curvature_matrix, double gas_curvature_bubble,
                       double gas_equilibrium_matrix, double gas_equilibrium_bubble,
                       double vacancy_curvature_matrix,
                       double vacancy_curvature_bubble,
                       double vacancy_equilibrium_matrix,
                       double vacancy_equilibrium_bubble,
                       double diffusivity_gas, double diffusivity_vacancy,
                       std::optional<double> reference_diffusivity_gas,
                       std::optional<double> reference_diffusivity_vacancy,
                       double production_gas, double production_vacancy) {
             alouette::FissionGasParams p;
             p.phases = phases;
             p.barrier_coeff = barrier_coeff;
             p.kappa = kappa;
             p.interaction = flatten_interaction(interaction, phases);
             p.mobility = mobility;
             p.stabilization = stabilization;
             p.atomic_volume = atomic_volume;
             p.gas = {gas_curvature_matrix, gas_curvature_bubble,
                      gas_equilibrium_matrix, gas_equilibrium_bubble};
             p.vacancy = {vacancy_curvature_matrix, vacancy_curvature_bubble,
                          vacancy_equilibrium_matrix,
                          vacancy_equilibrium_bubble};
             p.diffusivity_gas = diffusivity_gas;
             p.diffusivity_vacancy = diffusivity_vacancy;
             // None means the drag-only split D_ref = D_s, the stage-3
             // design's default; a number is a numerical experiment.
             p.reference_diffusivity_gas =
                 reference_diffusivity_gas.value_or(diffusivity_gas);
             p.reference_diffusivity_vacancy =
                 reference_diffusivity_vacancy.value_or(diffusivity_vacancy);
             p.production_gas = production_gas;
             p.production_vacancy = production_vacancy;
             return std::make_unique<alouette::FissionGas>(p);
           }),
           py::arg("phases") = kim.phases,
           py::arg("barrier_coeff") = kim.barrier_coeff,
           py::arg("kappa") = kim.kappa,
           py::arg("interaction") = kim_table,
           py::arg("mobility") = kim.mobility,
           py::arg("stabilization") = kim.stabilization,
           py::arg("atomic_volume") = kim.atomic_volume,
           py::arg("gas_curvature_matrix") = kim.gas.curvature_matrix,
           py::arg("gas_curvature_bubble") = kim.gas.curvature_bubble,
           py::arg("gas_equilibrium_matrix") = kim.gas.equilibrium_matrix,
           py::arg("gas_equilibrium_bubble") = kim.gas.equilibrium_bubble,
           py::arg("vacancy_curvature_matrix") =
               kim.vacancy.curvature_matrix,
           py::arg("vacancy_curvature_bubble") = kim.vacancy.curvature_bubble,
           py::arg("vacancy_equilibrium_matrix") =
               kim.vacancy.equilibrium_matrix,
           py::arg("vacancy_equilibrium_bubble") =
               kim.vacancy.equilibrium_bubble,
           py::arg("diffusivity_gas") = kim.diffusivity_gas,
           py::arg("diffusivity_vacancy") = kim.diffusivity_vacancy,
           py::arg("reference_diffusivity_gas") = py::none(),
           py::arg("reference_diffusivity_vacancy") = py::none(),
           py::arg("production_gas") = kim.production_gas,
           py::arg("production_vacancy") = kim.production_vacancy,
           "Construct the model. `phases` counts the bubble and the grains; "
           "`interaction` is the phases x phases symmetric, zero-diagonal "
           "table (0.922 bubble-grain, 1.5 grain-grain in the sources). "
           "The defaults ARE `FissionGas.kim_parameters(1)`, so the C++ "
           "factory gate pins them. `reference_diffusivity_* = None` follows "
           "`diffusivity_*` (the drag-only split the design recommends); a "
           "number changes only the implicit/explicit split, not the "
           "continuum. The C++ constructor's refusals surface as ValueError.")
      .def_static(
          "kim_parameters",
          [](std::size_t grains) {
            const alouette::FissionGasParams p =
                alouette::FissionGas::kim_parameters(grains);
            py::dict kwargs;
            kwargs["phases"] = p.phases;
            kwargs["barrier_coeff"] = p.barrier_coeff;
            kwargs["kappa"] = p.kappa;
            py::list table;
            for (std::size_t i = 0; i < p.phases; ++i) {
              py::list row;
              for (std::size_t j = 0; j < p.phases; ++j)
                row.append(p.interaction[i * p.phases + j]);
              table.append(row);
            }
            kwargs["interaction"] = table;
            kwargs["mobility"] = p.mobility;
            kwargs["stabilization"] = p.stabilization;
            kwargs["atomic_volume"] = p.atomic_volume;
            kwargs["gas_curvature_matrix"] = p.gas.curvature_matrix;
            kwargs["gas_curvature_bubble"] = p.gas.curvature_bubble;
            kwargs["gas_equilibrium_matrix"] = p.gas.equilibrium_matrix;
            kwargs["gas_equilibrium_bubble"] = p.gas.equilibrium_bubble;
            kwargs["vacancy_curvature_matrix"] =
                p.vacancy.curvature_matrix;
            kwargs["vacancy_curvature_bubble"] = p.vacancy.curvature_bubble;
            kwargs["vacancy_equilibrium_matrix"] =
                p.vacancy.equilibrium_matrix;
            kwargs["vacancy_equilibrium_bubble"] =
                p.vacancy.equilibrium_bubble;
            kwargs["diffusivity_gas"] = p.diffusivity_gas;
            kwargs["diffusivity_vacancy"] = p.diffusivity_vacancy;
            kwargs["reference_diffusivity_gas"] = py::none();
            kwargs["reference_diffusivity_vacancy"] = py::none();
            kwargs["production_gas"] = p.production_gas;
            kwargs["production_vacancy"] = p.production_vacancy;
            return kwargs;
          },
          py::arg("grains") = 1,
          "Kim et al.'s (2022) Table 1 as constructor keyword arguments: "
          "FissionGas(**FissionGas.kim_parameters(3)) is the same parameter "
          "set the C++ factory returns and the C++ gates pin.");
}

}  // namespace python
}  // namespace alouette
