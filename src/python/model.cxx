// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file model.cxx
 * \brief The `alouette.Model` binding: wraps the generated model registry.
 * \author Tommaso Barani
 *
 * Constructs the generated Model subclass for a declared free-energy
 * name (one per JSON in free_energies/). An unknown name raises
 * `ValueError` listing the available names -- mirroring the CLI
 * refusal (src/cli/main.cxx) so both front-ends fail the same way.
 *
 * The Python surface deliberately does NOT expose the full C++ Model
 * interface. The methods that matter for a driver are:
 *   - name(), n_fields(), n_nonconserved(), n_conserved() for introspection;
 *   - derived_field(name, solver) to recover quantities the model
 *     computes from the evolved fields (e.g. `mu` for a grand-potential
 *     model). The C++ "return false" contract maps to Python `None`
 *     because *asking* is not an error -- the CLI probes `"mu"` and
 *     `"c"` the same way.
 *
 * The implementation overrides (linear_symbol, explicit_rhs, etc.) are
 * NOT exposed. They are model-internal and the only legitimate reason
 * to call them is the integrator, which is the C++ side. The Model
 * interface in Python is a BLACK BOX from the user's perspective; they
 * hand it to a Solver and read derived fields.
 */
#include "alouette/models/Model.h"

#include "bindings.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <string>

namespace py = pybind11;

namespace alouette {
namespace python {

/**
 * \brief Register the `alouette.Model` class with pybind11.
 * \param m The pybind11 module to register the class on.
 */
void bind_model(py::module_& m) {
  py::class_<alouette::Model, std::unique_ptr<alouette::Model>>(
      m, "Model",
      "A free-energy model from the generated registry. Construct with a "
      "name from alouette.model_names(). Hand it to alouette.Solver to "
      "integrate; read derived fields with derived_field(name, solver).")
      .def(py::init([](const std::string& name) -> std::unique_ptr<alouette::Model> {
             // require_init is unnecessary: make_model doesn't touch MPI
             // or Kokkos. The Solver ctor will require init.
             return alouette::python::make_model_or_throw(name);
           }),
           py::arg("name"),
           "Construct a model by its registered name. Raises ValueError "
           "with the list of available names if `name` is unknown.")
      .def("name", &alouette::Model::name,
           "The model's declared name (matched on checkpoint restart).")
      .def("n_fields", &alouette::Model::n_fields,
           "Total field count: n_nonconserved() + n_conserved().")
      .def("n_nonconserved", &alouette::Model::n_nonconserved,
           "Number of leading non-conserved (Allen-Cahn) fields.")
      .def("n_conserved", &alouette::Model::n_conserved,
           "Number of trailing conserved (Cahn-Hilliard) fields.")
      .def(
          "derived_field",
          &alouette::python::derived_field,
          py::arg("name"), py::arg("solver"),
          "Recover a field the model derives from its order parameters "
          "(e.g. 'mu' on a grand-potential model). Returns a numpy array "
          "of shape (Nz, Ny, Nx) on every rank. Raises ValueError when "
          "the model does not provide that name (the C++ 'return false' "
          "contract, mapped to an exception here so Python callers see a "
          "clear error -- the CLI probes the same way but tolerates the "
          "absence because it has a list of names to try).");
}

}  // namespace python
}  // namespace alouette
