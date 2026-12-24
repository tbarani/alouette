// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file model.cxx
 * \brief The `alouette.Model` binding: wraps the generated model registry.
 * \author Tommaso Barani
 */
#include "alouette/models/Model.h"
#include "alouette/core/BuildInfo.h"
#include "alouette/models/PhysicsIdentity.h"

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
  m.def("build_info", []() {
    return py::module_::import("json").attr("loads")(alouette::build_info_json());
  }, "Embedded build-time provenance; needs no runtime initialization and is not a binary digest.");
  py::class_<alouette::Model, std::unique_ptr<alouette::Model>>(
      m, "Model",
      "A free-energy model from the generated registry. Construct with a "
      "name from alouette.model_names(). Hand it to a "
      "SpectralEvolutionProblem or Solver to integrate; read derived fields "
      "with derived_field(name, state, fields=..., previous=False) or "
      "derived_field(name, solver).")
      .def(py::init([](const std::string& name, const py::object& declaration)
                       -> std::unique_ptr<alouette::Model> {
             // require_init is unnecessary: make_model doesn't touch MPI
             // or Kokkos. The Solver ctor will require init.
             auto model = alouette::python::make_model_or_throw(name);
             if (!declaration.is_none()) {
               const std::string text = py::isinstance<py::str>(declaration)
                   ? declaration.cast<std::string>()
                   : py::module_::import("json").attr("dumps")(declaration)
                         .cast<std::string>();
               alouette::validate_physics_definition(*model, text);
             }
             return model;
           }),
           py::arg("name"), py::arg("declaration") = py::none(),
           "Construct a model by its registered name. Raises ValueError "
           "if the name is unknown or optional declaration (dict or JSON text) "
           "differs from compiled physics. Name-only construction selects "
           "compiled coefficients; it does not read a declaration file.")
      .def("physics_definition", [](const alouette::Model& model) {
             const auto definition = model.physics_definition();
             return definition.empty() ? std::string{} :
                 alouette::canonical_physics_definition(definition);
           }, "Canonical compiled declaration JSON; empty when unavailable.")
      .def("physics_fingerprint", [](const alouette::Model& model) {
             return alouette::physics_fingerprint(model.physics_definition());
           }, "Versioned diagnostic fingerprint; empty when unavailable.")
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
          "(e.g. 'mu' on a grand-potential model) from a legacy Solver. "
          "Prefer derived_field(name, state, fields=..., previous=False) on a "
          "FieldState. Returns a numpy array of shape (Nz, Ny, Nx) on every "
          "rank. Raises ValueError when the model does not provide that name "
          "(the C++ 'return false' contract, mapped to an exception here so "
          "Python callers see a clear error -- the CLI probes the same way "
          "but tolerates the absence because it has a list of names to try), "
          "or when the model's field count differs from the solver's (before "
          "any field is indexed).");
}

}  // namespace python
}  // namespace alouette
