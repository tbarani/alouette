// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file model.cxx
 * \brief The `alouette.Model` binding: wraps the generated model registry.
 * \author Tommaso Barani
 */
#include "alouette/models/Model.h"
#include "alouette/core/BuildInfo.h"
#include "alouette/models/PhysicsIdentity.h"

#include "python/bindings.h"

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
void bindModel(py::module_& m) {
  m.def("buildInfo", []() {
    return py::module_::import("json").attr("loads")(alouette::buildInfoJson());
  }, "Embedded build-time provenance; needs no runtime initialization and is not a binary digest.");
  py::class_<alouette::Model, std::unique_ptr<alouette::Model>>(
      m, "Model",
      "A free-energy model from the generated registry. Construct with a "
      "name from alouette.modelNames(). Hand it to a "
      "SpectralEvolutionProblem or Solver to integrate; read derived fields "
      "with derivedField(name, state, fields=..., previous=False) or "
      "derivedField(name, solver).")
      .def(py::init([](const std::string& name, const py::object& declaration)
                       -> std::unique_ptr<alouette::Model> {
             // requireInit is unnecessary: makeModel doesn't touch MPI
             // or Kokkos. The Solver ctor will require init.
             auto model = alouette::python::makeModelOrThrow(name);
             if (!declaration.is_none()) {
               const std::string text = py::isinstance<py::str>(declaration)
                   ? declaration.cast<std::string>()
                   : py::module_::import("json").attr("dumps")(declaration)
                         .cast<std::string>();
               alouette::validatePhysicsDefinition(*model, text);
             }
             return model;
           }),
           py::arg("name"), py::arg("declaration") = py::none(),
           "Construct a model by its registered name. Raises ValueError "
           "if the name is unknown or optional declaration (dict or JSON text) "
           "differs from compiled physics. Name-only construction selects "
           "compiled coefficients; it does not read a declaration file.")
      .def("physicsDefinition", [](const alouette::Model& model) {
             const auto definition = model.physicsDefinition();
             return definition.empty() ? std::string{} :
                 alouette::canonicalPhysicsDefinition(definition);
           }, "Canonical compiled declaration JSON; empty when unavailable.")
      .def("physicsFingerprint", [](const alouette::Model& model) {
             return alouette::physicsFingerprint(model.physicsDefinition());
           }, "Versioned diagnostic fingerprint; empty when unavailable.")
      .def("name", &alouette::Model::name,
           "The model's declared name (matched on checkpoint restart).")
      .def("nFields", &alouette::Model::nFields,
           "Total field count: nNonconserved() + nConserved().")
      .def("nNonconserved", &alouette::Model::nNonconserved,
           "Number of leading non-conserved (Allen-Cahn) fields.")
      .def("nConserved", &alouette::Model::nConserved,
           "Number of trailing conserved (Cahn-Hilliard) fields.")
      .def(
          "derivedField",
          &alouette::python::derivedField,
          py::arg("name"), py::arg("solver"),
          "Recover a field the model derives from its order parameters "
          "(e.g. 'mu' on a grand-potential model) from a legacy Solver. "
          "Prefer derivedField(name, state, fields=..., previous=False) on a "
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
