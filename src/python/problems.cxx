// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file problems.cxx
 * \brief Python bindings for the composable multiphysics problems API.
 * \author Tommaso Barani
 */
#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Coefficient.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/ScalarExpr.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "alouette/models/Model.h"
#include "alouette/physics/PhysicsPlugin.h"
#include "alouette/problems/BoundaryAssembly.h"
#include "alouette/problems/BoundaryCondition.h"
#include "alouette/problems/BoundaryEvolutionProblem.h"
#include "alouette/problems/Coupling.h"
#include "alouette/problems/HomogenizationProblem.h"
#include "alouette/problems/PostProcessing.h"
#include "alouette/problems/Problem.h"
#include "alouette/problems/SpectralEvolutionProblem.h"
#include "alouette/problems/SteadyConductionProblem.h"

#include "python/bindings.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstddef>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace alouette {
namespace python {

namespace {

/// \cond INTERNAL
alouette::ExecutionKind parseProblemDevice(const std::string& device,
                                             const char* caller) {
  if (device.empty() || device == "host") {
    return alouette::ExecutionKind::Host;
  }
  if (device == "device" || device == "cuda") {
#ifdef ALOUETTE_HAVE_GPU
    return alouette::ExecutionKind::Device;
#else
    throw std::invalid_argument(
        std::string(caller) + ": device='" + device +
        "' requires a build with ALOUETTE_WITH_GPU=ON");
#endif
  }
  throw std::invalid_argument(std::string(caller) + ": unknown device '" +
                              device + "' (expected 'host', 'device', or 'cuda')");
}

template <typename T>
std::shared_ptr<T> makeLiveShared(T* raw) {
  liveObjectInc();
  return std::shared_ptr<T>(raw, [](T* ptr) {
    delete ptr;
    liveObjectDec();
  });
}

class ForwardingPostProcessing final : public alouette::PostProcessing {
 public:
  explicit ForwardingPostProcessing(
      std::shared_ptr<alouette::PostProcessing> inner)
      : inner_(std::move(inner)) {
    if (!inner_) {
      throw std::invalid_argument("addPostProcessing: pp must not be null");
    }
  }

  std::string name() const override { return inner_->name(); }

  void execute(const alouette::FieldState& state, double t, double dt,
               const alouette::Parameters& metrics) override {
    inner_->execute(state, t, dt, metrics);
  }

 private:
  std::shared_ptr<alouette::PostProcessing> inner_;
};

class PyFieldState {
 public:
  PyFieldState(const alouette::SpectralGrid& grid, const std::string& device,
               int local_nx, int local_ny, int local_nz, int ox0, int oy0,
               int oz0)
      : execution_(parseProblemDevice(device, "FieldState")) {
    if (execution_ == alouette::ExecutionKind::Device) {
      requireInit("FieldState");
    }
    state_ = std::make_unique<alouette::FieldState>(
        grid, execution_, local_nx, local_ny, local_nz, ox0, oy0, oz0);
    liveObjectInc();
  }

  PyFieldState(const alouette::core::BoundaryGrid& grid,
               const std::string& device)
      : execution_(parseProblemDevice(device, "FieldState")) {
    if (execution_ == alouette::ExecutionKind::Device) {
      requireInit("FieldState");
    }
    state_ = std::make_unique<alouette::FieldState>(grid, execution_);
    liveObjectInc();
  }

  ~PyFieldState() { liveObjectDec(); }

  PyFieldState(const PyFieldState&) = delete;
  PyFieldState& operator=(const PyFieldState&) = delete;
  PyFieldState(PyFieldState&&) = delete;
  PyFieldState& operator=(PyFieldState&&) = delete;

  alouette::FieldState& state() { return *state_; }
  const alouette::FieldState& state() const { return *state_; }

  std::string execution() const {
    return execution_ == alouette::ExecutionKind::Device ? "device" : "host";
  }

  std::array<int, 3> localShape() const { return state_->localShape(); }

  std::array<int, 3> localOrigin() const {
    const auto& g = state_->geometry();
    return {g.ox0, g.oy0, g.oz0};
  }

  static std::unique_ptr<PyFieldState> periodic(
      const alouette::SpectralGrid& grid, const std::string& fft,
      const std::string& device, py::object comm) {
    requireInit("FieldState.periodic");
    alouette::FftKind fft_kind = alouette::FftKind::R2C;
    if (fft == "r2c" || fft.empty()) {
      fft_kind = alouette::FftKind::R2C;
    } else if (fft == "c2c") {
      fft_kind = alouette::FftKind::C2C;
    } else {
      throw std::invalid_argument(
          "FieldState.periodic: unknown fft '" + fft +
          "' (expected 'r2c' or 'c2c')");
    }
    void* opaque = extractMpiComm(comm, "FieldState.periodic");
    if (opaque == nullptr) {
      opaque = alouette::Runtime::mpiComm();
    }
    const auto backend =
        alouette::makeHeffteBackend(fft_kind, grid.Nx, grid.Ny, grid.Nz,
                                      opaque);
    const auto lo = backend->inboxLow();
    const auto hi = backend->inboxHigh();
    return std::make_unique<PyFieldState>(
        grid, device, hi[0] - lo[0] + 1, hi[1] - lo[1] + 1,
        hi[2] - lo[2] + 1, lo[0], lo[1], lo[2]);
  }

  void setFieldGlobal(
      const std::string& name,
      py::array_t<double, py::array::c_style | py::array::forcecast> values,
      bool previous) {
    if (values.ndim() != 3) {
      throw std::invalid_argument(
          "FieldState.setFieldGlobal: expected a 3-D array shaped (Nz, Ny, Nx), got " +
          std::to_string(values.ndim()) + "-D");
    }
    const auto& g = state_->geometry();
    const std::array<py::ssize_t, 3> want = {g.nz, g.ny, g.nx};
    const std::array<py::ssize_t, 3> got = {values.shape(0), values.shape(1),
                                            values.shape(2)};
    if (got != want) {
      throw std::invalid_argument(
          "FieldState.setFieldGlobal: expected global shape (" +
          std::to_string(want[0]) + ", " + std::to_string(want[1]) + ", " +
          std::to_string(want[2]) + ") but got (" + std::to_string(got[0]) +
          ", " + std::to_string(got[1]) + ", " + std::to_string(got[2]) + ")");
    }
    alouette::Field<double>& f =
        previous ? state_->previous(name) : state_->current(name);
    const auto [lnx, lny, lnz] = f.shape3();
    const auto* src = values.data();
    const std::size_t stride_y = static_cast<std::size_t>(want[2]);
    const std::size_t stride_z =
        static_cast<std::size_t>(want[1]) * stride_y;
    auto copy_slab = [&](double* dst) {
      for (int k = 0; k < lnz; ++k) {
        const std::size_t gz = static_cast<std::size_t>(g.oz0 + k);
        for (int j = 0; j < lny; ++j) {
          const std::size_t gy = static_cast<std::size_t>(g.oy0 + j);
          const double* row_src =
              src + gz * stride_z + gy * stride_y + static_cast<std::size_t>(g.ox0);
          double* row_dst =
              dst + (static_cast<std::size_t>(k) * static_cast<std::size_t>(lny) +
                     static_cast<std::size_t>(j)) *
                        static_cast<std::size_t>(lnx);
          std::memcpy(row_dst, row_src,
                      static_cast<std::size_t>(lnx) * sizeof(double));
        }
      }
    };
    if (f.residency() == alouette::FieldResidency::Device) {
      auto edit = f.overwriteHost();
      copy_slab(edit.values().data());
      edit.commit();
    } else {
      copy_slab(f.hostData());
    }
  }

  void addField(const std::string& name, bool with_history) {
    state_->addField(name, with_history);
  }

  bool hasField(const std::string& name) const {
    return state_->hasField(name);
  }

  bool hasHistory(const std::string& name) const {
    return state_->hasHistory(name);
  }

  std::vector<std::string> fieldNames() const { return state_->fieldNames(); }

  void setFieldLocal(
      const std::string& name,
      py::array_t<double, py::array::c_style | py::array::forcecast> values,
      bool previous) {
    if (values.ndim() != 3) {
      throw std::invalid_argument(
          "FieldState.setFieldLocal: expected a 3-D array shaped (Nz, Ny, Nx), got " +
          std::to_string(values.ndim()) + "-D");
    }
    alouette::Field<double>& f =
        previous ? state_->previous(name) : state_->current(name);
    const std::array<int, 3> s = f.shape3();
    const std::array<py::ssize_t, 3> want = {s[2], s[1], s[0]};
    const std::array<py::ssize_t, 3> got = {values.shape(0), values.shape(1),
                                            values.shape(2)};
    if (got != want) {
      throw std::invalid_argument(
          "FieldState.setFieldLocal: expected local shape (" +
          std::to_string(want[0]) + ", " + std::to_string(want[1]) + ", " +
          std::to_string(want[2]) + ") but got (" + std::to_string(got[0]) +
          ", " + std::to_string(got[1]) + ", " + std::to_string(got[2]) + ")");
    }
    if (f.residency() == alouette::FieldResidency::Device) {
      auto edit = f.overwriteHost();
      std::memcpy(edit.values().data(), values.data(),
                  static_cast<std::size_t>(values.size()) * sizeof(double));
      edit.commit();
    } else {
      std::memcpy(f.hostData(), values.data(),
                  static_cast<std::size_t>(values.size()) * sizeof(double));
    }
  }

  py::array_t<double> fieldSnapshot(const std::string& name,
                                     bool previous) const {
    const alouette::Field<double>& f =
        previous ? state_->previous(name) : state_->current(name);
    const std::array<int, 3> s = f.shape3();
    py::array_t<double> out({s[2], s[1], s[0]});
    if (f.residency() == alouette::FieldResidency::Device) {
      auto lease = f.readHost();
      std::memcpy(out.mutable_data(), lease.values().data(),
                  static_cast<std::size_t>(out.size()) * sizeof(double));
    } else {
      std::memcpy(out.mutable_data(), f.hostData(),
                  static_cast<std::size_t>(out.size()) * sizeof(double));
    }
    return out;
  }

  void initializeField(const std::string& name,
                        const alouette::Coefficient& coeff, double t) {
    py::gil_scoped_release release;
    state_->initializeField(name, coeff, t);
  }

  void project(const std::string& name, const alouette::Coefficient& coeff,
               double t) {
    py::gil_scoped_release release;
    state_->project(name, coeff, t);
  }

  void copyCurrentToPrevious(const std::string& name) {
    alouette::Field<double>& prev = state_->previous(name);
    const alouette::Field<double>& curr = state_->current(name);
    py::gil_scoped_release release;
    prev.copyFrom(curr);
  }

  void update() {
    py::gil_scoped_release release;
    state_->update();
  }

  void revert() {
    py::gil_scoped_release release;
    state_->revert();
  }

  void checkFinite(py::object comm) const {
    requireInit("FieldState.checkFinite");
    void* opaque = extractMpiComm(comm, "FieldState.checkFinite");
    if (opaque == nullptr) {
      opaque = alouette::Runtime::mpiComm();
    }
    py::gil_scoped_release release;
    state_->checkFinite(opaque);
  }

 private:
  alouette::ExecutionKind execution_{alouette::ExecutionKind::Host};
  std::unique_ptr<alouette::FieldState> state_;
};

py::array_t<double> effectiveTensorNumpy(
    const alouette::HomogenizationProblem& prob) {
  const auto& vals = prob.lastEffectiveTensor();
  if (vals.empty()) {
    return py::array_t<double>(std::vector<py::ssize_t>{0});
  }
  if (vals.size() == 9) {
    py::array_t<double> out({3, 3});
    std::memcpy(out.mutable_data(), vals.data(), 9 * sizeof(double));
    return out;
  }
  if (vals.size() == 36) {
    py::array_t<double> out({6, 6});
    std::memcpy(out.mutable_data(), vals.data(), 36 * sizeof(double));
    return out;
  }
  py::array_t<double> out(
      std::vector<py::ssize_t>{static_cast<py::ssize_t>(vals.size())});
  std::memcpy(out.mutable_data(), vals.data(), vals.size() * sizeof(double));
  return out;
}

py::array_t<double> derivedFieldFromState(
    const alouette::Model& model, const std::string& name,
    const PyFieldState& py_state,
    std::optional<std::vector<std::string>> fields, bool previous) {
  const alouette::FieldState& fs = py_state.state();
  const int nf = model.nFields();
  if (nf <= 0) {
    throw std::invalid_argument("Model.derivedField: model '" + model.name() +
                                "' declares no fields");
  }

  std::vector<std::string> resolved;
  if (fields.has_value()) {
    if (static_cast<int>(fields->size()) != nf) {
      throw std::invalid_argument(
          "Model.derivedField: model '" + model.name() + "' declares " +
          std::to_string(nf) + " field(s) but fields lists " +
          std::to_string(fields->size()) + " field(s)");
    }
    resolved = std::move(*fields);
  } else {
    bool all_default_present = true;
    std::vector<std::string> default_names;
    default_names.reserve(static_cast<std::size_t>(nf));
    for (int a = 0; a < nf; ++a) {
      std::string dname = model.fieldName(a);
      if (!fs.hasField(dname)) {
        all_default_present = false;
        break;
      }
      default_names.push_back(std::move(dname));
    }
    if (all_default_present) {
      resolved = std::move(default_names);
    } else {
      const std::vector<std::string> all_names = fs.fieldNames();
      if (static_cast<int>(all_names.size()) == nf) {
        resolved = all_names;
      } else {
        throw std::invalid_argument(
            "Model.derivedField: model '" + model.name() + "' declares " +
            std::to_string(nf) + " field(s) but FieldState carries " +
            std::to_string(all_names.size()) +
            " field(s) and does not match the model's default field names; "
            "pass fields=[...] explicitly");
      }
    }
  }

  std::vector<const alouette::Field<double>*> src_fields;
  src_fields.reserve(static_cast<std::size_t>(nf));
  for (const std::string& fname : resolved) {
    if (!fs.hasField(fname)) {
      throw std::invalid_argument(
          "Model.derivedField: FieldState has no field '" + fname + "'");
    }
    if (previous && !fs.hasHistory(fname)) {
      throw std::invalid_argument("Model.derivedField: FieldState field '" +
                                  fname + "' has no previous history");
    }
    src_fields.push_back(previous ? &fs.previous(fname) : &fs.current(fname));
  }

  const auto& f0 = *src_fields.front();
  alouette::Field<double> scratch(name, f0.extent(0), f0.extent(1),
                                  f0.extent(2));
  bool ok = false;
  {
    py::gil_scoped_release release;
    std::vector<alouette::Field<double>> staged;
    std::vector<std::reference_wrapper<const alouette::Field<double>>> us;
    staged.reserve(static_cast<std::size_t>(nf));
    us.reserve(static_cast<std::size_t>(nf));
    for (const alouette::Field<double>* src : src_fields) {
      if (src->residency() == alouette::FieldResidency::Device) {
        staged.emplace_back("derived staging", src->extent(0), src->extent(1),
                            src->extent(2));
        staged.back().copyFrom(*src);
        us.push_back(std::cref(staged.back()));
      } else {
        us.push_back(std::cref(*src));
      }
    }
    ok = model.derivedField(name, us, scratch);
  }
  if (!ok) {
    throw std::invalid_argument("Model.derivedField: model '" + model.name() +
                                "' does not provide '" + name + "'");
  }
  const std::array<int, 3> shape3 = scratch.shape3();
  py::array_t<double> out({shape3[2], shape3[1], shape3[0]});
  std::memcpy(out.mutable_data(), scratch.hostData(),
              static_cast<std::size_t>(out.size()) * sizeof(double));
  return out;
}
/// \endcond

}  // namespace

/**
 * \brief Register composable multiphysics classes and functions on the module.
 * \param m The pybind11 module to register the bindings on.
 */
void bindProblems(py::module_& m) {
  // ---- Parameters ---------------------------------------------------------
  py::class_<alouette::Parameters>(
      m, "Parameters",
      "Typed, deterministic key-value parameter container (sorted keys, JSON "
      "round-trippable).")
      .def(py::init<>())
      .def("setDouble",
           [](alouette::Parameters& p, const std::string& key, double value) {
             p.set(key, value);
           },
           py::arg("key"), py::arg("value"))
      .def("setInt",
           [](alouette::Parameters& p, const std::string& key, int value) {
             p.set(key, value);
           },
           py::arg("key"), py::arg("value"))
      .def("setBool",
           [](alouette::Parameters& p, const std::string& key, bool value) {
             p.set(key, value);
           },
           py::arg("key"), py::arg("value"))
      .def("setStr",
           [](alouette::Parameters& p, const std::string& key,
              const std::string& value) { p.set(key, value); },
           py::arg("key"), py::arg("value"))
      .def("setVectorDouble",
           [](alouette::Parameters& p, const std::string& key,
              const std::vector<double>& value) { p.set(key, value); },
           py::arg("key"), py::arg("value"))
      .def("setVectorStr",
           [](alouette::Parameters& p, const std::string& key,
              const std::vector<std::string>& value) { p.set(key, value); },
           py::arg("key"), py::arg("value"))
      .def("setParameters",
           [](alouette::Parameters& p, const std::string& key,
              const alouette::Parameters& value) { p.set(key, value); },
           py::arg("key"), py::arg("value"))
      .def("getDouble", &alouette::Parameters::getDouble, py::arg("key"))
      .def("getDoubleOr", &alouette::Parameters::getDoubleOr, py::arg("key"),
           py::arg("fallback"))
      .def("getInt",
           [](const alouette::Parameters& p, const std::string& key) {
             return p.get<int>(key);
           },
           py::arg("key"))
      .def("getBool",
           [](const alouette::Parameters& p, const std::string& key) {
             return p.get<bool>(key);
           },
           py::arg("key"))
      .def("getStr",
           [](const alouette::Parameters& p, const std::string& key) {
             return p.get<std::string>(key);
           },
           py::arg("key"))
      .def("getVectorDouble",
           [](const alouette::Parameters& p, const std::string& key) {
             return p.get<std::vector<double>>(key);
           },
           py::arg("key"))
      .def("getVectorStr",
           [](const alouette::Parameters& p, const std::string& key) {
             return p.get<std::vector<std::string>>(key);
           },
           py::arg("key"))
      .def("getParameters", &alouette::Parameters::sub, py::arg("key"),
           py::return_value_policy::copy)
      .def("has", &alouette::Parameters::contains, py::arg("key"))
      .def("contains", &alouette::Parameters::contains, py::arg("key"))
      .def("keys", &alouette::Parameters::keys)
      .def("empty", &alouette::Parameters::empty)
      .def("size", &alouette::Parameters::size)
      .def("merge", &alouette::Parameters::merge, py::arg("overrides"))
      .def("applyOverride", &alouette::Parameters::applyOverride,
           py::arg("dotted_key"), py::arg("raw_value"))
      .def("toJsonString", &alouette::Parameters::toJsonString)
      .def_static("fromJsonString", &alouette::Parameters::fromJsonString,
                  py::arg("json_text"))
      .def("verifyRankAgreement",
           [](const alouette::Parameters& p, py::object comm) {
             requireInit("Parameters.verifyRankAgreement");
             void* opaque =
                 extractMpiComm(comm, "Parameters.verifyRankAgreement");
             if (opaque == nullptr) {
               opaque = alouette::Runtime::mpiComm();
             }
             py::gil_scoped_release release;
             p.verifyRankAgreement(opaque);
           },
           py::arg("comm") = py::none())
      .def("__contains__", &alouette::Parameters::contains, py::arg("key"))
      .def("__len__", &alouette::Parameters::size)
      .def("__eq__",
           [](const alouette::Parameters& a, const alouette::Parameters& b) {
             return a == b;
           })
      .def("__repr__", [](const alouette::Parameters& p) {
        return "Parameters(" + p.toJsonString() + ")";
      });

  // ---- ScalarExpr ---------------------------------------------------------
  py::class_<alouette::ScalarExpr>(
      m, "ScalarExpr",
      "Compiled scalar mathematical expression running on a Host+Device stack VM.")
      .def(py::init<>())
      .def_static("compile", &alouette::ScalarExpr::compile, py::arg("formula"),
                  py::arg("var_names"))
      .def("formula", &alouette::ScalarExpr::formula)
      .def("variables", &alouette::ScalarExpr::variables)
      .def("eval",
           [](const alouette::ScalarExpr& expr,
              const std::vector<double>& vars) {
             const auto& expected = expr.variables();
             if (vars.size() != expected.size()) {
               throw std::invalid_argument(
                   "ScalarExpr.eval: expected " +
                   std::to_string(expected.size()) + " argument(s), got " +
                   std::to_string(vars.size()));
             }
             return expr.eval(vars.empty() ? nullptr : vars.data());
           },
           py::arg("vars"));

  // ---- Coefficient hierarchy ----------------------------------------------
  py::class_<alouette::Coefficient, std::shared_ptr<alouette::Coefficient>>(
      m, "Coefficient",
      "Abstract spatial/spatio-temporal scalar coefficient.")
      .def("evalPoint", &alouette::Coefficient::evalPoint, py::arg("x"),
           py::arg("y"), py::arg("z"), py::arg("Lx") = 1.0,
           py::arg("Ly") = 1.0, py::arg("Lz") = 1.0, py::arg("t") = 0.0);

  py::class_<alouette::ConstantCoefficient, alouette::Coefficient,
             std::shared_ptr<alouette::ConstantCoefficient>>(
      m, "ConstantCoefficient", "Uniform scalar coefficient.")
      .def(py::init<double>(), py::arg("value"))
      .def("value", &alouette::ConstantCoefficient::value);

  py::class_<alouette::ExprCoefficient, alouette::Coefficient,
             std::shared_ptr<alouette::ExprCoefficient>>(
      m, "ExprCoefficient",
      "Compiled expression coefficient binding x, y, z, Lx, Ly, Lz, t, and "
      "named parameters.")
      .def(py::init<const std::string&, const alouette::Parameters&>(),
           py::arg("formula"), py::arg("params") = alouette::Parameters{});

  py::class_<alouette::TanhCircleCoefficient, alouette::Coefficient,
             std::shared_ptr<alouette::TanhCircleCoefficient>>(
      m, "TanhCircleCoefficient", "Smooth 2D circular tanh inclusion.")
      .def(py::init<double, double, double, double, double, double>(),
           py::arg("cx"), py::arg("cy"), py::arg("radius"), py::arg("width"),
           py::arg("inside") = 1.0, py::arg("outside") = 0.0);

  py::class_<alouette::TanhSphereCoefficient, alouette::Coefficient,
             std::shared_ptr<alouette::TanhSphereCoefficient>>(
      m, "TanhSphereCoefficient", "Smooth 3D spherical tanh inclusion.")
      .def(py::init<double, double, double, double, double, double, double>(),
           py::arg("cx"), py::arg("cy"), py::arg("cz"), py::arg("radius"),
           py::arg("width"), py::arg("inside") = 1.0, py::arg("outside") = 0.0);

  py::class_<alouette::TanhPlaneCoefficient, alouette::Coefficient,
             std::shared_ptr<alouette::TanhPlaneCoefficient>>(
      m, "TanhPlaneCoefficient", "Smooth planar tanh interface.")
      .def(py::init<double, double, double, double, double, double, double>(),
           py::arg("nx"), py::arg("ny"), py::arg("nz"), py::arg("offset"),
           py::arg("width"), py::arg("negative_side") = 1.0,
           py::arg("positive_side") = 0.0);

  py::class_<alouette::SineCoefficient, alouette::Coefficient,
             std::shared_ptr<alouette::SineCoefficient>>(
      m, "SineCoefficient", "Sinusoidal wave coefficient.")
      .def(py::init<double, double, double, double, double, double>(),
           py::arg("mean"), py::arg("amplitude"), py::arg("kx"), py::arg("ky"),
           py::arg("kz") = 0.0, py::arg("phase") = 0.0);

  py::class_<alouette::RampCoefficient, alouette::Coefficient,
             std::shared_ptr<alouette::RampCoefficient>>(
      m, "RampCoefficient", "Affine spatial ramp coefficient.")
      .def(py::init<double, double, double, double>(), py::arg("value0"),
           py::arg("slope_x"), py::arg("slope_y") = 0.0,
           py::arg("slope_z") = 0.0);

  py::class_<alouette::NoiseCoefficient, alouette::Coefficient,
             std::shared_ptr<alouette::NoiseCoefficient>>(
      m, "NoiseCoefficient",
      "Deterministic MPI-decomposition-independent hash noise.")
      .def(py::init<double, double, unsigned>(), py::arg("mean"),
           py::arg("amplitude"), py::arg("seed") = 12345u);

  py::class_<alouette::UnionMaxCoefficient, alouette::Coefficient,
             std::shared_ptr<alouette::UnionMaxCoefficient>>(
      m, "UnionMaxCoefficient", "Pointwise maximum of child coefficients.")
      .def(py::init<std::vector<std::shared_ptr<const alouette::Coefficient>>>(),
           py::arg("children"));

  py::class_<alouette::SumCoefficient, alouette::Coefficient,
             std::shared_ptr<alouette::SumCoefficient>>(
      m, "SumCoefficient", "Pointwise sum of child coefficients.")
      .def(py::init<std::vector<std::shared_ptr<const alouette::Coefficient>>>(),
           py::arg("children"));

  py::class_<alouette::MaskCoefficient, alouette::Coefficient,
             std::shared_ptr<alouette::MaskCoefficient>>(
      m, "MaskCoefficient", "Threshold-masked selection between two coefficients.")
      .def(py::init<std::shared_ptr<const alouette::Coefficient>,
                    std::shared_ptr<const alouette::Coefficient>,
                    std::shared_ptr<const alouette::Coefficient>, double>(),
           py::arg("base"), py::arg("inside"), py::arg("outside"),
           py::arg("threshold") = 0.5);

  // ---- BoundaryGrid -------------------------------------------------------
  py::class_<alouette::core::BoundaryGrid>(
      m, "BoundaryGrid",
      "Cell-centred 2D rectangle with row (physical) and column (coefficient) "
      "rank layouts for mixed-boundary problems.")
      .def(py::init([](int nx, int ny, double lx, double ly, py::object comm,
                       double x_origin, double y_origin) {
             requireInit("BoundaryGrid");
             void* opaque = extractMpiComm(comm, "BoundaryGrid");
             if (opaque == nullptr) {
               opaque = alouette::Runtime::mpiComm();
             }
             return std::make_unique<alouette::core::BoundaryGrid>(
                 nx, ny, lx, ly, opaque, x_origin, y_origin);
           }),
           py::arg("nx"), py::arg("ny"), py::arg("lx"), py::arg("ly"),
           py::arg("comm") = py::none(), py::arg("x_origin") = 0.0,
           py::arg("y_origin") = 0.0, py::keep_alive<1, 6>())
      .def("nx", &alouette::core::BoundaryGrid::nx)
      .def("ny", &alouette::core::BoundaryGrid::ny)
      .def("lx", &alouette::core::BoundaryGrid::lx)
      .def("ly", &alouette::core::BoundaryGrid::ly)
      .def("hx", &alouette::core::BoundaryGrid::hx)
      .def("hy", &alouette::core::BoundaryGrid::hy)
      .def("cellMeasure", &alouette::core::BoundaryGrid::cellMeasure)
      .def("xOrigin", &alouette::core::BoundaryGrid::xOrigin)
      .def("yOrigin", &alouette::core::BoundaryGrid::yOrigin)
      .def("globalCellCount",
           &alouette::core::BoundaryGrid::globalCellCount)
      .def("xCenter", &alouette::core::BoundaryGrid::xCenter, py::arg("i"))
      .def("yCenter", &alouette::core::BoundaryGrid::yCenter, py::arg("j"))
      .def("rank", &alouette::core::BoundaryGrid::rank)
      .def("size", &alouette::core::BoundaryGrid::size)
      .def("localY0", &alouette::core::BoundaryGrid::localY0)
      .def("localNy", &alouette::core::BoundaryGrid::localNy)
      .def("localX0", &alouette::core::BoundaryGrid::localX0)
      .def("localNx", &alouette::core::BoundaryGrid::localNx);

  // ---- FieldState ---------------------------------------------------------
  py::class_<PyFieldState>(
      m, "FieldState",
      "Named two-state (current/previous) field storage manager. Counted by "
      "alouette.finalize() because it owns Kokkos views.")
      .def(py::init([](const alouette::SpectralGrid& grid,
                       const std::string& device, int local_nx, int local_ny,
                       int local_nz, int ox0, int oy0, int oz0) {
             return std::make_unique<PyFieldState>(
                 grid, device, local_nx, local_ny, local_nz, ox0, oy0, oz0);
           }),
           py::arg("grid"), py::arg("device") = std::string("host"),
           py::arg("local_nx") = -1, py::arg("local_ny") = -1,
           py::arg("local_nz") = -1, py::arg("ox0") = -1, py::arg("oy0") = -1,
           py::arg("oz0") = -1)
      .def(py::init([](const alouette::core::BoundaryGrid& grid,
                       const std::string& device) {
             return std::make_unique<PyFieldState>(grid, device);
           }),
           py::arg("grid"), py::arg("device") = std::string("host"))
      .def("execution", &PyFieldState::execution)
      .def("localShape", &PyFieldState::localShape)
      .def("localOrigin", &PyFieldState::localOrigin)
      .def_static("periodic", &PyFieldState::periodic, py::arg("grid"),
                  py::arg("fft") = std::string("r2c"),
                  py::arg("device") = std::string("host"),
                  py::arg("comm") = py::none(),
                  "Construct a periodic FieldState matched to heFFTe's pencil "
                  "slab for the given grid, FFT kind, and MPI communicator.")
      .def("addField", &PyFieldState::addField, py::arg("name"),
           py::arg("with_history") = true)
      .def("registerField", &PyFieldState::addField, py::arg("name"),
           py::arg("with_history") = true)
      .def("hasField", &PyFieldState::hasField, py::arg("name"))
      .def("hasHistory", &PyFieldState::hasHistory, py::arg("name"))
      .def("fieldNames", &PyFieldState::fieldNames)
      .def("setFieldLocal", &PyFieldState::setFieldLocal, py::arg("name"),
           py::arg("values"), py::arg("previous") = false)
      .def("setFieldGlobal", &PyFieldState::setFieldGlobal, py::arg("name"),
           py::arg("values"), py::arg("previous") = false)
      .def("fieldSnapshot", &PyFieldState::fieldSnapshot, py::arg("name"),
           py::arg("previous") = false)
      .def("initializeField", &PyFieldState::initializeField, py::arg("name"),
           py::arg("coeff"), py::arg("t") = 0.0)
      .def("project", &PyFieldState::project, py::arg("name"), py::arg("coeff"),
           py::arg("t") = 0.0)
      .def("copyCurrentToPrevious", &PyFieldState::copyCurrentToPrevious,
           py::arg("name"))
      .def("update", &PyFieldState::update)
      .def("revert", &PyFieldState::revert)
      .def("checkFinite", &PyFieldState::checkFinite,
           py::arg("comm") = py::none());

  // Attach the FieldState overload onto the existing Model registration.
  auto model_cls = m.attr("Model");
  py::class_<alouette::Model, std::unique_ptr<alouette::Model>>(model_cls)
      .def("derivedField", &derivedFieldFromState, py::arg("name"),
           py::arg("state"), py::arg("fields") = std::nullopt,
           py::arg("previous") = false,
           "Recover a derived field directly from a FieldState. When `fields` "
           "is omitted, resolves the model's fieldName(a) entries if all are "
           "present, or all FieldState fields in insertion order when the "
           "count matches model.nFields(); otherwise pass `fields=[...]` "
           "explicitly. Set previous=True to evaluate on the previous (s0) "
           "state. Device fields are staged to Host automatically. Returns an "
           "owned numpy array shaped (Nz, Ny, Nx) for this rank's local slab.");

  // ---- BoundaryCondition --------------------------------------------------
  py::enum_<alouette::BoundarySide>(m, "BoundarySide",
                                    "Domain boundary face selection.")
      .value("XMin", alouette::BoundarySide::XMin)
      .value("XMax", alouette::BoundarySide::XMax)
      .value("YMin", alouette::BoundarySide::YMin)
      .value("YMax", alouette::BoundarySide::YMax)
      .value("XBoth", alouette::BoundarySide::XBoth)
      .value("YBoth", alouette::BoundarySide::YBoth)
      .value("All", alouette::BoundarySide::All);

  py::enum_<alouette::BoundaryKind>(m, "BoundaryKind",
                                    "Physical type of boundary condition.")
      .value("Insulated", alouette::BoundaryKind::Insulated)
      .value("Dirichlet", alouette::BoundaryKind::Dirichlet);

  py::class_<alouette::BoundaryCondition>(
      m, "BoundaryCondition",
      "Boundary condition pairing a side, kind, and constant or varying data.")
      .def_readonly("side", &alouette::BoundaryCondition::side)
      .def_readonly("kind", &alouette::BoundaryCondition::kind)
      .def_readonly("value", &alouette::BoundaryCondition::value)
      .def_static("insulated", &alouette::BoundaryCondition::insulated,
                  py::arg("side"))
      .def_static("dirichlet",
                  static_cast<alouette::BoundaryCondition (*)(
                      alouette::BoundarySide, double)>(
                      &alouette::BoundaryCondition::dirichlet),
                  py::arg("side"), py::arg("value"))
      .def_static(
          "dirichlet",
          static_cast<alouette::BoundaryCondition (*)(
              alouette::BoundarySide,
              std::shared_ptr<const alouette::Coefficient>)>(
              &alouette::BoundaryCondition::dirichlet),
          py::arg("side"), py::arg("coeff"));

  // ---- SolveReport --------------------------------------------------------
  py::class_<alouette::SolveReport>(
      m, "SolveReport",
      "Outcome of a Problem.solve() or Coupling.execute() call.")
      .def_readonly("converged", &alouette::SolveReport::converged)
      .def_readonly("iterations", &alouette::SolveReport::iterations)
      .def_readonly("residual", &alouette::SolveReport::residual)
      .def_readonly("tolerance", &alouette::SolveReport::tolerance)
      .def_readonly("failing_problem",
                    &alouette::SolveReport::failing_problem)
      .def_readonly("metrics", &alouette::SolveReport::metrics);

  // ---- FieldState HDF5 I/O ------------------------------------------------
  py::class_<alouette::FieldStateCheckpointInfo>(
      m, "FieldStateCheckpointInfo",
      "Metadata recovered from a FieldState HDF5 checkpoint file.")
      .def_readonly("time", &alouette::FieldStateCheckpointInfo::time)
      .def_readonly("dt", &alouette::FieldStateCheckpointInfo::dt)
      .def_readonly("nx", &alouette::FieldStateCheckpointInfo::nx)
      .def_readonly("ny", &alouette::FieldStateCheckpointInfo::ny)
      .def_readonly("nz", &alouette::FieldStateCheckpointInfo::nz)
      .def_readonly("lx", &alouette::FieldStateCheckpointInfo::lx)
      .def_readonly("ly", &alouette::FieldStateCheckpointInfo::ly)
      .def_readonly("lz", &alouette::FieldStateCheckpointInfo::lz)
      .def_readonly("field_names",
                    &alouette::FieldStateCheckpointInfo::field_names)
      .def_readonly("history_fields",
                    &alouette::FieldStateCheckpointInfo::history_fields)
      .def_readonly("metrics", &alouette::FieldStateCheckpointInfo::metrics)
      .def_readonly("format_version",
                    &alouette::FieldStateCheckpointInfo::format_version)
      .def_readonly("cell_centered",
                    &alouette::FieldStateCheckpointInfo::cell_centered)
      .def_readonly("x_origin", &alouette::FieldStateCheckpointInfo::x_origin)
      .def_readonly("y_origin", &alouette::FieldStateCheckpointInfo::y_origin)
      .def_readonly("z_origin", &alouette::FieldStateCheckpointInfo::z_origin)
      .def_readonly("abm_hist_len",
                    &alouette::FieldStateCheckpointInfo::abm_hist_len)
      .def_readonly("abm_last_h",
                    &alouette::FieldStateCheckpointInfo::abm_last_h)
      .def_readonly("abm_hist_fields",
                    &alouette::FieldStateCheckpointInfo::abm_hist_fields);

  m.def("saveFieldStateH5",
        [](const std::string& path, const PyFieldState& state, double t,
           double dt, const alouette::Parameters& metrics, py::object comm) {
          requireInit("saveFieldStateH5");
          void* opaque = extractMpiComm(comm, "saveFieldStateH5");
          if (opaque == nullptr) {
            opaque = alouette::Runtime::mpiComm();
          }
          py::gil_scoped_release release;
          alouette::saveFieldStateH5(path, state.state(), t, dt, metrics,
                                        opaque);
        },
        py::arg("path"), py::arg("state"), py::arg("t"), py::arg("dt"),
        py::arg("metrics") = alouette::Parameters{},
        py::arg("comm") = py::none(),
        "COLLECTIVE. Write a full FieldState (current + previous) to parallel "
        "HDF5.");

  m.def("loadFieldStateH5",
        [](const std::string& path, PyFieldState& state, py::object comm) {
          requireInit("loadFieldStateH5");
          void* opaque = extractMpiComm(comm, "loadFieldStateH5");
          if (opaque == nullptr) {
            opaque = alouette::Runtime::mpiComm();
          }
          py::gil_scoped_release release;
          return alouette::loadFieldStateH5(path, state.state(), opaque);
        },
        py::arg("path"), py::arg("state"), py::arg("comm") = py::none(),
        "COLLECTIVE. Transactionally validate and load a FieldState HDF5 "
        "checkpoint.");

  // ---- PostProcessing -----------------------------------------------------
  py::class_<alouette::PostProcessing,
             std::shared_ptr<alouette::PostProcessing>>(
      m, "PostProcessing",
      "Abstract post-processing observer attached to a Problem.")
      .def("name", &alouette::PostProcessing::name)
      .def("execute",
           [](alouette::PostProcessing& pp, const PyFieldState& state, double t,
              double dt, const alouette::Parameters& metrics) {
             py::gil_scoped_release release;
             pp.execute(state.state(), t, dt, metrics);
           },
           py::arg("state"), py::arg("t"), py::arg("dt"),
           py::arg("metrics") = alouette::Parameters{});

  py::class_<alouette::VtiPostProcessing, alouette::PostProcessing,
             std::shared_ptr<alouette::VtiPostProcessing>>(
      m, "VtiPostProcessing", "Periodic VTI/PVTI snapshot writer.")
      .def(py::init([](std::string out_dir, std::string label,
                       std::vector<std::string> fields, int every,
                       py::object comm) {
             requireInit("VtiPostProcessing");
             void* opaque = extractMpiComm(comm, "VtiPostProcessing");
             if (opaque == nullptr) {
               opaque = alouette::Runtime::mpiComm();
             }
             return std::make_shared<alouette::VtiPostProcessing>(
                 std::move(out_dir), std::move(label), std::move(fields), every,
                 opaque);
           }),
           py::arg("out_dir"), py::arg("label"), py::arg("fields"),
           py::arg("every") = 1, py::arg("comm") = py::none(),
           py::keep_alive<1, 6>());

  py::class_<alouette::CheckpointPostProcessing, alouette::PostProcessing,
             std::shared_ptr<alouette::CheckpointPostProcessing>>(
      m, "CheckpointPostProcessing",
      "Periodic parallel-HDF5 FieldState checkpoint writer.")
      .def(py::init([](std::string path, int every, py::object comm) {
             requireInit("CheckpointPostProcessing");
             void* opaque = extractMpiComm(comm, "CheckpointPostProcessing");
             if (opaque == nullptr) {
               opaque = alouette::Runtime::mpiComm();
             }
             return std::make_shared<alouette::CheckpointPostProcessing>(
                 std::move(path), every, opaque);
           }),
           py::arg("path"), py::arg("every") = 1, py::arg("comm") = py::none(),
           py::keep_alive<1, 4>());

  py::class_<alouette::CsvDiagnosticsPostProcessing, alouette::PostProcessing,
             std::shared_ptr<alouette::CsvDiagnosticsPostProcessing>>(
      m, "CsvDiagnosticsPostProcessing",
      "Periodic CSV logger for global field statistics and metrics.")
      .def(py::init([](std::string csv_path, std::vector<std::string> fields,
                       py::object comm, int every) {
             requireInit("CsvDiagnosticsPostProcessing");
             void* opaque =
                 extractMpiComm(comm, "CsvDiagnosticsPostProcessing");
             if (opaque == nullptr) {
               opaque = alouette::Runtime::mpiComm();
             }
             return std::make_shared<alouette::CsvDiagnosticsPostProcessing>(
                 std::move(csv_path), std::move(fields), opaque, every);
           }),
           py::arg("csv_path"),
           py::arg("fields") = std::vector<std::string>{},
           py::arg("comm") = py::none(), py::arg("every") = 1,
           py::keep_alive<1, 4>());

  // ---- Problem hierarchy --------------------------------------------------
  py::class_<alouette::Problem, std::shared_ptr<alouette::Problem>>(
      m, "Problem",
      "Abstract multiphysics evolution problem operating on a shared FieldState.")
      .def("name", &alouette::Problem::name)
      .def("reads", &alouette::Problem::reads)
      .def("writes", &alouette::Problem::writes)
      .def("identity", &alouette::Problem::identity)
      .def("setSolverParameters", &alouette::Problem::setSolverParameters,
           py::arg("params"))
      .def("initialize",
           [](alouette::Problem& prob, PyFieldState& state) {
             py::gil_scoped_release release;
             prob.initialize(state.state());
           },
           py::arg("state"))
      .def("solve",
           [](alouette::Problem& prob, PyFieldState& state, double t,
              double dt) {
             py::gil_scoped_release release;
             return prob.solve(state.state(), t, dt);
           },
           py::arg("state"), py::arg("t"), py::arg("dt"))
      .def("addPostProcessing",
           [](alouette::Problem& prob,
              std::shared_ptr<alouette::PostProcessing> pp) {
             prob.addPostProcessing(
                 std::make_unique<ForwardingPostProcessing>(std::move(pp)));
           },
           py::arg("pp"), py::keep_alive<1, 2>())
      .def("executePostProcessings",
           [](alouette::Problem& prob, const PyFieldState& state, double t,
              double dt) {
             py::gil_scoped_release release;
             prob.executePostProcessings(state.state(), t, dt);
           },
           py::arg("state"), py::arg("t"), py::arg("dt"))
      .def("lastReport", &alouette::Problem::lastReport,
           py::return_value_policy::copy);

  py::class_<alouette::SpectralEvolutionProblem, alouette::Problem,
             std::shared_ptr<alouette::SpectralEvolutionProblem>>(
      m, "SpectralEvolutionProblem",
      "Periodic Fourier-spectral evolution problem wrapping time integrators.")
      .def(py::init([](std::string name, const alouette::SpectralGrid& grid,
                       const std::string& device, py::object comm) {
             requireInit("SpectralEvolutionProblem");
             void* opaque = extractMpiComm(comm, "SpectralEvolutionProblem");
             if (opaque == nullptr) {
               opaque = alouette::Runtime::mpiComm();
             }
             const auto execution =
                 parseProblemDevice(device, "SpectralEvolutionProblem");
             return makeLiveShared(new alouette::SpectralEvolutionProblem(
                 std::move(name), grid, execution, opaque));
           }),
           py::arg("name"), py::arg("grid"),
           py::arg("device") = std::string("host"),
           py::arg("comm") = py::none(), py::keep_alive<1, 5>())
      .def("setModel",
           [](alouette::SpectralEvolutionProblem& prob,
              const std::string& model_name,
              const std::vector<std::string>& field_names) {
             auto model_unique = alouette::makePhysics(model_name);
             std::shared_ptr<alouette::Model> model(std::move(model_unique));
             prob.setModel(std::move(model), field_names);
           },
           py::arg("model"),
           py::arg("field_names") = std::vector<std::string>{})
      .def("setModel",
           [](alouette::SpectralEvolutionProblem& prob,
              const alouette::SpectralModel& model,
              const std::vector<std::string>& field_names) {
             // Assembled models are immutable and value-semantic: hand the
             // problem its OWN copy of the resolved snapshot instead of
             // borrowing the Python object. No keep_alive is attached to this
             // overload, so rebinding never accumulates references to
             // superseded assembled models; the C++ setModel resets the solver
             // and releases the previous model on rebind.
             prob.setModel(
                 std::make_shared<alouette::SpectralModel>(model.resolvedSystem()),
                 field_names);
           },
           py::arg("model"),
           py::arg("field_names") = std::vector<std::string>{},
           "Bind an assembled model by value: the problem owns a copy of the "
           "immutable resolved system, so the Python object can be freed "
           "right after the call.")
      // Legacy (non-assembled) models stay borrowed: keep_alive ties the
      // Python object to the problem for as long as the model is held.
      .def("setModel",
           [](alouette::SpectralEvolutionProblem& prob, py::object model_obj,
              const std::vector<std::string>& field_names) {
             if (!py::isinstance<alouette::Model>(model_obj)) {
               throw std::invalid_argument(
                   "SpectralEvolutionProblem.setModel: expected a Model "
                   "instance or registered model name string");
             }
             auto* raw = model_obj.cast<alouette::Model*>();
             std::shared_ptr<alouette::Model> borrowed(
                 raw, [](alouette::Model*) {});
             prob.setModel(std::move(borrowed), field_names);
           },
           py::arg("model"),
           py::arg("field_names") = std::vector<std::string>{},
           py::keep_alive<1, 2>())
      .def("setTimeIntegrator",
           &alouette::SpectralEvolutionProblem::setTimeIntegrator,
           py::arg("scheme"), py::arg("params") = alouette::Parameters{})
      .def("execution",
           [](const alouette::SpectralEvolutionProblem& prob) {
             return prob.execution() == alouette::ExecutionKind::Device
                        ? "device"
                        : "host";
           },
           "Configured execution backend: 'host' (default) or 'device'.")
      .def("transport",
           [](const alouette::SpectralEvolutionProblem& prob) {
             return prob.transport() == alouette::DeviceTransport::Aware
                        ? "aware"
                        : "staged";
           },
           "Effective device MPI transport policy: 'staged' or 'aware'.")
      .def("lyapunov", [](const alouette::SpectralEvolutionProblem& prob) {
        py::gil_scoped_release release;
        return prob.lyapunov();
      })
      .def("saveStateCheckpoint",
           [](const alouette::SpectralEvolutionProblem& prob,
              const std::string& path, PyFieldState& state) {
             py::gil_scoped_release release;
             prob.saveStateCheckpoint(path, state.state());
           },
           py::arg("path"), py::arg("state"),
           "COLLECTIVE. Save the accepted assembled SSI or ABM problem and its "
           "evolved fields to an HDF5 v2 state checkpoint (including exact ABM "
           "multistep history). Requires an initialized assembled problem; "
           "legacy models must use Solver.saveCheckpoint.")
      .def("loadStateCheckpoint",
           [](alouette::SpectralEvolutionProblem& prob, const std::string& path,
              PyFieldState& state) {
             py::gil_scoped_release release;
             prob.loadStateCheckpoint(path, state.state());
           },
           py::arg("path"), py::arg("state"),
           "COLLECTIVE. Restore an assembled SSI or ABM problem from an HDF5 "
           "state checkpoint after validating identity (name, slots, physics, "
           "scheme, integrator, fft) and finiteness. Restores exact ABM "
           "multistep history transactionally; refuses on mismatch before "
           "mutating state.");

  py::class_<alouette::BoundaryEvolutionProblem, alouette::Problem,
             std::shared_ptr<alouette::BoundaryEvolutionProblem>>(
      m, "BoundaryEvolutionProblem",
      "Generic 2D mixed-boundary semi-implicit diffusion-reaction problem.")
      .def(py::init([](std::string name,
                       const alouette::core::BoundaryGrid& grid,
                       std::string target_field, const std::string& device) {
             requireInit("BoundaryEvolutionProblem");
             const auto execution =
                 parseProblemDevice(device, "BoundaryEvolutionProblem");
             return makeLiveShared(new alouette::BoundaryEvolutionProblem(
                 std::move(name), grid, std::move(target_field), execution));
           }),
           py::arg("name"), py::arg("grid"), py::arg("target_field"),
           py::arg("device") = std::string("host"), py::keep_alive<1, 3>())
      .def("setDiffusivity",
           static_cast<void (alouette::BoundaryEvolutionProblem::*)(double)>(
               &alouette::BoundaryEvolutionProblem::setDiffusivity),
           py::arg("constant_D"))
      .def("setDiffusivity",
           static_cast<void (alouette::BoundaryEvolutionProblem::*)(
               std::shared_ptr<const alouette::Coefficient>)>(
               &alouette::BoundaryEvolutionProblem::setDiffusivity),
           py::arg("coeff"))
      .def("setDiffusivityExpr",
           &alouette::BoundaryEvolutionProblem::setDiffusivityExpr,
           py::arg("expr"))
      .def("setReaction", &alouette::BoundaryEvolutionProblem::setReaction,
           py::arg("coeff"))
      .def("setMassScale", &alouette::BoundaryEvolutionProblem::setMassScale,
           py::arg("c") = 1.0)
      .def("addBoundaryCondition",
           &alouette::BoundaryEvolutionProblem::addBoundaryCondition,
           py::arg("bc"))
      .def("requiresHostResidency",
           &alouette::BoundaryEvolutionProblem::requiresHostResidency)
      .def("execution",
           [](const alouette::BoundaryEvolutionProblem& prob) {
             return prob.execution() == alouette::ExecutionKind::Device
                        ? "device"
                        : "host";
           })
      .def("boundaryFluxOut",
           [](const alouette::BoundaryEvolutionProblem& prob, int face,
              const PyFieldState& state) {
             py::gil_scoped_release release;
             return prob.boundaryFluxOut(face, state.state());
           },
           py::arg("face"), py::arg("state"));

  m.def("assembleBoundaryFv",
        [](const alouette::ResolvedSystem& resolved,
           const alouette::core::BoundaryGrid& grid,
           const std::vector<alouette::BoundaryCondition>& bcs,
           std::string name, std::string target_field,
           const std::string& execution,
           const alouette::Parameters& solver_params,
           std::shared_ptr<const alouette::Coefficient> prescribed_source) {
          requireInit("assembleBoundaryFv");
          const auto exec =
              parseProblemDevice(execution, "assembleBoundaryFv");
          alouette::BoundaryFvAssemblyOptions opts;
          opts.problem_name = std::move(name);
          opts.target_field_override = std::move(target_field);
          opts.execution = exec;
          opts.solver_params = solver_params;
          opts.prescribed_source = std::move(prescribed_source);
          auto prob = alouette::assembleBoundaryFv(resolved, grid, bcs, opts);
          return makeLiveShared(prob.release());
        },
        py::arg("resolved"), py::arg("grid"), py::arg("bcs"),
        py::arg("name") = std::string(),
        py::arg("target_field") = std::string(),
        py::arg("execution") = std::string("host"),
        py::arg("solver_params") = alouette::Parameters{},
        py::arg("prescribed_source") =
            std::shared_ptr<const alouette::Coefficient>(nullptr),
        py::keep_alive<0, 2>(),
        "Lower and assemble a strict Host-resident BoundaryEvolutionProblem "
        "from an immutable ResolvedSystem (P9).");

  m.def("assembleBoundaryFv",
        [](const alouette::EquationSystem& system,
           const alouette::core::BoundaryGrid& grid,
           const std::vector<alouette::BoundaryCondition>& bcs,
           std::string name, std::string target_field,
           const std::string& execution,
           const alouette::Parameters& solver_params,
           std::shared_ptr<const alouette::Coefficient> prescribed_source) {
          requireInit("assembleBoundaryFv");
          const auto exec =
              parseProblemDevice(execution, "assembleBoundaryFv");
          alouette::BoundaryFvAssemblyOptions opts;
          opts.problem_name = std::move(name);
          opts.target_field_override = std::move(target_field);
          opts.execution = exec;
          opts.solver_params = solver_params;
          opts.prescribed_source = std::move(prescribed_source);
          auto prob = alouette::assembleBoundaryFv(system, grid, bcs, opts);
          return makeLiveShared(prob.release());
        },
        py::arg("system"), py::arg("grid"), py::arg("bcs"),
        py::arg("name") = std::string(),
        py::arg("target_field") = std::string(),
        py::arg("execution") = std::string("host"),
        py::arg("solver_params") = alouette::Parameters{},
        py::arg("prescribed_source") =
            std::shared_ptr<const alouette::Coefficient>(nullptr),
        py::keep_alive<0, 2>(),
        "Resolve, lower, and assemble a strict Host-resident "
        "BoundaryEvolutionProblem from an EquationSystem builder (P9).");

  py::class_<alouette::SteadyConductionProblem, alouette::Problem,
             std::shared_ptr<alouette::SteadyConductionProblem>>(
      m, "SteadyConductionProblem",
      "Generic 2D mixed-boundary steady conduction problem -div(k grad T) = S.")
      .def(py::init([](std::string name,
                       const alouette::core::BoundaryGrid& grid,
                       std::string target_field, const std::string& device) {
             requireInit("SteadyConductionProblem");
             const auto execution =
                 parseProblemDevice(device, "SteadyConductionProblem");
             return makeLiveShared(new alouette::SteadyConductionProblem(
                 std::move(name), grid, std::move(target_field), execution));
           }),
           py::arg("name"), py::arg("grid"),
           py::arg("target_field") = std::string("T"),
           py::arg("device") = std::string("host"), py::keep_alive<1, 3>())
      .def("setConductivity",
           &alouette::SteadyConductionProblem::setConductivity,
           py::arg("coeff"))
      .def("setConductivityField",
           static_cast<void (alouette::SteadyConductionProblem::*)(
               const std::string&)>(
               &alouette::SteadyConductionProblem::setConductivityField),
           py::arg("field_name"))
      .def("setConductivityField",
           static_cast<void (alouette::SteadyConductionProblem::*)(
               const std::string&,
               std::shared_ptr<const alouette::Coefficient>)>(
               &alouette::SteadyConductionProblem::setConductivityField),
           py::arg("field_name"), py::arg("law"))
      .def("setSource", &alouette::SteadyConductionProblem::setSource,
           py::arg("coeff"))
      .def("setSourceField",
           &alouette::SteadyConductionProblem::setSourceField,
           py::arg("field_name"))
      .def("addBoundaryCondition",
           &alouette::SteadyConductionProblem::addBoundaryCondition,
           py::arg("bc"));

  py::enum_<alouette::HomogenizationKind>(
      m, "HomogenizationKind", "Physical kind for HomogenizationProblem.")
      .value("Thermal", alouette::HomogenizationKind::Thermal)
      .value("Elastic", alouette::HomogenizationKind::Elastic);

  py::class_<alouette::HomogenizationProblem, alouette::Problem,
             std::shared_ptr<alouette::HomogenizationProblem>>(
      m, "HomogenizationProblem",
      "Periodic thermal or elastic homogenization problem.")
      .def(py::init([](std::string name, const alouette::SpectralGrid& grid,
                       alouette::HomogenizationKind kind,
                       const std::string& device, py::object comm) {
             requireInit("HomogenizationProblem");
             void* opaque = extractMpiComm(comm, "HomogenizationProblem");
             if (opaque == nullptr) {
               opaque = alouette::Runtime::mpiComm();
             }
             const auto execution =
                 parseProblemDevice(device, "HomogenizationProblem");
             return makeLiveShared(new alouette::HomogenizationProblem(
                 std::move(name), grid, kind, execution, opaque));
           }),
           py::arg("name"), py::arg("grid"), py::arg("kind"),
           py::arg("device") = std::string("host"),
           py::arg("comm") = py::none(), py::keep_alive<1, 6>())
      .def("setPhaseField", &alouette::HomogenizationProblem::setPhaseField,
           py::arg("field_name"), py::arg("phi_phase0") = 0.0,
           py::arg("phi_phase1") = 1.0)
      .def("setScalarMap", &alouette::HomogenizationProblem::setScalarMap,
           py::arg("rule"), py::arg("prop0"), py::arg("prop1"))
      .def("setElasticIsotropicPhases",
           &alouette::HomogenizationProblem::setElasticIsotropicPhases,
           py::arg("E0"), py::arg("nu0"), py::arg("E1"), py::arg("nu1"))
      .def("setCadence", &alouette::HomogenizationProblem::setCadence,
           py::arg("every_steps"))
      .def("stepCount", &alouette::HomogenizationProblem::stepCount)
      .def("setStepCount", &alouette::HomogenizationProblem::setStepCount,
           py::arg("step_count"))
      .def("setMgisHostOnlyGuard",
           &alouette::HomogenizationProblem::setMgisHostOnlyGuard,
           py::arg("active"))
      .def("lastEffectiveTensor", &effectiveTensorNumpy,
           "Effective tensor from the most recent evaluated step: (3, 3) for "
           "Thermal, (6, 6) for Elastic, or empty (0,) before first solve.");

  // ---- Couplings ----------------------------------------------------------
  py::class_<alouette::StaggeredCoupling>(
      m, "StaggeredCoupling",
      "Single-sweep transactional staggered coupling driver.")
      .def(py::init([](py::object comm) {
             requireInit("StaggeredCoupling");
             void* opaque = extractMpiComm(comm, "StaggeredCoupling");
             if (opaque == nullptr) {
               opaque = alouette::Runtime::mpiComm();
             }
             return std::make_unique<alouette::StaggeredCoupling>(opaque);
           }),
           py::arg("comm") = py::none(), py::keep_alive<1, 2>())
      .def("addProblem", &alouette::StaggeredCoupling::addProblem,
           py::arg("problem"), py::keep_alive<1, 2>())
      .def("initialize",
           [](alouette::StaggeredCoupling& c, PyFieldState& state) {
             py::gil_scoped_release release;
             c.initialize(state.state());
           },
           py::arg("state"))
      .def("execute",
           [](alouette::StaggeredCoupling& c, PyFieldState& state, double t,
              double dt) {
             py::gil_scoped_release release;
             return c.execute(state.state(), t, dt);
           },
           py::arg("state"), py::arg("t"), py::arg("dt"))
      .def("executePostProcessings",
           [](alouette::StaggeredCoupling& c, const PyFieldState& state,
              double t, double dt) {
             py::gil_scoped_release release;
             c.executePostProcessings(state.state(), t, dt);
           },
           py::arg("state"), py::arg("t"), py::arg("dt"))
      .def("lastReport",
           [](const alouette::StaggeredCoupling& c) {
             return c.lastReport();
           },
           py::return_value_policy::copy);

  py::class_<alouette::PicardCoupling>(
      m, "PicardCoupling",
      "Fixed-point Picard coupling driver with collective L2 convergence.")
      .def(py::init([](py::object comm, int max_iters, double rtol) {
             requireInit("PicardCoupling");
             void* opaque = extractMpiComm(comm, "PicardCoupling");
             if (opaque == nullptr) {
               opaque = alouette::Runtime::mpiComm();
             }
             return std::make_unique<alouette::PicardCoupling>(opaque, max_iters,
                                                            rtol);
           }),
           py::arg("comm") = py::none(), py::arg("max_iters") = 10,
           py::arg("rtol") = 1e-6, py::keep_alive<1, 2>())
      .def("addProblem", &alouette::PicardCoupling::addProblem,
           py::arg("problem"), py::keep_alive<1, 2>())
      .def("maxIters", &alouette::PicardCoupling::maxIters)
      .def("rtol", &alouette::PicardCoupling::rtol)
      .def("initialize",
           [](alouette::PicardCoupling& c, PyFieldState& state) {
             py::gil_scoped_release release;
             c.initialize(state.state());
           },
           py::arg("state"))
      .def("execute",
           [](alouette::PicardCoupling& c, PyFieldState& state, double t,
              double dt) {
             py::gil_scoped_release release;
             return c.execute(state.state(), t, dt);
           },
           py::arg("state"), py::arg("t"), py::arg("dt"))
      .def("executePostProcessings",
           [](alouette::PicardCoupling& c, const PyFieldState& state, double t,
              double dt) {
             py::gil_scoped_release release;
             c.executePostProcessings(state.state(), t, dt);
           },
           py::arg("state"), py::arg("t"), py::arg("dt"))
      .def("lastReport",
           [](const alouette::PicardCoupling& c) {
             return c.lastReport();
           },
           py::return_value_policy::copy);

  const auto bind_adaptive_coupling = [&]<class CouplingT>(auto& cls) {
    cls.def(
           "stepAdaptive",
           [](alouette::AdaptiveCoupling& ac, CouplingT& coupling,
              PyFieldState& state, double t, double t_limit) {
             py::gil_scoped_release release;
             const auto res =
                 ac.stepAdaptive(coupling, state.state(), t, t_limit);
             return std::make_pair(res, t);
           },
           py::arg("coupling"), py::arg("state"), py::arg("t"),
           py::arg("t_limit") = std::numeric_limits<double>::infinity())
        .def(
            "advanceTo",
            [](alouette::AdaptiveCoupling& ac, CouplingT& coupling,
               PyFieldState& state, double t_start, double t_end,
               double dt_init, py::object callback) {
              std::function<void(const alouette::AdaptiveStepResult&,
                                 const alouette::SolveReport&)>
                  cb;
              if (!callback.is_none()) {
                cb = [callback](const alouette::AdaptiveStepResult& res,
                                const alouette::SolveReport& sr) {
                  py::gil_scoped_acquire acquire;
                  callback(res, sr);
                };
              }
              double t = t_start;
              py::gil_scoped_release release;
              const auto rep = ac.advanceTo(coupling, state.state(), t, t_end,
                                            dt_init, cb);
              return std::make_pair(rep, t);
            },
            py::arg("coupling"), py::arg("state"), py::arg("t_start"),
            py::arg("t_end"), py::arg("dt_init"),
            py::arg("callback") = py::none());
  };
  auto adaptive_coupling_cls =
      py::class_<alouette::AdaptiveCoupling>(m, "AdaptiveCoupling")
          .def(py::init<const alouette::AdaptiveTimeOptions&>(),
               py::arg("options") = alouette::AdaptiveTimeOptions{})
          .def("lastReport",
               [](const alouette::AdaptiveCoupling& c) {
                 return c.lastReport();
               },
               py::return_value_policy::copy);
  bind_adaptive_coupling.template operator()<alouette::StaggeredCoupling>(
      adaptive_coupling_cls);
  bind_adaptive_coupling.template operator()<alouette::PicardCoupling>(
      adaptive_coupling_cls);

  // ---- Opt-in physics plugin registry / JIT -------------------------------
  m.def("registeredPhysicsNames", &alouette::registeredPhysicsNames,
        "Sorted list of registered and built-in physics model names.");
  m.def("physicsPluginCacheDir", &alouette::physicsPluginCacheDir,
        "Default directory for cached JIT-compiled physics plugins.");
  m.def("computePhysicsCacheKey", &alouette::computePhysicsCacheKey,
        py::arg("json_spec"), py::arg("abi_stamp") = std::string(),
        "Deterministic 32-hex cache key for a JSON physics specification.");
  m.def("loadPhysics",
        [](const std::string& path, const std::string& name,
           const alouette::Parameters& overrides) {
          py::gil_scoped_release release;
          return alouette::loadPhysics(path, name, overrides);
        },
        py::arg("path"), py::arg("name") = std::string(),
        py::arg("overrides") = alouette::Parameters{},
        "Load a compiled physics plugin shared library with optional runtime "
        "parameter overrides.");
  m.def("compilePhysics",
        [](const std::string& json_spec, const alouette::Parameters& overrides,
           py::object comm, const std::string& cache_dir,
           const std::string& cxx_compiler, const std::string& codegen_python,
           const std::string& codegen_script, const std::string& include_dir) {
          void* opaque = nullptr;
          if (!comm.is_none()) {
            opaque = extractMpiComm(comm, "compilePhysics");
          } else if (alouette::Runtime::usable()) {
            opaque = alouette::Runtime::mpiComm();
          }
          alouette::JitCompileOptions opts;
          opts.cache_dir = cache_dir;
          opts.cxx_compiler = cxx_compiler;
          opts.codegen_python = codegen_python;
          opts.codegen_script = codegen_script;
          opts.include_dir = include_dir;
          py::gil_scoped_release release;
          return alouette::compilePhysics(json_spec, overrides, opaque, opts);
        },
        py::arg("json_spec"), py::arg("overrides") = alouette::Parameters{},
        py::arg("comm") = py::none(), py::arg("cache_dir") = std::string(),
        py::arg("cxx_compiler") = std::string(),
        py::arg("codegen_python") = std::string(),
        py::arg("codegen_script") = std::string(),
        py::arg("include_dir") = std::string(),
        "Opt-in cached JIT compilation and loading of a JSON physics spec.");
}

}  // namespace python
}  // namespace alouette
