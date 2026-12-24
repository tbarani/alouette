// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file problems.cxx
 * \brief Python bindings for the composable multiphysics problems API.
 * \author Tommaso Barani
 */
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
#include "alouette/problems/BoundaryCondition.h"
#include "alouette/problems/BoundaryEvolutionProblem.h"
#include "alouette/problems/Coupling.h"
#include "alouette/problems/HomogenizationProblem.h"
#include "alouette/problems/PostProcessing.h"
#include "alouette/problems/Problem.h"
#include "alouette/problems/SpectralEvolutionProblem.h"
#include "alouette/problems/SteadyConductionProblem.h"

#include "bindings.h"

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
alouette::ExecutionKind parse_problem_device(const std::string& device,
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
std::shared_ptr<T> make_live_shared(T* raw) {
  live_object_inc();
  return std::shared_ptr<T>(raw, [](T* ptr) {
    delete ptr;
    live_object_dec();
  });
}

class ForwardingPostProcessing final : public alouette::PostProcessing {
 public:
  explicit ForwardingPostProcessing(
      std::shared_ptr<alouette::PostProcessing> inner)
      : inner_(std::move(inner)) {
    if (!inner_) {
      throw std::invalid_argument("add_post_processing: pp must not be null");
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
      : execution_(parse_problem_device(device, "FieldState")) {
    if (execution_ == alouette::ExecutionKind::Device) {
      require_init("FieldState");
    }
    state_ = std::make_unique<alouette::FieldState>(
        grid, execution_, local_nx, local_ny, local_nz, ox0, oy0, oz0);
    live_object_inc();
  }

  PyFieldState(const alouette::core::BoundaryGrid& grid,
               const std::string& device)
      : execution_(parse_problem_device(device, "FieldState")) {
    if (execution_ == alouette::ExecutionKind::Device) {
      require_init("FieldState");
    }
    state_ = std::make_unique<alouette::FieldState>(grid, execution_);
    live_object_inc();
  }

  ~PyFieldState() { live_object_dec(); }

  PyFieldState(const PyFieldState&) = delete;
  PyFieldState& operator=(const PyFieldState&) = delete;
  PyFieldState(PyFieldState&&) = delete;
  PyFieldState& operator=(PyFieldState&&) = delete;

  alouette::FieldState& state() { return *state_; }
  const alouette::FieldState& state() const { return *state_; }

  std::string execution() const {
    return execution_ == alouette::ExecutionKind::Device ? "cuda" : "host";
  }

  std::array<int, 3> local_shape() const { return state_->local_shape(); }

  std::array<int, 3> local_origin() const {
    const auto& g = state_->geometry();
    return {g.ox0, g.oy0, g.oz0};
  }

  static std::unique_ptr<PyFieldState> periodic(
      const alouette::SpectralGrid& grid, const std::string& fft,
      const std::string& device, py::object comm) {
    require_init("FieldState.periodic");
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
    void* opaque = extract_mpi_comm(comm, "FieldState.periodic");
    if (opaque == nullptr) {
      opaque = alouette::Runtime::mpi_comm();
    }
    const auto backend =
        alouette::make_heffte_backend(fft_kind, grid.Nx, grid.Ny, grid.Nz,
                                      opaque);
    const auto lo = backend->inbox_low();
    const auto hi = backend->inbox_high();
    return std::make_unique<PyFieldState>(
        grid, device, hi[0] - lo[0] + 1, hi[1] - lo[1] + 1,
        hi[2] - lo[2] + 1, lo[0], lo[1], lo[2]);
  }

  void set_field_global(
      const std::string& name,
      py::array_t<double, py::array::c_style | py::array::forcecast> values,
      bool previous) {
    if (values.ndim() != 3) {
      throw std::invalid_argument(
          "FieldState.set_field_global: expected a 3-D array shaped (Nz, Ny, Nx), got " +
          std::to_string(values.ndim()) + "-D");
    }
    const auto& g = state_->geometry();
    const std::array<py::ssize_t, 3> want = {g.nz, g.ny, g.nx};
    const std::array<py::ssize_t, 3> got = {values.shape(0), values.shape(1),
                                            values.shape(2)};
    if (got != want) {
      throw std::invalid_argument(
          "FieldState.set_field_global: expected global shape (" +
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
      auto edit = f.overwrite_host();
      copy_slab(edit.values().data());
      edit.commit();
    } else {
      copy_slab(f.host_data());
    }
  }

  void add_field(const std::string& name, bool with_history) {
    state_->add_field(name, with_history);
  }

  bool has_field(const std::string& name) const {
    return state_->has_field(name);
  }

  bool has_history(const std::string& name) const {
    return state_->has_history(name);
  }

  std::vector<std::string> field_names() const { return state_->field_names(); }

  void set_field_local(
      const std::string& name,
      py::array_t<double, py::array::c_style | py::array::forcecast> values,
      bool previous) {
    if (values.ndim() != 3) {
      throw std::invalid_argument(
          "FieldState.set_field_local: expected a 3-D array shaped (Nz, Ny, Nx), got " +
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
          "FieldState.set_field_local: expected local shape (" +
          std::to_string(want[0]) + ", " + std::to_string(want[1]) + ", " +
          std::to_string(want[2]) + ") but got (" + std::to_string(got[0]) +
          ", " + std::to_string(got[1]) + ", " + std::to_string(got[2]) + ")");
    }
    if (f.residency() == alouette::FieldResidency::Device) {
      auto edit = f.overwrite_host();
      std::memcpy(edit.values().data(), values.data(),
                  static_cast<std::size_t>(values.size()) * sizeof(double));
      edit.commit();
    } else {
      std::memcpy(f.host_data(), values.data(),
                  static_cast<std::size_t>(values.size()) * sizeof(double));
    }
  }

  py::array_t<double> field_snapshot(const std::string& name,
                                     bool previous) const {
    const alouette::Field<double>& f =
        previous ? state_->previous(name) : state_->current(name);
    const std::array<int, 3> s = f.shape3();
    py::array_t<double> out({s[2], s[1], s[0]});
    if (f.residency() == alouette::FieldResidency::Device) {
      auto lease = f.read_host();
      std::memcpy(out.mutable_data(), lease.values().data(),
                  static_cast<std::size_t>(out.size()) * sizeof(double));
    } else {
      std::memcpy(out.mutable_data(), f.host_data(),
                  static_cast<std::size_t>(out.size()) * sizeof(double));
    }
    return out;
  }

  void initialize_field(const std::string& name,
                        const alouette::Coefficient& coeff, double t) {
    py::gil_scoped_release release;
    state_->initialize_field(name, coeff, t);
  }

  void project(const std::string& name, const alouette::Coefficient& coeff,
               double t) {
    py::gil_scoped_release release;
    state_->project(name, coeff, t);
  }

  void copy_current_to_previous(const std::string& name) {
    alouette::Field<double>& prev = state_->previous(name);
    const alouette::Field<double>& curr = state_->current(name);
    py::gil_scoped_release release;
    prev.copy_from(curr);
  }

  void update() {
    py::gil_scoped_release release;
    state_->update();
  }

  void revert() {
    py::gil_scoped_release release;
    state_->revert();
  }

  void check_finite(py::object comm) const {
    require_init("FieldState.check_finite");
    void* opaque = extract_mpi_comm(comm, "FieldState.check_finite");
    if (opaque == nullptr) {
      opaque = alouette::Runtime::mpi_comm();
    }
    py::gil_scoped_release release;
    state_->check_finite(opaque);
  }

 private:
  alouette::ExecutionKind execution_{alouette::ExecutionKind::Host};
  std::unique_ptr<alouette::FieldState> state_;
};

py::array_t<double> effective_tensor_numpy(
    const alouette::HomogenizationProblem& prob) {
  const auto& vals = prob.last_effective_tensor();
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

py::array_t<double> derived_field_from_state(
    const alouette::Model& model, const std::string& name,
    const PyFieldState& py_state,
    std::optional<std::vector<std::string>> fields, bool previous) {
  const alouette::FieldState& fs = py_state.state();
  const int nf = model.n_fields();
  if (nf <= 0) {
    throw std::invalid_argument("Model.derived_field: model '" + model.name() +
                                "' declares no fields");
  }

  std::vector<std::string> resolved;
  if (fields.has_value()) {
    if (static_cast<int>(fields->size()) != nf) {
      throw std::invalid_argument(
          "Model.derived_field: model '" + model.name() + "' declares " +
          std::to_string(nf) + " field(s) but fields lists " +
          std::to_string(fields->size()) + " field(s)");
    }
    resolved = std::move(*fields);
  } else {
    bool all_default_present = true;
    std::vector<std::string> default_names;
    default_names.reserve(static_cast<std::size_t>(nf));
    for (int a = 0; a < nf; ++a) {
      std::string dname = model.field_name(a);
      if (!fs.has_field(dname)) {
        all_default_present = false;
        break;
      }
      default_names.push_back(std::move(dname));
    }
    if (all_default_present) {
      resolved = std::move(default_names);
    } else {
      const std::vector<std::string> all_names = fs.field_names();
      if (static_cast<int>(all_names.size()) == nf) {
        resolved = all_names;
      } else {
        throw std::invalid_argument(
            "Model.derived_field: model '" + model.name() + "' declares " +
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
    if (!fs.has_field(fname)) {
      throw std::invalid_argument(
          "Model.derived_field: FieldState has no field '" + fname + "'");
    }
    if (previous && !fs.has_history(fname)) {
      throw std::invalid_argument("Model.derived_field: FieldState field '" +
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
        staged.back().copy_from(*src);
        us.push_back(std::cref(staged.back()));
      } else {
        us.push_back(std::cref(*src));
      }
    }
    ok = model.derived_field(name, us, scratch);
  }
  if (!ok) {
    throw std::invalid_argument("Model.derived_field: model '" + model.name() +
                                "' does not provide '" + name + "'");
  }
  const std::array<int, 3> shape3 = scratch.shape3();
  py::array_t<double> out({shape3[2], shape3[1], shape3[0]});
  std::memcpy(out.mutable_data(), scratch.host_data(),
              static_cast<std::size_t>(out.size()) * sizeof(double));
  return out;
}
/// \endcond

}  // namespace

/**
 * \brief Register composable multiphysics classes and functions on the module.
 * \param m The pybind11 module to register the bindings on.
 */
void bind_problems(py::module_& m) {
  // ---- Parameters ---------------------------------------------------------
  py::class_<alouette::Parameters>(
      m, "Parameters",
      "Typed, deterministic key-value parameter container (sorted keys, JSON "
      "round-trippable).")
      .def(py::init<>())
      .def("set_double",
           [](alouette::Parameters& p, const std::string& key, double value) {
             p.set(key, value);
           },
           py::arg("key"), py::arg("value"))
      .def("set_int",
           [](alouette::Parameters& p, const std::string& key, int value) {
             p.set(key, value);
           },
           py::arg("key"), py::arg("value"))
      .def("set_bool",
           [](alouette::Parameters& p, const std::string& key, bool value) {
             p.set(key, value);
           },
           py::arg("key"), py::arg("value"))
      .def("set_str",
           [](alouette::Parameters& p, const std::string& key,
              const std::string& value) { p.set(key, value); },
           py::arg("key"), py::arg("value"))
      .def("set_vector_double",
           [](alouette::Parameters& p, const std::string& key,
              const std::vector<double>& value) { p.set(key, value); },
           py::arg("key"), py::arg("value"))
      .def("set_vector_str",
           [](alouette::Parameters& p, const std::string& key,
              const std::vector<std::string>& value) { p.set(key, value); },
           py::arg("key"), py::arg("value"))
      .def("set_parameters",
           [](alouette::Parameters& p, const std::string& key,
              const alouette::Parameters& value) { p.set(key, value); },
           py::arg("key"), py::arg("value"))
      .def("get_double", &alouette::Parameters::get_double, py::arg("key"))
      .def("get_double_or", &alouette::Parameters::get_double_or, py::arg("key"),
           py::arg("fallback"))
      .def("get_int",
           [](const alouette::Parameters& p, const std::string& key) {
             return p.get<int>(key);
           },
           py::arg("key"))
      .def("get_bool",
           [](const alouette::Parameters& p, const std::string& key) {
             return p.get<bool>(key);
           },
           py::arg("key"))
      .def("get_str",
           [](const alouette::Parameters& p, const std::string& key) {
             return p.get<std::string>(key);
           },
           py::arg("key"))
      .def("get_vector_double",
           [](const alouette::Parameters& p, const std::string& key) {
             return p.get<std::vector<double>>(key);
           },
           py::arg("key"))
      .def("get_vector_str",
           [](const alouette::Parameters& p, const std::string& key) {
             return p.get<std::vector<std::string>>(key);
           },
           py::arg("key"))
      .def("get_parameters", &alouette::Parameters::sub, py::arg("key"),
           py::return_value_policy::copy)
      .def("has", &alouette::Parameters::contains, py::arg("key"))
      .def("contains", &alouette::Parameters::contains, py::arg("key"))
      .def("keys", &alouette::Parameters::keys)
      .def("empty", &alouette::Parameters::empty)
      .def("size", &alouette::Parameters::size)
      .def("merge", &alouette::Parameters::merge, py::arg("overrides"))
      .def("apply_override", &alouette::Parameters::apply_override,
           py::arg("dotted_key"), py::arg("raw_value"))
      .def("to_json_string", &alouette::Parameters::to_json_string)
      .def_static("from_json_string", &alouette::Parameters::from_json_string,
                  py::arg("json_text"))
      .def("verify_rank_agreement",
           [](const alouette::Parameters& p, py::object comm) {
             require_init("Parameters.verify_rank_agreement");
             void* opaque =
                 extract_mpi_comm(comm, "Parameters.verify_rank_agreement");
             if (opaque == nullptr) {
               opaque = alouette::Runtime::mpi_comm();
             }
             py::gil_scoped_release release;
             p.verify_rank_agreement(opaque);
           },
           py::arg("comm") = py::none())
      .def("__contains__", &alouette::Parameters::contains, py::arg("key"))
      .def("__len__", &alouette::Parameters::size)
      .def("__eq__",
           [](const alouette::Parameters& a, const alouette::Parameters& b) {
             return a == b;
           })
      .def("__repr__", [](const alouette::Parameters& p) {
        return "Parameters(" + p.to_json_string() + ")";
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
      .def("eval_point", &alouette::Coefficient::eval_point, py::arg("x"),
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
             require_init("BoundaryGrid");
             void* opaque = extract_mpi_comm(comm, "BoundaryGrid");
             if (opaque == nullptr) {
               opaque = alouette::Runtime::mpi_comm();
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
      .def("cell_measure", &alouette::core::BoundaryGrid::cell_measure)
      .def("x_origin", &alouette::core::BoundaryGrid::x_origin)
      .def("y_origin", &alouette::core::BoundaryGrid::y_origin)
      .def("global_cell_count",
           &alouette::core::BoundaryGrid::global_cell_count)
      .def("x_center", &alouette::core::BoundaryGrid::x_center, py::arg("i"))
      .def("y_center", &alouette::core::BoundaryGrid::y_center, py::arg("j"))
      .def("rank", &alouette::core::BoundaryGrid::rank)
      .def("size", &alouette::core::BoundaryGrid::size)
      .def("local_y0", &alouette::core::BoundaryGrid::local_y0)
      .def("local_ny", &alouette::core::BoundaryGrid::local_ny)
      .def("local_x0", &alouette::core::BoundaryGrid::local_x0)
      .def("local_nx", &alouette::core::BoundaryGrid::local_nx);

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
      .def("local_shape", &PyFieldState::local_shape)
      .def("local_origin", &PyFieldState::local_origin)
      .def_static("periodic", &PyFieldState::periodic, py::arg("grid"),
                  py::arg("fft") = std::string("r2c"),
                  py::arg("device") = std::string("host"),
                  py::arg("comm") = py::none(),
                  "Construct a periodic FieldState matched to heFFTe's pencil "
                  "slab for the given grid, FFT kind, and MPI communicator.")
      .def("add_field", &PyFieldState::add_field, py::arg("name"),
           py::arg("with_history") = true)
      .def("register_field", &PyFieldState::add_field, py::arg("name"),
           py::arg("with_history") = true)
      .def("has_field", &PyFieldState::has_field, py::arg("name"))
      .def("has_history", &PyFieldState::has_history, py::arg("name"))
      .def("field_names", &PyFieldState::field_names)
      .def("set_field_local", &PyFieldState::set_field_local, py::arg("name"),
           py::arg("values"), py::arg("previous") = false)
      .def("set_field_global", &PyFieldState::set_field_global, py::arg("name"),
           py::arg("values"), py::arg("previous") = false)
      .def("field_snapshot", &PyFieldState::field_snapshot, py::arg("name"),
           py::arg("previous") = false)
      .def("initialize_field", &PyFieldState::initialize_field, py::arg("name"),
           py::arg("coeff"), py::arg("t") = 0.0)
      .def("project", &PyFieldState::project, py::arg("name"), py::arg("coeff"),
           py::arg("t") = 0.0)
      .def("copy_current_to_previous", &PyFieldState::copy_current_to_previous,
           py::arg("name"))
      .def("update", &PyFieldState::update)
      .def("revert", &PyFieldState::revert)
      .def("check_finite", &PyFieldState::check_finite,
           py::arg("comm") = py::none());

  // Attach the FieldState overload onto the existing Model registration.
  auto model_cls = m.attr("Model");
  py::class_<alouette::Model, std::unique_ptr<alouette::Model>>(model_cls)
      .def("derived_field", &derived_field_from_state, py::arg("name"),
           py::arg("state"), py::arg("fields") = std::nullopt,
           py::arg("previous") = false,
           "Recover a derived field directly from a FieldState. When `fields` "
           "is omitted, resolves the model's field_name(a) entries if all are "
           "present, or all FieldState fields in insertion order when the "
           "count matches model.n_fields(); otherwise pass `fields=[...]` "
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
      .def_readonly("metrics", &alouette::FieldStateCheckpointInfo::metrics);

  m.def("save_field_state_h5",
        [](const std::string& path, const PyFieldState& state, double t,
           double dt, const alouette::Parameters& metrics, py::object comm) {
          require_init("save_field_state_h5");
          void* opaque = extract_mpi_comm(comm, "save_field_state_h5");
          if (opaque == nullptr) {
            opaque = alouette::Runtime::mpi_comm();
          }
          py::gil_scoped_release release;
          alouette::save_field_state_h5(path, state.state(), t, dt, metrics,
                                        opaque);
        },
        py::arg("path"), py::arg("state"), py::arg("t"), py::arg("dt"),
        py::arg("metrics") = alouette::Parameters{},
        py::arg("comm") = py::none(),
        "COLLECTIVE. Write a full FieldState (current + previous) to parallel "
        "HDF5.");

  m.def("load_field_state_h5",
        [](const std::string& path, PyFieldState& state, py::object comm) {
          require_init("load_field_state_h5");
          void* opaque = extract_mpi_comm(comm, "load_field_state_h5");
          if (opaque == nullptr) {
            opaque = alouette::Runtime::mpi_comm();
          }
          py::gil_scoped_release release;
          return alouette::load_field_state_h5(path, state.state(), opaque);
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
             require_init("VtiPostProcessing");
             void* opaque = extract_mpi_comm(comm, "VtiPostProcessing");
             if (opaque == nullptr) {
               opaque = alouette::Runtime::mpi_comm();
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
             require_init("CheckpointPostProcessing");
             void* opaque = extract_mpi_comm(comm, "CheckpointPostProcessing");
             if (opaque == nullptr) {
               opaque = alouette::Runtime::mpi_comm();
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
             require_init("CsvDiagnosticsPostProcessing");
             void* opaque =
                 extract_mpi_comm(comm, "CsvDiagnosticsPostProcessing");
             if (opaque == nullptr) {
               opaque = alouette::Runtime::mpi_comm();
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
      .def("set_solver_parameters", &alouette::Problem::set_solver_parameters,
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
      .def("add_post_processing",
           [](alouette::Problem& prob,
              std::shared_ptr<alouette::PostProcessing> pp) {
             prob.add_post_processing(
                 std::make_unique<ForwardingPostProcessing>(std::move(pp)));
           },
           py::arg("pp"), py::keep_alive<1, 2>())
      .def("execute_post_processings",
           [](alouette::Problem& prob, const PyFieldState& state, double t,
              double dt) {
             py::gil_scoped_release release;
             prob.execute_post_processings(state.state(), t, dt);
           },
           py::arg("state"), py::arg("t"), py::arg("dt"))
      .def("last_report", &alouette::Problem::last_report,
           py::return_value_policy::copy);

  py::class_<alouette::SpectralEvolutionProblem, alouette::Problem,
             std::shared_ptr<alouette::SpectralEvolutionProblem>>(
      m, "SpectralEvolutionProblem",
      "Periodic Fourier-spectral evolution problem wrapping time integrators.")
      .def(py::init([](std::string name, const alouette::SpectralGrid& grid,
                       const std::string& device, py::object comm) {
             require_init("SpectralEvolutionProblem");
             void* opaque = extract_mpi_comm(comm, "SpectralEvolutionProblem");
             if (opaque == nullptr) {
               opaque = alouette::Runtime::mpi_comm();
             }
             const auto execution =
                 parse_problem_device(device, "SpectralEvolutionProblem");
             return make_live_shared(new alouette::SpectralEvolutionProblem(
                 std::move(name), grid, execution, opaque));
           }),
           py::arg("name"), py::arg("grid"),
           py::arg("device") = std::string("host"),
           py::arg("comm") = py::none(), py::keep_alive<1, 5>())
      .def("set_model",
           [](alouette::SpectralEvolutionProblem& prob,
              const std::string& model_name,
              const std::vector<std::string>& field_names) {
             auto model_unique = alouette::make_physics(model_name);
             std::shared_ptr<alouette::Model> model(std::move(model_unique));
             prob.set_model(std::move(model), field_names);
           },
           py::arg("model"),
           py::arg("field_names") = std::vector<std::string>{})
      .def("set_model",
           [](alouette::SpectralEvolutionProblem& prob, py::object model_obj,
              const std::vector<std::string>& field_names) {
             if (!py::isinstance<alouette::Model>(model_obj)) {
               throw std::invalid_argument(
                   "SpectralEvolutionProblem.set_model: expected a Model "
                   "instance or registered model name string");
             }
             auto* raw = model_obj.cast<alouette::Model*>();
             std::shared_ptr<alouette::Model> borrowed(
                 raw, [](alouette::Model*) {});
             prob.set_model(std::move(borrowed), field_names);
           },
           py::arg("model"),
           py::arg("field_names") = std::vector<std::string>{},
           py::keep_alive<1, 2>())
      .def("set_time_integrator",
           &alouette::SpectralEvolutionProblem::set_time_integrator,
           py::arg("scheme"), py::arg("params") = alouette::Parameters{})
      .def("lyapunov", [](const alouette::SpectralEvolutionProblem& prob) {
        py::gil_scoped_release release;
        return prob.lyapunov();
      });

  py::class_<alouette::BoundaryEvolutionProblem, alouette::Problem,
             std::shared_ptr<alouette::BoundaryEvolutionProblem>>(
      m, "BoundaryEvolutionProblem",
      "Generic 2D mixed-boundary semi-implicit diffusion-reaction problem.")
      .def(py::init([](std::string name,
                       const alouette::core::BoundaryGrid& grid,
                       std::string target_field, const std::string& device) {
             require_init("BoundaryEvolutionProblem");
             const auto execution =
                 parse_problem_device(device, "BoundaryEvolutionProblem");
             return make_live_shared(new alouette::BoundaryEvolutionProblem(
                 std::move(name), grid, std::move(target_field), execution));
           }),
           py::arg("name"), py::arg("grid"), py::arg("target_field"),
           py::arg("device") = std::string("host"), py::keep_alive<1, 3>())
      .def("set_diffusivity",
           static_cast<void (alouette::BoundaryEvolutionProblem::*)(double)>(
               &alouette::BoundaryEvolutionProblem::set_diffusivity),
           py::arg("constant_D"))
      .def("set_diffusivity",
           static_cast<void (alouette::BoundaryEvolutionProblem::*)(
               std::shared_ptr<const alouette::Coefficient>)>(
               &alouette::BoundaryEvolutionProblem::set_diffusivity),
           py::arg("coeff"))
      .def("set_reaction", &alouette::BoundaryEvolutionProblem::set_reaction,
           py::arg("coeff"))
      .def("set_mass_scale", &alouette::BoundaryEvolutionProblem::set_mass_scale,
           py::arg("c") = 1.0)
      .def("add_boundary_condition",
           &alouette::BoundaryEvolutionProblem::add_boundary_condition,
           py::arg("bc"));

  py::class_<alouette::SteadyConductionProblem, alouette::Problem,
             std::shared_ptr<alouette::SteadyConductionProblem>>(
      m, "SteadyConductionProblem",
      "Generic 2D mixed-boundary steady conduction problem -div(k grad T) = S.")
      .def(py::init([](std::string name,
                       const alouette::core::BoundaryGrid& grid,
                       std::string target_field, const std::string& device) {
             require_init("SteadyConductionProblem");
             const auto execution =
                 parse_problem_device(device, "SteadyConductionProblem");
             return make_live_shared(new alouette::SteadyConductionProblem(
                 std::move(name), grid, std::move(target_field), execution));
           }),
           py::arg("name"), py::arg("grid"),
           py::arg("target_field") = std::string("T"),
           py::arg("device") = std::string("host"), py::keep_alive<1, 3>())
      .def("set_conductivity",
           &alouette::SteadyConductionProblem::set_conductivity,
           py::arg("coeff"))
      .def("set_conductivity_field",
           static_cast<void (alouette::SteadyConductionProblem::*)(
               const std::string&)>(
               &alouette::SteadyConductionProblem::set_conductivity_field),
           py::arg("field_name"))
      .def("set_conductivity_field",
           static_cast<void (alouette::SteadyConductionProblem::*)(
               const std::string&,
               std::shared_ptr<const alouette::Coefficient>)>(
               &alouette::SteadyConductionProblem::set_conductivity_field),
           py::arg("field_name"), py::arg("law"))
      .def("set_source", &alouette::SteadyConductionProblem::set_source,
           py::arg("coeff"))
      .def("set_source_field",
           &alouette::SteadyConductionProblem::set_source_field,
           py::arg("field_name"))
      .def("add_boundary_condition",
           &alouette::SteadyConductionProblem::add_boundary_condition,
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
             require_init("HomogenizationProblem");
             void* opaque = extract_mpi_comm(comm, "HomogenizationProblem");
             if (opaque == nullptr) {
               opaque = alouette::Runtime::mpi_comm();
             }
             const auto execution =
                 parse_problem_device(device, "HomogenizationProblem");
             return make_live_shared(new alouette::HomogenizationProblem(
                 std::move(name), grid, kind, execution, opaque));
           }),
           py::arg("name"), py::arg("grid"), py::arg("kind"),
           py::arg("device") = std::string("host"),
           py::arg("comm") = py::none(), py::keep_alive<1, 6>())
      .def("set_phase_field", &alouette::HomogenizationProblem::set_phase_field,
           py::arg("field_name"), py::arg("phi_phase0") = 0.0,
           py::arg("phi_phase1") = 1.0)
      .def("set_scalar_map", &alouette::HomogenizationProblem::set_scalar_map,
           py::arg("rule"), py::arg("prop0"), py::arg("prop1"))
      .def("set_elastic_isotropic_phases",
           &alouette::HomogenizationProblem::set_elastic_isotropic_phases,
           py::arg("E0"), py::arg("nu0"), py::arg("E1"), py::arg("nu1"))
      .def("set_cadence", &alouette::HomogenizationProblem::set_cadence,
           py::arg("every_steps"))
      .def("set_mgis_host_only_guard",
           &alouette::HomogenizationProblem::set_mgis_host_only_guard,
           py::arg("active"))
      .def("last_effective_tensor", &effective_tensor_numpy,
           "Effective tensor from the most recent evaluated step: (3, 3) for "
           "Thermal, (6, 6) for Elastic, or empty (0,) before first solve.");

  // ---- Couplings ----------------------------------------------------------
  py::class_<alouette::StaggeredCoupling>(
      m, "StaggeredCoupling",
      "Single-sweep transactional staggered coupling driver.")
      .def(py::init([](py::object comm) {
             require_init("StaggeredCoupling");
             void* opaque = extract_mpi_comm(comm, "StaggeredCoupling");
             if (opaque == nullptr) {
               opaque = alouette::Runtime::mpi_comm();
             }
             return std::make_unique<alouette::StaggeredCoupling>(opaque);
           }),
           py::arg("comm") = py::none(), py::keep_alive<1, 2>())
      .def("add_problem", &alouette::StaggeredCoupling::add_problem,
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
      .def("execute_post_processings",
           [](alouette::StaggeredCoupling& c, const PyFieldState& state,
              double t, double dt) {
             py::gil_scoped_release release;
             c.execute_post_processings(state.state(), t, dt);
           },
           py::arg("state"), py::arg("t"), py::arg("dt"));

  py::class_<alouette::PicardCoupling>(
      m, "PicardCoupling",
      "Fixed-point Picard coupling driver with collective L2 convergence.")
      .def(py::init([](py::object comm, int max_iters, double rtol) {
             require_init("PicardCoupling");
             void* opaque = extract_mpi_comm(comm, "PicardCoupling");
             if (opaque == nullptr) {
               opaque = alouette::Runtime::mpi_comm();
             }
             return std::make_unique<alouette::PicardCoupling>(opaque, max_iters,
                                                            rtol);
           }),
           py::arg("comm") = py::none(), py::arg("max_iters") = 10,
           py::arg("rtol") = 1e-6, py::keep_alive<1, 2>())
      .def("add_problem", &alouette::PicardCoupling::add_problem,
           py::arg("problem"), py::keep_alive<1, 2>())
      .def("max_iters", &alouette::PicardCoupling::max_iters)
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
      .def("execute_post_processings",
           [](alouette::PicardCoupling& c, const PyFieldState& state, double t,
              double dt) {
             py::gil_scoped_release release;
             c.execute_post_processings(state.state(), t, dt);
           },
           py::arg("state"), py::arg("t"), py::arg("dt"));

  // ---- Opt-in physics plugin registry / JIT -------------------------------
  m.def("registered_physics_names", &alouette::registered_physics_names,
        "Sorted list of registered and built-in physics model names.");
  m.def("physics_plugin_cache_dir", &alouette::physics_plugin_cache_dir,
        "Default directory for cached JIT-compiled physics plugins.");
  m.def("compute_physics_cache_key", &alouette::compute_physics_cache_key,
        py::arg("json_spec"), py::arg("abi_stamp") = std::string(),
        "Deterministic 32-hex cache key for a JSON physics specification.");
  m.def("load_physics",
        [](const std::string& path, const std::string& name,
           const alouette::Parameters& overrides) {
          py::gil_scoped_release release;
          return alouette::load_physics(path, name, overrides);
        },
        py::arg("path"), py::arg("name") = std::string(),
        py::arg("overrides") = alouette::Parameters{},
        "Load a compiled physics plugin shared library with optional runtime "
        "parameter overrides.");
  m.def("compile_physics",
        [](const std::string& json_spec, const alouette::Parameters& overrides,
           py::object comm, const std::string& cache_dir,
           const std::string& cxx_compiler, const std::string& codegen_python,
           const std::string& codegen_script, const std::string& include_dir) {
          void* opaque = nullptr;
          if (!comm.is_none()) {
            opaque = extract_mpi_comm(comm, "compile_physics");
          } else if (alouette::Runtime::usable()) {
            opaque = alouette::Runtime::mpi_comm();
          }
          alouette::JitCompileOptions opts;
          opts.cache_dir = cache_dir;
          opts.cxx_compiler = cxx_compiler;
          opts.codegen_python = codegen_python;
          opts.codegen_script = codegen_script;
          opts.include_dir = include_dir;
          py::gil_scoped_release release;
          return alouette::compile_physics(json_spec, overrides, opaque, opts);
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
