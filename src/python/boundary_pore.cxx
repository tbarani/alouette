// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file boundary_pore.cxx
 * \brief Native mixed-boundary pore stepping, local state transfer and output.
 * \author Tommaso Barani
 */
#include "bindings.h"
#include "../core/MpiComm.h"
#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Collective.h"
#include "alouette/io/BoundaryPoreIO.h"
#include "alouette/thermal/BoundaryConduction.h"

#include <pybind11/stl.h>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace py = pybind11;

namespace alouette::python {
/// \cond INTERNAL
namespace {
using core::BoundaryGrid;
using time::BoundaryPoreSolver;
using time::BoundaryPoreState;
using time::BoundaryPoreStepParams;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

#define GRID_PROPERTY(name) \
      .def_property_readonly(#name, [](const BoundaryGrid& g) { \
        require_init("BoundaryGrid"); return g.name(); })
#define STEP_PARAM(name) .def_readwrite(#name, &BoundaryPoreStepParams::name)

MPI_Comm mpi(const BoundaryGrid& grid) {
  // Sanctioned opaque communicator boundary, not a data-pointer cast.
  return core::to_mpi_comm(grid.communicator());
}

void check(const BoundaryGrid& grid, bool ok, const std::string& message) {
  const auto why = core::collective_failure(ok, message, grid.communicator());
  if (!why.empty()) throw std::invalid_argument(why);
}

void same_text(const BoundaryGrid& grid, const std::string& text) {
  int n = grid.rank() == 0 ? static_cast<int>(text.size()) : 0;
  MPI_Bcast(&n, 1, MPI_INT, 0, mpi(grid));
  std::string root = grid.rank() == 0 ? text : std::string(n, '\0');
  MPI_Bcast(root.data(), n, MPI_CHAR, 0, mpi(grid));
  check(grid, text == root, "boundary-pore collective argument differs across ranks");
}

// Python conversion itself can fail on ONE rank; never let pybind11 convert
// arrays/dicts before entering this coordinated validation boundary.
template<class Fn>
void transfer(const BoundaryGrid& grid, Fn&& fn) {
  std::string why;
  try { fn(); }
  catch (const std::exception& error) { why = error.what(); }
  check(grid, why.empty(), why);
}

void read_array(const py::handle& object, Field<double>& field) {
  const auto a = Array::ensure(object);
  if (!a) throw std::invalid_argument("expected a numeric float64-convertible array");
  const auto shape = field.shape3();
  if (a.ndim() != 3 || a.shape(0) != shape[2] ||
      a.shape(1) != shape[1] || a.shape(2) != shape[0])
    throw std::invalid_argument("expected local shape (1, local_ny, nx)");
  std::copy_n(a.data(), field.size(), field.host_data());
}

py::array_t<double> copy_array(const Field<double>& field) {
  const auto s = field.shape3();
  py::array_t<double> result(std::vector<py::ssize_t>{s[2], s[1], s[0]});
  if (field.residency() == FieldResidency::Cuda) {
    const auto source = field.read_host();
    std::copy(source.values().begin(), source.values().end(), result.mutable_data());
  } else {
    std::copy_n(field.host_data(), field.size(), result.mutable_data());
  }
  return result;
}

const Field<double>& named_field(const BoundaryPoreSolver& solver,
                                 const std::string& name) {
  if (name == "phi") return solver.phi();
  if (name == "T") return solver.temperature();
  if (name == "psi") return solver.psi();
  if (name == "rho") return solver.rho();
  throw std::invalid_argument("field name must be phi, T, psi or rho");
}

DeviceTransport parse_boundary_transport(const std::string& transport) {
  if (transport.empty() || transport == "staged") {
    return DeviceTransport::Staged;
  }
  if (transport == "aware") {
    return DeviceTransport::Aware;
  }
  throw std::invalid_argument("BoundaryPoreSolver: unknown transport '" + transport +
                              "' (expected 'staged' or 'aware')");
}

class PyBoundaryPore {
 public:
  PyBoundaryPore(const BoundaryGrid& grid, const PoreMigration& model,
                 const BoundaryPoreStepParams& params, const std::string& device,
                 const std::string& transport) {
    require_init("BoundaryPoreSolver");
    same_text(grid, device);
    same_text(grid, transport);
    check(grid, device == "host" || device == "device" || device == "cuda",
          "device must be 'host', 'device', or 'cuda'");
    DeviceTransport parsed_transport = DeviceTransport::Staged;
    transfer(grid, [&] { parsed_transport = parse_boundary_transport(transport); });
    const ExecutionKind exec_kind =
        (device == "device" || device == "cuda") ? ExecutionKind::Device : ExecutionKind::Host;
    solver_ = std::make_unique<BoundaryPoreSolver>(grid, model, params, exec_kind,
                                                   parsed_transport);
    same_text(grid, boundary_pore_checkpoint_identity(*solver_));
    live_object_inc();
  }
  ~PyBoundaryPore() { live_object_dec(); }
  PyBoundaryPore(const PyBoundaryPore&) = delete;
  PyBoundaryPore& operator=(const PyBoundaryPore&) = delete;

  BoundaryPoreSolver& solver() {
    require_init("BoundaryPoreSolver");
    return *solver_;
  }
  const BoundaryPoreSolver& solver() const {
    require_init("BoundaryPoreSolver");
    return *solver_;
  }

 private:
  std::unique_ptr<BoundaryPoreSolver> solver_;
};

py::dict snapshot(const PyBoundaryPore& self) {
  const auto state = self.solver().snapshot();
  py::dict result;
  result["time"] = state.time;
  result["phi"] = copy_array(state.phi);
  result["T"] = copy_array(state.temperature);
  result["psi"] = copy_array(state.psi);
  result["rho"] = copy_array(state.rho);
  result["phi_old"] = copy_array(state.phi_history);
  result["T_old"] = copy_array(state.temperature_history);
  result["psi_old"] = copy_array(state.psi_history);
  return result;
}

void restore(PyBoundaryPore& self, const py::object& object) {
  auto& s = self.solver();
  BoundaryPoreState state(s.grid());
  transfer(s.grid(), [&] {
    const auto d = py::cast<py::dict>(object);
    state.time = py::cast<double>(d["time"]);
    read_array(d["phi"], state.phi);
    read_array(d["T"], state.temperature);
    read_array(d["psi"], state.psi);
    read_array(d["phi_old"], state.phi_history);
    read_array(d["T_old"], state.temperature_history);
    read_array(d["psi_old"], state.psi_history);
    // rho is deliberately ignored: the C++ transaction reconstructs it.
  });
  s.restore_state(state);
}

py::object gather(const PyBoundaryPore& self, const std::string& name) {
  const auto& s = self.solver();
  const auto& g = s.grid();
  transfer(g, [&] { (void)named_field(s, name); });
  same_text(g, name);
  check(g, static_cast<double>(g.nx()) * g.ny() <= std::numeric_limits<int>::max(),
        "gather exceeds MPI int count; use distributed output instead");
  py::array_t<double> result;
  std::vector<int> counts(g.size()), offsets(g.size());
  for (int r = 0; r < g.size(); ++r) {
    counts[r] = g.nx() * BoundaryGrid::block_count(g.ny(), g.size(), r);
    offsets[r] = g.nx() * BoundaryGrid::block_start(g.ny(), g.size(), r);
  }
  transfer(g, [&] {
    if (g.rank() == 0)
      result = py::array_t<double>(std::vector<py::ssize_t>{1, g.ny(), g.nx()});
  });
  const auto& field = named_field(s, name);
  auto gather_from = [&](const double* values) {
    MPI_Gatherv(values, counts[g.rank()], MPI_DOUBLE,
              g.rank() == 0 ? result.mutable_data() : nullptr, counts.data(),
              offsets.data(), MPI_DOUBLE, 0, mpi(g));
  };
  if (field.residency() == FieldResidency::Cuda) {
    std::unique_ptr<Field<double>> stage;
    transfer(g, [&] {
      stage = std::make_unique<Field<double>>("CUDA boundary-pore gather", g.nx(), g.local_ny());
      stage->copy_from(field);
    });
    gather_from(stage->host_data());
  } else {
    gather_from(field.host_data());
  }
  return g.rank() == 0 ? py::object(result) : py::none();
}

void prepare_heat(PyBoundaryPore& self) {
  self.solver().prepare_initial_heat();
}

py::dict diagnostics(const PyBoundaryPore& self) {
  const auto& s = self.solver();
  const auto global = s.pore_moments();
  py::dict d;
  d["time"] = s.time();
  d["centroid_x"] = global[0] > 0 ? global[1] / global[0] : 0;
  d["centroid_y"] = global[0] > 0 ? global[2] / global[0] : 0;
  d["pore_weight"] = global[0];
  d["pore_area"] = global[3];
  d["phi_res"] = s.phi_residual();
  d["T_res"] = s.temperature_residual();
  d["psi_res"] = s.psi_residual();
  d["latent_heat"] = s.latent_heat_integral();
  d["heat_balance"] = s.thermal_balance_error();
  d["potential_budget"] = s.potential_reservoir_budget();
  d["newton_iterations"] = s.newton_iterations();
  d["krylov_iterations"] = s.krylov_iterations();
  return d;
}

class PyBoundaryOutput {
 public:
  PyBoundaryOutput(const std::string& directory, const std::string& label,
                   PyBoundaryPore& owner) : owner_(owner) {
    auto& s = owner_.solver();
    same_text(s.grid(), directory);
    same_text(s.grid(), label);
    series_ = std::make_unique<OutputSeries>(
        directory, label, output_grid(s.grid()), s.grid().communicator());
    series_->add("phi", s.phi()).add("T", s.temperature())
        .add("psi", s.psi()).add("rho", s.rho());
    live_object_inc();
  }
  ~PyBoundaryOutput() { live_object_dec(); }
  PyBoundaryOutput(const PyBoundaryOutput&) = delete;
  PyBoundaryOutput& operator=(const PyBoundaryOutput&) = delete;
  void write() {
    series_->write(owner_.solver().time());
  }
  std::string collector_path() const {
    require_init("BoundaryPoreOutput");
    return series_->collector_path();
  }

 private:
  PyBoundaryPore& owner_;
  std::unique_ptr<OutputSeries> series_;
};
} // namespace
/// \endcond

/**
 * \brief Register the native boundary-pore solver, value types and output.
 * \param m The Python module, after PoreMigration registration.
 */
void bind_boundary_pore(py::module_& m) {
  py::class_<BoundaryGrid>(m, "BoundaryGrid",
      "Cell-centred Cartesian rectangle, distributed in non-wrapping y slabs.")
      .def(py::init([](int nx, int ny, double lx, double ly, double x0, double y0) {
        require_init("BoundaryGrid");
        // The C++ grid's validation is local: coordinate it here before a
        // Python caller proceeds to collective solver construction.
        std::unique_ptr<BoundaryGrid> grid;
        core::collective_guard(Runtime::mpi_comm(), "BoundaryGrid", [&] {
          if (!std::isfinite(x0) || !std::isfinite(y0))
            throw std::invalid_argument("BoundaryGrid origins must be finite");
          grid = std::make_unique<BoundaryGrid>(nx, ny, lx, ly, Runtime::mpi_comm(), x0, y0);
        });
        const double values[] = {static_cast<double>(nx), static_cast<double>(ny), lx, ly, x0, y0};
        double lo[6], hi[6];
        MPI_Allreduce(values, lo, 6, MPI_DOUBLE, MPI_MIN, mpi(*grid));
        MPI_Allreduce(values, hi, 6, MPI_DOUBLE, MPI_MAX, mpi(*grid));
        check(*grid, std::equal(lo, lo + 6, hi), "BoundaryGrid geometry differs across ranks");
        return grid;
      }), py::arg("nx"), py::arg("ny"), py::arg("lx"), py::arg("ly"),
          py::arg("x_origin") = 0.0, py::arg("y_origin") = 0.0,
          "Collective on the runtime communicator; geometry must agree on every rank.")
      GRID_PROPERTY(nx) GRID_PROPERTY(ny) GRID_PROPERTY(lx) GRID_PROPERTY(ly)
      GRID_PROPERTY(hx) GRID_PROPERTY(hy) GRID_PROPERTY(x_origin) GRID_PROPERTY(y_origin)
      GRID_PROPERTY(local_y0) GRID_PROPERTY(local_ny)
#undef GRID_PROPERTY
      ;
  py::enum_<time::BoundaryPoreScheme>(m, "BoundaryPoreScheme")
      .value("LaggedV1", time::BoundaryPoreScheme::LaggedV1)
      .value("JointTest6", time::BoundaryPoreScheme::JointTest6);
  py::enum_<time::PotentialTheta>(m, "PotentialTheta")
      .value("Lagged", time::PotentialTheta::Lagged)
      .value("Trial", time::PotentialTheta::Trial);
  py::enum_<time::SchurPreconditioner>(m, "SchurPreconditioner")
      .value("Jacobi", time::SchurPreconditioner::Jacobi)
      .value("Spectral", time::SchurPreconditioner::Spectral);
  py::class_<BoundaryPoreStepParams>(m, "BoundaryPoreStepParams")
      .def(py::init<>())
      STEP_PARAM(t_bottom) STEP_PARAM(t_top) STEP_PARAM(dt) STEP_PARAM(max_iter)
      STEP_PARAM(rtol) STEP_PARAM(atol) STEP_PARAM(stabilization)
      STEP_PARAM(potential_theta) STEP_PARAM(scheme) STEP_PARAM(newton_max_iter)
      STEP_PARAM(newton_rtol) STEP_PARAM(newton_atol) STEP_PARAM(krylov_max_iter)
      STEP_PARAM(krylov_restart) STEP_PARAM(krylov_rtol) STEP_PARAM(fgmres_cgs2)
      STEP_PARAM(line_search_max_backtracks)
      STEP_PARAM(schur_max_iter) STEP_PARAM(schur_rtol) STEP_PARAM(schur_pc)
#undef STEP_PARAM
      ;
  py::class_<PyBoundaryPore>(m, "BoundaryPoreSolver",
      "Transactional native FV pore solver. State arrays are owned copies, never live views.")
      .def(py::init<const BoundaryGrid&, const PoreMigration&, const BoundaryPoreStepParams&,
                    const std::string&, const std::string&>(),
           py::arg("grid"), py::arg("model"), py::arg("params"), py::arg("device") = "host",
           py::arg("transport") = "staged",
           py::keep_alive<1, 3>(),
           "Collective; model is kept alive. Controls are copied. "
           "transport is 'staged' (default) or 'aware' (requires device='device' or 'cuda').")
      .def("execution", [](const PyBoundaryPore& self) {
        return self.solver().execution() == ExecutionKind::Cuda ? "cuda" : "host";
      })
      .def("step", [](PyBoundaryPore& self) { self.solver().step(); }, "Collective accepted step.")
      .def("time", [](const PyBoundaryPore& self) { return self.solver().time(); })
      .def("set_dt", [](PyBoundaryPore& self, double dt) { self.solver().set_dt(dt); },
           py::arg("dt"), "Collective; does not reset histories.")
      .def("step_params", [](const PyBoundaryPore& self) { return self.solver().step_params(); },
           "Return a copy of the controls.")
      .def("set_initial_state_local", [](PyBoundaryPore& self, const py::object& phi,
                                         const py::object& T, const py::object& psi) {
        auto& s = self.solver();
        BoundaryPoreState state(s.grid());
        transfer(s.grid(), [&] {
          read_array(phi, state.phi); read_array(T, state.temperature); read_array(psi, state.psi);
        });
        s.set_initial_state(state.phi, state.temperature, state.psi);
      }, py::arg("phi"), py::arg("T"), py::arg("psi"),
         "Collective local (1, local_ny, nx) arrays; promotes all histories.")
      .def("snapshot_local", &snapshot, "Owned copies of all seven fields and time.")
      .def("restore_state_local", &restore, py::arg("state"),
           "Collective transaction; rho is reconstructed, not trusted.")
      .def("field", [](const PyBoundaryPore& self, const std::string& name) {
        return copy_array(named_field(self.solver(), name));
      }, py::arg("name"), "Owned local copy of phi, T, psi or rho.")
      .def("gather", &gather, py::arg("name"),
           "Collective global (1, ny, nx) copy on rank zero, None elsewhere.")
      .def("prepare_heat", &prepare_heat, "Collective zero-source preparation, retaining T_old.")
      .def("diagnostics", &diagnostics, "Collective global moments, budgets and native residuals.")
      .def("check_collective", [](const PyBoundaryPore& self, bool ok, const std::string& why) {
        check(self.solver().grid(), ok, why);
      }, py::arg("ok"), py::arg("message"), "Coordinate Python-side validation/I/O failures.")
      .def("checkpoint_identity", [](const PyBoundaryPore& self) {
        return boundary_pore_checkpoint_identity(self.solver());
      })
      .def("save_checkpoint", [](const PyBoundaryPore& self, const std::string& path) {
        const auto& s = self.solver();
        same_text(s.grid(), path);
        save_boundary_pore_checkpoint(s, path, s.grid().communicator());
      }, py::arg("path"), "Collective atomic HDF5 save, histories included.")
      .def("load_checkpoint", [](PyBoundaryPore& self, const std::string& path) {
        auto& s = self.solver();
        same_text(s.grid(), path);
        load_boundary_pore_checkpoint(s, path, s.grid().communicator());
      }, py::arg("path"), "Collective transactional load; full configuration fingerprint checked.");
  py::class_<PyBoundaryOutput>(m, "BoundaryPoreOutput",
      "Native VTI/PVTI/PVD series with phi, T, psi and rho, borrowed safely from the solver.")
      .def(py::init<const std::string&, const std::string&, PyBoundaryPore&>(),
           py::arg("directory"), py::arg("label"), py::arg("solver"), py::keep_alive<1, 4>())
      .def("write", &PyBoundaryOutput::write, "Collective frame at the solver's accepted time.")
      .def("collector_path", &PyBoundaryOutput::collector_path);
}
} // namespace alouette::python
