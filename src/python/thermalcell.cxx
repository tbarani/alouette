// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file thermalcell.cxx
 * \brief The `alouette.ThermalCell` binding: the M4 steady scalar cell
 *        solver (the last stage of the MEROPE pipeline) on the Python surface.
 * \author Tommaso Barani
 */
#include "alouette/core/Collective.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/thermal/GreenOperator.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

#include "bindings.h"
#include "../core/MpiComm.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <mpi.h>

#include <array>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace py = pybind11;

namespace alouette {
namespace python {

namespace {

/// The number of components of the 3-vector / 3x3 storage this binding
/// bounds-checks its axis arguments against. `effective`/`mean_current`
/// index the density's FULL storage even on a 2D cell, and the house array
/// convention is 3-shaped; Python has no negative indexing here, so an index
/// outside 0..2 refuses instead of wrapping.
constexpr int kAxes = 3;

/// Default outer-iteration budget of solve() when the caller passes none;
/// the design note's example values (docs/DESIGN_VOXEL_INPUT.md section 10).
constexpr int kDefaultMaxIter = 2000;

/// Default convergence tolerance of solve(); same source as kDefaultMaxIter.
constexpr double kDefaultEtaTol = 1e-10;

/**
 * \brief Parse the `kind` string into the Green-operator enum.
 *
 * An empty string is accepted as the default, the `scheme=` precedent in
 * solver.cxx (pybind11's signature shows `willot_fd`, but an explicit empty
 * string must not fall into the unknown-value branch).
 *
 * \param kind The Python string: "willot_fd" or "classical".
 * \return The matching enum value.
 * \throws std::invalid_argument On any other string; the message lists the
 *         accepted values so a typo is correctable.
 */
alouette::homogenization::thermal::GreenOperatorKind parse_kind(const std::string& kind) {
  if (kind.empty() || kind == "willot_fd") {
    return alouette::homogenization::thermal::GreenOperatorKind::WillotFD;
  }
  if (kind == "classical") {
    return alouette::homogenization::thermal::GreenOperatorKind::Classical;
  }
  throw std::invalid_argument("ThermalCell: unknown kind '" + kind +
                              "' (expected 'willot_fd' or 'classical')");
}

/**
 * \brief Parse the `face_rule` string into the face-rule enum.
 *
 * \param rule The Python string: "harmonic" or "arithmetic".
 * \return The matching enum value.
 * \throws std::invalid_argument On any other string; the message lists the
 *         accepted values.
 */
alouette::homogenization::thermal::FaceRule parse_face_rule(const std::string& rule) {
  if (rule.empty() || rule == "harmonic") {
    return alouette::homogenization::thermal::FaceRule::HarmonicMean;
  }
  if (rule == "arithmetic") {
    return alouette::homogenization::thermal::FaceRule::ArithmeticMean;
  }
  throw std::invalid_argument("ThermalCell: unknown face_rule '" + rule +
                              "' (expected 'harmonic' or 'arithmetic')");
}

/**
 * \brief Parse the `fft` string into the transform kind.
 *
 * The `kind`/`face_rule` precedent: an empty string is accepted as the
 * default, so an explicit `fft=""` cannot fall into the unknown-value branch
 * and a caller forwarding an unset option keeps working.
 *
 * \param fft The Python string: "c2c" or "r2c".
 * \return The matching `FftKind` (docs/DESIGN_R2C.md A5).
 * \throws std::invalid_argument On any other string; the message lists the
 *         accepted values so a typo is correctable.
 */
alouette::FftKind parse_fft_kind(const std::string& fft) {
  if (fft.empty() || fft == "r2c") {
    return alouette::FftKind::R2C;
  }
  if (fft == "c2c") {
    return alouette::FftKind::C2C;
  }
  throw std::invalid_argument("ThermalCell: unknown fft '" + fft +
                              "' (expected 'c2c' or 'r2c')");
}

/**
 * \brief Parse the `device` string into an execution kind.
 *
 * \param device The Python string: "host" or "cuda".
 * \return The matching execution kind.
 * \throws std::invalid_argument On any other string, or on "cuda" in a build
 *         without ALOUETTE_WITH_GPU=ON.
 */
alouette::ExecutionKind parse_device(const std::string& device) {
  if (device.empty() || device == "host") {
    return alouette::ExecutionKind::Host;
  }
  if (device == "device" || device == "cuda") {
#ifdef ALOUETTE_HAVE_GPU
    return alouette::ExecutionKind::Cuda;
#else
    throw std::invalid_argument(
        "ThermalCell: device='cuda' requires a build with ALOUETTE_WITH_GPU=ON");
#endif
  }
  throw std::invalid_argument("ThermalCell: unknown device '" + device +
                              "' (expected 'host' or 'cuda')");
}

/**
 * \brief Parse the CUDA transpose transport string.
 *
 * \param transport The Python string: "staged" or "aware".
 * \return The matching transport.
 * \throws std::invalid_argument On any other string.
 */
alouette::CudaTransport parse_transport(const std::string& transport) {
  if (transport.empty() || transport == "staged") {
    return alouette::CudaTransport::Staged;
  }
  if (transport == "aware") {
    return alouette::CudaTransport::Aware;
  }
  throw std::invalid_argument("ThermalCell: unknown cuda transport '" +
                              transport + "' (expected 'staged' or 'aware')");
}

/**
 * \brief The Python-visible ThermalCell wrapper.
 *
 * Owns the C++ cell (which owns its own FFT backend, Green operator and
 * Anderson accelerator) and a copy of the grid it was built on. Non-copyable
 * and non-movable: the live-object counter is a single increment in the
 * constructor and a single decrement in the destructor, so a second handle
 * to the same counter entry must not be creatable.
 *
 * The constructor is COLLECTIVE on the Runtime communicator (the C++
 * constructor reduces for lambda0 and the split-axis detection), so every
 * rank must call it with the same arguments.
 */
class PyThermalCell {
 public:
  /**
   * \brief Construct the wrapper (and the C++ cell) from the global inputs.
   *
   * Every refusal below is computed from replicated quantities (the grid,
   * np, the array shape), so all ranks refuse together and none enters the
   * collective C++ constructor alone.
   *
   * \param grid          The spectral grid (copied; the C++ cell keeps what
   *                      it needs from it).
   * \param lambda        The voxel conductivity, GLOBAL shape (Nz, Ny, Nx),
   *                      the SAME array on every rank. Sliced internally.
   * \param kind          Green operator: "willot_fd" or "classical".
   * \param face_rule     Face rule: "harmonic" or "arithmetic".
   * \param lambda_ref    Reference conductivity; nullopt means the midpoint
   *                      of the field's global extremes.
   * \param use_anderson  Mix with AA(5) on the fixed-point residual.
   * \param fft           The FFT kind: "c2c" or "r2c" (docs/DESIGN_R2C.md
   *                      A5); an empty string means the "r2c" default.
   * \param device        Execution device: "host" (default) or "cuda".
   * \param transport     CUDA MPI buffer policy: "staged" (default) or
   *                      "aware"; "aware" requires device="cuda".
   * \throws std::runtime_error If alouette.init() has not been called.
   * \throws std::invalid_argument On a wrong array rank/shape, an unknown
   *         kind/face_rule/fft, or a rank count the single-axis slice cannot
   *         represent.
   */
  PyThermalCell(alouette::SpectralGrid grid, py::array_t<double> lambda,
                const std::string& kind, const std::string& face_rule,
                const std::optional<double>& lambda_ref, bool use_anderson,
                const std::string& fft, const std::string& device,
                const std::string& transport)
      : grid_(std::move(grid)) {
    require_init("ThermalCell");

    MPI_Comm comm = alouette::core::to_mpi_comm(alouette::Runtime::mpi_comm());
    int rank = 0;
    int np = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &np);
    const bool is_2d = (grid_.Nz == 1);
    const int split_extent = is_2d ? grid_.Ny : grid_.Nz;
    const char* split_axis_name = is_2d ? "y" : "z";

    alouette::homogenization::thermal::GreenOperatorKind op =
        alouette::homogenization::thermal::GreenOperatorKind::WillotFD;
    alouette::homogenization::thermal::FaceRule rule =
        alouette::homogenization::thermal::FaceRule::HarmonicMean;
    alouette::FftKind fft_kind = alouette::FftKind::R2C;
    alouette::CudaTransport cuda_transport = alouette::CudaTransport::Staged;

    std::string local_err;
    try {
      execution_ = parse_device(device);
      op = parse_kind(kind);
      rule = parse_face_rule(face_rule);
      fft_kind = parse_fft_kind(fft);
      cuda_transport = parse_transport(transport);
      if (execution_ == alouette::ExecutionKind::Host &&
          cuda_transport != alouette::CudaTransport::Staged) {
        throw std::invalid_argument(
            "ThermalCell: cuda transport 'aware' requires device='cuda'");
      }

      // ---- the array contract (the set_field convention) -----------------
      if (lambda.ndim() != kAxes) {
        throw std::invalid_argument(
            "ThermalCell: the lambda argument is " +
            std::to_string(lambda.ndim()) +
            "-dimensional; expected exactly 3, shaped (Nz, Ny, Nx). The "
            "binding takes the GLOBAL conductivity array (what "
            "VoxelStructure.to_lambda returns), the SAME one on every rank.");
      }
      const std::array<int, 3> given = {static_cast<int>(lambda.shape(0)),
                                        static_cast<int>(lambda.shape(1)),
                                        static_cast<int>(lambda.shape(2))};
      const std::array<int, 3> want = {grid_.Nz, grid_.Ny, grid_.Nx};
      if (given != want) {
        throw std::invalid_argument(
            "ThermalCell: lambda shape (" + std::to_string(given[0]) + ", " +
            std::to_string(given[1]) + ", " + std::to_string(given[2]) +
            ") does not match the global grid shape (Nz, Ny, Nx) = (" +
            std::to_string(want[0]) + ", " + std::to_string(want[1]) + ", " +
            std::to_string(want[2]) +
            "). The binding requires the SAME global array on every rank; "
            "refusing to slice a differently shaped one.");
      }

      // ---- the decomposition contract ------------------------------------
      if (!is_2d && np > grid_.Nz) {
        throw std::invalid_argument(
            "ThermalCell: np=" + std::to_string(np) + " exceeds Nz=" +
            std::to_string(grid_.Nz) +
            " on a 3D grid, so the FFT backend would fall back to a two-axis "
            "(y and z) decomposition, which ThermalCell v1 refuses (its "
            "face-precompute halo is single-axis: "
            "docs/DESIGN_M4_HOMOGENIZATION.md section 8, D9). Run with "
            "np <= Nz or use a grid with at least np z planes.");
      }
      if (split_extent % np != 0) {
        throw std::invalid_argument(
            "ThermalCell: np=" + std::to_string(np) + " does not divide the " +
            std::string(split_axis_name) + " extent " +
            std::to_string(split_extent) +
            " (a 2D grid splits y, a 3D grid splits z). The binding slices "
            "the global lambda into uniform blocks along that axis (the m4 "
            "checks' own layout), so a non-uniform split would not match the "
            "backend's slab -- the m4 checks refuse it for the same reason. "
            "Use an np that divides " +
            std::to_string(split_extent) + ".");
      }
    } catch (const std::exception& e) {
      local_err = e.what();
    }
    const std::string refusal = alouette::core::collective_failure(
        local_err.empty(), local_err, alouette::Runtime::mpi_comm());
    if (!refusal.empty()) {
      throw std::invalid_argument(refusal);
    }

    // ---- slice this rank's slab out of the global array ------------------
    const int n_local = split_extent / np;
    const int offset = rank * n_local;
    alouette::Field<double> lam_local("lambda_voxels", grid_.Nx,
                                      is_2d ? n_local : grid_.Ny,
                                      is_2d ? 1 : n_local);
    const auto src = lambda.unchecked<3>();
    if (is_2d) {
      for (int j = 0; j < n_local; ++j) {
        for (int i = 0; i < grid_.Nx; ++i) {
          lam_local.host(i, j, 0) = src(0, offset + j, i);
        }
      }
    } else {
      for (int k = 0; k < n_local; ++k) {
        for (int j = 0; j < grid_.Ny; ++j) {
          for (int i = 0; i < grid_.Nx; ++i) {
            lam_local.host(i, j, k) = src(offset + k, j, i);
          }
        }
      }
    }

    // ---- the cell (COLLECTIVE: every rank reaches this together) ---------
    // The binding always slices on Host from the replicated global NumPy
    // array; a CUDA cell receives one explicit upload of this rank's slab.
    alouette::Field<double> input = std::move(lam_local);
    if (execution_ == alouette::ExecutionKind::Cuda) {
      alouette::Field<double> uploaded("lambda_voxels_cuda", input.extent(0),
                                      input.extent(1), input.extent(2),
                                      alouette::FieldResidency::Cuda);
      uploaded.copy_from(input);
      input = std::move(uploaded);
    }
    const double ref = lambda_ref.has_value()
                           ? *lambda_ref
                           : std::numeric_limits<double>::quiet_NaN();
    cell_ = std::make_unique<alouette::homogenization::thermal::ThermalCell>(
        grid_, alouette::Runtime::mpi_comm(), input, op, rule, ref,
        use_anderson, fft_kind, execution_, cuda_transport);
    // LAST: the C++ cell is fully built, so the destructor that will
    // decrement is guaranteed to run -- a throw above must not leak a count.
    live_object_inc();
  }

  /// Destructor: drop the cell, then decrement the live-object counter.
  ~PyThermalCell() { live_object_dec(); }

  PyThermalCell(const PyThermalCell&) = delete;
  PyThermalCell& operator=(const PyThermalCell&) = delete;
  PyThermalCell(PyThermalCell&&) = delete;
  PyThermalCell& operator=(PyThermalCell&&) = delete;

  /**
   * \brief Select the applied unit load E = e_axis (COLLECTIVE with the
   *        next solve()).
   *
   * v1 accepts unit loads only, so this takes the axis of the load rather
   * than a 3-vector (the C++ 3-vector form accepts non-unit loads only to
   * refuse them). The reset is load-specific: the iterate becomes eps = E
   * and the Anderson history is cleared, so a fresh load never inherits the
   * previous load's mixing.
   *
   * \param axis The loaded component: 0 (x), 1 (y) or 2 (z).
   * \throws std::out_of_range If axis is outside 0..2.
   * \throws std::invalid_argument From the C++ layer if axis lies outside
   *         this cell's dimension (a 2D cell has no axis 2).
   */
  void set_applied_gradient(int axis) {
    if (axis < 0 || axis >= kAxes) {
      throw std::out_of_range(
          "ThermalCell.set_applied_gradient: axis " + std::to_string(axis) +
          " is outside 0..2. v1 accepts UNIT loads only (E = e_axis), so the "
          "axis names the single loaded component.");
    }
    std::array<double, 3> e = {0.0, 0.0, 0.0};
    e[static_cast<std::size_t>(axis)] = 1.0;
    cell_->set_applied_gradient(e);
  }

  /**
   * \brief Run the fixed-point iteration to the convergence tolerance.
   *
   * COLLECTIVE: every rank must call it -- the monitor and the mean currents
   * are reduced over the communicator at every iteration, so branching it
   * onto a subset of ranks deadlocks.
   *
   * \param max_iter Outer-iteration budget.
   * \param eta_tol  Convergence tolerance on the monitor eta (dimensionless;
   *                 Willot's eta_1, L2 form).
   * \return true when the monitor reached eta_tol within the budget; false
   *         when the budget was exhausted.
   * \throws std::runtime_error If no applied gradient was set (call
   *         set_applied_gradient() first).
   */
  bool solve(int max_iter, double eta_tol) {
    return cell_->solve(max_iter, eta_tol);
  }

  /**
   * \brief The number of outer iterations the last solve() ran.
   * \return The iteration count (0 before any solve).
   */
  int iterations() const { return cell_->iterations(); }

  /**
   * \brief The monitor eta after the last solve().
   * \return The final eta (0.0 before any solve).
   */
  double residual() const { return cell_->residual(); }

  /**
   * \brief The effective-conductivity entry `lambda*_ij` of the most recent
   *        solve().
   *
   * One solve() writes ONE column (the load's, E = e_j): sweep
   * set_applied_gradient(j) -> solve() -> read to fill the matrix. Entries
   * in other columns hold what an earlier solve left there (stale by
   * design; the sweep overwrites each column). Globally reduced: every rank
   * reads the same value.
   *
   * \param i The flux axis (the row).
   * \param j The load axis (the column; must match the last applied load).
   * \return The stored `lambda*_ij` (0.0 before any solve).
   * \throws std::out_of_range If i or j is outside 0..2.
   */
  double effective(int i, int j) const {
    if (i < 0 || i >= kAxes) {
      throw std::out_of_range(
          "ThermalCell.effective: the flux axis i=" + std::to_string(i) +
          " is outside 0..2");
    }
    if (j < 0 || j >= kAxes) {
      throw std::out_of_range(
          "ThermalCell.effective: the load axis j=" + std::to_string(j) +
          " is outside 0..2; only the column of the most recent load is "
          "meaningful, so sweep set_applied_gradient/solve per column");
    }
    return cell_->effective(i, j);
  }

  /**
   * \brief The global mean current `<J_axis>` after the last solve().
   *
   * Globally reduced (an MPI_Allreduce inside solve()): every rank reads the
   * same value.
   *
   * \param axis The flux axis: 0, 1 or 2.
   * \return The mean current along that axis (0.0 before any solve).
   * \throws std::out_of_range If axis is outside 0..2.
   */
  double mean_current(int axis) const {
    if (axis < 0 || axis >= kAxes) {
      throw std::out_of_range("ThermalCell.mean_current: axis " +
                              std::to_string(axis) + " is outside 0..2");
    }
    return cell_->mean_current(axis);
  }

  /**
   * \brief The underlying C++ cell (used by the transfer helpers in this
   *        TU).
   * \return Mutable reference to the C++ ThermalCell.
   */
  alouette::homogenization::thermal::ThermalCell& cell() { return *cell_; }

  /**
   * \brief The resolved execution device.
   * \return "host" (default) or "cuda".
   */
  std::string execution() const {
    return execution_ == alouette::ExecutionKind::Cuda ? "cuda" : "host";
  }

 private:
  /// Copy of the grid the cell was built on (the PySolver precedent).
  alouette::SpectralGrid grid_;
  /// Resolved execution device.
  alouette::ExecutionKind execution_ = alouette::ExecutionKind::Host;
  /// The C++ cell; owns its FFT backend, operator and accelerator.
  std::unique_ptr<alouette::homogenization::thermal::ThermalCell> cell_;
};

/**
 * \brief The LIVE zero-copy view of one axis of the cell's iterate.
 *
 * Host-only, by the same rule as `Solver.field()`: a live NumPy view cannot
 * expose CUDA storage. A CUDA cell refuses here and offers
 * `gradient_snapshot()` / `set_gradient()` instead.
 *
 * \param cell The Python cell wrapper.
 * \param axis The iterate's axis: 0, 1 or 2.
 * \return A numpy array of shape (Nz, Ny, Nx) dtype float64 over this rank's
 *         local slab, sharing memory with the cell's iterate.
 * \throws std::out_of_range If axis is outside 0..2.
 * \throws std::invalid_argument From the C++ layer if axis lies outside
 *         this cell's dimension (a 2D cell has no axis 2).
 * \throws std::runtime_error On a CUDA cell.
 */
py::array_t<double> gradient_view(PyThermalCell& cell, int axis) {
  if (axis < 0 || axis >= kAxes) {
    throw std::out_of_range(
        "ThermalCell.gradient: axis " + std::to_string(axis) +
        " is outside 0..2 (a 2D cell additionally refuses axis 2: its "
        "iterate has two components)");
  }
  alouette::Field<double>& f = cell.cell().gradient(axis);
  if (f.residency() == alouette::FieldResidency::Cuda) {
    throw std::runtime_error(
        "ThermalCell.gradient: a live numpy view exposes Host storage only; "
        "use gradient_snapshot(axis) and set_gradient(axis, values) on a "
        "CUDA cell");
  }
  const std::array<int, 3> shape = f.shape3();
  return py::array_t<double>({shape[2], shape[1], shape[0]}, f.host_data(),
                             py::cast(cell));
}

/**
 * \brief Owned snapshot of one iterate axis, valid on Host and CUDA.
 *
 * \param cell The Python cell wrapper.
 * \param axis The iterate's axis.
 * \return Owned C-contiguous (Nz, Ny, Nx) float64 local-slab array.
 * \throws std::out_of_range If axis is outside 0..2.
 */
py::array_t<double> gradient_snapshot(PyThermalCell& cell, int axis) {
  if (axis < 0 || axis >= kAxes) {
    throw std::out_of_range(
        "ThermalCell.gradient_snapshot: axis " + std::to_string(axis) +
        " is outside 0..2");
  }
  auto& f = cell.cell().gradient(axis);
  const std::array<int, 3> shape = f.shape3();
  py::array_t<double> out({shape[2], shape[1], shape[0]});
  if (f.residency() == alouette::FieldResidency::Cuda) {
    auto lease = f.read_host();
    std::memcpy(out.mutable_data(), lease.values().data(),
                static_cast<std::size_t>(out.size()) * sizeof(double));
  } else {
    std::memcpy(out.mutable_data(), f.host_data(),
                static_cast<std::size_t>(out.size()) * sizeof(double));
  }
  return out;
}

/**
 * \brief Overwrite one iterate axis from a local-slab NumPy array.
 *
 * The array shape is `(Nz, Ny, Nx)` of THIS rank's slab, the same convention
 * as `gradient_snapshot()` and `Solver.set_field_local()`. On CUDA the write
 * is published with one explicit host-to-device copy.
 *
 * \param cell  The Python cell wrapper.
 * \param axis  The iterate's axis.
 * \param value The local-slab values, shape (Nz, Ny, Nx).
 * \throws std::out_of_range If axis is outside 0..2.
 * \throws std::invalid_argument On a wrong rank/shape.
 */
void set_gradient(
    PyThermalCell& cell, int axis,
    py::array_t<double, py::array::c_style | py::array::forcecast> value) {
  if (axis < 0 || axis >= kAxes) {
    throw std::out_of_range(
        "ThermalCell.set_gradient: axis " + std::to_string(axis) +
        " is outside 0..2");
  }
  auto& f = cell.cell().gradient(axis);
  if (value.ndim() != kAxes) {
    throw std::invalid_argument(
        "ThermalCell.set_gradient: expected a 3-D (Nz, Ny, Nx) local array");
  }
  const std::array<int, 3> shape = f.shape3();
  const std::array<py::ssize_t, 3> want =
      {shape[2], shape[1], shape[0]};
  const std::array<py::ssize_t, 3> got =
      {value.shape(0), value.shape(1), value.shape(2)};
  if (got != want) {
    throw std::invalid_argument(
        "ThermalCell.set_gradient: expected local shape (" +
        std::to_string(want[0]) + ", " + std::to_string(want[1]) + ", " +
        std::to_string(want[2]) + ") but got (" +
        std::to_string(got[0]) + ", " + std::to_string(got[1]) + ", " +
        std::to_string(got[2]) + ")");
  }
  if (f.residency() == alouette::FieldResidency::Cuda) {
    auto edit = f.overwrite_host();
    auto dst = edit.values();
    std::memcpy(dst.data(), value.data(),
                static_cast<std::size_t>(value.size()) * sizeof(double));
    edit.commit();
  } else {
    std::memcpy(f.host_data(), value.data(),
                static_cast<std::size_t>(value.size()) * sizeof(double));
  }
}

}  // namespace

/**
 * \brief Register the `alouette.ThermalCell` class with pybind11.
 *
 * Must run AFTER bind_grid: the constructor takes a `Grid` argument, so the
 * Grid type must be registered before this class's `__init__` is built.
 * (The dependency on bind_voxel is narrative only -- the lambda argument is a
 * plain numpy array -- but the module registers this class after it so the
 * order mirrors the pipeline a script follows.)
 *
 * \param m The pybind11 module to register the class on.
 */
void bind_thermal_cell(py::module_& m) {
  py::class_<PyThermalCell>(
      m, "ThermalCell",
      "The M4 steady cell solver: the periodic scalar cell problem "
      "div(lambda(x)(grad theta + E)) = 0, solved by the direct "
      "Lippmann-Schwinger fixed point (WillotFD Green operator and the "
      "harmonic face rule by default, Anderson acceleration on).\n"
      "\n"
      "`lam` is the GLOBAL conductivity, shape (Nz, Ny, Nx) float64, the "
      "SAME array on every rank -- exactly what VoxelStructure.to_lambda() "
      "returns. Each rank slices its own slab internally, with the "
      "single-axis decomposition the m4 checks pin: y for a 2D grid (Nz=1), "
      "z for 3D. Refused (ValueError) BEFORE construction: an np that does "
      "not divide the split extent, or an np > Nz on a 3D grid (the backend "
      "would fall back to a two-axis split, which v1 refuses).\n"
      "\n"
      "SPMD: the constructor, set_applied_gradient and solve are COLLECTIVE "
      "-- every rank must call them with the same arguments; branch only "
      "around the USE of return values. Refuses (RuntimeError) until "
      "alouette.init().\n"
      "\n"
      "One column of lambda* per solve: set_applied_gradient(j), solve(...), "
      "then effective(i, j). On device='host', gradient(axis) returns a LIVE "
      "zero-copy view of this rank's iterate; on device='cuda' use "
      "gradient_snapshot(axis) for an owned copy and set_gradient(axis, a) "
      "to write the local slab.\n"
      "\n"
      "A live ThermalCell blocks alouette.finalize() until it is dropped.")
      .def(py::init([](alouette::SpectralGrid grid, py::array_t<double> lam,
                       const std::string& kind, const std::string& face_rule,
                       const std::optional<double>& lambda_ref,
                       bool use_anderson, const std::string& fft,
                       const std::string& device, const std::string& transport) {
             return std::make_unique<PyThermalCell>(
                 std::move(grid), std::move(lam), kind, face_rule, lambda_ref,
                 use_anderson, fft, device, transport);
           }),
           py::arg("grid"), py::arg("lam"),
           py::arg("kind") = std::string("willot_fd"),
           py::arg("face_rule") = std::string("harmonic"),
           py::arg("lambda_ref") = py::none(),
           py::arg("use_anderson") = true,
           py::arg("fft") = std::string("r2c"),
           py::arg("device") = std::string("host"),
           py::arg("transport") = std::string("staged"),
           "Construct the cell solver. COLLECTIVE: every rank must call it "
           "with the same grid, the same global lambda array and the same "
           "options.\n"
           "\n"
           "kind: 'willot_fd' (default; the exact inverse of the 5/7-point "
           "scheme, so the fixed point IS the discrete network) or "
           "'classical' (the Moulinec-Suquet operator, kept as the checked "
           "negative control: it diverges at high contrast).\n"
           "face_rule: 'harmonic' (default; makes the voxel-aligned "
           "laminate's series limit exact) or 'arithmetic' (the negative "
           "control).\n"
           "lambda_ref: the reference conductivity; None (the default) takes "
           "the midpoint of the field's global extremes.\n"
           "use_anderson: mix with AA(5) on the fixed-point residual (the "
           "design default; turn it OFF for the bit-exact rank-invariance "
           "recipe, where the Gram matrix's MPI_SUM order must not enter the "
           "iterates).\n"
           "fft: the FFT kind, 'r2c' (default; the Hermitian half spectrum "
           "along x) or 'c2c' (the full complex spectrum).\n"
           "device: 'host' (default) or opt-in 'cuda'. The global lambda is "
           "uploaded once per rank on CUDA; solve stays device-resident.\n"
           "transport: 'staged' (default) or 'aware' CUDA MPI transpose "
           "buffers; 'aware' requires device='cuda' and CUDA-aware MPI.\n"
           "\n"
           "Refuses (ValueError) a lambda whose shape is not the grid's "
           "(Nz, Ny, Nx), an unknown kind/face_rule/fft, an np that does not "
           "divide the split extent, or an np > Nz on 3D. Requires "
           "alouette.init().")
      .def("set_applied_gradient", &PyThermalCell::set_applied_gradient,
           py::arg("axis"),
           "COLLECTIVE (with the next solve()). Apply the unit load "
           "E = e_axis: 0 (x), 1 (y) or 2 (z). v1 accepts UNIT loads only, "
           "so this takes the axis. Resets the iterate to eps = E and clears "
           "the Anderson history, so a fresh load never inherits the previous "
           "load's mixing. Refuses (IndexError) an axis outside 0..2 and "
           "(ValueError) an axis outside this cell's dimension.")
      .def("solve", &PyThermalCell::solve,
           py::arg("max_iter") = kDefaultMaxIter,
           py::arg("eta_tol") = kDefaultEtaTol,
           "COLLECTIVE: every rank must call it (the monitor and the mean "
           "currents are reduced over the communicator at every iteration). "
           "Run the fixed-point iteration from the current iterate: up to "
           "max_iter outer iterations, stopping when the monitor eta <= "
           "eta_tol. Returns True on convergence, False when the budget is "
           "exhausted. eta_tol=0.0 means no early exit (the full budget runs "
           "unless the residual is exactly zero -- the rank-invariance "
           "recipe). ONE column of lambda* is written, the load's. Refuses "
           "(RuntimeError) if no applied gradient was set.")
      .def("iterations", &PyThermalCell::iterations,
           "The number of outer iterations the last solve() ran (0 before "
           "any solve).")
      .def("residual", &PyThermalCell::residual,
           "The monitor eta after the last solve() (dimensionless, Willot's "
           "eta_1 in L2 form; 0.0 before any solve).")
      .def("effective", &PyThermalCell::effective, py::arg("i"), py::arg("j"),
           "lambda*_ij of the most recent solve(): the effective "
           "conductivity for the unit load E = e_j (the load of the last "
           "set_applied_gradient). One solve writes ONE column, so sweep "
           "j = 0..2 to fill the matrix; entries in other columns are stale "
           "by design. Globally reduced: every rank reads the same value. "
           "Refuses (IndexError) an index outside 0..2.")
      .def("mean_current", &PyThermalCell::mean_current, py::arg("axis"),
           "The global mean current <J_axis> after the last solve() "
           "(globally reduced). Refuses (IndexError) an axis outside 0..2.")
      .def("execution", &PyThermalCell::execution,
           "The resolved execution device: 'host' (default) or 'cuda'.")
      .def("gradient", &gradient_view, py::arg("axis"),
           py::keep_alive<0, 1>(),  // the view (return) keeps self alive
           "LIVE zero-copy Host view of this rank's iterate along `axis`, "
           "shape (Nz, Ny, Nx) C-order over the local slab: writing through "
           "it perturbs the iteration. The view cannot outlive the cell. "
           "Refuses (IndexError) an axis outside 0..2, (ValueError) an axis "
           "outside this cell's dimension, and (RuntimeError) on a CUDA cell.")
      .def("gradient_snapshot", &gradient_snapshot, py::arg("axis"),
           "Owned (Nz, Ny, Nx) float64 copy of this rank's iterate along "
           "`axis`; valid on Host and CUDA. Refuses (IndexError) an axis "
           "outside 0..2.")
      .def("set_gradient", &set_gradient, py::arg("axis"), py::arg("values"),
           "Overwrite this rank's iterate along `axis` from a local-slab "
           "(Nz, Ny, Nx) float64 array; on CUDA this is one explicit "
           "host-to-device copy. Refuses (IndexError) an axis outside 0..2 "
           "and (ValueError) a wrong array rank or local shape.");
}

}  // namespace python
}  // namespace alouette
