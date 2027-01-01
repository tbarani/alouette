// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file mechanics.cxx
 * \brief Python bindings for M5/M6 mechanics and composite homogenization.
 * \author Tommaso Barani
 */
#include "alouette/core/Collective.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/homogenization/composite/LaminateLaw.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "alouette/homogenization/mechanics/GreenOperator.h"
#include "alouette/homogenization/mechanics/IsotropicLaw.h"
#include "alouette/homogenization/mechanics/LocalLaw.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"

#include "python/bindings.h"
#include "core/MpiComm.h"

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
#include <vector>

namespace py = pybind11;

namespace alouette {
namespace python {

namespace {

/// \cond INTERNAL
constexpr int kSymComponents = alouette::homogenization::mechanics::kSymComponents;
constexpr int kTangentComponents = kSymComponents * kSymComponents;
constexpr int kDefaultMaxIter = 2000;
constexpr double kDefaultEtaTol = 1e-10;
constexpr int kDefaultNewtonMaxIter = 50;

alouette::ExecutionKind parseMechDevice(const std::string& device,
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

alouette::FftKind parseMechFft(const std::string& fft, const char* caller) {
  if (fft.empty() || fft == "r2c") {
    return alouette::FftKind::R2C;
  }
  if (fft == "c2c") {
    return alouette::FftKind::C2C;
  }
  throw std::invalid_argument(std::string(caller) + ": unknown fft '" + fft +
                              "' (expected 'c2c' or 'r2c')");
}

alouette::DeviceTransport parseMechTransport(const std::string& transport,
                                               const char* caller) {
  if (transport.empty() || transport == "staged") {
    return alouette::DeviceTransport::Staged;
  }
  if (transport == "aware") {
    return alouette::DeviceTransport::Aware;
  }
  throw std::invalid_argument(std::string(caller) +
                              ": unknown cuda transport '" + transport +
                              "' (expected 'staged' or 'aware')");
}

alouette::homogenization::mechanics::GreenOperatorKind parseMechKind(
    const std::string& kind) {
  if (kind.empty() || kind == "willot_hex1") {
    return alouette::homogenization::mechanics::GreenOperatorKind::WillotHEX1;
  }
  if (kind == "continuum") {
    return alouette::homogenization::mechanics::GreenOperatorKind::Continuum;
  }
  throw std::invalid_argument("MechanicsCell: unknown kind '" + kind +
                              "' (expected 'willot_hex1' or 'continuum')");
}

alouette::Field<double> fieldFromNumpy3d(
    const std::string& name,
    py::array_t<double, py::array::c_style | py::array::forcecast> arr,
    alouette::ExecutionKind execution, const char* caller) {
  if (arr.ndim() != 3) {
    throw std::invalid_argument(std::string(caller) +
                                ": expected a 3-D array shaped (Nz, Ny, Nx), got " +
                                std::to_string(arr.ndim()) + "-D");
  }
  const int nz = static_cast<int>(arr.shape(0));
  const int ny = static_cast<int>(arr.shape(1));
  const int nx = static_cast<int>(arr.shape(2));
  if (nx <= 0 || ny <= 0 || nz <= 0) {
    throw std::invalid_argument(std::string(caller) +
                                ": array extents must be positive");
  }
  alouette::Field<double> host_field(name, nx, ny, nz);
  std::memcpy(host_field.hostData(), arr.data(),
              static_cast<std::size_t>(arr.size()) * sizeof(double));
  if (execution == alouette::ExecutionKind::Device) {
    alouette::Field<double> dev_field(name, nx, ny, nz,
                                      alouette::FieldResidency::Device);
    dev_field.copyFrom(host_field);
    return dev_field;
  }
  return host_field;
}

py::array_t<double> numpyFromField(const alouette::Field<double>& f) {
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

std::array<double, kSymComponents> extractVec6(
    const std::vector<double>& values, const char* caller) {
  if (values.size() != static_cast<std::size_t>(kSymComponents)) {
    throw std::invalid_argument(std::string(caller) + ": expected " +
                                std::to_string(kSymComponents) +
                                " components in TFEL order (xx, yy, zz, xy, xz, yz), got " +
                                std::to_string(values.size()));
  }
  std::array<double, kSymComponents> out{};
  for (int i = 0; i < kSymComponents; ++i) {
    out[static_cast<std::size_t>(i)] = values[static_cast<std::size_t>(i)];
  }
  return out;
}

std::vector<alouette::Field<double>> extractStrainFields(
    const std::vector<
        py::array_t<double, py::array::c_style | py::array::forcecast>>& strain,
    alouette::ExecutionKind execution, const char* caller) {
  if (strain.size() != static_cast<std::size_t>(kSymComponents)) {
    throw std::invalid_argument(std::string(caller) + ": expected " +
                                std::to_string(kSymComponents) +
                                " strain arrays, got " +
                                std::to_string(strain.size()));
  }
  std::vector<alouette::Field<double>> out;
  out.reserve(static_cast<std::size_t>(kSymComponents));
  for (int c = 0; c < kSymComponents; ++c) {
    out.push_back(fieldFromNumpy3d("strain_" + std::to_string(c),
                                      strain[static_cast<std::size_t>(c)],
                                      execution, caller));
  }
  return out;
}

std::vector<alouette::Field<double>> allocateStressFields(
    const std::vector<alouette::Field<double>>& eps,
    alouette::ExecutionKind execution) {
  const std::array<int, 3> s = eps[0].shape3();
  const alouette::FieldResidency residency =
      execution == alouette::ExecutionKind::Device
          ? alouette::FieldResidency::Device
          : alouette::FieldResidency::Host;
  std::vector<alouette::Field<double>> sigma;
  sigma.reserve(static_cast<std::size_t>(kSymComponents));
  for (int c = 0; c < kSymComponents; ++c) {
    sigma.emplace_back("sigma_" + std::to_string(c), s[0], s[1], s[2],
                       residency);
  }
  return sigma;
}

py::list stressFieldsToList(
    const std::vector<alouette::Field<double>>& sigma) {
  py::list out;
  for (const auto& f : sigma) {
    out.append(numpyFromField(f));
  }
  return out;
}

py::array_t<double> tangentFieldsToArray(
    const std::vector<alouette::Field<double>>& tangent) {
  if (tangent.size() != static_cast<std::size_t>(kTangentComponents)) {
    throw std::runtime_error(
        "LocalLaw.stressAndTangent: expected 36 tangent fields, got " +
        std::to_string(tangent.size()));
  }
  const std::array<int, 3> s = tangent[0].shape3();
  const std::size_t n_cells = static_cast<std::size_t>(s[0]) *
                              static_cast<std::size_t>(s[1]) *
                              static_cast<std::size_t>(s[2]);
  py::array_t<double> out({kTangentComponents, s[2], s[1], s[0]});
  double* dst = out.mutable_data();
  for (int a = 0; a < kTangentComponents; ++a) {
    const auto& f = tangent[static_cast<std::size_t>(a)];
    if (f.residency() == alouette::FieldResidency::Device) {
      auto lease = f.readHost();
      std::memcpy(dst + static_cast<std::size_t>(a) * n_cells,
                  lease.values().data(), n_cells * sizeof(double));
    } else {
      std::memcpy(dst + static_cast<std::size_t>(a) * n_cells, f.hostData(),
                  n_cells * sizeof(double));
    }
  }
  return out;
}

class PyInterfaceGeometry {
 public:
  explicit PyInterfaceGeometry(
      alouette::homogenization::composite::InterfaceGeometry geometry)
      : geometry_(std::move(geometry)) {
    liveObjectInc();
  }
  ~PyInterfaceGeometry() { liveObjectDec(); }

  PyInterfaceGeometry(const PyInterfaceGeometry&) = delete;
  PyInterfaceGeometry& operator=(const PyInterfaceGeometry&) = delete;
  PyInterfaceGeometry(PyInterfaceGeometry&&) = delete;
  PyInterfaceGeometry& operator=(PyInterfaceGeometry&&) = delete;

  const alouette::homogenization::composite::InterfaceGeometry& get() const {
    return geometry_;
  }
  long bandVoxels() const { return geometry_.band_voxels; }
  long fallbackVoxels() const { return geometry_.fallback_voxels; }

 private:
  alouette::homogenization::composite::InterfaceGeometry geometry_;
};

class PyPhaseFieldMap {
 public:
  PyPhaseFieldMap(const alouette::SpectralGrid& grid, double c1, double c2,
                  const std::string& fft, const std::string& device,
                  const std::string& transport, py::object comm)
      : execution_(parseMechDevice(device, "PhaseFieldMap")) {
    requireInit("PhaseFieldMap");
    void* opaque = extractMpiComm(comm, "PhaseFieldMap");
    if (opaque == nullptr) {
      opaque = alouette::Runtime::mpiComm();
    }
    const alouette::FftKind fft_kind = parseMechFft(fft, "PhaseFieldMap");
    const alouette::DeviceTransport dev_transport =
        parseMechTransport(transport, "PhaseFieldMap");
    if (execution_ == alouette::ExecutionKind::Host &&
        dev_transport != alouette::DeviceTransport::Staged) {
      throw std::invalid_argument(
          "PhaseFieldMap: transport 'aware' requires device='cuda'");
    }
    map_ = std::make_unique<alouette::homogenization::composite::PhaseFieldMap>(
        grid, opaque, c1, c2, fft_kind, execution_, dev_transport);
    liveObjectInc();
  }
  ~PyPhaseFieldMap() { liveObjectDec(); }

  PyPhaseFieldMap(const PyPhaseFieldMap&) = delete;
  PyPhaseFieldMap& operator=(const PyPhaseFieldMap&) = delete;
  PyPhaseFieldMap(PyPhaseFieldMap&&) = delete;
  PyPhaseFieldMap& operator=(PyPhaseFieldMap&&) = delete;

  std::unique_ptr<PyInterfaceGeometry> compute(
      py::array_t<double, py::array::c_style | py::array::forcecast> phi) {
    alouette::Field<double> phi_field =
        fieldFromNumpy3d("phi", phi, execution_, "PhaseFieldMap.compute");
    alouette::homogenization::composite::InterfaceGeometry geom = [&]() {
      py::gil_scoped_release release;
      return map_->compute(phi_field);
    }();
    return std::make_unique<PyInterfaceGeometry>(std::move(geom));
  }

  py::array_t<double> scalarProperty(
      const PyInterfaceGeometry& geometry,
      alouette::homogenization::composite::ScalarMap scalar_map, double lambda1,
      double lambda2) const {
    alouette::Field<double> prop = [&]() {
      py::gil_scoped_release release;
      return map_->scalarProperty(geometry.get(), scalar_map, lambda1, lambda2);
    }();
    return numpyFromField(prop);
  }

  double c1() const { return map_->c1(); }
  double c2() const { return map_->c2(); }

 private:
  alouette::ExecutionKind execution_{alouette::ExecutionKind::Host};
  std::unique_ptr<alouette::homogenization::composite::PhaseFieldMap> map_;
};

class PyIsotropicLaw {
 public:
  PyIsotropicLaw(
      py::array_t<double, py::array::c_style | py::array::forcecast> lam,
      py::array_t<double, py::array::c_style | py::array::forcecast> mu,
      const std::string& device)
      : execution_(parseMechDevice(device, "IsotropicLaw")) {
    requireInit("IsotropicLaw");
    alouette::Field<double> lam_f =
        fieldFromNumpy3d("lambda", lam, execution_, "IsotropicLaw");
    alouette::Field<double> mu_f =
        fieldFromNumpy3d("mu", mu, execution_, "IsotropicLaw");
    law_ = std::make_unique<alouette::homogenization::mechanics::IsotropicLaw>(
        lam_f, mu_f, execution_);
    liveObjectInc();
  }
  ~PyIsotropicLaw() { liveObjectDec(); }

  PyIsotropicLaw(const PyIsotropicLaw&) = delete;
  PyIsotropicLaw& operator=(const PyIsotropicLaw&) = delete;
  PyIsotropicLaw(PyIsotropicLaw&&) = delete;
  PyIsotropicLaw& operator=(PyIsotropicLaw&&) = delete;

  alouette::homogenization::mechanics::LocalLaw& law() { return *law_; }
  bool supportsExecution(const std::string& device) const {
    return law_->supportsExecution(
        parseMechDevice(device, "IsotropicLaw.supportsExecution"));
  }
  bool supportsTangent() const { return law_->supportsTangent(); }

  py::list stress(
      const std::vector<
          py::array_t<double, py::array::c_style | py::array::forcecast>>& strain) {
    auto eps = extractStrainFields(strain, execution_, "IsotropicLaw.stress");
    auto sigma = allocateStressFields(eps, execution_);
    {
      py::gil_scoped_release release;
      law_->stress(eps, sigma);
    }
    return stressFieldsToList(sigma);
  }

  py::tuple stressAndTangent(
      const std::vector<
          py::array_t<double, py::array::c_style | py::array::forcecast>>& strain) {
    auto eps = extractStrainFields(strain, execution_,
                                     "IsotropicLaw.stressAndTangent");
    auto sigma = allocateStressFields(eps, execution_);
    std::vector<alouette::Field<double>> tangent;
    {
      py::gil_scoped_release release;
      law_->stressAndTangent(eps, sigma, tangent);
    }
    return py::make_tuple(stressFieldsToList(sigma),
                          tangentFieldsToArray(tangent));
  }

 private:
  alouette::ExecutionKind execution_{alouette::ExecutionKind::Host};
  std::unique_ptr<alouette::homogenization::mechanics::IsotropicLaw> law_;
};

class PyLaminateLaw {
 public:
  PyLaminateLaw(const PyInterfaceGeometry& geometry, double lambda1, double mu1,
                double lambda2, double mu2)
      : residency_(geometry.get().f2.residency()),
        execution_(residency_ == alouette::FieldResidency::Device
                       ? alouette::ExecutionKind::Device
                       : alouette::ExecutionKind::Host) {
    requireInit("LaminateLaw");
    law_ = std::make_unique<alouette::homogenization::composite::LaminateLaw>(
        geometry.get(), lambda1, mu1, lambda2, mu2);
    liveObjectInc();
  }
  ~PyLaminateLaw() { liveObjectDec(); }

  PyLaminateLaw(const PyLaminateLaw&) = delete;
  PyLaminateLaw& operator=(const PyLaminateLaw&) = delete;
  PyLaminateLaw(PyLaminateLaw&&) = delete;
  PyLaminateLaw& operator=(PyLaminateLaw&&) = delete;

  alouette::homogenization::mechanics::LocalLaw& law() { return *law_; }
  double stiffnessRatio() const { return law_->stiffnessRatio(); }
  long bandVoxels() const { return law_->bandVoxels(); }
  bool supportsExecution(const std::string& device) const {
    return law_->supportsExecution(
        parseMechDevice(device, "LaminateLaw.supportsExecution"));
  }
  bool supportsTangent() const { return law_->supportsTangent(); }

  py::list stress(
      const std::vector<
          py::array_t<double, py::array::c_style | py::array::forcecast>>& strain) {
    auto eps = extractStrainFields(strain, execution_, "LaminateLaw.stress");
    auto sigma = allocateStressFields(eps, execution_);
    {
      py::gil_scoped_release release;
      law_->stress(eps, sigma);
    }
    return stressFieldsToList(sigma);
  }

  py::tuple stressAndTangent(
      const std::vector<
          py::array_t<double, py::array::c_style | py::array::forcecast>>& strain) {
    auto eps = extractStrainFields(strain, execution_,
                                     "LaminateLaw.stressAndTangent");
    auto sigma = allocateStressFields(eps, execution_);
    std::vector<alouette::Field<double>> tangent;
    {
      py::gil_scoped_release release;
      law_->stressAndTangent(eps, sigma, tangent);
    }
    return py::make_tuple(stressFieldsToList(sigma),
                          tangentFieldsToArray(tangent));
  }

 private:
  alouette::FieldResidency residency_{alouette::FieldResidency::Host};
  alouette::ExecutionKind execution_{alouette::ExecutionKind::Host};
  std::unique_ptr<alouette::homogenization::composite::LaminateLaw> law_;
};

class PyMechanicsCell {
 public:
  PyMechanicsCell(
      alouette::SpectralGrid grid,
      py::array_t<double, py::array::c_style | py::array::forcecast> lam,
      py::array_t<double, py::array::c_style | py::array::forcecast> mu,
      const std::string& kind, const std::optional<double>& lambda_ref,
      const std::optional<double>& mu_ref, bool use_anderson,
      const std::string& fft, const std::string& device,
      const std::string& transport, py::object comm)
      : grid_(std::move(grid)) {
    requireInit("MechanicsCell");
    void* opaque = extractMpiComm(comm, "MechanicsCell");
    if (opaque == nullptr) {
      opaque = alouette::Runtime::mpiComm();
    }
    MPI_Comm mpi_comm = alouette::core::toMpiComm(opaque);
    int rank = 0;
    int np = 1;
    MPI_Comm_rank(mpi_comm, &rank);
    MPI_Comm_size(mpi_comm, &np);

    const bool is_2d = (grid_.Nz == 1);
    const int split_extent = is_2d ? grid_.Ny : grid_.Nz;
    const char* split_axis = is_2d ? "y" : "z";

    execution_ = parseMechDevice(device, "MechanicsCell");
    const auto op = parseMechKind(kind);
    const auto fft_kind = parseMechFft(fft, "MechanicsCell");
    const auto dev_transport =
        parseMechTransport(transport, "MechanicsCell");
    if (execution_ == alouette::ExecutionKind::Host &&
        dev_transport != alouette::DeviceTransport::Staged) {
      throw std::invalid_argument(
          "MechanicsCell: transport 'aware' requires device='cuda'");
    }

    std::string local_err;
    try {
      if (lam.ndim() != 3 || mu.ndim() != 3) {
        throw std::invalid_argument(
            "MechanicsCell: lambda and mu arrays must be 3-D (Nz, Ny, Nx)");
      }
      const std::array<int, 3> want = {grid_.Nz, grid_.Ny, grid_.Nx};
      const std::array<int, 3> got_lam = {static_cast<int>(lam.shape(0)),
                                          static_cast<int>(lam.shape(1)),
                                          static_cast<int>(lam.shape(2))};
      const std::array<int, 3> got_mu = {static_cast<int>(mu.shape(0)),
                                         static_cast<int>(mu.shape(1)),
                                         static_cast<int>(mu.shape(2))};
      if (got_lam != want || got_mu != want) {
        throw std::invalid_argument(
            "MechanicsCell: lambda and mu global shapes must match (Nz, Ny, Nx)");
      }
      if (!is_2d && np > grid_.Nz) {
        throw std::invalid_argument(
            "MechanicsCell: np exceeds Nz on a 3D grid (single-axis slab required)");
      }
      if (split_extent % np != 0) {
        throw std::invalid_argument(
            std::string("MechanicsCell: np does not divide the ") + split_axis +
            " extent " + std::to_string(split_extent));
      }
    } catch (const std::exception& e) {
      local_err = e.what();
    }
    const std::string refusal =
        alouette::core::collectiveFailure(local_err.empty(), local_err, opaque);
    if (!refusal.empty()) {
      throw std::invalid_argument(refusal);
    }

    const int n_local = split_extent / np;
    const int offset = rank * n_local;
    const int lny = is_2d ? n_local : grid_.Ny;
    const int lnz = is_2d ? 1 : n_local;
    alouette::Field<double> lam_local("lambda_local", grid_.Nx, lny, lnz);
    alouette::Field<double> mu_local("mu_local", grid_.Nx, lny, lnz);
    const auto lam_src = lam.unchecked<3>();
    const auto mu_src = mu.unchecked<3>();
    if (is_2d) {
      for (int j = 0; j < n_local; ++j) {
        for (int i = 0; i < grid_.Nx; ++i) {
          lam_local.host(i, j, 0) = lam_src(0, offset + j, i);
          mu_local.host(i, j, 0) = mu_src(0, offset + j, i);
        }
      }
    } else {
      for (int k = 0; k < n_local; ++k) {
        for (int j = 0; j < grid_.Ny; ++j) {
          for (int i = 0; i < grid_.Nx; ++i) {
            lam_local.host(i, j, k) = lam_src(offset + k, j, i);
            mu_local.host(i, j, k) = mu_src(offset + k, j, i);
          }
        }
      }
    }

    alouette::Field<double> lam_in = std::move(lam_local);
    alouette::Field<double> mu_in = std::move(mu_local);
    if (execution_ == alouette::ExecutionKind::Device) {
      alouette::Field<double> lam_dev("lambda_dev", grid_.Nx, lny, lnz,
                                      alouette::FieldResidency::Device);
      alouette::Field<double> mu_dev("mu_dev", grid_.Nx, lny, lnz,
                                     alouette::FieldResidency::Device);
      lam_dev.copyFrom(lam_in);
      mu_dev.copyFrom(mu_in);
      lam_in = std::move(lam_dev);
      mu_in = std::move(mu_dev);
    }

    const double lref = lambda_ref.has_value()
                            ? *lambda_ref
                            : alouette::homogenization::mechanics::kAutoMidpoint;
    const double mref = mu_ref.has_value()
                            ? *mu_ref
                            : alouette::homogenization::mechanics::kAutoMidpoint;
    cell_ = std::make_unique<alouette::homogenization::mechanics::MechanicsCell>(
        grid_, opaque, lam_in, mu_in, op, lref, mref, use_anderson, fft_kind,
        execution_, dev_transport);
    liveObjectInc();
  }

  PyMechanicsCell(alouette::SpectralGrid grid, py::object law_obj,
                  double lambda_ref, double mu_ref, const std::string& kind,
                  bool use_anderson, const std::string& fft,
                  const std::string& device, const std::string& transport,
                  py::object comm)
      : grid_(std::move(grid)) {
    requireInit("MechanicsCell");
    void* opaque = extractMpiComm(comm, "MechanicsCell");
    if (opaque == nullptr) {
      opaque = alouette::Runtime::mpiComm();
    }
    execution_ = parseMechDevice(device, "MechanicsCell");
    const auto op = parseMechKind(kind);
    const auto fft_kind = parseMechFft(fft, "MechanicsCell");
    const auto dev_transport =
        parseMechTransport(transport, "MechanicsCell");
    if (execution_ == alouette::ExecutionKind::Host &&
        dev_transport != alouette::DeviceTransport::Staged) {
      throw std::invalid_argument(
          "MechanicsCell: transport 'aware' requires device='cuda'");
    }

    alouette::homogenization::mechanics::LocalLaw* law_ptr = nullptr;
    if (py::isinstance<PyIsotropicLaw>(law_obj)) {
      law_ptr = &law_obj.cast<PyIsotropicLaw&>().law();
    } else if (py::isinstance<PyLaminateLaw>(law_obj)) {
      law_ptr = &law_obj.cast<PyLaminateLaw&>().law();
    } else {
      throw std::invalid_argument(
          "MechanicsCell: law must be an IsotropicLaw or LaminateLaw");
    }

    cell_ = std::make_unique<alouette::homogenization::mechanics::MechanicsCell>(
        grid_, opaque, *law_ptr, op, lambda_ref, mu_ref, use_anderson, fft_kind,
        execution_, dev_transport);
    liveObjectInc();
  }

  ~PyMechanicsCell() { liveObjectDec(); }

  PyMechanicsCell(const PyMechanicsCell&) = delete;
  PyMechanicsCell& operator=(const PyMechanicsCell&) = delete;
  PyMechanicsCell(PyMechanicsCell&&) = delete;
  PyMechanicsCell& operator=(PyMechanicsCell&&) = delete;

  void setAppliedStrain(const std::vector<double>& E) {
    cell_->setAppliedStrain(
        extractVec6(E, "MechanicsCell.setAppliedStrain"));
  }

  void setAppliedStress(const std::vector<double>& Sigma) {
    cell_->setAppliedStress(
        extractVec6(Sigma, "MechanicsCell.setAppliedStress"));
  }

  bool solve(int max_iter, double eta_tol) {
    py::gil_scoped_release release;
    return cell_->solve(max_iter, eta_tol);
  }

  bool solveNewton(int max_iter, double eta_tol, double krylov_rtol,
                    int krylov_max_iter, int krylov_restart,
                    bool use_line_search, double armijo_c1,
                    int max_backtracks) {
    alouette::homogenization::mechanics::NewtonOptions opts;
    opts.krylov_rtol = krylov_rtol;
    opts.krylov_max_iter = krylov_max_iter;
    opts.krylov_restart = krylov_restart;
    opts.use_line_search = use_line_search;
    opts.armijo_c1 = armijo_c1;
    opts.max_backtracks = max_backtracks;
    py::gil_scoped_release release;
    return cell_->solveNewton(max_iter, eta_tol, opts);
  }

  double meanStress(int component) const {
    if (component < 0 || component >= kSymComponents) {
      throw std::out_of_range("MechanicsCell.meanStress: component " +
                              std::to_string(component) + " is outside 0..5");
    }
    return cell_->meanStress(component);
  }

  double meanStrain(int component) const {
    if (component < 0 || component >= kSymComponents) {
      throw std::out_of_range("MechanicsCell.meanStrain: component " +
                              std::to_string(component) + " is outside 0..5");
    }
    return cell_->meanStrain(component);
  }

  int iterations() const { return cell_->iterations(); }
  double residual() const { return cell_->residual(); }
  int d() const { return cell_->d(); }
  double lambda0() const { return cell_->lambda0(); }
  double mu0() const { return cell_->mu0(); }
  std::string execution() const {
    return execution_ == alouette::ExecutionKind::Device ? "device" : "host";
  }

  py::array_t<double> strainSnapshot(int component) const {
    if (component < 0 || component >= kSymComponents) {
      throw std::out_of_range("MechanicsCell.strainSnapshot: component " +
                              std::to_string(component) + " is outside 0..5");
    }
    return numpyFromField(cell_->strain(component));
  }

  py::array_t<double> stressSnapshot(int component) const {
    if (component < 0 || component >= kSymComponents) {
      throw std::out_of_range("MechanicsCell.stressSnapshot: component " +
                              std::to_string(component) + " is outside 0..5");
    }
    return numpyFromField(cell_->stress(component));
  }

  void setStrainLocal(
      int component,
      py::array_t<double, py::array::c_style | py::array::forcecast> values) {
    if (component < 0 || component >= kSymComponents) {
      throw std::out_of_range("MechanicsCell.setStrainLocal: component " +
                              std::to_string(component) + " is outside 0..5");
    }
    auto& f = cell_->strain(component);
    if (values.ndim() != 3) {
      throw std::invalid_argument(
          "MechanicsCell.setStrainLocal: expected a 3-D (Nz, Ny, Nx) array");
    }
    const std::array<int, 3> s = f.shape3();
    if (values.shape(0) != s[2] || values.shape(1) != s[1] ||
        values.shape(2) != s[0]) {
      throw std::invalid_argument(
          "MechanicsCell.setStrainLocal: shape mismatch with local slab");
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

  py::array_t<double> effectiveStiffness(int max_iter, double eta_tol,
                                          bool use_newton) {
    py::array_t<double> C_eff({kSymComponents, kSymComponents});
    auto out = C_eff.mutable_unchecked<2>();
    for (int i = 0; i < kSymComponents; ++i) {
      for (int j = 0; j < kSymComponents; ++j) {
        out(i, j) = 0.0;
      }
    }
    const int dim = cell_->d();
    {
      py::gil_scoped_release release;
      for (int j = 0; j < kSymComponents; ++j) {
        if (dim == 2 && j == 2) {
          continue;
        }
        std::array<double, kSymComponents> E{};
        E[static_cast<std::size_t>(j)] = 1.0;
        cell_->setAppliedStrain(E);
        const bool ok = use_newton ? cell_->solveNewton(max_iter, eta_tol)
                                   : cell_->solve(max_iter, eta_tol);
        if (!ok) {
          throw std::runtime_error(
              "MechanicsCell.effectiveStiffness: load " + std::to_string(j) +
              " failed to converge within max_iter=" +
              std::to_string(max_iter) +
              " (residual=" + std::to_string(cell_->residual()) + ")");
        }
        for (int i = 0; i < kSymComponents; ++i) {
          out(i, j) = cell_->meanStress(i);
        }
      }
    }
    return C_eff;
  }

 private:
  alouette::SpectralGrid grid_;
  alouette::ExecutionKind execution_{alouette::ExecutionKind::Host};
  std::unique_ptr<alouette::homogenization::mechanics::MechanicsCell> cell_;
};
/// \endcond

}  // namespace

/**
 * \brief Register M5/M6 mechanics and composite classes on the module.
 * \param m The pybind11 module to register the classes on.
 */
void bindMechanics(py::module_& m) {
  py::enum_<alouette::homogenization::composite::ScalarMap>(
      m, "ScalarMap",
      "Scalar property interpolation rules for PhaseFieldMap.scalarProperty.")
      .value("HInterpolation",
             alouette::homogenization::composite::ScalarMap::HInterpolation)
      .value("VoigtMixture",
             alouette::homogenization::composite::ScalarMap::VoigtMixture)
      .value("ReussMixture",
             alouette::homogenization::composite::ScalarMap::ReussMixture)
      .value("Threshold",
             alouette::homogenization::composite::ScalarMap::Threshold);

  py::class_<PyInterfaceGeometry>(
      m, "InterfaceGeometry",
      "Per-snapshot lever-rule fraction and spectral normal produced by "
      "PhaseFieldMap.compute(). Counted by alouette.finalize().")
      .def_property_readonly("bandVoxels", &PyInterfaceGeometry::bandVoxels)
      .def_property_readonly("fallbackVoxels",
                             &PyInterfaceGeometry::fallbackVoxels)
      .def("f2Snapshot",
           [](const PyInterfaceGeometry& g) { return numpyFromField(g.get().f2); },
           "Owned (Nz, Ny, Nx) float64 copy of the phase-2 fraction field.")
      .def("nxSnapshot",
           [](const PyInterfaceGeometry& g) { return numpyFromField(g.get().nx); },
           "Owned (Nz, Ny, Nx) float64 copy of the normal x-component.")
      .def("nySnapshot",
           [](const PyInterfaceGeometry& g) { return numpyFromField(g.get().ny); },
           "Owned (Nz, Ny, Nx) float64 copy of the normal y-component.")
      .def("nzSnapshot",
           [](const PyInterfaceGeometry& g) { return numpyFromField(g.get().nz); },
           "Owned (Nz, Ny, Nx) float64 copy of the normal z-component.");

  py::class_<PyPhaseFieldMap>(
      m, "PhaseFieldMap",
      "M6 composite precompute: phase field to interface geometry and scalar "
      "property maps.")
      .def(py::init([](const alouette::SpectralGrid& grid, double c1, double c2,
                       const std::string& fft, const std::string& device,
                       const std::string& transport, py::object comm) {
             return std::make_unique<PyPhaseFieldMap>(grid, c1, c2, fft, device,
                                                      transport, comm);
           }),
           py::arg("grid"), py::arg("c1"), py::arg("c2"),
           py::arg("fft") = std::string("r2c"),
           py::arg("device") = std::string("host"),
           py::arg("transport") = std::string("staged"),
           py::arg("comm") = py::none(),
           py::keep_alive<1, 8>(),
           "Construct a PhaseFieldMap for coexistence values (c1 < c2).")
      .def("c1", &PyPhaseFieldMap::c1)
      .def("c2", &PyPhaseFieldMap::c2)
      .def("compute", &PyPhaseFieldMap::compute, py::arg("phi"),
           "Compute interface geometry (fraction + spectral normal) from a "
           "local (Nz, Ny, Nx) float64 phase-field array.")
      .def("scalarProperty", &PyPhaseFieldMap::scalarProperty,
           py::arg("geometry"), py::arg("scalar_map"), py::arg("lambda1"),
           py::arg("lambda2"),
           "Evaluate a scalar property map over an InterfaceGeometry snapshot.");

  py::class_<PyIsotropicLaw>(
      m, "IsotropicLaw",
      "M5 built-in isotropic elastic constitutive law (true TFEL shear order).")
      .def(py::init([](py::array_t<double,
                                   py::array::c_style | py::array::forcecast>
                           lam,
                       py::array_t<double,
                                   py::array::c_style | py::array::forcecast>
                           mu,
                       const std::string& device) {
             return std::make_unique<PyIsotropicLaw>(std::move(lam),
                                                     std::move(mu), device);
           }),
           py::arg("lambda_voxels"), py::arg("mu_voxels"),
           py::arg("device") = std::string("host"),
           "Construct from local (Nz, Ny, Nx) float64 Lame coefficient arrays.")
      .def("supportsExecution", &PyIsotropicLaw::supportsExecution,
           py::arg("device") = std::string("host"))
      .def("supportsTangent", &PyIsotropicLaw::supportsTangent)
      .def("stress", &PyIsotropicLaw::stress, py::arg("strain"),
           "Evaluate sigma = C(x) : eps for 6 local (Nz, Ny, Nx) strain arrays.")
      .def("stressAndTangent", &PyIsotropicLaw::stressAndTangent,
           py::arg("strain"),
           "Evaluate (sigma_list[6], tangent(36, Nz, Ny, Nx)) in TFEL order.");

  py::class_<PyLaminateLaw>(
      m, "LaminateLaw",
      "M6 rank-one laminate composite elastic law built from InterfaceGeometry.")
      .def(py::init([](const PyInterfaceGeometry& geometry, double lambda1,
                       double mu1, double lambda2, double mu2) {
             return std::make_unique<PyLaminateLaw>(geometry, lambda1, mu1,
                                                    lambda2, mu2);
           }),
           py::arg("geometry"), py::arg("lambda1"), py::arg("mu1"),
           py::arg("lambda2"), py::arg("mu2"),
           "Assemble rank-one laminate effective stiffness C*(x) per voxel.")
      .def("stiffnessRatio", &PyLaminateLaw::stiffnessRatio)
      .def("bandVoxels", &PyLaminateLaw::bandVoxels)
      .def("supportsExecution", &PyLaminateLaw::supportsExecution,
           py::arg("device") = std::string("host"))
      .def("supportsTangent", &PyLaminateLaw::supportsTangent)
      .def("stress", &PyLaminateLaw::stress, py::arg("strain"),
           "Evaluate laminate stress for 6 local (Nz, Ny, Nx) strain arrays.")
      .def("stressAndTangent", &PyLaminateLaw::stressAndTangent,
           py::arg("strain"),
           "Evaluate (sigma_list[6], tangent(36, Nz, Ny, Nx)) in TFEL order.");

  py::class_<PyMechanicsCell>(
      m, "MechanicsCell",
      "M5 steady periodic elastic cell solver (TFEL true-shear order).")
      .def(py::init([](alouette::SpectralGrid grid,
                       py::array_t<double,
                                   py::array::c_style | py::array::forcecast>
                           lam,
                       py::array_t<double,
                                   py::array::c_style | py::array::forcecast>
                           mu,
                       const std::string& kind,
                       const std::optional<double>& lambda_ref,
                       const std::optional<double>& mu_ref, bool use_anderson,
                       const std::string& fft, const std::string& device,
                       const std::string& transport, py::object comm) {
             return std::make_unique<PyMechanicsCell>(
                 std::move(grid), std::move(lam), std::move(mu), kind,
                 lambda_ref, mu_ref, use_anderson, fft, device, transport, comm);
           }),
           py::arg("grid"), py::arg("lambda_voxels"), py::arg("mu_voxels"),
           py::arg("kind") = std::string("willot_hex1"),
           py::arg("lambda_ref") = py::none(), py::arg("mu_ref") = py::none(),
           py::arg("use_anderson") = true,
           py::arg("fft") = std::string("r2c"),
           py::arg("device") = std::string("host"),
           py::arg("transport") = std::string("staged"),
           py::arg("comm") = py::none(),
           py::keep_alive<1, 12>(),
           "Construct a MechanicsCell from global (Nz, Ny, Nx) Lame arrays.")
      .def(py::init([](alouette::SpectralGrid grid, py::object law,
                       double lambda_ref, double mu_ref,
                       const std::string& kind, bool use_anderson,
                       const std::string& fft, const std::string& device,
                       const std::string& transport, py::object comm) {
             return std::make_unique<PyMechanicsCell>(
                 std::move(grid), std::move(law), lambda_ref, mu_ref, kind,
                 use_anderson, fft, device, transport, comm);
           }),
           py::arg("grid"), py::arg("law"), py::arg("lambda_ref"),
           py::arg("mu_ref"), py::arg("kind") = std::string("willot_hex1"),
           py::arg("use_anderson") = true,
           py::arg("fft") = std::string("r2c"),
           py::arg("device") = std::string("host"),
           py::arg("transport") = std::string("staged"),
           py::arg("comm") = py::none(),
           py::keep_alive<1, 3>(),
           py::keep_alive<1, 11>(),
           "Construct a MechanicsCell from an IsotropicLaw or LaminateLaw.")
      .def("setAppliedStrain", &PyMechanicsCell::setAppliedStrain,
           py::arg("E"),
           "Set applied macroscopic strain (6 floats in TFEL order).")
      .def("setAppliedStress", &PyMechanicsCell::setAppliedStress,
           py::arg("Sigma"),
           "Set applied macroscopic stress (6 floats in TFEL order).")
      .def("solve", &PyMechanicsCell::solve,
           py::arg("max_iter") = kDefaultMaxIter,
           py::arg("eta_tol") = kDefaultEtaTol,
           "Run the fixed-point iteration to tolerance.")
      .def("solveNewton", &PyMechanicsCell::solveNewton,
           py::arg("max_iter") = kDefaultNewtonMaxIter,
           py::arg("eta_tol") = kDefaultEtaTol,
           py::arg("krylov_rtol") = 1e-4, py::arg("krylov_max_iter") = 60,
           py::arg("krylov_restart") = 30, py::arg("use_line_search") = true,
           py::arg("armijo_c1") = 1e-4, py::arg("max_backtracks") = 8,
           "Run the matrix-free Newton-Krylov solver to tolerance.")
      .def("meanStress", &PyMechanicsCell::meanStress, py::arg("component"))
      .def("meanStrain", &PyMechanicsCell::meanStrain, py::arg("component"))
      .def("iterations", &PyMechanicsCell::iterations)
      .def("residual", &PyMechanicsCell::residual)
      .def("d", &PyMechanicsCell::d)
      .def("lambda0", &PyMechanicsCell::lambda0)
      .def("mu0", &PyMechanicsCell::mu0)
      .def("execution", &PyMechanicsCell::execution)
      .def("strainSnapshot", &PyMechanicsCell::strainSnapshot,
           py::arg("component"))
      .def("stressSnapshot", &PyMechanicsCell::stressSnapshot,
           py::arg("component"))
      .def("setStrainLocal", &PyMechanicsCell::setStrainLocal,
           py::arg("component"), py::arg("values"))
      .def("effectiveStiffness", &PyMechanicsCell::effectiveStiffness,
           py::arg("max_iter") = kDefaultMaxIter,
           py::arg("eta_tol") = kDefaultEtaTol,
           py::arg("use_newton") = false,
           "Sweep unit strain loads and return the (6, 6) effective stiffness "
           "matrix C_eff in TFEL true-shear order. On 2D grids (d == 2), "
           "column 2 (eps_zz) is skipped and remains zero.");
}

}  // namespace python
}  // namespace alouette
