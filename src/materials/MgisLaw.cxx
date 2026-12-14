// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file MgisLaw.cxx
 * \brief The MFront/MGIS constitutive adapter: implementation.
 * \author Tommaso Barani
 */
#include "alouette/materials/MgisLaw.h"

#include "../core/MpiComm.h"
#include "MgisHelpers.h"
#include "alouette/core/Collective.h"

#include <hdf5.h>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "MGIS/Behaviour/Hypothesis.hxx"
#include "MGIS/Behaviour/Variable.hxx"

namespace alouette {
namespace materials {

namespace {

constexpr int kStateFormatVersion = 1;
constexpr int kMaxStateComponents = 1024;

void fail_h5(const std::string& what) {
  throw std::runtime_error("MgisLaw checkpoint: HDF5 failed to " + what);
}

hid_t require_h5(hid_t id, const std::string& what) {
  if (id < 0) {
    fail_h5(what);
  }
  return id;
}

void check_h5(herr_t status, const std::string& what) {
  if (status < 0) {
    fail_h5(what);
  }
}

class H5Id {
 public:
  H5Id() = default;
  H5Id(hid_t id, herr_t (*closer)(hid_t)) : id_(id), closer_(closer) {}
  ~H5Id() { close(); }
  H5Id(const H5Id&) = delete;
  H5Id& operator=(const H5Id&) = delete;
  H5Id(H5Id&& other) noexcept : id_(other.id_), closer_(other.closer_) {
    other.id_ = -1;
    other.closer_ = nullptr;
  }
  H5Id& operator=(H5Id&& other) noexcept {
    if (this != &other) {
      close();
      id_ = other.id_;
      closer_ = other.closer_;
      other.id_ = -1;
      other.closer_ = nullptr;
    }
    return *this;
  }
  hid_t get() const { return id_; }

  void close(const char* what) {
    if (id_ >= 0 && closer_ != nullptr) {
      const hid_t id = id_;
      const auto closer = closer_;
      id_ = -1;
      closer_ = nullptr;
      if (closer(id) < 0) {
        fail_h5(what);
      }
    }
  }

  void close() {
    if (id_ >= 0 && closer_ != nullptr) {
      closer_(id_);
    }
    id_ = -1;
    closer_ = nullptr;
  }

 private:
  hid_t id_{-1};
  herr_t (*closer_)(hid_t){nullptr};
};

void require_scalar_attr(hid_t attr, const char* name, H5T_class_t want,
                         const char* want_name) {
  H5Id space(require_h5(H5Aget_space(attr),
                        std::string("get dataspace of attribute ") + name),
             H5Sclose);
  const H5S_class_t sc = H5Sget_simple_extent_type(space.get());
  const int ndims = H5Sget_simple_extent_ndims(space.get());
  const hssize_t npoints = H5Sget_simple_extent_npoints(space.get());
  const bool one = (sc == H5S_SCALAR && npoints == 1) ||
                   (sc == H5S_SIMPLE && ndims == 1 && npoints == 1);
  if (!one) {
    throw std::runtime_error(
        std::string("MgisLaw checkpoint: attribute '") + name +
        "' is not a single scalar");
  }
  H5Id type(require_h5(H5Aget_type(attr),
                       std::string("get type of attribute ") + name),
            H5Tclose);
  if (H5Tget_class(type.get()) != want) {
    throw std::runtime_error(
        std::string("MgisLaw checkpoint: attribute '") + name +
        "' does not have expected type class " + want_name);
  }
}

void write_int_attr(hid_t loc, const char* name, int value) {
  H5Id space(require_h5(H5Screate(H5S_SCALAR), "create scalar dataspace"),
             H5Sclose);
  H5Id attr(require_h5(H5Acreate2(loc, name, H5T_NATIVE_INT, space.get(),
                                  H5P_DEFAULT, H5P_DEFAULT),
                       std::string("create attribute ") + name),
            H5Aclose);
  check_h5(H5Awrite(attr.get(), H5T_NATIVE_INT, &value), name);
}

void write_double_attr(hid_t loc, const char* name, double value) {
  H5Id space(require_h5(H5Screate(H5S_SCALAR), "create scalar dataspace"),
             H5Sclose);
  H5Id attr(require_h5(H5Acreate2(loc, name, H5T_NATIVE_DOUBLE, space.get(),
                                  H5P_DEFAULT, H5P_DEFAULT),
                       std::string("create attribute ") + name),
            H5Aclose);
  check_h5(H5Awrite(attr.get(), H5T_NATIVE_DOUBLE, &value), name);
}

void write_string_attr(hid_t loc, const char* name, const std::string& value) {
  H5Id strtype(require_h5(H5Tcopy(H5T_C_S1), "copy string type"), H5Tclose);
  check_h5(H5Tset_size(strtype.get(), H5T_VARIABLE), "size string type");
  H5Id space(require_h5(H5Screate(H5S_SCALAR), "create scalar dataspace"),
             H5Sclose);
  H5Id attr(require_h5(H5Acreate2(loc, name, strtype.get(), space.get(),
                                  H5P_DEFAULT, H5P_DEFAULT),
                       std::string("create attribute ") + name),
            H5Aclose);
  const char* p = value.c_str();
  check_h5(H5Awrite(attr.get(), strtype.get(), &p), name);
}

int read_int_attr(hid_t loc, const char* name) {
  H5Id attr(H5Aopen(loc, name, H5P_DEFAULT), H5Aclose);
  if (attr.get() < 0) {
    throw std::runtime_error(std::string("MgisLaw checkpoint: missing attribute ") +
                             name);
  }
  require_scalar_attr(attr.get(), name, H5T_INTEGER, "integer");
  int v = 0;
  check_h5(H5Aread(attr.get(), H5T_NATIVE_INT, &v), name);
  return v;
}

double read_double_attr(hid_t loc, const char* name) {
  H5Id attr(H5Aopen(loc, name, H5P_DEFAULT), H5Aclose);
  if (attr.get() < 0) {
    throw std::runtime_error(std::string("MgisLaw checkpoint: missing attribute ") +
                             name);
  }
  require_scalar_attr(attr.get(), name, H5T_FLOAT, "float");
  double v = 0.0;
  check_h5(H5Aread(attr.get(), H5T_NATIVE_DOUBLE, &v), name);
  return v;
}

std::string read_string_attr(hid_t loc, const char* name) {
  H5Id strtype(require_h5(H5Tcopy(H5T_C_S1), "copy string type"), H5Tclose);
  check_h5(H5Tset_size(strtype.get(), H5T_VARIABLE), "size string type");
  H5Id attr(H5Aopen(loc, name, H5P_DEFAULT), H5Aclose);
  if (attr.get() < 0) {
    throw std::runtime_error(std::string("MgisLaw checkpoint: missing attribute ") +
                             name);
  }
  require_scalar_attr(attr.get(), name, H5T_STRING, "string");
  char* raw = nullptr;
  check_h5(H5Aread(attr.get(), strtype.get(), &raw), name);
  const std::string out = (raw != nullptr) ? raw : "";
  if (raw != nullptr) {
    H5free_memory(raw);
  }
  return out;
}

void validate_dataset_space_3d(hid_t fspace, const std::string& name, int nx,
                               int ny, int nz) {
  if (H5Sget_simple_extent_type(fspace) != H5S_SIMPLE ||
      H5Sget_simple_extent_ndims(fspace) != 3) {
    throw std::runtime_error("MgisLaw checkpoint: dataset '" + name +
                             "' is not a 3D (nz, ny, nx) array");
  }
  hsize_t dims[3] = {0, 0, 0};
  check_h5(H5Sget_simple_extent_dims(fspace, dims, nullptr),
           "get dimensions of dataset " + name);
  if (dims[0] != static_cast<hsize_t>(nz) ||
      dims[1] != static_cast<hsize_t>(ny) ||
      dims[2] != static_cast<hsize_t>(nx)) {
    throw std::runtime_error(
        "MgisLaw checkpoint: dataset '" + name + "' has shape (" +
        std::to_string(dims[0]) + ", " + std::to_string(dims[1]) + ", " +
        std::to_string(dims[2]) + "), expected (" + std::to_string(nz) + ", " +
        std::to_string(ny) + ", " + std::to_string(nx) + ")");
  }
}

void write_temperature_initial(mgis::behaviour::MaterialStateManager& state,
                               const mgis::behaviour::Behaviour& behaviour,
                               double temperature) {
  detail::validate_scalar_esv(behaviour, "Temperature", "MgisLaw");
  mgis::behaviour::setExternalStateVariable(
      state, "Temperature", static_cast<mgis::real>(temperature));
}

void check_behaviour_supported(const mgis::behaviour::Behaviour& behaviour) {
  if (behaviour.btype !=
          mgis::behaviour::Behaviour::STANDARDSTRAINBASEDBEHAVIOUR &&
      behaviour.btype !=
          mgis::behaviour::Behaviour::STANDARDFINITESTRAINBEHAVIOUR) {
    throw std::invalid_argument(
        "MgisLaw: behaviour '" + behaviour.behaviour +
        "' is not a standard small-strain or finite-strain behaviour (btype = " +
        std::to_string(static_cast<int>(behaviour.btype)) + ")");
  }
  if (behaviour.symmetry != mgis::behaviour::Behaviour::ISOTROPIC &&
      behaviour.symmetry != mgis::behaviour::Behaviour::ORTHOTROPIC) {
    throw std::invalid_argument(
        "MgisLaw: behaviour '" + behaviour.behaviour +
        "' has unsupported material symmetry (symmetry = " +
        std::to_string(static_cast<int>(behaviour.symmetry)) +
        "; expected ISOTROPIC or ORTHOTROPIC)");
  }
}

}  // namespace

MgisLaw::MgisLaw(int nx, int ny, int nz, const std::string& library_path,
                 const std::string& behaviour_name, MgisHypothesis hypothesis,
                 double time_step,
                 const std::map<std::string, Field<double>>& material_properties,
                 double temperature)
    : nx_(detail::checked_extent(nx, "nx", "MgisLaw")),
      ny_(detail::checked_extent(ny, "ny", "MgisLaw")),
      nz_(detail::checked_extent(nz, "nz", "MgisLaw")),
      ng_(detail::mgis_component_count(hypothesis)),
      hypothesis_(detail::to_mgis_hypothesis(hypothesis)),
      dt_(time_step),
      temperature_(temperature),
      library_path_(library_path),
      behaviour_name_(behaviour_name),
      material_properties_(material_properties),
      behaviour_(std::make_unique<mgis::behaviour::Behaviour>(
          detail::load_behaviour_or_throw(
              library_path_, behaviour_name_, hypothesis_,
              finite_strain_stress_, "MgisLaw"))),
      manager_(std::make_unique<mgis::behaviour::MaterialDataManager>(
          *behaviour_, static_cast<mgis::size_type>(
                           static_cast<std::size_t>(nx_) *
                           static_cast<std::size_t>(ny_) *
                           static_cast<std::size_t>(nz_)))) {
  check_behaviour_supported(*behaviour_);
  if (!detail::is_physical_time_step(dt_)) {
    throw std::runtime_error("MgisLaw: non-physical time step " +
                             std::to_string(dt_) +
                             " (must be finite and > 0)");
  }
  if (!std::isfinite(temperature_)) {
    throw std::invalid_argument("MgisLaw: non-finite temperature " +
                                std::to_string(temperature_));
  }
  detail::write_material_properties(manager_->s1, *behaviour_, nx_, ny_, nz_,
                                    material_properties_, nullptr, "MgisLaw");
  write_temperature_initial(manager_->s1, *behaviour_, temperature_);
  // Seed s0 from s1: material properties and Temperature must exist at s0 too.
  mgis::behaviour::update(*manager_);
}

void MgisLaw::set_time_step(double dt) {
  if (!detail::is_physical_time_step(dt)) {
    throw std::invalid_argument(
        "MgisLaw::set_time_step: non-physical time step " + std::to_string(dt) +
        " (must be finite and > 0)");
  }
  dt_ = dt;
}

void MgisLaw::commit() {
  mgis::behaviour::update(*manager_);
  esv_s0_ = esv_s1_;
}

void MgisLaw::set_temperature(double temperature, bool update_s0) {
  if (!std::isfinite(temperature)) {
    throw std::invalid_argument("MgisLaw::set_temperature: non-finite value " +
                                std::to_string(temperature));
  }
  set_external_state_variable("Temperature", temperature, update_s0);
  temperature_ = temperature;
}

void MgisLaw::set_temperature(const Field<double>& temperature,
                              bool update_s0) {
  set_external_state_variable("Temperature", temperature, update_s0);
}

void MgisLaw::set_external_state_variable(const std::string& name, double value,
                                          bool update_s0) {
  detail::validate_scalar_esv(*behaviour_, name,
                              "MgisLaw::set_external_state_variable");
  if (!std::isfinite(value)) {
    throw std::invalid_argument(
        "MgisLaw::set_external_state_variable: non-finite value for '" + name +
        "': " + std::to_string(value));
  }
  const auto val = static_cast<mgis::real>(value);
  mgis::behaviour::setExternalStateVariable(
      manager_->s1, name, val, mgis::behaviour::MaterialStateManager::UPDATE);
  if (update_s0) {
    mgis::behaviour::setExternalStateVariable(
        manager_->s0, name, val, mgis::behaviour::MaterialStateManager::UPDATE);
  }
  EsvEntry entry;
  entry.is_field = false;
  entry.scalar = value;
  esv_s1_[name] = entry;
  if (update_s0) {
    esv_s0_[name] = std::move(entry);
  }
}

void MgisLaw::set_external_state_variable(const std::string& name,
                                          const Field<double>& field,
                                          bool update_s0) {
  detail::validate_scalar_esv(*behaviour_, name,
                              "MgisLaw::set_external_state_variable");
  detail::require_host_slab_shape(field, nx_, ny_, nz_,
                                  "external state variable '" + name + "'",
                                  "MgisLaw::set_external_state_variable");
  std::vector<mgis::real> values(field.size());
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const double v = field.host(i, j, k);
        if (!std::isfinite(v)) {
          throw std::invalid_argument(
              "MgisLaw::set_external_state_variable: non-finite value for '" +
              name + "' at voxel (i=" + std::to_string(i) + ", j=" +
              std::to_string(j) + ", k=" + std::to_string(k) + "): " +
              std::to_string(v));
        }
        values[point] = static_cast<mgis::real>(v);
      }
    }
  }
  mgis::behaviour::setExternalStateVariable(
      manager_->s1, name, std::span<mgis::real>(values),
      mgis::behaviour::MaterialStateManager::LOCAL_STORAGE,
      mgis::behaviour::MaterialStateManager::UPDATE);
  if (update_s0) {
    mgis::behaviour::setExternalStateVariable(
        manager_->s0, name, std::span<mgis::real>(values),
        mgis::behaviour::MaterialStateManager::LOCAL_STORAGE,
        mgis::behaviour::MaterialStateManager::UPDATE);
  }
  EsvEntry entry;
  entry.is_field = true;
  entry.values = std::move(values);
  if (update_s0) {
    esv_s0_[name] = entry;
  }
  esv_s1_[name] = std::move(entry);
}

std::vector<std::string> MgisLaw::internal_state_variable_names() const {
  std::vector<std::string> names;
  names.reserve(behaviour_->isvs.size());
  for (const auto& isv : behaviour_->isvs) {
    names.push_back(isv.name);
  }
  return names;
}

int MgisLaw::internal_state_variable_components(
    const std::string& name) const {
  const auto [offset, ncomp] = detail::resolve_isv(
      *behaviour_, hypothesis_, name, -1,
      "MgisLaw::internal_state_variable_components");
  (void)offset;
  return ncomp;
}

Field<double> MgisLaw::internal_state_variable(const std::string& name,
                                               int component,
                                               bool committed) const {
  const auto [offset, ncomp] =
      detail::resolve_isv(*behaviour_, hypothesis_, name, component,
                          "MgisLaw::internal_state_variable");
  (void)ncomp;
  const auto& state = committed ? manager_->s0 : manager_->s1;
  const auto stride =
      static_cast<std::size_t>(state.internal_state_variables_stride);
  Field<double> out(name, nx_, ny_, nz_);
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        out.host(i, j, k) = static_cast<double>(
            state.internal_state_variables[point * stride + offset +
                                           static_cast<std::size_t>(component)]);
      }
    }
  }
  return out;
}

void MgisLaw::set_internal_state_variable(const std::string& name,
                                          const Field<double>& field,
                                          int component, bool also_commit_s0) {
  const auto [offset, ncomp] =
      detail::resolve_isv(*behaviour_, hypothesis_, name, component,
                          "MgisLaw::set_internal_state_variable");
  (void)ncomp;
  detail::require_host_slab_shape(field, nx_, ny_, nz_,
                                  "internal state variable '" + name + "'",
                                  "MgisLaw::set_internal_state_variable");
  std::vector<mgis::real> values(field.size());
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const double v = field.host(i, j, k);
        if (!std::isfinite(v)) {
          throw std::invalid_argument(
              "MgisLaw::set_internal_state_variable: non-finite value for '" +
              name + "' at voxel (i=" + std::to_string(i) + ", j=" +
              std::to_string(j) + ", k=" + std::to_string(k) + "): " +
              std::to_string(v));
        }
        values[point] = static_cast<mgis::real>(v);
      }
    }
  }
  const auto s1_stride =
      static_cast<std::size_t>(manager_->s1.internal_state_variables_stride);
  const auto s0_stride =
      static_cast<std::size_t>(manager_->s0.internal_state_variables_stride);
  for (std::size_t p = 0; p != values.size(); ++p) {
    manager_->s1.internal_state_variables[p * s1_stride + offset +
                                          static_cast<std::size_t>(component)] =
        values[p];
    if (also_commit_s0) {
      manager_->s0.internal_state_variables
          [p * s0_stride + offset + static_cast<std::size_t>(component)] =
          values[p];
    }
  }
}

void MgisLaw::save_state(const std::string& path, const SpectralGrid& grid,
                         void* mpi_comm) const {
  MPI_Comm comm = core::to_mpi_comm(mpi_comm);
  void* const opaque_comm = core::from_mpi_comm(comm);

  core::collective_guard(opaque_comm, "MgisLaw::save_state preflight", [&] {
    if (path.empty()) {
      throw std::invalid_argument("MgisLaw::save_state: path must not be empty");
    }
    if (grid.Nx <= 0 || grid.Ny <= 0 || grid.Nz <= 0) {
      throw std::invalid_argument(
          "MgisLaw::save_state: global grid extents must be positive");
    }
    if (grid.ox0 < 0 || grid.oy0 < 0 || grid.oz0 < 0 ||
        grid.ox0 + nx_ > grid.Nx || grid.oy0 + ny_ > grid.Ny ||
        grid.oz0 + nz_ > grid.Nz) {
      throw std::invalid_argument(
          "MgisLaw::save_state: local slab does not fit global grid");
    }
  });

  H5Id fapl(require_h5(H5Pcreate(H5P_FILE_ACCESS), "create file access list"),
            H5Pclose);
  check_h5(H5Pset_fapl_mpio(fapl.get(), comm, MPI_INFO_NULL),
           "enable parallel file access");

  const std::string tmp = path + ".tmp";
  H5Id file(H5Fcreate(tmp.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, fapl.get()),
            H5Fclose);
  const std::string create_failure = core::collective_failure(
      file.get() >= 0, "MgisLaw::save_state: HDF5 failed to create " + tmp,
      opaque_comm);
  if (!create_failure.empty()) {
    throw std::runtime_error(create_failure);
  }

  const int n_grad = static_cast<int>(manager_->s0.gradients_stride);
  const int n_force =
      static_cast<int>(manager_->s0.thermodynamic_forces_stride);
  const int n_isv =
      static_cast<int>(manager_->s0.internal_state_variables_stride);

  write_int_attr(file.get(), "format_version", kStateFormatVersion);
  write_int_attr(file.get(), "nx", grid.Nx);
  write_int_attr(file.get(), "ny", grid.Ny);
  write_int_attr(file.get(), "nz", grid.Nz);
  write_double_attr(file.get(), "dt", dt_);
  write_string_attr(file.get(), "behaviour_name", behaviour_->behaviour);
  write_string_attr(file.get(), "hypothesis",
                    mgis::behaviour::toString(hypothesis_));
  write_int_attr(file.get(), "is_finite_strain",
                 is_finite_strain() ? 1 : 0);
  write_int_attr(file.get(), "finite_strain_stress",
                 static_cast<int>(finite_strain_stress_));
  write_int_attr(file.get(), "n_gradients", n_grad);
  write_int_attr(file.get(), "n_thermodynamic_forces", n_force);
  write_int_attr(file.get(), "n_isvs", n_isv);
  write_int_attr(file.get(), "n_isv_vars",
                 static_cast<int>(behaviour_->isvs.size()));
  for (std::size_t i = 0; i < behaviour_->isvs.size(); ++i) {
    write_string_attr(file.get(), ("isv_var_" + std::to_string(i)).c_str(),
                      behaviour_->isvs[i].name);
  }

  const hsize_t gdims[3] = {static_cast<hsize_t>(grid.Nz),
                            static_cast<hsize_t>(grid.Ny),
                            static_cast<hsize_t>(grid.Nx)};
  const hsize_t mdims[3] = {static_cast<hsize_t>(nz_),
                            static_cast<hsize_t>(ny_),
                            static_cast<hsize_t>(nx_)};
  const hsize_t start[3] = {static_cast<hsize_t>(grid.oz0),
                            static_cast<hsize_t>(grid.oy0),
                            static_cast<hsize_t>(grid.ox0)};

  H5Id fspace;
  H5Id mspace;
  H5Id dxpl;
  core::collective_guard(opaque_comm, "MgisLaw::save_state", [&] {
    fspace = H5Id(
        require_h5(H5Screate_simple(3, gdims, nullptr), "create dataspace"),
        H5Sclose);
    mspace = H5Id(
        require_h5(H5Screate_simple(3, mdims, nullptr), "create memory space"),
        H5Sclose);
    check_h5(H5Sselect_hyperslab(fspace.get(), H5S_SELECT_SET, start, nullptr,
                                 mdims, nullptr),
             "select hyperslab");
    dxpl = H5Id(
        require_h5(H5Pcreate(H5P_DATASET_XFER), "create transfer list"),
        H5Pclose);
    check_h5(H5Pset_dxpl_mpio(dxpl.get(), H5FD_MPIO_COLLECTIVE),
             "enable collective transfer");
  });

  const std::size_t npoints = static_cast<std::size_t>(nx_) *
                              static_cast<std::size_t>(ny_) *
                              static_cast<std::size_t>(nz_);
  std::vector<double> slab_buf(npoints);

  auto write_component_group = [&](const std::string& prefix, int count,
                                   const mgis::real* src, int stride) {
    for (int c = 0; c < count; ++c) {
      for (std::size_t p = 0; p < npoints; ++p) {
        slab_buf[p] = static_cast<double>(
            src[p * static_cast<std::size_t>(stride) +
                static_cast<std::size_t>(c)]);
      }
      const std::string dname = prefix + std::to_string(c);
      H5Id dset(H5Dcreate2(file.get(), dname.c_str(), H5T_NATIVE_DOUBLE,
                           fspace.get(), H5P_DEFAULT, H5P_DEFAULT,
                           H5P_DEFAULT),
                H5Oclose);
      const std::string dcreate_fail = core::collective_failure(
          dset.get() >= 0,
          "MgisLaw::save_state: HDF5 failed to create dataset " + dname,
          opaque_comm);
      if (!dcreate_fail.empty()) {
        throw std::runtime_error(dcreate_fail);
      }
      const herr_t write_status =
          H5Dwrite(dset.get(), H5T_NATIVE_DOUBLE, mspace.get(), fspace.get(),
                   dxpl.get(), slab_buf.data());
      core::collective_guard(opaque_comm, "MgisLaw::save_state", [&] {
        dset.close(("close dataset " + dname).c_str());
      });
      const std::string write_fail = core::collective_failure(
          write_status >= 0,
          "MgisLaw::save_state: HDF5 failed to write dataset " + dname,
          opaque_comm);
      if (!write_fail.empty()) {
        throw std::runtime_error(write_fail);
      }
    }
  };

  write_component_group("s0_grad_", n_grad, manager_->s0.gradients.data(),
                        n_grad);
  write_component_group("s0_force_", n_force,
                        manager_->s0.thermodynamic_forces.data(), n_force);
  write_component_group("s0_isv_", n_isv,
                        manager_->s0.internal_state_variables.data(), n_isv);

  core::collective_guard(opaque_comm, "MgisLaw::save_state",
                         [&] { file.close("close checkpoint file"); });
  MPI_Barrier(comm);

  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  bool renamed = true;
  std::string rename_error;
  try {
    if (rank == 0) {
      std::error_code ec;
      std::filesystem::rename(tmp, path, ec);
      if (ec) {
        renamed = false;
        rename_error = "MgisLaw::save_state: cannot rename " + tmp + " to " +
                       path + ": " + ec.message();
      }
    }
  } catch (const std::exception& error) {
    renamed = false;
    rename_error =
        std::string("MgisLaw::save_state: rename failed: ") + error.what();
  }
  const std::string rename_fail =
      core::collective_failure(renamed, rename_error, opaque_comm);
  if (!rename_fail.empty()) {
    throw std::runtime_error(rename_fail);
  }
}

void MgisLaw::load_state(const std::string& path, const SpectralGrid& grid,
                         void* mpi_comm) {
  MPI_Comm comm = core::to_mpi_comm(mpi_comm);
  void* const opaque_comm = core::from_mpi_comm(comm);

  core::collective_guard(opaque_comm, "MgisLaw::load_state preflight", [&] {
    if (path.empty()) {
      throw std::invalid_argument("MgisLaw::load_state: path must not be empty");
    }
    if (grid.Nx <= 0 || grid.Ny <= 0 || grid.Nz <= 0) {
      throw std::invalid_argument(
          "MgisLaw::load_state: global grid extents must be positive");
    }
    if (grid.ox0 < 0 || grid.oy0 < 0 || grid.oz0 < 0 ||
        grid.ox0 + nx_ > grid.Nx || grid.oy0 + ny_ > grid.Ny ||
        grid.oz0 + nz_ > grid.Nz) {
      throw std::invalid_argument(
          "MgisLaw::load_state: local slab does not fit global grid");
    }
  });

  H5Id fapl(require_h5(H5Pcreate(H5P_FILE_ACCESS), "create file access list"),
            H5Pclose);
  check_h5(H5Pset_fapl_mpio(fapl.get(), comm, MPI_INFO_NULL),
           "enable parallel file access");

  H5Id file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, fapl.get()), H5Fclose);
  const std::string open_fail = core::collective_failure(
      file.get() >= 0, "MgisLaw::load_state: cannot open " + path,
      opaque_comm);
  if (!open_fail.empty()) {
    throw std::runtime_error(open_fail);
  }

  double loaded_dt = 0.0;
  int n_grad = 0;
  int n_force = 0;
  int n_isv = 0;
  core::collective_guard(opaque_comm, "", [&] {
    const int version = read_int_attr(file.get(), "format_version");
    if (version != kStateFormatVersion) {
      throw std::runtime_error("MgisLaw::load_state: unsupported version " +
                               std::to_string(version));
    }
    const int fnx = read_int_attr(file.get(), "nx");
    const int fny = read_int_attr(file.get(), "ny");
    const int fnz = read_int_attr(file.get(), "nz");
    if (fnx != grid.Nx || fny != grid.Ny || fnz != grid.Nz) {
      throw std::runtime_error(
          "MgisLaw::load_state: grid mismatch (file " + std::to_string(fnx) +
          "x" + std::to_string(fny) + "x" + std::to_string(fnz) +
          ", solver " + std::to_string(grid.Nx) + "x" +
          std::to_string(grid.Ny) + "x" + std::to_string(grid.Nz) + ")");
    }
    loaded_dt = read_double_attr(file.get(), "dt");
    if (!detail::is_physical_time_step(loaded_dt)) {
      throw std::runtime_error("MgisLaw::load_state: invalid dt in file");
    }
    const std::string fbeh = read_string_attr(file.get(), "behaviour_name");
    if (fbeh != behaviour_->behaviour) {
      throw std::runtime_error("MgisLaw::load_state: behaviour mismatch (file '" +
                               fbeh + "', law '" + behaviour_->behaviour + "')");
    }
    const std::string fhyp = read_string_attr(file.get(), "hypothesis");
    const std::string expected_hyp = mgis::behaviour::toString(hypothesis_);
    if (fhyp != expected_hyp) {
      throw std::runtime_error("MgisLaw::load_state: hypothesis mismatch (file '" +
                               fhyp + "', law '" + expected_hyp + "')");
    }
    const int f_fs = read_int_attr(file.get(), "is_finite_strain");
    if ((f_fs != 0) != is_finite_strain()) {
      throw std::runtime_error(
          "MgisLaw::load_state: finite-strain mode mismatch");
    }
    if (is_finite_strain()) {
      const int f_fsm = read_int_attr(file.get(), "finite_strain_stress");
      if (f_fsm != static_cast<int>(finite_strain_stress_)) {
        throw std::runtime_error(
            "MgisLaw::load_state: finite-strain stress measure mismatch");
      }
    }
    n_grad = read_int_attr(file.get(), "n_gradients");
    n_force = read_int_attr(file.get(), "n_thermodynamic_forces");
    n_isv = read_int_attr(file.get(), "n_isvs");
    if (n_grad < 0 || n_grad > kMaxStateComponents || n_force < 0 ||
        n_force > kMaxStateComponents || n_isv < 0 ||
        n_isv > kMaxStateComponents) {
      throw std::runtime_error("MgisLaw::load_state: invalid component count");
    }
    if (n_grad != static_cast<int>(manager_->s0.gradients_stride) ||
        n_force !=
            static_cast<int>(manager_->s0.thermodynamic_forces_stride) ||
        n_isv !=
            static_cast<int>(manager_->s0.internal_state_variables_stride)) {
      throw std::runtime_error(
          "MgisLaw::load_state: state stride mismatch with loaded behaviour");
    }
    const int n_isv_vars = read_int_attr(file.get(), "n_isv_vars");
    if (n_isv_vars != static_cast<int>(behaviour_->isvs.size())) {
      throw std::runtime_error("MgisLaw::load_state: ISV variable count mismatch");
    }
    for (int i = 0; i < n_isv_vars; ++i) {
      const std::string fname =
          read_string_attr(file.get(), ("isv_var_" + std::to_string(i)).c_str());
      if (fname != behaviour_->isvs[static_cast<std::size_t>(i)].name) {
        throw std::runtime_error("MgisLaw::load_state: ISV name mismatch at " +
                                 std::to_string(i));
      }
    }
  });

  const std::size_t npoints = static_cast<std::size_t>(nx_) *
                              static_cast<std::size_t>(ny_) *
                              static_cast<std::size_t>(nz_);
  const hsize_t mdims[3] = {static_cast<hsize_t>(nz_),
                            static_cast<hsize_t>(ny_),
                            static_cast<hsize_t>(nx_)};
  const hsize_t start[3] = {static_cast<hsize_t>(grid.oz0),
                            static_cast<hsize_t>(grid.oy0),
                            static_cast<hsize_t>(grid.ox0)};

  H5Id mspace;
  H5Id dxpl;
  std::vector<std::vector<double>> grad_stage;
  std::vector<std::vector<double>> force_stage;
  std::vector<std::vector<double>> isv_stage;
  core::collective_guard(opaque_comm, "MgisLaw::load_state", [&] {
    mspace = H5Id(
        require_h5(H5Screate_simple(3, mdims, nullptr), "create memory space"),
        H5Sclose);
    dxpl = H5Id(
        require_h5(H5Pcreate(H5P_DATASET_XFER), "create transfer list"),
        H5Pclose);
    check_h5(H5Pset_dxpl_mpio(dxpl.get(), H5FD_MPIO_COLLECTIVE),
             "enable collective transfer");
    grad_stage.assign(static_cast<std::size_t>(n_grad),
                      std::vector<double>(npoints, 0.0));
    force_stage.assign(static_cast<std::size_t>(n_force),
                       std::vector<double>(npoints, 0.0));
    isv_stage.assign(static_cast<std::size_t>(n_isv),
                     std::vector<double>(npoints, 0.0));
  });

  auto read_component_group = [&](const std::string& prefix, int count,
                                  std::vector<std::vector<double>>& stage) {
    for (int c = 0; c < count; ++c) {
      const std::string dname = prefix + std::to_string(c);
      H5Id dset(H5Dopen2(file.get(), dname.c_str(), H5P_DEFAULT), H5Oclose);
      const std::string dopen_fail = core::collective_failure(
          dset.get() >= 0, "MgisLaw::load_state: missing dataset " + dname,
          opaque_comm);
      if (!dopen_fail.empty()) {
        throw std::runtime_error(dopen_fail);
      }
      H5Id fspace;
      core::collective_guard(opaque_comm, "MgisLaw::load_state", [&] {
        fspace = H5Id(
            require_h5(H5Dget_space(dset.get()), "get dataspace of " + dname),
            H5Sclose);
        validate_dataset_space_3d(fspace.get(), dname, grid.Nx, grid.Ny,
                                  grid.Nz);
        check_h5(H5Sselect_hyperslab(fspace.get(), H5S_SELECT_SET, start,
                                     nullptr, mdims, nullptr),
                 "select hyperslab");
      });
      const herr_t read_status =
          H5Dread(dset.get(), H5T_NATIVE_DOUBLE, mspace.get(), fspace.get(),
                  dxpl.get(), stage[static_cast<std::size_t>(c)].data());
      core::collective_guard(opaque_comm, "MgisLaw::load_state", [&] {
        dset.close(("close dataset " + dname).c_str());
      });
      const std::string read_fail = core::collective_failure(
          read_status >= 0,
          "MgisLaw::load_state: HDF5 failed to read dataset " + dname,
          opaque_comm);
      if (!read_fail.empty()) {
        throw std::runtime_error(read_fail);
      }
      core::collective_guard(opaque_comm, "MgisLaw::load_state", [&] {
        for (double v : stage[static_cast<std::size_t>(c)]) {
          if (!std::isfinite(v)) {
            throw std::runtime_error("MgisLaw::load_state: non-finite entry in " +
                                     dname);
          }
        }
      });
    }
  };

  read_component_group("s0_grad_", n_grad, grad_stage);
  read_component_group("s0_force_", n_force, force_stage);
  read_component_group("s0_isv_", n_isv, isv_stage);

  core::collective_guard(opaque_comm, "MgisLaw::load_state",
                         [&] { file.close("close checkpoint file"); });

  // Commit staged data to s0 and s1 only after all checks succeeded.
  dt_ = loaded_dt;
  auto scatter_group = [&](const std::vector<std::vector<double>>& stage,
                           mgis::real* dst0, mgis::real* dst1, int stride) {
    for (int c = 0; c < stride; ++c) {
      const auto& buf = stage[static_cast<std::size_t>(c)];
      for (std::size_t p = 0; p < npoints; ++p) {
        const auto val = static_cast<mgis::real>(buf[p]);
        dst0[p * static_cast<std::size_t>(stride) +
             static_cast<std::size_t>(c)] = val;
        dst1[p * static_cast<std::size_t>(stride) +
             static_cast<std::size_t>(c)] = val;
      }
    }
  };
  scatter_group(grad_stage, manager_->s0.gradients.data(),
                manager_->s1.gradients.data(), n_grad);
  scatter_group(force_stage, manager_->s0.thermodynamic_forces.data(),
                manager_->s1.thermodynamic_forces.data(), n_force);
  scatter_group(isv_stage, manager_->s0.internal_state_variables.data(),
                manager_->s1.internal_state_variables.data(), n_isv);
}

void MgisLaw::set_rotation(const std::array<double, 9>& r_row_major) {
  detail::validate_rotation_matrix(r_row_major, "MgisLaw::set_rotation");
  if (hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN) {
    detail::check_plane_strain_rotation(r_row_major, "MgisLaw::set_rotation");
  }
  has_rotation_ = true;
  rotation_is_field_ = false;
  uniform_rotation_ = r_row_major;
  field_rotations_.clear();
}

void MgisLaw::set_rotation_field(const std::vector<Field<double>>& r9_fields) {
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  auto packed = detail::validate_and_pack_rotation_fields(
      r9_fields, nx_, ny_, nz_, plane_strain, "MgisLaw::set_rotation_field");
  has_rotation_ = true;
  rotation_is_field_ = true;
  field_rotations_ = std::move(packed);
}

std::vector<Field<double>> MgisLaw::euler_bunge_to_rotation(
    const Field<double>& phi1, const Field<double>& Phi,
    const Field<double>& phi2) {
  if (phi1.residency() != FieldResidency::Host ||
      Phi.residency() != FieldResidency::Host ||
      phi2.residency() != FieldResidency::Host) {
    throw std::invalid_argument(
        "MgisLaw::euler_bunge_to_rotation: angle fields must be Host-resident");
  }
  const auto shape = phi1.shape3();
  if (Phi.shape3() != shape || phi2.shape3() != shape) {
    throw std::invalid_argument(
        "MgisLaw::euler_bunge_to_rotation: angle fields must share one shape");
  }
  const int nx = shape[0];
  const int ny = shape[1];
  const int nz = shape[2];
  std::vector<Field<double>> r9;
  r9.reserve(9);
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      r9.emplace_back("R" + std::to_string(row) + std::to_string(col), nx, ny,
                      nz);
    }
  }
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double a1 = phi1.host(i, j, k);
        const double a2 = Phi.host(i, j, k);
        const double a3 = phi2.host(i, j, k);
        if (!std::isfinite(a1) || !std::isfinite(a2) || !std::isfinite(a3)) {
          throw std::invalid_argument(
              "MgisLaw::euler_bunge_to_rotation: non-finite Euler angle at "
              "voxel (i=" +
              std::to_string(i) + ", j=" + std::to_string(j) + ", k=" +
              std::to_string(k) + ")");
        }
        const double c1 = std::cos(a1);
        const double s1 = std::sin(a1);
        const double c = std::cos(a2);
        const double s = std::sin(a2);
        const double c2 = std::cos(a3);
        const double s2 = std::sin(a3);
        r9[0].host(i, j, k) = c1 * c2 - s1 * s2 * c;
        r9[1].host(i, j, k) = s1 * c2 + c1 * s2 * c;
        r9[2].host(i, j, k) = s2 * s;
        r9[3].host(i, j, k) = -c1 * s2 - s1 * c2 * c;
        r9[4].host(i, j, k) = -s1 * s2 + c1 * c2 * c;
        r9[5].host(i, j, k) = c2 * s;
        r9[6].host(i, j, k) = s1 * s;
        r9[7].host(i, j, k) = -c1 * s;
        r9[8].host(i, j, k) = c;
      }
    }
  }
  return r9;
}

bool MgisLaw::is_finite_strain() const noexcept {
  return behaviour_->btype ==
         mgis::behaviour::Behaviour::STANDARDFINITESTRAINBEHAVIOUR;
}

void MgisLaw::set_finite_strain_options(
    MgisFiniteStrainStress stress_measure) {
  if (!is_finite_strain()) {
    throw std::logic_error(
        "MgisLaw::set_finite_strain_options: behaviour '" +
        behaviour_->behaviour + "' is not a finite-strain behaviour");
  }
  if (stress_measure == finite_strain_stress_) {
    return;
  }
  auto new_behaviour = std::make_unique<mgis::behaviour::Behaviour>(
      detail::load_behaviour_or_throw(library_path_, behaviour_name_,
                                      hypothesis_, stress_measure,
                                      "MgisLaw::set_finite_strain_options"));
  const mgis::size_type npoints = static_cast<mgis::size_type>(
      static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_) *
      static_cast<std::size_t>(nz_));
  // Allocate Behaviour on the heap so MaterialDataManager's `const Behaviour&`
  // binding remains stable, and perform every fallible step before committing.
  auto new_manager = std::make_unique<mgis::behaviour::MaterialDataManager>(
      *new_behaviour, npoints);
  detail::write_material_properties(new_manager->s1, *new_behaviour, nx_, ny_,
                                    nz_, material_properties_, nullptr,
                                    "MgisLaw::set_finite_strain_options");
  write_temperature_initial(new_manager->s1, *new_behaviour, temperature_);
  mgis::behaviour::update(*new_manager);

  auto replay_esvs = [](mgis::behaviour::MaterialStateManager& state,
                        std::map<std::string, EsvEntry>& cache) {
    for (auto& [esv_name, entry] : cache) {
      if (entry.is_field) {
        mgis::behaviour::setExternalStateVariable(
            state, esv_name, std::span<mgis::real>(entry.values),
            mgis::behaviour::MaterialStateManager::LOCAL_STORAGE,
            mgis::behaviour::MaterialStateManager::UPDATE);
      } else {
        mgis::behaviour::setExternalStateVariable(
            state, esv_name, static_cast<mgis::real>(entry.scalar),
            mgis::behaviour::MaterialStateManager::UPDATE);
      }
    }
  };
  replay_esvs(new_manager->s1, esv_s1_);
  replay_esvs(new_manager->s0, esv_s0_);

  // Commit in destruction-safe order: old manager_ destroys while old
  // behaviour_ is still alive, then old behaviour_ is destroyed.
  manager_ = std::move(new_manager);
  behaviour_ = std::move(new_behaviour);
  finite_strain_stress_ = stress_measure;
}

void MgisLaw::stress(const std::vector<Field<double>>& strain,
                     std::vector<Field<double>>& sigma) {
  if (is_finite_strain() &&
      finite_strain_stress_ != MgisFiniteStrainStress::Cauchy) {
    throw std::logic_error(
        "MgisLaw::stress: symmetric LocalLaw::stress requires "
        "MgisFiniteStrainStress::Cauchy for finite-strain behaviours "
        "(use stress_finite_strain for PK1/PK2)");
  }
  detail::require_component_buffers(
      strain, sigma, detail::kStrainComponentCount,
      detail::kStrainComponentCount, "strain", "stress", nx_, ny_, nz_,
      "MgisLaw::stress");
  detail::require_finite_components(strain, nx_, ny_, nz_, "strain",
                                    "MgisLaw::stress");
  if (is_finite_strain()) {
    pack_sym_as_finite_gradients(strain);
    detail::integrate_from_s0(
        *manager_, *behaviour_,
        mgis::behaviour::IntegrationType::INTEGRATION_NO_TANGENT_OPERATOR, dt_,
        "MgisLaw::stress");
    unpack_finite_cauchy_as_sym(sigma);
    return;
  }
  pack_gradients(strain);
  detail::integrate_from_s0(
      *manager_, *behaviour_,
      mgis::behaviour::IntegrationType::INTEGRATION_NO_TANGENT_OPERATOR, dt_,
      "MgisLaw::stress");
  unpack_forces(sigma);
}

void MgisLaw::stress_and_tangent(const std::vector<Field<double>>& strain,
                                 std::vector<Field<double>>& sigma,
                                 std::vector<Field<double>>& tangent) {
  if (is_finite_strain() &&
      finite_strain_stress_ != MgisFiniteStrainStress::Cauchy) {
    throw std::logic_error(
        "MgisLaw::stress_and_tangent: symmetric LocalLaw::stress_and_tangent "
        "requires MgisFiniteStrainStress::Cauchy for finite-strain behaviours "
        "(use stress_and_tangent_finite_strain for PK1/PK2)");
  }
  detail::require_component_buffers(
      strain, sigma, detail::kStrainComponentCount,
      detail::kStrainComponentCount, "strain", "stress", nx_, ny_, nz_,
      "MgisLaw::stress_and_tangent");
  detail::require_finite_components(strain, nx_, ny_, nz_, "strain",
                                    "MgisLaw::stress_and_tangent");
  if (is_finite_strain()) {
    pack_sym_as_finite_gradients(strain);
    detail::integrate_from_s0(
        *manager_, *behaviour_,
        mgis::behaviour::IntegrationType::INTEGRATION_CONSISTENT_TANGENT_OPERATOR,
        dt_, "MgisLaw::stress_and_tangent");
    unpack_finite_cauchy_tangent_as_sym(sigma, tangent);
    return;
  }
  pack_gradients(strain);
  detail::integrate_from_s0(
      *manager_, *behaviour_,
      mgis::behaviour::IntegrationType::INTEGRATION_CONSISTENT_TANGENT_OPERATOR,
      dt_, "MgisLaw::stress_and_tangent");
  unpack_forces_and_tangent(sigma, tangent);
}

void MgisLaw::stress_finite_strain(const std::vector<Field<double>>& F9,
                                   std::vector<Field<double>>& stress9) {
  if (!is_finite_strain()) {
    throw std::logic_error(
        "MgisLaw::stress_finite_strain: behaviour '" + behaviour_->behaviour +
        "' is not a finite-strain behaviour");
  }
  detail::require_component_buffers(
      F9, stress9, detail::kTensorComponentCount, detail::kTensorComponentCount,
      "deformation gradient", "stress", nx_, ny_, nz_,
      "MgisLaw::stress_finite_strain");
  detail::require_finite_components(F9, nx_, ny_, nz_, "deformation gradient",
                                    "MgisLaw::stress_finite_strain");
  pack_finite_gradients(F9);
  detail::integrate_from_s0(
      *manager_, *behaviour_,
      mgis::behaviour::IntegrationType::INTEGRATION_NO_TANGENT_OPERATOR, dt_,
      "MgisLaw::stress_finite_strain");
  unpack_finite_forces(stress9);
}

void MgisLaw::stress_and_tangent_finite_strain(
    const std::vector<Field<double>>& F9, std::vector<Field<double>>& stress9,
    std::vector<Field<double>>& tangent81) {
  if (!is_finite_strain()) {
    throw std::logic_error(
        "MgisLaw::stress_and_tangent_finite_strain: behaviour '" +
        behaviour_->behaviour + "' is not a finite-strain behaviour");
  }
  detail::require_component_buffers(
      F9, stress9, detail::kTensorComponentCount, detail::kTensorComponentCount,
      "deformation gradient", "stress", nx_, ny_, nz_,
      "MgisLaw::stress_and_tangent_finite_strain");
  detail::require_finite_components(
      F9, nx_, ny_, nz_, "deformation gradient",
      "MgisLaw::stress_and_tangent_finite_strain");
  pack_finite_gradients(F9);
  detail::integrate_from_s0(
      *manager_, *behaviour_,
      mgis::behaviour::IntegrationType::INTEGRATION_CONSISTENT_TANGENT_OPERATOR,
      dt_, "MgisLaw::stress_and_tangent_finite_strain");
  unpack_finite_forces_and_tangent(F9, stress9, tangent81);
}

void MgisLaw::pack_gradients(const std::vector<Field<double>>& strain) const {
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  if (plane_strain) {
    for (int k = 0; k != nz_; ++k) {
      for (int j = 0; j != ny_; ++j) {
        for (int i = 0; i != nx_; ++i) {
          const double xz = strain[detail::kAntiPlaneComponentXz].host(i, j, k);
          const double yz = strain[detail::kAntiPlaneComponentYz].host(i, j, k);
          if (xz != 0.0 || yz != 0.0) {
            throw std::runtime_error(
                "MgisLaw: non-zero anti-plane strain (xz = " +
                std::to_string(xz) + ", yz = " + std::to_string(yz) +
                ") at voxel (i=" + std::to_string(i) + ", j=" +
                std::to_string(j) + ", k=" + std::to_string(k) +
                "): MGIS's PlaneStrain hypothesis cannot express the "
                "anti-plane components (a permanent hypothesis limitation, "
                "design note section 9); use MgisHypothesis::Tridimensional "
                "for 2D mechanics");
          }
        }
      }
    }
  }
  const auto stride =
      static_cast<std::size_t>(manager_->s1.gradients_stride);
  mgis::real* const gradients = manager_->s1.gradients.data();
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * stride;
        if (!has_rotation_) {
          for (int c = 0; c != ng_; ++c) {
            gradients[base + static_cast<std::size_t>(c)] =
                static_cast<mgis::real>(
                    strain[static_cast<std::size_t>(c)].host(i, j, k));
          }
        } else {
          double eps_g[6] = {};
          for (int c = 0; c < detail::kStrainComponentCount; ++c) {
            eps_g[c] = strain[static_cast<std::size_t>(c)].host(i, j, k);
          }
          const auto& r =
              rotation_is_field_ ? field_rotations_[point] : uniform_rotation_;
          double eps_m[6] = {};
          detail::rotate_sym_global_to_material(r, eps_g, eps_m);
          for (int c = 0; c != ng_; ++c) {
            gradients[base + static_cast<std::size_t>(c)] =
                static_cast<mgis::real>(eps_m[c]);
          }
        }
      }
    }
  }
}

void MgisLaw::unpack_forces(std::vector<Field<double>>& sigma) const {
  const auto stride =
      static_cast<std::size_t>(manager_->s1.thermodynamic_forces_stride);
  const mgis::real* const forces =
      manager_->s1.thermodynamic_forces.data();
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * stride;
        for (int c = 0; c != ng_; ++c) {
          const double value =
              static_cast<double>(forces[base + static_cast<std::size_t>(c)]);
          if (!std::isfinite(value)) {
            throw std::runtime_error(
                "MgisLaw: non-finite stress component " + std::to_string(c) +
                " at voxel (i=" + std::to_string(i) + ", j=" +
                std::to_string(j) + ", k=" + std::to_string(k) +
                "): value " + std::to_string(value));
          }
        }
      }
    }
  }
  point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * stride;
        if (!has_rotation_) {
          for (int c = 0; c != ng_; ++c) {
            sigma[static_cast<std::size_t>(c)].host(i, j, k) =
                static_cast<double>(forces[base + static_cast<std::size_t>(c)]);
          }
          if (plane_strain) {
            sigma[detail::kAntiPlaneComponentXz].host(i, j, k) = 0.0;
            sigma[detail::kAntiPlaneComponentYz].host(i, j, k) = 0.0;
          }
        } else {
          double sig_m[6] = {};
          for (int c = 0; c != ng_; ++c) {
            sig_m[c] =
                static_cast<double>(forces[base + static_cast<std::size_t>(c)]);
          }
          const auto& r =
              rotation_is_field_ ? field_rotations_[point] : uniform_rotation_;
          double sig_g[6] = {};
          detail::rotate_sym_material_to_global(r, sig_m, sig_g);
          for (int c = 0; c < detail::kStrainComponentCount; ++c) {
            sigma[static_cast<std::size_t>(c)].host(i, j, k) = sig_g[c];
          }
          if (plane_strain) {
            sigma[detail::kAntiPlaneComponentXz].host(i, j, k) = 0.0;
            sigma[detail::kAntiPlaneComponentYz].host(i, j, k) = 0.0;
          }
        }
      }
    }
  }
}

void MgisLaw::unpack_forces_and_tangent(
    std::vector<Field<double>>& sigma,
    std::vector<Field<double>>& tangent) const {
  unpack_forces(sigma);
  const auto kstride = static_cast<std::size_t>(manager_->K_stride);
  const mgis::real* const K = manager_->K.data();
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * kstride;
        for (int a = 0; a != detail::kStrainComponentCount; ++a) {
          for (int b = 0; b != detail::kStrainComponentCount; ++b) {
            if (!plane_strain || (a < ng_ && b < ng_)) {
              const double value = static_cast<double>(
                  K[base + static_cast<std::size_t>(a * ng_ + b)]);
              if (!std::isfinite(value)) {
                throw std::runtime_error(
                    "MgisLaw: non-finite tangent entry K(" + std::to_string(a) +
                    ", " + std::to_string(b) + ") at voxel (i=" +
                    std::to_string(i) + ", j=" + std::to_string(j) + ", k=" +
                    std::to_string(k) + "): value " + std::to_string(value));
              }
            }
          }
        }
      }
    }
  }
  if (tangent.size() != static_cast<std::size_t>(detail::kTangentComponentCount)) {
    tangent.clear();
    tangent.reserve(detail::kTangentComponentCount);
    for (int a = 0; a != detail::kTangentComponentCount; ++a) {
      tangent.emplace_back("K" + std::to_string(a), nx_, ny_, nz_);
    }
  } else {
    for (std::size_t a = 0; a != tangent.size(); ++a) {
      detail::require_host_slab_shape(
          tangent[a], nx_, ny_, nz_,
          "tangent component " + std::to_string(a),
          "MgisLaw::stress_and_tangent");
    }
  }
  point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * kstride;
        double k_m[36] = {};
        for (int a = 0; a != detail::kStrainComponentCount; ++a) {
          for (int b = 0; b != detail::kStrainComponentCount; ++b) {
            if (!plane_strain || (a < ng_ && b < ng_)) {
              k_m[a * 6 + b] = static_cast<double>(
                  K[base + static_cast<std::size_t>(a * ng_ + b)]);
            }
          }
        }
        if (!has_rotation_) {
          for (int c = 0; c != detail::kTangentComponentCount; ++c) {
            tangent[static_cast<std::size_t>(c)].host(i, j, k) = k_m[c];
          }
        } else {
          const auto& r =
              rotation_is_field_ ? field_rotations_[point] : uniform_rotation_;
          double k_g[36] = {};
          detail::rotate_sym_tangent_material_to_global(r, k_m, k_g);
          for (int c = 0; c != detail::kTangentComponentCount; ++c) {
            tangent[static_cast<std::size_t>(c)].host(i, j, k) = k_g[c];
          }
        }
      }
    }
  }
}

void MgisLaw::pack_finite_gradients(const std::vector<Field<double>>& F9) const {
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  const int nf = detail::mgis_finite_tensor_count(hypothesis_);
  if (plane_strain) {
    for (int k = 0; k != nz_; ++k) {
      for (int j = 0; j != ny_; ++j) {
        for (int i = 0; i != nx_; ++i) {
          for (int c = 5; c < detail::kTensorComponentCount; ++c) {
            const double v = F9[static_cast<std::size_t>(c)].host(i, j, k);
            if (v != 0.0) {
              throw std::runtime_error(
                  "MgisLaw: non-zero out-of-plane deformation gradient "
                  "component " +
                  std::to_string(c) + " under PlaneStrain at voxel (i=" +
                  std::to_string(i) + ", j=" + std::to_string(j) + ", k=" +
                  std::to_string(k) + ")");
            }
          }
        }
      }
    }
  }
  const auto stride =
      static_cast<std::size_t>(manager_->s1.gradients_stride);
  mgis::real* const gradients = manager_->s1.gradients.data();
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * stride;
        if (!has_rotation_) {
          for (int c = 0; c < nf; ++c) {
            gradients[base + static_cast<std::size_t>(c)] =
                static_cast<mgis::real>(
                    F9[static_cast<std::size_t>(c)].host(i, j, k));
          }
        } else {
          double f_g[9] = {};
          for (int c = 0; c < 9; ++c) {
            f_g[c] = F9[static_cast<std::size_t>(c)].host(i, j, k);
          }
          const auto& r =
              rotation_is_field_ ? field_rotations_[point] : uniform_rotation_;
          double f_m[9] = {};
          detail::rotate_tensor_global_to_material(r, f_g, f_m);
          for (int c = 0; c < nf; ++c) {
            gradients[base + static_cast<std::size_t>(c)] =
                static_cast<mgis::real>(f_m[c]);
          }
        }
      }
    }
  }
}

void MgisLaw::unpack_finite_forces(std::vector<Field<double>>& stress9) const {
  const auto stride =
      static_cast<std::size_t>(manager_->s1.thermodynamic_forces_stride);
  const mgis::real* const forces = manager_->s1.thermodynamic_forces.data();
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  const int n_out = static_cast<int>(stride);
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * stride;
        for (int c = 0; c < n_out; ++c) {
          const double v =
              static_cast<double>(forces[base + static_cast<std::size_t>(c)]);
          if (!std::isfinite(v)) {
            throw std::runtime_error(
                "MgisLaw: non-finite finite-strain stress component " +
                std::to_string(c) + " at voxel (i=" + std::to_string(i) +
                ", j=" + std::to_string(j) + ", k=" + std::to_string(k) + ")");
          }
        }
        double s_m[9] = {};
        if (finite_strain_stress_ == MgisFiniteStrainStress::PK1) {
          for (int c = 0; c < n_out; ++c) {
            s_m[c] =
                static_cast<double>(forces[base + static_cast<std::size_t>(c)]);
          }
        } else {
          // Symmetric StressStensor (Cauchy or PK2): MGIS stores [xx,yy,zz,sqrt2*xy,...].
          s_m[0] = static_cast<double>(forces[base + 0]);
          s_m[1] = static_cast<double>(forces[base + 1]);
          s_m[2] = static_cast<double>(forces[base + 2]);
          const double sxy =
              static_cast<double>(forces[base + 3]) * detail::kInvSqrt2;
          s_m[3] = sxy;
          s_m[4] = sxy;
          if (!plane_strain) {
            const double sxz =
                static_cast<double>(forces[base + 4]) * detail::kInvSqrt2;
            const double syz =
                static_cast<double>(forces[base + 5]) * detail::kInvSqrt2;
            s_m[5] = sxz;
            s_m[6] = sxz;
            s_m[7] = syz;
            s_m[8] = syz;
          }
        }
        if (!has_rotation_) {
          for (int c = 0; c < 9; ++c) {
            stress9[static_cast<std::size_t>(c)].host(i, j, k) = s_m[c];
          }
        } else {
          const auto& r =
              rotation_is_field_ ? field_rotations_[point] : uniform_rotation_;
          double s_g[9] = {};
          detail::rotate_tensor_material_to_global(r, s_m, s_g);
          for (int c = 0; c < 9; ++c) {
            stress9[static_cast<std::size_t>(c)].host(i, j, k) = s_g[c];
          }
        }
      }
    }
  }
}

void MgisLaw::unpack_finite_forces_and_tangent(
    const std::vector<Field<double>>& F9, std::vector<Field<double>>& stress9,
    std::vector<Field<double>>& tangent81) const {
  unpack_finite_forces(stress9);
  const auto kstride = static_cast<std::size_t>(manager_->K_stride);
  const mgis::real* const K = manager_->K.data();
  const auto gstride = static_cast<std::size_t>(manager_->s1.gradients_stride);
  const mgis::real* const F_m_buf = manager_->s1.gradients.data();
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  const int nf = detail::mgis_finite_tensor_count(hypothesis_);
  const int ns = static_cast<int>(manager_->s1.thermodynamic_forces_stride);
  (void)F9;

  if (tangent81.size() !=
      static_cast<std::size_t>(detail::kFiniteTangentComponentCount)) {
    tangent81.clear();
    tangent81.reserve(detail::kFiniteTangentComponentCount);
    for (int a = 0; a != detail::kFiniteTangentComponentCount; ++a) {
      tangent81.emplace_back("K" + std::to_string(a), nx_, ny_, nz_);
    }
  } else {
    for (std::size_t a = 0; a != tangent81.size(); ++a) {
      detail::require_host_slab_shape(
          tangent81[a], nx_, ny_, nz_,
          "tangent81 component " + std::to_string(a),
          "MgisLaw::stress_and_tangent_finite_strain");
    }
  }

  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * kstride;
        for (std::size_t idx = 0; idx < kstride; ++idx) {
          if (!std::isfinite(static_cast<double>(K[base + idx]))) {
            throw std::runtime_error(
                "MgisLaw: non-finite finite-strain tangent at voxel (i=" +
                std::to_string(i) + ", j=" + std::to_string(j) + ", k=" +
                std::to_string(k) + ")");
          }
        }
        double k_m[81] = {};
        if (finite_strain_stress_ == MgisFiniteStrainStress::PK1) {
          for (int a = 0; a < nf; ++a) {
            for (int b = 0; b < nf; ++b) {
              k_m[a * 9 + b] = static_cast<double>(
                  K[base + static_cast<std::size_t>(a * nf + b)]);
            }
          }
        } else if (finite_strain_stress_ == MgisFiniteStrainStress::Cauchy) {
          // Map symmetric Cauchy rows [0,1,2,3,4,5] -> 9-tensor rows [0,1,2,3,3,4,4,5,5]
          // dividing TFEL Stensor shear rows (3..5) by sqrt(2).
          constexpr int row_to_sym[9] = {0, 1, 2, 3, 3, 4, 4, 5, 5};
          for (int r9 = 0; r9 < 9; ++r9) {
            const int sr = row_to_sym[r9];
            if (plane_strain && sr >= ns) {
              continue;
            }
            const double scale = (sr >= 3) ? detail::kInvSqrt2 : 1.0;
            for (int b = 0; b < nf; ++b) {
              k_m[r9 * 9 + b] =
                  scale * static_cast<double>(
                              K[base + static_cast<std::size_t>(sr * nf + b)]);
            }
          }
        } else {
          // PK2: MGIS K is DS_DEGL (ns x ns in TFEL Stensor storage).
          // Convert dS_hat / dE_hat = S^{-1} K_mgis S, then multiply by dE_hat / dF.
          const auto gbase = point * gstride;
          double fm[3][3] = {};
          fm[0][0] = static_cast<double>(F_m_buf[gbase + 0]);
          fm[1][1] = static_cast<double>(F_m_buf[gbase + 1]);
          fm[2][2] = static_cast<double>(F_m_buf[gbase + 2]);
          fm[0][1] = static_cast<double>(F_m_buf[gbase + 3]);
          fm[1][0] = static_cast<double>(F_m_buf[gbase + 4]);
          if (!plane_strain) {
            fm[0][2] = static_cast<double>(F_m_buf[gbase + 5]);
            fm[2][0] = static_cast<double>(F_m_buf[gbase + 6]);
            fm[1][2] = static_cast<double>(F_m_buf[gbase + 7]);
            fm[2][1] = static_cast<double>(F_m_buf[gbase + 8]);
          }
          // dE_hat[c] / dF[b] for c in 0..5, b in 0..8
          constexpr int k_col[9] = {0, 1, 2, 0, 1, 0, 2, 1, 2};
          constexpr int l_col[9] = {0, 1, 2, 1, 0, 2, 0, 2, 1};
          constexpr int sym_k[6] = {0, 1, 2, 0, 0, 1};
          constexpr int sym_l[6] = {0, 1, 2, 1, 2, 2};
          double dEdF[6][9] = {};
          for (int c = 0; c < 6; ++c) {
            const int Kc = sym_k[c];
            const int Lc = sym_l[c];
            for (int b = 0; b < nf; ++b) {
              const int pb = k_col[b];
              const int Qb = l_col[b];
              double val = 0.0;
              if (Kc == Qb) val += 0.5 * fm[pb][Lc];
              if (Lc == Qb) val += 0.5 * fm[pb][Kc];
              dEdF[c][b] = val;
            }
          }
          double dSdF_sym[6][9] = {};
          for (int a = 0; a < ns; ++a) {
            const double inv_sa = (a >= 3) ? detail::kInvSqrt2 : 1.0;
            for (int b = 0; b < nf; ++b) {
              double acc = 0.0;
              for (int c = 0; c < ns; ++c) {
                const double sc = (c >= 3) ? detail::kSqrt2 : 1.0;
                const double kab = static_cast<double>(
                    K[base + static_cast<std::size_t>(a * ns + c)]);
                acc += (inv_sa * kab * sc) * dEdF[c][b];
              }
              dSdF_sym[a][b] = acc;
            }
          }
          constexpr int row_to_sym[9] = {0, 1, 2, 3, 3, 4, 4, 5, 5};
          for (int r9 = 0; r9 < 9; ++r9) {
            const int sr = row_to_sym[r9];
            if (plane_strain && sr >= ns) {
              continue;
            }
            for (int b = 0; b < nf; ++b) {
              k_m[r9 * 9 + b] = dSdF_sym[sr][b];
            }
          }
        }

        if (!has_rotation_) {
          for (int c = 0; c < detail::kFiniteTangentComponentCount; ++c) {
            tangent81[static_cast<std::size_t>(c)].host(i, j, k) = k_m[c];
          }
        } else {
          const auto& r =
              rotation_is_field_ ? field_rotations_[point] : uniform_rotation_;
          double k_g[81] = {};
          detail::rotate_tensor_tangent_material_to_global(r, k_m, k_g);
          for (int c = 0; c < detail::kFiniteTangentComponentCount; ++c) {
            tangent81[static_cast<std::size_t>(c)].host(i, j, k) = k_g[c];
          }
        }
      }
    }
  }
}

void MgisLaw::pack_sym_as_finite_gradients(
    const std::vector<Field<double>>& strain) const {
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  const int nf = detail::mgis_finite_tensor_count(hypothesis_);
  if (plane_strain) {
    for (int k = 0; k != nz_; ++k) {
      for (int j = 0; j != ny_; ++j) {
        for (int i = 0; i != nx_; ++i) {
          const double xz = strain[detail::kAntiPlaneComponentXz].host(i, j, k);
          const double yz = strain[detail::kAntiPlaneComponentYz].host(i, j, k);
          if (xz != 0.0 || yz != 0.0) {
            throw std::runtime_error(
                "MgisLaw: non-zero anti-plane strain under PlaneStrain");
          }
        }
      }
    }
  }
  const auto stride = static_cast<std::size_t>(manager_->s1.gradients_stride);
  mgis::real* const gradients = manager_->s1.gradients.data();
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        double eps_v[6] = {};
        for (int c = 0; c < detail::kStrainComponentCount; ++c) {
          eps_v[c] = strain[static_cast<std::size_t>(c)].host(i, j, k);
        }
        if (has_rotation_) {
          const auto& r =
              rotation_is_field_ ? field_rotations_[point] : uniform_rotation_;
          double eps_m[6] = {};
          detail::rotate_sym_global_to_material(r, eps_v, eps_m);
          std::copy_n(eps_m, 6, eps_v);
        }
        const double f_m[9] = {1.0 + eps_v[0], 1.0 + eps_v[1], 1.0 + eps_v[2],
                               eps_v[3],       eps_v[3],       eps_v[4],
                               eps_v[4],       eps_v[5],       eps_v[5]};
        const auto base = point * stride;
        for (int c = 0; c < nf; ++c) {
          gradients[base + static_cast<std::size_t>(c)] =
              static_cast<mgis::real>(f_m[c]);
        }
      }
    }
  }
}

void MgisLaw::unpack_finite_cauchy_as_sym(
    std::vector<Field<double>>& sigma) const {
  const auto stride =
      static_cast<std::size_t>(manager_->s1.thermodynamic_forces_stride);
  const mgis::real* const forces = manager_->s1.thermodynamic_forces.data();
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * stride;
        double sig_m[6] = {};
        for (int c = 0; c < ng_; ++c) {
          const double raw =
              static_cast<double>(forces[base + static_cast<std::size_t>(c)]);
          if (!std::isfinite(raw)) {
            throw std::runtime_error(
                "MgisLaw: non-finite Cauchy stress at voxel (i=" +
                std::to_string(i) + ", j=" + std::to_string(j) + ", k=" +
                std::to_string(k) + ")");
          }
          sig_m[c] = (c >= 3) ? raw * detail::kInvSqrt2 : raw;
        }
        if (has_rotation_) {
          const auto& r =
              rotation_is_field_ ? field_rotations_[point] : uniform_rotation_;
          double sig_g[6] = {};
          detail::rotate_sym_material_to_global(r, sig_m, sig_g);
          std::copy_n(sig_g, 6, sig_m);
        }
        for (int c = 0; c < detail::kStrainComponentCount; ++c) {
          sigma[static_cast<std::size_t>(c)].host(i, j, k) = sig_m[c];
        }
        if (plane_strain) {
          sigma[detail::kAntiPlaneComponentXz].host(i, j, k) = 0.0;
          sigma[detail::kAntiPlaneComponentYz].host(i, j, k) = 0.0;
        }
      }
    }
  }
}

void MgisLaw::unpack_finite_cauchy_tangent_as_sym(
    std::vector<Field<double>>& sigma,
    std::vector<Field<double>>& tangent) const {
  unpack_finite_cauchy_as_sym(sigma);
  const auto kstride = static_cast<std::size_t>(manager_->K_stride);
  const mgis::real* const K = manager_->K.data();
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  const int nf = detail::mgis_finite_tensor_count(hypothesis_);

  if (tangent.size() !=
      static_cast<std::size_t>(detail::kTangentComponentCount)) {
    tangent.clear();
    tangent.reserve(detail::kTangentComponentCount);
    for (int a = 0; a != detail::kTangentComponentCount; ++a) {
      tangent.emplace_back("K" + std::to_string(a), nx_, ny_, nz_);
    }
  } else {
    for (std::size_t a = 0; a != tangent.size(); ++a) {
      detail::require_host_slab_shape(
          tangent[a], nx_, ny_, nz_,
          "tangent component " + std::to_string(a),
          "MgisLaw::stress_and_tangent");
    }
  }

  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * kstride;
        for (std::size_t idx = 0; idx < kstride; ++idx) {
          if (!std::isfinite(static_cast<double>(K[base + idx]))) {
            throw std::runtime_error(
                "MgisLaw: non-finite finite-strain tangent at voxel (i=" +
                std::to_string(i) + ", j=" + std::to_string(j) + ", k=" +
                std::to_string(k) + ")");
          }
        }
        double k_m[36] = {};
        for (int a = 0; a < ng_; ++a) {
          const double row_scale = (a >= 3) ? detail::kInvSqrt2 : 1.0;
          k_m[a * 6 + 0] = row_scale * static_cast<double>(K[base + a * nf + 0]);
          k_m[a * 6 + 1] = row_scale * static_cast<double>(K[base + a * nf + 1]);
          k_m[a * 6 + 2] = row_scale * static_cast<double>(K[base + a * nf + 2]);
          k_m[a * 6 + 3] = row_scale * (static_cast<double>(K[base + a * nf + 3]) +
                                        static_cast<double>(K[base + a * nf + 4]));
          if (!plane_strain) {
            k_m[a * 6 + 4] = row_scale * (static_cast<double>(K[base + a * nf + 5]) +
                                          static_cast<double>(K[base + a * nf + 6]));
            k_m[a * 6 + 5] = row_scale * (static_cast<double>(K[base + a * nf + 7]) +
                                          static_cast<double>(K[base + a * nf + 8]));
          }
        }
        if (has_rotation_) {
          const auto& r =
              rotation_is_field_ ? field_rotations_[point] : uniform_rotation_;
          double k_g[36] = {};
          detail::rotate_sym_tangent_material_to_global(r, k_m, k_g);
          for (int c = 0; c < detail::kTangentComponentCount; ++c) {
            tangent[static_cast<std::size_t>(c)].host(i, j, k) = k_g[c];
          }
        } else {
          for (int c = 0; c < detail::kTangentComponentCount; ++c) {
            tangent[static_cast<std::size_t>(c)].host(i, j, k) = k_m[c];
          }
        }
      }
    }
  }
}

}  // namespace materials
}  // namespace alouette
