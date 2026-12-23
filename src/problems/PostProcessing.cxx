// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PostProcessing.cxx
 * \brief Implementation of HDF5 FieldState persistence and built-in observers.
 * \author Tommaso Barani
 */
#include "alouette/problems/PostProcessing.h"

#include "../core/MpiComm.h"
#include "../core/FieldOps.h"
#include "alouette/core/Collective.h"

#include <hdf5.h>
#include <mpi.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace alouette {
namespace {

constexpr const char* kStateFormatTag = "alouette_field_state";
constexpr int kStateFormatVersion = 1;
constexpr std::size_t kMaxStateFields = 1024;
constexpr double kLengthRelTol = 1e-12;
constexpr int kCsvPrecision = 17;

MPI_Comm as_comm(void* comm) { return core::to_mpi_comm(comm); }

void h5_fail(const std::string& what) {
  throw std::runtime_error("field_state_h5: HDF5 failed to " + what);
}

hid_t h5_require(hid_t id, const std::string& what) {
  if (id < 0) {
    h5_fail(what);
  }
  return id;
}

void h5_check(herr_t status, const std::string& what) {
  if (status < 0) {
    h5_fail(what);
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

  hid_t get() const noexcept { return id_; }

  void close(const char* what) {
    if (id_ >= 0 && closer_ != nullptr) {
      const hid_t id = id_;
      const auto closer = closer_;
      id_ = -1;
      closer_ = nullptr;
      if (closer(id) < 0) {
        h5_fail(what);
      }
    }
  }

  void close() noexcept {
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
  H5Id space(h5_require(H5Aget_space(attr),
                        std::string("get dataspace of attribute ") + name),
             H5Sclose);
  const H5S_class_t sc = H5Sget_simple_extent_type(space.get());
  const int ndims = H5Sget_simple_extent_ndims(space.get());
  const hssize_t npoints = H5Sget_simple_extent_npoints(space.get());
  const bool one_element = (sc == H5S_SCALAR && npoints == 1) ||
                           (sc == H5S_SIMPLE && ndims == 1 && npoints == 1);
  if (!one_element) {
    throw std::runtime_error(std::string("field_state_h5: attribute '") + name +
                             "' is not a scalar");
  }
  H5Id type(h5_require(H5Aget_type(attr),
                       std::string("get type of attribute ") + name),
            H5Tclose);
  if (H5Tget_class(type.get()) != want) {
    throw std::runtime_error(std::string("field_state_h5: attribute '") + name +
                             "' is not of type " + want_name);
  }
}

void write_int_attr(hid_t loc, const char* name, int value) {
  H5Id space(h5_require(H5Screate(H5S_SCALAR), "create scalar dataspace"),
             H5Sclose);
  H5Id attr(h5_require(H5Acreate2(loc, name, H5T_NATIVE_INT, space.get(),
                                  H5P_DEFAULT, H5P_DEFAULT),
                       std::string("create attribute ") + name),
            H5Aclose);
  h5_check(H5Awrite(attr.get(), H5T_NATIVE_INT, &value), name);
}

void write_double_attr(hid_t loc, const char* name, double value) {
  H5Id space(h5_require(H5Screate(H5S_SCALAR), "create scalar dataspace"),
             H5Sclose);
  H5Id attr(h5_require(H5Acreate2(loc, name, H5T_NATIVE_DOUBLE, space.get(),
                                  H5P_DEFAULT, H5P_DEFAULT),
                       std::string("create attribute ") + name),
            H5Aclose);
  h5_check(H5Awrite(attr.get(), H5T_NATIVE_DOUBLE, &value), name);
}

void write_string_attr(hid_t loc, const char* name, const std::string& value) {
  H5Id strtype(h5_require(H5Tcopy(H5T_C_S1), "copy string type"), H5Tclose);
  h5_check(H5Tset_size(strtype.get(), H5T_VARIABLE), "set variable string");
  H5Id space(h5_require(H5Screate(H5S_SCALAR), "create scalar dataspace"),
             H5Sclose);
  H5Id attr(h5_require(H5Acreate2(loc, name, strtype.get(), space.get(),
                                  H5P_DEFAULT, H5P_DEFAULT),
                       std::string("create attribute ") + name),
            H5Aclose);
  const char* ptr = value.c_str();
  h5_check(H5Awrite(attr.get(), strtype.get(), &ptr), name);
}

int read_int_attr(hid_t loc, const char* name) {
  H5Id attr(H5Aopen(loc, name, H5P_DEFAULT), H5Aclose);
  if (attr.get() < 0) {
    throw std::runtime_error(std::string("field_state_h5: missing attribute '") +
                             name + "'");
  }
  require_scalar_attr(attr.get(), name, H5T_INTEGER, "integer");
  int value = 0;
  h5_check(H5Aread(attr.get(), H5T_NATIVE_INT, &value), name);
  return value;
}

double read_double_attr(hid_t loc, const char* name) {
  H5Id attr(H5Aopen(loc, name, H5P_DEFAULT), H5Aclose);
  if (attr.get() < 0) {
    throw std::runtime_error(std::string("field_state_h5: missing attribute '") +
                             name + "'");
  }
  require_scalar_attr(attr.get(), name, H5T_FLOAT, "float");
  double value = 0.0;
  h5_check(H5Aread(attr.get(), H5T_NATIVE_DOUBLE, &value), name);
  return value;
}

std::string read_string_attr(hid_t loc, const char* name) {
  H5Id strtype(h5_require(H5Tcopy(H5T_C_S1), "copy string type"), H5Tclose);
  h5_check(H5Tset_size(strtype.get(), H5T_VARIABLE), "set variable string");
  H5Id attr(H5Aopen(loc, name, H5P_DEFAULT), H5Aclose);
  if (attr.get() < 0) {
    throw std::runtime_error(std::string("field_state_h5: missing attribute '") +
                             name + "'");
  }
  require_scalar_attr(attr.get(), name, H5T_STRING, "string");
  char* raw = nullptr;
  h5_check(H5Aread(attr.get(), strtype.get(), &raw), name);
  const std::string out = (raw != nullptr) ? raw : "";
  if (raw != nullptr) {
    H5free_memory(raw);
  }
  return out;
}

std::vector<std::string> parse_string_list(const std::string& json_text,
                                           const char* label) {
  const auto parsed = nlohmann::json::parse(json_text);
  if (!parsed.is_array() || parsed.size() > kMaxStateFields) {
    throw std::runtime_error(std::string("field_state_h5: malformed '") +
                             label + "' attribute");
  }
  std::vector<std::string> out;
  out.reserve(parsed.size());
  for (const auto& item : parsed) {
    if (!item.is_string()) {
      throw std::runtime_error(std::string("field_state_h5: non-string in '") +
                               label + "' attribute");
    }
    out.push_back(item.get<std::string>());
  }
  return out;
}

void check_close(const char* what, double got, double want) {
  const double scale = std::max(1.0, std::abs(want));
  if (!std::isfinite(got) || std::abs(got - want) > kLengthRelTol * scale) {
    throw std::runtime_error(std::string("field_state_h5: ") + what +
                             " mismatch (file=" + std::to_string(got) +
                             ", state=" + std::to_string(want) + ")");
  }
}

void validate_dataset_space(hid_t fspace, const std::string& label, int nx,
                            int ny, int nz) {
  if (H5Sget_simple_extent_type(fspace) != H5S_SIMPLE ||
      H5Sget_simple_extent_ndims(fspace) != 3) {
    throw std::runtime_error("field_state_h5: dataset '" + label +
                             "' is not a 3-D (nz, ny, nx) array");
  }
  hsize_t dims[3] = {0, 0, 0};
  h5_check(H5Sget_simple_extent_dims(fspace, dims, nullptr),
           "get dimensions of dataset " + label);
  if (dims[0] != static_cast<hsize_t>(nz) ||
      dims[1] != static_cast<hsize_t>(ny) ||
      dims[2] != static_cast<hsize_t>(nx)) {
    throw std::runtime_error("field_state_h5: dataset '" + label +
                             "' shape mismatch");
  }
}

H5Id slab_memory_space(int lnx, int lny, int lnz) {
  if (lnx <= 0 || lny <= 0 || lnz <= 0) {
    return H5Id(h5_require(H5Screate(H5S_NULL), "create null dataspace"),
                H5Sclose);
  }
  const hsize_t mdims[3] = {static_cast<hsize_t>(lnz),
                            static_cast<hsize_t>(lny),
                            static_cast<hsize_t>(lnx)};
  return H5Id(h5_require(H5Screate_simple(3, mdims, nullptr),
                         "create memory dataspace"),
              H5Sclose);
}

void select_slab(hid_t fspace, const CoefficientGrid& g) {
  if (g.local_nx <= 0 || g.local_ny <= 0 || g.local_nz <= 0) {
    h5_check(H5Sselect_none(fspace), "select empty hyperslab");
    return;
  }
  const hsize_t start[3] = {static_cast<hsize_t>(g.oz0),
                            static_cast<hsize_t>(g.oy0),
                            static_cast<hsize_t>(g.ox0)};
  const hsize_t count[3] = {static_cast<hsize_t>(g.local_nz),
                            static_cast<hsize_t>(g.local_ny),
                            static_cast<hsize_t>(g.local_nx)};
  h5_check(H5Sselect_hyperslab(fspace, H5S_SELECT_SET, start, nullptr, count,
                               nullptr),
           "select hyperslab");
}

OutputGrid output_grid_from_coeff(const CoefficientGrid& g) {
  OutputGrid og;
  og.global_nx = g.nx;
  og.global_ny = g.ny;
  og.global_nz = g.nz;
  og.lx = g.lx;
  og.ly = g.ly;
  og.lz = g.lz;
  og.origin_x = g.x_origin + (g.cell_centered ? 0.5 * g.dx() : 0.0);
  og.origin_y = g.y_origin + (g.cell_centered ? 0.5 * g.dy() : 0.0);
  og.origin_z = g.z_origin + (g.cell_centered ? 0.5 * g.dz() : 0.0);
  og.local_x0 = g.ox0;
  og.local_y0 = g.oy0;
  og.local_z0 = g.oz0;
  return og;
}

void ensure_parent_dir(const std::string& path, MPI_Comm comm, int rank) {
  const std::filesystem::path parent = std::filesystem::path(path).parent_path();
  if (parent.empty()) {
    return;
  }
  bool local_ok = true;
  std::string local_msg;
  if (rank == 0) {
    std::error_code ec;
    std::filesystem::create_directories(parent, ec);
    if (ec) {
      local_ok = false;
      local_msg = "cannot create directory '" + parent.string() +
                  "': " + ec.message();
    }
  }
  const std::string failure =
      core::collective_failure(local_ok, local_msg, core::from_mpi_comm(comm));
  if (!failure.empty()) {
    throw std::runtime_error(failure);
  }
  MPI_Barrier(comm);
}

bool try_get_numeric(const Parameters::Value& value, double& out) noexcept {
  if (value.is<double>()) {
    out = value.get_or_throw<double>("");
    return true;
  }
  if (value.is<int>()) {
    out = static_cast<double>(value.get_or_throw<int>(""));
    return true;
  }
  return false;
}

void write_h5_field_dataset(hid_t group, const std::string& dset_name,
                            const Field<double>& field, hid_t fspace,
                            hid_t mspace, hid_t dxpl, bool empty,
                            void* opaque_comm) {
  std::unique_ptr<Field<double>> staged;
  const double* data_ptr = nullptr;
  const double dummy = 0.0;
  if (!empty) {
    if (field.residency() == FieldResidency::Host) {
      data_ptr = field.data();
    } else {
      const auto [nx, ny, nz] = field.shape3();
      staged = std::make_unique<Field<double>>(dset_name, nx, ny, nz,
                                               FieldResidency::Host);
      staged->copy_from(field);
      data_ptr = staged->data();
    }
  }

  H5Id dset(H5Dcreate2(group, dset_name.c_str(), H5T_NATIVE_DOUBLE, fspace,
                       H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
            H5Oclose);
  const std::string create_failure = core::collective_failure(
      dset.get() >= 0, "field_state_h5: failed to create dataset " + dset_name,
      opaque_comm);
  if (!create_failure.empty()) {
    throw std::runtime_error(create_failure);
  }

  const void* buf = empty ? static_cast<const void*>(&dummy)
                          : static_cast<const void*>(data_ptr);
  const herr_t write_status =
      H5Dwrite(dset.get(), H5T_NATIVE_DOUBLE, mspace, fspace, dxpl, buf);
  bool close_ok = true;
  std::string close_msg;
  try {
    dset.close("close dataset");
  } catch (const std::exception& e) {
    close_ok = false;
    close_msg = e.what();
  }
  const std::string write_failure = core::collective_failure(
      write_status >= 0 && close_ok,
      write_status >= 0 ? close_msg
                        : "field_state_h5: failed to write dataset " + dset_name,
      opaque_comm);
  if (!write_failure.empty()) {
    throw std::runtime_error(write_failure);
  }
}

void read_h5_field_dataset(hid_t group, const std::string& dset_name,
                           const std::string& full_label,
                           const CoefficientGrid& g, hid_t mspace, hid_t dxpl,
                           bool empty, std::vector<double>& buffer,
                           void* opaque_comm) {
  H5Id dset;
  H5Id fspace;
  core::collective_guard(opaque_comm, "field_state_h5", [&] {
    dset = H5Id(H5Dopen2(group, dset_name.c_str(), H5P_DEFAULT), H5Oclose);
    if (dset.get() < 0) {
      throw std::runtime_error("missing dataset '" + full_label + "'");
    }
    fspace = H5Id(h5_require(H5Dget_space(dset.get()),
                             "get dataspace of dataset " + full_label),
                  H5Sclose);
    validate_dataset_space(fspace.get(), full_label, g.nx, g.ny, g.nz);
    select_slab(fspace.get(), g);
  });

  const std::size_t n_local =
      empty ? 0
            : static_cast<std::size_t>(g.local_nx) *
                  static_cast<std::size_t>(g.local_ny) *
                  static_cast<std::size_t>(g.local_nz);
  buffer.assign(n_local, 0.0);
  double dummy = 0.0;
  void* buf = empty ? static_cast<void*>(&dummy)
                    : static_cast<void*>(buffer.data());
  const herr_t read_status =
      H5Dread(dset.get(), H5T_NATIVE_DOUBLE, mspace, fspace.get(), dxpl, buf);
  bool close_ok = true;
  std::string close_msg;
  try {
    dset.close("close dataset");
  } catch (const std::exception& e) {
    close_ok = false;
    close_msg = e.what();
  }
  const std::string read_failure = core::collective_failure(
      read_status >= 0 && close_ok,
      read_status >= 0 ? close_msg
                       : "field_state_h5: failed to read dataset " + full_label,
      opaque_comm);
  if (!read_failure.empty()) {
    throw std::runtime_error(read_failure);
  }
}

void commit_buffer_to_field(const std::vector<double>& buffer,
                            Field<double>& field) {
  if (field.size() == 0) {
    return;
  }
  if (field.residency() == FieldResidency::Host) {
    std::copy(buffer.begin(), buffer.end(), field.data());
    return;
  }
  const auto [nx, ny, nz] = field.shape3();
  Field<double> host_tmp("h5_stage", nx, ny, nz, FieldResidency::Host);
  std::copy(buffer.begin(), buffer.end(), host_tmp.data());
  field.copy_from(host_tmp);
}

}  // namespace

void save_field_state_h5(const std::string& path, const FieldState& state,
                         double t, double dt, const Parameters& metrics,
                         void* mpi_comm) {
  MPI_Comm comm = as_comm(mpi_comm);
  void* opaque_comm = core::from_mpi_comm(comm);
  int rank = 0;
  MPI_Comm_rank(comm, &rank);

  const CoefficientGrid& g = state.geometry();
  const auto names = state.field_names();
  std::vector<std::string> history_names;
  for (const auto& name : names) {
    if (state.has_history(name)) {
      history_names.push_back(name);
    }
  }

  std::string metrics_json;
  core::collective_guard(opaque_comm, "save_field_state_h5", [&] {
    if (path.empty()) {
      throw std::invalid_argument("path must not be empty");
    }
    if (names.empty()) {
      throw std::invalid_argument("state must contain at least one field");
    }
    if (!std::isfinite(t) || !std::isfinite(dt)) {
      throw std::invalid_argument("time and dt must be finite");
    }
    if (g.nx <= 0 || g.ny <= 0 || g.nz <= 0) {
      throw std::invalid_argument("global grid extents must be positive");
    }
    if (g.ox0 < 0 || g.oy0 < 0 || g.oz0 < 0 || g.ox0 + g.local_nx > g.nx ||
        g.oy0 + g.local_ny > g.ny || g.oz0 + g.local_nz > g.nz) {
      throw std::invalid_argument("local slab does not fit global grid");
    }
    metrics_json = metrics.to_json_string();
  });

  ensure_parent_dir(path, comm, rank);

  H5Id fapl(h5_require(H5Pcreate(H5P_FILE_ACCESS), "create file access list"),
            H5Pclose);
  h5_check(H5Pset_fapl_mpio(fapl.get(), comm, MPI_INFO_NULL),
           "enable parallel HDF5");

  const std::string tmp_path = path + ".tmp";
  H5Id file(H5Fcreate(tmp_path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, fapl.get()),
            H5Fclose);
  const std::string create_failure = core::collective_failure(
      file.get() >= 0, "field_state_h5: failed to create " + tmp_path,
      opaque_comm);
  if (!create_failure.empty()) {
    throw std::runtime_error(create_failure);
  }

  core::collective_guard(opaque_comm, "save_field_state_h5", [&] {
    write_string_attr(file.get(), "format", kStateFormatTag);
    write_int_attr(file.get(), "format_version", kStateFormatVersion);
    write_int_attr(file.get(), "nx", g.nx);
    write_int_attr(file.get(), "ny", g.ny);
    write_int_attr(file.get(), "nz", g.nz);
    write_double_attr(file.get(), "lx", g.lx);
    write_double_attr(file.get(), "ly", g.ly);
    write_double_attr(file.get(), "lz", g.lz);
    write_double_attr(file.get(), "time", t);
    write_double_attr(file.get(), "dt", dt);
    write_string_attr(file.get(), "metrics_json", metrics_json);
    write_string_attr(file.get(), "field_names_json",
                      nlohmann::json(names).dump());
    write_string_attr(file.get(), "history_fields_json",
                      nlohmann::json(history_names).dump());
  });

  const hsize_t dims[3] = {static_cast<hsize_t>(g.nz),
                           static_cast<hsize_t>(g.ny),
                           static_cast<hsize_t>(g.nx)};
  H5Id fspace;
  H5Id mspace;
  H5Id dxpl;
  H5Id current_group;
  H5Id previous_group;
  core::collective_guard(opaque_comm, "save_field_state_h5", [&] {
    fspace = H5Id(h5_require(H5Screate_simple(3, dims, nullptr),
                             "create file dataspace"),
                  H5Sclose);
    mspace = slab_memory_space(g.local_nx, g.local_ny, g.local_nz);
    select_slab(fspace.get(), g);
    dxpl = H5Id(h5_require(H5Pcreate(H5P_DATASET_XFER), "create transfer list"),
                H5Pclose);
    h5_check(H5Pset_dxpl_mpio(dxpl.get(), H5FD_MPIO_COLLECTIVE),
             "enable collective transfer");
    current_group = H5Id(h5_require(H5Gcreate2(file.get(), "current",
                                               H5P_DEFAULT, H5P_DEFAULT,
                                               H5P_DEFAULT),
                                    "create current group"),
                         H5Gclose);
    previous_group = H5Id(h5_require(H5Gcreate2(file.get(), "previous",
                                                H5P_DEFAULT, H5P_DEFAULT,
                                                H5P_DEFAULT),
                                     "create previous group"),
                          H5Gclose);
  });

  const bool empty = (g.local_nx <= 0 || g.local_ny <= 0 || g.local_nz <= 0);
  for (const auto& name : names) {
    write_h5_field_dataset(current_group.get(), name, state.current(name),
                           fspace.get(), mspace.get(), dxpl.get(), empty,
                           opaque_comm);
  }
  for (const auto& name : history_names) {
    write_h5_field_dataset(previous_group.get(), name, state.previous(name),
                           fspace.get(), mspace.get(), dxpl.get(), empty,
                           opaque_comm);
  }

  core::collective_guard(opaque_comm, "save_field_state_h5", [&] {
    previous_group.close("close previous group");
    current_group.close("close current group");
    dxpl.close("close transfer list");
    mspace.close("close memory dataspace");
    fspace.close("close file dataspace");
    file.close("close file");
    fapl.close("close file access list");
  });

  MPI_Barrier(comm);
  bool rename_ok = true;
  std::string rename_msg;
  if (rank == 0) {
    std::error_code ec;
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
      rename_ok = false;
      rename_msg = "save_field_state_h5: failed to rename '" + tmp_path +
                   "' to '" + path + "': " + ec.message();
    }
  }
  const std::string rename_failure =
      core::collective_failure(rename_ok, rename_msg, opaque_comm);
  if (!rename_failure.empty()) {
    throw std::runtime_error(rename_failure);
  }
}

FieldStateCheckpointInfo load_field_state_h5(const std::string& path,
                                             FieldState& state,
                                             void* mpi_comm) {
  MPI_Comm comm = as_comm(mpi_comm);
  void* opaque_comm = core::from_mpi_comm(comm);

  if (path.empty()) {
    throw std::invalid_argument("load_field_state_h5: path must not be empty");
  }

  H5Id fapl(h5_require(H5Pcreate(H5P_FILE_ACCESS), "create file access list"),
            H5Pclose);
  h5_check(H5Pset_fapl_mpio(fapl.get(), comm, MPI_INFO_NULL),
           "enable parallel HDF5");

  H5Id file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, fapl.get()), H5Fclose);
  const std::string open_failure = core::collective_failure(
      file.get() >= 0, "field_state_h5: failed to open '" + path + "'",
      opaque_comm);
  if (!open_failure.empty()) {
    throw std::runtime_error(open_failure);
  }

  const CoefficientGrid& g = state.geometry();
  FieldStateCheckpointInfo info;
  H5Id current_group;
  H5Id previous_group;
  H5Id mspace;
  H5Id dxpl;

  core::collective_guard(opaque_comm, "load_field_state_h5", [&] {
    const std::string format = read_string_attr(file.get(), "format");
    if (format != kStateFormatTag) {
      throw std::runtime_error("unexpected checkpoint format '" + format + "'");
    }
    const int version = read_int_attr(file.get(), "format_version");
    if (version != kStateFormatVersion) {
      throw std::runtime_error("unsupported checkpoint format version " +
                               std::to_string(version));
    }
    info.nx = read_int_attr(file.get(), "nx");
    info.ny = read_int_attr(file.get(), "ny");
    info.nz = read_int_attr(file.get(), "nz");
    if (info.nx != g.nx || info.ny != g.ny || info.nz != g.nz) {
      throw std::runtime_error("grid extent mismatch");
    }
    info.lx = read_double_attr(file.get(), "lx");
    info.ly = read_double_attr(file.get(), "ly");
    info.lz = read_double_attr(file.get(), "lz");
    check_close("lx", info.lx, g.lx);
    check_close("ly", info.ly, g.ly);
    check_close("lz", info.lz, g.lz);
    info.time = read_double_attr(file.get(), "time");
    info.dt = read_double_attr(file.get(), "dt");
    if (!std::isfinite(info.time) || !std::isfinite(info.dt)) {
      throw std::runtime_error("non-finite time or dt in checkpoint");
    }
    info.metrics =
        Parameters::from_json_string(read_string_attr(file.get(), "metrics_json"));
    info.field_names = parse_string_list(
        read_string_attr(file.get(), "field_names_json"), "field_names_json");
    info.history_fields = parse_string_list(
        read_string_attr(file.get(), "history_fields_json"),
        "history_fields_json");

    const auto state_names = state.field_names();
    if (info.field_names != state_names) {
      throw std::runtime_error("field names do not match target FieldState");
    }
    std::vector<std::string> state_history;
    for (const auto& name : state_names) {
      if (state.has_history(name)) {
        state_history.push_back(name);
      }
    }
    if (info.history_fields != state_history) {
      throw std::runtime_error(
          "history field list does not match target FieldState");
    }

    current_group = H5Id(H5Gopen2(file.get(), "current", H5P_DEFAULT), H5Gclose);
    if (current_group.get() < 0) {
      throw std::runtime_error("missing 'current' group");
    }
    previous_group =
        H5Id(H5Gopen2(file.get(), "previous", H5P_DEFAULT), H5Gclose);
    if (previous_group.get() < 0) {
      throw std::runtime_error("missing 'previous' group");
    }
    mspace = slab_memory_space(g.local_nx, g.local_ny, g.local_nz);
    dxpl = H5Id(h5_require(H5Pcreate(H5P_DATASET_XFER), "create transfer list"),
                H5Pclose);
    h5_check(H5Pset_dxpl_mpio(dxpl.get(), H5FD_MPIO_COLLECTIVE),
             "enable collective transfer");
  });

  const bool empty = (g.local_nx <= 0 || g.local_ny <= 0 || g.local_nz <= 0);
  std::vector<std::vector<double>> current_bufs(info.field_names.size());
  for (std::size_t i = 0; i < info.field_names.size(); ++i) {
    read_h5_field_dataset(current_group.get(), info.field_names[i],
                          "current/" + info.field_names[i], g, mspace.get(),
                          dxpl.get(), empty, current_bufs[i], opaque_comm);
  }
  std::vector<std::vector<double>> previous_bufs(info.history_fields.size());
  for (std::size_t i = 0; i < info.history_fields.size(); ++i) {
    read_h5_field_dataset(previous_group.get(), info.history_fields[i],
                          "previous/" + info.history_fields[i], g, mspace.get(),
                          dxpl.get(), empty, previous_bufs[i], opaque_comm);
  }

  core::collective_guard(opaque_comm, "load_field_state_h5", [&] {
    previous_group.close("close previous group");
    current_group.close("close current group");
    dxpl.close("close transfer list");
    mspace.close("close memory dataspace");
    file.close("close file");
    fapl.close("close file access list");
  });

  // Transactional commit: only reached once every rank validated and read all datasets.
  for (std::size_t i = 0; i < info.field_names.size(); ++i) {
    commit_buffer_to_field(current_bufs[i], state.current(info.field_names[i]));
  }
  for (std::size_t i = 0; i < info.history_fields.size(); ++i) {
    commit_buffer_to_field(previous_bufs[i],
                           state.previous(info.history_fields[i]));
  }

  return info;
}

VtiPostProcessing::VtiPostProcessing(std::string out_dir, std::string label,
                                     std::vector<std::string> fields, int every,
                                     void* mpi_comm)
    : out_dir_(std::move(out_dir)),
      label_(std::move(label)),
      fields_(std::move(fields)),
      every_(every),
      mpi_comm_(mpi_comm) {
  if (out_dir_.empty()) {
    throw std::invalid_argument(
        "VtiPostProcessing: out_dir must not be empty");
  }
  if (label_.empty()) {
    throw std::invalid_argument("VtiPostProcessing: label must not be empty");
  }
  if (fields_.empty()) {
    throw std::invalid_argument(
        "VtiPostProcessing: fields must not be empty");
  }
  std::unordered_set<std::string> seen;
  for (const auto& name : fields_) {
    if (name.empty()) {
      throw std::invalid_argument(
          "VtiPostProcessing: field name must not be empty");
    }
    if (!seen.insert(name).second) {
      throw std::invalid_argument(
          "VtiPostProcessing: duplicate field name '" + name + "'");
    }
  }
  if (every_ < 1) {
    throw std::invalid_argument("VtiPostProcessing: every must be >= 1");
  }
}

std::string VtiPostProcessing::name() const {
  return "VtiPostProcessing:" + label_;
}

void VtiPostProcessing::execute(const FieldState& state, double t,
                                double /*dt*/, const Parameters& /*metrics*/) {
  const int step = step_count_++;
  if (step % every_ != 0) {
    return;
  }

  if (!series_) {
    const OutputGrid og = output_grid_from_coeff(state.geometry());
    series_ = std::make_unique<OutputSeries>(out_dir_, label_, og, mpi_comm_);
    host_snapshots_.reserve(fields_.size());
    for (const auto& field_name : fields_) {
      const auto& src = state.current(field_name);
      const auto [nx, ny, nz] = src.shape3();
      auto snap = std::make_unique<Field<double>>(field_name, nx, ny, nz,
                                                  FieldResidency::Host);
      series_->add(field_name, *snap);
      host_snapshots_.push_back(std::move(snap));
    }
  }

  for (std::size_t i = 0; i < fields_.size(); ++i) {
    host_snapshots_[i]->copy_from(state.current(fields_[i]));
  }
  series_->write(t);
}

CheckpointPostProcessing::CheckpointPostProcessing(std::string path, int every,
                                                   void* mpi_comm)
    : path_(std::move(path)), every_(every), mpi_comm_(mpi_comm) {
  if (path_.empty()) {
    throw std::invalid_argument(
        "CheckpointPostProcessing: path must not be empty");
  }
  if (every_ < 1) {
    throw std::invalid_argument(
        "CheckpointPostProcessing: every must be >= 1");
  }
}

std::string CheckpointPostProcessing::name() const {
  return "CheckpointPostProcessing:" + path_;
}

void CheckpointPostProcessing::execute(const FieldState& state, double t,
                                       double dt, const Parameters& metrics) {
  const int step = step_count_++;
  if (step % every_ != 0) {
    return;
  }
  save_field_state_h5(path_, state, t, dt, metrics, mpi_comm_);
}

CsvDiagnosticsPostProcessing::CsvDiagnosticsPostProcessing(
    std::string csv_path, std::vector<std::string> fields, void* mpi_comm,
    int every)
    : csv_path_(std::move(csv_path)),
      fields_(std::move(fields)),
      mpi_comm_(mpi_comm),
      every_(every) {
  if (csv_path_.empty()) {
    throw std::invalid_argument(
        "CsvDiagnosticsPostProcessing: csv_path must not be empty");
  }
  if (every_ < 1) {
    throw std::invalid_argument(
        "CsvDiagnosticsPostProcessing: every must be >= 1");
  }
}

std::string CsvDiagnosticsPostProcessing::name() const {
  return "CsvDiagnosticsPostProcessing:" + csv_path_;
}

void CsvDiagnosticsPostProcessing::execute(const FieldState& state, double t,
                                           double dt,
                                           const Parameters& metrics) {
  const int step = step_count_++;
  if (step % every_ != 0) {
    return;
  }

  MPI_Comm comm = as_comm(mpi_comm_);
  void* opaque_comm = core::from_mpi_comm(comm);
  int rank = 0;
  MPI_Comm_rank(comm, &rank);

  const std::vector<std::string> target_fields =
      fields_.empty() ? state.field_names() : fields_;
  const std::size_t nf = target_fields.size();
  const CoefficientGrid& g = state.geometry();
  const double dv = g.dx() * g.dy() * g.dz();

  std::vector<double> local_sum(nf, 0.0);
  std::vector<double> local_count(nf, 0.0);
  std::vector<double> local_min(nf, std::numeric_limits<double>::infinity());
  std::vector<double> local_max(nf, -std::numeric_limits<double>::infinity());

  core::collective_guard(opaque_comm, "CsvDiagnosticsPostProcessing", [&] {
    for (std::size_t i = 0; i < nf; ++i) {
      const auto& field = state.current(target_fields[i]);
      const std::size_t n = field.size();
      local_count[i] = static_cast<double>(n);
      if (n == 0) {
        continue;
      }
      local_sum[i] = detail::FieldOps::sum(field);
      if (field.residency() == FieldResidency::Host) {
        const double* ptr = field.data();
        double mn = ptr[0];
        double mx = ptr[0];
        for (std::size_t idx = 1; idx < n; ++idx) {
          mn = std::min(mn, ptr[idx]);
          mx = std::max(mx, ptr[idx]);
        }
        local_min[i] = mn;
        local_max[i] = mx;
      } else {
        const auto [nx, ny, nz] = field.shape3();
        Field<double> host_tmp("csv_stage", nx, ny, nz, FieldResidency::Host);
        host_tmp.copy_from(field);
        const double* ptr = host_tmp.data();
        double mn = ptr[0];
        double mx = ptr[0];
        for (std::size_t idx = 1; idx < n; ++idx) {
          mn = std::min(mn, ptr[idx]);
          mx = std::max(mx, ptr[idx]);
        }
        local_min[i] = mn;
        local_max[i] = mx;
      }
    }
  });

  std::vector<double> global_sum(nf, 0.0);
  std::vector<double> global_count(nf, 0.0);
  std::vector<double> global_min(nf, 0.0);
  std::vector<double> global_max(nf, 0.0);
  if (nf > 0) {
    MPI_Allreduce(local_sum.data(), global_sum.data(), static_cast<int>(nf),
                  MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(local_count.data(), global_count.data(), static_cast<int>(nf),
                  MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(local_min.data(), global_min.data(), static_cast<int>(nf),
                  MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(local_max.data(), global_max.data(), static_cast<int>(nf),
                  MPI_DOUBLE, MPI_MAX, comm);
  }

  if (!header_written_) {
    header_fields_ = target_fields;
    header_metric_keys_.clear();
    for (const auto& [key, val] : metrics.entries()) {
      double numeric = 0.0;
      if (try_get_numeric(val, numeric)) {
        header_metric_keys_.push_back(key);
      }
    }
    ensure_parent_dir(csv_path_, comm, rank);
  }

  bool io_ok = true;
  std::string io_msg;
  if (rank == 0) {
    const std::ios_base::openmode mode =
        header_written_ ? (std::ios::out | std::ios::app)
                        : (std::ios::out | std::ios::trunc);
    std::ofstream out(csv_path_, mode);
    if (!out.is_open()) {
      io_ok = false;
      io_msg = "CsvDiagnosticsPostProcessing: cannot open '" + csv_path_ + "'";
    } else {
      out << std::setprecision(kCsvPrecision);
      if (!header_written_) {
        out << "step,t,dt";
        for (const auto& field_name : header_fields_) {
          out << "," << field_name << "_mass"
              << "," << field_name << "_min"
              << "," << field_name << "_max";
        }
        for (const auto& key : header_metric_keys_) {
          out << "," << key;
        }
        out << "\n";
      }
      out << step << "," << t << "," << dt;
      for (std::size_t i = 0; i < nf; ++i) {
        const double mass = global_sum[i] * dv;
        const double mn = global_count[i] > 0.0 ? global_min[i] : 0.0;
        const double mx = global_count[i] > 0.0 ? global_max[i] : 0.0;
        out << "," << mass << "," << mn << "," << mx;
      }
      const auto& entries = metrics.entries();
      for (const auto& key : header_metric_keys_) {
        out << ",";
        const auto it = entries.find(key);
        if (it != entries.end()) {
          double numeric = 0.0;
          if (try_get_numeric(it->second, numeric)) {
            out << numeric;
          }
        }
      }
      out << "\n";
      out.flush();
      if (out.fail()) {
        io_ok = false;
        io_msg =
            "CsvDiagnosticsPostProcessing: failed writing '" + csv_path_ + "'";
      }
    }
  }

  const std::string io_failure =
      core::collective_failure(io_ok, io_msg, opaque_comm);
  if (!io_failure.empty()) {
    throw std::runtime_error(io_failure);
  }
  header_written_ = true;
}

FunctionPostProcessing::FunctionPostProcessing(std::string name, Callback fn)
    : name_(std::move(name)), fn_(std::move(fn)) {
  if (name_.empty()) {
    throw std::invalid_argument(
        "FunctionPostProcessing: name must not be empty");
  }
  if (!fn_) {
    throw std::invalid_argument(
        "FunctionPostProcessing: callback must not be empty");
  }
}

std::string FunctionPostProcessing::name() const { return name_; }

void FunctionPostProcessing::execute(const FieldState& state, double t,
                                     double dt, const Parameters& metrics) {
  fn_(state, t, dt, metrics);
}

}  // namespace alouette
