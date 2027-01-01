// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file PostProcessing.cxx
 * \brief Implementation of HDF5 FieldState persistence and built-in observers.
 * \author Tommaso Barani
 */
#include "alouette/problems/PostProcessing.h"

#include "../core/Hdf5Support.h"
#include "../core/MpiComm.h"
#include "../core/FieldOps.h"
#include "FieldStateH5Internal.h"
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
constexpr int kMinStateFormatVersion = 1;
constexpr int kStateFormatVersion = 2;
constexpr int kMaxAbmHistLen = 4;
constexpr std::size_t kMaxStateFields = 1024;
constexpr double kLengthRelTol = 1e-12;
constexpr int kCsvPrecision = 17;

MPI_Comm asComm(void* comm) { return core::toMpiComm(comm); }

int commSize(MPI_Comm comm) {
  int size = 1;
  MPI_Comm_size(comm, &size);
  return size;
}

constexpr const char* kH5Prefix = "field_state_h5";

using core::h5::H5Id;
using core::h5::makeDataTransferPlist;
using core::h5::makeFileAccessPlist;

hid_t h5Require(hid_t id, const std::string& what) {
  return core::h5::require(id, kH5Prefix, what);
}

void writeIntAttr(hid_t loc, const char* name, int value) {
  core::h5::writeIntAttr(loc, name, value, kH5Prefix);
}

void writeDoubleAttr(hid_t loc, const char* name, double value) {
  core::h5::writeDoubleAttr(loc, name, value, kH5Prefix);
}

void writeStringAttr(hid_t loc, const char* name, const std::string& value) {
  core::h5::writeStringAttr(loc, name, value, kH5Prefix);
}

int readIntAttr(hid_t loc, const char* name) {
  return core::h5::readIntAttr(loc, name, kH5Prefix);
}

double readDoubleAttr(hid_t loc, const char* name) {
  return core::h5::readDoubleAttr(loc, name, kH5Prefix);
}

std::string readStringAttr(hid_t loc, const char* name) {
  return core::h5::readStringAttr(loc, name, kH5Prefix);
}

std::vector<std::string> parseStringList(const std::string& json_text,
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

void checkClose(const char* what, double got, double want) {
  const double scale = std::max(1.0, std::abs(want));
  if (!std::isfinite(got) || std::abs(got - want) > kLengthRelTol * scale) {
    throw std::runtime_error(std::string("field_state_h5: ") + what +
                             " mismatch (file=" + std::to_string(got) +
                             ", state=" + std::to_string(want) + ")");
  }
}

void validateDatasetSpace(hid_t fspace, const std::string& label, int nx,
                          int ny, int nz) {
  core::h5::validateDatasetSpace3d(fspace, label, nx, ny, nz, kH5Prefix);
}

H5Id slabMemorySpace(int lnx, int lny, int lnz) {
  return core::h5::slabMemorySpace(lnx, lny, lnz, kH5Prefix);
}

void selectSlab(hid_t fspace, const CoefficientGrid& g) {
  core::h5::selectSlab3d(fspace, g.ox0, g.oy0, g.oz0, g.local_nx, g.local_ny,
                         g.local_nz, kH5Prefix, "select empty hyperslab",
                         "select hyperslab");
}

OutputGrid outputGridFromCoeff(const CoefficientGrid& g) {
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

void ensureParentDir(const std::string& path, MPI_Comm comm, int rank) {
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
      core::collectiveFailure(local_ok, local_msg, core::fromMpiComm(comm));
  if (!failure.empty()) {
    throw std::runtime_error(failure);
  }
  MPI_Barrier(comm);
}

bool tryGetNumeric(const Parameters::Value& value, double& out) noexcept {
  if (value.is<double>()) {
    out = value.getOrThrow<double>("");
    return true;
  }
  if (value.is<int>()) {
    out = static_cast<double>(value.getOrThrow<int>(""));
    return true;
  }
  return false;
}

void writeH5FieldDataset(hid_t group, const std::string& dset_name,
                            const Field<double>& field, hid_t fspace,
                            hid_t mspace, hid_t dxpl, bool empty,
                            void* opaque_comm) {
  std::unique_ptr<Field<double>> staged;
  const double* data_ptr = nullptr;
  const double dummy = 0.0;
  core::collectiveGuard(opaque_comm, "field_state_h5 staging", [&] {
    if (empty) return;
    if (field.residency() == FieldResidency::Host) {
      data_ptr = field.data();
    } else {
      const auto [nx, ny, nz] = field.shape3();
      staged = std::make_unique<Field<double>>(dset_name, nx, ny, nz,
                                               FieldResidency::Host);
      staged->copyFrom(field);
      data_ptr = staged->data();
    }
  });

  H5Id dset(H5Dcreate2(group, dset_name.c_str(), H5T_NATIVE_DOUBLE, fspace,
                       H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
            H5Oclose);
  const std::string create_failure = core::collectiveFailure(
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
    dset.close(kH5Prefix, "close dataset");
  } catch (const std::exception& e) {
    close_ok = false;
    close_msg = e.what();
  }
  const std::string write_failure = core::collectiveFailure(
      write_status >= 0 && close_ok,
      write_status >= 0 ? close_msg
                        : "field_state_h5: failed to write dataset " + dset_name,
      opaque_comm);
  if (!write_failure.empty()) {
    throw std::runtime_error(write_failure);
  }
}

void readH5FieldDataset(hid_t group, const std::string& dset_name,
                           const std::string& full_label,
                           const CoefficientGrid& g, hid_t mspace, hid_t dxpl,
                            bool empty, Field<double>& buffer,
                           void* opaque_comm) {
  H5Id dset;
  H5Id fspace;
  core::collectiveGuard(opaque_comm, "field_state_h5", [&] {
    dset = H5Id(H5Dopen2(group, dset_name.c_str(), H5P_DEFAULT), H5Oclose);
    if (dset.get() < 0) {
      throw std::runtime_error("missing dataset '" + full_label + "'");
    }
    fspace = H5Id(h5Require(H5Dget_space(dset.get()),
                             "get dataspace of dataset " + full_label),
                  H5Sclose);
    validateDatasetSpace(fspace.get(), full_label, g.nx, g.ny, g.nz);
    selectSlab(fspace.get(), g);
  });

  double dummy = 0.0;
  void* buf = empty ? static_cast<void*>(&dummy)
                    : static_cast<void*>(buffer.data());
  const herr_t read_status =
      H5Dread(dset.get(), H5T_NATIVE_DOUBLE, mspace, fspace.get(), dxpl, buf);
  bool close_ok = true;
  std::string close_msg;
  try {
    dset.close(kH5Prefix, "close dataset");
  } catch (const std::exception& e) {
    close_ok = false;
    close_msg = e.what();
  }
  const std::string read_failure = core::collectiveFailure(
      read_status >= 0 && close_ok,
      read_status >= 0 ? close_msg
                       : "field_state_h5: failed to read dataset " + full_label,
      opaque_comm);
  if (!read_failure.empty()) {
    throw std::runtime_error(read_failure);
  }
}

}  // namespace

void detail::saveFieldStateH5WithHistory(
    const std::string& path, const FieldState& state, double t, double dt,
    const Parameters& metrics, const CheckpointHistoryPayload* abm_history,
    int abm_hist_fields, void* mpi_comm) {
  MPI_Comm comm = asComm(mpi_comm);
  void* opaque_comm = core::fromMpiComm(comm);
  int rank = 0;
  MPI_Comm_rank(comm, &rank);

  const CoefficientGrid& g = state.geometry();
  const int comm_size = commSize(comm);
  const bool has_abm = (abm_history != nullptr && abm_history->hist_len > 0);
  const int hist_len = has_abm ? abm_history->hist_len : 0;
  const double last_h = has_abm ? abm_history->last_h : -1.0;
  const int hist_fields = has_abm ? abm_hist_fields : 0;
  std::vector<std::string> names;
  std::vector<std::string> history_names;
  Parameters metadata;
  std::string metrics_json;
  std::string names_json;
  std::string history_json;
  core::collectiveGuard(opaque_comm, "saveFieldStateH5", [&] {
    names = state.fieldNames();
    for (const auto& name : names) {
      if (state.hasHistory(name)) history_names.push_back(name);
    }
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
    // The HDF5 memory dataspace follows the grid, not a replacement Field's
    // allocation. Reject reshaped or moved-out slots before opening the file.
    for (const auto& name : names) {
      if (state.current(name).shape3() != state.localShape()) {
        throw std::invalid_argument("checkpoint source shape mismatch current/" + name);
      }
    }
    for (const auto& name : history_names) {
      if (state.previous(name).shape3() != state.localShape()) {
        throw std::invalid_argument("checkpoint source shape mismatch previous/" + name);
      }
    }
    if (has_abm) {
      if (hist_len < 1 || hist_len > kMaxAbmHistLen) {
        throw std::invalid_argument("invalid abm_hist_len in checkpoint source");
      }
      if (hist_fields <= 0) {
        throw std::invalid_argument("invalid abm_hist_fields in checkpoint source");
      }
      if (!std::isfinite(last_h) || !(last_h > 0.0)) {
        throw std::invalid_argument("abm_last_h must be positive and finite");
      }
      const std::size_t want_slots = static_cast<std::size_t>(hist_len) *
                                     static_cast<std::size_t>(hist_fields);
      if (abm_history->real_slots.size() != want_slots) {
        throw std::invalid_argument("abm history slot count mismatch");
      }
      for (const auto& slot : abm_history->real_slots) {
        if (slot.residency() != FieldResidency::Host) {
          throw std::invalid_argument("abm history slot must be Host-resident");
        }
        if (slot.shape3() != state.localShape()) {
          throw std::invalid_argument("abm history slot shape mismatch");
        }
        if (!std::all_of(slot.data(), slot.data() + slot.size(),
                         [](double x) { return std::isfinite(x); })) {
          throw std::runtime_error("non-finite abm history slot in checkpoint source");
        }
      }
    }
    metrics_json = metrics.toJsonString();
    names_json = nlohmann::json(names).dump();
    history_json = nlohmann::json(history_names).dump();
    // The path, attributes and dataset sequence are shared by all ranks.
    // Only the slab offsets, local extents and field values may differ.
    if (comm_size > 1) {
      metadata.set("path", path);
      metadata.set("fields", names_json);
      metadata.set("history", history_json);
      metadata.set("metrics", metrics_json);
      metadata.set("nx", g.nx);
      metadata.set("ny", g.ny);
      metadata.set("nz", g.nz);
      metadata.set("lengths", std::vector<double>{g.lx, g.ly, g.lz});
      metadata.set("cell_centered", g.cell_centered ? 1 : 0);
      metadata.set("origins", std::vector<double>{g.x_origin, g.y_origin, g.z_origin});
      metadata.set("abm_hist_len", hist_len);
      metadata.set("abm_last_h", last_h);
      metadata.set("abm_hist_fields", hist_fields);
      metadata.set("time", t);
      metadata.set("dt", dt);
    }
  });
  if (comm_size > 1) metadata.verifyRankAgreement(opaque_comm);

  ensureParentDir(path, comm, rank);

  // H5Pset_fapl_mpio calls MPI_Comm_dup (collective), so it must run only
  // after every rank has passed the checks above. For a single rank we
  // bypass MPI-IO and use the native POSIX file driver.
  H5Id fapl = makeFileAccessPlist(comm, opaque_comm, comm_size, kH5Prefix,
                                  "create file access list",
                                  "enable parallel HDF5");

  const std::string tmp_path = path + ".tmp";
  H5Id file(H5Fcreate(tmp_path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, fapl.get()),
            H5Fclose);
  const std::string create_failure = core::collectiveFailure(
      file.get() >= 0, "field_state_h5: failed to create " + tmp_path,
      opaque_comm);
  if (!create_failure.empty()) {
    throw std::runtime_error(create_failure);
  }

  core::collectiveGuard(opaque_comm, "saveFieldStateH5", [&] {
    writeStringAttr(file.get(), "format", kStateFormatTag);
    writeIntAttr(file.get(), "format_version", kStateFormatVersion);
    writeIntAttr(file.get(), "nx", g.nx);
    writeIntAttr(file.get(), "ny", g.ny);
    writeIntAttr(file.get(), "nz", g.nz);
    writeDoubleAttr(file.get(), "lx", g.lx);
    writeDoubleAttr(file.get(), "ly", g.ly);
    writeDoubleAttr(file.get(), "lz", g.lz);
    writeIntAttr(file.get(), "cell_centered", g.cell_centered ? 1 : 0);
    writeDoubleAttr(file.get(), "x_origin", g.x_origin);
    writeDoubleAttr(file.get(), "y_origin", g.y_origin);
    writeDoubleAttr(file.get(), "z_origin", g.z_origin);
    writeIntAttr(file.get(), "abm_hist_len", hist_len);
    writeDoubleAttr(file.get(), "abm_last_h", last_h);
    writeIntAttr(file.get(), "abm_hist_fields", hist_fields);
    writeDoubleAttr(file.get(), "time", t);
    writeDoubleAttr(file.get(), "dt", dt);
    writeStringAttr(file.get(), "metrics_json", metrics_json);
    writeStringAttr(file.get(), "field_names_json", names_json);
    writeStringAttr(file.get(), "history_fields_json", history_json);
  });

  const hsize_t dims[3] = {static_cast<hsize_t>(g.nz),
                           static_cast<hsize_t>(g.ny),
                           static_cast<hsize_t>(g.nx)};
  H5Id fspace;
  H5Id mspace;
  H5Id dxpl;
  H5Id current_group;
  H5Id previous_group;
  H5Id abm_group;
  core::collectiveGuard(opaque_comm, "saveFieldStateH5", [&] {
    fspace = H5Id(h5Require(H5Screate_simple(3, dims, nullptr),
                             "create file dataspace"),
                  H5Sclose);
    mspace = slabMemorySpace(g.local_nx, g.local_ny, g.local_nz);
    selectSlab(fspace.get(), g);
    dxpl = makeDataTransferPlist(comm_size, kH5Prefix, "create transfer list",
                                 "enable collective transfer");
    current_group = H5Id(h5Require(H5Gcreate2(file.get(), "current",
                                               H5P_DEFAULT, H5P_DEFAULT,
                                               H5P_DEFAULT),
                                    "create current group"),
                         H5Gclose);
    previous_group = H5Id(h5Require(H5Gcreate2(file.get(), "previous",
                                                H5P_DEFAULT, H5P_DEFAULT,
                                                H5P_DEFAULT),
                                     "create previous group"),
                          H5Gclose);
    if (has_abm) {
      abm_group = H5Id(h5Require(H5Gcreate2(file.get(), "abm_history",
                                            H5P_DEFAULT, H5P_DEFAULT,
                                            H5P_DEFAULT),
                                 "create abm_history group"),
                       H5Gclose);
    }
  });

  const bool empty = (g.local_nx <= 0 || g.local_ny <= 0 || g.local_nz <= 0);
  for (const auto& name : names) {
    writeH5FieldDataset(current_group.get(), name, state.current(name),
                           fspace.get(), mspace.get(), dxpl.get(), empty,
                           opaque_comm);
  }
  for (const auto& name : history_names) {
    writeH5FieldDataset(previous_group.get(), name, state.previous(name),
                           fspace.get(), mspace.get(), dxpl.get(), empty,
                           opaque_comm);
  }
  if (has_abm) {
    for (int s = 0; s < hist_len; ++s) {
      for (int a = 0; a < hist_fields; ++a) {
        const std::string dset_name =
            "s" + std::to_string(s) + "_f" + std::to_string(a);
        const Field<double>& slot =
            abm_history->real_slots[static_cast<std::size_t>(s) *
                                        static_cast<std::size_t>(hist_fields) +
                                    static_cast<std::size_t>(a)];
        writeH5FieldDataset(abm_group.get(), dset_name, slot, fspace.get(),
                            mspace.get(), dxpl.get(), empty, opaque_comm);
      }
    }
  }

  core::collectiveGuard(opaque_comm, "saveFieldStateH5", [&] {
    if (has_abm) {
      abm_group.close(kH5Prefix, "close abm_history group");
    }
    previous_group.close(kH5Prefix, "close previous group");
    current_group.close(kH5Prefix, "close current group");
    dxpl.close(kH5Prefix, "close transfer list");
    mspace.close(kH5Prefix, "close memory dataspace");
    fspace.close(kH5Prefix, "close file dataspace");
    file.close(kH5Prefix, "close file");
    fapl.close(kH5Prefix, "close file access list");
  });

  core::h5::collectiveRenameTempFile(comm, opaque_comm, comm_size, tmp_path,
                                     path, "saveFieldStateH5");
}

void saveFieldStateH5(const std::string& path, const FieldState& state,
                      double t, double dt, const Parameters& metrics,
                      void* mpi_comm) {
  detail::saveFieldStateH5WithHistory(path, state, t, dt, metrics, nullptr, 0,
                                      mpi_comm);
}

FieldStateCheckpointInfo detail::loadFieldStateH5WithHistory(
    const std::string& path, FieldState& state,
    CheckpointHistoryPayload* abm_history_out, void* mpi_comm) {
  MPI_Comm comm = asComm(mpi_comm);
  void* opaque_comm = core::fromMpiComm(comm);

  // Coordinate the empty-path refusal across ranks before the collective
  // FAPL setup below; the public contract requires std::invalid_argument.
  const std::string empty_path_failure = core::collectiveFailure(
      !path.empty(), "loadFieldStateH5: path must not be empty", opaque_comm);
  if (!empty_path_failure.empty()) {
    throw std::invalid_argument(empty_path_failure);
  }

  const int comm_size = commSize(comm);
  if (comm_size > 1) {
    Parameters source;
    core::collectiveGuard(opaque_comm, "loadFieldStateH5",
                          [&] { source.set("path", path); });
    source.verifyRankAgreement(opaque_comm);
  }
  // H5Pset_fapl_mpio calls MPI_Comm_dup (collective), so every rank must
  // reach this call. For a single rank we bypass MPI-IO and use the native
  // POSIX file driver.
  H5Id fapl = makeFileAccessPlist(comm, opaque_comm, comm_size, kH5Prefix,
                                  "create file access list",
                                  "enable parallel HDF5");

  H5Id file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, fapl.get()), H5Fclose);
  const std::string open_failure = core::collectiveFailure(
      file.get() >= 0, "field_state_h5: failed to open '" + path + "'",
      opaque_comm);
  if (!open_failure.empty()) {
    throw std::runtime_error(open_failure);
  }

  const CoefficientGrid& g = state.geometry();
  FieldStateCheckpointInfo info;
  H5Id current_group;
  H5Id previous_group;
  H5Id abm_group;
  H5Id mspace;
  H5Id dxpl;
  bool read_abm = false;

  core::collectiveGuard(opaque_comm, "loadFieldStateH5", [&] {
    const std::string format = readStringAttr(file.get(), "format");
    if (format != kStateFormatTag) {
      throw std::runtime_error("unexpected checkpoint format '" + format + "'");
    }
    const int version = readIntAttr(file.get(), "format_version");
    if (version < kMinStateFormatVersion || version > kStateFormatVersion) {
      throw std::runtime_error("unsupported checkpoint format version " +
                               std::to_string(version));
    }
    info.format_version = version;
    info.nx = readIntAttr(file.get(), "nx");
    info.ny = readIntAttr(file.get(), "ny");
    info.nz = readIntAttr(file.get(), "nz");
    if (info.nx != g.nx || info.ny != g.ny || info.nz != g.nz) {
      throw std::runtime_error("grid extent mismatch");
    }
    info.lx = readDoubleAttr(file.get(), "lx");
    info.ly = readDoubleAttr(file.get(), "ly");
    info.lz = readDoubleAttr(file.get(), "lz");
    checkClose("lx", info.lx, g.lx);
    checkClose("ly", info.ly, g.ly);
    checkClose("lz", info.lz, g.lz);
    if (version == 1) {
      info.cell_centered = g.cell_centered;
      info.x_origin = g.x_origin;
      info.y_origin = g.y_origin;
      info.z_origin = g.z_origin;
      info.abm_hist_len = 0;
      info.abm_last_h = -1.0;
      info.abm_hist_fields = 0;
    } else {
      const int cc = readIntAttr(file.get(), "cell_centered");
      if (cc != 0 && cc != 1) {
        throw std::runtime_error("invalid cell_centered attribute in checkpoint");
      }
      info.cell_centered = (cc != 0);
      if (info.cell_centered != g.cell_centered) {
        throw std::runtime_error("grid centering (cell_centered) mismatch");
      }
      info.x_origin = readDoubleAttr(file.get(), "x_origin");
      info.y_origin = readDoubleAttr(file.get(), "y_origin");
      info.z_origin = readDoubleAttr(file.get(), "z_origin");
      checkClose("x_origin", info.x_origin, g.x_origin);
      checkClose("y_origin", info.y_origin, g.y_origin);
      checkClose("z_origin", info.z_origin, g.z_origin);
      info.abm_hist_len = readIntAttr(file.get(), "abm_hist_len");
      info.abm_last_h = readDoubleAttr(file.get(), "abm_last_h");
      info.abm_hist_fields = readIntAttr(file.get(), "abm_hist_fields");
      if (info.abm_hist_len < 0 || info.abm_hist_len > kMaxAbmHistLen) {
        throw std::runtime_error("invalid abm_hist_len in checkpoint");
      }
      if (info.abm_hist_len == 0) {
        if (info.abm_hist_fields != 0) {
          throw std::runtime_error(
              "non-zero abm_hist_fields with zero abm_hist_len in checkpoint");
        }
      } else {
        if (info.abm_hist_fields <= 0) {
          throw std::runtime_error("invalid abm_hist_fields in checkpoint");
        }
        if (!std::isfinite(info.abm_last_h) || !(info.abm_last_h > 0.0)) {
          throw std::runtime_error("invalid abm_last_h in checkpoint");
        }
      }
    }
    info.time = readDoubleAttr(file.get(), "time");
    info.dt = readDoubleAttr(file.get(), "dt");
    if (!std::isfinite(info.time) || !std::isfinite(info.dt)) {
      throw std::runtime_error("non-finite time or dt in checkpoint");
    }
    info.metrics =
        Parameters::fromJsonString(readStringAttr(file.get(), "metrics_json"));
    info.field_names = parseStringList(
        readStringAttr(file.get(), "field_names_json"), "field_names_json");
    info.history_fields = parseStringList(
        readStringAttr(file.get(), "history_fields_json"),
        "history_fields_json");

    const auto state_names = state.fieldNames();
    if (info.field_names != state_names) {
      throw std::runtime_error("field names do not match target FieldState");
    }
    std::vector<std::string> state_history;
    for (const auto& name : state_names) {
      if (state.hasHistory(name)) {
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
    read_abm = (abm_history_out != nullptr && info.abm_hist_len > 0);
    if (read_abm) {
      abm_group =
          H5Id(H5Gopen2(file.get(), "abm_history", H5P_DEFAULT), H5Gclose);
      if (abm_group.get() < 0) {
        throw std::runtime_error("missing 'abm_history' group");
      }
    }
    mspace = slabMemorySpace(g.local_nx, g.local_ny, g.local_nz);
    dxpl = makeDataTransferPlist(comm_size, kH5Prefix, "create transfer list",
                                 "enable collective transfer");
  });

  const bool empty = (g.local_nx <= 0 || g.local_ny <= 0 || g.local_nz <= 0);
  // Allocate all host staging before collective reads. The same fields can
  // upload directly to device destinations without a second host allocation.
  struct staged_field {
    hid_t group;
    const std::string& name;
    std::string label;
    Field<double>& target;
    Field<double> buffer;
  };
  std::vector<staged_field> staged;
  std::vector<Field<double>> staged_abm;
  core::collectiveGuard(opaque_comm, "loadFieldStateH5", [&] {
    staged.reserve(info.field_names.size() + info.history_fields.size());
    const auto stage = [&](hid_t group, const std::string& name,
                           const char* prefix, Field<double>& target) {
      const auto label = prefix + name;
      if (!target.writable()) {
        throw std::invalid_argument("read-only checkpoint target " + label);
      }
      // Refuse an active lease before any destination is overwritten. This
      // also preserves pending host edits on the device if a later read fails.
      if (target.residency() != FieldResidency::Host) {
        target.releaseHostStaging();
      }
      Field<double> buffer("h5_stage", g.local_nx, g.local_ny, g.local_nz,
                           FieldResidency::Host);
      if (target.shape3() != buffer.shape3()) {
        throw std::invalid_argument("checkpoint target shape mismatch " + label);
      }
      staged.push_back({group, name, label, target, std::move(buffer)});
    };
    for (const auto& name : info.field_names) {
      stage(current_group.get(), name, "current/", state.current(name));
    }
    for (const auto& name : info.history_fields) {
      stage(previous_group.get(), name, "previous/", state.previous(name));
    }
    if (read_abm) {
      const std::size_t n_slots = static_cast<std::size_t>(info.abm_hist_len) *
                                  static_cast<std::size_t>(info.abm_hist_fields);
      staged_abm.reserve(n_slots);
      for (int s = 0; s < info.abm_hist_len; ++s) {
        for (int a = 0; a < info.abm_hist_fields; ++a) {
          staged_abm.emplace_back(
              "abm_hist_s" + std::to_string(s) + "_f" + std::to_string(a),
              g.local_nx, g.local_ny, g.local_nz, FieldResidency::Host);
        }
      }
    }
  });
  for (auto& field : staged) {
    readH5FieldDataset(field.group, field.name, field.label, g, mspace.get(),
                       dxpl.get(), empty, field.buffer, opaque_comm);
  }
  if (read_abm) {
    for (int s = 0; s < info.abm_hist_len; ++s) {
      for (int a = 0; a < info.abm_hist_fields; ++a) {
        const std::string dset_name =
            "s" + std::to_string(s) + "_f" + std::to_string(a);
        const std::size_t idx = static_cast<std::size_t>(s) *
                                    static_cast<std::size_t>(info.abm_hist_fields) +
                                static_cast<std::size_t>(a);
        readH5FieldDataset(abm_group.get(), dset_name,
                           "abm_history/" + dset_name, g, mspace.get(),
                           dxpl.get(), empty, staged_abm[idx], opaque_comm);
      }
    }
  }

  core::collectiveGuard(opaque_comm, "loadFieldStateH5 finiteness", [&] {
    for (const auto& field : staged) {
      if (!std::all_of(field.buffer.data(),
                       field.buffer.data() + field.buffer.size(),
                       [](double x) { return std::isfinite(x); })) {
        throw std::runtime_error("non-finite checkpoint field " + field.label);
      }
    }
    for (std::size_t idx = 0; idx < staged_abm.size(); ++idx) {
      const auto& slot = staged_abm[idx];
      if (!std::all_of(slot.data(), slot.data() + slot.size(),
                       [](double x) { return std::isfinite(x); })) {
        const std::size_t s =
            idx / static_cast<std::size_t>(info.abm_hist_fields);
        const std::size_t a =
            idx % static_cast<std::size_t>(info.abm_hist_fields);
        throw std::runtime_error(
            "non-finite checkpoint abm_history dataset abm_hist_s" +
            std::to_string(s) + "_f" + std::to_string(a));
      }
    }
  });

  core::collectiveGuard(opaque_comm, "loadFieldStateH5", [&] {
    if (read_abm) {
      abm_group.close(kH5Prefix, "close abm_history group");
    }
    previous_group.close(kH5Prefix, "close previous group");
    current_group.close(kH5Prefix, "close current group");
    dxpl.close(kH5Prefix, "close transfer list");
    mspace.close(kH5Prefix, "close memory dataspace");
    file.close(kH5Prefix, "close file");
    fapl.close(kH5Prefix, "close file access list");
  });

  // All ranks have validated the destinations, read the datasets, checked
  // finiteness, and closed HDF5. Commit atomically.
  for (auto& field : staged) {
    field.target.copyFrom(field.buffer);
  }
  if (abm_history_out != nullptr) {
    abm_history_out->hist_len = info.abm_hist_len;
    abm_history_out->last_h = info.abm_last_h;
    abm_history_out->real_slots = std::move(staged_abm);
  }

  return info;
}

FieldStateCheckpointInfo loadFieldStateH5(const std::string& path,
                                          FieldState& state, void* mpi_comm) {
  return detail::loadFieldStateH5WithHistory(path, state, nullptr, mpi_comm);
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
  writeFrame(state, t);
}

void VtiPostProcessing::writeInitialFrame(const FieldState& state, double t) {
  writeFrame(state, t);
}

void VtiPostProcessing::writeFrame(const FieldState& state, double t) {
  if (!series_) {
    const OutputGrid og = outputGridFromCoeff(state.geometry());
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
    host_snapshots_[i]->copyFrom(state.current(fields_[i]));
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
  saveFieldStateH5(path_, state, t, dt, metrics, mpi_comm_);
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

  MPI_Comm comm = asComm(mpi_comm_);
  void* opaque_comm = core::fromMpiComm(comm);
  int rank = 0;
  MPI_Comm_rank(comm, &rank);

  const std::vector<std::string> target_fields =
      fields_.empty() ? state.fieldNames() : fields_;
  const std::size_t nf = target_fields.size();
  const CoefficientGrid& g = state.geometry();
  const double dv = g.dx() * g.dy() * g.dz();

  std::vector<double> local_sum(nf, 0.0);
  std::vector<double> local_count(nf, 0.0);
  std::vector<double> local_min(nf, std::numeric_limits<double>::infinity());
  std::vector<double> local_max(nf, -std::numeric_limits<double>::infinity());

  core::collectiveGuard(opaque_comm, "CsvDiagnosticsPostProcessing", [&] {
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
        host_tmp.copyFrom(field);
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
      if (tryGetNumeric(val, numeric)) {
        header_metric_keys_.push_back(key);
      }
    }
    ensureParentDir(csv_path_, comm, rank);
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
          if (tryGetNumeric(it->second, numeric)) {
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
      core::collectiveFailure(io_ok, io_msg, opaque_comm);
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
