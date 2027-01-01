// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file Checkpoint.cxx
 * \brief Parallel-HDF5 checkpoint write and read.
 * \author Tommaso Barani
 */
#include "alouette/io/Checkpoint.h"

#include "core/Hdf5Support.h"
#include "core/MpiComm.h"
#include "alouette/core/Collective.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/Runtime.h"
#include "alouette/models/PhysicsIdentity.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <hdf5.h>
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {

namespace {

// Documented void* <-> MPI_Comm boundary (keeps mpi.h out of public headers).
MPI_Comm asComm(void* comm) {
  return core::toMpiComm(comm);
}

// Format 1 was binary; 2 was HDF5 without identity; 3 added physics identity;
// 4 adds versioned integration metadata and explicit restart permissions;
// 5 adds collective ABM multistep history datasets and attributes.
constexpr int kLegacyHdf5Version = 2;
constexpr int kPhysicsIdentityVersion = 3;
constexpr int kIntegrationMetadataVersion = 4;
constexpr int kFormatVersion = 5;
constexpr int kIntegrationVersion = CheckpointIntegration::kCurrentVersion;
constexpr int kSchemaOneMaxAbmOrder = 5;

constexpr const char* kH5Prefix = "checkpoint";

using core::h5::H5Id;
using core::h5::makeFileAccessPlist;

hid_t require(hid_t id, const std::string& what) {
  return core::h5::require(id, kH5Prefix, what);
}

void writeDoubleAttr(hid_t loc, const char* name, double value) {
  core::h5::writeDoubleAttr(loc, name, value, kH5Prefix);
}

void writeIntAttr(hid_t loc, const char* name, int value) {
  core::h5::writeIntAttr(loc, name, value, kH5Prefix);
}

void writeStringAttr(hid_t loc, const char* name, const std::string& value) {
  core::h5::writeStringAttr(loc, name, value, kH5Prefix);
}

double readDoubleAttr(hid_t loc, const char* name) {
  return core::h5::readDoubleAttr(loc, name, kH5Prefix);
}

int readIntAttr(hid_t loc, const char* name) {
  return core::h5::readIntAttr(loc, name, kH5Prefix);
}

std::string readStringAttr(hid_t loc, const char* name) {
  return core::h5::readStringAttr(loc, name, kH5Prefix);
}

int commSize(MPI_Comm comm) {
  int size = 1;
  MPI_Comm_size(comm, &size);
  return size;
}

bool isContiguousSlab(const OutputGrid& grid, int lnx, int lny, int lnz) {
  return core::h5::isContiguousSlab3d(grid.global_nx, grid.global_ny, lnx, lny,
                                     lnz);
}

void checkClose(const char* what, double got, double want) {
  const double scale = std::max(1.0, std::abs(want));
  if (std::abs(got - want) > 1e-12 * scale) {
    throw std::runtime_error(std::string("readCheckpoint: ") + what +
                             " mismatch (file has " + std::to_string(got) +
                             ", solver has " + std::to_string(want) + ")");
  }
}

std::string fieldDataset(int a) { return "u" + std::to_string(a); }

std::string abmHistoryDataset(int s, int a) {
  return "abm_hist_s" + std::to_string(s) + "_f" + std::to_string(a);
}

// The field count is bounded BEFORE it drives any loop or per-field attribute
// read: a malformed `n_fields` of 2^30 would otherwise make the reader attempt
// a billion attribute opens. 1024 is far above any model this project
// generates.
constexpr int kMaxFields = 1024;

// A field dataset is validated on its own -- a simple dataspace of rank 3 with
// shape (nz, ny, nx) -- rather than the reader inferring it from the root
// attributes (audit F08).
void validateFieldDatasetSpace(hid_t fspace, const std::string& name, int nx,
                               int ny, int nz) {
  core::h5::validateDatasetSpace3d(fspace, name, nx, ny, nz, "readCheckpoint",
                                   /*from_header=*/true);
}

H5Id slabMemorySpace(int lnx, int lny, int lnz) {
  return core::h5::slabMemorySpace(lnx, lny, lnz, kH5Prefix);
}

void selectSlab(hid_t fspace, const OutputGrid& grid, int lnx, int lny,
                 int lnz) {
  core::h5::selectSlab3d(fspace, grid.local_x0, grid.local_y0, grid.local_z0,
                         lnx, lny, lnz, kH5Prefix);
}

void validateIntegration(const CheckpointIntegration& data) {
  if (data.version == 0) return;
  if (data.version != kIntegrationVersion) {
    throw std::runtime_error("checkpoint: unsupported integration metadata version");
  }
  if (!(data.dt > 0.0) || !std::isfinite(data.dt) || data.substeps < 1) {
    throw std::runtime_error("checkpoint: invalid integration dt/substeps");
  }
  if (data.filter != "legacy_two_thirds_v1" &&
      data.filter != "half_band_v1" &&
      data.filter != "padded_2x_v1" &&
      data.filter != "none") {
    throw std::runtime_error("checkpoint: unsupported integration filter policy");
  }
  if (data.scheme == "stabilized_semi_implicit") {
    if (data.predictor_order != 0 || data.corrector_order != 0 ||
        data.corrector_steps != 0 || data.history != "not_required") {
      throw std::runtime_error("checkpoint: malformed single-step integration metadata");
    }
  } else if (data.scheme == "adams_bashforth_moulton") {
    if (data.predictor_order < 1 || data.predictor_order > kSchemaOneMaxAbmOrder ||
        data.corrector_order < 1 || data.corrector_order > kSchemaOneMaxAbmOrder ||
        data.corrector_steps < 0 ||
        (data.history != "omitted_reset_required" && data.history != "saved")) {
      throw std::runtime_error("checkpoint: malformed ABM integration metadata");
    }
  } else if (data.scheme == "imex_bdf2") {
    if (data.predictor_order != 0 || data.corrector_order != 0 ||
        data.corrector_steps != 0 ||
        (data.history != "omitted_reset_required" && data.history != "saved")) {
      throw std::runtime_error("checkpoint: malformed IMEX-BDF2 integration metadata");
    }
  } else {
    throw std::runtime_error("checkpoint: unsupported integration scheme");
  }
}

// Keys describing the shared numerical configuration for the cross-rank
// agreement checks in writeCheckpointImpl and readCheckpoint. Version zero
// carries no further keys. Every value stored here must already be valid:
// both callers validate the metadata inside their preflight guard before any
// key is agreed.
void addIntegrationAgreementKeys(Parameters& target, const std::string& prefix,
                                 const CheckpointIntegration& data) {
  target.set(prefix + "version", data.version);
  if (data.version == 0) {
    return;
  }
  target.set(prefix + "scheme", data.scheme);
  target.set(prefix + "filter", data.filter);
  target.set(prefix + "dt", data.dt);
  target.set(prefix + "substeps", data.substeps);
  target.set(prefix + "predictor_order", data.predictor_order);
  target.set(prefix + "corrector_order", data.corrector_order);
  target.set(prefix + "corrector_steps", data.corrector_steps);
  target.set(prefix + "history", data.history);
}

void writeIntegration(hid_t file, const CheckpointIntegration& data) {
  writeIntAttr(file, "integration_version", data.version);
  if (data.version == 0) return;
  writeStringAttr(file, "integration_scheme", data.scheme);
  writeStringAttr(file, "integration_filter", data.filter);
  writeDoubleAttr(file, "integration_dt", data.dt);
  writeIntAttr(file, "integration_substeps", data.substeps);
  writeIntAttr(file, "integration_predictor_order", data.predictor_order);
  writeIntAttr(file, "integration_corrector_order", data.corrector_order);
  writeIntAttr(file, "integration_corrector_steps", data.corrector_steps);
  writeStringAttr(file, "integration_history", data.history);
}

CheckpointIntegration readIntegration(hid_t file) {
  CheckpointIntegration data;
  data.version = readIntAttr(file, "integration_version");
  if (data.version == 0) return data;
  if (data.version != kIntegrationVersion) {
    throw std::runtime_error("checkpoint: unsupported integration metadata version");
  }
  data.scheme = readStringAttr(file, "integration_scheme");
  data.filter = readStringAttr(file, "integration_filter");
  data.dt = readDoubleAttr(file, "integration_dt");
  data.substeps = readIntAttr(file, "integration_substeps");
  data.predictor_order = readIntAttr(file, "integration_predictor_order");
  data.corrector_order = readIntAttr(file, "integration_corrector_order");
  data.corrector_steps = readIntAttr(file, "integration_corrector_steps");
  data.history = readStringAttr(file, "integration_history");
  validateIntegration(data);
  return data;
}

void validateRestart(CheckpointInfo& info, const CheckpointIntegration& expected,
                      const CheckpointRestartOptions& options) {
  if (expected.version == 0) return;  // explicit low-level opt-out
  const auto& stored = info.integration;
  info.integration_unverified = stored.version == 0;
  if (info.integration_unverified) {
    if (!options.allow_unverified_integration) {
      throw std::runtime_error("checkpoint: missing integration metadata; explicitly "
          "allow_unverified_integration only after independently verifying legacy settings");
    }
  } else {
    const bool abm = (expected.scheme == "adams_bashforth_moulton");
    const bool imex = (expected.scheme == "imex_bdf2");
    if (stored.scheme != expected.scheme || stored.filter != expected.filter ||
        stored.predictor_order != expected.predictor_order ||
        stored.corrector_order != expected.corrector_order ||
        stored.corrector_steps != expected.corrector_steps ||
        (!(abm || imex) && stored.history != expected.history)) {
      throw std::runtime_error("checkpoint: integration scheme/filter/order mismatch");
    }
    info.timestep_changed = stored.dt != expected.dt ||
                            stored.substeps != expected.substeps;
    if (info.timestep_changed && !options.allow_timestep_change) {
      throw std::runtime_error("checkpoint: integration dt/substeps mismatch; "
                               "use allow_timestep_change to retain caller settings");
    }
  }
  if (expected.scheme == "adams_bashforth_moulton") {
    const bool can_restore =
        (!info.integration_unverified && info.abm_hist_len > 0 &&
         !info.timestep_changed && !options.allow_history_reset);
    info.history_reset = !can_restore;
    if (info.history_reset && !options.allow_history_reset) {
      if (info.timestep_changed) {
        throw std::runtime_error(
            "checkpoint: ABM history cannot be reused across a timestep or "
            "substep change; explicitly allow_history_reset to restart from AB1");
      }
      throw std::runtime_error(
          "checkpoint: ABM history was not saved; explicitly "
          "allow_history_reset to restart from AB1");
    }
  } else if (expected.scheme == "imex_bdf2") {
    const bool can_restore =
        (!info.integration_unverified && info.abm_hist_len == 2 &&
         !options.allow_history_reset);
    info.history_reset = !can_restore;
    if (info.history_reset && !options.allow_history_reset) {
      throw std::runtime_error(
          "checkpoint: IMEX-BDF2 history was not saved; explicitly "
          "allow_history_reset to restart from step 0");
    }
  } else {
    info.history_reset = false;
  }
}

void writeCheckpointImpl(const std::string& path, const OutputGrid& grid,
                           const std::vector<NamedField>& fields, double time,
                           const std::string& model, void* mpi_comm,
                           const std::string& physics_definition,
                           const CheckpointIntegration& integration,
                           const CheckpointHistoryPayload* history) {
  MPI_Comm comm = asComm(mpi_comm);
  // The sanctioned MPI_Comm <-> void* boundary (house rule 5): the collective
  // helpers take the house's opaque communicator, which must not be null.
  void* const opaque_comm = core::fromMpiComm(comm);
  const int comm_size = commSize(comm);
  int lnx = 0;
  int lny = 0;
  int lnz = 0;
  const bool has_history = (history != nullptr && history->hist_len > 0);
  CheckpointIntegration effective_integration = integration;
  // Shared metadata that every rank must hold identically before the
  // collective HDF5 create below; filled inside the preflight guard and
  // verified immediately after it.
  Parameters shared;
  core::collectiveGuard(opaque_comm, "writeCheckpoint preflight", [&] {
    validateIntegration(effective_integration);
    if (fields.empty()) {
      throw std::invalid_argument("writeCheckpoint: no fields to save");
    }
    if (grid.global_nx <= 0 || grid.global_ny <= 0 || grid.global_nz <= 0) {
      throw std::invalid_argument(
          "writeCheckpoint: global extents must be > 0");
    }
    // The reader refuses non-finite domain lengths and time, so the writer
    // must not create such a file; finite values are also required for the
    // cross-rank agreement serialization below.
    if (!std::isfinite(time) || !std::isfinite(grid.lx) ||
        !std::isfinite(grid.ly) || !std::isfinite(grid.lz)) {
      throw std::invalid_argument(
          "writeCheckpoint: time and domain lengths must be finite");
    }
    const Field<double>* first = fields.front().data;
    if (first == nullptr) {
      throw std::invalid_argument("writeCheckpoint: null field");
    }
    for (const NamedField& f : fields) {
      if (f.data == nullptr) {
        throw std::invalid_argument("writeCheckpoint: null field '" + f.name +
                                    "'");
      }
      if (f.data->residency() != FieldResidency::Host) {
        throw std::invalid_argument("fields must be staged on Host");
      }
      if (f.data->extent(0) != first->extent(0) ||
          f.data->extent(1) != first->extent(1) ||
          f.data->extent(2) != first->extent(2)) {
        throw std::invalid_argument(
            "writeCheckpoint: all fields must share one slab shape");
      }
    }
    lnx = first->extent(0);
    lny = first->extent(1);
    lnz = first->extent(2);
    if (grid.local_x0 < 0 || grid.local_y0 < 0 || grid.local_z0 < 0 ||
        grid.local_x0 + lnx > grid.global_nx ||
        grid.local_y0 + lny > grid.global_ny ||
        grid.local_z0 + lnz > grid.global_nz) {
      throw std::invalid_argument(
          "writeCheckpoint: the local slab does not fit the global grid");
    }
    if (has_history) {
      if (history->hist_len > kSchemaOneMaxAbmOrder - 1 ||
          !(history->last_h > 0.0) || !std::isfinite(history->last_h)) {
        throw std::invalid_argument(
            "writeCheckpoint: invalid ABM history metadata");
      }
      const std::size_t want_slots =
          static_cast<std::size_t>(history->hist_len) * fields.size();
      if (history->real_slots.size() != want_slots) {
        throw std::invalid_argument(
            "writeCheckpoint: ABM history slot count mismatch");
      }
      for (const Field<double>& slot : history->real_slots) {
        if (slot.residency() != FieldResidency::Host ||
            slot.extent(0) != lnx || slot.extent(1) != lny ||
            slot.extent(2) != lnz) {
          throw std::invalid_argument(
              "writeCheckpoint: ABM history slot residency or shape mismatch");
        }
      }
      if (effective_integration.scheme == "imex_bdf2" &&
          history->hist_len != 2) {
        throw std::invalid_argument(
            "writeCheckpoint: IMEX-BDF2 history must have exactly 2 slots");
      }
      if (effective_integration.scheme == "adams_bashforth_moulton" ||
          effective_integration.scheme == "imex_bdf2") {
        effective_integration.history = "saved";
      }
    } else if (effective_integration.scheme == "adams_bashforth_moulton" ||
               effective_integration.scheme == "imex_bdf2") {
      effective_integration.history = "omitted_reset_required";
    }
    if (comm_size > 1) {
      // The path, the header attributes and the dataset sequence are shared
      // by all ranks; only slab offsets, local extents and values may differ.
      std::vector<std::string> names;
      names.reserve(fields.size());
      for (const NamedField& f : fields) {
        names.push_back(f.name);
      }
      shared.set("path", path);
      shared.set("field_names", names);
      shared.set("nx", grid.global_nx);
      shared.set("ny", grid.global_ny);
      shared.set("nz", grid.global_nz);
      shared.set("lengths", std::vector<double>{grid.lx, grid.ly, grid.lz});
      shared.set("time", time);
      shared.set("model", model);
      shared.set("physics", physics_definition);
      addIntegrationAgreementKeys(shared, "integration_", effective_integration);
      shared.set("abm_hist_len", has_history ? history->hist_len : 0);
      shared.set("abm_last_h", has_history ? history->last_h : -1.0);
    }
  });

  // Uniform refusal on every rank BEFORE any collective HDF5 call: the FAPL
  // setup below duplicates the communicator, and the create that follows
  // assumes one shared path and one shared header. The temporary file
  // (path + ".tmp") is derived from the agreed path, so it is covered too.
  if (comm_size > 1) {
    try {
      shared.verifyRankAgreement(opaque_comm);
    } catch (const std::invalid_argument& error) {
      // std::runtime_error, like every coordinated refusal in this file.
      throw std::runtime_error(
          "writeCheckpoint: ranks disagree on shared checkpoint metadata "
          "(path, field names, grid, lengths, time, model, physics identity, "
          "integration, ABM history): " +
          std::string(error.what()));
    }
  }

  int all_contiguous = isContiguousSlab(grid, lnx, lny, lnz) ? 1 : 0;
  if (comm_size > 1) {
    int local_contiguous = all_contiguous;
    MPI_Allreduce(&local_contiguous, &all_contiguous, 1, MPI_INT, MPI_LAND,
                  comm);
  }

  // H5Pset_fapl_mpio calls MPI_Comm_dup (collective), so it must run only after
  // every rank has passed the preflight guard above. For a single rank we
  // bypass MPI-IO and use the native POSIX file driver.
  H5Id fapl = makeFileAccessPlist(comm, opaque_comm, comm_size, kH5Prefix);

  // A09 (the 2026-11-09 audit): never truncate the destination in place. The
  // previous recovery point survives an interrupted save because the new file
  // is written to a sibling temporary and renamed over `path` at the end.
  const std::string tmp = path + ".tmp";
  H5Id file(H5Fcreate(tmp.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, fapl.get()),
            H5Fclose);
  const std::string create_failure = core::collectiveFailure(
      file.get() >= 0, "checkpoint: HDF5 failed to create " + tmp, opaque_comm);
  if (!create_failure.empty()) {
    throw std::runtime_error(create_failure);
  }

  // ---- metadata, as attributes on the root group ------------------------
  writeIntAttr(file.get(), "format_version", kFormatVersion);
  writeIntAttr(file.get(), "nx", grid.global_nx);
  writeIntAttr(file.get(), "ny", grid.global_ny);
  writeIntAttr(file.get(), "nz", grid.global_nz);
  writeDoubleAttr(file.get(), "lx", grid.lx);
  writeDoubleAttr(file.get(), "ly", grid.ly);
  writeDoubleAttr(file.get(), "lz", grid.lz);
  writeDoubleAttr(file.get(), "time", time);
  writeStringAttr(file.get(), "model", model);
  writeStringAttr(file.get(), "physicsDefinition", physics_definition);
  writeIntegration(file.get(), effective_integration);
  writeIntAttr(file.get(), "abm_hist_len",
                 has_history ? history->hist_len : 0);
  writeDoubleAttr(file.get(), "abm_last_h",
                    has_history ? history->last_h : -1.0);
  writeIntAttr(file.get(), "nFields", static_cast<int>(fields.size()));
  for (std::size_t a = 0; a < fields.size(); ++a) {
    writeStringAttr(file.get(), ("field_name_" + std::to_string(a)).c_str(),
                      fields[a].name);
  }

  // ---- the data ---------------------------------------------------------
  const hsize_t dims[3] = {static_cast<hsize_t>(grid.global_nz),
                           static_cast<hsize_t>(grid.global_ny),
                           static_cast<hsize_t>(grid.global_nx)};
  H5Id fspace;
  H5Id mspace;
  H5Id dcpl;
  H5Id dxpl;
  core::collectiveGuard(opaque_comm, "writeCheckpoint", [&] {
    fspace = H5Id(
        require(H5Screate_simple(3, dims, nullptr), "create the dataspace"),
        H5Sclose);
    mspace = slabMemorySpace(lnx, lny, lnz);
    selectSlab(fspace.get(), grid, lnx, lny, lnz);

    dcpl = core::h5::makeNoFillDatasetCreatePlist(kH5Prefix);
    dxpl = core::h5::makeDataTransferPlist(
        comm_size, kH5Prefix, "create a transfer list",
        "configure parallel transfer mode",
        all_contiguous ? H5FD_MPIO_INDEPENDENT : H5FD_MPIO_COLLECTIVE);
  });

  const bool empty = (lnx <= 0 || lny <= 0 || lnz <= 0);
  const double dummy = 0.0;
  auto write_one_dataset = [&](const std::string& dname,
                               const Field<double>& src) {
    H5Id dset(H5Dcreate2(file.get(), dname.c_str(), H5T_NATIVE_DOUBLE,
                         fspace.get(), H5P_DEFAULT, dcpl.get(), H5P_DEFAULT),
              H5Oclose);
    const std::string dcreate_failure = core::collectiveFailure(
        dset.get() >= 0, "checkpoint: HDF5 failed to create a dataset",
        opaque_comm);
    if (!dcreate_failure.empty()) {
      throw std::runtime_error(dcreate_failure);
    }
    const void* buf = empty ? static_cast<const void*>(&dummy)
                            : static_cast<const void*>(src.data());
    const herr_t write_status =
        H5Dwrite(dset.get(), H5T_NATIVE_DOUBLE, mspace.get(), fspace.get(),
                 dxpl.get(), buf);
    const std::string close_what = "close dataset " + dname;
    core::collectiveGuard(opaque_comm, "writeCheckpoint",
                           [&] { dset.close(kH5Prefix, close_what.c_str()); });
    const std::string write_failure = core::collectiveFailure(
        write_status >= 0, "checkpoint: HDF5 failed to write a dataset",
        opaque_comm);
    if (!write_failure.empty()) {
      throw std::runtime_error(write_failure);
    }
  };

  for (std::size_t a = 0; a < fields.size(); ++a) {
    write_one_dataset(fieldDataset(static_cast<int>(a)), *fields[a].data);
  }
  if (has_history) {
    const int nf = static_cast<int>(fields.size());
    for (int s = 0; s < history->hist_len; ++s) {
      for (int a = 0; a < nf; ++a) {
        const std::size_t idx =
            static_cast<std::size_t>(s) * static_cast<std::size_t>(nf) +
            static_cast<std::size_t>(a);
        write_one_dataset(abmHistoryDataset(s, a), history->real_slots[idx]);
      }
    }
  }

  core::collectiveGuard(opaque_comm, "writeCheckpoint",
                         [&] { file.close(kH5Prefix, "close the checkpoint file"); });

  core::h5::collectiveRenameTempFile(comm, opaque_comm, comm_size, tmp, path,
                                     "writeCheckpoint");
}

CheckpointHistoryPayload readAbmHistoryDatasets(
    const std::string& path, const OutputGrid& grid, const CheckpointInfo& info,
    int lnx, int lny, int lnz, void* mpi_comm) {
  MPI_Comm comm = asComm(mpi_comm);
  void* const opaque_comm = core::fromMpiComm(comm);
  const int comm_size = commSize(comm);

  H5Id fapl = makeFileAccessPlist(comm, opaque_comm, comm_size, kH5Prefix);

  H5Id file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, fapl.get()), H5Fclose);
  const std::string open_failure = core::collectiveFailure(
      file.get() >= 0,
      "readCheckpoint: cannot open " + path + " for reading ABM history",
      opaque_comm);
  if (!open_failure.empty()) {
    throw std::runtime_error(open_failure);
  }

  const bool empty = (lnx <= 0 || lny <= 0 || lnz <= 0);
  const std::size_t slab_cells =
      empty ? 1
            : static_cast<std::size_t>(lnx) * static_cast<std::size_t>(lny) *
                  static_cast<std::size_t>(lnz);
  H5Id mspace;
  H5Id dxpl;
  CheckpointHistoryPayload payload;
  payload.hist_len = info.abm_hist_len;
  payload.last_h = info.abm_last_h;
  const std::size_t total_slots =
      static_cast<std::size_t>(info.abm_hist_len) *
      static_cast<std::size_t>(info.n_fields);
  core::collectiveGuard(opaque_comm, "readCheckpoint ABM history", [&] {
    mspace = slabMemorySpace(lnx, lny, lnz);
    dxpl = core::h5::makeDataTransferPlist(
        comm_size, kH5Prefix, "create a transfer list",
        "enable independent parallel transfer", H5FD_MPIO_INDEPENDENT);
    payload.real_slots.reserve(total_slots);
    for (int s = 0; s < info.abm_hist_len; ++s) {
      for (int a = 0; a < info.n_fields; ++a) {
        if (empty) {
          // Empty slab ranks still participate in collective reads with dummy buf.
          payload.real_slots.emplace_back(abmHistoryDataset(s, a), 1, 1, 1);
        } else {
          payload.real_slots.emplace_back(abmHistoryDataset(s, a), lnx, lny,
                                          lnz);
        }
      }
    }
  });

  double dummy = 0.0;
  for (int s = 0; s < info.abm_hist_len; ++s) {
    for (int a = 0; a < info.n_fields; ++a) {
      const std::string dname = abmHistoryDataset(s, a);
      H5Id dset(H5Dopen2(file.get(), dname.c_str(), H5P_DEFAULT), H5Oclose);
      const std::string dopen_failure = core::collectiveFailure(
          dset.get() >= 0, "readCheckpoint: missing dataset " + dname,
          opaque_comm);
      if (!dopen_failure.empty()) {
        throw std::runtime_error(dopen_failure);
      }
      H5Id fspace;
      core::collectiveGuard(opaque_comm, "readCheckpoint ABM history", [&] {
        fspace = H5Id(
            require(H5Dget_space(dset.get()), "get the dataspace of " + dname),
            H5Sclose);
        validateFieldDatasetSpace(fspace.get(), dname, info.nx, info.ny,
                                     info.nz);
        selectSlab(fspace.get(), grid, lnx, lny, lnz);
      });
      const std::size_t slot_idx =
          static_cast<std::size_t>(s) * static_cast<std::size_t>(info.n_fields) +
          static_cast<std::size_t>(a);
      void* buf = empty ? static_cast<void*>(&dummy)
                        : static_cast<void*>(payload.real_slots[slot_idx].data());
      const herr_t read_status =
          H5Dread(dset.get(), H5T_NATIVE_DOUBLE, mspace.get(), fspace.get(),
                  dxpl.get(), buf);
      core::collectiveGuard(opaque_comm, "readCheckpoint ABM history", [&] {
        dset.close(kH5Prefix, ("close dataset " + dname).c_str());
      });
      const std::string read_failure = core::collectiveFailure(
          read_status >= 0,
          "checkpoint: HDF5 failed to read dataset " + dname, opaque_comm);
      if (!read_failure.empty()) {
        throw std::runtime_error(read_failure);
      }
      core::collectiveGuard(opaque_comm, "readCheckpoint ABM history", [&] {
        if (!empty) {
          const double* p = payload.real_slots[slot_idx].data();
          if (!std::all_of(p, p + slab_cells,
                           [](double x) { return std::isfinite(x); })) {
            throw std::runtime_error(
                "readCheckpoint: nonfinite ABM history payload in dataset " +
                dname);
          }
        }
      });
    }
  }

  core::collectiveGuard(opaque_comm, "readCheckpoint ABM history", [&] {
    file.close(kH5Prefix, "close the checkpoint file");
  });
  return payload;
}

}  // namespace

void writeCheckpoint(const std::string& path, const OutputGrid& grid,
                      const std::vector<NamedField>& fields, double time,
                      const std::string& model, void* mpi_comm,
                      const std::string& physics_definition,
                      const CheckpointIntegration& integration) {
  writeCheckpointImpl(path, grid, fields, time, model, mpi_comm,
                        physics_definition, integration, nullptr);
}

CheckpointInfo readCheckpoint(const std::string& path, const OutputGrid& grid,
                               const std::vector<Field<double>*>& fields,
                               const std::string& expected_model,
                               void* mpi_comm,
                               const std::string& expected_physics,
                               const CheckpointIntegration& expected_integration,
                               const CheckpointRestartOptions& options,
                               const std::string& compatible_model) {
  MPI_Comm comm = asComm(mpi_comm);
  // Sanctioned opaque MPI boundary, including the nullptr -> WORLD fallback.
  void* const opaque_comm = core::fromMpiComm(comm);
  int lnx = 0;
  int lny = 0;
  int lnz = 0;
  core::collectiveGuard(opaque_comm, "readCheckpoint preflight", [&] {
    validateIntegration(expected_integration);
    if (fields.empty()) {
      throw std::invalid_argument("readCheckpoint: no fields to fill");
    }
    for (const auto* f : fields) {
      if (!f || f->residency() != FieldResidency::Host) {
        throw std::invalid_argument("destinations must be non-null Host fields");
      }
      // The commit copies staged data into these fields only after every
      // read succeeded; a read-only binding would fail mid-commit, after
      // earlier fields were already overwritten. Refuse it here, before any
      // HDF5 call, so the refusal leaves every destination untouched.
      if (!f->writable()) {
        throw std::invalid_argument(
            "readCheckpoint: destination fields must be writable");
      }
      if (f->extent(0) != fields.front()->extent(0) ||
          f->extent(1) != fields.front()->extent(1) ||
          f->extent(2) != fields.front()->extent(2)) {
        throw std::runtime_error(
            "readCheckpoint: all fields must share one slab shape");
      }
    }
    lnx = fields.front()->extent(0);
    lny = fields.front()->extent(1);
    lnz = fields.front()->extent(2);
    if (grid.local_x0 < 0 || grid.local_y0 < 0 || grid.local_z0 < 0) {
      throw std::runtime_error(
          "readCheckpoint: negative local slab offset");
    }
  });

  const int comm_size = commSize(comm);

  // Every rank must hold the same shared restart metadata before the
  // collective open below: one path, one destination count, one expected
  // identity, one global geometry, one integration configuration and one
  // restart policy. Local slab offsets and extents may differ. The integration
  // and policy keys are agreed even when both rank-local values would be
  // valid: validateRestart only coordinates EXCEPTIONS, and two accepted but
  // different policies (allow_history_reset on one rank only, or a dt the
  // file matches on one rank only) take different restore paths -- one rank
  // entering the collective ABM history re-open while its peer skips it.
  // The ABM history re-open in loadSolverCheckpoint reuses this agreed path.
  if (comm_size > 1) {
    Parameters shared;
    core::collectiveGuard(opaque_comm, "readCheckpoint agreement", [&] {
      shared.set("path", path);
      shared.set("field_count", static_cast<int>(fields.size()));
      shared.set("expected_model", expected_model);
      shared.set("compatible_model", compatible_model);
      shared.set("expected_physics", expected_physics);
      shared.set("nx", grid.global_nx);
      shared.set("ny", grid.global_ny);
      shared.set("nz", grid.global_nz);
      shared.set("lengths", std::vector<double>{grid.lx, grid.ly, grid.lz});
      addIntegrationAgreementKeys(shared, "expected_integration_",
                                  expected_integration);
      shared.set("allow_timestep_change", options.allow_timestep_change);
      shared.set("allow_history_reset", options.allow_history_reset);
      shared.set("allow_unverified_integration",
                 options.allow_unverified_integration);
    });
    try {
      shared.verifyRankAgreement(opaque_comm);
    } catch (const std::invalid_argument& error) {
      throw std::runtime_error(
          "readCheckpoint: ranks disagree on shared restart metadata "
          "(path, field count, model, physics identity, grid, integration "
          "or restart options): " +
          std::string(error.what()));
    }
  }

  // H5Pset_fapl_mpio calls MPI_Comm_dup (collective), so it must run only after
  // every rank has passed the preflight guard above. For a single rank we
  // bypass MPI-IO and use the native POSIX file driver.
  H5Id fapl = makeFileAccessPlist(comm, opaque_comm, comm_size, kH5Prefix);

  H5Id file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, fapl.get()), H5Fclose);
  const std::string open_failure = core::collectiveFailure(
      file.get() >= 0,
      "readCheckpoint: cannot open " + path + " for reading", opaque_comm);
  if (!open_failure.empty()) {
    throw std::runtime_error(open_failure);
  }

  CheckpointInfo info;
  core::collectiveGuard(opaque_comm, "", [&] {
    const int version = readIntAttr(file.get(), "format_version");
    if (version != kFormatVersion && version != kIntegrationMetadataVersion &&
        version != kPhysicsIdentityVersion && version != kLegacyHdf5Version) {
      throw std::runtime_error("readCheckpoint: unsupported format version " +
                               std::to_string(version) + " (this build reads " +
                               std::to_string(kFormatVersion) + ")");
    }
    info.nx = readIntAttr(file.get(), "nx");
    info.ny = readIntAttr(file.get(), "ny");
    info.nz = readIntAttr(file.get(), "nz");
    info.lx = readDoubleAttr(file.get(), "lx");
    info.ly = readDoubleAttr(file.get(), "ly");
    info.lz = readDoubleAttr(file.get(), "lz");
    info.time = readDoubleAttr(file.get(), "time");
    info.model = readStringAttr(file.get(), "model");
    if (version >= kPhysicsIdentityVersion) {
      info.physics_definition =
          readStringAttr(file.get(), "physicsDefinition");
    }
    if (version >= kIntegrationMetadataVersion) {
      info.integration = readIntegration(file.get());
    }
    if (version >= kFormatVersion) {
      info.abm_hist_len = readIntAttr(file.get(), "abm_hist_len");
      info.abm_last_h = readDoubleAttr(file.get(), "abm_last_h");
      if (info.abm_hist_len < 0 ||
          info.abm_hist_len > kSchemaOneMaxAbmOrder - 1) {
        throw std::runtime_error(
            "readCheckpoint: abm_hist_len out of range -- the file is malformed");
      }
      if (!std::isfinite(info.abm_last_h)) {
        throw std::runtime_error(
            "readCheckpoint: non-finite abm_last_h -- the file is malformed");
      }
      if (info.abm_hist_len > 0) {
        const bool valid_abm =
            (info.integration.scheme == "adams_bashforth_moulton");
        const bool valid_imex =
            (info.integration.scheme == "imex_bdf2" && info.abm_hist_len == 2);
        if (!(info.abm_last_h > 0.0) || (!valid_abm && !valid_imex) ||
            info.integration.history != "saved") {
          throw std::runtime_error(
              "readCheckpoint: malformed ABM history metadata");
        }
      } else if ((info.integration.scheme == "adams_bashforth_moulton" ||
                  info.integration.scheme == "imex_bdf2") &&
                 info.integration.history != "omitted_reset_required") {
        throw std::runtime_error(
            "readCheckpoint: malformed empty ABM history metadata");
      }
    }
    info.n_fields = readIntAttr(file.get(), "nFields");

    // ---- metadata validation, before any of it drives a loop (audit F08) ----
    if (info.nx <= 0 || info.ny <= 0 || info.nz <= 0) {
      throw std::runtime_error(
          "readCheckpoint: non-positive global extents in the file (" +
          std::to_string(info.nx) + "x" + std::to_string(info.ny) + "x" +
          std::to_string(info.nz) + ") -- the file is malformed");
    }
    if (!std::isfinite(info.lx) || !std::isfinite(info.ly) ||
        !std::isfinite(info.lz) || !std::isfinite(info.time)) {
      throw std::runtime_error(
          "readCheckpoint: non-finite domain length or time in the file (lx=" +
          std::to_string(info.lx) + ", ly=" + std::to_string(info.ly) +
          ", lz=" + std::to_string(info.lz) +
          ", time=" + std::to_string(info.time) + ") -- the file is malformed");
    }
    if (info.n_fields < 1 || info.n_fields > kMaxFields) {
      throw std::runtime_error("readCheckpoint: field count " +
                               std::to_string(info.n_fields) +
                               " is outside 1.." +
                               std::to_string(kMaxFields) +
                               " -- the file is malformed");
    }
    for (int a = 0; a < info.n_fields; ++a) {
      info.field_names.push_back(readStringAttr(
          file.get(), ("field_name_" + std::to_string(a)).c_str()));
    }

    // ---- validation: refuse a restart that would be silently wrong ---------
    if (info.nx != grid.global_nx || info.ny != grid.global_ny ||
        info.nz != grid.global_nz) {
      throw std::runtime_error(
          "readCheckpoint: grid mismatch (file " + std::to_string(info.nx) +
          "x" + std::to_string(info.ny) + "x" + std::to_string(info.nz) +
          ", solver " + std::to_string(grid.global_nx) + "x" +
          std::to_string(grid.global_ny) + "x" +
          std::to_string(grid.global_nz) + ")");
    }
    checkClose("domain length Lx", info.lx, grid.lx);
    checkClose("domain length Ly", info.ly, grid.ly);
    checkClose("domain length Lz", info.lz, grid.lz);
    if (info.n_fields != static_cast<int>(fields.size())) {
      throw std::runtime_error(
          "readCheckpoint: field-count mismatch (file has " +
          std::to_string(info.n_fields) + ", solver has " +
          std::to_string(fields.size()) + ")");
    }
    if (grid.local_x0 + lnx > grid.global_nx ||
        grid.local_y0 + lny > grid.global_ny ||
        grid.local_z0 + lnz > grid.global_nz) {
      throw std::runtime_error(
          "readCheckpoint: the local slab does not fit the global grid");
    }

    // ---- the model is checked with every dataset still unread --------------
    if (!info.model.empty() && !expected_model.empty() &&
        info.model != expected_model && info.model != compatible_model) {
      throw std::runtime_error("readCheckpoint: '" + path + "' holds model '" +
                               info.model + "' but this solver runs '" +
                               expected_model + "'");
    }
  });

  // Every reader participates in this guard even if only one rank's expected
  // definition differs. Do not let its peers enter a collective dataset read.
  const bool physics_matches = expected_physics.empty() ||
      (!info.physics_definition.empty() &&
       info.physics_definition == expected_physics);
  const std::string physics_error = core::collectiveFailure(
      physics_matches,
      "readCheckpoint: compiled physics mismatch or unavailable identity; "
      "legacy checkpoints cannot verify generated-model coefficients",
      core::fromMpiComm(comm));  // sanctioned opaque MPI boundary
  if (!physics_error.empty()) throw std::runtime_error(physics_error);

  core::collectiveGuard(opaque_comm, "readCheckpoint integration", [&] {
    validateRestart(info, expected_integration, options);
  });

  const bool empty = (lnx <= 0 || lny <= 0 || lnz <= 0);
  const std::size_t slab_cells =
      empty ? 1
            : static_cast<std::size_t>(lnx) * static_cast<std::size_t>(lny) *
                  static_cast<std::size_t>(lnz);
  H5Id mspace;
  H5Id dxpl;
  std::vector<std::vector<double>> staging;
  core::collectiveGuard(opaque_comm, "readCheckpoint", [&] {
    mspace = slabMemorySpace(lnx, lny, lnz);
    dxpl = core::h5::makeDataTransferPlist(
        comm_size, kH5Prefix, "create a transfer list",
        "enable independent parallel transfer", H5FD_MPIO_INDEPENDENT);
    // ---- stage every dataset in buffers WE own, then commit (audit F09) ---
    staging.assign(static_cast<std::size_t>(info.n_fields),
                   std::vector<double>(slab_cells, 0.0));
  });

  double dummy = 0.0;
  for (int a = 0; a < info.n_fields; ++a) {
    const std::string dname = fieldDataset(a);
    H5Id dset(H5Dopen2(file.get(), dname.c_str(), H5P_DEFAULT), H5Oclose);
    const std::string dopen_failure = core::collectiveFailure(
        dset.get() >= 0, "readCheckpoint: missing dataset " + dname,
        opaque_comm);
    if (!dopen_failure.empty()) {
      throw std::runtime_error(dopen_failure);
    }
    H5Id fspace;
    core::collectiveGuard(opaque_comm, "readCheckpoint", [&] {
      fspace = H5Id(
          require(H5Dget_space(dset.get()), "get the dataspace of " + dname),
          H5Sclose);
      validateFieldDatasetSpace(fspace.get(), dname, info.nx, info.ny,
                                   info.nz);
      selectSlab(fspace.get(), grid, lnx, lny, lnz);
    });
    void* buf = empty
                    ? static_cast<void*>(&dummy)
                    : static_cast<void*>(staging[static_cast<std::size_t>(a)]
                                             .data());
    const herr_t read_status =
        H5Dread(dset.get(), H5T_NATIVE_DOUBLE, mspace.get(), fspace.get(),
                dxpl.get(), buf);
    core::collectiveGuard(opaque_comm, "readCheckpoint", [&] {
      dset.close(kH5Prefix, ("close dataset " + dname).c_str());
    });
    const std::string read_failure = core::collectiveFailure(
        read_status >= 0, "checkpoint: HDF5 failed to read dataset " + dname,
        opaque_comm);
    if (!read_failure.empty()) {
      throw std::runtime_error(read_failure);
    }
  }

  core::collectiveGuard(opaque_comm, "readCheckpoint", [&] {
    file.close(kH5Prefix, "close the checkpoint file");
  });

  // Every dataset has been read, so this commit cannot fail halfway through.
  if (!empty) {
    for (std::size_t a = 0; a < fields.size(); ++a) {
      std::memcpy(static_cast<void*>(fields[a]->data()), staging[a].data(),
                  slab_cells * sizeof(double));
    }
  }

  return info;
}

void saveSolverCheckpoint(const StabilizedSemiImplicit& solver,
                            const std::string& path) {
  const std::vector<Field<double>> staging = solver.stageHostState();
  std::vector<NamedField> fields;
  fields.reserve(staging.size());
  for (std::size_t a = 0; a < staging.size(); ++a) {
    fields.push_back({"u" + std::to_string(a), &staging[a]});
  }
  void* const opaque_comm = solver.mpiComm();
  std::string physics;
  core::collectiveGuard(opaque_comm, "checkpoint physics identity", [&] {
    const std::string definition = solver.model().physicsDefinition();
    physics = definition.empty()
                  ? std::string{}
                  : canonicalPhysicsDefinition(definition);
  });
  // HDF5 attributes are global: never let rank-dependent model coefficients
  // produce an apparently verified recovery point with one rank's metadata.
  // Sanctioned opaque communicator boundary; mpi.h stays out of the public API.
  MPI_Comm comm = asComm(opaque_comm);
  core::collectiveGuard(opaque_comm, "checkpoint physics identity", [&] {
    if (physics.size() >
        static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::runtime_error(
          "checkpoint physics identity exceeds MPI count range");
    }
  });
  int length = static_cast<int>(physics.size());
  MPI_Bcast(&length, 1, MPI_INT, 0, comm);
  std::string root_physics;
  core::collectiveGuard(opaque_comm, "checkpoint physics identity buffer",
                         [&] {
                           root_physics = physics;
                           root_physics.resize(static_cast<std::size_t>(length));
                         });
  MPI_Bcast(root_physics.data(), length, MPI_CHAR, 0, comm);
  core::collectiveGuard(opaque_comm, "checkpoint physics identity", [&] {
    if (physics != root_physics) {
      throw std::runtime_error(
          "checkpoint physics identity differs between ranks");
    }
  });
  const CheckpointHistoryPayload history = solver.stageCheckpointHistory();
  writeCheckpointImpl(path, outputGrid(solver.grid()), fields, solver.time(),
                        solver.model().name(), opaque_comm, physics,
                        solver.integrationMetadata(), &history);
}

CheckpointInfo loadSolverCheckpoint(StabilizedSemiImplicit& solver,
                                      const std::string& path,
                                      const CheckpointRestartOptions& options) {
  solver.checkRestartTarget();
  void* const opaque_comm = solver.mpiComm();
  const auto shape = solver.localShape();
  std::vector<Field<double>> staging;
  std::vector<Field<double>*> fields;
  core::collectiveGuard(opaque_comm, "checkpoint read buffers", [&] {
    const int nf = solver.nFields();
    staging.reserve(static_cast<std::size_t>(nf));
    fields.reserve(static_cast<std::size_t>(nf));
    for (int a = 0; a < nf; ++a) {
      staging.emplace_back("restart_host", shape[0], shape[1], shape[2]);
      fields.push_back(&staging.back());
    }
  });
  std::string physics;
  core::collectiveGuard(opaque_comm, "checkpoint physics identity", [&] {
    const std::string definition = solver.model().physicsDefinition();
    physics = definition.empty()
                  ? std::string{}
                  : canonicalPhysicsDefinition(definition);
  });
  const OutputGrid grid = outputGrid(solver.grid());
  CheckpointInfo info = readCheckpoint(
      path, grid, fields, solver.model().name(), opaque_comm, physics,
      solver.integrationMetadata(), options);
  if (!info.history_reset && info.abm_hist_len > 0) {
    const CheckpointHistoryPayload history = readAbmHistoryDatasets(
        path, grid, info, shape[0], shape[1], shape[2], opaque_comm);
    solver.stageCheckpointHistoryRestore(history);
    struct StagedHistoryGuard {
      StabilizedSemiImplicit& target;
      bool dismissed{false};
      explicit StagedHistoryGuard(StabilizedSemiImplicit& s) noexcept
          : target(s) {}
      ~StagedHistoryGuard() {
        if (!dismissed) {
          target.discardStagedCheckpointHistory();
        }
      }
      StagedHistoryGuard(const StagedHistoryGuard&) = delete;
      StagedHistoryGuard& operator=(const StagedHistoryGuard&) = delete;
      void dismiss() noexcept { dismissed = true; }
    } guard(solver);
    solver.restoreHostState(staging, info.time, path, info, options);
    solver.commitStagedCheckpointHistory();
    guard.dismiss();
  } else {
    solver.restoreHostState(staging, info.time, path, info, options);
  }
  return info;
}

}  // namespace alouette
