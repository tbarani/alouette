// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file Checkpoint.cxx
 * \brief Parallel-HDF5 checkpoint write and read.
 * \author Tommaso Barani
 */
#include "alouette/io/Checkpoint.h"

#include "alouette/core/Collective.h"
#include "../core/MpiComm.h"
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

void fail(const std::string& what) {
  throw std::runtime_error("checkpoint: HDF5 failed to " + what);
}

// HDF5 reports failure as a negative id.
hid_t require(hid_t id, const std::string& what) {
  if (id < 0) {
    fail(what);
  }
  return id;
}

// Every HDF5 call that returns a status goes through this.
void check(herr_t status, const std::string& what) {
  if (status < 0) {
    fail(what);
  }
}

// RAII for an HDF5 handle. The closer is supplied explicitly because HDF5 needs
// a different one per kind (H5Fclose for files, H5Sclose for dataspaces,
// H5Pclose for property lists, H5Aclose for attributes, H5Tclose for types,
// H5Oclose for objects): a generic "close by id" silently does the wrong thing
// for a file or a dataspace.
class H5Id {
 public:
  H5Id() = default;
  H5Id(hid_t id, herr_t (*closer)(hid_t)) : id_(id), closer_(closer) {}
  ~H5Id() { close(); }
  H5Id(const H5Id&) = delete;
  H5Id& operator=(const H5Id&) = delete;
  H5Id(H5Id&& o) noexcept : id_(o.id_), closer_(o.closer_) {
    o.id_ = -1;
    o.closer_ = nullptr;
  }
  H5Id& operator=(H5Id&& o) noexcept {
    if (this != &o) {
      close();
      id_ = o.id_;
      closer_ = o.closer_;
      o.id_ = -1;
      o.closer_ = nullptr;
    }
    return *this;
  }
  hid_t get() const { return id_; }

  /**
   * \brief Close the handle explicitly and refuse a FAILED close.
   *
   * A dataset or file close can fail while flushing (A09 of the 2026-11-09
   * audit). The no-argument close used by the destructor cannot throw, so
   * callers that must know about a failure call this one: the id is released
   * BEFORE the closer runs, so the destructor cannot close it twice after a
   * refusal.
   *
   * \param what The operation, for the refusal message.
   * \throws std::runtime_error If the closer reports failure.
   */
  void close(const char* what) {
    if (id_ >= 0 && closer_ != nullptr) {
      const hid_t id = id_;
      const auto closer = closer_;
      id_ = -1;
      closer_ = nullptr;
      if (closer(id) < 0) {
        fail(what);
      }
    }
  }

  /// The no-throw backstop for early-exit paths.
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

int commSize(MPI_Comm comm) {
  int size = 1;
  MPI_Comm_size(comm, &size);
  return size;
}

bool isContiguousSlab(const OutputGrid& grid, int lnx, int lny, int lnz) {
  if (lnx <= 0 || lny <= 0 || lnz <= 0) {
    return true;
  }
  if (lnz == 1 && lny == 1) {
    return true;
  }
  if (lnz == 1 && lnx == grid.global_nx) {
    return true;
  }
  return lnx == grid.global_nx && lny == grid.global_ny;
}

H5Id makeFileAccessPlist(MPI_Comm comm, void* opaque_comm, int comm_size) {
  if (comm_size <= 1) {
    return H5Id(H5P_DEFAULT, nullptr);
  }
  H5Id fapl(H5Pcreate(H5P_FILE_ACCESS), H5Pclose);
  const std::string create_failure = core::collectiveFailure(
      fapl.get() >= 0, "HDF5 failed to create file-access property list",
      opaque_comm);
  if (!create_failure.empty()) {
    throw std::runtime_error(create_failure);
  }
  const herr_t rc = H5Pset_fapl_mpio(fapl.get(), comm, MPI_INFO_NULL);
  const std::string mpio_failure = core::collectiveFailure(
      rc >= 0, "HDF5 failed to enable parallel file access", opaque_comm);
  if (!mpio_failure.empty()) {
    throw std::runtime_error(mpio_failure);
  }
  return fapl;
}

// ---- malformed-file validation (audit F08) --------------------------------
//
// H5Aread() writes the WHOLE attribute into a caller-provided scalar, so the
// attribute's dataspace, element count and type class must be verified FIRST:
// a file with `nz` stored as three integers otherwise writes 12 bytes into a
// 4-byte int, and a variable-length string read into an int would write a
// pointer into it. A malformed file is refused with a named error before any
// such read -- never a partial one.

const char* spaceClassName(H5S_class_t c) {
  switch (c) {
    case H5S_SCALAR:
      return "scalar";
    case H5S_SIMPLE:
      return "simple";
    case H5S_NULL:
      return "null";
    default:
      return "unknown";
  }
}

const char* typeClassName(H5T_class_t c) {
  switch (c) {
    case H5T_INTEGER:
      return "integer";
    case H5T_FLOAT:
      return "float";
    case H5T_STRING:
      return "string";
    case H5T_NO_CLASS:
      return "none";
    default:
      return "other";
  }
}

// Require a single-element attribute of the given type class. HDF5's own
// scalar form (rank 0) and a rank-1/1-element simple dataspace both qualify;
// anything else is a malformed file.
void requireScalarAttr(hid_t attr, const char* name, H5T_class_t want,
                         const char* want_name) {
  H5Id space(require(H5Aget_space(attr),
                     std::string("get the dataspace of attribute ") + name),
             H5Sclose);
  const H5S_class_t sc = H5Sget_simple_extent_type(space.get());
  const int ndims = H5Sget_simple_extent_ndims(space.get());
  const hssize_t npoints = H5Sget_simple_extent_npoints(space.get());
  const bool one_element = (sc == H5S_SCALAR && npoints == 1) ||
                           (sc == H5S_SIMPLE && ndims == 1 && npoints == 1);
  if (!one_element) {
    throw std::runtime_error(
        std::string("checkpoint: attribute '") + name +
        "' is not a single scalar (dataspace class " + spaceClassName(sc) +
        ", rank " + std::to_string(ndims) + ", " + std::to_string(npoints) +
        " elements) -- the file is malformed");
  }
  H5Id type(require(H5Aget_type(attr),
                    std::string("get the type of attribute ") + name),
            H5Tclose);
  const H5T_class_t tc = H5Tget_class(type.get());
  if (tc != want) {
    throw std::runtime_error(
        std::string("checkpoint: attribute '") + name + "' has type class " +
        typeClassName(tc) + " (expected " + want_name +
        ") -- the file is malformed");
  }
}

void writeDoubleAttr(hid_t loc, const char* name, double value) {
  H5Id space(require(H5Screate(H5S_SCALAR), "create a scalar dataspace"),
             H5Sclose);
  H5Id attr(require(H5Acreate2(loc, name, H5T_NATIVE_DOUBLE, space.get(),
                               H5P_DEFAULT, H5P_DEFAULT),
                    std::string("create attribute ") + name),
            H5Aclose);
  check(H5Awrite(attr.get(), H5T_NATIVE_DOUBLE, &value), name);
}

void writeIntAttr(hid_t loc, const char* name, int value) {
  H5Id space(require(H5Screate(H5S_SCALAR), "create a scalar dataspace"),
             H5Sclose);
  H5Id attr(require(H5Acreate2(loc, name, H5T_NATIVE_INT, space.get(),
                               H5P_DEFAULT, H5P_DEFAULT),
                    std::string("create attribute ") + name),
            H5Aclose);
  check(H5Awrite(attr.get(), H5T_NATIVE_INT, &value), name);
}

void writeStringAttr(hid_t loc, const char* name, const std::string& value) {
  H5Id strtype(require(H5Tcopy(H5T_C_S1), "copy a string type"), H5Tclose);
  check(H5Tset_size(strtype.get(), H5T_VARIABLE), "size a string type");
  H5Id space(require(H5Screate(H5S_SCALAR), "create a scalar dataspace"),
             H5Sclose);
  H5Id attr(require(H5Acreate2(loc, name, strtype.get(), space.get(),
                               H5P_DEFAULT, H5P_DEFAULT),
                    std::string("create attribute ") + name),
            H5Aclose);
  const char* p = value.c_str();
  check(H5Awrite(attr.get(), strtype.get(), &p), name);
}

double readDoubleAttr(hid_t loc, const char* name) {
  H5Id attr(H5Aopen(loc, name, H5P_DEFAULT), H5Aclose);
  if (attr.get() < 0) {
    throw std::runtime_error(std::string("checkpoint: missing attribute ") +
                             name);
  }
  requireScalarAttr(attr.get(), name, H5T_FLOAT, "float");
  double v = 0.0;
  check(H5Aread(attr.get(), H5T_NATIVE_DOUBLE, &v), name);
  return v;
}

int readIntAttr(hid_t loc, const char* name) {
  H5Id attr(H5Aopen(loc, name, H5P_DEFAULT), H5Aclose);
  if (attr.get() < 0) {
    throw std::runtime_error(std::string("checkpoint: missing attribute ") +
                             name);
  }
  requireScalarAttr(attr.get(), name, H5T_INTEGER, "integer");
  int v = 0;
  check(H5Aread(attr.get(), H5T_NATIVE_INT, &v), name);
  return v;
}

std::string readStringAttr(hid_t loc, const char* name) {
  H5Id strtype(require(H5Tcopy(H5T_C_S1), "copy a string type"), H5Tclose);
  check(H5Tset_size(strtype.get(), H5T_VARIABLE), "size a string type");
  H5Id attr(H5Aopen(loc, name, H5P_DEFAULT), H5Aclose);
  if (attr.get() < 0) {
    throw std::runtime_error(std::string("checkpoint: missing attribute ") +
                             name);
  }
  requireScalarAttr(attr.get(), name, H5T_STRING, "string");
  char* raw = nullptr;
  check(H5Aread(attr.get(), strtype.get(), &raw), name);
  const std::string out = (raw != nullptr) ? raw : "";
  if (raw != nullptr) {
    H5free_memory(raw);
  }
  return out;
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
  if (H5Sget_simple_extent_type(fspace) != H5S_SIMPLE ||
      H5Sget_simple_extent_ndims(fspace) != 3) {
    throw std::runtime_error("readCheckpoint: dataset " + name +
                             " is not a 3-D (nz, ny, nx) array -- the file is "
                             "malformed");
  }
  hsize_t dims[3] = {0, 0, 0};
  check(H5Sget_simple_extent_dims(fspace, dims, nullptr),
        "get the dimensions of dataset " + name);
  if (dims[0] != static_cast<hsize_t>(nz) ||
      dims[1] != static_cast<hsize_t>(ny) ||
      dims[2] != static_cast<hsize_t>(nx)) {
    throw std::runtime_error(
        "readCheckpoint: dataset " + name + " has shape (" +
        std::to_string(dims[0]) + ", " + std::to_string(dims[1]) + ", " +
        std::to_string(dims[2]) + ") but the header says (" +
        std::to_string(nz) + ", " + std::to_string(ny) + ", " +
        std::to_string(nx) + ") -- the file is malformed");
  }
}

// A (nz, ny, nx) memory dataspace for this rank's slab, or H5S_NULL when the
// rank owns no cells (a 0-length dimension is legal but a 0 hyperslab count is
// not, so an empty rank selects nothing and is handed a dummy buffer).
H5Id slabMemorySpace(int lnx, int lny, int lnz) {
  if (lnx <= 0 || lny <= 0 || lnz <= 0) {
    return H5Id(require(H5Screate(H5S_NULL), "create a null dataspace"),
                H5Sclose);
  }
  const hsize_t mdims[3] = {static_cast<hsize_t>(lnz),
                            static_cast<hsize_t>(lny),
                            static_cast<hsize_t>(lnx)};
  return H5Id(require(H5Screate_simple(3, mdims, nullptr),
                      "create the memory dataspace"),
              H5Sclose);
}

void selectSlab(hid_t fspace, const OutputGrid& grid, int lnx, int lny,
                 int lnz) {
  if (lnx <= 0 || lny <= 0 || lnz <= 0) {
    check(H5Sselect_none(fspace), "select nothing");
    return;
  }
  const hsize_t start[3] = {static_cast<hsize_t>(grid.local_z0),
                            static_cast<hsize_t>(grid.local_y0),
                            static_cast<hsize_t>(grid.local_x0)};
  const hsize_t count[3] = {static_cast<hsize_t>(lnz),
                            static_cast<hsize_t>(lny),
                            static_cast<hsize_t>(lnx)};
  check(H5Sselect_hyperslab(fspace, H5S_SELECT_SET, start, nullptr, count,
                            nullptr),
        "select the slab");
}

void validateIntegration(const CheckpointIntegration& data) {
  if (data.version == 0) return;
  if (data.version != kIntegrationVersion) {
    throw std::runtime_error("checkpoint: unsupported integration metadata version");
  }
  if (!(data.dt > 0.0) || !std::isfinite(data.dt) || data.substeps < 1) {
    throw std::runtime_error("checkpoint: invalid integration dt/substeps");
  }
  if (data.filter != "legacy_two_thirds_v1" && data.filter != "none") {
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
  } else {
    throw std::runtime_error("checkpoint: unsupported integration scheme");
  }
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
    if (stored.scheme != expected.scheme || stored.filter != expected.filter ||
        stored.predictor_order != expected.predictor_order ||
        stored.corrector_order != expected.corrector_order ||
        stored.corrector_steps != expected.corrector_steps ||
        (!abm && stored.history != expected.history)) {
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
  int lnx = 0;
  int lny = 0;
  int lnz = 0;
  const bool has_history = (history != nullptr && history->hist_len > 0);
  CheckpointIntegration effective_integration = integration;
  core::collectiveGuard(opaque_comm, "writeCheckpoint preflight", [&] {
    validateIntegration(effective_integration);
    if (fields.empty()) {
      throw std::invalid_argument("writeCheckpoint: no fields to save");
    }
    if (grid.global_nx <= 0 || grid.global_ny <= 0 || grid.global_nz <= 0) {
      throw std::invalid_argument(
          "writeCheckpoint: global extents must be > 0");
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
      if (effective_integration.scheme == "adams_bashforth_moulton") {
        effective_integration.history = "saved";
      }
    } else if (effective_integration.scheme == "adams_bashforth_moulton") {
      effective_integration.history = "omitted_reset_required";
    }
  });

  const int comm_size = commSize(comm);
  int all_contiguous = isContiguousSlab(grid, lnx, lny, lnz) ? 1 : 0;
  if (comm_size > 1) {
    int local_contiguous = all_contiguous;
    MPI_Allreduce(&local_contiguous, &all_contiguous, 1, MPI_INT, MPI_LAND,
                  comm);
  }

  // H5Pset_fapl_mpio calls MPI_Comm_dup (collective), so it must run only after
  // every rank has passed the preflight guard above. For a single rank we
  // bypass MPI-IO and use the native POSIX file driver.
  H5Id fapl = makeFileAccessPlist(comm, opaque_comm, comm_size);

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

    dcpl = H5Id(
        require(H5Pcreate(H5P_DATASET_CREATE),
                "create a dataset-creation list"),
        H5Pclose);
    check(H5Pset_fill_time(dcpl.get(), H5D_FILL_TIME_NEVER),
          "disable dataset fill-value initialization");

    if (comm_size <= 1) {
      dxpl = H5Id(H5P_DEFAULT, nullptr);
    } else {
      dxpl = H5Id(
          require(H5Pcreate(H5P_DATASET_XFER), "create a transfer list"),
          H5Pclose);
      check(H5Pset_dxpl_mpio(dxpl.get(), all_contiguous
                                             ? H5FD_MPIO_INDEPENDENT
                                             : H5FD_MPIO_COLLECTIVE),
            "configure parallel transfer mode");
    }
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
                           [&] { dset.close(close_what.c_str()); });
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
                         [&] { file.close("close the checkpoint file"); });

  if (comm_size > 1) {
    MPI_Barrier(comm);
  }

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
        rename_error = "writeCheckpoint: cannot rename " + tmp + " to " +
                       path + ": " + ec.message();
      }
    }
  } catch (const std::exception& error) {
    renamed = false;
    rename_error =
        std::string("writeCheckpoint: the rename failed: ") + error.what();
  }
  const std::string rename_failure =
      core::collectiveFailure(renamed, rename_error, opaque_comm);
  if (!rename_failure.empty()) {
    throw std::runtime_error(rename_failure);
  }
}

CheckpointHistoryPayload readAbmHistoryDatasets(
    const std::string& path, const OutputGrid& grid, const CheckpointInfo& info,
    int lnx, int lny, int lnz, void* mpi_comm) {
  MPI_Comm comm = asComm(mpi_comm);
  void* const opaque_comm = core::fromMpiComm(comm);
  const int comm_size = commSize(comm);

  H5Id fapl = makeFileAccessPlist(comm, opaque_comm, comm_size);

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
    if (comm_size <= 1) {
      dxpl = H5Id(H5P_DEFAULT, nullptr);
    } else {
      dxpl = H5Id(
          require(H5Pcreate(H5P_DATASET_XFER), "create a transfer list"),
          H5Pclose);
      check(H5Pset_dxpl_mpio(dxpl.get(), H5FD_MPIO_INDEPENDENT),
            "enable independent parallel transfer");
    }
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
        dset.close(("close dataset " + dname).c_str());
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
    file.close("close the checkpoint file");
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

  // H5Pset_fapl_mpio calls MPI_Comm_dup (collective), so it must run only after
  // every rank has passed the preflight guard above. For a single rank we
  // bypass MPI-IO and use the native POSIX file driver.
  H5Id fapl = makeFileAccessPlist(comm, opaque_comm, comm_size);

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
        if (!(info.abm_last_h > 0.0) ||
            info.integration.scheme != "adams_bashforth_moulton" ||
            info.integration.history != "saved") {
          throw std::runtime_error(
              "readCheckpoint: malformed ABM history metadata");
        }
      } else if (info.integration.scheme == "adams_bashforth_moulton" &&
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
    if (comm_size <= 1) {
      dxpl = H5Id(H5P_DEFAULT, nullptr);
    } else {
      dxpl = H5Id(
          require(H5Pcreate(H5P_DATASET_XFER), "create a transfer list"),
          H5Pclose);
      check(H5Pset_dxpl_mpio(dxpl.get(), H5FD_MPIO_INDEPENDENT),
            "enable independent parallel transfer");
    }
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
      dset.close(("close dataset " + dname).c_str());
    });
    const std::string read_failure = core::collectiveFailure(
        read_status >= 0, "checkpoint: HDF5 failed to read dataset " + dname,
        opaque_comm);
    if (!read_failure.empty()) {
      throw std::runtime_error(read_failure);
    }
  }

  core::collectiveGuard(opaque_comm, "readCheckpoint", [&] {
    file.close("close the checkpoint file");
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
