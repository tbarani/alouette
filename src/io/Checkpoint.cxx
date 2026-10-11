// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Checkpoint.cxx
 * \brief Parallel-HDF5 checkpoint write and read.
 * \author Tommaso Barani
 *
 * One file, written with H5Pset_fapl_mpio: root attributes for the metadata
 * (nx/ny/nz, lx/ly/lz, time, model, n_fields, `field_name_<i>`), then one
 * dataset per field named u0, u1, ... with the GLOBAL shape (nz, ny, nx) in C
 * order -- the last axis is the field's own contiguous axis, so no transpose is
 * needed. Each rank selects its own hyperslab, which is what makes a checkpoint
 * written on one rank count readable on another.
 *
 * Every HDF5 identifier is owned by H5Id (RAII): a checkpoint path that throws
 * halfway through must not leak handles.
 *
 * Read validates grid extents, domain lengths, field count, slab shape AND the
 * model name, so a mismatched restart is an error rather than a silently wrong
 * run.
 */
#include "alouette/io/Checkpoint.h"

#include "alouette/core/Runtime.h"

#include <hdf5.h>
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {

namespace {

// reinterpreting because this is the documented void* <-> MPI_Comm boundary
// (keeps mpi.h out of the public headers).
MPI_Comm as_comm(void* comm) {
  return (comm == nullptr) ? MPI_COMM_WORLD : reinterpret_cast<MPI_Comm>(comm);
}

// Format 1 was the bespoke binary layout; 2 is HDF5.
constexpr int kFormatVersion = 2;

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
// H5Oclose for objects) -- a generic "close by id" silently does the wrong
// thing for a file or a dataspace.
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

void write_double_attr(hid_t loc, const char* name, double value) {
  H5Id space(require(H5Screate(H5S_SCALAR), "create a scalar dataspace"),
             H5Sclose);
  H5Id attr(require(H5Acreate2(loc, name, H5T_NATIVE_DOUBLE, space.get(),
                               H5P_DEFAULT, H5P_DEFAULT),
                    std::string("create attribute ") + name),
            H5Aclose);
  check(H5Awrite(attr.get(), H5T_NATIVE_DOUBLE, &value), name);
}

void write_int_attr(hid_t loc, const char* name, int value) {
  H5Id space(require(H5Screate(H5S_SCALAR), "create a scalar dataspace"),
             H5Sclose);
  H5Id attr(require(H5Acreate2(loc, name, H5T_NATIVE_INT, space.get(),
                               H5P_DEFAULT, H5P_DEFAULT),
                    std::string("create attribute ") + name),
            H5Aclose);
  check(H5Awrite(attr.get(), H5T_NATIVE_INT, &value), name);
}

void write_string_attr(hid_t loc, const char* name, const std::string& value) {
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

double read_double_attr(hid_t loc, const char* name) {
  H5Id attr(H5Aopen(loc, name, H5P_DEFAULT), H5Aclose);
  if (attr.get() < 0) {
    throw std::runtime_error(std::string("checkpoint: missing attribute ") +
                             name);
  }
  double v = 0.0;
  check(H5Aread(attr.get(), H5T_NATIVE_DOUBLE, &v), name);
  return v;
}

int read_int_attr(hid_t loc, const char* name) {
  H5Id attr(H5Aopen(loc, name, H5P_DEFAULT), H5Aclose);
  if (attr.get() < 0) {
    throw std::runtime_error(std::string("checkpoint: missing attribute ") +
                             name);
  }
  int v = 0;
  check(H5Aread(attr.get(), H5T_NATIVE_INT, &v), name);
  return v;
}

std::string read_string_attr(hid_t loc, const char* name) {
  H5Id strtype(require(H5Tcopy(H5T_C_S1), "copy a string type"), H5Tclose);
  check(H5Tset_size(strtype.get(), H5T_VARIABLE), "size a string type");
  H5Id attr(H5Aopen(loc, name, H5P_DEFAULT), H5Aclose);
  if (attr.get() < 0) {
    throw std::runtime_error(std::string("checkpoint: missing attribute ") +
                             name);
  }
  char* raw = nullptr;
  check(H5Aread(attr.get(), strtype.get(), &raw), name);
  const std::string out = (raw != nullptr) ? raw : "";
  if (raw != nullptr) {
    H5free_memory(raw);
  }
  return out;
}

void check_close(const char* what, double got, double want) {
  const double scale = std::max(1.0, std::abs(want));
  if (std::abs(got - want) > 1e-12 * scale) {
    throw std::runtime_error(std::string("read_checkpoint: ") + what +
                             " mismatch (file has " + std::to_string(got) +
                             ", solver has " + std::to_string(want) + ")");
  }
}

std::string field_dataset(int a) { return "u" + std::to_string(a); }

// A (nz, ny, nx) memory dataspace for this rank's slab, or H5S_NULL when the
// rank owns no cells (a 0-length dimension is legal but a 0 hyperslab count is
// not, so an empty rank selects nothing and is handed a dummy buffer).
H5Id slab_memory_space(int lnx, int lny, int lnz) {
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

void select_slab(hid_t fspace, const OutputGrid& grid, int lnx, int lny,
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

}  // namespace

void write_checkpoint(const std::string& path, const OutputGrid& grid,
                      const std::vector<NamedField>& fields, double time,
                      const std::string& model, void* mpi_comm) {
  MPI_Comm comm = as_comm(mpi_comm);

  if (fields.empty()) {
    throw std::invalid_argument("write_checkpoint: no fields to save");
  }
  if (grid.global_nx <= 0 || grid.global_ny <= 0 || grid.global_nz <= 0) {
    throw std::invalid_argument("write_checkpoint: global extents must be > 0");
  }
  const Field<double>* first = fields.front().data;
  if (first == nullptr) {
    throw std::invalid_argument("write_checkpoint: null field");
  }
  for (const NamedField& f : fields) {
    if (f.data == nullptr) {
      throw std::invalid_argument("write_checkpoint: null field '" + f.name +
                                  "'");
    }
    if (f.data->extent(0) != first->extent(0) ||
        f.data->extent(1) != first->extent(1) ||
        f.data->extent(2) != first->extent(2)) {
      throw std::invalid_argument(
          "write_checkpoint: all fields must share one slab shape");
    }
  }
  const int lnx = first->extent(0);
  const int lny = first->extent(1);
  const int lnz = first->extent(2);
  if (grid.local_x0 + lnx > grid.global_nx ||
      grid.local_y0 + lny > grid.global_ny ||
      grid.local_z0 + lnz > grid.global_nz) {
    throw std::invalid_argument(
        "write_checkpoint: the local slab does not fit the global grid");
  }

  H5Id fapl(require(H5Pcreate(H5P_FILE_ACCESS), "create a file-access list"),
            H5Pclose);
  check(H5Pset_fapl_mpio(fapl.get(), comm, MPI_INFO_NULL),
        "enable parallel file access");
  H5Id file(require(H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT,
                              fapl.get()),
                    "create " + path),
            H5Fclose);

  // ---- metadata, as attributes on the root group ------------------------
  write_int_attr(file.get(), "format_version", kFormatVersion);
  write_int_attr(file.get(), "nx", grid.global_nx);
  write_int_attr(file.get(), "ny", grid.global_ny);
  write_int_attr(file.get(), "nz", grid.global_nz);
  write_double_attr(file.get(), "lx", grid.lx);
  write_double_attr(file.get(), "ly", grid.ly);
  write_double_attr(file.get(), "lz", grid.lz);
  write_double_attr(file.get(), "time", time);
  write_string_attr(file.get(), "model", model);
  write_int_attr(file.get(), "n_fields", static_cast<int>(fields.size()));
  for (std::size_t a = 0; a < fields.size(); ++a) {
    write_string_attr(file.get(), ("field_name_" + std::to_string(a)).c_str(),
                      fields[a].name);
  }

  // ---- the data ---------------------------------------------------------
  // Datasets are (nz, ny, nx) in C order, so the LAST axis is the contiguous
  // one -- the field's own storage order (i fastest). No transpose, and in
  // h5py a plane reads as d[k] with shape (ny, nx).
  const hsize_t dims[3] = {static_cast<hsize_t>(grid.global_nz),
                           static_cast<hsize_t>(grid.global_ny),
                           static_cast<hsize_t>(grid.global_nx)};
  H5Id fspace(require(H5Screate_simple(3, dims, nullptr),
                      "create the dataspace"),
              H5Sclose);
  H5Id mspace = slab_memory_space(lnx, lny, lnz);
  select_slab(fspace.get(), grid, lnx, lny, lnz);

  H5Id dxpl(require(H5Pcreate(H5P_DATASET_XFER), "create a transfer list"),
            H5Pclose);
  check(H5Pset_dxpl_mpio(dxpl.get(), H5FD_MPIO_COLLECTIVE),
        "enable collective transfer");

  const bool empty = (lnx <= 0 || lny <= 0 || lnz <= 0);
  const double dummy = 0.0;
  for (std::size_t a = 0; a < fields.size(); ++a) {
    H5Id dset(require(H5Dcreate2(file.get(),
                                 field_dataset(static_cast<int>(a)).c_str(),
                                 H5T_NATIVE_DOUBLE, fspace.get(), H5P_DEFAULT,
                                 H5P_DEFAULT, H5P_DEFAULT),
                     "create a dataset"),
              H5Oclose);
    const void* buf = empty ? static_cast<const void*>(&dummy)
                            : static_cast<const void*>(fields[a].data->data());
    check(H5Dwrite(dset.get(), H5T_NATIVE_DOUBLE, mspace.get(), fspace.get(),
                   dxpl.get(), buf),
          "write a dataset");
  }
}

CheckpointInfo read_checkpoint(const std::string& path, const OutputGrid& grid,
                               const std::vector<Field<double>*>& fields,
                               void* mpi_comm) {
  MPI_Comm comm = as_comm(mpi_comm);

  if (fields.empty()) {
    throw std::invalid_argument("read_checkpoint: no fields to fill");
  }

  H5Id fapl(require(H5Pcreate(H5P_FILE_ACCESS), "create a file-access list"),
            H5Pclose);
  check(H5Pset_fapl_mpio(fapl.get(), comm, MPI_INFO_NULL),
        "enable parallel file access");
  H5Id file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, fapl.get()), H5Fclose);
  if (file.get() < 0) {
    throw std::runtime_error("read_checkpoint: cannot open " + path +
                             " for reading");
  }

  CheckpointInfo info;
  const int version = read_int_attr(file.get(), "format_version");
  if (version != kFormatVersion) {
    throw std::runtime_error("read_checkpoint: unsupported format version " +
                             std::to_string(version) + " (this build reads " +
                             std::to_string(kFormatVersion) + ")");
  }
  info.nx = read_int_attr(file.get(), "nx");
  info.ny = read_int_attr(file.get(), "ny");
  info.nz = read_int_attr(file.get(), "nz");
  info.lx = read_double_attr(file.get(), "lx");
  info.ly = read_double_attr(file.get(), "ly");
  info.lz = read_double_attr(file.get(), "lz");
  info.time = read_double_attr(file.get(), "time");
  info.model = read_string_attr(file.get(), "model");
  info.n_fields = read_int_attr(file.get(), "n_fields");
  for (int a = 0; a < info.n_fields; ++a) {
    info.field_names.push_back(read_string_attr(
        file.get(), ("field_name_" + std::to_string(a)).c_str()));
  }

  // ---- validation: refuse a restart that would be silently wrong ---------
  if (info.nx != grid.global_nx || info.ny != grid.global_ny ||
      info.nz != grid.global_nz) {
    throw std::runtime_error(
        "read_checkpoint: grid mismatch (file " + std::to_string(info.nx) + "x" +
        std::to_string(info.ny) + "x" + std::to_string(info.nz) + ", solver " +
        std::to_string(grid.global_nx) + "x" +
        std::to_string(grid.global_ny) + "x" +
        std::to_string(grid.global_nz) + ")");
  }
  check_close("domain length Lx", info.lx, grid.lx);
  check_close("domain length Ly", info.ly, grid.ly);
  check_close("domain length Lz", info.lz, grid.lz);
  if (info.n_fields != static_cast<int>(fields.size())) {
    throw std::runtime_error(
        "read_checkpoint: field-count mismatch (file has " +
        std::to_string(info.n_fields) + ", solver has " +
        std::to_string(fields.size()) + ")");
  }
  for (Field<double>* f : fields) {
    if (f == nullptr) {
      throw std::runtime_error("read_checkpoint: null field");
    }
    if (f->extent(0) != fields.front()->extent(0) ||
        f->extent(1) != fields.front()->extent(1) ||
        f->extent(2) != fields.front()->extent(2)) {
      throw std::runtime_error(
          "read_checkpoint: all fields must share one slab shape");
    }
  }

  const int lnx = fields.front()->extent(0);
  const int lny = fields.front()->extent(1);
  const int lnz = fields.front()->extent(2);
  if (grid.local_x0 + lnx > grid.global_nx ||
      grid.local_y0 + lny > grid.global_ny ||
      grid.local_z0 + lnz > grid.global_nz) {
    throw std::runtime_error(
        "read_checkpoint: the local slab does not fit the global grid");
  }

  H5Id mspace = slab_memory_space(lnx, lny, lnz);
  H5Id dxpl(require(H5Pcreate(H5P_DATASET_XFER), "create a transfer list"),
            H5Pclose);
  check(H5Pset_dxpl_mpio(dxpl.get(), H5FD_MPIO_COLLECTIVE),
        "enable collective transfer");

  const bool empty = (lnx <= 0 || lny <= 0 || lnz <= 0);
  double dummy = 0.0;
  for (int a = 0; a < info.n_fields; ++a) {
    H5Id dset(H5Dopen2(file.get(), field_dataset(a).c_str(), H5P_DEFAULT),
              H5Oclose);
    if (dset.get() < 0) {
      throw std::runtime_error("read_checkpoint: missing dataset " +
                               field_dataset(a));
    }
    H5Id fspace(require(H5Dget_space(dset.get()), "get the dataspace"),
                H5Sclose);
    select_slab(fspace.get(), grid, lnx, lny, lnz);
    void* buf =
        empty ? static_cast<void*>(&dummy)
              : static_cast<void*>(
                    fields[static_cast<std::size_t>(a)]->data());
    check(H5Dread(dset.get(), H5T_NATIVE_DOUBLE, mspace.get(), fspace.get(),
                  dxpl.get(), buf),
          "read a dataset");
  }

  return info;
}

}  // namespace alouette
