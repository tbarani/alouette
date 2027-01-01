// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file Hdf5Support.h
 * \brief Shared private RAII handle wrapper and attribute/dataspace helpers for HDF5.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Collective.h"

#include <hdf5.h>
#include <mpi.h>

#include <filesystem>
#include <stdexcept>
#include <string>

namespace alouette::core::h5 {

/**
 * \brief Throw a prefixed runtime error describing an HDF5 failure.
 * \param prefix Caller-specific diagnostic prefix (without trailing colon).
 * \param what   Operation description appended after `"HDF5 failed to "`.
 * \throws std::runtime_error Always.
 */
[[noreturn]] inline void fail(const char* prefix, const std::string& what) {
  throw std::runtime_error(std::string(prefix) + ": HDF5 failed to " + what);
}

/**
 * \brief Validate an HDF5 identifier returned by a create/open call.
 * \param id     HDF5 handle to validate.
 * \param prefix Caller-specific diagnostic prefix.
 * \param what   Operation description for error reporting.
 * \return The validated non-negative handle.
 * \throws std::runtime_error If `id < 0`.
 */
inline hid_t require(hid_t id, const char* prefix, const std::string& what) {
  if (id < 0) {
    fail(prefix, what);
  }
  return id;
}

/**
 * \brief Validate an HDF5 status code returned by an API call.
 * \param status HDF5 status return value.
 * \param prefix Caller-specific diagnostic prefix.
 * \param what   Operation description for error reporting.
 * \throws std::runtime_error If `status < 0`.
 */
inline void check(herr_t status, const char* prefix, const std::string& what) {
  if (status < 0) {
    fail(prefix, what);
  }
}

/**
 * \brief Move-only RAII wrapper for an HDF5 handle with an explicit closer.
 *
 * HDF5 requires a distinct close function per handle kind (`H5Fclose`,
 * `H5Sclose`, `H5Pclose`, `H5Aclose`, `H5Tclose`, `H5Oclose`, `H5Gclose`).
 */
class H5Id {
 public:
  /// Construct an empty handle wrapper.
  H5Id() = default;

  /**
   * \brief Adopt an HDF5 handle with its matching closer function.
   * \param id     HDF5 handle (may be negative or `H5P_DEFAULT`).
   * \param closer Matching close callback, or `nullptr` for non-owned handles.
   */
  H5Id(hid_t id, herr_t (*closer)(hid_t)) noexcept : id_(id), closer_(closer) {}

  /// Destructor closing any owned handle without throwing.
  ~H5Id() { close(); }

  H5Id(const H5Id&) = delete;
  H5Id& operator=(const H5Id&) = delete;

  /**
   * \brief Move constructor transferring handle ownership.
   * \param other Source handle wrapper (left empty).
   */
  H5Id(H5Id&& other) noexcept : id_(other.id_), closer_(other.closer_) {
    other.id_ = -1;
    other.closer_ = nullptr;
  }

  /**
   * \brief Move assignment closing any current handle and transferring ownership.
   * \param other Source handle wrapper (left empty).
   * \return Reference to this wrapper.
   */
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

  /**
   * \brief Return the wrapped HDF5 handle.
   * \return Raw `hid_t` handle.
   */
  hid_t get() const noexcept { return id_; }

  /**
   * \brief Close the handle explicitly and throw if the closer reports failure.
   *
   * Releases ownership before invoking the closer so the destructor cannot
   * close the same handle twice if an exception is raised.
   *
   * \param prefix Caller-specific diagnostic prefix.
   * \param what   Operation description for error reporting.
   * \throws std::runtime_error If the closer returns a negative status.
   */
  void close(const char* prefix, const char* what) {
    if (id_ >= 0 && closer_ != nullptr) {
      const hid_t id = id_;
      const auto closer = closer_;
      id_ = -1;
      closer_ = nullptr;
      if (closer(id) < 0) {
        fail(prefix, what);
      }
    }
  }

  /// No-throw close used by the destructor and early-exit paths.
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

/**
 * \brief Create a file-access property list, enabling MPI-IO when `comm_size > 1`.
 * \param comm        MPI communicator handle.
 * \param opaque_comm Opaque communicator pointer for `core::collectiveFailure`.
 * \param comm_size   Number of ranks in `comm`.
 * \param prefix      Optional diagnostic prefix (without trailing colon); when
 *                    null the failure messages carry no caller prefix.
 * \param create_what Operation description for FAPL-creation failures.
 * \param mpio_what   Operation description for MPI-IO setup failures.
 * \return `H5P_DEFAULT` wrapper for serial runs, or an MPI-IO FAPL otherwise.
 * \throws std::runtime_error Collectively if FAPL creation or MPI-IO setup fails.
 */
inline H5Id makeFileAccessPlist(MPI_Comm comm, void* opaque_comm, int comm_size,
                                const char* prefix = nullptr,
                                const char* create_what =
                                    "create file-access property list",
                                const char* mpio_what =
                                    "enable parallel file access") {
  if (comm_size <= 1) {
    return H5Id(H5P_DEFAULT, nullptr);
  }
  std::string head = "HDF5 failed to ";
  if (prefix != nullptr) {
    head = std::string(prefix) + ": HDF5 failed to ";
  }
  H5Id fapl(H5Pcreate(H5P_FILE_ACCESS), H5Pclose);
  const std::string create_failure =
      core::collectiveFailure(fapl.get() >= 0, head + create_what, opaque_comm);
  if (!create_failure.empty()) {
    throw std::runtime_error(create_failure);
  }
  const herr_t rc = H5Pset_fapl_mpio(fapl.get(), comm, MPI_INFO_NULL);
  const std::string mpio_failure =
      core::collectiveFailure(rc >= 0, head + mpio_what, opaque_comm);
  if (!mpio_failure.empty()) {
    throw std::runtime_error(mpio_failure);
  }
  return fapl;
}

/**
 * \brief Create a dataset-transfer property list, enabling MPI-IO transfers
 *        when `comm_size > 1`.
 * \param comm_size   Number of ranks in the communicator.
 * \param prefix      Caller-specific diagnostic prefix (without trailing colon).
 * \param create_what Operation description for transfer-list creation failures.
 * \param mode_what   Operation description for MPI-IO mode setup failures.
 * \param mode        MPI-IO transfer mode set on the list.
 * \return `H5P_DEFAULT` wrapper for serial runs, or an MPI-IO DXPL otherwise.
 * \throws std::runtime_error If transfer-list creation or mode setup fails.
 */
inline H5Id makeDataTransferPlist(int comm_size, const char* prefix,
                                  const char* create_what, const char* mode_what,
                                  H5FD_mpio_xfer_t mode = H5FD_MPIO_COLLECTIVE) {
  if (comm_size <= 1) {
    return H5Id(H5P_DEFAULT, nullptr);
  }
  H5Id dxpl(require(H5Pcreate(H5P_DATASET_XFER), prefix, create_what), H5Pclose);
  check(H5Pset_dxpl_mpio(dxpl.get(), mode), prefix, mode_what);
  return dxpl;
}

/**
 * \brief Human-readable name for an HDF5 dataspace class.
 * \param c HDF5 dataspace class value.
 * \return Static string literal describing `c`.
 */
inline const char* spaceClassName(H5S_class_t c) noexcept {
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

/**
 * \brief Human-readable name for an HDF5 datatype class.
 * \param c HDF5 datatype class value.
 * \return Static string literal describing `c`.
 */
inline const char* typeClassName(H5T_class_t c) noexcept {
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

/**
 * \brief Verify that an opened attribute is a single scalar of the expected class.
 * \param attr      Open HDF5 attribute handle.
 * \param name      Attribute name for diagnostics.
 * \param want      Expected HDF5 type class.
 * \param want_name Human-readable expected type name for diagnostics.
 * \param prefix    Caller-specific diagnostic prefix.
 * \throws std::runtime_error If the dataspace is not single-element or type mismatches.
 */
inline void requireScalarAttr(hid_t attr, const char* name, H5T_class_t want,
                              const char* want_name, const char* prefix) {
  H5Id space(require(H5Aget_space(attr), prefix,
                     std::string("get the dataspace of attribute ") + name),
             H5Sclose);
  const H5S_class_t sc = H5Sget_simple_extent_type(space.get());
  const int ndims = H5Sget_simple_extent_ndims(space.get());
  const hssize_t npoints = H5Sget_simple_extent_npoints(space.get());
  const bool one_element = (sc == H5S_SCALAR && npoints == 1) ||
                           (sc == H5S_SIMPLE && ndims == 1 && npoints == 1);
  if (!one_element) {
    throw std::runtime_error(
        std::string(prefix) + ": attribute '" + name +
        "' is not a single scalar (dataspace class " + spaceClassName(sc) +
        ", rank " + std::to_string(ndims) + ", " + std::to_string(npoints) +
        " elements) -- the file is malformed");
  }
  H5Id type(require(H5Aget_type(attr), prefix,
                    std::string("get the type of attribute ") + name),
            H5Tclose);
  const H5T_class_t tc = H5Tget_class(type.get());
  if (tc != want) {
    throw std::runtime_error(
        std::string(prefix) + ": attribute '" + name + "' has type class " +
        typeClassName(tc) + " (expected " + want_name +
        ") -- the file is malformed");
  }
}

/**
 * \brief Write a scalar integer attribute.
 * \param loc    Target HDF5 file, group, or dataset handle.
 * \param name   Attribute name.
 * \param value  Integer value to write.
 * \param prefix Caller-specific diagnostic prefix.
 * \throws std::runtime_error If any HDF5 call fails.
 */
inline void writeIntAttr(hid_t loc, const char* name, int value,
                         const char* prefix) {
  H5Id space(require(H5Screate(H5S_SCALAR), prefix, "create a scalar dataspace"),
             H5Sclose);
  H5Id attr(require(H5Acreate2(loc, name, H5T_NATIVE_INT, space.get(),
                               H5P_DEFAULT, H5P_DEFAULT),
                    prefix, std::string("create attribute ") + name),
            H5Aclose);
  check(H5Awrite(attr.get(), H5T_NATIVE_INT, &value), prefix, name);
}

/**
 * \brief Write a scalar double attribute.
 * \param loc    Target HDF5 file, group, or dataset handle.
 * \param name   Attribute name.
 * \param value  Double value to write.
 * \param prefix Caller-specific diagnostic prefix.
 * \throws std::runtime_error If any HDF5 call fails.
 */
inline void writeDoubleAttr(hid_t loc, const char* name, double value,
                            const char* prefix) {
  H5Id space(require(H5Screate(H5S_SCALAR), prefix, "create a scalar dataspace"),
             H5Sclose);
  H5Id attr(require(H5Acreate2(loc, name, H5T_NATIVE_DOUBLE, space.get(),
                               H5P_DEFAULT, H5P_DEFAULT),
                    prefix, std::string("create attribute ") + name),
            H5Aclose);
  check(H5Awrite(attr.get(), H5T_NATIVE_DOUBLE, &value), prefix, name);
}

/**
 * \brief Write a variable-length scalar string attribute.
 * \param loc    Target HDF5 file, group, or dataset handle.
 * \param name   Attribute name.
 * \param value  String value to write.
 * \param prefix Caller-specific diagnostic prefix.
 * \throws std::runtime_error If any HDF5 call fails.
 */
inline void writeStringAttr(hid_t loc, const char* name,
                            const std::string& value, const char* prefix) {
  H5Id strtype(require(H5Tcopy(H5T_C_S1), prefix, "copy a string type"),
               H5Tclose);
  check(H5Tset_size(strtype.get(), H5T_VARIABLE), prefix, "size a string type");
  H5Id space(require(H5Screate(H5S_SCALAR), prefix, "create a scalar dataspace"),
             H5Sclose);
  H5Id attr(require(H5Acreate2(loc, name, strtype.get(), space.get(),
                               H5P_DEFAULT, H5P_DEFAULT),
                    prefix, std::string("create attribute ") + name),
            H5Aclose);
  const char* p = value.c_str();
  check(H5Awrite(attr.get(), strtype.get(), &p), prefix, name);
}

/**
 * \brief Read and validate a scalar integer attribute.
 * \param loc    Source HDF5 file, group, or dataset handle.
 * \param name   Attribute name.
 * \param prefix Caller-specific diagnostic prefix.
 * \return The attribute value.
 * \throws std::runtime_error If the attribute is missing, malformed, or unreadable.
 */
inline int readIntAttr(hid_t loc, const char* name, const char* prefix) {
  H5Id attr(H5Aopen(loc, name, H5P_DEFAULT), H5Aclose);
  if (attr.get() < 0) {
    throw std::runtime_error(std::string(prefix) + ": missing attribute " +
                             name);
  }
  requireScalarAttr(attr.get(), name, H5T_INTEGER, "integer", prefix);
  int v = 0;
  check(H5Aread(attr.get(), H5T_NATIVE_INT, &v), prefix, name);
  return v;
}

/**
 * \brief Read and validate a scalar double attribute.
 * \param loc    Source HDF5 file, group, or dataset handle.
 * \param name   Attribute name.
 * \param prefix Caller-specific diagnostic prefix.
 * \return The attribute value.
 * \throws std::runtime_error If the attribute is missing, malformed, or unreadable.
 */
inline double readDoubleAttr(hid_t loc, const char* name, const char* prefix) {
  H5Id attr(H5Aopen(loc, name, H5P_DEFAULT), H5Aclose);
  if (attr.get() < 0) {
    throw std::runtime_error(std::string(prefix) + ": missing attribute " +
                             name);
  }
  requireScalarAttr(attr.get(), name, H5T_FLOAT, "float", prefix);
  double v = 0.0;
  check(H5Aread(attr.get(), H5T_NATIVE_DOUBLE, &v), prefix, name);
  return v;
}

/**
 * \brief Read and validate a variable-length scalar string attribute.
 * \param loc    Source HDF5 file, group, or dataset handle.
 * \param name   Attribute name.
 * \param prefix Caller-specific diagnostic prefix.
 * \return The attribute value as a `std::string`.
 * \throws std::runtime_error If the attribute is missing, malformed, or unreadable.
 */
inline std::string readStringAttr(hid_t loc, const char* name,
                                  const char* prefix) {
  H5Id strtype(require(H5Tcopy(H5T_C_S1), prefix, "copy a string type"),
               H5Tclose);
  check(H5Tset_size(strtype.get(), H5T_VARIABLE), prefix, "size a string type");
  H5Id attr(H5Aopen(loc, name, H5P_DEFAULT), H5Aclose);
  if (attr.get() < 0) {
    throw std::runtime_error(std::string(prefix) + ": missing attribute " +
                             name);
  }
  requireScalarAttr(attr.get(), name, H5T_STRING, "string", prefix);
  char* raw = nullptr;
  check(H5Aread(attr.get(), strtype.get(), &raw), prefix, name);
  const std::string out = (raw != nullptr) ? raw : "";
  if (raw != nullptr) {
    H5free_memory(raw);
  }
  return out;
}

/**
 * \brief Create a 3-D memory dataspace `(lnz, lny, lnx)`, or `H5S_NULL` if empty.
 * \param lnx    Local x extent.
 * \param lny    Local y extent.
 * \param lnz    Local z extent.
 * \param prefix Caller-specific diagnostic prefix.
 * \return Owning `H5Id` wrapping the created dataspace.
 * \throws std::runtime_error If dataspace creation fails.
 */
inline H5Id slabMemorySpace(int lnx, int lny, int lnz, const char* prefix) {
  if (lnx <= 0 || lny <= 0 || lnz <= 0) {
    return H5Id(require(H5Screate(H5S_NULL), prefix, "create a null dataspace"),
                H5Sclose);
  }
  const hsize_t mdims[3] = {static_cast<hsize_t>(lnz),
                            static_cast<hsize_t>(lny),
                            static_cast<hsize_t>(lnx)};
  return H5Id(require(H5Screate_simple(3, mdims, nullptr), prefix,
                      "create the memory dataspace"),
              H5Sclose);
}

/**
 * \brief Report whether a local 3-D slab is contiguous inside global `(nz, ny, nx)` storage.
 * \param global_nx Global x extent.
 * \param global_ny Global y extent.
 * \param lnx       Local x extent.
 * \param lny       Local y extent.
 * \param lnz       Local z extent.
 * \return True when the local slab forms a single contiguous run (or is empty).
 */
inline bool isContiguousSlab3d(int global_nx, int global_ny, int lnx, int lny,
                               int lnz) noexcept {
  if (lnx <= 0 || lny <= 0 || lnz <= 0) {
    return true;
  }
  if (lnz == 1 && lny == 1) {
    return true;
  }
  if (lnz == 1 && lnx == global_nx) {
    return true;
  }
  return lnx == global_nx && lny == global_ny;
}

/**
 * \brief Select a local 3-D hyperslab (or empty selection) in a file dataspace.
 * \param fspace     Open HDF5 file dataspace handle.
 * \param ox0        Local slab origin along x.
 * \param oy0        Local slab origin along y.
 * \param oz0        Local slab origin along z.
 * \param lnx        Local x extent.
 * \param lny        Local y extent.
 * \param lnz        Local z extent.
 * \param prefix     Caller-specific diagnostic prefix.
 * \param empty_what Operation description when selecting an empty slab.
 * \param slab_what  Operation description when selecting a non-empty slab.
 * \throws std::runtime_error If selection fails.
 */
inline void selectSlab3d(hid_t fspace, int ox0, int oy0, int oz0, int lnx,
                         int lny, int lnz, const char* prefix,
                         const char* empty_what = "select nothing",
                         const char* slab_what = "select the slab") {
  if (lnx <= 0 || lny <= 0 || lnz <= 0) {
    check(H5Sselect_none(fspace), prefix, empty_what);
    return;
  }
  const hsize_t start[3] = {static_cast<hsize_t>(oz0),
                            static_cast<hsize_t>(oy0),
                            static_cast<hsize_t>(ox0)};
  const hsize_t count[3] = {static_cast<hsize_t>(lnz),
                            static_cast<hsize_t>(lny),
                            static_cast<hsize_t>(lnx)};
  check(H5Sselect_hyperslab(fspace, H5S_SELECT_SET, start, nullptr, count,
                            nullptr),
        prefix, slab_what);
}

/**
 * \brief Create a dataset-creation property list with fill-value writes disabled.
 * \param prefix Caller-specific diagnostic prefix.
 * \return Owning `H5Id` wrapping the created dataset-creation property list.
 * \throws std::runtime_error If list creation or fill-time configuration fails.
 */
inline H5Id makeNoFillDatasetCreatePlist(const char* prefix) {
  H5Id dcpl(require(H5Pcreate(H5P_DATASET_CREATE), prefix,
                    "create a dataset-creation list"),
            H5Pclose);
  check(H5Pset_fill_time(dcpl.get(), H5D_FILL_TIME_NEVER), prefix,
        "disable dataset fill-value initialization");
  return dcpl;
}

/**
 * \brief Synchronize ranks, rename a closed sibling temporary file on rank 0,
 *        and coordinate any failure across the communicator.
 * \param comm        MPI communicator handle.
 * \param opaque_comm Opaque communicator pointer for `core::collectiveFailure`.
 * \param comm_size   Number of ranks in `comm`.
 * \param tmp_path    Closed temporary file path.
 * \param final_path  Destination file path.
 * \param caller      Caller name prefix for error messages.
 * \throws std::runtime_error Collectively if renaming fails on rank 0.
 */
inline void collectiveRenameTempFile(MPI_Comm comm, void* opaque_comm,
                                     int comm_size,
                                     const std::string& tmp_path,
                                     const std::string& final_path,
                                     const char* caller) {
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
      std::filesystem::rename(tmp_path, final_path, ec);
      if (ec) {
        renamed = false;
        rename_error = std::string(caller) + ": cannot rename " + tmp_path +
                       " to " + final_path + ": " + ec.message();
      }
    }
  } catch (const std::exception& error) {
    renamed = false;
    rename_error = std::string(caller) + ": rename failed: " + error.what();
  }
  const std::string rename_failure =
      core::collectiveFailure(renamed, rename_error, opaque_comm);
  if (!rename_failure.empty()) {
    throw std::runtime_error(rename_failure);
  }
}

/**
 * \brief Validate that a dataset dataspace is a 3-D simple array `(nz, ny, nx)`.
 * \param fspace Open HDF5 file dataspace handle.
 * \param name   Dataset name for diagnostics.
 * \param nx     Expected x extent.
 * \param ny     Expected y extent.
 * \param nz     Expected z extent.
 * \param prefix Caller-specific diagnostic prefix.
 * \param from_header Whether the expected shape comes from a checkpoint header.
 * \throws std::runtime_error If rank, class, or dimensions do not match.
 */
inline void validateDatasetSpace3d(hid_t fspace, const std::string& name,
                                   int nx, int ny, int nz, const char* prefix,
                                   bool from_header = false) {
  if (H5Sget_simple_extent_type(fspace) != H5S_SIMPLE ||
      H5Sget_simple_extent_ndims(fspace) != 3) {
    throw std::runtime_error(std::string(prefix) + ": dataset " + name +
                             " is not a 3-D (nz, ny, nx) array -- the file is "
                             "malformed");
  }
  hsize_t dims[3] = {0, 0, 0};
  check(H5Sget_simple_extent_dims(fspace, dims, nullptr), prefix,
        "get the dimensions of dataset " + name);
  if (dims[0] != static_cast<hsize_t>(nz) ||
      dims[1] != static_cast<hsize_t>(ny) ||
      dims[2] != static_cast<hsize_t>(nx)) {
    throw std::runtime_error(
        std::string(prefix) + ": dataset " + name + " has shape (" +
        std::to_string(dims[0]) + ", " + std::to_string(dims[1]) + ", " +
        std::to_string(dims[2]) +
        (from_header ? ") but the header says (" : "), expected (") +
        std::to_string(nz) + ", " + std::to_string(ny) + ", " +
        std::to_string(nx) + (from_header ? ") -- the file is malformed" : ")"));
  }
}

}  // namespace alouette::core::h5
