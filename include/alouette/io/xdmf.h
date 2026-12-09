// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file xdmf.h
 * \brief Parallel HDF5 snapshot writer and XDMF 3.0 temporal collector.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/io/vti.h"

#include <cstddef>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace alouette {

struct OutputGrid;

/**
 * \brief Collectively write one multi-field snapshot into a parallel HDF5 file.
 *
 * Datasets are written as `/<name>` with shape `(nz, ny, nx)` in C order
 * (`Float64`), using `H5Pset_fapl_mpio` and `H5FD_MPIO_COLLECTIVE`. The file
 * is created at `path + ".tmp"`, closed collectively, and atomically renamed
 * to `path` by rank 0.
 *
 * \param path     Destination `.h5` file path.
 * \param grid     Global grid extents and this rank's local slab origin.
 * \param mpi_comm Opaque communicator (see `Runtime::mpi_comm`), or nullptr.
 * \param fields   Host-resident local slabs sharing one shape.
 * \throws std::invalid_argument If `fields` is empty, a field pointer is null,
 *         a field name is empty or duplicated, residency is not Host, extents
 *         differ, global extents are non-positive, or the slab leaves the grid.
 * \throws std::runtime_error If HDF5 creation, write, close, or rename fails.
 */
void write_hdf5_snapshot(const std::string& path, const OutputGrid& grid,
                         void* mpi_comm,
                         const std::vector<NamedField>& fields);

/**
 * \brief Incremental rank-0 writer for an XDMF 3.0 temporal collection (.xmf).
 *
 * Keeps the XML document valid at every instant by writing the closing tags,
 * flushing, and seeking back before them so each subsequent `append()`
 * overwrites the footer. Always uses `TopologyType="3DCoRectMesh"` with
 * `(Nz, Ny, Nx)` axis order (even for 2D `Nz == 1`, where `Dimensions` is
 * `1 Ny Nx`, `Origin` is `0 Oy Ox`, and `DxDyDz` is `1 dy dx`).
 */
class XdmfWriter {
 public:
  /**
   * \brief Open or resume an XDMF 3.0 collector at `path`.
   *
   * \param path         Destination `.xmf` file.
   * \param grid         Global grid extents, origin, and spacing.
   * \param append       When true and `path` exists, preserve earlier entries.
   * \param restart_time Optional cutoff time: when finite and `append` is
   *                     true, entries with `time >= restart_time` are dropped.
   * \throws std::invalid_argument If global grid extents or lengths are
   *         non-positive.
   * \throws std::runtime_error If the file cannot be opened or an existing
   *         collector cannot be parsed.
   */
  XdmfWriter(const std::string& path, const OutputGrid& grid,
             bool append = false,
             double restart_time = std::numeric_limits<double>::quiet_NaN());

  /// Destroy the writer and close the file (see close()).
  ~XdmfWriter();

  /// Move constructor.
  XdmfWriter(XdmfWriter&&) = default;
  /**
   * \brief Move assignment.
   * \return `*this`.
   */
  XdmfWriter& operator=(XdmfWriter&&) = default;
  /// Non-copyable (owns an open file stream).
  XdmfWriter(const XdmfWriter&) = delete;
  /// Non-copyable (owns an open file stream).
  XdmfWriter& operator=(const XdmfWriter&) = delete;

  /**
   * \brief Append one temporal grid frame referencing `h5_file`.
   *
   * \param time        Simulation time recorded in `<Time Value="..."/>`.
   * \param h5_file     Path or basename of the HDF5 snapshot file.
   * \param field_names Dataset names inside the HDF5 snapshot file.
   * \throws std::invalid_argument If `h5_file` or `field_names` is empty, or
   *         a field name is empty.
   * \throws std::runtime_error If writing fails.
   */
  void append(double time, const std::string& h5_file,
              const std::vector<std::string>& field_names);

  /// Flush and close the collector stream. Idempotent.
  void close();

  /**
   * \brief Number of temporal grid entries recorded in the collector.
   * \return Entry count (retained + appended).
   */
  std::size_t entry_count() const noexcept { return count_; }

  /**
   * \brief Next frame index inferred from retained/appended HDF5 filenames.
   * \return Zero-based frame index for the next snapshot.
   */
  int next_frame_index() const noexcept { return next_frame_; }

 private:
  std::ofstream out_;     ///< Open collector stream.
  int nx_{0};             ///< Global extent along x.
  int ny_{0};             ///< Global extent along y.
  int nz_{1};             ///< Global extent along z.
  double ox_{0.0};        ///< Physical origin along x.
  double oy_{0.0};        ///< Physical origin along y.
  double oz_{0.0};        ///< Physical origin along z (0.0 when nz == 1).
  double dx_{1.0};        ///< Spacing along x.
  double dy_{1.0};        ///< Spacing along y.
  double dz_{1.0};        ///< Spacing along z (1.0 when nz == 1).
  std::size_t count_{0};  ///< Entries recorded so far.
  int next_frame_{0};     ///< Next frame index inferred from entries.

  /// Write closing tags, flush, and seek back over the footer.
  void write_footer();
};

}  // namespace alouette
