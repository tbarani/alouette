// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Checkpoint.h
 * \brief Checkpoint: exact, restartable solver state on disk.
 * \author Tommaso Barani
 *
 * WHAT THIS IS FOR. A long phase-field run has to survive a wall-clock limit
 * or a crash, and a restart has to continue the *same* trajectory, not a
 * similar one. So the checkpoint stores the physical state (every field, plus
 * the clock) in a canonical, decomposition-independent layout, and it is
 * written/read collectively by all ranks.
 *
 * CANONICAL LAYOUT. The payload is the GLOBAL field in row-major order
 * (i fastest, then j, then k), field by field:
 *
 *   [field 0 global][field 1 global]...
 *
 * Each rank owns a contiguous box of that array -- a y-pencil in 2D and a
 * z-pencil in 3D are both contiguous runs of rows/planes -- so a rank writes
 * exactly its own block with one MPI-IO call at a computed byte offset. That
 * is what makes the file readable on a DIFFERENT number of ranks: the file
 * records the global grid, and whoever reads it computes their own offsets.
 *
 * FORMAT. A single HDF5 file written with PARALLEL HDF5 (H5Pset_fapl_mpio), so
 * every rank writes its own hyperslab of one shared dataset:
 *
 *   * root attributes: format_version, nx/ny/nz, lx/ly/lz, time, model,
 *     n_fields, `field_name_<i>`;
 *   * one dataset per field, named u0, u1, ..., each with the GLOBAL shape
 *     (nz, ny, nx) in C order -- the last axis is the contiguous one, which is
 *     the field's own storage order, so there is no transpose and in h5py a
 *     plane reads as d[k] with shape (ny, nx);
 *   * each rank selects the hyperslab of the global dataspace that it owns.
 *
 * Because the file records the GLOBAL grid and each reader computes its own
 * hyperslab, a checkpoint written on one number of ranks is readable on any
 * other -- the property the bespoke per-rank dumps would have lost. The format
 * is also inspectable with h5dump/h5py.
 *
 * SCOPE / LIMITATION. This stores the *physical* state. A multistep
 * integrator's extrapolation history is a numerical artifact, not state, and
 * is deliberately not stored: see AdamsBashforthMoulton::load_checkpoint.
 */
#pragma once

#include "alouette/core/Field.h"
#include "alouette/io/Output.h"  // OutputGrid
#include "alouette/io/vti.h"     // NamedField

#include <string>
#include <vector>

namespace alouette {

/**
 * \brief The metadata a checkpoint carries, as read back from its header.
 *
 * Returned by `read_checkpoint`, so a caller can see what the file holds and
 * compare it against the running solver before trusting the restart.
 */
struct CheckpointInfo {
  int nx{0};    ///< Global extent along the fast axis.
  int ny{0};    ///< Global extent along the middle axis.
  int nz{1};    ///< Global extent along the slow axis (1 for a 2D problem).
  double lx{0.0};  ///< Domain length along x.
  double ly{0.0};  ///< Domain length along y.
  double lz{1.0};  ///< Domain length along z.
  int n_fields{0};  ///< Number of fields stored in the file.
  double time{0.0};  ///< Simulation time recorded with the checkpoint.
  std::string model;  ///< model name, for mismatch detection on restart
  std::vector<std::string> field_names;  ///< names, in storage order (u0, u1, ...)
};

/**
 * \brief Write a checkpoint of `fields` (this rank's local slabs) to `path`.
 *
 * COLLECTIVE over `mpi_comm` (pass Runtime::mpi_comm(); nullptr means
 * MPI_COMM_WORLD): every rank must call it, including ranks that own no cells.
 *
 * `grid` describes the decomposition -- use output_grid(solver.grid()), never
 * a grid you built yourself (the integrator works on a copy).
 *
 * \param path     Destination file, created or truncated.
 * \param grid     The decomposition to record; see the note above.
 * \param fields   This rank's local slabs: at least one, all one shape.
 * \param time     Simulation time to store alongside the state.
 * \param model    Model name recorded in the header and checked on restart.
 * \param mpi_comm Opaque communicator, or nullptr for MPI_COMM_WORLD.
 * \throws std::invalid_argument If `fields` is empty, a global extent is not
 *         positive, a field pointer is null, the fields do not share one slab
 *         shape, or the local slab does not fit the global grid.
 * \throws std::runtime_error If HDF5 fails (file, attribute or dataset).
 */
void write_checkpoint(const std::string& path, const OutputGrid& grid,
                      const std::vector<NamedField>& fields, double time,
                      const std::string& model, void* mpi_comm);

/**
 * \brief Read a checkpoint into `fields`, which must already be this rank's
 *        local slabs (i.e. the solver's own fields).
 *
 * COLLECTIVE: every rank must call it. Because the file records the GLOBAL
 * grid and each reader selects its own hyperslab, a checkpoint written on one
 * number of ranks can be read on any other.
 *
 * TRANSACTIONAL: the metadata -- including the model name -- is validated
 * before any dataset is read, and every dataset is staged in buffers this
 * function owns and copied over `fields` only after all reads succeeded. A
 * refused restart therefore leaves `fields` untouched.
 *
 * MALFORMED FILES: attributes are checked for a single-element dataspace and a
 * compatible type class before every H5Aread, `n_fields` is bounded, each
 * dataset is independently required to be a 3-D (nz, ny, nx) array, and
 * non-positive extents or non-finite domain lengths / time are refused.
 *
 * The global extents and domain lengths must match `grid`, and the field count
 * must match; anything else is a std::runtime_error rather than a silently
 * wrong restart.
 *
 * \param path           File to read.
 * \param grid           The solver's decomposition, from output_grid(solver.grid()).
 * \param fields         This rank's local fields to fill, all one shape.
 * \param expected_model Model name this solver runs; a non-empty stored name
 *                       that differs is refused BEFORE any dataset is read.
 *                       An empty entry (either side) skips the check, so a
 *                       file that predates the recorded name is accepted.
 * \param mpi_comm       Opaque communicator, or nullptr for MPI_COMM_WORLD.
 * \return The metadata the file carried: extents, domain lengths, time, model
 *         name and field names.
 * \throws std::invalid_argument If `fields` is empty.
 * \throws std::runtime_error If the file cannot be opened, its format version
 *         is unsupported, the file's metadata or a dataset is malformed, the
 *         model name differs, the grid / domain lengths / field count do not
 *         match the solver, a field pointer is null, the slabs are
 *         inconsistent, a dataset is missing, or HDF5 fails while reading.
 */
CheckpointInfo read_checkpoint(const std::string& path, const OutputGrid& grid,
                               const std::vector<Field<double>*>& fields,
                               const std::string& expected_model,
                               void* mpi_comm);

}  // namespace alouette
