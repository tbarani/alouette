// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file Checkpoint.h
 * \brief Checkpoint: exact, restartable solver state on disk.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Field.h"
#include "alouette/io/Output.h"  // OutputGrid
#include "alouette/io/vti.h"     // NamedField
#include "alouette/time/IntegrationMetadata.h"

#include <string>
#include <vector>

namespace alouette {

class StabilizedSemiImplicit;

/// Backward-compatible alias for IntegrationMetadata.
using CheckpointIntegration = IntegrationMetadata;

/** \brief Explicit restart permissions; none bypass physical identity checks. */
struct CheckpointRestartOptions {
  bool allow_timestep_change{false};  ///< Keep caller dt/substeps when they differ.
  bool allow_history_reset{false};  ///< Acknowledge ABM history is not restored.
  bool allow_unverified_integration{false};  ///< Explicitly accept missing legacy metadata.
};

/**
 * \brief The metadata a checkpoint carries, as read back from its header.
 *
 * Returned by `readCheckpoint`, so a caller can see what the file holds and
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
  std::string physics_definition;  ///< Canonical compiled physics, empty if unavailable.
  CheckpointIntegration integration;  ///< Stored numerical configuration.
  bool timestep_changed{false};  ///< Known stored dt/substeps differ from caller values.
  bool history_reset{false};  ///< Caller must reset omitted multistep history.
  bool integration_unverified{false};  ///< No stored integration metadata to compare.
  int abm_hist_len{0};  ///< Number of saved ABM history slots in the file (0 when absent).
  double abm_last_h{-1.0};  ///< Substep size shared by saved ABM history slots (-1 when absent).
};

/**
 * \brief Write a checkpoint of `fields` (this rank's local slabs) to `path`.
 *
 * COLLECTIVE over `mpi_comm` (pass Runtime::mpiComm(); nullptr means
 * MPI_COMM_WORLD): every rank must call it, including ranks that own no cells.
 *
 * The write is ATOMIC at `path` (A09 of the 2026-11-09 audit): the file is
 * created at `path + ".tmp"`, every handle is closed with a refusing close,
 * and only after a barrier does rank 0 rename the temporary over `path`. An
 * interrupted save therefore leaves the previous checkpoint intact, and a
 * close or rename failure is refused on every rank.
 *
 * `grid` describes the decomposition -- use outputGrid(solver.grid()), never
 * a grid you built yourself (the integrator works on a copy).
 *
 * \param path     Destination file, replaced atomically on success.
 * \param grid     The decomposition to record; see the note above.
 * \param fields   This rank's Host local slabs: at least one, all one shape.
 *                 All ranks must agree on field names and order, path, global
 *                 geometry, time, model, physics and integration metadata.
 * \param time     Simulation time to store alongside the state.
 * \param model    Model name recorded in the header and checked on restart.
 * \param mpi_comm Opaque communicator, or nullptr for MPI_COMM_WORLD.
 * \param physics_definition Canonical definition; empty explicitly marks unverified physics.
 * \param integration Numerical configuration, or version zero when unavailable.
 * \throws std::invalid_argument If `fields` is empty, a global extent is not
 *         positive, a field pointer is null, the fields do not share one slab
 *         shape, or the local slab does not fit the global grid.
 * \throws std::runtime_error If HDF5 fails (file, attribute or dataset), a
 *         handle close fails, or the final rename fails. The close and rename
 *         refusals are coordinated: every rank throws the first failing
 *         rank's message.
 */
void writeCheckpoint(const std::string& path, const OutputGrid& grid,
                      const std::vector<NamedField>& fields, double time,
                      const std::string& model, void* mpi_comm,
                      const std::string& physics_definition = {},
                      const CheckpointIntegration& integration = {});

/**
 * \brief Read a checkpoint into this rank's local Host slabs.
 *
 * For a CUDA solver, use its restart API to stage and commit the restored data
 * rather than passing device fields directly to this low-level reader.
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
 * \param grid           The solver's decomposition, from outputGrid(solver.grid()).
 * \param fields         Writable Host destinations, all one local shape.
 *                       Ranks must agree on count, path, global geometry,
 *                       expected identities, integration and restart policy
 *                       before file open. Refusal leaves all fields intact.
 * \param expected_model Model name this solver runs; a non-empty stored name
 *                       that differs is refused BEFORE any dataset is read.
 *                       An empty entry (either side) skips the check, so a
 *                       file that predates the recorded name is accepted.
 * \param mpi_comm       Opaque communicator, or nullptr for MPI_COMM_WORLD.
 * \param expected_physics Canonical compiled definition. When non-empty, missing
 *                       or different identity is refused before any field mutation.
 *                       Empty opts out (for low-level consumers/handwritten models).
 * \param expected_integration Caller numerical configuration; version zero opts out.
 * \param options Explicit permissions for timestep changes, omitted history and
 *                missing legacy numerical metadata. Scheme/filter mismatches never pass.
 * \param compatible_model Optional exact historical model identity accepted as an
 *                         alias of `expected_model` (or empty for no alias); kept as
 *                         the LAST parameter so a six-argument call still binds to
 *                         `expected_physics`, never silently to the alias.
 * \return The metadata the file carried: extents, domain lengths, time, model
 *         name, field names and numerical settings, plus accepted-change flags.
 * \throws std::invalid_argument If `fields` is empty.
 * \throws std::runtime_error If the file cannot be opened, its format version
 *         is unsupported, the file's metadata or a dataset is malformed, the
 *         model name differs, the grid / domain lengths / field count do not
 *         match the solver, a field pointer is null, the slabs are
 *         inconsistent, a dataset is missing, or HDF5 fails while reading.
 */
CheckpointInfo readCheckpoint(const std::string& path, const OutputGrid& grid,
                               const std::vector<Field<double>*>& fields,
                               const std::string& expected_model,
                               void* mpi_comm,
                               const std::string& expected_physics = {},
                               const CheckpointIntegration& expected_integration = {},
                               const CheckpointRestartOptions& options = {},
                               const std::string& compatible_model = {});

/**
 * \brief Collectively save a solver's full state and provenance to `path`.
 * \param solver Solver whose live fields, clock and metadata are checkpointed.
 * \param path   Destination HDF5 file, replaced atomically on success.
 * \throws std::runtime_error If ranks disagree on physics identity or HDF5 fails.
 */
void saveSolverCheckpoint(const StabilizedSemiImplicit& solver,
                            const std::string& path);

/**
 * \brief Collectively restore a solver's state and provenance from `path`.
 * \param solver  Solver to validate, read into and update transactionally.
 * \param path    HDF5 checkpoint file written by saveCheckpoint / saveSolverCheckpoint.
 * \param options Explicit permissions for changed dt/substeps, omitted history,
 *                or legacy unverified integration metadata.
 * \return Stored metadata and flags for accepted numerical changes.
 * \throws std::runtime_error On validation, HDF5 read or CUDA payload failure.
 */
CheckpointInfo loadSolverCheckpoint(
    StabilizedSemiImplicit& solver, const std::string& path,
    const CheckpointRestartOptions& options = {});

}  // namespace alouette
