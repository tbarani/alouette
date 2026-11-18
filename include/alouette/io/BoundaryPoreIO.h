// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryPoreIO.h
 * \brief Checkpoint identity and save/load for the mixed-boundary pore driver.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/io/Checkpoint.h"
#include "alouette/io/Output.h"
#include "alouette/time/BoundaryPoreSolver.h"

#include <string>

namespace alouette {

/**
 * \brief The checkpoint model identity of the mixed-boundary pore path.
 *
 * Distinct from `pore_migration` and the potential-primary prototype. The
 * string also carries a full-precision fingerprint of the grid origins, the
 * step controls and every `PoreMigrationParams` field, so a file written by a
 * different configuration is refused by `read_checkpoint`'s model check
 * before any dataset is read.
 *
 * \param solver The driver whose configuration is fingerprinted.
 * \return The identity string stored as the checkpoint's model attribute.
 */
std::string boundary_pore_checkpoint_identity(
    const time::BoundaryPoreSolver& solver);

/**
 * \brief Save the full mixed-boundary pore state, histories included.
 *
 * Writes the seven fields `phi`, `T`, `psi`, `rho`, `phi_old`, `T_old`,
 * `psi_old` through the atomic parallel-HDF5 checkpoint, with the identity
 * from boundary_pore_checkpoint_identity() as the model attribute and the
 * accepted time. Collective over `mpi_comm`.
 *
 * \param solver   The driver to save.
 * \param path     Destination file, replaced atomically on success.
 * \param mpi_comm Opaque communicator, or nullptr for MPI_COMM_WORLD.
 * \throws std::invalid_argument On bad inputs (see write_checkpoint).
 * \throws std::runtime_error On HDF5/rename failure (see write_checkpoint).
 */
void save_boundary_pore_checkpoint(const time::BoundaryPoreSolver& solver,
                                   const std::string& path, void* mpi_comm);

/**
 * \brief Load a mixed-boundary pore checkpoint into `solver`.
 *
 * Collective and transactional: the identity (grid origins, step controls and
 * model parameters), grid extents, domain lengths, field count and time are
 * validated before mutation, and the state is staged through
 * `BoundaryPoreSolver::restore_state`, so a refused load leaves the solver
 * byte-identical. A checkpoint written on one rank count reads on another.
 * Corrected-FV JointTest6 files that predate explicit Schur settings are
 * accepted only for the original MGS/Jacobi policy and matching controls.
 *
 * \param solver   The driver to restart.
 * \param path     Checkpoint file written by save_boundary_pore_checkpoint.
 * \param mpi_comm Opaque communicator, or nullptr for MPI_COMM_WORLD.
 * \throws std::runtime_error On any mismatch or malformed file.
 */
void load_boundary_pore_checkpoint(time::BoundaryPoreSolver& solver,
                                   const std::string& path, void* mpi_comm);

}  // namespace alouette
