// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file FieldStateH5Internal.h
 * \brief Internal HDF5 FieldState persistence hooks supporting ABM history.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/problems/PostProcessing.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <string>

namespace alouette::detail {

/**
 * \brief Write a `FieldState` v2 HDF5 checkpoint with optional ABM history slots.
 *
 * \param path            Destination HDF5 file path.
 * \param state           Field state to persist.
 * \param t               Current simulation time (must be finite).
 * \param dt              Current time-step size (must be finite).
 * \param metrics         Optional metrics serialized into `metrics_json`.
 * \param abm_history     Optional Host-staged ABM history payload, or null.
 * \param abm_hist_fields Number of solver fields stored per history slot (0 when absent).
 * \param mpi_comm        Opaque MPI communicator, or null for `MPI_COMM_WORLD`.
 */
void saveFieldStateH5WithHistory(const std::string& path,
                                 const FieldState& state, double t, double dt,
                                 const Parameters& metrics,
                                 const CheckpointHistoryPayload* abm_history,
                                 int abm_hist_fields, void* mpi_comm);

/**
 * \brief Transactionally load a `FieldState` v1/v2 checkpoint and optional ABM history.
 *
 * \param path            Source HDF5 file path.
 * \param state           Target field state to populate after full validation.
 * \param abm_history_out Optional output payload receiving validated ABM history slots.
 * \param mpi_comm        Opaque MPI communicator, or null for `MPI_COMM_WORLD`.
 * \return Recovered checkpoint metadata and saved metrics.
 */
FieldStateCheckpointInfo loadFieldStateH5WithHistory(
    const std::string& path, FieldState& state,
    CheckpointHistoryPayload* abm_history_out, void* mpi_comm);

}  // namespace alouette::detail
