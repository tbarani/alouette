// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PoreMigrationInternal.h
 * \brief Internal collective cell-loop guard shared across PoreMigration
 *        translation units.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"

#include <atomic>
#include <exception>
#include <stdexcept>
#include <string>

namespace alouette::detail {

/**
 * \brief Run a cell loop whose body may refuse, and turn a refusal into a
 *        uniform, collective exception across ranks.
 *
 * The pointwise kernel can refuse a cell (a non-finite state or a non-positive
 * temperature). A refusal on one rank only would unwind that rank while its
 * peers walk into the next collective. The refusal is caught inside the cell
 * loop, counted atomically, and reduced through `core::collective_failure`
 * before the next collective so every rank throws the same message.
 *
 * \tparam Body Callable taking an `Index3D`.
 * \param nx Local extent along the first axis.
 * \param ny Local extent along the second axis.
 * \param nz Local extent along the third axis.
 * \param what Description of the loop operation for the refusal message.
 * \param mpi_comm Communicator over which refusals are reduced.
 * \param body Cell body invoked with each `Index3D`.
 * \throws std::runtime_error If any rank's loop refused a cell.
 */
template <typename Body>
void guarded_cells(int nx, int ny, int nz, const char* what, void* mpi_comm,
                   Body&& body) {
  std::atomic<int> failures{0};
  Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
    try {
      body(ijk);
    } catch (const std::exception&) {
      failures.fetch_add(1, std::memory_order_relaxed);
    }
  });
  const std::string refusal = core::collective_failure(
      failures.load(std::memory_order_relaxed) == 0,
      std::string("pore-migration: a cell was refused by the pointwise "
                  "kernel (") +
          what + ")",
      mpi_comm);
  if (!refusal.empty()) {
    throw std::runtime_error(refusal);
  }
}

}  // namespace alouette::detail
