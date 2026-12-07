// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Collective.cxx
 * \brief The F07 collective-safe validation check: the implementation.
 * \author Tommaso Barani
 */
#include "alouette/core/Collective.h"
#include "MpiComm.h"

#include <mpi.h>

#include <climits>
#include <cstddef>
#include <string>

namespace alouette {
namespace core {

std::string collective_failure(bool local_ok, const std::string& message,
                               void* mpi_comm) {
  MPI_Comm comm = to_mpi_comm(mpi_comm);

  // Did ANY rank fail? MPI_MAX doubles as the boolean OR.
  const int failed_local = local_ok ? 0 : 1;
  int failed_any = 0;
  MPI_Allreduce(&failed_local, &failed_any, 1, MPI_INT, MPI_MAX, comm);
  if (failed_any == 0) {
    return std::string();
  }

  // WHERE is the first failure? `INT_MAX` for a passing rank makes the rank-min
  // reduction return the lowest failing rank; at least one rank failed, so the
  // result is a real rank.
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  const int candidate = local_ok ? INT_MAX : rank;
  int first_rank = INT_MAX;
  MPI_Allreduce(&candidate, &first_rank, 1, MPI_INT, MPI_MIN, comm);

  // Broadcast that rank's message: length first, then the characters.
  int length = 0;
  if (!local_ok && rank == first_rank) {
    length = static_cast<int>(message.size());
  }
  MPI_Bcast(&length, 1, MPI_INT, first_rank, comm);
  std::string payload(static_cast<std::size_t>(length), '\0');
  if (rank == first_rank && !message.empty()) {
    payload.assign(message);
  }
  if (length > 0) {
    MPI_Bcast(payload.data(), length, MPI_CHAR, first_rank, comm);
  }

  return "rank " + std::to_string(first_rank) + ": " + payload;
}

}  // namespace core
}  // namespace alouette
