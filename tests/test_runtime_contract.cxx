// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_runtime_contract.cxx
 * \brief Runtime::init / finalize must be idempotent, and must not tear down a
 *         runtime it does not own.
 * \author Tommaso Barani
 *
 * Why this exists. Both functions used to call MPI_Init / Kokkos::initialize
 * (and their finalizers) unconditionally. A second init is an MPI error, and --
 * worse -- a library that finalises MPI it did not initialise breaks the host
 * application. Both situations are normal for the intended deployments: a
 * pybind11 embedding (M8) and a scheduler-launched, possibly GPU-aware job
 * routinely have MPI up before our code runs.
 */
#include "alouette/core/Runtime.h"

#include <mpi.h>

#include <cstdio>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
  std::printf("  %-62s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}
}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  // Simulate a host process that already has MPI up before alouette is loaded.
  // MPI_Init is called FIRST, so Runtime::init must notice and not re-init.
  MPI_Init(&argc, &argv);

  std::printf("Runtime init/finalize contract\n");

  alouette::Runtime::init(argc, argv);  // must detect the existing MPI
  alouette::Runtime::init(argc, argv);  // must be a no-op

  // The communicator must still be usable after the repeated init.
  void* comm = alouette::Runtime::mpi_comm();
  int rank = -1;
  const int rc = MPI_Comm_rank(reinterpret_cast<MPI_Comm>(comm), &rank);
  check(rc == MPI_SUCCESS && rank >= 0,
        "communicator usable after a repeated Runtime::init");

  alouette::Runtime::finalize();
  alouette::Runtime::finalize();  // must be a no-op

  int mpi_done = 0;
  MPI_Finalized(&mpi_done);
  check(mpi_done == 0,
        "MPI still up after Runtime::finalize (we did not own it)");

  // The host application tears its own MPI down.
  MPI_Finalize();

  if (failures == 0) {
    std::printf("PASS: Runtime::init/finalize are idempotent and respect "
                "pre-existing MPI\n");
  }
  return failures == 0 ? 0 : 1;
}
