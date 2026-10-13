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
 *
 * The no-arg overload -- M8's embedding case: a Python process has no argc/argv
 * to forward -- is gated here too, and it needs a process of its own. MPI
 * allows exactly ONE init per process: OpenMPI 4.1.8 aborts (it does not
 * error-return) on a second MPI_Init and on an MPI_Init after MPI_Finalize,
 * both measured. So "alouette brings MPI up itself" cannot share this process
 * with the host-owned scenario, whose first act is MPI_Init. The driver
 * therefore re-executes itself with a `noarg` argument and runs that scenario
 * on a genuinely clean child process -- the worker/driver split
 * tests/test_checkpoint.cxx established -- then continues with the host-owned
 * scenario here.
 */
#include "alouette/core/Runtime.h"

#include <mpi.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
  std::printf("  %-62s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

/**
 * \brief Whether `Runtime::mpi_comm()` still names a usable communicator.
 *
 * The probe goes through a `MPI_Comm_dup`, so it neither depends on nor
 * perturbs MPI_COMM_WORLD's own state.
 *
 * \return true if the communicator can be duplicated, queried and freed.
 */
bool comm_usable() {
  MPI_Comm comm = MPI_COMM_NULL;
  int rc = MPI_Comm_dup(reinterpret_cast<MPI_Comm>(alouette::Runtime::mpi_comm()),
                        &comm);
  int rank = -1;
  if (rc == MPI_SUCCESS) {
    rc = MPI_Comm_rank(comm, &rank);
  }
  if (rc == MPI_SUCCESS) {
    rc = MPI_Comm_free(&comm);
  }
  return rc == MPI_SUCCESS && rank >= 0;
}

/**
 * \brief The no-arg scenario, run by `main` on a clean child process.
 *
 * Reached when this program re-executes itself with the `noarg` argument: a
 * process in which MPI is NOT initialised, which is the M8 embedding case and
 * the one state the driver cannot provide (its first act is MPI_Init).
 *
 * The order is load-bearing: the ownership check calls `Runtime::finalize`,
 * which tears MPI down, so nothing MPI-touching may follow it.
 *
 * \param argc The child's argument count, forwarded to the argc/argv form.
 * \param argv The child's argument vector, forwarded likewise.
 * \return 0 if every check passed, non-zero otherwise.
 */
int noarg_scenario(int argc, char** argv) {
  std::printf("no-arg Runtime::init() contract (clean child process)\n");

  int mpi_up = 0;
  MPI_Initialized(&mpi_up);
  check(mpi_up == 0, "child process starts with MPI down (precondition)");

  // The no-arg overload must bring MPI up on its own here.
  alouette::Runtime::init();
  check(comm_usable(),
        "no-arg Runtime::init() brings MPI up on a clean process");

  // A repeat must be a no-op. OpenMPI aborts the process on a genuine second
  // MPI_Init, so a guard that failed to short-circuit would kill the test
  // rather than merely fail this check; the state check pins what is
  // observable either way.
  alouette::Runtime::init();
  int mpi_done = 0;
  MPI_Initialized(&mpi_up);
  MPI_Finalized(&mpi_done);
  check(mpi_up != 0 && mpi_done == 0,
        "no-arg Runtime::init() is a no-op when MPI is already up");

  // The argc/argv form after the no-arg form: also a no-op. The finalize
  // check below then shows that the ownership claimed by the first (no-arg)
  // call survived it -- the two forms share one state.
  alouette::Runtime::init(argc, argv);
  MPI_Finalized(&mpi_done);
  check(mpi_done == 0 && comm_usable(),
        "no-arg and argc/argv forms are interchangeable");

  // This process brought MPI up, so finalize must take it down.
  alouette::Runtime::finalize();
  MPI_Finalized(&mpi_done);
  check(mpi_done != 0, "no-arg Runtime::init() ownership tracking works");

  if (failures == 0) {
    std::printf("PASS: no-arg Runtime::init() brings MPI up, is idempotent, "
                "and owns what it brought up\n");
  }
  return failures == 0 ? 0 : 1;
}
}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  // The no-arg scenario needs a clean process (see the file header): MPI
  // permits a single init per process and OpenMPI aborts on a second one, so
  // it cannot live here, where MPI_Init is called first. Re-execute ourselves
  // with the `noarg` argument -- the tests/test_checkpoint.cxx worker/driver
  // pattern -- and aggregate the child's exit status.
  if (argc > 1 && std::strcmp(argv[1], "noarg") == 0) {
    return noarg_scenario(argc, argv);
  }
  const std::string self = argv[0];
  const std::string child_cmd = "\"" + self + "\" noarg";
  const int noarg_status = std::system(child_cmd.c_str());

  // Simulate a host process that already has MPI up before alouette is loaded.
  // MPI_Init is called FIRST, so Runtime::init must notice and not re-init.
  MPI_Init(&argc, &argv);

  std::printf("Runtime init/finalize contract\n");

  check(noarg_status == 0,
        "no-arg Runtime::init() scenario (clean child process)");

  alouette::Runtime::init(argc, argv);  // must detect the existing MPI
  alouette::Runtime::init(argc, argv);  // must be a no-op

  // The no-arg form after the argc/argv form -- the other direction of the
  // interchangeability claim. It must be a no-op too, and it must not claim
  // ownership of the host's MPI (the finalize checks below pin that half).
  {
    alouette::Runtime::init();
    int mpi_done = 0;
    MPI_Finalized(&mpi_done);
    check(mpi_done == 0 && comm_usable(),
          "no-arg Runtime::init() after the argc/argv form is a no-op");
  }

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

  // A re-init after an OWNED teardown must REFUSE with a clear exception.
  // In this test the library owned Kokkos (MPI was up first), so the
  // finalize() above tore down an owned runtime. Kokkos 4.7 cannot be
  // re-initialised ("Kokkos can be initialized at most once"), so without
  // this guard the failure mode would be an abort inside Kokkos -- found
  // by m8.embedding_contract's cycling case.
  {
    bool refused = false;
    std::string what;
    try {
      alouette::Runtime::init(argc, argv);
    } catch (const std::exception& e) {
      refused = true;
      what = e.what();
    }
    check(refused,
          "Runtime::init after an OWNED finalize() refuses (no Kokkos abort)");
    check(what.find("terminal") != std::string::npos,
          "the refusal explains: init/finalize is terminal");
  }

  // The host application tears its own MPI down.
  MPI_Finalize();

  if (failures == 0) {
    std::printf("PASS: Runtime::init/finalize are idempotent and respect "
                "pre-existing MPI\n");
  }
  return failures == 0 ? 0 : 1;
}
