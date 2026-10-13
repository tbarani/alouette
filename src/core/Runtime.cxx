// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Runtime.cxx
 * \brief Runtime lifecycle (MPI + Kokkos) and the type-erased 3D kernel
 *        dispatch.
 * \author Tommaso Barani
 *
 * `init`/`finalize` are idempotent and track OWNERSHIP: if a host application
 * already brought MPI up (a pybind11 embedding, a scheduler-launched job) we
 * must not tear it down on the way out. Tearing down someone else's runtime is
 * a hard failure that is very hard to attribute.
 *
 * `detail::run_3d` is the one place that knows about the Kokkos execution
 * space; a rank with an empty slab is a no-op rather than a zero-extent
 * MDRangePolicy.
 */
#include "alouette/core/Runtime.h"

#include <mpi.h>

#include <Kokkos_Core.hpp>

namespace alouette {

namespace detail {

void run_3d(int Nx, int Ny, int Nz, Kernel3D kernel, void* ctx) {
  if (Nx <= 0 || Ny <= 0 || Nz <= 0) {
    return;
  }
  Kokkos::parallel_for(
      "alouette::run_3d",
      Kokkos::MDRangePolicy<Kokkos::DefaultHostExecutionSpace, Kokkos::Rank<3>>(
          {0, 0, 0}, {Nx, Ny, Nz}),
      [kernel, ctx](int i, int j, int k) { kernel(i, j, k, ctx); });
}

}  // namespace detail

namespace {

// Whether THIS library performed the initialisation. If a host application (a
// pybind11 embedding, or a scheduler-launched GPU job) already brought MPI up,
// we must not finalise it on the way out -- tearing down someone else's
// runtime is a hard failure that is very hard to attribute.
bool g_initialized = false;
bool g_owns_mpi = false;
bool g_owns_kokkos = false;

// Set by finalize() when it actually tore down a runtime THIS library owns.
// Kokkos 4.7 refuses re-initialisation ("Kokkos can be initialized at most
// once"), and a second MPI_Init after an MPI_Finalize we performed is equally
// erroneous -- so a later init() refuses with a clear exception instead of
// aborting inside Kokkos. init/finalize is terminal once an OWNED teardown
// happened; when the host owns everything (nothing was torn down), init after
// finalize remains a legal no-op path. (Found by m8.embedding_contract, whose
// cycling case aborted inside Kokkos::initialize.)
bool g_torn_down = false;

}  // namespace

void Runtime::init(int& argc, char**& argv) {
  if (g_initialized) {
    return;  // idempotent: a second init is a no-op, not an MPI error
  }
  if (g_torn_down) {
    throw std::runtime_error(
        "Runtime::init: this process already finalised the runtime this "
        "library owns, and it cannot be re-initialised (Kokkos 4.7 refuses "
        "re-initialisation; MPI_Init after our MPI_Finalize is erroneous). "
        "init/finalize is terminal once the owned runtime was torn down.");
  }
  // MPI first, then Kokkos.
  int mpi_up = 0;
  MPI_Initialized(&mpi_up);
  if (mpi_up == 0) {
    MPI_Init(&argc, &argv);
    g_owns_mpi = true;
  }
  if (!Kokkos::is_initialized()) {
    Kokkos::initialize(argc, argv);
    g_owns_kokkos = true;
  }
  g_initialized = true;
}

void Runtime::init() {
  int argc = 0;
  char** argv = nullptr;
  init(argc, argv);
}

void Runtime::finalize() {
  if (!g_initialized) {
    return;  // idempotent
  }
  // Reverse of init, and only what we own.
  const bool owned_kokkos = g_owns_kokkos;
  const bool owned_mpi = g_owns_mpi;
  if (g_owns_kokkos && Kokkos::is_initialized()) {
    Kokkos::finalize();
  }
  int mpi_done = 0;
  MPI_Finalized(&mpi_done);
  if (g_owns_mpi && mpi_done == 0) {
    MPI_Finalize();
  }
  if (owned_kokkos || owned_mpi) {
    g_torn_down = true;
  }
  g_initialized = false;
  g_owns_mpi = false;
  g_owns_kokkos = false;
}

void* Runtime::mpi_comm() {
  // reinterpreting because this is the documented MPI_Comm <-> void* boundary
  // that keeps mpi.h out of the public headers.
  return reinterpret_cast<void*>(MPI_COMM_WORLD);
}

}  // namespace alouette
