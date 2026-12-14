// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Runtime.h
 * \brief Runtime: the single, backend-agnostic entry point for process initialisation
 *         and elementwise kernels (3D; a 2D problem is Nz == 1).
 * \author Tommaso Barani
 */
#pragma once

#include <cstddef>
#include <array>

namespace alouette {

/**
 * \brief Grid index passed to a 3D kernel.
 */
struct Index3D {
  int i;  ///< axis 0: fast/contiguous index
  int j;  ///< axis 1
  int k;  ///< axis 2: slowest index
};

namespace detail {

/**
 * \brief Type-erased 3D kernel: invoked as `kernel(i, j, k, ctx)`.
 *
 * A plain function pointer, so the dispatch needs no per-kernel allocation;
 * `ctx` carries whatever the callable needs (see Runtime.tpp).
 */
using Kernel3D = void (*)(int, int, int, void*);

/**
 * \brief Run `kernel(i, j, k, ctx)` over `[0, Nx) x [0, Ny) x [0, Nz)`.
 *
 * The single place in the library that knows about the Kokkos execution space
 * (see Runtime.cxx). A non-positive extent on any axis is a no-op rather than a
 * zero-extent MDRangePolicy, so an idle rank -- which legitimately owns no
 * cells -- can join a collective loop with no special case.
 *
 * \param Nx     Extent along the fast axis; non-positive means "nothing to do".
 * \param Ny     Extent along the middle axis; non-positive means "nothing to do".
 * \param Nz     Extent along the slow axis; non-positive means "nothing to do".
 * \param kernel Type-erased kernel invoked at every (i, j, k).
 * \param ctx    Opaque context forwarded to `kernel` unchanged.
 */
void run_3d(int Nx, int Ny, int Nz, Kernel3D kernel, void* ctx);

}  // namespace detail

/**
 * \brief The single, backend-agnostic entry point for process initialisation
 *        and elementwise kernels.
 *
 * Tests and user code never include the backend headers: they call
 * `Runtime::init` instead of `MPI_Init` plus the backend initialiser, and
 * `Runtime::for_each_3d` instead of a raw backend parallel loop. The backend
 * and MPI dependencies live entirely in Runtime.cxx.
 */
class Runtime {
 public:
  /// Device placement for the current process.
  struct DevicePlacement {
    int ordinal = -1; ///< Ordinal within the process's visible devices.
    int local_rank = -1; ///< Rank on the shared-memory node of the placement communicator.
    std::array<unsigned char, 16> uuid{}; ///< Physical device UUID.
  };

  /// Compatibility alias for DevicePlacement.
  using CudaPlacement = DevicePlacement;

  /**
   * \brief Select and verify GPU device placement collectively before Runtime::init.
   * \param mpi_comm Live opaque MPI communicator; MPI must already be initialized.
   * \param allow_shared Allow ranks on a node to select the same GPU (correctness testing).
   * \return This rank's selection, also used by the subsequent Kokkos initialization.
   */
  static DevicePlacement configure_device(void* mpi_comm, bool allow_shared = false);

  /// \return True after explicit rank-to-device placement.
  static bool device_configured() noexcept;

  /**
   * \brief Number of visible GPU devices, for capability queries.
   *
   * Query-only: safe before `init()` and does not select a device. Returns 0
   * in a build without GPU support, and -1 when the device runtime query itself
   * fails (the caller reports that as "unknown", never as "available").
   *
   * \return Visible device count, 0 without GPU support, or -1 on query error.
   */
  static int device_count();

  /// \return Actual device ordinal and UUID; local rank is -1 without explicit placement.
  static DevicePlacement device_placement();

  /**
   * \brief Compatibility alias for configure_device().
   * \param mpi_comm Live opaque MPI communicator; MPI must already be initialized.
   * \param allow_shared Allow ranks on a node to select the same GPU (correctness testing).
   * \return This rank's selection, also used by the subsequent Kokkos initialization.
   */
  static CudaPlacement configure_cuda(void* mpi_comm, bool allow_shared = false) {
    return configure_device(mpi_comm, allow_shared);
  }

  /// \return Compatibility alias for device_configured().
  static bool cuda_configured() noexcept { return device_configured(); }

  /// \return Compatibility alias for device_count().
  static int cuda_device_count() { return device_count(); }

  /// \return Compatibility alias for device_placement().
  static CudaPlacement cuda_placement() { return device_placement(); }

  /**
   * \brief Initialise MPI, then the backend. Safe to call once per process.
   *
   * MPI is brought up first because a backend built with MPI support may
   * consume the communicator, and OpenMPI must be up before the backend's
   * initialisation probes the environment. A second call is a no-op, not an
   * MPI error.
   *
   * \throws std::runtime_error If a previous finalize() tore down a runtime
   *         THIS library owns: Kokkos 4.7 refuses re-initialisation and a
   *         second MPI_Init after our MPI_Finalize is erroneous, so the
   *         refusal is an exception rather than an abort inside Kokkos.
   *         init/finalize is terminal once an owned teardown happened. When
   *         the host owns everything, init after finalize is a legal no-op.
   * \param argc The process' argument count, forwarded by reference to
   *             MPI_Init and to the backend initialiser, as both require.
   * \param argv The process' argument vector, forwarded likewise.
   */
  static void init(int& argc, char**& argv);

  /**
   * \brief The no-argument overload, for a host process that has no command
   *        line to forward.
   *
   * A Python process embedding this library through the M8 bindings has no
   * `argc`/`argv` of its own to pass on, so this form synthesises
   * `argc = 0, argv = nullptr` -- both legal for `MPI_Init` and for
   * `Kokkos::initialize` -- and calls `init(argc, argv)`. Nothing else
   * differs: the ordering (MPI, then the backend), the re-entry guard and the
   * ownership tracking are inherited from the underlying call, so a second
   * init is still a no-op and `finalize` still tears down only what this
   * library brought up.
   *
   * Pinned by `tests/test_runtime_contract.cxx` (ctest
   * `runtime.init_contract`).
   */
  static void init();

  /// Finalise the backend, then MPI (reverse of init).
  static void finalize();

  /**
   * \brief True when the library can be used in this process: MPI
   *        initialised and not finalised, and the backend (Kokkos) alive.
   *
   * `MPI_Initialized` alone is not a liveness probe: OpenMPI keeps it true
   * after `MPI_Finalize` (measured), so a guard that asks only that admits
   * a DEAD runtime -- and after an owned teardown (or a partial one:
   * foreign MPI plus our Kokkos, torn down by us) the backend cannot come
   * back, because Kokkos 4.7 refuses re-initialisation. Callers use this
   * to refuse with a clear error instead of entering MPI or Kokkos in a
   * dead runtime (the M8 `require_init` guard; F11 of the 2026-10-18
   * audit).
   *
   * \return True when `MPI_Initialized && !MPI_Finalized && Kokkos
   *         initialised`.
   */
  static bool usable();

  /**
   * \brief The MPI communicator as an opaque `void*`.
   *
   * Returning `void*` keeps `mpi.h` out of the public headers; cast it back
   * to `MPI_Comm` in an implementation file -- the sanctioned
   * `reinterpret_cast` boundary.
   *
   * \return The communicator, as an opaque `void*`.
   */
  static void* mpi_comm();

  /**
   * \brief Apply a 3D kernel over a grid.
   *
   * Same contract as `detail::run_3d`, with the callable receiving an
   * `Index3D` instead of three ints and a non-positive extent on any axis
   * being a no-op.
   *
   * \tparam F Callable invoked as `f(Index3D{i, j, k})`.
   * \param Nx  Extent along the fast axis.
   * \param Ny  Extent along the middle axis.
   * \param Nz  Extent along the slow axis.
   * \param f   Kernel to apply at every grid point.
   */
  template <class F>
  static void for_each_3d(int Nx, int Ny, int Nz, F&& f);
};

}  // namespace alouette

#include "alouette/core/Runtime.tpp"
