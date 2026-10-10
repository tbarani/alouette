// Runtime: the single, backend-agnostic entry point for process
// initialisation and elementwise kernels (3D; a 2D problem is Nz == 1).
//
// Design (M0):
//   * Tests and public code never include the backend headers. They call
//     Runtime::init(argc, argv) instead of MPI_Init + backend::initialize,
//     and Runtime::for_each_3d instead of a raw backend parallel loop.
//   * The backend and MPI dependencies live entirely in Runtime.cxx.
//
// Ordering note: MPI is initialised first, then the backend. The backend may
// consume the MPI communicator when built with an MPI-enabled backend, and
// OpenMPI must be up before the backend's initialisation probes the
// environment.
#pragma once

#include <cstddef>

namespace alouette {

// Grid index passed to a 3D kernel.
struct Index3D {
  int i;  // axis 0: fast/contiguous index
  int j;  // axis 1
  int k;  // axis 2: slowest index
};

namespace detail {

// Type-erased 3D kernel: invoked as kernel(i, j, k, ctx).
using Kernel3D = void (*)(int, int, int, void*);

// Run `kernel(i, j, k, ctx)` over [0, Nx) x [0, Ny) x [0, Nz).
void run_3d(int Nx, int Ny, int Nz, Kernel3D kernel, void* ctx);

}  // namespace detail

class Runtime {
 public:
  // Initialise MPI, then the backend. Safe to call once per process.
  static void init(int& argc, char**& argv);

  // Finalise the backend, then MPI (reverse of init).
  static void finalize();

  // The MPI communicator as an opaque void* (avoids mpi.h in public headers).
  // Cast back to MPI_Comm in an implementation file.
  static void* mpi_comm();

  // Apply a 3D kernel over a grid. Same contract, with Index3D.
  template <class F>
  static void for_each_3d(int Nx, int Ny, int Nz, F&& f);
};

}  // namespace alouette

#include "alouette/core/Runtime.tpp"
