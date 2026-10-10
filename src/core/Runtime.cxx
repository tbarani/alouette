#include "alouette/core/Runtime.h"

#include <mpi.h>

#include <Kokkos_Core.hpp>

namespace alouette {

namespace detail {

void run_2d(int Nx, int Ny, Kernel2D kernel, void* ctx) {
  // A rank with an empty slab runs no iterations. Guarding here (rather than
  // relying on Kokkos) keeps an idle rank a no-op instead of an assertion.
  if (Nx <= 0 || Ny <= 0) {
    return;
  }
  // M0 runs the kernel on the host (OpenMP build): individual element writes
  // go through Field::host, so a host execution space is what we want. The
  // M7 GPU path will revisit this with a device-aware design.
  Kokkos::parallel_for(
      "alouette::run_2d",
      Kokkos::MDRangePolicy<Kokkos::DefaultHostExecutionSpace, Kokkos::Rank<2>>(
          {0, 0}, {Nx, Ny}),
      [kernel, ctx](int i, int j) { kernel(i, j, ctx); });
}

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

void Runtime::init(int& argc, char**& argv) {
  // MPI first, then Kokkos.
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
}

void Runtime::finalize() {
  // Reverse of init.
  Kokkos::finalize();
  MPI_Finalize();
}

void* Runtime::mpi_comm() {
  // reinterpreting because this is the documented MPI_Comm <-> void* boundary
  // that keeps mpi.h out of the public headers.
  return reinterpret_cast<void*>(MPI_COMM_WORLD);
}

}  // namespace alouette
