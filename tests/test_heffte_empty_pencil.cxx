// Pins the heFFTe empty-pencil limitation (docs/HEFFTE_LIMITATION.md).
//
// Run under `mpirun -np 4`. The decomposition of a 64x2 grid over 4 ranks would
// need two ranks with 0 cells. Everything on our side can represent that --
// Field accepts a zero extent, for_each_* is a no-op on an empty slab, the
// writers and the checkpoint skip one -- but heFFTe's `compute_transform`
// SEGFAULTS on a pencil with 0 cells, and the transform is collective so an
// idle rank cannot simply skip it. The backend must therefore REFUSE the
// configuration with a clear message rather than crash.
//
// This is the executable form of that decision: if the constructor ever starts
// SUCCEEDING here, heFFTe has been fixed (or replaced) and the guard in
// HeffteBackendC2C can be removed -- which is exactly the change this test will
// flag.
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <mpi.h>

#include <cstdio>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  constexpr int kNy = 2;  // deliberately smaller than the rank count
  int rc = 0;

  if (np <= kNy) {
    if (rank == 0) {
      std::printf("SKIP: np=%d <= Ny=%d, no empty pencil would be created\n", np,
                  kNy);
    }
    alouette::Runtime::finalize();
    return 0;
  }

  try {
    alouette::generated::FreeEnergy_double_well_ch model;
    alouette::SpectralGrid2D grid(64, kNy, 10.0, 2.0);
    alouette::StabilizedSemiImplicit solver(grid, model, 0.05);
    // Reaching here means the configuration was ACCEPTED. If the run then
    // works, the limitation is gone and this test should be inverted.
    if (rank == 0) {
      std::fprintf(stderr,
                   "FAIL: np=%d over a %d-row grid constructed successfully. "
                   "Either heFFTe now handles an empty pencil (then remove the "
                   "guard in HeffteBackendC2C and re-verify), or the guard was "
                   "dropped and this will segfault.\n",
                   np, kNy);
    }
    rc = 1;
  } catch (const std::invalid_argument& e) {
    const std::string msg = e.what();
    if (msg.find("heFFTe") == std::string::npos &&
        msg.find("Heffte") == std::string::npos) {
      if (rank == 0) {
        std::fprintf(stderr,
                     "FAIL: refused, but the message does not name the real "
                     "cause: %s\n", msg.c_str());
      }
      rc = 1;
    } else if (rank == 0) {
      std::printf("refused as expected: %s\n", msg.c_str());
    }
  }

  int rc_all = 0;
  MPI_Allreduce(&rc, &rc_all, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (rc_all == 0 && rank == 0) {
    std::printf("PASS: an empty pencil is refused with a clear reason "
                "(heFFTe cannot transform one)\n");
  }
  alouette::Runtime::finalize();
  return rc_all;
}
