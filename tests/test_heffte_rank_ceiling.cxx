// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_heffte_rank_ceiling.cxx
 * \brief Pins the RANK CEILING of the heFFTe pencil decomposition, and the reason for
 *         it.
 * \author Tommaso Barani
 *
 * SUPERSEDES tests/test_heffte_empty_pencil.cxx. That test pinned "np > Ny is
 * refused because an empty pencil would be needed", and its own comment said to
 * invert it if the constructor ever started succeeding. The constructor did not
 * start succeeding -- the *explanation* was wrong, which is worse. The real
 * constraint is not the empty box; it is that heFFTe's pencils algorithm
 * reshapes the data before each of the three 1-D transforms so that every rank
 * holds whole lines along the current axis, so a reshape to axis a must
 * distribute the other two axes among np ranks:
 *
 *     np <= min(Ny*Nz, Nx*Nz, Nx*Ny)
 *
 * The grid below is chosen so that the two explanations DIFFER and the line-count
 * one is the binding constraint:
 *
 *     2 x 2 x 16, np = 8
 *
 * Every single-axis layout is available without an empty box -- splitting z
 * gives pz = 8 <= Nz = 16, so no rank is idle -- and yet the transform cannot be
 * planned, because a reshape to y must distribute x*z = 2*16 = 32 lines (fine)
 * but a reshape to z must distribute x*y = 2*2 = 4 lines among 8 ranks. Measured:
 * this throws inside heFFTe's plan builder. The empty-box rule would have
 * ALLOWED it.
 *
 * The test also constructs a grid that DOES admit np=8 (4x4x16, bound 16) so the
 * refusal is shown to be specific to the shape rather than blanket.
 *
 * The empty-pencil segfault is still real and still the reason the backend never
 * creates an idle rank (see choose_proc_grid); it is simply no longer the reason
 * np is capped.
 */
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <mpi.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

// 2x2x16 over 8 ranks: line-count bound 4, no empty box required.
constexpr int kNarrow = 2;
constexpr int kNarrowZ = 16;
constexpr int kNarrowBound = kNarrow * kNarrow;  // min(4, 32, 32) = 4

// 4x4x16 over 8 ranks: bound min(16, 64, 64) = 16, so np=8 is legal.
constexpr int kWide = 4;
constexpr int kWideZ = 16;

bool constructs(int Nx, int Ny, int Nz) {
  try {
    alouette::generated::FreeEnergy_double_well_ch model;
    alouette::SpectralGrid grid(Nx, Ny, Nz, 1.0, 1.0, 1.0);
    alouette::StabilizedSemiImplicit solver(grid, model, 0.05);
    (void)solver;
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

std::string refusal_message(int Nx, int Ny, int Nz) {
  try {
    alouette::generated::FreeEnergy_double_well_ch model;
    alouette::SpectralGrid grid(Nx, Ny, Nz, 1.0, 1.0, 1.0);
    alouette::StabilizedSemiImplicit solver(grid, model, 0.05);
    (void)solver;
  } catch (const std::exception& e) {
    return e.what();
  }
  return std::string();
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  int failures = 0;
  auto check = [&](bool ok, const char* what) {
    if (rank == 0) {
      std::printf("  %-64s %s\n", what, ok ? "ok" : "FAIL");
    }
    if (!ok) {
      ++failures;
    }
  };

  if (rank == 0) {
    std::printf("rank ceiling (np=%d)\n", np);
  }

  if (np <= kNarrowBound) {
    if (rank == 0) {
      std::printf(
          "SKIP: np=%d does not exceed the line-count bound %d of the narrow "
          "grid; run this under mpirun -np 8\n",
          np, kNarrowBound);
    }
    alouette::Runtime::finalize();
    return 0;
  }

  // ---- the narrow grid must be REFUSED, and say why ------------------------
  const bool narrow_ok = constructs(kNarrow, kNarrow, kNarrowZ);
  check(!narrow_ok,
        "2x2x16 over np=8 is refused (line-count bound is 4, no empty box)");
  if (!narrow_ok) {
    const std::string msg = refusal_message(kNarrow, kNarrow, kNarrowZ);
    check(msg.find("heFFTe") != std::string::npos ||
              msg.find("Heffte") != std::string::npos,
          "the refusal names heFFTe as the cause");
    check(msg.find("min(Ny*Nz, Nx*Nz, Nx*Ny)") != std::string::npos,
          "the refusal names the actual bound");
  }

  // ---- a grid that DOES admit np=8 must still be accepted ------------------
  // Same rank count, same code path: proves the refusal is about the shape.
  const bool wide_ok = constructs(kWide, kWide, kWideZ);
  check(wide_ok, "4x4x16 over the same np=8 IS accepted (bound is 16)");

  int total = 0;
  MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0 && total == 0) {
    std::printf(
        "PASS: np above the line-count bound is refused with the real reason, "
        "and a shape that admits it still works\n");
  }
  alouette::Runtime::finalize();
  return total == 0 ? 0 : 1;
}
