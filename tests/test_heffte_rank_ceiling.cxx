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
 *
 * Since the r2c work (docs/DESIGN_R2C.md D5/A6) the same file also pins the
 * HERMITIAN half-spectrum ceiling `min(Ny*Nz, (Nx/2+1)*Nz, (Nx/2+1)*Ny)`: the
 * x pass runs on the real box and the y/z passes on the halved box, so the
 * bound tightens on x. The registered extra invocations run this binary at
 * np=4 (2D 64x2) and np=40 (2D 64x64, where c2c's 64 allows and r2c's 33
 * refuses); at np=8 the narrow/wide pair is repeated through the r2c factory.
 */
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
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

// The C2C probe: the kind is EXPLICIT because the solver's default flipped to
// FftKind::R2C (docs/DESIGN_R2C.md D7). Every check built on this helper is
// labelled "by c2c" and compares against the c2c bound min(Ny*Nz, Nx*Nz, Nx*Ny)
// -- with the default it would silently test the r2c backend and, at np=40 on
// 64x64, fail the "accepted by c2c" leg the r2c ceiling is contrasted with.
bool constructs(int Nx, int Ny, int Nz) {
  try {
    alouette::generated::FreeEnergy_double_well_ch model;
    alouette::SpectralGrid grid(Nx, Ny, Nz, 1.0, 1.0, 1.0);
    alouette::StabilizedSemiImplicit solver(grid, model, 0.05, nullptr,
                                            alouette::FftKind::C2C);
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
    alouette::StabilizedSemiImplicit solver(grid, model, 0.05, nullptr,
                                            alouette::FftKind::C2C);
    (void)solver;
  } catch (const std::exception& e) {
    return e.what();
  }
  return std::string();
}

// The r2c factory is checked directly: its own ceiling is the subject here,
// not the solver's backend choice.
bool r2c_constructs(int Nx, int Ny, int Nz) {
  try {
    auto backend = alouette::make_heffte_backend_r2c(
        Nx, Ny, Nz, alouette::Runtime::mpi_comm());
    (void)backend;
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

std::string r2c_refusal_message(int Nx, int Ny, int Nz) {
  try {
    auto backend = alouette::make_heffte_backend_r2c(
        Nx, Ny, Nz, alouette::Runtime::mpi_comm());
    (void)backend;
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

  if (np != 8) {
    if (rank == 0) {
      std::printf(
          "SKIP (c2c narrow/wide pair): it is designed for mpirun -np 8, "
          "above the narrow bound %d (np=%d)\n",
          kNarrowBound, np);
    }
  } else {
    // ---- the narrow grid must be REFUSED, and say why ----------------------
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

    // ---- a grid that DOES admit np=8 must still be accepted ----------------
    // Same rank count, same code path: proves the refusal is about the shape.
    const bool wide_ok = constructs(kWide, kWide, kWideZ);
    check(wide_ok, "4x4x16 over the same np IS accepted (bound is 16)");
  }

  // ---- r2c rank ceiling (docs/DESIGN_R2C.md D5, amendment A6) -------------
  // The r2c transform runs the x pass on the REAL box and the y/z passes on
  // the HALVED box, so the ceiling tightens on x:
  //
  //     np <= min(Ny*Nz, (Nx/2+1)*Nz, (Nx/2+1)*Ny)
  //
  // The two checks below are the cases where the r2c bound and the c2c bound
  // DISAGREE, so a shared ceiling would be caught.
  if (np == 4) {
    // 2D 64x2: both refuse (c2c min(2,64,128)=2, r2c min(2,33,66)=2), and the
    // r2c message must name its own bound.
    check(!r2c_constructs(64, 2, 1), "2D 64x2 over np=4 is refused by r2c");
    const std::string msg = r2c_refusal_message(64, 2, 1);
    check(msg.find("min(Ny*Nz, (Nx/2+1)*Nz, (Nx/2+1)*Ny)") !=
              std::string::npos,
          "the r2c refusal names the halved-axis bound");
    check(msg.find("(Nx/2+1)") != std::string::npos,
          "the r2c refusal names (Nx/2+1)");
    // The c2c backend refuses the same plane (measured: no layout exists).
    check(!constructs(64, 2, 1), "the same 2D 64x2 plane is refused by c2c");
  }

  if (np == 40) {
    // 2D 64x64: c2c ceiling min(64,64)=64 allows np=40; the r2c ceiling is
    // min(64,33)=33 and refuses. This is D5's tightened 2D ceiling, measured.
    check(constructs(64, 64, 1),
          "2D 64x64 over np=40 IS accepted by c2c (ceiling 64)");
    check(!r2c_constructs(64, 64, 1),
          "the same 2D 64x64 is refused by r2c (ceiling min(64,33)=33)");
    const std::string msg = r2c_refusal_message(64, 64, 1);
    check(msg.find("min(Ny*Nz, (Nx/2+1)*Nz, (Nx/2+1)*Ny)") !=
              std::string::npos,
          "the r2c refusal names the halved-axis bound");
  }

  if (np == 8) {
    // The same narrow/wide pair as the c2c case, through the r2c factory:
    // 2x2x16 has r2c bound min(32, 32, 4) = 4, 4x4x16 has min(64, 48, 48) = 48.
    const bool narrow_r2c = r2c_constructs(kNarrow, kNarrow, kNarrowZ);
    check(!narrow_r2c,
          "2x2x16 over np=8 is refused by r2c (halved-bound 4)");
    if (!narrow_r2c) {
      const std::string msg =
          r2c_refusal_message(kNarrow, kNarrow, kNarrowZ);
      check(msg.find("min(Ny*Nz, (Nx/2+1)*Nz, (Nx/2+1)*Ny)") !=
                std::string::npos,
            "the r2c refusal names the halved-axis bound");
    }
    check(r2c_constructs(kWide, kWide, kWideZ),
          "4x4x16 over the same np=8 IS accepted by r2c (bound is 48)");
  }

  int total = 0;
  MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0 && total == 0) {
    std::printf(
        "PASS: np above the line-count bound is refused with the real reason, "
        "a shape that admits it still works, and the r2c halved-axis ceiling "
        "refuses where the c2c bound allows\n");
  }
  alouette::Runtime::finalize();
  return total == 0 ? 0 : 1;
}
