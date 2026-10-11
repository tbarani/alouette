// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_checkpoint.cxx
 * \brief M2 deliverable: checkpoint / restart.
 * \author Tommaso Barani
 *
 * WHAT IS BEING VERIFIED, and why each part matters:
 *
 *  1. EXACTNESS. Stopping a run, writing a checkpoint, throwing the solver
 *     away, and restarting must reproduce the uninterrupted trajectory. The
 *     default stabilized semi-implicit scheme is single-step, so its state IS
 *     (fields, time) and a restart is bit-for-bit. A "close enough" restart is
 *     not good enough: it would make every long run irreproducible.
 *  2. FRESH OBJECT. The restart constructs a NEW solver and loads into it, so
 *     nothing can leak through in-memory state that the file does not carry.
 *  3. NP-PORTABILITY. A checkpoint written on 4 ranks is read back on 1 rank.
 *     This is the property that makes the format worth having: the file holds
 *     the GLOBAL field in canonical order, and each rank computes its own
 *     slice. A per-rank dump would pass test 1 and fail this one.
 *  4. NEGATIVE CONTROL. A checkpoint that does not match the running grid must
 *     be REFUSED, not silently misread.
 *
 * Structure: argv[1] == "worker" runs one scenario under mpirun; otherwise this
 * program is the driver, shells out to mpirun, and aggregates. The cross-np
 * test cannot be done inside one process -- an np=4 job has no np=1 solver to
 * compare against -- which is exactly the trap test_m2_np_invariance documents.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "gold.h"

namespace {

constexpr int kN = 64;
constexpr double kL = 32.0;
constexpr double kDt = 0.05;
constexpr int kSteps = 200;
constexpr int kHalf = kSteps / 2;

// Deterministic, decomposition-independent IC: the value at global (i, j)
// depends only on (i, j), so any pencil layout fills the same global field.
double noise_at(int i, int j) {
  unsigned int h = 0x9E3779B9u;
  h ^= static_cast<unsigned int>(i) * 0x85EBCA6Bu;
  h ^= static_cast<unsigned int>(j) * 0xC2B2AE35u;
  h *= 0x27D4EB2Fu;
  h ^= h >> 15;
  return -0.05 + 0.10 * (static_cast<double>(h & 0xFFFFFFu) / 16777216.0);
}

void init_ic(alouette::StabilizedSemiImplicit& s) {
  const int y0 = s.local_y0();
  const int x0 = s.local_x0();
  const int nx = s.field(0).extent(0);
  const int ny = s.field(0).extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      s.field(0).host(i, j) = noise_at(x0 + i, y0 + j);
    }
  }
}

// Global statistics of the current state. All reductions are global
// (AGENTS.md rule 8).
struct Sig {
  double mean{0.0};
  double l2{0.0};
  double moment{0.0};  // position-sensitive: catches layout/offset bugs
  double energy{0.0};
  double time{0.0};
};

Sig measure(alouette::StabilizedSemiImplicit& s) {
  const alouette::Field<double>& phi = s.field(0);
  const int nx = phi.extent(0);
  const int ny = phi.extent(1);
  const int x0 = s.local_x0();
  const int y0 = s.local_y0();

  double l_sum = 0.0, l_l2 = 0.0, l_mom = 0.0;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double v = phi.host(i, j);
      const int gx = x0 + i;
      const int gy = y0 + j;
      l_sum += v;
      l_l2 += v * v;
      l_mom += v * std::sin(2.0 * M_PI *
                                (static_cast<double>(gx) +
                                 2.0 * static_cast<double>(gy)) /
                                static_cast<double>(kN) +
                            0.7);
    }
  }
  Sig st;
  const double cells = static_cast<double>(kN) * kN;
  MPI_Allreduce(&l_sum, &st.mean, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  st.mean /= cells;
  double l2 = 0.0;
  MPI_Allreduce(&l_l2, &l2, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  st.l2 = std::sqrt(l2 / cells);
  MPI_Allreduce(&l_mom, &st.moment, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  st.moment /= cells;
  st.energy = s.lyapunov();
  st.time = s.time();
  return st;
}

// Largest relative difference between two signatures.
double sig_diff(const Sig& a, const Sig& b) {
  const double d[] = {std::abs(a.mean - b.mean), std::abs(a.l2 - b.l2),
                      std::abs(a.moment - b.moment),
                      std::abs(a.energy - b.energy),
                      std::abs(a.time - b.time)};
  const double s[] = {std::abs(a.mean), std::abs(a.l2), std::abs(a.moment),
                      std::abs(a.energy), std::abs(a.time)};
  double worst = 0.0;
  for (int i = 0; i < 5; ++i) {
    const double scale = std::max(s[i], 1e-30);
    worst = std::max(worst, d[i] / scale);
  }
  return worst;
}

// Run `steps` steps from the IC, from scratch.
Sig run_from_scratch(int steps) {
  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);
  alouette::StabilizedSemiImplicit s(grid, model, kDt);
  init_ic(s);
  for (int n = 0; n < steps; ++n) {
    s.step();
  }
  return measure(s);
}

// Run half, checkpoint, then restart into a FRESH solver and run the rest.
Sig run_split(const std::string& path) {
  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);
  {
    alouette::StabilizedSemiImplicit s(grid, model, kDt);
    init_ic(s);
    for (int n = 0; n < kHalf; ++n) {
      s.step();
    }
    s.save_checkpoint(path);
  }
  alouette::StabilizedSemiImplicit s2(grid, model, kDt);
  s2.load_checkpoint(path);
  for (int n = 0; n < kSteps - kHalf; ++n) {
    s2.step();
  }
  return measure(s2);
}

// Load an externally written checkpoint (taken at kHalf) and finish the run.
Sig run_from_file(const std::string& path) {
  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);
  alouette::StabilizedSemiImplicit s(grid, model, kDt);
  s.load_checkpoint(path);
  for (int n = 0; n < kSteps - kHalf; ++n) {
    s.step();
  }
  return measure(s);
}

int rank0() {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  return rank;
}

// Scenario: uninterrupted vs checkpoint-restart, at THIS rank count.
int worker_self(const std::string& path) {
  const Sig a = run_from_scratch(kSteps);
  const Sig b = run_split(path);
  const double diff = sig_diff(a, b);
  int rc = 0;
  if (rank0() == 0) {
    std::printf("  self: t=%.17g  uninterrupted l2=%.17g  restart l2=%.17g  "
                "maxdiff=%.3e\n",
                a.time, a.l2, b.l2, diff);
    rc |= gold::check_abs("checkpoint.self.maxdiff", diff, 0.0, 1e-12);
    if (diff > 1e-12) {
      std::fprintf(stderr, "FAIL: self restart differs (%.3e)\n", diff);
      rc |= 1;
    }
  }
  int rc_all = 0;
  MPI_Allreduce(&rc, &rc_all, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  return rc_all;
}

// Scenario: finish a run from a checkpoint that was written by a DIFFERENT
// rank count.
int worker_read(const std::string& path) {
  const Sig a = run_from_scratch(kSteps);
  const Sig b = run_from_file(path);
  const double diff = sig_diff(a, b);
  int rc = 0;
  if (rank0() == 0) {
    std::printf("  cross-np read: uninterrupted l2=%.17g  restarted l2=%.17g  "
                "maxdiff=%.3e\n",
                a.l2, b.l2, diff);
    rc |= gold::check_abs("checkpoint.crossnp.maxdiff", diff, 0.0, 1e-12);
    if (diff > 1e-12) {
      std::fprintf(stderr,
                   "FAIL: restart from another rank count differs (%.3e)\n",
                   diff);
      rc |= 1;
    }
  }
  int rc_all = 0;
  MPI_Allreduce(&rc, &rc_all, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  return rc_all;
}

// Scenario: write a checkpoint at the halfway point (used to feed worker_read
// at a different np).
int worker_write(const std::string& path) {
  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);
  alouette::StabilizedSemiImplicit s(grid, model, kDt);
  init_ic(s);
  for (int n = 0; n < kHalf; ++n) {
    s.step();
  }
  s.save_checkpoint(path);
  if (rank0() == 0) {
    std::printf("  wrote %s at t=%.17g\n", path.c_str(), s.time());
  }
  return 0;
}

// Negative control: a checkpoint whose global grid does not match the running
// grid must be refused.
int worker_badgrid(const std::string& path) {
  int rc = 0;
  if (rank0() == 0) {
    std::printf("  badgrid: expecting a refusal for %s\n", path.c_str());
  }
  try {
    alouette::generated::FreeEnergy_double_well_ch model;
    // Different Nx from the checkpoint's 64x64.
    alouette::SpectralGrid2D grid(32, kN, kL, kL);
    alouette::StabilizedSemiImplicit s(grid, model, kDt);
    s.load_checkpoint(path);
    rc = 1;
    if (rank0() == 0) {
      std::fprintf(stderr,
                   "FAIL: a mismatched checkpoint was accepted silently\n");
    }
  } catch (const std::exception& e) {
    if (rank0() == 0) {
      std::printf("  badgrid: refused as expected (%s)\n", e.what());
    }
  }
  int rc_all = 0;
  MPI_Allreduce(&rc, &rc_all, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  return rc_all;
}


// Scenario: ABM restart fidelity. The extrapolation history is deliberately NOT
// part of the checkpoint (see AdamsBashforthMoulton::load_checkpoint -- Nhat =
// P_a*FFT(n_a) with P_a = -M k^2 is not invertible, so it cannot be recovered
// from a stored state). A restarted order>1 ABM run therefore re-initialises the
// multistep scheme and is close to, but NOT bit-identical to, the uninterrupted
// run. This mode MEASURES the deviation and records it, so the limitation has a
// number attached instead of a hand-wave.
int worker_abm(const std::string& path) {
  constexpr int kOrder = 2;
  auto run = [&](bool split) {
    alouette::generated::FreeEnergy_double_well_ch model;
    alouette::SpectralGrid2D grid(kN, kN, kL, kL);
    auto make = [&]() {
      auto s = std::make_unique<alouette::AdamsBashforthMoulton>(grid, model, kDt);
      s->set_predictor_order(kOrder);
      s->set_corrector_steps(0);
      return s;
    };
    if (!split) {
      auto s = make();
      init_ic(*s);
      for (int n = 0; n < kSteps; ++n) s->step();
      return measure(*s);
    }
    {
      auto s = make();
      init_ic(*s);
      for (int n = 0; n < kHalf; ++n) s->step();
      s->save_checkpoint(path);
    }
    auto s = make();
    s->load_checkpoint(path);
    for (int n = 0; n < kSteps - kHalf; ++n) s->step();
    return measure(*s);
  };
  const Sig a = run(false);
  const Sig b = run(true);
  const double diff = sig_diff(a, b);
  if (rank0() == 0) {
    std::printf("  abm order=%d: uninterrupted l2=%.17g restart l2=%.17g "
                "deviation=%.3e\n", kOrder, a.l2, b.l2, diff);
    gold::record("checkpoint.abm_restart_deviation", diff);
  }
  return 0;
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  if (argc > 3 && std::strcmp(argv[1], "worker") == 0) {
    alouette::Runtime::init(argc, argv);
    const std::string mode = argv[2];
    const std::string path = argv[3];
    int rc = 1;
    if (mode == "self") {
      rc = worker_self(path);
    } else if (mode == "read") {
      rc = worker_read(path);
    } else if (mode == "write") {
      rc = worker_write(path);
    } else if (mode == "badgrid") {
      rc = worker_badgrid(path);
    } else if (mode == "abm") {
      rc = worker_abm(path);
    } else {
      std::fprintf(stderr, "unknown worker mode %s\n", mode.c_str());
    }
    alouette::Runtime::finalize();
    return rc;
  }

  // ---- driver: not an MPI program; it launches workers -------------------
  const std::string self = argv[0];
  const std::string ckpt_self1 = "ckpt_self_np1.h5";
  const std::string ckpt_self4 = "ckpt_self_np4.h5";
  const std::string ckpt_w4 = "ckpt_written_np4.h5";

  auto run = [&](int np, const std::string& mode, const std::string& path,
                 bool oversubscribe) {
    std::string cmd = "OMP_NUM_THREADS=1 OMP_PROC_BIND=false mpirun -np " +
                      std::to_string(np) +
                      (oversubscribe ? " --oversubscribe" : "") + " " + self +
                      " worker " + mode + " " + path + " 2>&1";
    std::printf("[np=%d] %s %s\n", np, mode.c_str(), path.c_str());
    const int status = std::system(cmd.c_str());
    // std::system returns a wait status; anything non-zero is a failure.
    return status == 0;
  };

  std::printf("checkpoint/restart: %dx%d, dt=%g, %d steps (restart at %d)\n",
              kN, kN, kDt, kSteps, kHalf);
  bool ok = true;
  ok &= run(1, "self", ckpt_self1, false);
  ok &= run(4, "self", ckpt_self4, false);
  // Cross-np: write on 4 ranks, read on 1.
  ok &= run(4, "write", ckpt_w4, false);
  ok &= run(1, "read", ckpt_w4, false);
  ok &= run(1, "badgrid", ckpt_w4, false);
  // ABM restart fidelity: a measurement, not a gate (the deviation is expected
  // to be non-zero because the multistep history is not checkpointed).
  ok &= run(1, "abm", "ckpt_abm.h5", false);

  if (ok) {
    std::printf("PASS: checkpoint/restart (exact at np=1 and np=4, portable "
                "across rank counts, mismatched grids refused)\n");
  } else {
    std::fprintf(stderr, "FAIL: checkpoint/restart\n");
  }
  return ok ? 0 : 1;
}
