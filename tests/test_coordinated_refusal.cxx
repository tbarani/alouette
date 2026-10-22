// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_coordinated_refusal.cxx
 * \brief S0 gate: a refusal raised on ONE rank inside `guarded_cells` becomes
 *        ONE coordinated, byte-identical refusal on the world, and a healthy
 *        peer is never dragged into it.
 * \author Tommaso Barani
 *
 * WHY THIS GATE EXISTS. The S0 plumb gives a serial micro solver its own
 * communicator (docs/DESIGN_SLOTH_COUPLING.md 2.2 and 3.9). `FissionGas` is
 * the model whose cell loops refuse per cell (`Q = 0`, a non-finite value),
 * and it funnels every such refusal through `core::collective_failure` over
 * its own communicator (the F07 pattern, docs/CODE_AUDIT_2026-10-18.md).
 * Two things must hold at once, and this gate pins BOTH:
 *
 * 1. inside the micro handle the refusal is reduced over MPI_COMM_SELF, so
 *    the message names rank 0 (the only rank of that communicator), not the
 *    world rank;
 * 2. when the coupling layer reports that refusal on MPI_COMM_WORLD, every
 *    world rank receives the SAME string -- here
 *    "rank 1: rank 0: fission-gas: a cell was refused ..." -- and the world
 *    barrier after it completes. The nested "rank 1: rank 0:" is the point:
 *    the inner prefix is the SELF reduction, the outer one the world one.
 *
 * THE ASYMMETRY IS THE TEETH. Rank 0 runs a HEALTHY SELF-comm FissionGas
 * solver (two steps plus one Lyapunov evaluation) while rank 1 starts from
 * every order parameter at zero and refuses on its first step. Pre-plumb the
 * model's guards reduce over MPI_COMM_WORLD, so rank 1's failure would be
 * broadcast into rank 0's concurrently running cell loop: rank 0's healthy
 * run would throw and the "healthy" check below would fail. Post-plumb the
 * SELF reductions are per-process, rank 0's run completes untouched, and the
 * only crossing of the two ranks is the explicit `collective_failure` this
 * test performs -- which every rank reaches whether or not its own work
 * succeeded, so a failure is a clean FAIL rather than a hang.
 *
 * THE FIXTURE is the stage-3 gates' own nondimensional set (Va = 1, matrix
 * curvature 1, bubble curvature 4, matrix equilibrium 0, bubble equilibrium
 * 1/2, D = D_ref = 1, L = 1, kappa = 1, barrier 1, Kim's interaction
 * coefficients 0.922/1.5), on a 16^2 periodic cell with L = 2*pi and
 * dt = 1e-3. `Q = 0` is the documented per-cell refusal of the generated
 * interpolation kernel: it fires when every order parameter vanishes at a
 * cell, so a zero order-parameter state is the smallest state that carries
 * the refusal through the real step path.
 */
#include "alouette/core/Collective.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/FissionGas.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gold.h"

namespace {

constexpr int kN = 16;  ///< The micro cell (small: the gate is about ranks).
/// 2 pi (strict C++20 has no M_PI).
constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kDt = 1e-3;          ///< The stage-3 gates' step.
constexpr int kHealthySteps = 2;      ///< Rank 0's healthy run.
constexpr double kBubblePhase = 0.3;  ///< The stage-3 fixture's order parameters.
constexpr double kGrainPhase = 0.7;
constexpr double kInventory = 0.2;    ///< The stage-3 fixture's site fractions.
/// Kim's interaction coefficients (the stage-3 gates' set).
constexpr double kBubbleInteraction = 0.922;
constexpr double kGrainInteraction = 1.5;

/// The SELF-comm refusal's prefix. The `rank 0` is the INNER (SELF) reduction:
/// it must name rank 0 even on world rank 1, which is what proves the
/// reduction did not run on the world communicator.
constexpr const char* kSelfPrefix =
    "rank 0: fission-gas: a cell was refused by the pointwise kernel (";
/// The coordinated refusal's prefix: the world reduction wraps the SELF text.
constexpr const char* kWorldPrefix =
    "rank 1: rank 0: fission-gas: a cell was refused by the pointwise kernel (";

int world_rank() {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  return rank;
}

int world_size() {
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  return size;
}

/// Throw on a structural precondition.
void require(bool value, const char* what) {
  if (!value) {
    throw std::runtime_error(what);
  }
}

/// One boolean assertion; prints rank-tagged on failure (the F07 gate's style).
int check(bool ok, const std::string& what, int rank) {
  if (!ok) {
    std::fprintf(stderr, "[rank %d] FAIL: %s\n", rank, what.c_str());
    std::fflush(stderr);
    return 1;
  }
  return 0;
}

/// Print one rank-tagged, FLUSHED line (a hang's capture must show the path).
void say(int rank, const std::string& text) {
  std::printf("[rank %d] %s\n", rank, text.c_str());
  std::fflush(stdout);
}

/// True when `text` begins with `prefix`.
bool starts_with(const std::string& text, const std::string& prefix) {
  return text.rfind(prefix, 0) == 0;
}

/**
 * \brief The stage-3 gates' nondimensional parameter set, phases = 2.
 *
 * \return The parameter set (the bubble and one grain).
 */
alouette::FissionGasParams make_params() {
  alouette::FissionGasParams params;
  params.phases = 2;
  params.barrier_coeff = 1.0;
  params.kappa = 1.0;
  params.interaction.assign(params.phases * params.phases, 0.0);
  params.interaction[0 * params.phases + 1] = kBubbleInteraction;
  params.interaction[1 * params.phases + 0] = kBubbleInteraction;
  params.mobility = 1.0;
  params.stabilization = 0.0;
  params.atomic_volume = 1.0;
  params.gas.curvature_matrix = 1.0;
  params.gas.curvature_bubble = 4.0;
  params.gas.equilibrium_matrix = 0.0;
  params.gas.equilibrium_bubble = 0.5;
  params.vacancy = params.gas;
  params.diffusivity_gas = 1.0;
  params.diffusivity_vacancy = 1.0;
  params.reference_diffusivity_gas = 1.0;
  params.reference_diffusivity_vacancy = 1.0;
  params.production_gas = 0.0;
  params.production_vacancy = 0.0;
  return params;
}

/**
 * \brief Fill the healthy fixture: both order parameters non-zero, Q > 0.
 *
 * \param solver The SELF-comm solver (a whole-cell slab).
 * \param n_eta  The model's number of non-conserved fields.
 */
void fill_healthy(alouette::StabilizedSemiImplicit& solver, int n_eta) {
  const int n_conserved = solver.n_fields() - n_eta;
  for (int i = 0; i < kN; ++i) {
    for (int j = 0; j < kN; ++j) {
      solver.field(0).host(i, j) = kBubblePhase;
      solver.field(1).host(i, j) = kGrainPhase;
      for (int s = 0; s < n_conserved; ++s) {
        solver.field(n_eta + s).host(i, j) = kInventory;
      }
    }
  }
}

/**
 * \brief Fill the refused fixture: every order parameter zero, Q = 0.
 *
 * \param solver The SELF-comm solver (a whole-cell slab).
 * \param n_eta  The model's number of non-conserved fields.
 */
void fill_refused(alouette::StabilizedSemiImplicit& solver, int n_eta) {
  const int n_conserved = solver.n_fields() - n_eta;
  for (int i = 0; i < kN; ++i) {
    for (int j = 0; j < kN; ++j) {
      for (int p = 0; p < n_eta; ++p) {
        solver.field(p).host(i, j) = 0.0;
      }
      for (int s = 0; s < n_conserved; ++s) {
        solver.field(n_eta + s).host(i, j) = kInventory;
      }
    }
  }
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 when both ranks' checks pass, non-zero otherwise.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rank = world_rank();
  const int np = world_size();

  int local_rc = 0;
  if (np != 2) {
    if (rank == 0) {
      std::fprintf(stderr,
                   "FAIL: this gate needs exactly 2 ranks (got %d); the "
                   "asymmetric refusal is the point\n",
                   np);
    }
    local_rc = 1;
  } else {
    // The SELF handle, as the house's opaque `void*` (the sanctioned
    // MPI_Comm boundary): the only reinterpret_cast in this test.
    void* const self_comm = reinterpret_cast<void*>(MPI_COMM_SELF);

    bool refusal_ok = false;   ///< Rank 1: the SELF refusal had the right shape.
    bool healthy_ok = false;   ///< Rank 0: the healthy SELF run completed.
    std::string local_message; ///< Rank 1's caught SELF-comm refusal.
    std::string unexpected;    ///< Any rank's escaping failure.

    {
      try {
        alouette::FissionGas model(make_params());
        model.set_mpi_comm(self_comm);  // the S0 hook: guards reduce on SELF

        const alouette::SpectralGrid grid(kN, kN, kTwoPi, kTwoPi);
        auto solver = std::make_unique<alouette::StabilizedSemiImplicit>(
            grid, model, kDt, self_comm);  // the S0 plumb under test

        // Structural assertion 1: a SELF-comm solver holds the WHOLE cell.
        // With the historical world communicator a 2-rank run would hand this
        // rank a kN x kN/2 slab, so the assertion fails loudly instead of
        // relying on the refusal's downstream effects.
        require(solver->field(0).extent(0) == kN &&
                    solver->field(0).extent(1) == kN &&
                    solver->field(0).extent(2) == 1,
                "a MPI_COMM_SELF solver was handed a decomposed slab");
        require(solver->local_x0() == 0 && solver->local_y0() == 0,
                "a MPI_COMM_SELF solver has a non-zero pencil origin");

        if (rank == 1) {
          fill_refused(*solver, model.n_nonconserved());
          try {
            solver->step();
          } catch (const std::exception& error) {
            local_message = error.what();
          }
          refusal_ok =
              !local_message.empty() && starts_with(local_message, kSelfPrefix);
          say(rank, "SELF-comm refusal: " +
                        (local_message.empty() ? std::string("DID NOT THROW")
                                               : local_message));
        } else {
          fill_healthy(*solver, model.n_nonconserved());
          for (int step = 0; step < kHealthySteps; ++step) {
            solver->step();
          }
          // A third guarded hook on a healthy state: `bulk_density` through
          // the Lyapunov reduction, also a collective over the SELF comm.
          const double free_energy = solver->lyapunov();
          healthy_ok = std::isfinite(free_energy);
          say(rank, "healthy SELF-comm run: " + std::to_string(kHealthySteps) +
                        " steps, lyapunov=" + std::to_string(free_energy));
        }
      } catch (const std::exception& error) {
        unexpected = error.what();
        say(rank, "UNEXPECTED failure: " + unexpected);
      }
    }

    // The coupling layer's job, performed here: every world rank reports its
    // own verdict and receives the first failing rank's message. Rank 1
    // reports its SELF-comm refusal; rank 0 reports its health. Both ranks
    // reach this call whatever happened above, so a failure is a clean FAIL
    // rather than one rank unwinding into the peer's barrier.
    bool local_ok = false;
    std::string message;
    if (rank == 1) {
      if (!unexpected.empty()) {
        message = unexpected;
      } else if (!local_message.empty()) {
        message = local_message;
      } else {
        local_ok = true;  // nothing to report; the checks below fail on it
      }
      local_rc |= check(refusal_ok,
                        "rank 1's SELF-comm refusal is missing or does not "
                        "name the SELF communicator's rank 0",
                        rank);
    } else {
      local_ok = healthy_ok && unexpected.empty();
      message = unexpected;
    }

    const std::string coordinated = alouette::core::collective_failure(
        local_ok, message, alouette::Runtime::mpi_comm());

    local_rc |= check(!coordinated.empty(),
                      "the world coordination returned no refusal", rank);
    local_rc |= check(starts_with(coordinated, kWorldPrefix),
                      "the coordinated refusal is not the SELF text wrapped by "
                      "the world reduction",
                      rank);

    // Both ranks throw and catch it: the caller-visible behaviour is an
    // ordinary exception carrying the coordinated string, not an MPI abort.
    std::string thrown;
    try {
      throw std::runtime_error(coordinated);
    } catch (const std::exception& error) {
      thrown = error.what();
    }
    local_rc |= check(thrown == coordinated,
                      "the thrown and caught refusals differ on this rank",
                      rank);

    // Byte-for-byte cross-rank comparison: rank 1 broadcasts what it threw,
    // rank 0 compares against its own copy. A per-rank reconstruction of the
    // message would pass every substring check above and fail here.
    int length = (rank == 1) ? static_cast<int>(thrown.size()) : 0;
    MPI_Bcast(&length, 1, MPI_INT, 1, MPI_COMM_WORLD);
    const bool plausible = length > 0 && length < 4096;
    local_rc |= check(plausible, "the broadcast refusal length is implausible",
                      rank);
    if (plausible) {
      std::vector<char> buffer(static_cast<std::size_t>(length) + 1, '\0');
      if (rank == 1) {
        std::memcpy(buffer.data(), thrown.data(),
                    static_cast<std::size_t>(length));
      }
      MPI_Bcast(buffer.data(), length, MPI_CHAR, 1, MPI_COMM_WORLD);
      const std::string broadcast(buffer.data(),
                                  static_cast<std::size_t>(length));
      local_rc |= check(broadcast == thrown,
                        "the coordinated refusal is not byte-identical on both "
                        "ranks",
                        rank);
      if (rank == 0) {
        say(rank, "coordinated refusal received: " + broadcast);
      }
    }

    // Exactly ONE rank reported a refusal (rank 1); the healthy rank did not.
    const int failing = local_ok ? 0 : 1;
    int failing_total = 0;
    MPI_Allreduce(&failing, &failing_total, 1, MPI_INT, MPI_SUM,
                  MPI_COMM_WORLD);
    local_rc |= gold::check_abs("coordinated_refusal.failing_ranks",
                                static_cast<double>(failing_total), 1.0, 0.0);

    // The world still works after the refusal: the barrier must complete.
    const double before = MPI_Wtime();
    MPI_Barrier(MPI_COMM_WORLD);
    const double elapsed = MPI_Wtime() - before;
    say(rank, "world barrier completed after the refusal (" +
                  std::to_string(elapsed) + " s)");
  }

  int rc = 0;
  MPI_Allreduce(&local_rc, &rc, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (rank == 0) {
    if (rc == 0) {
      std::printf(
          "PASS: coordinated refusal (SELF-comm Q=0 refusal on rank 1, "
          "identical world message, healthy rank 0 untouched, world barrier "
          "completes)\n");
    } else {
      std::fprintf(stderr, "FAIL: coordinated refusal\n");
    }
  }

  alouette::Runtime::finalize();
  return rc;
}
