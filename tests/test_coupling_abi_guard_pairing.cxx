// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_coupling_abi_guard_pairing.cxx
 * \brief S0 gate: an ABI handle's model guards reduce over the HANDLE's
 *        communicator, not the world's, and the coupling layer can report the
 *        refusal on the world without touching a healthy peer.
 * \author Tommaso Barani
 *
 * WHY THIS GATE EXISTS. The phase-2 work added `Model::set_mpi_comm` and the
 * S0 handle performs BOTH plumb calls (the solver constructor AND the model
 * hook, see src/coupling/alouette_micro.cxx). The serial gate cannot see a
 * missing half: at one rank every communicator is the same one. This gate runs
 * the ABI at np = 2 and makes the asymmetry the tooth, exactly as
 * test_coordinated_refusal.cxx does one level below:
 *
 * 1. WORLD RANK 1 creates a SELF-communicator `fission_gas` handle, leaves the
 *    seeded state (every order parameter zero) in place and advances it. The
 *    generated kernel refuses Q = 0 per cell, `guarded_cells` reduces the
 *    refusal over the MODEL's communicator, and because that communicator is
 *    MPI_COMM_SELF the message names rank 0 EVEN ON WORLD RANK 1:
 *    "rank 0: fission-gas: a cell was refused ...". A handle that plumbed only
 *    the solver would leave the model on the world communicator, so that
 *    reduction would try to pair with rank 0's concurrently running healthy
 *    cell loop: the message (or the hang) surfaces on the wrong rank and the
 *    prefix check fails. That is the negative control this gate provides.
 * 2. WORLD RANK 0 creates the same SELF handle, installs a healthy state
 *    (both order parameters non-zero, Q > 0) through set_microstructure, and
 *    advances twice through the ABI clock. With the model correctly plumbed
 *    its SELF reductions are per-process, so the healthy run completes while
 *    rank 1 refuses.
 * 3. The coupling layer's own job is then performed here: every world rank
 *    reports its verdict through `core::collective_failure`, and the expected
 *    string is the SELF refusal wrapped by the world reduction,
 *    "rank 1: rank 0: fission-gas: ...". The nested prefixes are the point:
 *    the inner one is the SELF reduction, the outer one the world one. Both
 *    ranks must receive a BYTE-IDENTICAL string (broadcast and compared), and
 *    the world barrier afterwards must complete.
 *
 * THE REFUSAL IS ALSO THE TERMINAL CONTRACT. The first failed advance marks
 * the handle terminal; the second advance must return AL_MICRO_ESTATE and must
 * NOT clobber the root cause in last_error. The test pins both.
 *
 * THE FIXTURE is Kim's SI parameter set (`kim_parameters(1)`, the model's own
 * factory, pinned by the fission-gas gates) on a 16 x 16 periodic cell, with
 * clock_scale = 1e-6 and a macro dt of 1 s, so one advance is 1e-6 s of micro
 * time. That is tiny against the barrier's force scale (~2.4e-9 per unit time
 * times the mobility), so the healthy state's order-parameter mean is
 * conserved to far better than the 1e-9 checked below even though an
 * Allen-Cahn parameter is not a conserved field.
 */
#include "alouette/coupling/alouette_micro.h"

#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

/// Checks failed so far; the exit code after the world reduction.
int g_failures = 0;

/// The micro cell's edge, in voxels.
constexpr int kN = 16;
/// 2 pi (strict C++20 has no M_PI).
constexpr double kTwoPi = 6.283185307179586476925286766559;
/// The dimensionless micro time per macro second for this fixture.
constexpr double kClockScale = 1e-6;
/// The macro step, in seconds.
constexpr double kMacroDt = 1.0;
/// The material-point identity (any fixed value; the seed is not under test).
constexpr unsigned long long kSeed = 20261019ull;
/// The healthy order parameters: bubble, grain.
constexpr double kBubblePhase = 0.3;
constexpr double kGrainPhase = 0.7;
/// The healthy site fractions (both species, the stage-3 fixture's value).
constexpr double kInventory = 0.2;
/// FissionGas with two order parameters: two eta plus two conserved fields.
constexpr int kFields = 4;
/// The SELF reduction's prefix: `rank 0` is the INNER communicator's rank, so
/// it must appear even on WORLD rank 1.
constexpr const char* kSelfPrefix =
    "rank 0: fission-gas: a cell was refused by the pointwise kernel (";
/// The coordinated refusal's prefix: the world reduction wraps the SELF text.
constexpr const char* kWorldPrefix =
    "rank 1: rank 0: fission-gas: a cell was refused by the pointwise kernel (";

/// One boolean assertion, printed with the reporting world rank.
/// \param ok   The condition.
/// \param what What the check means, for the failure line.
/// \param rank The world rank, for the failure line.
void check(bool ok, const std::string& what, int rank) {
  if (!ok) {
    ++g_failures;
    std::fprintf(stderr, "[rank %d] FAIL: %s\n", rank, what.c_str());
    std::fflush(stderr);
  }
}

/// Print one rank-tagged, FLUSHED line (a hang's capture must show the path).
/// \param rank The world rank.
/// \param text The line to print.
void say(int rank, const std::string& text) {
  std::printf("[rank %d] %s\n", rank, text.c_str());
  std::fflush(stdout);
}

/// The world rank.
/// \return The rank in MPI_COMM_WORLD.
int world_rank() {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  return rank;
}

/// The world size.
/// \return The number of ranks in MPI_COMM_WORLD.
int world_size() {
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  return size;
}

/// True when `text` begins with `prefix`.
/// \param text   The text.
/// \param prefix The prefix.
/// \return True on a prefix match.
bool starts_with(const std::string& text, const char* prefix) {
  return text.rfind(prefix, 0) == 0;
}

/// True when `text` contains `needle`.
/// \param text   The haystack.
/// \param needle The needle.
/// \return True on a substring match.
bool contains(const std::string& text, const char* needle) {
  return text.find(needle) != std::string::npos;
}

/// Read the handle's last recorded refusal.
/// \param handle The handle.
/// \return The message, or a marker when even the read was refused.
std::string last_error_of(alouette_micro* handle) {
  char buffer[1024] = {0};
  if (alouette_micro_last_error(handle, buffer, sizeof buffer) != AL_MICRO_OK) {
    return std::string("<alouette_micro_last_error was refused>");
  }
  return std::string(buffer);
}

/// The SELF communicator as the house's opaque `void*` (the sanctioned cast).
/// \return MPI_COMM_SELF, type-erased.
void* self_comm() { return reinterpret_cast<void*>(MPI_COMM_SELF); }

/// The shared FissionGas fixture configuration.
/// \return The configuration (the handle copies it at create).
alouette_micro_config micro_config() {
  alouette_micro_config config{};
  config.kind = AL_MICRO_PHASE_FIELD;
  config.dim = 2;
  config.nx = kN;
  config.ny = kN;
  config.nz = 1;
  config.lx = kTwoPi;
  config.ly = kTwoPi;
  config.model = "fission_gas";
  config.parameters = nullptr;
  config.n_parameters = 0;
  config.phases = 2;
  config.coexistence[0] = 0.0;
  config.coexistence[1] = 1.0;
  config.clock_scale = kClockScale;
  config.seed = kSeed;
  config.n_sub = 1;
  // The FissionGas lane stays isothermal (the amendment's Lane F row): T0 is
  // its explicit case, and it acquires no temperature acceptance.
  config.case_selector = AL_MICRO_CASE_T0;
  return config;
}

/// Fill one field block of a C-order state array with a uniform value.
/// \param state  The state array, kFields blocks of kN*kN doubles.
/// \param field  The block index.
/// \param value  The uniform value.
void fill_block(std::vector<double>& state, int field, double value) {
  const std::size_t cells = static_cast<std::size_t>(kN) * kN;
  for (std::size_t n = 0; n < cells; ++n) {
    state[static_cast<std::size_t>(field) * cells + n] = value;
  }
}

/// The healthy complete solver state: two phases, both inventories.
/// \param state Output: kFields blocks of kN*kN doubles, x fastest.
void make_healthy_state(std::vector<double>& state) {
  const std::size_t cells = static_cast<std::size_t>(kN) * kN;
  state.assign(static_cast<std::size_t>(kFields) * cells, 0.0);
  fill_block(state, 0, kBubblePhase);
  fill_block(state, 1, kGrainPhase);
  fill_block(state, 2, kInventory);
  fill_block(state, 3, kInventory);
}

/// The world-agnostic macro state: T0, zero gradient, one macro second.
/// \return The macro state.
alouette_macro_state macro_state() {
  alouette_macro_state macro{};
  macro.time = 0.0;
  macro.dt = kMacroDt;
  return macro;
}

/**
 * \brief Rank 0: install a healthy state, advance twice, and check the mean.
 *
 * The checks are deliberately about INVARIANTS the healthy path must preserve
 * (finite, near-initial mean) rather than a recorded trajectory: the point of
 * this gate is the communicator plumb, and the stage-3 gates pin the physics.
 *
 * \param handle The SELF-communicator FissionGas handle.
 * \param rank   The world rank (0), for the failure lines.
 * \return True when every healthy check passed.
 */
bool run_healthy(alouette_micro* handle, int rank) {
  const int before = g_failures;
  const std::size_t cells = static_cast<std::size_t>(kN) * kN;

  // The model carries four fields; u4 must not exist. This pins the layout the
  // state blocks below are written in.
  std::vector<double> scratch(cells);
  int scratch_dims[3] = {0, 0, 0};
  check(alouette_micro_field(handle, "u4", scratch.data(), scratch_dims) ==
            AL_MICRO_EINVAL,
        "u4 was accepted on a two-order-parameter FissionGas handle", rank);

  std::vector<double> state;
  make_healthy_state(state);
  int dims[2] = {kN, kN};
  check(alouette_micro_set_microstructure(handle, state.data(), 2, dims) ==
            AL_MICRO_OK,
        "the healthy microstructure was refused: " + last_error_of(handle),
        rank);

  const alouette_macro_state macro = macro_state();
  check(alouette_micro_set_macro_state(handle, &macro) == AL_MICRO_OK,
        "the healthy macro state was refused: " + last_error_of(handle), rank);

  for (int step = 0; step < 2; ++step) {
    check(alouette_micro_advance(handle) == AL_MICRO_OK,
          "healthy advance " + std::to_string(step) +
              " failed: " + last_error_of(handle),
          rank);
  }

  std::vector<double> u0(cells, 0.0);
  check(alouette_micro_field(handle, "u0", u0.data(), scratch_dims) ==
            AL_MICRO_OK,
        "field(u0) after the healthy run was refused: " +
            last_error_of(handle),
        rank);
  check(scratch_dims[0] == 1 && scratch_dims[1] == kN &&
            scratch_dims[2] == kN,
        "field() reported a shape other than {nz, ny, nx}", rank);

  bool finite = true;
  double mean = 0.0;
  for (double value : u0) {
    finite = finite && std::isfinite(value);
    mean += value;
  }
  mean /= static_cast<double>(cells);
  check(finite, "the healthy FissionGas run produced a non-finite field", rank);
  if (rank == 0) {
    say(rank, "healthy SELF-comm run: 2 advances, mean(u0)=" +
                  std::to_string(mean));
  }
  // 1e-9 is ~eight orders above the measured barrier-force response over
  // 2e-6 s and far below any real instability, so a broken clock or a NaN
  // fails while legitimate discretisation noise does not.
  check(std::abs(mean - kBubblePhase) <= 1e-9,
        "the healthy run changed the order-parameter mean by more than 1e-9 "
        "(mean=" +
            std::to_string(mean) + ")",
        rank);

  // The derived-field path through guarded_cells on the SELF communicator: a
  // SUCCESSFUL query, not only the Q = 0 refusal the refused rank takes.
  // FissionGas's derived_field is collective on the MODEL's communicator, so
  // this exercises the other half of the plumb the healthy rank must survive.
  std::vector<double> mu_g(cells, 0.0);
  check(alouette_micro_field(handle, "mu_g", mu_g.data(), scratch_dims) ==
            AL_MICRO_OK,
        "the derived mu_g query was refused: " + last_error_of(handle), rank);
  bool mu_finite = true;
  for (double value : mu_g) {
    mu_finite = mu_finite && std::isfinite(value);
  }
  check(mu_finite, "the derived mu_g query produced a non-finite field", rank);
  return g_failures == before;
}

/**
 * \brief Rank 1: advance the seeded (Q = 0) state and check the refusal.
 *
 * \param handle       The SELF-communicator FissionGas handle.
 * \param rank         The world rank (1), for the failure lines.
 * \param self_message Output: the SELF reduction's message.
 * \return True when every refusal check passed.
 */
bool run_refusal(alouette_micro* handle, int rank, std::string& self_message) {
  const int before = g_failures;
  const alouette_macro_state macro = macro_state();
  check(alouette_micro_set_macro_state(handle, &macro) == AL_MICRO_OK,
        "the macro state was refused before the refused advance: " +
            last_error_of(handle),
        rank);

  const int first = alouette_micro_advance(handle);
  self_message = last_error_of(handle);
  check(first == AL_MICRO_ESTATE,
        "a Q = 0 advance was not a state refusal (code " +
            std::to_string(first) + ")",
        rank);
  check(starts_with(self_message, kSelfPrefix),
        "the Q = 0 refusal is not the SELF communicator's: " + self_message,
        rank);
  say(rank, "SELF-comm ABI refusal: " + self_message);

  // The terminal rule: the root cause survives a second call.
  const int second = alouette_micro_advance(handle);
  check(second == AL_MICRO_ESTATE,
        "a second advance on a terminal handle was not refused", rank);
  check(last_error_of(handle) == self_message,
        "a terminal advance clobbered the root-cause message", rank);

  // Every mutating or querying entry point short-circuits on a terminal
  // handle; the field query is the cheapest one to observe.
  std::vector<double> scratch(static_cast<std::size_t>(kN) * kN, 0.0);
  int dims[3] = {0, 0, 0};
  check(alouette_micro_field(handle, "u0", scratch.data(), dims) ==
            AL_MICRO_ESTATE,
        "field() on a terminal handle was not refused", rank);
  return g_failures == before;
}

}  // namespace

/**
 * \brief Test entry point: the np = 2 ABI plumb asymmetry.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 when both ranks' checks pass, non-zero otherwise.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rank = world_rank();
  const int np = world_size();

  std::string self_message;  ///< Rank 1's caught SELF-comm refusal.
  bool healthy_ok = false;   ///< Rank 0: the healthy run completed.
  bool refusal_ok = false;   ///< Rank 1: the SELF refusal had the right shape.

  if (np != 2) {
    if (rank == 0) {
      std::fprintf(stderr,
                   "FAIL: this gate needs exactly 2 ranks (got %d); the "
                   "asymmetry is the tooth\n",
                   np);
    }
    ++g_failures;
  } else {
    check(alouette_micro_init() == AL_MICRO_OK,
          "alouette_micro_init failed on a live MPI", rank);

    std::string unexpected;
    try {
      char err[512] = {0};
      alouette_micro_config config = micro_config();
      alouette_micro* handle =
          alouette_micro_create(&config, self_comm(), err, sizeof err);
      check(handle != nullptr,
            std::string("the SELF-comm create failed: ") + err, rank);
      if (handle != nullptr) {
        if (rank == 0) {
          healthy_ok = run_healthy(handle, rank);
        } else {
          refusal_ok = run_refusal(handle, rank, self_message);
        }
        alouette_micro_destroy(handle);
      }

      // The S0 serial guard, on BOTH ranks: a handle on the world
      // communicator (two ranks) must be refused, not silently given a
      // decomposed micro cell.
      char world_err[512] = {0};
      alouette_micro* world_handle =
          alouette_micro_create(&config, nullptr, world_err, sizeof world_err);
      check(world_handle == nullptr,
            "create accepted a two-rank communicator", rank);
      if (world_handle != nullptr) {
        alouette_micro_destroy(world_handle);
      }
      check(contains(std::string(world_err), "one rank"),
            std::string("the multi-rank create refusal lacks its reason: ") +
                world_err,
            rank);
    } catch (const std::exception& error) {
      unexpected = error.what();
      say(rank, "UNEXPECTED failure: " + unexpected);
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
      } else if (!self_message.empty()) {
        message = self_message;
      } else {
        local_ok = true;  // nothing to report; the checks below fail on it
      }
      check(refusal_ok,
            "rank 1's SELF-comm refusal is missing or does not name the SELF "
            "communicator's rank 0",
            rank);
    } else {
      local_ok = healthy_ok && unexpected.empty();
      message = unexpected;
    }

    const std::string coordinated = alouette::core::collective_failure(
        local_ok, message, alouette::Runtime::mpi_comm());

    check(!coordinated.empty(),
          "the world coordination returned no refusal", rank);
    check(starts_with(coordinated, kWorldPrefix),
          "the coordinated refusal is not the SELF text wrapped by the world "
          "reduction: " +
              coordinated,
          rank);

    // Byte-for-byte cross-rank comparison: rank 1 broadcasts what the world
    // reduction produced, rank 0 compares against its own copy. A per-rank
    // reconstruction would pass the prefix check and fail here.
    int length = (rank == 1) ? static_cast<int>(coordinated.size()) : 0;
    MPI_Bcast(&length, 1, MPI_INT, 1, MPI_COMM_WORLD);
    const bool plausible = length > 0 && length < 4096;
    check(plausible, "the broadcast refusal length is implausible", rank);
    if (plausible) {
      std::vector<char> buffer(static_cast<std::size_t>(length) + 1, '\0');
      if (rank == 1) {
        std::memcpy(buffer.data(), coordinated.data(),
                    static_cast<std::size_t>(length));
      }
      MPI_Bcast(buffer.data(), length, MPI_CHAR, 1, MPI_COMM_WORLD);
      const std::string broadcast(buffer.data(),
                                  static_cast<std::size_t>(length));
      check(broadcast == coordinated,
            "the coordinated refusal is not byte-identical on both ranks",
            rank);
      if (rank == 0) {
        say(rank, "coordinated refusal received: " + broadcast);
      }
    }

    // The world still works after the refusal: the barrier must complete.
    const double before = MPI_Wtime();
    MPI_Barrier(MPI_COMM_WORLD);
    say(rank, "world barrier completed after the refusal (" +
                  std::to_string(MPI_Wtime() - before) + " s)");
  }

  // The exit code is global. This reduction must precede the ABI finalize:
  // this process called Runtime::init itself, so the runtime owns MPI and
  // alouette_micro_finalize tears it down (the test is the host here, the
  // gateway to the serial gate's MPI_Init-first lifecycle).
  int rc = 0;
  MPI_Allreduce(&g_failures, &rc, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

  const int finalize_rc = (np == 2) ? alouette_micro_finalize() : AL_MICRO_OK;
  // This process called Runtime::init itself, so the runtime OWNS MPI and the
  // ABI finalize must really tear it down. MPI_Finalized is one of the few
  // calls legal after MPI_Finalize, so the probe pins the owned teardown
  // positively instead of inferring it from the exit status.
  int mpi_done = 0;
  if (np == 2) {
    MPI_Finalized(&mpi_done);
  }
  const bool owned_teardown = (np != 2) || (mpi_done != 0);
  check(owned_teardown,
        "alouette_micro_finalize left the runtime-owned MPI up", rank);
  alouette::Runtime::finalize();
  if (finalize_rc != AL_MICRO_OK || !owned_teardown) {
    std::fprintf(stderr, "[rank %d] FAIL: alouette_micro_finalize returned %d\n",
                 rank, finalize_rc);
    rc = 1;
  }

  if (rank == 0) {
    if (rc == 0) {
      std::printf(
          "PASS: ABI guard pairing (SELF-comm Q=0 refusal on world rank 1, "
          "healthy world rank 0 untouched, identical coordinated message, "
          "terminal rule, world barrier completes)\n");
    } else {
      std::fprintf(stderr, "FAIL: ABI guard pairing\n");
    }
  }
  return (rc == 0) ? 0 : 1;
}
