// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_p1_restart_protocol.cxx
 * \brief P1.2 restart & long-run verification: continuous vs split runs with
 *        per-step snapshot comparison (all fields, clock, invariants, staged
 *        ABM history) and intermediate drift logging, OutputSeries cadence,
 *        cross-rank Host restarts (1->2, 2->1, 2->4), Host<->Device restarts,
 *        and transactional late/rank-local refusals with direct staged-history
 *        checks distinguished from behavioral twin-advance checks.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/equations/Recipes.h"
#include "alouette/io/Checkpoint.h"
#include "alouette/io/Output.h"
#include "alouette/models/Model.h"
#include "alouette/problems/SpectralEvolutionProblem.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"
#include "free_energy_grain_growth.h"
#include "free_energy_registry.h"

#include <hdf5.h>
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <numbers>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi;

/// Relative tolerance for staged ABM history comparisons whose only difference
/// is one spectral<->real round trip through a checkpoint file.
constexpr double kHistRoundTripRelTol = 1e-12;

/// Relative tolerance for enforced final-step history comparisons: round-off
/// accumulated over at most 40 steps stays orders of magnitude below this,
/// while structural history corruption (reset, reordered, or foreign slots)
/// is O(1) relative.
constexpr double kHistDriftRelTol = 1e-9;

namespace fs = std::filesystem;

/**
 * \brief RAII owner for HDF5 identifiers with explicit closer.
 */
class H5Handle {
 public:
  /**
   * \brief Construct handle taking ownership of `id`.
   * \param id     HDF5 identifier.
   * \param closer Matching HDF5 close function.
   */
  H5Handle(hid_t id, herr_t (*closer)(hid_t)) : id_(id), closer_(closer) {}
  ~H5Handle() {
    if (id_ >= 0 && closer_ != nullptr) {
      closer_(id_);
    }
  }
  H5Handle(const H5Handle&) = delete;
  H5Handle& operator=(const H5Handle&) = delete;
  /// \return Raw HDF5 identifier.
  hid_t get() const { return id_; }

 private:
  hid_t id_{-1};
  herr_t (*closer_)(hid_t){nullptr};
};

/**
 * \brief Throw collectively if `condition` is false on any rank.
 * \param condition Required predicate.
 * \param message   Failure description.
 * \param comm      MPI communicator.
 */
void requireAll(bool condition, const std::string& message, MPI_Comm comm) {
  int local = condition ? 1 : 0;
  int global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_LAND, comm);
  if (!global) {
    throw std::runtime_error("test_p1_restart_protocol: " + message);
  }
}

/**
 * \brief Throw locally if `condition` is false (driver mode).
 * \param condition Required predicate.
 * \param message   Failure description.
 */
void requireLocal(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_p1_restart_protocol: " + message);
  }
}

/**
 * \brief Format a strictly finite double for JSON output.
 * \param value Double value to format.
 * \return Decimal string representation.
 */
std::string jsonDouble(double value) {
  if (!std::isfinite(value)) {
    throw std::runtime_error("non-finite value while formatting JSON");
  }
  std::ostringstream oss;
  oss << std::setprecision(15) << value;
  return oss.str();
}

/**
 * \brief Escape a string for JSON output.
 * \param s Input string.
 * \return JSON-safe string without surrounding quotes.
 */
std::string jsonEscape(const std::string& s) {
  std::string out;
  for (const char c : s) {
    if (c == '\\') {
      out += "\\\\";
    } else if (c == '"') {
      out += "\\\"";
    } else if (c == '\n') {
      out += "\\n";
    } else {
      out.push_back(c);
    }
  }
  return out;
}

/**
 * \brief Snapshot of all local field bytes, the clock, and the staged ABM
 *        multistep history of a solver via Host staging.
 */
struct SolverSnapshot {
  std::vector<std::vector<double>> fields;
  /// Real-space history slots in slot-major (s * n_fields + a) order.
  std::vector<std::vector<double>> history_slots;
  int hist_len{0};      ///< Valid history slots per field (0 when none).
  double last_h{-1.0};  ///< Substep size shared by the slots (-1 when none).
  double time{0.0};
};

/**
 * \brief Capture every field, the physical clock, and the staged multistep
 *        history from `solver`.
 * \param solver Source solver.
 * \return Snapshot holding Host copies of all local slabs, the staged history
 *         payload, and `time()`.
 */
SolverSnapshot captureSnapshot(const alouette::StabilizedSemiImplicit& solver) {
  SolverSnapshot snap;
  snap.time = solver.time();
  const auto host_fields = solver.stageHostState();
  snap.fields.reserve(host_fields.size());
  for (const auto& f : host_fields) {
    std::vector<double> buf(f.size());
    if (!buf.empty()) {
      std::memcpy(buf.data(), f.data(), buf.size() * sizeof(double));
    }
    snap.fields.push_back(std::move(buf));
  }
  const alouette::CheckpointHistoryPayload history =
      solver.stageCheckpointHistory();
  snap.hist_len = history.hist_len;
  snap.last_h = history.last_h;
  snap.history_slots.reserve(history.real_slots.size());
  for (const auto& f : history.real_slots) {
    std::vector<double> buf(f.size());
    if (!buf.empty()) {
      std::memcpy(buf.data(), f.data(), buf.size() * sizeof(double));
    }
    snap.history_slots.push_back(std::move(buf));
  }
  return snap;
}

/**
 * \brief Check whether two snapshots are byte-identical on every rank.
 * \param a    First snapshot.
 * \param b    Second snapshot.
 * \param comm MPI communicator.
 * \return True if clock and all field bytes match on every rank.
 */
bool snapshotsByteEqual(const SolverSnapshot& a, const SolverSnapshot& b,
                        MPI_Comm comm) {
  bool ok = (a.time == b.time) && (a.fields.size() == b.fields.size());
  for (std::size_t f = 0; ok && f < a.fields.size(); ++f) {
    ok = (a.fields[f].size() == b.fields[f].size());
    if (ok && !a.fields[f].empty()) {
      ok = (std::memcmp(a.fields[f].data(), b.fields[f].data(),
                        a.fields[f].size() * sizeof(double)) == 0);
    }
  }
  int local = ok ? 1 : 0;
  int global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_LAND, comm);
  return global == 1;
}

/**
 * \brief Check whether two snapshots carry byte-identical staged ABM history.
 * \param a    First snapshot.
 * \param b    Second snapshot.
 * \param comm MPI communicator.
 * \return True if hist_len, last_h, and every history slot byte match on all
 *         ranks.
 */
bool historyByteEqual(const SolverSnapshot& a, const SolverSnapshot& b,
                      MPI_Comm comm) {
  bool ok = (a.hist_len == b.hist_len) && (a.last_h == b.last_h) &&
            (a.history_slots.size() == b.history_slots.size());
  for (std::size_t s = 0; ok && s < a.history_slots.size(); ++s) {
    ok = (a.history_slots[s].size() == b.history_slots[s].size());
    if (ok && !a.history_slots[s].empty()) {
      ok = (std::memcmp(a.history_slots[s].data(), b.history_slots[s].data(),
                        a.history_slots[s].size() * sizeof(double)) == 0);
    }
  }
  int local = ok ? 1 : 0;
  int global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_LAND, comm);
  return global == 1;
}

/**
 * \brief Difference between a candidate snapshot and a reference snapshot.
 */
struct SnapshotDiff {
  double field_linf{0.0};     ///< Global Linf over all field bytes.
  double field_l2{0.0};       ///< Global volume-weighted L2 over all fields.
  double hist_linf{0.0};      ///< Global Linf over staged history slots.
  double hist_ref_max{0.0};   ///< Global max |reference slot| (relative scale).
  double clock_diff{0.0};     ///< |candidate.time - reference.time|.
  bool hist_meta_equal{true}; ///< hist_len/last_h/slot-count agreement.
};

/**
 * \brief Global difference between a candidate and a reference snapshot.
 * \param candidate Snapshot under test.
 * \param reference Reference (continuous-run) snapshot at the same step.
 * \param comm      MPI communicator.
 * \return Field, clock, and staged-history differences; throws collectively on
 *         shape mismatch or non-finite values.
 */
SnapshotDiff diffSnapshots(const SolverSnapshot& candidate,
                           const SolverSnapshot& reference, MPI_Comm comm) {
  SnapshotDiff d;
  d.clock_diff = std::abs(candidate.time - reference.time);
  requireAll(candidate.fields.size() == reference.fields.size(),
             "snapshot field count mismatch", comm);
  int local_fin = 1;
  double local_max = 0.0;
  double local_sum2 = 0.0;
  double local_cells = 0.0;
  for (std::size_t f = 0; f < candidate.fields.size(); ++f) {
    requireAll(candidate.fields[f].size() == reference.fields[f].size(),
               "snapshot slab size mismatch", comm);
    const std::vector<double>& a = candidate.fields[f];
    const std::vector<double>& b = reference.fields[f];
    for (std::size_t i = 0; i < a.size(); ++i) {
      if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
        local_fin = 0;
        break;
      }
      const double diff = std::abs(a[i] - b[i]);
      local_max = std::max(local_max, diff);
      local_sum2 += diff * diff;
    }
    local_cells += static_cast<double>(a.size());
  }
  const int local_meta = (candidate.hist_len == reference.hist_len) &&
                                 (candidate.last_h == reference.last_h) &&
                                 (candidate.history_slots.size() ==
                                  reference.history_slots.size())
                             ? 1
                             : 0;
  int global_meta = 0;
  MPI_Allreduce(&local_meta, &global_meta, 1, MPI_INT, MPI_LAND, comm);
  d.hist_meta_equal = (global_meta == 1);
  double local_hmax = 0.0;
  double local_href = 0.0;
  if (d.hist_meta_equal) {
    for (std::size_t s = 0; s < candidate.history_slots.size(); ++s) {
      requireAll(candidate.history_slots[s].size() ==
                     reference.history_slots[s].size(),
                 "snapshot history slot size mismatch", comm);
      const std::vector<double>& a = candidate.history_slots[s];
      const std::vector<double>& b = reference.history_slots[s];
      for (std::size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
          local_fin = 0;
          break;
        }
        local_hmax = std::max(local_hmax, std::abs(a[i] - b[i]));
        local_href = std::max(local_href, std::abs(b[i]));
      }
    }
  }
  int global_fin = 0;
  MPI_Allreduce(&local_fin, &global_fin, 1, MPI_INT, MPI_LAND, comm);
  requireAll(global_fin == 1, "non-finite value in diffSnapshots", comm);
  double global_max = 0.0;
  double sums[2] = {local_sum2, local_cells};
  double hmax = 0.0;
  double href = 0.0;
  MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, comm);
  MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, comm);
  MPI_Allreduce(&local_hmax, &hmax, 1, MPI_DOUBLE, MPI_MAX, comm);
  MPI_Allreduce(&local_href, &href, 1, MPI_DOUBLE, MPI_MAX, comm);
  d.field_linf = global_max;
  d.field_l2 = std::sqrt(sums[0] / std::max(1.0, sums[1]));
  d.hist_linf = hmax;
  d.hist_ref_max = href;
  return d;
}

#ifdef ALOUETTE_HAVE_GPU
/**
 * \brief Global Linf and volume-weighted L2 difference between two solvers.
 * \param a    First solver.
 * \param b    Second solver.
 * \param comm MPI communicator.
 * \return Pair `{linf, l2}`; throws if any cell is non-finite.
 */
std::pair<double, double> globalFieldDiff(
    const alouette::StabilizedSemiImplicit& a,
    const alouette::StabilizedSemiImplicit& b, MPI_Comm comm) {
  requireAll(a.nFields() == b.nFields(), "field count mismatch", comm);
  const auto ha = a.stageHostState();
  const auto hb = b.stageHostState();
  int local_fin = 1;
  double local_max = 0.0;
  double local_sum2 = 0.0;
  double local_cells = 0.0;
  for (std::size_t f = 0; f < ha.size(); ++f) {
    requireAll(ha[f].size() == hb[f].size(), "local slab size mismatch", comm);
    const double* pa = ha[f].data();
    const double* pb = hb[f].data();
    for (std::size_t i = 0; i < ha[f].size(); ++i) {
      if (!std::isfinite(pa[i]) || !std::isfinite(pb[i])) {
        local_fin = 0;
        break;
      }
      const double d = std::abs(pa[i] - pb[i]);
      local_max = std::max(local_max, d);
      local_sum2 += d * d;
    }
    local_cells += static_cast<double>(ha[f].size());
  }
  int global_fin = 0;
  MPI_Allreduce(&local_fin, &global_fin, 1, MPI_INT, MPI_LAND, comm);
  requireAll(global_fin == 1, "non-finite value in globalFieldDiff", comm);
  double global_max = 0.0;
  double sums[2] = {local_sum2, local_cells};
  MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, comm);
  MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, comm);
  return {global_max, std::sqrt(sums[0] / std::max(1.0, sums[1]))};
}
#endif

/**
 * \brief Global mean of field `slot` in `solver`.
 * \param solver Target solver.
 * \param slot   Field index.
 * \param comm   MPI communicator.
 * \return Global volume average.
 */
double globalMeanField(const alouette::StabilizedSemiImplicit& solver, int slot,
                       MPI_Comm comm) {
  const auto host = solver.stageHostState();
  const auto& f = host.at(static_cast<std::size_t>(slot));
  double local_sum = 0.0;
  const double* data = f.data();
  for (std::size_t i = 0; i < f.size(); ++i) {
    local_sum += data[i];
  }
  double sums[2] = {local_sum, static_cast<double>(f.size())};
  MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, comm);
  return sums[0] / sums[1];
}

/**
 * \brief Global Linf diff between two Field<double> slabs (Host or Device).
 * \param a    First field.
 * \param b    Second field.
 * \param comm MPI communicator.
 * \return Global maximum absolute difference.
 */
double globalSingleFieldDiff(const alouette::Field<double>& a,
                             const alouette::Field<double>& b, MPI_Comm comm) {
  const auto [nx, ny, nz] = a.shape3();
  alouette::Field<double> ha("ha", nx, ny, nz);
  alouette::Field<double> hb("hb", nx, ny, nz);
  ha.copyFrom(a);
  hb.copyFrom(b);
  int local_fin = 1;
  double local_max = 0.0;
  for (std::size_t i = 0; i < ha.size(); ++i) {
    if (!std::isfinite(ha.data()[i]) || !std::isfinite(hb.data()[i])) {
      local_fin = 0;
      break;
    }
    local_max = std::max(local_max, std::abs(ha.data()[i] - hb.data()[i]));
  }
  int global_fin = 0;
  MPI_Allreduce(&local_fin, &global_fin, 1, MPI_INT, MPI_LAND, comm);
  requireAll(global_fin == 1, "non-finite value in globalSingleFieldDiff", comm);
  double global_max = 0.0;
  MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, comm);
  return global_max;
}

/**
 * \brief Deterministic initial condition helper supporting 1-, 2-, and 4-field models.
 * \param solver Target solver to initialize.
 * \param case_name Logical model name (`double_well_ch`, `grain_growth`, `gp_fixture`, `spinodal_ch`).
 */
void seedModelState(alouette::StabilizedSemiImplicit& solver,
                    const std::string& case_name) {
  const auto [nx, ny, nz] = solver.localShape();
  const auto& g = solver.grid();
  const int n_fields = solver.nFields();
  std::vector<alouette::Field<double>> host;
  host.reserve(static_cast<std::size_t>(n_fields));
  for (int a = 0; a < n_fields; ++a) {
    host.emplace_back("ic_" + std::to_string(a), nx, ny, nz);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        const double y = kTwoPi * (solver.localY0() + j) / g.Ny;
        for (int i = 0; i < nx; ++i) {
          const double x = kTwoPi * (solver.localX0() + i) / g.Nx;
          double val = 0.0;
          if (case_name == "double_well_ch" || case_name == "spinodal_ch") {
            val = 0.2 + 0.12 * std::cos(x) * std::sin(y) +
                  0.05 * std::sin(2.0 * x - y);
          } else if (case_name == "grain_growth") {
            val = (a == 0 ? 0.8 : 0.1) +
                  0.15 * std::cos(x + 0.5 * a) * std::sin(y - 0.3 * a);
          } else if (case_name == "gp_fixture") {
            if (a == 0) {
              val = 0.5 + 0.2 * std::sin(x) * std::cos(y);
            } else {
              val = 0.45 + 0.1 * std::cos(x) * std::sin(y);
            }
          }
          host.back().host(i, j, k) = val;
        }
      }
    }
  }
  solver.restoreHostState(host, 0.0, "", {}, {});
}

/**
 * \brief Parse `(timestep, file)` entries from a `.pvd` collector file.
 * \param path Path to `.pvd` file.
 * \return Ordered vector of `{timestep, frame file}` pairs.
 */
std::vector<std::pair<double, std::string>> parsePvdFrames(const fs::path& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("cannot open PVD collector: " + path.string());
  }
  const std::string text((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
  const std::regex time_re("timestep=\"([^\"]+)\"");
  const std::regex file_re("file=\"([^\"]+)\"");
  std::vector<double> times;
  std::vector<std::string> files;
  for (std::sregex_iterator it(text.begin(), text.end(), time_re), end;
       it != end; ++it) {
    times.push_back(std::stod((*it)[1].str()));
  }
  for (std::sregex_iterator it(text.begin(), text.end(), file_re), end;
       it != end; ++it) {
    files.push_back((*it)[1].str());
  }
  if (times.size() != files.size()) {
    throw std::runtime_error("PVD collector time/file entry mismatch: " +
                             path.string());
  }
  std::vector<std::pair<double, std::string>> frames;
  frames.reserve(times.size());
  for (std::size_t i = 0; i < times.size(); ++i) {
    frames.emplace_back(times[i], files[i]);
  }
  return frames;
}

/**
 * \brief Parse timestep entries from a `.pvd` collector file.
 * \param path Path to `.pvd` file.
 * \return Ordered vector of timesteps.
 */
std::vector<double> parsePvdTimesteps(const fs::path& path) {
  std::vector<double> times;
  for (const auto& frame : parsePvdFrames(path)) {
    times.push_back(frame.first);
  }
  return times;
}

/**
 * \brief Verify output cadence on rank 0: expected frame count, absolute
 *        cadence timestamps, strict ordering, and existence of every frame
 *        file referenced by the collector.
 * \param pvd_path    Path to the `.pvd` collector.
 * \param dir         Output directory holding the frame files.
 * \param dt          Time step.
 * \param out_every   Output cadence in steps.
 * \param total_steps Total simulated steps.
 * \param label       Case label for failure messages.
 */
void checkPvdCadence(const fs::path& pvd_path, const fs::path& dir, double dt,
                     int out_every, int total_steps, const std::string& label) {
  const auto frames = parsePvdFrames(pvd_path);
  const int expected_frames = total_steps / out_every + 1;
  requireLocal(static_cast<int>(frames.size()) == expected_frames,
               label + ": PVD frame count != " +
                   std::to_string(expected_frames));
  for (std::size_t i = 0; i < frames.size(); ++i) {
    const double expected_time =
        static_cast<double>(i) * static_cast<double>(out_every) * dt;
    requireLocal(std::abs(frames[i].first - expected_time) <= 1e-12,
                 label + ": PVD cadence timestamp mismatch at frame " +
                     std::to_string(i));
    requireLocal(fs::exists(dir / frames[i].second),
                 label + ": PVD frame file missing: " + frames[i].second);
    if (i > 0) {
      requireLocal(frames[i].first > frames[i - 1].first,
                   label + ": duplicate or out-of-order PVD timestamp");
    }
  }
}

/**
 * \brief Make an SSI or ABM(3,3,1) solver instance for a given model and grid.
 * \param grid  Global periodic grid.
 * \param model Borrowed physics model.
 * \param dt    Time step.
 * \param abm   True for ABM(3,3,1), false for SSI.
 * \param comm  MPI communicator.
 * \param exec  Execution space (Host or Cuda).
 * \return Owning pointer to the constructed solver.
 */
std::unique_ptr<alouette::StabilizedSemiImplicit> makeSolver(
    const alouette::SpectralGrid& grid, const alouette::Model& model, double dt,
    bool abm, MPI_Comm comm, alouette::ExecutionKind exec) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  if (abm) {
    auto s = std::make_unique<alouette::AdamsBashforthMoulton>(
        grid, model, dt, opaque, alouette::FftKind::R2C, exec);
    s->setPredictorOrder(3);
    s->setCorrectorOrder(3);
    s->setCorrectorSteps(1);
    return s;
  }
  return std::make_unique<alouette::StabilizedSemiImplicit>(
      grid, model, dt, opaque, alouette::FftKind::R2C, exec);
}

struct LongRunRow {
  std::string case_id;
  std::string scheme;
  int split_step{0};
  int total_steps{0};
  double linf{0.0};
  double l2{0.0};
  double mass_drift{0.0};
  bool has_mass_drift{false};
  double energy_diff{0.0};
  double energy_drift{0.0};
  int abm_hist_len{0};
  int pvd_frames{0};
  double pre_save_linf{0.0};             ///< Part1 vs continuous at the split step.
  double post_load_linf{0.0};            ///< Part2 post-load vs continuous at the split step.
  double post_load_hist_rel{0.0};        ///< Post-load history Linf / slot scale.
  double max_intermediate_linf{0.0};     ///< Max per-step field Linf during continuation.
  double max_intermediate_hist_rel{0.0}; ///< Max per-step history relative Linf.
  double final_hist_rel{0.0};            ///< Final-step history Linf / slot scale.
  double split_mass_drift{0.0};          ///< Part2 final conserved-mean drift vs m0.
  bool passed{false};
};

/**
 * \brief Subtest A: continuous vs split runs at steps {1, 5, 25} out of 40,
 *        with per-step snapshot comparison (fields, clock, invariants, ABM
 *        history) and intermediate drift logging.
 * \param dir       Scratch directory (removed after test).
 * \param json_path Optional JSON output path (rank 0 only).
 * \param comm      MPI communicator.
 */
void runLongRunSubtest(const fs::path& dir, const std::string& json_path,
                       MPI_Comm comm) {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  if (rank == 0) {
    fs::create_directories(dir);
  }
  MPI_Barrier(comm);

  alouette::generated::FreeEnergy_double_well_ch ch_model;
  alouette::generated::FreeEnergy_grain_growth gg_model;
  auto gp_model = alouette::generated::makeModel("gp_fixture");

  struct CaseSpec {
    std::string id;
    const alouette::Model* model;
    double dt;
    int conserved_slot;  // -1 if non-conserved
  };
  const std::vector<CaseSpec> specs = {
      {"conserved_double_well_ch", &ch_model, 2e-3, 0},
      {"nonconserved_grain_growth", &gg_model, 5e-3, -1},
      {"coupled_gp_fixture", gp_model.get(), 1e-3, 1},
  };
  constexpr int kTotalSteps = 40;
  constexpr int kOutEvery = 5;
  const alouette::SpectralGrid grid(32, 32, 16.0, 16.0);
  std::vector<LongRunRow> rows;

  for (const auto& spec : specs) {
    for (const bool abm : {false, true}) {
      const std::string scheme = abm ? "abm3" : "ssi";
      auto cont = makeSolver(grid, *spec.model, spec.dt, abm, comm,
                             alouette::ExecutionKind::Host);
      seedModelState(*cont, spec.id == "conserved_double_well_ch"
                                ? "double_well_ch"
                                : (spec.id == "nonconserved_grain_growth"
                                       ? "grain_growth"
                                       : "gp_fixture"));
      const double f0 = cont->lyapunov();
      const double m0 =
          spec.conserved_slot >= 0 ? globalMeanField(*cont, spec.conserved_slot, comm) : 0.0;

      const fs::path cont_out = dir / (spec.id + "_" + scheme + "_cont");
      std::vector<double> cont_pvd;
      // Per-step continuous reference: all fields, clock, staged ABM history,
      // Lyapunov functional, and conserved mean. No step index is exposed by
      // the solver API, so the clock is the step proxy and is compared at
      // every step.
      std::vector<SolverSnapshot> cont_snaps;
      std::vector<double> cont_lyap;
      std::vector<double> cont_mean;
      cont_snaps.reserve(static_cast<std::size_t>(kTotalSteps) + 1);
      cont_lyap.reserve(static_cast<std::size_t>(kTotalSteps) + 1);
      cont_mean.reserve(static_cast<std::size_t>(kTotalSteps) + 1);
      {
        alouette::OutputSeries series(cont_out.string(), "run",
                                      alouette::outputGrid(cont->grid()), opaque,
                                      alouette::OutputFormat::VtiAscii, false);
        series.add("u0", cont->field(0));
        series.write(cont->time());
        cont_snaps.push_back(captureSnapshot(*cont));
        cont_lyap.push_back(f0);
        cont_mean.push_back(m0);
        for (int s = 1; s <= kTotalSteps; ++s) {
          cont->step();
          if (s % kOutEvery == 0) {
            series.write(cont->time());
          }
          cont_snaps.push_back(captureSnapshot(*cont));
          cont_lyap.push_back(cont->lyapunov());
          cont_mean.push_back(spec.conserved_slot >= 0
                                  ? globalMeanField(*cont, spec.conserved_slot, comm)
                                  : 0.0);
        }
      }
      MPI_Barrier(comm);
      if (rank == 0) {
        cont_pvd = parsePvdTimesteps(cont_out / "run.pvd");
        requireLocal(cont_pvd.size() == 9,
                     "continuous PVD frame count != 9 for " + spec.id);
        checkPvdCadence(cont_out / "run.pvd", cont_out, spec.dt, kOutEvery,
                        kTotalSteps, spec.id + "/" + scheme + " continuous");
      }
      const double f_cont_end = cont_lyap.back();
      const double m_cont_end = cont_mean.back();
      const double mass_drift =
          spec.conserved_slot >= 0 ? std::abs(m_cont_end - m0) : 0.0;
      if (spec.conserved_slot >= 0) {
        requireAll(mass_drift <= 1e-12,
                   "mass drift exceeded 1e-12 for " + spec.id + "/" + scheme,
                   comm);
      }

      for (const int split : {1, 5, 25}) {
        const fs::path ckpt =
            dir / (spec.id + "_" + scheme + "_s" + std::to_string(split) + ".h5");
        const fs::path split_out =
            dir / (spec.id + "_" + scheme + "_s" + std::to_string(split));
        double split_time = 0.0;
        double pre_save_linf = 0.0;
        {
          auto part1 = makeSolver(grid, *spec.model, spec.dt, abm, comm,
                                  alouette::ExecutionKind::Host);
          seedModelState(*part1, spec.id == "conserved_double_well_ch"
                                     ? "double_well_ch"
                                     : (spec.id == "nonconserved_grain_growth"
                                            ? "grain_growth"
                                            : "gp_fixture"));
          alouette::OutputSeries series(split_out.string(), "run",
                                        alouette::outputGrid(part1->grid()),
                                        opaque, alouette::OutputFormat::VtiAscii,
                                        false);
          series.add("u0", part1->field(0));
          series.write(part1->time());
          for (int s = 1; s <= split; ++s) {
            part1->step();
            if (s % kOutEvery == 0) {
              series.write(part1->time());
            }
          }
          // Direct pre-save comparison: the split prefix must reproduce the
          // continuous snapshot at the same step (all fields, clock, history).
          const SolverSnapshot part1_snap = captureSnapshot(*part1);
          const SnapshotDiff pre =
              diffSnapshots(part1_snap, cont_snaps[split], comm);
          pre_save_linf = pre.field_linf;
          requireAll(pre.field_linf <= 1e-13 && pre.field_l2 <= 1e-13 &&
                         pre.clock_diff <= 1e-15 && pre.hist_meta_equal &&
                         pre.hist_linf <= kHistRoundTripRelTol *
                                              std::max(1.0, pre.hist_ref_max),
                     "pre-checkpoint drift vs continuous for " + spec.id + "/" +
                         scheme + " split=" + std::to_string(split) +
                         " linf=" + std::to_string(pre.field_linf),
                     comm);
          split_time = part1->time();
          part1->saveCheckpoint(ckpt.string());
        }

        auto part2 = makeSolver(grid, *spec.model, spec.dt, abm, comm,
                                alouette::ExecutionKind::Host);
        const alouette::CheckpointInfo info =
            part2->loadCheckpoint(ckpt.string(), alouette::CheckpointRestartOptions{});
        requireAll(std::abs(part2->time() - split_time) <= 1e-15,
                   "split clock mismatch", comm);
        if (abm) {
          const int expected_hist =
              std::min(split, alouette::AdamsBashforthMoulton::kMaxOrder - 1);
          requireAll(!info.history_reset && info.abm_hist_len == expected_hist &&
                         std::abs(info.abm_last_h - spec.dt) <= 1e-15 &&
                         info.integration.history == "saved",
                     "ABM metadata mismatch at split=" + std::to_string(split),
                     comm);
        }
        // Direct post-load comparison: the checkpoint round trip must restore
        // the continuous snapshot at the split step, including the actual
        // staged ABM history slots (not just their metadata).
        const SolverSnapshot loaded_snap = captureSnapshot(*part2);
        const SnapshotDiff post =
            diffSnapshots(loaded_snap, cont_snaps[split], comm);
        const double post_load_hist_rel =
            post.hist_linf / std::max(1.0, post.hist_ref_max);
        requireAll(post.field_linf <= 1e-13 && post.field_l2 <= 1e-13 &&
                       post.clock_diff <= 1e-15 && post.hist_meta_equal &&
                       post_load_hist_rel <= kHistRoundTripRelTol,
                   "checkpoint round-trip drift vs continuous for " + spec.id +
                       "/" + scheme + " split=" + std::to_string(split) +
                       " linf=" + std::to_string(post.field_linf) +
                       " hist_rel=" + std::to_string(post_load_hist_rel),
                   comm);
        double max_intermediate_linf = post.field_linf;
        double max_intermediate_hist_rel = post_load_hist_rel;
        double final_linf = 0.0;
        double final_l2 = 0.0;
        double final_hist_rel = 0.0;
        double f_diff = 0.0;
        double split_mass_drift = 0.0;
        {
          alouette::OutputSeries series(
              split_out.string(), "run", alouette::outputGrid(part2->grid()),
              opaque, alouette::OutputFormat::VtiAscii, true, split_time);
          series.add("u0", part2->field(0));
          if (split % kOutEvery == 0) {
            series.write(part2->time());
          }
          for (int s = split + 1; s <= kTotalSteps; ++s) {
            part2->step();
            if (s % kOutEvery == 0) {
              series.write(part2->time());
            }
            // Per-step comparison against the continuous snapshot: all
            // fields, clock, and staged ABM history. Intermediate drift is
            // tracked and logged; enforcement happens at the final step.
            const SolverSnapshot snap = captureSnapshot(*part2);
            const SnapshotDiff d = diffSnapshots(snap, cont_snaps[s], comm);
            const double hist_rel =
                d.hist_linf / std::max(1.0, d.hist_ref_max);
            max_intermediate_linf =
                std::max(max_intermediate_linf, d.field_linf);
            max_intermediate_hist_rel =
                std::max(max_intermediate_hist_rel, hist_rel);
            if (s == kTotalSteps) {
              final_linf = d.field_linf;
              final_l2 = d.field_l2;
              final_hist_rel = hist_rel;
              f_diff = std::abs(part2->lyapunov() - f_cont_end) /
                       std::max(1.0, std::abs(f_cont_end));
              const double m_split_end =
                  spec.conserved_slot >= 0
                      ? globalMeanField(*part2, spec.conserved_slot, comm)
                      : 0.0;
              split_mass_drift = spec.conserved_slot >= 0
                                     ? std::abs(m_split_end - m0)
                                     : 0.0;
              requireAll(d.field_linf <= 1e-13 && d.field_l2 <= 1e-13 &&
                             d.clock_diff <= 1e-15 && d.hist_meta_equal &&
                             f_diff <= 1e-12 &&
                             final_hist_rel <= kHistDriftRelTol &&
                             (spec.conserved_slot < 0 ||
                              (split_mass_drift <= 1e-12 &&
                               std::abs(m_split_end - m_cont_end) <= 1e-12)),
                         "split diverged from continuous for " + spec.id + "/" +
                             scheme + " split=" + std::to_string(split) +
                             " linf=" + std::to_string(d.field_linf) +
                             " hist_rel=" + std::to_string(final_hist_rel),
                         comm);
            }
          }
        }
        MPI_Barrier(comm);

        int pvd_count = 0;
        if (rank == 0) {
          const auto split_pvd = parsePvdTimesteps(split_out / "run.pvd");
          pvd_count = static_cast<int>(split_pvd.size());
          requireLocal(split_pvd.size() == cont_pvd.size(),
                       "split PVD frame count mismatch for " + spec.id);
          for (std::size_t i = 0; i < cont_pvd.size(); ++i) {
            requireLocal(std::abs(split_pvd[i] - cont_pvd[i]) <= 1e-12,
                         "split PVD timestamp mismatch");
            if (i > 0) {
              requireLocal(split_pvd[i] > split_pvd[i - 1],
                           "duplicate or out-of-order PVD timestamp");
            }
          }
          checkPvdCadence(split_out / "run.pvd", split_out, spec.dt, kOutEvery,
                          kTotalSteps,
                          spec.id + "/" + scheme +
                              " split=" + std::to_string(split));
        }
        MPI_Bcast(&pvd_count, 1, MPI_INT, 0, comm);
        if (rank == 0) {
          std::printf(
              "drift %s/%s split=%d pre_save=%.3e post_load=%.3e "
              "max_intermediate=%.3e max_hist_rel=%.3e final_hist_rel=%.3e\n",
              spec.id.c_str(), scheme.c_str(), split, pre_save_linf,
              post.field_linf, max_intermediate_linf,
              max_intermediate_hist_rel, final_hist_rel);
        }

        rows.push_back({spec.id, scheme, split, kTotalSteps, final_linf,
                        final_l2, mass_drift, spec.conserved_slot >= 0, f_diff,
                        f_cont_end - f0, abm ? info.abm_hist_len : 0, pvd_count,
                        pre_save_linf, post.field_linf, post_load_hist_rel,
                        max_intermediate_linf, max_intermediate_hist_rel,
                        final_hist_rel, split_mass_drift, true});
      }
    }
  }

  if (rank == 0 && !json_path.empty()) {
    std::ofstream out(json_path);
    requireLocal(static_cast<bool>(out), "cannot open JSON: " + json_path);
    out << "{\"schemaVersion\": 1, \"ranks\": " << size << ", \"longRuns\": [\n";
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto& r = rows[i];
      out << "  {\"caseId\": \"" << jsonEscape(r.case_id)
          << "\", \"scheme\": \"" << jsonEscape(r.scheme)
          << "\", \"splitStep\": " << r.split_step
          << ", \"totalSteps\": " << r.total_steps
          << ", \"linf\": " << jsonDouble(r.linf)
          << ", \"l2\": " << jsonDouble(r.l2)
          << ", \"massDrift\": "
          << (r.has_mass_drift ? jsonDouble(r.mass_drift) : "null")
          << ", \"energyRelDiff\": " << jsonDouble(r.energy_diff)
          << ", \"energyDrift\": " << jsonDouble(r.energy_drift)
          << ", \"abmHistLen\": " << r.abm_hist_len
          << ", \"pvdFrames\": " << r.pvd_frames
          << ", \"preSaveLinf\": " << jsonDouble(r.pre_save_linf)
          << ", \"postLoadLinf\": " << jsonDouble(r.post_load_linf)
          << ", \"postLoadHistRel\": " << jsonDouble(r.post_load_hist_rel)
          << ", \"maxIntermediateLinf\": " << jsonDouble(r.max_intermediate_linf)
          << ", \"maxIntermediateHistRel\": " << jsonDouble(r.max_intermediate_hist_rel)
          << ", \"finalHistRel\": " << jsonDouble(r.final_hist_rel)
          << ", \"splitMassDrift\": "
          << (r.has_mass_drift ? jsonDouble(r.split_mass_drift) : "null")
          << ", \"status\": \"pass\"}";
      if (i + 1 < rows.size()) {
        out << ",";
      }
      out << "\n";
    }
    out << "]}\n";
  }
  if (rank == 0) {
    fs::remove_all(dir);
    std::printf("PASS long_run (np=%d, %zu split checks)\n", size, rows.size());
  }
}

/**
 * \brief Build a FieldState-backed SSI SpectralEvolutionProblem for spinodal_ch.
 * \param grid Global grid.
 * \param dt   Time step.
 * \param exec Execution residency.
 * \param abm  True for ABM (to test explicit refusal), false for SSI.
 * \param comm MPI communicator.
 * \return Tuple `{problem, state}`.
 */
std::pair<std::unique_ptr<alouette::SpectralEvolutionProblem>,
          std::unique_ptr<alouette::FieldState>>
makeFieldStateProblem(const alouette::SpectralGrid& grid, double dt,
                      alouette::ExecutionKind exec, bool abm, MPI_Comm comm) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  alouette::EquationSystem sys("p1_spinodal_eq");
  sys.addField("phi", alouette::FieldLayout::Conserved, 2.0, 0.125)
      .addBulkEnergy(alouette::doubleWellSymmetric("f_sym", "phi", 1.0))
      .addEquation(alouette::cahnHilliard("phi", 1.0, 0.125, "f_sym"));
  std::shared_ptr<alouette::Model> model = alouette::assembleSpectral(sys);
  auto prob = std::make_unique<alouette::SpectralEvolutionProblem>(
      "p1_spinodal", grid, exec, opaque);
  prob->setModel(model, {"phi"});
  alouette::Parameters opts;
  opts.set("dt", dt);
  if (abm) {
    opts.set("order", 3);
    opts.set("correctors", 1);
  }
  prob->setTimeIntegrator(
      abm ? "AdamsBashforthMoulton" : "StabilizedSemiImplicit", opts);
  alouette::StabilizedSemiImplicit layout(grid, *model, dt, opaque,
                                          alouette::FftKind::R2C, exec);
  const auto [nx, ny, nz] = layout.localShape();
  auto state = std::make_unique<alouette::FieldState>(
      grid, exec, nx, ny, nz, layout.localX0(), layout.localY0(),
      layout.localZ0());
  state->addField("phi");
  alouette::Field<double> host("ic", nx, ny, nz);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      const double y = kTwoPi * (layout.localY0() + j) / grid.Ny;
      for (int i = 0; i < nx; ++i) {
        const double x = kTwoPi * (layout.localX0() + i) / grid.Nx;
        host.host(i, j, k) = 0.2 + 0.12 * std::cos(x) * std::sin(y);
      }
    }
  }
  state->current("phi").copyFrom(host);
  state->update();
  prob->initialize(*state);
  return {std::move(prob), std::move(state)};
}

/**
 * \brief Check that FieldState ABM save/load explicitly refuse without mutating state.
 * \param grid Global grid.
 * \param dt   Time step.
 * \param exec Execution residency.
 * \param path Temporary checkpoint path.
 * \param comm MPI communicator.
 */
void checkFieldStateAbmRefusal(const alouette::SpectralGrid& grid, double dt,
                               alouette::ExecutionKind exec,
                               const std::string& path, MPI_Comm comm) {
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  // 1. Loading an SSI checkpoint into assembled ABM must refuse with identity mismatch.
  auto [prob, state] = makeFieldStateProblem(grid, dt, exec, true, comm);
  const auto [nx, ny, nz] = state->localShape();
  alouette::Field<double> before("before", nx, ny, nz);
  before.copyFrom(state->current("phi"));
  bool ssi_into_abm_refused = false;
  try {
    prob->loadStateCheckpoint(path, *state);
  } catch (const std::exception& e) {
    ssi_into_abm_refused =
        std::string(e.what()).find("identity mismatch") != std::string::npos;
  }
  requireAll(ssi_into_abm_refused,
             "FieldState ABM load of SSI checkpoint must refuse", comm);
  requireAll(globalSingleFieldDiff(state->current("phi"), before, comm) == 0.0 &&
                 prob->solver().time() == 0.0,
             "FieldState ABM mismatch refusal mutated state or clock", comm);

  // 2. Legacy (non-assembled) ABM must still refuse state checkpoint save/load.
  {
    auto model = alouette::generated::makeModel("spinodal_ch");
    alouette::SpectralEvolutionProblem legacy_abm("legacy_abm", grid, exec,
                                                  comm);
    legacy_abm.setModel(std::shared_ptr<alouette::Model>(std::move(model)),
                        {"phi"});
    alouette::Parameters lp;
    lp.set("dt", dt);
    lp.set("order", 3);
    legacy_abm.setTimeIntegrator("AdamsBashforthMoulton", lp);
    bool save_refused = false;
    try {
      legacy_abm.saveStateCheckpoint(path + ".legacy_abm.h5", *state);
    } catch (const std::exception& e) {
      save_refused =
          std::string(e.what()).find("legacy models") != std::string::npos;
    }
    bool load_refused = false;
    try {
      legacy_abm.loadStateCheckpoint(path + ".legacy_abm.h5", *state);
    } catch (const std::exception& e) {
      load_refused =
          std::string(e.what()).find("legacy models") != std::string::npos;
    }
    requireAll(save_refused && load_refused,
               "legacy non-assembled ABM state checkpoint must refuse", comm);
  }

  // 3. Assembled ABM save/load round-trip preserves exact continuation.
  const std::string abm_path = path + ".abm_check.h5";
  auto [ref_p, ref_s] = makeFieldStateProblem(grid, dt, exec, true, comm);
  double t = 0.0;
  for (int s = 0; s < 3; ++s) {
    ref_p->solve(*ref_s, t, dt);
    t += dt;
    ref_s->update();
  }
  ref_p->saveStateCheckpoint(abm_path, *ref_s);
  auto [res_p, res_s] = makeFieldStateProblem(grid, dt, exec, true, comm);
  res_p->loadStateCheckpoint(abm_path, *res_s);
  for (int s = 3; s < 5; ++s) {
    ref_p->solve(*ref_s, t, dt);
    res_p->solve(*res_s, t, dt);
    t += dt;
    ref_s->update();
    res_s->update();
  }
  requireAll(globalSingleFieldDiff(res_s->current("phi"), ref_s->current("phi"),
                                   comm) <= 1e-12 &&
                 std::abs(res_p->solver().time() - t) <= 1e-15,
             "assembled FieldState ABM round-trip diverged", comm);
  MPI_Barrier(comm);
  if (rank == 0) {
    std::remove(abm_path.c_str());
  }
}

/**
 * \brief Cross-rank worker saving step-5 state for `ssi`, `abm`, or `fieldstate_ssi`.
 * \param kind Checkpoint mode string.
 * \param path Output HDF5 path.
 * \param comm MPI communicator.
 */
void runCrossSave(const std::string& kind, const std::string& path,
                  MPI_Comm comm) {
  const alouette::SpectralGrid grid(32, 32, 16.0, 16.0);
  constexpr double kDt = 2e-3;
  if (kind == "ssi" || kind == "abm") {
    auto model = alouette::generated::makeModel("spinodal_ch");
    auto solver = makeSolver(grid, *model, kDt, kind == "abm", comm,
                             alouette::ExecutionKind::Host);
    seedModelState(*solver, "spinodal_ch");
    for (int s = 0; s < 5; ++s) {
      solver->step();
    }
    solver->saveCheckpoint(path);
  } else if (kind == "fieldstate_ssi") {
    auto [prob, state] =
        makeFieldStateProblem(grid, kDt, alouette::ExecutionKind::Host, false,
                              comm);
    double t = 0.0;
    for (int s = 0; s < 5; ++s) {
      prob->solve(*state, t, kDt);
      t += kDt;
      state->update();
    }
    prob->saveStateCheckpoint(path, *state);
  } else {
    throw std::invalid_argument("unknown cross_save kind: " + kind);
  }
}

/**
 * \brief Cross-rank worker loading step-5 state, advancing to step 15, and checking parity.
 * \param kind Checkpoint mode string.
 * \param path Input HDF5 path.
 * \param comm MPI communicator.
 */
void runCrossLoad(const std::string& kind, const std::string& path,
                  MPI_Comm comm) {
  const alouette::SpectralGrid grid(32, 32, 16.0, 16.0);
  constexpr double kDt = 2e-3;
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  if (kind == "ssi" || kind == "abm") {
    auto model = alouette::generated::makeModel("spinodal_ch");
    auto ref = makeSolver(grid, *model, kDt, kind == "abm", comm,
                          alouette::ExecutionKind::Host);
    seedModelState(*ref, "spinodal_ch");
    // Per-step continuous reference snapshots (all fields, clock, history).
    std::vector<SolverSnapshot> ref_snaps;
    ref_snaps.reserve(16);
    ref_snaps.push_back(captureSnapshot(*ref));
    for (int s = 1; s <= 15; ++s) {
      ref->step();
      ref_snaps.push_back(captureSnapshot(*ref));
    }
    auto loaded = makeSolver(grid, *model, kDt, kind == "abm", comm,
                             alouette::ExecutionKind::Host);
    const auto info =
        loaded->loadCheckpoint(path, alouette::CheckpointRestartOptions{});
    if (kind == "abm") {
      requireAll(!info.history_reset && info.abm_hist_len == 4,
                 "cross-rank ABM lost saved history", comm);
    }
    // Direct post-load comparison against the continuous reference at step 5:
    // fields allow for cross-decomposition round-off, history slots for the
    // spectral<->real checkpoint round trip.
    const SolverSnapshot loaded_snap = captureSnapshot(*loaded);
    const SnapshotDiff post =
        diffSnapshots(loaded_snap, ref_snaps[5], comm);
    const double post_hist_rel =
        post.hist_linf / std::max(1.0, post.hist_ref_max);
    requireAll(post.field_linf <= 1e-12 && post.field_l2 <= 1e-12 &&
                   post.clock_diff <= 1e-15 && post.hist_meta_equal &&
                   post_hist_rel <= kHistRoundTripRelTol,
               "cross-rank " + kind + " post-load mismatch at np=" +
                   std::to_string(size) +
                   " linf=" + std::to_string(post.field_linf),
               comm);
    double max_drift = post.field_linf;
    double linf = 0.0;
    double l2 = 0.0;
    for (int s = 6; s <= 15; ++s) {
      loaded->step();
      const SolverSnapshot snap = captureSnapshot(*loaded);
      const SnapshotDiff d = diffSnapshots(snap, ref_snaps[s], comm);
      max_drift = std::max(max_drift, d.field_linf);
      if (s == 15) {
        linf = d.field_linf;
        l2 = d.field_l2;
        const double f_diff =
            std::abs(loaded->lyapunov() - ref->lyapunov()) /
            std::max(1.0, std::abs(ref->lyapunov()));
        const double hist_rel = d.hist_linf / std::max(1.0, d.hist_ref_max);
        requireAll(linf <= 1e-13 && l2 <= 1e-13 && f_diff <= 1e-12 &&
                       d.clock_diff <= 1e-15 && d.hist_meta_equal &&
                       hist_rel <= kHistDriftRelTol,
                   "cross-rank " + kind + " diverged at np=" +
                       std::to_string(size),
                   comm);
      }
    }
    if (rank == 0) {
      std::printf("PASS cross_load %s np=%d linf=%.3e max_drift=%.3e\n",
                  kind.c_str(), size, linf, max_drift);
    }
  } else if (kind == "fieldstate_ssi") {
    checkFieldStateAbmRefusal(grid, kDt, alouette::ExecutionKind::Host, path,
                              comm);
    auto [ref_p, ref_s] = makeFieldStateProblem(
        grid, kDt, alouette::ExecutionKind::Host, false, comm);
    const auto [nx, ny, nz] = ref_s->localShape();
    // Per-step continuous reference copies of phi and the clock.
    std::vector<alouette::Field<double>> ref_phi;
    std::vector<double> ref_times;
    ref_phi.reserve(16);
    ref_times.reserve(16);
    double t = 0.0;
    ref_times.push_back(t);
    ref_phi.emplace_back("ref_phi_0", nx, ny, nz);
    ref_phi.back().copyFrom(ref_s->current("phi"));
    for (int s = 1; s <= 15; ++s) {
      ref_p->solve(*ref_s, t, kDt);
      t += kDt;
      ref_s->update();
      ref_times.push_back(t);
      ref_phi.emplace_back("ref_phi_" + std::to_string(s), nx, ny, nz);
      ref_phi.back().copyFrom(ref_s->current("phi"));
    }
    auto [res_p, res_s] = makeFieldStateProblem(
        grid, kDt, alouette::ExecutionKind::Host, false, comm);
    res_p->loadStateCheckpoint(path, *res_s);
    double tr = res_p->solver().time();
    // Direct post-load comparison at step 5.
    const double post_diff =
        globalSingleFieldDiff(ref_phi[5], res_s->current("phi"), comm);
    requireAll(post_diff <= 1e-12 && std::abs(tr - ref_times[5]) <= 1e-15,
               "cross-rank fieldstate_ssi post-load mismatch at np=" +
                   std::to_string(size),
               comm);
    double max_drift = post_diff;
    double diff = 0.0;
    for (int s = 6; s <= 15; ++s) {
      res_p->solve(*res_s, tr, kDt);
      tr += kDt;
      res_s->update();
      const double d =
          globalSingleFieldDiff(ref_phi[s], res_s->current("phi"), comm);
      max_drift = std::max(max_drift, d);
      if (s == 15) {
        diff = d;
        requireAll(diff <= 1e-12 && std::abs(tr - t) <= 1e-15,
                   "cross-rank fieldstate_ssi diverged at np=" +
                       std::to_string(size),
                   comm);
      }
    }
    if (rank == 0) {
      std::printf(
          "PASS cross_load fieldstate_ssi np=%d linf=%.3e max_drift=%.3e\n",
          size, diff, max_drift);
    }
  } else {
    throw std::invalid_argument("unknown cross_load kind: " + kind);
  }
}

/**
 * \brief Subtest D (np=2): late HDF5 failures and rank-local refusals preserve state & ABM history.
 * \param dir  Scratch directory.
 * \param comm MPI communicator.
 */
void runRefusalSubtest(const fs::path& dir, MPI_Comm comm) {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  requireAll(size == 2, "refusals subtest requires np=2", comm);
  if (rank == 0) {
    fs::create_directories(dir);
  }
  MPI_Barrier(comm);

  alouette::generated::FreeEnergy_grain_growth model;
  const alouette::SpectralGrid grid(16, 16, 8.0, 8.0);
  constexpr double kDt = 5e-3;

  auto make_stepped_abm = [&](double bias) {
    auto s = makeSolver(grid, model, kDt, true, comm,
                        alouette::ExecutionKind::Host);
    seedModelState(*s, "grain_growth");
    if (bias != 0.0) {
      auto h = s->stageHostState();
      for (auto& f : h) {
        for (std::size_t i = 0; i < f.size(); ++i) {
          f.data()[i] += bias;
        }
      }
      s->restoreHostState(h, 0.0, "", {}, {});
    }
    for (int st = 0; st < 5; ++st) {
      s->step();
    }
    return s;
  };

  auto check_unchanged_and_history =
      [&](const std::string& label, const std::string& path,
          const alouette::CheckpointRestartOptions& opts,
          const std::string& expected_substr) {
        auto target = make_stepped_abm(0.0);
        auto twin = make_stepped_abm(0.0);
        const SolverSnapshot before = captureSnapshot(*target);
        bool threw = false;
        std::string msg;
        try {
          target->loadCheckpoint(path, opts);
        } catch (const std::exception& e) {
          threw = true;
          msg = e.what();
        }
        requireAll(threw, label + ": expected refusal on all ranks", comm);
        if (!expected_substr.empty()) {
          requireAll(msg.find(expected_substr) != std::string::npos,
                     label + ": unexpected message: " + msg, comm);
        }
        const SolverSnapshot after = captureSnapshot(*target);
        // Direct checks: live fields, clock, and the actual staged ABM history
        // payload must be byte-identical after the refused load.
        requireAll(snapshotsByteEqual(before, after, comm),
                   label + ": live fields/clock mutated after refusal", comm);
        requireAll(historyByteEqual(before, after, comm),
                   label + ": direct ABM history payload mutated after refusal",
                   comm);
        // Behavioral check: advance both the rejected solver and an untouched
        // twin by 3 steps; byte-identical output proves the preserved live
        // history still drives the multistep updates.
        for (int st = 0; st < 3; ++st) {
          target->step();
          twin->step();
        }
        requireAll(snapshotsByteEqual(captureSnapshot(*target),
                                      captureSnapshot(*twin), comm),
                   label + ": behavioral twin advance diverged after refusal",
                   comm);
        if (rank == 0) {
          std::printf(
              "PASS refusal %s (direct: fields/clock/history unchanged; "
              "behavioral: twin advance byte-identical)\n",
              label.c_str());
        }
      };

  // Prepare distinct valid source checkpoint with different state & full ABM history.
  const fs::path base_ckpt = dir / "src_abm.h5";
  {
    auto src = make_stepped_abm(0.15);
    src->saveCheckpoint(base_ckpt.string());
  }

  // 1. Late missing final field u3 (after u0..u2 exist).
  const fs::path miss_u3 = dir / "miss_u3.h5";
  if (rank == 0) {
    fs::copy_file(base_ckpt, miss_u3, fs::copy_options::overwrite_existing);
    H5Handle f(H5Fopen(miss_u3.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose);
    requireLocal(f.get() >= 0 && H5Ldelete(f.get(), "u3", H5P_DEFAULT) >= 0,
                 "delete u3 failed");
  }
  MPI_Barrier(comm);
  check_unchanged_and_history("late_missing_u3", miss_u3.string(), {},
                              "missing dataset");

  // 2. Late NaN in final field u3.
  const fs::path nan_u3 = dir / "nan_u3.h5";
  if (rank == 0) {
    fs::copy_file(base_ckpt, nan_u3, fs::copy_options::overwrite_existing);
    H5Handle f(H5Fopen(nan_u3.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose);
    H5Handle d(H5Dopen2(f.get(), "u3", H5P_DEFAULT), H5Dclose);
    std::vector<double> vals(16 * 16, 0.5);
    vals.back() = std::numeric_limits<double>::quiet_NaN();
    requireLocal(H5Dwrite(d.get(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL,
                          H5P_DEFAULT, vals.data()) >= 0,
                 "write NaN u3 failed");
  }
  MPI_Barrier(comm);
  check_unchanged_and_history("late_nan_u3", nan_u3.string(), {}, "nonfinite");

  // 3. Late missing ABM history slot dataset abm_hist_s0_f3 (after u0..u3 valid).
  const fs::path miss_hist = dir / "miss_abm_hist.h5";
  if (rank == 0) {
    fs::copy_file(base_ckpt, miss_hist, fs::copy_options::overwrite_existing);
    H5Handle f(H5Fopen(miss_hist.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose);
    requireLocal(
        f.get() >= 0 && H5Ldelete(f.get(), "abm_hist_s0_f3", H5P_DEFAULT) >= 0,
        "delete abm_hist_s0_f3 failed");
  }
  MPI_Barrier(comm);
  check_unchanged_and_history("late_missing_abm_hist", miss_hist.string(), {},
                              "");

  // 4. Rank-local dt mismatch on rank 1 only.
  {
    auto target = make_stepped_abm(0.0);
    auto twin = make_stepped_abm(0.0);
    if (rank == 1) {
      target->setDt(2.0 * kDt);
    }
    const SolverSnapshot before = captureSnapshot(*target);
    bool threw = false;
    try {
      target->loadCheckpoint(base_ckpt.string(), {});
    } catch (const std::exception&) {
      threw = true;
    }
    requireAll(threw, "rank_local_dt_mismatch: expected refusal on all ranks",
               comm);
    const SolverSnapshot after = captureSnapshot(*target);
    requireAll(snapshotsByteEqual(before, after, comm),
               "rank_local_dt_mismatch: mutated target", comm);
    requireAll(historyByteEqual(before, after, comm),
               "rank_local_dt_mismatch: direct ABM history payload mutated",
               comm);
    target->setDt(kDt);
    for (int st = 0; st < 3; ++st) {
      target->step();
      twin->step();
    }
    requireAll(snapshotsByteEqual(captureSnapshot(*target),
                                  captureSnapshot(*twin), comm),
               "rank_local_dt_mismatch: ABM history corrupted", comm);
    if (rank == 0) {
      std::printf("PASS refusal rank_local_dt_mismatch\n");
    }
  }

  // 5. Rank-local allow_history_reset mismatch on omitted-history checkpoint.
  const fs::path omitted = dir / "omitted_abm.h5";
  {
    auto unstepped = makeSolver(grid, model, kDt, true, comm,
                                alouette::ExecutionKind::Host);
    seedModelState(*unstepped, "grain_growth");
    unstepped->setTime(5.0 * kDt);
    unstepped->saveCheckpoint(omitted.string());
  }
  alouette::CheckpointRestartOptions asym_opts;
  asym_opts.allow_history_reset = (rank == 0);
  check_unchanged_and_history("rank_local_history_reset_mismatch",
                              omitted.string(), asym_opts,
                              "ranks disagree on shared restart metadata");

  if (rank == 0) {
    fs::remove_all(dir);
  }
}

#ifdef ALOUETTE_HAVE_GPU
/**
 * \brief Subtest C: Host<->Device direct SSI, direct ABM(3,3,1), and FieldState SSI restarts.
 * \param dir       Scratch directory.
 * \param json_path Optional JSON output path.
 * \param comm      MPI communicator.
 */
void runHostDeviceSubtest(const fs::path& dir, const std::string& json_path,
                          MPI_Comm comm) {
  fs::create_directories(dir);
  const alouette::SpectralGrid grid(16, 16, 8.0, 8.0);
  constexpr double kDt = 2e-3;
  auto model = alouette::generated::makeModel("spinodal_ch");

  struct CrossRow {
    std::string mode;
    std::string direction;
    double linf{0.0};
    double l2{0.0};
    bool passed{false};
  };
  std::vector<CrossRow> rows;

  for (const bool abm : {false, true}) {
    const std::string mode = abm ? "direct_abm3" : "direct_ssi";
    auto ref = makeSolver(grid, *model, kDt, abm, comm,
                          alouette::ExecutionKind::Host);
    seedModelState(*ref, "spinodal_ch");
    for (int s = 0; s < 10; ++s) {
      ref->step();
    }
    for (const bool h2d : {true, false}) {
      const auto src_exec = h2d ? alouette::ExecutionKind::Host
                                : alouette::ExecutionKind::Cuda;
      const auto dst_exec = h2d ? alouette::ExecutionKind::Cuda
                                : alouette::ExecutionKind::Host;
      const std::string dir_label = h2d ? "host_to_device" : "device_to_host";
      const fs::path ckpt = dir / (mode + "_" + dir_label + ".h5");
      {
        auto src = makeSolver(grid, *model, kDt, abm, comm, src_exec);
        seedModelState(*src, "spinodal_ch");
        for (int s = 0; s < 5; ++s) {
          src->step();
        }
        src->saveCheckpoint(ckpt.string());
      }
      auto dst = makeSolver(grid, *model, kDt, abm, comm, dst_exec);
      const auto info =
          dst->loadCheckpoint(ckpt.string(), alouette::CheckpointRestartOptions{});
      if (abm) {
        requireAll(!info.history_reset && info.abm_hist_len == 4,
                   "H<->D ABM lost saved history", comm);
      }
      for (int s = 5; s < 10; ++s) {
        dst->step();
      }
      const auto [linf, l2] = globalFieldDiff(*ref, *dst, comm);
      requireAll(linf <= 1e-12 && l2 <= 1e-12,
                 mode + " " + dir_label + " diverged: linf=" +
                     std::to_string(linf),
                 comm);
      rows.push_back({mode, dir_label, linf, l2, true});
    }
  }

  auto [ref_p, ref_s] = makeFieldStateProblem(
      grid, kDt, alouette::ExecutionKind::Host, false, comm);
  double t_ref = 0.0;
  for (int s = 0; s < 10; ++s) {
    ref_p->solve(*ref_s, t_ref, kDt);
    t_ref += kDt;
    ref_s->update();
  }
  for (const bool h2d : {true, false}) {
    const auto src_exec = h2d ? alouette::ExecutionKind::Host
                              : alouette::ExecutionKind::Device;
    const auto dst_exec = h2d ? alouette::ExecutionKind::Device
                              : alouette::ExecutionKind::Host;
    const std::string dir_label = h2d ? "host_to_device" : "device_to_host";
    const fs::path ckpt = dir / ("fieldstate_ssi_" + dir_label + ".h5");
    {
      auto [sp, ss] = makeFieldStateProblem(grid, kDt, src_exec, false, comm);
      double ts = 0.0;
      for (int s = 0; s < 5; ++s) {
        sp->solve(*ss, ts, kDt);
        ts += kDt;
        ss->update();
      }
      sp->saveStateCheckpoint(ckpt.string(), *ss);
    }
    auto [dp, ds] = makeFieldStateProblem(grid, kDt, dst_exec, false, comm);
    dp->loadStateCheckpoint(ckpt.string(), *ds);
    double td = dp->solver().time();
    for (int s = 5; s < 10; ++s) {
      dp->solve(*ds, td, kDt);
      td += kDt;
      ds->update();
    }
    const double linf =
        globalSingleFieldDiff(ref_s->current("phi"), ds->current("phi"), comm);
    requireAll(linf <= 1e-12 && std::abs(td - t_ref) <= 1e-15,
               "fieldstate_ssi " + dir_label + " diverged", comm);
    rows.push_back({"fieldstate_ssi", dir_label, linf, linf, true});
  }

  // FieldState ABM identity-mismatch refusal, legacy refusal, and Device round-trip.
  checkFieldStateAbmRefusal(grid, kDt, alouette::ExecutionKind::Device,
                            (dir / "fieldstate_ssi_device_to_host.h5").string(),
                            comm);

  if (!json_path.empty()) {
    std::ofstream out(json_path);
    requireLocal(static_cast<bool>(out), "cannot open JSON: " + json_path);
    out << "{\n  \"schemaVersion\": 1,\n  \"suite\": \"p1_host_device_restart\",\n"
        << "  \"status\": \"pass\",\n  \"fieldStateAbmRefusedOnDevice\": true,\n"
        << "  \"cases\": [\n";
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto& r = rows[i];
      out << "    {\"mode\": \"" << r.mode << "\", \"direction\": \""
          << r.direction << "\", \"linf\": " << jsonDouble(r.linf)
          << ", \"l2\": " << jsonDouble(r.l2) << ", \"status\": \"pass\"}";
      if (i + 1 < rows.size()) {
        out << ",";
      }
      out << "\n";
    }
    out << "  ]\n}\n";
  }
  fs::remove_all(dir);
  std::printf("PASS host_device (%zu cross-residency checks + ABM refusal)\n",
              rows.size());
}
#endif

/**
 * \brief Driver entry point launching MPI workers via `launcher`.
 * \param self      Path to this executable.
 * \param launcher  Path to `mpiexec`.
 * \param json_path Optional combined JSON output path.
 * \return 0 if all subtests pass, 1 otherwise.
 */
int runDriver(const std::string& self, const std::string& launcher,
              const std::string& json_path) {
  const fs::path scratch = fs::current_path() / "p1_restart_scratch";
  fs::remove_all(scratch);
  fs::create_directories(scratch);

  auto launch = [&](int np, const std::string& args) {
    const std::string cmd = "OMP_NUM_THREADS=1 OMP_PROC_BIND=false \"" +
                            launcher + "\" -np " + std::to_string(np) + " \"" +
                            self + "\" worker " + args;
    const int rc = std::system(cmd.c_str());
    if (rc != 0) {
      throw std::runtime_error("worker failed (rc=" + std::to_string(rc) +
                               "): " + args);
    }
  };

  try {
    const fs::path lr1 = scratch / "long_run_np1.json";
    const fs::path lr2 = scratch / "long_run_np2.json";
    launch(1, "long_run \"" + (scratch / "lr1").string() + "\" \"" +
                  lr1.string() + "\"");
    launch(2, "long_run \"" + (scratch / "lr2").string() + "\" \"" +
                  lr2.string() + "\"");

    struct CrossPair {
      int src;
      int dst;
    };
    const std::vector<CrossPair> pairs = {{1, 2}, {2, 1}, {2, 4}};
    const std::vector<std::string> kinds = {"ssi", "abm", "fieldstate_ssi"};
    std::vector<std::string> cross_records;
    for (const auto& kind : kinds) {
      for (const auto& p : pairs) {
        const fs::path ckpt =
            scratch / ("cross_" + kind + "_" + std::to_string(p.src) + "to" +
                       std::to_string(p.dst) + ".h5");
        launch(p.src, "cross_save " + kind + " \"" + ckpt.string() + "\"");
        launch(p.dst, "cross_load " + kind + " \"" + ckpt.string() + "\"");
        cross_records.push_back("{\"kind\": \"" + kind + "\", \"fromRanks\": " +
                                std::to_string(p.src) + ", \"toRanks\": " +
                                std::to_string(p.dst) + ", \"status\": \"pass\"}");
      }
    }

    launch(2, "refusals \"" + (scratch / "ref").string() + "\"");

    if (!json_path.empty()) {
      auto read_all = [](const fs::path& p) {
        std::ifstream in(p);
        return std::string((std::istreambuf_iterator<char>(in)),
                           std::istreambuf_iterator<char>());
      };
      std::ofstream out(json_path);
      requireLocal(static_cast<bool>(out), "cannot open JSON: " + json_path);
      out << "{\n  \"schemaVersion\": 1,\n  \"suite\": \"p1_restart_protocol\",\n"
          << "  \"status\": \"pass\",\n"
          << "  \"longRunNp1\": " << read_all(lr1) << ",\n"
          << "  \"longRunNp2\": " << read_all(lr2) << ",\n"
          << "  \"crossRank\": [\n";
      for (std::size_t i = 0; i < cross_records.size(); ++i) {
        out << "    " << cross_records[i];
        if (i + 1 < cross_records.size()) {
          out << ",";
        }
        out << "\n";
      }
      out << "  ],\n"
          << "  \"fieldStateAbmRefused\": true,\n"
          << "  \"refusals\": [\n"
          << "    {\"caseId\": \"late_missing_u3\", \"ranks\": 2, \"proof\": \"direct+behavioral\", \"status\": \"pass\"},\n"
          << "    {\"caseId\": \"late_nan_u3\", \"ranks\": 2, \"proof\": \"direct+behavioral\", \"status\": \"pass\"},\n"
          << "    {\"caseId\": \"late_missing_abm_hist\", \"ranks\": 2, \"proof\": \"direct+behavioral\", \"status\": \"pass\"},\n"
          << "    {\"caseId\": \"rank_local_dt_mismatch\", \"ranks\": 2, \"proof\": \"direct+behavioral\", \"status\": \"pass\"},\n"
          << "    {\"caseId\": \"rank_local_history_reset_mismatch\", \"ranks\": 2, \"proof\": \"direct+behavioral\", \"status\": \"pass\"}\n"
          << "  ]\n}\n";
    }
    fs::remove_all(scratch);
    std::printf("PASS: p1_restart_protocol (long_run np1/np2, cross_rank 1->2/2->1/2->4, refusals)\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL driver: %s\n", e.what());
    fs::remove_all(scratch);
    return 1;
  }
}

}  // namespace

/**
 * \brief Entry point for P1.2 restart & refusal verification suite.
 * \param argc Argument count.
 * \param argv Driver flags (`--launcher <mpiexec> [--json <path>]`) or `worker <mode> ...`.
 * \return 0 on pass, non-zero on failure.
 */
int main(int argc, char** argv) {
  if (argc >= 3 && std::string(argv[1]) == "worker") {
    const std::string mode = argv[2];
    alouette::Runtime::init(argc, argv);
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int rc = 0;
    try {
      if (mode == "long_run" && argc >= 4) {
        runLongRunSubtest(argv[3], argc >= 5 ? argv[4] : "", MPI_COMM_WORLD);
      } else if (mode == "cross_save" && argc >= 5) {
        runCrossSave(argv[3], argv[4], MPI_COMM_WORLD);
      } else if (mode == "cross_load" && argc >= 5) {
        runCrossLoad(argv[3], argv[4], MPI_COMM_WORLD);
      } else if (mode == "refusals" && argc >= 4) {
        runRefusalSubtest(argv[3], MPI_COMM_WORLD);
      } else if (mode == "host_device" && argc >= 4) {
#ifdef ALOUETTE_HAVE_GPU
        std::string json_out;
        if (argc >= 6 && std::string(argv[4]) == "--json") {
          json_out = argv[5];
        }
        runHostDeviceSubtest(argv[3], json_out, MPI_COMM_WORLD);
#else
        throw std::runtime_error("host_device requires ALOUETTE_HAVE_GPU");
#endif
      } else {
        throw std::invalid_argument("invalid worker arguments for mode: " +
                                    mode);
      }
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL worker %s [rank %d]: %s\n", mode.c_str(), rank,
                   e.what());
      if (size > 1) {
        MPI_Abort(MPI_COMM_WORLD, 1);
      }
      rc = 1;
    }
    alouette::Runtime::finalize();
    return rc;
  }

  std::string launcher;
  std::string json_path;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--launcher" && i + 1 < argc) {
      launcher = argv[++i];
    } else if (arg == "--json" && i + 1 < argc) {
      json_path = argv[++i];
    }
  }
  if (launcher.empty()) {
    std::fprintf(stderr, "usage: %s --launcher <mpiexec> [--json <path>]\n",
                 argv[0]);
    return 2;
  }
  return runDriver(argv[0], launcher, json_path);
}
