// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file ThermalRveBatch.h
 * \brief Rank-local batched coordination of independent owning Host thermal RVEs.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/problems/ThermalRve.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace alouette {

/**
 * \brief Lifecycle status of one point registered in a `ThermalRveBatch`.
 */
enum class RvePointStatus {
  Pending,     ///< Registered; no persistent plans constructed yet.
  Prepared,    ///< Persistent plans constructed; no active trial.
  TrialActive, ///< A trial is in flight.
  Accepted,    ///< The last trial was committed.
  Discarded,   ///< The last trial was rolled back.
  Failed       ///< The last operation threw or did not converge.
};

/**
 * \brief Wall-clock and resource measurements of one batch run.
 *
 * Times are rank-local wall clocks accumulated by the batch calls. Plan and
 * byte counters are summed over the registered points when `measurements()` is
 * called. `staged_bytes` sums each point's `ThermalRve::transferReport()`:
 * coordinator rollback-snapshot and publication copies of the LATEST trial per
 * point (ThermalRve resets transferReport() at each beginTrial), so the scope
 * is last-trial, not cumulative across trials; FFT and MPI traffic are not
 * included.
 */
struct ThermalRveBatchMeasurements {
  double setup_seconds{0.0};      ///< Wall time accumulated in prepare().
  double advance_seconds{0.0};    ///< Wall time accumulated in advance().
  double homogenize_seconds{0.0}; ///< Wall time accumulated in homogenize().
  std::size_t plan_creations{0};  ///< Summed `ThermalRve::planCreationCount()`.
  std::size_t allocated_bytes{0}; ///< Owning field bytes (current + history).
  std::size_t staged_bytes{0};    ///< Last-trial transferReport() bytes.
  std::size_t group_count{0};     ///< Number of compatibility groups.
  std::size_t scalar_fallback_points{0}; ///< Points in forced singleton groups.
};

/**
 * \brief Coordinate a rank-local set of independent `ThermalRve` points.
 *
 * Every point keeps its own problems, state, plans, and mutable physical
 * history; the batch never shares mutable state between points. Points are
 * grouped by a compatibility key covering grid extents, lengths and offsets,
 * execution space, field layout, the communicator handle, and an optional
 * caller tag. Groups are processed in a deterministic order (groups sorted by
 * key, points sorted by `global_id` inside a group), so every rank derives the
 * same order from the same local point set, independently of insertion order
 * or partitioning.
 *
 * Sharing is limited to what is safe with the current public API: immutable
 * configuration only. Callers may share one resolved equation snapshot across
 * a compatible group and assemble one mutable model per point, as
 * `tests/installed_consumer/sloth_batch.cxx` does. Plan or workspace sharing
 * between points is not attempted, so `plan_creations` matches the scalar
 * baseline; any future sharing must show measured benefit and numerical parity
 * before changing the default path. Points whose state makes sharing unsafe
 * (non-Host execution, borrowed fields, cell-centred or shifted origins) are
 * forced into singleton groups and processed on the scalar path.
 *
 * All point operations are rank-local and independent: each point must run on
 * a size-1 communicator (typically `MPI_COMM_SELF`), enforced at registration
 * with a noncollective `MPI_Comm_size` through the sanctioned opaque
 * `MPI_Comm`/`void*` boundary; distributed points are rejected before any
 * setup. The batch never performs a collective across points. A throwing or
 * non-converged point
 * is recorded as `Failed` with its error message while the remaining points
 * continue; `retry()` re-enters one point from its accepted state with a
 * possibly different step size.
 *
 * Buffer-aliasing invariant: two registered points must never overlap in
 * memory when at least one of them writes through the buffer. Every buffer
 * of every point (owning current/history slabs and borrowed bindings,
 * writable and read-only) is collected as a contiguous Host element range,
 * and any cross-point overlap involving a writable buffer, partial overlaps
 * included, is refused at registration (`std::invalid_argument`) and again
 * before every operation or commit (`std::logic_error`), so a rebind
 * performed through `point(id)` after registration is caught before any
 * point runs. Read-only/read-only overlaps and aliasing inside one point
 * are allowed, and `discard()` never refuses: it remains the recovery path
 * while a conflict exists. The check costs O(n log n) in the number of
 * buffers (address-sorted sweep tracking the two farthest ends of distinct
 * points), never a quadratic per-point comparison.
 *
 * The registered `ThermalRve` objects are borrowed and must outlive the batch.
 * This class does not initialize or finalize MPI or Kokkos.
 */
class ThermalRveBatch final {
 public:
  /**
   * \brief One borrowed point registration.
   */
  struct Point {
    std::uint64_t global_id{0}; ///< Deterministic global point identity.
    ThermalRve* rve{nullptr};   ///< Borrowed coordinator; must outlive the batch.
    std::string group_tag{};    ///< Optional caller key folded into the group key.
  };

  /**
   * \brief Construct an empty batch.
   */
  ThermalRveBatch() = default;

  /**
   * \brief Register points and derive the deterministic group order.
   * \param points Borrowed point registrations in any order.
   * \throws std::invalid_argument On a null `rve`, a duplicate `global_id`, a
   *         shared accepted state, a point whose communicator size is not
   *         1 (distributed points are rejected before any setup), or
   *         cross-point buffer overlaps involving a writable buffer.
   */
  explicit ThermalRveBatch(std::vector<Point> points) {
    std::vector<Entry> entries;
    entries.reserve(points.size());
    std::unordered_set<std::uint64_t> ids;
    std::unordered_set<const FieldState*> states;
    for (const auto& point : points) {
      if (point.rve == nullptr) {
        throw std::invalid_argument(
            "ThermalRveBatch: a null point coordinator is not allowed");
      }
      requireRankLocal(point);
      if (!ids.insert(point.global_id).second) {
        throw std::invalid_argument("ThermalRveBatch: duplicate global point id " +
                                    std::to_string(point.global_id));
      }
      if (!states.insert(&std::as_const(*point.rve).acceptedState()).second) {
        throw std::invalid_argument("ThermalRveBatch: shared accepted state for id " +
                                    std::to_string(point.global_id));
      }
      Entry entry;
      entry.point = point;
      entry.scalar_fallback = sharingUnsafe(*point.rve);
      entry.key = compatibilityKey(point);
      if (entry.scalar_fallback) {
        // Sharing is unsafe for this point: force a unique singleton group so
        // it always runs on the scalar path.
        entry.key += "#scalar:" + std::to_string(point.global_id);
        ++scalar_fallback_points_;
      }
      entries.push_back(std::move(entry));
    }
    std::sort(entries.begin(), entries.end(),
              [](const Entry& a, const Entry& b) {
                if (a.key != b.key) {
                  return a.key < b.key;
                }
                return a.point.global_id < b.point.global_id;
              });
    entries_ = std::move(entries);
    for (std::size_t i = 0; i < entries_.size(); ++i) {
      if (i == 0 || entries_[i].key != entries_[i - 1].key) {
        groups_.emplace_back();
      }
      groups_.back().push_back(i);
      entries_[i].group = groups_.size() - 1;
    }
    validateWritableBuffers(true);
  }

  /// \return Number of registered points.
  std::size_t size() const noexcept { return entries_.size(); }

  /// \return True when no point is registered.
  bool empty() const noexcept { return entries_.empty(); }

  /**
   * \brief Global ids in deterministic processing order.
   * \return Ids sorted by group key, then by `global_id` inside each group.
   */
  std::vector<std::uint64_t> pointIds() const {
    std::vector<std::uint64_t> ids;
    ids.reserve(entries_.size());
    for (const auto& entry : entries_) {
      ids.push_back(entry.point.global_id);
    }
    return ids;
  }

  /// \return Number of compatibility groups.
  std::size_t groupCount() const noexcept { return groups_.size(); }

  /**
   * \brief Number of points in one compatibility group.
   * \param group Group index in `0, groupCount())`.
   * \return Group size.
   * \throws std::out_of_range If `group` is out of bounds.
   */
  std::size_t groupSize(std::size_t group) const {
    return groups_.at(group).size();
  }

  /**
   * \brief Global ids of one compatibility group in processing order.
   * \param group Group index in `0, groupCount())`.
   * \return Ids sorted by `global_id`.
   * \throws std::out_of_range If `group` is out of bounds.
   */
  std::vector<std::uint64_t> groupPointIds(std::size_t group) const {
    const auto& members = groups_.at(group);
    std::vector<std::uint64_t> ids;
    ids.reserve(members.size());
    for (const auto index : members) {
      ids.push_back(entries_[index].point.global_id);
    }
    return ids;
  }

  /**
   * \brief Compatibility group of one point.
   * \param global_id Registered global point identity.
   * \return Group index in `0, groupCount())`.
   * \throws std::out_of_range If `global_id` is not registered.
   */
  std::size_t groupOf(std::uint64_t global_id) const {
    return findEntry(global_id).group;
  }

  /**
   * \brief Whether two points share a compatibility group.
   * \param first Registered global point identity.
   * \param second Registered global point identity.
   * \return True when both points belong to the same group.
   * \throws std::out_of_range If either id is not registered.
   */
  bool sharesGroup(std::uint64_t first, std::uint64_t second) const {
    return findEntry(first).group == findEntry(second).group;
  }

  /**
   * \brief Construct persistent plans for every pending point.
   *
   * Points already prepared, active, or failed are skipped. A point that
   * throws is recorded as `Failed` and does not stop the remaining points.
   * \throws std::logic_error If a rebind after registration introduced a
   *         cross-point buffer overlap involving a writable buffer
   *         (checked before any point runs).
   */
  void prepare() {
    validateWritableBuffers(false);
    const auto start = std::chrono::steady_clock::now();
    for (auto& entry : entries_) {
      if (entry.status != RvePointStatus::Pending) {
        continue;
      }
      try {
        entry.point.rve->prepare();
        entry.status = RvePointStatus::Prepared;
        entry.error.clear();
      } catch (const std::exception& error) {
        fail(entry, error.what());
      }
    }
    setup_seconds_ += elapsedSince(start);
  }

  /**
   * \brief Start a trial on every eligible point.
   *
   * Points in `Pending`, `Prepared`, `Accepted`, or `Discarded` status start a
   * trial (a `Pending` point prepares lazily inside `ThermalRve::beginTrial`).
   * `TrialActive` and `Failed` points are skipped. A point that throws is
   * recorded as `Failed`.
   * \param dt Non-negative finite proposed micro/macro step size; zero
   *         stages a zero-duration trial (see `ThermalRve::beginTrial`).
   * \throws std::logic_error If a rebind after registration introduced a
   *         cross-point buffer overlap involving a writable buffer
   *         (checked before any point runs).
   */
  void beginTrial(double dt) {
    validateWritableBuffers(false);
    for (auto& entry : entries_) {
      if (entry.status == RvePointStatus::TrialActive ||
          entry.status == RvePointStatus::Failed) {
        continue;
      }
      try {
        entry.point.rve->beginTrial(dt);
        entry.status = RvePointStatus::TrialActive;
        entry.error.clear();
      } catch (const std::exception& error) {
        fail(entry, error.what());
      }
    }
  }

  /**
   * \brief Advance every active trial without committing it.
   *
   * A point that throws or reports `converged == false` is recorded as
   * `Failed` and its trial is discarded best-effort so a later `retry()`
   * starts from the accepted state.
   * \param t Trial interval start.
   * \param dt Positive finite trial step.
   * \throws std::logic_error If a rebind after registration introduced a
   *         cross-point buffer overlap involving a writable buffer
   *         (checked before any point runs).
   */
  void advance(double t, double dt) {
    validateWritableBuffers(false);
    const auto start = std::chrono::steady_clock::now();
    for (auto& entry : entries_) {
      if (entry.status != RvePointStatus::TrialActive) {
        continue;
      }
      try {
        entry.advance_report = entry.point.rve->advance(t, dt);
        if (!entry.advance_report.converged ||
            entry.point.rve->trialFailed()) {
          fail(entry, "ThermalRveBatch: advance did not converge for point " +
                          std::to_string(entry.point.global_id));
          discardBestEffort(entry);
        }
      } catch (const std::exception& error) {
        fail(entry, error.what());
        discardBestEffort(entry);
      }
    }
    advance_seconds_ += elapsedSince(start);
  }

  /**
   * \brief Homogenize every active trial without committing it.
   *
   * A point that throws or reports `converged == false` is recorded as
   * `Failed` and its trial is discarded best-effort. Non-converged tensors are
   * never published: `ThermalRve::accept()` alone does not refuse them.
   * \param t Trial interval start.
   * \param dt Non-negative finite trial step.
   * \throws std::logic_error If a rebind after registration introduced a
   *         cross-point buffer overlap involving a writable buffer
   *         (checked before any point runs).
   */
  void homogenize(double t, double dt) {
    validateWritableBuffers(false);
    const auto start = std::chrono::steady_clock::now();
    for (auto& entry : entries_) {
      if (entry.status != RvePointStatus::TrialActive) {
        continue;
      }
      try {
        entry.homogenize_report = entry.point.rve->homogenize(t, dt);
        if (!entry.homogenize_report.converged ||
            entry.point.rve->trialFailed()) {
          fail(entry, "ThermalRveBatch: homogenize did not converge for point " +
                          std::to_string(entry.point.global_id));
          discardBestEffort(entry);
        }
      } catch (const std::exception& error) {
        fail(entry, error.what());
        discardBestEffort(entry);
      }
    }
    homogenize_seconds_ += elapsedSince(start);
  }

  /**
   * \brief Commit every active trial.
   *
   * A point that throws is recorded as `Failed` and its trial is discarded
   * best-effort.
   * \throws std::logic_error If a rebind after registration introduced a
   *         cross-point buffer overlap involving a writable buffer
   *         (checked before any point runs).
   */
  void accept() {
    validateWritableBuffers(false);
    for (auto& entry : entries_) {
      if (entry.status != RvePointStatus::TrialActive) {
        continue;
      }
      try {
        entry.point.rve->accept();
        entry.status = RvePointStatus::Accepted;
        entry.error.clear();
      } catch (const std::exception& error) {
        fail(entry, error.what());
        discardBestEffort(entry);
      }
    }
  }

  /**
   * \brief Roll back every active trial to its accepted state.
   *
   * A point that throws is recorded as `Failed`. This is the recovery
   * path: it runs even while a cross-point buffer conflict exists, so a
   * caller can always roll back and rebind before the next operation.
   */
  void discard() {
    for (auto& entry : entries_) {
      if (entry.status != RvePointStatus::TrialActive) {
        continue;
      }
      try {
        entry.point.rve->discard();
        entry.status = RvePointStatus::Discarded;
      } catch (const std::exception& error) {
        fail(entry, error.what());
      }
    }
  }

  /**
   * \brief Re-enter one point from its accepted state and start a new trial.
   *
   * Any active trial is discarded first, the failure record is cleared, the
   * retry counter is incremented, and `beginTrial(dt)` runs immediately, so
   * the point takes part in the next `advance()`/`homogenize()`/`accept()`
   * calls. The caller may change accepted-state inputs (for example the frozen
   * temperature through `point(id).acceptedState()`) before calling retry.
   * \param global_id Registered global point identity.
   * \param dt Non-negative finite proposed step size for the retried trial.
   * \throws std::out_of_range If `global_id` is not registered.
   * \throws std::logic_error If a rebind after registration introduced a
   *         cross-point buffer overlap involving a writable buffer
   *         (checked before any point runs).
   */
  void retry(std::uint64_t global_id, double dt) {
    Entry& entry = findEntry(global_id);
    validateWritableBuffers(false);
    discardBestEffort(entry);
    entry.error.clear();
    ++entry.retries;
    entry.status = entry.point.rve->prepared() ? RvePointStatus::Prepared
                                               : RvePointStatus::Pending;
    try {
      entry.point.rve->beginTrial(dt);
      entry.status = RvePointStatus::TrialActive;
    } catch (const std::exception& error) {
      fail(entry, error.what());
    }
  }

  /**
   * \brief Lifecycle status of one point.
   * \param global_id Registered global point identity.
   * \return Current status.
   * \throws std::out_of_range If `global_id` is not registered.
   */
  RvePointStatus status(std::uint64_t global_id) const {
    return findEntry(global_id).status;
  }

  /**
   * \brief Last failure message of one point, empty when healthy.
   * \param global_id Registered global point identity.
   * \return Error text of the last failed operation.
   * \throws std::out_of_range If `global_id` is not registered.
   */
  const std::string& pointError(std::uint64_t global_id) const {
    return findEntry(global_id).error;
  }

  /**
   * \brief Number of times one point was retried.
   * \param global_id Registered global point identity.
   * \return Retry counter.
   * \throws std::out_of_range If `global_id` is not registered.
   */
  int pointRetries(std::uint64_t global_id) const {
    return findEntry(global_id).retries;
  }

  /**
   * \brief Last advance report of one point.
   * \param global_id Registered global point identity.
   * \return Report of the most recent `advance()` on this point.
   * \throws std::out_of_range If `global_id` is not registered.
   */
  const SolveReport& advanceReport(std::uint64_t global_id) const {
    return findEntry(global_id).advance_report;
  }

  /**
   * \brief Last homogenize report of one point.
   * \param global_id Registered global point identity.
   * \return Report of the most recent `homogenize()` on this point.
   * \throws std::out_of_range If `global_id` is not registered.
   */
  const SolveReport& homogenizeReport(std::uint64_t global_id) const {
    return findEntry(global_id).homogenize_report;
  }

  /**
   * \brief Mutable access to one point coordinator.
   * \param global_id Registered global point identity.
   * \return The borrowed `ThermalRve`, e.g. for per-point trial inputs.
   * \throws std::out_of_range If `global_id` is not registered.
   */
  ThermalRve& point(std::uint64_t global_id) {
    return *findEntry(global_id).point.rve;
  }

  /**
   * \brief Read-only access to one point coordinator.
   * \param global_id Registered global point identity.
   * \return The borrowed `ThermalRve`.
   * \throws std::out_of_range If `global_id` is not registered.
   */
  const ThermalRve& point(std::uint64_t global_id) const {
    return *findEntry(global_id).point.rve;
  }

  /**
   * \brief Wall-clock and resource measurements of the batch so far.
   * \return Measurements with live plan and byte counters summed over points;
   *         staged_bytes has last-trial scope (see struct documentation).
   */
  ThermalRveBatchMeasurements measurements() const {
    ThermalRveBatchMeasurements result;
    result.setup_seconds = setup_seconds_;
    result.advance_seconds = advance_seconds_;
    result.homogenize_seconds = homogenize_seconds_;
    result.group_count = groups_.size();
    result.scalar_fallback_points = scalar_fallback_points_;
    for (const auto& entry : entries_) {
      result.plan_creations += entry.point.rve->planCreationCount();
      // Last-trial scope: ThermalRve resets transferReport() at beginTrial.
      result.staged_bytes += entry.point.rve->transferReport().bytes_staged;
      const FieldState& state = std::as_const(*entry.point.rve).acceptedState();
      for (const auto& name : state.fieldNames()) {
        result.allocated_bytes += state.current(name).size() * sizeof(double);
        if (state.hasHistory(name)) {
          result.allocated_bytes += state.previous(name).size() * sizeof(double);
        }
      }
    }
    return result;
  }

  /**
   * \brief Compatibility key of one point registration.
   *
   * The key covers the execution space, the communicator handle, the grid
   * extents, local slab, global offsets, domain lengths, origins, the field
   * layout (names, history, ownership), and the caller `group_tag`. Doubles
   * are formatted with `%.17g` so distinct values never collide.
   * \param point Point registration to key.
   * \return Deterministic key string.
   */
  static std::string compatibilityKey(const Point& point) {
    const FieldState& state = std::as_const(*point.rve).acceptedState();
    const auto& g = state.geometry();
    std::string key =
        "exec:" + std::to_string(static_cast<int>(state.execution()));
    key += ";comm:";
    {
      char buffer[32];
      std::snprintf(buffer, sizeof(buffer), "%p", point.rve->mpiComm());
      key += buffer;
    }
    key += ";grid:" + std::to_string(g.nx) + "," + std::to_string(g.ny) + "," +
           std::to_string(g.nz) + "," + std::to_string(g.local_nx) + "," +
           std::to_string(g.local_ny) + "," + std::to_string(g.local_nz) + "," +
           std::to_string(g.ox0) + "," + std::to_string(g.oy0) + "," +
           std::to_string(g.oz0);
    key += ";length:" + formatDouble(g.lx) + "," + formatDouble(g.ly) + "," +
           formatDouble(g.lz);
    key += ";origin:" + formatDouble(g.x_origin) + "," +
           formatDouble(g.y_origin) + "," + formatDouble(g.z_origin) +
           (g.cell_centered ? ",cell" : ",vertex");
    key += ";fields:";
    for (const auto& name : state.fieldNames()) {
      key += name;
      key += state.hasHistory(name) ? ":history" : ":current";
      key += state.isBorrowed(name) ? ":borrowed" : ":owning";
      key += ";";
    }
    key += "tag:" + point.group_tag;
    return key;
  }

  /**
   * \brief Whether sharing a group is unsafe for one point.
   *
   * Non-Host execution, borrowed field buffers, and cell-centred or shifted
   * origins alias caller memory or leave the owning Host path, so such points
   * are always forced into singleton scalar-fallback groups.
   * \param rve Point coordinator to classify.
   * \return True when the point must run on the scalar path.
   */
  static bool sharingUnsafe(const ThermalRve& rve) {
    const FieldState& state = rve.acceptedState();
    if (state.execution() != ExecutionKind::Host) {
      return true;
    }
    const auto& g = state.geometry();
    if (g.cell_centered || g.x_origin != 0.0 || g.y_origin != 0.0 ||
        g.z_origin != 0.0) {
      return true;
    }
    for (const auto& name : state.fieldNames()) {
      if (state.isBorrowed(name)) {
        return true;
      }
    }
    return false;
  }

  /**
   * \brief Deterministic per-point initialization seed.
   *
   * SplitMix64 derivation matching the SLOTH `AlouetteThermalRvePool`
   * per-point branch, so a point keeps the same microstructure seed when its
   * partition or rank changes.
   * \param global_seed Caller-wide deterministic seed.
   * \param global_id Global point identity.
   * \return Seed depending only on (`global_seed`, `global_id`).
   */
  static std::uint64_t pointSeed(std::uint64_t global_seed,
                                 std::uint64_t global_id) noexcept {
    return splitmix64(splitmix64(global_seed) ^
                      splitmix64(global_id + 0x9e3779b97f4a7c15ULL));
  }

 private:
  /**
   * \brief Bookkeeping record of one registered point.
   */
  struct Entry {
    Point point{};                                  ///< Borrowed registration.
    std::string key{};                              ///< Compatibility key.
    bool scalar_fallback{false};                    ///< Forced singleton flag.
    RvePointStatus status{RvePointStatus::Pending}; ///< Lifecycle status.
    std::string error{};                            ///< Last failure message.
    int retries{0};                                 ///< Retry counter.
    SolveReport advance_report{};                   ///< Last advance report.
    SolveReport homogenize_report{};                ///< Last homogenize report.
    std::size_t group{0};                           ///< Group index.
  };

  /**
   * \brief Reject a point whose communicator is not rank-local.
   *
   * Uses the noncollective `MPI_Comm_size`, so registration never enters a
   * collective; distributed points are refused before any setup.
   * \param point Point registration to validate.
   * \throws std::invalid_argument If the communicator size is not 1.
   */
  static void requireRankLocal(const Point& point) {
    const int comm_size = ExecutionContext(point.rve->mpiComm()).size();
    if (comm_size != 1) {
      throw std::invalid_argument(
          "ThermalRveBatch: point " + std::to_string(point.global_id) +
          " runs on a communicator of size " + std::to_string(comm_size) +
          "; only rank-local size-1 communicators (MPI_COMM_SELF) are"
          " supported");
    }
  }

  /**
   * \brief Mutable lookup of one point record.
   * \param global_id Registered global point identity.
   * \return Reference to the record.
   * \throws std::out_of_range If `global_id` is not registered.
   */
  Entry& findEntry(std::uint64_t global_id) {
    for (auto& entry : entries_) {
      if (entry.point.global_id == global_id) {
        return entry;
      }
    }
    throw std::out_of_range("ThermalRveBatch: unknown global point id " +
                            std::to_string(global_id));
  }

  /**
   * \brief Read-only lookup of one point record.
   * \param global_id Registered global point identity.
   * \return Const reference to the record.
   * \throws std::out_of_range If `global_id` is not registered.
   */
  const Entry& findEntry(std::uint64_t global_id) const {
    for (const auto& entry : entries_) {
      if (entry.point.global_id == global_id) {
        return entry;
      }
    }
    throw std::out_of_range("ThermalRveBatch: unknown global point id " +
                            std::to_string(global_id));
  }

  /**
   * \brief Record a point failure.
   * \param entry Point record to mark.
   * \param message Failure text.
   */
  static void fail(Entry& entry, const std::string& message) {
    entry.status = RvePointStatus::Failed;
    entry.error = message;
  }

  /**
   * \brief Discard an active trial without propagating errors.
   * \param entry Point record whose trial is discarded best-effort.
   */
  static void discardBestEffort(Entry& entry) noexcept {
    if (!entry.point.rve->trialActive()) {
      return;
    }
    try {
      entry.point.rve->discard();
    } catch (...) {
    }
  }

  /**
   * \brief Half-open element range of one buffer of one point.
   */
  struct BufferSpan {
    const double* lo{};       ///< First element (inclusive).
    const double* hi{};       ///< One past the last element.
    std::uint64_t point{};    ///< Identity of the owning point.
    bool writable{};          ///< Whether this point writes through it.
    std::string label{};      ///< Diagnostic origin of the range.
  };

  /**
   * \brief Append the element range of one field buffer to `spans`.
   *
   * Batch fields are contiguous Host slabs, so the range is `hostData()`
   * to `hostData() + size()`; the const overload also serves read-only
   * borrowed fields. Device-resident and empty fields cannot alias another
   * point's Host buffer and are skipped.
   *
   * \param field Field whose storage is measured.
   * \param label Diagnostic origin of the range.
   * \param point Identity of the owning point.
   * \param spans Output list, appended in place.
   */
  static void appendSpan(const Field<double>& field, const std::string& label,
                         std::uint64_t point, std::vector<BufferSpan>& spans) {
    if (field.residency() != FieldResidency::Host || field.size() == 0) {
      return;
    }
    const double* lo = field.hostData();
    spans.push_back({lo, lo + field.size(), point, field.writable(), label});
  }

  /**
   * \brief Append every buffer range of one state to `spans`.
   * \param state Accepted or working state of one point.
   * \param point Identity of the owning point.
   * \param spans Output list, appended in place.
   */
  static void appendSpans(const FieldState& state, std::uint64_t point,
                          std::vector<BufferSpan>& spans) {
    for (const auto& name : state.fieldNames()) {
      const std::string origin =
          "point " + std::to_string(point) + " field '" + name + "'";
      appendSpan(state.current(name), origin, point, spans);
      if (state.hasHistory(name)) {
        appendSpan(state.previous(name), origin + " (history)", point, spans);
      }
    }
  }

  /**
   * \brief Two farthest one-past-the-end addresses of distinct points.
   *
   * Tracks the top two distinct points by farthest end among the spans
   * offered so far, which answers "farthest end among points other than X"
   * without comparing spans pairwise.
   */
  struct FarthestEnds {
    const double* hi[2] = {nullptr, nullptr};  ///< Farthest ends, descending.
    std::uint64_t point[2] = {0, 0};           ///< Owning point of each end.
  };

  /**
   * \brief Farthest offered end whose point differs from `point`.
   * \param ends Tracker to query.
   * \param point Point to exclude.
   * \param other Output identity of the point owning the returned end.
   * \return The farthest end of another point, or null when none was offered.
   */
  static const double* farthestOther(const FarthestEnds& ends,
                                     std::uint64_t point, std::uint64_t& other) {
    if (ends.hi[0] != nullptr && ends.point[0] != point) {
      other = ends.point[0];
      return ends.hi[0];
    }
    if (ends.hi[1] != nullptr && ends.point[1] != point) {
      other = ends.point[1];
      return ends.hi[1];
    }
    return nullptr;
  }

  /**
   * \brief Offer one span end to the tracker.
   * \param ends Tracker to update.
   * \param hi One-past-the-end address of the offered span.
   * \param point Identity of the owning point.
   */
  static void offerEnd(FarthestEnds& ends, const double* hi,
                       std::uint64_t point) {
    const std::less<const double*> less;
    for (int slot = 0; slot < 2 && ends.hi[slot] != nullptr; ++slot) {
      if (ends.point[slot] == point) {
        if (less(ends.hi[slot], hi)) {
          ends.hi[slot] = hi;
        }
        if (slot == 1 && less(ends.hi[0], ends.hi[1])) {
          std::swap(ends.hi[0], ends.hi[1]);
          std::swap(ends.point[0], ends.point[1]);
        }
        return;
      }
    }
    if (ends.hi[0] == nullptr || less(ends.hi[0], hi)) {
      ends.hi[1] = ends.hi[0];
      ends.point[1] = ends.point[0];
      ends.hi[0] = hi;
      ends.point[0] = point;
    } else if (ends.hi[1] == nullptr || less(ends.hi[1], hi)) {
      ends.hi[1] = hi;
      ends.point[1] = point;
    }
  }

  /**
   * \brief Refuse cross-point overlaps that involve a writable buffer.
   *
   * Read-only/read-only overlaps and aliasing inside one point are allowed.
   * Runs in O(n log n) over the n collected spans: spans are sorted by start
   * address, then one sweep tracks the two farthest ends of distinct points
   * over all spans and over writable spans, which answers whether an earlier
   * span of another point still reaches into the current span.
   *
   * \param spans Buffer spans in any order.
   * \param registration True when called from the constructor.
   * \throws std::invalid_argument On a conflict present at registration.
   * \throws std::logic_error On a conflict introduced after registration.
   */
  static void requireNoConflict(std::vector<BufferSpan>& spans,
                                bool registration) {
    const std::less<const double*> less;
    std::sort(spans.begin(), spans.end(),
              [&](const BufferSpan& a, const BufferSpan& b) {
                if (less(a.lo, b.lo)) {
                  return true;
                }
                if (less(b.lo, a.lo)) {
                  return false;
                }
                return less(a.hi, b.hi);
              });
    FarthestEnds all{};
    FarthestEnds writers{};
    for (const auto& span : spans) {
      std::uint64_t otherAll = 0;
      std::uint64_t otherWriters = 0;
      const double* reachedAll = farthestOther(all, span.point, otherAll);
      const double* reachedWriters =
          farthestOther(writers, span.point, otherWriters);
      const bool hitAll = reachedAll != nullptr && less(span.lo, reachedAll);
      const bool hitWriters =
          reachedWriters != nullptr && less(span.lo, reachedWriters);
      if ((span.writable && hitAll) || hitWriters) {
        const std::uint64_t other = hitWriters ? otherWriters : otherAll;
        const std::string message =
            "ThermalRveBatch: cross-point buffer overlap involving a writable"
            " buffer: " + span.label + " overlaps a buffer of point " +
            std::to_string(other);
        if (registration) {
          throw std::invalid_argument(message);
        }
        throw std::logic_error(message);
      }
      offerEnd(all, span.hi, span.point);
      if (span.writable) {
        offerEnd(writers, span.hi, span.point);
      }
    }
  }

  /**
   * \brief Re-validate the cross-point buffer-aliasing invariant.
   *
   * Collects the buffer ranges of every point's accepted state, plus its
   * working state while a trial is active, and refuses any cross-point
   * overlap that involves a writable buffer. Called at registration and
   * before every operation except `discard()`, so a rebind performed through
   * `point(id)` after registration is rejected before any operation or commit
   * runs; `discard()` stays available as the recovery path while a conflict
   * exists.
   *
   * \param registration True when called from the constructor.
   * \throws std::invalid_argument On a conflict present at registration.
   * \throws std::logic_error On a conflict introduced after registration.
   */
  void validateWritableBuffers(bool registration) const {
    std::vector<BufferSpan> spans;
    for (const auto& entry : entries_) {
      const ThermalRve& rve = std::as_const(*entry.point.rve);
      appendSpans(rve.acceptedState(), entry.point.global_id, spans);
      if (rve.trialActive()) {
        appendSpans(rve.trialState(), entry.point.global_id, spans);
      }
    }
    requireNoConflict(spans, registration);
  }

  /**
   * \brief Wall-clock seconds since a start timestamp.
   * \param start Earlier `steady_clock` timestamp.
   * \return Elapsed seconds.
   */
  static double elapsedSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
        .count();
  }

  /**
   * \brief Exact round-trip formatting of a double for key building.
   * \param value Value to format.
   * \return `%.17g` representation.
   */
  static std::string formatDouble(double value) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    return buffer;
  }

  /**
   * \brief SplitMix64 finalizer used for deterministic seed derivation.
   * \param x Input word.
   * \return Mixed word.
   */
  static std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  std::vector<Entry> entries_;                   ///< Points in processing order.
  std::vector<std::vector<std::size_t>> groups_; ///< Group members by entry index.
  double setup_seconds_{0.0};                    ///< Accumulated prepare() time.
  double advance_seconds_{0.0};                  ///< Accumulated advance() time.
  double homogenize_seconds_{0.0};               ///< Accumulated homogenize() time.
  std::size_t scalar_fallback_points_{0};        ///< Forced singleton points.
};

}  // namespace alouette
