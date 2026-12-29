// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file PeriodicRunner.h
 * \brief Shared periodic CLI plumbing (FFT parsing, collective JSON I/O, means, stepping).
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Field.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/io/Output.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <nlohmann/json.hpp>

#include <span>
#include <string>
#include <vector>

namespace alouette::cli {

/** \brief Common CLI options shared by periodic phase-field driver subcommands. */
struct PeriodicCliOptions {
  long steps = 100;               ///< Number of time steps to execute.
  double dt = 1e-3;               ///< Time step size.
  std::string out_dir = "out";    ///< Output directory for snapshots and manifests.
  long snap_every = 0;            ///< Snapshot cadence in steps (0 disables periodic frames).
  std::string restart_path;       ///< Optional checkpoint path to restart from.
  std::string checkpoint_path;    ///< Optional checkpoint path to write.
  long checkpoint_every = 0;      ///< Checkpoint cadence (0 writes once after the loop).
  std::string format_name = "ascii";  ///< Output format token passed to `parseOutputFormat`.
  std::string fft_name = "r2c";   ///< FFT representation token passed to `parseFftKind`.
};

/** \brief Parse shared periodic driver flags (`--steps`, `--dt`, `--out`,
 *         `--snapshot-every`, `--restart`, `--checkpoint`,
 *         `--checkpoint-every`, `--format`, `--fft`) at `argv[index]`.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \param index Current option index, advanced past consumed value tokens on match.
 * \param opts Periodic CLI options updated on match.
 * \return True if `argv[index]` matched a shared periodic flag; false otherwise.
 * \throws std::invalid_argument On missing or invalid option values.
 */
bool tryParsePeriodicFlag(int argc, char** argv, int& index,
                          PeriodicCliOptions& opts);

/** \brief Options governing the shared periodic time-stepping loop. */
struct PeriodicLoopOptions {
  long steps = 0;               ///< Number of time steps to execute.
  long snapshot_every = 0;      ///< Snapshot cadence in steps (0 disables periodic frames).
  std::string checkpoint_path;  ///< Optional checkpoint file path.
  long checkpoint_every = 0;    ///< Checkpoint cadence (0 writes once after the loop).
};

/** \brief Parse `--fft` option value (`c2c` or `r2c`).
 * \param value Token supplied to `--fft`.
 * \return Selected FFT representation.
 * \throws std::invalid_argument On any value other than `c2c` or `r2c`.
 */
alouette::FftKind parseFftKind(const std::string& value);

/** \brief Collectively open and parse a JSON file across all MPI ranks.
 * \param path Filesystem path to the JSON file.
 * \param comm Opaque MPI communicator (null resolves to `Runtime::mpiComm()`).
 * \return Parsed JSON value.
 * \throws std::invalid_argument If any rank cannot open or parse the JSON file.
 */
nlohmann::json collectiveReadJson(const std::string& path, void* comm = nullptr);

/** \brief Compute global spatial means of the first `count` solver state fields.
 * \param solver Constructed periodic solver holding the state fields.
 * \param count Number of leading fields to reduce.
 * \param comm Opaque MPI communicator (null uses `solver.mpiComm()` / `Runtime::mpiComm()`).
 * \return Vector of `count` global field means.
 * \throws std::invalid_argument If `count` is negative or exceeds `solver.nFields()`.
 */
std::vector<double> computeFieldMeans(
    const alouette::StabilizedSemiImplicit& solver, int count,
    void* comm = nullptr);

/** \brief Record global CUDA host/device transfer counters into a driver JSON object.
 * \param driver_json Manifest driver JSON object updated with `field_io` on CUDA runs.
 * \param solver Constructed periodic solver.
 * \param series Snapshot series whose staging byte counter is recorded.
 * \param transfers_before_io Baseline transfer counters captured before I/O.
 * \param comm Opaque MPI communicator (null uses `solver.mpiComm()` / `Runtime::mpiComm()`).
 */
void recordCudaFieldIo(nlohmann::json& driver_json,
                          const alouette::StabilizedSemiImplicit& solver,
                          const alouette::OutputSeries& series,
                          const alouette::FieldTransfers& transfers_before_io,
                          void* comm = nullptr);

/** \brief Build non-owning references to all solver state fields in layout order.
 * \param solver Constructed periodic solver.
 * \return Vector of `std::cref` views over `solver.field(0..nFields()-1)`.
 */
alouette::ConstFields solverStateViews(
    const alouette::StabilizedSemiImplicit& solver);

/** \brief Probe and register supported derived model fields on an `OutputSeries`.
 * \param series Snapshot series receiving supported derived fields.
 * \param solver Constructed periodic solver.
 * \param model Model queried via `Model::derivedField`.
 * \param state_views Non-owning views of `solver` state fields.
 * \param candidates Candidate derived array names to probe.
 * \param copy_state_for_probe Copy CUDA state to Host staging before probing when true.
 * \return Names of derived fields accepted by `model` and registered on `series`.
 */
std::vector<std::string> registerDerivedFields(
    alouette::OutputSeries& series,
    const alouette::StabilizedSemiImplicit& solver,
    const alouette::Model& model,
    const alouette::ConstFields& state_views,
    std::span<const char* const> candidates,
    bool copy_state_for_probe);

/** \brief Execute the shared periodic time-stepping, snapshot, and checkpoint loop.
 * \param solver Periodic solver to advance.
 * \param series Output series used for periodic snapshots.
 * \param options Step count, snapshot cadence, and checkpoint configuration.
 * \return Number of completed steps.
 */
long runPeriodicLoop(alouette::StabilizedSemiImplicit& solver,
                       alouette::OutputSeries& series,
                       const PeriodicLoopOptions& options);

}  // namespace alouette::cli
