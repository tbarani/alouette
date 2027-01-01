// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file PostProcessing.h
 * \brief Post-processing hooks, HDF5 FieldState persistence, and built-in observers.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Field.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/io/Output.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace alouette {

/**
 * \brief Metadata recovered from a `FieldState` HDF5 checkpoint file.
 */
struct FieldStateCheckpointInfo {
  double time{0.0};  ///< Simulation time stored in the checkpoint.
  double dt{0.0};  ///< Time-step size stored in the checkpoint.
  int nx{0};  ///< Global extent along axis 0.
  int ny{0};  ///< Global extent along axis 1.
  int nz{1};  ///< Global extent along axis 2.
  double lx{0.0};  ///< Global domain length along axis 0.
  double ly{0.0};  ///< Global domain length along axis 1.
  double lz{1.0};  ///< Global domain length along axis 2.
  std::vector<std::string> field_names;  ///< Stored field names in insertion order.
  std::vector<std::string> history_fields;  ///< Names with saved `previous` datasets.
  Parameters metrics;  ///< Solver metrics saved alongside the state.
  int format_version{0};  ///< Format version recovered from file (1 or 2).
  bool cell_centered{false};  ///< True for cell-centered BoundaryGrid geometry.
  double x_origin{0.0};  ///< Global origin along axis 0.
  double y_origin{0.0};  ///< Global origin along axis 1.
  double z_origin{0.0};  ///< Global origin along axis 2.
  int abm_hist_len{0};  ///< Saved ABM history slot depth (0 when absent).
  double abm_last_h{-1.0};  ///< Substep spacing shared by saved ABM slots (-1 when absent).
  int abm_hist_fields{0};  ///< Number of solver fields in saved ABM history (0 when absent).
};

/**
 * \brief Write a full `FieldState` (`current` and `previous` buffers) to HDF5.
 *
 * Uses parallel HDF5 (`H5Pset_fapl_mpio`) with `alouette_field_state` format
 * version 2, storing `(nz, ny, nx)` C-order datasets under `current/<name>` and
 * `previous/<name>` plus geometry metadata (`cell_centered`, origins) and
 * optional ABM history attributes (`abm_hist_len = 0`), written atomically via
 * `path + ".tmp"`. Device-resident fields are staged to Host automatically.
 *
 * COLLECTIVE: ranks must agree on path, global geometry, ordered field and
 * history names, time, step size and metrics. Local slabs may differ.
 *
 * \param path     Destination HDF5 file path.
 * \param state    Field state to persist.
 * \param t        Current simulation time (must be finite).
 * \param dt       Current time-step size (must be finite).
 * \param metrics  Optional metrics serialized into the `metrics_json` attribute.
 * \param mpi_comm Opaque MPI communicator (`void*`), or `nullptr` for `MPI_COMM_WORLD`.
 * \throws std::invalid_argument If ranks disagree on shared metadata or path.
 * \throws std::runtime_error On collective preflight failure (empty path or
 *         state, invalid time, step size or geometry).
 * \throws std::runtime_error Collectively on a field shape mismatch, staging,
 *         directory, HDF5, close, or rename failure.
 */
void saveFieldStateH5(const std::string& path, const FieldState& state,
                         double t, double dt, const Parameters& metrics = {},
                         void* mpi_comm = nullptr);

/**
 * \brief Load a `FieldState` HDF5 checkpoint transactionally.
 *
 * Accepts format versions 1 (legacy periodic/unversioned origin metadata) and
 * 2 (validating `cell_centered` and global origins). Validates format metadata,
 * global geometry, field names, history presence, every `(nz, ny, nx)` dataset
 * shape, and finiteness of all staged buffers before mutating `state`. Data are
 * staged into temporary buffers and copied into `state` (supporting Host and
 * Device residency) only after every rank completes validation and closes HDF5.
 *
 * COLLECTIVE: every rank of `mpi_comm` must supply the same path.
 *
 * \param path     Source HDF5 file path.
 * \param state    Target field state whose layout must match the file.
 * \param mpi_comm Opaque MPI communicator (`void*`), or `nullptr` for `MPI_COMM_WORLD`.
 * \return Recovered checkpoint metadata and saved metrics.
 * \throws std::invalid_argument If `path` is empty or differs between ranks.
 * \throws std::runtime_error Collectively on missing/malformed file, schema or
 *         layout mismatch, non-finite payload, or HDF5 read failure (leaving
 *         `state` unchanged).
 */
FieldStateCheckpointInfo loadFieldStateH5(const std::string& path,
                                             FieldState& state,
                                             void* mpi_comm = nullptr);

/**
 * \brief Abstract post-processing action executed on a `FieldState` snapshot.
 */
class PostProcessing {
 public:
  /**
   * \brief Virtual default destructor.
   */
  virtual ~PostProcessing() = default;

  /**
   * \brief Return a human-readable identifier for this post-processing action.
   * \return Action name.
   */
  virtual std::string name() const = 0;

  /**
   * \brief Execute this action on the current state and solver metrics.
   * \param state   Current field state.
   * \param t       Current simulation time.
   * \param dt      Current time-step size.
   * \param metrics Solver metrics emitted for this step.
   */
  virtual void execute(const FieldState& state, double t, double dt,
                       const Parameters& metrics) = 0;
};

/**
 * \brief Periodic VTI/PVTI snapshot writer backed by `OutputSeries`.
 *
 * Lazily opens an `OutputSeries` matching `state.geometry()` on its first
 * write and stages fields into owned Host snapshot buffers so both Host and
 * Device `FieldState` instances work across single- and multi-rank runs.
 */
class VtiPostProcessing final : public PostProcessing {
 public:
  /**
   * \brief Construct a VTI/PVTI post-processing action.
   * \param out_dir  Output directory (created lazily by rank 0).
   * \param label    File stem for `.vti`/`.pvti` frames and the `.pvd` collector.
   * \param fields   Ordered list of `FieldState` field names to write.
   * \param every    Write cadence in calls (`>= 1`).
   * \param mpi_comm Opaque MPI communicator (`void*`), or `nullptr` for `MPI_COMM_WORLD`.
   * \throws std::invalid_argument If `out_dir`/`label` is empty, `fields` is empty,
   *         contains an empty/duplicate name, or `every < 1`.
   */
  VtiPostProcessing(std::string out_dir, std::string label,
                    std::vector<std::string> fields, int every = 1,
                    void* mpi_comm = nullptr);

  /// \copydoc PostProcessing::name
  std::string name() const override;

  /// \copydoc PostProcessing::execute
  void execute(const FieldState& state, double t, double dt,
               const Parameters& metrics) override;

  /**
   * \brief Write one frame immediately, outside the periodic cadence.
   *
   * Does not advance the internal step counter, so the every-cadence of
   * subsequent execute() calls is unchanged. Intended for drivers that emit
   * an initial-state frame after initialization and before the first step.
   * COLLECTIVE: every rank of the construction communicator must call it.
   * \param state Field state to snapshot.
   * \param t     Time recorded with the frame.
   */
  void writeInitialFrame(const FieldState& state, double t);

 private:
  // Shared write path for execute() and writeInitialFrame().
  void writeFrame(const FieldState& state, double t);

  std::string out_dir_;
  std::string label_;
  std::vector<std::string> fields_;
  int every_{1};
  void* mpi_comm_{nullptr};
  int step_count_{0};
  std::vector<std::unique_ptr<Field<double>>> host_snapshots_;
  std::unique_ptr<OutputSeries> series_;
};

/**
 * \brief Periodic parallel-HDF5 `FieldState` checkpoint writer.
 */
class CheckpointPostProcessing final : public PostProcessing {
 public:
  /**
   * \brief Construct a checkpoint post-processing action.
   * \param path     Destination HDF5 file path.
   * \param every    Write cadence in calls (`>= 1`).
   * \param mpi_comm Opaque MPI communicator (`void*`), or `nullptr` for `MPI_COMM_WORLD`.
   * \throws std::invalid_argument If `path` is empty or `every < 1`.
   */
  CheckpointPostProcessing(std::string path, int every = 1,
                           void* mpi_comm = nullptr);

  /// \copydoc PostProcessing::name
  std::string name() const override;

  /// \copydoc PostProcessing::execute
  void execute(const FieldState& state, double t, double dt,
               const Parameters& metrics) override;

 private:
  std::string path_;
  int every_{1};
  void* mpi_comm_{nullptr};
  int step_count_{0};
};

/**
 * \brief Periodic CSV diagnostics logger for global field statistics and metrics.
 *
 * For each selected field (or all fields in `state` when `fields` is empty),
 * records the global volume integral (`<f>_mass`), global minimum (`<f>_min`),
 * and global maximum (`<f>_max`) across all MPI ranks, followed by all numeric
 * entries (`double` or `int`) present in `metrics`. Rank 0 writes the header
 * once and appends one row per output call.
 */
class CsvDiagnosticsPostProcessing final : public PostProcessing {
 public:
  /**
   * \brief Construct a CSV diagnostics post-processing action.
   * \param csv_path Destination CSV file path.
   * \param fields   Field names to summarize (empty selects all fields in `state`).
   * \param mpi_comm Opaque MPI communicator (`void*`), or `nullptr` for `MPI_COMM_WORLD`.
   * \param every    Write cadence in calls (`>= 1`).
   * \throws std::invalid_argument If `csv_path` is empty or `every < 1`.
   */
  CsvDiagnosticsPostProcessing(std::string csv_path,
                               std::vector<std::string> fields = {},
                               void* mpi_comm = nullptr, int every = 1);

  /// \copydoc PostProcessing::name
  std::string name() const override;

  /// \copydoc PostProcessing::execute
  void execute(const FieldState& state, double t, double dt,
               const Parameters& metrics) override;

 private:
  std::string csv_path_;
  std::vector<std::string> fields_;
  void* mpi_comm_{nullptr};
  int every_{1};
  int step_count_{0};
  bool header_written_{false};
  std::vector<std::string> header_fields_;
  std::vector<std::string> header_metric_keys_;
};

/**
 * \brief Callback-backed post-processing action.
 */
class FunctionPostProcessing final : public PostProcessing {
 public:
  /// Callback signature matching `PostProcessing::execute`.
  using Callback = std::function<void(const FieldState& state, double t,
                                      double dt, const Parameters& metrics)>;

  /**
   * \brief Construct from a name and callable.
   * \param name Non-empty display name for this hook.
   * \param fn   Non-empty callback invoked on `execute()`.
   * \throws std::invalid_argument If `name` or `fn` is empty.
   */
  FunctionPostProcessing(std::string name, Callback fn);

  /// \copydoc PostProcessing::name
  std::string name() const override;

  /// \copydoc PostProcessing::execute
  void execute(const FieldState& state, double t, double dt,
               const Parameters& metrics) override;

 private:
  std::string name_;
  Callback fn_;
};

}  // namespace alouette
