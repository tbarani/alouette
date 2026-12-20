// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Output.h
 * \brief Output: the user-facing post-processing API.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Field.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/pvd.h"
#include "alouette/io/vti.h"
#include "alouette/io/xdmf.h"
#include "alouette/models/Model.h"

#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace alouette {

/**
 * \brief Description of the grid a snapshot series lives on.
 *
 * `global_nx` x `global_ny` is the WHOLE grid (what goes in the file's
 * WholeExtent). (`local_x0`, `local_y0`) is the global index of THIS rank's
 * local (0, 0) -- 0,0 for a single-rank run. `origin_x`/`origin_y` are the
 * physical coordinates of global (0, 0), normally 0.
 */
struct OutputGrid {
  int global_nx{0};  ///< Global extent along the fast axis.
  int global_ny{0};  ///< Global extent along the middle axis.
  int global_nz{1};  ///< Global extent along the slow axis; 1 for a 2D problem.
  double lx{0.0};  ///< Domain length along x.
  double ly{0.0};  ///< Domain length along y.
  double lz{1.0};  ///< Domain length along z.
  double origin_x{0.0};  ///< Physical coordinate of global (0,0,0) along x.
  double origin_y{0.0};  ///< Physical coordinate of global (0,0,0) along y.
  double origin_z{0.0};  ///< Physical coordinate of global (0,0,0) along z.
  int local_x0{0};  ///< Global x index of this rank's local (0,0,0).
  int local_y0{0};  ///< Global y index of this rank's local (0,0,0).
  int local_z0{0};  ///< Global z index of this rank's local (0,0,0).

  /**
   * \brief Spacing along x.
   *
   * Derived, so it can never disagree with the extents.
   *
   * \return `lx / global_nx`.
   */
  double dx() const { return lx / static_cast<double>(global_nx); }
  /**
   * \brief Spacing along y.
   *
   * Derived, so it can never disagree with the extents.
   *
   * \return `ly / global_ny`.
   */
  double dy() const { return ly / static_cast<double>(global_ny); }
  /**
   * \brief Spacing along z.
   *
   * Derived, so it can never disagree with the extents.
   *
   * \return `lz / global_nz`.
   */
  double dz() const { return lz / static_cast<double>(global_nz); }
  /**
   * \brief Whether the grid is genuinely 3D.
   * \return True if `global_nz > 1` (a 2D problem is `global_nz == 1`).
   */
  bool is_3d() const { return global_nz > 1; }
};

/**
 * \brief Build an OutputGrid from the solver's own grid.
 *
 * Use the SOLVER's grid (i.e. StabilizedSemiImplicit::grid()), never the one
 * you passed in: the integrator works on a copy, so the caller's grid carries
 * no decomposition information.
 *
 * \param grid The solver's spectral grid (its copy), including the local
 *             slab offsets.
 * \return An OutputGrid describing the global grid, the domain lengths and
 *         this rank's slab origin.
 */
OutputGrid output_grid(const SpectralGrid2D& grid);

/**
 * \brief Build an OutputGrid from a cell-centred mixed-boundary grid.
 *
 * The new non-periodic path samples CELL CENTRES, so the file Origin is shifted
 * by half a cell (`x_origin + hx/2`, `y_origin + hy/2`) while Spacing stays
 * `(hx, hy)`: the .vti then shows cell-centred samples rather than pretending
 * the faces are points. The rank layout is the BoundaryGrid row layout: every
 * rank owns all `nx` columns and a contiguous block of rows, so `local_x0` is
 * always 0 and `local_y0` is `grid.local_y0()`.
 *
 * \param grid The cell-centred boundary grid.
 * \return The OutputGrid for the new path (2D, `global_nz == 1`).
 */
OutputGrid output_grid(const core::BoundaryGrid& grid);

/**
 * \brief Snapshot file format written by OutputSeries.
 */
enum class OutputFormat {
  VtiAscii,   ///< Inline ASCII .vti / .pvti with .pvd collector (default).
  VtiBinary,  ///< Inline base64 binary .vti / .pvti with .pvd collector.
  Hdf5Xdmf    ///< Collective parallel HDF5 .h5 frames with XDMF 3.0 .xmf collector.
};

/**
 * \brief Parse an exact user-facing output-format token.
 * \param text Token to parse: `ascii`, `binary`, or `hdf5`.
 * \param option Option name used in the refusal message.
 * \return The corresponding OutputFormat.
 * \throws std::invalid_argument If `text` is not an exact supported token.
 */
OutputFormat parse_output_format(const std::string& text,
                                 const char* option = "output format");

/**
 * \brief Return the exact user-facing token for an output format.
 * \param format Format to name.
 * \return `ascii`, `binary`, or `hdf5`.
 * \throws std::invalid_argument If `format` is not a known OutputFormat.
 */
std::string output_format_name(OutputFormat format);

/**
 * \brief A time series of snapshots: a directory, a label, and a set of named
 *        fields.
 *
 * Move-only (it owns an open collector stream). Writing happens on all ranks;
 * the collector is written by rank 0 only.
 */
class OutputSeries {
 public:
  /**
   * \brief Open a snapshot series with default ASCII VTK output.
   *
   * `directory` is created if missing. `label` names the frames (e.g.
   * "spinodal" -> spinodal_000000.vti / spinodal.pvd) and is also the .pvd
   * file stem. `mpi_comm` is the opaque communicator (see Runtime::mpi_comm);
   * pass nullptr for a single-rank run.
   *
   * COLLECTIVE: every rank must construct it.
   *
   * \param directory Output directory, created if it does not exist.
   * \param label     Stem of the frame names and of the collector.
   * \param grid      The grid the frames live on (see output_grid()).
   * \param mpi_comm  Opaque communicator, or nullptr for a single-rank run.
   * \throws std::invalid_argument If a global extent or a domain length is
   *         not positive, or `label` or `directory` is empty.
   * \throws std::runtime_error If the directory cannot be created or the
   *         collector cannot be opened (coordinated across ranks).
   */
  OutputSeries(std::string directory, std::string label, OutputGrid grid,
               void* mpi_comm = nullptr);

  /**
   * \brief Open or resume a snapshot series with explicit format and restart options.
   *
   * COLLECTIVE: every rank must construct it. When `append` is true, rank 0
   * parses the existing collector (dropping entries at or after `restart_time`
   * when finite) and broadcasts the resumed frame index to all ranks.
   *
   * \param directory    Output directory, created if it does not exist.
   * \param label        Stem of the frame names and of the collector.
   * \param grid         The grid the frames live on (see output_grid()).
   * \param mpi_comm     Opaque communicator, or nullptr for a single-rank run.
   * \param format       Snapshot format (VtiAscii, VtiBinary, or Hdf5Xdmf).
   * \param append       When true and collector exists, resume without truncating.
   * \param restart_time Optional cutoff time: when finite and `append` is true,
   *                     prior entries with `time >= restart_time` are dropped.
   * \throws std::invalid_argument If a global extent or domain length is not
   *         positive, or `label` or `directory` is empty.
   * \throws std::runtime_error If directory creation or collector initialization
   *         fails (coordinated across ranks).
   */
  OutputSeries(std::string directory, std::string label, OutputGrid grid,
               void* mpi_comm, OutputFormat format, bool append = false,
               double restart_time = std::numeric_limits<double>::quiet_NaN());

  /// Destroy the series: closes the collector (see close()).
  ~OutputSeries();

  /// Move construction: the moved-from series is left empty.
  OutputSeries(OutputSeries&&) noexcept;
  /**
   * \brief Move assignment: the moved-from series is left empty.
   * \return `*this`.
   */
  OutputSeries& operator=(OutputSeries&&) noexcept;
  /// Not copyable: the series owns an open .pvd stream.
  OutputSeries(const OutputSeries&) = delete;
  /// Not copyable: the series owns an open .pvd stream.
  OutputSeries& operator=(const OutputSeries&) = delete;

  /**
   * \brief Register a field under a label.
   *
   * The label is the array name written into the file. Returns *this so
   * calls can be chained.
   *
   * The Field is borrowed and must outlive the series. CUDA fields are
   * accepted on one rank and copied to a reusable Host buffer at each write.
   *
   * \param name  Array name inside the frame files.
   * \param field The solver's own field (this rank's local slab).
   * \return `*this`, so registrations can be chained.
   * \throws std::invalid_argument If `name` is empty, the field is empty
   *         (this rank owns no cells), the name is already registered, or
   *         the field's extents differ from the registered ones.
   */
  OutputSeries& add(const std::string& name, const Field<double>& field);

  /// Fills a field for this rank's slab; returns false to refuse.
  using FieldProvider = std::function<bool(Field<double>&)>;

  /**
   * \brief Register a field COMPUTED at every write, rather than stored.
   *
   * Some of the most useful things to look at are not fields. A
   * grand-potential model evolves the composition and RECOVERS the chemical
   * potential from it, so `mu` is not a solver field at all -- `add()` cannot
   * take it. Registering a caller-owned buffer instead would work, but it puts
   * the refresh on the caller: forget it once and every frame from then on
   * carries a stale array, which looks like physics and is not.
   *
   * So the series owns the buffer and calls the provider inside `write()`. A
   * frame can therefore never contain a stale derived field, whatever the
   * caller does.
   *
   * The provider is called on every rank, with this rank's local slab.
   *
   * At least one ordinary field must be registered first: that is what fixes
   * the frame's extents. Every frame has to have the same shape.
   *
   * \param name     Array name inside the frame files.
   * \param provider Called as `provider(out)`; returns false to refuse (the
   *                 refusal is collected across ranks at `write()`, so one
   *                 rank's false cannot strand its peers).
   * \return `*this`, so registrations can be chained.
   * \throws std::invalid_argument If `name` is empty or already registered, no
   *         ordinary field has been registered yet, or `provider` is empty.
   */
  OutputSeries& add_derived(const std::string& name, FieldProvider provider);

  /// Computes an array from current, Host-accessible frame inputs.
  using StagedFieldProvider = std::function<bool(const ConstFields&, Field<double>&)>;

  /**
   * \brief Register a computation using the same staged values as ordinary frame arrays.
   * \param name Frame array label.
   * \param inputs Borrowed fields, in provider order; CUDA inputs must be registered by add().
   * \param provider Called after ordinary fields are staged, before the frame is written.
   * \return This series.
   */
  OutputSeries& add_derived(const std::string& name, const ConstFields& inputs,
                            StagedFieldProvider provider);

  /// \return Bytes of reusable Host buffers for ordinary CUDA frame arrays.
  std::size_t staging_bytes() const noexcept;

  /**
   * \brief Register a field the MODEL derives, by name.
   *
   * The convenient form of the above: `mu` for a grand-potential model, `c` for
   * a plain Cahn-Hilliard one, or any other name the model answers to. See
   * `Model::derived_field`.
   *
   * The model and the fields in `u` must outlive the series. CUDA fields
   * must already be registered as ordinary arrays via add().
   *
   * \param name  Key passed to `Model::derived_field`.
   * \param model The model, which must provide `name`.
   * \param u     The solver's fields, in the model's own layout.
   * \return `*this`, so registrations can be chained.
   * \throws std::invalid_argument If `name` is empty or already registered, no
   *         ordinary field has been registered yet, the model does not
   *         provide `name` -- refusing here rather than silently writing an
   *         empty array for the whole run: the supplied field count differs
   *         from `model.n_fields()`, or a supplied field's extents differ from
   *         the frame's. The count check is load-bearing: a model indexes `u`
   *         by its own field count, so a short vector is out-of-bounds (the
   *         2026-11-09 audit, A04).
   */
  OutputSeries& add_derived(const std::string& name, const Model& model,
                            const ConstFields& u);

  /**
   * \brief Write one frame at time `t` and append it to the collector.
   *
   * COLLECTIVE: call it on every rank (rank 0 also appends the .pvd entry).
   * A single-rank run writes a .vti; an MPI run writes the .pvti mosaic plus
   * the per-rank .vti pieces.
   *
   * \param time Time stamp recorded in the collector.
   * \throws std::runtime_error If no field was registered, or the underlying
   *         writer fails; or a derived provider refused: returned false
   *         OR threw (a C++ callable, a Python callback raising, a
   *         non-boolean return). The provider refusal is COLLECTIVE-SAFE
   *         (F07): it is collected before the writer is entered, so EVERY
   *         rank throws the first failing rank's message (prefixed
   *         `"rank <N>: "`), including ranks whose own provider returned
   *         true, and no frame is written.
   */
  void write(double time);

  /**
   * \brief Write one frame using the frame index as the time.
   *
   * Handy for tests that do not track time.
   *
   * \throws std::runtime_error If no field was registered, the underlying
   *         writer fails, or a derived provider refused (see `write(double)`;
   *         the refusal is collected across ranks).
   */
  void write();

  /**
   * \brief Number of frames written so far.
   * \return The frame index that will be used by the next `write()`.
   */
  int frame_count() const { return frame_; }

  /**
   * \brief Path of the file for a given frame.
   *
   * The .vti for a single-rank run, the .pvti otherwise. Useful for
   * asserting on output in tests.
   *
   * \param frame Zero-based frame index.
   * \return Path of that frame's file.
   */
  std::string frame_path(int frame) const;

  /**
   * \brief Path of the collector.
   * \return The path of the .pvd file.
   */
  std::string collector_path() const;

  /**
   * \brief The output directory.
   * \return The directory the frames are written to.
   */
  const std::string& directory() const { return directory_; }
  /**
   * \brief The series label.
   * \return The stem of every frame file name.
   */
  const std::string& label() const { return label_; }

  /**
   * \brief Number of fields registered.
   * \return The count of registered fields.
   */
  int field_count() const { return static_cast<int>(fields_.size()); }

  /**
   * \brief Snapshot output format configured for this series.
   * \return The OutputFormat.
   */
  OutputFormat format() const noexcept { return format_; }

  /**
   * \brief Whether append/restart mode was requested.
   * \return True if constructed with `append = true`.
   */
  bool append() const noexcept { return append_; }

  /**
   * \brief Cutoff restart time configured for append mode.
   * \return Restart cutoff time, or NaN if unset.
   */
  double restart_time() const noexcept { return restart_time_; }

 private:
  /// Output directory the frames are written to.
  std::string directory_;
  /// Stem of every frame file name and of the collector.
  std::string label_;
  /// The grid the frames live on.
  OutputGrid grid_;
  /// Opaque communicator; nullptr means a single-rank run.
  void* mpi_comm_{nullptr};
  /// Output format (VtiAscii, VtiBinary, or Hdf5Xdmf).
  OutputFormat format_{OutputFormat::VtiAscii};
  /// Whether append mode was requested.
  bool append_{false};
  /// Restart time cutoff for append mode.
  double restart_time_{std::numeric_limits<double>::quiet_NaN()};
  /// This rank's index in the communicator.
  int rank_{0};
  /// Number of ranks in the communicator (1 = single-rank, writes .vti).
  int np_{1};
  /// Index the next frame will be written with.
  int frame_{0};

  /// The registered arrays, in the order they are written.
  std::vector<NamedField> fields_;

  struct StagedEntry {
    const Field<double>* source;
    std::unique_ptr<Field<double>> host;
  };
  std::vector<StagedEntry> staged_;
  ConstFields host_inputs(const ConstFields& inputs, bool refresh) const;

  /// A computed field: its buffer, and how to fill it.
  struct DerivedEntry {
    std::string name;                    ///< Array name in the frame files.
    std::unique_ptr<Field<double>> buf;  ///< Owned; refreshed at every write.
    FieldProvider provider;              ///< Fills `buf` for this rank's slab.
  };
  /// The computed fields, refreshed by `write()` before the frame is written.
  std::vector<DerivedEntry> derived_;
  /// The .pvd collector, opened by rank 0 only (VtiAscii/VtiBinary).
  std::unique_ptr<PvdWriter> pvd_;
  /// The .xmf collector, opened by rank 0 only (Hdf5Xdmf).
  std::unique_ptr<XdmfWriter> xdmf_;
};

}  // namespace alouette
