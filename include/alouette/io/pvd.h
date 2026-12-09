// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file pvd.h
 * \brief pvd: hand-written ParaView Data (.pvd) time-series collector (M0).
 * \author Tommaso Barani
 */
#pragma once

#include <cstddef>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace alouette {

/**
 * \brief Incremental writer for a ParaView .pvd time-series collector.
 *
 * The document is kept valid XML at every instant: the header and the closing
 * tags are written up front, and the footer is re-written after every entry,
 * so a run killed mid-flight still leaves a file ParaView can open.
 */
class PvdWriter {
 public:
  /**
   * \brief Open a .pvd file at `path`, ready to receive entries.
   *
   * When `append` is false (the default), `path` is created or truncated and
   * the document header and empty footer are written immediately. When
   * `append` is true and `path` already exists, existing `<DataSet>` entries
   * are parsed (dropping any with `timestep >= restart_time` when
   * `restart_time` is finite) and rewritten before positioning the write
   * cursor right before the closing tags.
   *
   * \param path         Destination file, created, truncated, or appended.
   * \param append       When true and `path` exists, preserve earlier entries.
   * \param restart_time Optional cutoff time: when finite and `append` is
   *                     true, entries with `timestep >= restart_time` are
   *                     discarded.
   * \throws std::runtime_error If the file cannot be opened or an existing
   *         collector cannot be parsed.
   */
  explicit PvdWriter(
      const std::string& path, bool append = false,
      double restart_time = std::numeric_limits<double>::quiet_NaN());

  /// Destroy the writer: closes the file (see close()).
  ~PvdWriter();

  /// Movable but not copyable (std::ofstream is non-copyable).
  ///
  /// Note: the destructor must be user-declared above for RAII, which
  /// suppresses the implicit moves, so they are restated explicitly here.
  PvdWriter(PvdWriter&&) = default;
  /**
   * \brief Move assignment.
   * \return `*this`.
   */
  PvdWriter& operator=(PvdWriter&&) = default;
  /// Not copyable (std::ofstream is non-copyable).
  PvdWriter(const PvdWriter&) = delete;
  /// Not copyable (std::ofstream is non-copyable).
  PvdWriter& operator=(const PvdWriter&) = delete;

  /**
   * \brief Append a time-series entry pointing to `vti_file`.
   *
   * The entry is flushed to disk with the footer rewritten after it, so the
   * file stays a valid document.
   *
   * \param time     Time stamp recorded for the frame.
   * \param vti_file Path of the piece (relative or absolute), recorded
   *                 verbatim; VTK resolves a relative one against the .pvd's
   *                 directory.
   */
  void append(double time, const std::string& vti_file);

  /// Close the file. Idempotent; also called by the destructor.
  void close();

  /**
   * \brief Number of DataSet entries currently recorded in the collector.
   * \return Entry count (retained + appended).
   */
  std::size_t entry_count() const noexcept { return count_; }

  /**
   * \brief Next frame index inferred from retained/appended entries.
   * \return Zero-based frame index for the next snapshot.
   */
  int next_frame_index() const noexcept { return next_frame_; }

 private:
  std::ofstream out_;     ///< The open collector stream.
  std::size_t count_{0};  ///< Entries recorded so far.
  int next_frame_{0};     ///< Next frame index inferred from existing entries.

  /// Write the closing tags, flush, then seek back over them.
  ///
  /// Called after every append so the file is valid XML at every instant --
  /// a run killed by a wall-clock limit still leaves a readable time series.
  /// Flushing alone did not deliver that, because the closing tags were only
  /// written in close().
  void write_footer();
};

}  // namespace alouette
