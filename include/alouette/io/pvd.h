// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file pvd.h
 * \brief pvd: hand-written ParaView Data (.pvd) time-series collector (M0).
 * \author Tommaso Barani
 *
 * A .pvd file lists .vti pieces (or .vts, .vtr, ...) with their time stamps.
 * ParaView loads the .pvd and offers a time scrubber.
 *
 * Format:
 *   \verbatim
 *   <VTKFile type="Collection" ...>
 *     <Collection>
 *       <DataSet timestep="0.0" file="phi_0.vti"/>
 *       <DataSet timestep="0.1" file="phi_1.vti"/>
 *     </Collection>
 *   </VTKFile>
 *   \endverbatim
 *
 * Written incrementally, from rank 0 only, through io/Output.h's OutputSeries
 * (the parallel case points at the .pvti mosaic that OutputSeries also writes).
 * The closing tags are re-written after every entry, so the file on disk is a
 * valid document at all times -- a killed run still leaves a readable series.
 */
#pragma once

#include <fstream>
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
   * The document header and the (empty) footer are written immediately, so
   * the file on disk is a valid document from the first instant.
   *
   * \param path Destination file, created or truncated.
   * \throws std::runtime_error If the file cannot be opened.
   */
  explicit PvdWriter(const std::string& path);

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

 private:
  std::ofstream out_;  ///< The open collector stream.
  std::size_t count_{0};  ///< Entries appended so far.

  /// Write the closing tags, flush, then seek back over them.
  ///
  /// Called after every append so the file is valid XML at every instant --
  /// a run killed by a wall-clock limit still leaves a readable time series.
  /// Flushing alone did not deliver that, because the closing tags were only
  /// written in close().
  void write_footer();
};

}  // namespace alouette
