// pvd: hand-written ParaView Data (.pvd) time-series collector (M0).
//
// A .pvd file lists .vti pieces (or .vts, .vtr, ...) with their time stamps.
// ParaView loads the .pvd and offers a time scrubber.
//
// Format:
//   <VTKFile type="Collection" ...>
//     <Collection>
//       <DataSet timestep="0.0" file="phi_0.vti"/>
//       <DataSet timestep="0.1" file="phi_1.vti"/>
//     </Collection>
//   </VTKFile>
//
// Written incrementally, from rank 0 only, through io/Output.h's OutputSeries
// (the parallel case points at the .pvti mosaic that OutputSeries also writes).
// The closing tags are re-written after every entry, so the file on disk is a
// valid document at all times -- a killed run still leaves a readable series.
#pragma once

#include <fstream>
#include <string>
#include <vector>

namespace alouette {

class PvdWriter {
 public:
  // Open a .pvd file at `path`, ready to receive entries.
  explicit PvdWriter(const std::string& path);

  ~PvdWriter();

  // Movable but not copyable (std::ofstream is non-copyable). Note: the
  // destructor must be user-declared above for RAII, which suppresses the
  // implicit moves, so they are restated explicitly here.
  PvdWriter(PvdWriter&&) = default;
  PvdWriter& operator=(PvdWriter&&) = default;
  PvdWriter(const PvdWriter&) = delete;
  PvdWriter& operator=(const PvdWriter&) = delete;

  // Append a time-series entry pointing to `vti_file` (relative or absolute).
  void append(double time, const std::string& vti_file);

  // Close the file.
  void close();

 private:
  std::ofstream out_;
  std::size_t count_{0};

  // Write the closing tags, flush, then seek back over them. Called after
  // every append so the file is valid XML at every instant -- a run killed by
  // a wall-clock limit still leaves a readable time series. Flushing alone did
  // not deliver that, because the closing tags were only written in close().
  void write_footer();
};

}  // namespace alouette
