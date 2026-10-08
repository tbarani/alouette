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
// M0: write the .pvd incrementally from a single rank. M2 will add
// parallel pieces (.pvti).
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
};

}  // namespace alouette
