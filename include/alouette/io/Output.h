// Output: the user-facing post-processing API.
//
// Tests (and the CLI) should describe WHAT to save, not HOW to lay out a
// ParaView file. OutputSeries is that description:
//
//   alouette::OutputSeries out("out_spinodal", "spinodal",
//                              alouette::output_grid(solver.grid()),
//                              alouette::Runtime::mpi_comm());
//   out.add("phi", solver.field(0));
//   out.add("psi", solver.field(1));
//   for (...) { solver.step(); out.write(solver.time()); }
//
// It takes care of everything that used to be copy-pasted per test:
//
//   * creating the output directory;
//   * zero-padded, chronologically sortable frame names built from the label;
//   * one .pvd time-series collector, appended to as frames are written;
//   * the single-rank (.vti) vs MPI-pencil (.pvti mosaic + per-rank pieces)
//     branch, including the one-row halo VTK needs;
//   * the local slab origin, taken from the grid description rather than
//     re-derived by the caller (getting this wrong silently writes the wrong
//     rows -- see AGENTS.md, "M2 MPI / pencil gotchas").
//
// The labels are the array names that end up inside the .vti files, and the
// series label is what names the files, so a run is self-describing.
#pragma once

#include "alouette/core/Field.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/pvd.h"
#include "alouette/io/vti.h"

#include <memory>
#include <string>
#include <vector>

namespace alouette {

// Description of the grid a snapshot series lives on.
//
// `global_nx` x `global_ny` is the WHOLE grid (what goes in the file's
// WholeExtent). (`local_x0`, `local_y0`) is the global index of THIS rank's
// local (0, 0) -- 0,0 for a single-rank run. `origin_x`/`origin_y` are the
// physical coordinates of global (0, 0), normally 0.
struct OutputGrid {
  int global_nx{0};
  int global_ny{0};
  int global_nz{1};  // 1 for a 2D problem
  double lx{0.0};
  double ly{0.0};
  double lz{1.0};
  double origin_x{0.0};
  double origin_y{0.0};
  double origin_z{0.0};
  int local_x0{0};
  int local_y0{0};
  int local_z0{0};

  // Grid spacing (derived, so it can never disagree with the extents).
  double dx() const { return lx / static_cast<double>(global_nx); }
  double dy() const { return ly / static_cast<double>(global_ny); }
  double dz() const { return lz / static_cast<double>(global_nz); }
  bool is_3d() const { return global_nz > 1; }
};

// Build an OutputGrid from the solver's own grid. Use the SOLVER's grid (i.e.
// StabilizedSemiImplicit::grid()), never the one you passed in: the integrator
// works on a copy, so the caller's grid carries no decomposition information.
OutputGrid output_grid(const SpectralGrid2D& grid);

// A time series of snapshots: a directory, a label, and a set of named fields.
//
// Move-only (it owns an open .pvd stream). Writing happens on all ranks; the
// collector is written by rank 0 only.
class OutputSeries {
 public:
  // `directory` is created if missing. `label` names the frames (e.g.
  // "spinodal" -> spinodal_000000.vti / spinodal.pvd) and is also the .pvd
  // file stem. `mpi_comm` is the opaque communicator (see Runtime::mpi_comm);
  // pass nullptr for a single-rank run.
  OutputSeries(std::string directory, std::string label, OutputGrid grid,
               void* mpi_comm = nullptr);

  ~OutputSeries();

  OutputSeries(OutputSeries&&) noexcept;
  OutputSeries& operator=(OutputSeries&&) noexcept;
  OutputSeries(const OutputSeries&) = delete;
  OutputSeries& operator=(const OutputSeries&) = delete;

  // Register a field under a label. The label is the array name written into
  // the file. Returns *this so calls can be chained.
  //
  // The Field is borrowed and must outlive the series.
  OutputSeries& add(const std::string& name, const Field<double>& field);

  // Write one frame at time `t` and append it to the collector.
  void write(double time);

  // Write one frame using the frame index as the time (handy for tests that
  // do not track time).
  void write();

  // Number of frames written so far.
  int frame_count() const { return frame_; }

  // Path of the file for a given frame (the .vti for a single-rank run, the
  // .pvti otherwise). Useful for asserting on output in tests.
  std::string frame_path(int frame) const;

  // Path of the collector.
  std::string collector_path() const;

  const std::string& directory() const { return directory_; }
  const std::string& label() const { return label_; }

  // Number of fields registered.
  int field_count() const { return static_cast<int>(fields_.size()); }

 private:
  std::string directory_;
  std::string label_;
  OutputGrid grid_;
  void* mpi_comm_{nullptr};
  int rank_{0};
  int np_{1};
  int frame_{0};

  std::vector<NamedField> fields_;
  std::unique_ptr<PvdWriter> pvd_;
};

}  // namespace alouette
