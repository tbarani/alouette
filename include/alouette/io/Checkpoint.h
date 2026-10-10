// Checkpoint: exact, restartable solver state on disk.
//
// WHAT THIS IS FOR. A long phase-field run has to survive a wall-clock limit
// or a crash, and a restart has to continue the *same* trajectory, not a
// similar one. So the checkpoint stores the physical state (every field, plus
// the clock) in a canonical, decomposition-independent layout, and it is
// written/read collectively by all ranks.
//
// CANONICAL LAYOUT. The payload is the GLOBAL field in row-major order
// (i fastest, then j, then k), field by field:
//
//   [field 0 global][field 1 global]...
//
// Each rank owns a contiguous box of that array -- a y-pencil in 2D and a
// z-pencil in 3D are both contiguous runs of rows/planes -- so a rank writes
// exactly its own block with one MPI-IO call at a computed byte offset. That
// is what makes the file readable on a DIFFERENT number of ranks: the file
// records the global grid, and whoever reads it computes their own offsets.
//
// FORMAT. A single HDF5 file written with PARALLEL HDF5 (H5Pset_fapl_mpio), so
// every rank writes its own hyperslab of one shared dataset:
//
//   * root attributes: format_version, nx/ny/nz, lx/ly/lz, time, model,
//     n_fields, field_name_<i>;
//   * one dataset per field, named u0, u1, ..., each with the GLOBAL shape
//     (nz, ny, nx) in C order -- the last axis is the contiguous one, which is
//     the field's own storage order, so there is no transpose and in h5py a
//     plane reads as d[k] with shape (ny, nx);
//   * each rank selects the hyperslab of the global dataspace that it owns.
//
// Because the file records the GLOBAL grid and each reader computes its own
// hyperslab, a checkpoint written on one number of ranks is readable on any
// other -- the property the bespoke per-rank dumps would have lost. The format
// is also inspectable with h5dump/h5py.
//
// SCOPE / LIMITATION. This stores the *physical* state. A multistep
// integrator's extrapolation history is a numerical artifact, not state, and
// is deliberately not stored: see AdamsBashforthMoulton::load_checkpoint.
#pragma once

#include "alouette/core/Field.h"
#include "alouette/io/Output.h"  // OutputGrid
#include "alouette/io/vti.h"     // NamedField

#include <string>
#include <vector>

namespace alouette {

// The metadata a checkpoint carries, as read back from its header.
struct CheckpointInfo {
  int nx{0};
  int ny{0};
  int nz{1};
  double lx{0.0};
  double ly{0.0};
  double lz{1.0};
  int n_fields{0};
  double time{0.0};
  std::string model;  // model name, for mismatch detection on restart
  std::vector<std::string> field_names;
};

// Write a checkpoint of `fields` (this rank's local slabs) to `path`.
//
// COLLECTIVE over `mpi_comm` (pass Runtime::mpi_comm(); nullptr means
// MPI_COMM_WORLD): every rank must call it, including ranks that own no cells.
//
// `grid` describes the decomposition -- use output_grid(solver.grid()), never
// a grid you built yourself (the integrator works on a copy).
void write_checkpoint(const std::string& path, const OutputGrid& grid,
                      const std::vector<NamedField>& fields, double time,
                      const std::string& model, void* mpi_comm);

// Read a checkpoint into `fields`, which must already be this rank's local
// slabs (i.e. the solver's own fields). COLLECTIVE.
//
// The global extents and domain lengths must match `grid`, and the field count
// must match; anything else is a std::runtime_error rather than a silently
// wrong restart.
CheckpointInfo read_checkpoint(const std::string& path, const OutputGrid& grid,
                               const std::vector<Field<double>*>& fields,
                               void* mpi_comm);

}  // namespace alouette
