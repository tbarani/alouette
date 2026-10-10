/**
 * \file Output.cxx
 * \brief OutputSeries: the user-facing snapshot API.
 * \author Tommaso Barani
 *
 * Describes WHAT to save; the writer decides the layout. It creates the
 * directory, names frames from the label with zero padding (so lexicographic
 * order is chronological), writes several labelled arrays into ONE frame, keeps
 * one .pvd collector, and picks .vti (np == 1) versus a .pvti mosaic (np > 1)
 * by itself.
 *
 * `output_grid` is the only supported way to build the OutputGrid: it takes the
 * SOLVER's grid, not the caller's, because the integrator works on a copy and
 * the caller's SpectralGrid carries no decomposition information.
 */
#include "alouette/io/Output.h"

#include "alouette/io/pvti.h"
#include "alouette/io/vti.h"

#include <mpi.h>

#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {

namespace {

// Zero-padded frame index so lexicographic order == chronological order.
std::string frame_stem(const std::string& label, int frame) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "_%06d", frame);
  return label + buf;
}

}  // namespace

OutputGrid output_grid(const SpectralGrid2D& grid) {
  OutputGrid g;
  g.global_nx = grid.Nx;
  g.global_ny = grid.Ny;
  g.global_nz = grid.Nz;
  g.lx = grid.Lx;
  g.ly = grid.Ly;
  g.lz = grid.Lz;
  g.origin_x = 0.0;
  g.origin_y = 0.0;
  g.origin_z = 0.0;
  g.local_x0 = grid.ox0;
  g.local_y0 = grid.oy0;
  g.local_z0 = grid.oz0;
  return g;
}

OutputSeries::OutputSeries(std::string directory, std::string label,
                           OutputGrid grid, void* mpi_comm)
    : directory_(std::move(directory)),
      label_(std::move(label)),
      grid_(grid),
      mpi_comm_(mpi_comm) {
  if (grid_.global_nx <= 0 || grid_.global_ny <= 0) {
    throw std::invalid_argument("OutputSeries: global extents must be positive");
  }
  if (grid_.lx <= 0.0 || grid_.ly <= 0.0) {
    throw std::invalid_argument("OutputSeries: domain lengths must be positive");
  }
  if (label_.empty()) {
    throw std::invalid_argument("OutputSeries: label must not be empty");
  }
  if (directory_.empty()) {
    throw std::invalid_argument("OutputSeries: directory must not be empty");
  }

  // reinterpreting because this is the documented void* <-> MPI_Comm boundary
  // (keeps mpi.h out of the public headers).
  MPI_Comm comm = (mpi_comm_ == nullptr)
                      ? MPI_COMM_WORLD
                      : reinterpret_cast<MPI_Comm>(mpi_comm_);
  MPI_Comm_rank(comm, &rank_);
  MPI_Comm_size(comm, &np_);

  // Rank 0 creates the directory, then everyone proceeds: a barrier keeps a
  // rank from trying to open its piece before the directory exists.
  if (rank_ == 0) {
    std::error_code ec;
    std::filesystem::create_directories(directory_, ec);
    if (ec) {
      throw std::runtime_error("OutputSeries: cannot create " + directory_ +
                               ": " + ec.message());
    }
  }
  MPI_Barrier(comm);

  if (rank_ == 0) {
    pvd_ = std::make_unique<PvdWriter>(collector_path());
  }
}

OutputSeries::~OutputSeries() = default;
OutputSeries::OutputSeries(OutputSeries&&) noexcept = default;
OutputSeries& OutputSeries::operator=(OutputSeries&&) noexcept = default;

OutputSeries& OutputSeries::add(const std::string& name,
                                const Field<double>& field) {
  if (name.empty()) {
    throw std::invalid_argument("OutputSeries::add: field name must not be empty");
  }
  if (field.extent(0) <= 0 || field.extent(1) <= 0) {
    throw std::invalid_argument(
        "OutputSeries::add: refusing to register an empty field (this rank "
        "owns no cells)");
  }
  for (const NamedField& f : fields_) {
    if (f.name == name) {
      throw std::invalid_argument("OutputSeries::add: duplicate field name '" +
                                  name + "'");
    }
    if (f.data->extent(0) != field.extent(0) ||
        f.data->extent(1) != field.extent(1)) {
      throw std::invalid_argument(
          "OutputSeries::add: all fields must share the same extents");
    }
  }
  fields_.push_back({name, &field});
  return *this;
}

std::string OutputSeries::collector_path() const {
  return directory_ + "/" + label_ + ".pvd";
}

std::string OutputSeries::frame_path(int frame) const {
  return directory_ + "/" + frame_stem(label_, frame) +
         (np_ == 1 ? ".vti" : ".pvti");
}

void OutputSeries::write() { write(static_cast<double>(frame_)); }

void OutputSeries::write(double time) {
  if (fields_.empty()) {
    throw std::runtime_error(
        "OutputSeries::write: no fields registered; call add() first");
  }
  const std::string stem = frame_stem(label_, frame_);

  if (np_ == 1) {
    write_vti_slab_arrays(directory_ + "/" + stem + ".vti", fields_,
                          grid_.global_nx, grid_.global_ny, grid_.global_nz,
                          grid_.local_x0, grid_.local_y0, grid_.local_z0,
                          grid_.origin_x, grid_.origin_y, grid_.origin_z,
                          grid_.dx(), grid_.dy(), grid_.dz());
  } else {
    write_pvti_mosaic(directory_ + "/" + stem + ".pvti", stem, fields_,
                      grid_.global_nx, grid_.global_ny, grid_.global_nz,
                      grid_.local_x0, grid_.local_y0, grid_.local_z0,
                      grid_.origin_x, grid_.origin_y, grid_.origin_z,
                      grid_.dx(), grid_.dy(), grid_.dz(), mpi_comm_);
  }

  if (rank_ == 0) {
    pvd_->append(time, stem + (np_ == 1 ? ".vti" : ".pvti"));
  }
  ++frame_;
}

}  // namespace alouette
