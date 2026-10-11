// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file pvti.cxx
 * \brief Parallel .pvti mosaic writer, including the one-point shared layer
 *        VTK requires.
 * \author Tommaso Barani
 *
 * vtkXMLPImageDataReader rejects a disjoint partition: adjacent pieces must
 * OVERLAP by one point layer, so a piece covering rows [y0, y1] must also carry
 * row y1 + 1. That layer is a one-row halo exchange, and the recorded Source
 * must be a bare filename because VTK resolves it relative to the .pvti.
 * Consequence: the piece files overlap, so anything that concatenates them
 * double-counts the shared row.
 *
 * The halo currently assumes a SINGLE split axis -- it walks a linear rank chain
 * and extends in one direction. A two-axis decomposition (see choose_proc_grid
 * in src/fft/HeffteBackend.cxx) would need the layer in BOTH directions plus the
 * corner element, so that case is REFUSED here rather than written as a mosaic
 * with a missing layer. See docs/HEFFTE_LIMITATION.md section 6.
 */
#include "alouette/io/pvti.h"

#include "alouette/io/vti.h"

#include <mpi.h>

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {

namespace {

// Per-rank box description, exchanged so every rank knows the layout.
struct Box {
  int x0{0};
  int y0{0};
  int z0{0};
  int nx{0};
  int ny{0};
  int nz{1};
};

constexpr int kHaloTag = 7;

// Directory part of a path ("" when there is none).
std::string directory_of(const std::string& path) {
  const std::size_t slash = path.find_last_of('/');
  if (slash == std::string::npos) {
    return "";
  }
  return path.substr(0, slash);
}

}  // namespace

void write_pvti_2d(const std::string& path,
                   const std::vector<std::string>& array_names, int global_nx,
                   int global_ny, double origin_x, double origin_y, double dx,
                   double dy, const std::vector<PvtiPiece>& pieces) {
  if (global_nx <= 0 || global_ny <= 0) {
    throw std::invalid_argument(
        "write_pvti_2d: global extents must be positive");
  }
  if (pieces.empty()) {
    throw std::invalid_argument("write_pvti_2d: no pieces given");
  }
  if (array_names.empty()) {
    throw std::invalid_argument("write_pvti_2d: no arrays given");
  }

  std::ostringstream xml;
  xml << "<?xml version=\"1.0\"?>\n";
  xml << "<VTKFile type=\"PImageData\" version=\"0.1\" "
         "byte_order=\"LittleEndian\">\n";
  xml << "  <PImageData WholeExtent=\"0 " << global_nx - 1 << " 0 "
      << global_ny - 1 << " 0 0\" GhostLevel=\"0\" Origin=\"" << origin_x
      << " " << origin_y << " 0\" Spacing=\"" << dx << " " << dy << " 1\">\n";
  xml << "    <PPointData Scalars=\"" << array_names.front() << "\">\n";
  for (const std::string& n : array_names) {
    xml << "      <PDataArray type=\"Float64\" Name=\"" << n
        << "\" NumberOfComponents=\"1\"/>\n";
  }
  xml << "    </PPointData>\n";
  xml << "    <PCellData/>\n";
  for (const PvtiPiece& p : pieces) {
    xml << "    <Piece Extent=\"" << p.x0 << " " << p.x1 << " " << p.y0 << " "
        << p.y1 << " " << p.z0 << " " << p.z1 << "\" Source=\"" << p.source
        << "\"/>\n";
  }
  xml << "  </PImageData>\n";
  xml << "</VTKFile>\n";

  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("write_pvti_2d: cannot open " + path);
  }
  out << xml.str();
}

void write_pvti_3d(const std::string& path,
                   const std::vector<std::string>& array_names, int global_nx,
                   int global_ny, int global_nz, double origin_x,
                   double origin_y, double origin_z, double dx, double dy,
                   double dz, const std::vector<PvtiPiece>& pieces) {
  if (global_nx <= 0 || global_ny <= 0 || global_nz <= 0) {
    throw std::invalid_argument(
        "write_pvti_3d: global extents must be positive");
  }
  if (pieces.empty()) {
    throw std::invalid_argument("write_pvti_3d: no pieces given");
  }
  if (array_names.empty()) {
    throw std::invalid_argument("write_pvti_3d: no arrays given");
  }

  std::ostringstream xml;
  xml << "<?xml version=\"1.0\"?>\n";
  xml << "<VTKFile type=\"PImageData\" version=\"0.1\" "
         "byte_order=\"LittleEndian\">\n";
  xml << "  <PImageData WholeExtent=\"0 " << global_nx - 1 << " 0 "
      << global_ny - 1 << " 0 " << global_nz - 1 << "\" GhostLevel=\"0\" "
      << "Origin=\"" << origin_x << " " << origin_y << " " << origin_z
      << "\" Spacing=\"" << dx << " " << dy << " " << dz << "\">\n";
  xml << "    <PPointData Scalars=\"" << array_names.front() << "\">\n";
  for (const std::string& n : array_names) {
    xml << "      <PDataArray type=\"Float64\" Name=\"" << n
        << "\" NumberOfComponents=\"1\"/>\n";
  }
  xml << "    </PPointData>\n";
  xml << "    <PCellData/>\n";
  for (const PvtiPiece& p : pieces) {
    xml << "    <Piece Extent=\"" << p.x0 << " " << p.x1 << " " << p.y0 << " "
        << p.y1 << " " << p.z0 << " " << p.z1 << "\" Source=\"" << p.source
        << "\"/>\n";
  }
  xml << "  </PImageData>\n";
  xml << "</VTKFile>\n";

  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("write_pvti_3d: cannot open " + path);
  }
  out << xml.str();
}

void write_pvti_mosaic(const std::string& pvti_path,
                       const std::string& piece_prefix,
                       const std::vector<NamedField>& fields, int global_nx,
                       int global_ny, int global_nz, int slab_x0, int slab_y0,
                       int slab_z0, double origin_x, double origin_y,
                       double origin_z, double dx, double dy, double dz,
                       void* mpi_comm) {
  // reinterpreting because this is the documented void* <-> MPI_Comm boundary
  // (keeps mpi.h out of the public headers).
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(mpi_comm);
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &np);

  if (fields.empty()) {
    throw std::invalid_argument("write_pvti_mosaic: no fields given");
  }
  for (const NamedField& f : fields) {
    if (f.data == nullptr) {
      throw std::invalid_argument("write_pvti_mosaic: null field pointer");
    }
  }
  const int nx = fields.front().data->extent(0);
  const int ny = fields.front().data->extent(1);
  const int nz = fields.front().data->extent(2);
  if (nx <= 0 || ny <= 0 || nz <= 0) {
    throw std::invalid_argument("write_pvti_mosaic: this rank owns no cells");
  }
  for (const NamedField& f : fields) {
    if (f.data->extent(0) != nx || f.data->extent(1) != ny ||
        f.data->extent(2) != nz) {
      throw std::invalid_argument(
          "write_pvti_mosaic: all fields must share the same extents");
    }
  }

  Box mine{slab_x0, slab_y0, slab_z0, nx, ny, nz};
  std::vector<Box> boxes(static_cast<std::size_t>(np));
  if (MPI_Allgather(&mine, 6, MPI_INT, boxes.data(), 6, MPI_INT, comm) !=
      MPI_SUCCESS) {
    throw std::runtime_error("write_pvti_mosaic: box exchange failed");
  }

  // The decomposition splits y for a 2D grid and z for 3D, matching the pencil
  // backend. The shared layer is the first layer of the next rank along the
  // split axis.
  const bool split_z = (global_nz > 1);
  for (const Box& b : boxes) {
    if (split_z ? (b.nz <= 0) : (b.ny <= 0)) {
      throw std::invalid_argument(
          "write_pvti_mosaic: an idle rank (zero layers) cannot take part; "
          "the mosaic needs np <= the extent of the split axis");
    }
  }

  // This writer's halo assumes a SINGLE split axis: it walks a linear rank chain
  // and extends by one layer in that one direction. The backend can now split
  // TWO axes (see choose_proc_grid in HeffteBackend.cxx), and a piece of a
  // two-axis decomposition needs the shared layer in BOTH directions AND the
  // corner element, so the exchange below would produce a mosaic with a missing
  // layer -- which VTK rejects, or worse, reads with a silent hole. Refuse
  // rather than write that.
  {
    std::vector<int> ys;
    std::vector<int> zs;
    for (const Box& b : boxes) {
      ys.push_back(b.y0);
      zs.push_back(b.z0);
    }
    std::sort(ys.begin(), ys.end());
    ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
    std::sort(zs.begin(), zs.end());
    zs.erase(std::unique(zs.begin(), zs.end()), zs.end());
    if (ys.size() > 1 && zs.size() > 1) {
      throw std::invalid_argument(
          "write_pvti_mosaic: this decomposition splits BOTH y and z, and this "
          "writer's one-layer halo assumes a single split axis. Writing it "
          "anyway would produce a mosaic VTK cannot read. Generalising the halo "
          "is a separate change (see docs/HEFFTE_LIMITATION.md).");
    }
  }

  // EVERY rank calls the exchange, with MPI_PROC_NULL standing in for a
  // missing neighbour. Gating the call on "do I have a successor?" is wrong:
  // the LAST rank still has to SEND its first layer to its predecessor, and if
  // it skips the call its predecessor waits for a message that never comes.
  const bool has_next = (rank + 1 < np);
  const int prev = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
  const int next = has_next ? rank + 1 : MPI_PROC_NULL;

  // Size of one layer (the halo payload).
  const int layer = nx * ny;  // for a z-split

  std::vector<Field<double>> ext;
  ext.reserve(fields.size());
  std::vector<double> halo(static_cast<std::size_t>(layer), 0.0);

  for (std::size_t a = 0; a < fields.size(); ++a) {
    const Field<double>& src = *fields[a].data;
    const int ext_nz = (split_z && has_next) ? nz + 1 : nz;
    const int ext_ny = (!split_z && has_next) ? ny + 1 : ny;
    ext.emplace_back("pvti_ext", nx, ext_ny, ext_nz);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          ext[a].host(i, j, k) = src.host(i, j, k);
        }
      }
    }

    if (split_z) {
      // Send my first z-plane (k = 0); receive my successor's first z-plane.
      if (MPI_Sendrecv(src.data(), layer, MPI_DOUBLE, prev, kHaloTag,
                       halo.data(), layer, MPI_DOUBLE, next, kHaloTag, comm,
                       MPI_STATUS_IGNORE) != MPI_SUCCESS) {
        throw std::runtime_error("write_pvti_mosaic: halo exchange failed");
      }
      if (has_next) {
        for (int j = 0; j < ny; ++j) {
          for (int i = 0; i < nx; ++i) {
            ext[a].host(i, j, nz) = halo[static_cast<std::size_t>(j) * nx + i];
          }
        }
      }
    } else {
      // 2D: send my first y-row (j = 0) over all k (only k = 0 exists).
      std::vector<double> first_row(static_cast<std::size_t>(nx), 0.0);
      for (int i = 0; i < nx; ++i) {
        first_row[static_cast<std::size_t>(i)] = src.host(i, 0, 0);
      }
      std::vector<double> next_row(static_cast<std::size_t>(nx), 0.0);
      if (MPI_Sendrecv(first_row.data(), nx, MPI_DOUBLE, prev, kHaloTag,
                       next_row.data(), nx, MPI_DOUBLE, next, kHaloTag, comm,
                       MPI_STATUS_IGNORE) != MPI_SUCCESS) {
        throw std::runtime_error("write_pvti_mosaic: halo exchange failed");
      }
      if (has_next) {
        for (int i = 0; i < nx; ++i) {
          ext[a].host(i, ny, 0) = next_row[static_cast<std::size_t>(i)];
        }
      }
    }
  }

  // VTK resolves a Piece `Source` RELATIVE to the .pvti's directory, so the
  // recorded name must be a bare filename even though we write next to the
  // collector.
  const std::string dir = directory_of(pvti_path);
  const std::string base = piece_prefix + "_r" + std::to_string(rank) + ".vti";
  const std::string piece_path = dir.empty() ? base : dir + "/" + base;

  std::vector<NamedField> ext_named;
  ext_named.reserve(fields.size());
  for (std::size_t a = 0; a < fields.size(); ++a) {
    ext_named.push_back({fields[a].name, &ext[a]});
  }
  write_vti_slab_arrays(piece_path, ext_named, global_nx, global_ny, global_nz,
                        slab_x0, slab_y0, slab_z0, origin_x, origin_y, origin_z,
                        dx, dy, dz);

  if (rank == 0) {
    std::vector<std::string> names;
    names.reserve(fields.size());
    for (const NamedField& f : fields) {
      names.push_back(f.name);
    }
    std::vector<PvtiPiece> pieces;
    for (int r = 0; r < np; ++r) {
      const Box& b = boxes[static_cast<std::size_t>(r)];
      PvtiPiece p;
      p.x0 = b.x0;
      p.x1 = b.x0 + b.nx - 1;
      p.y0 = b.y0;
      p.z0 = b.z0;
      if (split_z) {
        p.y1 = b.y0 + b.ny - 1;
        // Shared-layer convention: extend to the next rank's first z-plane.
        p.z1 = (r + 1 < np) ? boxes[static_cast<std::size_t>(r + 1)].z0
                            : b.z0 + b.nz - 1;
      } else {
        p.z1 = b.z0 + b.nz - 1;
        p.y1 = (r + 1 < np) ? boxes[static_cast<std::size_t>(r + 1)].y0
                            : b.y0 + b.ny - 1;
      }
      p.source = piece_prefix + "_r" + std::to_string(r) + ".vti";
      pieces.push_back(p);
    }
    // For 3D the collector needs the 3D form.
    if (split_z) {
      write_pvti_3d(pvti_path, names, global_nx, global_ny, global_nz, origin_x,
                    origin_y, origin_z, dx, dy, dz, pieces);
    } else {
      write_pvti_2d(pvti_path, names, global_nx, global_ny, origin_x, origin_y,
                    dx, dy, pieces);
    }
  }

  // Guarantee the contract callers rely on: when this returns, the whole frame
  // is on disk. Without it, rank 0 can return from writing the collector and
  // read another rank's piece file before that rank has created it.
  MPI_Barrier(comm);
}

}  // namespace alouette
