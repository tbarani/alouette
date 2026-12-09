// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file pvti.cxx
 * \brief Parallel .pvti mosaic writer, including the one-point shared layer
 *        VTK requires.
 * \author Tommaso Barani
 */
#include "alouette/io/pvti.h"

#include "alouette/core/Collective.h"
#include "../core/MpiComm.h"
#include "alouette/io/vti.h"

#include <mpi.h>

#include <algorithm>
#include <fstream>
#include <iomanip>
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
  // A11 (the 2026-11-09 audit): full precision for the geometry, matching the
  // .vti piece writer (vti.cxx). The default 6 significant digits put about
  // 3e-7 relative error into Spacing, invisible until something reconstructs
  // coordinates from the mosaic.
  xml << std::setprecision(17);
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
  // A11 (the 2026-11-09 audit): the same full-precision geometry as the .vti
  // piece writer (vti.cxx).
  xml << std::setprecision(17);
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
                       void* mpi_comm, VtiEncoding encoding) {
  // Documented void* <-> MPI_Comm boundary (keeps mpi.h out of public headers).
  MPI_Comm comm = core::to_mpi_comm(mpi_comm);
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

  // The backend never splits x (r2c requires it, and the 3D fallback uses
  // make_procgrid2d(world, 0, ...)), so a box may have a +y neighbour, a +z
  // neighbour, both (the two-axis split), or neither. VTK requires adjacent
  // pieces to share one point layer on EVERY split axis.
  for (const Box& b : boxes) {
    if (b.nx <= 0 || b.ny <= 0 || b.nz <= 0) {
      throw std::invalid_argument(
          "write_pvti_mosaic: an idle rank (zero cells) cannot take part; "
          "the backend refuses empty pencils");
    }
  }

  // Neighbour lookup by exact box match. The boxes partition the global grid,
  // so a missing neighbour means the partition is not the Cartesian y/z grid
  // this writer requires; refuse rather than emit a mosaic with a hole.
  auto find_neighbour = [&boxes](int r, int axis, int direction) -> int {
    const Box& mine = boxes[static_cast<std::size_t>(r)];
    for (int q = 0; q < static_cast<int>(boxes.size()); ++q) {
      if (q == r) {
        continue;
      }
      const Box& b = boxes[static_cast<std::size_t>(q)];
      if (b.x0 != mine.x0 || b.nx != mine.nx) {
        continue;
      }
      if (axis == 1) {
        if (b.z0 != mine.z0 || b.nz != mine.nz) {
          continue;
        }
        if (direction > 0 ? b.y0 == mine.y0 + mine.ny
                          : b.y0 + b.ny == mine.y0) {
          return q;
        }
      } else {
        if (b.y0 != mine.y0 || b.ny != mine.ny) {
          continue;
        }
        if (direction > 0 ? b.z0 == mine.z0 + mine.nz
                          : b.z0 + b.nz == mine.z0) {
          return q;
        }
      }
    }
    return -1;
  };

  const bool has_y_next = (mine.y0 + mine.ny < global_ny);
  const bool has_z_next = (mine.z0 + mine.nz < global_nz);
  const int y_next = find_neighbour(rank, 1, +1);
  const int y_prev = find_neighbour(rank, 1, -1);
  const int z_next = find_neighbour(rank, 2, +1);
  const int z_prev = find_neighbour(rank, 2, -1);
  if ((has_y_next && y_next < 0) || (!has_y_next && y_next >= 0) ||
      (has_z_next && z_next < 0) || (!has_z_next && z_next >= 0)) {
    throw std::invalid_argument(
        "write_pvti_mosaic: the gathered boxes are not a Cartesian y/z grid; "
        "the shared-layer exchange would leave a hole");
  }

  const int y_send = (y_prev >= 0) ? y_prev : MPI_PROC_NULL;
  const int y_recv = (y_next >= 0) ? y_next : MPI_PROC_NULL;
  const int z_send = (z_prev >= 0) ? z_prev : MPI_PROC_NULL;
  const int z_recv = (z_next >= 0) ? z_next : MPI_PROC_NULL;

  const int ext_ny = ny + (has_y_next ? 1 : 0);
  const int ext_nz = nz + (has_z_next ? 1 : 0);

  std::vector<Field<double>> ext;
  ext.reserve(fields.size());
  std::vector<double> halo_z(static_cast<std::size_t>(nx) * ny, 0.0);
  std::vector<double> send_y(static_cast<std::size_t>(nx) * ext_nz, 0.0);
  std::vector<double> halo_y(static_cast<std::size_t>(nx) * ext_nz, 0.0);

  for (std::size_t a = 0; a < fields.size(); ++a) {
    const Field<double>& src = *fields[a].data;
    ext.emplace_back("pvti_ext", nx, ext_ny, ext_nz);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          ext[a].host(i, j, k) = src.host(i, j, k);
        }
      }
    }

    // Z first: send our first z-plane (src.data() is the contiguous k = 0
    // plane) to the previous z rank and receive the next z rank's first
    // z-plane. The receive is copied into the extended k = nz plane.
    if (z_send != MPI_PROC_NULL || z_recv != MPI_PROC_NULL) {
      if (MPI_Sendrecv(src.data(), nx * ny, MPI_DOUBLE, z_send, kHaloTag,
                       halo_z.data(), nx * ny, MPI_DOUBLE, z_recv, kHaloTag,
                       comm, MPI_STATUS_IGNORE) != MPI_SUCCESS) {
        throw std::runtime_error("write_pvti_mosaic: z halo exchange failed");
      }
      if (has_z_next) {
        for (int j = 0; j < ny; ++j) {
          for (int i = 0; i < nx; ++i) {
            ext[a].host(i, j, nz) =
                halo_z[static_cast<std::size_t>(j) * nx + i];
          }
        }
      }
    }

    // Then y: send the first y-plane of the Z-EXTENDED field (it already
    // carries the z halo) and receive the next y rank's first y-plane, which
    // carries its own z halo. The corner element arrives with this second
    // exchange.
    if (y_send != MPI_PROC_NULL || y_recv != MPI_PROC_NULL) {
      if (y_send != MPI_PROC_NULL) {
        for (int k = 0; k < ext_nz; ++k) {
          for (int i = 0; i < nx; ++i) {
            send_y[static_cast<std::size_t>(k) * nx + i] = ext[a].host(i, 0, k);
          }
        }
      }
      if (MPI_Sendrecv(send_y.data(), nx * ext_nz, MPI_DOUBLE, y_send,
                       kHaloTag + 1, halo_y.data(), nx * ext_nz, MPI_DOUBLE,
                       y_recv, kHaloTag + 1, comm, MPI_STATUS_IGNORE) !=
          MPI_SUCCESS) {
        throw std::runtime_error("write_pvti_mosaic: y halo exchange failed");
      }
      if (has_y_next) {
        for (int k = 0; k < ext_nz; ++k) {
          for (int i = 0; i < nx; ++i) {
            ext[a].host(i, ny, k) =
                halo_y[static_cast<std::size_t>(k) * nx + i];
          }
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
  core::collective_guard(mpi_comm, "write_pvti_mosaic", [&] {
    write_vti_slab_arrays(piece_path, ext_named, global_nx, global_ny,
                          global_nz, slab_x0, slab_y0, slab_z0, origin_x,
                          origin_y, origin_z, dx, dy, dz, encoding);

    if (rank == 0) {
      std::vector<std::string> names;
      names.reserve(fields.size());
      for (const NamedField& f : fields) {
        names.push_back(f.name);
      }
      std::vector<PvtiPiece> pieces;
      for (int r = 0; r < np; ++r) {
        const Box& b = boxes[static_cast<std::size_t>(r)];
        const int ry = find_neighbour(r, 1, +1);
        const int rz = find_neighbour(r, 2, +1);
        PvtiPiece p;
        p.x0 = b.x0;
        p.x1 = b.x0 + b.nx - 1;
        p.y0 = b.y0;
        p.y1 = b.y0 + b.ny - 1 + (ry >= 0 ? 1 : 0);
        p.z0 = b.z0;
        p.z1 = b.z0 + b.nz - 1 + (rz >= 0 ? 1 : 0);
        p.source = piece_prefix + "_r" + std::to_string(r) + ".vti";
        pieces.push_back(p);
      }
      // The collector form follows the GRID, not the split: a 3D grid needs
      // the 3D WholeExtent even when it is split only along y.
      if (global_nz > 1) {
        write_pvti_3d(pvti_path, names, global_nx, global_ny, global_nz,
                      origin_x, origin_y, origin_z, dx, dy, dz, pieces);
      } else {
        write_pvti_2d(pvti_path, names, global_nx, global_ny, origin_x,
                      origin_y, dx, dy, pieces);
      }
    }
  });

  // Guarantee the contract callers rely on: when this returns, the whole frame
  // is on disk. Without it, rank 0 can return from writing the collector and
  // read another rank's piece file before that rank has created it.
  MPI_Barrier(comm);
}

}  // namespace alouette
