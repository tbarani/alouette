#include "alouette/io/pvti.h"

#include "alouette/io/vti.h"

#include <mpi.h>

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
  int nx{0};
  int ny{0};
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
        << p.y1 << " 0 0\" Source=\"" << p.source << "\"/>\n";
  }
  xml << "  </PImageData>\n";
  xml << "</VTKFile>\n";

  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("write_pvti_2d: cannot open " + path);
  }
  out << xml.str();
}

void write_pvti_mosaic(const std::string& pvti_path,
                       const std::string& piece_prefix,
                       const std::vector<NamedField>& fields, int global_nx,
                       int global_ny, int slab_x0, int slab_y0, double origin_x,
                       double origin_y, double dx, double dy, void* mpi_comm) {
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
  const int nx = fields.front().data->extent(0);
  const int ny = fields.front().data->extent(1);
  if (nx <= 0 || ny <= 0) {
    throw std::invalid_argument("write_pvti_mosaic: this rank owns no cells");
  }
  for (const NamedField& f : fields) {
    if (f.data->extent(0) != nx || f.data->extent(1) != ny) {
      throw std::invalid_argument(
          "write_pvti_mosaic: all fields must share the same extents");
    }
  }

  Box mine{slab_x0, slab_y0, nx, ny};
  std::vector<Box> boxes(static_cast<std::size_t>(np));
  if (MPI_Allgather(&mine, 4, MPI_INT, boxes.data(), 4, MPI_INT, comm) !=
      MPI_SUCCESS) {
    throw std::runtime_error("write_pvti_mosaic: box exchange failed");
  }
  for (const Box& b : boxes) {
    if (b.ny <= 0) {
      throw std::invalid_argument(
          "write_pvti_mosaic: an idle rank (zero rows) cannot take part; the "
          "mosaic needs np <= the y extent");
    }
  }

  // VTK requires adjacent pieces to SHARE one point layer, so this rank's
  // piece spans rows [slab_y0, next_slab_y0] inclusive. Filling that extra row
  // needs the next rank's first row: a one-row halo, for every array.
  //
  // EVERY rank calls the exchange, with MPI_PROC_NULL standing in for a
  // missing neighbour. Gating the call on "do I have a successor?" is wrong:
  // the LAST rank still has to SEND its first row to its predecessor, and if
  // it skips the call its predecessor waits for a message that never comes.
  const bool has_next = (rank + 1 < np);
  const int prev = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
  const int next = has_next ? rank + 1 : MPI_PROC_NULL;

  const int ext_ny = has_next ? ny + 1 : ny;
  std::vector<Field<double>> ext;
  ext.reserve(fields.size());
  std::vector<double> next_first_row(static_cast<std::size_t>(nx), 0.0);
  for (std::size_t a = 0; a < fields.size(); ++a) {
    ext.emplace_back("pvti_ext", nx, ext_ny);
    const Field<double>& src = *fields[a].data;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        ext[a].host(i, j) = src.host(i, j);
      }
    }
    // Send my first row to my predecessor; receive my successor's first row.
    if (MPI_Sendrecv(src.data(), nx, MPI_DOUBLE, prev, kHaloTag,
                     next_first_row.data(), nx, MPI_DOUBLE, next, kHaloTag,
                     comm, MPI_STATUS_IGNORE) != MPI_SUCCESS) {
      throw std::runtime_error("write_pvti_mosaic: halo exchange failed");
    }
    if (has_next) {
      for (int i = 0; i < nx; ++i) {
        ext[a].host(i, ny) = next_first_row[static_cast<std::size_t>(i)];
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
  write_vti_2d_slab_arrays(piece_path, ext_named, global_nx, global_ny, slab_x0,
                           slab_y0, origin_x, origin_y, dx, dy);

  if (rank == 0) {
    std::vector<std::string> names;
    names.reserve(fields.size());
    for (const NamedField& f : fields) {
      names.push_back(f.name);
    }
    std::vector<PvtiPiece> pieces;
    for (int r = 0; r < np; ++r) {
      const Box& b = boxes[static_cast<std::size_t>(r)];
      // Shared-layer convention: extend to the next rank's first row.
      const int y1 = (r + 1 < np) ? boxes[static_cast<std::size_t>(r + 1)].y0
                                  : b.y0 + b.ny - 1;
      pieces.push_back({b.x0, b.x0 + b.nx - 1, b.y0, y1,
                        piece_prefix + "_r" + std::to_string(r) + ".vti"});
    }
    write_pvti_2d(pvti_path, names, global_nx, global_ny, origin_x, origin_y,
                  dx, dy, pieces);
  }

  // Guarantee the contract callers rely on: when this returns, the whole frame
  // is on disk. Without it, rank 0 can return from writing the collector and
  // read another rank's piece file before that rank has created it.
  MPI_Barrier(comm);
}

}  // namespace alouette
