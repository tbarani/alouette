#include "alouette/io/Checkpoint.h"

#include "alouette/core/Runtime.h"

#include <mpi.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {

namespace {

constexpr const char* kMagic = "ALOUETTE-CHECKPOINT";
constexpr int kVersion = 1;

// The largest header line we are willing to parse. The line is
// "MAGIC version json_len\n" -- a few dozen bytes -- so this is generous; a
// longer line means the file is not ours.
constexpr int kMaxHeaderLine = 256;

// reinterpreting because this is the documented void* <-> MPI_Comm boundary
// (keeps mpi.h out of the public headers).
MPI_Comm as_comm(void* comm) {
  return (comm == nullptr) ? MPI_COMM_WORLD : reinterpret_cast<MPI_Comm>(comm);
}

std::string make_header(const CheckpointInfo& info) {
  nlohmann::json j;
  j["magic"] = kMagic;
  j["version"] = kVersion;
  j["nx"] = info.nx;
  j["ny"] = info.ny;
  j["nz"] = info.nz;
  j["lx"] = info.lx;
  j["ly"] = info.ly;
  j["lz"] = info.lz;
  j["n_fields"] = info.n_fields;
  j["time"] = info.time;
  j["model"] = info.model;
  j["field_names"] = info.field_names;
  j["dtype"] = "float64";
  const std::string body = j.dump();
  return std::string(kMagic) + " " + std::to_string(kVersion) + " " +
         std::to_string(body.size()) + "\n" + body;
}

// Global row-major linear index of this rank's local (0,0,0).
long long linear_offset(const OutputGrid& g) {
  return ((static_cast<long long>(g.local_z0) * g.global_ny) + g.local_y0) *
             g.global_nx +
         g.local_x0;
}

void check_close(const char* what, double got, double want) {
  const double scale = std::max(1.0, std::abs(want));
  if (std::abs(got - want) > 1e-12 * scale) {
    throw std::runtime_error(std::string("read_checkpoint: ") + what +
                             " mismatch (file has " + std::to_string(got) +
                             ", solver has " + std::to_string(want) + ")");
  }
}

// Parse the metadata JSON that all ranks need. Rank 0 reads it from the file
// and broadcasts it; the others just receive.
std::string read_header_json(MPI_File fh, int rank, MPI_Comm comm,
                             long long& header_len) {
  std::string body;
  long long json_len = 0;

  if (rank == 0) {
    MPI_Offset file_size = 0;
    if (MPI_File_get_size(fh, &file_size) != MPI_SUCCESS) {
      throw std::runtime_error("read_checkpoint: cannot size the file");
    }
    if (file_size < static_cast<MPI_Offset>(kMaxHeaderLine)) {
      // Fine -- the line is short; we just cannot read a full buffer.
    }

    char buf[kMaxHeaderLine];
    const int want = static_cast<int>(
        std::min<MPI_Offset>(file_size, static_cast<MPI_Offset>(kMaxHeaderLine)));
    int got = 0;
    if (want > 0) {
      MPI_Status st;
      if (MPI_File_read_at(fh, 0, buf, want, MPI_CHAR, &st) != MPI_SUCCESS) {
        throw std::runtime_error("read_checkpoint: cannot read the header");
      }
      MPI_Get_count(&st, MPI_CHAR, &got);
    }
    if (got <= 0) {
      throw std::runtime_error("read_checkpoint: the file is empty");
    }

    const void* nl = std::memchr(buf, '\n', static_cast<std::size_t>(got));
    if (nl == nullptr) {
      throw std::runtime_error(
          "read_checkpoint: no header line (not an alouette checkpoint?)");
    }
    const long long line_len =
        static_cast<const char*>(nl) - buf + 1;  // include the '\n'

    char magic[kMaxHeaderLine] = {};
    int version = 0;
    long long declared = 0;
    // The line is "MAGIC version json_len"; MAGIC has no spaces.
    if (std::sscanf(buf, "%255s %d %lld", magic, &version, &declared) != 3) {
      throw std::runtime_error("read_checkpoint: malformed header line");
    }
    if (std::strcmp(magic, kMagic) != 0) {
      throw std::runtime_error(
          std::string("read_checkpoint: not an alouette checkpoint (magic '") +
          magic + "')");
    }
    if (version != kVersion) {
      throw std::runtime_error("read_checkpoint: unsupported version " +
                               std::to_string(version) + " (this build reads " +
                               std::to_string(kVersion) + ")");
    }
    if (declared <= 0 || line_len + declared > file_size) {
      throw std::runtime_error("read_checkpoint: header claims " +
                               std::to_string(declared) +
                               " bytes of metadata, which does not fit the file");
    }

    header_len = line_len + declared;
    json_len = declared;
    body.resize(static_cast<std::size_t>(json_len));
    MPI_Status st;
    if (MPI_File_read_at(fh, static_cast<MPI_Offset>(line_len), body.data(),
                         static_cast<int>(json_len), MPI_CHAR,
                         &st) != MPI_SUCCESS) {
      throw std::runtime_error("read_checkpoint: cannot read the metadata");
    }
  }

  MPI_Bcast(&header_len, 1, MPI_LONG_LONG, 0, comm);
  MPI_Bcast(&json_len, 1, MPI_LONG_LONG, 0, comm);
  if (rank != 0) {
    body.resize(static_cast<std::size_t>(json_len));
  }
  MPI_Bcast(body.data(), static_cast<int>(json_len), MPI_CHAR, 0, comm);
  return body;
}

}  // namespace

void write_checkpoint(const std::string& path, const OutputGrid& grid,
                      const std::vector<NamedField>& fields, double time,
                      const std::string& model, void* mpi_comm) {
  MPI_Comm comm = as_comm(mpi_comm);
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &np);

  if (fields.empty()) {
    throw std::invalid_argument("write_checkpoint: no fields to save");
  }
  if (grid.global_nx <= 0 || grid.global_ny <= 0 || grid.global_nz <= 0) {
    throw std::invalid_argument("write_checkpoint: global extents must be > 0");
  }

  // All fields must be the same shape: the payload is one flat global array
  // per field, and the reader assumes a single slab geometry for all of them.
  const Field<double>* first = fields.front().data;
  if (first == nullptr) {
    throw std::invalid_argument("write_checkpoint: null field");
  }
  for (const NamedField& f : fields) {
    if (f.data == nullptr) {
      throw std::invalid_argument("write_checkpoint: null field '" + f.name + "'");
    }
    if (f.data->extent(0) != first->extent(0) ||
        f.data->extent(1) != first->extent(1) ||
        f.data->extent(2) != first->extent(2)) {
      throw std::invalid_argument(
          "write_checkpoint: all fields must share one slab shape");
    }
  }

  const int lnx = first->extent(0);
  const int lny = first->extent(1);
  const int lnz = first->extent(2);
  if (grid.local_x0 + lnx > grid.global_nx ||
      grid.local_y0 + lny > grid.global_ny ||
      grid.local_z0 + lnz > grid.global_nz) {
    throw std::invalid_argument(
        "write_checkpoint: the local slab does not fit the global grid");
  }

  CheckpointInfo info;
  info.nx = grid.global_nx;
  info.ny = grid.global_ny;
  info.nz = grid.global_nz;
  info.lx = grid.lx;
  info.ly = grid.ly;
  info.lz = grid.lz;
  info.n_fields = static_cast<int>(fields.size());
  info.time = time;
  info.model = model;
  info.field_names.reserve(fields.size());
  for (const NamedField& f : fields) {
    info.field_names.push_back(f.name);
  }

  std::string header;
  if (rank == 0) {
    header = make_header(info);
  }
  long long header_len = static_cast<long long>(header.size());
  MPI_Bcast(&header_len, 1, MPI_LONG_LONG, 0, comm);

  MPI_File fh;
  if (MPI_File_open(comm, path.c_str(), MPI_MODE_CREATE | MPI_MODE_WRONLY,
                    MPI_INFO_NULL, &fh) != MPI_SUCCESS) {
    throw std::runtime_error("write_checkpoint: cannot open " + path);
  }

  if (rank == 0) {
    if (MPI_File_write_at(fh, 0, header.data(),
                          static_cast<int>(header.size()), MPI_CHAR,
                          MPI_STATUS_IGNORE) != MPI_SUCCESS) {
      MPI_File_close(&fh);
      throw std::runtime_error("write_checkpoint: cannot write the header");
    }
  }

  const long long global_cells = static_cast<long long>(info.nx) * info.ny * info.nz;
  const long long slab_cells = static_cast<long long>(lnx) * lny * lnz;
  const long long slab_offset = linear_offset(grid);
  const double dummy = 0.0;
  const int count = static_cast<int>(slab_cells);

  for (int a = 0; a < info.n_fields; ++a) {
    const double* src = (count > 0) ? fields[a].data->data() : &dummy;
    const MPI_Offset off =
        static_cast<MPI_Offset>(header_len) * sizeof(char) +
        static_cast<MPI_Offset>(a) * global_cells * sizeof(double) +
        static_cast<MPI_Offset>(slab_offset) * sizeof(double);
    if (MPI_File_write_at_all(fh, off, src, count, MPI_DOUBLE,
                              MPI_STATUS_IGNORE) != MPI_SUCCESS) {
      MPI_File_close(&fh);
      throw std::runtime_error("write_checkpoint: cannot write field " +
                               std::to_string(a));
    }
  }

  // Truncate anything past the payload: a checkpoint overwritten by a shorter
  // one would otherwise keep a stale tail and still look well-formed.
  const MPI_Offset total =
      static_cast<MPI_Offset>(header_len) +
      static_cast<MPI_Offset>(info.n_fields) * global_cells * sizeof(double);
  MPI_File_set_size(fh, total);
  MPI_File_close(&fh);
}

CheckpointInfo read_checkpoint(const std::string& path, const OutputGrid& grid,
                               const std::vector<Field<double>*>& fields,
                               void* mpi_comm) {
  MPI_Comm comm = as_comm(mpi_comm);
  int rank = 0;
  MPI_Comm_rank(comm, &rank);

  if (fields.empty()) {
    throw std::invalid_argument("read_checkpoint: no fields to fill");
  }

  MPI_File fh;
  if (MPI_File_open(comm, path.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &fh) !=
      MPI_SUCCESS) {
    throw std::runtime_error("read_checkpoint: cannot open " + path +
                             " for reading");
  }

  long long header_len = 0;
  const std::string body = read_header_json(fh, rank, comm, header_len);

  CheckpointInfo info;
  try {
    const nlohmann::json j = nlohmann::json::parse(body);
    info.nx = j.at("nx").get<int>();
    info.ny = j.at("ny").get<int>();
    info.nz = j.at("nz").get<int>();
    info.lx = j.at("lx").get<double>();
    info.ly = j.at("ly").get<double>();
    info.lz = j.at("lz").get<double>();
    info.n_fields = j.at("n_fields").get<int>();
    info.time = j.at("time").get<double>();
    info.model = j.value("model", std::string());
    info.field_names = j.value("field_names", std::vector<std::string>());
  } catch (const std::exception& e) {
    MPI_File_close(&fh);
    throw std::runtime_error(
        std::string("read_checkpoint: cannot parse the metadata: ") + e.what());
  }

  // ---- validation: refuse a restart that would be silently wrong ----------
  try {
    if (info.nx != grid.global_nx || info.ny != grid.global_ny ||
        info.nz != grid.global_nz) {
      throw std::runtime_error(
          "read_checkpoint: grid mismatch (file " + std::to_string(info.nx) +
          "x" + std::to_string(info.ny) + "x" + std::to_string(info.nz) +
          ", solver " + std::to_string(grid.global_nx) + "x" +
          std::to_string(grid.global_ny) + "x" + std::to_string(grid.global_nz) +
          ")");
    }
    check_close("domain length Lx", info.lx, grid.lx);
    check_close("domain length Ly", info.ly, grid.ly);
    check_close("domain length Lz", info.lz, grid.lz);
    if (info.n_fields != static_cast<int>(fields.size())) {
      throw std::runtime_error(
          "read_checkpoint: field-count mismatch (file has " +
          std::to_string(info.n_fields) + ", solver has " +
          std::to_string(fields.size()) + ")");
    }
    for (Field<double>* f : fields) {
      if (f == nullptr) {
        throw std::runtime_error("read_checkpoint: null field");
      }
      if (f->extent(0) != fields.front()->extent(0) ||
          f->extent(1) != fields.front()->extent(1) ||
          f->extent(2) != fields.front()->extent(2)) {
        throw std::runtime_error(
            "read_checkpoint: all fields must share one slab shape");
      }
    }
    const int lnx = fields.front()->extent(0);
    const int lny = fields.front()->extent(1);
    const int lnz = fields.front()->extent(2);
    if (grid.local_x0 + lnx > grid.global_nx ||
        grid.local_y0 + lny > grid.global_ny ||
        grid.local_z0 + lnz > grid.global_nz) {
      throw std::runtime_error(
          "read_checkpoint: the local slab does not fit the global grid");
    }
  } catch (...) {
    MPI_File_close(&fh);
    throw;
  }

  const long long global_cells = static_cast<long long>(info.nx) * info.ny * info.nz;
  const long long slab_cells =
      static_cast<long long>(fields.front()->extent(0)) *
      fields.front()->extent(1) * fields.front()->extent(2);
  const long long slab_offset = linear_offset(grid);
  double dummy = 0.0;
  const int count = static_cast<int>(slab_cells);

  for (int a = 0; a < info.n_fields; ++a) {
    double* dst = (count > 0) ? fields[a]->data() : &dummy;
    const MPI_Offset off =
        static_cast<MPI_Offset>(header_len) +
        static_cast<MPI_Offset>(a) * global_cells * sizeof(double) +
        static_cast<MPI_Offset>(slab_offset) * sizeof(double);
    if (MPI_File_read_at_all(fh, off, dst, count, MPI_DOUBLE,
                             MPI_STATUS_IGNORE) != MPI_SUCCESS) {
      MPI_File_close(&fh);
      throw std::runtime_error("read_checkpoint: cannot read field " +
                               std::to_string(a));
    }
  }
  MPI_File_close(&fh);
  return info;
}

}  // namespace alouette
