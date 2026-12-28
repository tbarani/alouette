// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file xdmf.cxx
 * \brief Parallel HDF5 snapshot writer and XDMF 3.0 temporal collector.
 * \author Tommaso Barani
 */
#include "alouette/io/xdmf.h"

#include "../core/MpiComm.h"
#include "alouette/core/Collective.h"
#include "alouette/io/Output.h"

#include <hdf5.h>
#include <mpi.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iomanip>
#include <ios>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

namespace alouette {

namespace {

MPI_Comm asComm(void* comm) { return core::toMpiComm(comm); }

void fail(const std::string& what) {
  throw std::runtime_error("xdmf: HDF5 failed to " + what);
}

hid_t require(hid_t id, const std::string& what) {
  if (id < 0) {
    fail(what);
  }
  return id;
}

void check(herr_t status, const std::string& what) {
  if (status < 0) {
    fail(what);
  }
}

class H5Id {
 public:
  H5Id() = default;
  H5Id(hid_t id, herr_t (*closer)(hid_t)) : id_(id), closer_(closer) {}
  ~H5Id() { close(); }
  H5Id(const H5Id&) = delete;
  H5Id& operator=(const H5Id&) = delete;
  H5Id(H5Id&& o) noexcept : id_(o.id_), closer_(o.closer_) {
    o.id_ = -1;
    o.closer_ = nullptr;
  }
  H5Id& operator=(H5Id&& o) noexcept {
    if (this != &o) {
      close();
      id_ = o.id_;
      closer_ = o.closer_;
      o.id_ = -1;
      o.closer_ = nullptr;
    }
    return *this;
  }
  hid_t get() const { return id_; }

  void close(const char* what) {
    if (id_ >= 0 && closer_ != nullptr) {
      const hid_t id = id_;
      const auto closer = closer_;
      id_ = -1;
      closer_ = nullptr;
      if (closer(id) < 0) {
        fail(what);
      }
    }
  }

  void close() {
    if (id_ >= 0 && closer_ != nullptr) {
      closer_(id_);
    }
    id_ = -1;
    closer_ = nullptr;
  }

 private:
  hid_t id_{-1};
  herr_t (*closer_)(hid_t){nullptr};
};

int commSize(MPI_Comm comm) {
  int size = 1;
  MPI_Comm_size(comm, &size);
  return size;
}

bool isContiguousSlab(const OutputGrid& grid, int lnx, int lny, int lnz) {
  if (lnx <= 0 || lny <= 0 || lnz <= 0) {
    return true;
  }
  if (lnz == 1 && lny == 1) {
    return true;
  }
  if (lnz == 1 && lnx == grid.global_nx) {
    return true;
  }
  return lnx == grid.global_nx && lny == grid.global_ny;
}

H5Id makeFileAccessPlist(MPI_Comm comm, void* opaque_comm, int comm_size) {
  if (comm_size <= 1) {
    return H5Id(H5P_DEFAULT, nullptr);
  }
  H5Id fapl(H5Pcreate(H5P_FILE_ACCESS), H5Pclose);
  const std::string create_failure = core::collectiveFailure(
      fapl.get() >= 0, "HDF5 failed to create file-access property list",
      opaque_comm);
  if (!create_failure.empty()) {
    throw std::runtime_error(create_failure);
  }
  const herr_t rc = H5Pset_fapl_mpio(fapl.get(), comm, MPI_INFO_NULL);
  const std::string mpio_failure = core::collectiveFailure(
      rc >= 0, "HDF5 failed to enable parallel file access", opaque_comm);
  if (!mpio_failure.empty()) {
    throw std::runtime_error(mpio_failure);
  }
  return fapl;
}

H5Id slabMemorySpace(int lnx, int lny, int lnz) {
  if (lnx <= 0 || lny <= 0 || lnz <= 0) {
    return H5Id(require(H5Screate(H5S_NULL), "create a null dataspace"),
                H5Sclose);
  }
  const hsize_t mdims[3] = {static_cast<hsize_t>(lnz),
                            static_cast<hsize_t>(lny),
                            static_cast<hsize_t>(lnx)};
  return H5Id(require(H5Screate_simple(3, mdims, nullptr),
                      "create the memory dataspace"),
              H5Sclose);
}

void selectSlab(hid_t fspace, const OutputGrid& grid, int lnx, int lny,
                 int lnz) {
  if (lnx <= 0 || lny <= 0 || lnz <= 0) {
    check(H5Sselect_none(fspace), "select nothing");
    return;
  }
  const hsize_t start[3] = {static_cast<hsize_t>(grid.local_z0),
                            static_cast<hsize_t>(grid.local_y0),
                            static_cast<hsize_t>(grid.local_x0)};
  const hsize_t count[3] = {static_cast<hsize_t>(lnz),
                            static_cast<hsize_t>(lny),
                            static_cast<hsize_t>(lnx)};
  check(H5Sselect_hyperslab(fspace, H5S_SELECT_SET, start, nullptr, count,
                            nullptr),
        "select the slab");
}

struct XdmfEntry {
  double time{0.0};
  std::string h5_file;
  std::string grid_xml;
};

int parseFrameSuffix(const std::string& filename) {
  const std::string base = std::filesystem::path(filename).filename().string();
  const std::size_t dot = base.find_last_of('.');
  const std::string stem = (dot == std::string::npos) ? base : base.substr(0, dot);
  const std::size_t under = stem.find_last_of('_');
  if (under == std::string::npos || under + 1 >= stem.size()) {
    return -1;
  }
  const std::string digits = stem.substr(under + 1);
  for (unsigned char ch : digits) {
    if (!std::isdigit(ch)) {
      return -1;
    }
  }
  int idx = -1;
  const auto res =
      std::from_chars(digits.data(), digits.data() + digits.size(), idx);
  if (res.ec != std::errc{} || res.ptr != digits.data() + digits.size()) {
    return -1;
  }
  return idx;
}

std::string extractAttr(const std::string& tag, const std::string& key) {
  const std::string needle = key + "=\"";
  const std::size_t pos = tag.find(needle);
  if (pos == std::string::npos) {
    return {};
  }
  const std::size_t start = pos + needle.size();
  const std::size_t end = tag.find('"', start);
  if (end == std::string::npos) {
    return {};
  }
  return tag.substr(start, end - start);
}

std::vector<XdmfEntry> parseExistingXdmf(const std::string& path,
                                           double restart_time) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("XdmfWriter: cannot open existing file " + path);
  }
  std::ostringstream buf;
  buf << in.rdbuf();
  const std::string text = buf.str();

  // Refuse arbitrary or truncated input BEFORE the constructor can open the
  // file with std::ios::trunc (Track C C1 collector-validation amendment): a
  // genuine collector carries the Xdmf root, then a temporal collection whose
  // nested Uniform grids close with BALANCED open/close depth, then the
  // collection's own closing tag and the root closing tag. Marker presence
  // alone is insufficient because the nested Uniform grids also close with
  // the same grid closing tag, so the depth is tracked explicitly. A valid
  // EMPTY collection passes the gate; anything missing, truncated, or
  // unbalanced throws.
  const std::size_t npos = std::string::npos;
  const std::size_t root = text.find("<Xdmf");
  const std::size_t root_end = (root == npos) ? npos : text.find('>', root);
  std::size_t collection_end = npos;
  if (root_end != npos) {
    std::size_t scan = root_end + 1;
    while (true) {
      const std::size_t grid = text.find("<Grid", scan);
      if (grid == npos) {
        break;
      }
      const std::size_t tag_end = text.find('>', grid);
      if (tag_end == npos) {
        break;
      }
      const std::string tag = text.substr(grid, tag_end - grid + 1);
      if (extractAttr(tag, "GridType") == "Collection" &&
          extractAttr(tag, "CollectionType") == "Temporal") {
        collection_end = tag_end + 1;
        break;
      }
      scan = tag_end + 1;
    }
  }
  std::size_t collection_close = npos;
  if (collection_end != npos) {
    std::size_t depth = 1;
    std::size_t scan = collection_end;
    while (true) {
      const std::size_t open = text.find("<Grid", scan);
      const std::size_t close = text.find("</Grid>", scan);
      if (open == npos && close == npos) {
        break;
      }
      if (open != npos && (close == npos || open < close)) {
        const std::size_t tag_end = text.find('>', open);
        if (tag_end == npos) {
          break;
        }
        ++depth;
        scan = tag_end + 1;
      } else {
        --depth;
        scan = close + std::string("</Grid>").size();
        if (depth == 0) {
          collection_close = close;
          break;
        }
      }
    }
  }
  const std::size_t document_end =
      (collection_close == npos)
          ? npos
          : text.find("</Xdmf",
                      collection_close + std::string("</Grid>").size());
  if (root == npos || root_end == npos || collection_end == npos ||
      collection_close == npos || document_end == npos) {
    throw std::runtime_error("XdmfWriter: malformed collector " + path +
                             ": missing or unbalanced Xdmf root/temporal "
                             "collection structure");
  }

  std::vector<XdmfEntry> entries;
  const bool filter_time = std::isfinite(restart_time);

  // Locate each Uniform <Grid ...> ... </Grid> inside the Temporal Collection.
  std::size_t pos = 0;
  while (true) {
    const std::size_t grid_pos = text.find("<Grid", pos);
    if (grid_pos == std::string::npos) {
      break;
    }
    const std::size_t tag_end = text.find('>', grid_pos);
    if (tag_end == std::string::npos) {
      throw std::runtime_error("XdmfWriter: malformed <Grid> tag in " + path);
    }
    const std::string open_tag = text.substr(grid_pos, tag_end - grid_pos + 1);
    const std::string grid_type = extractAttr(open_tag, "GridType");
    if (grid_type == "Collection") {
      pos = tag_end + 1;
      continue;
    }
    if (grid_type != "Uniform") {
      pos = tag_end + 1;
      continue;
    }
    const std::size_t close_pos = text.find("</Grid>", tag_end + 1);
    if (close_pos == std::string::npos) {
      throw std::runtime_error("XdmfWriter: unclosed Uniform <Grid> in " + path);
    }
    const std::size_t block_end = close_pos + std::string("</Grid>").size();
    // Preserve leading spaces on the line if present.
    std::size_t line_start = grid_pos;
    while (line_start > 0 && text[line_start - 1] == ' ') {
      --line_start;
    }
    const std::string block = text.substr(line_start, block_end - line_start);

    const std::size_t time_pos = block.find("<Time");
    if (time_pos == std::string::npos) {
      throw std::runtime_error("XdmfWriter: Uniform <Grid> missing <Time> in " +
                               path);
    }
    const std::size_t time_end = block.find('>', time_pos);
    if (time_end == std::string::npos) {
      throw std::runtime_error("XdmfWriter: malformed <Time> tag in " + path);
    }
    const std::string time_tag = block.substr(time_pos, time_end - time_pos + 1);
    const std::string val_str = extractAttr(time_tag, "Value");
    if (val_str.empty()) {
      throw std::runtime_error("XdmfWriter: <Time> missing Value in " + path);
    }
    double t = 0.0;
    const auto res =
        std::from_chars(val_str.data(), val_str.data() + val_str.size(), t);
    if (res.ec != std::errc{} || res.ptr != val_str.data() + val_str.size() ||
        !std::isfinite(t)) {
      throw std::runtime_error("XdmfWriter: invalid <Time Value=\"" + val_str +
                               "\"> in " + path);
    }

    std::string h5_file;
    const std::size_t hdf_pos = block.find("Format=\"HDF\"");
    if (hdf_pos != std::string::npos) {
      const std::size_t gt = block.find('>', hdf_pos);
      const std::size_t lt = block.find('<', gt + 1);
      if (gt != std::string::npos && lt != std::string::npos) {
        const std::string ref = block.substr(gt + 1, lt - gt - 1);
        const std::size_t colon = ref.find(":/");
        if (colon != std::string::npos) {
          h5_file = ref.substr(0, colon);
        }
      }
    }

    if (!filter_time || t < restart_time) {
      entries.push_back({t, h5_file, block + "\n"});
    }
    pos = block_end;
  }
  return entries;
}

}  // namespace

void writeHdf5Snapshot(const std::string& path, const OutputGrid& grid,
                         void* mpi_comm,
                         const std::vector<NamedField>& fields) {
  MPI_Comm comm = asComm(mpi_comm);
  void* const opaque_comm = core::fromMpiComm(comm);

  int lnx = 0;
  int lny = 0;
  int lnz = 0;
  core::collectiveGuard(opaque_comm, "writeHdf5Snapshot preflight", [&] {
    if (path.empty()) {
      throw std::invalid_argument("writeHdf5Snapshot: path must not be empty");
    }
    if (fields.empty()) {
      throw std::invalid_argument("writeHdf5Snapshot: no fields to write");
    }
    if (grid.global_nx <= 0 || grid.global_ny <= 0 || grid.global_nz <= 0) {
      throw std::invalid_argument(
          "writeHdf5Snapshot: global extents must be > 0");
    }
    std::unordered_set<std::string> seen_names;
    const Field<double>* first = fields.front().data;
    if (first == nullptr) {
      throw std::invalid_argument("writeHdf5Snapshot: null field");
    }
    for (const NamedField& f : fields) {
      if (f.name.empty()) {
        throw std::invalid_argument(
            "writeHdf5Snapshot: field name must not be empty");
      }
      if (!seen_names.insert(f.name).second) {
        throw std::invalid_argument(
            "writeHdf5Snapshot: duplicate field name '" + f.name + "'");
      }
      if (f.data == nullptr) {
        throw std::invalid_argument("writeHdf5Snapshot: null field '" +
                                    f.name + "'");
      }
      if (f.data->residency() != FieldResidency::Host) {
        throw std::invalid_argument(
            "writeHdf5Snapshot: fields must be staged on Host");
      }
      if (f.data->extent(0) != first->extent(0) ||
          f.data->extent(1) != first->extent(1) ||
          f.data->extent(2) != first->extent(2)) {
        throw std::invalid_argument(
            "writeHdf5Snapshot: all fields must share one slab shape");
      }
    }
    lnx = first->extent(0);
    lny = first->extent(1);
    lnz = first->extent(2);
    if (grid.local_x0 < 0 || grid.local_y0 < 0 || grid.local_z0 < 0 ||
        grid.local_x0 + lnx > grid.global_nx ||
        grid.local_y0 + lny > grid.global_ny ||
        grid.local_z0 + lnz > grid.global_nz) {
      throw std::invalid_argument(
          "writeHdf5Snapshot: local slab does not fit the global grid");
    }
  });

  const int comm_size = commSize(comm);
  int all_contiguous = isContiguousSlab(grid, lnx, lny, lnz) ? 1 : 0;
  if (comm_size > 1) {
    int local_contiguous = all_contiguous;
    MPI_Allreduce(&local_contiguous, &all_contiguous, 1, MPI_INT, MPI_LAND,
                  comm);
  }

  H5Id fapl = makeFileAccessPlist(comm, opaque_comm, comm_size);

  const std::string tmp = path + ".tmp";
  H5Id file(H5Fcreate(tmp.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, fapl.get()),
            H5Fclose);
  const std::string create_failure = core::collectiveFailure(
      file.get() >= 0, "writeHdf5Snapshot: HDF5 failed to create " + tmp,
      opaque_comm);
  if (!create_failure.empty()) {
    throw std::runtime_error(create_failure);
  }

  const hsize_t dims[3] = {static_cast<hsize_t>(grid.global_nz),
                           static_cast<hsize_t>(grid.global_ny),
                           static_cast<hsize_t>(grid.global_nx)};
  H5Id fspace;
  H5Id mspace;
  H5Id dcpl;
  H5Id dxpl;
  core::collectiveGuard(opaque_comm, "writeHdf5Snapshot", [&] {
    fspace = H5Id(
        require(H5Screate_simple(3, dims, nullptr), "create the dataspace"),
        H5Sclose);
    mspace = slabMemorySpace(lnx, lny, lnz);
    selectSlab(fspace.get(), grid, lnx, lny, lnz);

    dcpl = H5Id(
        require(H5Pcreate(H5P_DATASET_CREATE),
                "create a dataset-creation list"),
        H5Pclose);
    check(H5Pset_fill_time(dcpl.get(), H5D_FILL_TIME_NEVER),
          "disable dataset fill-value initialization");

    if (comm_size <= 1) {
      dxpl = H5Id(H5P_DEFAULT, nullptr);
    } else {
      dxpl = H5Id(
          require(H5Pcreate(H5P_DATASET_XFER), "create a transfer list"),
          H5Pclose);
      check(H5Pset_dxpl_mpio(dxpl.get(), all_contiguous
                                             ? H5FD_MPIO_INDEPENDENT
                                             : H5FD_MPIO_COLLECTIVE),
            "configure parallel transfer mode");
    }
  });

  const bool empty = (lnx <= 0 || lny <= 0 || lnz <= 0);
  const double dummy = 0.0;
  for (const NamedField& f : fields) {
    const std::string dset_path = "/" + f.name;
    H5Id dset(H5Dcreate2(file.get(), dset_path.c_str(), H5T_NATIVE_DOUBLE,
                         fspace.get(), H5P_DEFAULT, dcpl.get(), H5P_DEFAULT),
              H5Oclose);
    const std::string dcreate_failure = core::collectiveFailure(
        dset.get() >= 0,
        "writeHdf5Snapshot: HDF5 failed to create dataset " + dset_path,
        opaque_comm);
    if (!dcreate_failure.empty()) {
      throw std::runtime_error(dcreate_failure);
    }
    const void* buf = empty ? static_cast<const void*>(&dummy)
                            : static_cast<const void*>(f.data->data());
    const herr_t write_status =
        H5Dwrite(dset.get(), H5T_NATIVE_DOUBLE, mspace.get(), fspace.get(),
                 dxpl.get(), buf);
    const std::string close_what = "close dataset " + dset_path;
    core::collectiveGuard(opaque_comm, "writeHdf5Snapshot",
                           [&] { dset.close(close_what.c_str()); });
    const std::string write_failure = core::collectiveFailure(
        write_status >= 0,
        "writeHdf5Snapshot: HDF5 failed to write dataset " + dset_path,
        opaque_comm);
    if (!write_failure.empty()) {
      throw std::runtime_error(write_failure);
    }
  }

  core::collectiveGuard(opaque_comm, "writeHdf5Snapshot",
                         [&] { file.close("close snapshot file"); });

  if (comm_size > 1) {
    MPI_Barrier(comm);
  }

  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  bool renamed = true;
  std::string rename_error;
  try {
    if (rank == 0) {
      std::error_code ec;
      std::filesystem::rename(tmp, path, ec);
      if (ec) {
        renamed = false;
        rename_error = "writeHdf5Snapshot: cannot rename " + tmp + " to " +
                       path + ": " + ec.message();
      }
    }
  } catch (const std::exception& error) {
    renamed = false;
    rename_error = std::string("writeHdf5Snapshot: rename failed: ") +
                   error.what();
  }
  const std::string rename_failure =
      core::collectiveFailure(renamed, rename_error, opaque_comm);
  if (!rename_failure.empty()) {
    throw std::runtime_error(rename_failure);
  }
}

XdmfWriter::XdmfWriter(const std::string& path, const OutputGrid& grid,
                       bool append, double restart_time)
    : nx_(grid.global_nx),
      ny_(grid.global_ny),
      nz_(grid.global_nz),
      ox_(grid.origin_x),
      oy_(grid.origin_y),
      oz_(grid.global_nz == 1 ? 0.0 : grid.origin_z),
      dx_(grid.dx()),
      dy_(grid.dy()),
      dz_(grid.global_nz == 1 ? 1.0 : grid.dz()) {
  if (nx_ <= 0 || ny_ <= 0 || nz_ <= 0) {
    throw std::invalid_argument(
        "XdmfWriter: global extents must be positive");
  }
  if (!(grid.lx > 0.0) || !(grid.ly > 0.0) || !(grid.lz > 0.0)) {
    throw std::invalid_argument(
        "XdmfWriter: domain lengths must be positive");
  }

  std::vector<XdmfEntry> retained;
  if (append) {
    std::error_code ec;
    const bool exists = std::filesystem::exists(path, ec);
    if (ec) {
      throw std::runtime_error("XdmfWriter: cannot stat " + path + ": " +
                               ec.message());
    }
    if (exists) {
      retained = parseExistingXdmf(path, restart_time);
    }
  }

  out_.open(path, std::ios::binary | std::ios::trunc);
  if (!out_) {
    throw std::runtime_error("XdmfWriter: cannot open " + path);
  }
  out_ << "<?xml version=\"1.0\"?>\n";
  out_ << "<Xdmf Version=\"3.0\">\n";
  out_ << "  <Domain>\n";
  out_ << "    <Grid Name=\"TimeSeries\" GridType=\"Collection\" "
          "CollectionType=\"Temporal\">\n";
  for (const XdmfEntry& e : retained) {
    out_ << e.grid_xml;
    ++count_;
    const int parsed = parseFrameSuffix(e.h5_file);
    next_frame_ = std::max(next_frame_ + 1, parsed + 1);
  }
  writeFooter();
}

XdmfWriter::~XdmfWriter() { close(); }

void XdmfWriter::writeFooter() {
  const std::streampos here = out_.tellp();
  out_ << "    </Grid>\n";
  out_ << "  </Domain>\n";
  out_ << "</Xdmf>\n";
  out_.flush();
  out_.seekp(here);
}

void XdmfWriter::append(double time, const std::string& h5_file,
                        const std::vector<std::string>& field_names) {
  if (h5_file.empty()) {
    throw std::invalid_argument("XdmfWriter::append: h5_file must not be empty");
  }
  if (field_names.empty()) {
    throw std::invalid_argument(
        "XdmfWriter::append: field_names must not be empty");
  }
  for (const std::string& name : field_names) {
    if (name.empty()) {
      throw std::invalid_argument(
          "XdmfWriter::append: field name must not be empty");
    }
  }

  const std::string h5_basename =
      std::filesystem::path(h5_file).filename().string();
  const std::string dims = std::to_string(nz_) + " " + std::to_string(ny_) +
                           " " + std::to_string(nx_);

  std::ostringstream xml;
  xml << std::setprecision(17);
  xml << "      <Grid Name=\"Frame_" << count_ << "\" GridType=\"Uniform\">\n";
  xml << "        <Time Value=\"" << time << "\"/>\n";
  xml << "        <Topology TopologyType=\"3DCoRectMesh\" Dimensions=\""
      << dims << "\"/>\n";
  xml << "        <Geometry GeometryType=\"ORIGIN_DXDYDZ\">\n";
  xml << "          <DataItem Name=\"Origin\" Dimensions=\"3\" "
         "NumberType=\"Float\" Precision=\"8\" Format=\"XML\">"
      << oz_ << " " << oy_ << " " << ox_ << "</DataItem>\n";
  xml << "          <DataItem Name=\"DxDyDz\" Dimensions=\"3\" "
         "NumberType=\"Float\" Precision=\"8\" Format=\"XML\">"
      << dz_ << " " << dy_ << " " << dx_ << "</DataItem>\n";
  xml << "        </Geometry>\n";
  for (const std::string& name : field_names) {
    xml << "        <Attribute Name=\"" << name
        << "\" AttributeType=\"Scalar\" Center=\"Node\">\n";
    xml << "          <DataItem Dimensions=\"" << dims
        << "\" NumberType=\"Float\" Precision=\"8\" Format=\"HDF\">"
        << h5_basename << ":/" << name << "</DataItem>\n";
    xml << "        </Attribute>\n";
  }
  xml << "      </Grid>\n";

  out_ << xml.str();
  writeFooter();
  if (!out_) {
    throw std::runtime_error("XdmfWriter::append: failed while writing XDMF");
  }
  ++count_;
  const int parsed = parseFrameSuffix(h5_basename);
  next_frame_ = std::max(next_frame_ + 1, parsed + 1);
}

void XdmfWriter::close() {
  if (!out_.is_open()) return;
  out_.seekp(0, std::ios::end);
  out_.flush();
  out_.close();
}

}  // namespace alouette
