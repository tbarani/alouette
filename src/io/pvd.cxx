// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file pvd.cxx
 * \brief PvdWriter: the .pvd collector, kept parseable at every moment.
 * \author Tommaso Barani
 */
#include "alouette/io/pvd.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <ios>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace alouette {

namespace {

struct PvdEntry {
  double time{0.0};
  std::string time_text;
  std::string file;
};

std::string extract_attr(const std::string& tag, const std::string& key) {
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

int parse_frame_suffix(const std::string& filename) {
  const std::size_t slash = filename.find_last_of('/');
  const std::string base =
      (slash == std::string::npos) ? filename : filename.substr(slash + 1);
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

std::vector<PvdEntry> parse_existing_pvd(const std::string& path,
                                         double restart_time) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("PvdWriter: cannot open existing file " + path);
  }
  std::ostringstream buf;
  buf << in.rdbuf();
  const std::string text = buf.str();

  // Refuse arbitrary or truncated input BEFORE the constructor can open the
  // file with std::ios::trunc (Track C C1 collector-validation amendment): a
  // genuine collector carries the VTK root and the collection open/close
  // structure, in this order. A valid EMPTY collection passes the gate;
  // anything missing, truncated, or out of order throws.
  const std::size_t vtk = text.find("<VTKFile");
  const std::size_t vtk_end =
      (vtk == std::string::npos) ? std::string::npos : text.find('>', vtk);
  const std::size_t collection =
      (vtk_end == std::string::npos)
          ? std::string::npos
          : text.find("<Collection>", vtk_end);
  const std::size_t collection_end =
      (collection == std::string::npos)
          ? std::string::npos
          : text.find("</Collection>", collection);
  const std::size_t document_end =
      (collection_end == std::string::npos)
          ? std::string::npos
          : text.find("</VTKFile>", collection_end);
  if (vtk == std::string::npos || vtk_end == std::string::npos ||
      collection == std::string::npos || collection_end == std::string::npos ||
      document_end == std::string::npos) {
    throw std::runtime_error("PvdWriter: malformed collector " + path +
                             ": missing or out-of-order VTKFile/Collection "
                             "structure");
  }

  std::vector<PvdEntry> entries;
  const bool filter_time = std::isfinite(restart_time);
  std::size_t pos = 0;
  while (true) {
    const std::size_t start = text.find("<DataSet", pos);
    if (start == std::string::npos) {
      break;
    }
    const std::size_t end = text.find('>', start);
    if (end == std::string::npos) {
      throw std::runtime_error("PvdWriter: malformed <DataSet> tag in " + path);
    }
    const std::string tag = text.substr(start, end - start + 1);
    const std::string ts = extract_attr(tag, "timestep");
    const std::string file = extract_attr(tag, "file");
    if (ts.empty() || file.empty()) {
      throw std::runtime_error(
          "PvdWriter: <DataSet> missing timestep or file in " + path);
    }
    double t = 0.0;
    const auto res = std::from_chars(ts.data(), ts.data() + ts.size(), t);
    if (res.ec != std::errc{} || res.ptr != ts.data() + ts.size() ||
        !std::isfinite(t)) {
      throw std::runtime_error("PvdWriter: invalid timestep '" + ts + "' in " +
                               path);
    }
    if (!filter_time || t < restart_time) {
      entries.push_back({t, ts, file});
    }
    pos = end + 1;
  }
  return entries;
}

}  // namespace

PvdWriter::PvdWriter(const std::string& path, bool append, double restart_time) {
  std::vector<PvdEntry> retained;
  if (append) {
    std::error_code ec;
    const bool exists = std::filesystem::exists(path, ec);
    if (ec) {
      throw std::runtime_error("PvdWriter: cannot stat " + path + ": " +
                               ec.message());
    }
    if (exists) {
      retained = parse_existing_pvd(path, restart_time);
    }
  }

  out_.open(path, std::ios::binary | std::ios::trunc);
  if (!out_) {
    throw std::runtime_error("PvdWriter: cannot open " + path);
  }
  out_ << "<?xml version=\"1.0\"?>\n";
  out_ << "<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
  out_ << "  <Collection>\n";
  for (const PvdEntry& e : retained) {
    out_ << "    <DataSet timestep=\"" << e.time_text << "\" file=\"" << e.file
         << "\"/>\n";
    ++count_;
    const int parsed = parse_frame_suffix(e.file);
    next_frame_ = std::max(next_frame_ + 1, parsed + 1);
  }
  // Leave a complete (if empty) document on disk straight away.
  write_footer();
}

PvdWriter::~PvdWriter() { close(); }

void PvdWriter::write_footer() {
  const std::streampos here = out_.tellp();
  out_ << "  </Collection>\n";
  out_ << "</VTKFile>\n";
  // Flush so the closing tags are durable, then rewind so the NEXT append
  // overwrites them. The file therefore always ends with a valid document.
  out_.flush();
  out_.seekp(here);
}

void PvdWriter::append(double time, const std::string& vti_file) {
  char buf[64]{};
  const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), time);
  if (ec != std::errc{}) {
    throw std::runtime_error("PvdWriter::append: failed formatting timestep");
  }
  out_ << "    <DataSet timestep=\""
       << std::string_view(buf, static_cast<std::size_t>(ptr - buf))
       << "\" file=\"" << vti_file << "\"/>\n";
  write_footer();
  if (!out_) {
    throw std::runtime_error("PvdWriter::append: failed writing PVD file");
  }
  ++count_;
  const int parsed = parse_frame_suffix(vti_file);
  next_frame_ = std::max(next_frame_ + 1, parsed + 1);
}

void PvdWriter::close() {
  if (!out_.is_open()) return;
  // The footer is already the last thing in the file; move to the end so the
  // stream is finalised there.
  out_.seekp(0, std::ios::end);
  out_.flush();
  out_.close();
}

}  // namespace alouette
