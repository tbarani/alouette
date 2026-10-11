// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file pvd.cxx
 * \brief PvdWriter: the .pvd collector, kept parseable at every moment.
 * \author Tommaso Barani
 *
 * The footer is written eagerly rather than only on close, so a run that is
 * killed mid-flight still leaves a file ParaView can open (it will simply list
 * the frames that were finished). An earlier revision wrote the footer only in
 * the destructor, which made every interrupted run's collector invalid.
 */
#include "alouette/io/pvd.h"

#include <ios>
#include <stdexcept>

namespace alouette {

PvdWriter::PvdWriter(const std::string& path) : out_(path) {
  if (!out_) {
    throw std::runtime_error("PvdWriter: cannot open " + path);
  }
  out_ << "<?xml version=\"1.0\"?>\n";
  out_ << "<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
  out_ << "  <Collection>\n";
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
  out_ << "    <DataSet timestep=\"" << time << "\" file=\"" << vti_file
       << "\"/>\n";
  write_footer();
  ++count_;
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
