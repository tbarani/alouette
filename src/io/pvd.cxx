#include "alouette/io/pvd.h"

#include <stdexcept>

namespace alouette {

PvdWriter::PvdWriter(const std::string& path) : out_(path) {
  if (!out_) {
    throw std::runtime_error("PvdWriter: cannot open " + path);
  }
  out_ << "<?xml version=\"1.0\"?>\n";
  out_ << "<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
  out_ << "  <Collection>\n";
}

PvdWriter::~PvdWriter() { close(); }

void PvdWriter::append(double time, const std::string& vti_file) {
  out_ << "    <DataSet timestep=\"" << time << "\" file=\"" << vti_file
       << "\"/>\n";
  ++count_;
}

void PvdWriter::close() {
  if (!out_.is_open()) return;
  out_ << "  </Collection>\n";
  out_ << "</VTKFile>\n";
  out_.close();
}

}  // namespace alouette
