// M0 gate (partial): write a .vti file and check it can be opened, is
// non-empty, and carries the expected ParaView markers. A real
// "opens in ParaView" check is a manual gate.
//
// backend-agnostic.
//
// The test body lives in run(): all Field allocations are destroyed when it
// returns, before Runtime::finalize().
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/io/vti.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

static int run() {
  constexpr int Nx = 16;
  constexpr int Ny = 8;
  alouette::Field<double> phi("phi", Nx, Ny);
  for (int j = 0; j < Ny; ++j) {
    for (int i = 0; i < Nx; ++i) {
      phi.host(i, j) = static_cast<double>(i + j * Nx);
    }
  }

  const std::string path = "out_vti_test.vti";
  alouette::write_vti_2d(path, "phi", phi, 0.0, 0.0, 1.0, 1.0);

  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::fprintf(stderr, "FAIL: cannot open written .vti %s\n", path.c_str());
    return 1;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string content = ss.str();

  const std::string pre1 = "<?xml version=\"1.0\"?>";
  const std::string pre2 = "<VTKFile type=\"ImageData\"";
  const std::string pre3 = "</VTKFile>";
  if (content.find(pre1) == std::string::npos ||
      content.find(pre2) == std::string::npos ||
      content.find(pre3) == std::string::npos) {
    std::fprintf(stderr, "FAIL: .vti missing expected markers\n");
    return 1;
  }

  // The appended-data section starts the payload after an 8-byte length
  // prefix. The file must be at least large enough to hold the doubles.
  const std::size_t expected_min =
      content.find("<AppendedData") + 8 + Nx * Ny * sizeof(double);
  if (content.size() < expected_min) {
    std::fprintf(stderr, "FAIL: .vti too small (%zu < %zu bytes)\n",
                 content.size(), expected_min);
    return 1;
  }

  std::remove(path.c_str());

  std::printf("PASS: vti write + structural check\n");
  return 0;
}

int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rc = run();
  alouette::Runtime::finalize();
  return rc;
}
