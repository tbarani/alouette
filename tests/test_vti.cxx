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
#include <locale>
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
  const std::string array_name = "phi";
  alouette::write_vti_2d(path, array_name, phi, 0.0, 0.0, 1.0, 1.0);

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

  // The writer uses format="ascii" (no appended-binary section). Check the
  // attributes ParaView needs and round-trip the payload back to values.
  // NOTE: this test previously asserted an appended-binary block that
  // ParaView actually refused to open, so the payload round-trip below is the
  // check that matters -- a marker-only test can pass on a broken writer.
  const std::string arr_attrs =
      "<DataArray type=\"Float64\" Name=\"" + array_name + "\" format=\"ascii\"";
  if (content.find(arr_attrs) == std::string::npos) {
    std::fprintf(stderr,
                 "FAIL: .vti missing the ascii DataArray declaration "
                 "('%s'); ParaView will refuse to open it\n",
                 arr_attrs.c_str());
    return 1;
  }

  const std::size_t body = content.find("format=\"ascii\"", 0);
  if (body == std::string::npos) {
    std::fprintf(stderr, "FAIL: .vti has no ascii format attribute\n");
    return 1;
  }
  const std::size_t open = content.find('>', body) + 1;
  const std::size_t close = content.find("</DataArray>", open);
  if (open == std::string::npos || close == std::string::npos ||
      close < open) {
    std::fprintf(stderr, "FAIL: .vti ascii DataArray is unterminated\n");
    return 1;
  }

  std::istringstream pay(
      content.substr(open, close - open));
  pay.imbue(std::locale::classic());
  pay >> std::skipws;
  double v = 0.0;
  std::size_t n = 0;
  bool ok = true;
  while (pay >> v) {
    if (n >= static_cast<std::size_t>(Nx) * Ny) {
      ok = false;
      break;
    }
    // The test field is i + j*Nx, exactly representable.
    const double want =
        static_cast<double>(n % Nx) + static_cast<double>(n / Nx) * Nx;
    if (v != want) {
      std::fprintf(stderr, "FAIL: .vti payload[%zu] = %g, expected %g\n", n, v,
                   want);
      ok = false;
    }
    ++n;
  }
  if ((n != static_cast<std::size_t>(Nx) * Ny) || !ok) {
    if (n != static_cast<std::size_t>(Nx) * Ny) {
      std::fprintf(stderr, "FAIL: .vti payload has %zu values, expected %zu\n",
                   n, static_cast<std::size_t>(Nx) * Ny);
    }
    return 1;
  }

  std::remove(path.c_str());

  std::printf("PASS: vti write + ascii payload round-trip (%zu values)\n", n);
  return 0;
}

int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rc = run();
  alouette::Runtime::finalize();
  return rc;
}
