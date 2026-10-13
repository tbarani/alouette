// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_field_contract.cxx
 * \brief Field access contract: the guards that turn SILENT wrong answers into errors.
 * \author Tommaso Barani
 *
 * Why this exists. `host(i, j)` is the 2D accessor; on a field with Nz > 1 it
 * used to compute the offset with k = 0 and hand back a real reference, so a
 * 2D loop over a 3D field looked correct and touched one plane. Nothing failed
 * -- the run just started from a degenerate state. The same class of problem
 * existed in the other direction: `host()` indexes the backing store directly,
 * so on a device build it would dereference DEVICE memory on the host.
 *
 * Both are programming errors, so `assert` is the natural tool -- except it is
 * compiled out in the Release build that is actually tested, which is precisely
 * how the hazard survived. These guards therefore throw, and this test pins
 * them.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"

#include <complex>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
  std::printf("  %-58s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

// Runs `fn` and returns the exception message, or "" if it did not throw.
template <class F>
std::string message_of(F&& fn) {
  try {
    fn();
  } catch (const std::exception& e) {
    return e.what();
  }
  return std::string();
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  std::printf("Field access contract\n");

  // ---- a 2D field (Nz == 1) keeps the 2-argument accessor ------------------
  {
    alouette::Field<double> f("two_d", 8, 4);
    f.host(3, 2) = 1.5;
    check(f.host(3, 2) == 1.5, "2D field: host(i, j) reads back what it wrote");
    check(f.extent(2) == 1, "2D field: Nz == 1");
  }

  // ---- a 3D field REJECTS the 2-argument accessor -------------------------
  {
    alouette::Field<double> f("three_d", 8, 4, 3);
    check(f.extent(2) == 3, "3D field: Nz == 3");

    const std::string msg = message_of([&] { f.host(1, 1); });
    check(!msg.empty(), "3D field: host(i, j) THROWS instead of using k = 0");
    check(msg.find("k = 0") != std::string::npos,
          "3D field: the message names the k = 0 plane");
    check(msg.find("host(i, j, k)") != std::string::npos,
          "3D field: the message points at the 3-argument form");

    // The const overload must be guarded too.
    const alouette::Field<double>& cf = f;
    check(!message_of([&] { cf.host(1, 1); }).empty(),
          "3D field: the const host(i, j) overload is guarded as well");

    // And the 3-argument form must still work, on every plane.
    for (int k = 0; k < 3; ++k) {
      f.host(2, 2, k) = 10.0 + k;
    }
    check(f.host(2, 2, 0) == 10.0 && f.host(2, 2, 1) == 11.0 &&
              f.host(2, 2, 2) == 12.0,
          "3D field: host(i, j, k) writes distinct values per plane");
  }

  // ---- the host-accessibility guard does NOT fire on a host build ---------
  // On this CPU build the storage is host memory, so every accessor must work.
  // (On a device build the same guard turns a device-pointer dereference into
  // an error; that path is NOT verified here -- there is no GPU on this box.)
  {
    alouette::Field<std::complex<double>> c("cplx", 4, 4);
    c.host(0, 0) = std::complex<double>(1.0, -2.0);
    check(c.host(0, 0) == std::complex<double>(1.0, -2.0),
          "host build: complex field accessor works (guard does not fire)");
  }

  // ---- host_data(): the guarded raw pointer for host-side consumers -------
  // The M8 Python binding needs a raw pointer to expose this rank's slab as a
  // zero-copy numpy view. `data()` is UNGUARDED, so on a device build (M7) it
  // would hand Python a device pointer; host_data() applies the same refusal
  // host() does, turning the binding's device-build failure mode into a clear
  // error. On this CPU build the guard never fires, so the pointer is the
  // storage itself and writes through it must be visible to host(i, j, k).
  {
    alouette::Field<double> f("host_data_2d", 8, 4);
    check(&f.host(0, 0) == f.host_data(),
          "2D field: host_data() returns the base pointer");

    // The documented layout is offset = i + Nx*(j + Ny*k); element (2, 3).
    f.host_data()[2 + 8 * 3] = -7.25;
    check(f.host(2, 3) == -7.25,
          "2D field: host_data() allows writing into the field");

    const alouette::Field<double>& cf = f;
    check(cf.host_data() == cf.data(),
          "2D field: const host_data() matches data()");
  }

  {
    alouette::Field<double> f("host_data_3d", 8, 4, 3);
    check(&f.host(0, 0, 0) == f.host_data(),
          "3D field: host_data() matches host(0, 0, 0) base");

    // Same layout with k included: (2, 1, 2) and (5, 3, 0).
    double* p = f.host_data();
    p[2 + 8 * (1 + 4 * 2)] = 3.25;
    p[5 + 8 * (3 + 4 * 0)] = -1.125;
    check(f.host(2, 1, 2) == 3.25 && f.host(5, 3, 0) == -1.125,
          "3D field: host_data() writes propagate to host(i,j,k)");
  }

  alouette::Runtime::finalize();
  if (failures == 0) {
    std::printf("PASS: Field access contract (2D form guarded on 3D fields)\n");
  }
  return failures == 0 ? 0 : 1;
}
