// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file installed_p1_headers_test.cxx
 * \brief Standalone installed-header check for P1 pure C++ equation APIs
 *        (no Kokkos, heFFTe, MPI, or Runtime initialization required).
 * \author Tommaso Barani
 */

#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"

#include <cstdio>
#include <stdexcept>

/**
 * \brief Build and resolve two equivalent systems using only P1 public headers.
 * \return 0 on success, 1 on failure.
 */
int main() {
  try {
    alouette::EquationSystem a("installed_p1");
    a.addField("c", alouette::FieldLayout::Conserved);
    a.addInput("T", alouette::FieldLayout::Nonconserved);
    a.setParameter("D", 0.5);
    a.setParameter("rate", 0.02);
    a.addEquation(
        alouette::Equation("c", 1.0)
            .add(alouette::selfDiffusion(alouette::ScalarRef::parameter("D")))
            .add(alouette::reaction("rate*(T-c)")));

    alouette::EquationSystem b("installed_p1");
    b.addField("c", alouette::FieldLayout::Conserved);
    b.addInput("T", alouette::FieldLayout::Nonconserved);
    b.setParameter("rate", 0.02);
    b.addEquation(alouette::Equation("c", 1.0)
                      .add(alouette::selfDiffusion(0.5))
                      .add(alouette::reaction("rate*(T-c)")));

    const auto ra = alouette::resolve(a);
    const auto rb = alouette::resolve(b);
    if (ra.nFields() != 2 || ra.fieldSlot("T") != 0 || ra.fieldSlot("c") != 1) {
      throw std::runtime_error("unexpected canonical slots");
    }
    if (!ra.equivalentPhysics(rb) || ra.physicsDefinition().empty()) {
      throw std::runtime_error("equivalent systems did not match");
    }
    std::printf("PASS: eq.installed_p1_headers\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
