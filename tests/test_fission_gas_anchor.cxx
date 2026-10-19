// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_fission_gas_anchor.cxx
 * \brief The C++ anchor for `fission_gas.python`: the reference state the
 *        Python binding must reproduce byte for byte.
 * \author Tommaso Barani
 *
 * This is a HELPER binary, not a ctest gate of its own. It drives the
 * hand-written `FissionGas` model through exactly the call sequence the
 * Python binding exposes -- the same parameters, the same grid, the same
 * deterministic initial condition, 20 steps, the derived fields -- and writes
 * the initial and final states as bare doubles in the GLOBAL (Nz, Ny, Nx)
 * C order, plus the diagnostics as C99 hexfloat (`%a`, parsed on the Python
 * side with float.fromhex). The comparison lives in
 * tests/python/fission_gas_equivalence.py (ctest `fission_gas.python`); that
 * comparison IS the gate.
 *
 * WHY THIS ANCHOR EXISTS. The binding adds no arithmetic: every double that
 * crosses the Python boundary is a memcpy (the zero-copy view, set_field, the
 * raw dump), and the solver, model and FFT layers are the same C++ objects in
 * the same sequence. So a serial Python run must agree BIT FOR BIT, not
 * merely closely. The transfer risks the gate exists for are the constructor
 * surface this binding adds: the interaction TABLE (row-major, phases x
 * phases), the two species' eight parabola parameters, and the reference
 * diffusivity's None-means-follow-D default. A tolerance would hide exactly
 * those, so there is none.
 *
 * THE PINNED CONFIGURATION. The stage-3 gate's nondimensional set: phases 3
 * (the bubble and two grains), m = kappa = Va = 1, curvatures 1 and 4,
 * equilibria 0 and 1/2, D = D_ref = 1, L = 1, S = 0.25, the interaction
 * table 0.11 / 0.22 / 0.33 (three distinct PAIR values, so a mis-paired or
 * wrongly listed table changes the force; the model refuses an asymmetric
 * table, so a transpose is not the risk this fixture covers), a nonzero
 * production on both species (so the density path and the (1 - h) weighting
 * are exercised), 32x32 on L = 2 pi, dt = 0.01, 20 steps.
 *
 * REDUCTION DEFINITIONS (normative; the Python side reproduces them with the
 * same loop order and plain float addition, never numpy's pairwise sum):
 *   F    = solver.lyapunov()
 *   mean = (sum u) / (Nx*Ny*Nz), accumulated for k, then j, then i
 *          (i fastest), over the LOCAL extents -- np = 1 only, guarded.
 *
 * Usage: test_fission_gas_anchor `<out_dir>`
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/FissionGas.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kNx = 32;
constexpr int kNy = 32;
constexpr int kNz = 1;
constexpr int kSteps = 20;
constexpr double kDt = 0.01;
constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr int kPhases = 3;
constexpr int kFields = kPhases + 2;  // the order parameters and c_g, c_v

/// The pinned parameter set. Every number is repeated on the Python side.
alouette::FissionGasParams pinned_parameters() {
  alouette::FissionGasParams p;
  p.phases = kPhases;
  p.barrier_coeff = 1.0;
  p.kappa = 1.0;
  p.interaction = {0.0, 0.11, 0.22, 0.11, 0.0, 0.33, 0.22, 0.33, 0.0};
  p.mobility = 1.0;
  p.stabilization = 0.25;
  p.atomic_volume = 1.0;
  p.gas = {1.0, 4.0, 0.0, 0.5};
  p.vacancy = {1.0, 4.0, 0.0, 0.5};
  p.diffusivity_gas = 1.0;
  p.diffusivity_vacancy = 1.0;
  p.reference_diffusivity_gas = 1.0;   // = D: the drag-only split
  p.reference_diffusivity_vacancy = 1.0;
  p.production_gas = 0.3;
  p.production_vacancy = 0.2;
  return p;
}

/// The deterministic initial condition, a function of the GLOBAL index.
double initial_value(int field, int i, int j) {
  const double x = kTwoPi * static_cast<double>(i) / static_cast<double>(kNx);
  const double y = kTwoPi * static_cast<double>(j) / static_cast<double>(kNy);
  switch (field) {
    case 0:
      return 0.30 + 0.10 * std::cos(x) * std::sin(y);           // eta_b
    case 1:
      return 0.40 + 0.10 * std::cos(y) + 0.05 * std::sin(2.0 * x);
    case 2:
      return 0.35 + 0.08 * std::sin(x + y);
    case 3:
      return 0.20 + 0.05 * std::cos(x);                         // c_g
    default:
      return 0.25 + 0.05 * std::sin(y);                         // c_v
  }
}

/// Write one field, in the GLOBAL (k, j, i) C order, as bare doubles.
void write_field(std::ofstream& out, const alouette::Field<double>& f) {
  for (int k = 0; k < kNz; ++k)
    for (int j = 0; j < kNy; ++j)
      for (int i = 0; i < kNx; ++i) {
        const double value = f.host(i, j, k);
        out.write(reinterpret_cast<const char*>(&value), sizeof(double));
      }
}

/// Write a newline-terminated `%a` diagnostic.
void print_hex(const char* label, double value) {
  std::printf("%s %a\n", label, value);
}

}  // namespace

/**
 * \brief The anchor entry point.
 * \param argc Must be 2 (the output directory).
 * \param argv `argv[1]` is the output directory.
 * \return 0 on success.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  try {
    if (argc < 2) {
      std::fprintf(stderr, "usage: test_fission_gas_anchor <out_dir>\n");
      alouette::Runtime::finalize();
      return 2;
    }
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 1 || rank != 0) {
      throw std::runtime_error(
          "test_fission_gas_anchor: the anchor is the np = 1 reference; run "
          "it without mpirun");
    }
    const std::filesystem::path dir(argv[1]);
    std::filesystem::create_directories(dir);

    const alouette::FissionGas model(pinned_parameters());
    const alouette::SpectralGrid grid(kNx, kNy, kTwoPi, kTwoPi);
    alouette::StabilizedSemiImplicit solver(grid, model, kDt);
    for (int a = 0; a < kFields; ++a)
      for (int j = 0; j < kNy; ++j)
        for (int i = 0; i < kNx; ++i)
          solver.field(a).host(i, j) =
              initial_value(a, i, j);

    // The IC, so Python does not have to reproduce the transcendental
    // functions bit for bit: the state is DATA, and the transfer is what the
    // gate tests.
    {
      std::ofstream out(dir / "ic.bin", std::ios::binary);
      for (int a = 0; a < kFields; ++a) write_field(out, solver.field(a));
      if (!out) throw std::runtime_error("cannot write ic.bin");
    }

    for (int s = 0; s < kSteps; ++s) solver.step();

    {
      std::ofstream out(dir / "final.bin", std::ios::binary);
      for (int a = 0; a < kFields; ++a) write_field(out, solver.field(a));
      if (!out) throw std::runtime_error("cannot write final.bin");
    }

    const double f = solver.lyapunov();
    if (!std::isfinite(f)) {
      throw std::runtime_error(
          "a non-finite Lyapunov is not a reference (lower dt, never raise it)");
    }
    print_hex("F", f);
    for (int a = 0; a < kFields; ++a) {
      double total = 0.0;
      for (int k = 0; k < kNz; ++k)
        for (int j = 0; j < kNy; ++j)
          for (int i = 0; i < kNx; ++i)
            total += solver.field(a).host(i, j, k);
      const double mean = total / static_cast<double>(kNx * kNy * kNz);
      if (!std::isfinite(mean)) {
        throw std::runtime_error("a non-finite field mean is not a reference");
      }
      std::printf("mean %d %a\n", a, mean);
    }

    // The derived fields at two pinned cells, through the same interface the
    // binding exposes (Model::derived_field).
    alouette::ConstFields us;
    for (int a = 0; a < kFields; ++a)
      us.emplace_back(std::cref(solver.field(a)));
    alouette::Field<double> probe("probe", kNx, kNy, kNz);
    for (const char* name : {"h", "mu_g", "chi_v"}) {
      if (!model.derived_field(name, us, probe))
        throw std::runtime_error(std::string("the model does not provide ") +
                                 name);
      const int i = name[0] == 'h' ? 3 : (name[0] == 'm' ? 3 : 10);
      const int j = name[0] == 'h' ? 5 : (name[0] == 'm' ? 5 : 20);
      if (!std::isfinite(probe.host(i, j, 0))) {
        throw std::runtime_error("a non-finite derived value is not a reference");
      }
      std::printf("cell %s %d %d %a\n", name, i, j, probe.host(i, j, 0));
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "test_fission_gas_anchor: %s\n", error.what());
    alouette::Runtime::finalize();
    return 1;
  }
  alouette::Runtime::finalize();
  return 0;
}
