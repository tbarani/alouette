// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m8_anchor.cxx
 * \brief M8.1 gate 2 anchor: the C++ reference values the Python
 *        serial-equivalence gate is compared against.
 * \author Tommaso Barani
 *
 * This is a HELPER binary, not a ctest gate of its own. It drives the C++
 * solver through exactly the call sequence the Python binding exposes -- the
 * generated registry's make_model -> SpectralGrid -> StabilizedSemiImplicit ->
 * a uniform initial condition -> step() x N -> lyapunov() -- and prints the
 * final state's diagnostics as C99 hexfloat (`%a`, parsed on the Python side
 * with float.fromhex), plus the raw final fields as bare doubles in storage
 * order. The comparison lives in tests/python/serial_equivalence.py (ctest
 * m8.serial_equivalence); that comparison IS the gate.
 *
 * WHY THIS ANCHOR EXISTS. The binding adds no arithmetic: every double that
 * crosses the Python boundary is a memcpy (the zero-copy view, set_field's
 * scatter, the raw dump here). The solver, model and FFT layers are the same
 * C++ objects driven in the same sequence, so a serial Python run must agree
 * BIT-FOR-BIT, not merely closely (docs/DESIGN_M8_PYTHON.md Fact 3). A
 * tolerance would hide a transfer bug -- dtype, stride, offset, stale buffer
 * -- that is exactly what this gate must catch. The position-sensitive moment
 * m1 = sum u * flat index is the offset/transposition catcher, the
 * m2.np_match_serial anchor pattern deliberately reused.
 *
 * TWO CONFIGURATIONS, in this order:
 *   1. spinodal_ch -- 64x64x1 on L = 2*pi, dt = 0.005, 200 steps, phi = 0.3
 *      uniform.
 *   2. gp_fixture -- same grid and schedule, phi = 0.4 and c = 0.6 uniform.
 *
 * dt = 0.005 was measured to keep both runs finite for the full 200 steps
 * (t = 1.0) before it was pinned; the finiteness guard below fails loudly
 * rather than printing NaNs, and lowering dt is always the correct cure
 * (never raising it). Determinism and finiteness come first: a NaN anchor is
 * not a reference.
 *
 * Usage: test_m8_anchor [out_dir]   (default: ./out_m8_anchor)
 *
 * REDUCTION DEFINITIONS (normative; the Python side reproduces them with the
 * same loop order and plain float addition, never numpy's pairwise sum):
 *   F    = solver.lyapunov()
 *   mean = (sum u) / (Nx*Ny*Nz)
 *   l2   = sum u^2            (the raw sum of squares, not a normalised norm)
 *   m1   = sum u * (i + Nx*j + Nx*Ny*k)
 * accumulated for k, then j, then i (i fastest), over the LOCAL extents --
 * which at np=1 are the global extents, the only supported mode (guarded).
 * Each product rounds before the sum (rounded_product below), so the C++
 * sequence is two correctly-rounded operations per term, exactly like
 * Python's; FMA contraction would round once and is defeated deliberately.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_registry.h"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {

/// Grid extents (a single plane: the 2D case).
constexpr int kNx = 64;
constexpr int kNy = 64;
constexpr int kNz = 1;

/// Domain lengths; 2*pi is the value the Python side passes as 2*math.pi.
constexpr double kTwoPi = 2.0 * M_PI;

/// Time step and horizon. See the file header for why dt = 0.005.
constexpr double kDt = 0.005;
constexpr int kSteps = 200;

/// Uniform initial values, one per configuration (normative: the Python
/// side reproduces them exactly).
constexpr double kSpinodalPhi0 = 0.3;
constexpr double kGpPhi0 = 0.4;
constexpr double kGpC0 = 0.6;

/// One anchor configuration: a registered model and one uniform IC per field.
struct Config {
  const char* name;           ///< Registry name (the M8ANCHOR model column).
  std::vector<double> ic;     ///< Uniform value per field, in field order.
};

/// The two configurations, in run order. Keep in lockstep with
/// tests/python/serial_equivalence.py's CONFIGS.
const Config kConfigs[] = {
    {"spinodal_ch", {kSpinodalPhi0}},
    {"gp_fixture", {kGpPhi0, kGpC0}},
};

/**
 * \brief A product with a MANDATORY intermediate rounding, defeating FMA
 *        contraction.
 *
 * Python's `sum += v * w` rounds twice: once for the product, once for the
 * sum. GCC at -O3 with this project's flags (-march=skylake) defaults to
 * -ffp-contract=fast and fuses the two into a single `vfmadd`, which rounds
 * ONCE and differs by 1 ulp -- measured here: without this helper the
 * gp_fixture m1 came out as 0x1.d7f677164ac8bp+21 where the anchor's own raw
 * field, summed with plain Python floats, gives 0x1.d7f677164ac8cp+21. The
 * fields were bit-identical; only the fused accumulation differed.
 *
 * A volatile temporary is the C++-standard way to force the rounding (the
 * assignment's side effect stores the rounded double; GCC ignores
 * `#pragma STDC FP_CONTRACT`). It costs one store/load per element on a
 * helper binary that runs twice per gate -- irrelevant next to the gate's
 * bit-exactness.
 *
 * \param a Left factor.
 * \param b Right factor.
 * \return a*b, rounded to double before it is accumulated.
 */
double rounded_product(double a, double b) {
  const volatile double product = a * b;
  return product;
}

/**
 * \brief Print mean, l2 and m1 of one field as M8ANCHOR hexfloat lines.
 *
 * The accumulation order is normative (see the file header): k, then j, then
 * i, with i fastest, plain double additions. Do not reorder or vectorise --
 * Python reproduces this exact sequence and the comparison is bitwise. The
 * products go through rounded_product() so the multiply and the add each
 * round separately, exactly as Python's `sum += v * w` does.
 *
 * \param model_name The registry name (printed as the model column).
 * \param a          Field index (printed in the quantity name).
 * \param f          The field, in this rank's local slab.
 * \return True when all three printed quantities are finite.
 */
bool print_field_stats(const char* model_name, int a,
                       const alouette::Field<double>& f) {
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  const double* u = f.host_data();

  double sum_mean = 0.0;
  double sum_l2 = 0.0;
  double sum_m1 = 0.0;
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        // flat = the storage offset AND the moment's index weight, i.e.
        // i + Nx*j + Nx*Ny*k. Accumulated in long long so the index is
        // exact for any grid size the anchor could plausibly use.
        const long long flat =
            static_cast<long long>(i) +
            static_cast<long long>(nx) *
                (static_cast<long long>(j) + static_cast<long long>(ny) * k);
        const double v = u[static_cast<std::size_t>(flat)];
        sum_mean += v;
        sum_l2 += rounded_product(v, v);
        sum_m1 += rounded_product(v, static_cast<double>(flat));
      }
    }
  }
  const double cells = static_cast<double>(nx) * static_cast<double>(ny) *
                       static_cast<double>(nz);
  const double mean = sum_mean / cells;

  std::printf("M8ANCHOR %s mean%d %a\n", model_name, a, mean);
  std::printf("M8ANCHOR %s l2_%d %a\n", model_name, a, sum_l2);
  std::printf("M8ANCHOR %s m1_%d %a\n", model_name, a, sum_m1);
  return std::isfinite(mean) && std::isfinite(sum_l2) &&
         std::isfinite(sum_m1);
}

/**
 * \brief Write one final field as Nx*Ny*Nz raw doubles in storage order.
 *
 * Storage order is the field's own LayoutLeft layout (offset
 * i + Nx*(j + Ny*k)), which is what the Python side gets from
 * np.ascontiguousarray(solver.field(a)).tobytes().
 *
 * \param dir        Output directory (already created).
 * \param model_name The registry name, used in the file name.
 * \param a          Field index, used in the file name.
 * \param f          The field to dump.
 * \return 0 on success, non-zero when the file cannot be written.
 */
int write_field_raw(const std::filesystem::path& dir, const char* model_name,
                    int a, const alouette::Field<double>& f) {
  const std::filesystem::path path =
      dir / ("anchor_" + std::string(model_name) + "_u" + std::to_string(a) +
             ".raw");
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    std::fprintf(stderr, "test_m8_anchor: cannot open '%s' for writing\n",
                 path.c_str());
    return 1;
  }
  out.write(reinterpret_cast<const char*>(f.host_data()),
            static_cast<std::streamsize>(f.size() * sizeof(double)));
  if (!out) {
    std::fprintf(stderr, "test_m8_anchor: failed writing '%s'\n",
                 path.c_str());
    return 1;
  }
  return 0;
}

/**
 * \brief Run one configuration and print its M8ANCHOR lines / raw fields.
 *
 * \param cfg The configuration (model name and uniform IC values).
 * \param dir Output directory (already created).
 * \return 0 on success; non-zero on an unknown model, a field-count
 *         mismatch, a non-finite state, or a write failure.
 */
int run_config(const Config& cfg, const std::filesystem::path& dir) {
  auto model = alouette::generated::make_model(cfg.name);
  if (!model) {
    std::fprintf(stderr, "test_m8_anchor: unknown model '%s'\n", cfg.name);
    return 1;
  }

  const alouette::SpectralGrid grid(kNx, kNy, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, *model, kDt);

  if (solver.n_fields() != static_cast<int>(cfg.ic.size())) {
    std::fprintf(stderr,
                 "test_m8_anchor: model '%s' declares %d field(s) but the "
                 "anchor supplies %zu initial value(s)\n",
                 cfg.name, solver.n_fields(), cfg.ic.size());
    return 1;
  }

  // Serial-only by construction: the raw dump and the m1 index weights are
  // the LOCAL extents, which only equal the global ones on one rank. Refuse
  // loudly rather than emitting a plausible slab.
  const alouette::Field<double>& f0 = solver.field(0);
  if (f0.extent(0) != kNx || f0.extent(1) != kNy || f0.extent(2) != kNz) {
    std::fprintf(stderr,
                 "test_m8_anchor: the anchor must run on a single rank, got a "
                 "local slab of (%d, %d, %d)\n",
                 f0.extent(0), f0.extent(1), f0.extent(2));
    return 1;
  }

  // Uniform IC, 3D accessor everywhere (the guarded 2D form is never used).
  for (int a = 0; a < solver.n_fields(); ++a) {
    alouette::Field<double>& f = solver.field(a);
    const double value = cfg.ic[static_cast<std::size_t>(a)];
    for (int k = 0; k < f.extent(2); ++k) {
      for (int j = 0; j < f.extent(1); ++j) {
        for (int i = 0; i < f.extent(0); ++i) {
          f.host(i, j, k) = value;
        }
      }
    }
  }

  for (int n = 0; n < kSteps; ++n) {
    solver.step();
  }

  const double energy = solver.lyapunov();
  std::printf("M8ANCHOR %s F %a\n", cfg.name, energy);

  bool finite = std::isfinite(energy);
  for (int a = 0; a < solver.n_fields(); ++a) {
    // print_field_stats is called unconditionally (its return value feeds
    // the finiteness guard by AND, not by short-circuit).
    const bool field_finite = print_field_stats(cfg.name, a, solver.field(a));
    finite = field_finite && finite;
    if (write_field_raw(dir, cfg.name, a, solver.field(a)) != 0) {
      return 1;
    }
  }

  if (!finite) {
    std::fprintf(stderr,
                 "test_m8_anchor: non-finite state for model '%s' (dt = %g). "
                 "Lower dt (never raise it); a NaN anchor is not a reference.\n",
                 cfg.name, kDt);
    return 1;
  }
  return 0;
}

}  // namespace

/**
 * \brief Anchor entry point.
 *
 * \param argc Argument count; argv[1], when present, is the output directory.
 * \param argv Argument vector, forwarded to alouette::Runtime::init.
 * \return 0 when both configurations ran and printed; non-zero otherwise.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  const std::filesystem::path dir =
      (argc > 1) ? std::filesystem::path(argv[1])
                 : std::filesystem::path("out_m8_anchor");
  std::filesystem::create_directories(dir);

  int rc = 0;
  for (const Config& cfg : kConfigs) {
    rc = run_config(cfg, dir);
    if (rc != 0) {
      break;
    }
  }

  alouette::Runtime::finalize();
  return rc;
}
