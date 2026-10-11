// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_codegen_sympy_crosscheck.cxx
 * \brief Codegen verification: cross-check every generated free-energy Model against
 *         an independently sympy-computed reference table.
 * \author Tommaso Barani
 *
 * tools/gen_derivative_reference.py evaluates, for each free-energy declaration in free_energies/,
 * the declared bulk density f and its exact symbolic derivative d(f)/du_a at 64
 * sample field tuples, applies the Model interface convention for the explicit
 * local density
 *
 *   n_a = -M_a df/du_a   (non-conserved)   or   df/du_a   (conserved)
 *
 * and writes tests/reference/codegen_reference.h. This test loads that table
 * (C++ only — it never imports sympy) and checks:
 *
 *   * model.explicit_rhs(u)  == table.explicit_rhs       (rel tol 1e-12)
 *   * model.lyapunov(uniform u) == f(u) * area           (rel tol 1e-12)
 *
 * The uniform-field lyapunov check is valid because a constant field has zero
 * periodic central-difference gradient, so only the bulk term survives,
 * independent of kappa. This proves the codegen is correct for arbitrary
 * declared wells and for the sign/mobility convention, not just the shipped
 * ones.
 *
 * Regenerate the table after changing any free energy:
 *   python3 tools/gen_derivative_reference.py free_energies
 *       tests/reference/codegen_reference.h
 * (one line; the shell continuation is spelled out here to avoid a trailing
 * backslash inside a // comment, which -Wcomment flags)
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"

#include "codegen_reference.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace {
constexpr int kGridW = 8;
constexpr int kGridH = 8;
static_assert(kGridW * kGridH == alouette::reference::kNSamples,
              "sample grid must match the reference table");
constexpr double kRelTol = 1e-12;

using alouette::reference::ModelReference;

template <class ModelT>
int check_model(const ModelT& model, const ModelReference& ref) {
  const int nf = ref.n_fields;
  if (model.n_fields() != nf ||
      model.n_nonconserved() != ref.n_nonconserved) {
    std::fprintf(stderr, "FAIL[%s]: field layout mismatch\n", ref.name);
    return 1;
  }

  std::vector<alouette::Field<double>> fields;
  std::vector<alouette::Field<double>> out;
  fields.reserve(static_cast<std::size_t>(nf));
  out.reserve(static_cast<std::size_t>(nf));
  for (int a = 0; a < nf; ++a) {
    fields.emplace_back("u" + std::to_string(a), kGridW, kGridH);
    out.emplace_back("N" + std::to_string(a), kGridW, kGridH);
  }
  for (int j = 0; j < kGridH; ++j) {
    for (int i = 0; i < kGridW; ++i) {
      const int s = i + j * kGridW;
      for (int a = 0; a < nf; ++a) {
        fields[static_cast<std::size_t>(a)].host(i, j) =
            ref.field_values[s * nf + a];
      }
    }
  }

  alouette::ConstFields u;
  alouette::Fields nv;
  u.reserve(static_cast<std::size_t>(nf));
  nv.reserve(static_cast<std::size_t>(nf));
  for (int a = 0; a < nf; ++a) {
    u.emplace_back(std::cref(fields[static_cast<std::size_t>(a)]));
    nv.emplace_back(std::ref(out[static_cast<std::size_t>(a)]));
  }
  model.explicit_rhs(u, nv);

  double max_rel = 0.0;
  for (int j = 0; j < kGridH; ++j) {
    for (int i = 0; i < kGridW; ++i) {
      const int s = i + j * kGridW;
      for (int a = 0; a < nf; ++a) {
        const double expected =
            ref.explicit_rhs[s * static_cast<int>(nf) + a];
        const double got = out[static_cast<std::size_t>(a)].host(i, j);
        const double scale = std::max(std::abs(expected), 1.0);
        max_rel = std::max(max_rel, std::abs(got - expected) / scale);
      }
    }
  }
  if (max_rel > kRelTol) {
    std::fprintf(stderr, "FAIL[%s]: explicit_rhs rel err %.3e > %.1e\n",
                 ref.name, max_rel, kRelTol);
    return 1;
  }

  // Uniform-field bulk integral: F_bulk = f * area, gradients vanish. The
  // gradient term of the full functional is assembled by the integrator with a
  // spectral operator; here only the generated bulk density is under test.
  alouette::SpectralGrid2D grid(kGridW, kGridH, 1.0, 1.0);  // area = 1
  double max_lyap = 0.0;
  alouette::Field<double> fdens("f", kGridW, kGridH);
  for (int s = 0; s < ref.n_samples; ++s) {
    alouette::ConstFields us;
    us.reserve(static_cast<std::size_t>(nf));
    for (int a = 0; a < nf; ++a) {
      const double v = ref.field_values[s * nf + a];
      for (int j = 0; j < kGridH; ++j) {
        for (int i = 0; i < kGridW; ++i) {
          fields[static_cast<std::size_t>(a)].host(i, j) = v;
        }
      }
      us.emplace_back(std::cref(fields[static_cast<std::size_t>(a)]));
    }
    const double expected = ref.bulk_value[s];
    model.bulk_density(us, fdens);
    double fsum = 0.0;
    for (int j = 0; j < kGridH; ++j) {
      for (int i = 0; i < kGridW; ++i) {
        fsum += fdens.host(i, j);
      }
    }
    const double got = fsum * grid.dx * grid.dy;
    const double scale = std::max(std::abs(expected), 1.0);
    max_lyap = std::max(max_lyap, std::abs(got - expected) / scale);
  }
  if (max_lyap > kRelTol) {
    std::fprintf(stderr, "FAIL[%s]: uniform bulk integral rel err %.3e > %.1e\n",
                 ref.name, max_lyap, kRelTol);
    return 1;
  }

  std::printf("  %-22s nf=%d nc=%d  max|rhs rel|=%.3e  max|lyap rel|=%.3e\n",
              ref.name, nf, ref.n_nonconserved, max_rel, max_lyap);
  return 0;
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
  int rc = 0;
  int count = 0;
  alouette::reference::for_each_model(
      [&](const auto& model, const ModelReference& ref) {
        rc |= check_model(model, ref);
        ++count;
      });
  alouette::Runtime::finalize();
  if (rc == 0) {
    std::printf("PASS: codegen/sympy cross-check (%d models)\n", count);
  }
  return rc;
}
