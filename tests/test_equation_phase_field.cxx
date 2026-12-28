// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_equation_phase_field.cxx
 * \brief P4 verification: bulk-energy laws, AC/CH recipes, closed parity with
 *        generated `spinodal_ch`, driven `eq.ch_production` with independent
 *        discrete Fourier sum oracle, shared multi-field barrier, refinement,
 *        and instrumented transform counts.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/equations/Recipes.h"
#include "alouette/physics/MaterialLaw.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "free_energy_registry.h"
#include "time/DeviceStep.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi;

/**
 * \brief Throw when an assertion fails.
 * \param condition Required condition.
 * \param msg       Diagnostic text.
 */
void require(bool condition, const std::string& msg) {
  if (!condition) {
    throw std::runtime_error("test_equation_phase_field failed: " + msg);
  }
}

/**
 * \brief Throw when two scalar values differ by more than `tol`.
 * \param got      Measured value.
 * \param expected Reference value.
 * \param tol      Maximum allowed absolute error.
 * \param msg      Check description.
 */
void requireClose(double got, double expected, double tol,
                  const std::string& msg) {
  const double err = std::fabs(got - expected);
  if (!(err <= tol)) {
    throw std::runtime_error(
        "test_equation_phase_field mismatch in " + msg + ": got " +
        std::to_string(got) + ", expected " + std::to_string(expected) +
        " (err=" + std::to_string(err) + ", tol=" + std::to_string(tol) + ")");
  }
}

/**
 * \brief Compute global maximum over `comm`.
 * \param local_max Rank-local maximum.
 * \param comm      MPI communicator.
 * \return Global maximum.
 */
double globalMax(double local_max, MPI_Comm comm) {
  double out = 0.0;
  MPI_Allreduce(&local_max, &out, 1, MPI_DOUBLE, MPI_MAX, comm);
  return out;
}

/**
 * \brief Accumulate a pointwise error without hiding NaN behind `fmax`.
 * \param worst Rank-local worst error.
 * \param error New pointwise error.
 */
void updateErrorMax(double& worst, double error) {
  worst = std::isfinite(error) ? std::fmax(worst, error) : INFINITY;
}

/**
 * \brief Compute a collective maximum error, mapping non-finite values to infinity.
 * \param local_error Rank-local maximum error.
 * \param comm        MPI communicator.
 * \return Global maximum error, or infinity when any rank is non-finite.
 */
double globalErrorMax(double local_error, MPI_Comm comm) {
  return globalMax(std::isfinite(local_error) ? local_error : INFINITY, comm);
}

/**
 * \brief Compute global mean of a distributed real field.
 * \param f     Local field slab.
 * \param cells Total global cell count.
 * \param comm  MPI communicator.
 * \return Global mean.
 */
double globalMean(const alouette::Field<double>& f, double cells,
                  MPI_Comm comm) {
  double local = 0.0;
  for (int k = 0; k < f.extent(2); ++k) {
    for (int j = 0; j < f.extent(1); ++j) {
      for (int i = 0; i < f.extent(0); ++i) {
        local += f.host(i, j, k);
      }
    }
  }
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, comm);
  return total / cells;
}

/**
 * \brief Expect `resolve(sys)` to throw `std::invalid_argument` matching `substr`.
 * \param sys    Invalid equation system builder.
 * \param substr Required error substring.
 * \param label  Diagnostic label.
 */
void requireResolveThrows(const alouette::EquationSystem& sys,
                          const std::string& substr, const std::string& label) {
  bool caught = false;
  try {
    (void)alouette::resolve(sys);
  } catch (const std::invalid_argument& e) {
    const std::string msg = e.what();
    if (msg.find(substr) != std::string::npos) {
      caught = true;
    } else {
      throw std::runtime_error(label + ": expected '" + substr + "', got '" +
                               msg + "'");
    }
  }
  require(caught, label + ": expected std::invalid_argument containing '" +
                      substr + "'");
}

/**
 * \brief Signed integer Fourier mode index for global array index `idx`.
 * \param idx Global index in `[0, n)`.
 * \param n   Global axis length.
 * \return Signed integer mode number.
 */
int signedMode(int idx, int n) {
  return (idx < n / 2 + n % 2) ? idx : (idx - n);
}

/**
 * \brief Check whether global FFT index `idx` is kept by the 2/3 rule.
 * \param idx Global index in `[0, n)`.
 * \param n   Global axis length.
 * \return True when kept (`|mode| <= n / 3`).
 */
bool keptTwoThirds(int idx, int n) {
  const int m = signedMode(idx, n);
  const int edge = n / 3;
  return m >= -edge && m <= edge;
}

/**
 * \brief Compute unnormalised 2D DFT of a real global array (row-major y*nx + x).
 * \param u  Input real array of size `nx * ny`.
 * \param nx Global x extent.
 * \param ny Global y extent.
 * \return Complex spectrum of size `nx * ny`.
 */
std::vector<std::complex<double>> dft2d(const std::vector<double>& u, int nx,
                                        int ny) {
  std::vector<std::complex<double>> out(static_cast<std::size_t>(nx * ny),
                                        {0.0, 0.0});
  for (int ky = 0; ky < ny; ++ky) {
    for (int kx = 0; kx < nx; ++kx) {
      std::complex<double> sum{0.0, 0.0};
      for (int y = 0; y < ny; ++y) {
        const double ay = -kTwoPi * static_cast<double>(ky * y) /
                          static_cast<double>(ny);
        for (int x = 0; x < nx; ++x) {
          const double ax = -kTwoPi * static_cast<double>(kx * x) /
                            static_cast<double>(nx);
          const double phase = ax + ay;
          sum += u[static_cast<std::size_t>(y * nx + x)] *
                 std::complex<double>(std::cos(phase), std::sin(phase));
        }
      }
      out[static_cast<std::size_t>(ky * nx + kx)] = sum;
    }
  }
  return out;
}

/**
 * \brief Compute normalised inverse 2D DFT returning the real part.
 * \param uhat Complex spectrum of size `nx * ny`.
 * \param nx   Global x extent.
 * \param ny   Global y extent.
 * \return Real-space array of size `nx * ny`.
 */
std::vector<double> idft2d(const std::vector<std::complex<double>>& uhat,
                           int nx, int ny) {
  const double inv_n = 1.0 / static_cast<double>(nx * ny);
  std::vector<double> out(static_cast<std::size_t>(nx * ny), 0.0);
  for (int y = 0; y < ny; ++y) {
    for (int x = 0; x < nx; ++x) {
      std::complex<double> sum{0.0, 0.0};
      for (int ky = 0; ky < ny; ++ky) {
        const double ay = kTwoPi * static_cast<double>(ky * y) /
                          static_cast<double>(ny);
        for (int kx = 0; kx < nx; ++kx) {
          const double ax = kTwoPi * static_cast<double>(kx * x) /
                            static_cast<double>(nx);
          const double phase = ax + ay;
          sum += uhat[static_cast<std::size_t>(ky * nx + kx)] *
                 std::complex<double>(std::cos(phase), std::sin(phase));
        }
      }
      out[static_cast<std::size_t>(y * nx + x)] = sum.real() * inv_n;
    }
  }
  return out;
}

/**
 * \brief Apply the legacy 2/3 filter mask to a 2D spectrum in place.
 * \param spec Spectrum of size `nx * ny`.
 * \param nx   Global x extent.
 * \param ny   Global y extent.
 */
void filter2d(std::vector<std::complex<double>>& spec, int nx, int ny) {
  for (int ky = 0; ky < ny; ++ky) {
    for (int kx = 0; kx < nx; ++kx) {
      if (!keptTwoThirds(kx, nx) || !keptTwoThirds(ky, ny)) {
        spec[static_cast<std::size_t>(ky * nx + kx)] = {0.0, 0.0};
      }
    }
  }
}

/**
 * \brief Deterministic smooth nonuniform 2D initial profile depending on global indices.
 * \param gx Global x index.
 * \param gy Global y index.
 * \param nx Global x extent.
 * \param ny Global y extent.
 * \return Composition sample strictly inside the resolved band.
 */
double chProfile(int gx, int gy, int nx, int ny) {
  const double x = kTwoPi * static_cast<double>(gx) / static_cast<double>(nx);
  const double y = kTwoPi * static_cast<double>(gy) / static_cast<double>(ny);
  return 0.12 + 0.35 * std::cos(x) - 0.22 * std::sin(y) +
         0.15 * std::cos(x - y);
}

/**
 * \brief Deterministic smooth nonuniform frozen input temperature field.
 * \param gx Global x index.
 * \param gy Global y index.
 * \param nx Global x extent.
 * \param ny Global y extent.
 * \param shift Additive offset used to vary `T` between steps.
 * \return Temperature sample.
 */
double tempProfile(int gx, int gy, int nx, int ny, double shift) {
  const double x = kTwoPi * static_cast<double>(gx) / static_cast<double>(nx);
  const double y = kTwoPi * static_cast<double>(gy) / static_cast<double>(ny);
  return shift + 0.4 * std::sin(x) + 0.25 * std::cos(2.0 * y);
}

/**
 * \brief Verify kernel derivatives vs finite differences, MaterialLaw, and generated spinodal_ch.
 */
void testKernelDerivativesAndIdentity() {
  constexpr double kEps = 1e-6;
  constexpr int kSamples = 256;

  // 1. Symmetric double-well (spinodal_ch convention) vs generated model & FD.
  alouette::EquationSystem sym_sys("sym_dw");
  sym_sys.addField("phi", alouette::FieldLayout::Conserved, 2.0, 0.125)
      .addBulkEnergy(alouette::doubleWellSymmetric("f_sym", "phi", 1.0))
      .addEquation(alouette::cahnHilliard("phi", 1.0, 0.125, "f_sym"));
  auto sym_model = alouette::assembleSpectral(sym_sys);
  auto gen_model = alouette::generated::makeModel("spinodal_ch");
  require(gen_model != nullptr, "generated spinodal_ch must exist");

  alouette::Field<double> u_f("u", kSamples, 1, 1);
  alouette::Field<double> e_asm("e_asm", kSamples, 1, 1);
  alouette::Field<double> e_gen("e_gen", kSamples, 1, 1);
  for (int i = 0; i < kSamples; ++i) {
    u_f.host(i, 0, 0) =
        -1.35 + 2.75 * static_cast<double>(i) / static_cast<double>(kSamples - 1);
  }
  sym_model->bulkDensity({std::cref(u_f)}, e_asm);
  gen_model->bulkDensity({std::cref(u_f)}, e_gen);
  alouette::Field<double> rhs_gen("rhs_gen", kSamples, 1, 1);
  gen_model->explicitRhs({std::cref(u_f)}, {std::ref(rhs_gen)});

  // Evaluate derivative through assembled AC equation using same bulk law.
  alouette::EquationSystem sym_ac("sym_ac");
  sym_ac.addField("phi", alouette::FieldLayout::Nonconserved, 0.0, 0.125)
      .addBulkEnergy(alouette::doubleWellSymmetric("f_sym", "phi", 1.0))
      .addEquation(alouette::allenCahn("phi", 1.0, 0.125, "f_sym"));
  auto sym_ac_model = alouette::assembleSpectral(sym_ac);
  require(sym_ac_model->energyPolicy() == alouette::EnergyPolicy::Dissipation,
          "closed AC with matching bulk and gradient terms defaults to Dissipation");
  alouette::Field<double> rhs_ac("rhs_ac", kSamples, 1, 1);
  sym_ac_model->explicitRhs({std::cref(u_f)}, {std::ref(rhs_ac)});

  for (int i = 0; i < kSamples; ++i) {
    const double u = u_f.host(i, 0, 0);
    requireClose(e_asm.host(i, 0, 0), e_gen.host(i, 0, 0), 1e-14,
                 "sym bulk energy vs spinodal_ch");
    requireClose(-rhs_ac.host(i, 0, 0), rhs_gen.host(i, 0, 0), 1e-14,
                 "sym deriv vs spinodal_ch");
    const double f_p =
        0.25 * ((u + kEps) * (u + kEps) - 1.0) * ((u + kEps) * (u + kEps) - 1.0);
    const double f_m =
        0.25 * ((u - kEps) * (u - kEps) - 1.0) * ((u - kEps) * (u - kEps) - 1.0);
    const double fd = (f_p - f_m) / (2.0 * kEps);
    requireClose(-rhs_ac.host(i, 0, 0), fd, 1e-8, "sym deriv vs central FD");
  }

  // 2. Zero-one DoubleWell vs MaterialLaw::DoubleWell & FD.
  constexpr double kW = 2.4;
  alouette::DoubleWell dw_ref(kW);
  alouette::EquationSystem zo_sys("zo_dw");
  zo_sys.addField("phi", alouette::FieldLayout::Nonconserved, 0.0, 0.2)
      .addBulkEnergy(alouette::doubleWellZeroOne("dw", "phi", kW))
      .addEquation(alouette::allenCahn("phi", 1.0, 0.2, "dw"));
  auto zo_model = alouette::assembleSpectral(zo_sys);
  alouette::Field<double> e_zo("e_zo", kSamples, 1, 1);
  alouette::Field<double> r_zo("r_zo", kSamples, 1, 1);
  zo_model->bulkDensity({std::cref(u_f)}, e_zo);
  zo_model->explicitRhs({std::cref(u_f)}, {std::ref(r_zo)});
  for (int i = 0; i < kSamples; ++i) {
    const double u = u_f.host(i, 0, 0);
    requireClose(e_zo.host(i, 0, 0), dw_ref.eval(u), 1e-13,
                 "zero-one bulk energy");
    requireClose(-r_zo.host(i, 0, 0), dw_ref.deriv(u), 1e-13,
                 "zero-one bulk deriv");
    const double fd = (dw_ref.eval(u + kEps) - dw_ref.eval(u - kEps)) /
                      (2.0 * kEps);
    requireClose(-r_zo.host(i, 0, 0), fd, 1e-7, "zero-one deriv vs FD");
  }

  // 3. Recipe vs hand-assembled physicsDefinition identity.
  alouette::EquationSystem ch_recipe("ch_id");
  ch_recipe.setParameter("M", 1.0)
      .setParameter("kappa", 0.125)
      .addField("c", alouette::FieldLayout::Conserved, 2.0, 0.125)
      .addBulkEnergy(alouette::doubleWellSymmetric("f", "c", 1.0))
      .addEquation(alouette::cahnHilliard(
          "c", alouette::ScalarRef::parameter("M"),
          alouette::ScalarRef::parameter("kappa"), "f"));

  alouette::EquationSystem ch_hand("ch_id");
  ch_hand.addField("c", alouette::FieldLayout::Conserved, 2.0, 0.0)
      .setGradientEnergy("c", 0.125)
      .addBulkEnergy(alouette::doubleWellSymmetric("f", "c", 1.0))
      .addEquation(
          alouette::Equation("c")
              .add(alouette::biharmonic(0.125))
              .add(alouette::scaledLaplacianBulkDerivative(1.0, "f", "c")));

  const auto r_rec = alouette::resolve(ch_recipe);
  const auto r_hand = alouette::resolve(ch_hand);
  require(r_rec == r_hand,
          "recipe CH and hand-assembled CH must share identical canonical identity");
  require(r_rec.energyPolicy() == alouette::EnergyPolicy::Dissipation,
          "closed CH with bulk law defaults to Dissipation policy");
  ch_recipe.setEnergyPolicy(alouette::EnergyPolicy::Dissipation);
  require(alouette::resolve(ch_recipe) == r_rec,
          "explicit and automatic proven Dissipation have identical physics");

  // 4. Negative controls / validation refusals.
  auto require_diagnostic = [](alouette::EquationSystem sys, const std::string& tag) {
    const auto resolved = alouette::resolve(sys);
    require(resolved.hasEnergy() &&
                resolved.energyPolicy() == alouette::EnergyPolicy::Diagnostic,
            tag + ": defaults to Diagnostic");
    sys.setEnergyPolicy(alouette::EnergyPolicy::Diagnostic);
    require(alouette::resolve(sys) == resolved, tag + ": explicit Diagnostic is supported");
    sys.setEnergyPolicy(alouette::EnergyPolicy::Dissipation);
    requireResolveThrows(sys, "Dissipation policy is incompatible", tag);
  };
  {
    alouette::EquationSystem uphill("uphill");
    uphill.addField("phi", alouette::FieldLayout::Nonconserved, 0.0, 0.1)
        .addBulkEnergy(alouette::doubleWellZeroOne("dw", "phi", 1.0))
        .addEquation(alouette::Equation("phi")
                         .add(alouette::selfDiffusion(0.1))
                         .add(alouette::bulkDerivative(1.0, "dw", "phi")));
    require_diagnostic(uphill, "uphill bulk derivative");
  }
  {
    alouette::EquationSystem wrong_field("wrong_field");
    wrong_field.addField("phi", alouette::FieldLayout::Nonconserved, 0.0, 0.1)
        .addField("psi", alouette::FieldLayout::Nonconserved, 0.0, 0.1)
        .addBulkEnergy(alouette::multiPhaseBarrier("B", {"phi", "psi"}, 1.0, 1.0))
        .addEquation(alouette::Equation("phi")
                         .add(alouette::selfDiffusion(0.1))
                         .add(-alouette::bulkDerivative(1.0, "B", "psi")))
        .addEquation(alouette::allenCahn("psi", 1.0, 0.1, "B"));
    require_diagnostic(wrong_field, "derivative with respect to another field");
  }
  {
    alouette::EquationSystem extra_term("extra_term");
    extra_term.addField("c", alouette::FieldLayout::Conserved, 0.0, 0.1)
        .addBulkEnergy(alouette::doubleWellSymmetric("f", "c", 1.0))
        .addEquation(alouette::cahnHilliard("c", 1.0, 0.1, "f")
                         .add(alouette::scaledLaplacian(1.0, "c*c")));
    require_diagnostic(extra_term, "additional nonvariational conservative term");
  }
  {
    alouette::EquationSystem incomplete_energy("incomplete_energy");
    incomplete_energy.addField("phi", alouette::FieldLayout::Nonconserved, 0.0, 0.1)
        .addBulkEnergy(alouette::doubleWellZeroOne("dw", "phi", 1.0))
        .addBulkEnergy(alouette::doubleWellSymmetric("other", "phi", 1.0))
        .addEquation(alouette::allenCahn("phi", 1.0, 0.1, "dw"));
    require_diagnostic(incomplete_energy, "evolution omits a law in the diagnosed energy");
  }
  {
    alouette::EquationSystem wrong_mobility("wrong_mobility");
    wrong_mobility.addField("c", alouette::FieldLayout::Conserved, 0.0, 0.125)
        .addBulkEnergy(alouette::doubleWellSymmetric("f", "c", 1.0))
        .addEquation(alouette::Equation("c")
                         .add(alouette::biharmonic(0.125))
                         .add(alouette::scaledLaplacianBulkDerivative(2.0, "f", "c")));
    require_diagnostic(wrong_mobility, "bulk and gradient rates imply different mobilities");
  }
  {
    alouette::EquationSystem wrong_kappa("wrong_kappa");
    wrong_kappa.addField("c", alouette::FieldLayout::Conserved)
        .setGradientEnergy("c", 0.1)
        .addBulkEnergy(alouette::doubleWellSymmetric("f", "c", 1.0))
        .addEquation(alouette::cahnHilliard("c", 1.0, 0.5, "f"));
    requireResolveThrows(wrong_kappa, "rhs[0].kappa: conflicts with resolved gradient energy",
                         "recipe and diagnostic kappa disagree");
  }
  {
    alouette::EquationSystem wrong_kappa("wrong_kappa_ac");
    wrong_kappa.addField("phi", alouette::FieldLayout::Nonconserved, 0.0, 0.1)
        .addBulkEnergy(alouette::doubleWellZeroOne("dw", "phi", 1.0))
        .setEnergyPolicy(alouette::EnergyPolicy::Diagnostic)
        .addEquation(alouette::allenCahn("phi", 0.0, 0.5, "dw"));
    requireResolveThrows(wrong_kappa, "rhs[0].kappa: conflicts with resolved gradient energy",
                         "AC kappa disagreement is not hidden by zero mobility");
  }
  {
    alouette::EquationSystem bad_grad("bad_grad");
    bad_grad.addField("phi", alouette::FieldLayout::Nonconserved, 0.0, 0.2)
        .setGradientEnergy("phi", 0.3)
        .addBulkEnergy(alouette::doubleWellZeroOne("dw", "phi", 1.0))
        .addEquation(alouette::allenCahn("phi", 1.0, 0.2, "dw"));
    requireResolveThrows(bad_grad, "conflicts with addField gradientCoeff",
                         "conflicting gradient energy");
  }
  {
    alouette::EquationSystem bad_var_mob("bad_var_mob");
    bad_var_mob.addField("c", alouette::FieldLayout::Conserved, 0.0, 0.1)
        .addBulkEnergy(alouette::doubleWellSymmetric("f", "c", 1.0))
        .addEquation(alouette::cahnHilliard(
            "c", alouette::ScalarRef::parameter("c"), 0.1, "f"));
    requireResolveThrows(bad_var_mob, "field-dependent/variable coefficient",
                         "variable mobility refused on constant-M CH recipe");
  }
  {
    alouette::EquationSystem bad_neg("bad_neg");
    bad_neg.addField("c", alouette::FieldLayout::Conserved, 0.0, 0.1)
        .addBulkEnergy(alouette::doubleWellSymmetric("f", "c", 1.0))
        .addEquation(alouette::cahnHilliard("c", -1.0, 0.1, "f"));
    requireResolveThrows(bad_neg, "must be finite and non-negative",
                         "negative mobility refused");
  }
  {
    alouette::EquationSystem bad_diss("bad_diss");
    bad_diss.addField("c", alouette::FieldLayout::Conserved, 2.0, 0.125)
        .addBulkEnergy(alouette::doubleWellSymmetric("f", "c", 1.0))
        .setEnergyPolicy(alouette::EnergyPolicy::Dissipation)
        .addEquation(alouette::cahnHilliard("c", 1.0, 0.125, "f")
                         .add(alouette::reaction("0.1")));
    requireResolveThrows(bad_diss, "Dissipation policy is incompatible",
                         "Dissipation refused on driven CH");
  }
  {
    alouette::EquationSystem bad_closed_ac("bad_closed_ac");
    bad_closed_ac.addField("phi", alouette::FieldLayout::Nonconserved, 0.0, 0.1)
        .addBulkEnergy(alouette::doubleWellZeroOne("dw", "phi", 1.0))
        .addEquation(alouette::allenCahn("phi", 1.0, 0.1, "dw")
                         .setBalance(alouette::BalanceClass::Closed));
    requireResolveThrows(bad_closed_ac, "incompatible with explicit closed",
                         "Closed balance refused on AC");
  }

  // 5. Explicit kappa vs M*kappa vs S separation and EnergyPolicy::None refusal.
  {
    constexpr double kM = 0.6;
    constexpr double kKappa = 0.125;
    constexpr double kS = 2.0;
    alouette::EquationSystem sep_sys("sep_ch");
    sep_sys.addField("c", alouette::FieldLayout::Conserved, kS, kKappa)
        .addBulkEnergy(alouette::doubleWellSymmetric("f", "c", 1.0))
        .setEnergyPolicy(alouette::EnergyPolicy::None)
        .addEquation(alouette::cahnHilliard("c", kM, kKappa, "f"));
    const auto r_sep = alouette::resolve(sep_sys);
    auto m_sep = alouette::assembleSpectral(r_sep);
    requireClose(m_sep->gradientCoeff(0), kKappa, 1e-15,
                 "gradientCoeff stores kappa, not M*kappa");
    requireClose(m_sep->stabilization(0), kS, 1e-15,
                 "stabilization stores S separately");
    requireClose(r_sep.equationForSlot(0).linear_coeff_k4, -kM * kKappa, 1e-15,
                 "linear_coeff_k4 stores -M*kappa");
    alouette::SpectralGrid g(8, 8, 8.0, 8.0);
    alouette::StabilizedSemiImplicit s_none(
        g, *m_sep, 0.01,
        reinterpret_cast<void*>(MPI_COMM_SELF));  // MPI_Comm handle as void*
    bool caught_none = false;
    try {
      (void)s_none.lyapunov();
    } catch (const std::logic_error& e) {
      caught_none =
          std::string(e.what()).find("EnergyPolicy::None") != std::string::npos;
    }
    require(caught_none,
            "explicit EnergyPolicy::None on bulk-law CH must refuse lyapunov()");
  }
}

/**
 * \brief Verify closed assembled CH matches generated `spinodal_ch` on fields,
 *        mass, Lyapunov energy, dissipation, and exact transform counts.
 * \param comm MPI communicator.
 * \param nx   Global x extent.
 * \param ny   Global y extent.
 * \param nz   Global z extent.
 * \param kind FFT kind (R2C or C2C).
 */
void testClosedChParity(MPI_Comm comm, int nx, int ny, int nz,
                        alouette::FftKind kind) {
  constexpr double kKappa = 0.125;
  constexpr double kM = 1.0;
  constexpr double kS = 2.0;
  constexpr double kDt = 0.05;
  constexpr int kSteps = 10;

  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*
  alouette::EquationSystem sys("spinodal_ch_asm");
  sys.addField("phi", alouette::FieldLayout::Conserved, kS, kKappa)
      .addBulkEnergy(alouette::doubleWellSymmetric("f_dw", "phi", 1.0))
      .addEquation(alouette::cahnHilliard("phi", kM, kKappa, "f_dw"));
  auto asm_model = alouette::assembleSpectral(sys);
  auto gen_model = alouette::generated::makeModel("spinodal_ch");
  require(asm_model->conservesMass(0), "closed CH conservesMass is true");
  require(asm_model->energyPolicy() == alouette::EnergyPolicy::Dissipation,
          "closed CH uses Dissipation energy policy");

  const double lx = 16.0;
  const double ly = 16.0;
  const double lz = (nz > 1) ? 16.0 : 1.0;
  alouette::SpectralGrid grid = (nz > 1)
                                    ? alouette::SpectralGrid(nx, ny, nz, lx, ly, lz)
                                    : alouette::SpectralGrid(nx, ny, lx, ly);
  alouette::StabilizedSemiImplicit s_asm(grid, *asm_model, kDt, opaque, kind);
  alouette::StabilizedSemiImplicit s_gen(grid, *gen_model, kDt, opaque, kind);

  const double cells = static_cast<double>(nx) * ny * nz;
  auto& fa = s_asm.field(0);
  auto& fg = s_gen.field(0);
  for (int k = 0; k < fa.extent(2); ++k) {
    const double z = kTwoPi * (s_asm.localZ0() + k) / nz;
    for (int j = 0; j < fa.extent(1); ++j) {
      const double y = kTwoPi * (s_asm.localY0() + j) / ny;
      for (int i = 0; i < fa.extent(0); ++i) {
        const double x = kTwoPi * (s_asm.localX0() + i) / nx;
        const double v =
            0.05 + 0.25 * std::sin(x + y + (nz > 1 ? z : 0.0)) +
            0.12 * std::cos(2.0 * x - y);
        fa.host(i, j, k) = v;
        fg.host(i, j, k) = v;
      }
    }
  }

  const double m0 = globalMean(fa, cells, comm);
  double f_prev = s_asm.lyapunov();
  const double f_gen0 = s_gen.lyapunov();
  requireClose(f_prev, f_gen0, 1e-12 * std::fmax(1.0, std::fabs(f_gen0)),
               "initial lyapunov parity");

  alouette::detail::resetExecutedTransformCounts(s_asm);
  const auto wl = s_asm.workloadReport();
  require(wl.exactTransformsPerStep() == 4,
          "closed CH workload reports 4 exact transforms/step");

  s_asm.step();
  const auto one_step_counts = alouette::detail::executedTransformCounts(s_asm);
  require(one_step_counts.total() == 4,
          "closed CH executed FFT count matches 4 per step");
  s_gen.step();
  double f_now = s_asm.lyapunov();
  require(f_now <= f_prev + 1e-14, "closed CH Lyapunov must be non-increasing");
  f_prev = f_now;

  for (int step = 1; step < kSteps; ++step) {
    s_asm.step();
    s_gen.step();
    f_now = s_asm.lyapunov();
    require(f_now <= f_prev + 1e-14, "closed CH Lyapunov must be non-increasing");
    f_prev = f_now;
  }

  double local_diff = 0.0;
  double local_ref = 0.0;
  for (int k = 0; k < fa.extent(2); ++k) {
    for (int j = 0; j < fa.extent(1); ++j) {
      for (int i = 0; i < fa.extent(0); ++i) {
        local_diff = std::fmax(local_diff,
                               std::fabs(fa.host(i, j, k) - fg.host(i, j, k)));
        local_ref = std::fmax(local_ref, std::fabs(fg.host(i, j, k)));
      }
    }
  }
  const double gdiff = globalMax(local_diff, comm);
  const double gref = std::fmax(1.0, globalMax(local_ref, comm));
  require(gdiff <= 1e-12 * gref,
          "closed CH 10-step field parity vs spinodal_ch exceeded 1e-12");

  const double m1 = globalMean(fa, cells, comm);
  requireClose(m1, m0, 1e-14, "closed CH mass conservation");

  const double f_gen1 = s_gen.lyapunov();
  requireClose(f_prev, f_gen1, 1e-12 * std::fmax(1.0, std::fabs(f_gen1)),
               "final lyapunov parity vs spinodal_ch");
}

/**
 * \brief Verify §6.1 `eq.ch_production`: driven CH with independent discrete
 *        Fourier sum reference, zero-production control, mutable frozen `T`,
 *        and 1 vs 10 compatible reactions transform count check.
 * \param comm MPI communicator.
 * \param kind FFT kind (R2C or C2C).
 */
void testDrivenChProduction(MPI_Comm comm, alouette::FftKind kind) {
  constexpr int kNx = 16;
  constexpr int kNy = 12;
  constexpr double kLx = 10.0;
  constexpr double kLy = 8.0;
  constexpr double kM = 0.6;
  constexpr double kKappa = 0.15;
  constexpr double kS = 1.5;
  constexpr double kDt = 0.02;
  constexpr double kRate = 0.35;
  const double cells = static_cast<double>(kNx * kNy);

  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*
  alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);

  // 1. No-production control (rate = 0).
  {
    alouette::EquationSystem sys0("ch_zero_prod");
    sys0.setParameter("rate", 0.0)
        .addField("c", alouette::FieldLayout::Conserved, kS, kKappa)
        .addInput("T", alouette::FieldLayout::Nonconserved)
        .addBulkEnergy(alouette::doubleWellSymmetric("f_dw", "c", 1.0))
        .addEquation(alouette::cahnHilliard("c", kM, kKappa, "f_dw"));
    auto m0 = alouette::assembleSpectral(sys0);
    require(m0->conservesMass(m0->fieldSlot("c")),
            "no-production CH conservesMass is true");
    alouette::StabilizedSemiImplicit solver(grid, *m0, kDt, opaque, kind);
    const int c_slot = m0->fieldSlot("c");
    const int t_slot = m0->fieldSlot("T");
    auto& fc = solver.field(c_slot);
    auto& ft = solver.field(t_slot);
    for (int j = 0; j < fc.extent(1); ++j) {
      for (int i = 0; i < fc.extent(0); ++i) {
        fc.host(i, j, 0) =
            chProfile(solver.localX0() + i, solver.localY0() + j, kNx, kNy);
        ft.host(i, j, 0) = tempProfile(solver.localX0() + i,
                                       solver.localY0() + j, kNx, kNy, 0.8);
      }
    }
    const double mean0 = globalMean(fc, cells, comm);
    solver.step();
    const double mean1 = globalMean(fc, cells, comm);
    requireClose(mean1, mean0, 1e-14, "zero-production CH mean conserved");
  }

  // 2. Driven CH: add state-dependent reaction without editing cahnHilliard().
  alouette::EquationSystem sys("ch_production");
  sys.setParameter("rate", kRate)
      .addField("c", alouette::FieldLayout::Conserved, kS, kKappa)
      .addInput("T", alouette::FieldLayout::Nonconserved)
      .addBulkEnergy(alouette::doubleWellSymmetric("f_dw", "c", 1.0))
      .addEquation(alouette::cahnHilliard("c", kM, kKappa, "f_dw")
                       .add(alouette::reaction("rate * (T - c)")));
  auto model = alouette::assembleSpectral(sys);
  const int c_slot = model->fieldSlot("c");
  const int t_slot = model->fieldSlot("T");
  require(model->nConserved() == 1, "layout still reports 1 conserved field");
  require(!model->conservesMass(c_slot),
          "driven CH conservesMass(c) must be false");
  require(model->energyPolicy() == alouette::EnergyPolicy::Diagnostic,
          "driven CH defaults to Diagnostic energy policy");
  require(model->hasMultiGroupDensity(),
          "driven CH must use multi-group density path");
  require(model->densityGroupCount() == 2,
          "driven CH must have exactly 2 density groups");

  alouette::StabilizedSemiImplicit solver(grid, *model, kDt, opaque, kind);
  auto& fc = solver.field(c_slot);
  auto& ft = solver.field(t_slot);
  for (int j = 0; j < fc.extent(1); ++j) {
    for (int i = 0; i < fc.extent(0); ++i) {
      fc.host(i, j, 0) =
          chProfile(solver.localX0() + i, solver.localY0() + j, kNx, kNy);
      ft.host(i, j, 0) = tempProfile(solver.localX0() + i,
                                     solver.localY0() + j, kNx, kNy, 0.8);
    }
  }

  // Independent discrete Fourier sum reference for step 1.
  std::vector<double> c_ref(static_cast<std::size_t>(kNx * kNy), 0.0);
  std::vector<double> t_ref(static_cast<std::size_t>(kNx * kNy), 0.0);
  for (int y = 0; y < kNy; ++y) {
    for (int x = 0; x < kNx; ++x) {
      c_ref[static_cast<std::size_t>(y * kNx + x)] =
          chProfile(x, y, kNx, kNy);
      t_ref[static_cast<std::size_t>(y * kNx + x)] =
          tempProfile(x, y, kNx, kNy, 0.8);
    }
  }
  auto c_hat = dft2d(c_ref, kNx, kNy);
  auto c_hat_bl = c_hat;
  filter2d(c_hat_bl, kNx, kNy);
  auto c_bl = idft2d(c_hat_bl, kNx, kNy);
  auto t_hat_bl = dft2d(t_ref, kNx, kNy);
  filter2d(t_hat_bl, kNx, kNy);
  auto t_bl = idft2d(t_hat_bl, kNx, kNy);

  std::vector<double> df_ref(static_cast<std::size_t>(kNx * kNy), 0.0);
  std::vector<double> r_ref(static_cast<std::size_t>(kNx * kNy), 0.0);
  double r_bl_sum = 0.0;
  for (std::size_t idx = 0; idx < c_bl.size(); ++idx) {
    df_ref[idx] = c_bl[idx] * (c_bl[idx] * c_bl[idx] - 1.0);
    r_ref[idx] = kRate * (t_bl[idx] - c_bl[idx]);
    r_bl_sum += r_ref[idx];
  }
  auto df_hat = dft2d(df_ref, kNx, kNy);
  filter2d(df_hat, kNx, kNy);
  auto r_hat = dft2d(r_ref, kNx, kNy);
  filter2d(r_hat, kNx, kNy);

  std::vector<std::complex<double>> c_new_hat(c_hat.size(), {0.0, 0.0});
  for (int ky = 0; ky < kNy; ++ky) {
    const double wy = kTwoPi * static_cast<double>(signedMode(ky, kNy)) / kLy;
    for (int kx = 0; kx < kNx; ++kx) {
      const double wx = kTwoPi * static_cast<double>(signedMode(kx, kNx)) / kLx;
      const double q = wx * wx + wy * wy;
      const std::size_t idx = static_cast<std::size_t>(ky * kNx + kx);
      const double lin = -kM * kKappa * q * q;
      const std::complex<double> nhat = (-kM * q) * df_hat[idx] + r_hat[idx];
      c_new_hat[idx] =
          ((1.0 + kDt * kS) * c_hat[idx] + kDt * nhat) / (1.0 + kDt * (kS - lin));
    }
  }
  const auto c_new_ref = idft2d(c_new_hat, kNx, kNy);

  const double mean0 = globalMean(fc, cells, comm);
  alouette::detail::resetExecutedTransformCounts(solver);
  solver.step();
  const auto counts = alouette::detail::executedTransformCounts(solver);
  require(counts.total() == 7,
          "driven CH with 1 frozen input + 2 density groups executes 7 FFTs/step");
  require(solver.workloadReport().exactTransformsPerStep() == 7,
          "driven CH workloadReport matches instrumented 7 FFTs/step");

  double local_err = 0.0;
  double local_ref = 0.0;
  double local_t_err = 0.0;
  for (int j = 0; j < fc.extent(1); ++j) {
    const int gy = solver.localY0() + j;
    for (int i = 0; i < fc.extent(0); ++i) {
      const int gx = solver.localX0() + i;
      const std::size_t idx = static_cast<std::size_t>(gy * kNx + gx);
      local_err = std::fmax(local_err, std::fabs(fc.host(i, j, 0) - c_new_ref[idx]));
      local_ref = std::fmax(local_ref, std::fabs(c_new_ref[idx]));
      local_t_err =
          std::fmax(local_t_err, std::fabs(ft.host(i, j, 0) - t_ref[idx]));
    }
  }
  require(globalMax(local_err, comm) <= 1e-12 * std::fmax(1.0, globalMax(local_ref, comm)),
          "driven CH 1-step DFT reference mismatch exceeded 1e-12");
  require(globalMax(local_t_err, comm) <= 1e-15,
          "frozen input T must not be overwritten");

  const double mean1 = globalMean(fc, cells, comm);
  const double expected_mean_shift =
      kDt * (r_bl_sum / cells) / (1.0 + kDt * kS);
  requireClose(mean1 - mean0, expected_mean_shift, 1e-13,
               "driven CH mean shift matches filtered reaction integral");

  // 3. Changing frozen T between steps changes production.
  for (int j = 0; j < ft.extent(1); ++j) {
    for (int i = 0; i < ft.extent(0); ++i) {
      ft.host(i, j, 0) = tempProfile(solver.localX0() + i, solver.localY0() + j,
                                     kNx, kNy, 2.5);
    }
  }
  solver.step();
  const double mean2 = globalMean(fc, cells, comm);
  require((mean2 - mean1) > 1.5 * (mean1 - mean0),
          "raising frozen T between steps must increase mean production");

  // 4. Adding 10 compatible identity reactions adds ZERO extra FFTs vs 1 reaction.
  alouette::Equation eq10 = alouette::cahnHilliard("c", kM, kKappa, "f_dw");
  for (int r = 0; r < 10; ++r) {
    eq10.add(alouette::reaction("0.01 * (T - c)"));
  }
  alouette::EquationSystem sys10("ch_production_10");
  sys10.addField("c", alouette::FieldLayout::Conserved, kS, kKappa)
      .addInput("T", alouette::FieldLayout::Nonconserved)
      .addBulkEnergy(alouette::doubleWellSymmetric("f_dw", "c", 1.0))
      .addEquation(std::move(eq10));
  auto m10 = alouette::assembleSpectral(sys10);
  require(m10->densityGroupCount() == 2,
          "10 compatible reactions must share 1 identity group (total 2 groups)");
  alouette::StabilizedSemiImplicit s10(grid, *m10, kDt, opaque, kind);
  alouette::detail::resetExecutedTransformCounts(s10);
  s10.step();
  require(alouette::detail::executedTransformCounts(s10).total() == 7,
          "10 compatible reactions must cost same 7 FFTs/step as 1 reaction");
}

/**
 * \brief Verify shared multi-field `MultiPhaseBarrier` AC (no energy double-counting),
 *        diffuse-interface energy, CH linear dispersion, and separate temporal/spatial refinement.
 * \param comm MPI communicator.
 */
void testAcBarrierAndRefinement(MPI_Comm comm) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*

  // 1. Shared 2-field MultiPhaseBarrier AC: single energy declaration, no double-counting.
  {
    constexpr double kM = 1.2;
    constexpr double kGamma = 1.5;
    constexpr double kL = 0.8;
    constexpr double kKappa = 0.1;
    alouette::MultiPhaseBarrier barrier_ref(kM, 2, kGamma);

    alouette::EquationSystem sys("shared_barrier_ac");
    sys.addField("eta0", alouette::FieldLayout::Nonconserved, 1.0, kKappa)
        .addField("eta1", alouette::FieldLayout::Nonconserved, 1.0, kKappa)
        .addBulkEnergy(
            alouette::multiPhaseBarrier("B", {"eta0", "eta1"}, kM, kGamma))
        .addEquation(alouette::allenCahn("eta0", kL, kKappa, "B"))
        .addEquation(alouette::allenCahn("eta1", kL, kKappa, "B"));
    auto model = alouette::assembleSpectral(sys);
    require(model->resolvedSystem().bulkEnergies().size() == 1,
            "shared barrier declared exactly once");

    constexpr int kN = 16;
    alouette::SpectralGrid grid(kN, kN, 8.0, 8.0);
    alouette::StabilizedSemiImplicit solver(grid, *model, 0.01, opaque);
    auto& e0 = solver.field(0);
    auto& e1 = solver.field(1);
    double ref_bulk_sum = 0.0;
    for (int j = 0; j < e0.extent(1); ++j) {
      const double y = kTwoPi * (solver.localY0() + j) / kN;
      for (int i = 0; i < e0.extent(0); ++i) {
        const double x = kTwoPi * (solver.localX0() + i) / kN;
        const double v0 = 0.5 + 0.35 * std::cos(x);
        const double v1 = 0.5 - 0.35 * std::cos(x) + 0.1 * std::sin(y);
        e0.host(i, j, 0) = v0;
        e1.host(i, j, 0) = v1;
        const double eta[2] = {v0, v1};
        ref_bulk_sum += barrier_ref.eval(eta, 2);
      }
    }
    alouette::Field<double> bulk_out("b", e0.extent(0), e0.extent(1), 1);
    model->bulkDensity({std::cref(e0), std::cref(e1)}, bulk_out);
    double local_b_err = 0.0;
    for (int j = 0; j < bulk_out.extent(1); ++j) {
      for (int i = 0; i < bulk_out.extent(0); ++i) {
        const double eta[2] = {e0.host(i, j, 0), e1.host(i, j, 0)};
        local_b_err = std::fmax(
            local_b_err,
            std::fabs(bulk_out.host(i, j, 0) - barrier_ref.eval(eta, 2)));
      }
    }
    require(globalMax(local_b_err, comm) <= 1e-13,
            "shared barrier bulk energy must not be double-counted");
    const double f0 = solver.lyapunov();
    solver.step();
    const double f1 = solver.lyapunov();
    require(f1 <= f0 + 1e-14, "closed shared-barrier AC dissipates Lyapunov");
    (void)ref_bulk_sum;
  }

  // 2. AC uniform relaxation toward equilibrium well + diffuse interface energy.
  {
    constexpr double kW = 1.0;
    constexpr double kKappa = 0.2;
    constexpr double kLx = 16.0;
    constexpr double kLy = 4.0;
    alouette::EquationSystem sys("ac_iface");
    sys.addField("phi", alouette::FieldLayout::Nonconserved, 1.0, kKappa)
        .addBulkEnergy(alouette::doubleWellZeroOne("dw", "phi", kW))
        .addEquation(alouette::allenCahn("phi", 1.0, kKappa, "dw"));
    auto model = alouette::assembleSpectral(sys);
    alouette::SpectralGrid grid(64, 4, kLx, kLy);
    alouette::StabilizedSemiImplicit solver(grid, *model, 0.05, opaque);
    const double xi = std::sqrt(2.0 * kKappa / kW);
    auto& phi = solver.field(0);
    for (int j = 0; j < phi.extent(1); ++j) {
      for (int i = 0; i < phi.extent(0); ++i) {
        const double x = (solver.localX0() + i) * solver.grid().dx;
        phi.host(i, j, 0) =
            0.5 * (std::tanh((x - 4.0) / xi) - std::tanh((x - 12.0) / xi));
      }
    }
    const double sigma_exact = std::sqrt(2.0 * kKappa * kW) / 6.0;
    const double f_exact = 2.0 * sigma_exact * kLy;
    const double f_num = solver.lyapunov();
    require(std::fabs(f_num - f_exact) / f_exact < 0.02,
            "two-interface AC energy must match 2*sigma*Ly within 2%");

    // Non-equilibrium profile relaxation must strictly dissipate energy.
    alouette::StabilizedSemiImplicit relax(grid, *model, 0.02, opaque);
    auto& pr = relax.field(0);
    for (int j = 0; j < pr.extent(1); ++j) {
      for (int i = 0; i < pr.extent(0); ++i) {
        const double x = (relax.localX0() + i) * relax.grid().dx;
        pr.host(i, j, 0) =
            0.5 * (std::tanh((x - 4.0) / (1.8 * xi)) -
                   std::tanh((x - 12.0) / (1.8 * xi)));
      }
    }
    double f_prev = relax.lyapunov();
    const double f_start = f_prev;
    for (int s = 0; s < 5; ++s) {
      relax.step();
      const double f_now = relax.lyapunov();
      require(f_now <= f_prev + 1e-14,
              "AC relaxation must decrease energy monotonically");
      f_prev = f_now;
    }
    require(f_prev < f_start, "AC relaxation must strictly lower energy");
  }

  // 3. Separate temporal refinement on CH (fixed grid) and spatial refinement (fixed dt).
  if (comm == MPI_COMM_SELF) {
    constexpr double kM = 1.0;
    constexpr double kKappa = 0.125;
    constexpr double kS = 2.0;
    constexpr double kLx = 12.0;
    constexpr double kT = 0.08;

    alouette::EquationSystem sys("ch_ref");
    sys.addField("c", alouette::FieldLayout::Conserved, kS, kKappa)
        .addBulkEnergy(alouette::doubleWellSymmetric("f", "c", 1.0))
        .addEquation(alouette::cahnHilliard("c", kM, kKappa, "f"));
    auto model = alouette::assembleSpectral(sys);

    auto run_ch = [&](int n, int steps) -> std::vector<double> {
      alouette::SpectralGrid g(n, n, kLx, kLx);
      alouette::StabilizedSemiImplicit s(g, *model, kT / steps, opaque);
      auto& f = s.field(0);
      for (int j = 0; j < n; ++j) {
        const double y = kTwoPi * j / n;
        for (int i = 0; i < n; ++i) {
          const double x = kTwoPi * i / n;
          f.host(i, j, 0) = 0.1 + 0.25 * std::sin(x) * std::cos(y);
        }
      }
      for (int st = 0; st < steps; ++st) {
        s.step();
      }
      std::vector<double> out(static_cast<std::size_t>(n * n), 0.0);
      for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
          out[static_cast<std::size_t>(j * n + i)] = f.host(i, j, 0);
        }
      }
      return out;
    };

    // Temporal convergence (fixed N=16).
    const auto u_tref = run_ch(16, 64);
    const auto u_t1 = run_ch(16, 4);
    const auto u_t2 = run_ch(16, 8);
    auto max_diff = [](const std::vector<double>& a,
                       const std::vector<double>& b) {
      double m = 0.0;
      for (std::size_t i = 0; i < a.size(); ++i) {
        m = std::fmax(m, std::fabs(a[i] - b[i]));
      }
      return m;
    };
    const double e_t1 = max_diff(u_t1, u_tref);
    const double e_t2 = max_diff(u_t2, u_tref);
    const double rate_t = std::log2(e_t1 / e_t2);
    require(rate_t > 0.85,
            "CH temporal refinement must approach first order (rate > 0.85)");

    // Spatial convergence (fixed dt=kT/16, comparing N=16,32 vs N=64 on common nodes).
    const auto u_s64 = run_ch(64, 16);
    auto diff_coarse = [&](const std::vector<double>& c, int nc) {
      const int stride = 64 / nc;
      double m = 0.0;
      for (int j = 0; j < nc; ++j) {
        for (int i = 0; i < nc; ++i) {
          m = std::fmax(
              m, std::fabs(c[static_cast<std::size_t>(j * nc + i)] -
                           u_s64[static_cast<std::size_t>(
                               (j * stride) * 64 + i * stride)]));
        }
      }
      return m;
    };
    const double e_s16 = diff_coarse(run_ch(16, 16), 16);
    const double e_s32 = diff_coarse(run_ch(32, 16), 32);
    require(e_s32 < 1e-10 || e_s32 < e_s16 * 0.25,
            "CH spatial refinement must converge spectrally/rapidly");

    // 4. CH linear-mode dispersion around spinodal (c0=0) and binodal (c0=1).
    {
      constexpr int kDn = 16;
      constexpr double kDh = 0.01;
      constexpr double kAmp = 1e-5;
      constexpr double kQ = 1.0;  // Lx = 2*pi, mode (1,0)
      alouette::SpectralGrid dg(kDn, kDn, kTwoPi, kTwoPi);
      auto measure_ratio = [&](double c0) -> double {
        alouette::StabilizedSemiImplicit ds(dg, *model, kDh, opaque);
        auto& df = ds.field(0);
        for (int j = 0; j < kDn; ++j) {
          for (int i = 0; i < kDn; ++i) {
            const double x = kTwoPi * i / kDn;
            df.host(i, j, 0) = c0 + kAmp * std::cos(x);
          }
        }
        ds.step();
        double proj = 0.0;
        for (int j = 0; j < kDn; ++j) {
          for (int i = 0; i < kDn; ++i) {
            const double x = kTwoPi * i / kDn;
            proj += (df.host(i, j, 0) - c0) * std::cos(x);
          }
        }
        const double amp1 = 2.0 * proj / static_cast<double>(kDn * kDn);
        return amp1 / kAmp;
      };
      const double denom = 1.0 + kDh * (kS + kM * kKappa * kQ * kQ);
      const double r_spin_exact = (1.0 + kDh * kS - kDh * kM * kQ * (-1.0)) / denom;
      const double r_bin_exact = (1.0 + kDh * kS - kDh * kM * kQ * (+2.0)) / denom;
      const double r_spin = measure_ratio(0.0);
      const double r_bin = measure_ratio(1.0);
      require(r_spin > 1.0, "spinodal CH mode (q=1) must grow");
      require(r_bin < 1.0, "binodal CH mode (q=1) must decay");
      requireClose(r_spin, r_spin_exact, 1e-7, "CH spinodal linear dispersion");
      requireClose(r_bin, r_bin_exact, 1e-7, "CH binodal linear dispersion");
    }
  }
}

/**
 * \brief Verify parameterized `multiPhaseBarrier` AC energy, RHS, and Lyapunov decay.
 * \param comm       MPI communicator.
 * \param num_phases Number of order-parameter fields.
 */
void testLargeBarrierAc(MPI_Comm comm, int num_phases) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*
  constexpr int kN = 16;
  constexpr double kScale = 1.0;
  constexpr double kGamma = 2.0;
  constexpr double kL = 5.0;
  constexpr double kKappa = 0.1;
  const std::string label = std::to_string(num_phases) + "-phase barrier";

  std::vector<std::string> names;
  names.reserve(static_cast<std::size_t>(num_phases));
  alouette::EquationSystem sys("barrier_" + std::to_string(num_phases) + "_ac");
  sys.setEnergyPolicy(alouette::EnergyPolicy::Dissipation);
  for (int g = 0; g < num_phases; ++g) {
    const std::string name = "phi_" + std::to_string(g);
    names.push_back(name);
    sys.addField(name, alouette::FieldLayout::Nonconserved, 25.0, kKappa);
  }
  sys.addBulkEnergy(alouette::multiPhaseBarrier("B", names, kScale, kGamma));
  for (const auto& name : names) {
    sys.addEquation(alouette::allenCahn(name, kL, kKappa, "B"));
  }
  auto model = alouette::assembleSpectral(sys);
  require(model->nFields() == num_phases, label + " model field count");

  alouette::SpectralGrid grid(kN, kN, 32.0, 32.0);
  alouette::StabilizedSemiImplicit solver(grid, *model, 0.002, opaque);
  const int lnx = solver.field(0).extent(0);
  const int lny = solver.field(0).extent(1);
  for (int j = 0; j < lny; ++j) {
    const double y = kTwoPi * (solver.localY0() + j) / kN;
    for (int i = 0; i < lnx; ++i) {
      const double x = kTwoPi * (solver.localX0() + i) / kN;
      const int owner =
          ((solver.localX0() + i) / 4 + 4 * ((solver.localY0() + j) / 4)) % num_phases;
      for (int g = 0; g < num_phases; ++g) {
        const double v = (g == owner) ? (0.85 + 0.05 * std::cos(x + y))
                                      : (0.02 * (1.0 + 0.5 * std::sin(x - y + 0.1 * g)));
        solver.field(g).host(i, j, 0) = v;
      }
    }
  }

  alouette::ConstFields u;
  u.reserve(static_cast<std::size_t>(num_phases));
  std::vector<alouette::Field<double>> rhs_fields;
  rhs_fields.reserve(static_cast<std::size_t>(num_phases));
  alouette::Fields rhs;
  rhs.reserve(static_cast<std::size_t>(num_phases));
  for (int g = 0; g < num_phases; ++g) {
    u.emplace_back(std::cref(solver.field(g)));
    rhs_fields.emplace_back("rhs_" + std::to_string(g), lnx, lny, 1);
  }
  for (int g = 0; g < num_phases; ++g) {
    rhs.emplace_back(std::ref(rhs_fields[g]));
  }
  alouette::Field<double> bulk_out("bulk_" + std::to_string(num_phases), lnx, lny, 1);
  model->bulkDensity(u, bulk_out);
  model->explicitRhs(u, rhs);

  std::vector<long double> phase_e2(static_cast<std::size_t>(num_phases), 0.0L);
  double local_b_err = 0.0;
  double local_r_err = 0.0;
  for (int j = 0; j < lny; ++j) {
    for (int i = 0; i < lnx; ++i) {
      long double self_sum = 0.0L;
      long double sum_e2 = 0.0L;
      for (int g = 0; g < num_phases; ++g) {
        const long double e = static_cast<long double>(solver.field(g).host(i, j, 0));
        const long double e2 = e * e;
        phase_e2[static_cast<std::size_t>(g)] = e2;
        self_sum += 0.25L * e2 * e2 - 0.5L * e2;
        sum_e2 += e2;
      }

      // Independent O(n^2) pairwise energy reference, unlike the packed running sum.
      long double pair_sum = 0.0L;
      for (int g = 0; g < num_phases; ++g) {
        for (int h = g + 1; h < num_phases; ++h) {
          pair_sum += phase_e2[static_cast<std::size_t>(g)] *
                      phase_e2[static_cast<std::size_t>(h)];
        }
      }
      const long double b_ref = static_cast<long double>(kScale) *
                                (self_sum + static_cast<long double>(kGamma) * pair_sum + 0.25L);
      const double b_error = static_cast<double>(
          std::fabs(static_cast<long double>(bulk_out.host(i, j, 0)) - b_ref));
      updateErrorMax(local_b_err, b_error);

      for (int g = 0; g < num_phases; ++g) {
        const long double e = static_cast<long double>(solver.field(g).host(i, j, 0));
        const long double cross = sum_e2 - phase_e2[static_cast<std::size_t>(g)];
        const long double r_ref =
            -static_cast<long double>(kL) * static_cast<long double>(kScale) *
            (e * e * e - e +
             2.0L * static_cast<long double>(kGamma) * e * cross);
        const double r_error = static_cast<double>(std::fabs(
            static_cast<long double>(rhs_fields[static_cast<std::size_t>(g)].host(i, j, 0)) -
            r_ref));
        updateErrorMax(local_r_err, r_error);
      }
    }
  }
  require(globalErrorMax(local_b_err, comm) <= 1e-12, label + " bulkDensity parity");
  require(globalErrorMax(local_r_err, comm) <= 1e-12, label + " explicitRhs parity");

  double prev_lyap = solver.lyapunov();
  require(std::isfinite(prev_lyap), label + " initial Lyapunov must be finite");
  for (int s = 0; s < 5; ++s) {
    solver.step();
    const double cur_lyap = solver.lyapunov();
    require(std::isfinite(cur_lyap), label + " Lyapunov must be finite");
    if (!(cur_lyap <= prev_lyap + 1e-10)) {
      throw std::runtime_error(label + " Lyapunov increased at step " + std::to_string(s) +
                               ": " + std::to_string(prev_lyap) + " -> " +
                               std::to_string(cur_lyap));
    }
    prev_lyap = cur_lyap;
  }
}

/**
 * \brief Verify summed barrier derivatives near pure phases and with NaNs.
 */
void testBarrierSumPurePhaseRegression() {
  constexpr int kPhases = 3;
  constexpr std::size_t kCells = 2;
  constexpr double kM = 10.0;
  constexpr double kGamma = 2.0;
  // The square is below one ulp at 1.0, so the staged sum loses it.
  constexpr double kTiny = 1.0e-8;

  std::vector<double> phase0{0.4, 1.0};
  std::vector<double> phase1{0.3, kTiny};
  std::vector<double> phase2{0.2, 0.0};
  std::vector<double> sums(kCells, 0.0);
  std::vector<double> out(kCells, 0.0);

  alouette::detail::BulkLawPod law{};
  law.kind = alouette::BulkEnergyKind::MultiPhaseBarrier;
  law.n_fields = kPhases;
  for (int p = 0; p < kPhases; ++p) {
    law.field_slots[p] = p;
  }
  law.barrier = alouette::UniformMultiPhaseBarrier(kM, kPhases, kGamma);
  const std::vector<alouette::detail::BulkLawPod> laws{law};

  alouette::detail::ConstFieldPack u{};
  u.n_fields = kPhases;
  u.n_cells = kCells;
  u.ptrs[0] = phase0.data();
  u.ptrs[1] = phase1.data();
  u.ptrs[2] = phase2.data();

  alouette::detail::evalBarrierSumSquaresPack<alouette::detail::HostExec>(
      law, u, sums.data(), kCells);
  alouette::detail::HostExec().fence();
  std::vector<const double*> barrier_sums(1, sums.data());

  alouette::detail::ReactionGroupPackPod group{};
  group.n_terms = 1;
  group.terms[0].eval_kind =
      alouette::detail::LocalTermEvalKind::BulkDerivative;
  group.terms[0].bulk_law_idx = 0;
  group.terms[0].scale = 1.0;

  const std::vector<const std::vector<double>*> phases{
      &phase0, &phase1, &phase2};
  for (int target = 0; target < kPhases; ++target) {
    group.terms[0].bulk_arg_idx = target;
    alouette::detail::evalDensityGroupPack<alouette::detail::HostExec>(
        group, laws, u, out.data(), kCells, true, barrier_sums.data(), true);
    for (std::size_t cell = 0; cell < kCells; ++cell) {
      long double cross = 0.0L;
      for (int p = 0; p < kPhases; ++p) {
        if (p != target) {
          const long double ep = static_cast<long double>(
              (*phases[static_cast<std::size_t>(p)])[cell]);
          cross += ep * ep;
        }
      }
      const long double ei = static_cast<long double>(
          (*phases[static_cast<std::size_t>(target)])[cell]);
      const long double expected = static_cast<long double>(kM) *
          (ei * ei * ei - ei +
           2.0L * static_cast<long double>(kGamma) * ei * cross);
      const double tolerance = cell == 1 ? 1.0e-15 : 2.0e-15;
      requireClose(out[cell], static_cast<double>(expected), tolerance,
                   "summed barrier derivative near pure phases");
    }
  }

  phase1[1] = std::numeric_limits<double>::quiet_NaN();
  alouette::detail::evalBarrierSumSquaresPack<alouette::detail::HostExec>(
      law, u, sums.data(), kCells);
  alouette::detail::HostExec().fence();
  group.terms[0].bulk_arg_idx = 0;
  alouette::detail::evalDensityGroupPack<alouette::detail::HostExec>(
      group, laws, u, out.data(), kCells, true, barrier_sums.data(), true);
  require(std::isnan(out[1]),
          "summed barrier derivative must propagate a background NaN");

  // Multi-field cancellation check across nf = {2, 8, 30, 64} with eta_0 = 1 - 1e-8.
  for (const int nf : {2, 8, 30, 64}) {
    std::vector<double> fields(static_cast<std::size_t>(nf), 0.0);
    fields[0] = 1.0 - kTiny;
    fields[1] = kTiny;
    std::vector<double> nf_sums(1, 0.0);
    std::vector<double> nf_out(1, 0.0);

    alouette::detail::BulkLawPod nf_law{};
    nf_law.kind = alouette::BulkEnergyKind::MultiPhaseBarrier;
    nf_law.n_fields = nf;
    alouette::detail::ConstFieldPack nf_u{};
    nf_u.n_fields = nf;
    nf_u.n_cells = 1;
    for (int p = 0; p < nf; ++p) {
      nf_law.field_slots[p] = p;
      nf_u.ptrs[p] = &fields[static_cast<std::size_t>(p)];
    }
    nf_law.barrier = alouette::UniformMultiPhaseBarrier(kM, nf, kGamma);
    const std::vector<alouette::detail::BulkLawPod> nf_laws{nf_law};

    alouette::detail::evalBarrierSumSquaresPack<alouette::detail::HostExec>(
        nf_law, nf_u, nf_sums.data(), 1);
    alouette::detail::HostExec().fence();
    std::vector<const double*> nf_barrier_sums(1, nf_sums.data());

    alouette::detail::ReactionGroupPackPod nf_group{};
    nf_group.n_terms = 1;
    nf_group.terms[0].eval_kind =
        alouette::detail::LocalTermEvalKind::BulkDerivative;
    nf_group.terms[0].bulk_law_idx = 0;
    nf_group.terms[0].scale = 1.0;

    for (int target = 0; target < nf; ++target) {
      nf_group.terms[0].bulk_arg_idx = target;
      alouette::detail::evalDensityGroupPack<alouette::detail::HostExec>(
          nf_group, nf_laws, nf_u, nf_out.data(), 1, true,
          nf_barrier_sums.data(), true);
      const double direct = nf_law.barrier.derivFromPack(
          nf_u.ptrs, nf_law.field_slots, nf, 0, target);
      long double cross = 0.0L;
      for (int p = 0; p < nf; ++p) {
        if (p != target) {
          const long double ep =
              static_cast<long double>(fields[static_cast<std::size_t>(p)]);
          cross += ep * ep;
        }
      }
      const long double ei =
          static_cast<long double>(fields[static_cast<std::size_t>(target)]);
      const long double expected = static_cast<long double>(kM) *
          (ei * ei * ei - ei +
           2.0L * static_cast<long double>(kGamma) * ei * cross);
      requireClose(nf_out[0], static_cast<double>(expected), 1.0e-15,
                   "multi-field summed barrier derivative vs long double");
      requireClose(nf_out[0], direct, 1.0e-15,
                   "multi-field summed barrier derivative vs derivFromPack");
    }
  }
}

}  // namespace

/**
 * \brief Entry point for P4 `eq.ch_production` / `eq.ch_production_mpi`.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 on pass, 1 on failure.
 */
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  alouette::Runtime::init(argc, argv);
  int rc = 0;
  try {
    if (np == 1) {
      testKernelDerivativesAndIdentity();
      testBarrierSumPurePhaseRegression();
      testAcBarrierAndRefinement(MPI_COMM_SELF);
    } else {
      testAcBarrierAndRefinement(MPI_COMM_WORLD);
    }
    const MPI_Comm barrier_comm = np == 1 ? MPI_COMM_SELF : MPI_COMM_WORLD;
    for (const int num_phases : {1, 8, 9, 30, 64}) {
      if (num_phases <= alouette::kMaxEquationFields &&
          num_phases <= alouette::kMaxBulkLawFields) {
        testLargeBarrierAc(barrier_comm, num_phases);
      }
    }
    testClosedChParity(MPI_COMM_WORLD, 16, 12, 1, alouette::FftKind::R2C);
    testClosedChParity(MPI_COMM_WORLD, 16, 12, 1, alouette::FftKind::C2C);
    testClosedChParity(MPI_COMM_WORLD, 12, 12, 8, alouette::FftKind::R2C);
    testDrivenChProduction(MPI_COMM_WORLD, alouette::FftKind::R2C);
    testDrivenChProduction(MPI_COMM_WORLD, alouette::FftKind::C2C);
    if (rank == 0) {
      std::printf("PASS: eq.ch_production (np=%d)\n", np);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL [rank %d]: %s\n", rank, e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  MPI_Finalize();
  return rc;
}
