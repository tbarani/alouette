// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file sloth_tensor.cxx
 * \brief Installed-consumer checks for typed thermal and mechanics tensors.
 * \author Tommaso Barani
 */

#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/homogenization/TensorResult.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using alouette::Field;
using alouette::SpectralGrid;
using alouette::homogenization::SolveEvidence;
using alouette::homogenization::TensorKind;
using alouette::homogenization::mechanics::kSymComponents;

constexpr int kNx = 8;
constexpr int kNy = 8;
constexpr int kNz3d = 4;
constexpr int kMaxIter = 100;
constexpr double kEtaTol = 1e-12;
constexpr double kCompareTol = 2e-9;
constexpr double kTheta = 0.37;

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void requireClose(double actual, double expected, double tolerance,
                  const std::string& message) {
  const double scale = std::max(1.0, std::abs(expected));
  if (!std::isfinite(actual) ||
      std::abs(actual - expected) > tolerance * scale) {
    throw std::runtime_error(message + ": actual=" + std::to_string(actual) +
                             " expected=" + std::to_string(expected));
  }
}

template <typename Exception, typename Fn>
void requireThrows(Fn&& fn, const std::string& message) {
  bool caught = false;
  try {
    fn();
  } catch (const Exception&) {
    caught = true;
  }
  require(caught, message);
}

void* opaqueComm(MPI_Comm comm) {
  return reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
}

struct LocalShape {
  int nx;
  int ny;
  int nz;
};

LocalShape localShape(const SpectralGrid& grid, MPI_Comm comm) {
  auto backend = alouette::makeHeffteBackend(
      alouette::FftKind::R2C, grid.Nx, grid.Ny, grid.Nz, opaqueComm(comm));
  const auto low = backend->inboxLow();
  const auto high = backend->inboxHigh();
  return {high[0] - low[0] + 1, high[1] - low[1] + 1,
          high[2] - low[2] + 1};
}

void fillConstant(Field<double>& field, double value) {
  for (int k = 0; k < field.extent(2); ++k) {
    for (int j = 0; j < field.extent(1); ++j) {
      for (int i = 0; i < field.extent(0); ++i) {
        field.host(i, j, k) = value;
      }
    }
  }
}

std::array<double, 9> rotatedConductivity() {
  const double c = std::cos(kTheta);
  const double s = std::sin(kTheta);
  constexpr double kX = 2.0;
  constexpr double kY = 5.0;
  constexpr double kZ = 3.0;
  const double xx = kX * c * c + kY * s * s;
  const double yy = kX * s * s + kY * c * c;
  const double xy = (kY - kX) * c * s;
  return {xx, xy, 0.0, xy, yy, 0.0, 0.0, 0.0, kZ};
}

std::vector<Field<double>> conductivityFields(
    const LocalShape& shape, const std::array<double, 9>& tensor) {
  const std::array<double, 6> components{
      tensor[0], tensor[4], tensor[8], tensor[1], tensor[2], tensor[5]};
  std::vector<Field<double>> fields;
  fields.reserve(components.size());
  for (std::size_t component = 0; component < components.size(); ++component) {
    fields.emplace_back("kappa_" + std::to_string(component), shape.nx,
                        shape.ny, shape.nz);
    fillConstant(fields.back(), components[component]);
  }
  return fields;
}

void checkEvidence(const SolveEvidence& evidence, bool attempted,
                   const std::string& label) {
  require(evidence.attempted == attempted, label + ": attempted flag");
  if (!attempted) {
    require(!evidence.converged && evidence.iterations == 0 &&
                !std::isfinite(evidence.residual),
            label + ": unattempted evidence must be empty");
  }
}

void testThermal(MPI_Comm comm, int nz) {
  const SpectralGrid grid(kNx, kNy, nz, 1.0, 1.0, 1.0);
  const LocalShape shape = localShape(grid, comm);
  const auto expected = rotatedConductivity();
  const auto kappa = conductivityFields(shape, expected);
  const auto auto_reference = std::numeric_limits<double>::quiet_NaN();
  using alouette::homogenization::thermal::GreenOperatorKind;
  using alouette::homogenization::thermal::ThermalCell;

  ThermalCell cell(grid, opaqueComm(comm), kappa, GreenOperatorKind::WillotFD,
                   auto_reference, false);
  const auto result = cell.solveConductivityTensor(kMaxIter, kEtaTol);
  const int dimension = (nz == 1) ? 2 : 3;
  require(result.dimension == dimension, "thermal result dimensionality");
  require(result.converged && result.values.has_value(),
          "thermal tensor sweep must converge");
  require(result.kind == TensorKind::Secant, "thermal tensor kind");
  require(result.hasConsistentTangent(),
          "linear thermal tangent must be available");

  int iteration_sum = 0;
  double residual_max = 0.0;
  for (int column = 0; column < 3; ++column) {
    const bool active = column < dimension;
    checkEvidence(result.columns[static_cast<std::size_t>(column)], active,
                  "thermal column " + std::to_string(column));
    if (active) {
      const auto& evidence = result.columns[static_cast<std::size_t>(column)];
      require(evidence.converged && evidence.iterations > 0 &&
                  evidence.residual <= kEtaTol,
              "thermal column convergence evidence");
      iteration_sum += evidence.iterations;
      residual_max = std::max(residual_max, evidence.residual);
    }
  }
  require(result.iterations == iteration_sum, "thermal iteration sum");
  requireClose(result.residual, residual_max, 0.0, "thermal residual max");

  ThermalCell independent(grid, opaqueComm(comm), kappa,
                          GreenOperatorKind::WillotFD, auto_reference, false);
  for (int column = 0; column < dimension; ++column) {
    std::array<double, 3> load{0.0, 0.0, 0.0};
    load[static_cast<std::size_t>(column)] = 1.0;
    independent.setAppliedGradient(load);
    require(independent.solve(kMaxIter, kEtaTol),
            "independent thermal unit-load solve");
    const auto& evidence = result.columns[static_cast<std::size_t>(column)];
    require(independent.iterations() == evidence.iterations,
            "independent thermal iteration count");
    requireClose(independent.residual(), evidence.residual, 1e-14,
                 "independent thermal residual");
    for (int row = 0; row < dimension; ++row) {
      const std::string label = "thermal entry " + std::to_string(row) + "," +
                                std::to_string(column);
      requireClose(result(row, column), independent.meanCurrent(row),
                   kCompareTol, label + " independent column");
      requireClose(result(row, column),
                   expected[static_cast<std::size_t>(row * 3 + column)],
                   kCompareTol, label + " rotated reference");
      requireClose(independent.effective(row, column),
                   independent.meanCurrent(row), kCompareTol,
                   label + " legacy metric");
      requireClose(result.consistentTangent(row, column), result(row, column),
                   0.0, label + " linear tangent");
    }
  }
  require(std::abs(result(0, 1)) > 1e-3 && std::abs(result(1, 0)) > 1e-3,
          "rotated thermal off-diagonal entries must be exercised");
  if (dimension == 2) {
    requireThrows<std::out_of_range>(
        [&]() { (void)result(0, 2); }, "thermal 2D z column must be refused");
  }

  std::array<double, 3> base_load{0.2, -0.1, 0.0};
  std::array<double, 3> perturbation{0.03, 0.04, 0.0};
  if (dimension == 3) {
    base_load[2] = 0.05;
    perturbation[2] = -0.02;
  }
  independent.setMacroGradient(base_load, true);
  require(independent.solve(kMaxIter, kEtaTol), "thermal tangent base solve");
  std::array<double, 3> base_current{};
  for (int row = 0; row < dimension; ++row) {
    base_current[static_cast<std::size_t>(row)] = independent.meanCurrent(row);
  }
  std::array<double, 3> perturbed_load{};
  for (int axis = 0; axis < 3; ++axis) {
    perturbed_load[static_cast<std::size_t>(axis)] =
        base_load[static_cast<std::size_t>(axis)] +
        perturbation[static_cast<std::size_t>(axis)];
  }
  independent.setMacroGradient(perturbed_load, false);
  require(independent.solve(kMaxIter, kEtaTol),
          "thermal warm-start tangent perturbation");
  for (int row = 0; row < dimension; ++row) {
    double expected_delta = 0.0;
    for (int column = 0; column < dimension; ++column) {
      expected_delta +=
          result.consistentTangent(row, column) *
          perturbation[static_cast<std::size_t>(column)];
    }
    const double actual_delta =
        independent.meanCurrent(row) -
        base_current[static_cast<std::size_t>(row)];
    requireClose(actual_delta, expected_delta, kCompareTol,
                 "thermal consistent-tangent perturbation");
  }

  const auto failed = cell.solveConductivityTensor(0, kEtaTol);
  require(!failed.converged && !failed.values.has_value(),
          "failed thermal sweep must not publish a stale tensor");
  require(failed.iterations == 0 && !std::isfinite(failed.residual),
          "failed thermal aggregate evidence must be reset");
  checkEvidence(failed.columns[0], true, "failed thermal first column");
  require(!failed.columns[0].converged && failed.columns[0].iterations == 0 &&
              !std::isfinite(failed.columns[0].residual),
          "zero-budget thermal evidence must not reuse the prior solve");
  checkEvidence(failed.columns[1], false, "failed thermal second column");
  require(!failed.hasConsistentTangent(),
          "failed thermal result has no tangent");
  requireThrows<std::logic_error>(
      [&]() { (void)failed(0, 0); }, "failed thermal tensor access must throw");
}

using Vec6 = std::array<double, kSymComponents>;
using Mat6 = std::array<double, kSymComponents * kSymComponents>;
using Rot9 = std::array<double, 9>;

Vec6 rotateGlobalToMaterial(const Rot9& rotation, const Vec6& global) {
  const double a[3][3] = {{global[0], global[3], global[4]},
                          {global[3], global[1], global[5]},
                          {global[4], global[5], global[2]}};
  double temporary[3][3] = {};
  double material[3][3] = {};
  for (int p = 0; p < 3; ++p) {
    for (int j = 0; j < 3; ++j) {
      for (int q = 0; q < 3; ++q) {
        temporary[p][j] += rotation[static_cast<std::size_t>(p * 3 + q)] *
                           a[q][j];
      }
    }
  }
  for (int p = 0; p < 3; ++p) {
    for (int q = 0; q < 3; ++q) {
      for (int r = 0; r < 3; ++r) {
        material[p][q] += temporary[p][r] *
                          rotation[static_cast<std::size_t>(q * 3 + r)];
      }
    }
  }
  return {material[0][0], material[1][1], material[2][2],
          material[0][1], material[0][2], material[1][2]};
}

Vec6 rotateMaterialToGlobal(const Rot9& rotation, const Vec6& material) {
  const Rot9 transpose{rotation[0], rotation[3], rotation[6],
                       rotation[1], rotation[4], rotation[7],
                       rotation[2], rotation[5], rotation[8]};
  return rotateGlobalToMaterial(transpose, material);
}

Mat6 materialStiffness() {
  Mat6 stiffness{};
  const auto set = [&stiffness](int row, int column, double value) {
    stiffness[static_cast<std::size_t>(row * kSymComponents + column)] = value;
  };
  set(0, 0, 8.0);
  set(1, 1, 6.0);
  set(2, 2, 7.0);
  set(0, 1, 1.2);
  set(1, 0, 1.2);
  set(0, 2, 0.8);
  set(2, 0, 0.8);
  set(1, 2, 0.6);
  set(2, 1, 0.6);
  set(3, 3, 3.0);
  set(4, 4, 2.5);
  set(5, 5, 2.0);
  return stiffness;
}

Rot9 materialRotation() {
  const double c = std::cos(kTheta);
  const double s = std::sin(kTheta);
  return {c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0};
}

Mat6 expectedStiffness(const Mat6& material, const Rot9& rotation) {
  Mat6 expected{};
  for (int column = 0; column < kSymComponents; ++column) {
    Vec6 strain{};
    strain[static_cast<std::size_t>(column)] = 1.0;
    const Vec6 material_strain = rotateGlobalToMaterial(rotation, strain);
    Vec6 material_stress{};
    for (int row = 0; row < kSymComponents; ++row) {
      for (int k = 0; k < kSymComponents; ++k) {
        material_stress[static_cast<std::size_t>(row)] +=
            material[static_cast<std::size_t>(row * kSymComponents + k)] *
            material_strain[static_cast<std::size_t>(k)];
      }
    }
    const Vec6 global_stress = rotateMaterialToGlobal(rotation, material_stress);
    for (int row = 0; row < kSymComponents; ++row) {
      expected[static_cast<std::size_t>(row * kSymComponents + column)] =
          global_stress[static_cast<std::size_t>(row)];
    }
  }
  return expected;
}

class RotatedOrthotropicLaw final
    : public alouette::homogenization::mechanics::LocalLaw {
 public:
  RotatedOrthotropicLaw(const Mat6& material, const Rot9& rotation)
      : material_(material), rotation_(rotation) {}

  void stress(const std::vector<Field<double>>& strain,
              std::vector<Field<double>>& sigma) override {
    if (strain.size() != static_cast<std::size_t>(kSymComponents) ||
        sigma.size() != static_cast<std::size_t>(kSymComponents)) {
      throw std::invalid_argument("RotatedOrthotropicLaw: six components required");
    }
    const int nx = strain[0].extent(0);
    const int ny = strain[0].extent(1);
    const int nz = strain[0].extent(2);
    for (int component = 0; component < kSymComponents; ++component) {
      const auto index = static_cast<std::size_t>(component);
      if (strain[index].extent(0) != nx || strain[index].extent(1) != ny ||
          strain[index].extent(2) != nz || sigma[index].extent(0) != nx ||
          sigma[index].extent(1) != ny || sigma[index].extent(2) != nz) {
        throw std::invalid_argument("RotatedOrthotropicLaw: slab shape mismatch");
      }
    }
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          Vec6 global_strain{};
          for (int component = 0; component < kSymComponents; ++component) {
            const auto index = static_cast<std::size_t>(component);
            global_strain[index] = strain[index].host(i, j, k);
            if (!std::isfinite(global_strain[index])) {
              throw std::runtime_error(
                  "RotatedOrthotropicLaw: non-finite strain");
            }
          }
          const Vec6 material_strain =
              rotateGlobalToMaterial(rotation_, global_strain);
          Vec6 material_stress{};
          for (int row = 0; row < kSymComponents; ++row) {
            for (int column = 0; column < kSymComponents; ++column) {
              material_stress[static_cast<std::size_t>(row)] +=
                  material_[static_cast<std::size_t>(row * kSymComponents +
                                                     column)] *
                  material_strain[static_cast<std::size_t>(column)];
            }
          }
          const Vec6 global_stress =
              rotateMaterialToGlobal(rotation_, material_stress);
          for (int component = 0; component < kSymComponents; ++component) {
            sigma[static_cast<std::size_t>(component)].host(i, j, k) =
                global_stress[static_cast<std::size_t>(component)];
          }
        }
      }
    }
  }

 private:
  Mat6 material_;
  Rot9 rotation_;
};

std::vector<int> mechanicsLoads(int dimension) {
  if (dimension == 2) {
    return {0, 1, 3, 4, 5};
  }
  return {0, 1, 2, 3, 4, 5};
}

void testMechanics(MPI_Comm comm, int nz) {
  const SpectralGrid grid(kNx, kNy, nz, 1.0, 1.0, 1.0);
  const Mat6 material = materialStiffness();
  const Rot9 rotation = materialRotation();
  const Mat6 expected = expectedStiffness(material, rotation);
  RotatedOrthotropicLaw law(material, rotation);
  using alouette::homogenization::mechanics::GreenOperatorKind;
  using alouette::homogenization::mechanics::MechanicsCell;

  MechanicsCell cell(grid, opaqueComm(comm), law, GreenOperatorKind::WillotHEX1,
                     2.0, 1.5, false);
  const auto result = cell.solveStiffnessTensor(kMaxIter, kEtaTol);
  const int dimension = (nz == 1) ? 2 : 3;
  const auto loads = mechanicsLoads(dimension);
  require(result.dimension == dimension, "mechanics result dimensionality");
  require(result.converged && result.values.has_value(),
          "mechanics tensor sweep must converge");
  require(result.kind == TensorKind::Secant, "mechanics result is a secant");
  require(!result.hasConsistentTangent(),
          "unit-load mechanics secant is not a consistent tangent");
  requireThrows<std::logic_error>(
      [&]() { (void)result.consistentTangent(0, 0); },
      "unsupported mechanics tangent must be explicit");

  int iteration_sum = 0;
  double residual_max = 0.0;
  bool off_diagonal = false;
  for (int column = 0; column < kSymComponents; ++column) {
    const bool active = result.hasColumn(column);
    checkEvidence(result.columns[static_cast<std::size_t>(column)], active,
                  "mechanics column " + std::to_string(column));
    if (!active) {
      continue;
    }
    const auto& evidence = result.columns[static_cast<std::size_t>(column)];
    require(evidence.converged && evidence.iterations > 0 &&
                evidence.residual <= kEtaTol,
            "mechanics column convergence evidence");
    iteration_sum += evidence.iterations;
    residual_max = std::max(residual_max, evidence.residual);
    for (int row = 0; row < kSymComponents; ++row) {
      if (row != column &&
          std::abs(expected[static_cast<std::size_t>(row * kSymComponents +
                                                    column)]) > 1e-3) {
        off_diagonal = true;
      }
    }
  }
  require(off_diagonal, "rotated mechanics off-diagonal entries must be exercised");
  require(result.iterations == iteration_sum, "mechanics iteration sum");
  requireClose(result.residual, residual_max, 0.0, "mechanics residual max");

  MechanicsCell independent(grid, opaqueComm(comm), law,
                            GreenOperatorKind::WillotHEX1, 2.0, 1.5, false);
  for (const int column : loads) {
    Vec6 load{};
    load[static_cast<std::size_t>(column)] = 1.0;
    independent.setAppliedStrain(load);
    require(independent.solve(kMaxIter, kEtaTol),
            "independent mechanics unit-load solve");
    const auto& evidence = result.columns[static_cast<std::size_t>(column)];
    require(independent.iterations() == evidence.iterations,
            "independent mechanics iteration count");
    requireClose(independent.residual(), evidence.residual, 1e-14,
                 "independent mechanics residual");
    for (int row = 0; row < kSymComponents; ++row) {
      const std::string label = "mechanics entry " + std::to_string(row) + "," +
                                std::to_string(column);
      requireClose(result(row, column), independent.meanStress(row),
                   kCompareTol, label + " independent column");
      requireClose(result(row, column),
                   expected[static_cast<std::size_t>(row * kSymComponents +
                                                    column)],
                   kCompareTol, label + " rotated reference");
      requireClose(independent.meanStress(row), result(row, column),
                   kCompareTol, label + " legacy metric");
    }
  }

  if (dimension == 2) {
    require(!result.hasColumn(2), "mechanics 2D zz column must be absent");
    requireThrows<std::out_of_range>(
        [&]() { (void)result(0, 2); }, "mechanics 2D zz column must be refused");
    for (int row = 0; row < kSymComponents; ++row) {
      require((*result.values)[static_cast<std::size_t>(row * kSymComponents + 2)] ==
                  0.0,
              "mechanics unused raw zz column must be zero");
    }
  }

  const auto failed = cell.solveStiffnessTensor(0, kEtaTol);
  require(!failed.converged && !failed.values.has_value(),
          "failed mechanics sweep must not publish a stale tensor");
  require(failed.iterations == 0 && !std::isfinite(failed.residual),
          "failed mechanics aggregate evidence must be reset");
  checkEvidence(failed.columns[0], true, "failed mechanics first column");
  require(!failed.columns[0].converged && failed.columns[0].iterations == 0 &&
              !std::isfinite(failed.columns[0].residual),
          "zero-budget mechanics evidence must not reuse the prior solve");
  checkEvidence(failed.columns[1], false, "failed mechanics second column");
  requireThrows<std::logic_error>(
      [&]() { (void)failed(0, 0); }, "failed mechanics tensor access must throw");
}

void runAll(MPI_Comm comm) {
  testThermal(comm, 1);
  testMechanics(comm, 1);
  testThermal(comm, kNz3d);
  testMechanics(comm, kNz3d);
}

}  // namespace

/**
 * \brief Entry point for the installed typed-tensor consumer.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return Zero on success, one on failure.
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
    require(alouette::Runtime::usable(), "Runtime::usable() after init");
    runAll(MPI_COMM_SELF);
    if (np == 2) {
      runAll(MPI_COMM_WORLD);
    }
    if (rank == 0) {
      std::printf("PASS: embedding.tensor (np=%d, 2D then 3D, self%s)\n", np,
                  np == 2 ? "+world" : "");
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL [rank %d]: %s\n", rank, error.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  MPI_Finalize();
  return rc;
}
