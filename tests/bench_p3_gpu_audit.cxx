// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file bench_p3_gpu_audit.cxx
 * \brief P3 single-GPU Host/Device parity, transfer accounting, capacity, and lifecycle probe.
 * \author Tommaso Barani
 */

#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"
#include "alouette/homogenization/thermal/ThermalCell.h"
#include "alouette/io/Output.h"
#include "alouette/models/FissionGas.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"
#include "free_energy_grain_growth.h"

#include <Kokkos_Core.hpp>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
constexpr double kTwoPi = 2.0 * std::numbers::pi;
constexpr double kDt = 0.01;
constexpr double kSpacing = 0.1;

/// Specification for one phase-field parity and transfer audit workload.
struct PfSpec {
  const char* id;
  const char* model_key;
  int nx;
  int ny;
  int nz;
  int steps;
};

/// Specification for one homogenization parity and transfer audit workload.
struct HomSpec {
  const char* id;
  const char* kind;
  int edge;
  bool volume;
};

/// Transfer delta between two `alouette::fieldTransfers()` snapshots.
struct TransferDelta {
  std::size_t h2d_calls{0};
  std::size_t h2d_bytes{0};
  std::size_t d2h_calls{0};
  std::size_t d2h_bytes{0};
  std::size_t d2d_calls{0};
  std::size_t d2d_bytes{0};
};

/// Compute the delta `after - before` across explicit `Field` transfer counters.
TransferDelta diffTransfers(const alouette::FieldTransfers& before,
                            const alouette::FieldTransfers& after) {
  return {
      after.host_to_device_calls - before.host_to_device_calls,
      after.host_to_device_bytes - before.host_to_device_bytes,
      after.device_to_host_calls - before.device_to_host_calls,
      after.device_to_host_bytes - before.device_to_host_bytes,
      after.device_to_device_calls - before.device_to_device_calls,
      after.device_to_device_bytes - before.device_to_device_bytes,
  };
}

/**
 * \brief Format a `TransferDelta` and fenced duration as a JSON object string.
 * \param ms    Elapsed wall time in milliseconds.
 * \param delta Explicit `Field` transfer counter delta.
 * \return JSON object fragment.
 */
std::string formatPhaseJson(double ms, const TransferDelta& delta) {
  std::ostringstream os;
  os << std::setprecision(9)
     << "{\"ms\":" << ms
     << ",\"h2d_calls\":" << delta.h2d_calls
     << ",\"h2d_bytes\":" << delta.h2d_bytes
     << ",\"d2h_calls\":" << delta.d2h_calls
     << ",\"d2h_bytes\":" << delta.d2h_bytes
     << ",\"d2d_calls\":" << delta.d2d_calls
     << ",\"d2d_bytes\":" << delta.d2d_bytes << "}";
  return os.str();
}

/**
 * \brief Escape a string for safe JSON output.
 * \param s Input string.
 * \return Escaped JSON content (without surrounding quotes).
 */
std::string escapeJson(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default: out.push_back(c); break;
    }
  }
  return out;
}

/**
 * \brief Read a kilobyte-valued entry from a Linux `/proc` status file.
 * \param path       File path (e.g. `/proc/self/status`).
 * \param key_prefix Key prefix including colon (e.g. `"VmRSS:"`).
 * \return Value in bytes, or 0 if unavailable.
 */
std::uint64_t readProcBytes(const char* path, const std::string& key_prefix) {
  std::ifstream in(path);
  if (!in) {
    return 0;
  }
  std::string line;
  while (std::getline(in, line)) {
    if (line.compare(0, key_prefix.size(), key_prefix) == 0) {
      std::istringstream iss(line.substr(key_prefix.size()));
      std::uint64_t kb = 0;
      if (iss >> kb) {
        return kb * 1024ULL;
      }
    }
  }
  return 0;
}

/**
 * \brief Build the pinned 3-phase FissionGas parameter set matching P2 tests.
 * \return Configured `FissionGasParams`.
 */
alouette::FissionGasParams makeFgParams() {
  alouette::FissionGasParams p;
  p.phases = 3;
  p.barrier_coeff = 1.0;
  p.kappa = 1.0;
  p.interaction = {0.0, 0.922, 0.922, 0.922, 0.0, 1.5, 0.922, 1.5, 0.0};
  p.mobility = 1.0;
  p.stabilization = 0.0;
  p.atomic_volume = 1.0;
  p.gas = {1.0, 4.0, 0.0, 0.5};
  p.vacancy = {1.0, 4.0, 0.0, 0.5};
  p.diffusivity_gas = 1.0;
  p.diffusivity_vacancy = 1.0;
  p.reference_diffusivity_gas = 1.0;
  p.reference_diffusivity_vacancy = 1.0;
  p.production_gas = 0.0;
  p.production_vacancy = 0.0;
  return p;
}

/**
 * \brief Create the requested phase-field model instance.
 * \param key Model key (`ch`, `ac`, or `fg`).
 * \return Owned model pointer.
 */
std::unique_ptr<alouette::Model> makeModel(const std::string& key) {
  if (key == "ch") {
    return std::make_unique<alouette::generated::FreeEnergy_double_well_ch>();
  }
  if (key == "ac") {
    return std::make_unique<alouette::generated::FreeEnergy_grain_growth>();
  }
  if (key == "fg") {
    return std::make_unique<alouette::FissionGas>(makeFgParams());
  }
  throw std::invalid_argument("unknown model key: " + key);
}

/**
 * \brief Fill a Host staging field with the deterministic P3 initial condition.
 * \param out       Host field to fill.
 * \param grid      Global spectral grid.
 * \param model_key Model key (`ch`, `ac`, or `fg`).
 * \param slot      Field slot index.
 * \param x0        Local x offset.
 * \param y0        Local y offset.
 * \param z0        Local z offset.
 */
void fillHostIc(alouette::Field<double>& out, const alouette::SpectralGrid& grid,
                const std::string& model_key, int slot, int x0, int y0, int z0) {
  const int nx = out.extent(0);
  const int ny = out.extent(1);
  const int nz = out.extent(2);
  for (int k = 0; k < nz; ++k) {
    const double z = kTwoPi * (z0 + k) / grid.Nz;
    for (int j = 0; j < ny; ++j) {
      const double y = kTwoPi * (y0 + j) / grid.Ny;
      for (int i = 0; i < nx; ++i) {
        const double x = kTwoPi * (x0 + i) / grid.Nx;
        double v = 0.0;
        if (model_key == "ch") {
          v = 0.05 * std::cos(x) * std::sin(y + z) +
              0.02 * std::sin(2.0 * x - y);
        } else if (model_key == "ac") {
          v = (slot == 0 ? 0.8 : 0.1) +
              0.15 * std::cos(x + 0.5 * slot) * std::sin(y - 0.3 * slot + z);
        } else {
          switch (slot) {
            case 0: v = 0.30 + 0.10 * std::cos(x) * std::sin(y) + 0.03 * std::cos(z); break;
            case 1: v = 0.40 + 0.08 * std::cos(y) + 0.04 * std::sin(2.0 * x); break;
            case 2: v = 0.35 + 0.06 * std::sin(x + y) + 0.03 * std::sin(z); break;
            case 3: v = 0.20 + 0.05 * std::cos(x) * std::cos(y) * std::cos(z); break;
            default: v = 0.25 + 0.05 * std::sin(y + z); break;
          }
        }
        out.host(i, j, k) = v;
      }
    }
  }
}

/**
 * \brief Write raw little-endian double payload of a Host field to disk.
 * \param path Destination file path.
 * \param f    Host-resident field.
 */
void writeRawField(const fs::path& path, const alouette::Field<double>& f) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    throw std::runtime_error("cannot open for write: " + path.string());
  }
  const std::streamsize bytes =
      static_cast<std::streamsize>(f.size() * sizeof(double));
  out.write(reinterpret_cast<const char*>(f.hostData()), bytes);
  if (!out) {
    throw std::runtime_error("short write: " + path.string());
  }
}

/**
 * \brief Read raw double payload into a vector, checking exact byte count.
 * \param path  Source file path.
 * \param count Expected element count.
 * \return Vector of doubles read from `path`.
 */
std::vector<double> readRawField(const fs::path& path, std::size_t count) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    throw std::runtime_error("cannot open anchor field: " + path.string());
  }
  const std::streamoff nbytes = in.tellg();
  const std::size_t want = count * sizeof(double);
  if (nbytes < 0 || static_cast<std::size_t>(nbytes) != want) {
    throw std::runtime_error("anchor field size mismatch: " + path.string());
  }
  in.seekg(0);
  std::vector<double> data(count);
  in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(want));
  if (!in) {
    throw std::runtime_error("short read: " + path.string());
  }
  return data;
}

/**
 * \brief Compute integral of a Host field using cell volume `dV`.
 * \param f  Host-resident field.
 * \param dv Cell measure (`dx * dy * dz`).
 * \return Sum of `f` times `dv`.
 */
double fieldIntegralHost(const alouette::Field<double>& f, double dv) {
  const double* d = f.hostData();
  double s = 0.0;
  for (std::size_t i = 0; i < f.size(); ++i) {
    s += d[i];
  }
  return s * dv;
}

/**
 * \brief Compute worst `L_inf` absolute difference between two buffers.
 * \param a First buffer.
 * \param b Second buffer.
 * \return Maximum `|a[i] - b[i]|`.
 */
double maxAbsDiff(const double* a, const double* b, std::size_t n) {
  double worst = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    worst = std::max(worst, std::abs(a[i] - b[i]));
  }
  return worst;
}

/**
 * \brief Write a small key/value scalar anchor file for one workload.
 * \param path   Destination path.
 * \param values Ordered list of `(key, value)` pairs.
 */
void writeScalars(const fs::path& path,
                  const std::vector<std::pair<std::string, double>>& values) {
  std::ofstream out(path, std::ios::trunc);
  if (!out) {
    throw std::runtime_error("cannot open scalar anchor: " + path.string());
  }
  for (const auto& [k, v] : values) {
    out << k << " " << std::hexfloat << v << "\n";
  }
}

/**
 * \brief Read a scalar anchor file written by `writeScalars`.
 * \param path Source path.
 * \return Ordered list of `(key, value)` pairs.
 */
std::vector<std::pair<std::string, double>> readScalars(const fs::path& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("cannot open scalar anchor: " + path.string());
  }
  std::vector<std::pair<std::string, double>> out;
  std::string key;
  std::string tok;
  while (in >> key >> tok) {
    char* end = nullptr;
    const double val = std::strtod(tok.c_str(), &end);
    if (end == tok.c_str() || *end != '\0') {
      throw std::runtime_error("invalid scalar token in " + path.string());
    }
    out.emplace_back(std::move(key), val);
  }
  return out;
}

/**
 * \brief Look up a scalar value by key from a parsed anchor vector.
 * \param rows Parsed scalar pairs.
 * \param key  Key name.
 * \return Matching value.
 */
double findScalar(const std::vector<std::pair<std::string, double>>& rows,
                  const std::string& key) {
  for (const auto& [k, v] : rows) {
    if (k == key) {
      return v;
    }
  }
  throw std::runtime_error("missing scalar key: " + key);
}

/**
 * \brief Return the pinned list of P3 phase-field parity/transfer workloads.
 * \return Vector of `PfSpec`.
 */
std::vector<PfSpec> pfWorkloads() {
  return {
      {"ch_256x256", "ch", 256, 256, 1, 20},
      {"ch_512x512", "ch", 512, 512, 1, 10},
      {"ch_128x128x128", "ch", 128, 128, 128, 5},
      {"ac_256x256", "ac", 256, 256, 1, 20},
      {"fg_128x128", "fg", 128, 128, 1, 10},
      {"fg_64x64x64", "fg", 64, 64, 64, 5},
  };
}

/**
 * \brief Return the pinned list of P3 homogenization parity/transfer workloads.
 * \return Vector of `HomSpec`.
 */
std::vector<HomSpec> homWorkloads() {
  return {
      {"thermal_128x128", "thermal", 128, false},
      {"thermal_64x64x64", "thermal", 64, true},
      {"mechanics_128x128", "mechanics", 128, false},
      {"mechanics_64x64x64", "mechanics", 64, true},
  };
}

/**
 * \brief Measure a fenced wall-time and transfer window around `fn`.
 * \param fn Callable to execute inside the fenced window.
 * \return Pair of `(elapsed_ms, transfer_delta)`.
 */
template <class Fn>
std::pair<double, TransferDelta> measurePhase(Fn&& fn) {
  Kokkos::fence();
  const auto tr_before = alouette::fieldTransfers();
  const double t0 = MPI_Wtime();
  fn();
  Kokkos::fence();
  const double ms = (MPI_Wtime() - t0) * 1000.0;
  const auto tr_after = alouette::fieldTransfers();
  return {ms, diffTransfers(tr_before, tr_after)};
}

/**
 * \brief Write Host reference anchors for all P3 phase-field and homogenization cases.
 * \param dir Anchor output directory.
 * \return 0 on success.
 */
int runWriteAnchor(const fs::path& dir) {
  fs::create_directories(dir);
  for (const auto& spec : pfWorkloads()) {
    const double lx = spec.nx * kSpacing;
    const double ly = spec.ny * kSpacing;
    const double lz = spec.nz > 1 ? spec.nz * kSpacing : 1.0;
    const alouette::SpectralGrid grid(spec.nx, spec.ny, spec.nz, lx, ly, lz);
    const double dv = grid.dx * grid.dy * (grid.Nz > 1 ? grid.dz : 1.0);
    auto model = makeModel(spec.model_key);
    alouette::StabilizedSemiImplicit solver(
        grid, *model, kDt, nullptr, alouette::FftKind::R2C,
        alouette::ExecutionKind::Host);
    for (int a = 0; a < solver.nFields(); ++a) {
      fillHostIc(solver.field(a), grid, spec.model_key, a,
                 solver.localX0(), solver.localY0(), solver.localZ0());
    }
    const double init_mass0 = fieldIntegralHost(solver.field(0), dv);
    const double init_energy = solver.lyapunov();
    // 1 warmup + spec.steps timed steps matches Device verify sequence exactly.
    for (int n = 0; n < 1 + spec.steps; ++n) {
      solver.step();
    }
    const double final_energy = solver.lyapunov();
    const double final_mass0 = fieldIntegralHost(solver.field(0), dv);
    const fs::path sub = dir / spec.id;
    fs::create_directories(sub);
    std::vector<std::pair<std::string, double>> scalars{
        {"n_fields", static_cast<double>(solver.nFields())},
        {"init_energy", init_energy},
        {"final_energy", final_energy},
        {"init_mass0", init_mass0},
        {"final_mass0", final_mass0},
    };
    if (std::strcmp(spec.model_key, "fg") == 0) {
      scalars.emplace_back("final_mass_f3", fieldIntegralHost(solver.field(3), dv));
      scalars.emplace_back("final_mass_f4", fieldIntegralHost(solver.field(4), dv));
    }
    writeScalars(sub / "scalars.txt", scalars);
    for (int a = 0; a < solver.nFields(); ++a) {
      writeRawField(sub / ("f" + std::to_string(a) + ".bin"), solver.field(a));
    }
    std::printf("{\"type\":\"anchor_written\",\"id\":\"%s\",\"n_fields\":%d,\"final_energy\":%.17g,\"final_mass0\":%.17g}\n",
                spec.id, solver.nFields(), final_energy, final_mass0);
  }

  constexpr std::array<double, 4> kThermCond{1.0, 4.0, 10.0, 100.0};
  constexpr std::array<double, 4> kMechMu{1.0, 2.0, 5.0, 10.0};
  constexpr std::array<double, 4> kMechLam{1.5, 2.0, 7.5, 12.0};
  constexpr double kTol = 1e-10;
  constexpr int kMaxIter = 2000;

  for (const auto& spec : homWorkloads()) {
    const int e = spec.edge;
    const int nz = spec.volume ? e : 1;
    const int axis = spec.volume ? 2 : 1;
    const alouette::SpectralGrid grid(e, e, nz, static_cast<double>(e),
                                      static_cast<double>(e),
                                      spec.volume ? static_cast<double>(e) : 1.0);
    const fs::path sub = dir / spec.id;
    fs::create_directories(sub);
    if (std::strcmp(spec.kind, "thermal") == 0) {
      alouette::Field<double> lam("lam", e, e, nz);
      for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < e; ++j) {
          const int plane = spec.volume ? k : j;
          const double v = kThermCond[static_cast<std::size_t>(plane) * 4 /
                                      static_cast<std::size_t>(e)];
          for (int i = 0; i < e; ++i) {
            lam.host(i, j, k) = v;
          }
        }
      }
      alouette::homogenization::thermal::ThermalCell cell(
          grid, alouette::Runtime::mpiComm(), lam,
          alouette::homogenization::thermal::GreenOperatorKind::WillotFD,
          alouette::homogenization::thermal::FaceRule::HarmonicMean,
          std::numeric_limits<double>::quiet_NaN(), true,
          alouette::FftKind::R2C, alouette::ExecutionKind::Host);
      std::array<double, 3> load{};
      load[static_cast<std::size_t>(axis)] = 1.0;
      cell.setAppliedGradient(load);
      if (!cell.solve(kMaxIter, kTol)) {
        throw std::runtime_error(std::string("host thermal failed to converge: ") + spec.id);
      }
      const double eff = cell.effective(axis, axis);
      writeScalars(sub / "scalars.txt", {
          {"iterations", static_cast<double>(cell.iterations())},
          {"residual", cell.residual()},
          {"effective_axis", eff},
      });
      for (int d = 0; d < (spec.volume ? 3 : 2); ++d) {
        writeRawField(sub / ("g" + std::to_string(d) + ".bin"), cell.gradient(d));
      }
      std::printf("{\"type\":\"anchor_written\",\"id\":\"%s\",\"iterations\":%d,\"effective_axis\":%.17g}\n",
                  spec.id, cell.iterations(), eff);
    } else {
      alouette::Field<double> lam("lam", e, e, nz);
      alouette::Field<double> mu("mu", e, e, nz);
      for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < e; ++j) {
          const int plane = spec.volume ? k : j;
          const std::size_t idx =
              static_cast<std::size_t>(plane) * 4 / static_cast<std::size_t>(e);
          for (int i = 0; i < e; ++i) {
            lam.host(i, j, k) = kMechLam[idx];
            mu.host(i, j, k) = kMechMu[idx];
          }
        }
      }
      alouette::homogenization::mechanics::MechanicsCell cell(
          grid, alouette::Runtime::mpiComm(), lam, mu,
          alouette::homogenization::mechanics::GreenOperatorKind::WillotHEX1,
          alouette::homogenization::mechanics::kAutoMidpoint,
          alouette::homogenization::mechanics::kAutoMidpoint,
          true, alouette::FftKind::R2C, alouette::ExecutionKind::Host);
      std::array<double, alouette::homogenization::mechanics::kSymComponents> load{};
      load[static_cast<std::size_t>(axis)] = 1.0;
      cell.setAppliedStrain(load);
      const double inv_e = kTwoPi / static_cast<double>(e);
      for (int a = 0; a < alouette::homogenization::mechanics::kSymComponents; ++a) {
        alouette::Field<double>& eps = cell.strain(a);
        const double base = load[static_cast<std::size_t>(a)];
        const double phase = static_cast<double>(a) * 0.37;
        for (int k = 0; k < nz; ++k) {
          const double ck = spec.volume ? std::cos(inv_e * k) : 1.0;
          for (int j = 0; j < e; ++j) {
            const double cjk = std::cos(inv_e * j) * ck;
            for (int i = 0; i < e; ++i) {
              eps.host(i, j, k) = base + 1e-2 * std::sin(inv_e * i + phase) * cjk;
            }
          }
        }
      }
      if (!cell.solve(kMaxIter, kTol)) {
        throw std::runtime_error(std::string("host mechanics failed to converge: ") + spec.id);
      }
      const double c_norm = cell.meanStress(axis);
      writeScalars(sub / "scalars.txt", {
          {"iterations", static_cast<double>(cell.iterations())},
          {"residual", cell.residual()},
          {"c_normal", c_norm},
      });
      for (int a = 0; a < alouette::homogenization::mechanics::kSymComponents; ++a) {
        writeRawField(sub / ("e" + std::to_string(a) + ".bin"), cell.strain(a));
      }
      std::printf("{\"type\":\"anchor_written\",\"id\":\"%s\",\"iterations\":%d,\"c_normal\":%.17g}\n",
                  spec.id, cell.iterations(), c_norm);
    }
  }
  return 0;
}

/**
 * \brief Verify Device execution, full-field parity, and explicit transfer accounting.
 * \param anchor_dir Directory written by `--write-anchor` on the Host build.
 * \param scratch_dir Temporary directory for checkpoint and VTI output probes.
 * \return 0 on success.
 */
int runVerifyDevice(const fs::path& anchor_dir, const fs::path& scratch_dir) {
  if (!alouette::deviceExecutionCompiled()) {
    throw std::runtime_error("--verify-device requires ALOUETTE_WITH_GPU=ON");
  }
  fs::create_directories(scratch_dir);
  for (const auto& spec : pfWorkloads()) {
    const fs::path sub = anchor_dir / spec.id;
    const auto scalars = readScalars(sub / "scalars.txt");
    const double host_energy = findScalar(scalars, "final_energy");
    const double host_mass0 = findScalar(scalars, "final_mass0");
    const double lx = spec.nx * kSpacing;
    const double ly = spec.ny * kSpacing;
    const double lz = spec.nz > 1 ? spec.nz * kSpacing : 1.0;
    const alouette::SpectralGrid grid(spec.nx, spec.ny, spec.nz, lx, ly, lz);
    const double dv = grid.dx * grid.dy * (grid.Nz > 1 ? grid.dz : 1.0);
    auto model = makeModel(spec.model_key);

    std::unique_ptr<alouette::StabilizedSemiImplicit> solver;
    const auto init_m = measurePhase([&] {
      solver = std::make_unique<alouette::StabilizedSemiImplicit>(
          grid, *model, kDt, nullptr, alouette::FftKind::R2C,
          alouette::ExecutionKind::Device);
      for (int a = 0; a < solver->nFields(); ++a) {
        alouette::Field<double> host_ic("ic", spec.nx, spec.ny, spec.nz);
        fillHostIc(host_ic, grid, spec.model_key, a,
                   solver->localX0(), solver->localY0(), solver->localZ0());
        solver->field(a).copyFrom(host_ic);
      }
    });

    const auto warm_m = measurePhase([&] { solver->step(); });
    const auto steps_m = measurePhase([&] {
      for (int n = 0; n < spec.steps; ++n) {
        solver->step();
      }
    });
    if (steps_m.second.h2d_calls != 0 || steps_m.second.d2h_calls != 0) {
      throw std::runtime_error(std::string("non-zero H2D/D2H during warmed Device steps on ") +
                               spec.id);
    }

    double dev_energy = 0.0;
    double dev_mass0 = 0.0;
    const auto diag_m = measurePhase([&] {
      dev_energy = solver->lyapunov();
      alouette::Field<double> tmp("mass_stage", spec.nx, spec.ny, spec.nz);
      tmp.copyFrom(solver->field(0));
      dev_mass0 = fieldIntegralHost(tmp, dv);
    });

    const fs::path ck_path = scratch_dir / (std::string(spec.id) + ".h5");
    const auto ck_m = measurePhase([&] { solver->saveCheckpoint(ck_path.string()); });

    const fs::path vti_dir = scratch_dir / (std::string(spec.id) + "_vti");
    fs::create_directories(vti_dir);
    const auto vti_m = measurePhase([&] {
      alouette::OutputSeries series(vti_dir.string(), spec.id,
                                    alouette::outputGrid(solver->grid()), nullptr);
      for (int a = 0; a < solver->nFields(); ++a) {
        series.add("f" + std::to_string(a), solver->field(a));
      }
      series.write(solver->time());
    });

    const auto mem = alouette::fieldStorageBytes();
    const auto wl = solver->workloadReport();

    double worst_linf = 0.0;
    double max_rel_mass_extra = 0.0;
    for (int a = 0; a < solver->nFields(); ++a) {
      alouette::Field<double> host_back("back", spec.nx, spec.ny, spec.nz);
      host_back.copyFrom(solver->field(a));
      const auto ref = readRawField(sub / ("f" + std::to_string(a) + ".bin"),
                                    host_back.size());
      worst_linf = std::max(worst_linf,
                            maxAbsDiff(host_back.hostData(), ref.data(), ref.size()));
      if (std::strcmp(spec.model_key, "fg") == 0 && (a == 3 || a == 4)) {
        const double ref_m = findScalar(scalars, a == 3 ? "final_mass_f3" : "final_mass_f4");
        const double dev_m = fieldIntegralHost(host_back, dv);
        const double scale = std::max(std::abs(ref_m), 1e-30);
        max_rel_mass_extra = std::max(max_rel_mass_extra, std::abs(dev_m - ref_m) / scale);
      }
    }

    const double energy_scale = std::max(std::abs(host_energy), 1e-30);
    const double rel_energy_diff = std::abs(dev_energy - host_energy) / energy_scale;
    const double mass0_scale = std::max(std::abs(host_mass0), 1.0);
    const double rel_mass0_diff = std::abs(dev_mass0 - host_mass0) / mass0_scale;
    const double init_mass0 = findScalar(scalars, "init_mass0");
    const double mass0_drift_dev = std::abs(dev_mass0 - init_mass0) / mass0_scale;

    const double total_cells =
        static_cast<double>(spec.nx) * static_cast<double>(spec.ny) *
        static_cast<double>(spec.nz);
    const double step_ms = steps_m.first / static_cast<double>(spec.steps);
    const double mcells_s = (total_cells / 1e6) / (step_ms / 1000.0);

    std::printf("{\"type\":\"pf_audit\",\"id\":\"%s\",\"model\":\"%s\","
                "\"grid\":[%d,%d,%d],\"n_fields\":%d,\"steps\":%d,"
                "\"step_ms\":%.9f,\"mcells_per_s\":%.6f,"
                "\"worst_linf\":%.6e,\"host_energy\":%.17g,\"dev_energy\":%.17g,"
                "\"rel_energy_diff\":%.6e,\"rel_mass0_diff\":%.6e,"
                "\"mass0_drift_dev\":%.6e,\"rel_mass_extra_diff\":%.6e,"
                "\"field_dev_bytes\":%zu,\"field_host_bytes\":%zu,"
                "\"field_stage_bytes\":%zu,\"fft_ws_bytes\":%zu,"
                "\"phases\":{\"init_upload\":%s,\"warmup_step\":%s,"
                "\"warmed_steps\":%s,\"diagnostics\":%s,"
                "\"checkpoint_save\":%s,\"vti_output\":%s}}\n",
                spec.id, spec.model_key, spec.nx, spec.ny, spec.nz,
                solver->nFields(), spec.steps, step_ms, mcells_s,
                worst_linf, host_energy, dev_energy, rel_energy_diff,
                rel_mass0_diff, mass0_drift_dev, max_rel_mass_extra,
                mem.device, mem.host, mem.staging, wl.cuda_fft_workspace_bytes,
                formatPhaseJson(init_m.first, init_m.second).c_str(),
                formatPhaseJson(warm_m.first, warm_m.second).c_str(),
                formatPhaseJson(steps_m.first, steps_m.second).c_str(),
                formatPhaseJson(diag_m.first, diag_m.second).c_str(),
                formatPhaseJson(ck_m.first, ck_m.second).c_str(),
                formatPhaseJson(vti_m.first, vti_m.second).c_str());

    // Remove temporary output files so scratch stays small.
    std::error_code ec;
    fs::remove(ck_path, ec);
    fs::remove_all(vti_dir, ec);
  }

  constexpr std::array<double, 4> kThermCond{1.0, 4.0, 10.0, 100.0};
  constexpr std::array<double, 4> kMechMu{1.0, 2.0, 5.0, 10.0};
  constexpr std::array<double, 4> kMechLam{1.5, 2.0, 7.5, 12.0};
  constexpr double kTol = 1e-10;
  constexpr int kMaxIter = 2000;

  for (const auto& spec : homWorkloads()) {
    const fs::path sub = anchor_dir / spec.id;
    const auto scalars = readScalars(sub / "scalars.txt");
    const int e = spec.edge;
    const int nz = spec.volume ? e : 1;
    const int axis = spec.volume ? 2 : 1;
    const alouette::SpectralGrid grid(e, e, nz, static_cast<double>(e),
                                      static_cast<double>(e),
                                      spec.volume ? static_cast<double>(e) : 1.0);
    if (std::strcmp(spec.kind, "thermal") == 0) {
      const int host_iters = static_cast<int>(findScalar(scalars, "iterations"));
      const double host_eff = findScalar(scalars, "effective_axis");
      alouette::Field<double> lam_dev("lam_dev", e, e, nz, alouette::FieldResidency::Device);
      std::unique_ptr<alouette::homogenization::thermal::ThermalCell> cell;
      const auto init_m = measurePhase([&] {
        alouette::Field<double> lam("lam", e, e, nz);
        for (int k = 0; k < nz; ++k) {
          for (int j = 0; j < e; ++j) {
            const int plane = spec.volume ? k : j;
            const double v = kThermCond[static_cast<std::size_t>(plane) * 4 /
                                        static_cast<std::size_t>(e)];
            for (int i = 0; i < e; ++i) {
              lam.host(i, j, k) = v;
            }
          }
        }
        lam_dev.copyFrom(lam);
        cell = std::make_unique<alouette::homogenization::thermal::ThermalCell>(
            grid, alouette::Runtime::mpiComm(), lam_dev,
            alouette::homogenization::thermal::GreenOperatorKind::WillotFD,
            alouette::homogenization::thermal::FaceRule::HarmonicMean,
            std::numeric_limits<double>::quiet_NaN(), true,
            alouette::FftKind::R2C, alouette::ExecutionKind::Device);
      });
      std::array<double, 3> load{};
      load[static_cast<std::size_t>(axis)] = 1.0;
      cell->setAppliedGradient(load);
      const auto warm_m = measurePhase([&] {
        if (!cell->solve(kMaxIter, kTol)) {
          throw std::runtime_error(std::string("device thermal warmup failed: ") + spec.id);
        }
      });
      cell->setAppliedGradient(load);
      const auto solve_m = measurePhase([&] {
        if (!cell->solve(kMaxIter, kTol)) {
          throw std::runtime_error(std::string("device thermal solve failed: ") + spec.id);
        }
      });
      if (solve_m.second.h2d_calls != 0 || solve_m.second.d2h_calls != 0) {
        throw std::runtime_error(std::string("non-zero H2D/D2H during warmed thermal solve: ") +
                                 spec.id);
      }
      const double dev_eff = cell->effective(axis, axis);
      const double rel_eff = std::abs(dev_eff - host_eff) / std::max(std::abs(host_eff), 1e-30);
      double worst_linf = 0.0;
      for (int d = 0; d < (spec.volume ? 3 : 2); ++d) {
        alouette::Field<double> back("back", e, e, nz);
        back.copyFrom(cell->gradient(d));
        const auto ref = readRawField(sub / ("g" + std::to_string(d) + ".bin"), back.size());
        worst_linf = std::max(worst_linf, maxAbsDiff(back.hostData(), ref.data(), ref.size()));
      }
      const auto mem = alouette::fieldStorageBytes();
      std::printf("{\"type\":\"hom_audit\",\"id\":\"%s\",\"kind\":\"thermal\","
                  "\"grid\":[%d,%d,%d],\"host_iters\":%d,\"dev_iters\":%d,"
                  "\"residual\":%.6e,\"host_eff\":%.17g,\"dev_eff\":%.17g,"
                  "\"rel_eff_diff\":%.6e,\"worst_linf\":%.6e,"
                  "\"field_dev_bytes\":%zu,\"field_host_bytes\":%zu,\"field_stage_bytes\":%zu,"
                  "\"phases\":{\"init_upload\":%s,\"warmup_solve\":%s,\"warmed_solve\":%s}}\n",
                  spec.id, e, e, nz, host_iters, cell->iterations(),
                  cell->residual(), host_eff, dev_eff, rel_eff, worst_linf,
                  mem.device, mem.host, mem.staging,
                  formatPhaseJson(init_m.first, init_m.second).c_str(),
                  formatPhaseJson(warm_m.first, warm_m.second).c_str(),
                  formatPhaseJson(solve_m.first, solve_m.second).c_str());
    } else {
      const int host_iters = static_cast<int>(findScalar(scalars, "iterations"));
      const double host_eff = findScalar(scalars, "c_normal");
      alouette::Field<double> lam_dev("lam_dev", e, e, nz, alouette::FieldResidency::Device);
      alouette::Field<double> mu_dev("mu_dev", e, e, nz, alouette::FieldResidency::Device);
      std::unique_ptr<alouette::homogenization::mechanics::MechanicsCell> cell;
      const auto init_m = measurePhase([&] {
        alouette::Field<double> lam("lam", e, e, nz);
        alouette::Field<double> mu("mu", e, e, nz);
        for (int k = 0; k < nz; ++k) {
          for (int j = 0; j < e; ++j) {
            const int plane = spec.volume ? k : j;
            const std::size_t idx =
                static_cast<std::size_t>(plane) * 4 / static_cast<std::size_t>(e);
            for (int i = 0; i < e; ++i) {
              lam.host(i, j, k) = kMechLam[idx];
              mu.host(i, j, k) = kMechMu[idx];
            }
          }
        }
        lam_dev.copyFrom(lam);
        mu_dev.copyFrom(mu);
        cell = std::make_unique<alouette::homogenization::mechanics::MechanicsCell>(
            grid, alouette::Runtime::mpiComm(), lam_dev, mu_dev,
            alouette::homogenization::mechanics::GreenOperatorKind::WillotHEX1,
            alouette::homogenization::mechanics::kAutoMidpoint,
            alouette::homogenization::mechanics::kAutoMidpoint,
            true, alouette::FftKind::R2C, alouette::ExecutionKind::Device);
      });
      std::array<double, alouette::homogenization::mechanics::kSymComponents> load{};
      load[static_cast<std::size_t>(axis)] = 1.0;
      const double inv_e = kTwoPi / static_cast<double>(e);
      std::vector<alouette::Field<double>> init_eps;
      for (int a = 0; a < alouette::homogenization::mechanics::kSymComponents; ++a) {
        alouette::Field<double> eps("eps_ic", e, e, nz);
        const double base = load[static_cast<std::size_t>(a)];
        const double phase = static_cast<double>(a) * 0.37;
        for (int k = 0; k < nz; ++k) {
          const double ck = spec.volume ? std::cos(inv_e * k) : 1.0;
          for (int j = 0; j < e; ++j) {
            const double cjk = std::cos(inv_e * j) * ck;
            for (int i = 0; i < e; ++i) {
              eps.host(i, j, k) = base + 1e-2 * std::sin(inv_e * i + phase) * cjk;
            }
          }
        }
        init_eps.push_back(std::move(eps));
      }
      auto resetPerturbed = [&] {
        cell->setAppliedStrain(load);
        for (int a = 0; a < alouette::homogenization::mechanics::kSymComponents; ++a) {
          cell->strain(a).copyFrom(init_eps[static_cast<std::size_t>(a)]);
        }
      };
      resetPerturbed();
      const auto warm_m = measurePhase([&] {
        if (!cell->solve(kMaxIter, kTol)) {
          throw std::runtime_error(std::string("device mechanics warmup failed: ") + spec.id);
        }
      });
      resetPerturbed();
      const auto solve_m = measurePhase([&] {
        if (!cell->solve(kMaxIter, kTol)) {
          throw std::runtime_error(std::string("device mechanics solve failed: ") + spec.id);
        }
      });
      if (solve_m.second.h2d_calls != 0 || solve_m.second.d2h_calls != 0) {
        throw std::runtime_error(std::string("non-zero H2D/D2H during warmed mechanics solve: ") +
                                 spec.id);
      }
      const double dev_eff = cell->meanStress(axis);
      const double rel_eff = std::abs(dev_eff - host_eff) / std::max(std::abs(host_eff), 1e-30);
      double worst_linf = 0.0;
      for (int a = 0; a < alouette::homogenization::mechanics::kSymComponents; ++a) {
        alouette::Field<double> back("back", e, e, nz);
        back.copyFrom(cell->strain(a));
        const auto ref = readRawField(sub / ("e" + std::to_string(a) + ".bin"), back.size());
        worst_linf = std::max(worst_linf, maxAbsDiff(back.hostData(), ref.data(), ref.size()));
      }
      const auto mem = alouette::fieldStorageBytes();
      std::printf("{\"type\":\"hom_audit\",\"id\":\"%s\",\"kind\":\"mechanics\","
                  "\"grid\":[%d,%d,%d],\"host_iters\":%d,\"dev_iters\":%d,"
                  "\"residual\":%.6e,\"host_eff\":%.17g,\"dev_eff\":%.17g,"
                  "\"rel_eff_diff\":%.6e,\"worst_linf\":%.6e,"
                  "\"field_dev_bytes\":%zu,\"field_host_bytes\":%zu,\"field_stage_bytes\":%zu,"
                  "\"phases\":{\"init_upload\":%s,\"warmup_solve\":%s,\"warmed_solve\":%s}}\n",
                  spec.id, e, e, nz, host_iters, cell->iterations(),
                  cell->residual(), host_eff, dev_eff, rel_eff, worst_linf,
                  mem.device, mem.host, mem.staging,
                  formatPhaseJson(init_m.first, init_m.second).c_str(),
                  formatPhaseJson(warm_m.first, warm_m.second).c_str(),
                  formatPhaseJson(solve_m.first, solve_m.second).c_str());
    }
  }
  return 0;
}

/**
 * \brief Probe Device allocation and resident stepping for a single grid size.
 * \param model_key Model key (`ch`, `ac`, or `fg`).
 * \param nx        Global x extent.
 * \param ny        Global y extent.
 * \param nz        Global z extent.
 * \return 0 on success, 2 on clean capacity/allocation refusal.
 */
int runCapacityProbe(const std::string& model_key, int nx, int ny, int nz) {
  if (!alouette::deviceExecutionCompiled()) {
    throw std::runtime_error("--capacity-probe requires ALOUETTE_WITH_GPU=ON");
  }
  try {
    const double lx = nx * kSpacing;
    const double ly = ny * kSpacing;
    const double lz = nz > 1 ? nz * kSpacing : 1.0;
    const alouette::SpectralGrid grid(nx, ny, nz, lx, ly, lz);
    auto model = makeModel(model_key);
    alouette::StabilizedSemiImplicit solver(
        grid, *model, kDt, nullptr, alouette::FftKind::R2C,
        alouette::ExecutionKind::Device);
    for (int a = 0; a < solver.nFields(); ++a) {
      alouette::Field<double> host_ic("cap_ic", nx, ny, nz);
      fillHostIc(host_ic, grid, model_key, a,
                 solver.localX0(), solver.localY0(), solver.localZ0());
      solver.field(a).copyFrom(host_ic);
    }
    const auto warm_m = measurePhase([&] { solver.step(); });
    const auto steps_m = measurePhase([&] {
      for (int n = 0; n < 3; ++n) {
        solver.step();
      }
    });
    const auto mem = alouette::fieldStorageBytes();
    const auto wl = solver.workloadReport();
    const double total_cells =
        static_cast<double>(nx) * static_cast<double>(ny) * static_cast<double>(nz);
    const double step_ms = steps_m.first / 3.0;
    const double mcells_s = (total_cells / 1e6) / (step_ms / 1000.0);
    std::printf("{\"type\":\"capacity_probe\",\"status\":\"ok\",\"model\":\"%s\","
                "\"grid\":[%d,%d,%d],\"n_fields\":%d,"
                "\"field_dev_bytes\":%zu,\"field_host_bytes\":%zu,"
                "\"field_stage_bytes\":%zu,\"fft_ws_bytes\":%zu,"
                "\"warmup_ms\":%.6f,\"step_ms\":%.6f,\"mcells_per_s\":%.6f,"
                "\"h2d_warmed\":%zu,\"d2h_warmed\":%zu}\n",
                model_key.c_str(), nx, ny, nz, solver.nFields(),
                mem.device, mem.host, mem.staging, wl.cuda_fft_workspace_bytes,
                warm_m.first, step_ms, mcells_s,
                steps_m.second.h2d_calls, steps_m.second.d2h_calls);
    std::fflush(stdout);
    return (steps_m.second.h2d_calls == 0 && steps_m.second.d2h_calls == 0) ? 0 : 1;
  } catch (const std::exception& err) {
    std::printf("{\"type\":\"capacity_probe\",\"status\":\"capacity_limited_runtime\","
                "\"model\":\"%s\",\"grid\":[%d,%d,%d],\"reason\":\"%s\"}\n",
                model_key.c_str(), nx, ny, nz, escapeJson(err.what()).c_str());
    std::fflush(stdout);
    return 2;
  }
}

/**
 * \brief Check memory release and RSS stability across repeated Device create/solve/destroy cycles.
 * \return 0 on success.
 */
int runLifecycleCheck() {
  if (!alouette::deviceExecutionCompiled()) {
    throw std::runtime_error("--lifecycle-check requires ALOUETTE_WITH_GPU=ON");
  }
  auto printSample = [](const char* kind, int cycle,
                        const alouette::FieldStorageBytes& live_in,
                        const alouette::FieldStorageBytes& live_after) {
    const std::uint64_t rss = readProcBytes("/proc/self/status", "VmRSS:");
    const std::uint64_t hwm = readProcBytes("/proc/self/status", "VmHWM:");
    std::printf("{\"type\":\"lifecycle\",\"kind\":\"%s\",\"cycle\":%d,"
                "\"in_dev\":%zu,\"in_host\":%zu,\"in_stage\":%zu,"
                "\"after_dev\":%zu,\"after_host\":%zu,\"after_stage\":%zu,"
                "\"vm_rss_bytes\":%llu,\"vm_hwm_bytes\":%llu}\n",
                kind, cycle, live_in.device, live_in.host, live_in.staging,
                live_after.device, live_after.host, live_after.staging,
                static_cast<unsigned long long>(rss),
                static_cast<unsigned long long>(hwm));
    std::fflush(stdout);
  };

  auto model = makeModel("ch");
  const alouette::SpectralGrid pf_grid(256, 256, 1, 25.6, 25.6, 1.0);
  for (int c = 1; c <= 25; ++c) {
    alouette::FieldStorageBytes live_in{};
    {
      alouette::StabilizedSemiImplicit solver(
          pf_grid, *model, kDt, nullptr, alouette::FftKind::R2C,
          alouette::ExecutionKind::Device);
      alouette::Field<double> ic("lc_ic", 256, 256, 1);
      fillHostIc(ic, pf_grid, "ch", 0, 0, 0, 0);
      solver.field(0).copyFrom(ic);
      for (int s = 0; s < 5; ++s) {
        solver.step();
      }
      Kokkos::fence();
      live_in = alouette::fieldStorageBytes();
    }
    Kokkos::fence();
    const auto live_after = alouette::fieldStorageBytes();
    if (live_after.device != 0 || live_after.host != 0 || live_after.staging != 0) {
      throw std::runtime_error("non-zero fieldStorageBytes after StabilizedSemiImplicit destroy");
    }
    if (c == 1 || c == 5 || c == 10 || c == 15 || c == 25) {
      printSample("phase_field_ch_256x256", c, live_in, live_after);
    }
  }

  const alouette::SpectralGrid h_grid(128, 128, 1, 128.0, 128.0, 1.0);
  constexpr std::array<double, 4> kThermCond{1.0, 4.0, 10.0, 100.0};
  for (int c = 1; c <= 15; ++c) {
    alouette::FieldStorageBytes live_in{};
    {
      alouette::Field<double> lam("lam", 128, 128, 1);
      for (int j = 0; j < 128; ++j) {
        const double v = kThermCond[static_cast<std::size_t>(j) * 4 / 128];
        for (int i = 0; i < 128; ++i) {
          lam.host(i, j, 0) = v;
        }
      }
      alouette::Field<double> lam_dev("lam_dev", 128, 128, 1, alouette::FieldResidency::Device);
      lam_dev.copyFrom(lam);
      alouette::homogenization::thermal::ThermalCell cell(
          h_grid, alouette::Runtime::mpiComm(), lam_dev,
          alouette::homogenization::thermal::GreenOperatorKind::WillotFD,
          alouette::homogenization::thermal::FaceRule::HarmonicMean,
          std::numeric_limits<double>::quiet_NaN(), true,
          alouette::FftKind::R2C, alouette::ExecutionKind::Device);
      cell.setAppliedGradient({0.0, 1.0, 0.0});
      if (!cell.solve(2000, 1e-10)) {
        throw std::runtime_error("lifecycle thermal solve failed");
      }
      Kokkos::fence();
      live_in = alouette::fieldStorageBytes();
    }
    Kokkos::fence();
    const auto live_after = alouette::fieldStorageBytes();
    if (live_after.device != 0 || live_after.host != 0 || live_after.staging != 0) {
      throw std::runtime_error("non-zero fieldStorageBytes after ThermalCell destroy");
    }
    if (c == 1 || c == 5 || c == 10 || c == 15) {
      printSample("thermal_128x128", c, live_in, live_after);
    }
  }

  constexpr std::array<double, 4> kMechMu{1.0, 2.0, 5.0, 10.0};
  constexpr std::array<double, 4> kMechLam{1.5, 2.0, 7.5, 12.0};
  for (int c = 1; c <= 15; ++c) {
    alouette::FieldStorageBytes live_in{};
    {
      alouette::Field<double> lam("lam", 128, 128, 1);
      alouette::Field<double> mu("mu", 128, 128, 1);
      for (int j = 0; j < 128; ++j) {
        const std::size_t idx = static_cast<std::size_t>(j) * 4 / 128;
        for (int i = 0; i < 128; ++i) {
          lam.host(i, j, 0) = kMechLam[idx];
          mu.host(i, j, 0) = kMechMu[idx];
        }
      }
      alouette::Field<double> lam_dev("lam_dev", 128, 128, 1, alouette::FieldResidency::Device);
      alouette::Field<double> mu_dev("mu_dev", 128, 128, 1, alouette::FieldResidency::Device);
      lam_dev.copyFrom(lam);
      mu_dev.copyFrom(mu);
      alouette::homogenization::mechanics::MechanicsCell cell(
          h_grid, alouette::Runtime::mpiComm(), lam_dev, mu_dev,
          alouette::homogenization::mechanics::GreenOperatorKind::WillotHEX1,
          alouette::homogenization::mechanics::kAutoMidpoint,
          alouette::homogenization::mechanics::kAutoMidpoint,
          true, alouette::FftKind::R2C, alouette::ExecutionKind::Device);
      cell.setAppliedStrain({0.0, 1.0, 0.0, 0.0, 0.0, 0.0});
      if (!cell.solve(2000, 1e-10)) {
        throw std::runtime_error("lifecycle mechanics solve failed");
      }
      Kokkos::fence();
      live_in = alouette::fieldStorageBytes();
    }
    Kokkos::fence();
    const auto live_after = alouette::fieldStorageBytes();
    if (live_after.device != 0 || live_after.host != 0 || live_after.staging != 0) {
      throw std::runtime_error("non-zero fieldStorageBytes after MechanicsCell destroy");
    }
    if (c == 1 || c == 5 || c == 10 || c == 15) {
      printSample("mechanics_128x128", c, live_in, live_after);
    }
  }
  return 0;
}

}  // namespace

/**
 * \brief Entry point for the P3 GPU qualification audit utility.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 on success, 2 on clean capacity limit, 1 on error.
 */
int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: %s --write-anchor <dir>\n"
                 "       %s --verify-device <anchor-dir> <scratch-dir>\n"
                 "       %s --capacity-probe <ch|ac|fg> <nx> <ny> <nz>\n"
                 "       %s --lifecycle-check\n",
                 argv[0], argv[0], argv[0], argv[0]);
    return 1;
  }
  alouette::Runtime::init(argc, argv);
  int rc = 0;
  try {
    const std::string mode = argv[1];
    if (mode == "--write-anchor" && argc == 3) {
      rc = runWriteAnchor(argv[2]);
    } else if (mode == "--verify-device" && argc == 4) {
      rc = runVerifyDevice(argv[2], argv[3]);
    } else if (mode == "--capacity-probe" && argc == 6) {
      rc = runCapacityProbe(argv[2], std::atoi(argv[3]),
                            std::atoi(argv[4]), std::atoi(argv[5]));
    } else if (mode == "--lifecycle-check" && argc == 2) {
      rc = runLifecycleCheck();
    } else {
      throw std::invalid_argument("invalid CLI mode or argument count");
    }
  } catch (const std::exception& err) {
    std::fprintf(stderr, "bench_p3_gpu_audit failed: %s\n", err.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
