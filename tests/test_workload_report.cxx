// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_workload_report.cxx
 * \brief Source-derived workload accounting and the predicted-vs-measured RSS gate.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"
#include "alouette/models/ThermalPhaseField.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "alouette/time/WorkloadReport.h"
#include "free_energy_registry.h"

#include <nlohmann/json.hpp>

#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
  std::printf("  %-62s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

void check_size(std::size_t got, std::size_t want, const char* what) {
  const bool ok = got == want;
  std::printf("  %-62s %s", what, ok ? "ok" : "FAIL");
  if (!ok) {
    std::printf(" (got %zu, want %zu)", got, want);
  }
  std::printf("\n");
  if (!ok) {
    ++failures;
  }
}

std::size_t status_kb(const char* key) {
  std::ifstream in("/proc/self/status");
  std::string line;
  const std::size_t key_len = std::strlen(key);
  while (std::getline(in, line)) {
    if (line.rfind(key, 0) == 0) {
      std::istringstream values(line.substr(key_len));
      std::size_t value = 0;
      values >> value;
      return value;
    }
  }
  return 0;
}

struct ProbeResult {
  std::size_t total_bytes = 0;
  std::size_t local_real_cells = 0;
  std::size_t local_spectral_modes = 0;
  std::size_t hwm_kb = 0;
  std::size_t rss_kb = 0;
};

bool read_probe(const std::string& path, ProbeResult& result) {
  std::ifstream in(path);
  if (!in) {
    return false;
  }
  in >> result.total_bytes >> result.local_real_cells >>
      result.local_spectral_modes >> result.hwm_kb >> result.rss_kb;
  return static_cast<bool>(in);
}

// The worker is a fresh process: its VmHWM is the peak since MPI/Kokkos
// initialisation, so the DIFFERENCE between two sizes cancels the fixed
// baseline and isolates the grid-dependent allocation. That difference is what
// the driver compares against the report's predicted difference.
int worker(int argc, char** argv) {
  if (argc != 5) {
    std::fprintf(stderr, "usage: %s worker <nx> <ny> <outfile>\n", argv[0]);
    return 2;
  }
  const int nx = std::atoi(argv[2]);
  const int ny = std::atoi(argv[3]);
  const std::string out_path = argv[4];
  alouette::Runtime::init(argc, argv);
  int rc = 0;
  try {
    auto model = alouette::generated::make_model("spinodal_ch");
    alouette::SpectralGrid grid(nx, ny, 2.0 * 3.141592653589793,
                                2.0 * 3.141592653589793);
    alouette::StabilizedSemiImplicit solver(grid, *model, 0.01);
    const alouette::SolverWorkload report = solver.workload_report();
    std::ofstream out(out_path);
    out << report.total_bytes() << " " << report.local_real_cells << " "
        << report.local_spectral_modes << " " << status_kb("VmHWM:") << " "
        << status_kb("VmRSS:") << "\n";
    if (!out) {
      std::fprintf(stderr, "cannot write %s\n", out_path.c_str());
      rc = 1;
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "worker failed: %s\n", error.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}

bool run_worker(const std::string& self, int nx, int ny,
                const std::string& out_path) {
  const std::string command = "OMP_NUM_THREADS=1 OMP_PROC_BIND=false " + self +
                              " worker " + std::to_string(nx) + " " +
                              std::to_string(ny) + " " + out_path + " 2>&1";
  const int status = std::system(command.c_str());
  if (status != 0) {
    std::printf("  worker command failed (status %d): %s\n", status,
                command.c_str());
  }
  return status == 0;
}

// Runs BEFORE Runtime::init in the driver: the workers are fresh execs, so the
// driver never forks an initialised MPI process.
void measured_leg(const std::string& self) {
  std::printf("Predicted vs measured peak RSS\n");
  const std::string small_path = "workload_probe_128.txt";
  const std::string big_path = "workload_probe_256.txt";
  const bool workers_ok = run_worker(self, 128, 128, small_path) &&
                          run_worker(self, 256, 256, big_path);
  ProbeResult small;
  ProbeResult big;
  const bool readable =
      workers_ok && read_probe(small_path, small) && read_probe(big_path, big);
  std::remove(small_path.c_str());
  std::remove(big_path.c_str());
  if (!readable) {
    check(false, "the measured-RSS workers ran and wrote their probes");
    return;
  }
  if (small.hwm_kb == 0 || big.hwm_kb == 0) {
    std::printf("  %-62s SKIPPED (/proc/self/status unavailable)\n",
                "predicted vs measured peak RSS");
    return;
  }
  check(big.total_bytes > small.total_bytes,
        "the predicted solver footprint grows with the grid");
  check(big.hwm_kb > small.hwm_kb,
        "the measured peak RSS grows with the grid");
  const double predicted_delta =
      static_cast<double>(big.total_bytes - small.total_bytes);
  const double measured_delta =
      static_cast<double>(big.hwm_kb - small.hwm_kb) * 1024.0;
  constexpr double kEnvelope = 4.0;
  constexpr double kSlack = 16.0 * 1024.0 * 1024.0;
  std::printf("  measured/predicted delta = %.3f "
              "(predicted %.3f MiB, measured %.3f MiB)\n",
              measured_delta / predicted_delta,
              predicted_delta / (1024.0 * 1024.0),
              measured_delta / (1024.0 * 1024.0));
  check(measured_delta >= predicted_delta,
        "measured RSS delta is at least the predicted buffer delta");
  check(measured_delta <= predicted_delta * kEnvelope + kSlack,
        "measured RSS delta stays inside the documented envelope");
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init in the worker mode.
 * \param argv Forwarded to alouette::Runtime::init in the worker mode.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "worker") == 0) {
    return worker(argc, argv);
  }

  measured_leg(argv[0]);

  alouette::Runtime::init(argc, argv);
  std::printf("Solver workload report\n");

  // ---- spinodal CH, 2D, r2c: the minimal four-transform path ---------------
  {
    auto model = alouette::generated::make_model("spinodal_ch");
    alouette::SpectralGrid grid(64, 64, 2.0 * 3.141592653589793,
                                2.0 * 3.141592653589793);
    alouette::StabilizedSemiImplicit solver(grid, *model, 0.01);
    const alouette::SolverWorkload report = solver.workload_report();
    const std::size_t real = 64 * 64;
    const std::size_t spectral = (64 / 2 + 1) * 64;
    check(report.scheme == "stabilized_semi_implicit",
          "scheme is the stabilized semi-implicit scheme");
    check_size(static_cast<std::size_t>(report.n_fields), 1, "one field");
    check(!report.needs_gradients, "no derivative slabs are allocated");
    check_size(static_cast<std::size_t>(report.derivative_dim), 2,
               "2D derivative dimension is 2");
    check_size(static_cast<std::size_t>(report.flux_fields), 0,
               "no flux field");
    check_size(report.global_cells, real, "global cell count");
    check_size(report.local_real_cells, real, "np=1 real cells are the grid");
    check_size(report.local_spectral_modes, spectral,
               "r2c stores Nx/2+1 modes per line");
    check_size(report.state_real_bytes, 4 * real * sizeof(double),
               "four real state buffers per field");
    check_size(report.state_spectral_bytes,
               4 * spectral * sizeof(std::complex<double>),
               "four complex spectral buffers per field");
    check_size(report.shared_spectral_bytes,
               2 * spectral * sizeof(std::complex<double>),
               "two shared complex scratch fields");
    check_size(report.derivative_bytes, 0, "no derivative bytes");
    check_size(report.flux_bytes, 0, "no flux bytes");
    check_size(report.scheme_history_bytes, 0,
               "the stabilized scheme has no history");
    check_size(report.total_bytes(),
               report.state_real_bytes + report.state_spectral_bytes +
                   report.shared_spectral_bytes,
               "total is the sum of the byte categories");
    check_size(report.transforms_per_advance(), 4,
               "four transforms per advance without derivatives or flux");
    check_size(report.transforms_per_step(), 4,
               "one substep and no corrector: four transforms per step");

    // c2c stores the full spectrum, so the spectral byte categories double.
    alouette::StabilizedSemiImplicit full(
        grid, *model, 0.01, nullptr, alouette::FftKind::C2C);
    const alouette::SolverWorkload c2c = full.workload_report();
    check_size(c2c.local_spectral_modes, real, "c2c stores the full spectrum");
    check_size(c2c.state_spectral_bytes,
               4 * real * sizeof(std::complex<double>),
               "c2c spectral state is twice the r2c size");
    check_size(c2c.total_bytes(),
               c2c.state_real_bytes + c2c.state_spectral_bytes +
                   c2c.shared_spectral_bytes,
               "c2c total is the sum of the byte categories");

    // The report is deterministic text and JSON.
    const std::string text_a = alouette::format_workload_report(report);
    const std::string text_b = alouette::format_workload_report(report);
    check(text_a == text_b, "the text report is byte-identical on repeat");
    check(text_a.find("alouette solver workload report") != std::string::npos,
          "the text report names itself");
    check(text_a.find("excluded") != std::string::npos,
          "the text report names the excluded costs");
    const std::string json_a = alouette::workload_report_json(report);
    const std::string json_b = alouette::workload_report_json(report);
    check(json_a == json_b, "the JSON report is byte-identical on repeat");
    const nlohmann::json parsed = nlohmann::json::parse(json_a);
    check(parsed.at("schema") == "alouette-solver-workload",
          "the JSON schema is named");
    check(parsed.at("bytes").at("total") == report.total_bytes(),
          "the JSON total matches the struct");
  }

  // ---- thermal phase field, 2D: derivatives plus one flux field -----------
  {
    alouette::ThermalPhaseField model;
    alouette::SpectralGrid grid(64, 64, 1.0, 1.0);
    alouette::StabilizedSemiImplicit solver(grid, model, 0.01);
    const alouette::SolverWorkload report = solver.workload_report();
    const std::size_t real = 64 * 64;
    check_size(static_cast<std::size_t>(report.n_fields), 2, "two fields");
    check(report.needs_gradients, "the model declares gradients");
    check_size(static_cast<std::size_t>(report.flux_fields), 1,
               "one field declares a flux");
    check_size(report.derivative_bytes, (2 * 2 + 2) * real * sizeof(double),
               "gradients and the Laplacian are allocated for every field");
    check_size(report.flux_bytes, (1 * 2) * real * sizeof(double),
               "flux allocates dim slabs per opting field");
    check_size(report.transforms_per_advance(), 4 * 2 + 2 * (2 + 1) + 1 * 2,
               "derivatives add (dim+1) inverses and the flux adds dim forwards");
  }

  // ---- thermal phase field, 3D: the derivative dimension is 3 -------------
  {
    alouette::ThermalPhaseField model;
    alouette::SpectralGrid grid(16, 16, 4, 1.0, 1.0, 1.0);
    alouette::StabilizedSemiImplicit solver(grid, model, 0.01);
    const alouette::SolverWorkload report = solver.workload_report();
    const std::size_t real = 16 * 16 * 4;
    const std::size_t spectral = (16 / 2 + 1) * 16 * 4;
    check_size(static_cast<std::size_t>(report.derivative_dim), 3,
               "3D derivative dimension is 3");
    check_size(report.local_real_cells, real, "3D local real cells");
    check_size(report.local_spectral_modes, spectral, "3D r2c spectral modes");
    check_size(report.derivative_bytes, (2 * 3 + 2) * real * sizeof(double),
               "3D gradients and Laplacian bytes");
    check_size(report.flux_bytes, (1 * 3) * real * sizeof(double),
               "3D flux bytes");
    check_size(report.transforms_per_advance(), 4 * 2 + 2 * (3 + 1) + 1 * 3,
               "3D derivative and flux transform counts");
  }

  // ---- ABM: the history is scheme-owned spectral storage ------------------
  {
    auto model = alouette::generated::make_model("spinodal_ch");
    alouette::SpectralGrid grid(64, 64, 2.0 * 3.141592653589793,
                                2.0 * 3.141592653589793);
    alouette::AdamsBashforthMoulton solver(grid, *model, 0.01);
    const alouette::SolverWorkload report = solver.workload_report();
    const std::size_t spectral = (64 / 2 + 1) * 64;
    check(report.scheme == "adams_bashforth_moulton", "the ABM scheme is named");
    check_size(report.scheme_history_bytes,
               (alouette::AdamsBashforthMoulton::kMaxOrder - 1 + 1) * spectral *
                   sizeof(std::complex<double>),
               "history is (kMaxOrder-1) Nhat slots plus one u^n copy");
    check_size(report.total_bytes(),
               report.state_real_bytes + report.state_spectral_bytes +
                   report.shared_spectral_bytes + report.scheme_history_bytes,
               "ABM total includes the scheme history");
    check_size(report.transforms_per_step(), 4,
               "ABM predictor-only is one advance per step");
    solver.set_corrector_steps(2);
    const alouette::SolverWorkload corrected = solver.workload_report();
    check_size(corrected.transforms_per_step(), 4 * (1 + 2),
               "each corrector iteration repeats the advance");
    solver.set_substeps(3);
    const alouette::SolverWorkload substepped = solver.workload_report();
    check_size(substepped.transforms_per_step(), 4 * 3 * (1 + 2),
               "substeps multiply the per-step transform count");
  }

  alouette::Runtime::finalize();
  if (failures != 0) {
    std::printf("FAIL: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf("PASS: workload report and predicted/measured memory\n");
  return 0;
}
