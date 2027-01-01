// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_run_cli.cxx
 * \brief End-to-end verification of `alouette run`, `--list-physics`, and `--describe`.
 * \author Tommaso Barani
 */

#include <nlohmann/json.hpp>

#include <fcntl.h>
#include <spawn.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

/// \cond INTERNAL
extern char** environ;
/// \endcond

namespace {

namespace fs = std::filesystem;

struct ProcessResult {
  int exit_code = -1;
  std::string stdout_text;
  std::string stderr_text;
};

struct TempDirGuard {
  fs::path path;

  explicit TempDirGuard(fs::path p) : path(std::move(p)) {
    fs::create_directories(path);
  }

  ~TempDirGuard() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }

  TempDirGuard(const TempDirGuard&) = delete;
  TempDirGuard& operator=(const TempDirGuard&) = delete;
};

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_run_cli: " + message);
  }
}

std::string drainFd(int fd) {
  std::string out;
  char buf[4096];
  for (;;) {
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n > 0) {
      out.append(buf, static_cast<std::size_t>(n));
    } else if (n == 0) {
      break;
    } else if (errno == EINTR) {
      continue;
    } else {
      break;
    }
  }
  ::close(fd);
  return out;
}

ProcessResult runCli(const std::string& exe,
                      const std::vector<std::string>& args) {
  int stdout_pipe[2]{-1, -1};
  int stderr_pipe[2]{-1, -1};
  require(::pipe(stdout_pipe) == 0, "pipe(stdout) failed");
  require(::pipe(stderr_pipe) == 0, "pipe(stderr) failed");

  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_adddup2(&actions, stdout_pipe[1], STDOUT_FILENO);
  posix_spawn_file_actions_adddup2(&actions, stderr_pipe[1], STDERR_FILENO);
  posix_spawn_file_actions_addclose(&actions, stdout_pipe[0]);
  posix_spawn_file_actions_addclose(&actions, stdout_pipe[1]);
  posix_spawn_file_actions_addclose(&actions, stderr_pipe[0]);
  posix_spawn_file_actions_addclose(&actions, stderr_pipe[1]);

  std::vector<std::string> storage;
  storage.reserve(args.size() + 1);
  storage.push_back(exe);
  for (const auto& a : args) {
    storage.push_back(a);
  }
  std::vector<char*> argv;
  argv.reserve(storage.size() + 1);
  for (auto& s : storage) {
    argv.push_back(s.data());
  }
  argv.push_back(nullptr);

  pid_t pid = -1;
  const int spawn_rc =
      ::posix_spawn(&pid, exe.c_str(), &actions, nullptr, argv.data(), environ);
  posix_spawn_file_actions_destroy(&actions);
  ::close(stdout_pipe[1]);
  ::close(stderr_pipe[1]);
  if (spawn_rc != 0) {
    ::close(stdout_pipe[0]);
    ::close(stderr_pipe[0]);
    throw std::runtime_error("test_run_cli: posix_spawn failed for '" + exe +
                             "'");
  }

  ProcessResult res;
  res.stdout_text = drainFd(stdout_pipe[0]);
  res.stderr_text = drainFd(stderr_pipe[0]);

  int status = 0;
  require(::waitpid(pid, &status, 0) == pid, "waitpid failed");
  if (WIFEXITED(status)) {
    res.exit_code = WEXITSTATUS(status);
  } else {
    res.exit_code = -1;
  }
  return res;
}

void writeText(const fs::path& path, const std::string& content) {
  std::ofstream out(path, std::ios::out | std::ios::trunc);
  require(out.is_open(), "failed to write " + path.string());
  out << content;
  out.flush();
  require(!out.fail(), "stream error writing " + path.string());
}

nlohmann::json readJson(const fs::path& path) {
  std::ifstream in(path);
  require(in.is_open(), "failed to open " + path.string());
  nlohmann::json j;
  in >> j;
  return j;
}

std::size_t countLines(const fs::path& path) {
  std::ifstream in(path);
  require(in.is_open(), "failed to open " + path.string());
  std::size_t count = 0;
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty()) {
      ++count;
    }
  }
  return count;
}

std::string resolveCliPath(int argc, char** argv) {
  if (argc >= 2 && argv[1] != nullptr && argv[1][0] != '\0') {
    return std::string(argv[1]);
  }
#ifdef ALOUETTE_CLI_PATH
  return std::string(ALOUETTE_CLI_PATH);
#else
  throw std::runtime_error(
      "test_run_cli: provide alouette binary path via argv[1] or "
      "ALOUETTE_CLI_PATH");
#endif
}

void testPhysicsDiscovery(const std::string& exe) {
  const auto list_res = runCli(exe, {"--list-physics"});
  require(list_res.exit_code == 0,
          "--list-physics failed: " + list_res.stderr_text);
  for (const char* expected :
       {"spinodal_ch", "thermal_phase_field", "fission_gas", "composed"}) {
    require(list_res.stdout_text.find(expected) != std::string::npos,
            std::string("--list-physics output missing '") + expected + "'");
  }

  const auto desc_res = runCli(exe, {"--describe", "spinodal_ch"});
  require(desc_res.exit_code == 0,
          "--describe spinodal_ch failed: " + desc_res.stderr_text);
  const auto desc = nlohmann::json::parse(desc_res.stdout_text);
  require(desc.at("name").get<std::string>() == "spinodal_ch",
          "--describe spinodal_ch wrong name");
  require(desc.at("nFields").get<int>() == 1,
          "--describe spinodal_ch expected 1 field");
  require(desc.at("fields").is_array() && desc.at("fields").size() == 1,
          "--describe spinodal_ch expected fields array of length 1");
}

void testSpinodalChAndRestart(const std::string& exe, const fs::path& tmp) {
  const fs::path cfg = tmp / "spinodal.json";
  const fs::path dry_out = tmp / "spinodal_dry_out";
  const fs::path out1 = tmp / "spinodal_out1";
  const fs::path out2 = tmp / "spinodal_out2";
  const fs::path ckpt = out1 / "checkpoint.h5";
  const fs::path csv = out1 / "diagnostics.csv";

  const nlohmann::json spec = {
      {"name", "cli_spinodal"},
      {"parameters", {{"seed_note", 1.0}}},
      {"domain",
       {{"kind", "periodic"},
        {"nx", 16},
        {"ny", 16},
        {"nz", 1},
        {"lx", 16.0},
        {"ly", 16.0}}},
      {"fields",
       {{"u0",
         {{"history", true},
          {"initialCondition",
           {{"kind", "noise"},
            {"mean", 0.0},
            {"amplitude", 0.05},
            {"seed", 42}}}}}}},
      {"problems",
       {{{"kind", "spectral_evolution"},
         {"name", "ch"},
         {"model", "spinodal_ch"},
         {"scheme", "StabilizedSemiImplicit"}}}},
      {"coupling", {{"scheme", "staggered"}, {"dt", 1e-3}, {"steps", 2}}},
      {"outputs",
       {{"dir", out1.string()},
        {"csv", {{"every", 1}, {"path", csv.string()}}},
        {"checkpoint", {{"every", 1}, {"path", ckpt.string()}}}}}};
  writeText(cfg, spec.dump(2));

  // Dry-run must validate without creating output directory.
  const auto dry_res =
      runCli(exe, {"run", cfg.string(), "--dry-run", "--out", dry_out.string()});
  require(dry_res.exit_code == 0,
          "spinodal --dry-run failed: " + dry_res.stderr_text);
  require(!fs::exists(dry_out),
          "--dry-run must not create output directory");

  // Actual run overriding coupling.steps via --set.
  const auto run_res =
      runCli(exe, {"run", cfg.string(), "--set", "coupling.steps=4"});
  require(run_res.exit_code == 0,
          "spinodal run failed: " + run_res.stderr_text);
  const auto manifest1 = readJson(out1 / "runManifest.json");
  require(manifest1.at("status").get<std::string>() == "completed",
          "spinodal manifest status != completed");
  require(manifest1.at("coupling").at("completed_steps").get<long>() == 4,
          "spinodal --set coupling.steps=4 did not apply");
  require(manifest1.at("coupling").contains("lastReport"),
          "spinodal manifest missing coupling.lastReport");
  const auto& last_rep = manifest1.at("coupling").at("lastReport");
  require(last_rep.at("converged").get<bool>() == true &&
              last_rep.at("failingProblem").get<std::string>().empty() &&
              last_rep.contains("iterations") &&
              last_rep.contains("residual") && last_rep.contains("tolerance"),
          "spinodal manifest coupling.lastReport schema invalid");
  require(fs::exists(csv), "spinodal diagnostics.csv missing");
  require(countLines(csv) == 5,
          "spinodal diagnostics.csv expected header + 4 rows");
  require(fs::exists(ckpt), "spinodal checkpoint.h5 missing");

  // Restart continuation for 2 more steps.
  const auto restart_res =
      runCli(exe, {"run", "--config", cfg.string(), "--restart", ckpt.string(),
                    "--steps", "2", "--out", out2.string()});
  require(restart_res.exit_code == 0,
          "spinodal restart failed: " + restart_res.stderr_text);
  const auto manifest2 = readJson(out2 / "runManifest.json");
  require(manifest2.at("status").get<std::string>() == "completed",
          "restart manifest status != completed");
  require(manifest2.at("coupling").at("completed_steps").get<long>() == 2,
          "restart completed_steps != 2");
  const double t_restart = manifest2.at("restart").at("time").get<double>();
  const double t_final = manifest2.at("final_time").get<double>();
  require(t_restart > 0.0 && t_final > t_restart,
          "restart did not advance time past checkpoint time");
}

void testThermalPhaseField(const std::string& exe, const fs::path& tmp) {
  const fs::path cfg = tmp / "thermal_pf.json";
  const fs::path out_dir = tmp / "thermal_pf_out";

  const nlohmann::json spec = {
      {"name", "cli_thermal_pf"},
      {"domain",
       {{"kind", "periodic"},
        {"nx", 16},
        {"ny", 16},
        {"nz", 1},
        {"lx", 16.0},
        {"ly", 16.0}}},
      {"fields",
       {{"phi",
         {{"initialCondition",
           {{"kind", "tanh_circle"},
            {"center", {8.0, 8.0}},
            {"radius", 3.0},
            {"width", 1.0},
            {"inside", 1.0},
            {"outside", 0.0}}}}},
        {"H",
         {{"initialCondition",
           {{"kind", "expr"},
            {"formula", "1.0 + 0.1 * sin(2 * 3.141592653589793 * x / Lx)"}}}}}}},
      {"problems",
       {{{"kind", "spectral_evolution"},
         {"name", "thermal_pf"},
         {"model", "thermal_phase_field"},
         {"model_params", {{"alphaAlpha", 1.0}, {"alphaBeta", 0.5}}},
         {"fields", {"phi", "H"}},
         {"scheme", "StabilizedSemiImplicit"}}}},
      {"coupling", {{"scheme", "staggered"}, {"dt", 1e-3}, {"steps", 2}}},
      {"outputs", {{"dir", out_dir.string()}}}};
  writeText(cfg, spec.dump(2));

  const auto res = runCli(exe, {"run", cfg.string()});
  require(res.exit_code == 0,
          "thermal_phase_field run failed: " + res.stderr_text);
  const auto manifest = readJson(out_dir / "runManifest.json");
  require(manifest.at("status").get<std::string>() == "completed",
          "thermal_phase_field manifest status != completed");
  require(manifest.at("coupling").at("completed_steps").get<long>() == 2,
          "thermal_phase_field completed_steps != 2");
}

void testBoundaryStaggered(const std::string& exe, const fs::path& tmp) {
  const fs::path cfg = tmp / "boundary_coupled.json";
  const fs::path out_dir = tmp / "boundary_out";

  const nlohmann::json spec = {
      {"name", "cli_boundary_coupled"},
      {"domain",
       {{"kind", "boundary_2d"},
        {"nx", 16},
        {"ny", 16},
        {"lx", 1.0},
        {"ly", 1.0}}},
      {"fields",
       {{"c", {{"initialCondition", {{"kind", "uniform"}, {"value", 0.5}}}}},
        {"T", {{"initialCondition", {{"kind", "uniform"}, {"value", 300.0}}}}}}},
      {"problems",
       {{{"kind", "boundary_evolution"},
         {"name", "diffusion"},
         {"field", "c"},
         {"diffusivity", 0.1},
         {"mass_scale", 1.0},
         {"bcs", {{"x", {0.0, 1.0}}, {"y", "insulated"}}}},
        {{"kind", "steady_conduction"},
         {"name", "heat"},
         {"field", "T"},
         {"conductivity", {{"field", "c"}, {"expr", "1.0 + 0.5 * c"}}},
         {"source", 0.0},
         {"bcs", {{"x", {300.0, 400.0}}, {"y", "insulated"}}}}}},
      {"coupling", {{"scheme", "staggered"}, {"dt", 0.05}, {"steps", 2}}},
      {"outputs", {{"dir", out_dir.string()}}}};
  writeText(cfg, spec.dump(2));

  const auto res = runCli(exe, {"run", cfg.string()});
  require(res.exit_code == 0,
          "boundary staggered run failed: " + res.stderr_text);
  const auto manifest = readJson(out_dir / "runManifest.json");
  require(manifest.at("status").get<std::string>() == "completed",
          "boundary manifest status != completed");
  require(manifest.at("execution").get<std::string>() == "host",
          "boundary manifest execution != host");
  require(manifest.at("problems").size() == 2,
          "boundary manifest expected 2 problems");
  require(manifest.at("final_metrics").contains("heat"),
          "boundary manifest missing steady_conduction metrics");

  for (const char* alias : {"device", "cuda"}) {
    const fs::path refused_out =
        tmp / (std::string("boundary_") + alias + "_refused_out");
    const auto refused =
        runCli(exe, {"run", cfg.string(), "--out", refused_out.string(),
                     "--execution", alias, "--dry-run"});
    const std::string refusal_text =
        refused.stdout_text + refused.stderr_text;
#ifdef ALOUETTE_HAVE_GPU
    require(refused.exit_code == 0,
            "direct boundary_evolution --execution " + std::string(alias) +
                " dry-run failed on GPU build: " + refusal_text);
#else
    require(refused.exit_code == 2,
            "direct boundary_evolution --execution " + std::string(alias) +
                " expected exit 2, got " +
                std::to_string(refused.exit_code) + ": " + refusal_text);
    const bool device_unavailable =
        refusal_text.find("requires ALOUETTE_WITH_GPU=ON") !=
        std::string::npos;
    require(device_unavailable ||
                refusal_text.find("Host-only") != std::string::npos,
            "direct boundary_evolution --execution " + std::string(alias) +
                " lacked Host-only refusal: " + refusal_text);
#endif
    require(!fs::exists(refused_out),
            "direct boundary_evolution --execution " + std::string(alias) +
                " created output directory");
  }
}

void testSpectralPlusHomogenization(const std::string& exe,
                                       const fs::path& tmp) {
  const fs::path cfg = tmp / "pf_hom.json";
  const fs::path out_dir = tmp / "pf_hom_out";

  const nlohmann::json spec = {
      {"name", "cli_pf_hom"},
      {"domain",
       {{"kind", "periodic"},
        {"nx", 16},
        {"ny", 16},
        {"nz", 1},
        {"lx", 16.0},
        {"ly", 16.0}}},
      {"fields",
       {{"u0",
         {{"initialCondition",
           {{"kind", "tanh_circle"},
            {"center", {8.0, 8.0}},
            {"radius", 4.0},
            {"width", 1.2},
            {"inside", 0.9},
            {"outside", -0.9}}}}}}},
      {"problems",
       {{{"kind", "spectral_evolution"},
         {"name", "ch"},
         {"model", "spinodal_ch"},
         {"scheme", "StabilizedSemiImplicit"}},
        {{"kind", "homogenization"},
         {"name", "hom"},
         {"homogenizationKind", "thermal"},
         {"phaseField", "u0"},
         {"phi0", -1.0},
         {"phi1", 1.0},
         {"scalarMap",
          {{"kind", "h_interpolation"}, {"prop0", 1.0}, {"prop1", 4.0}}},
         {"cadence", 1}}}},
      {"coupling", {{"scheme", "staggered"}, {"dt", 1e-3}, {"steps", 2}}},
      {"outputs", {{"dir", out_dir.string()}}}};
  writeText(cfg, spec.dump(2));

  const auto res = runCli(exe, {"run", cfg.string()});
  require(res.exit_code == 0,
          "pf + homogenization run failed: " + res.stderr_text);
  const auto manifest = readJson(out_dir / "runManifest.json");
  require(manifest.at("status").get<std::string>() == "completed",
          "pf + homogenization status != completed");
  const auto& hom_metrics = manifest.at("final_metrics").at("hom");
  const double kxx = hom_metrics.at("k_eff_xx").get<double>();
  require(kxx > 1.0 && kxx < 4.0,
          "homogenization k_eff_xx outside phase bounds (1, 4)");
}

void testCouplingStepBoundaries(const std::string& exe, const fs::path& tmp) {
  const fs::path cfg = tmp / "coupling_steps.json";
  const fs::path out_dir = tmp / "coupling_steps_out";
  nlohmann::json spec = {
      {"name", "coupling_steps"},
      {"domain",
       {{"kind", "periodic"},
        {"nx", 8},
        {"ny", 8},
        {"nz", 1},
        {"lx", 8.0},
        {"ly", 8.0}}},
      {"fields",
       {{"u0", {{"initialCondition", {{"kind", "uniform"}, {"value", 0.5}}}}}}},
      {"problems",
       {{{"kind", "spectral_evolution"},
         {"name", "ch"},
         {"model", "spinodal_ch"}}}},
      {"coupling", {{"scheme", "staggered"}, {"dt", 1e-3}, {"steps", 0}}}};

  const auto expect_exact = [&](long steps) {
    spec["coupling"]["steps"] = steps;
    writeText(cfg, spec.dump(2));
    const auto res = runCli(
        exe, {"run", cfg.string(), "--dry-run", "--out", out_dir.string()});
    const std::string expected = std::to_string(steps);
    require(res.exit_code == 0,
            "dry-run rejected coupling.steps=" + expected + ": " +
                res.stderr_text);
    require(res.stdout_text.find("steps=" + expected) != std::string::npos,
            "dry-run rounded coupling.steps=" + expected);
    require(!fs::exists(out_dir),
            "coupling.steps dry-run created output directory");
  };

  constexpr long long kBeyondDoubleExact = (1LL << 53) + 1;
  if constexpr (std::numeric_limits<long>::max() >= kBeyondDoubleExact) {
    expect_exact(static_cast<long>(kBeyondDoubleExact));
  }
  expect_exact(std::numeric_limits<long>::max());

  const unsigned long long overflow =
      static_cast<unsigned long long>(std::numeric_limits<long>::max()) + 1ULL;
  spec["coupling"]["steps"] = overflow;
  writeText(cfg, spec.dump(2));
  const auto res = runCli(
      exe, {"run", cfg.string(), "--dry-run", "--out", out_dir.string()});
  require(res.exit_code == 2,
          "unsigned coupling.steps overflow expected exit 2, got " +
              std::to_string(res.exit_code));
  require(res.stderr_text.find("coupling.steps") != std::string::npos,
          "unsigned coupling.steps overflow lacked field diagnostic");
  require(!fs::exists(out_dir),
          "invalid coupling.steps created output directory");
}

void testErrorRefusals(const std::string& exe, const fs::path& tmp) {
  // 1. Missing config file -> exit 2.
  const auto missing_res =
      runCli(exe, {"run", (tmp / "does_not_exist.json").string()});
  require(missing_res.exit_code == 2,
          "missing config expected exit 2, got " +
              std::to_string(missing_res.exit_code));

  // 2. Unknown --set path -> exit 2.
  const fs::path base_cfg = tmp / "refusal_base.json";
  const nlohmann::json base_spec = {
      {"name", "refusal_base"},
      {"domain",
       {{"kind", "periodic"},
        {"nx", 8},
        {"ny", 8},
        {"nz", 1},
        {"lx", 8.0},
        {"ly", 8.0}}},
      {"fields",
       {{"u0", {{"initialCondition", {{"kind", "uniform"}, {"value", 0.5}}}}}}},
      {"problems",
       {{{"kind", "spectral_evolution"},
         {"name", "ch"},
         {"model", "spinodal_ch"}}}},
      {"coupling", {{"scheme", "staggered"}, {"dt", 1e-3}, {"steps", 1}}}};
  writeText(base_cfg, base_spec.dump(2));

  const auto bad_set_res =
      runCli(exe, {"run", base_cfg.string(), "--set", "nonexistent.key=1"});
  require(bad_set_res.exit_code == 2,
          "unknown --set path expected exit 2, got " +
              std::to_string(bad_set_res.exit_code));

  // 3. Inline jit_spec without --jit -> exit 2.
  const fs::path jit_cfg = tmp / "refusal_jit.json";
  const nlohmann::json jit_spec = {
      {"name", "refusal_jit"},
      {"domain",
       {{"kind", "periodic"},
        {"nx", 8},
        {"ny", 8},
        {"nz", 1},
        {"lx", 8.0},
        {"ly", 8.0}}},
      {"fields",
       {{"phi", {{"initialCondition", {{"kind", "uniform"}, {"value", 0.5}}}}}}},
      {"problems",
       {{{"kind", "spectral_evolution"},
         {"name", "jit_prob"},
         {"model",
          {{"jit_spec",
            {{"schemaVersion", 2}, {"name", "dummy_jit_model"}}}}}}}},
      {"coupling", {{"scheme", "staggered"}, {"dt", 1e-3}, {"steps", 1}}}};
  writeText(jit_cfg, jit_spec.dump(2));

  const auto no_jit_res = runCli(exe, {"run", jit_cfg.string()});
  require(no_jit_res.exit_code == 2,
          "jit_spec without --jit expected exit 2, got " +
              std::to_string(no_jit_res.exit_code));

  // 4. Staggered homogenization non-convergence -> non-zero exit, diagnostic
  //    message, and no completed runManifest.json.
  const fs::path nc_cfg = tmp / "nonconv_hom.json";
  const fs::path nc_out = tmp / "nonconv_hom_out";
  const nlohmann::json nc_spec = {
      {"name", "nonconv_hom"},
      {"domain",
       {{"kind", "periodic"},
        {"nx", 16},
        {"ny", 16},
        {"nz", 1},
        {"lx", 16.0},
        {"ly", 16.0}}},
      {"fields",
       {{"u0",
         {{"initialCondition",
           {{"kind", "tanh_circle"},
            {"center", {8.0, 8.0}},
            {"radius", 4.0},
            {"width", 1.2},
            {"inside", 0.9},
            {"outside", -0.9}}}}}}},
      {"problems",
       {{{"kind", "homogenization"},
         {"name", "thermal_nc"},
         {"homogenizationKind", "thermal"},
         {"phaseField", "u0"},
         {"phi0", -1.0},
         {"phi1", 1.0},
         {"scalarMap",
          {{"kind", "h_interpolation"}, {"prop0", 1.0}, {"prop1", 5.0}}},
         {"cadence", 1},
         {"solver_params", {{"max_iter", 1}, {"eta_tol", 1e-15}}}}}},
      {"coupling", {{"scheme", "staggered"}, {"dt", 1e-3}, {"steps", 1}}},
      {"outputs", {{"dir", nc_out.string()}}}};
  writeText(nc_cfg, nc_spec.dump(2));

  const auto nc_res = runCli(exe, {"run", nc_cfg.string()});
  require(nc_res.exit_code != 0,
          "non-converging staggered homogenization must exit non-zero");
  const std::string nc_err = nc_res.stdout_text + nc_res.stderr_text;
  require(nc_err.find("iterations=") != std::string::npos &&
              nc_err.find("residual=") != std::string::npos &&
              nc_err.find("tolerance=") != std::string::npos &&
              nc_err.find("failing_problem=thermal_nc") != std::string::npos,
          "non-converging CLI diagnostic missing required fields: " + nc_err);
  require(!fs::exists(nc_out / "runManifest.json"),
          "non-converging CLI run must not write a completed runManifest.json");
}

}  // namespace

/**
 * \brief Run end-to-end CLI verification scenarios against the `alouette` binary.
 * \param argc Argument count.
 * \param argv Argument vector (`argv[1]` optionally overrides `ALOUETTE_CLI_PATH`).
 * \return 0 when all checks pass, 1 on any failure.
 */
int main(int argc, char** argv) {
  try {
    const std::string exe = resolveCliPath(argc, argv);
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const TempDirGuard tmp(fs::temp_directory_path() /
                           ("alouette_test_run_cli_" + std::to_string(stamp) +
                            "_" + std::to_string(::getpid())));

    testPhysicsDiscovery(exe);
    testSpinodalChAndRestart(exe, tmp.path);
    testThermalPhaseField(exe, tmp.path);
    testBoundaryStaggered(exe, tmp.path);
    testSpectralPlusHomogenization(exe, tmp.path);
    testCouplingStepBoundaries(exe, tmp.path);
    testErrorRefusals(exe, tmp.path);

    std::cout << "PASS test_run_cli\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
