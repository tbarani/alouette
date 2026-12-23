// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PhysicsPluginCache.cxx
 * \brief Deterministic caching and opt-in MPI-safe JIT build for physics plugins.
 * \author Tommaso Barani
 */
#include "alouette/physics/PhysicsPlugin.h"
#include "alouette/core/Collective.h"
#include "../core/MpiComm.h"

#include <mpi.h>
#include <nlohmann/json.hpp>

#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

/// \cond
extern char** environ;
/// \endcond

namespace alouette {
namespace {

constexpr std::uint64_t kFnvOffset0 = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime0 = 1099511628211ULL;
constexpr std::uint64_t kFnvOffset1 = 0x9e3779b97f4a7c15ULL;
constexpr std::uint64_t kFnvPrime1 = 0xd6e8feb86659fd93ULL;
constexpr std::size_t kPipeBufferSize = 4096;
constexpr int kHexWidth64 = 16;

/// \cond
#ifndef ALOUETTE_JIT_PYTHON
#define ALOUETTE_JIT_PYTHON ""
#endif
#ifndef ALOUETTE_JIT_CODEGEN_SCRIPT
#define ALOUETTE_JIT_CODEGEN_SCRIPT ""
#endif
#ifndef ALOUETTE_JIT_CXX
#define ALOUETTE_JIT_CXX ""
#endif
#ifndef ALOUETTE_JIT_INCLUDE_DIR
#define ALOUETTE_JIT_INCLUDE_DIR ""
#endif
#ifndef ALOUETTE_JIT_EXTRA_INCLUDE_DIRS
#define ALOUETTE_JIT_EXTRA_INCLUDE_DIRS ""
#endif
/// \endcond

struct TempDirGuard {
  std::filesystem::path path;

  ~TempDirGuard() {
    if (!path.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  }
};

std::string default_abi_stamp(const std::string& cxx_override = {}) {
  std::ostringstream out;
  out << "plugin_abi=" << ALOUETTE_PHYSICS_PLUGIN_ABI;
  out << ";ptr=" << sizeof(void*);
#if defined(__VERSION__)
  out << ";cxx_ver=" << __VERSION__;
#endif
#if defined(_GLIBCXX_USE_CXX11_ABI)
  out << ";glibcxx_abi=" << _GLIBCXX_USE_CXX11_ABI;
#endif
  const std::string compiler =
      cxx_override.empty() ? std::string(ALOUETTE_JIT_CXX) : cxx_override;
  if (!compiler.empty()) {
    out << ";jit_cxx=" << compiler;
  }
  return out.str();
}

nlohmann::json canonicalize_parameter_value(const nlohmann::json& node) {
  if (node.is_number()) {
    // Strip runtime numeric values while preserving parameter presence/type.
    return nlohmann::json{{"$num", true}};
  }
  if (node.is_array()) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& elem : node) {
      arr.push_back(canonicalize_parameter_value(elem));
    }
    return arr;
  }
  if (node.is_object()) {
    nlohmann::json obj = nlohmann::json::object();
    for (auto it = node.begin(); it != node.end(); ++it) {
      obj[it.key()] = canonicalize_parameter_value(it.value());
    }
    return obj;
  }
  return node;
}

nlohmann::json canonicalize_spec_root(const nlohmann::json& node) {
  if (!node.is_object()) {
    throw std::invalid_argument(
        "compute_physics_cache_key: physics JSON specification must be an "
        "object");
  }
  nlohmann::json obj = nlohmann::json::object();
  for (auto it = node.begin(); it != node.end(); ++it) {
    if (it.key() == "parameters" && it.value().is_object()) {
      nlohmann::json params = nlohmann::json::object();
      for (auto pit = it.value().begin(); pit != it.value().end(); ++pit) {
        params[pit.key()] = canonicalize_parameter_value(pit.value());
      }
      obj[it.key()] = std::move(params);
    } else {
      obj[it.key()] = it.value();
    }
  }
  return obj;
}

std::string hash_128_hex(const std::string& payload) {
  std::uint64_t h0 = kFnvOffset0;
  for (const char ch : payload) {
    h0 ^= static_cast<std::uint64_t>(static_cast<unsigned char>(ch));
    h0 *= kFnvPrime0;
  }

  std::uint64_t h1 = kFnvOffset1;
  for (std::size_t i = payload.size(); i > 0; --i) {
    const auto byte =
        static_cast<std::uint64_t>(static_cast<unsigned char>(payload[i - 1]));
    h1 ^= byte;
    h1 *= kFnvPrime1;
    h1 ^= (h1 >> 32);
  }
  h1 ^= static_cast<std::uint64_t>(payload.size());
  h1 *= kFnvPrime0;

  std::ostringstream out;
  out << std::hex << std::setfill('0') << std::setw(kHexWidth64) << h0
      << std::setw(kHexWidth64) << h1;
  return out.str();
}

std::string resolve_option(const std::string& override_val,
                           const char* default_val, const char* option_name,
                           const char* define_name) {
  if (!override_val.empty()) {
    return override_val;
  }
  if (default_val != nullptr && *default_val != '\0') {
    return std::string(default_val);
  }
  throw std::runtime_error(
      std::string("compile_physics: missing required JIT option '") +
      option_name + "' (and compile-time default '" + define_name +
      "' is empty)");
}

void write_text_file(const std::filesystem::path& path,
                     const std::string& content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    throw std::runtime_error("compile_physics: failed to open '" +
                             path.string() + "' for writing");
  }
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
  if (!out) {
    throw std::runtime_error("compile_physics: failed to write '" +
                             path.string() + "'");
  }
}

std::filesystem::path make_temp_dir_in(const std::filesystem::path& parent) {
  std::string tmpl = (parent / ".tmp_jit_XXXXXX").string();
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  char* created = ::mkdtemp(buf.data());
  if (created == nullptr) {
    throw std::runtime_error("compile_physics: mkdtemp failed in '" +
                             parent.string() + "': " + std::strerror(errno));
  }
  return std::filesystem::path(created);
}

int run_process_captured(const std::vector<std::string>& args,
                         std::string& output) {
  output.clear();
  if (args.empty()) {
    throw std::invalid_argument("run_process_captured: args must not be empty");
  }

  std::array<int, 2> pipe_fds{-1, -1};
  if (::pipe(pipe_fds.data()) != 0) {
    throw std::runtime_error(
        std::string("compile_physics: pipe() failed: ") + std::strerror(errno));
  }

  posix_spawn_file_actions_t actions;
  if (::posix_spawn_file_actions_init(&actions) != 0) {
    ::close(pipe_fds[0]);
    ::close(pipe_fds[1]);
    throw std::runtime_error(
        "compile_physics: posix_spawn_file_actions_init() failed");
  }

  const int add_close_r = ::posix_spawn_file_actions_addclose(&actions, pipe_fds[0]);
  const int add_dup_out =
      ::posix_spawn_file_actions_adddup2(&actions, pipe_fds[1], STDOUT_FILENO);
  const int add_dup_err =
      ::posix_spawn_file_actions_adddup2(&actions, pipe_fds[1], STDERR_FILENO);
  const int add_close_w = ::posix_spawn_file_actions_addclose(&actions, pipe_fds[1]);
  if (add_close_r != 0 || add_dup_out != 0 || add_dup_err != 0 ||
      add_close_w != 0) {
    ::posix_spawn_file_actions_destroy(&actions);
    ::close(pipe_fds[0]);
    ::close(pipe_fds[1]);
    throw std::runtime_error(
        "compile_physics: failed to configure spawn file actions");
  }

  std::vector<std::string> storage = args;
  std::vector<char*> argv;
  argv.reserve(storage.size() + 1);
  for (std::string& s : storage) {
    argv.push_back(s.data());
  }
  argv.push_back(nullptr);

  pid_t pid = -1;
  const int spawn_rc = ::posix_spawnp(&pid, argv[0], &actions, nullptr,
                                      argv.data(), environ);
  ::posix_spawn_file_actions_destroy(&actions);
  ::close(pipe_fds[1]);

  if (spawn_rc != 0) {
    ::close(pipe_fds[0]);
    throw std::runtime_error("compile_physics: failed to spawn '" + args[0] +
                             "': " + std::strerror(spawn_rc));
  }

  std::array<char, kPipeBufferSize> buffer{};
  while (true) {
    const ssize_t n = ::read(pipe_fds[0], buffer.data(), buffer.size());
    if (n > 0) {
      output.append(buffer.data(), static_cast<std::size_t>(n));
    } else if (n == 0) {
      break;
    } else if (errno != EINTR) {
      break;
    }
  }
  ::close(pipe_fds[0]);

  int status = 0;
  while (::waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) {
      throw std::runtime_error(
          std::string("compile_physics: waitpid() failed: ") +
          std::strerror(errno));
    }
  }

  if (WIFEXITED(status)) {
    return WEXITSTATUS(status);
  }
  if (WIFSIGNALED(status)) {
    return 128 + WTERMSIG(status);
  }
  return -1;
}

void bcast_string(std::string& value, int root, MPI_Comm comm) {
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  int length = 0;
  if (rank == root) {
    if (value.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::runtime_error("compile_physics: broadcast string too large");
    }
    length = static_cast<int>(value.size());
  }
  MPI_Bcast(&length, 1, MPI_INT, root, comm);
  if (rank != root) {
    value.assign(static_cast<std::size_t>(length), '\0');
  }
  if (length > 0) {
    MPI_Bcast(value.data(), length, MPI_CHAR, root, comm);
  }
}

void ensure_compiled_plugin_on_builder(const std::string& json_spec,
                                       const JitCompileOptions& options,
                                       std::string& out_so_path,
                                       std::string& out_expected_name) {
  nlohmann::json parsed;
  try {
    parsed = nlohmann::json::parse(json_spec);
  } catch (const nlohmann::json::parse_error& err) {
    throw std::invalid_argument(
        std::string("compile_physics: invalid JSON spec: ") + err.what());
  }
  if (!parsed.is_object()) {
    throw std::invalid_argument(
        "compile_physics: physics JSON specification must be an object");
  }

  if (const auto name_it = parsed.find("name");
      name_it != parsed.end() && name_it->is_string()) {
    out_expected_name = name_it->get<std::string>();
  } else {
    out_expected_name.clear();
  }

  const std::string abi_stamp = default_abi_stamp(options.cxx_compiler);
  const std::string key = compute_physics_cache_key(json_spec, abi_stamp);
  const std::filesystem::path cache_dir =
      options.cache_dir.empty() ? std::filesystem::path(physics_plugin_cache_dir())
                                : std::filesystem::path(options.cache_dir);
  std::filesystem::create_directories(cache_dir);

  const std::filesystem::path final_so = cache_dir / (key + ".so");
  out_so_path = final_so.string();

  std::error_code exists_ec;
  if (std::filesystem::exists(final_so, exists_ec) && !exists_ec &&
      std::filesystem::is_regular_file(final_so, exists_ec) && !exists_ec) {
    return;
  }

  const std::string codegen_python =
      resolve_option(options.codegen_python, ALOUETTE_JIT_PYTHON,
                     "codegen_python", "ALOUETTE_JIT_PYTHON");
  const std::string codegen_script =
      resolve_option(options.codegen_script, ALOUETTE_JIT_CODEGEN_SCRIPT,
                     "codegen_script", "ALOUETTE_JIT_CODEGEN_SCRIPT");
  const std::string cxx_compiler =
      resolve_option(options.cxx_compiler, ALOUETTE_JIT_CXX, "cxx_compiler",
                     "ALOUETTE_JIT_CXX");
  const std::string include_dir =
      resolve_option(options.include_dir, ALOUETTE_JIT_INCLUDE_DIR,
                     "include_dir", "ALOUETTE_JIT_INCLUDE_DIR");

  if (!std::filesystem::exists(codegen_script)) {
    throw std::runtime_error("compile_physics: codegen script not found: '" +
                             codegen_script + "'");
  }
  if (!std::filesystem::is_directory(include_dir)) {
    throw std::runtime_error("compile_physics: include directory not found: '" +
                             include_dir + "'");
  }

  TempDirGuard temp_dir{make_temp_dir_in(cache_dir)};
  const std::filesystem::path spec_path = temp_dir.path / "spec.json";
  write_text_file(spec_path, json_spec);

  std::string codegen_out;
  const std::vector<std::string> codegen_args = {
      codegen_python, codegen_script, spec_path.string(),
      temp_dir.path.string(), "--plugin"};
  const int codegen_rc = run_process_captured(codegen_args, codegen_out);
  if (codegen_rc != 0) {
    throw std::runtime_error("compile_physics: codegen failed (exit " +
                             std::to_string(codegen_rc) + "):\n" + codegen_out);
  }

  std::vector<std::string> cxx_sources;
  for (const auto& entry : std::filesystem::directory_iterator(temp_dir.path)) {
    if (entry.is_regular_file() && entry.path().extension() == ".cxx") {
      cxx_sources.push_back(entry.path().string());
    }
  }
  std::sort(cxx_sources.begin(), cxx_sources.end());
  if (cxx_sources.empty()) {
    throw std::runtime_error(
        "compile_physics: codegen produced no .cxx plugin source in '" +
        temp_dir.path.string() + "'. Output:\n" + codegen_out);
  }

  const std::filesystem::path temp_so = temp_dir.path / (key + ".so");
  std::vector<std::string> compile_args = {
      cxx_compiler, "-std=c++20", "-shared", "-fPIC", "-O2",
#ifdef _OPENMP
      "-fopenmp",
#endif
      "-I" + include_dir, "-I" + temp_dir.path.string()};
  {
    const std::string extra = ALOUETTE_JIT_EXTRA_INCLUDE_DIRS;
    std::size_t pos = 0;
    while (pos < extra.size()) {
      const std::size_t sep = extra.find(';', pos);
      const std::string dir =
          extra.substr(pos, sep == std::string::npos ? std::string::npos : sep - pos);
      if (!dir.empty()) {
        compile_args.push_back("-I" + dir);
      }
      if (sep == std::string::npos) break;
      pos = sep + 1;
    }
  }
  for (const std::string& src : cxx_sources) {
    compile_args.push_back(src);
  }
  compile_args.push_back("-o");
  compile_args.push_back(temp_so.string());

  std::string compile_out;
  const int compile_rc = run_process_captured(compile_args, compile_out);
  if (compile_rc != 0) {
    throw std::runtime_error("compile_physics: compilation failed (exit " +
                             std::to_string(compile_rc) + "):\n" + compile_out);
  }

  if (::rename(temp_so.c_str(), final_so.c_str()) != 0) {
    throw std::runtime_error("compile_physics: atomic rename '" +
                             temp_so.string() + "' -> '" + final_so.string() +
                             "' failed: " + std::strerror(errno));
  }
}

}  // namespace

std::string physics_plugin_cache_dir() {
  if (const char* env_cache = std::getenv("ALOUETTE_CACHE_DIR");
      env_cache != nullptr && *env_cache != '\0') {
    return (std::filesystem::path(env_cache) / "plugins").string();
  }
  if (const char* env_home = std::getenv("HOME");
      env_home != nullptr && *env_home != '\0') {
    return (std::filesystem::path(env_home) / ".cache" / "alouette" / "plugins")
        .string();
  }
  return (std::filesystem::temp_directory_path() / "alouette" / "plugins")
      .string();
}

std::string compute_physics_cache_key(const std::string& json_spec,
                                      const std::string& abi_stamp) {
  nlohmann::json parsed;
  try {
    parsed = nlohmann::json::parse(json_spec);
  } catch (const nlohmann::json::parse_error& err) {
    throw std::invalid_argument(
        std::string("compute_physics_cache_key: invalid JSON: ") + err.what());
  }

  const nlohmann::json canonical = canonicalize_spec_root(parsed);
  const std::string effective_stamp =
      abi_stamp.empty() ? default_abi_stamp() : abi_stamp;

  std::string payload;
  payload.reserve(64 + effective_stamp.size() + json_spec.size());
  payload += "alouette-physics-plugin-abi=";
  payload += std::to_string(ALOUETTE_PHYSICS_PLUGIN_ABI);
  payload += "\nabi_stamp=";
  payload += effective_stamp;
  payload += "\nspec=";
  payload += canonical.dump();
  return hash_128_hex(payload);
}

std::unique_ptr<Model> compile_physics(const std::string& json_spec,
                                       const Parameters& overrides,
                                       void* mpi_comm,
                                       const JitCompileOptions& options) {
  std::string so_path;
  std::string expected_name;

  if (mpi_comm == nullptr) {
    ensure_compiled_plugin_on_builder(json_spec, options, so_path,
                                      expected_name);
    return load_physics(so_path, expected_name, overrides);
  }

  MPI_Comm comm = core::to_mpi_comm(mpi_comm);
  int rank = 0;
  MPI_Comm_rank(comm, &rank);

  // Verify every rank supplied the same physics specification before rank 0
  // builds or loads from cache.
  std::string root_spec = json_spec;
  bcast_string(root_spec, 0, comm);
  const std::string agree_failure = core::collective_failure(
      json_spec == root_spec,
      "compile_physics: MPI ranks disagree on physics JSON specification",
      mpi_comm);
  if (!agree_failure.empty()) {
    throw std::runtime_error(agree_failure);
  }

  bool local_ok = true;
  std::string local_err;
  if (rank == 0) {
    try {
      ensure_compiled_plugin_on_builder(json_spec, options, so_path,
                                        expected_name);
    } catch (const std::exception& err) {
      local_ok = false;
      local_err = err.what();
    }
  }

  const std::string failure =
      core::collective_failure(local_ok, local_err, mpi_comm);
  if (!failure.empty()) {
    throw std::runtime_error(failure);
  }

  bcast_string(so_path, 0, comm);
  bcast_string(expected_name, 0, comm);

  std::unique_ptr<Model> model;
  core::collective_guard(mpi_comm, "compile_physics", [&]() {
    model = load_physics(so_path, expected_name, overrides);
  });
  return model;
}

}  // namespace alouette
