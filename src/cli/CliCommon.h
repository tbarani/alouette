// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CliCommon.h
 * \brief Shared subcommand dispatch, help detection, and rank-0 error handling.
 * \author Tommaso Barani
 */
#pragma once

#include "Arguments.h"

#include <nlohmann/json.hpp>

#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

namespace alouette::cli {

/** \brief Descriptor for an `alouette` CLI subcommand. */
struct Subcommand {
  const char* name;         ///< Subcommand name (`argv[1]`).
  int (*run)(int, char**);  ///< Subcommand entry point.
  void (*print_help)();     ///< Print subcommand usage text to stdout.
};

/** \brief Run the `fission_gas_run` CLI subcommand.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return Process exit code (0 success, 2 usage/config error, 1 runtime error).
 */
int fission_gas_run_main(int argc, char** argv);

/** \brief Print `fission_gas_run` usage text to stdout. */
void fission_gas_run_help();

/** \brief Run the `pore_migration_run` CLI subcommand.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return Process exit code (0 success, 2 usage/config error, 1 runtime error).
 */
int pore_migration_run_main(int argc, char** argv);

/** \brief Print `pore_migration_run` usage text to stdout. */
void pore_migration_run_help();

/** \brief Run the `boundary_pore_run` CLI subcommand.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return Process exit code (0 success, 2 usage/config error, 1 runtime error).
 */
int boundary_pore_run_main(int argc, char** argv);

/** \brief Print `boundary_pore_run` usage text to stdout. */
void boundary_pore_run_help();

/** \brief Look up a subcommand descriptor by name.
 * \param commands Subcommand descriptor table.
 * \param name Candidate command name.
 * \return Pointer to matching descriptor, or nullptr if not found.
 */
const Subcommand* find_subcommand(std::span<const Subcommand> commands,
                                  std::string_view name) noexcept;

/** \brief Check whether `--help` or `-h` appears in `argv[start_index..argc-1]`.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \param start_index First index to inspect.
 * \return True if `--help` or `-h` is present.
 */
bool has_help_flag(int argc, char** argv, int start_index = 1) noexcept;

/** \brief Return the active MPI rank (0 if MPI is uninitialized or finalized).
 * \return Rank in `Runtime::mpi_comm()` when `Runtime::usable()`, else `MPI_COMM_WORLD`.
 */
int cli_mpi_rank() noexcept;

/** \brief Print a CLI error diagnostic to stderr on MPI rank 0 only.
 * \param cmd_name Subcommand name prefix (empty or null for top-level `alouette`).
 * \param message Diagnostic message.
 * \param usage_fn Optional usage printer invoked on rank 0 after the error line.
 */
void report_cli_error(const char* cmd_name, const char* message,
                      void (*usage_fn)()) noexcept;

/** \brief Execute a CLI subcommand body with RAII runtime and rank-0 error handling.
 * \tparam Fn Callable accepting `CliRuntime&` (or zero arguments), returning `int` or `void`.
 * \param cmd_name Subcommand name for runtime diagnostics and error prefixes.
 * \param usage_fn Usage callback invoked on rank 0 for exit-2 usage/JSON errors.
 * \param body_fn Subcommand implementation executed inside the exception guard.
 * \return 0 (or `body_fn` return value) on success, 2 on usage/JSON error, 1 on runtime error.
 */
template <class Fn>
int run_cli_driver(const char* cmd_name, void (*usage_fn)(), Fn&& body_fn) {
  CliRuntime runtime(cmd_name != nullptr ? cmd_name : "");
  try {
    if constexpr (std::is_invocable_v<Fn, CliRuntime&>) {
      if constexpr (std::is_void_v<std::invoke_result_t<Fn, CliRuntime&>>) {
        std::forward<Fn>(body_fn)(runtime);
        return 0;
      } else {
        return std::forward<Fn>(body_fn)(runtime);
      }
    } else {
      if constexpr (std::is_void_v<std::invoke_result_t<Fn>>) {
        std::forward<Fn>(body_fn)();
        return 0;
      } else {
        return std::forward<Fn>(body_fn)();
      }
    }
  } catch (const std::invalid_argument& e) {
    report_cli_error(cmd_name, e.what(), usage_fn);
    return 2;
  } catch (const nlohmann::json::exception& e) {
    report_cli_error(cmd_name, e.what(), usage_fn);
    return 2;
  } catch (const std::exception& e) {
    report_cli_error(cmd_name, e.what(), nullptr);
    return 1;
  }
}

}  // namespace alouette::cli
