// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CliCommon.cxx
 * \brief Shared subcommand lookup, help detection, and rank-0 error reporting.
 * \author Tommaso Barani
 */
#include "CliCommon.h"
#include "../core/MpiComm.h"
#include "alouette/core/Runtime.h"

#include <mpi.h>

#include <cstdio>

namespace alouette::cli {

const Subcommand* find_subcommand(std::span<const Subcommand> commands,
                                  std::string_view name) noexcept {
  for (const auto& cmd : commands) {
    if (cmd.name != nullptr && name == cmd.name) {
      return &cmd;
    }
  }
  return nullptr;
}

bool has_help_flag(int argc, char** argv, int start_index) noexcept {
  for (int k = start_index; k < argc; ++k) {
    if (argv[k] == nullptr) continue;
    const std::string_view arg(argv[k]);
    if (arg == "--help" || arg == "-h") {
      return true;
    }
  }
  return false;
}

int cli_mpi_rank() noexcept {
  int mpi_up = 0;
  int mpi_done = 0;
  MPI_Initialized(&mpi_up);
  MPI_Finalized(&mpi_done);
  if (mpi_up == 0 || mpi_done != 0) {
    return 0;
  }
  const MPI_Comm comm = alouette::Runtime::usable()
      ? alouette::core::to_mpi_comm(alouette::Runtime::mpi_comm())
      : MPI_COMM_WORLD;
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  return rank;
}

void report_cli_error(const char* cmd_name, const char* message,
                      void (*usage_fn)()) noexcept {
  if (cli_mpi_rank() != 0) {
    return;
  }
  const char* text = message != nullptr ? message : "";
  if (cmd_name != nullptr && *cmd_name != '\0') {
    std::fprintf(stderr, "alouette %s: %s\n", cmd_name, text);
  } else {
    std::fprintf(stderr, "alouette: %s\n", text);
  }
  if (usage_fn != nullptr) {
    usage_fn();
  }
}

}  // namespace alouette::cli
