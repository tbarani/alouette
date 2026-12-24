// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file sim_run.h
 * \brief Unified multiphysics CLI driver and physics discovery commands.
 * \author Tommaso Barani
 */
#pragma once

namespace alouette::cli {

/**
 * \brief Print usage text for `alouette run` to stdout.
 */
void sim_run_help();

/**
 * \brief Execute the unified `alouette run` multiphysics CLI driver.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 on success, 2 on usage/configuration error, 1 on runtime error.
 */
int sim_run_main(int argc, char** argv);

/**
 * \brief Print usage text for `alouette --list-physics` to stdout.
 */
void list_physics_help();

/**
 * \brief List available built-in and registered physics models.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 on success, 2 on usage error, 1 on runtime error.
 */
int list_physics_main(int argc, char** argv);

/**
 * \brief Print usage text for `alouette --describe` to stdout.
 */
void describe_physics_help();

/**
 * \brief Print canonical JSON metadata for a named physics model.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 on success, 2 on usage/unknown-physics error, 1 on runtime error.
 */
int describe_physics_main(int argc, char** argv);

}  // namespace alouette::cli
