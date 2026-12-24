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
void simRunHelp();

/**
 * \brief Execute the unified `alouette run` multiphysics CLI driver.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 on success, 2 on usage/configuration error, 1 on runtime error.
 */
int simRunMain(int argc, char** argv);

/**
 * \brief Print usage text for `alouette --list-physics` to stdout.
 */
void listPhysicsHelp();

/**
 * \brief List available built-in and registered physics models.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 on success, 2 on usage error, 1 on runtime error.
 */
int listPhysicsMain(int argc, char** argv);

/**
 * \brief Print usage text for `alouette --describe` to stdout.
 */
void describePhysicsHelp();

/**
 * \brief Print canonical JSON metadata for a named physics model.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 on success, 2 on usage/unknown-physics error, 1 on runtime error.
 */
int describePhysicsMain(int argc, char** argv);

}  // namespace alouette::cli
