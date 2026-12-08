// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file RunManifest.h
 * \brief Collective resolved configuration snapshots and atomic manifest writes.
 * \author Tommaso Barani
 */
#pragma once

#include <string>

namespace alouette {

class StabilizedSemiImplicit;

/**
 * \brief Collectively describe the current resolved solver configuration.
 * \param solver      Solver to inspect across all ranks on its communicator.
 * \param driver_json Caller-owned context as a JSON object, isolated from facts.
 * \return Version-one JSON with physics, grid, scheme/filter, FFT, per-rank
 *         layout/concurrency, build provenance and latest successful restart.
 * \throws std::invalid_argument If driver_json is not a JSON object or solver
 *         time/dt are invalid.
 * \throws std::runtime_error On coordinated rank-agreement failure.
 */
std::string build_run_manifest(const StabilizedSemiImplicit& solver,
                               const std::string& driver_json = "{}");

/**
 * \brief Collectively write a run manifest through a rank-zero atomic rename.
 * \param solver      Solver to inspect across all ranks on its communicator.
 * \param path        Destination JSON file; parent directories are created if needed.
 * \param driver_json Caller-owned context as a JSON object.
 * \throws std::runtime_error On coordinated validation or file-write failure.
 */
void write_run_manifest(const StabilizedSemiImplicit& solver,
                        const std::string& path,
                        const std::string& driver_json = "{}");

}  // namespace alouette
