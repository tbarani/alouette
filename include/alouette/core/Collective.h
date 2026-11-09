// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Collective.h
 * \brief The F07 collective-safe validation check
 *        (the 2026-10-18 audit, F07): a pre-collective validation
 *        that can fail on one rank only becomes a uniform, catchable refusal
 *        on every rank.
 * \author Tommaso Barani
 */
#pragma once

#include <string>

namespace alouette {
namespace core {

/**
 * \brief Reduce a local validation verdict over the communicator: return the
 *        first failure's message, or `""` when every rank passed.
 *
 * MUST be called by every rank of `mpi_comm` -- it is itself a collective,
 * like the FFT operations it precedes. The caller then throws its own
 * exception type, uniformly on every rank, before the next collective.
 *
 * Implementation: an `MPI_MAX` reduction over the failure flags decides
 * whether anyone failed; a rank-min reduction over `(failed ? rank : INT_MAX)`
 * finds the FIRST failing rank (deterministic across runs -- a "whoever wins
 * the reduction" message would not be); that rank's message length, then its
 * characters, are broadcast from it, so every rank returns the byte-identical
 * string `"rank <N>: <message>"`.
 *
 * \param local_ok True when THIS rank's validation passed.
 * \param message  This rank's refusal message (used only when `local_ok` is
 *                 false; the first failing rank's copy is the one broadcast).
 * \param mpi_comm The communicator (the house's opaque `void*`; must not be
 *                 null -- there is nothing to reduce over without it).
 * \return `""` when every rank passed; otherwise the first failing rank's
 *         message, prefixed `"rank <N>: "`, IDENTICAL on every rank.
 */
std::string collective_failure(bool local_ok, const std::string& message,
                               void* mpi_comm);

}  // namespace core
}  // namespace alouette
