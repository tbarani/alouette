// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Collective.h
 * \brief The F07 collective-safe validation gate
 *        (docs/CODE_AUDIT_2026-10-18.md F07): a pre-collective validation
 *        that can fail on one rank only becomes a uniform, catchable refusal
 *        on every rank.
 * \author Tommaso Barani
 *
 * THE POLICY. Validations that run BEFORE a collective (an FFT, a backend
 * construction, a global reduction) and inspect caller-supplied data can
 * fail on SOME ranks only -- a NaN in one rank's slab, an argument one rank
 * got wrong. Throwing there is not merely untidy: the failing rank unwinds
 * while its peers walk into the collective and block inside MPI, so the job
 * hangs until a wall clock kills it (measured pre-fix on `PhaseFieldMap`:
 * a 2-rank run that hung, exit 124 under `timeout`, one rank past its
 * refusal and the other inside heFFTe) or aborts with no rank naming the
 * cause. `collective_failure` reduces the local verdict FIRST; when any rank
 * failed, every rank receives the first failing rank's message and throws
 * its own exception before the collective is entered. One rank's bad input
 * becomes a uniform, catchable refusal that any caller can report.
 *
 * THE BOUNDARY. Only PRE-collective validations are coordinated. Truly
 * unrecoverable POST-collective failures -- an I/O error on one rank
 * half-way through a read, a malformed file detected after the collective
 * stream has started consuming -- are NOT converted: by the time they fire,
 * the peers may be past the last point where a coordinated refusal is still
 * reachable, and no boolean reduction re-synchronises a half-consumed
 * collective stream. They remain MPI's business (the error handler's job),
 * recorded rather than papered over. The same line excludes object-lifecycle
 * misuse (a moved-from object on some ranks only): that is a caller bug
 * outside the SPMD contract, and the peers need not even be inside the
 * function that detects it.
 *
 * THE COMMUNICATOR is the house's opaque `void*` (the sanctioned `MPI_Comm`
 * boundary), so this header keeps `mpi.h` out of the public surface;
 * Collective.cxx includes it. This is the `core/Anderson` precedent one
 * level up: a physics-free piece that the modules share lives in `core/`.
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
