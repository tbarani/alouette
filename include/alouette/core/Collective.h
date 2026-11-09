// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Collective.h
 * \brief The collective-safe validation checks (the 2026-10-18 audit, F07;
 *        the 2026-11-09 audit, A03): a pre-collective failure that can occur
 *        on one rank only becomes a uniform, catchable refusal on every rank.
 * \author Tommaso Barani
 */
#pragma once

#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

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
 *                 null: there is nothing to reduce over without it).
 * \return `""` when every rank passed; otherwise the first failing rank's
 *         message, prefixed `"rank <N>: "`, IDENTICAL on every rank.
 */
std::string collective_failure(bool local_ok, const std::string& message,
                               void* mpi_comm);

/**
 * \brief Run a rank-local callable and turn any exception it threw into a
 *        uniform, collective refusal BEFORE the next collective.
 *
 * The house rule-9 shape, made the easy one (the 2026-11-09 audit, A03): a
 * validation or constitutive call that can fail on ONE rank must not unwind
 * that rank while its peers walk into the next FFT or `MPI_Allreduce`. The
 * wrapper catches `std::exception`, reduces the verdict through
 * `collective_failure`, and throws a `std::runtime_error` carrying the first
 * failing rank's message on EVERY rank.
 *
 * A caller whose own message can name the failing rank must not catch the
 * exception before this call: the reduction is what makes the refusal
 * byte-identical everywhere. When `where` is non-empty it prefixes the
 * message; pass `""` when the callable's own exception text already names
 * the operation.
 *
 * COLLECTIVE: every rank of `mpi_comm` must call it, like the collectives it
 * protects.
 *
 * \tparam Fn The callable type (invoked with no arguments).
 * \param mpi_comm The communicator (the house's opaque `void*`; must not be
 *                 null: there is nothing to reduce over without it).
 * \param where    A prefix naming the operation, or `""`.
 * \param fn       The rank-local call to run.
 * \throws std::runtime_error When any rank's `fn` threw: the first failing
 *         rank's message, prefixed `"rank <N>: "` (and `where`, when given),
 *         IDENTICAL on every rank.
 */
template <class Fn>
void collective_guard(void* mpi_comm, const char* where, Fn&& fn) {
  bool local_ok = true;
  std::string local_message;
  try {
    std::forward<Fn>(fn)();
  } catch (const std::exception& error) {
    local_ok = false;
    const std::string reason(error.what());
    local_message = (where == nullptr || *where == '\0')
                        ? reason
                        : std::string(where) + ": " + reason;
  }
  const std::string failure =
      collective_failure(local_ok, local_message, mpi_comm);
  if (!failure.empty()) {
    throw std::runtime_error(failure);
  }
}

}  // namespace core
}  // namespace alouette
