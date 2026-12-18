// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file verification_report.h
 * \brief Machine-readable verification results, in the schema spec §13 asks for.
 * \author Tommaso Barani
 *
 * The specification requires results written with a fixed set of fields
 * (test_id, model_representation, integrator, backend, grid, domain, mpi_ranks,
 * timestep, final_time, error_L2, error_Linf, mass_drift,
 * constitutive_residual, observed_order, tolerance, status), plus the revision,
 * configuration, dependency versions and commands.
 *
 * WHY A HEADER AND NOT A PARSER. The alternative is to scrape the tests' printed
 * output, which is exactly the kind of thing that silently rots: a changed
 * printf breaks the report and the report still looks fine. The tests emit their
 * own records, in one place, with the numbers they actually measured.
 *
 * The emitter is a NO-OP unless ALOUETTE_M3_RESULTS names a file, so an ordinary
 * `ctest` run is unchanged and writes nothing. `scripts/report_m3.sh` sets it.
 *
 * Format: one JSON object per line (JSON Lines). That is append-only, so
 * several tests can write to the same file without coordinating, and a truncated
 * run still leaves valid records. No dependency: this is stdlib only, matching
 * the rest of the verification layer.
 *
 * A field left unset is written as `null`, NOT as a sentinel number. A sentinel
 * would be indistinguishable from a measurement, and "not measured" is a
 * different claim from "measured as zero" -- the distinction the specification
 * cares about when it says not to mark untested things as passed.
 */
#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace report {

/// \brief One verification record. Unset numerics are NaN and serialise to null.
struct Result {
  std::string test_id;                     ///< e.g. "m3.mms".
  std::string status{"pass"};              ///< pass | fail | skipped | untested.
  std::string model_representation;        ///< e.g. "phi-c (Option A)".
  /// The time integrator that produced the numbers.
  std::string integrator{"stabilized_semi_implicit"};
  /// The FFT backend. Defaulted, because every M3 test runs through heFFTe and
  /// an empty field would read as "not measured" when it is in fact known.
  std::string backend{"heffte+fftw3 (c2c)"};
  std::string grid;                        ///< e.g. "32x32".
  std::string domain;                      ///< e.g. "2pi x 2pi".
  /// Number of MPI ranks the measurement ran on.
  int mpi_ranks{1};
  /// dt of the measurement.
  double timestep{std::nan("")};
  /// Physical time the measurement was taken at.
  double final_time{std::nan("")};
  /// L2 error against the reference, where the test defines one.
  double error_L2{std::nan("")};
  /// Linf error against the reference.
  double error_Linf{std::nan("")};
  /// Change in the conserved quantity over the run.
  double mass_drift{std::nan("")};
  /// Worst constitutive inconsistency measured.
  double constitutive_residual{std::nan("")};
  /// log2[E(dt)/E(dt/2)], where a convergence is measured.
  double observed_order{std::nan("")};
  /// The tolerance the test checked against.
  double tolerance{std::nan("")};
  std::string note;                        ///< Free text: what, and why.
};

/// \brief Serialise a double, or `null` when it is unset (NaN).
/// \param v The value.
/// \return A JSON literal.
inline std::string num(double v) {
  if (std::isnan(v)) {
    return "null";
  }
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.17g", v);
  return buf;
}

/// \brief Escape the characters that would break the JSON string.
/// \param s The raw text.
/// \return The escaped text.
inline std::string esc(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += c;
        }
    }
  }
  return out;
}

/// \brief Append one record to `$ALOUETTE_M3_RESULTS`.
///
/// No-op when the variable is unset, so an ordinary test run writes nothing.
/// Rank 0 only: the numbers reported are global reductions, and duplicating them
/// per rank would make the report unusable (the same defect the CLI had).
///
/// \param r The record.
/// \param rank This process's rank in MPI_COMM_WORLD.
inline void record(const Result& r, int rank = 0) {
  const char* path = std::getenv("ALOUETTE_M3_RESULTS");
  if (path == nullptr || rank != 0) {
    return;
  }
  std::FILE* f = std::fopen(path, "a");
  if (f == nullptr) {
    return;  // reporting must never fail a test
  }
  std::fprintf(
      f,
      "{\"test_id\":\"%s\",\"model_representation\":\"%s\","
      "\"integrator\":\"%s\",\"backend\":\"%s\",\"grid\":\"%s\","
      "\"domain\":\"%s\",\"mpi_ranks\":%d,\"timestep\":%s,\"final_time\":%s,"
      "\"error_L2\":%s,\"error_Linf\":%s,\"mass_drift\":%s,"
      "\"constitutive_residual\":%s,\"observed_order\":%s,\"tolerance\":%s,"
      "\"status\":\"%s\",\"note\":\"%s\"}\n",
      esc(r.test_id).c_str(), esc(r.model_representation).c_str(),
      esc(r.integrator).c_str(), esc(r.backend).c_str(), esc(r.grid).c_str(),
      esc(r.domain).c_str(), r.mpi_ranks, num(r.timestep).c_str(),
      num(r.final_time).c_str(), num(r.error_L2).c_str(),
      num(r.error_Linf).c_str(), num(r.mass_drift).c_str(),
      num(r.constitutive_residual).c_str(), num(r.observed_order).c_str(),
      num(r.tolerance).c_str(), esc(r.status).c_str(), esc(r.note).c_str());
  std::fclose(f);
}

}  // namespace report
