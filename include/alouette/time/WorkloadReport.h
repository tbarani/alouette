// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file WorkloadReport.h
 * \brief Source-derived solver workload and memory accounting.
 * \author Tommaso Barani
 */
#pragma once

#include <cstddef>
#include <string>

namespace alouette {

/**
 * \brief Reproducible accounting of a solver's OWN storage and transforms.
 *
 * This is a preflight report, not a benchmark: every number is derived from
 * the constructed solver's actual buffer extents and the model's declared
 * capabilities, so the same configuration produces the same report on every
 * run and every rank count (apart from the explicitly per-rank fields).
 *
 * WHAT IS COUNTED. The real state buffers (`u`, the band-limited copy, the
 * nonlinear density and the source), the four spectral buffers per field,
 * the shared spectral scratch/metadata, the derivative slabs and the flux
 * slabs the constructor actually allocated, plus the scheme's own history
 * (the ABM history is the only extra allocation today). The transform counts
 * follow the same source: one forward and one inverse per field for the state,
 * one inverse for the band-limited field, one forward for the nonlinearity,
 * `dim + 1` inverses per field when the model declares gradients, and `dim`
 * forwards per field that declares a flux, and one forward per field when
 * a model has an analytic source. A corrector iteration repeats the
 * whole advance, so it multiplies the per-advance counts.
 *
 * WHAT IS NOT COUNTED. heFFTe's plans and internal workspace, MPI buffers,
 * allocator overhead, output and checkpoint staging, the model's own storage,
 * and any caller-owned array. CUDA explicitly allocated FFT workspace and
 * restart/transfer payloads are reported separately, not added to the total.
 * Those are real costs; the measured RSS gate in
 * `tests/test_workload_report.cxx` reports the envelope they add rather than
 * pretending this estimate is the process footprint.
 *
 * The struct is a plain value so a caller can print it, serialize it, or
 * compare two configurations without touching the solver again.
 */
struct SolverWorkload {
  /// Integration scheme name, from the solver's checkpoint metadata.
  std::string scheme;
  /// Number of evolved fields.
  int n_fields = 0;
  /// Derivative dimension the solver would use (2 for a 2D grid, 3 for 3D).
  int derivative_dim = 0;
  /// Whether the model declared `needsGradients()` and the slabs exist.
  bool needs_gradients = false;
  /// Number of fields that declare `hasFlux()`.
  int flux_fields = 0;
  /// Inner updates per outer `step()` (never zero; 0 is treated as 1).
  int substeps = 1;
  /// Corrector iterations per advance (0 for the single-step scheme).
  int corrector_steps = 0;

  /// Global cell count, Nx*Ny*Nz.
  std::size_t global_cells = 0;
  /// This rank's real (inbox) cell count.
  std::size_t local_real_cells = 0;
  /// This rank's stored spectral (outbox) mode count.
  std::size_t local_spectral_modes = 0;

  /// Bytes in the four real state buffers per field.
  std::size_t state_real_bytes = 0;
  /// Bytes in the four complex spectral buffers per field.
  std::size_t state_spectral_bytes = 0;
  /// Bytes in shared spectral scratch, including cached CUDA spectral metadata when present.
  std::size_t shared_spectral_bytes = 0;
  /// Bytes in the gradient and Laplacian slabs (zero without gradients).
  std::size_t derivative_bytes = 0;
  /// Bytes in the flux slabs (zero without a flux field).
  std::size_t flux_bytes = 0;
  /// Bytes in the scheme's own history (ABM only today).
  std::size_t scheme_history_bytes = 0;
  /// Solver field residency ("host" or "device").
  std::string execution = "host";
  /// Explicit CUDA FFT scratch and workspace, separate from totalBytes().
  std::size_t cuda_fft_workspace_bytes = 0;
  /// Logical bytes in all live state fields, or one full-state transfer on CUDA.
  std::size_t state_payload_bytes = 0;
  /// Peak additional Host payload while staging a CUDA checkpoint read.
  std::size_t cuda_restart_host_staging_bytes = 0;
  /// Additional CUDA payload allocated before publishing a restored state.
  std::size_t cuda_restart_candidate_bytes = 0;

  /// State forwards per advance (one per field).
  std::size_t state_forward = 0;
  /// Band-limited-state inverses per advance (one per field).
  std::size_t band_limit_inverse = 0;
  /// Nonlinear-density forwards per advance (one per field).
  std::size_t nonlinear_forward = 0;
  /// State inverses per advance (one per field).
  std::size_t state_inverse = 0;
  /// Derivative inverses per advance (`dim + 1` per field with gradients).
  std::size_t derivative_inverse = 0;
  /// Flux forwards per advance (`dim` per field with a flux).
  std::size_t flux_forward = 0;
  /// Analytic source forwards per advance.
  std::size_t source_forward = 0;

  /// True when assembled grouped-density execution is active.
  bool grouped_density = false;
  /// Number of executed density multiplier groups (zero for legacy paths).
  std::size_t density_groups = 0;
  /// True when R2C substepping hoists state forward/inverse outside substeps.
  bool hoist_substep_state_fft = false;

  /**
   * \brief Total solver-owned bytes, the sum of the six byte categories.
   * \return The sum in bytes.
   */
  std::size_t totalBytes() const;
  /**
   * \brief Transforms in one `advance()` call, without corrector iterations.
   * \return The sum of the transform categories.
   */
  std::size_t transformsPerAdvance() const;
  /**
   * \brief Transforms in one outer `step()`, including substeps and correctors.
   * \return `substeps * (1 + corrector_steps) * transformsPerAdvance()`.
   */
  std::size_t transformsPerStep() const;
  /**
   * \brief Stage transforms executed inside one `computeNhat()` evaluation.
   * \return Band-limit inverses + nonlinear/derivative/flux/source transforms.
   */
  std::size_t stageTransformsPerEvaluation() const;
  /**
   * \brief Exact executed transforms in one outer `step()`.
   *
   * Accounts for R2C substep state-FFT hoisting, repeated ABM corrector
   * evaluations, and ABM prescribed-source caching when `corrector_steps >= 2`.
   *
   * \return Exact total FFT calls executed by one `step()`.
   */
  std::size_t exactTransformsPerStep() const;
};

/**
 * \brief Render the report as deterministic human-readable text.
 *
 * The formatting uses the classic locale and fixed precision, so two identical
 * reports produce byte-identical text on any machine.
 *
 * \param report The report to render.
 * \return The text, ending in a newline.
 */
std::string formatWorkloadReport(const SolverWorkload& report);

/**
 * \brief Render the report as deterministic JSON.
 *
 * The schema is `alouette-solver-workload`, version 1. The `excluded` array
 * names the costs the estimate deliberately leaves out.
 *
 * \param report The report to render.
 * \return The JSON text, without a trailing newline.
 */
std::string workloadReportJson(const SolverWorkload& report);

}  // namespace alouette
