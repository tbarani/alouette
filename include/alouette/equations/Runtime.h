// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file Runtime.h
 * \brief Strict versioned runtime equation JSON converter, normalizer, and
 *        execution-plan reporter (composable equations, P8a).
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/equations/EquationSystem.h"

#include <cstdint>
#include <string>

namespace alouette {

/// Runtime equation JSON syntax version implemented by this converter.
inline constexpr int kRuntimeEquationJsonVersion = 1;

/// Unified upper bound for index values in every pre-validation macro
/// expansion form: `"for"` bounds, `"{start..end}"` range shorthand, and
/// `sum(...)` ranges all accept non-negative indices up to this value.
/// Kept well below INT64_MAX so range-count arithmetic (`end - start + 1`)
/// and expansion-loop increments cannot overflow.
inline constexpr std::int64_t kMaxMacroIndex = 1000000;

/**
 * \brief Convert a versioned runtime equation description into a builder.
 *
 * \par Scope
 * \p text is the INNER "equationSystem" object of a "problems[i].model"
 * entry, not the enclosing problem fragment. The runtime description is
 * exclusive with the named, plugin, and "jit_spec" model forms; that
 * exclusivity is enforced by the caller (CLI/Python frontends), not here.
 * The syntax never overloads codegen Schema v2 and exposes no internal PODs.
 *
 * \par Runtime equation JSON syntax (version kRuntimeEquationJsonVersion)
 * The document is one JSON object. Unknown keys are rejected at every level,
 * duplicate object keys are rejected, and all numbers must be finite.
 *
 * \verbatim
 * {
 *   "version": 1,                     // required, the integer 1 (floating 1.0 is rejected)
 *   "name": "open_ch",                // required identifier
 *   "parameters": {"rate": 0.02},     // optional: identifier -> finite number
 *   "energyPolicy": "diagnostic",     // optional: none|diagnostic|dissipation
 *   "fields": [ ... ],                // required, non-empty array
 *   "derived": {"mu": {"expr": "..."}}, // optional expression-derived values
 *   "bulkLaws": [ ... ],              // optional named bulk energy laws
 *   "equations": [ ... ]              // required, non-empty array
 * }
 * \endverbatim
 *
 * Scalars. Where the C++ API takes a ScalarRef (term coefficient/mobility/kappa,
 * law scale/gamma, equation timeCoefficient) the JSON value is a finite number
 * (literal) or a string naming a declared parameter. Where the C++ API takes a
 * plain double (field stabilization/gradientCoeff, transport reference,
 * parameter values) only a finite number is accepted.
 *
 * Fields. Entries accept name (required identifier), role
 * ("evolved"|"input", default "evolved"), layout
 * ("nonconserved"|"conserved", default "nonconserved"), stabilization and
 * gradientCoeff (numbers, default 0, evolved fields only). Canonical slot order
 * is NOT JSON order: resolve() places nonconserved fields first, so an input
 * listed after a conserved evolved field still receives the lower slot.
 * System field roles allocate no extra state; frontends bind these names to
 * their own field configuration, which owns initial data and history.
 *
 * Derived. Entries are {"expr": "<scalar expression>"}; expression syntax is
 * validated by resolve(). Law-backed derived values are not exposed in v1.
 *
 * Bulk laws. Top-level entries require id plus kind:
 * - "double_well_zero_one": field, optional scale (barrier W, default 1)
 * - "symmetric_double_well": field, optional scale (default 1);
 *   f(u) = scale * (u^2 - 1)^2 / 4
 * - "multi_phase_barrier": fields (1..64 distinct), optional scale (default 1)
 *   and gamma (default 1.5)
 * "grand_potential_parabolic" is gated: assemble GP systems with the C++
 * grandPotential recipe instead.
 *
 * Terms reference a law by "bulkLaw": "<id>" or declare one inline:
 * "bulkLaw": {"kind": ..., ...}. An inline single-field law without
 * "field" defaults to the term context (recipe target or varField). Inline
 * laws without an explicit "id" receive the generated id "f_<field>" (or
 * "f_<f0>_<f1>" for multi-field laws); identical inline declarations share
 * one registered law, and id collisions are rejected -- declare shared laws in
 * top-level "bulkLaws" with explicit ids. Parameters resolve from the single
 * top-level "parameters" scope; duplicate sources of truth are rejected.
 *
 * Equations. Entries accept target (required evolved field), timeCoefficient
 * (scalar, default 1), balance ("auto"|"closed"|"driven", default
 * "auto"), and rhs (required non-empty array of terms).
 *
 * Term kinds (objects with "kind" plus the listed keys):
 * - "self_diffusion": coefficient (required), optional kappa, optional sign
 * - "biharmonic": coefficient (required), optional kappa, optional sign
 * - "reaction": expr (required), optional deps, optional sign
 * - "transport": input (required field), expr (required), optional reference
 *   (number, default 0), optional sign
 * - "scaled_laplacian": coefficient, expr, optional deps, optional sign
 * - "bulk_derivative": coefficient, bulkLaw, varField, optional sign
 * - "scaled_laplacian_bulk_derivative": same keys as "bulk_derivative"
 * - "cahn_hilliard" (recipe): mobility, kappa, bulkLaw
 * - "allen_cahn" (recipe): mobility, kappa, bulkLaw
 *
 * sign is 1 or -1 (default 1) and negates the contribution. Recipes expand to
 * the RHS contributions of the matching C++ recipe only -- they never add a
 * time term -- and declare the recipe kappa as the target's gradient energy
 * (conflicts with an explicit field gradientCoeff are rejected by resolve()).
 * Heat is expressed as timeCoefficient (capacity) plus a "self_diffusion"
 * term (conductivity); there is no "heat" kind. GP and thermal recipe kinds
 * are gated in v1.
 *
 * \par Validation split
 * The converter enforces syntax, versions, and cross-references (unknown keys,
 * fields, parameters, laws, dependencies) with resolve()-style error paths such
 * as "equations[0].rhs[1].coefficient". Physics validation (balance
 * compatibility, coefficient signs, gradient-energy conflicts, group capacity)
 * remains in resolve(), whose paths index the EXPANDED contribution list (one
 * recipe term occupies two entries).
 *
 * \par Ordering
 * Top-level "bulkLaws" register in array order; inline laws register in first
 * appearance order (equation array order, then rhs order) after all top-level
 * laws. Field slots follow resolve() canonical layout order, never JSON order.
 *
 * \par Index expansions (pre-validation)
 * Repetitive multi-field systems may use three deterministic shorthands,
 * expanded before validation and emitted in expanded form by
 * `normalizeEquationJson`:
 * - `"for": {"i": [start, end]}` on an entry in `"fields"` or `"equations"`
 *   repeats that entry for integer `k` in `[start, end]`, replacing `{i}` in
 *   nested string values.
 * - `"prefix{start..end}suffix"` inside `"bulkLaws[*].fields"`, inline
 *   `bulkLaw.fields`, or `"deps"` expands in place to the indexed identifiers.
 * - `sum(i=start..end: body)` inside `"derived[*].expr"` or
 *   `"equations[*].rhs[*].expr"` expands to `((body_start) + ... + (body_end))`,
 *   replacing `{i}` in `body`. A body may not contain another `sum(...)`
 *   macro; nesting is rejected explicitly.
 *
 * All three forms share one index limit: bounds are non-negative integers no
 * larger than `kMaxMacroIndex`, with `start <= end`, and JSON unsigned values
 * beyond INT64_MAX are rejected explicitly instead of wrapping. Expansions are
 * additionally capped by the target capacity -- `kMaxEquationFields` entries
 * for `"fields"`, `"equations"`, and each `sum(...)` range (at most 16
 * `sum(...)` macros per expression), `kMaxBulkLawFields` for law field lists,
 * and `kMaxEquationExprVars` for `"deps"`.
 *
 * \param text JSON text of the inner "equationSystem" object.
 * \return Mutable builder; call resolve() to validate physics and snapshot.
 * \throws std::invalid_argument On any syntax, version, or cross-reference
 *         error.
 */
EquationSystem equationSystemFromJson(const std::string& text);

/**
 * \brief Return the canonical normalized form of a runtime equation description.
 *
 * The result is strict version-1 syntax with sorted keys, all numbers emitted
 * as finite doubles, and entry-level defaults filled in (field
 * role/layout/stabilization/gradientCoeff, equation timeCoefficient/balance,
 * term sign/reference, law scale/gamma, inline-law field). Recipes and inline
 * laws are preserved, not expanded, and generated law ids are NOT written into
 * the normalized form.
 *
 * Two deliberate exceptions: an absent "energyPolicy" stays absent (absence
 * means auto-derivation in resolve(), which differs from explicit "none"),
 * and absent or empty optional containers ("parameters", "derived",
 * "bulkLaws") stay absent.
 *
 * The function is idempotent (normalize(normalize(x)) == normalize(x)) and
 * semantics-preserving: resolve(equationSystemFromJson(normalize(x))) is
 * canonically equal to resolve(equationSystemFromJson(x)).
 *
 * \param text JSON text of the inner "equationSystem" object.
 * \return Compact canonical JSON text with sorted keys.
 * \throws std::invalid_argument On the same errors as equationSystemFromJson.
 */
std::string normalizeEquationJson(const std::string& text);

/**
 * \brief Report the execution plan of a resolved system as JSON.
 *
 * The report (formulation "equation_plan_v1") is distinct from both the user
 * input and the normalized runtime definition: it describes the RESOLVED
 * system -- canonical slots and partitions, per-field operator needs
 * (needsGradient/needsLaplacian/hasFlux), resolved parameters, bulk laws with
 * field slots, per-equation time coefficient, balance, linear k^2/k^4 splits,
 * density multiplier groups, ordered RHS contributions with resolved
 * coefficients, read/write field lists, execution capabilities, and the
 * physics fingerprint. The canonical "equation_system_v1" definition is not
 * repeated here; it stays available through ResolvedSystem::physicsDefinition().
 *
 * \param resolved Immutable resolved system snapshot.
 * \return Compact JSON report with sorted keys.
 */
std::string equationPlanJson(const ResolvedSystem& resolved);

}  // namespace alouette
