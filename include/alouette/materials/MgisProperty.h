// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file MgisProperty.h
 * \brief The MFront material-property evaluator: a compiled MaterialLaw
 *        (e.g. a temperature-dependent conductivity) evaluated per voxel
 *        into a local-slab field.
 * \author Tommaso Barani
 *
 * docs/DESIGN_M5_ELASTICITY.md D12 (and the M4 note's §11 amendment, which
 * points here): the thermal cell already accepts a lambda_voxels field;
 * THIS is the path that produces it from constitutive data. The
 * consumption is a PRECOMPUTE -- the cell itself is untouched (M4's closed
 * surface stays closed), and the nonlinear lambda(theta) outer iteration
 * is the recorded follow-up (note §9), not smuggled in here.
 *
 * The evaluation is pointwise (collective-free, the SPMD pattern: each
 * rank evaluates its own slab) with two hard rules from the house's
 * silent-wrong refusal list:
 *  - the out-of-bounds policy is ALWAYS STRICT: an MFront `@Bounds` or
 *    `@PhysicalBounds` violation is reported by the property's own output
 *    status and REFUSED here, never extrapolated silently -- a
 *    T0-varying law evaluated outside its declared range is exactly the
 *    class of silent-wrong this refuses (D12);
 *  - the output status is checked on EVERY call: status 0 only is
 *    accepted (1 = computed-but-out-of-usage-bounds, negatives = the
 *    documented failure classes), anything else throws with the status
 *    code and the property named.
 *
 * The arguments are caller-given per-voxel local-slab fields keyed by the
 * property's declared INPUT NAMES (e.g. "Temperature") -- D12's v1
 * surface, which covers the per-phase constant table case (evaluate at
 * per-phase temperatures) and the within-phase-varying case (a
 * non-uniform temperature field) in one form.
 *
 * MEASURED (2026-10-17, the ThermalConductivity demonstrator against this
 * exact pair): MGIS loads a MaterialLaw by its COMPOUND name
 * `<Material>_<Law>` (e.g. "Alouette_ThermalConductivity"), and an
 * argument outside the declared `@Bounds` under the STRICT policy returns
 * status -1 with a NaN value -- refused here, never propagated.
 *
 * This header is MGIS-type-free (the handle lives in the .cxx); it exists
 * only under ALOUETTE_WITH_MGIS=ON (D10).
 */
#pragma once

#include "alouette/core/Field.h"

#include <map>
#include <string>

namespace alouette {
namespace materials {

/**
 * \brief Evaluate an MFront material property per voxel into a new
 *        local-slab field.
 *
 * \param library_path    The material-property library (.so) path --
 *                        absolute (the tests pass the build-tree path,
 *                        D11).
 * \param property_name   The property's MGIS name -- for a MaterialLaw
 *                        source the COMPOUND `<Material>_<Law>` (e.g.
 *                        "Alouette_ThermalConductivity", measured).
 * \param args_per_voxel   The per-voxel argument fields keyed by the
 *                        property's declared input names. All fields must
 *                        share one extent (the output's shape).
 * \return The evaluated property as a new local-slab field of the same
 *         extent (the caller owns it).
 * \throws std::runtime_error On a failed library/property load, an input
 *         name the property does not declare (the name quoted), argument
 *         fields of disagreeing extents (a named refusal -- broadcasting
 *         would poison the field invisibly), an out-of-bounds argument
 *         (the STRICT policy, the value and the property's declared
 *         bounds in the message), or any non-zero output status (the
 *         status code named).
 */
Field<double> evaluate_property(
    const std::string& library_path, const std::string& property_name,
    const std::map<std::string, Field<double>>& args_per_voxel);

}  // namespace materials
}  // namespace alouette
