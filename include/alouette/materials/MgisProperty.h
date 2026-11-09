// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file MgisProperty.h
 * \brief The MFront material-property evaluator: a compiled MaterialLaw
 *        (e.g. a temperature-dependent conductivity) evaluated per voxel
 *        into a local-slab field.
 * \author Tommaso Barani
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
