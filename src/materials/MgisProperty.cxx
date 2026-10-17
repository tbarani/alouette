// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file MgisProperty.cxx
 * \brief The MFront material-property evaluator: implementation.
 * \author Tommaso Barani
 *
 * MgisProperty.h carries the contract; this file carries the refusals, each
 * pinned to a measured fact against this tfel 5.2.0-dev / MGIS master pair
 * (2026-10-17, the ThermalConductivity demonstrator).
 *
 * THE TWO HARD RULES (both from the house's silent-wrong list):
 *  - the out-of-bounds policy is ALWAYS the STRICT one, and
 *  - the output status is checked on EVERY call, status 0 only.
 * Measured: evaluating the demonstrator at T = 400 -- outside its declared
 * [300, 350] -- under the STRICT policy returns status -1 with a NaN value
 * and the property's own message ('T is over its upper bound
 * (400.000000>350)'). Accepting that value would silently extrapolate a
 * temperature-dependent law outside the range its author declared, which is
 * exactly the error class D12 exists to refuse.
 *
 * THE NAME IS THE COMPOUND ONE. MGIS loads a MaterialLaw by
 * `<Material>_<Law>` (measured: 'Alouette_ThermalConductivity'); a name the
 * library does not contain fails the load with MGIS's own message, wrapped
 * here with both paths named.
 *
 * THE EVALUATION IS POINTWISE AND COLLECTIVE-FREE: each rank evaluates its
 * own slab into a new Field, one `fct` call per voxel, in the x-fastest
 * (k, j, i) order the argument Fields are stored in. This path has no
 * MaterialDataManager -- the C entry point takes a bare, ORDERED argument
 * array -- so the caller's map keys are the only thing that can order it
 * right; that is why a key the property does not declare is refused (MGIS
 * would read the array positionally and never see the mistake), and why a
 * declared input the caller did not supply is refused rather than skipped.
 *
 * THE OTHER REFUSALS: argument fields of disagreeing extents (the output's
 * shape is fixed by them; a broadcast or a truncation would produce a
 * plausible-looking wrong field), any output status other than 0 (status 1
 * is 'computed but outside its declared usage bounds' -- still refused, the
 * silent-extrapolation argument again), and a non-finite computed value (a
 * NaN in a conductivity field poisons the cell solve invisibly).
 */
#include "alouette/materials/MgisProperty.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "MGIS/MaterialProperty/MaterialProperty.hxx"
#include "MGIS/MaterialProperty/OutOfBoundsPolicy.hxx"
#include "MGIS/MaterialProperty/OutputStatus.hxx"

namespace alouette {
namespace materials {

namespace {

/// The one out-of-bounds policy this adapter uses: an argument outside the
/// property's declared bounds is REFUSED, never extrapolated (D12). Pinned
/// by the out-of-bounds case of the mgis_property gate.
constexpr mgis::material_property::OutOfBoundsPolicy kStrictPolicy =
    mgis::material_property::OutOfBoundsPolicy::
        MGIS_MATERIALPROPERTY_STRICT_POLICY;

/// The only accepted output status: "the result has been correctly
/// evaluated" (OutputStatus.hxx). Status 1 is a computed-but-out-of-bounds
/// result and is refused with the same strictness as the negatives.
constexpr int kSuccessStatus = 0;

/**
 * \brief Load a material property, mapping MGIS's failure into the
 *        adapter's own message with both paths named.
 *
 * MGIS's loader raises for a missing library and for a missing property
 * (measured: `LibrariesManager::loadLibrary: library '...' could not be
 * loaded (...)` and `... can't load material property 'X' in library 'Y'`);
 * both are wrapped here so the refusal names the two strings the caller
 * actually passed.
 *
 * \param library_path  The property library (.so) path.
 * \param property_name The property's declared name (for a MaterialLaw
 *                      source, the compound `<Material>_<Law>`).
 * \return The loaded property description with a usable `fct`.
 * \throws std::runtime_error If MGIS refuses the load, or the loaded
 *         description carries no evaluation function.
 */
mgis::material_property::MaterialProperty load_property_or_throw(
    const std::string& library_path, const std::string& property_name) {
  mgis::material_property::MaterialProperty property;
  try {
    property = mgis::material_property::load(library_path, property_name);
  } catch (const std::exception& error) {
    throw std::runtime_error(
        "MgisProperty: failed to load material property '" + property_name +
        "' from '" + library_path + "': " + error.what());
  }
  if (property.fct == nullptr) {
    throw std::runtime_error(
        "MgisProperty: material property '" + property_name + "' in '" +
        library_path + "' has no evaluation function (fct is null)");
  }
  return property;
}

/**
 * \brief The declared input names of a property, comma-joined.
 *
 * \param inputs The declared inputs (declaration order).
 * \return The names in declaration order, or "(none)" for an empty list.
 */
std::string declared_input_names(const std::vector<std::string>& inputs) {
  std::string names;
  for (const auto& input : inputs) {
    if (!names.empty()) {
      names += ", ";
    }
    names += input;
  }
  return names.empty() ? "(none)" : names;
}

/**
 * \brief Render local extents for a refusal message.
 *
 * \param shape The (nx, ny, nz) extents.
 * \return The extents as "(nx, ny, nz)".
 */
std::string shape_text(const std::array<int, 3>& shape) {
  return "(" + std::to_string(shape[0]) + ", " + std::to_string(shape[1]) +
         ", " + std::to_string(shape[2]) + ")";
}

/**
 * \brief Render a voxel position for a refusal message.
 *
 * \param i The fast-axis index.
 * \param j The middle-axis index.
 * \param k The slow-axis index.
 * \return The position as "(i=..., j=..., k=...)".
 */
std::string voxel_text(int i, int j, int k) {
  return "(i=" + std::to_string(i) + ", j=" + std::to_string(j) +
         ", k=" + std::to_string(k) + ")";
}

/**
 * \brief Render the current call's argument values, named, for a refusal
 *        message.
 *
 * A status message alone usually does not say WHICH value went wrong when
 * the law has several inputs; the values are cheap to carry and turn a
 * field-wide refusal into a single-voxel diagnosis.
 *
 * \param names  The declared input names, parallel to `values`.
 * \param values The argument values of the failing call.
 * \return The values as "Name = value, ...", or "(none)".
 */
std::string argument_values_text(const std::vector<std::string>& names,
                                 const std::vector<mgis::real>& values) {
  std::string text;
  for (std::size_t c = 0; c != names.size(); ++c) {
    if (!text.empty()) {
      text += ", ";
    }
    text += names[c] + " = " +
            std::to_string(static_cast<double>(values[c]));
  }
  return text.empty() ? "(none)" : text;
}

/**
 * \brief Validate the caller's argument map against the property's declared
 *        inputs and return the extent all fields share.
 *
 * Three refusals, each replacing a silently-wrong alternative:
 *  - a key the property does not declare would be read positionally by
 *    MGIS against ITS order -- refused with the name quoted;
 *  - a declared input with no field would shift every later argument --
 *    refused naming the missing input and the declared list;
 *  - disagreeing extents would broadcast or truncate the output shape --
 *    refused naming both fields and both shapes.
 *
 * \param property       The loaded material property.
 * \param args_per_voxel The caller's per-voxel argument fields.
 * \return The shared (nx, ny, nz) extents of all argument fields.
 * \throws std::runtime_error On an undeclared key, a missing declared
 *         input, or disagreeing extents.
 */
std::array<int, 3> validate_argument_fields(
    const mgis::material_property::MaterialProperty& property,
    const std::map<std::string, Field<double>>& args_per_voxel) {
  const std::string& property_full_name = property.material_property;
  for (const auto& entry : args_per_voxel) {
    if (std::find(property.inputs.begin(), property.inputs.end(),
                  entry.first) == property.inputs.end()) {
      throw std::runtime_error(
          "MgisProperty: material property '" + property_full_name +
          "' declares no input named '" + entry.first + "'; declared inputs: " +
          declared_input_names(property.inputs));
    }
  }
  for (const auto& input : property.inputs) {
    if (args_per_voxel.find(input) == args_per_voxel.end()) {
      throw std::runtime_error(
          "MgisProperty: material property '" + property_full_name +
          "' declares the input '" + input +
          "' but no argument field was given for it; declared inputs: " +
          declared_input_names(property.inputs));
    }
  }
  const auto reference = args_per_voxel.begin()->second.shape3();
  for (const auto& entry : args_per_voxel) {
    const auto shape = entry.second.shape3();
    if (shape != reference) {
      throw std::runtime_error(
          "MgisProperty: argument fields '" + args_per_voxel.begin()->first +
          "' " + shape_text(reference) + " and '" + entry.first + "' " +
          shape_text(shape) +
          " have different extents; all argument fields of material property '" +
          property_full_name + "' must share one extent (it fixes the output)");
    }
  }
  return reference;
}

/**
 * \brief Compose the refusal message of a non-zero property output status.
 *
 * \param property  The loaded material property.
 * \param status    The output status of the failing call.
 * \param i, j, k   The failing voxel's position.
 * \param arguments The failing call's argument values.
 * \return The full refusal message: both paths, the status, the bounds
 *         status (with the flagged argument's rank when reported), the
 *         property's own message, the voxel and the argument values.
 */
std::string evaluation_failure_text(
    const mgis::material_property::MaterialProperty& property,
    const mgis::material_property::OutputStatus& status, int i, int j, int k,
    const std::vector<mgis::real>& arguments) {
  std::string message =
      "MgisProperty: material property '" + property.material_property +
      "' from '" + property.library + "' failed at " + voxel_text(i, j, k) +
      " with status " + std::to_string(status.status);
  if (status.bounds_status != 0) {
    // |bounds_status| is the rank (1-based) of the offending argument
    // (OutputStatus.hxx), which is what turns the property's own message
    // into a per-input diagnosis.
    message += " (bounds status " + std::to_string(status.bounds_status) +
               ", argument #" +
               std::to_string(std::abs(status.bounds_status)) + ")";
  }
  // The message buffer is a fixed-size char array filled by the generated
  // code; read it bounded so a missing terminator cannot over-read.
  const auto* const terminator =
      std::find(status.msg, status.msg + sizeof(status.msg), '\0');
  if (terminator != status.msg) {
    message += ": ";
    message.append(status.msg,
                   static_cast<std::size_t>(terminator - status.msg));
  }
  message += "; arguments: " + argument_values_text(property.inputs, arguments);
  return message;
}

}  // namespace

// The header carries the contract (parameters, refusals, ownership). The
// implementation: refuse an empty map (nothing would fix the output's
// extent), load, validate the argument map against the declared inputs,
// then one `fct` call per voxel in the x-fastest (k, j, i) order.
Field<double> evaluate_property(
    const std::string& library_path, const std::string& property_name,
    const std::map<std::string, Field<double>>& args_per_voxel) {
  if (args_per_voxel.empty()) {
    throw std::invalid_argument(
        "MgisProperty: no argument fields were given for material property '" +
        property_name +
        "'; at least one is needed to fix the output's extent");
  }
  const auto property = load_property_or_throw(library_path, property_name);
  const auto shape = validate_argument_fields(property, args_per_voxel);
  // Resolve each declared input's field ONCE, outside the voxel loop: the
  // arguments vector below is then filled positionally in the property's
  // own declaration order, which is the only order the C entry point
  // understands.
  std::vector<const Field<double>*> argument_fields;
  argument_fields.reserve(property.inputs.size());
  for (const auto& input : property.inputs) {
    argument_fields.push_back(&args_per_voxel.at(input));
  }
  Field<double> result(property.material_property, shape[0], shape[1], shape[2]);
  std::vector<mgis::real> arguments(property.inputs.size());
  const auto nargs = static_cast<mgis::size_type>(arguments.size());
  for (int k = 0; k != shape[2]; ++k) {
    for (int j = 0; j != shape[1]; ++j) {
      for (int i = 0; i != shape[0]; ++i) {
        for (std::size_t c = 0; c != arguments.size(); ++c) {
          arguments[c] =
              static_cast<mgis::real>(argument_fields[c]->host(i, j, k));
        }
        // A zero-initialised status: the property fills it, and every
        // byte the message does not overwrite is a terminator.
        mgis::material_property::OutputStatus status{};
        const auto value =
            property.fct(&status, arguments.data(), nargs, kStrictPolicy);
        if (status.status != kSuccessStatus) {
          throw std::runtime_error(evaluation_failure_text(
              property, status, i, j, k, arguments));
        }
        if (!std::isfinite(static_cast<double>(value))) {
          throw std::runtime_error(
              "MgisProperty: material property '" + property.material_property +
              "' from '" + property.library +
              "' produced a non-finite value at " + voxel_text(i, j, k) +
              "; arguments: " +
              argument_values_text(property.inputs, arguments));
        }
        result.host(i, j, k) = static_cast<double>(value);
      }
    }
  }
  return result;
}

}  // namespace materials
}  // namespace alouette
