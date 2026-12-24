// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file sim_run.cxx
 * \brief Unified multiphysics CLI driver (`alouette run`) and physics queries.
 * \author Tommaso Barani
 */

#include "sim_run.h"

#include "Arguments.h"
#include "CliCommon.h"
#include "PeriodicRunner.h"
#include "../core/MpiComm.h"
#include "../fft/PencilBoxes.h"
#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/BuildInfo.h"
#include "alouette/core/Coefficient.h"
#include "alouette/core/Collective.h"
#include "alouette/core/Execution.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/ScalarExpr.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "alouette/models/FissionGas.h"
#include "alouette/models/Model.h"
#include "alouette/models/PhysicsIdentity.h"
#include "alouette/models/ThermalPhaseField.h"
#include "alouette/physics/PhysicsPlugin.h"
#include "alouette/problems/BoundaryCondition.h"
#include "alouette/problems/BoundaryEvolutionProblem.h"
#include "alouette/problems/Coupling.h"
#include "alouette/problems/HomogenizationProblem.h"
#include "alouette/problems/PostProcessing.h"
#include "alouette/problems/Problem.h"
#include "alouette/problems/SpectralEvolutionProblem.h"
#include "alouette/problems/SteadyConductionProblem.h"

#include "free_energy_registry.h"

#include <nlohmann/json.hpp>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace alouette::cli {
namespace {

constexpr int kDefaultPicardMaxIters = 10;
constexpr double kDefaultPicardRtol = 1e-6;
constexpr unsigned kDefaultNoiseSeed = 12345u;
constexpr double kDefaultNoiseAmp = 0.1;
constexpr double kDefaultTanhWidth = 1.0;
constexpr int kJsonIndent = 2;

void print_sim_run_usage(FILE* stream) {
  std::fprintf(
      stream,
      "usage: alouette run <config.json> [options]\n"
      "   or: alouette run --config <config.json> [options]\n"
      "\n"
      "options:\n"
      "  --config <json>                configuration JSON path\n"
      "  --set <key.path=value>         repeatable dotted JSON override\n"
      "  --steps <N>                    override coupling.steps\n"
      "  --dt <val>                     override coupling.dt\n"
      "  --out <dir>                    override outputs.dir\n"
      "  --restart <file.h5>            restart FieldState from HDF5 checkpoint\n"
      "  --jit                          opt in to inline jit_spec compilation\n"
      "  --dry-run                      validate config and exit without stepping\n"
      "  --execution host|device|cuda   execution backend (default host; GPU %s)\n"
      "  --device-transport staged|aware (alias --cuda-transport)\n"
      "  --device-share-device          (alias --cuda-share-device)\n"
      "  --help, -h                     show this message\n",
      alouette::device_execution_compiled() ? "compiled" : "not compiled");
}

void print_sim_run_usage_stderr() { print_sim_run_usage(stderr); }

void print_list_physics_usage(FILE* stream) {
  std::fprintf(stream,
               "usage: alouette --list-physics\n"
               "  lists built-in, generated, and registered physics models.\n");
}

void print_list_physics_usage_stderr() { print_list_physics_usage(stderr); }

void print_describe_physics_usage(FILE* stream) {
  std::fprintf(stream,
               "usage: alouette --describe <physics-name>\n"
               "  prints canonical JSON metadata for the named physics model.\n");
}

void print_describe_physics_usage_stderr() {
  print_describe_physics_usage(stderr);
}

void require_object(const nlohmann::json& value, const std::string& where) {
  if (!value.is_object()) {
    throw std::invalid_argument(where + " must be a JSON object");
  }
}

void require_known_keys(const nlohmann::json& obj,
                        std::initializer_list<const char*> allowed,
                        const std::string& where) {
  require_object(obj, where);
  for (auto it = obj.begin(); it != obj.end(); ++it) {
    bool found = false;
    for (const char* key : allowed) {
      if (it.key() == key) {
        found = true;
        break;
      }
    }
    if (!found) {
      throw std::invalid_argument(where + ": unknown key '" + it.key() + "'");
    }
  }
}

double require_finite_json_number(const nlohmann::json& value,
                                  const std::string& where) {
  if (!value.is_number()) {
    throw std::invalid_argument(where + " must be a number");
  }
  const double num = value.get<double>();
  if (!std::isfinite(num)) {
    throw std::invalid_argument(where + " must be finite");
  }
  return num;
}

double require_positive_json_number(const nlohmann::json& value,
                                    const std::string& where) {
  const double num = require_finite_json_number(value, where);
  if (!(num > 0.0)) {
    throw std::invalid_argument(where + " must be > 0");
  }
  return num;
}

double require_nonnegative_json_number(const nlohmann::json& value,
                                       const std::string& where) {
  const double num = require_finite_json_number(value, where);
  if (num < 0.0) {
    throw std::invalid_argument(where + " must be >= 0");
  }
  return num;
}

int require_positive_json_int(const nlohmann::json& value,
                              const std::string& where) {
  if (!value.is_number_integer() && !value.is_number_unsigned()) {
    throw std::invalid_argument(where + " must be an integer");
  }
  const long long v = value.get<long long>();
  if (v < 1 || v > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(where + " must be a positive 32-bit integer");
  }
  return static_cast<int>(v);
}

long require_nonnegative_json_long(const nlohmann::json& value,
                                   const std::string& where) {
  if (!value.is_number_integer() && !value.is_number_unsigned()) {
    throw std::invalid_argument(where + " must be an integer");
  }
  const long long v = value.get<long long>();
  if (v < 0 || v > std::numeric_limits<long>::max()) {
    throw std::invalid_argument(where + " must be a non-negative integer");
  }
  return static_cast<long>(v);
}

unsigned require_json_seed(const nlohmann::json& value,
                           const std::string& where) {
  if (!value.is_number_integer() && !value.is_number_unsigned()) {
    throw std::invalid_argument(where + " must be a non-negative integer");
  }
  const unsigned long long v = value.get<unsigned long long>();
  if (v > std::numeric_limits<unsigned>::max()) {
    throw std::invalid_argument(where + " exceeds unsigned integer range");
  }
  return static_cast<unsigned>(v);
}

std::string require_nonempty_string(const nlohmann::json& value,
                                    const std::string& where) {
  if (!value.is_string()) {
    throw std::invalid_argument(where + " must be a string");
  }
  const std::string text = value.get<std::string>();
  if (text.empty()) {
    throw std::invalid_argument(where + " must not be empty");
  }
  return text;
}

std::vector<std::string> require_string_array(const nlohmann::json& value,
                                              const std::string& where,
                                              bool allow_empty) {
  if (!value.is_array()) {
    throw std::invalid_argument(where + " must be an array of strings");
  }
  if (!allow_empty && value.empty()) {
    throw std::invalid_argument(where + " must not be empty");
  }
  std::vector<std::string> out;
  out.reserve(value.size());
  for (std::size_t i = 0; i < value.size(); ++i) {
    out.push_back(require_nonempty_string(
        value[i], where + "[" + std::to_string(i) + "]"));
  }
  return out;
}

bool parse_strict_int64(const std::string& text, long long& out) noexcept {
  if (text.empty()) {
    return false;
  }
  long long value = 0;
  const char* begin = text.data();
  const char* end = text.data() + text.size();
  const auto res = std::from_chars(begin, end, value);
  if (res.ec != std::errc{} || res.ptr != end) {
    return false;
  }
  out = value;
  return true;
}

bool parse_strict_double(const std::string& text, double& out) noexcept {
  if (text.empty()) {
    return false;
  }
  double value = 0.0;
  const char* begin = text.data();
  const char* end = text.data() + text.size();
  const auto res =
      std::from_chars(begin, end, value, std::chars_format::general);
  if (res.ec != std::errc{} || res.ptr != end || !std::isfinite(value)) {
    return false;
  }
  out = value;
  return true;
}

bool parse_strict_bool(const std::string& text, bool& out) noexcept {
  if (text == "true" || text == "1") {
    out = true;
    return true;
  }
  if (text == "false" || text == "0") {
    out = false;
    return true;
  }
  return false;
}

nlohmann::json parse_override_value(const nlohmann::json& existing,
                                    const std::string& raw,
                                    const std::string& path) {
  if (existing.is_boolean()) {
    bool b = false;
    if (!parse_strict_bool(raw, b)) {
      throw std::invalid_argument("--set " + path +
                                  ": expected boolean (true/false/1/0), got '" +
                                  raw + "'");
    }
    return b;
  }
  if (existing.is_number_integer() || existing.is_number_unsigned()) {
    long long v = 0;
    if (!parse_strict_int64(raw, v)) {
      throw std::invalid_argument("--set " + path +
                                  ": expected integer, got '" + raw + "'");
    }
    if (existing.is_number_unsigned() && v >= 0) {
      return static_cast<std::uint64_t>(v);
    }
    return v;
  }
  if (existing.is_number_float()) {
    double d = 0.0;
    if (!parse_strict_double(raw, d)) {
      throw std::invalid_argument("--set " + path +
                                  ": expected finite number, got '" + raw +
                                  "'");
    }
    return d;
  }
  if (existing.is_string()) {
    return raw;
  }
  if (existing.is_null()) {
    bool b = false;
    long long iv = 0;
    double dv = 0.0;
    if (parse_strict_bool(raw, b) && (raw == "true" || raw == "false")) {
      return b;
    }
    if (parse_strict_int64(raw, iv)) {
      return iv;
    }
    if (parse_strict_double(raw, dv)) {
      return dv;
    }
    return raw;
  }
  throw std::invalid_argument("--set " + path +
                              ": cannot override JSON object or array with a "
                              "scalar value");
}

std::vector<std::string> split_dotted_path(const std::string& path) {
  if (path.empty()) {
    throw std::invalid_argument("--set: key path must not be empty");
  }
  std::vector<std::string> segments;
  std::size_t start = 0;
  while (start <= path.size()) {
    const std::size_t dot = path.find('.', start);
    const std::size_t len =
        (dot == std::string::npos) ? (path.size() - start) : (dot - start);
    if (len == 0) {
      throw std::invalid_argument("--set '" + path +
                                  "': empty segment in dotted key path");
    }
    segments.push_back(path.substr(start, len));
    if (dot == std::string::npos) {
      break;
    }
    start = dot + 1;
  }
  return segments;
}

void apply_json_override(nlohmann::json& root, const std::string& expr) {
  const std::size_t eq = expr.find('=');
  if (eq == std::string::npos) {
    throw std::invalid_argument("--set '" + expr +
                                "': expected <key.path=value>");
  }
  const std::string key_path = expr.substr(0, eq);
  const std::string raw_value = expr.substr(eq + 1);
  const std::vector<std::string> segments = split_dotted_path(key_path);

  nlohmann::json* node = &root;
  for (std::size_t i = 0; i < segments.size(); ++i) {
    const std::string& seg = segments[i];
    const bool is_leaf = (i + 1 == segments.size());
    if (node->is_object()) {
      const auto it = node->find(seg);
      if (it == node->end()) {
        throw std::invalid_argument("--set '" + key_path + "': unknown key '" +
                                    seg + "'");
      }
      if (is_leaf) {
        *it = parse_override_value(*it, raw_value, key_path);
        return;
      }
      node = &(*it);
    } else if (node->is_array()) {
      long long idx = -1;
      if (!parse_strict_int64(seg, idx) || idx < 0 ||
          static_cast<std::size_t>(idx) >= node->size()) {
        throw std::invalid_argument("--set '" + key_path +
                                    "': invalid array index '" + seg + "'");
      }
      nlohmann::json& elem = (*node)[static_cast<std::size_t>(idx)];
      if (is_leaf) {
        elem = parse_override_value(elem, raw_value, key_path);
        return;
      }
      node = &elem;
    } else {
      throw std::invalid_argument("--set '" + key_path +
                                  "': cannot traverse through scalar key '" +
                                  seg + "'");
    }
  }
}

alouette::Parameters json_to_parameters(const nlohmann::json& obj,
                                        const std::string& where) {
  require_object(obj, where);
  return alouette::Parameters::from_json_string(obj.dump());
}

alouette::Parameters filter_expr_parameters(const alouette::Parameters& params) {
  static constexpr std::array<const char*, 7> kBuiltins = {
      "x", "y", "z", "Lx", "Ly", "Lz", "t"};
  alouette::Parameters filtered;
  for (const auto& [key, val] : params.entries()) {
    const bool is_builtin =
        std::find(kBuiltins.begin(), kBuiltins.end(), key) != kBuiltins.end();
    if (is_builtin) {
      continue;
    }
    if (val.is<double>() || val.is<int>()) {
      if (static_cast<int>(filtered.size() + kBuiltins.size()) >=
          alouette::CompiledExpr::kMaxVars) {
        break;
      }
      filtered.set(key, params.get_double(key));
    }
  }
  return filtered;
}

std::shared_ptr<const alouette::Coefficient> make_expr_coefficient(
    const std::string& formula, const alouette::Parameters& run_params,
    const std::string& where) {
  if (formula.empty()) {
    throw std::invalid_argument(where + ": formula must not be empty");
  }
  return std::make_shared<alouette::ExprCoefficient>(
      formula, filter_expr_parameters(run_params));
}

std::shared_ptr<const alouette::Coefficient> parse_scalar_coefficient(
    const nlohmann::json& node, const alouette::Parameters& run_params,
    const std::string& where) {
  if (node.is_number()) {
    return std::make_shared<alouette::ConstantCoefficient>(
        require_finite_json_number(node, where));
  }
  if (node.is_object()) {
    if (node.contains("expr")) {
      require_known_keys(node, {"expr"}, where);
      return make_expr_coefficient(
          require_nonempty_string(node.at("expr"), where + ".expr"), run_params,
          where);
    }
    if (node.contains("formula")) {
      require_known_keys(node, {"formula"}, where);
      return make_expr_coefficient(
          require_nonempty_string(node.at("formula"), where + ".formula"),
          run_params, where);
    }
    if (node.contains("value")) {
      require_known_keys(node, {"value"}, where);
      return std::make_shared<alouette::ConstantCoefficient>(
          require_finite_json_number(node.at("value"), where + ".value"));
    }
  }
  throw std::invalid_argument(
      where + " must be a number or {\"expr\": \"...\"}");
}

std::shared_ptr<const alouette::Coefficient> parse_initial_condition(
    const nlohmann::json& ic, const alouette::CoefficientGrid& geom,
    const alouette::Parameters& run_params, const std::string& where) {
  require_object(ic, where);
  const std::string kind =
      require_nonempty_string(ic.at("kind"), where + ".kind");
  if (kind == "uniform") {
    require_known_keys(ic, {"kind", "value"}, where);
    const double value =
        ic.contains("value")
            ? require_finite_json_number(ic.at("value"), where + ".value")
            : 0.0;
    return std::make_shared<alouette::ConstantCoefficient>(value);
  }
  if (kind == "noise") {
    require_known_keys(ic, {"kind", "mean", "amplitude", "seed"}, where);
    const double mean =
        ic.contains("mean")
            ? require_finite_json_number(ic.at("mean"), where + ".mean")
            : 0.0;
    const double amplitude =
        ic.contains("amplitude")
            ? require_nonnegative_json_number(ic.at("amplitude"),
                                              where + ".amplitude")
            : kDefaultNoiseAmp;
    const unsigned seed =
        ic.contains("seed") ? require_json_seed(ic.at("seed"), where + ".seed")
                            : kDefaultNoiseSeed;
    return std::make_shared<alouette::NoiseCoefficient>(mean, amplitude, seed);
  }
  if (kind == "tanh_circle") {
    require_known_keys(ic, {"kind", "center", "radius", "width", "inside",
                            "outside"},
                       where);
    double cx = geom.x_origin + 0.5 * geom.lx;
    double cy = geom.y_origin + 0.5 * geom.ly;
    if (ic.contains("center")) {
      const auto& c = ic.at("center");
      if (!c.is_array() || c.size() != 2) {
        throw std::invalid_argument(where + ".center must be [cx, cy]");
      }
      cx = require_finite_json_number(c[0], where + ".center[0]");
      cy = require_finite_json_number(c[1], where + ".center[1]");
    }
    if (!ic.contains("radius")) {
      throw std::invalid_argument(where + ".radius is required");
    }
    const double radius =
        require_nonnegative_json_number(ic.at("radius"), where + ".radius");
    const double width =
        ic.contains("width")
            ? require_positive_json_number(ic.at("width"), where + ".width")
            : kDefaultTanhWidth;
    const double inside =
        ic.contains("inside")
            ? require_finite_json_number(ic.at("inside"), where + ".inside")
            : 1.0;
    const double outside =
        ic.contains("outside")
            ? require_finite_json_number(ic.at("outside"), where + ".outside")
            : 0.0;
    return std::make_shared<alouette::TanhCircleCoefficient>(
        cx, cy, radius, width, inside, outside);
  }
  if (kind == "expr") {
    require_known_keys(ic, {"kind", "formula"}, where);
    if (!ic.contains("formula")) {
      throw std::invalid_argument(where + ".formula is required");
    }
    return make_expr_coefficient(
        require_nonempty_string(ic.at("formula"), where + ".formula"),
        run_params, where);
  }
  throw std::invalid_argument(
      where + ".kind: unknown initial condition '" + kind +
      "' (expected uniform, noise, tanh_circle, or expr)");
}

alouette::ThermalPhaseFieldParams parse_thermal_pf_params(
    const nlohmann::json& obj, const std::string& where) {
  require_known_keys(
      obj,
      {"alpha_alpha", "alpha_beta", "latent", "melting", "cp", "W", "kappa",
       "L_phi", "stabilization"},
      where);
  alouette::ThermalPhaseFieldParams p;
  if (obj.contains("alpha_alpha")) {
    p.alpha_alpha = require_nonnegative_json_number(obj.at("alpha_alpha"),
                                                    where + ".alpha_alpha");
  }
  if (obj.contains("alpha_beta")) {
    p.alpha_beta = require_nonnegative_json_number(obj.at("alpha_beta"),
                                                   where + ".alpha_beta");
  }
  if (obj.contains("latent")) {
    p.latent =
        require_finite_json_number(obj.at("latent"), where + ".latent");
  }
  if (obj.contains("melting")) {
    p.melting =
        require_positive_json_number(obj.at("melting"), where + ".melting");
  }
  if (obj.contains("cp")) {
    p.cp = require_positive_json_number(obj.at("cp"), where + ".cp");
  }
  if (obj.contains("W")) {
    p.W = require_nonnegative_json_number(obj.at("W"), where + ".W");
  }
  if (obj.contains("kappa")) {
    p.kappa =
        require_nonnegative_json_number(obj.at("kappa"), where + ".kappa");
  }
  if (obj.contains("L_phi")) {
    p.L_phi =
        require_nonnegative_json_number(obj.at("L_phi"), where + ".L_phi");
  }
  if (obj.contains("stabilization")) {
    p.stabilization = require_finite_json_number(obj.at("stabilization"),
                                                 where + ".stabilization");
  }
  return p;
}

alouette::BoundarySide parse_bc_side(const std::string& key,
                                    const std::string& where) {
  if (key == "xmin") {
    return alouette::BoundarySide::XMin;
  }
  if (key == "xmax") {
    return alouette::BoundarySide::XMax;
  }
  if (key == "ymin") {
    return alouette::BoundarySide::YMin;
  }
  if (key == "ymax") {
    return alouette::BoundarySide::YMax;
  }
  if (key == "x") {
    return alouette::BoundarySide::XBoth;
  }
  if (key == "y") {
    return alouette::BoundarySide::YBoth;
  }
  if (key == "all") {
    return alouette::BoundarySide::All;
  }
  throw std::invalid_argument(where + ": unknown boundary side '" + key +
                              "' (expected x, y, xmin, xmax, ymin, ymax, all)");
}

void parse_boundary_conditions(const nlohmann::json& bcs_json,
                               const alouette::Parameters& run_params,
                               const std::string& where,
                               std::vector<alouette::BoundaryCondition>& out) {
  require_object(bcs_json, where);
  for (auto it = bcs_json.begin(); it != bcs_json.end(); ++it) {
    const std::string side_key = it.key();
    const std::string item_where = where + "." + side_key;
    const alouette::BoundarySide side = parse_bc_side(side_key, item_where);
    const nlohmann::json& spec = it.value();

    if (spec.is_string()) {
      const std::string text = spec.get<std::string>();
      if (text != "insulated") {
        throw std::invalid_argument(item_where + ": unknown BC '" + text +
                                    "' (expected 'insulated')");
      }
      out.push_back(alouette::BoundaryCondition::insulated(side));
      continue;
    }
    if (spec.is_array()) {
      if (spec.size() != 2 || (side_key != "x" && side_key != "y")) {
        throw std::invalid_argument(
            item_where +
            ": [lo, hi] array is only valid for side 'x' or 'y' with 2 entries");
      }
      const double lo =
          require_finite_json_number(spec[0], item_where + "[0]");
      const double hi =
          require_finite_json_number(spec[1], item_where + "[1]");
      const auto lo_side = (side_key == "x") ? alouette::BoundarySide::XMin
                                             : alouette::BoundarySide::YMin;
      const auto hi_side = (side_key == "x") ? alouette::BoundarySide::XMax
                                             : alouette::BoundarySide::YMax;
      out.push_back(alouette::BoundaryCondition::dirichlet(lo_side, lo));
      out.push_back(alouette::BoundaryCondition::dirichlet(hi_side, hi));
      continue;
    }
    if (spec.is_object()) {
      if (spec.contains("insulated")) {
        require_known_keys(spec, {"insulated"}, item_where);
        if (!spec.at("insulated").is_boolean() ||
            !spec.at("insulated").get<bool>()) {
          throw std::invalid_argument(item_where +
                                      ".insulated must be boolean true");
        }
        out.push_back(alouette::BoundaryCondition::insulated(side));
        continue;
      }
      if (spec.contains("dirichlet")) {
        require_known_keys(spec, {"dirichlet"}, item_where);
        const nlohmann::json& d = spec.at("dirichlet");
        if (d.is_number()) {
          out.push_back(alouette::BoundaryCondition::dirichlet(
              side, require_finite_json_number(d, item_where + ".dirichlet")));
        } else if (d.is_object()) {
          out.push_back(alouette::BoundaryCondition::dirichlet(
              side, parse_scalar_coefficient(d, run_params,
                                             item_where + ".dirichlet")));
        } else {
          throw std::invalid_argument(
              item_where + ".dirichlet must be a number or {\"expr\": ...}");
        }
        continue;
      }
    }
    throw std::invalid_argument(
        item_where +
        " must be 'insulated', {\"dirichlet\": ...}, or [lo, hi]");
  }
}

alouette::homogenization::composite::ScalarMap parse_scalar_map_kind(
    const std::string& text, const std::string& where) {
  if (text == "h_interpolation" || text == "HInterpolation") {
    return alouette::homogenization::composite::ScalarMap::HInterpolation;
  }
  if (text == "voigt" || text == "VoigtMixture") {
    return alouette::homogenization::composite::ScalarMap::VoigtMixture;
  }
  if (text == "reuss" || text == "ReussMixture") {
    return alouette::homogenization::composite::ScalarMap::ReussMixture;
  }
  if (text == "threshold" || text == "Threshold") {
    return alouette::homogenization::composite::ScalarMap::Threshold;
  }
  throw std::invalid_argument(
      where + ": unknown scalar_map '" + text +
      "' (expected h_interpolation, voigt, reuss, or threshold)");
}

std::function<double(double)> make_field_expr_map(
    const std::string& field_name, const std::string& formula,
    const alouette::Parameters& run_params, const std::string& where) {
  std::vector<std::string> var_names = {field_name};
  if (field_name != "x") {
    var_names.emplace_back("x");
  }
  std::vector<double> base_values(var_names.size(), 0.0);
  for (const auto& [key, val] : run_params.entries()) {
    if (key == field_name || key == "x") {
      continue;
    }
    if (val.is<double>() || val.is<int>()) {
      if (static_cast<int>(var_names.size()) >=
          alouette::CompiledExpr::kMaxVars) {
        break;
      }
      var_names.push_back(key);
      base_values.push_back(run_params.get_double(key));
    }
  }
  const alouette::ScalarExpr compiled =
      alouette::ScalarExpr::compile(formula, var_names);
  const alouette::CompiledExpr prog = compiled.program();
  std::array<double, alouette::CompiledExpr::kMaxVars> fixed_vars{};
  for (std::size_t i = 0; i < base_values.size(); ++i) {
    fixed_vars[i] = base_values[i];
  }
  const bool alias_x = (field_name != "x");
  // Probe once to ensure compile succeeded cleanly.
  (void)where;
  return [prog, fixed_vars, alias_x](double v) noexcept {
    auto vars = fixed_vars;
    vars[0] = v;
    if (alias_x) {
      vars[1] = v;
    }
    return prog.eval(vars.data());
  };
}

alouette::FftKind extract_periodic_fft_kind(const nlohmann::json& problems) {
  std::optional<alouette::FftKind> chosen;
  for (std::size_t idx = 0; idx < problems.size(); ++idx) {
    const auto& p = problems[idx];
    if (!p.is_object()) {
      continue;
    }
    const std::string kind = p.value("kind", "");
    std::string fft_name;
    if (kind == "spectral_evolution") {
      if (p.contains("integrator_params") &&
          p["integrator_params"].is_object() &&
          p["integrator_params"].contains("fft")) {
        fft_name = require_nonempty_string(
            p["integrator_params"]["fft"],
            "problems[" + std::to_string(idx) + "].integrator_params.fft");
      } else if (p.contains("solver_params") &&
                 p["solver_params"].is_object() &&
                 p["solver_params"].contains("fft")) {
        fft_name = require_nonempty_string(
            p["solver_params"]["fft"],
            "problems[" + std::to_string(idx) + "].solver_params.fft");
      }
    } else if (kind == "homogenization") {
      if (p.contains("solver_params") && p["solver_params"].is_object() &&
          p["solver_params"].contains("fft")) {
        fft_name = require_nonempty_string(
            p["solver_params"]["fft"],
            "problems[" + std::to_string(idx) + "].solver_params.fft");
      }
    } else {
      continue;
    }
    const alouette::FftKind k =
        fft_name.empty() ? alouette::FftKind::R2C : parse_fft_kind(fft_name);
    if (chosen.has_value() && *chosen != k) {
      throw std::invalid_argument(
          "all periodic problems in one run must use the same FFT kind "
          "('r2c' or 'c2c')");
    }
    chosen = k;
  }
  return chosen.value_or(alouette::FftKind::R2C);
}

void flatten_metrics_into(const std::string& prefix,
                          const alouette::Parameters& src,
                          alouette::Parameters& dst) {
  for (const auto& [key, val] : src.entries()) {
    const std::string flat_key = prefix.empty() ? key : (prefix + "_" + key);
    if (const auto* nested = val.try_parameters(); nested != nullptr) {
      flatten_metrics_into(flat_key, *nested, dst);
    } else {
      dst.set(flat_key, val);
    }
  }
}

void write_manifest_atomic(const std::string& path,
                           const nlohmann::json& manifest, void* comm) {
  const MPI_Comm mpi_comm = alouette::core::to_mpi_comm(comm);
  int rank = 0;
  MPI_Comm_rank(mpi_comm, &rank);

  bool ok = true;
  std::string err_msg;
  if (rank == 0) {
    try {
      const std::filesystem::path target(path);
      if (target.has_parent_path()) {
        std::filesystem::create_directories(target.parent_path());
      }
      const std::filesystem::path tmp_path(path + ".tmp");
      {
        std::ofstream out(tmp_path, std::ios::out | std::ios::trunc);
        if (!out.is_open()) {
          throw std::runtime_error("cannot open '" + tmp_path.string() +
                                   "' for writing");
        }
        out << manifest.dump(kJsonIndent) << "\n";
        out.flush();
        if (out.fail()) {
          throw std::runtime_error("failed writing '" + tmp_path.string() +
                                   "'");
        }
      }
      std::filesystem::rename(tmp_path, target);
    } catch (const std::exception& e) {
      ok = false;
      err_msg = std::string("run_manifest: ") + e.what();
    }
  }

  const std::string failure =
      alouette::core::collective_failure(ok, err_msg, comm);
  if (!failure.empty()) {
    throw std::runtime_error(failure);
  }
}

struct ParsedModelResult {
  std::shared_ptr<alouette::Model> model;
  std::string summary;
  bool deferred_jit = false;
};

ParsedModelResult build_spectral_model(const nlohmann::json& problem_json,
                                       bool allow_jit, bool dry_run,
                                       void* comm, const std::string& where) {
  if (!problem_json.contains("model")) {
    throw std::invalid_argument(where + ".model is required");
  }
  const nlohmann::json& model_spec = problem_json.at("model");
  alouette::Parameters overrides;
  if (problem_json.contains("model_params")) {
    overrides = json_to_parameters(problem_json.at("model_params"),
                                   where + ".model_params");
  }

  std::string model_name;
  std::string plugin_path;
  const nlohmann::json* jit_spec_ptr = nullptr;

  if (model_spec.is_string()) {
    model_name = require_nonempty_string(model_spec, where + ".model");
    if (model_name == "plugin") {
      if (!problem_json.contains("path")) {
        throw std::invalid_argument(
            where + ".path is required when model is 'plugin'");
      }
      plugin_path =
          require_nonempty_string(problem_json.at("path"), where + ".path");
    } else if (model_name == "jit_spec") {
      if (!problem_json.contains("jit_spec")) {
        throw std::invalid_argument(
            where + ".jit_spec is required when model is 'jit_spec'");
      }
      jit_spec_ptr = &problem_json.at("jit_spec");
    }
  } else if (model_spec.is_object()) {
    if (model_spec.contains("jit_spec")) {
      require_known_keys(model_spec, {"jit_spec", "parameters"},
                         where + ".model");
      jit_spec_ptr = &model_spec.at("jit_spec");
      if (model_spec.contains("parameters")) {
        overrides.merge(json_to_parameters(model_spec.at("parameters"),
                                           where + ".model.parameters"));
      }
    } else if (model_spec.contains("plugin") || model_spec.contains("path")) {
      require_known_keys(model_spec, {"plugin", "path", "name", "parameters"},
                         where + ".model");
      const char* key = model_spec.contains("plugin") ? "plugin" : "path";
      plugin_path = require_nonempty_string(
          model_spec.at(key), where + ".model." + std::string(key));
      if (model_spec.contains("name")) {
        model_name = require_nonempty_string(model_spec.at("name"),
                                             where + ".model.name");
      }
      if (model_spec.contains("parameters")) {
        overrides.merge(json_to_parameters(model_spec.at("parameters"),
                                           where + ".model.parameters"));
      }
    } else if (model_spec.contains("name")) {
      require_known_keys(model_spec, {"name", "parameters"}, where + ".model");
      model_name = require_nonempty_string(model_spec.at("name"),
                                           where + ".model.name");
      if (model_spec.contains("parameters")) {
        overrides.merge(json_to_parameters(model_spec.at("parameters"),
                                           where + ".model.parameters"));
      }
    } else {
      throw std::invalid_argument(
          where + ".model object must specify 'name', 'plugin'/'path', or "
                  "'jit_spec'");
    }
  } else {
    throw std::invalid_argument(where + ".model must be a string or object");
  }

  if (jit_spec_ptr != nullptr) {
    require_object(*jit_spec_ptr, where + ".model.jit_spec");
    if (!allow_jit) {
      throw std::invalid_argument(
          where + ": inline jit_spec requires explicit --jit flag");
    }
    if (dry_run) {
      return {nullptr, "jit_spec (deferred under --dry-run)", true};
    }
    auto model =
        alouette::compile_physics(jit_spec_ptr->dump(), overrides, comm);
    const std::string label = model->name();
    return {std::move(model), "jit_spec:" + label, false};
  }

  if (!plugin_path.empty()) {
    auto model = alouette::load_physics(plugin_path, model_name, overrides);
    const std::string label = model->name();
    return {std::move(model), "plugin:" + label, false};
  }

  if (model_name == "thermal_phase_field") {
    alouette::ThermalPhaseFieldParams tp;
    if (problem_json.contains("model_params")) {
      tp = parse_thermal_pf_params(problem_json.at("model_params"),
                                   where + ".model_params");
    }
    auto model = std::make_shared<alouette::ThermalPhaseField>(tp);
    return {std::move(model), "thermal_phase_field", false};
  }

  auto model = alouette::make_physics(model_name, overrides);
  return {std::move(model), model_name, false};
}

nlohmann::json describe_model_object(const alouette::Model& model,
                                     const std::string& kind) {
  nlohmann::json fields = nlohmann::json::array();
  nlohmann::json nonconserved = nlohmann::json::array();
  nlohmann::json conserved = nlohmann::json::array();
  for (int i = 0; i < model.n_fields(); ++i) {
    const std::string fname = model.field_name(i);
    const auto caps = model.field_capabilities(i);
    fields.push_back({{"index", i},
                      {"name", fname},
                      {"conserved", model.conserves_mass(i)},
                      {"gradient_coeff", model.gradient_coeff(i)},
                      {"stabilization", model.stabilization(i)},
                      {"has_flux", caps.has_flux},
                      {"needs_gradient", caps.needs_gradient},
                      {"needs_laplacian", caps.needs_laplacian}});
    if (i < model.n_nonconserved()) {
      nonconserved.push_back(fname);
    } else {
      conserved.push_back(fname);
    }
  }
  nlohmann::json out = {{"name", model.name()},
                        {"kind", kind},
                        {"n_fields", model.n_fields()},
                        {"n_nonconserved", model.n_nonconserved()},
                        {"n_conserved", model.n_conserved()},
                        {"nonconserved", nonconserved},
                        {"conserved", conserved},
                        {"needs_gradients", model.needs_gradients()},
                        {"fields", fields}};
  const std::string def = model.physics_definition();
  if (!def.empty()) {
    out["physics_definition"] = nlohmann::json::parse(def);
    out["fingerprint"] = alouette::physics_fingerprint(def);
  }
  return out;
}

std::vector<std::string> sorted_registry_physics_names() {
  std::set<std::string> unique;
  for (const auto& name : alouette::registered_physics_names()) {
    unique.insert(name);
  }
  for (const auto& name : alouette::generated::model_names()) {
    unique.insert(name);
  }
  return {unique.begin(), unique.end()};
}

}  // namespace

void sim_run_help() { print_sim_run_usage(stdout); }

void list_physics_help() { print_list_physics_usage(stdout); }

void describe_physics_help() { print_describe_physics_usage(stdout); }

int list_physics_main(int argc, char** argv) {
  return run_cli_driver("list-physics", print_list_physics_usage_stderr, [&] {
    for (int i = 2; i < argc; ++i) {
      throw std::invalid_argument("unknown argument '" + std::string(argv[i]) +
                                  "'");
    }
    if (cli_mpi_rank() != 0) {
      return;
    }
    const auto registry = sorted_registry_physics_names();
    std::printf("Built-in / generated / registered physics:\n");
    for (const auto& name : registry) {
      std::printf("  %s\n", name.c_str());
    }
    std::printf("Built-in specialized models:\n");
    std::printf("  thermal_phase_field\n");
    std::printf("  fission_gas\n");
    std::printf("Composable assembly:\n");
    std::printf("  composed\n");
  });
}

int describe_physics_main(int argc, char** argv) {
  return run_cli_driver(
      "describe", print_describe_physics_usage_stderr, [&] {
        if (argc < 3 || std::string_view(argv[2]).empty()) {
          throw std::invalid_argument("missing required <physics-name>");
        }
        if (argc > 3) {
          throw std::invalid_argument("unexpected argument '" +
                                      std::string(argv[3]) + "'");
        }
        const std::string target = argv[2];
        nlohmann::json desc;

        if (target == "thermal_phase_field") {
          const alouette::ThermalPhaseFieldParams defaults;
          const alouette::ThermalPhaseField model(defaults);
          desc = describe_model_object(model, "builtin");
          desc["name"] = "thermal_phase_field";
          desc["derived"] = {"T", "alpha"};
          desc["default_parameters"] = {
              {"alpha_alpha", defaults.alpha_alpha},
              {"alpha_beta", defaults.alpha_beta},
              {"latent", defaults.latent},
              {"melting", defaults.melting},
              {"cp", defaults.cp},
              {"W", defaults.W},
              {"kappa", defaults.kappa},
              {"L_phi", defaults.L_phi},
              {"stabilization", defaults.stabilization}};
        } else if (target == "fission_gas") {
          const auto defaults = alouette::FissionGas::kim_parameters(2);
          const alouette::FissionGas model(defaults);
          desc = describe_model_object(model, "builtin");
          desc["name"] = "fission_gas";
          desc["default_parameters"] = {
              {"grains", 2},
              {"barrier_coeff", defaults.barrier_coeff},
              {"kappa", defaults.kappa},
              {"mobility", defaults.mobility},
              {"stabilization", defaults.stabilization},
              {"atomic_volume", defaults.atomic_volume},
              {"diffusivity_gas", defaults.diffusivity_gas},
              {"diffusivity_vacancy", defaults.diffusivity_vacancy}};
        } else if (target == "composed") {
          desc = {{"name", "composed"},
                  {"kind", "composable"},
                  {"description",
                   "Explicit MFEM-style multiphysics assembly over Model"},
                  {"supported_terms",
                   {"allen_cahn", "cahn_hilliard", "grand_potential",
                    "flux_transport", "latent_heat_source",
                    "reaction_source"}}};
        } else {
          auto model = alouette::make_physics(target);
          desc = describe_model_object(*model, "registry");
        }

        if (cli_mpi_rank() == 0) {
          std::printf("%s\n", desc.dump(kJsonIndent).c_str());
        }
      });
}

int sim_run_main(int argc, char** argv) {
  return run_cli_driver(
      "run", print_sim_run_usage_stderr, [&](CliRuntime& runtime) -> int {
        runtime.start_mpi(argc, argv);

        std::string config_path;
        std::vector<std::string> set_overrides;
        std::optional<long> cli_steps;
        std::optional<double> cli_dt;
        std::optional<std::string> cli_out;
        std::optional<std::string> cli_restart;
        bool allow_jit = false;
        bool dry_run = false;
        ExecutionOptions exec_opts;

        for (int k = 1; k < argc; ++k) {
          const std::string arg = argv[k];
          auto next = [&](const char* flag) -> std::string {
            return next_value(argc, argv, k, flag);
          };
          if (k == 1 && (arg == "run" || arg == "sim_run")) {
            continue;
          }
          if (arg == "--config") {
            if (!config_path.empty()) {
              throw std::invalid_argument("duplicate config file argument");
            }
            config_path = next("--config");
          } else if (arg == "--set") {
            set_overrides.push_back(next("--set"));
          } else if (arg == "--steps") {
            cli_steps = nonnegative_long(next("--steps"), "--steps");
          } else if (arg == "--dt") {
            cli_dt = positive_double(next("--dt"), "--dt");
          } else if (arg == "--out") {
            const std::string dir = next("--out");
            if (dir.empty()) {
              throw std::invalid_argument("--out must not be empty");
            }
            cli_out = dir;
          } else if (arg == "--restart") {
            const std::string path = next("--restart");
            if (path.empty()) {
              throw std::invalid_argument("--restart must not be empty");
            }
            cli_restart = path;
          } else if (arg == "--jit") {
            allow_jit = true;
          } else if (arg == "--dry-run") {
            dry_run = true;
          } else if (try_parse_execution_flag(argc, argv, k, exec_opts)) {
            // handled by ExecutionOptions
          } else if (!arg.starts_with("-")) {
            if (!config_path.empty()) {
              throw std::invalid_argument("unexpected positional argument '" +
                                          arg + "'");
            }
            config_path = arg;
          } else {
            throw std::invalid_argument("unknown argument '" + arg + "'");
          }
        }

        if (config_path.empty()) {
          throw std::invalid_argument("missing required <config.json>");
        }

        runtime.start(argc, argv, exec_opts);
        void* comm = alouette::Runtime::mpi_comm();
        const MPI_Comm mpi_comm = alouette::core::to_mpi_comm(comm);
        int rank = 0;
        MPI_Comm_rank(mpi_comm, &rank);

        nlohmann::json spec = collective_read_json(config_path, comm);

        // Apply CLI overrides and validate top-level configuration uniformly.
        std::string run_name = "simulation";
        alouette::Parameters run_params;
        std::string domain_kind;
        std::optional<alouette::SpectralGrid> spectral_grid;
        std::optional<alouette::core::BoundaryGrid> boundary_grid;
        alouette::FftKind periodic_fft = alouette::FftKind::R2C;
        std::string coupling_scheme = "staggered";
        double dt = 0.0;
        long steps = 0;
        int picard_max_iters = kDefaultPicardMaxIters;
        double picard_rtol = kDefaultPicardRtol;
        std::string out_dir = "out";
        std::string out_label;
        std::vector<std::string> field_order;
        struct OutputPlan {
          bool has_vti = false;
          int vti_every = 1;
          std::vector<std::string> vti_fields;
          bool has_checkpoint = false;
          std::string ckpt_path;
          int ckpt_every = 1;
          bool has_csv = false;
          std::string csv_path;
          int csv_every = 1;
          std::vector<std::string> csv_fields;
        } output_plan;

        try {
          alouette::core::collective_guard(comm, "run config", [&] {
            require_known_keys(
                spec,
                {"name", "parameters", "domain", "fields", "problems",
                 "coupling", "outputs"},
                "config");

            for (const auto& ov : set_overrides) {
              apply_json_override(spec, ov);
            }

            if (spec.contains("name")) {
              run_name = require_nonempty_string(spec.at("name"), "name");
            }
            if (spec.contains("parameters")) {
              run_params =
                  json_to_parameters(spec.at("parameters"), "parameters");
            }
            if (!spec.contains("domain")) {
              throw std::invalid_argument("config.domain is required");
            }
            if (!spec.contains("fields")) {
              throw std::invalid_argument("config.fields is required");
            }
            if (!spec.contains("problems")) {
              throw std::invalid_argument("config.problems is required");
            }

            const auto& domain_json = spec.at("domain");
            require_object(domain_json, "domain");
            domain_kind =
                require_nonempty_string(domain_json.at("kind"), "domain.kind");
            if (domain_kind == "periodic") {
              require_known_keys(domain_json,
                                 {"kind", "nx", "ny", "nz", "lx", "ly", "lz"},
                                 "domain");
              const int nx =
                  require_positive_json_int(domain_json.at("nx"), "domain.nx");
              const int ny =
                  require_positive_json_int(domain_json.at("ny"), "domain.ny");
              const int nz = domain_json.contains("nz")
                                 ? require_positive_json_int(
                                       domain_json.at("nz"), "domain.nz")
                                 : 1;
              const double lx = require_positive_json_number(
                  domain_json.at("lx"), "domain.lx");
              const double ly = require_positive_json_number(
                  domain_json.at("ly"), "domain.ly");
              const double lz = domain_json.contains("lz")
                                    ? require_positive_json_number(
                                          domain_json.at("lz"), "domain.lz")
                                    : 1.0;
              spectral_grid.emplace(nx, ny, nz, lx, ly, lz);
            } else if (domain_kind == "boundary_2d") {
              require_known_keys(
                  domain_json,
                  {"kind", "nx", "ny", "lx", "ly", "x_origin", "y_origin"},
                  "domain");
              const int nx =
                  require_positive_json_int(domain_json.at("nx"), "domain.nx");
              const int ny =
                  require_positive_json_int(domain_json.at("ny"), "domain.ny");
              const double lx = require_positive_json_number(
                  domain_json.at("lx"), "domain.lx");
              const double ly = require_positive_json_number(
                  domain_json.at("ly"), "domain.ly");
              const double x0 =
                  domain_json.contains("x_origin")
                      ? require_finite_json_number(domain_json.at("x_origin"),
                                                   "domain.x_origin")
                      : 0.0;
              const double y0 =
                  domain_json.contains("y_origin")
                      ? require_finite_json_number(domain_json.at("y_origin"),
                                                   "domain.y_origin")
                      : 0.0;
              boundary_grid.emplace(nx, ny, lx, ly, comm, x0, y0);
            } else {
              throw std::invalid_argument(
                  "domain.kind: unknown kind '" + domain_kind +
                  "' (expected 'periodic' or 'boundary_2d')");
            }

            const auto& problems_json = spec.at("problems");
            if (!problems_json.is_array() || problems_json.empty()) {
              throw std::invalid_argument(
                  "problems must be a non-empty JSON array");
            }
            if (domain_kind == "periodic") {
              periodic_fft = extract_periodic_fft_kind(problems_json);
            }

            const auto& coupling_json =
                spec.contains("coupling") ? spec.at("coupling")
                                          : nlohmann::json::object();
            require_known_keys(
                coupling_json,
                {"scheme", "dt", "steps", "max_iters", "rtol"}, "coupling");
            if (coupling_json.contains("scheme")) {
              coupling_scheme = require_nonempty_string(
                  coupling_json.at("scheme"), "coupling.scheme");
            }
            if (coupling_scheme != "staggered" && coupling_scheme != "picard") {
              throw std::invalid_argument(
                  "coupling.scheme: unknown scheme '" + coupling_scheme +
                  "' (expected 'staggered' or 'picard')");
            }
            if (cli_dt.has_value()) {
              dt = *cli_dt;
            } else if (coupling_json.contains("dt")) {
              dt = require_positive_json_number(coupling_json.at("dt"),
                                                "coupling.dt");
            } else {
              throw std::invalid_argument(
                  "coupling.dt is required (or pass --dt)");
            }
            if (cli_steps.has_value()) {
              steps = *cli_steps;
            } else if (coupling_json.contains("steps")) {
              steps = require_nonnegative_json_long(coupling_json.at("steps"),
                                                    "coupling.steps");
            } else {
              throw std::invalid_argument(
                  "coupling.steps is required (or pass --steps)");
            }
            if (coupling_json.contains("max_iters")) {
              picard_max_iters = require_positive_json_int(
                  coupling_json.at("max_iters"), "coupling.max_iters");
            }
            if (coupling_json.contains("rtol")) {
              picard_rtol = require_nonnegative_json_number(
                  coupling_json.at("rtol"), "coupling.rtol");
            }

            out_label = run_name;
            if (spec.contains("outputs")) {
              const auto& out_json = spec.at("outputs");
              require_known_keys(out_json,
                                 {"dir", "label", "vti", "checkpoint", "csv"},
                                 "outputs");
              if (out_json.contains("dir")) {
                out_dir = require_nonempty_string(out_json.at("dir"),
                                                  "outputs.dir");
              }
              if (out_json.contains("label")) {
                out_label = require_nonempty_string(out_json.at("label"),
                                                    "outputs.label");
              }
              if (out_json.contains("vti")) {
                const auto& vti_json = out_json.at("vti");
                require_known_keys(vti_json, {"every", "fields"},
                                   "outputs.vti");
                output_plan.has_vti = true;
                output_plan.vti_every =
                    vti_json.contains("every")
                        ? require_positive_json_int(vti_json.at("every"),
                                                    "outputs.vti.every")
                        : 1;
                if (vti_json.contains("fields")) {
                  output_plan.vti_fields = require_string_array(
                      vti_json.at("fields"), "outputs.vti.fields", false);
                }
              }
              if (out_json.contains("checkpoint")) {
                const auto& ck_json = out_json.at("checkpoint");
                require_known_keys(ck_json, {"path", "every"},
                                   "outputs.checkpoint");
                output_plan.has_checkpoint = true;
                output_plan.ckpt_every =
                    ck_json.contains("every")
                        ? require_positive_json_int(ck_json.at("every"),
                                                    "outputs.checkpoint.every")
                        : 1;
                if (ck_json.contains("path")) {
                  output_plan.ckpt_path = require_nonempty_string(
                      ck_json.at("path"), "outputs.checkpoint.path");
                }
              }
              if (out_json.contains("csv")) {
                const auto& csv_json = out_json.at("csv");
                require_known_keys(csv_json, {"path", "every", "fields"},
                                   "outputs.csv");
                output_plan.has_csv = true;
                output_plan.csv_every =
                    csv_json.contains("every")
                        ? require_positive_json_int(csv_json.at("every"),
                                                    "outputs.csv.every")
                        : 1;
                if (csv_json.contains("path")) {
                  output_plan.csv_path = require_nonempty_string(
                      csv_json.at("path"), "outputs.csv.path");
                }
                if (csv_json.contains("fields")) {
                  output_plan.csv_fields = require_string_array(
                      csv_json.at("fields"), "outputs.csv.fields", true);
                }
              }
            }
            if (cli_out.has_value()) {
              out_dir = *cli_out;
            }
          });
        } catch (const std::runtime_error& e) {
          throw std::invalid_argument(e.what());
        }

        // Build FieldState with the exact distributed layout.
        std::unique_ptr<alouette::FieldState> state;
        if (domain_kind == "periodic") {
          const auto& sg = *spectral_grid;
          const auto [in_box, out_box] = alouette::detail::pencil_boxes(
              periodic_fft, {sg.Nx, sg.Ny, sg.Nz}, comm);
          (void)out_box;
          const int local_nx = in_box.high[0] - in_box.low[0] + 1;
          const int local_ny = in_box.high[1] - in_box.low[1] + 1;
          const int local_nz = in_box.high[2] - in_box.low[2] + 1;
          state = std::make_unique<alouette::FieldState>(
              sg, exec_opts.execution, local_nx, local_ny, local_nz,
              in_box.low[0], in_box.low[1], in_box.low[2]);
        } else {
          state = std::make_unique<alouette::FieldState>(*boundary_grid,
                                                         exec_opts.execution);
        }

        // Populate fields and initial conditions.
        try {
          alouette::core::collective_guard(comm, "run fields", [&] {
            const auto& fields_json = spec.at("fields");
            require_object(fields_json, "fields");
            if (fields_json.empty()) {
              throw std::invalid_argument("fields must not be empty");
            }
            for (auto it = fields_json.begin(); it != fields_json.end(); ++it) {
              const std::string fname = it.key();
              const std::string fwhere = "fields." + fname;
              if (fname.empty()) {
                throw std::invalid_argument("field name must not be empty");
              }
              require_known_keys(it.value(), {"initial_condition", "history"},
                                 fwhere);
              bool with_history = true;
              if (it.value().contains("history")) {
                if (!it.value().at("history").is_boolean()) {
                  throw std::invalid_argument(fwhere +
                                              ".history must be a boolean");
                }
                with_history = it.value().at("history").get<bool>();
              }
              state->add_field(fname, with_history);
              field_order.push_back(fname);

              if (it.value().contains("initial_condition")) {
                const auto coeff = parse_initial_condition(
                    it.value().at("initial_condition"), state->geometry(),
                    run_params, fwhere + ".initial_condition");
                state->initialize_field(fname, *coeff, 0.0);
              } else {
                const alouette::ConstantCoefficient zero(0.0);
                state->initialize_field(fname, zero, 0.0);
              }
            }
            if (output_plan.has_vti && output_plan.vti_fields.empty()) {
              output_plan.vti_fields = field_order;
            }
            for (const auto& vf : output_plan.vti_fields) {
              if (!state->has_field(vf)) {
                throw std::invalid_argument(
                    "outputs.vti.fields: unknown field '" + vf + "'");
              }
            }
            for (const auto& cf : output_plan.csv_fields) {
              if (!state->has_field(cf)) {
                throw std::invalid_argument(
                    "outputs.csv.fields: unknown field '" + cf + "'");
              }
            }
          });
        } catch (const std::runtime_error& e) {
          throw std::invalid_argument(e.what());
        }

        // Construct problems.
        std::vector<std::unique_ptr<alouette::Problem>> owned_problems;
        std::vector<std::string> problem_summaries;
        nlohmann::json problem_manifest = nlohmann::json::array();
        bool has_deferred_jit = false;

        try {
          alouette::core::collective_guard(comm, "run problems", [&] {
            const auto& problems_json = spec.at("problems");
            std::unordered_set<std::string> used_names;

            for (std::size_t idx = 0; idx < problems_json.size(); ++idx) {
              const auto& pj = problems_json[idx];
              const std::string pwhere = "problems[" + std::to_string(idx) + "]";
              require_object(pj, pwhere);
              const std::string pkind =
                  require_nonempty_string(pj.at("kind"), pwhere + ".kind");
              const std::string pname =
                  pj.contains("name")
                      ? require_nonempty_string(pj.at("name"), pwhere + ".name")
                      : (pkind + "_" + std::to_string(idx));
              if (!used_names.insert(pname).second) {
                throw std::invalid_argument(pwhere +
                                            ": duplicate problem name '" +
                                            pname + "'");
              }

              if (pkind == "spectral_evolution") {
                require_known_keys(
                    pj,
                    {"kind", "name", "model", "model_params", "path",
                     "jit_spec", "fields", "scheme", "integrator_params",
                     "solver_params"},
                    pwhere);
                if (domain_kind != "periodic") {
                  throw std::invalid_argument(
                      pwhere +
                      ": spectral_evolution requires domain.kind == 'periodic'");
                }
                const auto parsed_model =
                    build_spectral_model(pj, allow_jit, dry_run, comm, pwhere);
                auto prob = std::make_unique<alouette::SpectralEvolutionProblem>(
                    pname, *spectral_grid, exec_opts.execution, comm);

                std::string scheme = "StabilizedSemiImplicit";
                if (pj.contains("scheme")) {
                  scheme = require_nonempty_string(pj.at("scheme"),
                                                   pwhere + ".scheme");
                }
                alouette::Parameters int_params;
                if (pj.contains("integrator_params")) {
                  int_params = json_to_parameters(pj.at("integrator_params"),
                                                  pwhere + ".integrator_params");
                }
                prob->set_time_integrator(scheme, int_params);
                if (pj.contains("solver_params")) {
                  prob->set_solver_parameters(json_to_parameters(
                      pj.at("solver_params"), pwhere + ".solver_params"));
                }

                std::vector<std::string> pfields;
                if (pj.contains("fields")) {
                  pfields = require_string_array(pj.at("fields"),
                                                 pwhere + ".fields", false);
                }

                if (parsed_model.deferred_jit) {
                  has_deferred_jit = true;
                  for (const auto& fn : pfields) {
                    if (!state->has_field(fn)) {
                      throw std::invalid_argument(
                          pwhere + ".fields: unknown field '" + fn + "'");
                    }
                  }
                } else {
                  prob->set_model(parsed_model.model, pfields);
                  for (const auto& fn : prob->reads()) {
                    if (!state->has_field(fn)) {
                      throw std::invalid_argument(
                          pwhere + ": model field '" + fn +
                          "' is not declared in config.fields");
                    }
                  }
                }

                problem_summaries.push_back(
                    pname + " (spectral_evolution, model=" +
                    parsed_model.summary + ", scheme=" + scheme + ")");
                problem_manifest.push_back({{"name", pname},
                                            {"kind", pkind},
                                            {"model", parsed_model.summary},
                                            {"scheme", scheme}});
                owned_problems.push_back(std::move(prob));
              } else if (pkind == "boundary_evolution") {
                require_known_keys(
                    pj,
                    {"kind", "name", "field", "diffusivity", "mass_scale",
                     "reaction", "bcs", "solver_params"},
                    pwhere);
                if (domain_kind != "boundary_2d") {
                  throw std::invalid_argument(
                      pwhere +
                      ": boundary_evolution requires domain.kind == "
                      "'boundary_2d'");
                }
                const std::string field_name = require_nonempty_string(
                    pj.at("field"), pwhere + ".field");
                if (!state->has_field(field_name)) {
                  throw std::invalid_argument(pwhere + ".field: unknown field '" +
                                              field_name + "'");
                }
                auto prob =
                    std::make_unique<alouette::BoundaryEvolutionProblem>(
                        pname, *boundary_grid, field_name, exec_opts.execution);
                if (!pj.contains("diffusivity")) {
                  throw std::invalid_argument(pwhere +
                                              ".diffusivity is required");
                }
                const auto& diff_json = pj.at("diffusivity");
                if (diff_json.is_number()) {
                  prob->set_diffusivity(require_nonnegative_json_number(
                      diff_json, pwhere + ".diffusivity"));
                } else {
                  prob->set_diffusivity(parse_scalar_coefficient(
                      diff_json, run_params, pwhere + ".diffusivity"));
                }
                if (pj.contains("mass_scale")) {
                  prob->set_mass_scale(require_positive_json_number(
                      pj.at("mass_scale"), pwhere + ".mass_scale"));
                }
                if (pj.contains("reaction")) {
                  prob->set_reaction(parse_scalar_coefficient(
                      pj.at("reaction"), run_params, pwhere + ".reaction"));
                }
                if (pj.contains("bcs")) {
                  std::vector<alouette::BoundaryCondition> bcs;
                  parse_boundary_conditions(pj.at("bcs"), run_params,
                                            pwhere + ".bcs", bcs);
                  for (const auto& bc : bcs) {
                    prob->add_boundary_condition(bc);
                  }
                }
                if (pj.contains("solver_params")) {
                  prob->set_solver_parameters(json_to_parameters(
                      pj.at("solver_params"), pwhere + ".solver_params"));
                }
                problem_summaries.push_back(
                    pname + " (boundary_evolution, field=" + field_name + ")");
                problem_manifest.push_back({{"name", pname},
                                            {"kind", pkind},
                                            {"field", field_name}});
                owned_problems.push_back(std::move(prob));
              } else if (pkind == "steady_conduction") {
                require_known_keys(
                    pj,
                    {"kind", "name", "field", "conductivity", "source", "bcs",
                     "solver_params"},
                    pwhere);
                if (domain_kind != "boundary_2d") {
                  throw std::invalid_argument(
                      pwhere +
                      ": steady_conduction requires domain.kind == "
                      "'boundary_2d'");
                }
                const std::string field_name =
                    pj.contains("field")
                        ? require_nonempty_string(pj.at("field"),
                                                  pwhere + ".field")
                        : "T";
                if (!state->has_field(field_name)) {
                  throw std::invalid_argument(pwhere + ".field: unknown field '" +
                                              field_name + "'");
                }
                auto prob =
                    std::make_unique<alouette::SteadyConductionProblem>(
                        pname, *boundary_grid, field_name, exec_opts.execution);
                if (!pj.contains("conductivity")) {
                  throw std::invalid_argument(pwhere +
                                              ".conductivity is required");
                }
                const auto& k_json = pj.at("conductivity");
                if (k_json.is_object() && k_json.contains("field")) {
                  require_known_keys(k_json, {"field", "expr", "formula"},
                                     pwhere + ".conductivity");
                  const std::string k_field = require_nonempty_string(
                      k_json.at("field"), pwhere + ".conductivity.field");
                  if (!state->has_field(k_field)) {
                    throw std::invalid_argument(
                        pwhere + ".conductivity.field: unknown field '" +
                        k_field + "'");
                  }
                  if (k_json.contains("expr") || k_json.contains("formula")) {
                    const char* ekey =
                        k_json.contains("expr") ? "expr" : "formula";
                    const std::string formula = require_nonempty_string(
                        k_json.at(ekey),
                        pwhere + ".conductivity." + std::string(ekey));
                    prob->set_conductivity_field(
                        k_field,
                        make_field_expr_map(k_field, formula, run_params,
                                            pwhere + ".conductivity"));
                  } else {
                    prob->set_conductivity_field(k_field);
                  }
                } else {
                  prob->set_conductivity(parse_scalar_coefficient(
                      k_json, run_params, pwhere + ".conductivity"));
                }
                if (pj.contains("source")) {
                  const auto& s_json = pj.at("source");
                  if (s_json.is_object() && s_json.contains("field")) {
                    require_known_keys(s_json, {"field"}, pwhere + ".source");
                    const std::string s_field = require_nonempty_string(
                        s_json.at("field"), pwhere + ".source.field");
                    if (!state->has_field(s_field)) {
                      throw std::invalid_argument(
                          pwhere + ".source.field: unknown field '" + s_field +
                          "'");
                    }
                    prob->set_source_field(s_field);
                  } else {
                    prob->set_source(parse_scalar_coefficient(
                        s_json, run_params, pwhere + ".source"));
                  }
                }
                if (pj.contains("bcs")) {
                  std::vector<alouette::BoundaryCondition> bcs;
                  parse_boundary_conditions(pj.at("bcs"), run_params,
                                            pwhere + ".bcs", bcs);
                  for (const auto& bc : bcs) {
                    prob->add_boundary_condition(bc);
                  }
                }
                if (pj.contains("solver_params")) {
                  prob->set_solver_parameters(json_to_parameters(
                      pj.at("solver_params"), pwhere + ".solver_params"));
                }
                problem_summaries.push_back(
                    pname + " (steady_conduction, field=" + field_name + ")");
                problem_manifest.push_back({{"name", pname},
                                            {"kind", pkind},
                                            {"field", field_name}});
                owned_problems.push_back(std::move(prob));
              } else if (pkind == "homogenization") {
                require_known_keys(
                    pj,
                    {"kind", "name", "homogenization_kind", "phase_field",
                     "phi0", "phi1", "scalar_map", "elastic", "cadence",
                     "solver_params"},
                    pwhere);
                if (domain_kind != "periodic") {
                  throw std::invalid_argument(
                      pwhere +
                      ": homogenization requires domain.kind == 'periodic'");
                }
                const std::string hkind_str = require_nonempty_string(
                    pj.at("homogenization_kind"),
                    pwhere + ".homogenization_kind");
                alouette::HomogenizationKind hkind =
                    alouette::HomogenizationKind::Thermal;
                if (hkind_str == "thermal") {
                  hkind = alouette::HomogenizationKind::Thermal;
                } else if (hkind_str == "elastic") {
                  hkind = alouette::HomogenizationKind::Elastic;
                } else {
                  throw std::invalid_argument(
                      pwhere + ".homogenization_kind: unknown kind '" +
                      hkind_str + "' (expected 'thermal' or 'elastic')");
                }
                const std::string phi_field = require_nonempty_string(
                    pj.at("phase_field"), pwhere + ".phase_field");
                if (!state->has_field(phi_field)) {
                  throw std::invalid_argument(
                      pwhere + ".phase_field: unknown field '" + phi_field +
                      "'");
                }
                const double phi0 =
                    pj.contains("phi0")
                        ? require_finite_json_number(pj.at("phi0"),
                                                     pwhere + ".phi0")
                        : 0.0;
                const double phi1 =
                    pj.contains("phi1")
                        ? require_finite_json_number(pj.at("phi1"),
                                                     pwhere + ".phi1")
                        : 1.0;
                auto prob = std::make_unique<alouette::HomogenizationProblem>(
                    pname, *spectral_grid, hkind, exec_opts.execution, comm);
                prob->set_phase_field(phi_field, phi0, phi1);

                if (hkind == alouette::HomogenizationKind::Thermal) {
                  if (!pj.contains("scalar_map")) {
                    throw std::invalid_argument(
                        pwhere +
                        ".scalar_map is required for thermal homogenization");
                  }
                  const auto& sm = pj.at("scalar_map");
                  require_known_keys(sm, {"kind", "rule", "prop0", "prop1"},
                                     pwhere + ".scalar_map");
                  const char* rkey = sm.contains("kind") ? "kind" : "rule";
                  if (!sm.contains(rkey)) {
                    throw std::invalid_argument(
                        pwhere + ".scalar_map.kind (or .rule) is required");
                  }
                  const auto rule = parse_scalar_map_kind(
                      require_nonempty_string(
                          sm.at(rkey),
                          pwhere + ".scalar_map." + std::string(rkey)),
                      pwhere + ".scalar_map");
                  const double prop0 = require_positive_json_number(
                      sm.at("prop0"), pwhere + ".scalar_map.prop0");
                  const double prop1 = require_positive_json_number(
                      sm.at("prop1"), pwhere + ".scalar_map.prop1");
                  prob->set_scalar_map(rule, prop0, prop1);
                } else {
                  if (!pj.contains("elastic")) {
                    throw std::invalid_argument(
                        pwhere +
                        ".elastic is required for elastic homogenization");
                  }
                  const auto& el = pj.at("elastic");
                  require_known_keys(el, {"E0", "nu0", "E1", "nu1"},
                                     pwhere + ".elastic");
                  const double E0 = require_positive_json_number(
                      el.at("E0"), pwhere + ".elastic.E0");
                  const double nu0 = require_finite_json_number(
                      el.at("nu0"), pwhere + ".elastic.nu0");
                  const double E1 = require_positive_json_number(
                      el.at("E1"), pwhere + ".elastic.E1");
                  const double nu1 = require_finite_json_number(
                      el.at("nu1"), pwhere + ".elastic.nu1");
                  prob->set_elastic_isotropic_phases(E0, nu0, E1, nu1);
                }
                if (pj.contains("cadence")) {
                  prob->set_cadence(
                      require_positive_json_int(pj.at("cadence"),
                                                pwhere + ".cadence"));
                }
                if (pj.contains("solver_params")) {
                  prob->set_solver_parameters(json_to_parameters(
                      pj.at("solver_params"), pwhere + ".solver_params"));
                }
                problem_summaries.push_back(
                    pname + " (homogenization, " + hkind_str +
                    ", phase_field=" + phi_field + ")");
                problem_manifest.push_back({{"name", pname},
                                            {"kind", pkind},
                                            {"homogenization_kind", hkind_str},
                                            {"phase_field", phi_field}});
                owned_problems.push_back(std::move(prob));
              } else {
                throw std::invalid_argument(
                    pwhere + ".kind: unknown problem kind '" + pkind +
                    "' (expected spectral_evolution, boundary_evolution, "
                    "steady_conduction, or homogenization)");
              }
            }
          });
        } catch (const std::runtime_error& e) {
          throw std::invalid_argument(e.what());
        }

        // Validate output paths before dry-run or execution.
        const std::string resolved_ckpt_path =
            output_plan.ckpt_path.empty() ? (out_dir + "/checkpoint.h5")
                                          : output_plan.ckpt_path;
        const std::string resolved_csv_path =
            output_plan.csv_path.empty() ? (out_dir + "/diagnostics.csv")
                                         : output_plan.csv_path;

        std::unique_ptr<alouette::VtiPostProcessing> vti_pp;
        std::unique_ptr<alouette::CheckpointPostProcessing> ckpt_pp;
        std::unique_ptr<alouette::CsvDiagnosticsPostProcessing> csv_pp;
        if (output_plan.has_vti) {
          vti_pp = std::make_unique<alouette::VtiPostProcessing>(
              out_dir, out_label, output_plan.vti_fields,
              output_plan.vti_every, comm);
        }
        if (output_plan.has_checkpoint) {
          ckpt_pp = std::make_unique<alouette::CheckpointPostProcessing>(
              resolved_ckpt_path, output_plan.ckpt_every, comm);
        }
        if (output_plan.has_csv) {
          csv_pp = std::make_unique<alouette::CsvDiagnosticsPostProcessing>(
              resolved_csv_path, output_plan.csv_fields, comm,
              output_plan.csv_every);
        }

        if (dry_run) {
          if (rank == 0) {
            std::printf("alouette run --dry-run: configuration valid\n");
            std::printf("  name      = %s\n", run_name.c_str());
            std::printf("  domain    = %s\n", domain_kind.c_str());
            std::printf("  execution = %s\n",
                        exec_opts.execution == alouette::ExecutionKind::Device
                            ? "device"
                            : "host");
            std::printf("  coupling  = %s (dt=%g, steps=%ld",
                        coupling_scheme.c_str(), dt, steps);
            if (coupling_scheme == "picard") {
              std::printf(", max_iters=%d, rtol=%g", picard_max_iters,
                          picard_rtol);
            }
            std::printf(")\n");
            std::printf("  fields    = %zu\n", field_order.size());
            for (const auto& fn : field_order) {
              std::printf("    - %s (history=%s)\n", fn.c_str(),
                          state->has_history(fn) ? "true" : "false");
            }
            std::printf("  problems  = %zu\n", problem_summaries.size());
            for (const auto& ps : problem_summaries) {
              std::printf("    - %s\n", ps.c_str());
            }
            std::printf("  parameters = %zu\n", run_params.size());
            std::printf("  outputs   = dir=%s (vti=%s, checkpoint=%s, csv=%s)\n",
                        out_dir.c_str(), output_plan.has_vti ? "yes" : "no",
                        output_plan.has_checkpoint ? "yes" : "no",
                        output_plan.has_csv ? "yes" : "no");
            if (cli_restart.has_value()) {
              std::printf("  restart   = %s (not loaded under --dry-run)\n",
                          cli_restart->c_str());
            }
            if (has_deferred_jit) {
              std::printf("  jit       = enabled (deferred under --dry-run)\n");
            }
          }
          return 0;
        }

        // Build coupling driver.
        std::unique_ptr<alouette::StaggeredCoupling> staggered;
        std::unique_ptr<alouette::PicardCoupling> picard;
        alouette::CouplingBase* coupling = nullptr;
        if (coupling_scheme == "staggered") {
          staggered = std::make_unique<alouette::StaggeredCoupling>(comm);
          coupling = staggered.get();
        } else {
          picard = std::make_unique<alouette::PicardCoupling>(
              comm, picard_max_iters, picard_rtol);
          coupling = picard.get();
        }
        for (auto& prob : owned_problems) {
          coupling->add_problem(*prob);
        }

        // Restart if requested (must validate before initializing/stepping).
        double t = 0.0;
        nlohmann::json restart_manifest = nullptr;
        if (cli_restart.has_value()) {
          const auto info =
              alouette::load_field_state_h5(*cli_restart, *state, comm);
          t = info.time;
          restart_manifest = {{"path", *cli_restart},
                              {"time", info.time},
                              {"dt", info.dt}};
        }

        coupling->initialize(*state);

        // Execute time loop.
        long completed_steps = 0;
        alouette::SolveReport last_report;
        for (long step = 0; step < steps; ++step) {
          if (staggered) {
            last_report = staggered->execute(*state, t, dt);
          } else {
            last_report = picard->execute(*state, t, dt);
          }
          t += dt;
          ++completed_steps;

          alouette::Parameters flat_metrics;
          flatten_metrics_into("", last_report.metrics, flat_metrics);
          if (vti_pp) {
            vti_pp->execute(*state, t, dt, flat_metrics);
          }
          if (csv_pp) {
            csv_pp->execute(*state, t, dt, flat_metrics);
          }
          if (ckpt_pp) {
            ckpt_pp->execute(*state, t, dt, flat_metrics);
          }
          coupling->execute_post_processings(*state, t, dt);
        }

        // Write run_manifest.json atomically on rank 0.
        const std::string manifest_path = out_dir + "/run_manifest.json";
        nlohmann::json manifest = {
            {"schema_version", 1},
            {"command", "run"},
            {"name", run_name},
            {"status", "completed"},
            {"config_path", config_path},
            {"execution",
             exec_opts.execution == alouette::ExecutionKind::Device ? "device"
                                                                    : "host"},
            {"domain", spec.at("domain")},
            {"parameters", nlohmann::json::parse(run_params.to_json_string())},
            {"fields", field_order},
            {"problems", problem_manifest},
            {"coupling",
             {{"scheme", coupling_scheme},
              {"dt", dt},
              {"requested_steps", steps},
              {"completed_steps", completed_steps},
              {"max_iters", picard_max_iters},
              {"rtol", picard_rtol}}},
            {"final_time", t},
            {"final_metrics",
             nlohmann::json::parse(last_report.metrics.to_json_string())},
            {"outputs",
             {{"dir", out_dir},
              {"label", out_label},
              {"vti", output_plan.has_vti},
              {"checkpoint", output_plan.has_checkpoint ? resolved_ckpt_path
                                                        : ""},
              {"csv", output_plan.has_csv ? resolved_csv_path : ""}}},
            {"restart", restart_manifest},
            {"build_info", nlohmann::json::parse(alouette::build_info_json())}};
        write_manifest_atomic(manifest_path, manifest, comm);

        if (rank == 0) {
          std::printf(
              "alouette run: name=%s status=completed steps=%ld t=%.17g "
              "manifest=%s\n",
              run_name.c_str(), completed_steps, t, manifest_path.c_str());
        }
        return 0;
      });
}

}  // namespace alouette::cli
