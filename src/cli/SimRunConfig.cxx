// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file SimRunConfig.cxx
 * \brief CLI option parsing, JSON validation, and FieldState setup for `alouette run`.
 * \author Tommaso Barani
 */

#include "cli/SimRunConfig.h"

#include "fft/PencilBoxes.h"
#include "cli/PeriodicRunner.h"
#include "alouette/core/Collective.h"
#include "alouette/core/ScalarExpr.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace alouette::cli::detail {
namespace {

constexpr unsigned kDefaultNoiseSeed = 12345u;
constexpr double kDefaultNoiseAmp = 0.1;
constexpr double kDefaultTanhWidth = 1.0;

long requireNonnegativeJsonLong(const nlohmann::json& value,
                                const std::string& where) {
  if (!value.is_number_integer() && !value.is_number_unsigned()) {
    throw std::invalid_argument(where + " must be an integer");
  }
  if (value.is_number_unsigned()) {
    const unsigned long long v = value.get<unsigned long long>();
    if (v > static_cast<unsigned long long>(
                std::numeric_limits<long>::max())) {
      throw std::invalid_argument(where + " must be a non-negative integer");
    }
    return static_cast<long>(v);
  }
  const long long v = value.get<long long>();
  if (v < 0 || v > std::numeric_limits<long>::max()) {
    throw std::invalid_argument(where + " must be a non-negative integer");
  }
  return static_cast<long>(v);
}

unsigned requireJsonSeed(const nlohmann::json& value,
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

bool parseStrictInt64(const std::string& text, long long& out) noexcept {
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

bool parseStrictDouble(const std::string& text, double& out) noexcept {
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

bool parseStrictBool(const std::string& text, bool& out) noexcept {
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

nlohmann::json parseOverrideValue(const nlohmann::json& existing,
                                  const std::string& raw,
                                  const std::string& path) {
  if (existing.is_boolean()) {
    bool b = false;
    if (!parseStrictBool(raw, b)) {
      throw std::invalid_argument("--set " + path +
                                  ": expected boolean (true/false/1/0), got '" +
                                  raw + "'");
    }
    return b;
  }
  if (existing.is_number_integer() || existing.is_number_unsigned()) {
    long long v = 0;
    if (!parseStrictInt64(raw, v)) {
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
    if (!parseStrictDouble(raw, d)) {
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
    if (parseStrictBool(raw, b) && (raw == "true" || raw == "false")) {
      return b;
    }
    if (parseStrictInt64(raw, iv)) {
      return iv;
    }
    if (parseStrictDouble(raw, dv)) {
      return dv;
    }
    return raw;
  }
  throw std::invalid_argument("--set " + path +
                              ": cannot override JSON object or array with a "
                              "scalar value");
}

std::vector<std::string> splitDottedPath(const std::string& path) {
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

void applyJsonOverride(nlohmann::json& root, const std::string& expr) {
  const std::size_t eq = expr.find('=');
  if (eq == std::string::npos) {
    throw std::invalid_argument("--set '" + expr +
                                "': expected <key.path=value>");
  }
  const std::string key_path = expr.substr(0, eq);
  const std::string raw_value = expr.substr(eq + 1);
  const std::vector<std::string> segments = splitDottedPath(key_path);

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
        *it = parseOverrideValue(*it, raw_value, key_path);
        return;
      }
      node = &(*it);
    } else if (node->is_array()) {
      long long idx = -1;
      if (!parseStrictInt64(seg, idx) || idx < 0 ||
          static_cast<std::size_t>(idx) >= node->size()) {
        throw std::invalid_argument("--set '" + key_path +
                                    "': invalid array index '" + seg + "'");
      }
      nlohmann::json& elem = (*node)[static_cast<std::size_t>(idx)];
      if (is_leaf) {
        elem = parseOverrideValue(elem, raw_value, key_path);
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

alouette::Parameters filterExprParameters(const alouette::Parameters& params) {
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
      filtered.set(key, params.getDouble(key));
    }
  }
  return filtered;
}

std::shared_ptr<const alouette::Coefficient> makeExprCoefficient(
    const std::string& formula, const alouette::Parameters& run_params,
    const std::string& where) {
  if (formula.empty()) {
    throw std::invalid_argument(where + ": formula must not be empty");
  }
  return std::make_shared<alouette::ExprCoefficient>(
      formula, filterExprParameters(run_params));
}

std::shared_ptr<const alouette::Coefficient> parseInitialCondition(
    const nlohmann::json& ic, const alouette::CoefficientGrid& geom,
    const alouette::Parameters& run_params, const std::string& where) {
  requireObject(ic, where);
  const std::string kind =
      requireNonemptyString(ic.at("kind"), where + ".kind");
  if (kind == "uniform") {
    requireKnownKeys(ic, {"kind", "value"}, where);
    const double value =
        ic.contains("value")
            ? requireFiniteJsonNumber(ic.at("value"), where + ".value")
            : 0.0;
    return std::make_shared<alouette::ConstantCoefficient>(value);
  }
  if (kind == "noise") {
    requireKnownKeys(ic, {"kind", "mean", "amplitude", "seed"}, where);
    const double mean =
        ic.contains("mean")
            ? requireFiniteJsonNumber(ic.at("mean"), where + ".mean")
            : 0.0;
    const double amplitude =
        ic.contains("amplitude")
            ? requireNonnegativeJsonNumber(ic.at("amplitude"),
                                           where + ".amplitude")
            : kDefaultNoiseAmp;
    const unsigned seed =
        ic.contains("seed") ? requireJsonSeed(ic.at("seed"), where + ".seed")
                            : kDefaultNoiseSeed;
    return std::make_shared<alouette::NoiseCoefficient>(mean, amplitude, seed);
  }
  if (kind == "tanh_circle") {
    requireKnownKeys(
        ic, {"kind", "center", "radius", "width", "inside", "outside"}, where);
    double cx = geom.x_origin + 0.5 * geom.lx;
    double cy = geom.y_origin + 0.5 * geom.ly;
    if (ic.contains("center")) {
      const auto& c = ic.at("center");
      if (!c.is_array() || c.size() != 2) {
        throw std::invalid_argument(where + ".center must be [cx, cy]");
      }
      cx = requireFiniteJsonNumber(c[0], where + ".center[0]");
      cy = requireFiniteJsonNumber(c[1], where + ".center[1]");
    }
    if (!ic.contains("radius")) {
      throw std::invalid_argument(where + ".radius is required");
    }
    const double radius =
        requireNonnegativeJsonNumber(ic.at("radius"), where + ".radius");
    const double width =
        ic.contains("width")
            ? requirePositiveJsonNumber(ic.at("width"), where + ".width")
            : kDefaultTanhWidth;
    const double inside =
        ic.contains("inside")
            ? requireFiniteJsonNumber(ic.at("inside"), where + ".inside")
            : 1.0;
    const double outside =
        ic.contains("outside")
            ? requireFiniteJsonNumber(ic.at("outside"), where + ".outside")
            : 0.0;
    return std::make_shared<alouette::TanhCircleCoefficient>(
        cx, cy, radius, width, inside, outside);
  }
  if (kind == "expr") {
    requireKnownKeys(ic, {"kind", "formula"}, where);
    if (!ic.contains("formula")) {
      throw std::invalid_argument(where + ".formula is required");
    }
    return makeExprCoefficient(
        requireNonemptyString(ic.at("formula"), where + ".formula"), run_params,
        where);
  }
  throw std::invalid_argument(
      where + ".kind: unknown initial condition '" + kind +
      "' (expected uniform, noise, tanh_circle, or expr)");
}

alouette::BoundarySide parseBcSide(const std::string& key,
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

alouette::FftKind extractPeriodicFftKind(const nlohmann::json& problems) {
  std::optional<alouette::FftKind> chosen;
  for (std::size_t idx = 0; idx < problems.size(); ++idx) {
    const auto& p = problems[idx];
    if (!p.is_object()) {
      continue;
    }
    const std::string kind = p.value("kind", "");
    std::string fft_name;
    if (kind == "spectral_evolution") {
      if (p.contains("integratorParams") &&
          p["integratorParams"].is_object() &&
          p["integratorParams"].contains("fft")) {
        fft_name = requireNonemptyString(
            p["integratorParams"]["fft"],
            "problems[" + std::to_string(idx) + "].integratorParams.fft");
      } else if (p.contains("solver_params") &&
                 p["solver_params"].is_object() &&
                 p["solver_params"].contains("fft")) {
        fft_name = requireNonemptyString(
            p["solver_params"]["fft"],
            "problems[" + std::to_string(idx) + "].solver_params.fft");
      }
    } else if (kind == "homogenization") {
      if (p.contains("solver_params") && p["solver_params"].is_object() &&
          p["solver_params"].contains("fft")) {
        fft_name = requireNonemptyString(
            p["solver_params"]["fft"],
            "problems[" + std::to_string(idx) + "].solver_params.fft");
      }
    } else {
      continue;
    }
    const alouette::FftKind k =
        fft_name.empty() ? alouette::FftKind::R2C : parseFftKind(fft_name);
    if (chosen.has_value() && *chosen != k) {
      throw std::invalid_argument(
          "all periodic problems in one run must use the same FFT kind "
          "('r2c' or 'c2c')");
    }
    chosen = k;
  }
  return chosen.value_or(alouette::FftKind::R2C);
}

void parseOutputsSection(const nlohmann::json& spec,
                         const SimRunCliOptions& opts, SimRunConfig& cfg) {
  cfg.out_label = cfg.run_name;
  if (spec.contains("outputs")) {
    const auto& out_json = spec.at("outputs");
    requireKnownKeys(out_json, {"dir", "label", "vti", "checkpoint", "csv"},
                     "outputs");
    if (out_json.contains("dir")) {
      cfg.out_dir = requireNonemptyString(out_json.at("dir"), "outputs.dir");
    }
    if (out_json.contains("label")) {
      cfg.out_label =
          requireNonemptyString(out_json.at("label"), "outputs.label");
    }
    if (out_json.contains("vti")) {
      const auto& vti_json = out_json.at("vti");
      requireKnownKeys(vti_json, {"every", "fields", "initial"}, "outputs.vti");
      cfg.output_plan.has_vti = true;
      cfg.output_plan.vti_every =
          vti_json.contains("every")
              ? requirePositiveJsonInt(vti_json.at("every"),
                                       "outputs.vti.every")
              : 1;
      if (vti_json.contains("initial")) {
        if (!vti_json.at("initial").is_boolean()) {
          throw std::invalid_argument("outputs.vti.initial must be a boolean");
        }
        cfg.output_plan.vti_initial = vti_json.at("initial").get<bool>();
      }
      if (vti_json.contains("fields")) {
        cfg.output_plan.vti_fields = requireStringArray(
            vti_json.at("fields"), "outputs.vti.fields", false);
      }
    }
    if (out_json.contains("checkpoint")) {
      const auto& ck_json = out_json.at("checkpoint");
      requireKnownKeys(ck_json, {"path", "every"}, "outputs.checkpoint");
      cfg.output_plan.has_checkpoint = true;
      cfg.output_plan.ckpt_every =
          ck_json.contains("every")
              ? requirePositiveJsonInt(ck_json.at("every"),
                                       "outputs.checkpoint.every")
              : 1;
      if (ck_json.contains("path")) {
        cfg.output_plan.ckpt_path =
            requireNonemptyString(ck_json.at("path"), "outputs.checkpoint.path");
      }
    }
    if (out_json.contains("csv")) {
      const auto& csv_json = out_json.at("csv");
      requireKnownKeys(csv_json, {"path", "every", "fields"}, "outputs.csv");
      cfg.output_plan.has_csv = true;
      cfg.output_plan.csv_every =
          csv_json.contains("every")
              ? requirePositiveJsonInt(csv_json.at("every"),
                                       "outputs.csv.every")
              : 1;
      if (csv_json.contains("path")) {
        cfg.output_plan.csv_path =
            requireNonemptyString(csv_json.at("path"), "outputs.csv.path");
      }
      if (csv_json.contains("fields")) {
        cfg.output_plan.csv_fields = requireStringArray(
            csv_json.at("fields"), "outputs.csv.fields", true);
      }
    }
  }
  if (opts.cli_out.has_value()) {
    cfg.out_dir = *opts.cli_out;
  }
}

}  // namespace

void requireObject(const nlohmann::json& value, const std::string& where) {
  if (!value.is_object()) {
    throw std::invalid_argument(where + " must be a JSON object");
  }
}

void requireKnownKeys(const nlohmann::json& obj,
                      std::initializer_list<const char*> allowed,
                      const std::string& where) {
  requireObject(obj, where);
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

double requireFiniteJsonNumber(const nlohmann::json& value,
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

double requirePositiveJsonNumber(const nlohmann::json& value,
                                 const std::string& where) {
  const double num = requireFiniteJsonNumber(value, where);
  if (!(num > 0.0)) {
    throw std::invalid_argument(where + " must be > 0");
  }
  return num;
}

double requireNonnegativeJsonNumber(const nlohmann::json& value,
                                    const std::string& where) {
  const double num = requireFiniteJsonNumber(value, where);
  if (num < 0.0) {
    throw std::invalid_argument(where + " must be >= 0");
  }
  return num;
}

int requirePositiveJsonInt(const nlohmann::json& value,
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

std::string requireNonemptyString(const nlohmann::json& value,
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

std::vector<std::string> requireStringArray(const nlohmann::json& value,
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
    out.push_back(
        requireNonemptyString(value[i], where + "[" + std::to_string(i) + "]"));
  }
  return out;
}

alouette::Parameters jsonToParameters(const nlohmann::json& obj,
                                      const std::string& where) {
  requireObject(obj, where);
  return alouette::Parameters::fromJsonString(obj.dump());
}

std::shared_ptr<const alouette::Coefficient> parseScalarCoefficient(
    const nlohmann::json& node, const alouette::Parameters& run_params,
    const std::string& where) {
  if (node.is_number()) {
    return std::make_shared<alouette::ConstantCoefficient>(
        requireFiniteJsonNumber(node, where));
  }
  if (node.is_object()) {
    if (node.contains("expr")) {
      requireKnownKeys(node, {"expr"}, where);
      return makeExprCoefficient(
          requireNonemptyString(node.at("expr"), where + ".expr"), run_params,
          where);
    }
    if (node.contains("formula")) {
      requireKnownKeys(node, {"formula"}, where);
      return makeExprCoefficient(
          requireNonemptyString(node.at("formula"), where + ".formula"),
          run_params, where);
    }
    if (node.contains("value")) {
      requireKnownKeys(node, {"value"}, where);
      return std::make_shared<alouette::ConstantCoefficient>(
          requireFiniteJsonNumber(node.at("value"), where + ".value"));
    }
  }
  throw std::invalid_argument(where +
                              " must be a number or {\"expr\": \"...\"}");
}

alouette::ThermalPhaseFieldParams parseThermalPfParams(
    const nlohmann::json& obj, const std::string& where) {
  requireKnownKeys(obj,
                   {"alphaAlpha", "alphaBeta", "latent", "melting", "cp", "W",
                    "kappa", "L_phi", "stabilization"},
                   where);
  alouette::ThermalPhaseFieldParams p;
  if (obj.contains("alphaAlpha")) {
    p.alpha_alpha = requireNonnegativeJsonNumber(obj.at("alphaAlpha"),
                                                 where + ".alphaAlpha");
  }
  if (obj.contains("alphaBeta")) {
    p.alpha_beta = requireNonnegativeJsonNumber(obj.at("alphaBeta"),
                                                where + ".alphaBeta");
  }
  if (obj.contains("latent")) {
    p.latent = requireFiniteJsonNumber(obj.at("latent"), where + ".latent");
  }
  if (obj.contains("melting")) {
    p.melting = requirePositiveJsonNumber(obj.at("melting"), where + ".melting");
  }
  if (obj.contains("cp")) {
    p.cp = requirePositiveJsonNumber(obj.at("cp"), where + ".cp");
  }
  if (obj.contains("W")) {
    p.W = requireNonnegativeJsonNumber(obj.at("W"), where + ".W");
  }
  if (obj.contains("kappa")) {
    p.kappa = requireNonnegativeJsonNumber(obj.at("kappa"), where + ".kappa");
  }
  if (obj.contains("L_phi")) {
    p.L_phi = requireNonnegativeJsonNumber(obj.at("L_phi"), where + ".L_phi");
  }
  if (obj.contains("stabilization")) {
    p.stabilization = requireFiniteJsonNumber(obj.at("stabilization"),
                                              where + ".stabilization");
  }
  return p;
}

void parseBoundaryConditions(const nlohmann::json& bcs_json,
                             const alouette::Parameters& run_params,
                             const std::string& where,
                             std::vector<alouette::BoundaryCondition>& out) {
  requireObject(bcs_json, where);
  for (auto it = bcs_json.begin(); it != bcs_json.end(); ++it) {
    const std::string side_key = it.key();
    const std::string item_where = where + "." + side_key;
    const alouette::BoundarySide side = parseBcSide(side_key, item_where);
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
            ": [lo, hi] array is only valid for side 'x' or 'y' with 2 "
            "entries");
      }
      const double lo = requireFiniteJsonNumber(spec[0], item_where + "[0]");
      const double hi = requireFiniteJsonNumber(spec[1], item_where + "[1]");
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
        requireKnownKeys(spec, {"insulated"}, item_where);
        if (!spec.at("insulated").is_boolean() ||
            !spec.at("insulated").get<bool>()) {
          throw std::invalid_argument(item_where +
                                      ".insulated must be boolean true");
        }
        out.push_back(alouette::BoundaryCondition::insulated(side));
        continue;
      }
      if (spec.contains("dirichlet")) {
        requireKnownKeys(spec, {"dirichlet"}, item_where);
        const nlohmann::json& d = spec.at("dirichlet");
        if (d.is_number()) {
          out.push_back(alouette::BoundaryCondition::dirichlet(
              side, requireFiniteJsonNumber(d, item_where + ".dirichlet")));
        } else if (d.is_object()) {
          out.push_back(alouette::BoundaryCondition::dirichlet(
              side,
              parseScalarCoefficient(d, run_params, item_where + ".dirichlet")));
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

alouette::homogenization::composite::ScalarMap parseScalarMapKind(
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
      where + ": unknown scalarMap '" + text +
      "' (expected h_interpolation, voigt, reuss, or threshold)");
}

std::function<double(double)> makeFieldExprMap(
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
      base_values.push_back(run_params.getDouble(key));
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

SimRunCliOptions parseSimRunCliArgs(int argc, char** argv) {
  SimRunCliOptions opts;
  for (int k = 1; k < argc; ++k) {
    const std::string arg = argv[k];
    auto next = [&](const char* flag) -> std::string {
      return nextValue(argc, argv, k, flag);
    };
    if (k == 1 && (arg == "run" || arg == "sim_run")) {
      continue;
    }
    if (arg == "--config") {
      if (!opts.config_path.empty()) {
        throw std::invalid_argument("duplicate config file argument");
      }
      opts.config_path = next("--config");
    } else if (arg == "--set") {
      opts.set_overrides.push_back(next("--set"));
    } else if (arg == "--steps") {
      opts.cli_steps = nonnegativeLong(next("--steps"), "--steps");
    } else if (arg == "--dt") {
      opts.cli_dt = positiveDouble(next("--dt"), "--dt");
    } else if (arg == "--out") {
      const std::string dir = next("--out");
      if (dir.empty()) {
        throw std::invalid_argument("--out must not be empty");
      }
      opts.cli_out = dir;
    } else if (arg == "--restart") {
      const std::string path = next("--restart");
      if (path.empty()) {
        throw std::invalid_argument("--restart must not be empty");
      }
      opts.cli_restart = path;
    } else if (arg == "--jit") {
      opts.allow_jit = true;
    } else if (arg == "--dry-run") {
      opts.dry_run = true;
    } else if (tryParseExecutionFlag(argc, argv, k, opts.exec_opts)) {
      // handled by ExecutionOptions
    } else if (!arg.starts_with("-")) {
      if (!opts.config_path.empty()) {
        throw std::invalid_argument("unexpected positional argument '" + arg +
                                    "'");
      }
      opts.config_path = arg;
    } else {
      throw std::invalid_argument("unknown argument '" + arg + "'");
    }
  }
  if (opts.config_path.empty()) {
    throw std::invalid_argument("missing required <config.json>");
  }
  return opts;
}

SimRunConfig parseSimRunConfig(nlohmann::json& spec,
                               const SimRunCliOptions& opts, void* comm) {
  SimRunConfig cfg;
  try {
    alouette::core::collectiveGuard(comm, "run config", [&] {
      requireKnownKeys(spec,
                       {"name", "parameters", "domain", "fields", "problems",
                        "coupling", "outputs"},
                       "config");

      for (const auto& ov : opts.set_overrides) {
        applyJsonOverride(spec, ov);
      }

      if (spec.contains("name")) {
        cfg.run_name = requireNonemptyString(spec.at("name"), "name");
      }
      if (spec.contains("parameters")) {
        cfg.run_params = jsonToParameters(spec.at("parameters"), "parameters");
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
      requireObject(domain_json, "domain");
      cfg.domain_kind =
          requireNonemptyString(domain_json.at("kind"), "domain.kind");
      if (cfg.domain_kind == "periodic") {
        requireKnownKeys(domain_json,
                         {"kind", "nx", "ny", "nz", "lx", "ly", "lz"},
                         "domain");
        const int nx =
            requirePositiveJsonInt(domain_json.at("nx"), "domain.nx");
        const int ny =
            requirePositiveJsonInt(domain_json.at("ny"), "domain.ny");
        const int nz = domain_json.contains("nz")
                           ? requirePositiveJsonInt(domain_json.at("nz"),
                                                    "domain.nz")
                           : 1;
        const double lx =
            requirePositiveJsonNumber(domain_json.at("lx"), "domain.lx");
        const double ly =
            requirePositiveJsonNumber(domain_json.at("ly"), "domain.ly");
        const double lz = domain_json.contains("lz")
                              ? requirePositiveJsonNumber(domain_json.at("lz"),
                                                          "domain.lz")
                              : 1.0;
        cfg.spectral_grid.emplace(nx, ny, nz, lx, ly, lz);
      } else if (cfg.domain_kind == "boundary_2d") {
        requireKnownKeys(domain_json,
                         {"kind", "nx", "ny", "lx", "ly", "xOrigin", "yOrigin"},
                         "domain");
        const int nx =
            requirePositiveJsonInt(domain_json.at("nx"), "domain.nx");
        const int ny =
            requirePositiveJsonInt(domain_json.at("ny"), "domain.ny");
        const double lx =
            requirePositiveJsonNumber(domain_json.at("lx"), "domain.lx");
        const double ly =
            requirePositiveJsonNumber(domain_json.at("ly"), "domain.ly");
        const double x0 = domain_json.contains("xOrigin")
                              ? requireFiniteJsonNumber(domain_json.at("xOrigin"),
                                                        "domain.xOrigin")
                              : 0.0;
        const double y0 = domain_json.contains("yOrigin")
                              ? requireFiniteJsonNumber(domain_json.at("yOrigin"),
                                                        "domain.yOrigin")
                              : 0.0;
        cfg.boundary_grid.emplace(nx, ny, lx, ly, comm, x0, y0);
      } else {
        throw std::invalid_argument(
            "domain.kind: unknown kind '" + cfg.domain_kind +
            "' (expected 'periodic' or 'boundary_2d')");
      }

      const auto& problems_json = spec.at("problems");
      if (!problems_json.is_array() || problems_json.empty()) {
        throw std::invalid_argument("problems must be a non-empty JSON array");
      }
      if (cfg.domain_kind == "periodic") {
        cfg.periodic_fft = extractPeriodicFftKind(problems_json);
      }

      const auto& coupling_json = spec.contains("coupling")
                                      ? spec.at("coupling")
                                      : nlohmann::json::object();
      requireKnownKeys(coupling_json,
                       {"scheme", "dt", "steps", "tEnd", "adaptive",
                        "maxIters", "rtol"},
                       "coupling");
      if (coupling_json.contains("scheme")) {
        cfg.coupling_scheme =
            requireNonemptyString(coupling_json.at("scheme"), "coupling.scheme");
      }
      if (cfg.coupling_scheme != "staggered" &&
          cfg.coupling_scheme != "picard") {
        throw std::invalid_argument("coupling.scheme: unknown scheme '" +
                                    cfg.coupling_scheme +
                                    "' (expected 'staggered' or 'picard')");
      }
      if (opts.cli_dt.has_value()) {
        cfg.dt = *opts.cli_dt;
      } else if (coupling_json.contains("dt")) {
        cfg.dt = requirePositiveJsonNumber(coupling_json.at("dt"),
                                           "coupling.dt");
      } else {
        throw std::invalid_argument(
            "coupling.dt is required (or pass --dt)");
      }
      if (coupling_json.contains("adaptive")) {
        const auto& adap = coupling_json.at("adaptive");
        requireKnownKeys(
            adap,
            {"rtol", "atol", "dtMin", "dtMax", "safety", "minShrink",
             "maxGrowth", "rejectShrink", "deadbandLow", "deadbandHigh",
             "maxRejections", "maxSteps", "usePi"},
            "coupling.adaptive");
        cfg.adaptive = true;
        if (adap.contains("rtol")) {
          cfg.adaptive_opts.rtol = requirePositiveJsonNumber(
              adap.at("rtol"), "coupling.adaptive.rtol");
        }
        if (adap.contains("atol")) {
          cfg.adaptive_opts.atol = requirePositiveJsonNumber(
              adap.at("atol"), "coupling.adaptive.atol");
        }
        if (adap.contains("dtMin")) {
          cfg.adaptive_opts.dt_min = requirePositiveJsonNumber(
              adap.at("dtMin"), "coupling.adaptive.dtMin");
        }
        if (adap.contains("dtMax")) {
          cfg.adaptive_opts.dt_max = requirePositiveJsonNumber(
              adap.at("dtMax"), "coupling.adaptive.dtMax");
        }
        if (adap.contains("safety")) {
          cfg.adaptive_opts.safety = requirePositiveJsonNumber(
              adap.at("safety"), "coupling.adaptive.safety");
        }
        if (adap.contains("minShrink")) {
          cfg.adaptive_opts.min_shrink = requirePositiveJsonNumber(
              adap.at("minShrink"), "coupling.adaptive.minShrink");
        }
        if (adap.contains("maxGrowth")) {
          cfg.adaptive_opts.max_growth = requirePositiveJsonNumber(
              adap.at("maxGrowth"), "coupling.adaptive.maxGrowth");
        }
        if (adap.contains("rejectShrink")) {
          cfg.adaptive_opts.reject_shrink = requirePositiveJsonNumber(
              adap.at("rejectShrink"), "coupling.adaptive.rejectShrink");
        }
        if (adap.contains("deadbandLow")) {
          cfg.adaptive_opts.deadband_low = requirePositiveJsonNumber(
              adap.at("deadbandLow"), "coupling.adaptive.deadbandLow");
        }
        if (adap.contains("deadbandHigh")) {
          cfg.adaptive_opts.deadband_high = requirePositiveJsonNumber(
              adap.at("deadbandHigh"), "coupling.adaptive.deadbandHigh");
        }
        if (adap.contains("maxRejections")) {
          cfg.adaptive_opts.max_rejections = requirePositiveJsonInt(
              adap.at("maxRejections"), "coupling.adaptive.maxRejections");
        }
        if (adap.contains("maxSteps")) {
          cfg.adaptive_opts.max_steps = requirePositiveJsonInt(
              adap.at("maxSteps"), "coupling.adaptive.maxSteps");
        }
        if (adap.contains("usePi")) {
          if (!adap.at("usePi").is_boolean()) {
            throw std::invalid_argument(
                "coupling.adaptive.usePi: expected boolean");
          }
          cfg.adaptive_opts.use_pi = adap.at("usePi").get<bool>();
        }
        cfg.adaptive_opts.validate();
        if (!coupling_json.contains("tEnd")) {
          throw std::invalid_argument(
              "coupling.tEnd is required when coupling.adaptive is set");
        }
        cfg.t_end = requirePositiveJsonNumber(coupling_json.at("tEnd"),
                                              "coupling.tEnd");
        if (opts.cli_steps.has_value()) {
          cfg.steps = *opts.cli_steps;
        } else if (coupling_json.contains("steps")) {
          cfg.steps = requireNonnegativeJsonLong(coupling_json.at("steps"),
                                                 "coupling.steps");
        }
        if (!adap.contains("maxSteps") && cfg.steps > 0) {
          cfg.adaptive_opts.max_steps = static_cast<int>(cfg.steps);
        }
      } else {
        if (coupling_json.contains("tEnd")) {
          throw std::invalid_argument(
              "coupling.tEnd requires coupling.adaptive");
        }
        if (opts.cli_steps.has_value()) {
          cfg.steps = *opts.cli_steps;
        } else if (coupling_json.contains("steps")) {
          cfg.steps = requireNonnegativeJsonLong(coupling_json.at("steps"),
                                                 "coupling.steps");
        } else {
          throw std::invalid_argument(
              "coupling.steps is required (or pass --steps)");
        }
      }
      if (coupling_json.contains("maxIters")) {
        cfg.picard_max_iters = requirePositiveJsonInt(
            coupling_json.at("maxIters"), "coupling.maxIters");
      }
      if (coupling_json.contains("rtol")) {
        cfg.picard_rtol = requireNonnegativeJsonNumber(coupling_json.at("rtol"),
                                                       "coupling.rtol");
      }

      parseOutputsSection(spec, opts, cfg);
    });
  } catch (const std::runtime_error& e) {
    throw std::invalid_argument(e.what());
  }
  return cfg;
}

std::unique_ptr<alouette::FieldState> createFieldState(
    const SimRunConfig& cfg, ExecutionKind execution, void* comm) {
  if (cfg.domain_kind == "periodic") {
    const auto& sg = *cfg.spectral_grid;
    const auto [in_box, out_box] =
        alouette::detail::pencilBoxes(cfg.periodic_fft, {sg.Nx, sg.Ny, sg.Nz},
                                      comm);
    (void)out_box;
    const int local_nx = in_box.high[0] - in_box.low[0] + 1;
    const int local_ny = in_box.high[1] - in_box.low[1] + 1;
    const int local_nz = in_box.high[2] - in_box.low[2] + 1;
    return std::make_unique<alouette::FieldState>(
        sg, execution, local_nx, local_ny, local_nz, in_box.low[0],
        in_box.low[1], in_box.low[2]);
  }
  return std::make_unique<alouette::FieldState>(*cfg.boundary_grid, execution);
}

void populateFieldState(const nlohmann::json& spec, SimRunConfig& cfg,
                        alouette::FieldState& state,
                        std::vector<std::string>& field_order, void* comm) {
  try {
    alouette::core::collectiveGuard(comm, "run fields", [&] {
      const auto& fields_json = spec.at("fields");
      requireObject(fields_json, "fields");
      if (fields_json.empty()) {
        throw std::invalid_argument("fields must not be empty");
      }
      for (auto it = fields_json.begin(); it != fields_json.end(); ++it) {
        const std::string fname = it.key();
        const std::string fwhere = "fields." + fname;
        if (fname.empty()) {
          throw std::invalid_argument("field name must not be empty");
        }
        requireKnownKeys(it.value(), {"initialCondition", "history"}, fwhere);
        bool with_history = true;
        if (it.value().contains("history")) {
          if (!it.value().at("history").is_boolean()) {
            throw std::invalid_argument(fwhere + ".history must be a boolean");
          }
          with_history = it.value().at("history").get<bool>();
        }
        state.addField(fname, with_history);
        field_order.push_back(fname);

        if (it.value().contains("initialCondition")) {
          const auto coeff = parseInitialCondition(
              it.value().at("initialCondition"), state.geometry(),
              cfg.run_params, fwhere + ".initialCondition");
          state.initializeField(fname, *coeff, 0.0);
        } else {
          const alouette::ConstantCoefficient zero(0.0);
          state.initializeField(fname, zero, 0.0);
        }
      }
      if (cfg.output_plan.has_vti && cfg.output_plan.vti_fields.empty()) {
        cfg.output_plan.vti_fields = field_order;
      }
      for (const auto& vf : cfg.output_plan.vti_fields) {
        if (!state.hasField(vf)) {
          throw std::invalid_argument("outputs.vti.fields: unknown field '" +
                                      vf + "'");
        }
      }
      for (const auto& cf : cfg.output_plan.csv_fields) {
        if (!state.hasField(cf)) {
          throw std::invalid_argument("outputs.csv.fields: unknown field '" +
                                      cf + "'");
        }
      }
    });
  } catch (const std::runtime_error& e) {
    throw std::invalid_argument(e.what());
  }
}

}  // namespace alouette::cli::detail
