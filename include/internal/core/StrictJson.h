// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file StrictJson.h
 * \brief Reject duplicate configuration keys before the JSON DOM overwrites them.
 * \author Tommaso Barani
 */
#pragma once

#include <nlohmann/json.hpp>

#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette::detail {
/** \brief Parse one complete configuration document, checking each object separately.
 * \tparam Input A JSON string or stream.
 * \param input Source document.
 * \return Parsed configuration with unique keys.
 */
template <typename Input>
nlohmann::json parseStrictJson(Input& input) {
  using Json = nlohmann::json;
  std::vector<std::set<std::string>> scopes;
  return Json::parse(input, [&](int, Json::parse_event_t event, Json& value) {
    if (event == Json::parse_event_t::object_start) {
      scopes.emplace_back();
    } else if (event == Json::parse_event_t::object_end) {
      scopes.pop_back();
    } else if (event == Json::parse_event_t::key) {
      const auto& key = value.get_ref<const std::string&>();
      if (!scopes.back().insert(key).second) {
        throw std::invalid_argument("duplicate key '" + key + "'");
      }
    }
    return true;
  });
}
}  // namespace alouette::detail
