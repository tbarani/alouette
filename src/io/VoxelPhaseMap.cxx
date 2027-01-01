// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file VoxelPhaseMap.cxx
 * \brief PhaseMap loaders and local voxel slab fill helpers.
 * \author Tommaso Barani
 */

#include "alouette/io/voxel.h"

#include "io/VoxelText.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {
namespace voxel {
namespace {

using detail::kAxes;
using detail::kMaxPhaseId;
using detail::parseReal;
using detail::tokenize;

/// Validate that the field shape and box origin fit strictly inside `s`.
std::array<int, kAxes> requireBox(const VoxelStructure& s,
                                  const Field<double>& out, int ox, int oy,
                                  int oz) {
  const std::size_t declared = static_cast<std::size_t>(s.nx) *
                               static_cast<std::size_t>(s.ny) *
                               static_cast<std::size_t>(s.nz);
  if (s.voxelCount() != declared) {
    throw std::invalid_argument(
        "fillLocal: the structure's payload length (" +
        std::to_string(s.voxelCount()) + ") does not match its declared "
        "voxel count (" + std::to_string(declared) + " = " +
        std::to_string(s.nx) + " x " + std::to_string(s.ny) + " x " +
        std::to_string(s.nz) + ") -- a corrupt VoxelStructure");
  }
  const std::array<int, kAxes> shape = out.shape3();
  if (shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0) {
    throw std::invalid_argument(
        "fillLocal: the field shape must be positive (got (" +
        std::to_string(shape[0]) + ", " + std::to_string(shape[1]) + ", " +
        std::to_string(shape[2]) + "))");
  }
  if (ox < 0 || oy < 0 || oz < 0) {
    throw std::invalid_argument(
        "fillLocal: the box origin must be non-negative (got (" +
        std::to_string(ox) + ", " + std::to_string(oy) + ", " +
        std::to_string(oz) + "))");
  }
  if (static_cast<std::size_t>(ox) + static_cast<std::size_t>(shape[0]) >
          static_cast<std::size_t>(s.nx) ||
      static_cast<std::size_t>(oy) + static_cast<std::size_t>(shape[1]) >
          static_cast<std::size_t>(s.ny) ||
      static_cast<std::size_t>(oz) + static_cast<std::size_t>(shape[2]) >
          static_cast<std::size_t>(s.nz)) {
    throw std::invalid_argument(
        "fillLocal: the box (" + std::to_string(ox) + ", " +
        std::to_string(oy) + ", " + std::to_string(oz) + ") + slab (" +
        std::to_string(shape[0]) + ", " + std::to_string(shape[1]) + ", " +
        std::to_string(shape[2]) + ") does not fit the structure (" +
        std::to_string(s.nx) + " x " + std::to_string(s.ny) + " x " +
        std::to_string(s.nz) + ")");
  }
  return shape;
}

template <typename ValueAt>
void fillBox(const VoxelStructure& s, const std::array<int, kAxes>& shape,
             int ox, int oy, int oz, Field<double>& out, ValueAt value_at) {
  const std::size_t nx = static_cast<std::size_t>(s.nx);
  const std::size_t ny = static_cast<std::size_t>(s.ny);
  for (int k = 0; k < shape[2]; ++k) {
    for (int j = 0; j < shape[1]; ++j) {
      for (int i = 0; i < shape[0]; ++i) {
        const std::size_t gx =
            static_cast<std::size_t>(ox) + static_cast<std::size_t>(i);
        const std::size_t gy =
            static_cast<std::size_t>(oy) + static_cast<std::size_t>(j);
        const std::size_t gz =
            static_cast<std::size_t>(oz) + static_cast<std::size_t>(k);
        const std::size_t p = gx + nx * (gy + ny * gz);
        out.host(i, j, k) = value_at(p, gx, gy, gz);
      }
    }
  }
}

}  // namespace

PhaseMap PhaseMap::fromCoeffs(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("PhaseMap::fromCoeffs: cannot open " + path +
                             " for reading");
  }
  PhaseMap map;
  std::string line;
  std::size_t phase = 0;
  while (std::getline(in, line)) {
    const std::string where =
        "PhaseMap::fromCoeffs: " + path + ":" + std::to_string(phase + 1);
    const std::vector<std::string> tokens = tokenize(line);
    if (tokens.empty()) {
      throw std::runtime_error(
          where + ": empty line (the table is dense: line i is phase i)");
    }
    if (tokens.size() != 1) {
      throw std::runtime_error(where + ": expected one number, got '" + line +
                               "'");
    }
    const double lambda = parseReal(tokens.front(), where);
    if (!std::isfinite(lambda) || lambda <= 0.0) {
      throw std::runtime_error(where +
                               ": the coefficient must be finite and positive "
                               "(got " +
                               std::to_string(lambda) + ")");
    }
    if (phase > static_cast<std::size_t>(kMaxPhaseId)) {
      throw std::runtime_error(
          where + ": more than 65536 phases (the id space is unsigned_short)");
    }
    map.table_.emplace(static_cast<std::uint16_t>(phase), lambda);
    ++phase;
  }
  if (in.bad()) {
    throw std::runtime_error("PhaseMap::fromCoeffs: read error on " + path);
  }
  return map;
}

PhaseMap PhaseMap::fromJson(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("PhaseMap::fromJson: cannot open " + path +
                             " for reading");
  }
  nlohmann::json document;
  try {
    in >> document;
  } catch (const nlohmann::json::exception& error) {
    throw std::runtime_error("PhaseMap::fromJson: " + path +
                             ": invalid JSON: " + error.what());
  }
  if (!document.is_object() || !document.contains("phases") ||
      !document.at("phases").is_array()) {
    throw std::runtime_error(
        "PhaseMap::fromJson: " + path +
        ": expected an object with a 'phases' array of "
        "{\"id\": ..., \"lambda\": ...} entries");
  }
  PhaseMap map;
  for (const nlohmann::json& entry : document.at("phases")) {
    if (!entry.is_object()) {
      throw std::runtime_error(
          "PhaseMap::fromJson: " + path +
          ": every 'phases' entry must be an object with 'id' and 'lambda'");
    }
    const auto id_it = entry.find("id");
    const auto lambda_it = entry.find("lambda");
    if (id_it == entry.end() || lambda_it == entry.end()) {
      throw std::runtime_error("PhaseMap::fromJson: " + path +
                               ": a phase entry is missing 'id' or 'lambda'");
    }
    const nlohmann::json& id_json = *id_it;
    long long id = 0;
    if (id_json.is_number_unsigned()) {
      const std::uint64_t raw = id_json.get<std::uint64_t>();
      if (raw > static_cast<std::uint64_t>(kMaxPhaseId)) {
        throw std::runtime_error("PhaseMap::fromJson: " + path +
                                 ": phase id " + std::to_string(raw) +
                                 " exceeds the unsigned_short range");
      }
      id = static_cast<long long>(raw);
    } else if (id_json.is_number_integer()) {
      id = id_json.get<long long>();
      if (id < 0) {
        throw std::runtime_error("PhaseMap::fromJson: " + path +
                                 ": phase id " + std::to_string(id) +
                                 " is negative");
      }
      if (id > kMaxPhaseId) {
        throw std::runtime_error("PhaseMap::fromJson: " + path +
                                 ": phase id " + std::to_string(id) +
                                 " exceeds the unsigned_short range");
      }
    } else {
      throw std::runtime_error("PhaseMap::fromJson: " + path +
                               ": phase id must be an integer (got " +
                               id_json.dump() + ")");
    }
    if (!lambda_it->is_number()) {
      throw std::runtime_error("PhaseMap::fromJson: " + path +
                               ": lambda must be a number (got " +
                               lambda_it->dump() + ")");
    }
    const double lambda = lambda_it->get<double>();
    const std::uint16_t phase = static_cast<std::uint16_t>(id);
    if (!std::isfinite(lambda) || lambda <= 0.0) {
      throw std::runtime_error(
          "PhaseMap::fromJson: " + path + ": phase " + std::to_string(phase) +
          " lambda must be finite and positive (got " + std::to_string(lambda) +
          ")");
    }
    if (map.table_.count(phase) != 0) {
      throw std::runtime_error("PhaseMap::fromJson: " + path +
                               ": duplicate phase id " + std::to_string(phase));
    }
    map.table_.emplace(phase, lambda);
  }
  return map;
}

void PhaseMap::define(std::uint16_t id, double lambda) {
  if (!std::isfinite(lambda) || lambda <= 0.0) {
    throw std::invalid_argument(
        "PhaseMap::define: conductivity must be finite and positive (phase " +
        std::to_string(id) + " got " + std::to_string(lambda) + ")");
  }
  table_[id] = lambda;
}

double PhaseMap::at(std::uint16_t id) const {
  const auto it = table_.find(id);
  if (it == table_.end()) {
    throw std::out_of_range("PhaseMap::at: phase id " + std::to_string(id) +
                            " is not mapped (no default conductivity; add it "
                            "to the map)");
  }
  return it->second;
}

void fillLocal(const VoxelStructure& s, const PhaseMap& m, int ox, int oy,
               int oz, Field<double>& out) {
  if (!s.integral) {
    throw std::invalid_argument(
        "fillLocal: the structure is real-valued (float/double SCALARS); "
        "the PhaseMap overload applies to unsigned_short structures only");
  }
  const std::array<int, kAxes> shape = requireBox(s, out, ox, oy, oz);
  fillBox(s, shape, ox, oy, oz, out,
          [&s, &m](std::size_t p, std::size_t gx, std::size_t gy,
                   std::size_t gz) {
            const std::uint16_t id = s.ids[p];
            if (!m.covers(id)) {
              throw std::out_of_range(
                  "fillLocal: phase id " + std::to_string(id) + " at voxel (" +
                  std::to_string(gx) + ", " + std::to_string(gy) + ", " +
                  std::to_string(gz) +
                  ") is not mapped (no default conductivity; add it to the "
                  "phase map)");
            }
            return m.at(id);
          });
}

void fillLocal(const VoxelStructure& s, int ox, int oy, int oz,
               Field<double>& out) {
  if (s.integral) {
    throw std::invalid_argument(
        "fillLocal: the structure is integral (unsigned_short SCALARS); the "
        "unmapped overload applies to real-valued structures only");
  }
  const std::array<int, kAxes> shape = requireBox(s, out, ox, oy, oz);
  fillBox(s, shape, ox, oy, oz, out,
          [&s](std::size_t p, std::size_t gx, std::size_t gy, std::size_t gz) {
            const double value = s.values[p];
            if (!std::isfinite(value) || value <= 0.0) {
              throw std::invalid_argument(
                  "fillLocal: value " + std::to_string(value) + " at voxel (" +
                  std::to_string(gx) + ", " + std::to_string(gy) + ", " +
                  std::to_string(gz) + ") is not finite and positive");
            }
            return value;
          });
}

void fillLocalSlab(const VoxelSlab& slab, const PhaseMap& map,
                   Field<double>& out) {
  if (!slab.header.integral) {
    throw std::invalid_argument(
        "fillLocalSlab: the slab is real-valued (float/double SCALARS); "
        "the PhaseMap overload applies to unsigned_short structures only");
  }
  if (out.residency() != FieldResidency::Host) {
    throw std::invalid_argument(
        "fillLocalSlab: destination Field must be Host-resident");
  }
  const std::array<int, kAxes> shape = out.shape3();
  if (shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0) {
    throw std::invalid_argument(
        "fillLocalSlab: the field shape must be positive");
  }
  if (shape != slab.extents) {
    throw std::invalid_argument(
        "fillLocalSlab: destination shape does not match slab extents");
  }
  const std::size_t expected = static_cast<std::size_t>(shape[0]) *
                               static_cast<std::size_t>(shape[1]) *
                               static_cast<std::size_t>(shape[2]);
  if (slab.ids.size() != expected) {
    throw std::invalid_argument(
        "fillLocalSlab: slab payload length does not match extents");
  }
  for (int k = 0; k < shape[2]; ++k) {
    for (int j = 0; j < shape[1]; ++j) {
      for (int i = 0; i < shape[0]; ++i) {
        const std::size_t p =
            static_cast<std::size_t>(i) +
            static_cast<std::size_t>(shape[0]) *
                (static_cast<std::size_t>(j) +
                 static_cast<std::size_t>(shape[1]) *
                     static_cast<std::size_t>(k));
        const std::uint16_t id = slab.ids[p];
        if (!map.covers(id)) {
          throw std::out_of_range(
              "fillLocalSlab: phase id " + std::to_string(id) + " at voxel (" +
              std::to_string(slab.origin[0] + i) + ", " +
              std::to_string(slab.origin[1] + j) + ", " +
              std::to_string(slab.origin[2] + k) +
              ") is not mapped (no default conductivity; add it to the phase "
              "map)");
        }
        out.host(i, j, k) = map.at(id);
      }
    }
  }
}

void fillLocalSlab(const VoxelSlab& slab, Field<double>& out) {
  if (slab.header.integral) {
    throw std::invalid_argument(
        "fillLocalSlab: the slab is integral (unsigned_short SCALARS); the "
        "unmapped overload applies to real-valued structures only");
  }
  if (out.residency() != FieldResidency::Host) {
    throw std::invalid_argument(
        "fillLocalSlab: destination Field must be Host-resident");
  }
  const std::array<int, kAxes> shape = out.shape3();
  if (shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0) {
    throw std::invalid_argument(
        "fillLocalSlab: the field shape must be positive");
  }
  if (shape != slab.extents) {
    throw std::invalid_argument(
        "fillLocalSlab: destination shape does not match slab extents");
  }
  const std::size_t expected = static_cast<std::size_t>(shape[0]) *
                               static_cast<std::size_t>(shape[1]) *
                               static_cast<std::size_t>(shape[2]);
  if (slab.values.size() != expected) {
    throw std::invalid_argument(
        "fillLocalSlab: slab payload length does not match extents");
  }
  for (int k = 0; k < shape[2]; ++k) {
    for (int j = 0; j < shape[1]; ++j) {
      for (int i = 0; i < shape[0]; ++i) {
        const std::size_t p =
            static_cast<std::size_t>(i) +
            static_cast<std::size_t>(shape[0]) *
                (static_cast<std::size_t>(j) +
                 static_cast<std::size_t>(shape[1]) *
                     static_cast<std::size_t>(k));
        const double value = slab.values[p];
        if (!std::isfinite(value) || value <= 0.0) {
          throw std::invalid_argument(
              "fillLocalSlab: value " + std::to_string(value) + " at voxel (" +
              std::to_string(slab.origin[0] + i) + ", " +
              std::to_string(slab.origin[1] + j) + ", " +
              std::to_string(slab.origin[2] + k) +
              ") is not finite and positive");
        }
        out.host(i, j, k) = value;
      }
    }
  }
}

}  // namespace voxel
}  // namespace alouette
