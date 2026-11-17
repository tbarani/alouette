// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file ic_probe.cxx
 * \brief Standalone reproduction of the MONO-1 initial-condition generator.
 * \author Tommaso Barani
 *
 * The generator below is a VERBATIM copy of `build_offcritical_state` and its
 * helpers from `tests/test_monotone_schedule.cxx`. Nothing is reordered: the
 * arithmetic order is part of the cross-repository contract.
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int kGrid = 64;
constexpr double kCellLength = 12.0;
constexpr double kBandMin = 3.0;
constexpr double kBandSpan = 2.0;
constexpr double kThresholdSigma = -1.3970928192138672;
constexpr double kInterfaceWidth = 0.5;
constexpr int kModes = 128;
constexpr int kPoints = 4;

struct InitialState {
  std::vector<double> phi;
  double mean = 0.0;
  double fraction_second = 0.0;
  double rms_wavenumber = 0.0;
};

std::uint64_t splitmix64(std::uint64_t value) {
  value += 0x9E3779B97F4A7C15ull;
  std::uint64_t mixed = value;
  mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9ull;
  mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBull;
  return mixed ^ (mixed >> 31);
}

double unit_interval(std::uint64_t bits) {
  return static_cast<double>(bits >> 11) * (1.0 / 9007199254740992.0);
}

InitialState build_offcritical_state(long long identity) {
  const double pi = 3.14159265358979323846;
  std::vector<int> wave_x(static_cast<std::size_t>(kModes), 0);
  std::vector<int> wave_y(static_cast<std::size_t>(kModes), 0);
  std::vector<double> phase(static_cast<std::size_t>(kModes), 0.0);
  double wavenumber_square_sum = 0.0;
  for (int m = 0; m < kModes; ++m) {
    const std::uint64_t stream =
        static_cast<std::uint64_t>(identity) * 1000003u + static_cast<std::uint64_t>(m) * 3u;
    const double angle = 2.0 * pi * unit_interval(splitmix64(stream));
    const double radius = kBandMin + kBandSpan * unit_interval(splitmix64(stream + 1u));
    const double radians = 2.0 * pi * unit_interval(splitmix64(stream + 2u));
    const int kx = static_cast<int>(std::llround(radius * std::cos(angle)));
    const int ky = static_cast<int>(std::llround(radius * std::sin(angle)));
    wave_x[static_cast<std::size_t>(m)] = kx;
    wave_y[static_cast<std::size_t>(m)] = ky;
    phase[static_cast<std::size_t>(m)] = radians;
    const double kx_physical = 2.0 * pi * static_cast<double>(kx) / kCellLength;
    const double ky_physical = 2.0 * pi * static_cast<double>(ky) / kCellLength;
    wavenumber_square_sum += kx_physical * kx_physical + ky_physical * ky_physical;
  }
  const double rms_wavenumber =
      std::sqrt(wavenumber_square_sum / static_cast<double>(kModes));
  const double deviate_scale = rms_wavenumber * kInterfaceWidth;
  InitialState state;
  state.phi.assign(static_cast<std::size_t>(kGrid) * static_cast<std::size_t>(kGrid), 0.0);
  state.rms_wavenumber = rms_wavenumber;
  const double sigma = std::sqrt(0.5 * static_cast<double>(kModes));
  double sum = 0.0;
  double second_phase_cells = 0.0;
  std::size_t index = 0;
  for (int j = 0; j < kGrid; ++j) {
    const double y = (static_cast<double>(j) + 0.5) * kCellLength / static_cast<double>(kGrid);
    for (int i = 0; i < kGrid; ++i, ++index) {
      const double x = (static_cast<double>(i) + 0.5) * kCellLength / static_cast<double>(kGrid);
      double raw = 0.0;
      for (int m = 0; m < kModes; ++m) {
        const double argument =
            2.0 * pi * (static_cast<double>(wave_x[static_cast<std::size_t>(m)]) * x / kCellLength +
                        static_cast<double>(wave_y[static_cast<std::size_t>(m)]) * y / kCellLength) +
            phase[static_cast<std::size_t>(m)];
        raw += std::sin(argument);
      }
      const double deviate = raw / sigma;
      const double value = std::tanh((deviate - kThresholdSigma) / deviate_scale);
      state.phi[index] = value;
      sum += value;
      if ((value - (-1.0)) / (1.0 - (-1.0)) > 0.5) {
        second_phase_cells += 1.0;
      }
    }
  }
  const double count = static_cast<double>(state.phi.size());
  state.mean = sum / count;
  state.fraction_second = second_phase_cells / count;
  return state;
}

std::uint64_t fnv1a64(const void* data, std::size_t size) {
  const unsigned char* bytes = static_cast<const unsigned char*>(data);
  std::uint64_t hash = 0xcbf29ce484222325ull;
  for (std::size_t n = 0; n < size; ++n) {
    hash ^= static_cast<std::uint64_t>(bytes[n]);
    hash *= 0x100000001b3ull;
  }
  return hash;
}

}  // namespace

int main() {
  std::vector<InitialState> states;
  for (int p = 0; p < kPoints; ++p) states.push_back(build_offcritical_state(p));
  std::vector<double> concatenated;
  for (const InitialState& state : states)
    concatenated.insert(concatenated.end(), state.phi.begin(), state.phi.end());
  double mean = 0.0, fraction = 0.0;
  for (const InitialState& state : states) {
    mean += state.mean / kPoints;
    fraction += state.fraction_second / kPoints;
  }
  const std::uint64_t hash =
      fnv1a64(concatenated.data(), concatenated.size() * sizeof(double));
  std::printf("mean=%.17g fraction=%.17g fnv=0x%016llx\n", mean, fraction,
              static_cast<unsigned long long>(hash));
  return 0;
}
