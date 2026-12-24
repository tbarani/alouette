// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_cli_arguments.cxx
 * \brief Whole-token parsing, representable boundaries and domain refusals.
 * \author Tommaso Barani
 */
#include "Arguments.h"
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool ok) { if (!ok) throw std::runtime_error("CLI parser regression"); }
void refuses(const std::function<void()>& call) {
  bool failed = false;
  try { call(); }
  catch (const std::invalid_argument& error) {
    failed = true;
    require(std::string(error.what()).find("--test") != std::string::npos);
  }
  require(failed);
}
}

/** \brief Exercise parser boundaries without MPI/Kokkos.
 * \return Zero on success, one on failure.
 */
int main() {
  using namespace alouette::cli;
  try {
    require(nonnegativeLong("0", "--test") == 0);
    require(nonnegativeLong(std::to_string(std::numeric_limits<long>::max()), "--test") ==
            std::numeric_limits<long>::max());
    require(positiveInt(std::to_string(std::numeric_limits<int>::max()), "--test") ==
            std::numeric_limits<int>::max());
    require(unsignedSeed(std::to_string(std::numeric_limits<unsigned>::max()), "--test") ==
            std::numeric_limits<unsigned>::max());
    require(positiveDouble("1e-3", "--test") == 0.001);
    require(positiveDouble(".5", "--test") == 0.5);
    for (const char* token : {"", "abc", "1x", "1.0", "1e2", "-1", "-0", "+1",
                              " 1", "1 ", "9999999999999999999999999999999999"}) {
      refuses([&] { nonnegativeLong(token, "--test"); });
      refuses([&] { positiveInt(token, "--test"); });
      refuses([&] { unsignedSeed(token, "--test"); });
    }
    refuses([&] { positiveInt("0", "--test"); });
    refuses([&] { positiveInt(std::to_string(static_cast<unsigned long long>(
        std::numeric_limits<int>::max()) + 1), "--test"); });
    refuses([&] { unsignedSeed(std::to_string(static_cast<unsigned long long>(
        std::numeric_limits<unsigned>::max()) + 1), "--test"); });
    for (const char* token : {"", "abc", "1x", "0", "-0", "-1", "+1", "nan", "inf",
                              "-inf", "1e999", "1e-999", " 1", "1 ", "0x1p0"}) {
      refuses([&] { positiveDouble(token, "--test"); });
    }
    std::cout << "PASS strict CLI parser boundaries\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
