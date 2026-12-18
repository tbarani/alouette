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
    require(nonnegative_long("0", "--test") == 0);
    require(nonnegative_long(std::to_string(std::numeric_limits<long>::max()), "--test") ==
            std::numeric_limits<long>::max());
    require(positive_int(std::to_string(std::numeric_limits<int>::max()), "--test") ==
            std::numeric_limits<int>::max());
    require(unsigned_seed(std::to_string(std::numeric_limits<unsigned>::max()), "--test") ==
            std::numeric_limits<unsigned>::max());
    require(positive_double("1e-3", "--test") == 0.001);
    require(positive_double(".5", "--test") == 0.5);
    for (const char* token : {"", "abc", "1x", "1.0", "1e2", "-1", "-0", "+1",
                              " 1", "1 ", "9999999999999999999999999999999999"}) {
      refuses([&] { nonnegative_long(token, "--test"); });
      refuses([&] { positive_int(token, "--test"); });
      refuses([&] { unsigned_seed(token, "--test"); });
    }
    refuses([&] { positive_int("0", "--test"); });
    refuses([&] { positive_int(std::to_string(static_cast<unsigned long long>(
        std::numeric_limits<int>::max()) + 1), "--test"); });
    refuses([&] { unsigned_seed(std::to_string(static_cast<unsigned long long>(
        std::numeric_limits<unsigned>::max()) + 1), "--test"); });
    for (const char* token : {"", "abc", "1x", "0", "-0", "-1", "+1", "nan", "inf",
                              "-inf", "1e999", "1e-999", " 1", "1 ", "0x1p0"}) {
      refuses([&] { positive_double(token, "--test"); });
    }
    std::cout << "PASS strict CLI parser boundaries\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
