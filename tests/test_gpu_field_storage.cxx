// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_gpu_field_storage.cxx
 * \brief Check explicit CUDA Field ownership and synchronous copies.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"

#include <algorithm>
#include <complex>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {
using alouette::Field;
using alouette::FieldResidency;

void require(bool condition, const char* what) {
  if (!condition) throw std::runtime_error(what);
}

template <class Error, class Fn>
void refuses(Fn&& fn) {
  try {
    fn();
  } catch (const Error&) {
    return;
  }
  throw std::runtime_error("missing Field refusal");
}

#ifdef ALOUETTE_HAVE_GPU
void check_shape(int nz) {
  Field<double> input("host", 7, 5, nz);
  Field<double> output("host_output", 7, 5, nz);
  Field<double> device("cuda", 7, 5, nz, FieldResidency::Cuda);
  require(device.residency() == FieldResidency::Cuda, "wrong CUDA residency");
  require(input.residency() == FieldResidency::Host, "host default changed");
  std::fill_n(output.data(), output.size(), -1.0);
  output.copy_from(device);
  require(std::all_of(output.data(), output.data() + output.size(),
                      [](double value) { return value == 0.0; }),
          "initial CUDA data are not zero");
  for (std::size_t i = 0; i < input.size(); ++i) input.data()[i] = 0.25 + i;
  auto count = Field<double>::total_allocations();
  device.copy_from(input);
  output.copy_from(device);
  require(Field<double>::total_allocations() == count, "copy_from allocated");
  require(std::equal(input.data(), input.data() + input.size(), output.data()),
          "H2D/D2H changed values");
  const auto& readable = device;
  refuses<std::logic_error>([&] { (void)device.data(); });
  refuses<std::logic_error>([&] { (void)readable.data(); });
  refuses<std::logic_error>([&] { (void)readable.host_data(); });
  refuses<std::logic_error>([&] { (void)device.host(0, 0, 0); });
  refuses<std::logic_error>([&] { device.sync_host(); });
  refuses<std::logic_error>([&] { device.sync_device(); });
  Field<double> wrong("wrong_shape", 5, 7, nz);
  refuses<std::invalid_argument>([&] { device.copy_from(wrong); });

  Field<double> copy(device);
  wrong = copy;
  require(copy.residency() == FieldResidency::Cuda &&
              wrong.residency() == FieldResidency::Cuda, "copy lost residency");
  std::fill_n(input.data(), input.size(), -0.75);
  device.copy_from(input);
  output.copy_from(copy);
  for (std::size_t i = 0; i < output.size(); ++i) {
    require(output.data()[i] == 0.25 + i, "CUDA deep copy aliased source");
  }
  count = Field<double>::total_allocations();
  Field<double> moved(std::move(wrong));
  moved.copy_from(moved);
  require(wrong.size() == 0 && Field<double>::total_allocations() == count,
          "move/self-copy did not transfer storage allocation-free");
  output.copy_from(moved);
  require(output.data()[output.size() - 1] == 0.25 + (output.size() - 1),
          "moved field lost contents");
}
#endif

void check_storage() {
  const auto before = Field<double>::live_allocations();
#ifdef ALOUETTE_HAVE_GPU
  check_shape(1);
  check_shape(3);
  {
    Field<double> empty("empty", 7, 0, 3, FieldResidency::Cuda);
    Field<double> host("host_empty", 7, 0, 3);
    empty.copy_from(host);
    host.copy_from(empty);
    require(empty.size() == 0, "empty device allocation has wrong size");
  }
#else
  refuses<std::invalid_argument>([] {
    Field<double> unsupported("no_cuda", 7, 5, 1, FieldResidency::Cuda);
  });
#endif
  refuses<std::invalid_argument>([] {
    Field<std::complex<double>> unsupported("complex", 7, 5, 1, FieldResidency::Cuda);
  });
  refuses<std::invalid_argument>([] {
    Field<double> negative("negative", 7, -1, 1, FieldResidency::Cuda);
  });
  require(Field<double>::live_allocations() == before, "leaked Field storage");
}
}  // namespace

/**
 * \brief Exercise Field residency and ownership through the public API.
 * \param argc Argument count passed to Runtime.
 * \param argv Argument vector passed to Runtime.
 * \return Zero on success.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int result = 0;
  try {
    check_storage();
    std::cout << "PASS explicit Field storage contract\n";
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    result = 1;
  }
  alouette::Runtime::finalize();
  return result;
}
