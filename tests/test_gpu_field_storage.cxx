// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_gpu_field_storage.cxx
 * \brief Check explicit CUDA Field ownership and synchronous copies.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "core/FieldOps.h"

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
void checkComplex(int nz) {
  using Complex = std::complex<double>;
  Field<Complex> host("complex_host", 7, 5, nz);
  Field<Complex> x("complex_x", 7, 5, nz, FieldResidency::Cuda);
  Field<Complex> y("complex_y", 7, 5, nz, FieldResidency::Cuda);
  const auto expected = [](std::size_t i) {
    const auto value = static_cast<double>(i);
    return Complex{0.25 + value, -2.0 * value - 0.5};
  };
  for (std::size_t i = 0; i < host.size(); ++i) host.data()[i] = expected(i);
  const auto before = alouette::fieldTransfers();
  x.copyFrom(host);
  {
    auto read = x.readHost();
    for (std::size_t i = 0; i < x.size(); ++i) {
      require(read.values()[i] == expected(i), "complex round trip changed components");
    }
    refuses<std::logic_error>([&] { (void)x.hostData(); });
  }
  {
    auto edit = x.editHost();
    edit.values().front() = {-4.5, 2.25};
    edit.commit();
  }
  y.copyFrom(x);
  host.copyFrom(y);
  require(host.data()[0] == Complex{-4.5, 2.25}, "complex D2D read stale values");
  for (std::size_t i = 1; i < host.size(); ++i) {
    require(host.data()[i] == expected(i), "complex edit changed another cell");
  }
  const auto after = alouette::fieldTransfers();
  const auto bytes = x.size() * 2 * sizeof(double);
  require(after.host_to_device_calls == before.host_to_device_calls + 2 &&
              after.device_to_host_calls == before.device_to_host_calls + 2 &&
              after.device_to_device_calls == before.device_to_device_calls + 1 &&
              after.host_to_device_bytes == before.host_to_device_bytes + 2 * bytes &&
              after.device_to_host_bytes == before.device_to_host_bytes + 2 * bytes &&
              after.device_to_device_bytes == before.device_to_device_bytes + bytes,
          "incorrect complex transfer accounting");
  Field<Complex> independent(y);
  {
    auto edit = y.overwriteHost();
    edit.values()[0] = {100.0, -100.0};
    edit.commit();
  }
  auto read = independent.readHost();
  require(read.values()[0] == Complex{-4.5, 2.25}, "complex deep copy aliased source");
}

void checkDeviceOps(int nz) {
  using alouette::detail::FieldOps;
  Field<double> x("x", 7, 5, nz, FieldResidency::Cuda);
  Field<double> y("y", 7, 5, nz, FieldResidency::Cuda);
  Field<double> wrong("wrong", 5, 7, nz, FieldResidency::Cuda);
  Field<double> host("host", 7, 5, nz);
  Field<double> empty("empty", 7, 0, nz, FieldResidency::Cuda);
  const auto allocations = Field<double>::totalAllocations();
  {
    auto edit = x.overwriteHost();
    for (std::size_t i = 0; i < x.size(); ++i) edit.values()[i] = 1.0 + i;
    edit.commit();
  }
  {
    auto edit = y.overwriteHost();
    std::fill(edit.values().begin(), edit.values().end(), -17.0);
    edit.commit();
  }
  const auto before = alouette::fieldTransfers();
  FieldOps::fill(host, 2.5);
  require(host.data()[0] == 2.5, "host FieldOps::fill failed");
  refuses<std::invalid_argument>([&] { FieldOps::axpy(host, 1.0, x); });
  refuses<std::invalid_argument>([&] { FieldOps::axpy(wrong, 1.0, x); });
  {
    auto read = y.readHost();
    require(read.values().front() == -17.0, "host edit missing before device overwrite");
    refuses<std::logic_error>([&] { FieldOps::fill(y, 0.0); });
    refuses<std::logic_error>([&] { FieldOps::axpy(x, 1.0, y); });
    refuses<std::logic_error>([&] { (void)FieldOps::sumSquares(y); });
  }
  require(alouette::fieldTransfers().host_to_device_calls == before.host_to_device_calls,
          "refused operations uploaded input");
  FieldOps::fill(y, 3.0);
  require(alouette::fieldTransfers().host_to_device_calls == before.host_to_device_calls,
          "device fill uploaded overwritten values");
  FieldOps::axpy(y, -2.0, x);
  FieldOps::axpy(y, 1.0, y);
  FieldOps::fill(empty, 1.0);
  FieldOps::axpy(empty, 1.0, empty);
  require(FieldOps::sumSquares(empty) == 0.0, "wrong empty reduction");
  double reference = 0.0;
  for (std::size_t i = 0; i < y.size(); ++i) {
    const double value = 2.0 * (3.0 - 2.0 * (1.0 + i));
    reference += value * value;
  }
  require(FieldOps::sumSquares(y) == reference, "incorrect CUDA reduction");
  const auto after = alouette::fieldTransfers();
  require(after.host_to_device_calls == before.host_to_device_calls + 1 &&
              after.host_to_device_bytes == before.host_to_device_bytes + x.size() * sizeof(double) &&
              after.device_to_host_calls == before.device_to_host_calls &&
              after.device_to_device_calls == before.device_to_device_calls,
          "device operations staged extra buffers");
  auto read = y.readHost();
  for (std::size_t i = 0; i < y.size(); ++i) {
    require(read.values()[i] == 2.0 * (3.0 - 2.0 * (1.0 + i)),
            "incorrect device AXPY or stale host mirror");
  }
  require(Field<double>::totalAllocations() == allocations,
          "device operations allocated an owning Field");
}

void checkStaging(int nz) {
  Field<double> host("staging_host", 7, 5, nz);
  Field<double> a("staging_a", 7, 5, nz, FieldResidency::Cuda);
  Field<double> b("staging_b", 7, 5, nz, FieldResidency::Cuda);
  const auto count = Field<double>::totalAllocations();
  const auto before = alouette::fieldTransfers();
  const auto bytes = a.size() * sizeof(double);
  {
    auto edit = a.overwriteHost();
    for (std::size_t i = 0; i < a.size(); ++i) edit.values()[i] = 0.5 + i;
    refuses<std::logic_error>([&] { (void)a.readHost(); });
    refuses<std::logic_error>([&] { (void)a.editHost(); });
    refuses<std::logic_error>([&] { a.copyFrom(host); });
    refuses<std::logic_error>([&] { b.copyFrom(a); });
    edit.commit();
    refuses<std::logic_error>([&] { edit.commit(); });
    refuses<std::logic_error>([&] { (void)edit.values(); });
  }
  {
    const auto& const_a = a;
    auto read = const_a.readHost();
    require(read.values().front() == 0.5, "commit did not publish on host");
    refuses<std::logic_error>([&] { (void)a.overwriteHost(); });
  }
  const auto committed = alouette::fieldTransfers();
  require(committed.device_to_host_calls == before.device_to_host_calls &&
              committed.host_to_device_calls == before.host_to_device_calls,
          "overwrite downloaded old contents or uploaded eagerly");
  try {
    auto edit = a.editHost();
    require(edit.values().back() == 0.5 + (a.size() - 1), "edit lost current contents");
    edit.values().front() = -7.0;
    throw 7;
  } catch (int) {
  }
  b.copyFrom(a);
  {
    auto read = b.readHost();
    for (std::size_t i = 0; i < b.size(); ++i) {
      require(read.values()[i] == 0.5 + i, "upload was stale or failed edit published");
    }
  }
  {
    auto read = b.readHost();
    require(read.values().front() == 0.5, "cached read changed");
  }
  const auto copied = alouette::fieldTransfers();
  require(copied.host_to_device_calls == before.host_to_device_calls + 1 &&
              copied.device_to_host_calls == before.device_to_host_calls + 1 &&
              copied.device_to_device_calls == before.device_to_device_calls + 1 &&
              copied.host_to_device_bytes == before.host_to_device_bytes + bytes &&
              copied.device_to_host_bytes == before.device_to_host_bytes + bytes &&
              copied.device_to_device_bytes == before.device_to_device_bytes + bytes,
          "transfer accounting or repeated-read coherence is wrong");
  std::fill_n(host.data(), host.size(), -1.0);
  b.copyFrom(host);
  {
    auto edit = b.editHost();
    require(edit.values().front() == -1.0, "device write left stale host staging");
    edit.values().front() = 2.0;
    edit.commit();
  }
  host.copyFrom(b);
  require(host.data()[0] == 2.0 && host.data()[1] == -1.0, "edit did not preserve other values");
  require(Field<double>::totalAllocations() == count, "staging allocated a logical Field");
}

void checkLeaseLifetime(int nz) {
  Field<double> field("lease", 7, 5, nz, FieldResidency::Device);
  auto edit = field.overwriteHost();
  edit.values().front() = 42.0;
  auto moved = std::move(field);
  refuses<std::logic_error>([&] { (void)moved.readHost(); });
  refuses<std::logic_error>([&] { moved.releaseHostStaging(); });
  edit.commit();

  // A read keeps the old allocation alive after its last handle is replaced.
  auto read = moved.readHost();
  moved = Field<double>("replacement", 7, 5, nz, FieldResidency::Device);
  require(read.values().front() == 42.0, "replacement invalidated active read");
  {
    auto detached = moved.overwriteHost();
    detached.values().front() = -7.0;
    moved = Field<double>("next", 7, 5, nz, FieldResidency::Device);
    auto current = moved.overwriteHost();
    current.values().front() = 3.0;
    current.commit();
    detached.commit();
  }
  require(moved.readHost().values().front() == 3.0,
          "detached edit published into replacement storage");
}

void checkShape(int nz) {
  Field<double> input("host", 7, 5, nz);
  Field<double> output("host_output", 7, 5, nz);
  Field<double> device("cuda", 7, 5, nz, FieldResidency::Cuda);
  require(device.residency() == FieldResidency::Cuda, "wrong CUDA residency");
  require(input.residency() == FieldResidency::Host, "host default changed");
  std::fill_n(output.data(), output.size(), -1.0);
  output.copyFrom(device);
  require(std::all_of(output.data(), output.data() + output.size(),
                      [](double value) { return value == 0.0; }),
          "initial CUDA data are not zero");
  for (std::size_t i = 0; i < input.size(); ++i) input.data()[i] = 0.25 + i;
  auto count = Field<double>::totalAllocations();
  device.copyFrom(input);
  output.copyFrom(device);
  require(Field<double>::totalAllocations() == count, "copyFrom allocated");
  require(std::equal(input.data(), input.data() + input.size(), output.data()),
          "H2D/D2H changed values");
  const auto& readable = device;
  refuses<std::logic_error>([&] { (void)device.data(); });
  refuses<std::logic_error>([&] { (void)readable.data(); });
  refuses<std::logic_error>([&] { (void)readable.hostData(); });
  refuses<std::logic_error>([&] { (void)device.host(0, 0, 0); });
  refuses<std::logic_error>([&] { device.syncHost(); });
  refuses<std::logic_error>([&] { device.syncDevice(); });
  Field<double> wrong("wrong_shape", 5, 7, nz);
  refuses<std::invalid_argument>([&] { device.copyFrom(wrong); });

  Field<double> copy(device);
  wrong = copy;
  require(copy.residency() == FieldResidency::Cuda &&
              wrong.residency() == FieldResidency::Cuda, "copy lost residency");
  std::fill_n(input.data(), input.size(), -0.75);
  device.copyFrom(input);
  output.copyFrom(copy);
  for (std::size_t i = 0; i < output.size(); ++i) {
    require(output.data()[i] == 0.25 + i, "CUDA deep copy aliased source");
  }
  count = Field<double>::totalAllocations();
  Field<double> moved(std::move(wrong));
  moved.copyFrom(moved);
  require(wrong.size() == 0 && Field<double>::totalAllocations() == count,
          "move/self-copy did not transfer storage allocation-free");
  output.copyFrom(moved);
  require(output.data()[output.size() - 1] == 0.25 + (output.size() - 1),
          "moved field lost contents");
}
#endif

void checkStorage() {
  const auto before = Field<double>::liveAllocations();
  const auto bytes_before = alouette::fieldStorageBytes();
  {
    constexpr std::size_t kCount = 7 * 5 * 3;
    Field<double> host("account_host", 7, 5, 3);
    const auto primary = alouette::fieldStorageBytes();
    require(primary.host == bytes_before.host + kCount * sizeof(double) &&
                primary.device == bytes_before.device &&
                primary.staging == bytes_before.staging,
            "incorrect primary Host storage accounting");
#ifdef ALOUETTE_HAVE_GPU
    using Complex = std::complex<double>;
    Field<Complex> cuda("account_device", 7, 5, 3, FieldResidency::Cuda);
    const auto allocated = alouette::fieldStorageBytes();
    require(allocated.device == bytes_before.device + kCount * 2 * sizeof(double) &&
                allocated.staging == bytes_before.staging && allocated.host == primary.host,
            "incorrect CUDA allocation or staging was not lazy");
    {
      auto edit = cuda.overwriteHost();
      edit.values().front() = {1.0, -1.0};
      require(alouette::fieldStorageBytes().staging == bytes_before.staging,
              "counted uncommitted scratch as staging");
      edit.commit();
    }
    auto moved = std::move(cuda);
    auto read = moved.readHost();
    const auto staged = alouette::fieldStorageBytes();
    require(read.values().front() == Complex{1.0, -1.0} &&
                staged.staging == bytes_before.staging + kCount * sizeof(Complex) &&
                staged.device == allocated.device,
            "incorrect staging accounting or move changed residency");
#endif
  }
#ifdef ALOUETTE_HAVE_GPU
  {
    constexpr std::size_t kCount = 7 * 5 * 3;
    Field<double> staged_field("releaseStaging", 7, 5, 3, FieldResidency::Cuda);
    {
      auto edit = staged_field.overwriteHost();
      std::fill(edit.values().begin(), edit.values().end(), 3.5);
      edit.commit();
    }
    require(alouette::fieldStorageBytes().staging == bytes_before.staging + kCount * sizeof(double),
            "expected staging bytes after host commit");
    alouette::detail::FieldOps::fill(staged_field, 2.0);
    require(alouette::fieldStorageBytes().staging == bytes_before.staging,
            "device overwrite did not release host staging");
    {
      auto edit = staged_field.editHost();
      require(alouette::fieldStorageBytes().staging == bytes_before.staging,
              "editHost on device-current field populated staging before commit");
      require(edit.values().front() == 2.0, "editHost lost device values");
      edit.values().front() = 5.0;
      edit.commit();
    }
    require(alouette::fieldStorageBytes().staging == bytes_before.staging + kCount * sizeof(double),
            "expected staging bytes after editHost commit");
    Field<double> host_src("host_src", 7, 5, 3);
    std::fill_n(host_src.data(), host_src.size(), 9.0);
    staged_field.copyFrom(host_src);
    require(alouette::fieldStorageBytes().staging == bytes_before.staging,
            "copyFrom host did not release staging on device overwrite");
  }
  checkShape(1);
  checkStaging(1);
  checkLeaseLifetime(1);
  checkDeviceOps(1);
  checkComplex(1);
  checkShape(3);
  checkStaging(3);
  checkLeaseLifetime(3);
  checkDeviceOps(3);
  checkComplex(3);
  {
    Field<double> empty("empty", 7, 0, 3, FieldResidency::Cuda);
    Field<double> host("host_empty", 7, 0, 3);
    empty.copyFrom(host);
    host.copyFrom(empty);
    require(empty.size() == 0, "empty device allocation has wrong size");
  }
#else
  refuses<std::invalid_argument>([] {
    Field<double> unsupported("no_cuda", 7, 5, 1, FieldResidency::Cuda);
  });
  refuses<std::invalid_argument>([] {
    Field<std::complex<double>> unsupported("complex", 7, 5, 1, FieldResidency::Cuda);
  });
#endif
  refuses<std::invalid_argument>([] {
    Field<double> negative("negative", 7, -1, 1, FieldResidency::Cuda);
  });
  require(Field<double>::liveAllocations() == before, "leaked Field storage");
  const auto bytes_after = alouette::fieldStorageBytes();
  require(bytes_before.host == bytes_after.host && bytes_before.device == bytes_after.device &&
              bytes_before.staging == bytes_after.staging, "leaked accounted bytes");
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
    checkStorage();
    std::cout << "PASS explicit Field storage contract\n";
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    result = 1;
  }
  alouette::Runtime::finalize();
  return result;
}
