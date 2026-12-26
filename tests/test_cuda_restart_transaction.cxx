// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_cuda_restart_transaction.cxx
 * \brief Verify that CUDA checkpoint failures preserve every live field and the clock.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "free_energy_registry.h"

#include <hdf5.h>

#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace alouette;
constexpr double kDt = 0.02;
constexpr double kSavedTime = 0.375;

void require(bool ok, std::string_view message) {
  if (!ok) throw std::runtime_error(std::string(message));
}

class HdfHandle {
 public:
  HdfHandle(hid_t id, herr_t (*close)(hid_t)) : id_(id), close_(close) {
    require(id >= 0, "cannot open test HDF5 object");
  }
  ~HdfHandle() { close_(id_); }
  HdfHandle(const HdfHandle&) = delete;
  HdfHandle& operator=(const HdfHandle&) = delete;
  hid_t get() const { return id_; }

 private:
  hid_t id_;
  herr_t (*close_)(hid_t);
};

void fill(StabilizedSemiImplicit& s, double bias) {
  const auto [nx, ny, nz] = s.field(0).shape3();
  Field<double> host("initial", nx, ny, nz);
  for (int a = 0; a < s.nFields(); ++a) {
    for (std::size_t i = 0; i < host.size(); ++i) {
      host.data()[i] = bias + (a+1) * 0.001 * static_cast<double>((i*13) % 59);
    }
    s.field(a).copyFrom(host);
  }
}

void identical(const StabilizedSemiImplicit& a, const StabilizedSemiImplicit& b) {
  require(a.time() == b.time(), "checkpoint changed the clock");
  const auto [nx, ny, nz] = a.field(0).shape3();
  Field<double> lhs("lhs", nx, ny, nz);
  Field<double> rhs("rhs", nx, ny, nz);
  for (int n = 0; n < a.nFields(); ++n) {
    lhs.copyFrom(a.field(n));
    rhs.copyFrom(b.field(n));
    require(std::memcmp(lhs.data(), rhs.data(), lhs.size() * sizeof(double)) == 0,
            "checkpoint changed field bytes");
  }
}

template<class Action>
void refused(Action action, std::string_view reason) {
  try {
    action();
  } catch (const std::exception& e) {
    require(std::string_view(e.what()).find(reason) != std::string_view::npos, e.what());
    return;
  }
  throw std::runtime_error("expected checkpoint refusal");
}

void run(const std::filesystem::path& dir, int nz, FftKind kind) {
  std::filesystem::create_directories(dir);
  const std::string valid = (dir / "accepted.h5").string();
  const std::string missing = (dir / "missing.h5").string();
  const std::string nonfinite = (dir / "nonfinite.h5").string();
  const SpectralGrid grid(15, 12, nz, 6.0, 7.0, 8.0);
  const auto model = generated::makeModel("grain_growth");
  StabilizedSemiImplicit host(grid, *model, kDt, nullptr, kind);
  StabilizedSemiImplicit device(grid, *model, kDt, nullptr, kind, ExecutionKind::Cuda);
  StabilizedSemiImplicit control(grid, *model, kDt, nullptr, kind, ExecutionKind::Cuda);
  fill(device, 0.23);
  device.setTime(kSavedTime);
  device.step();
  const auto before_save = fieldTransfers();
  device.saveCheckpoint(valid);
  const auto after_save = fieldTransfers();
  const auto payload = device.workloadReport().state_payload_bytes;
  require(after_save.device_to_host_bytes - before_save.device_to_host_bytes == payload,
          "save did not stage each live field exactly once");
  host.loadCheckpoint(valid);
  identical(device, host);

  fill(host, -0.17);  // Earlier datasets differ from the accepted state.
  host.setTime(0.875);
  host.saveCheckpoint(missing);
  host.saveCheckpoint(nonfinite);
  {
    HdfHandle file(H5Fopen(missing.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose);
    require(H5Ldelete(file.get(), "u3", H5P_DEFAULT) >= 0, "cannot remove last dataset");
  }
  {
    HdfHandle file(H5Fopen(nonfinite.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose);
    HdfHandle dset(H5Dopen2(file.get(), "u3", H5P_DEFAULT), H5Dclose);
    std::vector<double> values(host.field(3).size(), -0.7);
    values.back() = std::numeric_limits<double>::quiet_NaN();
    require(H5Dwrite(dset.get(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT,
                     values.data()) >= 0, "cannot inject nonfinite dataset");
  }

  const auto* stable_handle = &device.field(0);
  fill(device, -0.37);
  device.setTime(1.25);
  const auto before_load = fieldTransfers();
  device.loadCheckpoint(valid);
  const auto after_load = fieldTransfers();
  require(after_load.host_to_device_bytes - before_load.host_to_device_bytes == payload,
          "reload did not upload each accepted field exactly once");
  require(&device.field(0) == stable_handle, "restart moved a borrowed Field handle");
  control.loadCheckpoint(valid);
  identical(device, control);
  host.loadCheckpoint(valid);
  const auto host_manifest = host.runManifest();
  refused([&] { host.loadCheckpoint(nonfinite); }, "nonfinite Host restart payload");
  identical(device, host);
  require(host.runManifest() == host_manifest, "Host refusal changed restart provenance");
  const auto manifest = device.runManifest();

  for (const auto& [path, reason] : {std::pair{missing, "missing dataset u3"},
                                   std::pair{nonfinite, "nonfinite CUDA restart payload"}}) {
    const auto before = fieldTransfers();
    refused([&] { device.loadCheckpoint(path); }, reason);
    const auto after = fieldTransfers();
    require(after.host_to_device_bytes == before.host_to_device_bytes,
            "refused checkpoint uploaded an unvalidated payload");
    identical(device, control);
    require(device.runManifest() == manifest, "refusal changed restart provenance");
  }
  {
    auto lease = device.field(1).editHost();
    refused([&] { device.loadCheckpoint(valid); }, "lease");
  }
  identical(device, control);
  device.step();
  control.step();
  identical(device, control);
  std::cout << "PASS CUDA transaction, " << nz << " z planes, " << payload
            << " bytes exact per transfer; bad final dataset, NaN and active lease refused\n";
}
}  // namespace

/**
 * \brief Run the transactional restart test.
 * \param argc Argument count.
 * \param argv Scratch directory, dimension and FFT kind.
 * \return Zero on success.
 */
int main(int argc, char** argv) {
  if (argc != 4) return 2;
  Runtime::init(argc, argv);
  int rc = 0;
  try {
    run(argv[1], std::string_view(argv[2]) == "2" ? 1 : 5,
        std::string_view(argv[3]) == "r2c" ? FftKind::R2C : FftKind::C2C);
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    rc = 1;
  }
  Runtime::finalize();
  return rc;
}
