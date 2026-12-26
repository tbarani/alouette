// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file FieldFftHostPlan.cxx
 * \brief Host-only implementation of `detail::HostHefftePlan`.
 * \author Tommaso Barani
 */
#include "FieldFftHostPlan.h"

#include "../core/MpiComm.h"
#include "alouette/fft/HeffteBackend.h"

#include <heffte.h>
#include <mpi.h>

// The planner mutex exists only for heFFTe's FFTW backend: plan creation and
// destruction inside libheffte call FFTW's non-thread-safe planner.
#if defined(Heffte_ENABLE_FFTW)
#include "FftwLock.h"
#include <mutex>
#endif

#include <array>
#include <complex>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>

namespace alouette::detail {

struct HostHefftePlan::Impl {
  using Backend = alouette::heffte_backend_t;

  std::optional<heffte::fft3d_r2c<Backend>> r2c;
  std::optional<heffte::fft3d<Backend>> c2c;

  ~Impl() noexcept {
#if defined(Heffte_ENABLE_FFTW)
    std::lock_guard<std::mutex> lock(fft::fftwPlannerMutex());
#endif
    r2c.reset();
    c2c.reset();
  }
};

HostHefftePlan::HostHefftePlan(FftKind kind, const std::array<int, 3>& real_low,
                               const std::array<int, 3>& real_high,
                               const std::array<int, 3>& spectral_low,
                               const std::array<int, 3>& spectral_high,
                               void* mpi_comm)
    : impl_(std::make_unique<Impl>()) {
  const std::array<int, 3> order{0, 1, 2};
  const heffte::box3d<int> real_box(real_low, real_high, order);
  const heffte::box3d<int> spectral_box(spectral_low, spectral_high, order);
  const MPI_Comm comm = core::toMpiComm(mpi_comm);
  const auto opts = heffte::default_options<Impl::Backend>();
#if defined(Heffte_ENABLE_FFTW)
  std::lock_guard<std::mutex> lock(fft::fftwPlannerMutex());
#endif
  if (kind == FftKind::R2C) {
    impl_->r2c.emplace(real_box, spectral_box, 0, comm, opts);
  } else {
    impl_->c2c.emplace(real_box, spectral_box, comm, opts);
  }
}

HostHefftePlan::~HostHefftePlan() noexcept = default;
HostHefftePlan::HostHefftePlan(HostHefftePlan&&) noexcept = default;
HostHefftePlan& HostHefftePlan::operator=(HostHefftePlan&&) noexcept = default;

std::size_t HostHefftePlan::workspaceCount() const noexcept {
  if (!impl_) {
    return 0;
  }
  return impl_->r2c ? impl_->r2c->size_workspace() : impl_->c2c->size_workspace();
}

bool HostHefftePlan::isR2c() const noexcept {
  return impl_ && impl_->r2c.has_value();
}

void HostHefftePlan::forwardR2c(double* real_in, std::complex<double>* spec_out,
                                std::complex<double>* work) {
  if (!impl_ || !impl_->r2c) {
    throw std::logic_error("HostHefftePlan::forwardR2c: plan is not R2C");
  }
  impl_->r2c->forward(real_in, spec_out, work);
}

void HostHefftePlan::forwardC2c(std::complex<double>* spec_in,
                                std::complex<double>* spec_out,
                                std::complex<double>* work) {
  if (!impl_ || !impl_->c2c) {
    throw std::logic_error("HostHefftePlan::forwardC2c: plan is not C2C");
  }
  impl_->c2c->forward(spec_in, spec_out, work);
}

void HostHefftePlan::backwardR2c(std::complex<double>* spec_in,
                                 double* real_out,
                                 std::complex<double>* work) {
  if (!impl_ || !impl_->r2c) {
    throw std::logic_error("HostHefftePlan::backwardR2c: plan is not R2C");
  }
  impl_->r2c->backward(spec_in, real_out, work, heffte::scale::full);
}

void HostHefftePlan::backwardC2c(std::complex<double>* spec_in,
                                 std::complex<double>* spec_out,
                                 std::complex<double>* work) {
  if (!impl_ || !impl_->c2c) {
    throw std::logic_error("HostHefftePlan::backwardC2c: plan is not C2C");
  }
  impl_->c2c->backward(spec_in, spec_out, work, heffte::scale::full);
}

}  // namespace alouette::detail
