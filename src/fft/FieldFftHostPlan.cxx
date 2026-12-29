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
#elif defined(ALOUETTE_HOST_FFT_POCKETFFT)
#include "third_party/pocketfft/pocketfft_hdronly.h"
#endif

#include <array>
#include <complex>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>

#if defined(ALOUETTE_HOST_FFT_POCKETFFT) && !defined(Heffte_ENABLE_FFTW)
namespace heffte {

/// Private host heFFTe backend tag backed by vendored PocketFFT.
struct pocketfft_backend {};

namespace backend {
template <>
struct is_enabled<pocketfft_backend> : std::true_type {};
}  // namespace backend

namespace {

template <typename Scalar>
void execPocketfftC2c(int size, int num_ffts, int stride, int dist, int blocks,
                      int block_stride, bool is_forward,
                      std::complex<Scalar> data[]) {
  if (size <= 1 || num_ffts <= 0 || blocks <= 0) {
    return;
  }
  const pocketfft::shape_t shape{static_cast<std::size_t>(num_ffts),
                                 static_cast<std::size_t>(size)};
  const pocketfft::stride_t strides{
      static_cast<std::ptrdiff_t>(dist) *
          static_cast<std::ptrdiff_t>(sizeof(std::complex<Scalar>)),
      static_cast<std::ptrdiff_t>(stride) *
          static_cast<std::ptrdiff_t>(sizeof(std::complex<Scalar>))};
  const pocketfft::shape_t axes{1};
  for (int i = 0; i < blocks; ++i) {
    std::complex<Scalar>* ptr = data + static_cast<std::size_t>(i) *
                                           static_cast<std::size_t>(block_stride);
    pocketfft::c2c(shape, strides, strides, axes, is_forward, ptr, ptr,
                   static_cast<Scalar>(1), 1);
  }
}

template <typename Scalar>
void execPocketfftR2c(int size, int num_ffts, int stride, int rdist, int cdist,
                      int blocks, int rblock_stride, int cblock_stride,
                      const Scalar indata[], std::complex<Scalar> outdata[]) {
  if (num_ffts <= 0 || blocks <= 0) {
    return;
  }
  const pocketfft::shape_t shape{static_cast<std::size_t>(num_ffts),
                                 static_cast<std::size_t>(size)};
  const pocketfft::stride_t rstrides{
      static_cast<std::ptrdiff_t>(rdist) *
          static_cast<std::ptrdiff_t>(sizeof(Scalar)),
      static_cast<std::ptrdiff_t>(stride) *
          static_cast<std::ptrdiff_t>(sizeof(Scalar))};
  const pocketfft::stride_t cstrides{
      static_cast<std::ptrdiff_t>(cdist) *
          static_cast<std::ptrdiff_t>(sizeof(std::complex<Scalar>)),
      static_cast<std::ptrdiff_t>(stride) *
          static_cast<std::ptrdiff_t>(sizeof(std::complex<Scalar>))};
  for (int i = 0; i < blocks; ++i) {
    const Scalar* in_ptr = indata + static_cast<std::size_t>(i) *
                                        static_cast<std::size_t>(rblock_stride);
    std::complex<Scalar>* out_ptr =
        outdata + static_cast<std::size_t>(i) *
                      static_cast<std::size_t>(cblock_stride);
    pocketfft::r2c(shape, rstrides, cstrides, 1, true, in_ptr, out_ptr,
                   static_cast<Scalar>(1), 1);
  }
}

template <typename Scalar>
void execPocketfftC2r(int size, int num_ffts, int stride, int rdist, int cdist,
                      int blocks, int rblock_stride, int cblock_stride,
                      const std::complex<Scalar> indata[], Scalar outdata[]) {
  if (num_ffts <= 0 || blocks <= 0) {
    return;
  }
  const pocketfft::shape_t shape{static_cast<std::size_t>(num_ffts),
                                 static_cast<std::size_t>(size)};
  const pocketfft::stride_t cstrides{
      static_cast<std::ptrdiff_t>(cdist) *
          static_cast<std::ptrdiff_t>(sizeof(std::complex<Scalar>)),
      static_cast<std::ptrdiff_t>(stride) *
          static_cast<std::ptrdiff_t>(sizeof(std::complex<Scalar>))};
  const pocketfft::stride_t rstrides{
      static_cast<std::ptrdiff_t>(rdist) *
          static_cast<std::ptrdiff_t>(sizeof(Scalar)),
      static_cast<std::ptrdiff_t>(stride) *
          static_cast<std::ptrdiff_t>(sizeof(Scalar))};
  for (int i = 0; i < blocks; ++i) {
    const std::complex<Scalar>* in_ptr =
        indata + static_cast<std::size_t>(i) *
                     static_cast<std::size_t>(cblock_stride);
    Scalar* out_ptr = outdata + static_cast<std::size_t>(i) *
                                    static_cast<std::size_t>(rblock_stride);
    pocketfft::c2r(shape, cstrides, rstrides, 1, false, in_ptr, out_ptr,
                   static_cast<Scalar>(1), 1);
  }
}

}  // namespace

/// 1D batched complex-to-complex heFFTe executor backed by PocketFFT.
class pocketfft_c2c_executor final : public executor_base {
 public:
  using executor_base::backward;
  using executor_base::complex_size;
  using executor_base::forward;

  template <typename index>
  pocketfft_c2c_executor(void*, box3d<index> const box, int dimension)
      : size_(box.size[dimension]),
        num_ffts_(fft1d_get_howmany(box, dimension)),
        stride_(fft1d_get_stride(box, dimension)),
        dist_((dimension == box.order[0]) ? size_ : 1),
        blocks_((dimension == box.order[1]) ? box.osize(2) : 1),
        block_stride_(box.osize(0) * box.osize(1)),
        total_size_(box.count()) {}

  template <typename index>
  pocketfft_c2c_executor(void*, box3d<index> const, int, int) {
    throw std::runtime_error("2D executors are not implemented for pocketfft_backend");
  }

  template <typename index>
  pocketfft_c2c_executor(void*, box3d<index> const) {
    throw std::runtime_error("3D executors are not implemented for pocketfft_backend");
  }

  void forward(std::complex<float> data[], std::complex<float>*) const override {
    execPocketfftC2c<float>(size_, num_ffts_, stride_, dist_, blocks_,
                            block_stride_, true, data);
  }
  void backward(std::complex<float> data[], std::complex<float>*) const override {
    execPocketfftC2c<float>(size_, num_ffts_, stride_, dist_, blocks_,
                            block_stride_, false, data);
  }
  void forward(std::complex<double> data[], std::complex<double>*) const override {
    execPocketfftC2c<double>(size_, num_ffts_, stride_, dist_, blocks_,
                             block_stride_, true, data);
  }
  void backward(std::complex<double> data[], std::complex<double>*) const override {
    execPocketfftC2c<double>(size_, num_ffts_, stride_, dist_, blocks_,
                             block_stride_, false, data);
  }
  void forward(float const indata[], std::complex<float> outdata[],
               std::complex<float>* workspace) const override {
    for (int i = 0; i < total_size_; ++i) {
      outdata[i] = std::complex<float>(indata[i]);
    }
    forward(outdata, workspace);
  }
  void backward(std::complex<float> indata[], float outdata[],
                std::complex<float>* workspace) const override {
    backward(indata, workspace);
    for (int i = 0; i < total_size_; ++i) {
      outdata[i] = std::real(indata[i]);
    }
  }
  void forward(double const indata[], std::complex<double> outdata[],
               std::complex<double>* workspace) const override {
    for (int i = 0; i < total_size_; ++i) {
      outdata[i] = std::complex<double>(indata[i]);
    }
    forward(outdata, workspace);
  }
  void backward(std::complex<double> indata[], double outdata[],
                std::complex<double>* workspace) const override {
    backward(indata, workspace);
    for (int i = 0; i < total_size_; ++i) {
      outdata[i] = std::real(indata[i]);
    }
  }

  int box_size() const override { return total_size_; }
  size_t workspace_size() const override { return 0; }

 private:
  int size_, num_ffts_, stride_, dist_, blocks_, block_stride_, total_size_;
};

/// 1D batched real-to-complex heFFTe executor backed by PocketFFT.
class pocketfft_r2c_executor final : public executor_base {
 public:
  using executor_base::backward;
  using executor_base::forward;

  template <typename index>
  pocketfft_r2c_executor(void*, box3d<index> const box, int dimension)
      : size_(box.size[dimension]),
        num_ffts_(fft1d_get_howmany(box, dimension)),
        stride_(fft1d_get_stride(box, dimension)),
        blocks_((dimension == box.order[1]) ? box.osize(2) : 1),
        rdist_((dimension == box.order[0]) ? size_ : 1),
        cdist_((dimension == box.order[0]) ? size_ / 2 + 1 : 1),
        rblock_stride_(box.osize(0) * box.osize(1)),
        cblock_stride_(box.osize(0) * (box.osize(1) / 2 + 1)),
        rsize_(box.count()),
        csize_(box.r2c(dimension).count()) {}

  void forward(float const indata[], std::complex<float> outdata[],
               std::complex<float>*) const override {
    execPocketfftR2c<float>(size_, num_ffts_, stride_, rdist_, cdist_, blocks_,
                            rblock_stride_, cblock_stride_, indata, outdata);
  }
  void backward(std::complex<float> indata[], float outdata[],
                std::complex<float>*) const override {
    execPocketfftC2r<float>(size_, num_ffts_, stride_, rdist_, cdist_, blocks_,
                            rblock_stride_, cblock_stride_, indata, outdata);
  }
  void forward(double const indata[], std::complex<double> outdata[],
               std::complex<double>*) const override {
    execPocketfftR2c<double>(size_, num_ffts_, stride_, rdist_, cdist_, blocks_,
                             rblock_stride_, cblock_stride_, indata, outdata);
  }
  void backward(std::complex<double> indata[], double outdata[],
                std::complex<double>*) const override {
    execPocketfftC2r<double>(size_, num_ffts_, stride_, rdist_, cdist_, blocks_,
                             rblock_stride_, cblock_stride_, indata, outdata);
  }

  int box_size() const override { return rsize_; }
  int complex_size() const override { return csize_; }
  size_t workspace_size() const override { return 0; }

 private:
  int size_, num_ffts_, stride_, blocks_;
  int rdist_, cdist_, rblock_stride_, cblock_stride_, rsize_, csize_;
};

template <>
struct one_dim_backend<pocketfft_backend> {
  using executor = pocketfft_c2c_executor;
  using executor_r2c = pocketfft_r2c_executor;
};

template <>
struct default_plan_options<pocketfft_backend> {
  static const bool use_reorder = true;
};

}  // namespace heffte
#endif

namespace alouette::detail {

struct HostHefftePlan::Impl {
#if defined(ALOUETTE_HOST_FFT_POCKETFFT) && !defined(Heffte_ENABLE_FFTW)
  using Backend = heffte::pocketfft_backend;
  bool direct_pocketfft{false};
  bool direct_is_r2c{false};
  int nx{0};
  int ny{0};
  int nz{0};
  std::size_t real_count{0};
  double scale_factor{1.0};
  pocketfft::shape_t real_shape;
  pocketfft::shape_t spec_shape;
  pocketfft::stride_t real_strides;
  pocketfft::stride_t spec_strides;
#else
  using Backend = alouette::heffte_backend_t;
#endif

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
                               void* mpi_comm, [[maybe_unused]] int global_nz)
    : impl_(std::make_unique<Impl>()) {
  const MPI_Comm comm = core::toMpiComm(mpi_comm);
#if defined(ALOUETTE_HOST_FFT_POCKETFFT) && !defined(Heffte_ENABLE_FFTW)
  int ranks = 1;
  MPI_Comm_size(comm, &ranks);
  if (ranks == 1) {
    impl_->direct_pocketfft = true;
    impl_->direct_is_r2c = (kind == FftKind::R2C);
    impl_->nx = real_high[0] - real_low[0] + 1;
    impl_->ny = real_high[1] - real_low[1] + 1;
    impl_->nz = real_high[2] - real_low[2] + 1;
    const auto sx = static_cast<std::size_t>(
        impl_->direct_is_r2c ? impl_->nx / 2 + 1 : impl_->nx);
    const auto sy = static_cast<std::size_t>(impl_->ny);
    const auto sz = static_cast<std::size_t>(impl_->nz);
    const auto ux = static_cast<std::size_t>(impl_->nx);
    impl_->real_count = ux * sy * sz;
    impl_->scale_factor = 1.0 / static_cast<double>(impl_->real_count);
    impl_->real_shape = {sz, sy, ux};
    impl_->spec_shape = {sz, sy, sx};
    const auto sd = static_cast<std::ptrdiff_t>(sizeof(double));
    const auto sc = static_cast<std::ptrdiff_t>(sizeof(std::complex<double>));
    impl_->real_strides = {
        static_cast<std::ptrdiff_t>(sy * ux) * sd,
        static_cast<std::ptrdiff_t>(ux) * sd,
        sd};
    impl_->spec_strides = {
        static_cast<std::ptrdiff_t>(sy * sx) * sc,
        static_cast<std::ptrdiff_t>(sx) * sc,
        sc};
    return;
  }
#endif
  const std::array<int, 3> order{0, 1, 2};
  const heffte::box3d<int> real_box(real_low, real_high, order);
  const heffte::box3d<int> spectral_box(spectral_low, spectral_high, order);
  auto opts = heffte::default_options<Impl::Backend>();
#if defined(ALOUETTE_HOST_FFT_POCKETFFT) && !defined(Heffte_ENABLE_FFTW)
  // The distributed 2D executor can transform strided y lines directly,
  // avoiding a local transpose. A 3D pencil can also be one plane deep.
  if (kind == FftKind::R2C && global_nz == 1) {
    opts.use_reorder = false;
  }
#endif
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
#if defined(ALOUETTE_HOST_FFT_POCKETFFT) && !defined(Heffte_ENABLE_FFTW)
  if (impl_->direct_pocketfft) {
    return 0;
  }
#endif
  return impl_->r2c ? impl_->r2c->size_workspace() : impl_->c2c->size_workspace();
}

bool HostHefftePlan::isR2c() const noexcept {
  if (!impl_) {
    return false;
  }
#if defined(ALOUETTE_HOST_FFT_POCKETFFT) && !defined(Heffte_ENABLE_FFTW)
  if (impl_->direct_pocketfft) {
    return impl_->direct_is_r2c;
  }
#endif
  return impl_->r2c.has_value();
}

bool HostHefftePlan::isDirectPocketfft() const noexcept {
#if defined(ALOUETTE_HOST_FFT_POCKETFFT) && !defined(Heffte_ENABLE_FFTW)
  return impl_ && impl_->direct_pocketfft;
#else
  return false;
#endif
}

void HostHefftePlan::forwardR2c(double* real_in, std::complex<double>* spec_out,
                                std::complex<double>* work) {
#if defined(ALOUETTE_HOST_FFT_POCKETFFT) && !defined(Heffte_ENABLE_FFTW)
  if (impl_ && impl_->direct_pocketfft) {
    forwardR2cDirect(real_in, spec_out);
    return;
  }
#endif
  if (!impl_ || !impl_->r2c) {
    throw std::logic_error("HostHefftePlan::forwardR2c: plan is not R2C");
  }
  impl_->r2c->forward(real_in, spec_out, work);
}

void HostHefftePlan::forwardR2cDirect(const double* real_in,
                                      std::complex<double>* spec_out) {
#if defined(ALOUETTE_HOST_FFT_POCKETFFT) && !defined(Heffte_ENABLE_FFTW)
  if (!impl_ || !impl_->direct_pocketfft || !impl_->direct_is_r2c) {
    throw std::logic_error("HostHefftePlan::forwardR2cDirect: invalid plan");
  }
  pocketfft::r2c(impl_->real_shape, impl_->real_strides, impl_->spec_strides,
                 2, true, real_in, spec_out, 1.0, 1);
  if (impl_->ny > 1) {
    pocketfft::c2c(impl_->spec_shape, impl_->spec_strides, impl_->spec_strides,
                   {1}, true, spec_out, spec_out, 1.0, 1);
  }
  if (impl_->nz > 1) {
    pocketfft::c2c(impl_->spec_shape, impl_->spec_strides, impl_->spec_strides,
                   {0}, true, spec_out, spec_out, 1.0, 1);
  }
#else
  (void)real_in;
  (void)spec_out;
  throw std::logic_error("HostHefftePlan::forwardR2cDirect: unavailable");
#endif
}

void HostHefftePlan::forwardC2c(std::complex<double>* spec_in,
                                std::complex<double>* spec_out,
                                std::complex<double>* work) {
#if defined(ALOUETTE_HOST_FFT_POCKETFFT) && !defined(Heffte_ENABLE_FFTW)
  if (impl_ && impl_->direct_pocketfft) {
    if (!impl_->direct_is_r2c) {
      if (impl_->nx > 1) {
        pocketfft::c2c(impl_->spec_shape, impl_->spec_strides,
                       impl_->spec_strides, {2}, true, spec_in, spec_out, 1.0,
                       1);
      } else {
        std::copy_n(spec_in, impl_->real_count, spec_out);
      }
      if (impl_->ny > 1) {
        pocketfft::c2c(impl_->spec_shape, impl_->spec_strides,
                       impl_->spec_strides, {1}, true, spec_out, spec_out, 1.0,
                       1);
      }
      if (impl_->nz > 1) {
        pocketfft::c2c(impl_->spec_shape, impl_->spec_strides,
                       impl_->spec_strides, {0}, true, spec_out, spec_out, 1.0,
                       1);
      }
      return;
    }
    throw std::logic_error("HostHefftePlan::forwardC2c: plan is not C2C");
  }
#endif
  if (!impl_ || !impl_->c2c) {
    throw std::logic_error("HostHefftePlan::forwardC2c: plan is not C2C");
  }
  impl_->c2c->forward(spec_in, spec_out, work);
}

void HostHefftePlan::backwardR2c(std::complex<double>* spec_in,
                                 double* real_out,
                                 std::complex<double>* work) {
#if defined(ALOUETTE_HOST_FFT_POCKETFFT) && !defined(Heffte_ENABLE_FFTW)
  if (impl_ && impl_->direct_pocketfft) {
    backwardR2cDirect(spec_in, real_out, work);
    return;
  }
#endif
  if (!impl_ || !impl_->r2c) {
    throw std::logic_error("HostHefftePlan::backwardR2c: plan is not R2C");
  }
  impl_->r2c->backward(spec_in, real_out, work, heffte::scale::full);
}

void HostHefftePlan::backwardR2cDirect(const std::complex<double>* spec_in,
                                       double* real_out,
                                       std::complex<double>* scratch) {
#if defined(ALOUETTE_HOST_FFT_POCKETFFT) && !defined(Heffte_ENABLE_FFTW)
  if (!impl_ || !impl_->direct_pocketfft || !impl_->direct_is_r2c) {
    throw std::logic_error("HostHefftePlan::backwardR2cDirect: invalid plan");
  }
  if (impl_->nz > 1 && impl_->ny > 1) {
    pocketfft::c2c(impl_->spec_shape, impl_->spec_strides, impl_->spec_strides,
                   {0}, false, spec_in, scratch, 1.0, 1);
    pocketfft::c2c(impl_->spec_shape, impl_->spec_strides, impl_->spec_strides,
                   {1}, false, scratch, scratch, 1.0, 1);
    pocketfft::c2r(impl_->real_shape, impl_->spec_strides, impl_->real_strides,
                   2, false, scratch, real_out, 1.0, 1);
  } else if (impl_->nz > 1) {
    pocketfft::c2c(impl_->spec_shape, impl_->spec_strides, impl_->spec_strides,
                   {0}, false, spec_in, scratch, 1.0, 1);
    pocketfft::c2r(impl_->real_shape, impl_->spec_strides, impl_->real_strides,
                   2, false, scratch, real_out, 1.0, 1);
  } else if (impl_->ny > 1) {
    pocketfft::c2c(impl_->spec_shape, impl_->spec_strides, impl_->spec_strides,
                   {1}, false, spec_in, scratch, 1.0, 1);
    pocketfft::c2r(impl_->real_shape, impl_->spec_strides, impl_->real_strides,
                   2, false, scratch, real_out, 1.0, 1);
  } else {
    pocketfft::c2r(impl_->real_shape, impl_->spec_strides, impl_->real_strides,
                   2, false, spec_in, real_out, 1.0, 1);
  }
  const double scale = impl_->scale_factor;
  const std::size_t n = impl_->real_count;
  for (std::size_t i = 0; i < n; ++i) {
    real_out[i] *= scale;
  }
#else
  (void)spec_in;
  (void)real_out;
  (void)scratch;
  throw std::logic_error("HostHefftePlan::backwardR2cDirect: unavailable");
#endif
}

void HostHefftePlan::backwardC2c(std::complex<double>* spec_in,
                                 std::complex<double>* spec_out,
                                 std::complex<double>* work) {
#if defined(ALOUETTE_HOST_FFT_POCKETFFT) && !defined(Heffte_ENABLE_FFTW)
  if (impl_ && impl_->direct_pocketfft) {
    backwardC2cDirect(spec_in, spec_out);
    return;
  }
#endif
  if (!impl_ || !impl_->c2c) {
    throw std::logic_error("HostHefftePlan::backwardC2c: plan is not C2C");
  }
  impl_->c2c->backward(spec_in, spec_out, work, heffte::scale::full);
}

void HostHefftePlan::backwardC2cDirect(const std::complex<double>* spec_in,
                                       std::complex<double>* spec_out) {
#if defined(ALOUETTE_HOST_FFT_POCKETFFT) && !defined(Heffte_ENABLE_FFTW)
  if (!impl_ || !impl_->direct_pocketfft || impl_->direct_is_r2c) {
    throw std::logic_error("HostHefftePlan::backwardC2cDirect: invalid plan");
  }
  if (impl_->nz > 1) {
    pocketfft::c2c(impl_->spec_shape, impl_->spec_strides, impl_->spec_strides,
                   {0}, false, spec_in, spec_out, 1.0, 1);
    if (impl_->ny > 1) {
      pocketfft::c2c(impl_->spec_shape, impl_->spec_strides,
                     impl_->spec_strides, {1}, false, spec_out, spec_out, 1.0,
                     1);
    }
    if (impl_->nx > 1) {
      pocketfft::c2c(impl_->spec_shape, impl_->spec_strides,
                     impl_->spec_strides, {2}, false, spec_out, spec_out, 1.0,
                     1);
    }
  } else if (impl_->ny > 1) {
    pocketfft::c2c(impl_->spec_shape, impl_->spec_strides, impl_->spec_strides,
                   {1}, false, spec_in, spec_out, 1.0, 1);
    if (impl_->nx > 1) {
      pocketfft::c2c(impl_->spec_shape, impl_->spec_strides,
                     impl_->spec_strides, {2}, false, spec_out, spec_out, 1.0,
                     1);
    }
  } else if (impl_->nx > 1) {
    pocketfft::c2c(impl_->spec_shape, impl_->spec_strides, impl_->spec_strides,
                   {2}, false, spec_in, spec_out, 1.0, 1);
  } else {
    std::copy_n(spec_in, impl_->real_count, spec_out);
  }
  const double scale = impl_->scale_factor;
  const std::size_t n = impl_->real_count;
  for (std::size_t i = 0; i < n; ++i) {
    spec_out[i] *= scale;
  }
#else
  (void)spec_in;
  (void)spec_out;
  throw std::logic_error("HostHefftePlan::backwardC2cDirect: unavailable");
#endif
}

}  // namespace alouette::detail
