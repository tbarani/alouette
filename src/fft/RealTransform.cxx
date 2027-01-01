// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file RealTransform.cxx
 * \brief RealTransform: host r2r line transforms (FFTW or PocketFFT backend,
 *        selected by ALOUETTE_HOST_FFT_BACKEND) and the serial reference
 *        inverse of the mixed-boundary reference operator.
 * \author Tommaso Barani
 */
#include "alouette/fft/RealTransform.h"

#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#if defined(ALOUETTE_HOST_FFT_FFTW)
#include "fft/FftwLock.h"
#include <fftw3.h>
#elif defined(ALOUETTE_HOST_FFT_POCKETFFT)
#include "fft/third_party/pocketfft/pocketfft_hdronly.h"
#else
#error "RealTransform.cxx: define ALOUETTE_HOST_FFT_FFTW or ALOUETTE_HOST_FFT_POCKETFFT (CMake sets one from ALOUETTE_HOST_FFT_BACKEND)"
#endif

namespace alouette {
namespace fft {
namespace {

/// The pi this file needs, named rather than inlined (house rule 6).
constexpr double kPi = 3.14159265358979323846;

/// The factor the REDFT10/RODFT10 forward puts in front of the sum (FFTW's
/// and PocketFFT's shared convention), and the pair scale a forward/inverse
/// round trip therefore multiplies by.
constexpr double kForwardFactor = 2.0;

/// The `4 sin^2(...)` numerator of the cell-centred eigenvalue.
constexpr double kEigenNumerator = 4.0;

/// The largest batch span an `int` index and MPI's int counts can both carry.
constexpr double kMaxCount =
    static_cast<double>(std::numeric_limits<int>::max());

/**
 * \brief Refuse a count that is not usable.
 *
 * \param value The count to check.
 * \param name  Its name, for the message.
 * \return `value`, unchanged.
 * \throws std::invalid_argument If it is below 1.
 */
int requireCount(int value, const char* name) {
  if (value < 1) {
    throw std::invalid_argument(std::string("RealTransform: ") + name +
                                " must be >= 1, got " + std::to_string(value));
  }
  return value;
}

/**
 * \brief Refuse a field that is not the box this transform was built for.
 *
 * \param f    The field to check.
 * \param nx   Expected fast extent.
 * \param ny   Expected slow extent.
 * \param what Whose argument it is, for the message.
 * \throws std::invalid_argument On any extent mismatch (including a 3D field).
 */
void requireBox(const Field<double>& f, int nx, int ny, const char* what) {
  const auto shape = f.shape3();
  if (shape[0] != nx || shape[1] != ny || shape[2] != 1) {
    throw std::invalid_argument(
        std::string("RealTransform: ") + what + " has extents (" +
        std::to_string(shape[0]) + ", " + std::to_string(shape[1]) + ", " +
        std::to_string(shape[2]) + "), expected (" + std::to_string(nx) +
        ", " + std::to_string(ny) + ", 1)");
  }
}

#if defined(ALOUETTE_HOST_FFT_FFTW)
/**
 * \brief Copy one batch, element by element, in place.
 *
 * The scratch buffers hold the SAME strided layout as the caller's array, so
 * the copy touches exactly the elements the plan reads. Contiguous batches
 * (`istride == 1`, `idist == n`) take a memcpy; strided ones (a column
 * direction) a linear loop. Both layouts this class builds visit every element
 * of the box exactly once.
 *
 * Only the FFTW backend stages through instance-owned buffers; the PocketFFT
 * backend reads and writes the caller's buffers directly.
 *
 * \param src     Source batch.
 * \param dst     Destination batch.
 * \param n       Elements per line.
 * \param howmany Lines in the batch.
 * \param istride Stride between elements of one line.
 * \param idist   Stride between lines.
 * \param scale   Factor applied to every copied element.
 */
void copyBatch(const double* src, double* dst, int n, int howmany, int istride,
                int idist, double scale) {
  if (istride == 1 && idist == n) {
    const std::size_t total =
        static_cast<std::size_t>(n) * static_cast<std::size_t>(howmany);
    if (scale == 1.0) {
      std::memcpy(dst, src, total * sizeof(double));
      return;
    }
    for (std::size_t c = 0; c < total; ++c) {
      dst[c] = scale * src[c];
    }
    return;
  }
  for (int line = 0; line < howmany; ++line) {
    const int base = line * idist;
    for (int i = 0; i < n; ++i) {
      dst[base + i * istride] = scale * src[base + i * istride];
    }
  }
}
#endif  // defined(ALOUETTE_HOST_FFT_FFTW)

}  // namespace

double realEigenvalue(RealBasis basis, int mode, int n, double h) {
  requireCount(n, "n");
  if (!std::isfinite(h) || h <= 0.0) {
    throw std::invalid_argument(
        "realEigenvalue: h must be positive and finite, got " +
        std::to_string(h));
  }
  if (mode < 0 || mode >= n) {
    throw std::invalid_argument(
        "realEigenvalue: mode " + std::to_string(mode) +
        " outside [0, " + std::to_string(n) + ")");
  }
  // CosineII counts modes from 0 (its mode 0 is the constant, eigenvalue 0);
  // SineII counts from 1, which is why the Dirichlet direction has no zero
  // mode and the mixed problem is never singular.
  const double m = (basis == RealBasis::CosineII)
                       ? static_cast<double>(mode)
                       : static_cast<double>(mode + 1);
  const double s = std::sin(kPi * m / (2.0 * static_cast<double>(n)));
  return kEigenNumerator * s * s / (h * h);
}

namespace detail {

#if defined(ALOUETTE_HOST_FFT_FFTW)
/**
 * \brief The FFTW resources of one line transform: aligned buffers and the two
 *        plans that read and write them.
 *
 * The destructor never calls `fftw_cleanup()`: that affects every other plan in
 * the process, including heFFTe's. Destroying the plans before freeing the
 * buffers is the documented
 * order.
 */
struct RealLineTransformImpl {
  /// The forward plan (`REDFT10` or `RODFT10`), built once on `in`/`out`.
  fftw_plan forward_plan = nullptr;
  /// The inverse plan (`REDFT01` or `RODFT01`), the exact inverse of the above.
  fftw_plan inverse_plan = nullptr;
  /// FFTW-aligned input buffer, `span()` elements. Owned; freed after the plans.
  double* in = nullptr;
  /// FFTW-aligned output buffer, `span()` elements. Owned; freed after the plans.
  double* out = nullptr;

  /// Release the plans, then the buffers.
  ~RealLineTransformImpl() {
    if (forward_plan != nullptr || inverse_plan != nullptr) {
      std::lock_guard<std::mutex> lock(fftwPlannerMutex());
      if (forward_plan != nullptr) {
        fftw_destroy_plan(forward_plan);
      }
      if (inverse_plan != nullptr) {
        fftw_destroy_plan(inverse_plan);
      }
    }
    if (in != nullptr) {
      fftw_free(in);
    }
    if (out != nullptr) {
      fftw_free(out);
    }
  }

  /**
   * \brief Plan one r2r kind between the owned buffers.
   *
   * \param kind    The FFTW r2r kind.
   * \param n       Elements per line.
   * \param howmany Lines in the batch.
   * \param istride Stride within a line.
   * \param idist   Stride between lines.
   * \return The plan.
   * \throws std::runtime_error If FFTW refuses it.
   */
  fftw_plan makePlan(fftw_r2r_kind kind, int n, int howmany, int istride,
                      int idist) {
    const int nvec[1] = {n};
    // FFTW_ESTIMATE: the only measure that neither reads nor rewrites the
    // arrays it plans on, and the one the handoff pins. Planning happens in
    // the constructor, never inside a parallel or collective region.
    //
    // One r2r kind per axis and no `howmany_kind` argument: `fftw_plan_many_r2r`
    // applies the SAME rank-long kind list to every line of the batch, which is
    // exactly what a per-axis transform needs (a per-line kind list is a
    // different question, and `kind` below is one element for rank 1).
    fftw_plan plan = nullptr;
    {
      std::lock_guard<std::mutex> lock(fftwPlannerMutex());
      plan = fftw_plan_many_r2r(1, nvec, howmany, in, nullptr, istride, idist,
                                out, nullptr, istride, idist, &kind,
                                FFTW_ESTIMATE);
    }
    if (plan == nullptr) {
      throw std::runtime_error(
          "RealLineTransform: FFTW refused the plan (n = " + std::to_string(n) +
          ", howmany = " + std::to_string(howmany) + ", istride = " +
          std::to_string(istride) + ", idist = " + std::to_string(idist) + ")");
    }
    return plan;
  }
};
#elif defined(ALOUETTE_HOST_FFT_POCKETFFT)
/**
 * \brief PocketFFT keeps no per-instance state.
 *
 * Plans are cached globally per transform length inside the header, and every
 * `execute()` call reads and writes the caller's buffers directly (`data_in`
 * is const and never modified; arbitrary byte strides are accepted), so there
 * is nothing to plan or stage here. The pimpl remains so `RealLineTransform`'s
 * layout and move semantics stay identical across backends.
 */
struct RealLineTransformImpl {};
#endif

}  // namespace detail

RealLineTransform::RealLineTransform(int n, RealBasis basis, int howmany,
                                     int istride, int idist)
    : n_(requireCount(n, "n")),
      howmany_(requireCount(howmany, "howmany")),
      istride_(requireCount(istride, "istride")),
      idist_(requireCount(idist, "idist")),
      basis_(basis) {
  const double span = static_cast<double>(howmany_ - 1) *
                          static_cast<double>(idist_) +
                      static_cast<double>(n_ - 1) *
                          static_cast<double>(istride_) +
                      1.0;
  if (span > kMaxCount) {
    throw std::invalid_argument(
        "RealLineTransform: the batch span exceeds the largest count an int "
        "index and MPI can both carry");
  }
  span_ = static_cast<int>(span);

  impl_ = std::make_unique<detail::RealLineTransformImpl>();
#if defined(ALOUETTE_HOST_FFT_FFTW)
  const std::size_t bytes = static_cast<std::size_t>(span_) * sizeof(double);
  impl_->in = static_cast<double*>(fftw_malloc(bytes));
  impl_->out = static_cast<double*>(fftw_malloc(bytes));
  if (impl_->in == nullptr || impl_->out == nullptr) {
    impl_.reset();  // the destructor frees whatever was allocated
    throw std::runtime_error("RealLineTransform: FFTW buffer allocation failed");
  }

  const fftw_r2r_kind forward_kind =
      (basis_ == RealBasis::CosineII) ? FFTW_REDFT10 : FFTW_RODFT10;
  const fftw_r2r_kind inverse_kind =
      (basis_ == RealBasis::CosineII) ? FFTW_REDFT01 : FFTW_RODFT01;
  impl_->forward_plan =
      impl_->makePlan(forward_kind, n_, howmany_, istride_, idist_);
  impl_->inverse_plan =
      impl_->makePlan(inverse_kind, n_, howmany_, istride_, idist_);
#endif
}

RealLineTransform::~RealLineTransform() = default;
RealLineTransform::RealLineTransform(RealLineTransform&&) noexcept = default;
RealLineTransform& RealLineTransform::operator=(
    RealLineTransform&&) noexcept = default;

void RealLineTransform::forward(const double* in, double* out) const {
  execute(in, out, false);
}

void RealLineTransform::inverse(const double* in, double* out) const {
  execute(in, out, true);
}

void RealLineTransform::execute(const double* in, double* out,
                                bool backward) const {
  if (in == nullptr || out == nullptr) {
    throw std::invalid_argument("RealLineTransform: null batch pointer");
  }
  if (std::less<const double*>{}(in, out + span_) &&
      std::less<const double*>{}(out, in + span_)) {
    throw std::invalid_argument(
        "RealLineTransform: the input and output batches overlap; this "
        "transform keeps its input read-only and cannot do that in place");
  }
#if defined(ALOUETTE_HOST_FFT_FFTW)
  copyBatch(in, impl_->in, n_, howmany_, istride_, idist_, 1.0);
  fftw_execute(backward ? impl_->inverse_plan : impl_->forward_plan);
  // The forward carries a factor of 2 (kForwardFactor); the unnormalised
  // forward/inverse round trip therefore multiplies by 2n, so the inverse
  // divides by 2n. A forward/inverse pair is the identity and a tensor
  // product of per-axis inverses carries the full 1/(4 nx ny) without either
  // axis knowing about the other.
  const double scale =
      backward ? 1.0 / (kForwardFactor * static_cast<double>(n_)) : 1.0;
  copyBatch(impl_->out, out, n_, howmany_, istride_, idist_, scale);
#elif defined(ALOUETTE_HOST_FFT_POCKETFFT)
  // PocketFFT reads the caller's buffers directly: data_in is const and never
  // modified, arbitrary (including non-monotonic) byte strides are accepted,
  // and plans are cached globally per length inside the header -- so the FFTW
  // backend's staging copies are unnecessary here. The scaling contract is
  // identical: type 2 is the unnormalised forward (factor 2), type 3 the
  // unnormalised inverse, and fct = 1/(2n) on the inverse makes the round trip
  // the identity (pinned by tests/test_host_fft_backend.cxx).
  const pocketfft::shape_t shape{static_cast<std::size_t>(howmany_),
                                 static_cast<std::size_t>(n_)};
  const pocketfft::stride_t stride{
      static_cast<std::ptrdiff_t>(idist_) *
          static_cast<std::ptrdiff_t>(sizeof(double)),
      static_cast<std::ptrdiff_t>(istride_) *
          static_cast<std::ptrdiff_t>(sizeof(double))};
  const pocketfft::shape_t axes{1};
  const int type = backward ? 3 : 2;
  const double fct =
      backward ? 1.0 / (kForwardFactor * static_cast<double>(n_)) : 1.0;
  if (basis_ == RealBasis::CosineII) {
    pocketfft::dct(shape, stride, stride, axes, type, in, out, fct, false, 1);
  } else {
    pocketfft::dst(shape, stride, stride, axes, type, in, out, fct, false, 1);
  }
#endif
}

RealTransform::RealTransform(int nx, int ny, double hx, double hy, RealBasis bx,
                             RealBasis by)
    : nx_(requireCount(nx, "nx")),
      ny_(requireCount(ny, "ny")),
      hx_(hx),
      hy_(hy),
      bx_(bx),
      by_(by),
      line_x_(std::make_unique<RealLineTransform>(nx_, bx_, ny_, 1, nx_)),
      line_y_(std::make_unique<RealLineTransform>(ny_, by_, nx_, nx_, 1)),
      scratch_("real_transform_scratch", nx_, ny_) {
  if (!std::isfinite(hx_) || !std::isfinite(hy_) || hx_ <= 0.0 || hy_ <= 0.0) {
    throw std::invalid_argument(
        "RealTransform: the cell sizes must be positive and finite");
  }
}

double RealTransform::eigenvalue(int p, int q) const {
  return realEigenvalue(bx_, p, nx_, hx_) + realEigenvalue(by_, q, ny_, hy_);
}

void RealTransform::forwardBuffers(const double* in, double* coeff) {
  line_x_->forward(in, scratch_.hostData());
  line_y_->forward(scratch_.hostData(), coeff);
}

void RealTransform::inverseBuffers(const double* coeff, double* out) {
  line_y_->inverse(coeff, scratch_.hostData());
  line_x_->inverse(scratch_.hostData(), out);
}

void RealTransform::divideDiagonal(double* coefficients, double mass,
                                    double scale) const {
  for (int j = 0; j < ny_; ++j) {
    const double lambda_y = realEigenvalue(by_, j, ny_, hy_);
    for (int i = 0; i < nx_; ++i) {
      const double diag =
          mass + scale * (realEigenvalue(bx_, i, nx_, hx_) + lambda_y);
      coefficients[static_cast<std::size_t>(i) +
                   static_cast<std::size_t>(nx_) * static_cast<std::size_t>(j)] /=
          diag;
    }
  }
}

void RealTransform::forward(const Field<double>& in, Field<double>& coeff) {
  requireBox(in, nx_, ny_, "input");
  requireBox(coeff, nx_, ny_, "output");
  forwardBuffers(in.hostData(), coeff.hostData());
}

void RealTransform::inverse(const Field<double>& coeff, Field<double>& out) {
  requireBox(coeff, nx_, ny_, "input");
  requireBox(out, nx_, ny_, "output");
  inverseBuffers(coeff.hostData(), out.hostData());
}

void RealTransform::applyInverse(const Field<double>& rhs, Field<double>& out,
                                  double mass, double scale) {
  requireBox(rhs, nx_, ny_, "input");
  requireBox(out, nx_, ny_, "output");
  if (!std::isfinite(mass) || mass < 0.0) {
    throw std::invalid_argument(
        "RealTransform::applyInverse: mass must be finite and >= 0, got " +
        std::to_string(mass));
  }
  if (!std::isfinite(scale) || scale < 0.0) {
    throw std::invalid_argument(
        "RealTransform::applyInverse: scale must be finite and >= 0, got " +
        std::to_string(scale));
  }
  // The smallest entry of the diagonal. A SineII axis has no zero mode; a
  // CosineII axis contributes lambda(0) = 0, so an all-insulated box with no
  // mass is singular on its constant mode and this API refuses it rather than
  // inventing a gauge.
  const double lambda_min =
      realEigenvalue(bx_, 0, nx_, hx_) + realEigenvalue(by_, 0, ny_, hy_);
  if (mass + scale * lambda_min <= 0.0) {
    throw std::invalid_argument(
        "RealTransform::applyInverse: the reference operator is singular "
        "(mass = " +
        std::to_string(mass) +
        " cannot lift the zero mode of an all-insulated box at scale = " +
        std::to_string(scale) +
        "); a pure-Neumann Poisson problem needs a compatibility condition and "
        "a gauge, which this API does not invent");
  }

  // Coefficients land in `out`, are divided there in place, and are then
  // transformed back through the scratch into `out`. The scratch is never both
  // input and output of one pass, and the final x pass reads only the scratch,
  // so writing over `out` is safe.
  forwardBuffers(rhs.hostData(), out.hostData());
  divideDiagonal(out.hostData(), mass, scale);
  inverseBuffers(out.hostData(), out.hostData());
}

}  // namespace fft
}  // namespace alouette
