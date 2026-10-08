#include "alouette/time/StabilizedSemiImplicit.h"

#include "alouette/core/Runtime.h"

#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace alouette {

namespace {

// 2/3-rule dealiasing: keep modes with |m| <= N/3, i.e. zero |m| when
// kDealiasFactor * |m| > N (the "two thirds" of the spectrum).
constexpr int kDealiasFactor = 3;

// Signed FFT frequency of index n (n = 0..N-1), for even or odd N.
int signed_mode(int n, int N) { return (n < (N + 1) / 2) ? n : n - N; }

}  // namespace

StabilizedSemiImplicit::StabilizedSemiImplicit(const SpectralGrid2D& grid,
                                               const Model& model, double dt)
    : grid_(grid), model_(&model), dt_(dt) {
  if (dt_ <= 0.0) {
    throw std::invalid_argument("StabilizedSemiImplicit: dt must be > 0");
  }
  const int nf = model.n_fields();
  if (nf <= 0) {
    throw std::invalid_argument("StabilizedSemiImplicit: model has no fields");
  }

  fft_ = make_heffte_backend_2d_c2c(grid_.Nx, grid_.Ny, Runtime::mpi_comm());

  u_.reserve(static_cast<std::size_t>(nf));
  ubl_.reserve(static_cast<std::size_t>(nf));
  nloc_.reserve(static_cast<std::size_t>(nf));
  src_.reserve(static_cast<std::size_t>(nf));
  uhat_.reserve(static_cast<std::size_t>(nf));
  nhat_.reserve(static_cast<std::size_t>(nf));
  Lhat_.reserve(static_cast<std::size_t>(nf));
  Phat_.reserve(static_cast<std::size_t>(nf));

  for (int a = 0; a < nf; ++a) {
    const std::string tag = std::to_string(a);
    u_.emplace_back("u_" + tag, grid_.Nx, grid_.Ny);
    ubl_.emplace_back("ubl_" + tag, grid_.Nx, grid_.Ny);
    nloc_.emplace_back("nloc_" + tag, grid_.Nx, grid_.Ny);
    src_.emplace_back("src_" + tag, grid_.Nx, grid_.Ny);
    uhat_.emplace_back("uhat_" + tag, grid_.Nx, grid_.Ny);
    nhat_.emplace_back("nhat_" + tag, grid_.Nx, grid_.Ny);
    Lhat_.emplace_back("Lhat_" + tag, grid_.Nx, grid_.Ny);
    Phat_.emplace_back("Phat_" + tag, grid_.Nx, grid_.Ny);
    S_.push_back(model.stabilization(a));
  }

  work_hat_ = std::make_unique<Field<std::complex<double>>>(
      "work_hat", grid_.Nx, grid_.Ny);
  in_cplx_ = std::make_unique<Field<std::complex<double>>>(
      "in_cplx", grid_.Nx, grid_.Ny);

  const int Nx = grid_.Nx;
  const int Ny = grid_.Ny;
  Runtime::for_each_2d(Nx, Ny, [&](Index2D ij) {
    work_hat_->host(ij.i, ij.j) = std::complex<double>(0.0, 0.0);
    in_cplx_->host(ij.i, ij.j) = std::complex<double>(0.0, 0.0);
  });
  for (int a = 0; a < nf; ++a) {
    Runtime::for_each_2d(Nx, Ny, [&](Index2D ij) {
      u_[a].host(ij.i, ij.j) = 0.0;
      ubl_[a].host(ij.i, ij.j) = 0.0;
      nloc_[a].host(ij.i, ij.j) = 0.0;
      src_[a].host(ij.i, ij.j) = 0.0;
      uhat_[a].host(ij.i, ij.j) = std::complex<double>(0.0, 0.0);
      nhat_[a].host(ij.i, ij.j) = std::complex<double>(0.0, 0.0);
      Lhat_[a].host(ij.i, ij.j) = std::complex<double>(0.0, 0.0);
      Phat_[a].host(ij.i, ij.j) = std::complex<double>(0.0, 0.0);
    });
    model_->linear_symbol(a, grid_, Lhat_[a]);
    model_->nonlinear_symbol(a, grid_, Phat_[a]);
  }
}

StabilizedSemiImplicit::~StabilizedSemiImplicit() = default;

ConstFields StabilizedSemiImplicit::ubl_view() const {
  ConstFields v;
  v.reserve(ubl_.size());
  for (const auto& f : ubl_) {
    v.emplace_back(std::cref(f));
  }
  return v;
}

Fields StabilizedSemiImplicit::nloc_view() {
  Fields v;
  v.reserve(nloc_.size());
  for (auto& f : nloc_) {
    v.emplace_back(std::ref(f));
  }
  return v;
}

void StabilizedSemiImplicit::apply_dealias(
    Field<std::complex<double>>& f) const {
  if (!dealias_) {
    return;
  }
  const int Nx = grid_.Nx;
  const int Ny = grid_.Ny;
  Runtime::for_each_2d(Nx, Ny, [&](Index2D ij) {
    const int mx = signed_mode(ij.i, Nx);
    const int my = signed_mode(ij.j, Ny);
    if (kDealiasFactor * std::abs(mx) > Nx ||
        kDealiasFactor * std::abs(my) > Ny) {
      f.host(ij.i, ij.j) = std::complex<double>(0.0, 0.0);
    }
  });
}

void StabilizedSemiImplicit::step() {
  const int nf = n_fields();
  const int Nx = grid_.Nx;
  const int Ny = grid_.Ny;

  // 1. Forward transform of the current state.
  for (int a = 0; a < nf; ++a) {
    const Field<double>& ua = u_[a];
    Runtime::for_each_2d(Nx, Ny, [&](Index2D ij) {
      in_cplx_->host(ij.i, ij.j) =
          std::complex<double>(ua.host(ij.i, ij.j), 0.0);
    });
    fft_->forward(in_cplx_->data(), uhat_[a].data());
  }

  // 2. Band-limited copies used to evaluate the nonlinear term.
  for (int a = 0; a < nf; ++a) {
    const Field<std::complex<double>>& uh = uhat_[a];
    Runtime::for_each_2d(Nx, Ny, [&](Index2D ij) {
      work_hat_->host(ij.i, ij.j) = uh.host(ij.i, ij.j);
    });
    apply_dealias(*work_hat_);
    fft_->inverse(work_hat_->data(), ubl_[a].data());
  }

  // 3. Local nonlinear densities n_a(u).
  model_->explicit_rhs(ubl_view(), nloc_view());

  // 4. Spectral explicit term Nhat_a = P_a . FFT(n_a) [+ FFT(source_a)].
  for (int a = 0; a < nf; ++a) {
    const Field<double>& na = nloc_[a];
    Runtime::for_each_2d(Nx, Ny, [&](Index2D ij) {
      in_cplx_->host(ij.i, ij.j) = std::complex<double>(na.host(ij.i, ij.j), 0.0);
    });
    fft_->forward(in_cplx_->data(), nhat_[a].data());
    apply_dealias(nhat_[a]);
    const Field<std::complex<double>>& pa = Phat_[a];
    Runtime::for_each_2d(Nx, Ny, [&](Index2D ij) {
      nhat_[a].host(ij.i, ij.j) *= pa.host(ij.i, ij.j);
    });
  }

  if (model_->has_source()) {
    for (int a = 0; a < nf; ++a) {
      model_->source(a, grid_, time_, src_[a]);
      const Field<double>& sa = src_[a];
      Runtime::for_each_2d(Nx, Ny, [&](Index2D ij) {
        in_cplx_->host(ij.i, ij.j) =
            std::complex<double>(sa.host(ij.i, ij.j), 0.0);
      });
      fft_->forward(in_cplx_->data(), work_hat_->data());
      const Field<std::complex<double>>& sh = *work_hat_;
      Runtime::for_each_2d(Nx, Ny, [&](Index2D ij) {
        nhat_[a].host(ij.i, ij.j) += sh.host(ij.i, ij.j);
      });
    }
  }

  // 5. Stabilized semi-implicit update in Fourier space.
  for (int a = 0; a < nf; ++a) {
    const double S = S_[a];
    const double inv1 = 1.0 + S * dt_;
    const Field<std::complex<double>>& la = Lhat_[a];
    Runtime::for_each_2d(Nx, Ny, [&](Index2D ij) {
      const std::complex<double> num =
          inv1 * uhat_[a].host(ij.i, ij.j) + dt_ * nhat_[a].host(ij.i, ij.j);
      const double den = 1.0 + dt_ * (S - la.host(ij.i, ij.j).real());
      uhat_[a].host(ij.i, ij.j) = num / den;
    });
  }

  // 6. Inverse transform back to real space.
  for (int a = 0; a < nf; ++a) {
    fft_->inverse(uhat_[a].data(), u_[a].data());
  }

  time_ += dt_;
}

double StabilizedSemiImplicit::lyapunov() const {
  ConstFields v;
  v.reserve(u_.size());
  for (const auto& f : u_) {
    v.emplace_back(std::cref(f));
  }
  return model_->lyapunov(v, grid_);
}

}  // namespace alouette
