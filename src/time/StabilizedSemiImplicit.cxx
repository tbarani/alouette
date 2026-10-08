#include "alouette/time/StabilizedSemiImplicit.h"

#include "alouette/core/Runtime.h"

#include <mpi.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {

// Per-rank pencil box, in global indices. Used to assemble the global Lyapunov
// integral. At namespace scope (not the anonymous namespace) because
// StabilizedSemiImplicit::Gather declares a member of this type.
struct GatherBox {
  int low_x{0};
  int low_y{0};
  int nx{0};
  int ny{0};
};

namespace {

// 2/3-rule dealiasing: keep modes with |m| <= N/3, i.e. zero |m| when
// kDealiasFactor * |m| > N (the "two thirds" of the spectrum).
constexpr int kDealiasFactor = 3;

// Signed FFT frequency of index n (n = 0..N-1), for even or odd N.
int signed_mode(int n, int N) { return (n < (N + 1) / 2) ? n : n - N; }

}  // namespace

// Definition of the forward-declared StabilizedSemiImplicit::Gather.
struct StabilizedSemiImplicit::Gather {
  SpectralGrid2D grid{1, 1, 1.0, 1.0};   // global twin of grid_
  std::vector<GatherBox> boxes;           // per-rank pencil boxes
  std::unique_ptr<std::vector<Field<double>>> fields;  // full-size copies
  bool ready{false};
};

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

  // The FFT backend owns the pencil decomposition. Its LOCAL box is the only
  // authority on how much data this rank holds; the grid is told where that
  // box sits in the global index space so that wavenumbers and dealiasing use
  // GLOBAL modes (a rank holding local j owns global mode oy0 + j).
  fft_ = make_heffte_backend_2d_c2c(grid_.Nx, grid_.Ny, Runtime::mpi_comm());
  const int nx = fft_->inbox_high()[0] - fft_->inbox_low()[0] + 1;
  const int ny = fft_->inbox_high()[1] - fft_->inbox_low()[1] + 1;
  grid_.ox0 = fft_->inbox_low()[0];
  grid_.oy0 = fft_->inbox_low()[1];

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
    // Every buffer is the LOCAL pencil slab, not the global grid.
    u_.emplace_back("u_" + tag, nx, ny);
    ubl_.emplace_back("ubl_" + tag, nx, ny);
    nloc_.emplace_back("nloc_" + tag, nx, ny);
    src_.emplace_back("src_" + tag, nx, ny);
    uhat_.emplace_back("uhat_" + tag, nx, ny);
    nhat_.emplace_back("nhat_" + tag, nx, ny);
    Lhat_.emplace_back("Lhat_" + tag, nx, ny);
    Phat_.emplace_back("Phat_" + tag, nx, ny);
    S_.push_back(model.stabilization(a));
  }

  work_hat_ = std::make_unique<Field<std::complex<double>>>("work_hat", nx, ny);
  in_cplx_ = std::make_unique<Field<std::complex<double>>>("in_cplx", nx, ny);

  Runtime::for_each_2d(nx, ny, [&](Index2D ij) {
    work_hat_->host(ij.i, ij.j) = std::complex<double>(0.0, 0.0);
    in_cplx_->host(ij.i, ij.j) = std::complex<double>(0.0, 0.0);
  });
  for (int a = 0; a < nf; ++a) {
    Runtime::for_each_2d(nx, ny, [&](Index2D ij) {
      u_[a].host(ij.i, ij.j) = 0.0;
      ubl_[a].host(ij.i, ij.j) = 0.0;
      nloc_[a].host(ij.i, ij.j) = 0.0;
      src_[a].host(ij.i, ij.j) = 0.0;
      uhat_[a].host(ij.i, ij.j) = std::complex<double>(0.0, 0.0);
      nhat_[a].host(ij.i, ij.j) = std::complex<double>(0.0, 0.0);
      Lhat_[a].host(ij.i, ij.j) = std::complex<double>(0.0, 0.0);
      Phat_[a].host(ij.i, ij.j) = std::complex<double>(0.0, 0.0);
    });
    // Both symbols are written by the model over the LOCAL extents and read
    // wavenumbers at the GLOBAL index (ox0 + i, oy0 + j).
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
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  // Dealiasing is a rule about GLOBAL modes, so the cut uses ox0 + i / oy0 + j.
  const int ox = grid_.ox0;
  const int oy = grid_.oy0;
  Runtime::for_each_2d(nx, ny, [&](Index2D ij) {
    const int mx = signed_mode(ox + ij.i, grid_.Nx);
    const int my = signed_mode(oy + ij.j, grid_.Ny);
    if (kDealiasFactor * std::abs(mx) > grid_.Nx ||
        kDealiasFactor * std::abs(my) > grid_.Ny) {
      f.host(ij.i, ij.j) = std::complex<double>(0.0, 0.0);
    }
  });
}

void StabilizedSemiImplicit::step() {
  const int nf = n_fields();
  const int nx = fft_->inbox_high()[0] - fft_->inbox_low()[0] + 1;
  const int ny = fft_->inbox_high()[1] - fft_->inbox_low()[1] + 1;

  // 1. Forward transform of the current state.
  for (int a = 0; a < nf; ++a) {
    const Field<double>& ua = u_[a];
    Runtime::for_each_2d(nx, ny, [&](Index2D ij) {
      in_cplx_->host(ij.i, ij.j) =
          std::complex<double>(ua.host(ij.i, ij.j), 0.0);
    });
    fft_->forward(in_cplx_->data(), uhat_[a].data());
  }

  // 2. Band-limited copies used to evaluate the nonlinear term.
  for (int a = 0; a < nf; ++a) {
    const Field<std::complex<double>>& uh = uhat_[a];
    Runtime::for_each_2d(nx, ny, [&](Index2D ij) {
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
    Runtime::for_each_2d(nx, ny, [&](Index2D ij) {
      in_cplx_->host(ij.i, ij.j) = std::complex<double>(na.host(ij.i, ij.j), 0.0);
    });
    fft_->forward(in_cplx_->data(), nhat_[a].data());
    apply_dealias(nhat_[a]);
    const Field<std::complex<double>>& pa = Phat_[a];
    Runtime::for_each_2d(nx, ny, [&](Index2D ij) {
      nhat_[a].host(ij.i, ij.j) *= pa.host(ij.i, ij.j);
    });
  }

  if (model_->has_source()) {
    for (int a = 0; a < nf; ++a) {
      model_->source(a, grid_, time_, src_[a]);
      const Field<double>& sa = src_[a];
      Runtime::for_each_2d(nx, ny, [&](Index2D ij) {
        in_cplx_->host(ij.i, ij.j) =
            std::complex<double>(sa.host(ij.i, ij.j), 0.0);
      });
      fft_->forward(in_cplx_->data(), work_hat_->data());
      const Field<std::complex<double>>& sh = *work_hat_;
      Runtime::for_each_2d(nx, ny, [&](Index2D ij) {
        nhat_[a].host(ij.i, ij.j) += sh.host(ij.i, ij.j);
      });
    }
  }

  // 5. Stabilized semi-implicit update in Fourier space.
  for (int a = 0; a < nf; ++a) {
    const double S = S_[a];
    const double inv1 = 1.0 + S * dt_;
    const Field<std::complex<double>>& la = Lhat_[a];
    Runtime::for_each_2d(nx, ny, [&](Index2D ij) {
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

void StabilizedSemiImplicit::ensure_gather() const {
  if (gather_ && gather_->ready) {
    return;
  }
  if (!gather_) {
    gather_ = std::make_unique<Gather>();
  }
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(Runtime::mpi_comm());
  int np = 1;
  MPI_Comm_size(comm, &np);

  const int nx = fft_->inbox_high()[0] - fft_->inbox_low()[0] + 1;
  const int ny = fft_->inbox_high()[1] - fft_->inbox_low()[1] + 1;
  GatherBox mine{grid_.ox0, grid_.oy0, nx, ny};
  gather_->boxes.resize(static_cast<std::size_t>(np));
  if (MPI_Allgather(&mine, 4, MPI_INT, gather_->boxes.data(), 4, MPI_INT,
                    comm) != MPI_SUCCESS) {
    throw std::runtime_error(
        "StabilizedSemiImplicit: cannot gather the pencil decomposition");
  }

  // A global-layout twin of grid_ (offsets zero) to evaluate the model's
  // Lyapunov integral, which uses a real-space stencil and therefore needs the
  // contiguous global field.
  gather_->grid = SpectralGrid2D(grid_.Nx, grid_.Ny, grid_.Lx, grid_.Ly);
  gather_->fields = std::make_unique<std::vector<Field<double>>>();
  gather_->fields->reserve(u_.size());
  for (std::size_t a = 0; a < u_.size(); ++a) {
    gather_->fields->emplace_back("u_gather", grid_.Nx, grid_.Ny);
  }
  gather_->ready = true;
}

double StabilizedSemiImplicit::lyapunov() const {
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(Runtime::mpi_comm());
  int np = 1;
  MPI_Comm_size(comm, &np);

  const int nx = fft_->inbox_high()[0] - fft_->inbox_low()[0] + 1;
  const int ny = fft_->inbox_high()[1] - fft_->inbox_low()[1] + 1;

  // np == 1: the whole grid is local, so evaluate directly with no
  // communication at all — exactly what M1 did. Every rank takes this branch
  // (np is a communicator-wide constant), so the collective structure stays
  // uniform.
  if (np == 1) {
    ConstFields v;
    v.reserve(u_.size());
    for (const auto& f : u_) {
      v.emplace_back(std::cref(f));
    }
    return model_->lyapunov(v, grid_);
  }

  // np > 1: ONE collective sequence, executed by EVERY rank — including ranks
  // that own no cells (np > Ny). An idle rank contributes nothing but must
  // still call each collective, or the busy ranks block forever. The sequence
  // is: one Allgather (the pencil boxes) + nf Allgatherv (the fields), after
  // which every rank holds the full field and evaluates the same integral.
  ensure_gather();

  // An idle rank owns no cells.
  const bool idle = (nx <= 0 || ny <= 0);
  const int send = idle ? 0 : nx * ny;
  const int nf = n_fields();

  std::vector<int> counts(static_cast<std::size_t>(np), 0);
  std::vector<int> displs(static_cast<std::size_t>(np), 0);
  for (int r = 0; r < np; ++r) {
    const GatherBox& b = gather_->boxes[static_cast<std::size_t>(r)];
    counts[static_cast<std::size_t>(r)] = b.nx * b.ny;
    // Rank r owns global rows [b.low_y, b.low_y + b.ny) and all columns.
    displs[static_cast<std::size_t>(r)] = (b.low_y * grid_.Nx) + b.low_x;
  }

  const double dummy = 0.0;
  for (int a = 0; a < nf; ++a) {
    const Field<double>& loc = u_[a];
    Field<double>& dst = (*gather_->fields)[static_cast<std::size_t>(a)];
    const double* sendbuf = idle ? &dummy : loc.data();
    if (MPI_Allgatherv(sendbuf, send, MPI_DOUBLE, dst.data(), counts.data(),
                       displs.data(), MPI_DOUBLE, comm) != MPI_SUCCESS) {
      throw std::runtime_error(
          "StabilizedSemiImplicit: cannot gather the fields for the Lyapunov "
          "integral");
    }
  }

  // Every rank now holds the identical global field, so they all compute the
  // identical value: no broadcast is needed. (Redundant evaluation on every
  // rank is the price of this simple, deadlock-free shape; it is a diagnostic
  // path, and a spectral evaluation of the gradient energy can replace it when
  // the 3D/homogenization work needs the memory.)
  ConstFields v;
  v.reserve(gather_->fields->size());
  for (const auto& f : *gather_->fields) {
    v.emplace_back(std::cref(f));
  }
  return model_->lyapunov(v, gather_->grid);
}

}  // namespace alouette
