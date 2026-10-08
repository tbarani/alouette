#include "alouette/core/SpectralGrid.h"

#include "alouette/core/Runtime.h"

#include <cmath>
#include <complex>
#include <vector>

namespace alouette {

SpectralGrid2D::SpectralGrid2D(int Nx_, int Ny_, double Lx_, double Ly_,
                               int origin_x, int origin_y)
    : Nx(Nx_), Ny(Ny_), Lx(Lx_), Ly(Ly_), dx(Lx_ / Nx_), dy(Ly_ / Ny_),
      ox0(origin_x), oy0(origin_y) {
  // Wavenumbers in FFT order: 0, 1, ..., N/2-1, -N/2, ..., -1
  auto fft_wavenumbers = [](int N, double L) {
    std::vector<double> k(N);
    const double dk = 2.0 * M_PI / L;
    for (int n = 0; n < N; ++n) {
      // FFT ordering: 0,1,...,N/2-1, -N/2, ..., -1 (even N);
      // 0,1,...,(N-1)/2, -(N-1)/2, ..., -1 (odd N).
      const int m = (n < (N + 1) / 2) ? n : (n - N);
      k[n] = dk * m;
    }
    return k;
  };
  kx = fft_wavenumbers(Nx, Lx);
  ky = fft_wavenumbers(Ny, Ly);
}

double SpectralGrid2D::ksq(int i, int j) const {
  const double k0 = kx[static_cast<std::size_t>(i + ox0)];
  const double k1 = ky[static_cast<std::size_t>(j + oy0)];
  return k0 * k0 + k1 * k1;
}

void SpectralGrid2D::apply_dx(Field<std::complex<double>>& buf) const {
  const int nx = buf.extent(0);
  const int ny = buf.extent(1);
  const std::vector<double>* ktab = &kx;
  const int ox = ox0;
  Runtime::for_each_2d(nx, ny, [&buf, ktab, ox](Index2D ij) {
    // i*k_x * phi_hat
    const double kx = (*ktab)[static_cast<std::size_t>(ij.i + ox)];
    const std::complex<double> v = buf.host(ij.i, ij.j);
    buf.host(ij.i, ij.j) =
        std::complex<double>(-kx * v.imag(), kx * v.real());
  });
}

void SpectralGrid2D::apply_dy(Field<std::complex<double>>& buf) const {
  const int nx = buf.extent(0);
  const int ny = buf.extent(1);
  const std::vector<double>* ktab = &ky;
  const int oy = oy0;
  Runtime::for_each_2d(nx, ny, [&buf, ktab, oy](Index2D ij) {
    // i*k_y * phi_hat
    const double ky = (*ktab)[static_cast<std::size_t>(ij.j + oy)];
    const std::complex<double> v = buf.host(ij.i, ij.j);
    buf.host(ij.i, ij.j) =
        std::complex<double>(-ky * v.imag(), ky * v.real());
  });
}

}  // namespace alouette
