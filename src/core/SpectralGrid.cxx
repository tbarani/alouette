#include "alouette/core/SpectralGrid.h"

#include "alouette/core/Runtime.h"

#include <cmath>
#include <complex>
#include <vector>

namespace alouette {

SpectralGrid2D::SpectralGrid2D(int Nx_, int Ny_, double Lx_, double Ly_)
    : Nx(Nx_), Ny(Ny_), Lx(Lx_), Ly(Ly_), dx(Lx_ / Nx_), dy(Ly_ / Ny_) {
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

void SpectralGrid2D::apply_dx(Field<std::complex<double>>& buf) const {
  const double* kx_ptr = kx.data();
  Runtime::for_each_2d(Nx, Ny, [&buf, kx_ptr](Index2D ij) {
    // i*k_x * phi_hat
    const std::complex<double> v = buf.host(ij.i, ij.j);
    buf.host(ij.i, ij.j) =
        std::complex<double>(-kx_ptr[ij.i] * v.imag(), kx_ptr[ij.i] * v.real());
  });
}

void SpectralGrid2D::apply_dy(Field<std::complex<double>>& buf) const {
  const double* ky_ptr = ky.data();
  Runtime::for_each_2d(Nx, Ny, [&buf, ky_ptr](Index2D ij) {
    const std::complex<double> v = buf.host(ij.i, ij.j);
    buf.host(ij.i, ij.j) =
        std::complex<double>(-ky_ptr[ij.j] * v.imag(), ky_ptr[ij.j] * v.real());
  });
}

}  // namespace alouette
