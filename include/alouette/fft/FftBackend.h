// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file FftBackend.h
 * \brief FftBackend: abstract real-to-complex Fourier transform interface over
 *        a 3D box (full c2c spectrum or the Hermitian r2c half along x).
 * \author Tommaso Barani
 *
 * The interface is 3D; a 2D problem is Nz = 1 (a single plane), exactly as
 * heFFTe models it (`heffte::fft2d` is an alias of `heffte::fft3d`). The 2D
 * factories `make_heffte_backend_2d_c2c` and `make_heffte_backend_2d_r2c` are
 * kept and forward with Nz = 1.
 *
 * Two transform kinds exist behind the same box-based interface:
 *
 *   * C2C: the full complex spectrum, so the spectral box has the SAME shape
 *     as the real box (`outbox_low() == inbox_low()`,
 *     `size_outbox() == size_inbox()`). A real field is embedded as a complex
 *     one with zero imaginary part; the backend does that embedding internally
 *     (see forward()).
 *   * R2C: the Hermitian half spectrum along the fast axis x. The real input
 *     is `(Nx, Ny, Nz)` and the spectral output is `(Nx/2+1, Ny, Nz)` in
 *     GLOBAL index space: x is never split, so every rank owns the full
 *     outbox x-range and `outbox_low() == inbox_low()` still holds. The stored
 *     modes are `kx = 0 … floor(Nx/2)`; for even `Nx` the last one is the
 *     self-conjugate Nyquist column.
 *
 * The forward transform is UNNORMALISED and the inverse carries the full
 * 1/(Nx*Ny*Nz) normalisation of the REAL box, so the round trip is exact and
 * Parseval holds under that convention (pinned by fft.roundtrip and
 * fft.r2c_roundtrip).
 *
 * Parseval/spectral-L2 weights: for a c2c spectrum every mode is stored once
 * (weight 1 everywhere); for an r2c half spectrum the Hermitian pair
 * `U(-k) = conj(U(k))` is stored once, so a full-spectrum sum is the stored
 * sum with weight 1 on the self-conjugate set (`kx = 0`, and `kx = Nx/2` for
 * even `Nx`) and weight 2 on every other stored mode. Never double the Nyquist
 * column: it is stored and weighted once. `half_axis()` names which rule
 * applies.
 *
 * All methods take raw pointers because heFFTe (and FFTW) work with
 * contiguous buffers; callers pass `Field<T>::data()`. This header has no
 * backend dependency.
 */
#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <memory>

namespace alouette {

/**
 * \brief Which transform the backend implements.
 *
 * `C2C` is the full complex spectrum (real fields embedded with zero imaginary
 * part); `R2C` is the Hermitian half spectrum along the fast axis x.
 */
enum class FftKind { C2C, R2C };

/**
 * \brief Abstract real-input Fourier transform interface over a 3D box.
 *
 * The interface is 3D; a 2D problem is Nz = 1 (a single plane), exactly as
 * heFFTe models it (`heffte::fft2d` is an alias of `heffte::fft3d`). All
 * methods take raw pointers because heFFTe (and FFTW) work with contiguous
 * buffers; callers pass `Field<T>::data()`. This header has no backend
 * dependency.
 *
 * `forward` takes REAL data and writes complex spectral data; both backends
 * stage the input through a backend-owned scratch first (the c2c backend
 * embeds the reals as complex internally, the r2c backend copies the reals),
 * because heFFTe's FFTW r2c executor may overwrite its real input on shapes
 * with no reshape (pinned by `fft.r2c_input_preserved`). `inverse` takes
 * complex data and writes real data. For a c2c
 * backend the spectral box has the same shape as the real box; for an r2c
 * backend it is halved along x (`Nx/2+1` stored modes). The forward transform
 * is UNNORMALISED and the inverse carries the full 1/(Nx*Ny*Nz) normalisation
 * of the REAL box, so the round trip is exact and Parseval holds under that
 * convention. Sums over the spectrum must apply the Hermitian weights when
 * `half_axis() == 0` (weight 1 at `kx = 0` and `kx = Nx/2` for even `Nx`,
 * weight 2 elsewhere); see the file header.
 *
 * Both transforms are COLLECTIVE over the communicator the backend was built
 * with: every rank must call them, including a rank that owns no cells.
 */
class FftBackend {
 public:
  /// Polymorphic base: backends are deleted through this pointer.
  virtual ~FftBackend() = default;

  /**
   * \brief Which axis carries the Hermitian half spectrum.
   *
   * \return `-1` when the spectrum is the full c2c one (weight every stored
   *         mode by 1), `0` when it is the r2c half along x (weight 1 at
   *         `kx = 0` and at `kx = Nx/2` for even `Nx`, 2 elsewhere).
   */
  virtual int half_axis() const = 0;

  /**
   * \brief Low corner of the local box of the real-space input (this rank's
   *        owned cells), in GLOBAL index space.
   *
   * For a 2D problem the third component is 0.
   *
   * \return The (x, y, z) indices of this rank's first owned cell, expressed in
   *         the global grid rather than as a local offset.
   */
  virtual std::array<int, 3> inbox_low() const = 0;
  /**
   * \brief High corner of the local box of the real-space input (this rank's
   *        owned cells), in GLOBAL index space.
   * \return The (x, y, z) indices of this rank's last owned cell (the box is
   *         inclusive on both ends), in the global grid.
   */
  virtual std::array<int, 3> inbox_high() const = 0;
  /**
   * \brief Number of real-space cells this rank owns.
   * \return The cell count of `inbox`, i.e. how many elements the inverse
   *         transform reads and writes on this rank.
   */
  virtual int size_inbox() const = 0;

  /**
   * \brief Low corner of the local box of the spectral output (this rank's
   *        owned cells), in GLOBAL index space.
   *
   * For a c2c transform the spectral box has the same shape as the real box.
   * For an r2c transform it is the same box with x shortened to
   * `[0, floor(Nx/2)]`; because x is never split, this still equals
   * `inbox_low()` on every rank.
   *
   * \return The (x, y, z) indices of this rank's first owned spectral cell.
   */
  virtual std::array<int, 3> outbox_low() const = 0;
  /**
   * \brief High corner of the local box of the spectral output (this rank's
   *        owned cells), in GLOBAL index space.
   *
   * For a c2c transform the spectral box has the same shape as the real box.
   * For an r2c transform its x high index is `floor(Nx/2)`.
   *
   * \return The (x, y, z) indices of this rank's last owned spectral cell.
   */
  virtual std::array<int, 3> outbox_high() const = 0;
  /**
   * \brief Number of spectral cells this rank owns.
   *
   * For c2c this is `size_inbox()`; for r2c it is `(Nx/2+1)*Ny*Nz` in total
   * over all ranks (per rank, its own outbox count).
   *
   * \return The cell count of `outbox`, i.e. how many `std::complex<double>`
   *         elements the forward transform writes and the inverse reads on this
   *         rank.
   */
  virtual int size_outbox() const = 0;

  /**
   * \brief Forward (real -> spectral) transform, unnormalised.
   *
   * `in` is a REAL buffer of `size_inbox()` doubles, read-only: backends stage
   * it internally and never modify it (heFFTe's r2c forward can clobber its
   * input on line grids; `fft.r2c_input_preserved` pins the contract). The
   * transform is unnormalised: the inverse applies
   * the 1/N factor, so forward followed by inverse returns the input exactly.
   *
   * Collective over the communicator: every rank must call it.
   *
   * \param in  Contiguous real-space input of `size_inbox()` doubles.
   * \param out Contiguous spectral output of `size_outbox()` complex elements.
   */
  virtual void forward(const double* in, std::complex<double>* out) = 0;
  /**
   * \brief Inverse (spectral -> real) transform, with the 1/N factor applied.
   *
   * The normalisation is the GLOBAL `Nx*Ny*Nz` (the REAL box), not this
   * rank's cell count and not the half-spectrum count, which is what makes
   * the round trip and Parseval hold for a distributed field. For a c2c input
   * only the real part is kept (the spectrum of a real field is Hermitian);
   * for an r2c input the stored half is expanded by heFFTe's c2r.
   *
   * \param in  Contiguous spectral input of `size_outbox()` complex elements.
   * \param out Contiguous real-space output of `size_inbox()` `double`
   *            elements.
   */
  virtual void inverse(const std::complex<double>* in, double* out) = 0;
};

/**
 * \brief HeFFTe-backed c2c Fourier transform factory over a 3D box,
 *        distributed with an MPI pencil decomposition.
 * \param Nx       Global extent along axis 0 (the fast/contiguous axis).
 * \param Ny       Global extent along axis 1.
 * \param Nz       Global extent along axis 2; pass 1 for a 2D problem.
 * \param mpi_comm Communicator to decompose over, as an opaque `void*`
 *                 (`Runtime::mpi_comm()`); reinterpreted to `MPI_Comm` inside
 *                 the implementation so that `mpi.h` stays out of the public
 *                 headers.
 * \return A backend owning the plan for this rank's pencil. Its `half_axis()`
 *         is -1 and its spectral box has the real box's shape.
 * \throws std::invalid_argument If the communicator has more ranks than the
 *         decomposition can span, or if an extent is not positive. heFFTe
 *         reshapes to whole 1-D lines before each of the three transforms, so
 *         the rank ceiling is `min(Ny*Nz, Nx*Nz, Nx*Ny)` (measured: a larger np
 *         throws inside heFFTe's plan builder).
 */
std::unique_ptr<FftBackend> make_heffte_backend_c2c(int Nx, int Ny, int Nz,
                                                     void* mpi_comm);

/**
 * \brief 2D convenience wrapper around make_heffte_backend_c2c (Nz = 1).
 * \param Nx       Global extent along axis 0 (the fast/contiguous axis).
 * \param Ny       Global extent along axis 1.
 * \param mpi_comm Communicator to decompose over, as an opaque `void*`.
 * \return A backend owning the plan for this rank's pencil.
 * \throws std::invalid_argument Same ceiling as the 3D factory, which for
 *         Nz = 1 collapses to `min(Nx, Ny)`: a single plane offers only `Ny`
 *         lines, so no layout beats the y-split.
 */
std::unique_ptr<FftBackend> make_heffte_backend_2d_c2c(int Nx, int Ny,
                                                        void* mpi_comm);

/**
 * \brief HeFFTe-backed r2c Fourier transform factory over a 3D box.
 *
 * The transform is real-to-complex along x only (`r2c_direction = 0`, the
 * contiguous axis). The spectral outbox is halved along x to `Nx/2+1` stored
 * modes; x is NEVER split between ranks, so every rank owns the full x line
 * and `outbox_low() == inbox_low()`.
 *
 * \param Nx       Global extent along axis 0 (the fast/contiguous axis).
 * \param Ny       Global extent along axis 1.
 * \param Nz       Global extent along axis 2; pass 1 for a 2D problem.
 * \param mpi_comm Communicator to decompose over, as an opaque `void*`
 *                 (`Runtime::mpi_comm()`).
 * \return A backend owning the plan for this rank's pencil. Its `half_axis()`
 *         is 0 and `forward()`/`inverse()` take real and complex buffers
 *         respectively.
 * \throws std::invalid_argument If an extent is not positive, if the rank
 *         count exceeds the r2c line-count ceiling
 *         `min(Ny*Nz, (Nx/2+1)*Nz, (Nx/2+1)*Ny)`, if the decomposition would
 *         leave any rank with an empty real or spectral box, or if the
 *         process grid would split x (it never does by construction; the
 *         check is structural).
 */
std::unique_ptr<FftBackend> make_heffte_backend_r2c(int Nx, int Ny, int Nz,
                                                     void* mpi_comm);

/**
 * \brief 2D convenience wrapper around make_heffte_backend_r2c (Nz = 1).
 * \param Nx       Global extent along axis 0 (the fast/contiguous axis).
 * \param Ny       Global extent along axis 1.
 * \param mpi_comm Communicator to decompose over, as an opaque `void*`.
 * \return A backend owning the plan for this rank's pencil.
 * \throws std::invalid_argument Same ceiling as the 3D factory, which for
 *         Nz = 1 collapses to `min(Ny, Nx/2+1)`.
 */
std::unique_ptr<FftBackend> make_heffte_backend_2d_r2c(int Nx, int Ny,
                                                        void* mpi_comm);

/**
 * \brief Build the backend for a transform kind.
 * \param kind     `FftKind::C2C` (full spectrum) or `FftKind::R2C` (half
 *                 spectrum along x).
 * \param Nx       Global extent along axis 0 (the fast/contiguous axis).
 * \param Ny       Global extent along axis 1.
 * \param Nz       Global extent along axis 2; pass 1 for a 2D problem.
 * \param mpi_comm Communicator to decompose over, as an opaque `void*`.
 * \return The backend for `kind`, with the same shape/ceiling rules as the
 *         matching dedicated factory.
 * \throws std::invalid_argument As the matching dedicated factory, plus an
 *         invalid `kind` value.
 */
std::unique_ptr<FftBackend> make_heffte_backend(FftKind kind, int Nx, int Ny,
                                                int Nz, void* mpi_comm);

}  // namespace alouette
