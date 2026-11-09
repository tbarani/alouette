// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file HeffteBackend.h
 * \brief HeffteBackend.h: heFFTe-backed FFT backends (full c2c and the
 *        Hermitian r2c half along x) with an MPI pencil decomposition.
 * \author Tommaso Barani
 *
 * M0 owned the FULL GLOBAL world box on every MPI rank. That is a replicated
 * transform: numerically correct at any np (which is why the M1 suite passes
 * unchanged at np>1) but every rank holds the whole grid, so it scales
 * nothing and silently assumes all ranks agree. M2 replaced it with a genuine
 * pencil decomposition.
 *
 * Decomposition (verified experimentally):
 *   * 2D (Nz == 1): the world is split along y into `np` pencils, each
 *     spanning the full x range;
 *   * 3D: the world is split along z into `np` pencils, each spanning the full
 *     x and y ranges (falling back to a y+z two-axis grid when z is too short);
 *   * x is NEVER split, for either transform kind. That invariant is what lets
 *     the r2c outbox be `[0, Nx/2]` on every rank, so `outbox_low()` equals
 *     `inbox_low()` and `SpectralGrid`'s existing `ox0/oy0/oz0` stay valid as
 *     spectral origins;
 *   * for c2c (`HeffteBackendC2C`) the outbox is the same box as the inbox, so
 *     the spectral buffer has the same shape and the same (low, high) extents
 *     as the real-space buffer;
 *   * for r2c (`HeffteBackendR2C`) the outbox is `world.r2c(0)` split with the
 *     same process grid, i.e. the real pencil's y/z range with the full x range
 *     `[0, Nx/2]`; the transform is real-in/complex-out along x;
 *   * the local layout is axis-0-contiguous, i.e. the row stride is the LOCAL
 *     nx, not the global Nx;
 *   * the global index of a local entry (i, j, k) is
 *         g = inbox.low + (i, j, k)
 *     and its FFT frequency is signed_mode(g, N);
 *   * heFFTe's `scale::full` normalises by the GLOBAL Nx*Ny*Nz of the REAL box
 *     (the half-spectrum count is NOT used), so the round trip and Parseval
 *     convention is unchanged between the two kinds.
 *
 * Deliberately NOT used: `heffte::make_pencils(...)`. `is_pencils()` is
 * already true for these splits, so `make_pencils` short-circuits to a plain
 * reorder and returns exactly `split_world`'s boxes -- the call is dead weight
 * and its `make_procgrid` argument is inert. We call `split_world` directly.
 */
#pragma once

#include "alouette/fft/FftBackend.h"

// heFFTe is included here (not just in the .cxx) so that the plan members
// below are complete types at every TU that instantiates these classes.
// Without this, out-of-line member definitions in the .cxx fail with
// "fft_ was not declared".
#include <heffte.h>

#include <array>
#include <complex>
#include <cstddef>
#include <memory>
#include <vector>

namespace alouette {

/**
 * \brief The heFFTe backend tag used by this build.
 *
 * Prefer the FFTW backend (it is what the spack env is built with); fall back
 * to whatever heFFTe considers the default CPU backend.
 */
#if defined(Heffte_ENABLE_FFTW)
using heffte_backend_t = heffte::backend::fftw;
#else
using heffte_backend_t = heffte::backend::default_backend<heffte::tag::cpu>::type;
#endif

/**
 * \brief Concrete heFFTe-backed c2c FFT distributed over an MPI communicator.
 *
 * The class is in the public namespace so it can be tested directly, but
 * production code goes through the make_heffte_backend_c2c factory.
 *
 * The global box is distributed with a pencil decomposition: y is split for a
 * 2D problem, z for a 3D one, and the transform is constructed with the SAME
 * box for inbox and outbox, so the spectral buffer has the same shape and the
 * same (low, high) extents as the real-space buffer -- no transpose is exposed
 * to callers. `forward()` takes a real buffer and embeds it into an internal
 * complex scratch with zero imaginary part before calling heFFTe. The header
 * block above records the measured details of that decomposition, including
 * why `heffte::make_pencils` is deliberately not used.
 */
class HeffteBackendC2C final : public FftBackend {
 public:
  /// The concrete heFFTe plan type this class owns.
  using fft_t = heffte::fft3d<heffte_backend_t>;

  /**
   * \brief Build the pencil decomposition of a global (Nx, Ny, Nz) grid over
   *        `mpi_comm`.
   *
   * \param Nx       Global extent along axis 0 (the fast/contiguous axis).
   * \param Ny       Global extent along axis 1.
   * \param Nz       Global extent along axis 2; pass 1 for a 2D problem.
   * \param mpi_comm Communicator to decompose over, as an opaque `void*`
   *                 (`Runtime::mpi_comm()`).
   * \throws std::invalid_argument If the communicator has more ranks than the
   *         decomposition can span, or if an extent is not positive (see the
   *         ctor notes in the .cxx).
   */
  HeffteBackendC2C(int Nx, int Ny, int Nz, void* mpi_comm);

  /**
   * \brief This backend always carries the full spectrum.
   * \return -1 (no Hermitian half axis).
   */
  int half_axis() const override;

  /**
   * \brief Low corner of this rank's real-space inbox, in GLOBAL index space.
   *
   * The global index of a local entry (i, j, k) is `inbox.low + (i, j, k)`.
   *
   * \return The (x, y, z) indices of this rank's first owned cell; 0 in the
   *         third component for a 2D problem.
   */
  std::array<int, 3> inbox_low() const override;
  /**
   * \brief High corner of this rank's real-space inbox, in GLOBAL index space.
   * \return The (x, y, z) indices of this rank's last owned cell (the box is
   *         inclusive on both ends).
   */
  std::array<int, 3> inbox_high() const override;
  /**
   * \brief Number of real-space cells this rank owns.
   * \return The cell count of the inbox, i.e. the number of doubles the inverse
   *         transform produces.
   */
  int size_inbox() const override;

  /**
   * \brief Low corner of this rank's spectral outbox, in GLOBAL index space.
   *
   * For a c2c transform the spectral box has the same shape as the real box,
   * so this equals `inbox_low()`.
   *
   * \return The (x, y, z) indices of this rank's first owned spectral cell.
   */
  std::array<int, 3> outbox_low() const override;
  /**
   * \brief High corner of this rank's spectral outbox, in GLOBAL index space.
   *
   * For a c2c transform the spectral box has the same shape as the real box.
   *
   * \return The (x, y, z) indices of this rank's last owned spectral cell.
   */
  std::array<int, 3> outbox_high() const override;
  /**
   * \brief Number of spectral cells this rank owns.
   * \return The cell count of the outbox, identical to `size_inbox()` for this
   *         backend.
   */
  int size_outbox() const override;

  /**
   * \brief Forward (real -> spectral) transform: real in / complex out.
   *
   * The reals are copied into an internal complex scratch with zero imaginary
   * part, then transformed; the caller's buffer is not modified. Collective
   * over the communicator: every rank must call it.
   *
   * \param in  Contiguous real-space input of `size_inbox()` doubles.
   * \param out Contiguous spectral output of `size_outbox()` complex elements.
   */
  void forward(const double* in, std::complex<double>* out) override;

  /**
   * \brief Inverse (spectral -> real) transform, complex in / real out.
   *
   * heFFTe's `scale::full` applies the GLOBAL 1/(Nx*Ny*Nz) normalisation
   * internally; we copy the real parts into the output buffer. Only the real
   * part is kept, so the real-space buffer is `double`.
   *
   * \param in  Contiguous spectral input of `size_outbox()` complex elements.
   * \param out Contiguous real-space output of `size_inbox()` doubles.
   */
  void inverse(const std::complex<double>* in, double* out) override;

 private:
  int Nx_{0};  // global extents
  int Ny_{0};
  int Nz_{1};
  fft_t fft_;
  // Forward staging: the real input embedded as complex with zero imaginary
  // part. Size inbox().count().
  std::vector<std::complex<double>> forward_scratch_;
  // Inverse output staging: heFFTe's backward writes complex, we keep the real
  // parts. Size inbox().count().
  std::vector<std::complex<double>> real_scratch_;
  std::vector<std::complex<double>> workspace_;  // size fft_.size_workspace()
};

/**
 * \brief Alias of HeffteBackendC2C.
 *
 * The M0/M1 name is kept so existing call sites and tests are unchanged.
 */
using HeffteBackend2DC2C = HeffteBackendC2C;

/**
 * \brief Concrete heFFTe-backed r2c FFT: the Hermitian half spectrum along x.
 *
 * Owns a `heffte::fft3d_r2c` plan with `r2c_direction = 0`. The real inbox is
 * this rank's pencil of the full box; the spectral outbox is the same pencil's
 * y/z range with the full x range `[0, Nx/2]`, built by splitting
 * `world.r2c(0)` with the same process grid. That is valid precisely because
 * the process grid never splits x (the constructor refuses otherwise), which
 * also makes `outbox_low() == inbox_low()` on every rank.
 *
 * `forward()` takes real data and writes the stored half spectrum, and it does
 * NOT modify the caller's real input: the reals are first copied into an
 * internal scratch, because heFFTe's FFTW r2c plan may overwrite the real input
 * it is handed (see forward()'s documentation). `inverse()` expands the half
 * spectrum and writes real data. Both are collective and carry no extra
 * normalisation: forward is unnormalised and backward applies 1/(Nx*Ny*Nz) of
 * the real box (heFFTe `scale::full`).
 */
class HeffteBackendR2C final : public FftBackend {
 public:
  /// The concrete heFFTe real-to-complex plan type this class owns.
  using r2c_fft_t = heffte::fft3d_r2c<heffte_backend_t>;

  /**
   * \brief Build the pencil decomposition and the r2c plan over `mpi_comm`.
   *
   * \param Nx       Global extent along axis 0 (the fast/contiguous axis).
   * \param Ny       Global extent along axis 1.
   * \param Nz       Global extent along axis 2; pass 1 for a 2D problem.
   * \param mpi_comm Communicator to decompose over, as an opaque `void*`
   *                 (`Runtime::mpi_comm()`).
   * \throws std::invalid_argument If an extent is not positive, if the rank
   *         count exceeds `min(Ny*Nz, (Nx/2+1)*Nz, (Nx/2+1)*Ny)`, if a real or
   *         spectral box would be empty, or if the process grid would split x
   *         (structural; it never does by construction).
   */
  HeffteBackendR2C(int Nx, int Ny, int Nz, void* mpi_comm);

  /**
   * \brief The Hermitian half spectrum lives along x.
   * \return 0.
   */
  int half_axis() const override;

  /**
   * \brief Low corner of this rank's real-space inbox, in GLOBAL index space.
   * \return The (x, y, z) indices of this rank's first owned cell.
   */
  std::array<int, 3> inbox_low() const override;
  /**
   * \brief High corner of this rank's real-space inbox, in GLOBAL index space.
   * \return The (x, y, z) indices of this rank's last owned cell.
   */
  std::array<int, 3> inbox_high() const override;
  /**
   * \brief Number of real-space cells this rank owns.
   * \return The cell count of the real inbox.
   */
  int size_inbox() const override;

  /**
   * \brief Low corner of this rank's half-spectrum outbox, in GLOBAL index
   *        space.
   *
   * x is never split, so the x component is 0 and this coincides with
   * `inbox_low()` on every rank.
   *
   * \return The (x, y, z) indices of this rank's first stored spectral cell.
   */
  std::array<int, 3> outbox_low() const override;
  /**
   * \brief High corner of this rank's half-spectrum outbox, in GLOBAL index
   *        space.
   *
   * The x component is `floor(Nx/2)`, the last stored mode.
   *
   * \return The (x, y, z) indices of this rank's last stored spectral cell.
   */
  std::array<int, 3> outbox_high() const override;
  /**
   * \brief Number of stored half-spectrum cells this rank owns.
   * \return The cell count of the r2c outbox.
   */
  int size_outbox() const override;

  /**
   * \brief Forward (real -> half spectrum) transform, unnormalised.
   *
   * The caller's real input is READ-ONLY and is never modified: the reals are
   * copied into an internal scratch first, and heFFTe is handed that scratch.
   *
   * WHY (measured 2026-11-09). heFFTe's FFTW r2c executor writes into the real
   * input buffer it is given whenever heFFTe performs no reshape stage of its
   * own. That is exactly the single-pencil line case (`np == 1`,
   * `Ny == Nz == 1`): a 2048x1x1 plan rewrote all 2048 input elements on every
   * forward call while the transform itself stayed exact (round trip against
   * the ORIGINAL input 1.1e-15). With `Ny > 1` heFFTe reshapes through its own
   * workspace and the input survives, which is why the line grid is the
   * regression shape. The c2c backend (`HeffteBackendC2C::forward`) has never
   * had the problem: it embeds the reals into a complex scratch anyway, so
   * FFTW only ever sees that scratch. This backend used to forward `in`
   * straight to FFTW, violating the `FftBackend::forward` contract; that is
   * what made a solver reading live state after a forward (the fission-gas
   * interface gate, an exactly stationary two-kink profile on a 2048x1x1 line)
   * diverge. The invariant is pinned by `fft.r2c_input_preserved`.
   *
   * `inverse()` needs no such staging: measured, backward never writes its
   * complex input.
   *
   * Collective over the communicator: every rank must call it.
   *
   * \param in  Contiguous real-space input of `size_inbox()` doubles. Not
   *            modified.
   * \param out Contiguous spectral output of `size_outbox()` complex elements.
   */
  void forward(const double* in, std::complex<double>* out) override;

  /**
   * \brief Inverse (half spectrum -> real) transform, with 1/N applied.
   *
   * heFFTe's `scale::full` applies the GLOBAL 1/(Nx*Ny*Nz) normalisation of the
   * REAL box and writes the doubles directly; no real scratch is needed.
   *
   * \param in  Contiguous spectral input of `size_outbox()` complex elements.
   * \param out Contiguous real-space output of `size_inbox()` doubles.
   */
  void inverse(const std::complex<double>* in, double* out) override;

 private:
  int Nx_{0};  // global extents
  int Ny_{0};
  int Nz_{1};
  r2c_fft_t fft_;
  // Forward staging: the real input, copied here so heFFTe/FFTW never sees (or
  // rewrites) the caller's array. Size inbox().count(). See forward().
  std::vector<double> real_in_scratch_;
  std::vector<std::complex<double>> workspace_;  // size fft_.size_workspace()
};

}  // namespace alouette
