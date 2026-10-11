// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file HeffteBackend.h
 * \brief HeffteBackend.h — heFFTe-backed c2c FFT with an MPI pencil decomposition.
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
 *     x and y ranges;
 *   * `fft3d` is constructed with the SAME box for inbox and outbox, so the
 *     spectral buffer has the same shape and the same (low, high) extents as
 *     the real-space buffer -- no transpose is exposed to callers;
 *   * the local layout is axis-0-contiguous, i.e. the row stride is the LOCAL
 *     nx, not the global Nx;
 *   * the global index of a local entry (i, j, k) is
 *         g = inbox.low + (i, j, k)
 *     and its FFT frequency is signed_mode(g, N);
 *   * heFFTe's `scale::full` normalises by the GLOBAL Nx*Ny*Nz.
 *
 * Deliberately NOT used: `heffte::make_pencils(...)`. `is_pencils()` is
 * already true for these splits, so `make_pencils` short-circuits to a plain
 * reorder and returns exactly `split_world`'s boxes -- the call is dead weight
 * and its `make_procgrid` argument is inert. We call `split_world` directly.
 */
#pragma once

#include "alouette/fft/FftBackend.h"

// heFFTe is included here (not just in the .cxx) so that the
// `fft_t fft_;` member below is a complete type at every TU that
// instantiates this class. Without this, out-of-line member
// definitions in the .cxx fail with "fft_ was not declared".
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
 * to callers. The header block above records the measured details of that
 * decomposition, including why `heffte::make_pencils` is deliberately not used.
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
   * \return The cell count of the inbox, i.e. the size of the local complex
   *         buffer this rank fills and the number of doubles the inverse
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
   * \brief Forward (real -> spectral) transform: complex in / complex out.
   *
   * Collective over the communicator: every rank must call it.
   *
   * \param in  Contiguous real-space input of `size_inbox()` complex elements.
   * \param out Contiguous spectral output of `size_outbox()` complex elements.
   */
  void forward(const std::complex<double>* in,
               std::complex<double>* out) override;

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
  std::vector<std::complex<double>> real_scratch_;  // size inbox().count()
  std::vector<std::complex<double>> workspace_;     // size fft_.size_workspace()
};

/**
 * \brief Alias of HeffteBackendC2C.
 *
 * The M0/M1 name is kept so existing call sites and tests are unchanged.
 */
using HeffteBackend2DC2C = HeffteBackendC2C;

}  // namespace alouette
