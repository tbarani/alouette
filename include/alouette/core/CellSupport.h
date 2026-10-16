// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CellSupport.h
 * \brief The physics-free plumbing shared by the cell solvers (the M4
 *        scalar ThermalCell and the M5 tensor MechanicsCell).
 * \author Tommaso Barani
 *
 * The two drivers deliberately mirror each other (M4's D1: siblings that
 * never import each other), and their shared skeleton -- the real/complex
 * transform embedding, the applied-mean mode injection, the global
 * reductions, the unit-load validation -- was first duplicated, then
 * extracted HERE by user direction (2026-10-16), the same day the tensor
 * driver was started. This is the Anderson precedent applied one level
 * up: a physics-free piece that proved shared moves into `core/`.
 *
 * THE BIT-IDENTITY CONTRACT (load-bearing): `thermal/` is closed and
 * pinned; the refactor that introduced these helpers replaced the inline
 * patterns in `src/thermal/ThermalCell.cxx` with calls to them, and every
 * m4 gold sample had to reproduce to the printed digit afterwards
 * (`/tmp/opencode/m4_before.txt` was the pre-refactor baseline). The
 * helpers therefore reproduce the original operations EXACTLY: the serial
 * accumulation order (k, then j, then i), one MPI_Allreduce per quantity,
 * the same comparisons. Do not "optimize" the loops here without re-running
 * the m4 gates and diffing the printed values.
 *
 * The communicator is the house's opaque `void*` (the sanctioned
 * MPI_Comm boundary: `mpi.h` stays out of public headers), so this
 * header keeps `core/` free of FFT types too -- the one datum the mean
 * injection needs from the backend is its inbox low corner, passed as a
 * plain array by the caller. House rule 8 applies throughout: every
 * reduction is global (`MPI_Allreduce`), never per-rank; the local sums
 * are plain serial loops, never accumulations inside a Kokkos parallel
 * loop.
 */
#pragma once

#include "alouette/core/Field.h"

#include <array>
#include <complex>
#include <string>
#include <utility>
#include <vector>

namespace alouette {
namespace core {
namespace cell {

/**
 * \brief Embed a real slab field into complex storage (real part, zero
 *        imaginary part).
 *
 * The first half of the house transform pair: the driver then calls
 * `fft->forward(scratch.data(), dst.data())` itself -- the backend stays
 * at the call site, keeping this header FFT-free.
 *
 * \param src The real field (read-only).
 * \param dst OUT: the complex field, same extents (overwritten).
 * \throws std::invalid_argument On an extent mismatch.
 */
void embed_real(const Field<double>& src,
                Field<std::complex<double>>& dst);

/**
 * \brief Pin the applied-mean mode: the unique rank whose box starts at
 *        the global origin sets the DC mode of each component to
 *        `ntot * means[a]`.
 *
 * Under the house c2c pair (unnormalised forward, global 1/N inverse --
 * pinned by `fft.roundtrip`) the DC value of the real field is
 * `hat(0)/ntot`, so this is exactly `<eps> = E` (the `m4.mean_gradient`
 * and `m5.mean_strain` gates). MUST be called AFTER the Green operator
 * application: the operator zeroes k = 0 first, and that ordering is what
 * makes the mean exact.
 *
 * \param low   The backend's inbox low corner (only the rank owning
 *              global mode (0,0,0) acts).
 * \param hat   The per-component spectral fields (overwritten at mode 0).
 * \param means The applied mean per component (component count `n`).
 * \param n     The number of components.
 * \param ntot  The global cell count `Nx*Ny*Nz`, as a double.
 */
void inject_mean_mode(const std::array<int, 3>& low,
                      std::vector<Field<std::complex<double>>>& hat,
                      const double* means, int n, double ntot);

/**
 * \brief The global mean of a real slab field.
 *
 * A plain serial loop over the local slab followed by one `MPI_Allreduce`
 * (house rule 8: never a per-rank mean).
 *
 * \param f        The field (read-only).
 * \param mpi_comm The communicator (opaque void*).
 * \param ntot     The global cell count, as a double.
 * \return `<f>` over the whole grid.
 */
double global_mean(const Field<double>& f, void* mpi_comm, double ntot);

/**
 * \brief The global mean of the pointwise product of two real slab
 *        fields: `<a * b>`.
 *
 * The same discipline as global_mean(); the accumulation order (k, then
 * j, then i) is the original ThermalCell order and is part of the
 * bit-identity contract.
 *
 * \param a        The first field (read-only).
 * \param b        The second field (same extents).
 * \param mpi_comm The communicator (opaque void*).
 * \param ntot     The global cell count, as a double.
 * \return `<a * b>` over the whole grid.
 * \throws std::invalid_argument On an extent mismatch.
 */
double global_mean_product(const Field<double>& a, const Field<double>& b,
                           void* mpi_comm, double ntot);

/**
 * \brief The global (min, max) of a real slab field.
 *
 * Used by the reference-medium midpoint defaults (M4's lambda0, M5's
 * lambda0/mu0 -- Willot's measured direct-scheme optimum). Both extents
 * are global reductions: a rank-local midpoint would differ from rank to
 * rank and the operator would not be one operator anymore.
 *
 * \param f        The field (read-only).
 * \param mpi_comm The communicator (opaque void*).
 * \return {min, max} over the whole grid.
 */
std::array<double, 2> global_minmax(const Field<double>& f, void* mpi_comm);

/**
 * \brief Validate a unit load and return its component index.
 *
 * v1 cell semantics: exactly one component equal to 1.0, every other
 * component exactly 0.0. Both drivers apply unit loads only (the gates
 * pin unit columns; a general load needs the apparent moduli, which is
 * not what the gates pin).
 *
 * \param E    The load components.
 * \param n    The component count.
 * \param what The calling context, for the refusal message.
 * \return The index of the unique 1.0 component.
 * \throws std::invalid_argument If E is not a unit load.
 */
int unit_load_index(const double* E, int n, const std::string& what);

}  // namespace cell
}  // namespace core
}  // namespace alouette
