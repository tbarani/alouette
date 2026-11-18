// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryConduction.cxx
 * \brief BoundaryConduction: the mixed-boundary finite-volume operator, the
 *        lift and boundary right-hand side, and the transform-preconditioned CG.
 * \author Tommaso Barani
 */
#include "alouette/thermal/BoundaryConduction.h"

#include "alouette/core/Collective.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <mpi.h>

namespace alouette {
namespace thermal {
namespace {

/// Face indices accepted by `boundary_heat_out`, named rather than inlined
/// (house rule 6): a caller writing `1` for "the hot end" is a bug waiting to
/// be a silent one.
constexpr int kFaceBottom = 0;
constexpr int kFaceTop = 1;
constexpr int kFaceLeft = 2;
constexpr int kFaceRight = 3;
constexpr int kFaceCount = 4;

/// The harmonic-mean face conductance of two positive cell coefficients.
/**
 * The factor-2 form is the algebraic statement that this bond IS the series of
 * the two half-cell resistances: `1/(h/2k_c + h/2k_n) = 2 k_c k_n/(k_c + k_n)`,
 * at the cell-centre distance `h`. It is the same rule M4 derives for the
 * voxel-aligned laminate, and it is why the laminate check is exact rather than
 * second order.
 *
 * \param kc Coefficient of one cell (> 0, validated).
 * \param kn Coefficient of the neighbour (> 0, validated). BOTH arguments are
 *           CONDUCTIVITIES: see `KappaRow` for the type-level guard, because a
 *           temperature passed here by mistake is not a typo, it is a nonlinear
 *           operator.
 * \return The bond conductance.
 */
double harmonic_face(double kc, double kn) { return 2.0 * kc * kn / (kc + kn); }

/// A one-row window of the CONDUCTIVITY field: the neighbour cell's `k`. Its only
/// purpose is to be a DIFFERENT TYPE from `ValueRow`. The defect it prevents was
/// real and cost hours: `harmonic_face(kc, neighbour_temperature_row[i])`
/// compiles, runs, produces a smooth plausible field, and quietly makes the
/// operator nonlinear in the iterate -- asymmetric, `p.Ap < 0`, CG invalid. The
/// halo must therefore be exchanged for `k` as well as for the iterate.
struct KappaRow {
  const double* p;
  double operator[](std::size_t i) const { return p[i]; }
};

/// A one-row window of the ITERATE: the neighbour cell's temperature. See
/// `KappaRow` for why the two are not one type.
struct ValueRow {
  const double* p;
  double operator[](std::size_t i) const { return p[i]; }
};

}  // namespace

BoundaryConduction::BoundaryConduction(core::BoundaryGrid grid,
                                       BoundaryData faces)
    : grid_(grid),
      faces_(faces),
      // Field has no default constructor, so the three slabs are built here at
      // the local-slab shape. The two that the caller supplies are wrapped in
      // has_k_/has_source_ flags rather than left "empty": an empty Field would
      // be a second, silent notion of unset competing with the shape.
      k_("k", grid.nx(), grid.local_ny()),
      source_("S", grid.nx(), grid.local_ny()),
      temperature_("T", grid.nx(), grid.local_ny()) {
  const bool x_dirichlet = (faces_.x_faces == FaceKind::Dirichlet);
  const bool y_dirichlet = (faces_.y_faces == FaceKind::Dirichlet);

  if (x_dirichlet && y_dirichlet) {
    throw std::invalid_argument(
        "BoundaryConduction: Dirichlet data on BOTH axes is refused in v1. The "
        "lift that carries the inhomogeneous data is one-dimensional "
        "(ell = T_bottom + (T_top - T_bottom) (y - y_origin)/Ly); a box with "
        "prescribed temperatures on all four faces needs a bilinear lift and "
        "its own derivation, not a casual second term.");
  }
  if (!x_dirichlet && !y_dirichlet) {
    throw std::invalid_argument(
        "BoundaryConduction: an all-insulated box is singular. -div(k grad T) "
        "= S with k grad T . n = 0 everywhere needs the compatibility condition "
        "int S = 0 AND a gauge to fix the constant mode; inventing either "
        "silently would change the answer by an arbitrary constant, so this API "
        "refuses the configuration instead of exposing a pure-Neumann Poisson "
        "solve by accident.");
  }
  // An insulated axis has no prescribed temperature. A non-zero value there is
  // certainly a mistake, and quietly dropping a boundary condition is worse
  // than refusing it: the answer stays plausible. Zero is the harmless default.
  if (!x_dirichlet && (faces_.left != 0.0 || faces_.right != 0.0)) {
    throw std::invalid_argument(
        "BoundaryConduction: temperatures prescribed on INSULATED x faces "
        "(left = " +
        std::to_string(faces_.left) + ", right = " + std::to_string(faces_.right) +
        "). An insulated face carries zero flux and no temperature value.");
  }
  if (!y_dirichlet && (faces_.bottom != 0.0 || faces_.top != 0.0)) {
    throw std::invalid_argument(
        "BoundaryConduction: temperatures prescribed on INSULATED y faces "
        "(bottom = " +
        std::to_string(faces_.bottom) + ", top = " + std::to_string(faces_.top) +
        "). An insulated face carries zero flux and no temperature value.");
  }
  for (const double v : {faces_.left, faces_.right, faces_.bottom, faces_.top}) {
    if (!std::isfinite(v)) {
      throw std::invalid_argument(
          "BoundaryConduction: a prescribed face temperature is not finite");
    }
  }

  // The basis of an axis is set by its OWN face kind: both faces insulated is
  // the cosine family (its mode 0 is the constant), both Dirichlet is the sine
  // family (which starts at mode 1, so the mixed problem has no zero mode and
  // the preconditioner is invertible without a gauge).
  const fft::RealBasis bx = x_dirichlet ? fft::RealBasis::SineII
                                        : fft::RealBasis::CosineII;
  const fft::RealBasis by = y_dirichlet ? fft::RealBasis::SineII
                                        : fft::RealBasis::CosineII;
  unit_transform_ = std::make_unique<fft::DistributedRealTransform>(grid_, bx, by);

  // Zero-fill: `Field` does not promise initialisation, and although every read
  // of the published temperature is behind `has_solution_`, an indeterminate
  // buffer in a debugger or a future code path is not worth the argument.
  for (std::size_t c = 0; c < temperature_.size(); ++c) {
    temperature_.host_data()[c] = 0.0;
  }
}

void BoundaryConduction::set_conductivity(const Field<double>& k) {
  // Extent first, against this rank's LOCAL shape (uneven slabs are allowed).
  const auto shape = k.shape3();
  const auto want = temperature_.shape3();
  bool local_ok = (shape == want);
  std::string why;
  if (!local_ok) {
    why = "conductivity has extents (" + std::to_string(shape[0]) + ", " +
          std::to_string(shape[1]) + ", " + std::to_string(shape[2]) +
          "), expected (" + std::to_string(want[0]) + ", " +
          std::to_string(want[1]) + ", 1) on this rank's slab";
  } else {
    const std::size_t n = k.size();
    const double* v = k.host_data();
    for (std::size_t c = 0; c < n; ++c) {
      if (!std::isfinite(v[c]) || v[c] <= 0.0) {
        local_ok = false;
        why = "thermal conductivity must be positive and finite at every cell "
              "(a zero or negative k makes the operator singular and the "
              "harmonic face rule divides by the sum); first offender at flat "
              "index " +
              std::to_string(c) + " = " + std::to_string(v[c]);
        break;
      }
    }
  }
  // The verdict is rank-local by construction (this rank can see only its own
  // slab), so it goes through the house reduction: one rank throwing while its
  // peers reach the next Allreduce is the measured F07 hang, not a crash.
  const std::string refusal =
      core::collective_failure(local_ok, why, grid_.communicator());
  if (!refusal.empty()) {
    throw std::invalid_argument("BoundaryConduction::set_conductivity: " + refusal);
  }
  k_ = k;
  has_k_ = true;
  k_padded_valid_ = false;
}

void BoundaryConduction::set_source(const Field<double>& s) {
  const auto shape = s.shape3();
  const auto want = temperature_.shape3();
  bool local_ok = (shape == want);
  std::string why;
  if (!local_ok) {
    why = "source has extents (" + std::to_string(shape[0]) + ", " +
          std::to_string(shape[1]) + ", " + std::to_string(shape[2]) +
          "), expected (" + std::to_string(want[0]) + ", " +
          std::to_string(want[1]) + ", 1) on this rank's slab";
  } else {
    const std::size_t n = s.size();
    const double* v = s.host_data();
    for (std::size_t c = 0; c < n; ++c) {
      if (!std::isfinite(v[c])) {
        local_ok = false;
        why = "the heat source must be finite at every cell; first offender at "
              "flat index " +
              std::to_string(c) + " = " + std::to_string(v[c]);
        break;
      }
    }
  }
  const std::string refusal =
      core::collective_failure(local_ok, why, grid_.communicator());
  if (!refusal.empty()) {
    throw std::invalid_argument("BoundaryConduction::set_source: " + refusal);
  }
  source_ = s;
  has_source_ = true;
}

void BoundaryConduction::pad_y_slab(const double* slab,
                                    std::vector<double>& padded) const {
  // `padded` holds local_ny + 2 rows: row 0 is the halo BELOW the slab, rows
  // 1..local_ny the slab, row local_ny+1 the halo ABOVE. Neighbours come from
  // the LAYOUT, and the physical ends are MPI_PROC_NULL: that is the difference
  // between a boundary row and a periodic wrap, and it is the negative control
  // step 4 asks for. At size == 1 both neighbours are PROC_NULL and the exchange
  // is a no-op, which is why the serial path needs no separate code.
  const int local_ny = grid_.local_ny();
  const int nx = grid_.nx();
  const std::size_t row = static_cast<std::size_t>(nx);
  padded.assign(row * static_cast<std::size_t>(local_ny + 2), 0.0);
  std::copy(slab, slab + row * static_cast<std::size_t>(local_ny),
            padded.begin() + static_cast<std::ptrdiff_t>(row));
  if (local_ny < 1 || nx < 1) return;
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(grid_.communicator());
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  const int below = (rank == 0) ? MPI_PROC_NULL : rank - 1;
  const int above = (rank == grid_.size() - 1) ? MPI_PROC_NULL : rank + 1;

  // A directed shift, not the naive same-neighbour Sendrecv pairing that is a
  // circular wait (measured, in M4's halo code): send DOWN and receive from
  // ABOVE in one call, send UP and receive from BELOW in the other.
  MPI_Sendrecv(&padded[row], nx,
               MPI_DOUBLE, below, 0, &padded[row * static_cast<std::size_t>(local_ny + 1)],
               nx, MPI_DOUBLE, above, 0, comm, MPI_STATUS_IGNORE);
  MPI_Sendrecv(&padded[row * static_cast<std::size_t>(local_ny)], nx, MPI_DOUBLE, above, 0, &padded[0], nx, MPI_DOUBLE,
               below, 0, comm, MPI_STATUS_IGNORE);
}

void BoundaryConduction::apply_operator(const Field<double>& u,
                                        Field<double>& out) const {
  const auto shape = u.shape3();
  const auto want = temperature_.shape3();
  const std::string refusal = core::collective_failure(
      shape == want && out.shape3() == want && has_k_ &&
          u.host_data() != out.host_data(),
      "operator requires matching local slab shapes, conductivity, and distinct buffers",
      grid_.communicator());
  if (!refusal.empty()) {
    throw std::invalid_argument(
        "BoundaryConduction::apply_operator: " + refusal);
  }
  if (!has_k_) {
    throw std::invalid_argument(
        "BoundaryConduction::apply_operator: no conductivity has been set");
  }
  if (u.host_data() == out.host_data()) {
    throw std::invalid_argument(
        "BoundaryConduction::apply_operator: in-place application would read "
        "values it has already overwritten");
  }

  const int nx = grid_.nx();
  const int local_ny = grid_.local_ny();
  const double ihx2 = 1.0 / (grid_.hx() * grid_.hx());
  const double ihy2 = 1.0 / (grid_.hy() * grid_.hy());
  const bool x_dirichlet = (faces_.x_faces == FaceKind::Dirichlet);
  const bool y_dirichlet = (faces_.y_faces == FaceKind::Dirichlet);
  const double* k = k_.host_data();
  const double* v = u.host_data();
  double* w = out.host_data();

  // The y bonds need TWO neighbour rows each: the iterate's (the bond's
  // difference) and the CONDUCTIVITY's (the bond's face rule). Both must be
  // exchanged; padding only the iterate is the defect that survived here until
  // the dense oracle and the SPD gate named it -- `harmonic_face(kc, jp[i])`
  // looks like a transcription detail and is a category error, because it makes
  // the face conductivity a function of the TEMPERATURE, so the operator is no
  // longer linear in `u`, its matrix is not symmetric, and `p.Ap` goes negative.
  //
  // The y neighbours are the only ones that can leave this rank's slab, and
  // only when the slab is not the whole box: pad, exchange, then index freely.
  // The predicate is made of GLOBAL and uniform quantities, so every rank takes
  // the same branch and the exchange inside cannot leave a rank waiting (house
  // rule 9).
  std::vector<double> u_padded;
  const double* below_row = nullptr;
  const double* above_row = nullptr;
  const double* k_below = nullptr;
  const double* k_above = nullptr;
  if (local_ny < grid_.ny()) {
    pad_y_slab(v, u_padded);
    // `k` is fixed across the PCG iterations of one solve; exchange its halo
    // once per conductivity update, not once per operator application.
    if (!k_padded_valid_) {
      pad_y_slab(k, k_padded_);
      k_padded_valid_ = true;
    }
    const std::size_t last = static_cast<std::size_t>(nx) * (local_ny + 1);
    below_row = &u_padded[0];
    above_row = &u_padded[last];
    k_below = &k_padded_[0];
    k_above = &k_padded_[last];
  }

  for (int j = 0; j < local_ny; ++j) {
    // GLOBAL row index: this is the boundary-aware form of the offset bug class
    // AGENTS.md calls the most dangerous one in this codebase. `j == 0` is the
    // bottom face ONLY on the rank that owns row 0; at np > 1 every rank's
    // local row 0 would otherwise get a boundary row, and the solve would
    // enforce T = T_bottom on every slab edge -- plausible, conservative, wrong.
    const int gj = grid_.local_y0() + j;
    const bool has_below = (gj > 0);
    const bool has_above = (gj < grid_.ny() - 1);
    // The neighbour ROW POINTERS, for the iterate and for the conductivity alike.
    // `jm` is the row BELOW: j-1 inside the slab, and the exchanged halo row only
    // when this rank's local row 0 is not the global row 0. Writing `v + nx*j`
    // here (the cell's OWN row) makes the downward bond contribute exactly zero,
    // which decouples the rows into an upper-bidiagonal, non-symmetric chain;
    // `k + nx*j` instead of `k + nx*(j-1)` does the same to the face rule. Both
    // are one-character errors that produce a plausible, smooth, WRONG field.
    const bool interior_below = (j > 0);
    const bool interior_above = (j + 1 < local_ny);
    const std::size_t stride = static_cast<std::size_t>(nx);
    const ValueRow jm{has_below ? (interior_below ? v + stride * (j - 1) : below_row)
                                : nullptr};
    const ValueRow jp{has_above ? (interior_above ? v + stride * (j + 1) : above_row)
                                : nullptr};
    const KappaRow kjm{
        has_below ? (interior_below ? k + stride * (j - 1) : k_below) : nullptr};
    const KappaRow kjp{
        has_above ? (interior_above ? k + stride * (j + 1) : k_above) : nullptr};

    for (int i = 0; i < nx; ++i) {
      const std::size_t c = static_cast<std::size_t>(i) + static_cast<std::size_t>(nx) * j;
      const double kc = k[c];
      double acc = 0.0;

      // x faces.
      if (i > 0) {
        const double kf = harmonic_face(kc, k[c - 1]);
        acc += kf * (v[c] - v[c - 1]) * ihx2;
      } else if (x_dirichlet) {
        acc += 2.0 * kc * v[c] * ihx2;  // the homogeneous part: T_b goes to the RHS
      }
      if (i < nx - 1) {
        const double kf = harmonic_face(kc, k[c + 1]);
        acc += kf * (v[c] - v[c + 1]) * ihx2;
      } else if (x_dirichlet) {
        acc += 2.0 * kc * v[c] * ihx2;
      }

      // y faces. The FACE RULE reads the neighbour CONDUCTIVITY row; the bond
      // DIFFERENCE reads the neighbour VALUE row. Confusing the two is the defect
      // `KappaRow`/`ValueRow` exist to turn into a compile error, and the reason
      // the halo is exchanged for `k` as well as for the iterate.
      if (has_below) {
        const double kf = harmonic_face(kc, kjm[i]);
        acc += kf * (v[c] - jm[i]) * ihy2;
      } else if (y_dirichlet) {
        acc += 2.0 * kc * v[c] * ihy2;  // the homogeneous part: T_face goes to the RHS
      }
      if (has_above) {
        const double kf = harmonic_face(kc, kjp[i]);
        acc += kf * (v[c] - jp[i]) * ihy2;
      } else if (y_dirichlet) {
        acc += 2.0 * kc * v[c] * ihy2;
      }
      w[c] = acc;
    }
  }
}

double BoundaryConduction::weighted_norm(const Field<double>& v) const {
  return std::sqrt(std::max(weighted_inner(v, v), 0.0));
}

/**
 * \brief Reduce two volume-weighted inner products in one collective.
 * \param grid Local slab layout and communicator.
 * \param a First operand of the first product.
 * \param b Second operand of the first product.
 * \param c First operand of the second product.
 * \param d Second operand of the second product.
 * \return The global products of `(a,b)` and `(c,d)`, respectively.
 */
std::pair<double,double> weighted_dot2(const core::BoundaryGrid& grid,
                                       const Field<double>& a,
                                       const Field<double>& b,
                                       const Field<double>& c,
                                       const Field<double>& d) {
  // Two independent V-weighted inner products in one global reduction. Each
  // local sum is scaled by the cell measure exactly as `weighted_inner` does,
  // so the returned values are unchanged; only the synchronization count drops.
  const std::size_t n = a.size();
  const double* x = a.host_data();
  const double* y = b.host_data();
  const double* u = c.host_data();
  const double* v = d.host_data();
  double local[2] = {0.0, 0.0};
  for (std::size_t i = 0; i < n; ++i) {
    local[0] += x[i] * y[i];
    local[1] += u[i] * v[i];
  }
  const double measure = grid.cell_measure();
  local[0] *= measure;
  local[1] *= measure;
  double global[2] = {0.0, 0.0};
  MPI_Allreduce(local, global, 2, MPI_DOUBLE, MPI_SUM,
                reinterpret_cast<MPI_Comm>(grid.communicator()));
  return {global[0], global[1]};
}

double BoundaryConduction::weighted_inner(const Field<double>& a,
                                          const Field<double>& b) const {
  // House rule 8: one global reduction, never a per-rank sum. The cell measure
  // makes this the finite-volume L2 inner product, so the number reported in a
  // refusal is the one the scheme's own energy estimate is written in.
  const std::size_t n = a.size();
  const double* x = a.host_data();
  const double* y = b.host_data();
  double local = 0.0;
  for (std::size_t c = 0; c < n; ++c) local += x[c] * y[c];
  local *= grid_.cell_measure();
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM,
                reinterpret_cast<MPI_Comm>(grid_.communicator()));
  return global;
}

void BoundaryConduction::evaluate_lift(Field<double>& ell) const {
  const int nx = grid_.nx();
  const int local_ny = grid_.local_ny();
  const bool y_dirichlet = (faces_.y_faces == FaceKind::Dirichlet);
  double* w = ell.host_data();
  if (y_dirichlet) {
    for (int j = 0; j < local_ny; ++j) {
      // The GLOBAL cell-centre coordinate, through the grid's own accessor, so
      // no rank can place its lift half a domain off. Note the (j + 1/2): the
      // sample is a CELL CENTRE, which is the whole reason the boundary closure
      // is a half-cell and the basis is DCT-II/DST-II rather than DST-I.
      const double t =
          (static_cast<double>(grid_.local_y0() + j) + 0.5) /
          static_cast<double>(grid_.ny());
      const double value = faces_.bottom + (faces_.top - faces_.bottom) * t;
      for (int i = 0; i < nx; ++i) {
        w[static_cast<std::size_t>(i) + static_cast<std::size_t>(nx) * j] = value;
      }
    }
  } else {
    // The x-loaded case: the lift varies along x, which is the LOCAL and global
    // index alike (the x axis is never split in the row layout), and is constant
    // down each column.
    for (int i = 0; i < nx; ++i) {
      const double t =
          (static_cast<double>(i) + 0.5) / static_cast<double>(grid_.nx());
      const double value = faces_.left + (faces_.right - faces_.left) * t;
      for (int j = 0; j < local_ny; ++j) {
        w[static_cast<std::size_t>(i) + static_cast<std::size_t>(nx) * j] = value;
      }
    }
  }
}

void BoundaryConduction::assemble_right_hand_side(Field<double>& rhs) const {
  const int nx = grid_.nx();
  const int local_ny = grid_.local_ny();
  const bool x_dirichlet = (faces_.x_faces == FaceKind::Dirichlet);
  const bool y_dirichlet = (faces_.y_faces == FaceKind::Dirichlet);
  const double ihx2 = 1.0 / (grid_.hx() * grid_.hx());
  const double ihy2 = 1.0 / (grid_.hy() * grid_.hy());

  // rhs = S, then + the boundary data on the rows that touch a Dirichlet face,
  // then - A_hom(ell). The last term is the one a variable k makes essential:
  // for k non-constant the lift is NOT a solution, and dropping this residual
  // is the constant-k approximation wearing an exact solver's clothes.
  const double* s = source_.host_data();
  const double* k = k_.host_data();
  double* w = rhs.host_data();
  const std::size_t n = rhs.size();
  for (std::size_t c = 0; c < n; ++c) w[c] = s[c];

  const int gj0 = grid_.local_y0();
  if (y_dirichlet && gj0 == 0) {
    for (int i = 0; i < nx; ++i) {
      const std::size_t c = static_cast<std::size_t>(i);
      w[c] += 2.0 * k[c] * faces_.bottom * ihy2;
    }
  }
  if (y_dirichlet && gj0 + local_ny == grid_.ny()) {
    for (int i = 0; i < nx; ++i) {
      const std::size_t c =
          static_cast<std::size_t>(i) + static_cast<std::size_t>(nx) * (local_ny - 1);
      w[c] += 2.0 * k[c] * faces_.top * ihy2;
    }
  }
  if (x_dirichlet) {
    for (int j = 0; j < local_ny; ++j) {
      const std::size_t c = static_cast<std::size_t>(nx) * j;
      w[c] += 2.0 * k[c] * faces_.left * ihx2;
      const std::size_t cr = c + (static_cast<std::size_t>(nx) - 1);
      w[cr] += 2.0 * k[cr] * faces_.right * ihx2;
    }
  }

  Field<double> ell("lift", nx, local_ny);
  evaluate_lift(ell);
  Field<double> a_ell("A_ell", nx, local_ny);
  apply_operator(ell, a_ell);
  const double* ae = a_ell.host_data();
  for (std::size_t c = 0; c < n; ++c) w[c] -= ae[c];
}

int BoundaryConduction::solve(int max_iter, double rtol, double atol) {
  const std::string refusal = core::collective_failure(
      has_k_ && has_source_ && max_iter >= 1 && std::isfinite(rtol) && rtol >= 0.0 &&
          std::isfinite(atol) && atol > 0.0,
      "solve requires conductivity, source, max_iter >= 1, finite rtol >= 0 and atol > 0",
      grid_.communicator());
  if (!refusal.empty()) {
    throw std::invalid_argument("BoundaryConduction::solve: " + refusal);
  }
  // The frozen reference conductivity: the MIDPOINT of the GLOBALLY reduced
  // extremes (a per-rank midpoint would make the preconditioner rank-dependent,
  // which is a rank-dependent answer waiting to happen). Midpoint because it
  // bounds the relative error on the diagonal by (kmax-kmin)/(kmax+kmin) with no
  // tuning; k0 > 0 follows from the validated positive field.
  double local_min = *std::min_element(k_.host_data(), k_.host_data() + k_.size());
  double local_max = *std::max_element(k_.host_data(), k_.host_data() + k_.size());
  MPI_Allreduce(&local_min, &k_min_, 1, MPI_DOUBLE, MPI_MIN,
                reinterpret_cast<MPI_Comm>(grid_.communicator()));
  MPI_Allreduce(&local_max, &k_max_, 1, MPI_DOUBLE, MPI_MAX,
                reinterpret_cast<MPI_Comm>(grid_.communicator()));
  k0_ = 0.5 * (k_min_ + k_max_);

  const int nx = grid_.nx();
  const int local_ny = grid_.local_ny();
  const std::size_t n = static_cast<std::size_t>(nx) * local_ny;

  // Diagnostics are STAGED like the answer. `iterations_`, `residual_` and
  // `rhs_norm_` describe the last ACCEPTED solve, so a rejected one (exhausted,
  // broken down, non-finite) must not overwrite them: a coupled driver that
  // catches the exception and keeps its previous state would otherwise read a
  // residual belonging to a temperature it does not have.
  Field<double> rhs("rhs", nx, local_ny);
  assemble_right_hand_side(rhs);
  const double rhs_local_norm = weighted_norm(rhs);

  // theta starts at zero, i.e. T starts AT the lift, which for constant k and
  // S = 0 is already the answer -- the reason the lift is worth its complexity.
  Field<double> x("theta", nx, local_ny);
  for (std::size_t c = 0; c < n; ++c) x.host_data()[c] = 0.0;
  Field<double> r("resid", nx, local_ny);
  std::copy(rhs.host_data(), rhs.host_data() + n, r.host_data());
  Field<double> z("prec", nx, local_ny);
  Field<double> p("dir", nx, local_ny);
  Field<double> ap("Adir", nx, local_ny);

  // The stopping criterion, stated in the scheme's own norm: the V-weighted
  // discrete L2 of the UNPRECONDITIONED residual, against `||rhs||_V` with an
  // absolute floor. Iterating on the preconditioned norm would be reporting a
  // different (looser, preconditioner-dependent) quantity than the one solved.
  const double stop_level = atol + rtol * rhs_local_norm;

  // Publish a candidate: T = ell + theta, staged in a trial buffer and checked
  // for finiteness BEFORE a single byte of the published temperature moves, and
  // with it the only place the diagnostics are written.
  auto publish = [&](int it, double res) {
    Field<double> ell("lift", nx, local_ny);
    evaluate_lift(ell);
    Field<double> trial("T_trial", nx, local_ny);
    const double* ev = ell.host_data();
    const double* xv2 = x.host_data();
    double* trv = trial.host_data();
    bool finite = true;
    for (std::size_t c = 0; c < n; ++c) {
      trv[c] = ev[c] + xv2[c];
      if (!std::isfinite(trv[c])) finite = false;
    }
    if (!finite) {
      throw std::runtime_error(
          "BoundaryConduction::solve: the accepted temperature is not finite "
          "at iteration " +
          std::to_string(it));
    }
    std::copy(trial.host_data(), trial.host_data() + n, temperature_.host_data());
    iterations_ = it;
    residual_ = res;
    rhs_norm_ = rhs_local_norm;
    has_solution_ = true;
  };

  // The already-solved case, which is NOT hypothetical: for a constant `k` with a
  // linear load and S = 0 the assembled right-hand side cancels to roundoff,
  // because the lift IS the solution. Without this first check the loop would
  // form p = P^{-1} r = 0 and then report `p.Ap = 0` as a breakdown; testing the
  // initial residual is CG's standard first step, and here it also skips a
  // transform we do not need.
  if (rhs_local_norm <= stop_level) {
    publish(0, rhs_local_norm);
    return 0;
  }

  unit_transform_->apply_inverse(r.host_data(), z.host_data(), 0.0, k0_);
  double rz = weighted_inner(r, z);
  std::copy(z.host_data(), z.host_data() + n, p.host_data());

  double true_residual = 0.0;
  double last_recursive = std::numeric_limits<double>::quiet_NaN();
  bool converged = false;
  for (int it = 1; it <= max_iter; ++it) {
    apply_operator(p, ap);
    const double pAp = weighted_inner(p, ap);
    // The operator is SPD by construction, so pAp > 0 is not a heuristic: a
    // non-positive or non-finite value means the iteration has broken down, and
    // continuing would divide by it. Throwing here is the "check symmetry and
    // positivity before assuming CG is valid" instruction taken literally.
    if (!std::isfinite(pAp) || pAp <= 0.0) {
      throw std::runtime_error(
          "BoundaryConduction::solve: PCG breakdown, p.Ap = " + std::to_string(pAp) +
          " at iteration " + std::to_string(it) +
          " (the operator is symmetric positive definite, so this is a "
          "breakdown, not slow convergence)");
    }
    const double alpha = rz / pAp;
    const double* pv = p.host_data();
    const double* apv = ap.host_data();
    double* xv = x.host_data();
    double* rv = r.host_data();
    for (std::size_t c = 0; c < n; ++c) {
      xv[c] += alpha * pv[c];
      rv[c] -= alpha * apv[c];
    }

    unit_transform_->apply_inverse(r.host_data(), z.host_data(), 0.0, k0_);
    // Pack the recursive `r.r` with `r.z`: they are independent, and the residual
    // `r` is not changed by the direction update below, so one Allreduce carries
    // both. This replaces two scalar reductions per continuing PCG iteration.
    const auto rr_rz = weighted_dot2(grid_, r, r, r, z);
    const double rz_new = rr_rz.second;
    const double recursive_norm = std::sqrt(std::max(rr_rz.first, 0.0));
    if (!std::isfinite(rz_new) || !std::isfinite(recursive_norm)) {
      throw std::runtime_error(
          "BoundaryConduction::solve: the preconditioned residual became "
          "non-finite at iteration " + std::to_string(it));
    }
    const double beta = rz_new / rz;
    const double* zv = z.host_data();
    double* pv2 = p.host_data();
    for (std::size_t c = 0; c < n; ++c) pv2[c] = zv[c] + beta * pv2[c];
    rz = rz_new;

    // The recursive `r` is cheap and drives the loop; the TRUE residual is what
    // is reported and what must pass. Checking the true one only at a candidate
    // stop keeps the loop at one operator application per iteration while making
    // the accepted answer's residual the audited number.
    last_recursive = recursive_norm;
    if (recursive_norm <= stop_level) {
      // One operator application, `ap := A theta`, used for the true residual and
      // nothing else. The true residual is `rhs - A theta`, which IS the residual
      // of T = ell + theta: rhs = S + b_bc - A ell and A T = A ell + A theta, so
      // (S + b_bc - A T) = rhs - A theta exactly. No lift term is missing and
      // none is double-counted.
      apply_operator(x, ap);
      const double* ath_v = ap.host_data();
      const double* rsv = rhs.host_data();
      double* rv2 = r.host_data();
      for (std::size_t c = 0; c < n; ++c) rv2[c] = rsv[c] - ath_v[c];
      true_residual = weighted_norm(r);
      if (!std::isfinite(true_residual)) {
        throw std::runtime_error(
            "BoundaryConduction::solve: the true residual is not finite");
      }
      if (true_residual <= stop_level) {
        publish(it, true_residual);
        converged = true;
        break;
      }
      // The recursion has drifted off the true residual: rebuild r from the true
      // one and carry on. Returning the drifted number would report a residual
      // the answer does not actually have.
      unit_transform_->apply_inverse(r.host_data(), z.host_data(), 0.0, k0_);
      rz = weighted_inner(r, z);
      std::copy(z.host_data(), z.host_data() + n, p.host_data());
    }
  }

  if (!converged) {
    // Staged: neither `temperature_` nor the published diagnostics were touched on
    // this path, so a coupled driver still has its previous accepted state. The
    // numbers in the message are this attempt's, from the locals: the true
    // residual if a candidate stop ever computed one, otherwise the last
    // recursive norm (the quantity CG actually stopped on).
    const double reported = true_residual > 0.0 ? true_residual : last_recursive;
    throw std::runtime_error(
        "BoundaryConduction::solve: PCG exhausted max_iter = " +
        std::to_string(max_iter) + " with ||r||_V = " + std::to_string(reported) +
        " against atol + rtol ||rhs||_V = " + std::to_string(stop_level) +
        " (rhs norm " + std::to_string(rhs_local_norm) + ", k0 = " + std::to_string(k0_) +
        ", k in [" + std::to_string(k_min_) + ", " + std::to_string(k_max_) +
        "]); the accepted temperature was left unchanged");
  }
  return iterations_;
}

double BoundaryConduction::source_integral() const {
  if (!has_source_) {
    throw std::invalid_argument(
        "BoundaryConduction::source_integral: no source has been set");
  }
  const std::size_t n = source_.size();
  const double* s = source_.host_data();
  double local = 0.0;
  for (std::size_t c = 0; c < n; ++c) local += s[c];
  local *= grid_.cell_measure();
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM,
                reinterpret_cast<MPI_Comm>(grid_.communicator()));
  return global;
}

double BoundaryConduction::boundary_heat_out(int face) const {
  if (face < 0 || face >= kFaceCount) {
    throw std::invalid_argument(
        "BoundaryConduction::boundary_heat_out: face must be 0 bottom, 1 top, "
        "2 left, 3 right, got " + std::to_string(face));
  }
  if (!has_solution_) {
    throw std::invalid_argument(
        "BoundaryConduction::boundary_heat_out: no accepted solve yet");
  }
  const bool y_face = (face == kFaceBottom || face == kFaceTop);
  if (y_face && faces_.y_faces != FaceKind::Dirichlet) return 0.0;
  if (!y_face && faces_.x_faces != FaceKind::Dirichlet) return 0.0;

  const int nx = grid_.nx();
  const int local_ny = grid_.local_ny();
  const int gj0 = grid_.local_y0();
  const double* t = temperature_.host_data();
  const double* k = k_.host_data();
  double local = 0.0;

  if (y_face) {
    // The uniform outward-normal convention: the sample is a CELL CENTRE, always
    // on the interior side of the face, so for every face
    //     grad T . n  ~  (T_face - T_cell) / (h/2)
    //     q_out = -k grad T . n = +k (T_cell - T_face) / (h/2)
    // with NO sign difference between the two ends. That is not a stylistic
    // choice: a `-` on the top face (the intuitive-looking "the normal flipped")
    // makes the zero-source balance read -2 k dT Lx/Ly instead of 0, because the
    // heat that enters the hot face and the heat that leaves the cold one are
    // then both counted as leaving. A_face per cell is hx (per unit depth).
    const bool is_bottom = (face == kFaceBottom);
    const double t_face = is_bottom ? faces_.bottom : faces_.top;
    const int row = is_bottom ? 0 : local_ny - 1;
    const bool owns_face = is_bottom ? (gj0 == 0)
                                     : (gj0 + local_ny == grid_.ny());
    if (owns_face) {
      const double q_area = grid_.hx() / (0.5 * grid_.hy());
      for (int i = 0; i < nx; ++i) {
        const std::size_t c = static_cast<std::size_t>(i) + static_cast<std::size_t>(nx) * row;
        local += q_area * k[c] * (t[c] - t_face);
      }
    }
  } else {
    // x faces: every rank owns a slice of them (all rows, one column each), same
    // uniform convention as above.
    const bool is_left = (face == kFaceLeft);
    const double t_face = is_left ? faces_.left : faces_.right;
    const int col = is_left ? 0 : nx - 1;
    const double q_area = grid_.hy() / (0.5 * grid_.hx());
    for (int j = 0; j < local_ny; ++j) {
      const std::size_t c = static_cast<std::size_t>(col) + static_cast<std::size_t>(nx) * j;
      local += q_area * k[c] * (t[c] - t_face);
    }
  }
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM,
                reinterpret_cast<MPI_Comm>(grid_.communicator()));
  return global;
}

}  // namespace thermal
}  // namespace alouette
