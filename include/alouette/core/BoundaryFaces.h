// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryFaces.h
 * \brief Per-axis mixed-boundary face kinds and prescribed face values.
 * \author Tommaso Barani
 */
#pragma once

namespace alouette::core {

/**
 * \brief What one face of the rectangle imposes.
 *
 * \verbatim
 *   Insulated  Neumann, zero flux:  the face contributes NOTHING to the
 *            operator and there is no periodic wrap around it. This is the
 *            condition that makes a wall-attached inclusion a wall-attached
 *            inclusion: the reference AMR case's reflecting symmetry plane.
 *   Dirichlet  Prescribed temperature or potential on the face. The cell-centred
 *            closure is a HALF-cell distance: the face is h/2 from the sample,
 *            so the boundary row carries +2 k_c / h^2 on the diagonal and
 *            +2 k_c T_b / h^2 on the right.
 * \endverbatim
 */
enum class FaceKind { Insulated, Dirichlet };

/**
 * \brief The four faces of one solve, as the two per-axis homogeneous kinds plus
 *        the prescribed values.
 *
 * Both faces of an axis share a kind so that the constant-coefficient reference
 * inverse decomposes as a tensor product of 1D cosine/sine transforms.
 */
struct BoundaryData {
  /// Kind of both x faces (x = x_origin and x = x_origin + Lx).
  FaceKind x_faces = FaceKind::Insulated;
  /// Kind of both y faces (y = y_origin and y = y_origin + Ly).
  FaceKind y_faces = FaceKind::Insulated;
  /// Prescribed value on the x = x_origin face (Dirichlet x only).
  double left = 0.0;
  /// Prescribed value on the x = x_origin + Lx face (Dirichlet x only).
  double right = 0.0;
  /// Prescribed value on the y = y_origin face (Dirichlet y only).
  double bottom = 0.0;
  /// Prescribed value on the y = y_origin + Ly face (Dirichlet y only).
  double top = 0.0;
};

}  // namespace alouette::core
