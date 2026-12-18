// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file vti.h
 * \brief vti: hand-written ParaView ImageData (.vti) writer.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Field.h"

#include <string>
#include <vector>

namespace alouette {

/**
 * \brief Payload encoding for ParaView .vti DataArrays.
 */
enum class VtiEncoding {
  Ascii,   ///< Plain inline ASCII text (default; diff-able and byte-stable).
  Binary   ///< Inline base64-encoded little-endian Float64 with UInt64 byte length.
};

/**
 * \brief One labelled real field inside a snapshot.
 *
 * `data` is NON-OWNING: the Field must outlive the write call. A pointer (not
 * a reference) so the struct is assignable and can live in a std::vector.
 */
struct NamedField {
  std::string name;           ///< label written into the file (DataArray Name)
  const Field<double>* data;  ///< borrowed
};

/**
 * \brief Write a 2D real field to `path` as a ParaView .vti (XML ImageData).
 *
 * Single-rank form: the field's own extents are the global extents and the
 * slab starts at (0, 0, 0).
 *
 * \param path       Destination .vti file.
 * \param array_name DataArray name -- the label shown in ParaView.
 * \param field      The field to write; must outlive the call.
 * \param origin_x   Physical coordinate of global index 0 along x.
 * \param origin_y   Physical coordinate of global index 0 along y.
 * \param dx         Spacing along x.
 * \param dy         Spacing along y.
 * \param encoding   Payload encoding (VtiEncoding::Ascii by default).
 * \throws std::invalid_argument If the field is empty, its extent along an
 *         axis is not positive, or the global extents derived from it are not
 *         positive (see write_vti_slab_arrays).
 * \throws std::runtime_error If the file cannot be opened or the write fails.
 */
void write_vti_2d(const std::string& path, const std::string& array_name,
                  const Field<double>& field, double origin_x,
                  double origin_y, double dx, double dy,
                  VtiEncoding encoding = VtiEncoding::Ascii);

/**
 * \brief Slab-aware single-array 2D form (kept for the M2 pencil tests).
 *
 * \param path       Destination .vti file.
 * \param array_name DataArray name -- the label shown in ParaView.
 * \param field      This rank's local slab; must outlive the call.
 * \param global_nx  Global extent along x (the file's WholeExtent).
 * \param global_ny  Global extent along y (the file's WholeExtent).
 * \param slab_x0    Global x index of this rank's local (0,0).
 * \param slab_y0    Global y index of this rank's local (0,0).
 * \param origin_x   Physical coordinate of global index 0 along x.
 * \param origin_y   Physical coordinate of global index 0 along y.
 * \param dx         Spacing along x.
 * \param dy         Spacing along y.
 * \param encoding   Payload encoding (VtiEncoding::Ascii by default).
 * \throws std::invalid_argument If a global extent is not positive, the field
 *         is empty, or the slab leaves the global grid.
 * \throws std::runtime_error If the file cannot be opened or the write fails.
 */
void write_vti_2d_slab(const std::string& path, const std::string& array_name,
                       const Field<double>& field, int global_nx, int global_ny,
                       int slab_x0, int slab_y0, double origin_x,
                       double origin_y, double dx, double dy,
                       VtiEncoding encoding = VtiEncoding::Ascii);

/**
 * \brief Slab-aware single-array 2D multi-array form (kept for compatibility).
 *
 * A 2D piece of the general 3D writer: the z extent is 1 and the slab's z
 * origin is 0.
 *
 * \param path       Destination .vti file.
 * \param fields     The arrays to write, all sharing one slab shape.
 * \param global_nx  Global extent along x (the file's WholeExtent).
 * \param global_ny  Global extent along y (the file's WholeExtent).
 * \param slab_x0    Global x index of this rank's local (0,0).
 * \param slab_y0    Global y index of this rank's local (0,0).
 * \param origin_x   Physical coordinate of global index 0 along x.
 * \param origin_y   Physical coordinate of global index 0 along y.
 * \param dx         Spacing along x.
 * \param dy         Spacing along y.
 * \param encoding   Payload encoding (VtiEncoding::Ascii by default).
 * \throws std::invalid_argument If a global extent is not positive, the field
 *         list is empty, a field pointer is null, the extents differ, or the
 *         slab leaves the global grid.
 * \throws std::runtime_error If the file cannot be opened or the write fails.
 */
void write_vti_2d_slab_arrays(const std::string& path,
                              const std::vector<NamedField>& fields,
                              int global_nx, int global_ny, int slab_x0,
                              int slab_y0, double origin_x, double origin_y,
                              double dx, double dy,
                              VtiEncoding encoding = VtiEncoding::Ascii);

/**
 * \brief General (3D) slab-aware multi-array writer.
 *
 *   * `global_nx` x `global_ny` x `global_nz` is the WHOLE grid (the ImageData
 *     WholeExtent), identical on every rank;
 *   * (`slab_x0`, `slab_y0`, `slab_z0`) is the global index of this rank's
 *     local (0, 0, 0), and each field's own extents give the slab size;
 *   * every field must have the same extents.
 *
 * The payload is emitted as inline ASCII (default) or inline single-line
 * base64 binary (`header_type="UInt64"`).
 *
 * \param path       Destination .vti file.
 * \param fields     The arrays to write, all sharing one slab shape.
 * \param global_nx  Global extent along x (the file's WholeExtent).
 * \param global_ny  Global extent along y (the file's WholeExtent).
 * \param global_nz  Global extent along z (the file's WholeExtent).
 * \param slab_x0    Global x index of this rank's local (0,0,0).
 * \param slab_y0    Global y index of this rank's local (0,0,0).
 * \param slab_z0    Global z index of this rank's local (0,0,0).
 * \param origin_x   Physical coordinate of global index 0 along x.
 * \param origin_y   Physical coordinate of global index 0 along y.
 * \param origin_z   Physical coordinate of global index 0 along z.
 * \param dx         Spacing along x.
 * \param dy         Spacing along y.
 * \param dz         Spacing along z.
 * \param encoding   Payload encoding (VtiEncoding::Ascii by default).
 * \throws std::invalid_argument If a global extent is not positive, the field
 *         list is empty, a field pointer is null, the extents differ, or the
 *         slab leaves the global grid.
 * \throws std::runtime_error If the file cannot be opened or the write fails.
 */
void write_vti_slab_arrays(const std::string& path,
                           const std::vector<NamedField>& fields, int global_nx,
                           int global_ny, int global_nz, int slab_x0,
                           int slab_y0, int slab_z0, double origin_x,
                           double origin_y, double origin_z, double dx,
                           double dy, double dz,
                           VtiEncoding encoding = VtiEncoding::Ascii);

}  // namespace alouette
