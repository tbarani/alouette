// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file png.h
 * \brief Grayscale PNG input: a segmented microstructure image as the
 *        computational 2D geometry for the homogenization.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/io/voxel.h"

#include <string>

namespace alouette {
namespace voxel {

/**
 * \brief Read an 8- or 16-bit grayscale PNG as a voxelized structure.
 *
 * Gray value = phase id (0..255 for 8-bit, 0..65535 for 16-bit). The result
 * is integral (ids populated), (nx, ny, 1) voxels, spacing (1, 1, 1), and
 * x-fastest C order -- PNG's row-major layout, so no transpose.
 *
 * \param path The PNG file to read.
 * \return The structure (ids = the gray values, integral = true).
 * \throws std::runtime_error On an unreadable file, a non-PNG signature, a
 *         missing/duplicate IHDR, a color type other than 0, a bit depth
 *         other than 8 or 16, a nonzero compression/filter/interlace
 *         method, a CRC mismatch, a truncated or corrupt zlib stream, an
 *         invalid filter byte, or zero extents -- with the reason named.
 *         This is the summary; docs/DESIGN_VOXEL_INPUT.md section 12 is the
 *         complete decode contract and it lists every further refusal
 *         (chunk framing, > 2^31-1 lengths, non-consecutive IDATs, unknown
 *         critical chunks, Z_NEED_DICT, trailing bytes after IEND, extent
 *         overflow) -- all of them implemented.
 */
VoxelStructure read_png_gray(const std::string& path);

}  // namespace voxel
}  // namespace alouette
