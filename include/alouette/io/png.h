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
 * \brief Read a grayscale or indexed-palette PNG as a voxelized structure.
 *
 * Supports `PNG_COLOR_TYPE_GRAY` (bit depths 1, 2, 4, 8, and 16) and
 * `PNG_COLOR_TYPE_PALETTE` (bit depths 1, 2, 4, and 8), including Adam7
 * interlacing, via `libpng`. Sub-byte samples are unpacked without scaling
 * (`0..1`, `0..3`, `0..15`), palette images yield raw palette indices
 * (`0..255`), and 16-bit grayscale samples are byte-swapped to host order.
 * The result is integral (`ids` populated), `(nx, ny, 1)` voxels, spacing
 * `(1, 1, 1)`, and x-fastest C order.
 *
 * \param path The PNG file to read.
 * \return The structure (`ids` = unpacked gray/palette values, `integral = true`).
 * \throws std::runtime_error On an unreadable file, invalid PNG signature,
 *         unsupported color type (RGB, Gray+Alpha, RGBA), unsupported bit
 *         depth, OOM-bomb size limits, CRC mismatch, truncated chunk or zlib
 *         stream, invalid filter byte, zero extents, or trailing bytes after
 *         `IEND`.
 */
VoxelStructure read_png_gray(const std::string& path);

}  // namespace voxel
}  // namespace alouette
