// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file png.h
 * \brief Grayscale PNG input: a segmented microstructure image as the
 *        computational 2D geometry for the homogenization.
 * \author Tommaso Barani
 *
 * The design authority is docs/DESIGN_VOXEL_INPUT.md section 12 (the v1.3
 * amendment); this header is its frozen API. The reader is HAND-WRITTEN, in
 * the house tradition of the VTK reader: the PNG chunks are parsed directly
 * (signature, IHDR, IDAT chunk concatenation, CRC check via zlib's crc32)
 * and the image data is inflated with zlib (already in the link closure via
 * HDF5). No image library is linked.
 *
 * THE SEMANTICS (design note section 12): the gray value IS the phase id,
 * directly -- no renumbering. An 8-bit image yields ids 0..255, a 16-bit one
 * 0..65535 (the uint16 id space exactly), so a label image stays a label
 * image and a black/white segmentation is the two phases {0, 255}. The
 * PhaseMap assigns the physics; an unmapped gray refuses through the
 * ordinary D2 path (fill_local), never a default.
 *
 * FORMAT SCOPE, stated rather than hidden: grayscale (PNG color type 0) at
 * 8 or 16 bits, non-interlaced. Refused with the reason: color, palette and
 * alpha images (convert to grayscale first); 1/2/4-bit depths (convert);
 * Adam7 interlacing; chunk CRC mismatches; truncated or corrupt zlib
 * streams; a filter byte outside 0..4; zero extents.
 *
 * GEOMETRY: (nx, ny, 1) voxels, spacing (1, 1, 1) -- a PNG carries no
 * physical scale, and inferring one would be a silent assumption. PNG row 0
 * (the image's top) is grid j = 0: no flip is applied (ParaView shows y
 * upward, so an image may appear vertically mirrored there).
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
