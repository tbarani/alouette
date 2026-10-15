// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file voxel.h
 * \brief Voxelized-microstructure input: read Mérope-style VTK-legacy
 *        structures and turn them into conductivity fields.
 * \author Tommaso Barani
 *
 * The design authority is docs/DESIGN_VOXEL_INPUT.md; this header is its
 * frozen API. The format facts cited below were extracted from Mérope's
 * source (GitHub MarcJos/Merope, commit 6aaaa00) and are on record with
 * file+line citations in the design note's section 2 -- they are repeated
 * here only where the contract depends on them.
 *
 * Why this file exists: every m4.* fixture builds its voxel field
 * analytically in the test, and the AGENTS.md claim that microstructure
 * input "reads VTK legacy" was stale -- nothing read anything. Mérope's
 * AMITEX workflow (Zone.vtk + Coeffs.txt -> thermal homogenization) is the
 * pipeline this enables, and M5 inherits the same reader for
 * orientation-indexed voxels.
 *
 * Three contracts worth restating, because each one is a decision rather
 * than a convenience (design note D1-D3):
 *
 * 1. The reader is SERIAL and MPI-free. Any rank may call read_structure();
 *    distribution is the caller's explicit job through fill_local() with a
 *    box origin, mirroring the m4 gates' rank/size arithmetic and the M8
 *    set_field convention (the same global array notion on every rank).
 *    io/ public headers carry no mpi.h, and the np=1 gates exercise the
 *    reader with no MPI at all.
 *
 * 2. An unmapped id THROWS, on the production path (inside fill_local,
 *    not only at PhaseMap::at()). A silent default conductivity would
 *    poison the cell solve invisibly: lambda = 0 makes the network
 *    singular, any other default shifts lambda* with no trace. Refuse up
 *    front (the OutputSeries name-refusal rule).
 *
 * 3. DIMENSIONS in the file are NODE counts (voxels + 1; Mérope's own
 *    "nbNodes" means voxels); CELL_DATA is the authoritative voxel count
 *    and must equal the product of the per-axis voxel counts -- a mismatch
 *    refuses the file. For 2D files (DIMENSIONS z = 1) the voxel z-count
 *    is max(DIMENSIONS_z - 1, 1), exactly Mérope's own reader's rule.
 *
 * The payload decode contract: file position p holds voxel
 * (x = p mod Nx, y = (p/Nx) mod Ny, z = p/(Nx*Ny)) -- x-fastest C order,
 * the same layout as Field storage, so no transpose. BINARY payloads are
 * big-endian (VTK legacy convention) and are byte-swapped at load; ASCII
 * payloads are whitespace-separated in the same order. All payload index
 * arithmetic is std::size_t.
 */
#pragma once

#include "alouette/core/Field.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace alouette {
namespace voxel {

/**
 * \brief A voxelized structure read from a VTK-legacy file.
 *
 * The invariant: `integral` selects which payload vector is populated
 * (exactly one, fully); the other is empty. `voxel_count()` is the size of
 * the populated one. Ids are opaque -- a phase index to Mérope, but the map
 * (PhaseMap) assigns meaning, which is what lets M5 reuse this structure
 * for grain-indexed voxels without a format change.
 */
struct VoxelStructure {
  /// Voxel counts along x, y, z (NOT the file's DIMENSIONS; D3).
  int nx = 0;
  /// Voxel count along y.
  int ny = 0;
  /// Voxel count along z (1 for a 2D structure).
  int nz = 0;
  /// The voxel pitch from SPACING (dx = Lx/nx); positive and finite.
  double dx = 0.0;
  /// The voxel pitch along y; positive and finite.
  double dy = 0.0;
  /// The voxel pitch along z; positive and finite.
  double dz = 0.0;
  /// The SCALARS name (e.g. "MaterialId"). Carried, never interpreted (D5).
  std::string scalar_name;
  /// true: `ids` is populated (unsigned_short SCALARS); false: `values`.
  bool integral = true;
  /// The id payload, x-fastest C order (file position p -> voxel (x,y,z)).
  std::vector<std::uint16_t> ids;
  /// The real payload (float|double SCALARS), same order as `ids`.
  std::vector<double> values;

  /**
   * \brief The voxel count (the size of the populated payload vector).
   * \return nx*ny*nz, which equals the file's CELL_DATA.
   */
  std::size_t voxel_count() const { return integral ? ids.size() : values.size(); }
};

/**
 * \brief Read a VTK-legacy voxelized structure (the Mérope output format).
 *
 * Supports the BINARY form (big-endian payload, byte-swapped at load) and
 * the ASCII form (whitespace-separated values, same order); the dtype set
 * is Mérope's writer's: `unsigned_short`, `float`, `double`. Serial: any
 * rank may call it; there is no MPI in this module (D1).
 *
 * Refusals (each a throw with the reason; the no-silent-fallthrough rule):
 * unreadable file; bad `# vtk DataFile` magic; a FORMAT line that is
 * neither BINARY nor ASCII; a missing/unsupported DATASET or SCALARS dtype
 * token; a missing LOOKUP_TABLE line (any table name accepted); voxel
 * counts from DIMENSIONS that disagree with CELL_DATA; CELL_DATA == 0;
 * non-positive or non-finite SPACING; ORIGIN != 0; a truncated payload; a
 * payload longer than CELL_DATA (the file contradicts its own header).
 *
 * \param path The file to read.
 * \return The structure with VOXEL dims, spacing, scalar name and payload.
 * \throws std::runtime_error On any malformed input, with the reason.
 */
VoxelStructure read_structure(const std::string& path);

/**
 * \brief The id -> lambda table (the Coeffs.txt contract).
 *
 * `from_coeffs` implements the AMITEX convention: line i (0-based) is the
 * coefficient of phase i. `from_json` takes explicit pairs, which is also
 * how a `removeUnusedPhase` Coeffs.txt (whose values are an id map, not
 * coefficients) must be consumed -- the path dependence is documented in
 * the design note's section 2.6.
 */
class PhaseMap {
 public:
  /**
   * \brief Read a Mérope Coeffs.txt (one number per line).
   *
   * Line i (0-based) defines phase i. Empty lines are refused (the file is
   * a dense table by contract; a gap would silently shift every later
   * phase's coefficient).
   *
   * \param path The Coeffs.txt to read.
   * \return The map with phases 0..n-1.
   * \throws std::runtime_error On an unreadable line, an empty line, or a
   *         non-finite or non-positive coefficient (a conductivity must be
   *         physical; refused at the cause, not downstream).
   */
  static PhaseMap from_coeffs(const std::string& path);

  /**
   * \brief Read a JSON phase map.
   *
   * Schema: {"phases": [{"id": 0, "lambda": 1.5}, ...]}. Every id must be
   * a non-negative integer, every lambda finite and positive (a
   * non-positive conductivity cannot be a physical input to the cell
   * problem); duplicate ids are refused.
   *
   * \param path The JSON file to read.
   * \return The map.
   * \throws std::runtime_error On schema, value or duplicate violations.
   */
  static PhaseMap from_json(const std::string& path);

  /**
   * \brief Define (or redefine) one phase.
   * \param id The phase id (as it appears in the structure payload).
   * \param lambda The conductivity; must be finite and positive.
   * \throws std::invalid_argument On a non-finite or non-positive lambda.
   */
  void define(std::uint16_t id, double lambda);

  /**
   * \brief The conductivity of one phase.
   * \param id The phase id.
   * \return The mapped conductivity.
   * \throws std::out_of_range If the id is not mapped (D2: no default).
   */
  double at(std::uint16_t id) const;

  /**
   * \brief Whether the id is mapped.
   * \param id The phase id.
   * \return true if present.
   */
  bool covers(std::uint16_t id) const { return table_.count(id) != 0; }

  /**
   * \brief The number of mapped phases.
   * \return The table size.
   */
  std::size_t size() const { return table_.size(); }

 private:
  std::map<std::uint16_t, double> table_;
};

/**
 * \brief Fill the caller's local slab from an integral structure, through
 *        the phase map.
 *
 * The field IS the slab (the m4 pattern: construct it with the local
 * extents, Field(name, lnx, lny, lnz)); the extents are taken from
 * out.shape3(), never duplicated as arguments -- a disagreement between a
 * passed shape and the field would be unchecked pointer arithmetic in
 * host(i,j,k), not an exception (design note review change 2). The box
 * origin (ox, oy, oz) selects the slab's position in the global structure.
 *
 * Guards (each an explicit throw, before any write): a non-positive field
 * shape; the box outside the structure; a payload id that the map does not
 * cover (D2 -- the refusal fires on the production path, and the negative
 * control gates it through this function, not only through at()).
 *
 * \param s  The structure (must be integral).
 * \param m  The phase map (must cover every id in the box).
 * \param ox The slab's first voxel along x in the global structure.
 * \param oy The slab's first voxel along y.
 * \param oz The slab's first voxel along z.
 * \param out The slab field to fill; its shape3() gives the extents.
 * \throws std::invalid_argument If the structure is not integral, its
 *         payload length disagrees with its declared voxel count (a corrupt
 *         VoxelStructure; read_structure never produces one), the shape is
 *         non-positive, or the box lies outside the structure.
 * \throws std::out_of_range If an id in the box is unmapped.
 */
void fill_local(const VoxelStructure& s, const PhaseMap& m, int ox, int oy,
                int oz, Field<double>& out);

/**
 * \brief Fill the caller's local slab from a real-valued structure, 1:1.
 *
 * The real path (float|double SCALARS): the payload is already the
 * conductivity field (Mérope's Pure(real) voxellization bakes coefficients
 * per phase before printing), so no map is applied. Same box and guard
 * contract as the mapped overload, plus: every value must be finite and
 * positive (a non-physical conductivity is refused at the cause).
 *
 * \param s  The structure (must NOT be integral).
 * \param ox The slab's first voxel along x in the global structure.
 * \param oy The slab's first voxel along y.
 * \param oz The slab's first voxel along z.
 * \param out The slab field to fill; its shape3() gives the extents.
 * \throws std::invalid_argument If the structure is integral, its payload
 *         length disagrees with its declared voxel count (a corrupt
 *         VoxelStructure; read_structure never produces one), the shape is
 *         non-positive, the box lies outside the structure, or a payload
 *         value is non-finite or non-positive.
 */
void fill_local(const VoxelStructure& s, int ox, int oy, int oz,
                Field<double>& out);

}  // namespace voxel
}  // namespace alouette
