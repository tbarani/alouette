// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_voxel_fill.cxx
 * \brief The voxel-input gates `voxel.phase_map`, `voxel.fill_local` and
 *        `voxel.fill_local_mpi`: the PhaseMap contracts alone, the slab fill
 *        against the global payload order at np = 1, and the same fill under
 *        the single-axis MPI decomposition.
 * \author Tommaso Barani
 *
 * The design authority is docs/DESIGN_VOXEL_INPUT.md (the pre-registered gate
 * table is its section 5); the frozen API under test is
 * include/alouette/io/voxel.h. One binary, THREE argv modes:
 *
 * \verbatim
 *   test_voxel_fill phase_map        -> ctest voxel.phase_map       (serial)
 *   test_voxel_fill fill_local       -> ctest voxel.fill_local      (serial)
 *   test_voxel_fill fill_local_mpi   -> ctest voxel.fill_local_mpi  (mpirun)
 * \endverbatim
 *
 * `fill_local_mpi` is the only mode that must run under
 * `mpirun -x OMP_NUM_THREADS=1 -np 2|4`; the two serial modes refuse np != 1
 * loudly rather than silently repeating the work on every rank.
 *
 * WHY THE TWO FILL MODES EXIST AT ALL. `voxel.fill_local` isolates the
 * ASSEMBLY from the file PARSING: the fixture is a `VoxelStructure` built in
 * memory by hand, so no file is involved in either fill mode and a failure
 * here can only be the fill (the reader's own gates are the `voxel.read_*`
 * entries). The structure is constructed identically on every rank in the MPI
 * mode -- the reader is serial and MPI-free by design D1, and the distribution
 * is the explicit rank/size arithmetic this test pins.
 *
 * THE NON-DEGENERACY RULE (gate table rule (a)). Every fill/reassembly fixture
 * must vary along EVERY axis. A y-invariant fixture makes a y-split
 * reassembly vacuous: every slab is byte-identical, so a wrong offset still
 * passes. The pattern here is injective in the payload position p (stride 1 in
 * x, kNx in y, kNx*kNy in z), which check_nondegenerate VERIFIES pairwise on
 * every line along every axis instead of asserting it.
 *
 * THE D2 PRODUCTION PATH. An unmapped id must throw INSIDE `fill_local`, not
 * only at `PhaseMap::at()`: a silent default conductivity poisons the cell
 * solve invisibly. The negative control builds a structure containing an id
 * the map does not cover, calls the MAP overload, requires
 * `std::out_of_range`, and requires the message to NAME the id. Two positive
 * controls bound the rule: a box excluding the unmapped voxel fills, and a map
 * covering it makes the same call succeed -- so the refusal is about the ids
 * IN THE BOX, not about something else in the fixture.
 *
 * WHY THE EXTENTS CANNOT BE A GATED MISMATCH (design note review change 2).
 * `fill_local` takes the extents from `out.shape3()`, never from duplicated
 * arguments, so a field/extent disagreement cannot exist -- which is the point
 * of the signature: a disagreement would be unchecked pointer arithmetic in
 * `host(i, j, k)`, not an exception. The positive counterpart IS gated: a
 * sub-box field (whose extents differ from the structure's) is filled at the
 * requested origin, proving the FIELD's shape drives the walk.
 *
 * THE NON-PALINDROMIC IDS (design D6). The payload carries 0x0102 (258) and
 * 0x0201 (513), exact byte-swap partners of each other; a byte swap changes
 * every id in the fixture (ids 0 and 0x0101 are the palindromic exceptions),
 * which the fixture self-check reports.
 *
 * WHY memcmp. The full-box fill must equal the global payload order
 * byte-for-byte, and the y-split pair must reassemble to that same image. The
 * comparison is a full-array `memcmp` (never a sample), with the first
 * differing element decoded and both values printed; the per-voxel walks print
 * computed vs reference so the log says WHAT was compared, not only that it
 * was equal.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/io/voxel.h"

#include <mpi.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace vx = alouette::voxel;

// ---- the shared fixture ----------------------------------------------------

/// Voxels along x. Small on purpose: every voxel is compared, not sampled.
constexpr int kNx = 6;
/// Voxels along y; divisible by 1, 2 and 4, the np values the MPI mode is
/// wired for (the house uniform y-split gives each rank kNy/np rows).
constexpr int kNy = 8;
/// Voxels along z (the payload is 3D; the MPI split is along y only).
constexpr int kNz = 2;
/// The payload length, kNx*kNy*kNz.
constexpr std::size_t kVoxelCount =
    static_cast<std::size_t>(kNx) * static_cast<std::size_t>(kNy) *
    static_cast<std::size_t>(kNz);
/// The id at payload position 0: 0x0102, the byte-swap partner of 0x0201.
constexpr std::uint16_t kFirstSpecial = 258;
/// The id at payload position kVoxelCount - 1: 0x0201.
constexpr std::uint16_t kLastSpecial = 513;
/// The D2 fixture's x extent (two voxels: one mapped, one not); ny = nz = 1.
constexpr int kPairNx = 2;

// ---- the payload position <-> voxel decode ---------------------------------

/**
 * \brief The payload's file position -> voxel decode, forward direction.
 *
 * The design note's section 2.3 contract: x is the fastest axis, so payload
 * position p holds voxel (x = p mod Nx, y = (p / Nx) mod Ny,
 * z = p / (Nx*Ny)). This is the SAME order as Field storage
 * (offset = i + Nx*(j + Ny*k)), which is what makes the full-box array
 * comparison an equality rather than a permutation.
 *
 * \param x The voxel's x index.
 * \param y The voxel's y index.
 * \param z The voxel's z index.
 * \return The payload position p of that voxel.
 */
std::size_t global_index(int x, int y, int z) {
  return static_cast<std::size_t>(x) +
         static_cast<std::size_t>(kNx) *
             (static_cast<std::size_t>(y) +
              static_cast<std::size_t>(kNy) * static_cast<std::size_t>(z));
}

/**
 * \brief The decode in the other direction, for diagnostics.
 * \param p The payload position (0-based).
 * \param x OUT: the voxel's x index (x = p mod Nx).
 * \param y OUT: the voxel's y index.
 * \param z OUT: the voxel's z index.
 */
void decode_index(std::size_t p, int& x, int& y, int& z) {
  const std::size_t nx = static_cast<std::size_t>(kNx);
  const std::size_t ny = static_cast<std::size_t>(kNy);
  x = static_cast<int>(p % nx);
  y = static_cast<int>((p / nx) % ny);
  z = static_cast<int>(p / (nx * ny));
}

/**
 * \brief The authored id pattern: injective in p, varying along every axis,
 *        with two exact byte-swap partners in the payload.
 *
 * id = 1 + p would already vary along every axis; the two specials (258 at
 * p = 0, 513 at p = kNx*kNy*kNz - 1) put design D6's non-palindromic pair
 * literally in the payload, so a hypothetical endianness slip could not pass
 * by symmetry. The pattern is a pure function of (x, y, z): the fill and the
 * reference are computed from the same authored table by construction.
 *
 * \param x The voxel's x index.
 * \param y The voxel's y index.
 * \param z The voxel's z index.
 * \return The id at that voxel.
 */
std::uint16_t pattern_id(int x, int y, int z) {
  const std::size_t p = global_index(x, y, z);
  if (p == 0) {
    return kFirstSpecial;
  }
  if (p == kVoxelCount - 1) {
    return kLastSpecial;
  }
  return static_cast<std::uint16_t>(1 + p);
}

/**
 * \brief The id -> lambda table the fixtures are checked against: 1.0, 1.25,
 *        1.5, 1.75 cycling by `id mod 4`.
 *
 * All four values are binary-exact, so every comparison in this file is an
 * exact equality with no tolerance to justify. The table is authored HERE, not
 * read back from the PhaseMap, so a wrong id -> lambda association shows up as
 * a wrong VALUE rather than as a self-consistent round trip.
 *
 * \param id The phase id.
 * \return The conductivity of that id.
 */
double lambda_for(std::uint16_t id) {
  return 1.0 + 0.25 * static_cast<double>(id % 4);
}

/**
 * \brief The real-valued payload: 1.5 + 0.25*p, binary-exact and injective.
 *
 * Injective means the real path's 1:1 mapping is checked against a value that
 * identifies its voxel -- a shifted or transposed fill cannot pass.
 *
 * \param p The payload position.
 * \return The authored value at that position.
 */
double value_for(std::size_t p) {
  return 1.5 + 0.25 * static_cast<double>(p);
}

/**
 * \brief Build the in-memory integral fixture (kNx x kNy x kNz).
 * \return The structure with `ids` in x-fastest payload order.
 */
vx::VoxelStructure make_structure() {
  vx::VoxelStructure s;
  s.nx = kNx;
  s.ny = kNy;
  s.nz = kNz;
  s.dx = 0.5;
  s.dy = 0.25;
  s.dz = 0.125;
  s.scalar_name = "MaterialId";
  s.integral = true;
  s.ids.assign(kVoxelCount, 0);
  for (int z = 0; z < kNz; ++z) {
    for (int y = 0; y < kNy; ++y) {
      for (int x = 0; x < kNx; ++x) {
        s.ids[global_index(x, y, z)] = pattern_id(x, y, z);
      }
    }
  }
  return s;
}

/**
 * \brief Build the D2 fixture: two voxels, ids 0x0102 and 0x0201.
 * \return A 2 x 1 x 1 integral structure.
 */
vx::VoxelStructure make_pair_structure() {
  vx::VoxelStructure s;
  s.nx = kPairNx;
  s.ny = 1;
  s.nz = 1;
  s.dx = 0.5;
  s.dy = 0.5;
  s.dz = 0.5;
  s.scalar_name = "MaterialId";
  s.integral = true;
  s.ids = {kFirstSpecial, kLastSpecial};
  return s;
}

/**
 * \brief Build the in-memory real-valued fixture, same shape as the integral
 *        one (`integral = false`, `values` populated).
 * \return The structure with `values` in x-fastest payload order.
 */
vx::VoxelStructure make_real_structure() {
  vx::VoxelStructure s;
  s.nx = kNx;
  s.ny = kNy;
  s.nz = kNz;
  s.dx = 0.5;
  s.dy = 0.25;
  s.dz = 0.125;
  s.scalar_name = "coefficient";
  s.integral = false;
  s.values.resize(kVoxelCount);
  for (int z = 0; z < kNz; ++z) {
    for (int y = 0; y < kNy; ++y) {
      for (int x = 0; x < kNx; ++x) {
        s.values[global_index(x, y, z)] = value_for(global_index(x, y, z));
      }
    }
  }
  return s;
}

/**
 * \brief The map covering every id of the integral fixture.
 * \return The PhaseMap with all 96 voxel ids mapped through lambda_for.
 */
vx::PhaseMap make_full_map() {
  vx::PhaseMap m;
  for (int z = 0; z < kNz; ++z) {
    for (int y = 0; y < kNy; ++y) {
      for (int x = 0; x < kNx; ++x) {
        const std::uint16_t id = pattern_id(x, y, z);
        m.define(id, lambda_for(id));
      }
    }
  }
  return m;
}

/**
 * \brief The reference payload for the mapped full-box fill, in x-fastest
 *        payload order (an independent re-walk of the authored pattern).
 * \return kVoxelCount values, `lambda_for(pattern_id(x, y, z))`.
 */
std::vector<double> expected_mapped_payload() {
  std::vector<double> want(kVoxelCount);
  for (std::size_t p = 0; p < kVoxelCount; ++p) {
    int x = 0;
    int y = 0;
    int z = 0;
    decode_index(p, x, y, z);
    want[p] = lambda_for(pattern_id(x, y, z));
  }
  return want;
}

/**
 * \brief The reference payload for the real-valued full-box fill.
 * \return kVoxelCount values, `value_for(p)`.
 */
std::vector<double> expected_real_payload() {
  std::vector<double> want(kVoxelCount);
  for (std::size_t p = 0; p < kVoxelCount; ++p) {
    want[p] = value_for(p);
  }
  return want;
}

// ---- printed computed-vs-reference checks ----------------------------------

/**
 * \brief Format a double as `%.17g` plus its `%a` hexfloat.
 * \param v The value.
 * \return The formatted text.
 */
std::string fmt(double v) {
  char buf[96];
  std::snprintf(buf, sizeof buf, "%.17g (%a)", v, v);
  return std::string(buf);
}

/**
 * \brief Format an integral value for a printed computed-vs-reference line.
 * \tparam T The integral type.
 * \param v The value.
 * \return The formatted text.
 */
template <class T>
std::string fmt(const T& v) {
  return std::to_string(v);
}

/**
 * \brief Gate one exact equality, printing computed AND reference.
 *
 * These fixtures are built from binary-exact values, so the comparison is an
 * exact `==`: no tolerance is introduced anywhere in this gate (an id/fill
 * gate is an integer-equality gate; the design note's margins section says the
 * same).
 *
 * \tparam T The compared type.
 * \param label The check's label.
 * \param computed The value the code produced.
 * \param reference The value the fixture authored.
 * \return 0 when equal, 1 otherwise.
 */
template <class T>
int expect_eq(const std::string& label, const T& computed,
              const T& reference) {
  const bool ok = (computed == reference);
  std::printf("  %-62s computed=%s reference=%s %s\n", label.c_str(),
              fmt(computed).c_str(), fmt(reference).c_str(), ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}

/**
 * \brief Gate one boolean property, printing the verdict.
 * \param label The check's label.
 * \param ok The property's value.
 * \return 0 when true, 1 otherwise.
 */
int expect_true(const std::string& label, bool ok) {
  std::printf("  %-62s %s\n", label.c_str(), ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}

/**
 * \brief Run a callable and require it to throw a given exception type.
 *
 * The house rule for refusals: an error is verified as THROWN, and the
 * observed message is printed so the log shows WHAT was refused, not only that
 * something was. A wrong exception type is as loud a failure as no exception
 * at all -- a `std::runtime_error` where the contract says
 * `std::invalid_argument` is a different contract.
 *
 * \tparam Ex The exception type the contract requires.
 * \tparam F  The callable type, invoked with no arguments.
 * \param label The check's label, printed with the outcome.
 * \param expected_type The `Ex` name as text, for the printed line.
 * \param fn The callable expected to throw.
 * \return 0 when it threw `Ex`, 1 on no throw or a wrong type.
 */
template <class Ex, class F>
int expect_throw(const std::string& label, const char* expected_type, F&& fn) {
  try {
    fn();
  } catch (const Ex& e) {
    std::printf("  %-62s threw %s: \"%s\" -- ok\n", label.c_str(),
                expected_type, e.what());
    return 0;
  } catch (const std::exception& e) {
    std::printf("  %-62s WRONG exception type: \"%s\" (expected %s)\n",
                label.c_str(), e.what(), expected_type);
    return 1;
  }
  std::printf("  %-62s NO exception (expected %s) -- FAIL\n", label.c_str(),
              expected_type);
  return 1;
}

/**
 * \brief Whether an exception message names an id, in decimal or hex.
 *
 * The D2 negative control requires the refusal to NAME the unmapped id (an
 * anonymous refusal sends the reader back to the file to find it). The
 * implementation is free to spell it decimal (`513`) or hex (`0x201`,
 * `0x0201`, either case), so every spelling is accepted -- the rule gated is
 * "the id is named", not a pinned wording.
 *
 * \param what The exception's `what()` text.
 * \param id The id that must appear.
 * \return true when the message names the id.
 */
bool message_names_id(const std::string& what, std::uint16_t id) {
  char lower[16];
  char padded[16];
  std::snprintf(lower, sizeof lower, "%x", static_cast<unsigned>(id));
  std::snprintf(padded, sizeof padded, "%04x", static_cast<unsigned>(id));
  const std::string needles[] = {
      std::to_string(id),         std::string("0x") + lower,
      std::string("0X") + lower,  std::string("0x") + padded,
      std::string("0X") + padded,
  };
  for (const std::string& needle : needles) {
    if (what.find(needle) != std::string::npos) {
      return true;
    }
  }
  return false;
}

/**
 * \brief The D2 production-path negative control: require `std::out_of_range`
 *        AND that the message names the unmapped id.
 * \tparam F The callable type, invoked with no arguments.
 * \param label The check's label, printed with the outcome.
 * \param fn The callable expected to throw (`fill_local`, never `at()`).
 * \param id The unmapped id the message must name.
 * \return 0 on success, 1 on no throw, a wrong type, or an unnamed id.
 */
template <class F>
int expect_throw_naming_id(const std::string& label, F&& fn, std::uint16_t id) {
  try {
    fn();
  } catch (const std::out_of_range& e) {
    const std::string what = e.what();
    const bool named = message_names_id(what, id);
    std::printf("  %-62s threw std::out_of_range: \"%s\" -- names id %u: %s\n",
                label.c_str(), what.c_str(), static_cast<unsigned>(id),
                named ? "ok" : "FAIL");
    return named ? 0 : 1;
  } catch (const std::exception& e) {
    std::printf("  %-62s WRONG exception type: \"%s\" (expected "
                "std::out_of_range)\n",
                label.c_str(), e.what());
    return 1;
  }
  std::printf("  %-62s NO exception (expected std::out_of_range) -- FAIL\n",
              label.c_str());
  return 1;
}

// ---- byte-level full-array comparisons -------------------------------------

/**
 * \brief `memcmp` two equally sized double arrays, decoding the first
 *        difference.
 *
 * This IS the field comparison of the gate: byte-for-byte, so it also pins
 * signed zeros and NaN payloads that an element comparison would let through.
 * The first differing element is printed with both values; a byte difference
 * that no element inequality explains (a signed zero) is reported as such
 * rather than decoded wrongly.
 *
 * \param label The comparison's label for the printed line.
 * \param computed The produced values.
 * \param reference The authored reference values.
 * \param count The number of doubles in each array.
 * \return 0 when bit-identical, 1 otherwise.
 */
int compare_double_arrays(const std::string& label, const double* computed,
                          const double* reference, std::size_t count) {
  const std::size_t bytes = count * sizeof(double);
  if (std::memcmp(computed, reference, bytes) == 0) {
    std::printf("  %-62s %zu values -- full-array memcmp BIT-IDENTICAL\n",
                label.c_str(), count);
    return 0;
  }
  std::size_t e = 0;
  while (e < count && computed[e] == reference[e]) {
    ++e;
  }
  if (e == count) {
    std::printf("  %-62s the byte images differ but every element compares "
                "equal (a signed-zero difference?)\n",
                label.c_str());
    return 1;
  }
  std::printf("  %-62s byte mismatch at element %zu/%zu: computed=%s "
              "reference=%s\n",
              label.c_str(), e, count, fmt(computed[e]).c_str(),
              fmt(reference[e]).c_str());
  return 1;
}

/**
 * \brief Full-array `memcmp` of a filled field against a reference payload in
 *        the field's own storage order, with a few values printed on success.
 *
 * Valid when the field's storage order equals the reference vector's order:
 * true for a full-box fill, for a y-slab compared against its own row block,
 * and for the sub-box fill (whose reference is built in local order).
 *
 * \param label The comparison's label for the printed lines.
 * \param f The filled field (this rank's local storage).
 * \param reference The reference payload, same element count and order.
 * \return 0 when bit-identical, 1 on a size or byte mismatch.
 */
int compare_field_to_payload(const std::string& label,
                             const alouette::Field<double>& f,
                             const std::vector<double>& reference) {
  if (f.size() != reference.size()) {
    std::printf("  %-62s SIZE MISMATCH computed=%zu reference=%zu -- FAIL\n",
                label.c_str(), f.size(), reference.size());
    return 1;
  }
  const int rc = compare_double_arrays(label, f.host_data(), reference.data(),
                                       reference.size());
  if (rc == 0 && !reference.empty()) {
    const std::size_t samples[4] = {0, 1, reference.size() / 2,
                                    reference.size() - 1};
    for (const std::size_t p : samples) {
      std::printf("    element %zu: computed=%s reference=%s\n", p,
                  fmt(f.host_data()[p]).c_str(), fmt(reference[p]).c_str());
    }
  }
  return rc;
}

// ---- fixture self-checks ---------------------------------------------------

/**
 * \brief The gate-table rule (a): the fixture must vary along EVERY axis, and
 *        no id may be its own byte swap.
 *
 * For each axis, every line parallel to it is walked and all its ids are
 * compared PAIRWISE (a linear pattern only has to be injective, but the check
 * does not assume the pattern's shape). The byte-swap check is design D6's:
 * every id must change under a byte swap, so an endianness slip cannot hide.
 *
 * \return The number of failed checks (0 on success).
 */
int check_nondegenerate() {
  int failures = 0;
  const int lengths[3] = {kNx, kNy, kNz};
  for (int axis = 0; axis < 3; ++axis) {
    // Enumerate every line along `axis` exactly once: the two other
    // coordinates run over their full ranges, the axis coordinate is walked
    // inside the innermost pair loop.
    const int fixed[3] = {axis == 0 ? 1 : kNx, axis == 1 ? 1 : kNy,
                          axis == 2 ? 1 : kNz};
    std::size_t pairs = 0;
    std::size_t equal_pairs = 0;
    for (int c2 = 0; c2 < fixed[2]; ++c2) {
      for (int c1 = 0; c1 < fixed[1]; ++c1) {
        for (int c0 = 0; c0 < fixed[0]; ++c0) {
          for (int a = 0; a < lengths[axis]; ++a) {
            for (int b = a + 1; b < lengths[axis]; ++b) {
              int p[3] = {c0, c1, c2};
              int q[3] = {c0, c1, c2};
              p[axis] = a;
              q[axis] = b;
              if (pattern_id(p[0], p[1], p[2]) ==
                  pattern_id(q[0], q[1], q[2])) {
                ++equal_pairs;
              }
              ++pairs;
            }
          }
        }
      }
    }
    char label[160];
    std::snprintf(label, sizeof label,
                  "non-degeneracy: ids pairwise distinct along %c (%zu pair "
                  "comparisons, 0 equal expected)",
                  "xyz"[axis], pairs);
    failures += expect_true(label, equal_pairs == 0);
  }
  // Design D6: a byte swap must change every id (0 and 0x0101 are the
  // palindromic exceptions; neither is in the payload).
  std::size_t palindromic = 0;
  for (std::size_t p = 0; p < kVoxelCount; ++p) {
    int x = 0;
    int y = 0;
    int z = 0;
    decode_index(p, x, y, z);
    const std::uint16_t id = pattern_id(x, y, z);
    const std::uint16_t swapped = static_cast<std::uint16_t>(
        (id >> 8) | static_cast<std::uint16_t>(id << 8));
    if (swapped == id) {
      ++palindromic;
    }
  }
  failures += expect_eq("non-palindromic ids: byte-swap-distinct count",
                        kVoxelCount - palindromic, kVoxelCount);
  return failures;
}

/**
 * \brief Walk a full-box field with host(i, j, k) and compare every voxel with
 *        the authored pattern through the p -> (x, y, z) decode.
 *
 * The coordinate-rich companion of the memcmp: on success it prints a few
 * computed-vs-reference pairs, on failure the first three mismatching voxels
 * with both values.
 *
 * \param full The full-box filled field (kNx x kNy x kNz).
 * \return 0 when every voxel matches, 1 otherwise.
 */
int check_full_box_voxels(const alouette::Field<double>& full) {
  int mismatches = 0;
  int printed = 0;
  for (int k = 0; k < kNz; ++k) {
    for (int j = 0; j < kNy; ++j) {
      for (int i = 0; i < kNx; ++i) {
        const double computed = full.host(i, j, k);
        const double reference = lambda_for(pattern_id(i, j, k));
        if (computed != reference) {
          ++mismatches;
          if (printed < 3) {
            std::printf("    MISMATCH (i=%d j=%d k=%d p=%zu): computed=%s "
                        "reference=%s\n",
                        i, j, k, global_index(i, j, k), fmt(computed).c_str(),
                        fmt(reference).c_str());
            ++printed;
          }
        }
      }
    }
  }
  if (mismatches == 0) {
    const int xs[3] = {0, kNx - 1, kNx / 2};
    const int ys[3] = {0, 0, kNy - 1};
    const int ks[3] = {0, kNz - 1, 0};
    for (int s = 0; s < 3; ++s) {
      std::printf(
          "    host(i=%d j=%d k=%d) computed=%s reference(lambda_for(id))=%s\n",
          xs[s], ys[s], ks[s], fmt(full.host(xs[s], ys[s], ks[s])).c_str(),
          fmt(lambda_for(pattern_id(xs[s], ys[s], ks[s]))).c_str());
    }
  }
  std::printf("  full-box walk: %zu voxels compared with host(i, j, k), %d "
              "mismatch(es)\n",
              kVoxelCount, mismatches);
  return mismatches == 0 ? 0 : 1;
}

/**
 * \brief Verify one rank's slab against the GLOBAL payload by direct global
 *        indexing: slab voxel (i, j, k) must equal the pattern at
 *        (i, oy0 + j, k).
 *
 * This is the distributed full-array check: the reference is the global
 * payload built from the authored pattern, never the rank's own fill, so a
 * box-origin bug (the M2 `oy0` lesson) cannot pass by self-consistency. Every
 * local voxel is checked, not a sample; the per-rank verdict is all-reduced by
 * the caller.
 *
 * \param slab The rank's filled slab (kNx x ny_local x kNz).
 * \param oy0 The global y index of the slab's first row.
 * \param ny_local The slab's local y extent (kNx * ny_local * kNz voxels).
 * \param rank This process' rank, for the printed line.
 * \param global_payload The global reference payload (x-fastest).
 * \return 0 when every local voxel matches, 1 otherwise.
 */
int check_slab_vs_global(const alouette::Field<double>& slab, int oy0,
                         int ny_local, int rank,
                         const std::vector<double>& global_payload) {
  int mismatches = 0;
  int printed = 0;
  for (int k = 0; k < kNz; ++k) {
    for (int j = 0; j < ny_local; ++j) {
      for (int i = 0; i < kNx; ++i) {
        const double computed = slab.host(i, j, k);
        const double reference =
            global_payload[global_index(i, oy0 + j, k)];
        if (computed != reference) {
          ++mismatches;
          if (printed < 3) {
            std::printf(
                "    rank %d MISMATCH local(i=%d j=%d k=%d) global(x=%d "
                "y=%d z=%d): computed=%s reference=%s\n",
                rank, i, j, k, i, oy0 + j, k, fmt(computed).c_str(),
                fmt(reference).c_str());
            ++printed;
          }
        }
      }
    }
  }
  const std::size_t checked = static_cast<std::size_t>(kNx) *
                              static_cast<std::size_t>(ny_local) *
                              static_cast<std::size_t>(kNz);
  if (mismatches == 0 && ny_local > 0) {
    const int i = kNx / 2;
    const int j = ny_local - 1;
    const int k = kNz - 1;
    std::printf("    rank %d sample local(i=%d j=%d k=%d) [global y=%d] "
                "computed=%s reference=%s\n",
                rank, i, j, k, oy0 + j, fmt(slab.host(i, j, k)).c_str(),
                fmt(global_payload[global_index(i, oy0 + j, k)]).c_str());
    std::printf("    rank %d sample local(i=0 j=0 k=0) [global y=%d] "
                "computed=%s reference=%s\n",
                rank, oy0, fmt(slab.host(0, 0, 0)).c_str(),
                fmt(global_payload[global_index(0, oy0, 0)]).c_str());
  }
  std::printf("  rank %d: box oy0=%d rows=%d; %zu local voxels vs the global "
              "payload; %d mismatch(es)\n",
              rank, oy0, ny_local, checked, mismatches);
  return mismatches == 0 ? 0 : 1;
}

// ---- small file authoring helper -------------------------------------------

/**
 * \brief Write a text file (truncating).
 * \param path The destination file.
 * \param text The content to write.
 * \return true on success; a diagnostic is printed on failure.
 */
bool write_text(const std::filesystem::path& path, const std::string& text) {
  std::ofstream out(path, std::ios::trunc);
  if (!out) {
    std::fprintf(stderr, "FAIL: cannot open '%s' for writing\n",
                 path.c_str());
    return false;
  }
  out << text;
  if (!out) {
    std::fprintf(stderr, "FAIL: short write on '%s'\n", path.c_str());
    return false;
  }
  return true;
}

/**
 * \brief This process' rank and size on MPI_COMM_WORLD.
 * \param rank OUT: the rank.
 * \param np OUT: the communicator size.
 */
void world_rank_size(int& rank, int& np) {
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);
}

// ---- mode 1: voxel.phase_map -----------------------------------------------

/**
 * \brief The `voxel.phase_map` mode: the PhaseMap contracts alone.
 *
 * `from_coeffs` line-index semantics (line i IS phase i), its empty-line and
 * non-numeric refusals; `from_json` explicit pairs (with non-palindromic ids)
 * and its duplicate-id, negative-id and non-positive-lambda refusals;
 * define/at/covers, the documented define refusals, and `at()` on an unmapped
 * id. The D2 through-`fill_local` control lives in the `fill_local` mode.
 *
 * \return 0 on success, non-zero when any check failed or the mode was run
 *         under mpirun.
 */
int run_phase_map() {
  int rank = 0;
  int np = 1;
  world_rank_size(rank, np);
  if (np != 1) {
    if (rank == 0) {
      std::fprintf(stderr,
                   "FAIL: voxel.phase_map is the serial PhaseMap mode; it is "
                   "wired without mpirun (np=%d)\n",
                   np);
    }
    return 1;
  }
  std::printf(
      "voxel.phase_map: PhaseMap alone -- from_coeffs, from_json, "
      "define/at/covers\n");

  const std::filesystem::path dir = "out_voxel_fill";
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    std::fprintf(stderr, "FAIL: cannot create '%s': %s\n", dir.c_str(),
                 ec.message().c_str());
    return 1;
  }

  // The authored fixtures. The valid Coeffs.txt has one number per line and
  // line i IS phase i (design note section 2.6); values are binary-exact.
  const std::filesystem::path coeffs = dir / "Coeffs.txt";
  const std::filesystem::path coeffs_empty = dir / "Coeffs_empty_line.txt";
  const std::filesystem::path coeffs_bad = dir / "Coeffs_non_numeric.txt";
  const std::filesystem::path json_ok = dir / "phases.json";
  const std::filesystem::path json_dup = dir / "phases_duplicate.json";
  const std::filesystem::path json_neg_id = dir / "phases_negative_id.json";
  const std::filesystem::path json_zero = dir / "phases_zero_lambda.json";
  const std::filesystem::path json_neg_lambda =
      dir / "phases_negative_lambda.json";
  const bool written =
      write_text(coeffs, "1.5\n0.25\n3\n2.75\n") &&
      write_text(coeffs_empty, "1.5\n\n2.0\n") &&
      write_text(coeffs_bad, "1.5\nnot_a_number\n2.0\n") &&
      write_text(json_ok,
                 R"({"phases":[{"id":0,"lambda":1.5},{"id":258,"lambda":0.0625},{"id":513,"lambda":4.0}]})") &&
      write_text(json_dup,
                 R"({"phases":[{"id":1,"lambda":1.0},{"id":1,"lambda":2.0}]})") &&
      write_text(json_neg_id, R"({"phases":[{"id":-1,"lambda":1.0}]})") &&
      write_text(json_zero, R"({"phases":[{"id":1,"lambda":0.0}]})") &&
      write_text(json_neg_lambda, R"({"phases":[{"id":1,"lambda":-1.5}]})");
  if (!written) {
    std::fprintf(stderr, "FAIL: cannot author the phase-map fixtures under "
                         "'%s'\n",
                 dir.c_str());
    return 1;
  }

  int failures = 0;

  // ---- from_coeffs: line i IS phase i --------------------------------------
  std::printf(
      "  authored Coeffs.txt: \"1.5\\n0.25\\n3\\n2.75\\n\" (line i = phase "
      "i)\n");
  {
    const vx::PhaseMap m = vx::PhaseMap::from_coeffs(coeffs.string());
    failures += expect_eq("from_coeffs: 4 lines -> size()", m.size(),
                          std::size_t{4});
    const double want[4] = {1.5, 0.25, 3.0, 2.75};
    for (std::size_t i = 0; i < 4; ++i) {
      const std::string lab = "from_coeffs: at(" + std::to_string(i) + ")";
      failures +=
          expect_eq(lab, m.at(static_cast<std::uint16_t>(i)), want[i]);
      failures += expect_true("from_coeffs: covers(" + std::to_string(i) + ")",
                              m.covers(static_cast<std::uint16_t>(i)));
    }
    failures += expect_true("from_coeffs: covers(4) is false (no line 4)",
                            !m.covers(4));
    failures += expect_throw<std::out_of_range>(
        "from_coeffs: at(4) on an unmapped phase", "std::out_of_range",
        [&] { (void)m.at(4); });
    failures += expect_throw<std::runtime_error>(
        "from_coeffs refuses an interior EMPTY line", "std::runtime_error",
        [&] { (void)vx::PhaseMap::from_coeffs(coeffs_empty.string()); });
    failures += expect_throw<std::runtime_error>(
        "from_coeffs refuses a non-numeric line", "std::runtime_error",
        [&] { (void)vx::PhaseMap::from_coeffs(coeffs_bad.string()); });
  }

  // ---- from_json: explicit pairs -------------------------------------------
  std::printf(
      "  authored phases.json: id 0 -> 1.5, id 258 (0x0102) -> 0.0625, id 513 "
      "(0x0201) -> 4.0\n");
  {
    const vx::PhaseMap m = vx::PhaseMap::from_json(json_ok.string());
    failures += expect_eq("from_json: 3 pairs -> size()", m.size(),
                          std::size_t{3});
    failures += expect_eq("from_json: at(0)", m.at(0), 1.5);
    failures += expect_eq("from_json: at(0x0102 = 258)", m.at(kFirstSpecial),
                          0.0625);
    failures += expect_eq("from_json: at(0x0201 = 513)", m.at(kLastSpecial),
                          4.0);
    failures +=
        expect_true("from_json: covers(513)", m.covers(kLastSpecial));
    failures += expect_true("from_json: covers(7) is false", !m.covers(7));
    failures += expect_throw<std::out_of_range>(
        "from_json: at(7) on an unmapped id", "std::out_of_range",
        [&] { (void)m.at(7); });
    failures += expect_throw<std::runtime_error>(
        "from_json refuses a DUPLICATE id", "std::runtime_error",
        [&] { (void)vx::PhaseMap::from_json(json_dup.string()); });
    failures += expect_throw<std::runtime_error>(
        "from_json refuses a NEGATIVE id", "std::runtime_error",
        [&] { (void)vx::PhaseMap::from_json(json_neg_id.string()); });
    failures += expect_throw<std::runtime_error>(
        "from_json refuses lambda = 0 (non-positive)", "std::runtime_error",
        [&] { (void)vx::PhaseMap::from_json(json_zero.string()); });
    failures += expect_throw<std::runtime_error>(
        "from_json refuses lambda = -1.5 (non-positive)", "std::runtime_error",
        [&] { (void)vx::PhaseMap::from_json(json_neg_lambda.string()); });
  }

  // ---- define / at / covers, and the documented define refusals ------------
  {
    vx::PhaseMap m;
    m.define(kFirstSpecial, 2.5);
    failures += expect_eq("define: size() after one phase", m.size(),
                          std::size_t{1});
    failures += expect_eq("define: at(258)", m.at(kFirstSpecial), 2.5);
    failures += expect_true("define: covers(258)", m.covers(kFirstSpecial));
    failures += expect_true("define: covers(513) is false (not defined)",
                            !m.covers(kLastSpecial));

    m.define(kFirstSpecial, 3.5);
    failures += expect_eq("define again: size() unchanged (redefinition)",
                          m.size(), std::size_t{1});
    failures += expect_eq("define again: at(258) is the NEW value",
                          m.at(kFirstSpecial), 3.5);

    // An extra id the (future) box never references is legal, and size()
    // reports it: "a map with extra ids is accepted and reported".
    m.define(7, 0.5);
    failures += expect_eq("extra id 7 defined: size() reported", m.size(),
                          std::size_t{2});
    failures += expect_eq("extra id 7: at(7)", m.at(7), 0.5);
    failures += expect_true("extra id 7: covers(7)", m.covers(7));

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    failures += expect_throw<std::invalid_argument>(
        "define refuses lambda = 0", "std::invalid_argument",
        [&] { m.define(9, 0.0); });
    failures += expect_throw<std::invalid_argument>(
        "define refuses lambda = -1", "std::invalid_argument",
        [&] { m.define(9, -1.0); });
    failures += expect_throw<std::invalid_argument>(
        "define refuses lambda = NaN", "std::invalid_argument",
        [&] { m.define(9, nan); });
    failures += expect_throw<std::invalid_argument>(
        "define refuses lambda = +inf", "std::invalid_argument",
        [&] { m.define(9, inf); });
  }

  std::filesystem::remove_all(dir, ec);
  if (failures == 0) {
    std::printf(
        "\nPASS: voxel.phase_map: from_coeffs line i = phase i, from_json "
        "pairs, define/at/covers and every documented refusal\n");
    return 0;
  }
  std::fprintf(stderr, "FAIL: voxel.phase_map: %d check(s) failed\n",
               failures);
  return 1;
}

// ---- mode 2: voxel.fill_local ----------------------------------------------

/**
 * \brief The `voxel.fill_local` mode at np = 1: the mapped and real fill paths
 *        on an IN-MEMORY structure (no file involved).
 *
 * The checks, in order: the fixture's non-degeneracy self-check; the full-box
 * fill against the global payload order (host walk + full-array memcmp); the
 * y-split box pair reassembling to the full image; the box-outside-structure
 * refusals (every axis negative and every right overflow) with the exact-fit
 * boundary accepted; the sub-box fill proving shape3() drives the extents; the
 * unmapped-id refusal THROUGH `fill_local` (D2) with its two positive
 * controls; the real 1:1 fill; the map-free-on-integral, mapped-on-real and
 * non-positive/non-finite-value refusals.
 *
 * \return 0 on success, non-zero when any check failed or the mode was run
 *         under mpirun.
 */
int run_fill_local() {
  int rank = 0;
  int np = 1;
  world_rank_size(rank, np);
  if (np != 1) {
    if (rank == 0) {
      std::fprintf(stderr,
                   "FAIL: voxel.fill_local is the np=1 mode; it is wired "
                   "without mpirun (np=%d). The distributed fill is "
                   "voxel.fill_local_mpi.\n",
                   np);
    }
    return 1;
  }
  std::printf(
      "voxel.fill_local: mapped and real fill paths on an IN-MEMORY structure "
      "(%dx%dx%d voxels, x-fastest payload, no file involved)\n",
      kNx, kNy, kNz);
  std::printf(
      "  pattern: id(p) = 1 + p, except p=0 -> 0x0102 (258) and p=%zu -> "
      "0x0201 (513); specials are exact byte-swap partners\n",
      kVoxelCount - 1);
  std::printf(
      "  lambda_for(id) = 1.0 + 0.25*(id mod 4): values {1.0, 1.25, 1.5, 1.75} "
      "are binary-exact\n");

  const vx::VoxelStructure s = make_structure();
  const vx::PhaseMap m = make_full_map();
  const vx::VoxelStructure sreal = make_real_structure();
  const std::vector<double> want = expected_mapped_payload();

  // ---- the fixture self-check (gate-table rule (a) + design D6) ------------
  int failures = check_nondegenerate();

  // ---- (a) the full box == the global payload order ------------------------
  alouette::Field<double> full("voxels_full", kNx, kNy, kNz);
  vx::fill_local(s, m, 0, 0, 0, full);
  failures += check_full_box_voxels(full);
  failures += compare_field_to_payload(
      "full box: memcmp vs the authored lambda payload", full, want);

  // ---- (c) the y-split box PAIR reassembles to the global ------------------
  {
    const int half = kNy / 2;
    alouette::Field<double> lo("voxels_ylow", kNx, half, kNz);
    alouette::Field<double> hi("voxels_yhigh", kNx, kNy - half, kNz);
    vx::fill_local(s, m, 0, 0, 0, lo);
    vx::fill_local(s, m, 0, half, 0, hi);
    std::vector<double> assembled(lo.size() + hi.size(), 0.0);
    std::memcpy(assembled.data(), lo.host_data(),
                lo.size() * sizeof(double));
    std::memcpy(assembled.data() + lo.size(), hi.host_data(),
                hi.size() * sizeof(double));
    failures += compare_double_arrays(
        "y-split pair (rows [0, Ny/2), then [Ny/2, Ny)) reassembled",
        assembled.data(), want.data(), want.size());
    failures += compare_double_arrays(
        "y-split pair vs the single full-box fill's bytes", assembled.data(),
        full.host_data(), full.size());
  }

  // ---- (d) box outside the structure is refused, exact fit accepted --------
  {
    auto refused = [&](int ox, int oy, int oz, int lnx, int lny, int lnz) {
      alouette::Field<double> out("voxels_box_probe", lnx, lny, lnz);
      char label[160];
      std::snprintf(label, sizeof label,
                    "box origin (%d,%d,%d) extents (%d,%d,%d) outside "
                    "structure (%d,%d,%d)",
                    ox, oy, oz, lnx, lny, lnz, s.nx, s.ny, s.nz);
      return expect_throw<std::invalid_argument>(
          label, "std::invalid_argument",
          [&] { vx::fill_local(s, m, ox, oy, oz, out); });
    };
    failures += refused(-1, 0, 0, 2, 2, 1);
    failures += refused(0, -1, 0, 2, 2, 1);
    failures += refused(0, 0, -1, 2, 2, 1);
    failures += refused(kNx - 1, 0, 0, 2, 2, 1);
    failures += refused(0, kNy - 1, 0, 2, 2, 1);
    failures += refused(0, 0, kNz, 2, 2, 1);

    // The boundary: a box whose last voxel is the structure's last voxel is
    // INSIDE and must be accepted (the guard is a strict overflow).
    alouette::Field<double> edge("voxels_edge", 2, 2, 1);
    vx::fill_local(s, m, kNx - 2, kNy - 2, kNz - 1, edge);
    int edge_mismatches = 0;
    for (int k = 0; k < 1; ++k) {
      for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
          const double computed = edge.host(i, j, k);
          const double reference =
              lambda_for(pattern_id(kNx - 2 + i, kNy - 2 + j, kNz - 1 + k));
          if (computed != reference) {
            ++edge_mismatches;
          }
        }
      }
    }
    std::printf(
        "  exact-fit box origin (%d,%d,%d) extents (2,2,1): accepted, %d "
        "voxel mismatch(es) vs the pattern\n",
        kNx - 2, kNy - 2, kNz - 1, edge_mismatches);
    failures += edge_mismatches == 0 ? 0 : 1;
  }

  // ---- (e) the sub-box fill: the extents come from out.shape3() ------------
  // There is deliberately NO extent-vs-field refusal to gate here: the
  // signature takes no extent arguments, so a disagreement cannot be
  // expressed -- which is the reason for the signature (design note review
  // change 2: a passed shape could disagree with the field, and host(i, j, k)
  // is unchecked pointer arithmetic, so that disagreement would be UB, not an
  // exception). The positive counterpart is gated instead: a field SMALLER
  // than the structure is filled at the requested origin, so the FIELD's own
  // shape3() is what drove the walk.
  {
    const int ox = 1;
    const int oy = 2;
    const int oz = 1;
    const int lnx = 2;
    const int lny = 3;
    const int lnz = 1;
    alouette::Field<double> sub("voxels_sub", lnx, lny, lnz);
    if (sub.shape3() != std::array<int, 3>{lnx, lny, lnz}) {
      std::fprintf(stderr,
                   "FAIL: the sub-box probe field's shape3() is not "
                   "(%d,%d,%d)\n",
                   lnx, lny, lnz);
      ++failures;
    }
    vx::fill_local(s, m, ox, oy, oz, sub);
    std::vector<double> want_sub;
    want_sub.reserve(static_cast<std::size_t>(lnx) * lny * lnz);
    for (int k = 0; k < lnz; ++k) {
      for (int j = 0; j < lny; ++j) {
        for (int i = 0; i < lnx; ++i) {
          want_sub.push_back(
              lambda_for(pattern_id(ox + i, oy + j, oz + k)));
        }
      }
    }
    int sub_mismatches = 0;
    for (int k = 0; k < lnz; ++k) {
      for (int j = 0; j < lny; ++j) {
        for (int i = 0; i < lnx; ++i) {
          const std::size_t local =
              static_cast<std::size_t>(i) +
              static_cast<std::size_t>(lnx) *
                  (static_cast<std::size_t>(j) +
                   static_cast<std::size_t>(lny) * static_cast<std::size_t>(k));
          if (sub.host(i, j, k) != want_sub[local]) {
            ++sub_mismatches;
          }
        }
      }
    }
    std::printf(
        "  sub-box field (%dx%dx%d) at origin (%d,%d,%d): shape3() drove the "
        "walk; %d voxel mismatch(es)\n",
        lnx, lny, lnz, ox, oy, oz, sub_mismatches);
    failures += sub_mismatches == 0 ? 0 : 1;
    failures += compare_field_to_payload(
        "sub-box fill: memcmp vs the origin-shifted pattern", sub, want_sub);
  }

  // ---- (f) the unmapped-id refusal THROUGH fill_local (D2) -----------------
  {
    const vx::VoxelStructure pair = make_pair_structure();
    vx::PhaseMap partial;
    partial.define(kFirstSpecial, lambda_for(kFirstSpecial));

    alouette::Field<double> both("voxels_pair", kPairNx, 1, 1);
    failures += expect_throw_naming_id(
        "fill_local: id 0x0201 (513) in the box but absent from the map",
        [&] { vx::fill_local(pair, partial, 0, 0, 0, both); }, kLastSpecial);

    // Positive control 1: a box that EXCLUDES the unmapped voxel fills -- the
    // D2 rule is about the ids in the box, nothing else.
    alouette::Field<double> first("voxels_pair_first", 1, 1, 1);
    vx::fill_local(pair, partial, 0, 0, 0, first);
    failures += expect_eq(
        "fill_local: box [0,1) x [0,1) x [0,1) holds only the mapped 0x0102",
        first.host(0, 0, 0), lambda_for(kFirstSpecial));

    // Positive control 2: covering the id makes the SAME call succeed with the
    // authored values -- the refusal is about the id, not about the fixture.
    vx::PhaseMap covering;
    covering.define(kFirstSpecial, lambda_for(kFirstSpecial));
    covering.define(kLastSpecial, lambda_for(kLastSpecial));
    vx::fill_local(pair, covering, 0, 0, 0, both);
    failures += expect_eq("fill_local: id 0x0102 -> lambda",
                          both.host(0, 0, 0), lambda_for(kFirstSpecial));
    failures += expect_eq("fill_local: id 0x0201 -> lambda",
                          both.host(1, 0, 0), lambda_for(kLastSpecial));
  }

  // ---- (g) a real-valued structure fills 1:1 -------------------------------
  {
    alouette::Field<double> v("voxels_real", kNx, kNy, kNz);
    vx::fill_local(sreal, 0, 0, 0, v);
    failures += compare_field_to_payload(
        "real structure, full box, 1:1 (memcmp vs the authored values)", v,
        expected_real_payload());
    const int xs[3] = {0, 1, kNx - 1};
    const int ys[3] = {0, kNy - 1, 0};
    const int ks[3] = {0, 0, kNz - 1};
    for (int t = 0; t < 3; ++t) {
      const std::size_t p = global_index(xs[t], ys[t], ks[t]);
      failures += expect_eq("real fill: host(i=" + std::to_string(xs[t]) +
                                " j=" + std::to_string(ys[t]) +
                                " k=" + std::to_string(ks[t]) + ")",
                            v.host(xs[t], ys[t], ks[t]), value_for(p));
    }
  }

  // ---- (h) the two overload/kind mismatches --------------------------------
  {
    alouette::Field<double> out("voxels_refuse", kNx, kNy, kNz);
    failures += expect_throw<std::invalid_argument>(
        "map-free overload on an INTEGRAL structure", "std::invalid_argument",
        [&] { vx::fill_local(s, 0, 0, 0, out); });
    failures += expect_throw<std::invalid_argument>(
        "mapped overload on a REAL-valued structure", "std::invalid_argument",
        [&] { vx::fill_local(sreal, m, 0, 0, 0, out); });
  }

  // ---- (i) non-positive / non-finite real VALUES are refused ---------------
  {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    struct BadValue {
      std::size_t p;
      double value;
      const char* what;
    };
    const BadValue bad[5] = {{1, 0.0, "zero"},
                             {2, -2.0, "negative"},
                             {3, nan, "NaN"},
                             {4, inf, "+inf"},
                             {5, -inf, "-inf"}};
    alouette::Field<double> out("voxels_bad_value", kNx, kNy, kNz);
    for (const BadValue& b : bad) {
      vx::VoxelStructure sbad = sreal;
      sbad.values[b.p] = b.value;
      int x = 0;
      int y = 0;
      int z = 0;
      decode_index(b.p, x, y, z);
      char label[160];
      std::snprintf(label, sizeof label,
                    "real fill refuses a %s value at p=%zu (x=%d y=%d z=%d)",
                    b.what, b.p, x, y, z);
      std::printf("    injected value = %s\n", fmt(b.value).c_str());
      failures += expect_throw<std::invalid_argument>(
          label, "std::invalid_argument",
          [&] { vx::fill_local(sbad, 0, 0, 0, out); });
    }
  }

  if (failures == 0) {
    std::printf(
        "\nPASS: voxel.fill_local: the full box equals the global payload "
        "order, the y-split pair reassembles to it, and every guard throws\n");
    return 0;
  }
  std::fprintf(stderr, "FAIL: voxel.fill_local: %d check(s) failed\n",
               failures);
  return 1;
}

// ---- mode 3: voxel.fill_local_mpi ------------------------------------------

/**
 * \brief The `voxel.fill_local_mpi` mode: the same fill under
 *        `mpirun -x OMP_NUM_THREADS=1 -np 2|4`.
 *
 * Every rank constructs the SAME in-memory structure and map (SPMD, like the
 * m4 solve calls), derives its box from rank/size under the documented
 * single-axis 2D convention -- a contiguous y-split in rank order, rank r owns
 * the global rows [r*kNy/np, (r+1)*kNy/np) -- fills its slab, and checks EVERY
 * local voxel against the GLOBAL payload by direct global indexing:
 * slab(i, j, k) must equal the pattern at (i, oy0 + j, k). The slab's bytes are
 * additionally memcmp'd plane by plane against the same process' np=1 full-box
 * image (the fill is serial and deterministic, so that image IS what an np=1
 * run of this fixture produces). Every rank runs the same code path; only
 * PRINTING is rank-gated, and the verdict is all-reduced then broadcast so
 * ctest sees one exit status.
 *
 * `np` not dividing kNy is refused loudly (print, then throw), the
 * `test_m4_rank_invariance.cxx` precedent: the uniform split does not apply,
 * and filling the wrong rows would look self-consistent.
 *
 * \return 0 on success, non-zero when any check failed on any rank; the same
 *         value on every rank.
 */
int run_fill_local_mpi() {
  int rank = 0;
  int np = 1;
  world_rank_size(rank, np);

  if (np <= 0 || kNy % np != 0) {
    std::fprintf(stderr,
                 "FAIL: voxel.fill_local_mpi: np=%d does not divide kNy=%d, so "
                 "the house uniform single-axis 2D y-split (rank r owns rows "
                 "[r*kNy/np, (r+1)*kNy/np)) does not apply. Refusing loudly "
                 "instead of filling the wrong rows; the gate is wired for np "
                 "in {1, 2, 4, 8}.\n",
                 np, kNy);
    throw std::runtime_error("np does not divide kNy");
  }

  const int ny_local = kNy / np;
  const int oy0 = rank * ny_local;
  if (rank == 0) {
    std::printf(
        "voxel.fill_local_mpi (np=%d): single-axis 2D y-split; rank r owns "
        "rows [r*%d, (r+1)*%d)\n",
        np, ny_local, ny_local);
    for (int r = 0; r < np; ++r) {
      std::printf("    rank %d: box origin (0, %d, 0), extents (%d, %d, %d)\n",
                  r, r * ny_local, kNx, ny_local, kNz);
    }
  }

  // SPMD: every rank constructs the SAME fixture in memory. The reader is
  // serial and MPI-free (D1); the distribution is this explicit arithmetic.
  const vx::VoxelStructure s = make_structure();
  const vx::PhaseMap m = make_full_map();
  const std::vector<double> global_payload = expected_mapped_payload();

  int failures = 0;
  alouette::Field<double> slab("voxels_slab", kNx, ny_local, kNz);
  const std::array<int, 3> shape = slab.shape3();
  if (shape[0] != kNx || shape[1] != ny_local || shape[2] != kNz) {
    std::fprintf(stderr,
                 "FAIL: rank %d: slab shape (%d,%d,%d) is not the modeled "
                 "(kNx=%d, ny_local=%d, kNz=%d)\n",
                 rank, shape[0], shape[1], shape[2], kNx, ny_local, kNz);
    ++failures;
  }
  vx::fill_local(s, m, 0, oy0, 0, slab);

  // 1. every local voxel vs the GLOBAL pattern by direct global indexing.
  failures += check_slab_vs_global(slab, oy0, ny_local, rank, global_payload);

  // 2. the same process' np=1 image: the slab's bytes must be the rows
  // [oy0, oy0 + ny_local) of the full-box fill, compared plane by plane
  // (within one z plane the slab rows are contiguous; the whole slab is not,
  // because z strides over the full kNy).
  {
    alouette::Field<double> full("voxels_full_mpi", kNx, kNy, kNz);
    vx::fill_local(s, m, 0, 0, 0, full);
    for (int k = 0; k < kNz; ++k) {
      const double* slab_plane =
          slab.host_data() +
          static_cast<std::size_t>(k) * static_cast<std::size_t>(kNx) *
              static_cast<std::size_t>(ny_local);
      const double* full_plane =
          full.host_data() +
          (static_cast<std::size_t>(k) * static_cast<std::size_t>(kNy) +
           static_cast<std::size_t>(oy0)) *
              static_cast<std::size_t>(kNx);
      char label[200];
      std::snprintf(label, sizeof label,
                    "rank %d: slab plane k=%d bytes vs the np=1 image rows "
                    "[%d, %d)",
                    rank, k, oy0, oy0 + ny_local);
      failures += compare_double_arrays(
          label, slab_plane, full_plane,
          static_cast<std::size_t>(kNx) *
              static_cast<std::size_t>(ny_local));
    }
  }

  int total = 0;
  MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  int verdict = total == 0 ? 0 : 1;
  if (rank == 0) {
    if (verdict == 0) {
      std::printf(
          "\nPASS: voxel.fill_local_mpi (np=%d): every rank's slab voxel "
          "equals the global pattern at (i, oy + j, k), and its bytes are the "
          "np=1 image's rows\n",
          np);
    } else {
      std::fprintf(stderr,
                   "FAIL: voxel.fill_local_mpi (np=%d): %d check(s) failed "
                   "across the ranks\n",
                   np, total);
    }
  }
  MPI_Bcast(&verdict, 1, MPI_INT, 0, MPI_COMM_WORLD);
  return verdict;
}

// ---- dispatch --------------------------------------------------------------

/**
 * \brief Dispatch on argv[1]: the three modes above.
 *
 * A usage error is a failure (exit non-zero), never a silent default: running
 * the wrong mode must not look like a pass.
 *
 * \param argc The process' argument count (must be 2: program + mode).
 * \param argv The process' argument vector; argv[1] is the mode name.
 * \return 0 on success, non-zero on a failure or a usage error.
 */
int run(int argc, char** argv) {
  int rank = 0;
  int np = 1;
  world_rank_size(rank, np);

  const char* usage =
      "usage: test_voxel_fill <mode>\n"
      "  phase_map       the PhaseMap contracts alone (serial)\n"
      "  fill_local      the mapped/real fill at np=1 on an in-memory "
      "structure (serial)\n"
      "  fill_local_mpi  the same fill under mpirun, rank-derived y-split "
      "boxes (mpirun -np 2|4)\n";
  if (argc != 2) {
    if (rank == 0) {
      std::fprintf(stderr, "%s", usage);
    }
    return 1;
  }
  const std::string mode(argv[1]);
  if (mode == "phase_map") {
    return run_phase_map();
  }
  if (mode == "fill_local") {
    return run_fill_local();
  }
  if (mode == "fill_local_mpi") {
    return run_fill_local_mpi();
  }
  if (rank == 0) {
    std::fprintf(stderr, "FAIL: unknown mode '%s'\n%s", argv[1], usage);
  }
  return 1;
}

}  // namespace

/**
 * \brief Test entry point.
 *
 * The mode dispatcher is wrapped so the loud refusal (`print` then `throw` for
 * np not dividing kNy) still tears the runtime down and returns a clean
 * non-zero status instead of an abort.
 *
 * \param argc Forwarded to alouette::Runtime::init and to the dispatch.
 * \param argv Forwarded likewise; argv[1] is the mode.
 * \return 0 on success, non-zero if any check failed or a mode was refused.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rc = 1;
  try {
    rc = run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: test_voxel_fill: refused with an exception: "
                         "%s\n",
                 e.what());
    rc = 1;
  } catch (...) {
    std::fprintf(stderr, "FAIL: test_voxel_fill: refused with an unknown "
                         "exception\n");
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
