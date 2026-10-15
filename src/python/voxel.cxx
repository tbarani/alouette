// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file voxel.cxx
 * \brief The `alouette.read_structure` / `alouette.read_png_gray` /
 *        `alouette.VoxelStructure` / `alouette.PhaseMap` bindings: the
 *        Merope voxel input and the grayscale-PNG label images on the Python
 *        surface.
 * \author Tommaso Barani
 *
 * WHY THIS EXISTS. docs/DESIGN_VOXEL_INPUT.md section 10 (the user-directed
 * amendment) extends the M8 module with the whole Merope pipeline, so a
 * Python script can run `Zone.vtk` + `Coeffs.txt` -> lambda(x) -> ThermalCell
 * -> lambda*. The C++ contract is include/alouette/io/voxel.h; this TU is a
 * transfer layer over it and adds no format logic.
 *
 * The grayscale-PNG reader (design note section 12, the v1.3 amendment) is
 * bound by the same principle with even less surface: `read_png_gray` is ONE
 * function returning the same VoxelStructure, so every downstream binding
 * (`ids`, `to_lambda`, the ThermalCell slicing) applies to a PNG unchanged.
 * The format ends at the reader -- the binding knows nothing about pixels --
 * and the D2 refusal (an unmapped gray THROWS inside fill_local) is inherited
 * by construction, exactly as for a Merope id.
 *
 * Three decisions shape this TU, and each is a rule this house already paid
 * for:
 *
 * 1. `to_lambda` calls voxel::fill_local; it does NOT re-walk the payload.
 *    The D2 refusal (an unmapped id THROWS, on the production path) and the
 *    payload-invariant guard (payload length vs declared voxel count) live in
 *    fill_local, and a Python-side re-implementation would be a "callable
 *    that mirrors a kernel" with nothing comparing the two -- the exact shape
 *    of the two grand-potential bugs (AGENTS.md). The binding inherits both
 *    guards by construction, and so does every future caller.
 *
 * 2. `ids` / `values` / `to_lambda` return OWNED arrays (D10): a file read is
 *    DATA, not solver state, so mutating a returned array must not corrupt
 *    the structure -- the deliberate opposite of `Solver.field()`'s live
 *    view. The reshape to (Nz, Ny, Nx) is free: the payload order IS that C
 *    order (design note section 2.3), so each payload is one `memcpy` into a
 *    `py::array_t` of that shape.
 *
 * 3. VoxelStructure and PhaseMap are NOT counted by the live-object counter
 *    (D11): they hold no Kokkos/MPI/FFT state, so `finalize()` need not
 *    refuse while they are alive, and reading `s.ids` after `finalize()` is
 *    legal -- like a gathered numpy array. `to_lambda` is the one exception
 *    on this surface: it allocates a Field, so it calls `require_init`
 *    first (a Kokkos View cannot be created before the backend is up).
 *
 * The GIL is held throughout (docs/DESIGN_M8_PYTHON.md section 4.5): there is
 * no `gil_scoped_release` anywhere, in SPMD no second Python thread exists,
 * and releasing would let a user's background thread race the runtime.
 */
#include "alouette/core/Field.h"
#include "alouette/io/png.h"
#include "alouette/io/voxel.h"

#include "bindings.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace alouette {
namespace python {

namespace {

/**
 * \brief The payload-invariant guard the owned copies need.
 *
 * `ids`/`values` `memcpy` a payload sized from the payload vector into an
 * array shaped from nx/ny/nz, so a disagreement between the two would be an
 * out-of-bounds copy -- undefined behaviour, not a refusal. This is the same
 * guard fill_local applies for the same reason; read_structure never produces
 * a mismatched structure (it cross-checks CELL_DATA against DIMENSIONS), so
 * this only fires on a corrupt hand-built one.
 *
 * \param s The structure to check.
 * \return The declared voxel count, `nx * ny * nz` as std::size_t.
 * \throws std::invalid_argument If the payload length disagrees with the
 *         declared voxel count.
 */
std::size_t require_payload(const alouette::voxel::VoxelStructure& s) {
  const std::size_t declared = static_cast<std::size_t>(s.nx) *
                               static_cast<std::size_t>(s.ny) *
                               static_cast<std::size_t>(s.nz);
  if (s.voxel_count() != declared) {
    throw std::invalid_argument(
        "VoxelStructure: the payload length (" +
        std::to_string(s.voxel_count()) +
        ") does not match the declared voxel count (" +
        std::to_string(declared) + " = " + std::to_string(s.nx) + " x " +
        std::to_string(s.ny) + " x " + std::to_string(s.nz) +
        ") -- a corrupt VoxelStructure (read_structure never produces one)");
  }
  return declared;
}

/**
 * \brief The owned (Nz, Ny, Nx) uint16 id array of an integral structure.
 *
 * The reshape is free (see the file header): the payload is already in the
 * (Nz, Ny, Nx) C order, so this is one `memcpy` into a fresh array the
 * structure does not share storage with.
 *
 * \param s The structure (must be integral).
 * \return An owned numpy array of shape (Nz, Ny, Nx), dtype uint16.
 * \throws std::invalid_argument If the structure is real-valued (there is no
 *         id payload to return) or if its payload disagrees with its
 *         declared voxel count.
 */
py::array_t<std::uint16_t> ids_array(const alouette::voxel::VoxelStructure& s) {
  if (!s.integral) {
    throw std::invalid_argument(
        "VoxelStructure.ids: this structure is real-valued (float/double "
        "SCALARS); use .values. The dtype, not the SCALARS name, selects the "
        "payload (D5).");
  }
  require_payload(s);
  py::array_t<std::uint16_t> out({s.nz, s.ny, s.nx});
  std::memcpy(out.mutable_data(), s.ids.data(),
              s.ids.size() * sizeof(std::uint16_t));
  return out;
}

/**
 * \brief The owned (Nz, Ny, Nx) float64 payload of a real-valued structure.
 *
 * The mirror of ids_array for the `float`/`double` SCALARS path: the payload
 * is already the conductivity field (D4), returned as an owned copy.
 *
 * \param s The structure (must NOT be integral).
 * \return An owned numpy array of shape (Nz, Ny, Nx), dtype float64.
 * \throws std::invalid_argument If the structure is integral (there is no
 *         real payload to return) or if its payload disagrees with its
 *         declared voxel count.
 */
py::array_t<double> values_array(const alouette::voxel::VoxelStructure& s) {
  if (s.integral) {
    throw std::invalid_argument(
        "VoxelStructure.values: this structure is integral (unsigned_short "
        "SCALARS); use .ids. The dtype, not the SCALARS name, selects the "
        "payload (D5).");
  }
  require_payload(s);
  py::array_t<double> out({s.nz, s.ny, s.nx});
  std::memcpy(out.mutable_data(), s.values.data(),
              s.values.size() * sizeof(double));
  return out;
}

/**
 * \brief Assemble the conductivity field through the C++ production path.
 *
 * The whole structure is filled in one fill_local call at box origin
 * (0, 0, 0) with the GLOBAL extents: `to_lambda` returns the global array,
 * replicated on every rank (D9), so there is nothing to slice here -- the
 * per-rank slicing happens in ThermalCell's constructor.
 *
 * The overload selection mirrors fill_local's own: an integral structure
 * needs a PhaseMap (an unmapped id has no conductivity, D2), a real-valued
 * one must not have one (the payload already is the field, D4). The refusals
 * that then fire -- the unmapped id, a non-finite/non-positive payload value
 * -- are fill_local's and map to Python as IndexError/ValueError.
 *
 * \param s The structure to turn into a field.
 * \param m The phase map for an integral structure; std::nullopt for a
 *          real-valued one.
 * \return An owned numpy array of shape (Nz, Ny, Nx), dtype float64, the
 *         full structure's conductivity field.
 * \throws std::runtime_error If alouette.init() has not been called (the
 *         Field allocation needs the initialised backend).
 * \throws std::invalid_argument If the structure/map combination is wrong
 *         for either overload.
 */
py::array_t<double> to_lambda(const alouette::voxel::VoxelStructure& s,
                              const std::optional<alouette::voxel::PhaseMap>& m) {
  // The only runtime-touching entry point on this surface: it allocates a
  // Kokkos-backed Field. VoxelStructure/PhaseMap themselves are runtime-free
  // data (D11) and need no init.
  require_init("VoxelStructure.to_lambda");
  if (s.integral && !m.has_value()) {
    throw std::invalid_argument(
        "VoxelStructure.to_lambda: this structure is integral (unsigned_short "
        "SCALARS) and no phase map was given. An unmapped id has no "
        "conductivity and there is no default (D2): pass one, "
        "s.to_lambda(phase_map).");
  }
  if (!s.integral && m.has_value()) {
    throw std::invalid_argument(
        "VoxelStructure.to_lambda: this structure is real-valued (float/double "
        "SCALARS) and a phase map was given. The payload already is the "
        "conductivity field (D4): call s.to_lambda() with no argument.");
  }
  alouette::Field<double> field("lambda_voxels", s.nx, s.ny, s.nz);
  if (m.has_value()) {
    alouette::voxel::fill_local(s, *m, 0, 0, 0, field);
  } else {
    alouette::voxel::fill_local(s, 0, 0, 0, field);
  }
  py::array_t<double> out({s.nz, s.ny, s.nx});
  std::memcpy(out.mutable_data(), field.host_data(),
              field.size() * sizeof(double));
  return out;
}

}  // namespace

/**
 * \brief Register `read_structure`, `VoxelStructure` and `PhaseMap` with
 *        pybind11.
 * \param m The pybind11 module to register the class on.
 */
void bind_voxel(py::module_& m) {
  // PhaseMap first: VoxelStructure.to_lambda takes std::optional<PhaseMap>,
  // so its type caster is in place before any call can reach it.
  py::class_<alouette::voxel::PhaseMap>(
      m, "PhaseMap",
      "The id -> conductivity (lambda) table of a voxelized structure.\n"
      "\n"
      "from_coeffs(path): a Merope Coeffs.txt, one finite positive number per "
      "line, line i (0-based) = phase i. from_json(path): "
      "{'phases': [{'id': 0, 'lambda': 1.5}, ...]} with non-negative integer "
      "ids, finite positive lambdas and no duplicates. Any malformed file "
      "raises RuntimeError with the reason.\n"
      "\n"
      "at(id) raises IndexError for an unmapped id: there is no default "
      "conductivity, by design (D2). Runtime-free: holding a PhaseMap never "
      "blocks alouette.finalize().")
      .def(py::init<>(),
           "An empty map, filled with define(id, lam) -- the inline form of "
           "the table (the no-file counterpart of from_coeffs/from_json).")
      .def_static("from_coeffs", &alouette::voxel::PhaseMap::from_coeffs,
                  py::arg("path"),
                  "Read a Merope Coeffs.txt: line i (0-based) is the "
                  "conductivity of phase i. Refuses (RuntimeError) an "
                  "unreadable file, an empty or multi-token line, or a "
                  "coefficient that is not finite and positive.")
      .def_static("from_json", &alouette::voxel::PhaseMap::from_json,
                  py::arg("path"),
                  "Read a JSON phase map: {'phases': [{'id': ..., "
                  "'lambda': ...}, ...]}. Refuses (RuntimeError) a schema, "
                  "value or duplicate violation.")
      .def("define", &alouette::voxel::PhaseMap::define, py::arg("id"),
           py::arg("lam"),
           "Define (or redefine) one phase. lam must be finite and positive "
           "(ValueError otherwise); id is an unsigned 16-bit phase id.")
      .def("at", &alouette::voxel::PhaseMap::at, py::arg("id"),
           "The conductivity of phase id; raises IndexError when the id is "
           "not mapped (no default conductivity, D2).")
      .def("covers", &alouette::voxel::PhaseMap::covers, py::arg("id"),
           "True when phase id is mapped.")
      .def("__len__", &alouette::voxel::PhaseMap::size,
           "The number of mapped phases.");

  py::class_<alouette::voxel::VoxelStructure>(
      m, "VoxelStructure",
      "A voxelized structure read from a VTK-legacy file (the Merope output "
      "format), returned by alouette.read_structure: voxel counts "
      "(nx, ny, nz), spacing (dx, dy, dz), the SCALARS name, and exactly one "
      "payload. `integral` selects it: True -> ids (uint16), False -> values "
      "(float64); the dtype, not the SCALARS name, picks the path (D5). Both "
      "payload properties return OWNED (Nz, Ny, Nx) arrays, and the "
      "inapplicable one refuses rather than returning empty. Runtime-free: "
      "holding a structure never blocks alouette.finalize().")
      .def_readonly("nx", &alouette::voxel::VoxelStructure::nx,
                    "Voxel count along x (not the file's DIMENSIONS, which "
                    "are node counts).")
      .def_readonly("ny", &alouette::voxel::VoxelStructure::ny,
                    "Voxel count along y.")
      .def_readonly("nz", &alouette::voxel::VoxelStructure::nz,
                    "Voxel count along z (1 for a 2D file).")
      .def_readonly("dx", &alouette::voxel::VoxelStructure::dx,
                    "Voxel pitch along x (from SPACING).")
      .def_readonly("dy", &alouette::voxel::VoxelStructure::dy,
                    "Voxel pitch along y.")
      .def_readonly("dz", &alouette::voxel::VoxelStructure::dz,
                    "Voxel pitch along z.")
      .def_readonly("scalar_name", &alouette::voxel::VoxelStructure::scalar_name,
                    "The SCALARS name (e.g. 'MaterialId'); carried, never "
                    "interpreted (D5).")
      .def_readonly("integral", &alouette::voxel::VoxelStructure::integral,
                    "True: the uint16 ids payload; False: the float64 values "
                    "payload.")
      .def_property_readonly("ids", &ids_array,
                             "OWNED (Nz, Ny, Nx) uint16 array of the id "
                             "payload (mutating it does not change the "
                             "structure). Raises ValueError on a real-valued "
                             "structure: use .values.")
      .def_property_readonly("values", &values_array,
                             "OWNED (Nz, Ny, Nx) float64 array of the "
                             "real-valued payload. Raises ValueError on an "
                             "integral structure: use .ids.")
      .def("to_lambda", &to_lambda, py::arg("phase_map") = py::none(),
           "Assemble the conductivity field, OWNED and shaped (Nz, Ny, Nx): "
           "an integral structure takes a PhaseMap (s.to_lambda(pm); every id "
           "in the structure must be mapped -- an unmapped id raises "
           "IndexError, D2), a real-valued one takes no argument "
           "(s.to_lambda(); the payload is used 1:1). The result is the "
           "GLOBAL array, identical on every rank (D9). Requires "
           "alouette.init() (it allocates a Field).");

  m.def("read_structure", &alouette::voxel::read_structure, py::arg("path"),
        "Read a VTK-legacy voxelized structure (the Merope output format; "
        "BINARY or ASCII, unsigned_short/float/double SCALARS). Serial and "
        "MPI-free: any rank may call it, and every rank gets the same "
        "structure. Any malformed file raises RuntimeError naming the "
        "reason. Runtime-free: callable after alouette.finalize().");

  m.def("read_png_gray", &alouette::voxel::read_png_gray, py::arg("path"),
        "Read an 8- or 16-bit grayscale PNG as the same VoxelStructure "
        "read_structure returns. The gray value IS the phase id, directly "
        "(0..255 for 8-bit, 0..65535 for 16-bit, the uint16 id space): a "
        "label image stays a label image -- nothing is renumbered, and an "
        "unmapped gray refuses through the ordinary D2 path "
        "(fill_local/to_lambda names the id), never a default. The result is "
        "integral (ids populated), (Nx, Ny, 1) voxels with spacing "
        "(1, 1, 1) -- pHYs is a display hint and is deliberately not "
        "inferred -- scalar_name 'Gray8'/'Gray16', and PNG row 0 is grid "
        "j = 0 (no flip). Only non-interlaced grayscale (PNG color type 0) "
        "is accepted: color, palette and alpha images, 1/2/4-bit depths, "
        "Adam7 interlacing, a CRC mismatch, a truncated or corrupt zlib "
        "stream and a filter byte outside 0..4 all raise RuntimeError "
        "naming the reason. Serial and MPI-free: any rank may call it, and "
        "every rank gets the same structure. Runtime-free: callable after "
        "alouette.finalize().");
}

}  // namespace python
}  // namespace alouette
