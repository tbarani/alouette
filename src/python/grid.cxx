// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file grid.cxx
 * \brief The `alouette.Grid` binding: a thin Python wrapper over the C++
 *        SpectralGrid.
 * \author Tommaso Barani
 *
 * Wraps the two `SpectralGrid` constructors (2D and 3D) and exposes
 * the extents/domain lengths as read-only properties. The C++
 * constructor already validates (positive extents, positive finite
 * lengths) and throws `std::invalid_argument`, which pybind11 maps to
 * `ValueError` -- so the Python surface inherits the C++ refusals with
 * no extra code.
 *
 * The binding is a value type: Python `Grid` instances are independent
 * of the C++ solver's grid. The solver takes a copy of the grid in its
 * constructor (see StabilizedSemiImplicit::grid()), so passing a Grid
 * to a solver is by value, not by reference.
 */
#include "alouette/core/SpectralGrid.h"

#include "bindings.h"

#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace alouette {
namespace python {

/**
 * \brief Register the `alouette.Grid` class with pybind11.
 * \param m The pybind11 module to register the class on.
 */
void bind_grid(py::module_& m) {
  py::class_<alouette::SpectralGrid>(
      m, "Grid",
      "Spectral grid: extents (nx, ny[, nz]) and domain lengths "
      "(lx, ly[, lz]). A 2D problem is nz=1, lz=1. The C++ constructor's "
      "refusals (non-positive extents, non-positive or non-finite "
      "lengths) surface as ValueError in Python.")
      .def(py::init([](int nx, int ny, double lx, double ly, int nz,
                       double lz) {
             // Default-arg emulation: in Python, nz/lz are optional
             // (keyword-only with defaults 1/1.0). C++ does the
             // validation and throws std::invalid_argument.
             if (nz == 1 && lz == 1.0) {
               return alouette::SpectralGrid(nx, ny, lx, ly);
             }
             return alouette::SpectralGrid(nx, ny, nz, lx, ly, lz);
           }),
           py::arg("nx"), py::arg("ny"), py::arg("lx"), py::arg("ly"),
           py::arg("nz") = 1, py::arg("lz") = 1.0,
           "Construct a spectral grid. 2D by default (nz=1, lz=1.0); pass "
           "nz > 1 for a 3D grid.")
      .def_readonly("nx", &alouette::SpectralGrid::Nx)
      .def_readonly("ny", &alouette::SpectralGrid::Ny)
      .def_readonly("nz", &alouette::SpectralGrid::Nz)
      .def_readonly("lx", &alouette::SpectralGrid::Lx)
      .def_readonly("ly", &alouette::SpectralGrid::Ly)
      .def_readonly("lz", &alouette::SpectralGrid::Lz)
      .def("is_2d", &alouette::SpectralGrid::is_2d,
           "True when nz == 1 (a 2D problem on a single plane).")
      .def("__repr__", [](const alouette::SpectralGrid& g) {
        if (g.is_2d()) {
          return std::string("Grid(nx=") + std::to_string(g.Nx) +
                 ", ny=" + std::to_string(g.Ny) + ", lx=" +
                 std::to_string(g.Lx) + ", ly=" + std::to_string(g.Ly) + ")";
        }
        return std::string("Grid(nx=") + std::to_string(g.Nx) +
               ", ny=" + std::to_string(g.Ny) + ", nz=" + std::to_string(g.Nz) +
               ", lx=" + std::to_string(g.Lx) + ", ly=" + std::to_string(g.Ly) +
               ", lz=" + std::to_string(g.Lz) + ")";
      });
}

}  // namespace python
}  // namespace alouette
