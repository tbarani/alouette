// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file bindings.h
 * \brief Shared internal helpers for the M8.1 binding TUs (non-MPI parts).
 * \author Tommaso Barani
 *
 * Internal header, NOT in include/alouette/ -- it is private to the
 * src/python/ TUs. It carries the pieces every binding TU needs:
 *
 *   - the live-object counter that the strict finalize() consults
 *     (docs/DESIGN_M8_PYTHON.md sec 4.4);
 *   - a single place to throw the right exception type for a bad
 *     model name (unknown names list the available ones, mirroring
 *     the CLI refusal so both front-ends fail the same way).
 *
 * The init-required guard (require_init) lives in module.cxx and
 * solver.cxx directly because it needs <mpi.h>, and <mpi.h> is
 * included only in the TUs that actually call MPI_Initialized.
 * Including <mpi.h> in a header that is included by every binding
 * TU can interact badly with the Python headers on some platforms
 * (both define int64_t etc.); the M8.0.3 stub kept it in the .cxx
 * for exactly this reason.
 *
 * The GIL is held through every binding call (design sec 4.5); the
 * counter is GIL-protected by construction because the only writers
 * are pybind11 type constructors and destructors, both running under
 * the GIL.
 */
#pragma once

#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "free_energy_registry.h"

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {
namespace python {

/**
 * \brief Throw a clear RuntimeError when the alouette runtime is not live.
 *
 * Every binding entry point that touches the solver, the model registry,
 * or the MPI communicator calls this first. It refuses when MPI is not
 * initialised, and equally when no LIVE runtime exists: MPI already
 * finalised, or the backend (Kokkos) never initialised or torn down by a
 * previous alouette.finalize() (Kokkos 4.7 cannot be re-initialised, so
 * after finalize the process needs a fresh one). The message names the
 * calling entry point and the situation. Defined in module.cxx (which
 * includes <mpi.h>); the header just forward-declares it so other TUs can
 * call it without pulling in mpi.h themselves.
 *
 * \param what Short name of the entry point that needs init(), used in
 *             the exception message (e.g. "Solver" or "rank").
 */
void require_init(const char* what);

/**
 * \brief Bind the `alouette.Grid` class. Defined in grid.cxx.
 * \param m The pybind11 module to register the class on.
 */
void bind_grid(pybind11::module_& m);

/**
 * \brief Bind the `alouette.VoxelStructure` / `alouette.PhaseMap` classes and
 *        the free `alouette.read_structure` function. Defined in voxel.cxx.
 *
 * The Merope voxel input path (docs/DESIGN_VOXEL_INPUT.md section 10):
 * reading a VTK-legacy structure, the id -> conductivity map, and the
 * lambda assembly. No ordering requirement against the other bind_*
 * functions (nothing registered in this block is the type of an argument to
 * another block); the module nevertheless calls it BEFORE bind_thermal_cell
 * so the registration order mirrors the pipeline a script follows:
 * read_structure -> PhaseMap -> to_lambda -> ThermalCell. Runtime-free data:
 * the classes hold no Kokkos/MPI/FFT state and are NOT counted by the
 * live-object counter (design note D11).
 *
 * \param m The pybind11 module to register the classes and function on.
 */
void bind_voxel(pybind11::module_& m);

/**
 * \brief Bind the `alouette.ThermalCell` class (the M4 steady cell solver).
 *        Defined in thermalcell.cxx.
 *
 * Must run AFTER bind_grid: the constructor takes a `Grid` argument, so the
 * Grid type has to be registered before this class's `__init__` can be
 * built. The class IS counted by the live-object counter (design note D11:
 * it owns a Kokkos/MPI/FFT stack), so the strict `finalize()` refuses while
 * one is alive.
 *
 * \param m The pybind11 module to register the class on.
 */
void bind_thermal_cell(pybind11::module_& m);

/**
 * \brief Bind the `alouette.Model` class. Defined in model.cxx.
 * \param m The pybind11 module to register the class on.
 */
void bind_model(pybind11::module_& m);

/**
 * \brief Bind the `alouette.Solver` class. Defined in solver.cxx.
 * \param m The pybind11 module whose PySolver class gets the methods.
 */
void bind_solver(pybind11::module_& m);

/**
 * \brief Bind the `alouette.OutputSeries` class. Defined in output.cxx.
 * \param m The pybind11 module to register the class on.
 */
void bind_output_series(pybind11::module_& m);

/**
 * \brief Bind the `alouette.ThermalPhaseField` class. Defined in
 *        thermal.cxx. Must run AFTER bind_model (the class derives from
 *        Model).
 * \param m The pybind11 module to register the class on.
 */
void bind_thermal_phase_field(pybind11::module_& m);

/**
 * \brief Bind the `alouette.FissionGas` class. Defined in fission_gas.cxx.
 *        Must run AFTER bind_model (the class derives from Model).
 * \param m The pybind11 module to register the class on.
 */
void bind_fission_gas(pybind11::module_& m);

/**
 * \brief Register the PySolver class with pybind11. Called by bind_solver
 *        (solver.cxx) but the declaration is here so model.cxx can
 *        reference PySolver in its derived_field method.
 * \param m The pybind11 module to register the class on.
 */
void register_py_solver(pybind11::module_& m);

/**
 * \brief The live-object counter: ONE entity per process, shared by every
 *        binding translation unit.
 *
 * INLINE (external linkage) on purpose: an anonymous-namespace variable
 * here gave each binding TU its own copy, and the strict finalize()
 * (module.cxx) then never saw the solvers solver.cxx/output.cxx had
 * registered; m8.embedding_contract caught the counter reading zero with
 * a live Solver, finalising Kokkos under it (the exact UB the contract
 * forbids). GIL-protected by construction (only pybind11 ctors and dtors
 * touch it, both under the GIL). Free-threaded (3.14t) builds are
 * explicitly unsupported and not claimed.
 */
inline int g_live_objects = 0;

/**
 * \brief Number of live Solver/OutputSeries/ThermalCell objects across
 * all ranks.
 *
 * GIL-protected (incremented in pybind11 type constructors, decremented
 * in destructors -- both run under the GIL). Free-threaded builds are
 * not supported and not claimed (design sec 4.5).
 *
 * \return The current live-object count.
 */
inline int live_object_count() { return g_live_objects; }

/**
 * \brief Increment the live-object counter. Called by Solver/OutputSeries/
 *        ThermalCell pybind11 ctors.
 */
inline void live_object_inc() { ++g_live_objects; }

/**
 * \brief Decrement the live-object counter. Called by Solver/OutputSeries/
 *        ThermalCell pybind11 dtors.
 */
inline void live_object_dec() { --g_live_objects; }

/**
 * \brief The Python-visible Solver wrapper.
 *
 * Lives in the shared header (not solver.cxx) because pybind11 needs the
 * COMPLETE type to register methods that take PySolver& as a parameter
 * (e.g. Model::derived_field). A forward declaration is not enough;
 * the type must be visible at the point of the .def() call.
 *
 * Holds the C++ scheme behind a unique_ptr to a base pointer (the
 * factory decides whether it is StabilizedSemiImplicit or
 * AdamsBashforthMoulton). The Model is non-owning (borrowed from C++)
 * and tracked via pybind11 keep_alive.
 *
 * Defined BEFORE the derived_field forward declaration below because
 * that declaration uses PySolver& in its signature -- a reference
 * to a complete type, not just a forward-declared one.
 */
class PySolver {
 public:
  /**
   * \brief Construct the Python-visible solver wrapper.
   *
   * \param grid  The spectral grid (copied; the solver works on a copy).
   * \param model The model to integrate (borrowed; must outlive this
   *              solver via pybind11 keep_alive).
   * \param dt    Initial time step (must be > 0).
   * \param scheme Integration scheme: "stabilized" (default) or "abm".
   * \param fft   Transform kind (docs/DESIGN_R2C.md D7/A5): "c2c" (default,
   *              full complex spectrum) or "r2c" (Hermitian half spectrum
   *              along x). Anything else is refused with a ValueError-shaped
   *              std::invalid_argument; there is no silent fallback.
   * \throws std::invalid_argument On dt <= 0, an unknown scheme or an
   *              unknown fft kind.
   */
  PySolver(alouette::SpectralGrid grid, const alouette::Model& model,
           double dt, const std::string& scheme,
           const std::string& fft = "c2c")
      : grid_(grid), model_(&model) {
    alouette::python::require_init("Solver");
    if (!(dt > 0.0)) {
      throw std::invalid_argument("Solver: dt must be > 0");
    }
    // The transform kind is explicit per solver (no Runtime global); an
    // unknown value is a refused argument, not a fallback to the default.
    alouette::FftKind kind = alouette::FftKind::C2C;
    if (fft == "r2c") {
      kind = alouette::FftKind::R2C;
    } else if (fft != "c2c") {
      throw std::invalid_argument("Solver: unknown fft '" + fft +
                                  "' (expected 'c2c' or 'r2c')");
    }
    if (scheme == "stabilized" || scheme.empty()) {
      solver_ = std::make_unique<alouette::StabilizedSemiImplicit>(
          grid_, model, dt, nullptr, kind);
    } else if (scheme == "abm") {
      solver_ = std::make_unique<alouette::AdamsBashforthMoulton>(
          grid_, model, dt, nullptr, kind);
    } else {
      throw std::invalid_argument(
          "Solver: unknown scheme '" + scheme +
          "' (expected 'stabilized' or 'abm')");
    }
    alouette::python::live_object_inc();
  }

  /// Destructor: decrements the live-object counter.
  ~PySolver() { alouette::python::live_object_dec(); }

  PySolver(const PySolver&) = delete;
  PySolver& operator=(const PySolver&) = delete;
  PySolver(PySolver&&) = delete;
  PySolver& operator=(PySolver&&) = delete;

  /**
   * \brief Underlying solver (base pointer; works for both schemes).
   * \return Mutable reference to the C++ solver.
   */
  alouette::StabilizedSemiImplicit& solver() { return *solver_; }
  /**
   * \brief Underlying solver (const overload).
   * \return Const reference to the C++ solver.
   */
  const alouette::StabilizedSemiImplicit& solver() const { return *solver_; }

  /**
   * \brief The grid the solver actually uses, with this rank's pencil
   *        offsets. The constructor's grid copy is overwritten with the
   *        solver's authoritative layout.
   * \return The solver's spectral grid.
   */
  const alouette::SpectralGrid& grid() const { return solver_->grid(); }

  /**
   * \brief The borrowed model.
   * \return Const reference to the model (non-owning).
   */
  const alouette::Model& model() const { return *model_; }

 private:
  alouette::SpectralGrid grid_;        ///< Copy of the caller's grid.
  const alouette::Model* model_{nullptr};  ///< Non-owning; kept alive by
                                          ///< pybind11 keep_alive.
  std::unique_ptr<alouette::StabilizedSemiImplicit>
      solver_;  ///< Polymorphic: stabilized or ABM.
};

/**
 * \brief Recover a derived field from the model. Defined in solver.cxx.
 *
 * Takes a py::object (the Python Solver instance) rather than PySolver&
 * directly, because pybind11's type system needs PySolver to be
 * registered with py::class_<PySolver> at the point of any .def() that
 * uses it in a signature -- and model.cxx is compiled independently
 * of solver.cxx. The cast is safe: the binding only ever receives a
 * Python Solver instance here.
 *
 * \param model      The model whose derived_field to call.
 * \param name       The derived field's name (e.g. "mu" on a
 *                  grand-potential model).
 * \param solver_obj The Python Solver instance (cast to PySolver&
 *                  internally).
 * \return An owned numpy array of shape (Nz, Ny, Nx) with the derived
 *         field's values on this rank's local slab.
 */
pybind11::array_t<double> derived_field(const alouette::Model& model,
                                        const std::string& name,
                                        pybind11::object solver_obj);

/**
 * \brief Look up a model by name in the generated registry.
 * \param name The declaration's `name` field.
 * \return The constructed model.
 * \throws std::invalid_argument If `name` is not a known model; the message
 *         lists the available names so the user can correct the typo. This
 *         mirrors the CLI's refusal (src/cli/main.cxx) so the two front-ends
 *         fail the same way.
 */
inline std::unique_ptr<alouette::Model> make_model_or_throw(
    const std::string& name) {
  auto m = alouette::generated::make_model(name);
  if (!m) {
    std::string msg = "unknown model name '" + name + "'. Available:";
    for (const auto& n : alouette::generated::model_names()) {
      msg += " " + n;
    }
    throw std::invalid_argument(msg);
  }
  return m;
}

}  // namespace python
}  // namespace alouette
