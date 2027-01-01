// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file bindings.h
 * \brief Shared internal helpers for the M8.1 binding TUs (non-MPI parts).
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Runtime.h"
#include "../core/MpiComm.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/ImexBdf2.h"
#include "free_energy_registry.h"

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <mpi.h>

#include <cstdint>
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
void requireInit(const char* what);

/**
 * \brief Extract an opaque MPI communicator pointer from an optional mpi4py
 *        communicator object.
 *
 * Returns `nullptr` when `comm` is `None`, preserving the C++ default
 * (`MPI_COMM_WORLD` / `Runtime::mpiComm()`). Must be called while the GIL is
 * held.
 *
 * \param comm   Python `None` or an mpi4py communicator exposing `.handle`.
 * \param caller Short caller name used in exception messages.
 * \return Opaque `void*` encoding the `MPI_Comm`, or `nullptr` for `None`.
 * \throws std::invalid_argument If `comm` lacks `.handle` or encodes
 *         `MPI_COMM_NULL` / a null pointer handle.
 */
inline void* extractMpiComm(pybind11::object comm, const char* caller) {
  if (comm.is_none()) {
    return nullptr;
  }
  if (!pybind11::hasattr(comm, "handle")) {
    throw std::invalid_argument(
        std::string(caller) +
        ": comm must be an mpi4py communicator with a .handle");
  }
  const auto handle = comm.attr("handle").cast<std::int64_t>();
  const auto raw_comm = alouette::core::mpiCommFromHandle(handle);
  if (raw_comm == MPI_COMM_NULL ||
      (std::is_pointer_v<MPI_Comm> && handle == 0)) {
    throw std::invalid_argument(std::string(caller) +
                                ": comm.handle is not a live MPI_Comm");
  }
  return alouette::core::fromMpiComm(raw_comm);
}

/**
 * \brief Bind the `alouette.Grid` class. Defined in grid.cxx.
 * \param m The pybind11 module to register the class on.
 */
void bindGrid(pybind11::module_& m);

/**
 * \brief Bind the M5/M6 mechanics and composite classes (`IsotropicLaw`,
 *        `MechanicsCell`, `ScalarMap`, `InterfaceGeometry`, `PhaseFieldMap`,
 *        `LaminateLaw`). Defined in mechanics.cxx. Must run AFTER bindGrid.
 * \param m The pybind11 module to register the classes on.
 */
void bindMechanics(pybind11::module_& m);

/**
 * \brief Bind the composable multiphysics surface (`Parameters`, `ScalarExpr`,
 *        `Coefficient` hierarchy, `FieldState`, `BoundaryGrid`,
 *        `BoundaryCondition`, `PostProcessing`, `Problem` hierarchy,
 *        couplings, HDF5 state I/O, and opt-in physics plugin loading / JIT).
 *        Defined in problems.cxx. Must run AFTER bindGrid, bindModel, and
 *        bindMechanics.
 * \param m The pybind11 module to register the classes and functions on.
 */
void bindProblems(pybind11::module_& m);

/**
 * \brief Bind the P8c composable-equation surface (ScalarRef, Contribution,
 *        Equation, BulkEnergyLaw, EquationSystem, ResolvedSystem,
 *        SpectralModel, the recipe factories, the resolver and the P8a JSON
 *        runtime converter). Defined in equations.cxx. Must run AFTER
 *        bindModel (SpectralModel derives from Model).
 * \param m The pybind11 module to register the classes and functions on.
 */
void bindEquations(pybind11::module_& m);

/**
 * \brief Bind the `alouette.VoxelStructure` / `alouette.PhaseMap` classes and
 *        the free `alouette.readStructure` function. Defined in voxel.cxx.
 *
 * The Merope voxel input path (docs/DESIGN_VOXEL_INPUT.md section 10):
 * reading a VTK-legacy structure, the id -> conductivity map, and the
 * lambda assembly. No ordering requirement against the other bind_*
 * functions (nothing registered in this block is the type of an argument to
 * another block); the module nevertheless calls it BEFORE bindThermalCell
 * so the registration order mirrors the pipeline a script follows:
 * readStructure -> PhaseMap -> toLambda -> ThermalCell. Runtime-free data:
 * the classes hold no Kokkos/MPI/FFT state and are NOT counted by the
 * live-object counter (design note D11).
 *
 * \param m The pybind11 module to register the classes and function on.
 */
void bindVoxel(pybind11::module_& m);

/**
 * \brief Bind the `alouette.ThermalCell` class (the M4 steady cell solver).
 *        Defined in thermalcell.cxx.
 *
 * Must run AFTER bindGrid: the constructor takes a `Grid` argument, so the
 * Grid type has to be registered before this class's `__init__` can be
 * built. The class IS counted by the live-object counter (design note D11:
 * it owns a Kokkos/MPI/FFT stack), so the strict `finalize()` refuses while
 * one is alive.
 *
 * \param m The pybind11 module to register the class on.
 */
void bindThermalCell(pybind11::module_& m);

/**
 * \brief Bind the `alouette.Model` class. Defined in model.cxx.
 * \param m The pybind11 module to register the class on.
 */
void bindModel(pybind11::module_& m);

/**
 * \brief Bind the `alouette.Solver` class. Defined in solver.cxx.
 * \param m The pybind11 module whose PySolver class gets the methods.
 */
void bindSolver(pybind11::module_& m);

/**
 * \brief Bind the `alouette.OutputSeries` class. Defined in output.cxx.
 * \param m The pybind11 module to register the class on.
 */
void bindOutputSeries(pybind11::module_& m);

/**
 * \brief Bind the `alouette.ThermalPhaseField` class. Defined in
 *        thermal.cxx. Must run AFTER bindModel (the class derives from
 *        Model).
 * \param m The pybind11 module to register the class on.
 */
void bindThermalPhaseField(pybind11::module_& m);

/**
 * \brief Bind the `alouette.FissionGas` class. Defined in fission_gas.cxx.
 *        Must run AFTER bindModel (the class derives from Model).
 * \param m The pybind11 module to register the class on.
 */
void bindFissionGas(pybind11::module_& m);

/**
 * \brief Register the PySolver class with pybind11. Called by bindSolver
 *        (solver.cxx) but the declaration is here so model.cxx can
 *        reference PySolver in its derivedField method.
 * \param m The pybind11 module to register the class on.
 */
void registerPySolver(pybind11::module_& m);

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
inline int liveObjectCount() { return g_live_objects; }

/**
 * \brief Increment the live-object counter. Called by Solver/OutputSeries/
 *        ThermalCell pybind11 ctors.
 */
inline void liveObjectInc() { ++g_live_objects; }

/**
 * \brief Decrement the live-object counter. Called by Solver/OutputSeries/
 *        ThermalCell pybind11 dtors.
 */
inline void liveObjectDec() { --g_live_objects; }

/**
 * \brief The Python-visible Solver wrapper.
 *
 * Lives in the shared header (not solver.cxx) because pybind11 needs the
 * COMPLETE type to register methods that take PySolver& as a parameter
 * (e.g. Model::derivedField). A forward declaration is not enough;
 * the type must be visible at the point of the .def() call.
 *
 * Holds the C++ scheme behind a unique_ptr to a base pointer (the
 * factory decides whether it is StabilizedSemiImplicit or
 * AdamsBashforthMoulton). The Model is non-owning (borrowed from C++)
 * and tracked via pybind11 keep_alive.
 *
 * Defined BEFORE the derivedField forward declaration below because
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
   * \param fft   Transform kind (docs/DESIGN_R2C.md D7/A5): "r2c" (default,
   *              Hermitian half spectrum along x) or "c2c" (full complex
   *              spectrum). Anything else is refused with a ValueError-shaped
   *              std::invalid_argument; there is no silent fallback.
   * \param device Execution device: "host" (default) or opt-in "cuda".
   * \param transport CUDA MPI buffer policy: "staged" (default) or "aware";
   *              refused with device="host" when not "staged".
   * \param comm Optional mpi4py communicator (e.g. a `Comm.Split` result).
   *              Its `.handle` is the MPI_Comm integer; the existing opaque
   *              `void*` boundary carries it to the C++ solver, so every
   *              collective (FFT, gather, checkpoint, output) uses that
   *              subcommunicator, not MPI_COMM_WORLD. None means world.
   * \throws std::invalid_argument On dt <= 0, an unknown scheme, fft kind,
   *              device or transport, or CUDA requested in a non-GPU build.
   */
  PySolver(alouette::SpectralGrid grid, const alouette::Model& model,
           double dt, const std::string& scheme,
           const std::string& fft = "c2c",
           const std::string& device = "host",
           const std::string& transport = "staged",
           pybind11::object comm = pybind11::none())
      : grid_(grid), model_(&model) {
    alouette::python::requireInit("Solver");
    void* mpi_comm = alouette::python::extractMpiComm(comm, "Solver");
    if (!(dt > 0.0)) {
      throw std::invalid_argument("Solver: dt must be > 0");
    }
    // The transform kind is explicit per solver (no Runtime global); an
    // unknown value is a refused argument, not a fallback to the default.
    alouette::FftKind kind = alouette::FftKind::R2C;
    if (fft == "r2c") {
      kind = alouette::FftKind::R2C;
    } else if (fft == "c2c") {
      kind = alouette::FftKind::C2C;
    } else {
      throw std::invalid_argument("Solver: unknown fft '" + fft +
                                  "' (expected 'c2c' or 'r2c')");
    }
    alouette::ExecutionKind execution = alouette::ExecutionKind::Host;
    if (device == "host" || device.empty()) {
      execution = alouette::ExecutionKind::Host;
    } else if (device == "device" || device == "cuda") {
#ifdef ALOUETTE_HAVE_GPU
      execution = alouette::ExecutionKind::Device;
#else
      throw std::invalid_argument(
          "Solver: device='" + device + "' requires a build with ALOUETTE_WITH_GPU=ON");
#endif
    } else {
      throw std::invalid_argument(
          "Solver: unknown device '" + device + "' (expected 'host', 'device', or 'cuda')");
    }
    alouette::CudaTransport cuda_transport = alouette::CudaTransport::Staged;
    if (transport == "staged" || transport.empty()) {
      cuda_transport = alouette::CudaTransport::Staged;
    } else if (transport == "aware") {
      cuda_transport = alouette::CudaTransport::Aware;
    } else {
      throw std::invalid_argument(
          "Solver: unknown cuda transport '" + transport +
          "' (expected 'staged' or 'aware')");
    }
    if (execution == alouette::ExecutionKind::Host &&
        cuda_transport != alouette::CudaTransport::Staged) {
      throw std::invalid_argument(
          "Solver: cuda transport 'aware' requires device='cuda'");
    }
    if (scheme == "stabilized" || scheme.empty()) {
      solver_ = std::make_unique<alouette::StabilizedSemiImplicit>(
          grid_, model, dt, mpi_comm, kind, execution, cuda_transport);
    } else if (scheme == "abm") {
      solver_ = std::make_unique<alouette::AdamsBashforthMoulton>(
          grid_, model, dt, mpi_comm, kind, execution, cuda_transport);
    } else if (scheme == "imex_bdf2") {
      solver_ = std::make_unique<alouette::ImexBdf2>(
          grid_, model, dt, mpi_comm, kind, execution, cuda_transport);
    } else {
      throw std::invalid_argument(
          "Solver: unknown scheme '" + scheme +
          "' (expected 'stabilized', 'abm', or 'imex_bdf2')");
    }
    alouette::python::liveObjectInc();
  }

  /// Destructor: decrements the live-object counter.
  ~PySolver() { alouette::python::liveObjectDec(); }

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
 * \brief Recover a derived field from the model using a legacy Solver.
 *        Defined in solver.cxx.
 *
 * Returns an owned numpy array (not a zero-copy view) because the model writes
 * into a local scratch Field. Raises ValueError when the model does not provide
 * `name`, or when the model's field count differs from the solver's (A04).
 *
 * \param model  The model whose derivedField to call.
 * \param name   The derived field's name (e.g. "mu" on a grand-potential
 *               model).
 * \param solver The Python Solver instance.
 * \return An owned numpy array of shape (Nz, Ny, Nx) with the derived
 *         field's values on this rank's local slab.
 */
pybind11::array_t<double> derivedField(const alouette::Model& model,
                                        const std::string& name,
                                        const PySolver& solver);

/**
 * \brief Look up a model by name in the generated registry.
 * \param name The declaration's `name` field.
 * \return The constructed model.
 * \throws std::invalid_argument If `name` is not a known model; the message
 *         lists the available names so the user can correct the typo. This
 *         mirrors the CLI's refusal (src/cli/main.cxx) so the two front-ends
 *         fail the same way.
 */
inline std::unique_ptr<alouette::Model> makeModelOrThrow(
    const std::string& name) {
  auto m = alouette::generated::makeModel(name);
  if (!m) {
    std::string msg = "unknown model name '" + name + "'. Available:";
    for (const auto& n : alouette::generated::modelNames()) {
      msg += " " + n;
    }
    throw std::invalid_argument(msg);
  }
  return m;
}

}  // namespace python
}  // namespace alouette
