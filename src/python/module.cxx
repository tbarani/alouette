// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file module.cxx
 * \brief The `alouette` Python module: the M8.1 Runtime surface and the
 *        model registry.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"

#include "python/bindings.h"
#include "core/MpiComm.h"
#include "free_energy_registry.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <mpi.h>

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace alouette {
namespace python {

namespace {

}  // namespace

void requireInit(const char* what) {
  int up = 0;
  MPI_Initialized(&up);
  if (up == 0) {
    throw std::runtime_error(
        std::string("alouette.") + what + " requires alouette.init() to be "
        "called first: MPI is not initialised, so there is no communicator "
        "or backend to use. Call alouette.init() (or mpi4py.MPI.Init()) "
        "before constructing solvers or accessing fields.");
  }
  // MPI is up, but that alone is not liveness: it may have been finalised
  // (MPI_Initialized stays true after MPI_Finalize -- measured), the
  // backend may have been torn down while foreign MPI stayed up, or --
  // foreign MPI with alouette.init() never called -- the backend may not
  // exist yet. In every such state the next MPI/Kokkos call is UB or an
  // abort, so refuse here (F11 of the 2026-10-18 audit). The
  // message must cover BOTH dead states truthfully: "was finalised" alone
  // would send a user who merely forgot alouette.init() to a fresh
  // process.
  if (!alouette::Runtime::usable()) {
    throw std::runtime_error(
        std::string("alouette.") + what +
        " requires a live alouette runtime, but this process has none: "
        "either alouette.init() was never called (call it -- it no-ops on "
        "an MPI the host already brought up) or the runtime was finalised "
        "or torn down. After alouette.finalize() a process cannot be "
        "re-initialised (Kokkos 4.7); run a fresh process.");
  }
}

}  // namespace python
}  // namespace alouette

namespace {

// The communicator as an MPI_Comm: the sanctioned void* <-> MPI_Comm
// boundary, the mirror of Runtime::mpi_comm's cast in the other
// direction.
MPI_Comm world() {
  return alouette::core::toMpiComm(alouette::Runtime::mpiComm());
}

}  // namespace

/// \cond
// Doxygen's C++ parser reads the PYBIND11_MODULE invocation as an
// undocumented function with undocumented parameters; the module
// documentation lives in m.doc() inside this block, which is what
// Python actually shows. Excluded deliberately, not suppressed: the
// block has no C++ doc surface to warn about.
PYBIND11_MODULE(_alouette, m) {
  m.doc() =
      "The alouette phase-field solver: SPMD, one interpreter per MPI "
      "rank.\n"
      "\n"
      "Every rank runs the SAME calls. A collective -- step(), lyapunov(), "
      "write(), saveCheckpoint(), ThermalCell.solve(), and the runtime "
      "calls here -- must be "
      "called by every rank, idle ranks included: branching around a "
      "collective deadlocks, and no binding can detect that. Branch only "
      "around the USE of return values:\n"
      "\n"
      "    alouette.init()\n"
      "    if alouette.rank() == 0:\n"
      "        print(alouette.size(), 'ranks')   # correct\n"
      "    # if alouette.rank() == 0: solver.step()   # deadlocks -- never\n"
      "\n"
      "Launch multi-rank runs with OMP_NUM_THREADS=1:\n"
      "    mpirun -x OMP_NUM_THREADS=1 -np 4 python script.py\n"
      "Kokkos' OpenMP backend otherwise starts one thread per core in EVERY "
      "rank, which thrashes instead of scaling.\n"
      "\n"
      "M8.1: the full surface -- Grid, Model, Solver, OutputSeries, plus "
      "the voxel input (readStructure, PhaseMap) and ThermalCell -- is "
      "in this build. See docs/DESIGN_M8_PYTHON.md and "
      "docs/DESIGN_VOXEL_INPUT.md (sec 10).";

  m.def(
      "deviceAvailable", []() { return alouette::Runtime::deviceCount() > 0; },
      "True when this build has GPU support and at least one GPU device is "
      "visible. Query-only: safe before init() and selects no device.");

  m.def(
      "cuda_available", []() { return alouette::Runtime::deviceCount() > 0; },
      "Compatibility alias for deviceAvailable().");

  const auto capabilities_fn = []() {
    py::dict result;
    const int count = alouette::Runtime::deviceCount();
#ifdef ALOUETTE_HAVE_GPU
    result["compiled"] = true;
#else
    result["compiled"] = false;
#endif
    result["deviceCount"] = count;
    result["configured"] = alouette::Runtime::deviceConfigured();
    if (alouette::Runtime::deviceConfigured()) {
      const auto placement = alouette::Runtime::devicePlacement();
      py::dict p;
      p["ordinal"] = placement.ordinal;
      p["local_rank"] = placement.local_rank;
      std::string uuid;
      constexpr char hex[] = "0123456789abcdef";
      for (unsigned char byte : placement.uuid) {
        uuid.push_back(hex[byte >> 4]);
        uuid.push_back(hex[byte & 0xf]);
      }
      p["uuid"] = uuid;
      result["placement"] = p;
    } else {
      result["placement"] = py::none();
    }
    return result;
  };
  m.def("deviceCapabilities", capabilities_fn,
        "Capability report: compiled-in GPU support, visible device count, and "
        "the explicit placement when configureDevice() has run. Query-only.");
  m.def("cuda_capabilities", capabilities_fn,
        "Compatibility alias for deviceCapabilities().");

  const auto configure_device_fn = [](bool allow_shared) {
    int mpi_up = 0;
    int mpi_down = 0;
    MPI_Initialized(&mpi_up);
    MPI_Finalized(&mpi_down);
    if (!mpi_up || mpi_down) {
      throw std::runtime_error(
          "alouette.configureDevice requires MPI to be initialized and not "
          "finalized (e.g. via mpi4py.MPI before alouette.init() installs "
          "the backend)");
    }
    const auto placement = alouette::Runtime::configureDevice(world(), allow_shared);
    py::dict result;
    result["ordinal"] = placement.ordinal;
    result["local_rank"] = placement.local_rank;
    std::string uuid;
    constexpr char hex[] = "0123456789abcdef";
    for (unsigned char byte : placement.uuid) {
      uuid.push_back(hex[byte >> 4]);
      uuid.push_back(hex[byte & 0xf]);
    }
    result["uuid"] = uuid;
    return result;
  };
  m.def("configureDevice", configure_device_fn, py::arg("allow_shared") = false,
        "Select and verify this rank's GPU device COLLECTIVELY. Must run after "
        "MPI is up and before alouette.init(); allow_shared=True permits the "
        "single-device shared-GPU correctness mode used by the GPU tests.");
  m.def("configureCuda", configure_device_fn, py::arg("allow_shared") = false,
        "Compatibility alias for configureDevice().");

  m.def(
      "init", []() { alouette::Runtime::init(); },
      "Initialise MPI (a no-op when it is already up, e.g. under mpi4py) "
      "and then the backend. Idempotent: a second call is a no-op. The "
      "no-argument C++ overload, because a Python process has no argv to "
      "forward.");

  m.def(
      "finalize", []() {
        // Strict finalize (design sec 4.4). Refuse while any Solver or
        // OutputSeries is alive; naming what is alive makes the bug
        // visible rather than papering over it. Foreign MPI (mpi4py, a
        // scheduler) is never torn down -- the ownership is tracked in
        // Runtime::init/finalize, not here.
        const int live = alouette::python::liveObjectCount();
        if (live > 0) {
          throw std::runtime_error(
              "alouette.finalize() refused: " + std::to_string(live) +
              " live Solver/OutputSeries/ThermalCell object(s) still held. "
              "Drop them "
              "(del s; del out) before finalising. Silently destroying them "
              "here would be a Kokkos-view-after-finalize UB.");
        }
        alouette::Runtime::finalize();
      },
      "Finalise the backend, then MPI -- only what init() itself started. "
      "Strict: refuses (RuntimeError) while any Solver, OutputSeries or "
      "ThermalCell is "
      "alive, naming the count. Idempotent; foreign MPI (mpi4py, a "
      "scheduler) is never torn down.");

  m.def(
      "rank",
      []() {
        alouette::python::requireInit("rank");
        int r = 0;
        MPI_Comm_rank(world(), &r);
        return r;
      },
      "This process' rank in MPI_COMM_WORLD. Refuses (RuntimeError) when "
      "the runtime is not live: not initialised (call init() first), or "
      "finalised -- MPI and/or the backend torn down -- in which case a "
      "fresh process is required.");

  m.def(
      "size",
      []() {
        alouette::python::requireInit("size");
        int s = 0;
        MPI_Comm_size(world(), &s);
        return s;
      },
      "The number of ranks in MPI_COMM_WORLD. Refuses (RuntimeError) when "
      "the runtime is not live: not initialised (call init() first), or "
      "finalised -- MPI and/or the backend torn down -- in which case a "
      "fresh process is required.");

  m.def(
      "modelNames",
      []() -> std::vector<std::string> {
        return alouette::generated::modelNames();
      },
      "Every free-energy model this build can construct, sorted -- one per "
      "declaration in free_energies/, from the generated registry.");

  // The Grid, Model and Solver classes are bound in their own TUs
  // (grid.cxx, model.cxx, solver.cxx). Each is a header-only block of
  // pybind11 class_<> bindings; including the headers here is enough to
  // register them with the module. This keeps each TU focused on one
  // class and avoids a single 1500-line PYBIND11_MODULE.
  // registerPySolver runs BEFORE bindModel because Model::derivedField
  // takes PySolver& in its signature and pybind11 needs the type
  // registered before any .def() can reference it.
  alouette::python::registerPySolver(m);
  alouette::python::bindGrid(m);
  alouette::python::bindVoxel(m);         // the Merope input path (no deps)
  alouette::python::bindThermalCell(m);  // after Grid: __init__ takes a Grid
  alouette::python::bindModel(m);
  alouette::python::bindThermalPhaseField(m);  // after Model
  alouette::python::bindFissionGas(m);          // after Model
  alouette::python::bindSolver(m);
  alouette::python::bindOutputSeries(m);
  alouette::python::bindMechanics(m);  // after Grid
  alouette::python::bindEquations(m);  // after Model, before setModel(SpectralModel)
  alouette::python::bindProblems(m);   // after Grid, Model, mechanics (ScalarMap)

  // Best-effort shutdown hook (docs/DESIGN_M8_PYTHON.md sec 4.4 rule 2).
  // Runs at interpreter exit. Finalises only when nothing is live:
  // destroying live objects at exit (or finalising Kokkos under a view
  // they still hold) is UB, so when objects ARE live this skips LOUDLY.
  // The alternatives at that point are a benign "MPI_Finalize was not
  // called" note (this path) or a crash (naive finalize), so skipping
  // is the correct trade. Runtime::finalize() itself only tears down
  // what Runtime::init() actually started -- foreign MPI (mpi4py, a
  // launcher) is never touched.
  py::module_::import("atexit")
      .attr("register")(py::cpp_function([]() {
        const int live = alouette::python::liveObjectCount();
        if (live > 0) {
          std::fprintf(
              stderr,
              "alouette: interpreter exiting with %d live "
              "Solver/OutputSeries/ThermalCell object(s); alouette.finalize() was "
              "skipped to avoid tearing down the runtime under objects "
              "that still hold it. Drop them before exit for a clean "
              "shutdown.\n",
              live);
          return;
        }
        alouette::Runtime::finalize();
      }));
}
/// \endcond
