// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file module.cxx
 * \brief The `alouette` Python module: the M8.1 Runtime surface and the
 *        model registry.
 * \author Tommaso Barani
 *
 * M8.1 expands the M8.0 stub (commit f7d5ac6) into the full Runtime
 * surface: init/finalize/rank/size and the model registry, plus the
 * strict finalize() that refuses while Solver/OutputSeries/ThermalCell
 * objects are
 * alive (docs/DESIGN_M8_PYTHON.md sec 4.4). The Grid, Model and Solver
 * classes are in their own TUs (grid.cxx, model.cxx, solver.cxx) and
 * bound via pybind11 cross-TU calls into the PYBIND11_MODULE block.
 *
 * The SPMD contract is inherited from the C++ side, not designed away:
 * the module docstring states it. `rank()`/`size()` are exposed so a
 * script can branch around the USE of return values, never around the
 * calls themselves -- a collective called on a subset of ranks
 * deadlocks, and no binding can detect that at a price worth paying
 * (docs/DESIGN_M8_PYTHON.md sec 4.6).
 *
 * `rank()`/`size()` refuse loudly (std::runtime_error -> RuntimeError)
 * when MPI is not initialised rather than reporting rank 0 of an
 * uninitialised world: "rank 0 of MPI_COMM_WORLD" and "no world at all"
 * are different states, and only one of them is usable. They also refuse
 * when the runtime is INITIALISED BUT DEAD: MPI_Initialized alone stays
 * true after MPI_Finalize (OpenMPI, measured) and stays true when a
 * foreign process owns MPI while our backend was torn down, so the guard
 * asks Runtime::usable() -- MPI up, MPI not finalised, backend alive.
 * Entering MPI after MPI_Finalize is an abort, not merely wrong
 * (measured: "MPI_Comm_rank() ... was called after MPI_FINALIZE" -> MPI
 * job abort). See F11 of docs/CODE_AUDIT_2026-10-18.md.
 *
 * This is the one TU where `mpi.h` enters the Python surface, via the
 * sanctioned void* <-> MPI_Comm boundary (`Runtime::mpi_comm`), exactly
 * as src/core/Runtime.cxx does. It is also the only place
 * <pybind11/...> enters this project (docs/DESIGN_M8_PYTHON.md sec
 * 4.1): alouette_core never sees it.
 */
#include "alouette/core/Runtime.h"

#include "bindings.h"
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

void require_init(const char* what) {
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
  // abort, so refuse here (F11 of docs/CODE_AUDIT_2026-10-18.md). The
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
  return reinterpret_cast<MPI_Comm>(alouette::Runtime::mpi_comm());
}

}  // namespace

/// \cond
// Doxygen's C++ parser reads the PYBIND11_MODULE invocation as an
// undocumented function with undocumented parameters; the module
// documentation lives in m.doc() inside this block, which is what
// Python actually shows. Excluded deliberately, not suppressed: the
// block has no C++ doc surface to warn about.
PYBIND11_MODULE(alouette, m) {
  m.doc() =
      "The alouette phase-field solver: SPMD, one interpreter per MPI "
      "rank.\n"
      "\n"
      "Every rank runs the SAME calls. A collective -- step(), lyapunov(), "
      "write(), save_checkpoint(), ThermalCell.solve(), and the runtime "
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
      "the voxel input (read_structure, PhaseMap) and ThermalCell -- is "
      "in this build. See docs/DESIGN_M8_PYTHON.md and "
      "docs/DESIGN_VOXEL_INPUT.md (sec 10).";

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
        const int live = alouette::python::live_object_count();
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
        alouette::python::require_init("rank");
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
        alouette::python::require_init("size");
        int s = 0;
        MPI_Comm_size(world(), &s);
        return s;
      },
      "The number of ranks in MPI_COMM_WORLD. Refuses (RuntimeError) when "
      "the runtime is not live: not initialised (call init() first), or "
      "finalised -- MPI and/or the backend torn down -- in which case a "
      "fresh process is required.");

  m.def(
      "model_names",
      []() -> std::vector<std::string> {
        return alouette::generated::model_names();
      },
      "Every free-energy model this build can construct, sorted -- one per "
      "declaration in free_energies/, from the generated registry.");

  // The Grid, Model and Solver classes are bound in their own TUs
  // (grid.cxx, model.cxx, solver.cxx). Each is a header-only block of
  // pybind11 class_<> bindings; including the headers here is enough to
  // register them with the module. This keeps each TU focused on one
  // class and avoids a single 1500-line PYBIND11_MODULE.
  // register_py_solver runs BEFORE bind_model because Model::derived_field
  // takes PySolver& in its signature and pybind11 needs the type
  // registered before any .def() can reference it.
  alouette::python::register_py_solver(m);
  alouette::python::bind_grid(m);
  alouette::python::bind_voxel(m);         // the Merope input path (no deps)
  alouette::python::bind_thermal_cell(m);  // after Grid: __init__ takes a Grid
  alouette::python::bind_model(m);
  alouette::python::bind_thermal_phase_field(m);  // after Model
  alouette::python::bind_fission_gas(m);          // after Model
  alouette::python::bind_solver(m);
  alouette::python::bind_output_series(m);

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
        const int live = alouette::python::live_object_count();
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
