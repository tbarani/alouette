// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file module.cxx
 * \brief The `alouette` Python module: the M8.0 stub Runtime surface.
 * \author Tommaso Barani
 *
 * Why this file exists. M8.0.3 is the build-wiring step of the Python
 * milestone: it proves in-tree that the pybind11 3.0.4 x Python 3.14.5 x
 * gcc 13.3 pairing -- first measured by the throwaway probe in
 * /tmp/opencode/m8probe/ -- builds, imports and runs under the spack-env
 * interpreter. The module deliberately exports only the Runtime surface
 * (`init`/`finalize`/`rank`/`size`) plus the generated model registry; the
 * real surface (Grid, Model, Solver, OutputSeries) is M8.1 and replaces this
 * stub (docs/DEVELOPMENT_PLAN.md sec M8, docs/DESIGN_M8_PYTHON.md sec 4.1).
 *
 * The SPMD contract is inherited from the C++ side, not designed away: the
 * module docstring states it. `rank()`/`size()` are exposed so a script can
 * branch around the USE of return values, never around the calls themselves
 * -- a collective called on a subset of ranks deadlocks, and no binding can
 * detect that at a price worth paying (docs/DESIGN_M8_PYTHON.md sec 4.6).
 *
 * `rank()`/`size()` refuse loudly (std::runtime_error -> RuntimeError) when
 * MPI is not initialised rather than reporting rank 0 of an uninitialised
 * world: "rank 0 of MPI_COMM_WORLD" and "no world at all" are different
 * states, and only one of them is usable. MPI_Initialized is the only
 * reliable probe -- MPI_Comm_rank on a down MPI is undefined, not merely
 * wrong.
 *
 * This is the one TU where `mpi.h` enters the Python surface, via the
 * sanctioned void* <-> MPI_Comm boundary (`Runtime::mpi_comm`), exactly as
 * src/core/Runtime.cxx does. It is also the only place <pybind11/...> enters
 * this project (docs/DESIGN_M8_PYTHON.md sec 4.1): alouette_core never sees
 * it.
 */
#include "alouette/core/Runtime.h"

#include "free_energy_registry.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <mpi.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace {

// The communicator as an MPI_Comm: the sanctioned void* <-> MPI_Comm
// boundary, the mirror of Runtime::mpi_comm's cast in the other direction.
MPI_Comm world() {
  return reinterpret_cast<MPI_Comm>(alouette::Runtime::mpi_comm());
}

// Refuse before there is a world to ask. MPI_Initialized, not
// MPI_Finalized: an initialised-then-finalised interpreter reports the
// former true and is still not usable.
void require_mpi() {
  int up = 0;
  MPI_Initialized(&up);
  if (up == 0) {
    throw std::runtime_error(
        "alouette rank()/size() require alouette.init() first: MPI is not "
        "initialised, so there is no communicator to ask. Call "
        "alouette.init() (or mpi4py.rc / MPI.Init()) before rank()/size().");
  }
}

// This process' rank in MPI_COMM_WORLD. Collective-free, but only
// meaningful once init() has run, hence the guard.
int rank() {
  require_mpi();
  int r = 0;
  MPI_Comm_rank(world(), &r);
  return r;
}

// The number of processes in MPI_COMM_WORLD.
int size() {
  require_mpi();
  int s = 0;
  MPI_Comm_size(world(), &s);
  return s;
}

}  // namespace

/// \cond
// Doxygen's C++ parser reads the PYBIND11_MODULE invocation as an undocumented
// function with undocumented parameters; the module documentation lives in
// m.doc() inside this block, which is what Python actually shows. Excluded
// deliberately, not suppressed: the block has no C++ doc surface to warn about.
PYBIND11_MODULE(alouette, m) {
  m.doc() =
      "The alouette phase-field solver: SPMD, one interpreter per MPI rank.\n"
      "\n"
      "Every rank runs the SAME calls. A collective -- step(), lyapunov(), "
      "write(), save_checkpoint() once the solver surface lands, and the "
      "runtime calls here -- must be called by every rank, idle ranks "
      "included: branching around a collective deadlocks, and no binding can "
      "detect that. Branch only around the USE of return values:\n"
      "\n"
      "    alouette.init()\n"
      "    if alouette.rank() == 0:\n"
      "        print(alouette.size(), 'ranks')   # correct\n"
      "    # if alouette.rank() == 0: alouette.step()   # deadlocks -- never\n"
      "\n"
      "Launch multi-rank runs with OMP_NUM_THREADS=1:\n"
      "    mpirun -x OMP_NUM_THREADS=1 -np 4 python script.py\n"
      "Kokkos' OpenMP backend otherwise starts one thread per core in EVERY "
      "rank, which thrashes instead of scaling.\n"
      "\n"
      "M8.0 stub: this release exports init/finalize/rank/size and the "
      "generated model registry only; the solver surface lands in M8.1.";

  m.def(
      "init", []() { alouette::Runtime::init(); },
      "Initialise MPI (a no-op when it is already up, e.g. under mpi4py) and "
      "then the backend. Idempotent: a second call is a no-op. The "
      "no-argument C++ overload, because a Python process has no argv to "
      "forward.");

  m.def(
      "finalize", []() { alouette::Runtime::finalize(); },
      "Finalise the backend, then MPI -- only what init() itself started. "
      "Idempotent; foreign MPI (mpi4py, a scheduler) is never torn down.");

  m.def("rank", &rank,
        "This process' rank in MPI_COMM_WORLD. Refuses (RuntimeError) when "
        "MPI is not initialised: call init() first.");

  m.def("size", &size,
        "The number of ranks in MPI_COMM_WORLD. Refuses (RuntimeError) when "
        "MPI is not initialised: call init() first.");

  m.def(
      "model_names",
      []() -> std::vector<std::string> {
        return alouette::generated::model_names();
      },
      "Every free-energy model this build can construct, sorted -- one per "
      "declaration in free_energies/, from the generated registry.");
}
/// \endcond
