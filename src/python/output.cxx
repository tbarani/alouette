// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file output.cxx
 * \brief The `alouette.OutputSeries` binding: ParaView snapshots from Python.
 * \author Tommaso Barani
 */
#include "alouette/io/Output.h"

#include "bindings.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace alouette {
namespace python {

/**
 * \brief Python-visible wrapper over OutputSeries.
 *
 * Owns the C++ series and remembers the Python solver it was built
 * from (the series borrows the solver's fields, so the solver must
 * stay alive -- enforced by keep_alive on the constructor). Counts
 * against the live-object counter so the strict finalize() refuses
 * while any series is alive.
 */
class PyOutputSeries {
 public:
  /**
   * \brief Construct the wrapper and the C++ series.
   * \param directory Output directory; created by OutputSeries.
   * \param label     Stem of the frame names and the collector.
   * \param solver    The Python solver whose grid/communicator/fields
   *                  the series is built from. Borrowed.
   * \param format    Exact output token: `ascii`, `binary`, or `hdf5`.
   * \param append    When true and the collector already exists, resume it
   *                  instead of truncating; a missing collector starts a new
   *                  series. Forwarded to the collective C++ constructor.
   * \param restart_time Optional cutoff time: when finite AND `append` is
   *                  true, prior collector entries with `time >=
   *                  restart_time` are dropped before the frame index is
   *                  resumed; non-finite values impose no cutoff. Ignored
   *                  unless appending.
   */
  PyOutputSeries(const std::string& directory, const std::string& label,
                 PySolver& solver, const std::string& format, bool append,
                 double restart_time)
      : solver_(&solver) {
    alouette::python::require_init("OutputSeries");
    const alouette::OutputFormat output_format =
        alouette::parse_output_format(format);
    // Build the borrowed-field views ONCE as a MEMBER: the model form of
    // OutputSeries::add_derived stores them by REFERENCE and requires
    // them to outlive the series (the header's own contract). A local
    // vector here would dangle inside the first write() -- it did, and
    // the smoke test segfaulted, which is how this comment got written.
    // Member order below is load-bearing: derived_views_ is declared
    // BEFORE series_, so it is destroyed AFTER it.
    for (int a = 0; a < solver.solver().n_fields(); ++a) {
      derived_views_.push_back(std::cref(solver.solver().field(a)));
    }
    // The solver's OWN communicator, so a solver on a subcommunicator writes
    // its mosaic over that communicator (the C++ API takes the same opaque
    // handle the solver resolves). append/restart_time forward directly to
    // the existing collective C++ constructor; no collector parsing or
    // frame-index logic is duplicated here.
    series_ = std::make_unique<alouette::OutputSeries>(
        directory, label,
        alouette::output_grid(solver.solver().grid()),
        solver.solver().mpi_comm(), output_format, append, restart_time);
    alouette::python::live_object_inc();
  }

  /// Destructor: decrements the live-object counter.
  ~PyOutputSeries() { alouette::python::live_object_dec(); }

  PyOutputSeries(const PyOutputSeries&) = delete;
  PyOutputSeries& operator=(const PyOutputSeries&) = delete;
  PyOutputSeries(PyOutputSeries&&) = delete;
  PyOutputSeries& operator=(PyOutputSeries&&) = delete;

  /**
   * \brief The wrapped C++ series.
   * \return Mutable reference.
   */
  alouette::OutputSeries& series() { return *series_; }
  /**
   * \brief The wrapped C++ series (const overload, for the read-only
   *        accessors: frame_path, collector_path, counts, ...).
   * \return Const reference.
   */
  const alouette::OutputSeries& series() const { return *series_; }
  /**
   * \brief The wrapping solver.
   * \return Mutable reference to the borrowed PySolver.
   */
  PySolver& solver() { return *solver_; }
  /**
   * \brief The wrapping solver (const overload).
   * \return Const reference to the borrowed PySolver.
   */
  const PySolver& solver() const { return *solver_; }

  /**
   * \brief The persistent borrowed-field views handed to the model form
   *        of add_derived (which stores them by reference).
   * \return Mutable reference to the view vector.
   */
  std::vector<std::reference_wrapper<const alouette::Field<double>>>&
  derived_views() {
    return derived_views_;
  }

 private:
  PySolver* solver_{nullptr};  ///< Borrowed; kept alive by keep_alive.
  /// Borrowed-field views; MUST outlive series_ (declared before it).
  std::vector<std::reference_wrapper<const alouette::Field<double>>>
      derived_views_;
  std::unique_ptr<alouette::OutputSeries> series_;  ///< Owned.
};

namespace {

/// Register a solver field (by index) under a label. Returns the series
/// for chaining, matching the C++ API.
PyOutputSeries& add_field(PyOutputSeries& s, const std::string& name, int a) {
  return (s.series().add(name, s.solver().solver().field(a)), s);
}

/// Register a model-derived array (e.g. "mu") under a label.
PyOutputSeries& add_derived_model(PyOutputSeries& s, const std::string& name,
                                  const alouette::Model& model) {
  // The views live in the wrapper (see the constructor comment): the C++
  // add_derived stores them by reference and they must outlive the series.
  s.series().add_derived(name, model, s.derived_views());
  return s;
}

/// Register a Python-callable provider under a label. The callable
/// receives this rank's zero-copy slab view and returns bool.
PyOutputSeries& add_derived_callable(PyOutputSeries& s,
                                     const std::string& name,
                                     const py::function& fn) {
  // A BORROWED handle to the wrapper, not an owning py::object: an
  // owning reference captured in this lambda would cycle
  // wrapper -> series -> provider -> wrapper and the strict finalize()'s
  // live-object counter would never see the wrapper dropped. A raw
  // handle is only dereferenced during write(), which cannot run after
  // the wrapper died (the wrapper owns the series).
  PyObject* self_ptr = py::cast(&s, py::return_value_policy::reference).ptr();
  // The provider is invoked from OutputSeries::write() with the GIL held
  // (v1 holds the GIL through write(), design sec 4.5). The view wraps
  // the series-owned buffer for THIS RANK's slab; the callable mutates
  // it in place and returns True to accept, False to refuse (which
  // makes write() throw a clear error, mirroring the C++ contract).
  s.series().add_derived(name, [fn, self_ptr](alouette::Field<double>& f) -> bool {
    // A03 (the 2026-11-09 audit): a Python callback that RAISES (or returns a
    // non-boolean, which makes rv.cast<bool>() throw py::cast_error) must not
    // unwind this rank alone. OutputSeries::write catches std::exception
    // inside its per-entry loop and reduces the verdict through
    // core::collective_failure; translating to std::runtime_error here keeps
    // the Python exception's text in the coordinated message and clears the
    // Python error indicator before the C++ core sees it.
    try {
      const std::array<int, 3> shape3 = f.shape3();
      // The base object is LOAD-BEARING: pybind11's numpy.h copies when
      // no base is given (the array would have to own its data), which
      // silently discarded every callable write: frames carried tau=0
      // until m8.io_from_python caught it. With a base, the array wraps
      // the buffer without copying. The base also keeps the wrapper (and
      // hence the refreshed buffer) alive for the view's lifetime; the
      // callable must not retain the view beyond the call (documented in
      // the method docstring).
      py::array_t<double> view(
          {static_cast<py::ssize_t>(shape3[2]),
           static_cast<py::ssize_t>(shape3[1]),
           static_cast<py::ssize_t>(shape3[0])},
          f.host_data(), py::handle(self_ptr));
      py::object rv = fn(view);
      return rv.cast<bool>();
    } catch (const std::exception& error) {
      throw std::runtime_error("the Python provider raised " +
                               std::string(error.what()));
    }
  });
  return s;
}

}  // namespace

/**
 * \brief Register the `alouette.OutputSeries` class with pybind11.
 * \param m The pybind11 module to register the class on.
 */
void bind_output_series(py::module_& m) {
  py::class_<PyOutputSeries>(
      m, "OutputSeries",
      "A time series of ParaView snapshots. Construct with the solver "
      "(the grid and communicator are derived from it, so the wrong grid "
      "cannot be passed). add(name, index) registers a solver field; "
      "add_derived(name, model) registers a model-derived array; "
      "add_derived(name, callable) registers a Python-callable provider "
      "that receives the zero-copy slab view and returns bool. write(t) "
      "is COLLECTIVE. v1: no stale arrays -- derived buffers are "
      "refreshed by write() itself.")
      .def(py::init<const std::string&, const std::string&, PySolver&,
                    const std::string&, bool, double>(),
           py::arg("directory"), py::arg("label"), py::arg("solver"),
           py::arg("format") = "ascii", py::arg("append") = false,
           py::arg("restart_time") =
               std::numeric_limits<double>::quiet_NaN(),
           py::keep_alive<1, 4>(),  // series (self) keeps solver alive
           "Open a snapshot series. `directory` is created if missing; "
           "`label` names the frames and collector. `format` is exactly "
           "'ascii', 'binary', or 'hdf5' (default 'ascii'). Construction is "
           "COLLECTIVE. `append=True` resumes an existing collector instead "
           "of truncating it (a missing collector starts a new series); "
           "`restart_time` is a cutoff that applies ONLY when appending: "
           "when finite, prior entries with time >= restart_time are "
           "dropped, and non-finite values (NaN, inf) impose no cutoff.")
      .def("add", &add_field, py::arg("name"), py::arg("index"),
           "Register solver field `index` under `name`. Returns the "
           "series for chaining. At least one ordinary field must be "
           "registered before add_derived.")
      .def("add_derived", &add_derived_model, py::arg("name"), py::arg("model"),
           py::keep_alive<1, 3>(),  // series keeps model alive
           "Register a model-derived array (e.g. 'mu') under `name`, "
           "recomputed by every write(). Raises ValueError if the model "
           "does not provide that name.")
      .def("add_derived", &add_derived_callable, py::arg("name"),
           py::arg("callable"),
           "Register a Python-callable provider under `name`. The "
           "callable receives this rank's zero-copy (Nz, Ny, Nx) slab "
           "view, mutates it in place, and returns bool (False refuses "
           "the write). Called on every rank at every write().")
      .def("write", [](PyOutputSeries& s, double t) { s.series().write(t); },
           py::arg("time"),
           "COLLECTIVE. Write one frame at time `t` and append it to the "
           "collector. Derived providers are called first.")
      .def("write", [](PyOutputSeries& s) { s.series().write(); },
           "COLLECTIVE. Write one frame, using the frame index as the "
           "time.")
      .def("frame_path", [](const PyOutputSeries& s, int frame) {
             return s.series().frame_path(frame); },
           py::arg("frame"),
           "Path of that frame's file (.vti, .pvti, or .h5).")
      .def("collector_path",
           [](const PyOutputSeries& s) { return s.series().collector_path(); },
           "Path of the .pvd or .xmf collector.")
      .def("directory",
           [](const PyOutputSeries& s) -> const std::string& {
             return s.series().directory(); },
           py::return_value_policy::reference_internal,
           "The output directory.")
      .def("label",
           [](const PyOutputSeries& s) -> const std::string& {
             return s.series().label(); },
           py::return_value_policy::reference_internal,
           "The series label (frame stem).")
      .def("frame_count",
           [](const PyOutputSeries& s) { return s.series().frame_count(); },
           "Number of frames written so far.")
      .def("field_count",
           [](const PyOutputSeries& s) { return s.series().field_count(); },
           "Number of registered arrays.");
}

}  // namespace python
}  // namespace alouette
