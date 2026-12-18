// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_checkpoint.cxx
 * \brief M2 deliverable: checkpoint / restart.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"
#include "free_energy_grain_growth.h"
#include "free_energy_spinodal_ch.h"

// The malformed-fixture cases craft corrupted checkpoints directly, so this
// target links HDF5 (alouette_core links it PRIVATE). See tests/CMakeLists.txt.
#include <hdf5.h>
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gold.h"

namespace {

constexpr int kN = 64;
constexpr double kL = 32.0;
constexpr double kDt = 0.05;
constexpr int kSteps = 200;
constexpr int kHalf = kSteps / 2;

// Deterministic, decomposition-independent IC: the value at global (i, j)
// depends only on (i, j), so any pencil layout fills the same global field.
double noise_at(int i, int j) {
  unsigned int h = 0x9E3779B9u;
  h ^= static_cast<unsigned int>(i) * 0x85EBCA6Bu;
  h ^= static_cast<unsigned int>(j) * 0xC2B2AE35u;
  h *= 0x27D4EB2Fu;
  h ^= h >> 15;
  return -0.05 + 0.10 * (static_cast<double>(h & 0xFFFFFFu) / 16777216.0);
}

void init_ic(alouette::StabilizedSemiImplicit& s) {
  const int y0 = s.local_y0();
  const int x0 = s.local_x0();
  const int nx = s.field(0).extent(0);
  const int ny = s.field(0).extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      s.field(0).host(i, j) = noise_at(x0 + i, y0 + j);
    }
  }
}

// Global statistics of the current state. All reductions are global
// (AGENTS.md rule 8).
struct Sig {
  double mean{0.0};
  double l2{0.0};
  double moment{0.0};  // position-sensitive: catches layout/offset bugs
  double energy{0.0};
  double time{0.0};
};

Sig measure(alouette::StabilizedSemiImplicit& s) {
  const alouette::Field<double>& phi = s.field(0);
  const int nx = phi.extent(0);
  const int ny = phi.extent(1);
  const int x0 = s.local_x0();
  const int y0 = s.local_y0();

  double l_sum = 0.0, l_l2 = 0.0, l_mom = 0.0;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double v = phi.host(i, j);
      const int gx = x0 + i;
      const int gy = y0 + j;
      l_sum += v;
      l_l2 += v * v;
      l_mom += v * std::sin(2.0 * M_PI *
                                (static_cast<double>(gx) +
                                 2.0 * static_cast<double>(gy)) /
                                static_cast<double>(kN) +
                            0.7);
    }
  }
  Sig st;
  const double cells = static_cast<double>(kN) * kN;
  MPI_Allreduce(&l_sum, &st.mean, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  st.mean /= cells;
  double l2 = 0.0;
  MPI_Allreduce(&l_l2, &l2, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  st.l2 = std::sqrt(l2 / cells);
  MPI_Allreduce(&l_mom, &st.moment, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  st.moment /= cells;
  st.energy = s.lyapunov();
  st.time = s.time();
  return st;
}

// Largest relative difference between two signatures.
double sig_diff(const Sig& a, const Sig& b) {
  const double d[] = {std::abs(a.mean - b.mean), std::abs(a.l2 - b.l2),
                      std::abs(a.moment - b.moment),
                      std::abs(a.energy - b.energy),
                      std::abs(a.time - b.time)};
  const double s[] = {std::abs(a.mean), std::abs(a.l2), std::abs(a.moment),
                      std::abs(a.energy), std::abs(a.time)};
  double worst = 0.0;
  for (int i = 0; i < 5; ++i) {
    const double scale = std::max(s[i], 1e-30);
    worst = std::max(worst, d[i] / scale);
  }
  return worst;
}

/**
 * \brief Refuse a save that did not land atomically at `path`.
 *
 * A09 of the 2026-11-09 audit: the writer creates `path + ".tmp"`, closes
 * every handle, and renames the temporary over `path`. A successful save must
 * therefore leave the destination in place and NO temporary behind. The
 * filesystem is shared by the ranks, so every rank observes the same files.
 *
 * \param path  The checkpoint path that was just written.
 * \param label The scenario, for the message.
 * \return 0 when the destination exists and no `.tmp` remains, 1 otherwise.
 */
int check_atomic_artifacts(const std::string& path, const char* label) {
  const std::string tmp = path + ".tmp";
  bool ok = true;
  if (!std::filesystem::exists(path)) {
    std::fprintf(stderr, "FAIL: %s: %s was not written\n", label,
                 path.c_str());
    ok = false;
  }
  if (std::filesystem::exists(tmp)) {
    std::fprintf(stderr, "FAIL: %s: the temporary %s was left behind\n",
                 label, tmp.c_str());
    ok = false;
  }
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (ok && rank == 0) {
    std::printf("  %s: %s exists, no .tmp remains\n", label, path.c_str());
  }
  return ok ? 0 : 1;
}

// Advance `s` from the deterministic IC by `steps` steps.
void advance_from_ic(alouette::StabilizedSemiImplicit& s, int steps) {
  init_ic(s);
  for (int n = 0; n < steps; ++n) {
    s.step();
  }
}

// ---- byte-exact state comparison -------------------------------------------
//
// The aggregate signatures are the historical check; these give the audit's
// verification-gap observation teeth: restart equality is a BYTE comparison of
// every local slab, not a tolerance on three reduced moments.

int rank0() {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  return rank;
}

// A byte-exact copy of one field's local slab.
std::vector<double> slab_copy(const alouette::Field<double>& f) {
  const std::size_t cells = static_cast<std::size_t>(f.extent(0)) *
                            static_cast<std::size_t>(f.extent(1)) *
                            static_cast<std::size_t>(f.extent(2));
  std::vector<double> slab(cells);
  if (cells > 0) {
    std::memcpy(slab.data(), f.host_data(), cells * sizeof(double));
  }
  return slab;
}

// A byte-exact copy of this rank's whole solver state: every local slab plus
// the clock. Also used to prove that a REFUSED load changed nothing.
struct StateSnapshot {
  std::vector<std::vector<double>> slabs;
  double time{0.0};
};

StateSnapshot snapshot(const alouette::StabilizedSemiImplicit& s) {
  StateSnapshot snap;
  snap.time = s.time();
  for (int a = 0; a < s.n_fields(); ++a) {
    snap.slabs.push_back(slab_copy(s.field(a)));
  }
  return snap;
}

// Bytes in which two solvers' local slabs differ, summed over every field.
// Negative means "not comparable" (different field counts or slab shapes).
long long slab_byte_diff(const alouette::StabilizedSemiImplicit& a,
                         const alouette::StabilizedSemiImplicit& b) {
  if (a.n_fields() != b.n_fields()) {
    return -1;
  }
  long long bad = 0;
  for (int f = 0; f < a.n_fields(); ++f) {
    const std::vector<double> va = slab_copy(a.field(f));
    const std::vector<double> vb = slab_copy(b.field(f));
    if (va.size() != vb.size()) {
      return -1;
    }
    const unsigned char* pa =
        reinterpret_cast<const unsigned char*>(va.data());
    const unsigned char* pb =
        reinterpret_cast<const unsigned char*>(vb.data());
    for (std::size_t i = 0; i < va.size() * sizeof(double); ++i) {
      if (pa[i] != pb[i]) {
        ++bad;
      }
    }
  }
  return bad;
}

// Per-field byte differences between a solver and an earlier snapshot, plus
// whether the clock moved. All-zero fields with an identical clock is exactly
// "the refusal changed nothing".
struct StateDiff {
  std::vector<long long> fields;
  bool time_same{false};
  long long total() const {
    long long sum = 0;
    for (long long v : fields) {
      sum += v;
    }
    return sum;
  }
};

StateDiff diff_state(const alouette::StabilizedSemiImplicit& s,
                     const StateSnapshot& snap) {
  StateDiff d;
  d.time_same = (s.time() == snap.time);
  const std::size_t n =
      std::min(static_cast<std::size_t>(s.n_fields()), snap.slabs.size());
  for (std::size_t a = 0; a < n; ++a) {
    const std::vector<double> now = slab_copy(s.field(static_cast<int>(a)));
    const std::vector<double>& was = snap.slabs[a];
    long long bad = 0;
    if (now.size() != was.size()) {
      bad = -1;
    } else {
      const unsigned char* pn =
          reinterpret_cast<const unsigned char*>(now.data());
      const unsigned char* pw =
          reinterpret_cast<const unsigned char*>(was.data());
      for (std::size_t i = 0; i < now.size() * sizeof(double); ++i) {
        if (pn[i] != pw[i]) {
          ++bad;
        }
      }
    }
    d.fields.push_back(bad);
  }
  return d;
}

// The shared comparison tail: aggregate signatures AND raw-slab bytes between
// an uninterrupted reference solver and a restarted one.
int report_restart_match(alouette::StabilizedSemiImplicit& ref,
                         alouette::StabilizedSemiImplicit& restarted,
                         const char* label, const char* signature_gold,
                         const char* bytes_gold) {
  const Sig a = measure(ref);
  const Sig b = measure(restarted);
  const double diff = sig_diff(a, b);

  // Per-rank local slabs, ALL fields: sum the differing bytes over the
  // communicator (rule 8: global reduction, never a per-rank sum).
  long long bad_local = slab_byte_diff(ref, restarted);
  long long bad = 0;
  MPI_Allreduce(&bad_local, &bad, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

  int rc = 0;
  if (rank0() == 0) {
    std::printf("  %s: t=%.17g  uninterrupted l2=%.17g  restart l2=%.17g  "
                "maxdiff=%.3e  bytes_differing=%lld\n",
                label, a.time, a.l2, b.l2, diff, bad);
    rc |= gold::check_abs(signature_gold, diff, 0.0, 1e-12);
    rc |= gold::check_abs(bytes_gold, static_cast<double>(bad), 0.0, 0.0);
    if (diff > 1e-12 || bad != 0) {
      std::fprintf(stderr,
                   "FAIL: %s restart differs (maxdiff=%.3e, %lld bytes)\n",
                   label, diff, bad);
      rc |= 1;
    }
  }
  int rc_all = 0;
  MPI_Allreduce(&rc, &rc_all, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  return rc_all;
}

// Scenario: uninterrupted vs checkpoint-restart, at THIS rank count. Both the
// aggregate signatures AND every local slab byte are compared.
int worker_self(const std::string& path) {
  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);

  alouette::StabilizedSemiImplicit ref(grid, model, kDt);
  advance_from_ic(ref, kSteps);

  alouette::StabilizedSemiImplicit restarted(grid, model, kDt);
  {
    alouette::StabilizedSemiImplicit half(grid, model, kDt);
    advance_from_ic(half, kHalf);
    half.save_checkpoint(path);
    // A09: the save lands at `path` and leaves no temporary behind.
    const int atomic = check_atomic_artifacts(path, "self");
    if (atomic != 0) {
      return 1;
    }
  }
  restarted.load_checkpoint(path);
  for (int n = 0; n < kSteps - kHalf; ++n) {
    restarted.step();
  }
  return report_restart_match(ref, restarted, "self",
                              "checkpoint.self.maxdiff",
                              "checkpoint.self.byte_equal");
}

// Scenario: finish a run from a checkpoint that was written by a DIFFERENT
// rank count.
int worker_read(const std::string& path) {
  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);

  alouette::StabilizedSemiImplicit ref(grid, model, kDt);
  advance_from_ic(ref, kSteps);

  alouette::StabilizedSemiImplicit restarted(grid, model, kDt);
  restarted.load_checkpoint(path);
  for (int n = 0; n < kSteps - kHalf; ++n) {
    restarted.step();
  }
  return report_restart_match(ref, restarted, "cross-np read",
                              "checkpoint.crossnp.maxdiff",
                              "checkpoint.crossnp.byte_equal");
}

// Scenario (A09 of the 2026-11-09 audit): save over an existing valid file.
// The second save must replace the destination atomically (no .tmp left), and
// loading it must reproduce the SECOND state, not the first.
int worker_overwrite(const std::string& path) {
  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);
  alouette::StabilizedSemiImplicit s(grid, model, kDt);
  advance_from_ic(s, kHalf);
  s.save_checkpoint(path);
  const Sig first = measure(s);
  int rc = check_atomic_artifacts(path, "first save");

  for (int n = 0; n < kHalf; ++n) {
    s.step();
  }
  s.save_checkpoint(path);
  const Sig second = measure(s);
  rc |= check_atomic_artifacts(path, "overwrite");

  alouette::StabilizedSemiImplicit loaded(grid, model, kDt);
  loaded.load_checkpoint(path);
  const Sig reloaded = measure(loaded);
  const double diff = sig_diff(second, reloaded);
  const long long bad = slab_byte_diff(s, loaded);

  int rc_all = 0;
  MPI_Allreduce(&rc, &rc_all, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (rank0() == 0) {
    std::printf("  overwrite: t=%.17g (first) -> %.17g (second) -> %.17g "
                "(reloaded), maxdiff=%.3e, bytes_differing=%lld\n",
                first.time, second.time, reloaded.time, diff, bad);
  }
  int verdict = 0;
  if (rank0() == 0) {
    verdict |= gold::check("overwrite.second_time", second.time,
                           static_cast<double>(2 * kHalf) * kDt, 1e-12);
    verdict |= gold::check_abs("overwrite.reload_maxdiff", diff, 0.0, 1e-12);
    verdict |= gold::check_abs("overwrite.reload_byte_equal",
                               static_cast<double>(bad), 0.0, 0.0);
    if (!(second.time > first.time)) {
      std::fprintf(stderr,
                   "FAIL: the second save did not advance the checkpoint\n");
      verdict |= 1;
    }
  }
  int verdict_all = 0;
  MPI_Allreduce(&verdict, &verdict_all, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  return rc_all | verdict_all;
}

// Scenario: write a checkpoint at the halfway point (used to feed worker_read
// at a different np).
int worker_write(const std::string& path) {
  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);
  alouette::StabilizedSemiImplicit s(grid, model, kDt);
  init_ic(s);
  for (int n = 0; n < kHalf; ++n) {
    s.step();
  }
  s.save_checkpoint(path);
  if (rank0() == 0) {
    std::printf("  wrote %s at t=%.17g\n", path.c_str(), s.time());
  }
  return 0;
}

// Negative control: a checkpoint whose global grid does not match the running
// grid must be refused.
int worker_badgrid(const std::string& path) {
  int rc = 0;
  if (rank0() == 0) {
    std::printf("  badgrid: expecting a refusal for %s\n", path.c_str());
  }
  try {
    alouette::generated::FreeEnergy_double_well_ch model;
    // Different Nx from the checkpoint's 64x64.
    alouette::SpectralGrid2D grid(32, kN, kL, kL);
    alouette::StabilizedSemiImplicit s(grid, model, kDt);
    s.load_checkpoint(path);
    rc = 1;
    if (rank0() == 0) {
      std::fprintf(stderr,
                   "FAIL: a mismatched checkpoint was accepted silently\n");
    }
  } catch (const std::exception& e) {
    if (rank0() == 0) {
      std::printf("  badgrid: refused as expected (%s)\n", e.what());
    }
  }
  int rc_all = 0;
  MPI_Allreduce(&rc, &rc_all, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  return rc_all;
}

// ---- corrupted-fixture crafting (audit F08) --------------------------------
//
// Building a malformed checkpoint is the only thing in this suite that needs
// the HDF5 C API directly, which is why tests/CMakeLists.txt links HDF5 into
// THIS target. Every id below is owned by H5Handle, with the same
// explicit-closer RAII the library uses in src/io/Checkpoint.cxx: HDF5 needs a
// different closer per kind (H5Fclose / H5Sclose / H5Aclose), and no naked
// hid_t may survive a throw.

class H5Handle {
 public:
  H5Handle() = default;
  H5Handle(hid_t id, herr_t (*closer)(hid_t)) : id_(id), closer_(closer) {}
  ~H5Handle() { close(); }
  H5Handle(const H5Handle&) = delete;
  H5Handle& operator=(const H5Handle&) = delete;
  H5Handle(H5Handle&& o) noexcept : id_(o.id_), closer_(o.closer_) {
    o.id_ = -1;
    o.closer_ = nullptr;
  }
  H5Handle& operator=(H5Handle&& o) noexcept {
    if (this != &o) {
      close();
      id_ = o.id_;
      closer_ = o.closer_;
      o.id_ = -1;
      o.closer_ = nullptr;
    }
    return *this;
  }
  hid_t get() const { return id_; }
  bool valid() const { return id_ >= 0; }
  void close() {
    if (id_ >= 0 && closer_ != nullptr) {
      closer_(id_);
    }
    id_ = -1;
    closer_ = nullptr;
  }

 private:
  hid_t id_{-1};
  herr_t (*closer_)(hid_t){nullptr};
};

void h5_ok(herr_t status, const char* what) {
  if (status < 0) {
    throw std::runtime_error(std::string("fixture crafting: ") + what);
  }
}

H5Handle h5_take(hid_t id, herr_t (*closer)(hid_t), const char* what) {
  H5Handle h(id, closer);
  if (!h.valid()) {
    throw std::runtime_error(std::string("fixture crafting: ") + what);
  }
  return h;
}

// Reopen a checkpoint for in-place corruption with the SERIAL HDF5 API (the
// file was written and closed with the parallel one; the format is the same).
H5Handle h5_fopen_rw(const std::string& path) {
  return h5_take(H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose,
                 ("cannot reopen " + path).c_str());
}

// Rewrite the scalar `name` attribute as `n` integers in a rank-1 dataspace:
// the memory-safety case. A pre-fix H5Aread writes 4*n bytes into the 4-byte
// scalar destination. The FIRST value is the true one on purpose, so the only
// pre-fix symptom is the overrun, not a wrong number.
void craft_multi_int_attr(const std::string& path, const char* name, int n,
                          int first_value) {
  H5Handle file = h5_fopen_rw(path);
  h5_ok(H5Adelete(file.get(), name), "delete the scalar attribute");
  const hsize_t dims[1] = {static_cast<hsize_t>(n)};
  H5Handle space = h5_take(H5Screate_simple(1, dims, nullptr), H5Sclose,
                           "create the malformed dataspace");
  H5Handle attr =
      h5_take(H5Acreate2(file.get(), name, H5T_NATIVE_INT, space.get(),
                         H5P_DEFAULT, H5P_DEFAULT),
              H5Aclose, "create the malformed attribute");
  std::vector<int> values(static_cast<std::size_t>(n), 7);
  values[0] = first_value;
  h5_ok(H5Awrite(attr.get(), H5T_NATIVE_INT, values.data()),
        "write the malformed attribute");
}

// `name` stored as a FLOAT holding the CORRECT value: pre-fix HDF5 converts it
// silently and the restart succeeds; the type-class check refuses it.
void craft_double_typed_attr(const std::string& path, const char* name,
                             double value) {
  H5Handle file = h5_fopen_rw(path);
  h5_ok(H5Adelete(file.get(), name), "delete the integer attribute");
  H5Handle space = h5_take(H5Screate(H5S_SCALAR), H5Sclose,
                           "create a scalar dataspace");
  H5Handle attr =
      h5_take(H5Acreate2(file.get(), name, H5T_NATIVE_DOUBLE, space.get(),
                         H5P_DEFAULT, H5P_DEFAULT),
              H5Aclose, "create the wrongly typed attribute");
  h5_ok(H5Awrite(attr.get(), H5T_NATIVE_DOUBLE, &value),
        "write the wrongly typed attribute");
}

// A perfect file with one non-finite scalar: `time` = NaN was accepted
// silently before the fix; `lx` = inf was caught only incidentally, by the
// grid comparison.
void overwrite_double_attr(const std::string& path, const char* name,
                           double value) {
  H5Handle file = h5_fopen_rw(path);
  H5Handle attr =
      h5_take(H5Aopen(file.get(), name, H5P_DEFAULT), H5Aclose,
              ("open attribute " + std::string(name)).c_str());
  h5_ok(H5Awrite(attr.get(), H5T_NATIVE_DOUBLE, &value),
        "overwrite the double attribute");
}

void delete_dataset(const std::string& path, const char* name) {
  H5Handle file = h5_fopen_rw(path);
  h5_ok(H5Ldelete(file.get(), name, H5P_DEFAULT), "delete the dataset");
}

// ---- audit F09: transactional refusals -------------------------------------

// Fill every field of an AC solver with a deterministic state. The four
// grain-growth fields get different values, so a partially read dataset is
// visible as a per-field byte difference.
void fill_ac_state(alouette::StabilizedSemiImplicit& s, double base) {
  for (int a = 0; a < s.n_fields(); ++a) {
    const int nx = s.field(a).extent(0);
    const int ny = s.field(a).extent(1);
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        s.field(a).host(i, j) = base + 0.25 * (a + 1) + noise_at(i, j);
      }
    }
  }
}

// Scenario: a checkpoint from model A loaded into a solver of model B must be
// refused with every field and the clock untouched. Pre-fix the datasets were
// read into the live fields BEFORE the model check fired, so the fields were
// mutated and the clock was left behind: new data, old time.
int worker_wrongmodel(const std::string& path) {
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);
  {
    alouette::generated::FreeEnergy_double_well_ch model_a;
    alouette::StabilizedSemiImplicit s(grid, model_a, kDt);
    init_ic(s);
    for (int n = 0; n < kHalf; ++n) {
      s.step();
    }
    s.save_checkpoint(path);
  }

  alouette::generated::FreeEnergy_spinodal_ch model_b;
  alouette::StabilizedSemiImplicit s(grid, model_b, kDt);
  for (int j = 0; j < s.field(0).extent(1); ++j) {
    for (int i = 0; i < s.field(0).extent(0); ++i) {
      s.field(0).host(i, j) = 0.75 + noise_at(i, j);
    }
  }
  const StateSnapshot before = snapshot(s);
  bool refused = false;
  std::string message;
  try {
    s.load_checkpoint(path);
  } catch (const std::exception& e) {
    refused = true;
    message = e.what();
  }
  const StateDiff d = diff_state(s, before);

  int rc = 0;
  if (rank0() == 0) {
    std::printf("  wrongmodel: refused=%s bytes_changed=%lld clock_same=%s\n"
                "              message: %s\n",
                refused ? "yes" : "NO", d.total(), d.time_same ? "yes" : "no",
                message.c_str());
    if (!refused) {
      std::fprintf(stderr, "FAIL: a wrong-model checkpoint was accepted\n");
      rc |= 1;
    }
    if (d.total() != 0 || !d.time_same) {
      std::fprintf(stderr,
                   "FAIL: the refused load mutated the solver (bytes=%lld, "
                   "clock_same=%s)\n",
                   d.total(), d.time_same ? "yes" : "no");
      rc |= 1;
    }
  }
  int rc_all = 0;
  MPI_Allreduce(&rc, &rc_all, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  return rc_all;
}

// Scenario: every malformed-file case in one worker. A valid checkpoint is
// written, rank 0 corrupts it with the HDF5 C API, and a fresh solver in a
// DIFFERENT state tries to load it: the load must be refused cleanly and the
// state (all field bytes and the clock) must be byte-identical afterwards.
// grain_growth has FOUR fields, which the missing-dataset case needs: with
// only one dataset there is nothing a partial read could leave behind.
int worker_malformed(const std::string& mode, const std::string& path) {
  alouette::generated::FreeEnergy_grain_growth model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);

  {
    alouette::StabilizedSemiImplicit w(grid, model, kDt);
    fill_ac_state(w, -0.3);
    for (int n = 0; n < 3; ++n) {
      w.step();
    }
    w.save_checkpoint(path);
  }

  if (rank0() == 0) {
    if (mode == "badattr_multi") {
      // nz is 1 on this 2-D grid; three elements make the attribute malformed.
      craft_multi_int_attr(path, "nz", 3, 1);
    } else if (mode == "badattr_type") {
      craft_double_typed_attr(path, "nx", static_cast<double>(kN));
    } else if (mode == "badattr_lx_inf") {
      overwrite_double_attr(path, "lx",
                            std::numeric_limits<double>::infinity());
    } else if (mode == "badattr_time_nan") {
      overwrite_double_attr(path, "time",
                            std::numeric_limits<double>::quiet_NaN());
    } else if (mode == "badmissing") {
      delete_dataset(path, "u1");
    } else {
      throw std::runtime_error("unknown malformed case " + mode);
    }
  }
  // The file is shared, so it must be fully crafted before any rank reads it.
  // (Crafting runs on rank 0 only: a serial reopen is not MPI-collective.)
  MPI_Barrier(MPI_COMM_WORLD);

  alouette::StabilizedSemiImplicit s(grid, model, kDt);
  fill_ac_state(s, 0.4);  // deliberately different from the file's state
  const StateSnapshot before = snapshot(s);
  bool refused = false;
  std::string message;
  try {
    s.load_checkpoint(path);
  } catch (const std::exception& e) {
    refused = true;
    message = e.what();
  }
  const StateDiff d = diff_state(s, before);

  int rc = 0;
  if (rank0() == 0) {
    std::printf("  %s: refused=%s bytes_changed=%lld clock_same=%s\n"
                "              message: %s\n",
                mode.c_str(), refused ? "yes" : "NO", d.total(),
                d.time_same ? "yes" : "no", message.c_str());
    if (!refused) {
      std::fprintf(stderr, "FAIL: a malformed checkpoint was accepted\n");
      rc |= 1;
    }
    if (d.total() != 0 || !d.time_same) {
      std::fprintf(stderr, "FAIL: the failed load mutated the solver "
                           "(per-field bytes:");
      for (long long v : d.fields) {
        std::fprintf(stderr, " %lld", v);
      }
      std::fprintf(stderr, ")\n");
      rc |= 1;
    }
  }
  int rc_all = 0;
  MPI_Allreduce(&rc, &rc_all, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  return rc_all;
}

// Scenario: ABM restart fidelity. The extrapolation history is deliberately NOT
// part of the checkpoint (see AdamsBashforthMoulton::load_checkpoint -- Nhat =
// P_a*FFT(n_a) with P_a = -M k^2 is not invertible, so it cannot be recovered
// from a stored state). A restarted order>1 ABM run therefore re-initialises the
// multistep scheme and is close to, but NOT bit-identical to, the uninterrupted
// run. This mode MEASURES the deviation and records it, so the limitation has a
// number attached instead of a hand-wave.
int worker_abm(const std::string& path) {
  constexpr int kOrder = 2;
  auto run = [&](bool split) {
    alouette::generated::FreeEnergy_double_well_ch model;
    alouette::SpectralGrid2D grid(kN, kN, kL, kL);
    auto make = [&]() {
      auto s = std::make_unique<alouette::AdamsBashforthMoulton>(grid, model, kDt);
      s->set_predictor_order(kOrder);
      s->set_corrector_steps(0);
      return s;
    };
    if (!split) {
      auto s = make();
      init_ic(*s);
      for (int n = 0; n < kSteps; ++n) s->step();
      return measure(*s);
    }
    {
      auto s = make();
      init_ic(*s);
      for (int n = 0; n < kHalf; ++n) s->step();
      s->save_checkpoint(path);
    }
    auto s = make();
    alouette::CheckpointRestartOptions options;
    options.allow_history_reset = true;
    s->load_checkpoint(path, options);
    for (int n = 0; n < kSteps - kHalf; ++n) s->step();
    return measure(*s);
  };
  const Sig a = run(false);
  const Sig b = run(true);
  const double diff = sig_diff(a, b);
  if (rank0() == 0) {
    std::printf("  abm order=%d: uninterrupted l2=%.17g restart l2=%.17g "
                "deviation=%.3e\n", kOrder, a.l2, b.l2, diff);
    gold::record("checkpoint.abm_restart_deviation", diff);
  }
  return 0;
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  if (argc > 3 && std::strcmp(argv[1], "worker") == 0) {
    alouette::Runtime::init(argc, argv);
    const std::string mode = argv[2];
    const std::string path = argv[3];
    int rc = 1;
    if (mode == "self") {
      rc = worker_self(path);
    } else if (mode == "read") {
      rc = worker_read(path);
    } else if (mode == "write") {
      rc = worker_write(path);
    } else if (mode == "overwrite") {
      rc = worker_overwrite(path);
    } else if (mode == "badgrid") {
      rc = worker_badgrid(path);
    } else if (mode == "wrongmodel") {
      rc = worker_wrongmodel(path);
    } else if (mode == "badattr_multi" || mode == "badattr_type" ||
               mode == "badattr_lx_inf" || mode == "badattr_time_nan" ||
               mode == "badmissing") {
      rc = worker_malformed(mode, path);
    } else if (mode == "abm") {
      rc = worker_abm(path);
    } else {
      std::fprintf(stderr, "unknown worker mode %s\n", mode.c_str());
    }
    alouette::Runtime::finalize();
    return rc;
  }

  // ---- driver: not an MPI program; it launches workers -------------------
  const std::string self = argv[0];
  const std::string ckpt_self1 = "ckpt_self_np1.h5";
  const std::string ckpt_self4 = "ckpt_self_np4.h5";
  const std::string ckpt_w4 = "ckpt_written_np4.h5";
  const std::string ckpt_overwrite = "ckpt_overwrite.h5";

  auto run = [&](int np, const std::string& mode, const std::string& path,
                 bool oversubscribe) {
    std::string cmd = "OMP_NUM_THREADS=1 OMP_PROC_BIND=false mpirun -np " +
                      std::to_string(np) +
                      (oversubscribe ? " --oversubscribe" : "") + " " + self +
                      " worker " + mode + " " + path + " 2>&1";
    std::printf("[np=%d] %s %s\n", np, mode.c_str(), path.c_str());
    const int status = std::system(cmd.c_str());
    // std::system returns a wait status; anything non-zero is a failure.
    return status == 0;
  };

  std::printf("checkpoint/restart: %dx%d, dt=%g, %d steps (restart at %d)\n",
              kN, kN, kDt, kSteps, kHalf);
  bool ok = true;
  ok &= run(1, "self", ckpt_self1, false);
  ok &= run(4, "self", ckpt_self4, false);
  // Cross-np: write on 4 ranks, read on 1.
  ok &= run(4, "write", ckpt_w4, false);
  ok &= run(1, "read", ckpt_w4, false);
  // A09: a save over an existing valid file replaces it atomically, and the
  // reloaded state is the NEW one.
  ok &= run(1, "overwrite", ckpt_overwrite, false);
  ok &= run(1, "badgrid", ckpt_w4, false);
  // Transactional refusals (audit F08/F09): each case corrupts, or mismatches,
  // a checkpoint and requires a clean refusal with the solver state byte-identical
  // afterwards. The wrong-model case is the F09 mutation regression; the
  // malformed-attribute cases are the F08 memory-safety surface.
  ok &= run(1, "wrongmodel", "ckpt_wrong_model.h5", false);
  ok &= run(1, "badattr_multi", "ckpt_bad_multi.h5", false);
  ok &= run(1, "badattr_type", "ckpt_bad_type.h5", false);
  ok &= run(1, "badattr_lx_inf", "ckpt_bad_lx.h5", false);
  ok &= run(1, "badattr_time_nan", "ckpt_bad_time.h5", false);
  ok &= run(1, "badmissing", "ckpt_bad_missing.h5", false);
  // ABM restart fidelity: a measurement, not a check (the deviation is expected
  // to be non-zero because the multistep history is not checkpointed).
  ok &= run(1, "abm", "ckpt_abm.h5", false);

  if (ok) {
    std::printf("PASS: checkpoint/restart (byte-exact at np=1 and np=4, "
                "portable across rank counts, atomic writes with no .tmp "
                "left behind, mismatched grids refused, malformed files "
                "refused transactionally)\n");
  } else {
    std::fprintf(stderr, "FAIL: checkpoint/restart\n");
  }
  return ok ? 0 : 1;
}
