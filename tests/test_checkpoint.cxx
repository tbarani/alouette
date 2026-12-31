// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_checkpoint.cxx
 * \brief M2 deliverable: checkpoint / restart.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Checkpoint.h"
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
double noiseAt(int i, int j) {
  unsigned int h = 0x9E3779B9u;
  h ^= static_cast<unsigned int>(i) * 0x85EBCA6Bu;
  h ^= static_cast<unsigned int>(j) * 0xC2B2AE35u;
  h *= 0x27D4EB2Fu;
  h ^= h >> 15;
  return -0.05 + 0.10 * (static_cast<double>(h & 0xFFFFFFu) / 16777216.0);
}

void initIc(alouette::StabilizedSemiImplicit& s) {
  const int y0 = s.localY0();
  const int x0 = s.localX0();
  const int nx = s.field(0).extent(0);
  const int ny = s.field(0).extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      s.field(0).host(i, j) = noiseAt(x0 + i, y0 + j);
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
  const int x0 = s.localX0();
  const int y0 = s.localY0();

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
double sigDiff(const Sig& a, const Sig& b) {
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
int checkAtomicArtifacts(const std::string& path, const char* label) {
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
void advanceFromIc(alouette::StabilizedSemiImplicit& s, int steps) {
  initIc(s);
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
std::vector<double> slabCopy(const alouette::Field<double>& f) {
  const std::size_t cells = static_cast<std::size_t>(f.extent(0)) *
                            static_cast<std::size_t>(f.extent(1)) *
                            static_cast<std::size_t>(f.extent(2));
  std::vector<double> slab(cells);
  if (cells > 0) {
    std::memcpy(slab.data(), f.hostData(), cells * sizeof(double));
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
  for (int a = 0; a < s.nFields(); ++a) {
    snap.slabs.push_back(slabCopy(s.field(a)));
  }
  return snap;
}

// Bytes in which two solvers' local slabs differ, summed over every field.
// Negative means "not comparable" (different field counts or slab shapes).
long long slabByteDiff(const alouette::StabilizedSemiImplicit& a,
                         const alouette::StabilizedSemiImplicit& b) {
  if (a.nFields() != b.nFields()) {
    return -1;
  }
  long long bad = 0;
  for (int f = 0; f < a.nFields(); ++f) {
    const std::vector<double> va = slabCopy(a.field(f));
    const std::vector<double> vb = slabCopy(b.field(f));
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

StateDiff diffState(const alouette::StabilizedSemiImplicit& s,
                     const StateSnapshot& snap) {
  StateDiff d;
  d.time_same = (s.time() == snap.time);
  const std::size_t n =
      std::min(static_cast<std::size_t>(s.nFields()), snap.slabs.size());
  for (std::size_t a = 0; a < n; ++a) {
    const std::vector<double> now = slabCopy(s.field(static_cast<int>(a)));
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
int reportRestartMatch(alouette::StabilizedSemiImplicit& ref,
                         alouette::StabilizedSemiImplicit& restarted,
                         const char* label, const char* signature_gold,
                         const char* bytes_gold) {
  const Sig a = measure(ref);
  const Sig b = measure(restarted);
  const double diff = sigDiff(a, b);

  // Per-rank local slabs, ALL fields: sum the differing bytes over the
  // communicator (rule 8: global reduction, never a per-rank sum).
  long long bad_local = slabByteDiff(ref, restarted);
  long long bad = 0;
  MPI_Allreduce(&bad_local, &bad, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

  int rc = 0;
  if (rank0() == 0) {
    std::printf("  %s: t=%.17g  uninterrupted l2=%.17g  restart l2=%.17g  "
                "maxdiff=%.3e  bytes_differing=%lld\n",
                label, a.time, a.l2, b.l2, diff, bad);
    rc |= gold::checkAbs(signature_gold, diff, 0.0, 1e-12);
    rc |= gold::checkAbs(bytes_gold, static_cast<double>(bad), 0.0, 0.0);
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
int workerSelf(const std::string& path) {
  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);

  alouette::StabilizedSemiImplicit ref(grid, model, kDt);
  advanceFromIc(ref, kSteps);

  alouette::StabilizedSemiImplicit restarted(grid, model, kDt);
  {
    alouette::StabilizedSemiImplicit half(grid, model, kDt);
    advanceFromIc(half, kHalf);
    half.saveCheckpoint(path);
    // A09: the save lands at `path` and leaves no temporary behind.
    const int atomic = checkAtomicArtifacts(path, "self");
    if (atomic != 0) {
      return 1;
    }
  }
  restarted.loadCheckpoint(path);
  for (int n = 0; n < kSteps - kHalf; ++n) {
    restarted.step();
  }
  return reportRestartMatch(ref, restarted, "self",
                              "checkpoint.self.maxdiff",
                              "checkpoint.self.byte_equal");
}

// Scenario: finish a run from a checkpoint that was written by a DIFFERENT
// rank count.
int workerRead(const std::string& path) {
  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);

  alouette::StabilizedSemiImplicit ref(grid, model, kDt);
  advanceFromIc(ref, kSteps);

  alouette::StabilizedSemiImplicit restarted(grid, model, kDt);
  restarted.loadCheckpoint(path);
  for (int n = 0; n < kSteps - kHalf; ++n) {
    restarted.step();
  }
  return reportRestartMatch(ref, restarted, "cross-np read",
                              "checkpoint.crossnp.maxdiff",
                              "checkpoint.crossnp.byte_equal");
}

// Scenario (A09 of the 2026-11-09 audit): save over an existing valid file.
// The second save must replace the destination atomically (no .tmp left), and
// loading it must reproduce the SECOND state, not the first.
int workerOverwrite(const std::string& path) {
  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);
  alouette::StabilizedSemiImplicit s(grid, model, kDt);
  advanceFromIc(s, kHalf);
  s.saveCheckpoint(path);
  const Sig first = measure(s);
  int rc = checkAtomicArtifacts(path, "first save");

  for (int n = 0; n < kHalf; ++n) {
    s.step();
  }
  s.saveCheckpoint(path);
  const Sig second = measure(s);
  rc |= checkAtomicArtifacts(path, "overwrite");

  alouette::StabilizedSemiImplicit loaded(grid, model, kDt);
  loaded.loadCheckpoint(path);
  const Sig reloaded = measure(loaded);
  const double diff = sigDiff(second, reloaded);
  const long long bad = slabByteDiff(s, loaded);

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
    verdict |= gold::checkAbs("overwrite.reload_maxdiff", diff, 0.0, 1e-12);
    verdict |= gold::checkAbs("overwrite.reload_byte_equal",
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

// Scenario: write a checkpoint at the halfway point (used to feed workerRead
// at a different np).
int workerWrite(const std::string& path) {
  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);
  alouette::StabilizedSemiImplicit s(grid, model, kDt);
  initIc(s);
  for (int n = 0; n < kHalf; ++n) {
    s.step();
  }
  s.saveCheckpoint(path);
  if (rank0() == 0) {
    std::printf("  wrote %s at t=%.17g\n", path.c_str(), s.time());
  }
  return 0;
}

// Negative control: a checkpoint whose global grid does not match the running
// grid must be refused.
int workerBadgrid(const std::string& path) {
  int rc = 0;
  if (rank0() == 0) {
    std::printf("  badgrid: expecting a refusal for %s\n", path.c_str());
  }
  try {
    alouette::generated::FreeEnergy_double_well_ch model;
    // Different Nx from the checkpoint's 64x64.
    alouette::SpectralGrid2D grid(32, kN, kL, kL);
    alouette::StabilizedSemiImplicit s(grid, model, kDt);
    s.loadCheckpoint(path);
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

void h5Ok(herr_t status, const char* what) {
  if (status < 0) {
    throw std::runtime_error(std::string("fixture crafting: ") + what);
  }
}

H5Handle h5Take(hid_t id, herr_t (*closer)(hid_t), const char* what) {
  H5Handle h(id, closer);
  if (!h.valid()) {
    throw std::runtime_error(std::string("fixture crafting: ") + what);
  }
  return h;
}

// Reopen a checkpoint for in-place corruption with the SERIAL HDF5 API (the
// file was written and closed with the parallel one; the format is the same).
H5Handle h5FopenRw(const std::string& path) {
  return h5Take(H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose,
                 ("cannot reopen " + path).c_str());
}

// Rewrite the scalar `name` attribute as `n` integers in a rank-1 dataspace:
// the memory-safety case. A pre-fix H5Aread writes 4*n bytes into the 4-byte
// scalar destination. The FIRST value is the true one on purpose, so the only
// pre-fix symptom is the overrun, not a wrong number.
void craftMultiIntAttr(const std::string& path, const char* name, int n,
                          int first_value) {
  H5Handle file = h5FopenRw(path);
  h5Ok(H5Adelete(file.get(), name), "delete the scalar attribute");
  const hsize_t dims[1] = {static_cast<hsize_t>(n)};
  H5Handle space = h5Take(H5Screate_simple(1, dims, nullptr), H5Sclose,
                           "create the malformed dataspace");
  H5Handle attr =
      h5Take(H5Acreate2(file.get(), name, H5T_NATIVE_INT, space.get(),
                         H5P_DEFAULT, H5P_DEFAULT),
              H5Aclose, "create the malformed attribute");
  std::vector<int> values(static_cast<std::size_t>(n), 7);
  values[0] = first_value;
  h5Ok(H5Awrite(attr.get(), H5T_NATIVE_INT, values.data()),
        "write the malformed attribute");
}

// `name` stored as a FLOAT holding the CORRECT value: pre-fix HDF5 converts it
// silently and the restart succeeds; the type-class check refuses it.
void craftDoubleTypedAttr(const std::string& path, const char* name,
                             double value) {
  H5Handle file = h5FopenRw(path);
  h5Ok(H5Adelete(file.get(), name), "delete the integer attribute");
  H5Handle space = h5Take(H5Screate(H5S_SCALAR), H5Sclose,
                           "create a scalar dataspace");
  H5Handle attr =
      h5Take(H5Acreate2(file.get(), name, H5T_NATIVE_DOUBLE, space.get(),
                         H5P_DEFAULT, H5P_DEFAULT),
              H5Aclose, "create the wrongly typed attribute");
  h5Ok(H5Awrite(attr.get(), H5T_NATIVE_DOUBLE, &value),
        "write the wrongly typed attribute");
}

// A perfect file with one non-finite scalar: `time` = NaN was accepted
// silently before the fix; `lx` = inf was caught only incidentally, by the
// grid comparison.
void overwriteDoubleAttr(const std::string& path, const char* name,
                           double value) {
  H5Handle file = h5FopenRw(path);
  H5Handle attr =
      h5Take(H5Aopen(file.get(), name, H5P_DEFAULT), H5Aclose,
              ("open attribute " + std::string(name)).c_str());
  h5Ok(H5Awrite(attr.get(), H5T_NATIVE_DOUBLE, &value),
        "overwrite the double attribute");
}

void deleteDataset(const std::string& path, const char* name) {
  H5Handle file = h5FopenRw(path);
  h5Ok(H5Ldelete(file.get(), name, H5P_DEFAULT), "delete the dataset");
}

// ---- audit F09: transactional refusals -------------------------------------

// Fill every field of an AC solver with a deterministic state. The four
// grain-growth fields get different values, so a partially read dataset is
// visible as a per-field byte difference.
void fillAcState(alouette::StabilizedSemiImplicit& s, double base) {
  for (int a = 0; a < s.nFields(); ++a) {
    const int nx = s.field(a).extent(0);
    const int ny = s.field(a).extent(1);
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        s.field(a).host(i, j) = base + 0.25 * (a + 1) + noiseAt(i, j);
      }
    }
  }
}

// Scenario: a checkpoint from model A loaded into a solver of model B must be
// refused with every field and the clock untouched. Pre-fix the datasets were
// read into the live fields BEFORE the model check fired, so the fields were
// mutated and the clock was left behind: new data, old time.
int workerWrongmodel(const std::string& path) {
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);
  {
    alouette::generated::FreeEnergy_double_well_ch model_a;
    alouette::StabilizedSemiImplicit s(grid, model_a, kDt);
    initIc(s);
    for (int n = 0; n < kHalf; ++n) {
      s.step();
    }
    s.saveCheckpoint(path);
  }

  alouette::generated::FreeEnergy_spinodal_ch model_b;
  alouette::StabilizedSemiImplicit s(grid, model_b, kDt);
  for (int j = 0; j < s.field(0).extent(1); ++j) {
    for (int i = 0; i < s.field(0).extent(0); ++i) {
      s.field(0).host(i, j) = 0.75 + noiseAt(i, j);
    }
  }
  const StateSnapshot before = snapshot(s);
  bool refused = false;
  std::string message;
  try {
    s.loadCheckpoint(path);
  } catch (const std::exception& e) {
    refused = true;
    message = e.what();
  }
  const StateDiff d = diffState(s, before);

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
int workerMalformed(const std::string& mode, const std::string& path) {
  alouette::generated::FreeEnergy_grain_growth model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);

  {
    alouette::StabilizedSemiImplicit w(grid, model, kDt);
    fillAcState(w, -0.3);
    for (int n = 0; n < 3; ++n) {
      w.step();
    }
    w.saveCheckpoint(path);
  }

  if (rank0() == 0) {
    if (mode == "badattr_multi") {
      // nz is 1 on this 2-D grid; three elements make the attribute malformed.
      craftMultiIntAttr(path, "nz", 3, 1);
    } else if (mode == "badattr_type") {
      craftDoubleTypedAttr(path, "nx", static_cast<double>(kN));
    } else if (mode == "badattr_lx_inf") {
      overwriteDoubleAttr(path, "lx",
                            std::numeric_limits<double>::infinity());
    } else if (mode == "badattr_time_nan") {
      overwriteDoubleAttr(path, "time",
                            std::numeric_limits<double>::quiet_NaN());
    } else if (mode == "badmissing") {
      deleteDataset(path, "u1");
    } else {
      throw std::runtime_error("unknown malformed case " + mode);
    }
  }
  // The file is shared, so it must be fully crafted before any rank reads it.
  // (Crafting runs on rank 0 only: a serial reopen is not MPI-collective.)
  MPI_Barrier(MPI_COMM_WORLD);

  alouette::StabilizedSemiImplicit s(grid, model, kDt);
  fillAcState(s, 0.4);  // deliberately different from the file's state
  const StateSnapshot before = snapshot(s);
  bool refused = false;
  std::string message;
  try {
    s.loadCheckpoint(path);
  } catch (const std::exception& e) {
    refused = true;
    message = e.what();
  }
  const StateDiff d = diffState(s, before);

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

// Measure an explicit AB1 restart despite available multistep history.
// test_phase3_abm_checkpoint covers strict continuation with saved history.
int workerAbm(const std::string& path) {
  constexpr int kOrder = 2;
  auto run = [&](bool split) {
    alouette::generated::FreeEnergy_double_well_ch model;
    alouette::SpectralGrid2D grid(kN, kN, kL, kL);
    auto make = [&]() {
      auto s = std::make_unique<alouette::AdamsBashforthMoulton>(grid, model, kDt);
      s->setPredictorOrder(kOrder);
      s->setCorrectorSteps(0);
      return s;
    };
    if (!split) {
      auto s = make();
      initIc(*s);
      for (int n = 0; n < kSteps; ++n) s->step();
      return measure(*s);
    }
    {
      auto s = make();
      initIc(*s);
      for (int n = 0; n < kHalf; ++n) s->step();
      s->saveCheckpoint(path);
    }
    auto s = make();
    alouette::CheckpointRestartOptions options;
    options.allow_history_reset = true;
    const auto info = s->loadCheckpoint(path, options);
    if (info.abm_hist_len <= 0 || !info.history_reset) {
      throw std::runtime_error("expected explicit reset of saved ABM history");
    }
    for (int n = 0; n < kSteps - kHalf; ++n) s->step();
    return measure(*s);
  };
  const Sig a = run(false);
  const Sig b = run(true);
  const double diff = sigDiff(a, b);
  if (rank0() == 0) {
    std::printf("  abm order=%d explicit history reset: "
                "uninterrupted l2=%.17g restart l2=%.17g "
                "deviation=%.3e\n", kOrder, a.l2, b.l2, diff);
    gold::record("checkpoint.abm_restart_deviation", diff);
  }
  return 0;
}

// ---- direct-API regressions: writable preflight and rank agreement ---------
//
// These workers exercise writeCheckpoint / readCheckpoint DIRECTLY (not the
// solver wrappers) on a small grid, so every refusal is cheap and bounded.

constexpr int kDirectNx = 16;
constexpr int kDirectNy = 12;

// Deterministic, decomposition-independent fill for a standalone field: the
// value depends only on global indices, like initIc.
void fillDirect(alouette::Field<double>& f, double base, int x0, int y0) {
  for (int k = 0; k < f.extent(2); ++k) {
    for (int j = 0; j < f.extent(1); ++j) {
      for (int i = 0; i < f.extent(0); ++i) {
        f.host(i, j, k) = base + noiseAt(x0 + i, y0 + j) + 0.01 * k;
      }
    }
  }
}

// Byte-exact comparison of two local slabs.
bool slabEqual(const alouette::Field<double>& a,
               const alouette::Field<double>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.hostData(), b.hostData(),
                     a.size() * sizeof(double)) == 0;
}

// Shared setup for the direct-API workers. The solver exists only to obtain
// the sanctioned decomposition (outputGrid(solver.grid()) and the local slab
// shape); every checkpoint call in these workers is a direct API call.
struct DirectFixture {
  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid{kDirectNx, kDirectNy, 8.0, 6.0};
  alouette::StabilizedSemiImplicit solver{grid, model, 0.01};
  alouette::OutputGrid out{alouette::outputGrid(solver.grid())};
  int lnx{solver.field(0).extent(0)};
  int lny{solver.field(0).extent(1)};
  int lnz{solver.field(0).extent(2)};
  std::size_t cells{static_cast<std::size_t>(lnx) *
                    static_cast<std::size_t>(lny) *
                    static_cast<std::size_t>(lnz)};
};

// Scenario (direct API): a read-only destination must be refused in the
// preflight, before any dataset is read or copied, leaving EVERY destination
// byte-identical -- on the refusing rank and on its peers. At np=1 the second
// destination is read-only on the only rank (serial case); at np=2 only the
// last rank binds it read-only (rank-local case) and the refusal must still
// be uniform and transactional on both ranks.
int workerDirect(const std::string& path) {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  DirectFixture fx;
  void* const comm = alouette::Runtime::mpiComm();
  const std::string model_name = "direct_checkpoint_probe";
  const double write_time = 1.5;

  alouette::Field<double> src0("src0", fx.lnx, fx.lny, fx.lnz);
  alouette::Field<double> src1("src1", fx.lnx, fx.lny, fx.lnz);
  fillDirect(src0, 0.25, fx.out.local_x0, fx.out.local_y0);
  fillDirect(src1, -0.5, fx.out.local_x0, fx.out.local_y0);
  const std::vector<alouette::NamedField> sources{{"u0", &src0}, {"u1", &src1}};
  alouette::writeCheckpoint(path, fx.out, sources, write_time, model_name,
                            comm);
  int rc = checkAtomicArtifacts(path, "direct write");

  // Destinations: the first is always a writable owning field; the second is
  // a borrowed buffer bound READ-ONLY on the last rank only.
  alouette::Field<double> dst0("dst0", fx.lnx, fx.lny, fx.lnz);
  fillDirect(dst0, 9.0, fx.out.local_x0, fx.out.local_y0);
  std::vector<double> second(fx.cells, 7.0);
  const alouette::FieldAccessMode access =
      (rank == size - 1) ? alouette::FieldAccessMode::ReadOnly
                         : alouette::FieldAccessMode::ReadWrite;
  const alouette::FieldBinding binding = alouette::FieldBinding::contiguous(
      "dst1", second.data(), {fx.lnx, fx.lny, fx.lnz},
      {fx.out.local_x0, fx.out.local_y0, fx.out.local_z0}, access);
  alouette::Field<double> dst1 = alouette::Field<double>::borrow(binding);
  const std::vector<double> dst0_before(dst0.hostData(),
                                        dst0.hostData() + fx.cells);
  const std::vector<double> second_before = second;

  bool refused = false;
  std::string message;
  try {
    const std::vector<alouette::Field<double>*> destinations{&dst0, &dst1};
    alouette::readCheckpoint(path, fx.out, destinations, model_name, comm);
  } catch (const std::exception& error) {
    refused = true;
    message = error.what();
  }
  const bool preserved =
      std::memcmp(dst0.hostData(), dst0_before.data(),
                  fx.cells * sizeof(double)) == 0 &&
      second == second_before;
  const int local_ok =
      (refused && preserved && message.find("writable") != std::string::npos)
          ? 1
          : 0;
  int all_ok = 0;
  MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (rank == 0) {
    std::printf("  direct read-only destination (np=%d): refused=%s "
                "preserved=%s\n              message: %s\n",
                size, refused ? "yes" : "NO", preserved ? "yes" : "NO",
                message.c_str());
    if (!all_ok) {
      std::fprintf(stderr,
                   "FAIL: the read-only destination was not refused "
                   "transactionally on every rank\n");
    }
  }
  if (!all_ok) {
    rc |= 1;
  }

  // Elastic retry: the same communicator must still serve an agreed direct
  // round-trip after the coordinated refusal.
  alouette::Field<double> back0("back0", fx.lnx, fx.lny, fx.lnz);
  alouette::Field<double> back1("back1", fx.lnx, fx.lny, fx.lnz);
  bool roundtrip_ok = false;
  std::string roundtrip_error;
  try {
    const std::vector<alouette::Field<double>*> back{&back0, &back1};
    const alouette::CheckpointInfo info =
        alouette::readCheckpoint(path, fx.out, back, model_name, comm);
    roundtrip_ok = slabEqual(back0, src0) && slabEqual(back1, src1) &&
                   info.n_fields == 2 && info.time == write_time &&
                   info.model == model_name &&
                   info.field_names == std::vector<std::string>{"u0", "u1"};
  } catch (const std::exception& error) {
    roundtrip_error = error.what();
  }
  const int rt_local = roundtrip_ok ? 1 : 0;
  int rt_all = 0;
  MPI_Allreduce(&rt_local, &rt_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (rank == 0) {
    std::printf("  direct agreed re-read after refusal: %s\n",
                rt_all ? "ok" : "FAILED");
    if (!rt_all) {
      std::fprintf(stderr,
                   "FAIL: agreed direct re-read after the refusal: %s\n",
                   roundtrip_error.c_str());
    }
  }
  if (!rt_all) {
    rc |= 1;
  }
  return rc;
}

// Scenario (direct API, np=2): ranks that disagree on shared checkpoint
// metadata -- path, field names or count, time, model, physics identity,
// integration configuration or restart policy -- must be refused uniformly
// BEFORE any collective HDF5 call: no file is created, no fixture is
// clobbered, every destination stays byte-identical, and the communicator
// remains usable for an agreed retry. Several cases are strict regressions:
// pre-fix both ranks would ACCEPT (silently diverging), so the refusal itself
// is the assertion.
int workerDiverge(const std::string& path) {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    std::fprintf(stderr, "diverge worker requires exactly 2 ranks (got %d)\n",
                 size);
    return 1;
  }
  DirectFixture fx;
  void* const comm = alouette::Runtime::mpiComm();
  const std::string model_name = "direct_checkpoint_probe";
  const std::string path_b = path + ".b";
  const std::string path_c = path + ".c";

  alouette::Field<double> src0("src0", fx.lnx, fx.lny, fx.lnz);
  alouette::Field<double> src1("src1", fx.lnx, fx.lny, fx.lnz);
  const std::vector<alouette::NamedField> two_fields{{"u0", &src0},
                                                     {"u1", &src1}};

  // Valid version-1 integration metadata, used for fixture C and the read
  // policy cases below.
  alouette::CheckpointIntegration v1;
  v1.version = 1;
  v1.scheme = "stabilized_semi_implicit";
  v1.filter = "none";
  v1.dt = 0.01;
  v1.substeps = 1;
  v1.history = "not_required";

  // Three valid fixtures with different content; every divergent case below
  // targets fresh paths or reads, so these must survive untouched.
  fillDirect(src0, 0.25, fx.out.local_x0, fx.out.local_y0);
  fillDirect(src1, -0.5, fx.out.local_x0, fx.out.local_y0);
  alouette::writeCheckpoint(path, fx.out, two_fields, 1.5, model_name, comm);
  fillDirect(src0, 0.75, fx.out.local_x0, fx.out.local_y0);
  fillDirect(src1, 0.5, fx.out.local_x0, fx.out.local_y0);
  alouette::writeCheckpoint(path_b, fx.out, two_fields, 2.5, model_name, comm);
  alouette::writeCheckpoint(path_c, fx.out, two_fields, 3.5, model_name, comm,
                            std::string(), v1);

  int rc = 0;
  // Run an action that must be refused on EVERY rank; the Allreduce both
  // verifies uniformity and proves the communicator survived the refusal.
  auto expectRefusal = [&](const char* label, auto&& action) {
    bool refused = false;
    std::string message;
    try {
      action();
    } catch (const std::exception& error) {
      refused = true;
      message = error.what();
    }
    const int local = refused ? 1 : 0;
    int all = 0;
    MPI_Allreduce(&local, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (rank == 0) {
      std::printf("  diverge %-24s refused_on_all_ranks=%s\n", label,
                  all ? "yes" : "NO");
      if (!all) {
        std::fprintf(stderr, "FAIL: %s: not refused on every rank (%s)\n",
                     label, message.c_str());
      }
    }
    return all ? 0 : 1;
  };
  // True when neither p nor p + ".tmp" exists (checked on rank 0, shared).
  auto noFile = [&](const std::string& p) {
    int exists = 0;
    if (rank == 0) {
      exists = (std::filesystem::exists(p) ||
                std::filesystem::exists(p + ".tmp"))
                   ? 1
                   : 0;
    }
    MPI_Bcast(&exists, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return exists == 0;
  };
  auto expectNoFile = [&](const std::string& p, const char* label) {
    if (noFile(p)) {
      return 0;
    }
    if (rank == 0) {
      std::fprintf(stderr, "FAIL: %s left a file behind at %s\n", label,
                   p.c_str());
    }
    return 1;
  };

  // ---- write side: divergent shared metadata -----------------------------
  {
    const std::string target = (rank == 0) ? path + ".w1a" : path + ".w1b";
    rc |= expectRefusal("write path", [&] {
      alouette::writeCheckpoint(target, fx.out, two_fields, 4.0, model_name,
                                comm);
    });
    rc |= expectNoFile(path + ".w1a", "write path");
    rc |= expectNoFile(path + ".w1b", "write path");
  }
  {
    const std::string target = path + ".w2";
    rc |= expectRefusal("write field names", [&] {
      if (rank == 1) {
        const std::vector<alouette::NamedField> renamed{{"u0", &src0},
                                                        {"v1", &src1}};
        alouette::writeCheckpoint(target, fx.out, renamed, 4.0, model_name,
                                  comm);
      } else {
        alouette::writeCheckpoint(target, fx.out, two_fields, 4.0, model_name,
                                  comm);
      }
    });
    rc |= expectNoFile(target, "write field names");
  }
  {
    const std::string target = path + ".w3";
    rc |= expectRefusal("write field count", [&] {
      if (rank == 1) {
        const std::vector<alouette::NamedField> single{{"u0", &src0}};
        alouette::writeCheckpoint(target, fx.out, single, 4.0, model_name,
                                  comm);
      } else {
        alouette::writeCheckpoint(target, fx.out, two_fields, 4.0, model_name,
                                  comm);
      }
    });
    rc |= expectNoFile(target, "write field count");
  }
  {
    const std::string target = path + ".w4";
    rc |= expectRefusal("write time", [&] {
      alouette::writeCheckpoint(target, fx.out, two_fields,
                                rank == 1 ? 5.0 : 4.0, model_name, comm);
    });
    rc |= expectNoFile(target, "write time");
  }
  {
    const std::string target = path + ".w5";
    rc |= expectRefusal("write model", [&] {
      alouette::writeCheckpoint(target, fx.out, two_fields, 4.0,
                                rank == 1 ? std::string("other_model")
                                          : model_name,
                                comm);
    });
    rc |= expectNoFile(target, "write model");
  }
  {
    const std::string target = path + ".w6";
    rc |= expectRefusal("write physics", [&] {
      alouette::writeCheckpoint(target, fx.out, two_fields, 4.0, model_name,
                                comm,
                                rank == 1 ? std::string("{\"probe\":1}")
                                          : std::string());
    });
    rc |= expectNoFile(target, "write physics");
  }
  {
    const std::string target = path + ".w7";
    rc |= expectRefusal("write integration", [&] {
      if (rank == 1) {
        alouette::writeCheckpoint(target, fx.out, two_fields, 4.0, model_name,
                                  comm, std::string(), v1);
      } else {
        alouette::writeCheckpoint(target, fx.out, two_fields, 4.0, model_name,
                                  comm);
      }
    });
    rc |= expectNoFile(target, "write integration");
  }

  // ---- read side: divergent shared metadata and policy --------------------
  alouette::Field<double> dst0("dst0", fx.lnx, fx.lny, fx.lnz);
  alouette::Field<double> dst1("dst1", fx.lnx, fx.lny, fx.lnz);
  std::vector<double> dst0_before;
  std::vector<double> dst1_before;
  auto snapDest = [&] {
    fillDirect(dst0, 9.0, fx.out.local_x0, fx.out.local_y0);
    fillDirect(dst1, 8.0, fx.out.local_x0, fx.out.local_y0);
    dst0_before.assign(dst0.hostData(), dst0.hostData() + fx.cells);
    dst1_before.assign(dst1.hostData(), dst1.hostData() + fx.cells);
  };
  auto destPreserved = [&] {
    return std::memcmp(dst0.hostData(), dst0_before.data(),
                       fx.cells * sizeof(double)) == 0 &&
           std::memcmp(dst1.hostData(), dst1_before.data(),
                       fx.cells * sizeof(double)) == 0;
  };
  auto expectPreserved = [&](const char* label) {
    const int local = destPreserved() ? 1 : 0;
    int all = 0;
    MPI_Allreduce(&local, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!all && rank == 0) {
      std::fprintf(stderr, "FAIL: %s mutated a destination\n", label);
    }
    return all ? 0 : 1;
  };

  // R1: divergent source path -- BOTH files exist and are valid, so without
  // the agreement check each rank would silently read a different file.
  snapDest();
  rc |= expectRefusal("read path", [&] {
    const std::string source = (rank == 0) ? path : path_b;
    const std::vector<alouette::Field<double>*> destinations{&dst0, &dst1};
    alouette::readCheckpoint(source, fx.out, destinations, model_name, comm);
  });
  rc |= expectPreserved("read path refusal");

  // R2: divergent expected model name.
  snapDest();
  rc |= expectRefusal("read model", [&] {
    const std::vector<alouette::Field<double>*> destinations{&dst0, &dst1};
    alouette::readCheckpoint(path, fx.out, destinations,
                             rank == 1 ? std::string("other_model")
                                       : model_name,
                             comm);
  });
  rc |= expectPreserved("read model refusal");

  // R3: divergent destination count.
  snapDest();
  rc |= expectRefusal("read field count", [&] {
    if (rank == 1) {
      const std::vector<alouette::Field<double>*> single{&dst0};
      alouette::readCheckpoint(path, fx.out, single, model_name, comm);
    } else {
      const std::vector<alouette::Field<double>*> destinations{&dst0, &dst1};
      alouette::readCheckpoint(path, fx.out, destinations, model_name, comm);
    }
  });
  rc |= expectPreserved("read field count refusal");

  // R4: divergent restart policy. Both values are valid and pre-fix both
  // ranks would ACCEPT this single-step fixture (the option is irrelevant to
  // it), so only the upfront agreement refuses.
  snapDest();
  rc |= expectRefusal("read policy", [&] {
    alouette::CheckpointRestartOptions policy;
    policy.allow_history_reset = (rank == 1);
    const std::vector<alouette::Field<double>*> destinations{&dst0, &dst1};
    alouette::readCheckpoint(path_c, fx.out, destinations, model_name, comm,
                             std::string(), v1, policy);
  });
  rc |= expectPreserved("read policy refusal");

  // R5: divergent but valid expected integration -- rank 1's dt differs and
  // is explicitly allowed, so pre-fix both ranks accept with different
  // timestep_changed flags; the agreement must refuse uniformly instead.
  snapDest();
  rc |= expectRefusal("read integration", [&] {
    alouette::CheckpointIntegration expected = v1;
    alouette::CheckpointRestartOptions policy;
    if (rank == 1) {
      expected.dt = 0.02;
      policy.allow_timestep_change = true;
    }
    const std::vector<alouette::Field<double>*> destinations{&dst0, &dst1};
    alouette::readCheckpoint(path_c, fx.out, destinations, model_name, comm,
                             std::string(), expected, policy);
  });
  rc |= expectPreserved("read integration refusal");

  // Elastic retry: after every coordinated refusal the communicator must
  // still serve an agreed write + read, and the fixtures must be intact.
  {
    const std::string retry = path + ".retry";
    fillDirect(src0, 0.1, fx.out.local_x0, fx.out.local_y0);
    fillDirect(src1, 0.2, fx.out.local_x0, fx.out.local_y0);
    bool ok = false;
    std::string error;
    try {
      alouette::writeCheckpoint(retry, fx.out, two_fields, 7.0, model_name,
                                comm);
      alouette::Field<double> back0("back0", fx.lnx, fx.lny, fx.lnz);
      alouette::Field<double> back1("back1", fx.lnx, fx.lny, fx.lnz);
      const std::vector<alouette::Field<double>*> back{&back0, &back1};
      const alouette::CheckpointInfo written =
          alouette::readCheckpoint(retry, fx.out, back, model_name, comm);
      const bool retry_bytes = slabEqual(back0, src0) &&
                               slabEqual(back1, src1) && written.time == 7.0;
      const alouette::CheckpointInfo fixture_a =
          alouette::readCheckpoint(path, fx.out, back, model_name, comm);
      const alouette::CheckpointInfo fixture_b =
          alouette::readCheckpoint(path_b, fx.out, back, model_name, comm);
      ok = retry_bytes && fixture_a.time == 1.5 && fixture_b.time == 2.5;
    } catch (const std::exception& e) {
      error = e.what();
    }
    const int local = ok ? 1 : 0;
    int all = 0;
    MPI_Allreduce(&local, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (rank == 0) {
      std::printf("  diverge agreed retry after refusals: %s\n",
                  all ? "ok" : "FAILED");
      if (!all) {
        std::fprintf(stderr,
                     "FAIL: agreed retry after divergent refusals: %s\n",
                     error.c_str());
      }
    }
    if (!all) {
      rc |= 1;
    }
  }
  return rc;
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
      rc = workerSelf(path);
    } else if (mode == "read") {
      rc = workerRead(path);
    } else if (mode == "write") {
      rc = workerWrite(path);
    } else if (mode == "overwrite") {
      rc = workerOverwrite(path);
    } else if (mode == "badgrid") {
      rc = workerBadgrid(path);
    } else if (mode == "wrongmodel") {
      rc = workerWrongmodel(path);
    } else if (mode == "badattr_multi" || mode == "badattr_type" ||
               mode == "badattr_lx_inf" || mode == "badattr_time_nan" ||
               mode == "badmissing") {
      rc = workerMalformed(mode, path);
    } else if (mode == "abm") {
      rc = workerAbm(path);
    } else if (mode == "direct") {
      rc = workerDirect(path);
    } else if (mode == "diverge") {
      rc = workerDiverge(path);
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
                 bool oversubscribe, int timeout_seconds = 0) {
    std::string cmd = "OMP_NUM_THREADS=1 OMP_PROC_BIND=false ";
    if (timeout_seconds > 0) {
      // Bound a pre-fix hang (divergent collective HDF5 open) to a failure
      // instead of stalling the suite.
      cmd += "timeout " + std::to_string(timeout_seconds) + " ";
    }
    cmd += "mpirun -np " + std::to_string(np) +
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
  // Verify the explicit reset policy; the resulting deviation is diagnostic.
  ok &= run(1, "abm", "ckpt_abm.h5", false);
  // Direct-API regressions: a read-only destination is refused transactionally
  // (serial at np=1, rank-local at np=2), and ranks that diverge on shared
  // checkpoint metadata or restart policy are refused uniformly before any
  // collective HDF5 call. The timeout bounds a pre-fix hang to a failure.
  ok &= run(1, "direct", "ckpt_direct_np1.h5", false);
  ok &= run(2, "direct", "ckpt_direct_np2.h5", false, 120);
  ok &= run(2, "diverge", "ckpt_diverge.h5", false, 120);

  if (ok) {
    std::printf("PASS: checkpoint/restart (byte-exact at np=1 and np=4, "
                "portable across rank counts, atomic writes with no .tmp "
                "left behind, mismatched grids refused, malformed files "
                "refused transactionally, direct-API writable preflight and "
                "rank-agreement refusals uniform)\n");
  } else {
    std::fprintf(stderr, "FAIL: checkpoint/restart\n");
  }
  return ok ? 0 : 1;
}
