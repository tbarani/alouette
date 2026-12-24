// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_host_fft_backend.cxx
 * \brief Transform-level gates for the selectable host FFT backend
 *        (ALOUETTE_HOST_FFT_BACKEND = FFTW | POCKETFFT): forward and inverse
 *        conventions against exact DFT sums (not just round trips), critical
 *        lengths, strided batch layouts, exact eigenfunctions, Parseval,
 *        true relative error metrics on O(1) and O(1e-6) fields, read-only
 *        input preservation, aliasing and constructor contracts, the
 *        BatchedR2C<HostExec> pair, and the FieldRealTransform slab aliases.
 *        The test is backend-agnostic on purpose: the SAME binary gates both
 *        backends, so a config flip cannot silently weaken the checks.
 * \author Tommaso Barani
 */
#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Runtime.h"
#include "alouette/fft/RealTransform.h"
#include "fft/BatchedR2C.h"
#include "fft/FieldRealTransform.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using alouette::fft::RealBasis;
using alouette::fft::RealLineTransform;
using alouette::fft::RealTransform;

constexpr double kPi = 3.14159265358979323846;

/// A failure counter, so one run reports every problem instead of stopping at
/// the first (the house's test shape: assert, then keep going where it is free).
int failures = 0;

void expect(bool condition, const std::string& what) {
  if (condition) {
    std::printf("  ok   %s\n", what.c_str());
  } else {
    std::printf("  FAIL %s\n", what.c_str());
    ++failures;
  }
}

/**
 * \brief One batched strided layout: `howmany` lines of `n` elements, elements
 *        `istride` apart within a line, lines `idist` apart.
 *
 * Only the VISITED positions `line * idist + i * istride` take part in a
 * transform; padding gaps in the span are never read or written. Every layout
 * used here is disjoint (no position visited twice), which the real
 * X-pass (`istride = 1, idist = nx`) and Y-pass (`istride = nx, idist = 1`,
 * `howmany = nx`) layouts of the solver are by construction.
 */
struct Layout {
  int n;
  int howmany;
  int istride;
  int idist;

  int span() const { return (howmany - 1) * idist + (n - 1) * istride + 1; }
  std::size_t index(int line, int i) const {
    return static_cast<std::size_t>(line * idist + i * istride);
  }
};

std::string describe(const Layout& l) {
  return "n=" + std::to_string(l.n) + " howmany=" + std::to_string(l.howmany) +
         " istride=" + std::to_string(l.istride) +
         " idist=" + std::to_string(l.idist);
}

/// True relative L_infinity over the VISITED positions: ||a - b|| / ||b||,
/// with the plain ||b|| denominator (never max(1, ||b||), which would hide
/// relative errors on small-amplitude fields).
double relLinf(const std::vector<double>& a, const std::vector<double>& b,
               const Layout& l) {
  double num = 0.0;
  double den = 0.0;
  for (int line = 0; line < l.howmany; ++line) {
    for (int i = 0; i < l.n; ++i) {
      const std::size_t idx = l.index(line, i);
      num = std::max(num, std::abs(a[idx] - b[idx]));
      den = std::max(den, std::abs(b[idx]));
    }
  }
  return den > 0.0 ? num / den : num;
}

/// True relative L2 over the VISITED positions, same denominator rule.
double relL2(const std::vector<double>& a, const std::vector<double>& b,
             const Layout& l) {
  double num = 0.0;
  double den = 0.0;
  for (int line = 0; line < l.howmany; ++line) {
    for (int i = 0; i < l.n; ++i) {
      const std::size_t idx = l.index(line, i);
      const double d = a[idx] - b[idx];
      num += d * d;
      den += b[idx] * b[idx];
    }
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

/**
 * \brief The comparison budget, with its rationale.
 *
 * Both backends are backward-stable O(n log n) transforms; against a
 * long-double exact reference the measured worst relative deviation at these
 * sizes (n <= 509, primes included) is ~5e-14. The budget 1e-12 * log2(n)
 * leaves two orders of magnitude of margin for a different-but-correct
 * summation order while still refusing a wrong factor, a wrong endpoint
 * weight, or an index shift (each of which is O(1) relative).
 */
double relTol(int n) {
  return 1e-12 * std::log2(static_cast<double>(std::max(n, 2)));
}

/// Deterministic non-trivial input: incommensurate frequencies so no mode is
/// accidentally zero, amplitude scalable for the O(1e-6) relative-metric runs.
void fillInput(const Layout& l, std::vector<double>& u, double amp, int seed) {
  u.assign(static_cast<std::size_t>(l.span()), 0.0);
  for (int line = 0; line < l.howmany; ++line) {
    for (int i = 0; i < l.n; ++i) {
      const double x = static_cast<double>(i + 1) + 0.37 * static_cast<double>(line + seed);
      u[l.index(line, i)] =
          amp * (std::sin(0.31 * x) + 0.5 * std::cos(0.113 * x * x + 0.7) +
                 0.25 * std::sin(1.7 * x + 0.3 * line));
    }
  }
}

/// The basis vector of one axis mode: cos(pi p (i+1/2)/n) or
/// sin(pi (q+1) (j+1/2)/n).
double basisVector(RealBasis basis, int i, int mode, int n) {
  const double arg = kPi * (basis == RealBasis::CosineII
                                ? static_cast<double>(mode)
                                : static_cast<double>(mode + 1)) *
                     (static_cast<double>(i) + 0.5) / static_cast<double>(n);
  return basis == RealBasis::CosineII ? std::cos(arg) : std::sin(arg);
}

/**
 * \brief The exact forward transform, summed in long double:
 *        CosineII c_p = 2 sum_i u_i cos(pi p (i+1/2)/n)   (FFTW REDFT10)
 *        SineII   c_q = 2 sum_j u_j sin(pi (q+1)(j+1/2)/n) (FFTW RODFT10)
 * Written only at the VISITED positions of the layout.
 */
void exactForward(const Layout& l, RealBasis basis, const std::vector<double>& u,
                  std::vector<double>& c) {
  c.assign(u.size(), 0.0);
  for (int line = 0; line < l.howmany; ++line) {
    for (int p = 0; p < l.n; ++p) {
      long double sum = 0.0L;
      for (int i = 0; i < l.n; ++i) {
        sum += static_cast<long double>(u[l.index(line, i)]) *
               static_cast<long double>(basisVector(basis, i, p, l.n));
      }
      c[l.index(line, p)] = static_cast<double>(2.0L * sum);
    }
  }
}

/**
 * \brief The exact inverse transform, summed in long double, INCLUDING the
 *        1/(2n) the public inverse applies:
 *        CosineII u_i = (1/2n) [c_0 + 2 sum_{p>=1} c_p cos(pi p (i+1/2)/n)]
 *        SineII   u_j = (1/2n) [2 sum_{q<=n-2} c_q sin(pi (q+1)(j+1/2)/n)
 *                               + (-1)^j c_{n-1}]
 * The endpoint weights are the REDFT01/RODFT01 ones; the SineII last mode is
 * sin(pi n (j+1/2)/n) = (-1)^j.
 */
void exactInverse(const Layout& l, RealBasis basis, const std::vector<double>& c,
                  std::vector<double>& u) {
  u.assign(c.size(), 0.0);
  const long double inv = 1.0L / (2.0L * static_cast<long double>(l.n));
  for (int line = 0; line < l.howmany; ++line) {
    for (int i = 0; i < l.n; ++i) {
      long double sum = 0.0L;
      if (basis == RealBasis::CosineII) {
        sum += static_cast<long double>(c[l.index(line, 0)]);
        for (int p = 1; p < l.n; ++p) {
          sum += 2.0L * static_cast<long double>(c[l.index(line, p)]) *
                 static_cast<long double>(basisVector(basis, i, p, l.n));
        }
      } else {
        for (int q = 0; q + 1 < l.n; ++q) {
          sum += 2.0L * static_cast<long double>(c[l.index(line, q)]) *
                 static_cast<long double>(basisVector(basis, i, q, l.n));
        }
        const double last = c[l.index(line, l.n - 1)];
        sum += static_cast<long double>((i % 2 == 0) ? last : -last);
      }
      u[l.index(line, i)] = static_cast<double>(inv * sum);
    }
  }
}

/// All layouts every section walks: single line, X-pass and Y-pass of small
/// boxes, and the non-square pairs. X-pass of an nx x ny box is
/// (n = nx, howmany = ny, istride = 1, idist = nx); Y-pass is
/// (n = ny, howmany = nx, istride = nx, idist = 1).
std::vector<Layout> standardLayouts(int n) {
  return {{n, 1, 1, n},   // single line
          {n, 3, 1, n},   // X-pass of an nx = n, ny = 3 box (idist = nx)
          {n, 4, 4, 1},   // Y-pass of an nx = 4 box (istride = howmany = nx)
          {n, 2, 1, n}};  // two lines, contiguous
}

// ---------------------------------------------------------------------------
// Forward/inverse conventions against the exact sums, critical lengths.
// ---------------------------------------------------------------------------
void sectionConventionsVsExactSums() {
  std::printf("-- forward/inverse vs exact DFT sums (factor 2, 1/(2n), endpoints)\n");
  const int lengths[] = {1, 2, 3, 4, 5, 7, 15, 16, 64, 127, 128, 192, 256, 257, 509};
  for (const int n : lengths) {
    for (const RealBasis basis : {RealBasis::CosineII, RealBasis::SineII}) {
      for (const Layout& l : standardLayouts(n)) {
        const std::string tag = std::string(basis == RealBasis::CosineII ? "cos" : "sin") +
                                " " + describe(l);
        std::vector<double> u;
        fillInput(l, u, 1.0, 3);
        const std::vector<double> uCopy = u;

        RealLineTransform fwd(l.n, basis, l.howmany, l.istride, l.idist);
        std::vector<double> c(static_cast<std::size_t>(l.span()), 0.0);
        fwd.forward(u.data(), c.data());

        std::vector<double> cRef;
        exactForward(l, basis, u, cRef);
        const double eF = relLinf(c, cRef, l);
        expect(eF <= relTol(l.n), "forward vs exact sum " + tag +
                                      " relLinf=" + std::to_string(eF));

        // The inverse convention directly: deterministic coefficients through
        // the public inverse must reproduce (1/2n) * REDFT01/RODFT01 exactly.
        std::vector<double> coeff;
        fillInput(l, coeff, 0.83, 11);
        std::vector<double> back(static_cast<std::size_t>(l.span()), 0.0);
        fwd.inverse(coeff.data(), back.data());
        std::vector<double> backRef;
        exactInverse(l, basis, coeff, backRef);
        const double eI = relLinf(back, backRef, l);
        expect(eI <= relTol(l.n), "inverse vs exact sum " + tag +
                                      " relLinf=" + std::to_string(eI));

        // Round trip is the identity (this alone would NOT catch a matched
        // pair of scaling bugs, which is why the two checks above exist).
        std::vector<double> rt(static_cast<std::size_t>(l.span()), 0.0);
        fwd.inverse(c.data(), rt.data());
        const double eR = relL2(rt, uCopy, l);
        expect(eR <= relTol(l.n), "round trip identity " + tag +
                                      " relL2=" + std::to_string(eR));
      }
    }
  }

  // n = 1 explicitly: forward returns 2 * u[0] for BOTH bases, inverse with
  // the 1/(2n) returns u[0].
  for (const RealBasis basis : {RealBasis::CosineII, RealBasis::SineII}) {
    RealLineTransform t(1, basis, 1, 1, 1);
    const double u[1] = {1.25};
    double c[1] = {0.0};
    double back[1] = {0.0};
    t.forward(u, c);
    t.inverse(c, back);
    expect(c[0] == 2.0 * u[0], "n=1 forward is exactly 2*u[0]");
    expect(back[0] == u[0], "n=1 round trip is exact");
  }

  // Non-square boxes, both pass directions.
  const Layout nonSquare[] = {{17, 65, 1, 17}, {65, 17, 17, 1}, {129, 32, 1, 129},
                              {32, 129, 129, 1}, {256, 64, 1, 256}, {64, 256, 256, 1}};
  for (const Layout& l : nonSquare) {
    for (const RealBasis basis : {RealBasis::CosineII, RealBasis::SineII}) {
      std::vector<double> u;
      fillInput(l, u, 1.0, 5);
      RealLineTransform t(l.n, basis, l.howmany, l.istride, l.idist);
      std::vector<double> c(static_cast<std::size_t>(l.span()), 0.0);
      t.forward(u.data(), c.data());
      std::vector<double> cRef;
      exactForward(l, basis, u, cRef);
      const double e = relLinf(c, cRef, l);
      expect(e <= relTol(l.n), "non-square forward vs exact " + describe(l) +
                                   " relLinf=" + std::to_string(e));
    }
  }

  // Small-amplitude fields: the TRUE relative metric must still hold (a
  // max(1, ||ref||) denominator would hide a broken small-field path).
  for (const int n : {7, 64, 257}) {
    for (const RealBasis basis : {RealBasis::CosineII, RealBasis::SineII}) {
      const Layout l{n, 3, 1, n};
      std::vector<double> u;
      fillInput(l, u, 1e-6, 7);
      RealLineTransform t(l.n, basis, l.howmany, l.istride, l.idist);
      std::vector<double> c(static_cast<std::size_t>(l.span()), 0.0);
      t.forward(u.data(), c.data());
      std::vector<double> cRef;
      exactForward(l, basis, u, cRef);
      const double eLinf = relLinf(c, cRef, l);
      const double eL2 = relL2(c, cRef, l);
      expect(eLinf <= relTol(l.n) && eL2 <= relTol(l.n),
             "O(1e-6) field true relative metric n=" + std::to_string(n) +
                 " relLinf=" + std::to_string(eLinf) +
                 " relL2=" + std::to_string(eL2));
    }
  }
}

// ---------------------------------------------------------------------------
// Exact discrete eigenfunctions: a single mode in, a single mode out.
// ---------------------------------------------------------------------------
void sectionEigenfunctions() {
  std::printf("-- exact eigenfunctions (index shifts and DC weight traps)\n");
  for (const int n : {8, 17, 64}) {
    for (const RealBasis basis : {RealBasis::CosineII, RealBasis::SineII}) {
      const int modes[] = {0, 1, n / 2, n - 1};
      for (const int mode : modes) {
        if (mode < 0 || mode >= n) continue;
        const Layout l{n, 1, 1, n};
        std::vector<double> u(static_cast<std::size_t>(l.span()), 0.0);
        for (int i = 0; i < n; ++i) {
          u[static_cast<std::size_t>(i)] = basisVector(basis, i, mode, n);
        }
        RealLineTransform t(n, basis, 1, 1, n);
        std::vector<double> c(static_cast<std::size_t>(l.span()), 0.0);
        t.forward(u.data(), c.data());
        // Only the target mode may be nonzero; its amplitude is 2 * sum v^2.
        double offMode = 0.0;
        for (int p = 0; p < n; ++p) {
          if (p != mode) offMode = std::max(offMode, std::abs(c[static_cast<std::size_t>(p)]));
        }
        long double selfSum = 0.0L;
        for (int i = 0; i < n; ++i) {
          const long double v = basisVector(basis, i, mode, n);
          selfSum += v * v;
        }
        const double expected = static_cast<double>(2.0L * selfSum);
        const double onMode = std::abs(c[static_cast<std::size_t>(mode)]);
        expect(offMode <= 1e-12 * std::max(1.0, expected) &&
                   std::abs(onMode - expected) <= 1e-12 * std::max(1.0, expected),
               "eigenfunction mode " + std::to_string(mode) + " n=" + std::to_string(n) +
                   " basis=" + (basis == RealBasis::CosineII ? "cos" : "sin") +
                   " offMode=" + std::to_string(offMode));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Parseval, with the weights derived from the discrete orthogonality relation.
// ---------------------------------------------------------------------------
void sectionParseval() {
  std::printf("-- Parseval with orthogonality-derived weights\n");
  for (const int n : {1, 2, 7, 16, 65, 128}) {
    for (const RealBasis basis : {RealBasis::CosineII, RealBasis::SineII}) {
      // Pin the orthogonality sums the weights come from:
      //   sum_i v_p(i)^2 = n     for the constant cosine mode (p = 0) and the
      //                            alternating sine mode (q = n - 1)
      //   sum_i v_p(i)^2 = n / 2 for every other mode.
      for (int mode = 0; mode < n; ++mode) {
        long double s = 0.0L;
        for (int i = 0; i < n; ++i) {
          const long double v = basisVector(basis, i, mode, n);
          s += v * v;
        }
        const bool fullWeight =
            (basis == RealBasis::CosineII && mode == 0) ||
            (basis == RealBasis::SineII && mode == n - 1);
        const long double expected = fullWeight ? static_cast<long double>(n)
                                                : static_cast<long double>(n) / 2.0L;
        expect(std::abs(s - expected) <= 1e-12L * expected,
               "orthogonality sum n=" + std::to_string(n) +
                   " mode=" + std::to_string(mode));
      }

      // Parseval on a deterministic field, per line of an X-pass layout:
      //   CosineII: sum u^2 = (c_0^2 + 2 sum_{p>=1} c_p^2) / (4n)
      //   SineII:   sum u^2 = (2 sum_{q<=n-2} c_q^2 + c_{n-1}^2) / (4n)
      const Layout l{n, 3, 1, n};
      std::vector<double> u;
      fillInput(l, u, 1.0, 13);
      RealLineTransform t(n, basis, l.howmany, l.istride, l.idist);
      std::vector<double> c(static_cast<std::size_t>(l.span()), 0.0);
      t.forward(u.data(), c.data());
      for (int line = 0; line < l.howmany; ++line) {
        long double lhs = 0.0L;
        long double rhs = 0.0L;
        for (int i = 0; i < n; ++i) {
          const long double v = u[l.index(line, i)];
          lhs += v * v;
        }
        for (int p = 0; p < n; ++p) {
          const long double cv = c[l.index(line, p)];
          const bool fullWeight =
              (basis == RealBasis::CosineII && p == 0) ||
              (basis == RealBasis::SineII && p == n - 1);
          rhs += (fullWeight ? 1.0L : 2.0L) * cv * cv;
        }
        rhs /= 4.0L * static_cast<long double>(n);
        const double rel = static_cast<double>(
            std::abs(lhs - rhs) / (lhs > 0.0L ? lhs : 1.0L));
        expect(rel <= relTol(n), "Parseval n=" + std::to_string(n) +
                                     " line=" + std::to_string(line) +
                                     " rel=" + std::to_string(rel));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Read-only input invariant (the r2r counterpart of fft.r2c_input_preserved).
// ---------------------------------------------------------------------------
void sectionInputPreserved() {
  std::printf("-- r2r input preservation (bit-for-bit)\n");
  const Layout layouts[] = {{1, 1, 1, 1}, {1, 1, 1, 2048}, {2048, 1, 1, 2048},
                            {64, 3, 1, 64}, {64, 4, 4, 1}, {17, 65, 1, 17},
                            {65, 17, 17, 1}};
  for (const Layout& l : layouts) {
    for (const RealBasis basis : {RealBasis::CosineII, RealBasis::SineII}) {
      std::vector<double> u;
      fillInput(l, u, 1.0, 17);
      const std::vector<double> before = u;
      RealLineTransform t(l.n, basis, l.howmany, l.istride, l.idist);
      std::vector<double> out(static_cast<std::size_t>(l.span()), 0.0);
      t.forward(u.data(), out.data());
      expect(u == before, "forward keeps input bit-for-bit " + describe(l));
      t.inverse(u.data(), out.data());
      expect(u == before, "inverse keeps input bit-for-bit " + describe(l));
    }
  }
}

// ---------------------------------------------------------------------------
// Aliasing and constructor contracts.
// ---------------------------------------------------------------------------
template <typename Fn>
bool throwsInvalidArgument(Fn&& fn) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

/**
 * \brief The collective-entry refusal shape: core::collectiveGuard coordinates
 *        the rank-local std::invalid_argument across ranks and rethrows it as
 *        a std::runtime_error carrying the "where: reason" message (the
 *        core::collectiveFailure contract), so the API boundary type is
 *        runtime_error, not invalid_argument.
 */
template <typename Fn>
bool throwsCollectiveRefusal(Fn&& fn, const std::string& messagePart) {
  try {
    fn();
  } catch (const std::runtime_error& error) {
    return std::string(error.what()).find(messagePart) != std::string::npos;
  } catch (...) {
    return false;
  }
  return false;
}

void sectionAliasingAndValidation() {
  std::printf("-- aliasing and constructor contracts\n");
  const Layout l{8, 3, 1, 8};
  const int span = l.span();
  std::vector<double> buf(static_cast<std::size_t>(2 * span + 2), 0.0);
  {
    std::vector<double> u;
    fillInput(l, u, 1.0, 19);
    std::memcpy(buf.data(), u.data(), static_cast<std::size_t>(span) * sizeof(double));
  }
  RealLineTransform t(l.n, RealBasis::CosineII, l.howmany, l.istride, l.idist);
  double* in = buf.data();
  double* out = buf.data() + span + 1;  // distinct, non-overlapping region

  expect(throwsInvalidArgument([&] { t.forward(in, in); }),
         "forward with identical in/out throws");
  expect(throwsInvalidArgument([&] { t.inverse(in, in); }),
         "inverse with identical in/out throws");
  expect(throwsInvalidArgument([&] { t.forward(in, in + 1); }),
         "forward with partial forward overlap throws");
  expect(throwsInvalidArgument([&] { t.forward(in + 1, in); }),
         "forward with partial backward overlap throws");
  expect(throwsInvalidArgument([&] { t.forward(nullptr, out); }),
         "forward with null input throws");
  expect(throwsInvalidArgument([&] { t.forward(in, nullptr); }),
         "forward with null output throws");
  // The adjacent, NON-overlapping boundary out == in + span must succeed.
  bool adjacentOk = true;
  try {
    t.forward(in, in + span);
  } catch (...) {
    adjacentOk = false;
  }
  expect(adjacentOk, "adjacent out == in + span succeeds");

  // Constructor validation.
  expect(throwsInvalidArgument([] { RealLineTransform x(0, RealBasis::CosineII, 1, 1, 1); }),
         "ctor refuses n = 0");
  expect(throwsInvalidArgument([] { RealLineTransform x(4, RealBasis::CosineII, 0, 1, 4); }),
         "ctor refuses howmany = 0");
  expect(throwsInvalidArgument([] { RealLineTransform x(4, RealBasis::CosineII, 1, 0, 4); }),
         "ctor refuses istride = 0");
  expect(throwsInvalidArgument([] { RealLineTransform x(4, RealBasis::CosineII, 1, 1, 0); }),
         "ctor refuses idist = 0");
  expect(throwsInvalidArgument([] { RealLineTransform x(-3, RealBasis::CosineII, 1, 1, 1); }),
         "ctor refuses negative n");
  expect(throwsInvalidArgument([] {
           RealLineTransform x(2, RealBasis::CosineII, 2, 1,
                               std::numeric_limits<int>::max());
         }),
         "ctor refuses span > INT_MAX");

  // RealTransform field level: distinct buffers work, applyInverse accepts
  // rhs == out (the coefficient division happens in `out` before the inverse
  // passes read it back).
  const int nx = 17;
  const int ny = 9;
  RealTransform rt(nx, ny, 0.5, 0.25, RealBasis::CosineII, RealBasis::SineII);
  alouette::Field<double> rhs("rhs", nx, ny);
  alouette::Field<double> outA("outA", nx, ny);
  alouette::Field<double> outB("outB", nx, ny);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      rhs.host(i, j) = std::sin(0.3 * i + 0.1 * j) + 0.2 * std::cos(0.07 * i * j);
    }
  }
  rt.applyInverse(rhs, outA, 1.3, 0.7);
  rt.applyInverse(rhs, rhs, 1.3, 0.7);  // in-place: rhs becomes the result
  double worst = 0.0;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      worst = std::max(worst, std::abs(rhs.host(i, j) - outA.host(i, j)));
    }
  }
  expect(worst <= 1e-13, "RealTransform::applyInverse accepts rhs == out");
  // forward/inverse through distinct fields round-trip.
  alouette::Field<double> coeff("coeff", nx, ny);
  alouette::Field<double> back("back", nx, ny);
  alouette::Field<double> field("field", nx, ny);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      field.host(i, j) = std::cos(0.21 * i - 0.13 * j);
    }
  }
  rt.forward(field, coeff);
  rt.inverse(coeff, back);
  worst = 0.0;
  double scale = 0.0;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      worst = std::max(worst, std::abs(back.host(i, j) - field.host(i, j)));
      scale = std::max(scale, std::abs(field.host(i, j)));
    }
  }
  expect(worst <= 1e-12 * scale, "RealTransform forward/inverse round trip");
}

// ---------------------------------------------------------------------------
// BatchedR2C<HostExec>: exact DFT, unnormalised pair, Hermitian endpoints,
// preconditions. NOTE: the header contract explicitly PERMITS the host backend
// to overwrite its inputs (FFTW's executor does), so the test copies every
// buffer it still needs instead of asserting read-only inputs here.
// ---------------------------------------------------------------------------
void sectionBatchedR2C() {
  std::printf("-- BatchedR2C<HostExec>\n");
  const alouette::detail::HostExec exec{};
  for (const int m : {2, 4, 6, 128, 254, 514}) {
    for (const int batch : {1, 7, 32}) {
      const int half = m / 2 + 1;
      std::vector<double> real(static_cast<std::size_t>(m) * batch);
      for (int b = 0; b < batch; ++b) {
        for (int i = 0; i < m; ++i) {
          real[static_cast<std::size_t>(b * m + i)] =
              std::sin(0.29 * i + 0.61 * b) + 0.3 * std::cos(0.053 * i * b + 0.2);
        }
      }
      const std::vector<double> realCopy = real;
      std::vector<Kokkos::complex<double>> spec(static_cast<std::size_t>(half) * batch);
      std::vector<double> work(static_cast<std::size_t>(m) * batch);

      alouette::detail::BatchedR2C<alouette::detail::HostExec> t(exec, m, batch);
      std::memcpy(work.data(), real.data(), real.size() * sizeof(double));
      t.forward(work.data(), spec.data());

      // Exact unnormalised DFT per line, summed in long double.
      double worst = 0.0;
      for (int b = 0; b < batch; ++b) {
        for (int k = 0; k < half; ++k) {
          long double re = 0.0L;
          long double im = 0.0L;
          for (int j = 0; j < m; ++j) {
            const long double angle =
                -2.0L * static_cast<long double>(kPi) * k * j / m;
            const long double v = realCopy[static_cast<std::size_t>(b * m + j)];
            re += v * std::cos(angle);
            im += v * std::sin(angle);
          }
          const auto got = spec[static_cast<std::size_t>(b * half + k)];
          worst = std::max(worst, std::abs(got.real() - static_cast<double>(re)));
          worst = std::max(worst, std::abs(got.imag() - static_cast<double>(im)));
        }
      }
      double scale = 0.0;
      for (const double v : realCopy) scale = std::max(scale, std::abs(v));
      expect(worst <= 1e-11 * scale * m,
             "r2c vs exact DFT m=" + std::to_string(m) +
                 " batch=" + std::to_string(batch) +
                 " worst=" + std::to_string(worst));

      // Hermitian endpoints k = 0 and k = m/2 are purely real.
      bool endpointsReal = true;
      for (int b = 0; b < batch; ++b) {
        if (std::abs(spec[static_cast<std::size_t>(b * half)].imag()) > 1e-12 * scale * m ||
            std::abs(spec[static_cast<std::size_t>(b * half + half - 1)].imag()) >
                1e-12 * scale * m) {
          endpointsReal = false;
        }
      }
      expect(endpointsReal, "Hermitian endpoints real m=" + std::to_string(m));

      // The unnormalised pair: backward(forward(u)) = m * u, so the round trip
      // DIVIDED BY m is the identity (FieldRealTransform applies that 1/m).
      std::vector<Kokkos::complex<double>> specCopy = spec;
      std::vector<double> back(static_cast<std::size_t>(m) * batch, 0.0);
      t.backward(specCopy.data(), back.data());
      double rt = 0.0;
      for (std::size_t i = 0; i < back.size(); ++i) {
        rt = std::max(rt, std::abs(back[i] / m - realCopy[i]));
      }
      expect(rt <= 1e-12 * scale,
             "r2c/c2r round trip divided by m m=" + std::to_string(m) +
                 " batch=" + std::to_string(batch) + " err=" + std::to_string(rt));
    }
  }

  // Preconditions (both host backends share them).
  expect(throwsInvalidArgument([&] {
           alouette::detail::BatchedR2C<alouette::detail::HostExec> t(exec, 0, 4);
         }),
         "BatchedR2C refuses m = 0");
  expect(throwsInvalidArgument([&] {
           alouette::detail::BatchedR2C<alouette::detail::HostExec> t(exec, 3, 4);
         }),
         "BatchedR2C refuses odd m");
  expect(throwsInvalidArgument([&] {
           alouette::detail::BatchedR2C<alouette::detail::HostExec> t(exec, 4, 0);
         }),
         "BatchedR2C refuses batch = 0");
  expect(throwsInvalidArgument([&] {
           alouette::detail::BatchedR2C<alouette::detail::HostExec> t(
               exec, 2, std::numeric_limits<int>::max());
         }),
         "BatchedR2C refuses m * batch > INT_MAX");
}

// ---------------------------------------------------------------------------
// FieldRealTransform slab contracts at np = 1 (the distributed alias refusals
// are collective and live in bc.distributed_*).
// ---------------------------------------------------------------------------
void sectionFieldRealTransform() {
  std::printf("-- FieldRealTransform slab contracts (np = 1)\n");
  const int nx = 17;
  const int ny = 9;
  alouette::core::BoundaryGrid grid(nx, ny, 1.7, 0.9,
                                    alouette::Runtime::mpiComm());
  alouette::detail::FieldRealTransform frt(grid, RealBasis::CosineII,
                                           RealBasis::SineII,
                                           alouette::ExecutionKind::Host);
  alouette::Field<double> rows("rows", nx, ny);
  alouette::Field<double> columns("columns", nx, ny);
  alouette::Field<double> back("back", nx, ny);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      rows.host(i, j) = std::sin(0.23 * i + 0.31 * j) + 0.4 * std::cos(0.11 * i * j);
    }
  }
  const alouette::Field<double> rowsCopy(rows);

  frt.forward(rows, columns);
  frt.inverse(columns, back);
  double worst = 0.0;
  double scale = 0.0;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      worst = std::max(worst, std::abs(back.host(i, j) - rowsCopy.host(i, j)));
      scale = std::max(scale, std::abs(rowsCopy.host(i, j)));
    }
  }
  expect(worst <= 1e-12 * scale,
         "FieldRealTransform forward/inverse round trip err=" +
             std::to_string(worst));

  expect(throwsCollectiveRefusal([&] { frt.forward(rows, rows); }, "distinct"),
         "FieldRealTransform::forward refuses &rows == &columns");
  expect(throwsCollectiveRefusal([&] { frt.inverse(columns, columns); }, "distinct"),
         "FieldRealTransform::inverse refuses identical slabs");

  // applyInverse accepts rhs == out and agrees with the distinct-buffer call.
  alouette::Field<double> outA("outA", nx, ny);
  alouette::Field<double> inPlace("inPlace", nx, ny);
  inPlace = rowsCopy;
  frt.applyInverse(rowsCopy, outA, 1.1, 0.6);
  frt.applyInverse(inPlace, inPlace, 1.1, 0.6);
  worst = 0.0;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      worst = std::max(worst, std::abs(inPlace.host(i, j) - outA.host(i, j)));
    }
  }
  expect(worst <= 1e-13, "FieldRealTransform::applyInverse accepts rhs == out");
}

}  // namespace

/**
 * \brief Run every host-backend gate and report the failure count.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 when every check passed, 1 otherwise.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  sectionConventionsVsExactSums();
  sectionEigenfunctions();
  sectionParseval();
  sectionInputPreserved();
  sectionAliasingAndValidation();
  sectionBatchedR2C();
  sectionFieldRealTransform();
  alouette::Runtime::finalize();
  std::printf("%s: host FFT backend (%d failures)\n",
              failures == 0 ? "PASS" : "FAIL", failures);
  std::fflush(stdout);
  return failures == 0 ? 0 : 1;
}
