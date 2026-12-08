// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_periodic_physics.cxx
 * \brief Check periodic CH and AC physics on Host and CUDA from shared initial fields.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "free_energy_registry.h"
#include "test_free_energy_registry.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace alouette;
constexpr double kTau = 2 * std::numbers::pi;
constexpr double kMassTol = 1e-12;
constexpr double kEnergyRiseTol = 1e-12;  // absolute per unit volume
constexpr double kGrowthTol = 0.02;
constexpr double kCurvatureTol = 0.05;
constexpr double kFlatProfileTol = 1e-4;
constexpr double kFlatTransverseTol = 1e-10;
constexpr double kDtRatioTol = 0.1;
constexpr int kShort = 12;
constexpr int kMassSteps = 10000;

void require(bool ok, std::string_view message) {
  if (!ok) throw std::runtime_error(std::string(message));
}

std::unique_ptr<Model> make_any_model(const std::string& name) {
  if (auto model = generated::make_model(name)) return model;
  return test_generated::make_model(name);
}

struct Files {
  std::ifstream ic;
  std::ofstream seed, fields, reductions;
  bool seeding;
  bool smoke;

  Files(std::string_view mode, const std::string& prefix, bool short_run)
      : seeding(mode == "seed"), smoke(short_run) {
    ic.exceptions(std::ios::failbit | std::ios::badbit);
    for (auto* out : {&seed, &fields, &reductions})
      out->exceptions(std::ios::failbit | std::ios::badbit);
    if (seeding) seed.open(prefix + ".ic", std::ios::binary);
    else {
      ic.open(prefix + ".ic", std::ios::binary);
      fields.open(prefix + "." + std::string(mode) + ".fields", std::ios::binary);
      reductions.open(prefix + "." + std::string(mode) + ".reductions");
      reductions << std::setprecision(17);
    }
  }

  void finish() {
    if (seeding) seed.close();
    else {
      require(ic.peek() == std::char_traits<char>::eof(), "unconsumed initial-condition data");
      fields.close();
      reductions.close();
    }
  }
};

void write_field(std::ofstream& out, const Field<double>& f) {
  out.write(static_cast<const char*>(static_cast<const void*>(f.data())), f.size() * sizeof(double));
}

template <class Init, class Run>
void fixture(Files& files, ExecutionKind exec, FftKind fft, const SpectralGrid& g,
             std::string_view name, double dt, Init init, Run run) {
  const auto model = make_any_model(std::string(name));
  require(static_cast<bool>(model), "unknown model");
  Field<double> staging("physics staging", g.Nx, g.Ny, g.Nz);
  if (files.seeding) {
    for (int a = 0; a < model->n_fields(); ++a) {
      for (int k = 0; k < g.Nz; ++k)
        for (int j = 0; j < g.Ny; ++j)
          for (int i = 0; i < g.Nx; ++i) staging.host(i, j, k) = init(a, i, j, k);
      write_field(files.seed, staging);
    }
    return;
  }
  StabilizedSemiImplicit solver(g, *model, dt, nullptr, fft, exec);
  require(solver.execution() == exec, "wrong execution backend");
  for (int a = 0; a < model->n_fields(); ++a) {
    files.ic.read(static_cast<char*>(static_cast<void*>(staging.data())), staging.size() * sizeof(double));
    solver.field(a).copy_from(staging);
  }
  run(solver, staging);
}

double volume(const SpectralGrid& g) { return g.Lx * g.Ly * g.Lz; }

struct Energy {
  StabilizedSemiImplicit& solver;
  double previous, initial, worst_rise{};

  explicit Energy(StabilizedSemiImplicit& s)
      : solver(s), previous(s.lyapunov() / volume(s.grid())), initial(previous) {
    require(std::isfinite(initial), "nonfinite initial Helmholtz");
  }

  void sample() {
    const auto current = solver.lyapunov() / volume(solver.grid());
    const auto rise = current - previous;
    if (rise > kEnergyRiseTol)
      std::cerr << "Helmholtz rise/volume=" << rise << " at t=" << solver.time() << '\n';
    require(std::isfinite(current) && rise <= kEnergyRiseTol, "Helmholtz increased");
    worst_rise = std::max(worst_rise, rise);
    previous = current;
  }
};

void step(StabilizedSemiImplicit& solver) {
  const auto before = field_transfers();
  solver.step();
  const auto after = field_transfers();
  require(before.host_to_device_bytes == after.host_to_device_bytes &&
          before.device_to_host_bytes == after.device_to_host_bytes,
          "bulk transfer inside output-free step");
}

void snapshot(Files& files, const StabilizedSemiImplicit& solver, Field<double>& staging) {
  for (int a = 0; a < solver.n_fields(); ++a) {
    staging.copy_from(solver.field(a));
    write_field(files.fields, staging);
  }
}

double mean(const StabilizedSemiImplicit& s) {
  const auto state = s.state_diagnostics(0);
  require(state.finite && std::isfinite(state.mass), "nonfinite CH state or mass");
  return state.mass / volume(s.grid());
}

void conservation(Files& files, ExecutionKind exec, FftKind fft, bool three_d) {
  constexpr double c0 = 0.2;
  const SpectralGrid g(16, 12, three_d ? 10 : 1, kTau, kTau, three_d ? kTau : 1.0);
  fixture(files, exec, fft, g, "spinodal_ch", 0.001, [&](int, int i, int j, int k) {
    const double x = i * g.dx, y = j * g.dy, z = k * g.dz;
    return c0 + 0.06 * (std::cos(x) + std::cos(2*y) + std::sin(x+y+z));
  }, [&](auto& s, auto& staging) {
    Energy energy(s);
    const auto m0 = mean(s);
    double drift = 0;
    const int steps = files.smoke ? kShort : kMassSteps;
    files.reductions << "ch.initial_mean " << m0 << "\nch.initial_energy " << energy.initial << '\n';
    for (int n = 1; n <= steps; ++n) {
      step(s);
      energy.sample();
      drift = std::max(drift, std::abs(mean(s) - c0) / c0);
      if (n == kShort) {
        snapshot(files, s, staging);
        files.reductions << "ch.short_mean " << mean(s) << "\nch.short_energy " << energy.previous << '\n';
      }
    }
    require(drift < kMassTol, "CH mass departed from analytic nonzero mean");
    require(energy.initial - energy.previous > 1e-5, "CH energy decay lacks signal");
    std::cout << "CH steps=" << steps << " relative_mean_error=" << drift
              << " energy_drop/volume=" << energy.initial - energy.previous
              << " max_rise/volume=" << energy.worst_rise << '\n';
  });
}

void growth(Files& files, ExecutionKind exec, FftKind fft, bool three_d) {
  const SpectralGrid g(16, 16, three_d ? 16 : 1, kTau, kTau, three_d ? kTau : 1.0);
  constexpr double eps = 1e-4, c0 = 0.2, dt = 1e-4;
  constexpr int steps = 200;
  for (int mode : {1, 2, 3}) {
    const auto wave = [&](int i, int j, int k) {
      const double x = mode == 1 ? i*g.dx : (three_d && mode == 2 ? k*g.dz : j*g.dy);
      return std::cos(mode * x);
    };
    fixture(files, exec, fft, g, "spinodal_ch", dt, [&](int, int i, int j, int k) {
      return c0 + eps * wave(i,j,k);
    }, [&](auto& s, auto& staging) {
      const int count = files.smoke ? kShort : steps;
      for (int n = 1; n <= count; ++n) {
        step(s);
        if (n == kShort) snapshot(files, s, staging);
      }
      staging.copy_from(s.field(0));
      double proj = 0;
      for (int k = 0; k < g.Nz; ++k)
        for (int j = 0; j < g.Ny; ++j)
          for (int i = 0; i < g.Nx; ++i) proj += (staging.host(i,j,k)-c0) * wave(i,j,k);
      const double rate = std::log(2*proj / (staging.size()*eps)) / (count*dt);
      // M1 dispersion anchor, independently evaluated at c0 (M=1, kappa=1/8).
      const double k2 = mode * mode;
      const double expected = -k2 * (3*c0*c0 - 1 + k2/8);
      std::cout << "CH mode=" << mode << " rate=" << rate << " analytic=" << expected << '\n';
      require(std::abs(rate / expected - 1) < kGrowthTol, "CH dispersion error");
    });
  }
}

double phase(double signed_distance) {
  // Same diffuse two-grain initial profile as the M1 shrinkage test.
  return 0.5 * (1 + std::tanh(signed_distance / std::sqrt(8.0/3.0)));
}

void flat(Files& files, ExecutionKind exec, FftKind fft, bool three_d) {
  const SpectralGrid g(8, three_d ? 8 : 192, three_d ? 192 : 1,
                       4.0, three_d ? 4.0 : 40.0, three_d ? 40.0 : 1.0);
  const auto init = [&](int a, int, int j, int k) {
    const double q = three_d ? k*g.dz : j*g.dy;
    // With the other OPs zero, the single active well has the exact isolated
    // planar tanh solution. Two separated walls remove the periodic seam.
    return a == 0 ? std::tanh((10.0 - std::abs(q - 20.0)) / std::sqrt(2.0)) : 0.0;
  };
  fixture(files, exec, fft, g, "grain_growth", 0.01, init, [&](auto& s, auto& staging) {
    const int steps = files.smoke ? kShort : 100;
    Energy energy(s);
    for (int n = 1; n <= steps; ++n) {
      step(s);
      energy.sample();
      if (n == kShort) snapshot(files, s, staging);
    }
    double profile = 0, transverse = 0;
    for (int a = 0; a < s.n_fields(); ++a) {
      staging.copy_from(s.field(a));
      for (int k = 0; k < g.Nz; ++k)
        for (int j = 0; j < g.Ny; ++j)
          for (int i = 0; i < g.Nx; ++i) {
            const auto u = staging.host(i,j,k);
            require(std::isfinite(u), "nonfinite planar profile");
            profile = std::max(profile, std::abs(u-init(a,i,j,k)));
            transverse = std::max(transverse, std::abs(u-staging.host(0,three_d ? 0 : j,k)));
          }
    }
    std::cout << "AC flat max_profile_change=" << profile << " transverse=" << transverse
              << " max_rise/volume=" << energy.worst_rise << '\n';
    require(profile < kFlatProfileTol && transverse < kFlatTransverseTol,
            "periodic planar profile did not stay stationary and flat");
    files.reductions << "flat.final_energy " << energy.previous << '\n';
  });
}

double axis_radius(const Field<double>& inside, const Field<double>& outside,
                   const SpectralGrid& g, int axis) {
  const std::array extents{g.Nx,g.Ny,g.Nz};
  const std::array spacing{g.dx,g.dy,g.dz};
  std::array center{g.Nx/2,g.Ny/2,g.Nz/2};
  auto p = center;
  const auto difference = [&](const auto& q) {
    return inside.host(q[0],q[1],q[2]) - outside.host(q[0],q[1],q[2]);
  };
  double sum = 0;
  for (int sign : {-1, 1}) {
    double prior = difference(center);
    bool found = false;
    require(prior > 0.0, "grain center missing");
    for (int m = 1; m < extents[axis]/2; ++m) {
      p[axis] = center[axis] + sign*m;
      const double u = difference(p);
      require(std::isfinite(u), "nonfinite grain profile");
      if (u <= 0.0) {
        sum += spacing[axis] * (m-1 + prior/(prior-u));
        found = true;
        break;
      }
      prior = u;
    }
    require(found, "grain has no interface crossing");
  }
  return sum/2;
}

void shrink(Files& files, ExecutionKind exec, FftKind fft, bool three_d) {
  constexpr int n = 48, start = 100, end = 500;
  constexpr double length = 28.0, r0 = 8.0, dt = 0.005;
  const int dim = three_d ? 3 : 2;
  const SpectralGrid g(n,n,three_d ? n : 1,length,length,three_d ? length : 1.0);
  fixture(files, exec, fft, g, "grain_growth", dt, [&](int a, int i, int j, int k) {
    const double x = i*g.dx-length/2, y = j*g.dy-length/2, z = three_d ? k*g.dz-length/2 : 0.0;
    const double p = phase(r0 - std::sqrt(x*x+y*y+z*z));
    return a == 0 ? p : (a == 1 ? 1-p : 0.0);
  }, [&](auto& s, auto& staging) {
    Energy energy(s);
    Field<double> outside("exterior order parameter", g.Nx, g.Ny, g.Nz);
    const auto r2 = [&] {
      staging.copy_from(s.field(0));
      outside.copy_from(s.field(1));
      double sum = 0;
      for (int axis = 0; axis < dim; ++axis) {
        const double r = axis_radius(staging, outside, g, axis);
        sum += r*r;
      }
      return sum/dim;
    };
    double start_r2 = 0;
    for (int m = 1; m <= (files.smoke ? kShort : end); ++m) {
      step(s);
      energy.sample();
      if (m == kShort) snapshot(files, s, staging);
      if (m == start) start_r2 = r2();
    }
    if (!files.smoke) {
      // Mean-curvature law for a circle/sphere: dR²/dt = -2(d-1) M kappa.
      const auto slope = (r2()-start_r2)/((end-start)*dt);
      const double expected = -2.0*(dim-1);
      std::cout << "AC grain R^2 slope=" << slope << " analytic=" << expected
                << " energy_drop/volume=" << energy.initial - energy.previous
                << " max_rise/volume=" << energy.worst_rise << '\n';
      require(std::abs(slope / expected - 1) < kCurvatureTol, "AC curvature shrinkage error");
      require(energy.initial - energy.previous > 1e-4, "AC energy decay lacks signal");
    }
    files.reductions << "grain.initial_energy " << energy.initial
                     << "\ngrain.final_energy " << energy.previous << '\n';
  });
}

void time_order(Files& files, ExecutionKind exec, FftKind fft, bool three_d) {
  const SpectralGrid g(16, 16, three_d ? 5 : 1, kTau, kTau, three_d ? kTau : 1.0);
  // Same manufactured solution/source as the M1 dt gate, extruded in z.
  const auto exact = [&](int i, int j, double t) {
    return std::exp(-t) * std::sin(i*g.dx) * std::sin(j*g.dy);
  };
  double errors[2]{};
  constexpr int coarse = 100;
  constexpr double horizon = 0.2;
  for (int leg = 0; leg < 2; ++leg) {
    const int steps = (files.smoke ? kShort : coarse) * (leg+1);
    const double dt = horizon / (coarse*(leg+1));
    fixture(files, exec, fft, g, "mms_ac", dt, [&](int, int i, int j, int) {
      return exact(i,j,0);
    }, [&](auto& s, auto& staging) {
      for (int n = 0; n < steps; ++n) step(s);
      snapshot(files, s, staging);
      const double time = steps*dt;
      require(std::abs(s.time()-time) < 1e-13, "wrong MMS final time");
      double sum = 0;
      for (int k = 0; k < g.Nz; ++k)
        for (int j = 0; j < g.Ny; ++j)
          for (int i = 0; i < g.Nx; ++i) {
            const double d = staging.host(i,j,k) - exact(i,j,time);
            sum += d*d;
          }
      errors[leg] = std::sqrt(sum/staging.size());
    });
  }
  if (!files.seeding) {
    const double ratio = errors[0]/errors[1];
    std::cout << "AC MMS L2=" << errors[0] << '/' << errors[1] << " ratio=" << ratio << '\n';
    require(std::abs(ratio-2.0) < kDtRatioTol && errors[1] < 0.002, "AC temporal order error");
  }
}
}  // namespace

/**
 * \brief Generate shared fixture bytes or run one execution/FFT combination.
 * \param argc Argument count.
 * \param argv Mode, dimension, FFT kind, file prefix, optional smoke selector.
 * \return Zero on success, nonzero on a failed check.
 */
int main(int argc, char** argv) {
  try {
    require(argc == 5 || (argc == 6 && std::string_view(argv[5]) == "smoke"), "invalid arguments");
    const std::string_view mode = argv[1], dim = argv[2], kind = argv[3];
    require(mode == "seed" || mode == "host" || mode == "cuda", "invalid execution mode");
    require(dim == "2" || dim == "3", "invalid dimension");
    require(kind == "r2c" || kind == "c2c", "invalid FFT kind");
    Runtime::init(argc, argv);
    try {
      int ranks = 0;
      require(MPI_Comm_size(MPI_COMM_WORLD, &ranks) == MPI_SUCCESS && ranks == 1,
              "periodic physics worker requires one rank");
      const auto exec = mode == "cuda" ? ExecutionKind::Cuda : ExecutionKind::Host;
      const auto fft = kind == "r2c" ? FftKind::R2C : FftKind::C2C;
      Files files(mode, argv[4], argc == 6);
      std::cout << std::setprecision(9) << mode << ' ' << dim << "D " << kind << '\n';
      conservation(files, exec, fft, dim == "3");
      growth(files, exec, fft, dim == "3");
      flat(files, exec, fft, dim == "3");
      shrink(files, exec, fft, dim == "3");
      time_order(files, exec, fft, dim == "3");
      files.finish();
    } catch (...) {
      Runtime::finalize();
      throw;
    }
    Runtime::finalize();
  } catch (const std::exception& ex) {
    std::cerr << "FAIL: " << ex.what() << '\n';
    return 1;
  }
  return 0;
}
