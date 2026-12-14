// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file FissionGas.cxx
 * \brief The fission-gas model: the assembly of the generated kernels into
 *        the framework's operator.
 * \author Tommaso Barani
 */
#include "alouette/models/FissionGas.h"
#include "alouette/models/PhysicsIdentity.h"

#include <nlohmann/json.hpp>

#include "alouette/core/Collective.h"
#include "fission_gas_interpolation.h"
#include "fission_gas_thermodynamics.h"

#include <atomic>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace alouette {
namespace {

/// Kim et al.'s (2022) barrier coefficient m = (6 sigma_GB)/l, with
/// sigma_GB = 1.5 J/m^2 and l = 480 nm.
constexpr double kKimBarrierCoefficient = 1.875e7;   // J/m^3
/// Kim et al.'s gradient coefficient kappa = (3/4) sigma_GB l.
constexpr double kKimGradientCoefficient = 5.4e-7;   // J/m
/// Kim et al.'s grain-grain interaction coefficient.
constexpr double kKimGrainInteraction = 1.5;
/// Kim et al.'s bubble-grain interaction coefficient.
constexpr double kKimBubbleInteraction = 0.922;

/**
 * \brief Run a cell loop whose body may refuse, and turn a refusal into a
 *        UNIFORM, collective one.
 *
 * The pointwise kernel refuses per cell (Q = 0, a non-finite value), and a
 * refusal on ONE rank only would unwind that rank while its peers walk
 * into the next collective: the measured F07 hang. So the refusal is caught
 * INSIDE the cell loop (an exception must not leave a Kokkos parallel
 * region), counted atomically, and reduced through core::collective_failure
 * BEFORE the next collective, so that every rank throws the same message.
 *
 * \param nx The local extent along the first axis.
 * \param ny The local extent along the second axis.
 * \param nz The local extent along the third axis.
 * \param what What the loop was doing, for the refusal message.
 * \param mpi_comm The communicator the refusal is reduced over: the model's
 *        set communicator (MPI_COMM_SELF for a serial micro handle) or, when
 *        unset, Runtime::mpi_comm(). Resolved by the caller AT CALL TIME so
 *        the default path is exactly the historical world behaviour.
 * \param body The cell body, called with the cell index.
 * \throws std::runtime_error If any rank's loop refused a cell.
 */
template <typename Body>
void guarded_cells(int nx, int ny, int nz, const char* what, void* mpi_comm,
                   Body&& body) {
  std::atomic<int> failures{0};
  Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
    try {
      body(ijk);
    } catch (const std::exception&) {
      failures.fetch_add(1, std::memory_order_relaxed);
    }
  });
  const std::string refusal = core::collective_failure(
      failures.load(std::memory_order_relaxed) == 0,
      std::string("fission-gas: a cell was refused by the pointwise kernel (") +
          what + ")",
      mpi_comm);
  if (!refusal.empty()) {
    throw std::runtime_error(refusal);
  }
}

}  // namespace

void* FissionGas::guard_comm() const {
  // At CALL TIME, on purpose: an un-set model must resolve exactly what the
  // pre-plumb code read, at the same point, so the default path is unchanged.
  return (mpi_comm_ != nullptr) ? mpi_comm_ : Runtime::mpi_comm();
}

void FissionGas::set_mpi_comm(void* mpi_comm) { mpi_comm_ = mpi_comm; }

FissionGasParams FissionGas::kim_parameters(std::size_t grains) {
  if (grains == 0) {
    throw std::invalid_argument(
        "FissionGas::kim_parameters: at least one grain is required");
  }
  const std::size_t phases = grains + 1;  // the grains and the bubble
  FissionGasParams params;
  params.phases = phases;
  params.barrier_coeff = kKimBarrierCoefficient;
  params.kappa = kKimGradientCoefficient;
  // Kim's Table 1: the bubble equilibrates at c_g = 0.454 and c_v = 0.546
  // (the Vac-Xe edge), and the matrix values are exp(-3 eV/kT), represented
  // here by the small-concentration stand-in 0 (the stage-1 fixtures' choice,
  // recorded in the plan). The FACTORY sets them explicitly: the struct
  // defaults cannot express "different for the two species", and a vacancy
  // bubble value of 0.454 silently changes the Gibbs-Thomson closure by 10%.
  params.gas = {2.57e9, 9.0e10, 0.0, 0.454};
  params.vacancy = {2.57e9, 9.0e10, 0.0, 0.546};
  params.interaction.assign(phases * phases, 0.0);
  for (std::size_t i = 0; i < phases; ++i) {
    for (std::size_t j = i + 1; j < phases; ++j) {
      const double value = (i == 0 || j == 0) ? kKimBubbleInteraction
                                               : kKimGrainInteraction;
      params.interaction[i * phases + j] = value;
      params.interaction[j * phases + i] = value;
    }
  }
  return params;
}

FissionGas::FissionGas(FissionGasParams params) : p_(std::move(params)) {
  phases_ = p_.phases;
  if (phases_ < 2) {
    throw std::invalid_argument(
        "FissionGas: at least two order parameters are required (the bubble "
        "and one grain)");
  }
  if (phases_ > max_phases) {
    throw std::invalid_argument(
        "FissionGas: the number of order parameters exceeds the model's "
        "compile-time cap");
  }
  if (p_.interaction.size() != phases_ * phases_) {
    throw std::invalid_argument(
        "FissionGas: the interaction table must be count x count");
  }
  if (p_.atomic_volume <= 0.0 || !std::isfinite(p_.atomic_volume)) {
    throw std::invalid_argument(
        "FissionGas: the atomic volume must be positive and finite");
  }
  if (p_.mobility < 0.0 || !std::isfinite(p_.mobility)) {
    throw std::invalid_argument(
        "FissionGas: the mobility must be non-negative and finite");
  }
  if (p_.diffusivity_gas < 0.0 || p_.diffusivity_vacancy < 0.0 ||
      p_.reference_diffusivity_gas < 0.0 ||
      p_.reference_diffusivity_vacancy < 0.0) {
    throw std::invalid_argument(
        "FissionGas: the diffusivities must be non-negative");
  }
  if (!std::isfinite(p_.stabilization) || !std::isfinite(p_.production_gas) ||
      !std::isfinite(p_.production_vacancy) ||
      !std::isfinite(p_.diffusivity_gas) ||
      !std::isfinite(p_.diffusivity_vacancy) ||
      !std::isfinite(p_.reference_diffusivity_gas) ||
      !std::isfinite(p_.reference_diffusivity_vacancy)) {
    throw std::invalid_argument("FissionGas: a parameter is not finite");
  }
  if (!std::isfinite(p_.barrier_coeff) || p_.barrier_coeff < 0.0) {
    throw std::invalid_argument(
        "FissionGas: the barrier coefficient must be non-negative and "
        "finite");
  }
  if (!std::isfinite(p_.kappa) || p_.kappa < 0.0) {
    throw std::invalid_argument(
        "FissionGas: the gradient coefficient must be non-negative and "
        "finite");
  }
  for (const double value : p_.interaction) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument(
          "FissionGas: the interaction table must be finite");
    }
  }
  // The table's SYMMETRY and its ZERO DIAGONAL are validated here, not at
  // the first step: a transposed or mis-indexed pair is a CONFIGURATION
  // error, and reporting it as a per-cell refusal would misdescribe it.
  for (std::size_t i = 0; i < phases_; ++i) {
    if (p_.interaction[i * phases_ + i] != 0.0) {
      throw std::invalid_argument(
          "FissionGas: the interaction table must have a zero diagonal");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (p_.interaction[i * phases_ + j] != p_.interaction[j * phases_ + i]) {
        throw std::invalid_argument(
            "FissionGas: the interaction table must be symmetric");
      }
    }
  }
  if (p_.gas.curvature_matrix <= 0.0 || p_.gas.curvature_bubble <= 0.0 ||
      p_.vacancy.curvature_matrix <= 0.0 ||
      p_.vacancy.curvature_bubble <= 0.0) {
    throw std::invalid_argument(
        "FissionGas: the species curvatures must be positive");
  }
}

int FissionGas::n_nonconserved() const {
  return static_cast<int>(phases_);
}

int FissionGas::n_conserved() const { return 2; }

bool FissionGas::needs_gradients() const { return true; }

void FissionGas::linear_symbol(int field, const SpectralGrid2D& grid,
                                Field<std::complex<double>>& L) const {
  const int n_eta = n_nonconserved();
  Runtime::for_each_3d(L.extent(0), L.extent(1), L.extent(2),
                       [&](Index3D ijk) {
                         const double k2 = grid.ksq(ijk.i, ijk.j, ijk.k);
                         double s = 0.0;
                         if (field < n_eta) {
                           // The order parameter: L kappa lap eta_i.
                           s = -p_.mobility * p_.kappa * k2;
                         } else if (field == n_eta) {
                           // The gas inventory: the reference diffusion.
                           s = -p_.reference_diffusivity_gas * k2;
                         } else if (field == n_eta + 1) {
                           s = -p_.reference_diffusivity_vacancy * k2;
                         }
                         L.host(ijk.i, ijk.j, ijk.k) =
                             std::complex<double>(s, 0.0);
                       });
}

void FissionGas::nonlinear_symbol(int field, const SpectralGrid2D&,
                                  Field<std::complex<double>>& P) const {
  // Every field carries its whole explicit term as a pointwise density, so
  // no symbol is applied to it: the order parameters' force is local, and
  // the inventory fields' transport is in the flux.
  (void)field;
  Runtime::for_each_3d(P.extent(0), P.extent(1), P.extent(2),
                       [&](Index3D ijk) {
                         P.host(ijk.i, ijk.j, ijk.k) =
                             std::complex<double>(1.0, 0.0);
                       });
}

double FissionGas::stabilization(int field) const {
  // The inventory fields need none: their stiff part is the reference
  // diffusion, which is already implicit in the linear symbol.
  return field < n_nonconserved() ? p_.stabilization : 0.0;
}

double FissionGas::gradient_coeff(int field) const {
  // The inventory fields carry no gradient energy: their transport is a
  // diffusion of the species, and the interface energy belongs to the
  // order parameters.
  return field < n_nonconserved() ? p_.kappa : 0.0;
}

bool FissionGas::conserves_mass(int field) const {
  return field >= n_nonconserved();
}

bool FissionGas::has_flux(int field) const {
  // The two inventory fields carry their transport as a flux divergence; the
  // order parameters' transport is local.
  return field >= n_nonconserved();
}

void FissionGas::explicit_rhs(const ConstFields& u, const Fields& N) const {
  (void)u;
  (void)N;
  throw std::logic_error(
      "FissionGas: the framework called the derivative-free explicit_rhs, "
      "but needs_gradients() is true");
}

void FissionGas::explicit_rhs(const ConstFields& u, const FieldDerivatives& d,
                              const Fields& N) const {
  (void)d;
  const int n_eta = n_nonconserved();
  const int nx = N[0].get().extent(0);
  const int ny = N[0].get().extent(1);
  const int nz = N[0].get().extent(2);
  const alouette::fission_gas::SpeciesParameters gas{
      p_.gas.curvature_matrix, p_.gas.curvature_bubble,
      p_.gas.equilibrium_matrix, p_.gas.equilibrium_bubble};
  const alouette::fission_gas::SpeciesParameters vacancy{
      p_.vacancy.curvature_matrix, p_.vacancy.curvature_bubble,
      p_.vacancy.equilibrium_matrix, p_.vacancy.equilibrium_bubble};

  // The pointwise kernel refuses per cell (Q = 0, a non-finite value), and
  // a refusal on ONE rank only would unwind that rank while its peers walk
  // into the next FFT collective: the measured F07 hang. The refusal is
  // caught INSIDE the cell loop (an exception must not leave a Kokkos
  // parallel region), counted atomically, and reduced BEFORE the next
  // collective, so every rank throws the same message.
  guarded_cells(nx, ny, nz, "the order-parameter force", guard_comm(),
                [&](Index3D ijk) {
    {
      const int i = ijk.i;
      const int j = ijk.j;
      const int k = ijk.k;
      // The per-cell scratch is on the stack: the loop is a Kokkos parallel
      // loop, so a shared buffer would be a data race.
      double eta[max_phases];
      double h_eta[max_phases];
      double dbarrier[max_phases];
      double force[max_phases];
      for (int p = 0; p < n_eta; ++p) {
        eta[p] = u[static_cast<std::size_t>(p)].get().host(i, j, k);
      }
      const double c_gas =
          u[static_cast<std::size_t>(n_eta)].get().host(i, j, k);
      const double c_vacancy =
          u[static_cast<std::size_t>(n_eta + 1)].get().host(i, j, k);
      const auto composite = alouette::fission_gas::evaluate_composite_unchecked(
          eta, static_cast<std::size_t>(n_eta), p_.interaction.data(),
          p_.barrier_coeff, gas, vacancy, c_gas, c_vacancy,
          p_.atomic_volume, h_eta, dbarrier, force);
      // The order parameter: the barrier's partial plus the switching
      // derivative times the grand-potential gap, at FIXED chemical potential.
      for (int p = 0; p < n_eta; ++p) {
        // The kernel assembles the force (the barrier's partial plus the
        // switching derivative times the grand-potential gap); the model
        // only scales it by the mobility.
        N[static_cast<std::size_t>(p)].get().host(i, j, k) =
            -p_.mobility * force[p];
      }
      // The inventory fields: the PRODUCTION only, switched by the matrix
      // weight. The transport is in the flux.
      const double production = p_.atomic_volume * (1.0 - composite.h);
      N[static_cast<std::size_t>(n_eta)].get().host(i, j, k) =
          p_.production_gas * production;
      N[static_cast<std::size_t>(n_eta + 1)].get().host(i, j, k) =
          p_.production_vacancy * production;
    }
  });
}

void FissionGas::flux_density(const ConstFields& u, const FieldDerivatives& d,
                               Fields& J) const {
  const int n_eta = n_nonconserved();
  const int dim = d.dim;
  const alouette::fission_gas::SpeciesParameters gas{
      p_.gas.curvature_matrix, p_.gas.curvature_bubble,
      p_.gas.equilibrium_matrix, p_.gas.equilibrium_bubble};
  const alouette::fission_gas::SpeciesParameters vacancy{
      p_.vacancy.curvature_matrix, p_.vacancy.curvature_bubble,
      p_.vacancy.equilibrium_matrix, p_.vacancy.equilibrium_bubble};

  // The cell loop is OUTER and the axis loop is INNER, the opposite of the
  // thermal model. The reason is the cost: the switching weight, the
  // switching derivatives and the two species states are expensive, and
  // they do not depend on the axis, so they are computed once per cell.
  // The cost is the write pattern: consecutive cells land in the same slab
  // but the slabs are interleaved.
  const int nx = J[0].get().extent(0);
  const int ny = J[0].get().extent(1);
  const int nz = J[0].get().extent(2);
  guarded_cells(nx, ny, nz, "the inventory flux", guard_comm(),
                [&](Index3D ijk) {
    const int i = ijk.i;
    const int j = ijk.j;
    const int k = ijk.k;
    double eta[max_phases];
    double h_eta[max_phases];
    double dbarrier[max_phases];
    for (int p = 0; p < n_eta; ++p) {
      eta[p] = u[static_cast<std::size_t>(p)].get().host(i, j, k);
    }
    const double c_gas = u[static_cast<std::size_t>(n_eta)].get().host(i, j, k);
    const double c_vacancy =
        u[static_cast<std::size_t>(n_eta + 1)].get().host(i, j, k);
    const auto state = alouette::fission_gas::evaluate_interpolation_unchecked(
        eta, static_cast<std::size_t>(n_eta), p_.interaction.data(),
        p_.barrier_coeff, h_eta, dbarrier);
    const auto gas_state = alouette::fission_gas::evaluate_species(
        state.h, c_gas, p_.atomic_volume, gas.k_matrix, gas.k_bubble,
        gas.c_matrix_eq, gas.c_bubble_eq);
    const auto vacancy_state = alouette::fission_gas::evaluate_species(
        state.h, c_vacancy, p_.atomic_volume, vacancy.k_matrix,
        vacancy.k_bubble, vacancy.c_matrix_eq, vacancy.c_bubble_eq);

    // grad h = sum_k h_eta_k grad eta_k, per axis. It does NOT depend on
    // the species, so it is computed ONCE here rather than inside the
    // species loop below: the reduction costs one out-of-line accessor call
    // per order parameter per axis, and doing it twice was a measured 30% of
    // the flux path.
    double grad_h[3] = {0.0, 0.0, 0.0};
    for (int c = 0; c < dim; ++c) {
      double sum = 0.0;
      for (int p = 0; p < n_eta; ++p) {
        sum += h_eta[p] * d.d(p, c).host(i, j, k);
      }
      grad_h[c] = sum;
    }

    for (int which = 0; which < 2; ++which) {
      const int field = n_eta + which;
      const auto& species = which == 0 ? gas_state : vacancy_state;
      const double diffusivity =
          which == 0 ? p_.diffusivity_gas : p_.diffusivity_vacancy;
      const double reference =
          which == 0 ? p_.reference_diffusivity_gas
                     : p_.reference_diffusivity_vacancy;
      for (int c = 0; c < dim; ++c) {
        // The chain rule at fixed c gives grad mu = mu_c grad c + mu_h grad h.
        const double grad_c = d.d(field, c).host(i, j, k);
        const double grad_mu = species.mu_c * grad_c + species.mu_h * grad_h[c];
        J[static_cast<std::size_t>(field * dim + c)].get().host(i, j, k) =
            p_.atomic_volume * diffusivity * species.chi * grad_mu -
            reference * grad_c;
      }
    }
  });
}

void FissionGas::bulk_density(const ConstFields& u, Field<double>& out) const {
  const int n_eta = n_nonconserved();
  const int nx = out.extent(0);
  const int ny = out.extent(1);
  const int nz = out.extent(2);
  const alouette::fission_gas::SpeciesParameters gas{
      p_.gas.curvature_matrix, p_.gas.curvature_bubble,
      p_.gas.equilibrium_matrix, p_.gas.equilibrium_bubble};
  const alouette::fission_gas::SpeciesParameters vacancy{
      p_.vacancy.curvature_matrix, p_.vacancy.curvature_bubble,
      p_.vacancy.equilibrium_matrix, p_.vacancy.equilibrium_bubble};
  guarded_cells(nx, ny, nz, "the Helmholtz density", guard_comm(),
                [&](Index3D ijk) {
    const int i = ijk.i;
    const int j = ijk.j;
    const int k = ijk.k;
    double eta[max_phases];
    double h_eta[max_phases];
    double dbarrier[max_phases];
    double force[max_phases];
    for (int p = 0; p < n_eta; ++p) {
      eta[p] = u[static_cast<std::size_t>(p)].get().host(i, j, k);
    }
    const double c_gas = u[static_cast<std::size_t>(n_eta)].get().host(i, j, k);
    const double c_vacancy =
        u[static_cast<std::size_t>(n_eta + 1)].get().host(i, j, k);
    const auto composite = alouette::fission_gas::evaluate_composite_unchecked(
        eta, static_cast<std::size_t>(n_eta), p_.interaction.data(),
        p_.barrier_coeff, gas, vacancy, c_gas, c_vacancy,
        p_.atomic_volume, h_eta, dbarrier, force);
    (void)force;  // the composite computes it; the density does not use it
    // The HELMHOLTZ density, not the grand potential: the grand potential
    // is not monotone under this scheme, and the framework's lyapunov()
    // assembles the functional from this density and the gradient
    // coefficients.
    out.host(i, j, k) = composite.helmholtz_density;
  });
}

bool FissionGas::derived_field(const std::string& name, const ConstFields& u,
                                Field<double>& out) const {
  const bool want_h = name == "h";
  const bool want_gas = name == "mu_g" || name == "chi_g" || name == "rho_g";
  const bool want_vacancy =
      name == "mu_v" || name == "chi_v" || name == "rho_v";
  if (!want_h && !want_gas && !want_vacancy) {
    return false;
  }
  // The kernel below indexes u[p] for every phase and u[n_eta] /
  // u[n_eta + 1] for the species; a shorter vector is out-of-bounds (the
  // 2026-11-09 audit, A04). The caller validates this too; the model
  // refuses it at entry as defence in depth. The check is identical on every
  // rank (the solver's field count is global), so it cannot strand a peer.
  if (u.size() != static_cast<std::size_t>(n_fields())) {
    throw std::invalid_argument(
        "FissionGas::derived_field: expected " +
        std::to_string(n_fields()) + " field(s), got " +
        std::to_string(u.size()));
  }
  const int n_eta = n_nonconserved();
  const int nx = out.extent(0);
  const int ny = out.extent(1);
  const int nz = out.extent(2);
  const alouette::fission_gas::SpeciesParameters gas{
      p_.gas.curvature_matrix, p_.gas.curvature_bubble,
      p_.gas.equilibrium_matrix, p_.gas.equilibrium_bubble};
  const alouette::fission_gas::SpeciesParameters vacancy{
      p_.vacancy.curvature_matrix, p_.vacancy.curvature_bubble,
      p_.vacancy.equilibrium_matrix, p_.vacancy.equilibrium_bubble};
  guarded_cells(nx, ny, nz, "a derived field", guard_comm(),
                [&](Index3D ijk) {
    const int i = ijk.i;
    const int j = ijk.j;
    const int k = ijk.k;
    double eta[max_phases];
    double h_eta[max_phases];
    double dbarrier[max_phases];
    double force[max_phases];
    for (int p = 0; p < n_eta; ++p) {
      eta[p] = u[static_cast<std::size_t>(p)].get().host(i, j, k);
    }
    const double c_gas = u[static_cast<std::size_t>(n_eta)].get().host(i, j, k);
    const double c_vacancy =
        u[static_cast<std::size_t>(n_eta + 1)].get().host(i, j, k);
    const auto composite = alouette::fission_gas::evaluate_composite_unchecked(
        eta, static_cast<std::size_t>(n_eta), p_.interaction.data(),
        p_.barrier_coeff, gas, vacancy, c_gas, c_vacancy,
        p_.atomic_volume, h_eta, dbarrier, force);
    (void)force;  // the composite computes it; the derived fields do not use it
    double value = 0.0;
    if (want_h) {
      value = composite.h;
    } else if (want_gas) {
      if (name == "mu_g") {
        value = composite.gas.mu;
      } else if (name == "chi_g") {
        value = composite.gas.chi;
      } else {
        value = c_gas / p_.atomic_volume;
      }
    } else {
      if (name == "mu_v") {
        value = composite.vacancy.mu;
      } else if (name == "chi_v") {
        value = composite.vacancy.chi;
      } else {
        value = c_vacancy / p_.atomic_volume;
      }
    }
    out.host(i, j, k) = value;
  });
  return true;
}

std::string FissionGas::name() const { return "fission_gas"; }

std::string FissionGas::physics_definition() const {
  if (p_.manufactured_source) {
    throw std::logic_error("FissionGas physics identity: manufactured_source callback "
                           "cannot be verified for checkpoint restart");
  }
  const auto species = [](const FissionGasSpecies& s) {
    return nlohmann::json{{"curvature_matrix", s.curvature_matrix},
        {"curvature_bubble", s.curvature_bubble},
        {"equilibrium_matrix", s.equilibrium_matrix},
        {"equilibrium_bubble", s.equilibrium_bubble}};
  };
  return canonical_physics_definition(nlohmann::json{
      {"name", name()}, {"formulation", "fission_gas_inventory_flux_scalar_barrier_v1"},
      {"field_layout", "bubble_then_grains_then_gas_vacancy_site_fractions"},
      {"parameters", {
          {"phases", p_.phases}, {"barrier_coeff", p_.barrier_coeff},
          {"kappa", p_.kappa}, {"interaction", p_.interaction},
          {"mobility", p_.mobility}, {"stabilization", p_.stabilization},
          {"atomic_volume", p_.atomic_volume}, {"gas", species(p_.gas)},
          {"vacancy", species(p_.vacancy)}, {"diffusivity_gas", p_.diffusivity_gas},
          {"diffusivity_vacancy", p_.diffusivity_vacancy},
          {"reference_diffusivity_gas", p_.reference_diffusivity_gas},
          {"reference_diffusivity_vacancy", p_.reference_diffusivity_vacancy},
          {"production_gas", p_.production_gas},
          {"production_vacancy", p_.production_vacancy}}}}.dump());
}

bool FissionGas::has_source() const {
  return static_cast<bool>(p_.manufactured_source);
}

void FissionGas::source(int field, const SpectralGrid2D& grid, double t,
                         Field<double>& out) const {
  if (!p_.manufactured_source) {
    return;
  }
  Runtime::for_each_3d(out.extent(0), out.extent(1), out.extent(2),
                       [&](Index3D ijk) {
                         const double x = grid.dx * (grid.ox0 + ijk.i);
                         const double y = grid.dy * (grid.oy0 + ijk.j);
                         const double z = grid.dz * (grid.oz0 + ijk.k);
                         double value = 0.0;
                         if (!p_.manufactured_source(field, x, y, z, t, value)) {
                           value = 0.0;  // the callback does not provide it
                         }
                         out.host(ijk.i, ijk.j, ijk.k) = value;
                       });
}

}  // namespace alouette
