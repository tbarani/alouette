// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Model.h
 * \brief Model: phase-field free-energy model interface (M1, multi-field).
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Field.h"
#include "alouette/core/SpectralGrid.h"

#include <complex>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {

/**
 * \brief Non-owning, Kokkos-free views over a set of read-only real fields.
 */
using ConstFields = std::vector<std::reference_wrapper<const Field<double>>>;
/**
 * \brief Non-owning, Kokkos-free views over a set of writable real fields.
 */
using Fields = std::vector<std::reference_wrapper<Field<double>>>;

/**
 * \brief Gradients and Laplacians of the fields, for models that ask for them.
 *
 * WHY THIS EXISTS. A diagonal spectral operator -- the only kind the framework
 * offers -- cannot express a VARIABLE-COEFFICIENT operator. The physics needs
 *
 *   div( a(u) grad v )  =  a lap v + grad a . grad v
 *
 * and that right-hand side is a product of two DERIVATIVES. In Fourier space a
 * product of derivatives is a convolution, which is not a diagonal symbol. No
 * rearrangement escapes this: it is a genuine structural limit, not a missing
 * line of code.
 *
 * But the right-hand side IS pointwise in the fields AND their derivatives --
 * including the second derivatives, via the chain rule. So the framework
 * computes them once, spectrally and exactly, and a model that declares
 * `needs_gradients()` gets them and can then write the operator as a pointwise
 * density with `nonlinear_symbol == 1`.
 *
 * This is exactly the scheme the literature uses for variable coefficients in
 * spectral phase-field codes. Zhu, Chen, Shen & Tikare (PRE 60, 3564, 1999)
 * split the variable coefficient `a` into a constant reference `A` and the
 * correction `a - A`, treat `A` implicitly and the correction explicitly, with
 * `A = (max a + min a)/2`. Here `A` goes in `linear_symbol` (diagonal, and
 * still implicit) and the correction is part of the pointwise density.
 *
 * The layout is flat and dimension-agnostic, matching the rest of the
 * interface: `dim` is 3 for a genuinely 3D grid and 2 when `Nz == 1`, and the
 * components are x, y (and z).
 */
struct FieldDerivatives {
  /// Number of fields, matching `Model::n_fields()`.
  int n_fields{0};
  /// Number of axes actually present: 3 for 3D, 2 when `Nz == 1`.
  int dim{0};
  /// `grad[a * dim + c]` is `d u_a / d x_c`. Empty unless asked for.
  std::vector<std::reference_wrapper<const Field<double>>> grad;
  /// `lap[a]` is `lap u_a`. Empty unless asked for.
  std::vector<std::reference_wrapper<const Field<double>>> lap;

  /**
   * \brief The gradient of a field along one axis.
   * \param a Field index in the fixed field layout.
   * \param c Axis: 0 is x, 1 is y, 2 is z.
   * \return This rank's slab of `d u_a / d x_c`.
   * \throws std::out_of_range If either index is out of range -- which is also
   *         what happens when the model overrode the derivative-taking
   *         `explicit_rhs` but did not declare `needs_gradients()`, so the
   *         mistake is a refusal rather than a read of uninitialised memory.
   */
  const Field<double>& d(int a, int c) const {
    if (a < 0 || a >= n_fields || c < 0 || c >= dim ||
        grad.size() != static_cast<std::size_t>(n_fields) * dim) {
      throw std::out_of_range(
          "FieldDerivatives::d: out of range (did the model declare "
          "needs_gradients()?)");
    }
    return grad[static_cast<std::size_t>(a) * dim + c].get();
  }

  /**
   * \brief The Laplacian of a field.
   * \param a Field index in the fixed field layout.
   * \return This rank's slab of `lap u_a`.
   * \throws std::out_of_range If the index is out of range, or the derivatives
   *         were not requested.
   */
  const Field<double>& laplacian(int a) const {
    if (a < 0 || a >= n_fields || lap.size() != static_cast<std::size_t>(n_fields)) {
      throw std::out_of_range(
          "FieldDerivatives::laplacian: out of range (did the model declare "
          "needs_gradients()?)");
    }
    return lap[static_cast<std::size_t>(a)].get();
  }
};

/**
 * \brief Per-field derivative, flux, and evolution capabilities declared by a model.
 *
 * Allows a solver to allocate derivative and flux slabs selectively per field
 * (using zero-sized placeholders to preserve flat `a * dim + c` indexing) and
 * to skip transforms and updates for frozen coupling fields while keeping their
 * band-limited values and requested derivatives available to evolving fields.
 */
struct FieldCapabilities {
  /// True if the model reads `grad u_a` (allocates `dim` gradient slabs).
  bool needs_gradient{false};
  /// True if the model reads `lap u_a` (allocates one Laplacian slab).
  bool needs_laplacian{false};
  /// True if field `a` carries a spectral flux-divergence term `div J_a`.
  bool has_flux{false};
  /// True if field `a` is held constant during integration (no update/writeback).
  bool frozen{false};
};

/**
 * \brief Phase-field free-energy model interface (M1, multi-field).
 *
 * A Model carries a set of real order-parameter fields, split into
 * *non-conserved* (Allen–Cahn / grain growth) and *conserved*
 * (Cahn–Hilliard) components. The field layout is fixed:
 *
 *   index 0                .. n_nonconserved()-1   : non-conserved
 *   index n_nonconserved() .. n_fields()-1         : conserved
 *
 * Free energies are declared in JSON and code-generated by sympy
 * (tools/codegen_free_energy.py); generated subclasses implement this
 * interface. Nothing here mentions Kokkos: every entry point speaks
 * Field<T> / SpectralGrid2D. The header block above derives the full
 * linear/nonlinear split and the declared Lyapunov functional.
 */
class Model {
 public:
  /// Polymorphic base: the implementations are generated code.
  virtual ~Model() = default;

  // Field layout -------------------------------------------------------------
  /**
   * \brief Number of non-conserved fields (Allen–Cahn type, L ~ -k^2).
   * \return The number of leading field indices that are non-conserved.
   */
  virtual int n_nonconserved() const = 0;
  /**
   * \brief Number of conserved fields (Cahn–Hilliard type, L ~ -k^4).
   * \return The number of trailing field indices that are conserved, i.e.
   *         `n_fields() - n_nonconserved()`.
   */
  virtual int n_conserved() const = 0;
  /**
   * \brief Total number of order-parameter fields.
   * \return `n_nonconserved() + n_conserved()`.
   */
  int n_fields() const { return n_nonconserved() + n_conserved(); }

  /**
   * \brief Human-readable name of field `field`.
   * \param field Index of the order parameter in the fixed field layout.
   * \return `"u<field>"` by default; subclasses may override with physical names.
   */
  virtual std::string field_name(int field) const {
    return "u" + std::to_string(field);
  }

  /**
   * \brief Per-field derivative, flux, and frozen capabilities.
   * \param field Index of the order parameter in the fixed field layout.
   * \return Defaults to `{needs_gradients(), needs_gradients(), has_flux(field), false}`
   *         for backward compatibility with models that only override the
   *         coarse hooks.
   */
  virtual FieldCapabilities field_capabilities(int field) const {
    const bool d = needs_gradients();
    return FieldCapabilities{d, d, has_flux(field), false};
  }

  /**
   * \brief Diagonal spectral linear symbol L_a(k), written into `L` (grid
   *        shape).
   *
   *   non-conserved: -M_a kappa_a k^2
   *   conserved:     -M_a kappa_a k^4
   *
   * \param field Index of the order parameter in the fixed field layout.
   * \param grid  Grid whose global offsets and wavenumbers index `L`.
   * \param L     Output: the symbol at every cell of this rank's slab.
   */
  virtual void linear_symbol(int field, const SpectralGrid2D& grid,
                             Field<std::complex<double>>& L) const = 0;

  /**
   * \brief Local real-space density n_a(u).
   *
   * See the class comment for how the integrator composes the full explicit
   * term from this and nonlinear_symbol().
   *
   * \param u The current real fields, in the fixed field layout.
   * \param N Output: the local density of every field, written in place.
   */
  virtual void explicit_rhs(const ConstFields& u, const Fields& N) const = 0;

  /**
   * \brief Whether this model wants the fields' gradients and Laplacians.
   *
   * Default false. A model that returns true must also override the
   * derivative-taking `explicit_rhs` below; the framework then computes
   * `grad u_a` and `lap u_a` spectrally once per stage and hands them over.
   *
   * Opt-in rather than always-on because the derivatives cost one extra
   * inverse transform per component per field per stage, and the great
   * majority of models -- every constant-coefficient one -- do not want them.
   *
   * \return True if the model overrides the derivative-taking `explicit_rhs`.
   */
  virtual bool needs_gradients() const { return false; }

  /**
   * \brief Local real-space density n_a(u), for models that need derivatives.
   *
   * The default implementation IGNORES `d` and forwards to the two-argument
   * `explicit_rhs`, so a model that does not override this compiles and behaves
   * exactly as before.
   *
   * `d` carries the derivatives of the SAME band-limited fields that `u` holds,
   * so `u` and its derivatives are consistent with each other. They are
   * computed from the dealiased spectrum, so they contain no aliasing of their
   * own; the product a model builds from them is still dealiased by the
   * integrator, as every nonlinear term is.
   *
   * \param u The current real fields, in the fixed field layout.
   * \param d The gradients and Laplacians of `u` (empty unless
   *          `needs_gradients()`).
   * \param N Output: the local density of every field, written in place.
   */
  virtual void explicit_rhs(const ConstFields& u, const FieldDerivatives& d,
                            const Fields& N) const {
    (void)d;
    explicit_rhs(u, N);
  }

  /**
   * \brief Diagonal spectral symbol P_a(k) applied to the transform of n_a:
   *
   *   non-conserved: 1 ; conserved: -M_a k^2.
   *
   * \param field Index of the order parameter in the fixed field layout.
   * \param grid  Grid whose global offsets and wavenumbers index `P`.
   * \param P     Output: the symbol at every cell of this rank's slab.
   */
  virtual void nonlinear_symbol(int field, const SpectralGrid2D& grid,
                                Field<std::complex<double>>& P) const = 0;

  /**
   * \brief Stabilization constant S_a for the stabilized semi-implicit scheme.
   * \param field Index of the order parameter in the fixed field layout.
   * \return S_a; 0 means no stabilization of the nonlinear term.
   */
  virtual double stabilization(int field) const = 0;

  // ---- the declared Lyapunov functional -------------------------------
  // F = integral [ f(u) + sum_a (kappa_a/2)|grad u_a|^2 ] dV.
  //
  // The model declares the LOCAL thermodynamics only: `bulk_density` is the
  // generated f(u), and `gradient_coeff` is kappa_a. The gradient term is a
  // spectral operator, so the integrator assembles F (see
  // StabilizedSemiImplicit::lyapunov). That keeps `Model` free of any Fourier
  // machinery, exactly as `linear_symbol`/`nonlinear_symbol` do.

  /**
   * \brief f(u) at every cell, written into `out` (this rank's local extents).
   *
   * This is the generated free-energy density, i.e. the local half of the
   * declared Lyapunov functional described above.
   *
   * \param u   The current real fields, in the fixed field layout.
   * \param out Output: f(u) per cell, written in place.
   */
  virtual void bulk_density(const ConstFields& u, Field<double>& out) const = 0;

  /**
   * \brief kappa_a in the (kappa_a/2)|grad u_a|^2 term of the declared
   *        Lyapunov functional.
   * \param field Index of the order parameter in the fixed field layout.
   * \return The gradient coefficient kappa_a.
   */
  virtual double gradient_coeff(int field) const = 0;

  /**
   * \brief Whether field a conserves its mass under the dynamics (conserved
   *        fields).
   * \param field Index of the order parameter in the fixed field layout.
   * \return True for the conserved (Cahn–Hilliard) half of the layout, false
   *         for the non-conserved (Allen–Cahn) half.
   */
  virtual bool conserves_mass(int field) const = 0;

  /**
   * \brief Whether field a's explicit term carries a flux-divergence
   *        component. Default: none.
   *
   * Per-field opt-in -- the precedent is conserves_mass(int field), not the
   * per-model has_source(). When it is true the integrator allocates the flux
   * buffers and, after the density path, evaluates Model::flux_density and adds
   * the spectral divergence of the flux to the transformed explicit term of
   * that field.
   *
   * THE CONTRACT (docs/DESIGN_THERMAL_FLUX_TRANSPORT.md, D1-D3):
   *
   *   * the flux term is added AFTER the `P_a` multiply of the density path and
   *     is NOT subject to `P_a`;
   *   * the flux needs at least the first derivatives of the fields, so a model
   *     with `has_flux(a) == true` must also declare `needs_gradients()`: the
   *     integrator refuses the combination loudly (std::invalid_argument at
   *     construction; D2) instead of assembling a flux from absent
   *     derivatives;
   *   * the divergence is assembled as `sum_c i k_c FT(J_{a,c})` with the
   *     GLOBAL wavenumbers (the M2 lesson: a local-index-only symbol collapses
   *     to k = 0 at np = Ny), and each component's transform is dealiased
   *     before the `i k_c` multiply -- exactly equivalent to dealiasing after,
   *     because the truncation mask commutes with the diagonal `i k_c` symbol
   *     (D3).
   *
   * WHY IT EXISTS: a variable-coefficient transport `div(a(u) grad v)` in this
   * form has exactly zero mean on every grid -- the k = 0 symbol vanishes, so
   * the total is conserved by construction whatever the aliasing. The expanded
   * pointwise form `a lap v + grad a . grad v` is NOT: a pointwise product of
   * sampled fields folds unresolved harmonics onto the zero mode, and a
   * post-hoc spectral truncation cannot remove content that has already
   * folded (audit finding F02). No model with constant transport needs this
   * hook: there `P_a(0) = 0` already makes conservation exact.
   *
   * \param field Index of the order parameter in the fixed field layout.
   * \return False by default; a model overrides it to opt a field in.
   */
  virtual bool has_flux(int field) const {
    (void)field;
    return false;
  }

  /**
   * \brief Pointwise flux densities J_{a,c} for the fields with has_flux().
   *
   * The layout is the FULL `n_fields() * dim` set of fields, indexed
   * `a * dim + c` -- uniform indexing, with 0-size `(0, 0, 0)` placeholder
   * fields for non-opting fields (`!has_flux(a)`), so only opting fields
   * allocate `dim * real_bytes`. `dim` matches the derivative view
   * (`FieldDerivatives::dim`): 3 for a genuinely 3D grid, 2 when `Nz == 1`.
   * Only the entries of the fields declared by `has_flux()` are written or
   * read: the integrator allocates and zeroes only opting slabs and consumes
   * nothing else, so a model must leave the non-opting slabs untouched.
   *
   * The integrator adds `sum_c i k_c FT(J_{a,c})` to the transformed explicit
   * term of each opting field, after the `P_a` multiply of the density path and
   * NOT subject to `P_a` (see has_flux()).
   *
   * NON-PURE, with a throwing default (D8): a model that declares
   * `has_flux(a) == true` without providing the flux is a loud error -- the
   * same refusal style as ThermalPhaseField's derivative-free `explicit_rhs` --
   * while every generated model that does not adopt the hook stays
   * SOURCE-IDENTICAL, because there is no override to emit.
   *
   * \param u The current real fields, in the fixed field layout.
   * \param d The gradients and Laplacians of `u`; the flux needs at least the
   *          first derivatives, so `has_flux()` should not be set without
   *          `needs_gradients()` (the integrator enforces this at
   *          construction).
   * \param J Output: the flux densities, written in place. The slabs for the
   *          fields declared by `has_flux()` must be filled; the others are
   *          neither written nor read.
   * \throws std::logic_error If called on a model that provides no flux (the
   *         default implementation). Note the detection point: a missing
   *         override surfaces at the INTEGRATOR's first step (the first
   *         `compute_nhat` calls this for every `has_flux` field), not at
   *         construction -- only the `has_flux`-without-`needs_gradients`
   *         half is a construction refusal (the integrator checks it there).
   */
  virtual void flux_density(const ConstFields& u, const FieldDerivatives& d,
                            Fields& J) const {
    (void)u;
    (void)d;
    (void)J;
    throw std::logic_error(
        "Model::flux_density: called, but this model provides no flux -- "
        "has_flux(a) must be false for every field");
  }

  /**
   * \brief Whether this model carries a manufactured (MMS) source term
   *        S_a(x, y, t). Default: none.
   * \return False by default; a generated subclass overrides it to true when a
   *         source was declared.
   */
  virtual bool has_source() const { return false; }  /**
   * \brief Optional manufactured (MMS) source term S_a(x, y, t). Default: none.
   *
   * The default implementation leaves `out` untouched: it is a no-op unless
   * the generated subclass overrides both this and has_source().
   *
   * \param field Index of the order parameter in the fixed field layout.
   * \param grid  Grid whose global offsets give the cell position.
   * \param t     Current time.
   * \param out   Output: the source at every cell of this rank's slab.
   */
  virtual void source(int field, const SpectralGrid2D& grid, double t,
                      Field<double>& out) const {
    (void)field;
    (void)grid;
    (void)t;
    (void)out;
  }

  /**
   * \brief A physical field DERIVED from the order parameters, by name.
   *
   * Order parameters are not the only thing worth looking at. A grand-potential
   * model carries `mu`, but the conserved quantity is the composition
   * `c = sum_alpha h_alpha(phi) c_alpha(mu)`, which is not a field and cannot be
   * reached any other way. Every validation layer needs it (mass conservation,
   * the partition coefficient, the common-tangent check), and so do the
   * checkpoint and the writers.
   *
   * String-keyed rather than one virtual per diagnostic: the same models also
   * want `omega` and `chi`, and a typed accessor per quantity would grow the
   * interface every time a new one is useful.
   *
   * \param name Key of the requested field, e.g. `"c"`.
   * \param u    The current real fields, in the fixed field layout.
   * \param out  Output: the derived field at every cell of this rank's slab,
   *             written in place. Untouched when the return value is false.
   * \return True if this model provides `name`; false otherwise (the default).
   */
  virtual bool derived_field(const std::string& name, const ConstFields& u,
                             Field<double>& out) const {
    (void)name;
    (void)u;
    (void)out;
    return false;
  }

  /**
   * \brief Tell a model which communicator its own COLLECTIVE kernels must
   *        reduce over. Default: a no-op.
   *
   * Why it exists. A model's kernels can refuse per cell, and a refusal on one
   * rank only would unwind that rank while its peers walk into the next FFT
   * collective -- the measured F07 hang. Such models therefore reduce the
   * refusal through core::collective_failure on every call (FissionGas does),
   * which makes those calls collective. Historically they took the
   * communicator from Runtime::mpi_comm(), i.e. MPI_COMM_WORLD. That is wrong
   * for a solver used as a serial micro cell (MPI_COMM_SELF, one handle per
   * macro rank): ranks owning different numbers of cells would meet in the
   * reduction a different number of times. The CALLER plumbs the
   * communicator to the model through THIS hook -- the solver borrows the
   * model as `const Model*` and cannot call this non-const setter -- so the
   * owner of a serial micro handle passes its communicator BOTH to the
   * solver constructor AND here; a model whose kernels perform collective
   * refusals overrides it and stores the pointer. A handle that plumbs only
   * the solver leaves the guards reducing over MPI_COMM_WORLD inside a
   * SELF-comm solver: the exact F07 mismatch, invisible to a symmetric demo
   * and to both S0 checks.
   *
   * The default is deliberately a NO-OP on the interface rather than a
   * downcast in the solver (the recorded S0 decision,
   * docs/DESIGN_SLOTH_COUPLING.md 2.2): every generated model, which has no
   * collective kernel, stays source-identical and pays nothing, and the solver
   * never needs to know a concrete model type. A model that does not override
   * this MUST behave exactly as before the hook existed.
   *
   * The communicator crosses the interface as the house's opaque `void*`
   * (Runtime::mpi_comm / ThermalCell precedent), so mpi.h stays out of this
   * header. A model resolves `nullptr` to Runtime::mpi_comm() AT CALL TIME,
   * so an un-set model reproduces the historical world behaviour exactly.
   *
   * \param mpi_comm The communicator to use, as an opaque `void*`; `nullptr`
   *                 means "Runtime::mpi_comm()", the default.
   */
  virtual void set_mpi_comm(void* mpi_comm) { (void)mpi_comm; }

  /**
   * \brief The model name.
   * \return The name the generated subclass was declared with; it is matched
   *         against the name recorded in a checkpoint on restart.
   */
  virtual std::string name() const = 0;

  /**
   * \brief The model's physics definition JSON, or empty when not implemented.
   * \return Definition including resolved coefficients, field semantics and a
   *         formulation identifier. Empty explicitly means unverified physics.
   * Generated models embed their declaration; built-in handwritten models report
   * runtime coefficients. Queries may throw for configurations that cannot be
   * identified reliably (arbitrary callbacks or missing required geometry).
   */
  virtual std::string physics_definition() const { return {}; }
};

}  // namespace alouette
