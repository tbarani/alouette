// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file ModelKernelUtils.h
 * \brief Shared internal Kokkos field validation and POD pointer packs for handwritten models.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/models/Model.h"
#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>

namespace alouette::detail {

/**
 * \brief Trivially copyable raw-pointer pack for read-only state fields.
 * \tparam MaxFields Maximum number of state fields.
 */
template <std::size_t MaxFields>
struct CellPointers {
  const double* state[MaxFields]{};  ///< Resident state field pointers.
};

/**
 * \brief Trivially copyable raw-pointer pack for writable output fields.
 * \tparam MaxFields Maximum number of output fields.
 */
template <std::size_t MaxFields>
struct WritePointers {
  double* values[MaxFields]{};  ///< Resident output field pointers.
};

/**
 * \brief Trivially copyable raw-pointer pack for gradient and Laplacian fields.
 * \tparam MaxFields Maximum number of fields.
 * \tparam MaxSlabs  Maximum number of gradient slabs (`MaxFields * 3`).
 */
template <std::size_t MaxFields, std::size_t MaxSlabs>
struct DerivPointers {
  const double* gradient[MaxSlabs]{};    ///< Resident gradient pointers (`a * dim + c`).
  const double* laplacian[MaxFields]{};  ///< Resident Laplacian pointers (`a`).
};

/**
 * \brief Trivially copyable raw-pointer pack for gradient inputs and flux outputs.
 * \tparam MaxSlabs Maximum number of slabs (`MaxFields * 3`).
 */
template <std::size_t MaxSlabs>
struct FluxPointers {
  const double* gradient[MaxSlabs]{};  ///< Resident gradient pointers (`a * dim + c`).
  double* flux[MaxSlabs]{};            ///< Resident active flux pointers (`a * dim + c`), or null.
};

/**
 * \brief Validate that input fields match \p Exec residency, \p shape, and do not alias \p out.
 * \tparam Exec  Kokkos execution space (`HostExec` or `DeviceExec`).
 * \param fields Input field span to validate.
 * \param out    Output field span to check against aliasing.
 * \param shape  Expected local slab extents `(nx, ny, nz)`.
 * \param prefix Model prefix for error messages.
 * \throws std::invalid_argument On residency mismatch, shape mismatch, or input/output aliasing.
 */
template <class Exec>
void validate_model_inputs(const ConstFields& fields,
                           std::span<const std::reference_wrapper<Field<double>>> out,
                           const std::array<int, 3>& shape, const char* prefix) {
  for (const auto& input : fields) {
    FieldAccess::check<Exec>(input.get());
    if (input.get().shape3() != shape) {
      throw std::invalid_argument(std::string(prefix) + ": input shape");
    }
    for (const auto& output : out) {
      if (&input.get() == &output.get()) {
        throw std::invalid_argument(std::string(prefix) + ": input alias");
      }
    }
  }
}

/**
 * \brief Validate state input count/shapes/residency and writable outputs without aliasing.
 * \tparam Exec       Kokkos execution space (`HostExec` or `DeviceExec`).
 * \param u           Input state fields.
 * \param expected_u  Expected number of input state fields.
 * \param out         Writable output fields.
 * \param shape       Expected local slab extents `(nx, ny, nz)`.
 * \param prefix      Model prefix for error messages.
 * \throws std::invalid_argument On count, residency, shape, or aliasing violations.
 */
template <class Exec>
void validate_model_state_and_outputs(
    const ConstFields& u, std::size_t expected_u,
    std::span<const std::reference_wrapper<Field<double>>> out,
    const std::array<int, 3>& shape, const char* prefix) {
  if (u.size() != expected_u) {
    throw std::invalid_argument(std::string(prefix) + ": input count");
  }
  validate_model_inputs<Exec>(u, out, shape, prefix);
  for (std::size_t a = 0; a < out.size(); ++a) {
    auto& field = out[a].get();
    FieldAccess::check<Exec>(field);
    if (field.shape3() != shape) {
      throw std::invalid_argument(std::string(prefix) + ": output shape");
    }
    for (std::size_t b = 0; b < a; ++b) {
      if (&field == &out[b].get()) {
        throw std::invalid_argument(std::string(prefix) + ": output alias");
      }
    }
  }
}

/**
 * \brief Validate flux inputs and outputs (allowing inactive `{0, 0, 0}` flux slabs) and return `dim`.
 * \tparam Exec         Kokkos execution space (`HostExec` or `DeviceExec`).
 * \param u             Input state fields.
 * \param expected_u    Expected number of state fields.
 * \param grad          Input gradient fields (`expected_u * dim`).
 * \param J             Output flux fields (`expected_u * dim`).
 * \param shape         Expected local slab extents `(nx, ny, nz)`.
 * \param active_start  First field index `a` whose flux slabs must be full-sized (`shape`).
 * \param prefix        Model prefix for error messages.
 * \return Spatial gradient dimension `dim` in `1..3`.
 * \throws std::invalid_argument On invalid counts, shapes, residency, or aliasing.
 */
template <class Exec>
int validate_model_flux_slabs(const ConstFields& u, std::size_t expected_u,
                              const ConstFields& grad, Fields& J,
                              const std::array<int, 3>& shape,
                              std::size_t active_start, const char* prefix) {
  if (u.size() != expected_u) {
    throw std::invalid_argument(std::string(prefix) + ": input count");
  }
  if (grad.size() % expected_u != 0 || J.size() != grad.size()) {
    throw std::invalid_argument(std::string(prefix) + ": flux layout");
  }
  const int dim = static_cast<int>(grad.size() / expected_u);
  if (dim < 1 || dim > 3) {
    throw std::invalid_argument(std::string(prefix) + ": derivative dim");
  }
  validate_model_inputs<Exec>(u, J, shape, prefix);
  validate_model_inputs<Exec>(grad, J, shape, prefix);
  constexpr std::array<int, 3> empty_shape{0, 0, 0};
  const std::size_t active_slab_start = active_start * static_cast<std::size_t>(dim);
  for (std::size_t a = 0; a < J.size(); ++a) {
    auto& field = J[a].get();
    FieldAccess::check<Exec>(field);
    const bool active = a >= active_slab_start;
    const bool valid_shape =
        active ? (field.shape3() == shape)
               : (field.shape3() == shape || field.shape3() == empty_shape);
    if (!valid_shape) {
      throw std::invalid_argument(std::string(prefix) + ": output shape");
    }
    for (std::size_t b = 0; b < a; ++b) {
      if (&field == &J[b].get()) {
        throw std::invalid_argument(std::string(prefix) + ": output alias");
      }
    }
  }
  return dim;
}

/**
 * \brief Mark every writable output field in \p out as modified in \p Exec.
 * \tparam Exec Kokkos execution space (`HostExec` or `DeviceExec`).
 * \param out   Output field span.
 */
template <class Exec>
void mark_model_outputs_written(std::span<const std::reference_wrapper<Field<double>>> out) noexcept {
  for (const auto& field : out) {
    FieldAccess::mark_written<Exec>(field.get());
  }
}

/**
 * \brief Mark every non-empty flux field in \p J as modified in \p Exec.
 * \tparam Exec Kokkos execution space (`HostExec` or `DeviceExec`).
 * \param J     Flux field vector.
 */
template <class Exec>
void mark_active_flux_written(Fields& J) noexcept {
  for (const auto& field : J) {
    if (field.get().size() > 0) {
      FieldAccess::mark_written<Exec>(field.get());
    }
  }
}

}  // namespace alouette::detail
