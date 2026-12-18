// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file MpiComm.h
 * \brief Portable opaque void* <-> MPI_Comm conversion helpers.
 * \author Tommaso Barani
 */
#pragma once

#include <mpi.h>

#include <cstdint>
#include <type_traits>

namespace alouette::core {

/**
 * \brief Recover an MPI_Comm from an opaque void* handle.
 * \tparam Comm MPI communicator type (defaults to MPI_Comm).
 * \param opaque   Opaque communicator pointer (nullptr yields fallback).
 * \param fallback Fallback communicator when opaque is nullptr.
 * \return The decoded MPI_Comm.
 */
template <typename Comm = MPI_Comm>
inline Comm to_mpi_comm(void* opaque,
                        Comm fallback = MPI_COMM_WORLD) noexcept {
  if (opaque == nullptr) {
    return fallback;
  }
  if constexpr (std::is_pointer_v<Comm>) {
    return reinterpret_cast<Comm>(opaque);
  } else {
    return static_cast<Comm>(reinterpret_cast<std::uintptr_t>(opaque));
  }
}

/**
 * \brief Encode an MPI_Comm into an opaque void* handle.
 * \tparam Comm MPI communicator type (defaults to MPI_Comm).
 * \param comm MPI communicator handle.
 * \return Opaque void* representation.
 */
template <typename Comm = MPI_Comm>
inline void* from_mpi_comm(Comm comm) noexcept {
  if constexpr (std::is_pointer_v<Comm>) {
    return reinterpret_cast<void*>(comm);
  } else {
    return reinterpret_cast<void*>(static_cast<std::uintptr_t>(comm));
  }
}

/**
 * \brief Decode an integer mpi4py communicator handle into MPI_Comm.
 * \tparam Comm MPI communicator type (defaults to MPI_Comm).
 * \param handle Integer handle value from mpi4py Comm.handle.
 * \return Decoded MPI_Comm.
 */
template <typename Comm = MPI_Comm>
inline Comm mpi_comm_from_handle(std::int64_t handle) noexcept {
  if constexpr (std::is_pointer_v<Comm>) {
    return reinterpret_cast<Comm>(static_cast<std::uintptr_t>(handle));
  } else {
    return static_cast<Comm>(handle);
  }
}

}  // namespace alouette::core
