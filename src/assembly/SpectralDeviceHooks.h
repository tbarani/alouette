// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file SpectralDeviceHooks.h
 * \brief Private device-hook factory for `SpectralModel` assembled systems.
 * \author Tommaso Barani
 */
#pragma once

#include "../equations/KernelDescriptors.h"
#include "../models/DeviceThermodynamics.h"

#include <optional>

namespace alouette::detail {

#ifdef ALOUETTE_HAVE_GPU
/**
 * \brief Initialize just the linear symbol for grouped Device execution.
 * \param system Resolved assembled system.
 * \param field Canonical slot.
 * \param k2 Resident squared wavenumbers.
 * \param linear Destination spectrum.
 */
void fillDeviceLinearSymbol(const ResolvedSystem& system, int field, const Field<double>& k2,
                            Field<std::complex<double>>& linear);
#endif

/**
 * \brief Build portable Device hooks for an assembled `SpectralModel`.
 * \param model Borrowed model inspected via type identity (never by name).
 * \return Device hook table when `model` is a `SpectralModel` on a GPU-enabled
 *         build; `std::nullopt` otherwise.
 * \throws std::invalid_argument If a `SpectralModel` cannot execute on Device.
 */
std::optional<DeviceThermodynamics> deviceAssembledSpectral(const Model& model);

/**
 * \brief Evaluate one grouped density pack (expressions + bulk derivatives) from snapshot `u`.
 * \param group     Lowered density multiplier group descriptor.
 * \param bulk_laws Lowered bulk free-energy law table owned by the resolved system.
 * \param u         Read-only band-limited field snapshot in canonical slot order.
 * \param out       Writable real-space density slab for `group.target_slot`.
 * \param exec      Execution space (`Host` or `Device`).
 */
void evalAssembledDensityGroup(const ReactionGroupPackPod& group,
                               const std::vector<BulkLawPod>& bulk_laws,
                               const ConstFields& u, Field<double>& out,
                               ExecutionKind exec);

}  // namespace alouette::detail
