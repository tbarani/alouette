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

/**
 * \brief Build portable Device hooks for an assembled `SpectralModel`.
 * \param model Borrowed model inspected via type identity (never by name).
 * \return Device hook table when `model` is a `SpectralModel` on a GPU-enabled
 *         build; `std::nullopt` otherwise.
 * \throws std::invalid_argument If a `SpectralModel` cannot execute on Device.
 */
std::optional<DeviceThermodynamics> deviceAssembledSpectral(const Model& model);

/**
 * \brief Zero `out` and evaluate one grouped density pack from snapshot `u`.
 * \param group Lowered density multiplier group descriptor.
 * \param u     Read-only band-limited field snapshot in canonical slot order.
 * \param out   Writable real-space density slab for `group.target_slot`.
 * \param exec  Execution space (`Host` or `Device`).
 */
void evalAssembledDensityGroup(const ReactionGroupPackPod& group,
                               const ConstFields& u, Field<double>& out,
                               ExecutionKind exec);

}  // namespace alouette::detail
