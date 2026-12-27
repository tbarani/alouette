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

/**
 * \brief Materialize the requested dependency closure in topological order.
 * \param exprs Topologically ordered derived descriptors.
 * \param mask Slots needed for this evaluation.
 * \param u Real input snapshot.
 * \param scratch Reusable slabs; indexed by derived slot.
 * \param exec Execution space.
 * \param bulk_laws Lowered laws for law-backed derived values.
 * \return Real field and derived pointers, valid while the slabs live.
 */
ConstFieldPack prepareDerivedStage(const std::vector<BoundScalarExprPod>& exprs,
                                  unsigned mask, const ConstFields& u,
                                  std::vector<Field<double>>& scratch, ExecutionKind exec,
                                  const std::vector<BulkLawPod>& bulk_laws = {});

/**
 * \brief Evaluate all transport addends from an already prepared stage snapshot.
 * \param terms Ordered transport descriptors.
 * \param bulk_laws Shared lowered bulk-law table for law-backed fluxes.
 * \param u Stage pointer pack returned by `prepareDerivedStage`.
 * \param d Derivatives of the same snapshot.
 * \param J Writable flux components for active targets.
 * \param exec Execution space.
 */
void evalAssembledFlux(const std::vector<TransportPod>& terms,
                       const std::vector<BulkLawPod>& bulk_laws,
                       const ConstFieldPack& u, const FieldDerivatives& d,
                       const Fields& J, ExecutionKind exec);

/**
 * \brief Evaluate a group using an already prepared stage snapshot.
 * \param group Lowered density multiplier group.
 * \param bulk_laws Lowered bulk free-energy law table.
 * \param u Stage pointer pack returned by `prepareDerivedStage`.
 * \param out Writable density slab.
 * \param exec Execution space.
 */
void evalAssembledDensityGroup(const ReactionGroupPackPod& group,
                               const std::vector<BulkLawPod>& bulk_laws,
                               const ConstFieldPack& u, Field<double>& out,
                               ExecutionKind exec);

}  // namespace alouette::detail
