// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BuildStamp.h
 * \brief Generated private build-provenance snapshot.
 * \author Tommaso Barani
 */
#pragma once
namespace alouette::build_stamp {
inline constexpr auto version = R"stamp(0.1.0)stamp";
inline constexpr auto revision = R"stamp(db83a456805773399ed34feea0fcecc2b8d7cf9a)stamp";
inline constexpr bool git_available = true;
inline constexpr bool tracked_dirty = true;
inline constexpr auto compiler_id = R"stamp(GNU)stamp";
inline constexpr auto compiler_version = R"stamp(11.4.0)stamp";
inline constexpr auto cmake_version = R"stamp(3.28.6)stamp";
inline constexpr auto kokkos_version = R"stamp(4.7.4)stamp";
inline constexpr auto heffte_version = R"stamp(2.4.1)stamp";
inline constexpr auto hdf5_version = R"stamp(1.14.6)stamp";
inline constexpr bool mgis = false;
inline constexpr bool python = true;
}
