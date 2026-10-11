// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
// Template implementations for core/Runtime.h.
//
// Included at the bottom of Runtime.h. Do NOT add this file to any target's
// source list: it is compiled only through the header.
#pragma once

namespace alouette {

template <class F>
void Runtime::for_each_3d(int Nx, int Ny, int Nz, F&& f) {
  auto body = [&f](int i, int j, int k) { f(Index3D{i, j, k}); };
  detail::run_3d(
      Nx, Ny, Nz,
      [](int i, int j, int k, void* ctx) {
        (*static_cast<decltype(body)*>(ctx))(i, j, k);
      },
      static_cast<void*>(&body));
}

}  // namespace alouette
