// Template implementations for core/Field.h.
//
// Included at the bottom of Field.h. Do NOT add this file to any target's
// source list: it is compiled only through the header.
#pragma once

#include <type_traits>

namespace alouette {

template <typename T>
template <class F>
void Field<T>::transform(F&& f) {
  sync_host();
  using Fn = std::remove_reference_t<F>;
  // The storage is always 3D; for a 2D field Nz_ == 1 and the kernel runs
  // once per plane. A lambda taking Index2D keeps working (we pass the
  // matching members), so M0/M1 callers are unaffected.
  Runtime::for_each_3d(Nx_, Ny_, Nz_, [&](Index3D ijk) {
    if constexpr (std::is_invocable_v<Fn&, Index2D, Field&>) {
      f(Index2D{ijk.i, ijk.j}, *this);
    } else if constexpr (std::is_invocable_v<Fn&, Index2D>) {
      f(Index2D{ijk.i, ijk.j});
    } else if constexpr (std::is_invocable_v<Fn&, Index3D, Field&>) {
      f(ijk, *this);
    } else {
      f(ijk);
    }
  });
  sync_device();
}

}  // namespace alouette
