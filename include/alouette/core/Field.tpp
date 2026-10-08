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
  Runtime::for_each_2d(Nx_, Ny_, [&](Index2D ij) {
    if constexpr (std::is_invocable_v<Fn&, Index2D, Field&>) {
      f(ij, *this);
    } else {
      f(ij);
    }
  });
  sync_device();
}

}  // namespace alouette
