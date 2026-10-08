#include "alouette/core/Field.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <complex>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace alouette {
namespace detail {

// Opaque backing store. The `owner` shared_ptr keeps whatever Kokkos view
// was allocated alive; `ptr` is its first element (host-accessible in M0).
struct FieldImpl {
  int Nx{0};
  int Ny{0};
  void* ptr{nullptr};
  std::shared_ptr<void> owner;
};

namespace {

// Map a scalar type T to the Kokkos view that stores it.
template <typename T>
struct ViewFor;

template <>
struct ViewFor<double> {
  using view_type = Kokkos::View<double**>;

  static void* make(std::shared_ptr<void>& owner, const std::string& name,
                    int Nx, int Ny) {
    auto v = std::make_shared<view_type>(name, Nx, Ny);
    owner = std::static_pointer_cast<void>(v);
    return v->data();
  }
};

// Kokkos::complex<double> is layout-compatible with std::complex<double>
// (two doubles), which is what heFFTe expects on the FFT call sites.
template <>
struct ViewFor<std::complex<double>> {
  using view_type = Kokkos::View<Kokkos::complex<double>**>;

  static void* make(std::shared_ptr<void>& owner, const std::string& name,
                    int Nx, int Ny) {
    auto v = std::make_shared<view_type>(name, Nx, Ny);
    owner = std::static_pointer_cast<void>(v);
    return v->data();
  }
};

template <typename T>
std::size_t linear_index(int Nx, int i, int j) {
  // Kokkos default layout for a host CPU build is LayoutLeft: axis 0 is the
  // fast (contiguous) index, i.e. offset = i + Nx * j.
  return static_cast<std::size_t>(i) + static_cast<std::size_t>(Nx) * static_cast<std::size_t>(j);
}

}  // namespace

}  // namespace detail

template <typename T>
Field<T>::Field(const std::string& name, int Nx, int Ny) : Nx_(Nx), Ny_(Ny) {
  impl_ = std::make_unique<detail::FieldImpl>();
  impl_->Nx = Nx;
  impl_->Ny = Ny;
  impl_->ptr = detail::ViewFor<T>::make(impl_->owner, name, Nx, Ny);
}

template <typename T>
Field<T>::~Field() = default;

template <typename T>
Field<T>::Field(Field&&) noexcept = default;

template <typename T>
Field<T>& Field<T>::operator=(Field&&) noexcept = default;

template <typename T>
Field<T>::Field(const Field& other) : Nx_(other.Nx_), Ny_(other.Ny_) {
  impl_ = std::make_unique<detail::FieldImpl>();
  impl_->Nx = Nx_;
  impl_->Ny = Ny_;
  impl_->ptr = detail::ViewFor<T>::make(impl_->owner, "field_copy", Nx_, Ny_);
  const std::size_t n =
      static_cast<std::size_t>(Nx_) * static_cast<std::size_t>(Ny_);
  std::copy_n(static_cast<const T*>(other.impl_->ptr), n,
              static_cast<T*>(impl_->ptr));
}

template <typename T>
Field<T>& Field<T>::operator=(const Field& other) {
  if (this == &other) {
    return *this;
  }
  Field tmp(other);
  *this = std::move(tmp);
  return *this;
}

template <typename T>
T& Field<T>::host(int i, int j) {
  return static_cast<T*>(impl_->ptr)[detail::linear_index<T>(Nx_, i, j)];
}

template <typename T>
const T& Field<T>::host(int i, int j) const {
  return static_cast<const T*>(impl_->ptr)[detail::linear_index<T>(Nx_, i, j)];
}

// M0 CPU build: the backing store is host memory, so these are no-ops.
template <typename T>
void Field<T>::sync_host() {}

template <typename T>
void Field<T>::sync_device() {}

template <typename T>
int Field<T>::extent(int dim) const {
  if (dim == 0) {
    return Nx_;
  }
  if (dim == 1) {
    return Ny_;
  }
  throw std::out_of_range("Field::extent: dim must be 0 or 1");
}

template <typename T>
T* Field<T>::data() {
  return static_cast<T*>(impl_->ptr);
}

template <typename T>
const T* Field<T>::data() const {
  return static_cast<const T*>(impl_->ptr);
}

// Only these two scalar types are needed across M0.
template class Field<double>;
template class Field<std::complex<double>>;

}  // namespace alouette
