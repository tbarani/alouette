// Field<T>: a named 2D field of T (double or std::complex<double>).
//
// Public surface is backend-agnostic. The view that actually owns the
// memory lives behind a pimpl (detail::FieldImpl, defined in Field.cxx), so
// no backend type name appears in this header and tests never include the
// backend headers.
//
// M0 is CPU-only: the backing store is a host-accessible view, so
// `host(i, j)` returns a direct reference and sync_host/sync_device are
// no-ops. The M7 GPU milestone will make this device-aware.
#pragma once

#include "alouette/core/Runtime.h"

#include <array>
#include <complex>
#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

namespace alouette {

namespace detail {
struct FieldImpl;  // opaque; defined in Field.cxx
}  // namespace detail

template <typename T>
class Field {
 public:
  // Allocate a (Nx, Ny) field on the device/host memory space.
  Field(const std::string& name, int Nx, int Ny);

  ~Field();

  Field(Field&&) noexcept;
  Field& operator=(Field&&) noexcept;

  // Deep copy.
  Field(const Field&);
  Field& operator=(const Field&);

  // Element access on the host mirror. Row-major usage is
  //   for j: for i: host(i, j)   (i is the fast/contiguous axis).
  T& host(int i, int j);
  const T& host(int i, int j) const;

  // Apply an elementwise 2D kernel. The lambda may be
  //   void(Index2D)                — capture what you need, or
  //   void(Index2D, Field&)        — receives *this.
  // It runs on the host mirror in M0.
  // Implementation in core/Field.tpp (included below).
  template <class F>
  void transform(F&& f);

  // Mirror to/from the host. No-ops on an M0 CPU build.
  void sync_host();
  void sync_device();

  // Extent along `dim` (0 or 1).
  int extent(int dim) const;

  // Raw contiguous storage. Implementation detail: use only for FFT
  // plumbing and I/O inside alouette::*.
  T* data();
  const T* data() const;

  // Shape introspection for backend plumbing.
  std::array<int, 2> shape() const { return {Nx_, Ny_}; }

 private:
  int Nx_{0};
  int Ny_{0};
  std::unique_ptr<detail::FieldImpl> impl_;
};

}  // namespace alouette

#include "alouette/core/Field.tpp"
