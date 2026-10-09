// Field<T>: a named field of T (double or std::complex<double>).
//
// Public surface is backend-agnostic. The view that actually owns the
// memory lives behind a pimpl (detail::FieldImpl, defined in Field.cxx), so
// no backend type name appears in this header and tests never include the
// backend headers.
//
// Dimensionality: the storage is always 3D, with axis 0 contiguous
// (offset = i + Nx*(j + Ny*k)). The 2-argument constructor leaves Nz = 1, so a
// 2D field is a 3D field with a single plane -- the offset formula then
// reduces to i + Nx*j, i.e. exactly the M0/M1 layout. That is deliberate: it
// keeps the 2D results bit-identical while letting one integrator, one codegen
// and one set of models serve both dimensionalities.
//
// M0 is CPU-only: the backing store is a host-accessible view, so
// `host(i, j, k)` returns a direct reference and sync_host/sync_device are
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
  // 2D field: a single plane in z.
  Field(const std::string& name, int Nx, int Ny);

  // 3D field.
  Field(const std::string& name, int Nx, int Ny, int Nz);

  ~Field();

  Field(Field&&) noexcept;
  Field& operator=(Field&&) noexcept;

  // Deep copy.
  Field(const Field&);
  Field& operator=(const Field&);

  // Element access on the host mirror. Row-major usage is
  //   for k: for j: for i: host(i, j, k)   (i is the fast/contiguous axis).
  T& host(int i, int j);
  const T& host(int i, int j) const;
  T& host(int i, int j, int k);
  const T& host(int i, int j, int k) const;

  // Apply an elementwise kernel. The lambda may be
  //   void(Index3D)                — capture what you need, or
  //   void(Index3D, Field&)        — receives *this.
  // It runs on the host mirror in M0.
  // Implementation in core/Field.tpp (included below).
  template <class F>
  void transform(F&& f);

  // Mirror to/from the host. No-ops on an M0 CPU build.
  void sync_host();
  void sync_device();

  // Extent along `dim` (0, 1 or 2).
  int extent(int dim) const;

  // Raw contiguous storage. Implementation detail: use only for FFT
  // plumbing and I/O inside alouette::*.
  T* data();
  const T* data() const;

  // Shape introspection for backend plumbing.
  std::array<int, 2> shape() const { return {Nx_, Ny_}; }
  std::array<int, 3> shape3() const { return {Nx_, Ny_, Nz_}; }

  // Number of stored elements.
  std::size_t size() const {
    return static_cast<std::size_t>(Nx_) * static_cast<std::size_t>(Ny_) *
           static_cast<std::size_t>(Nz_);
  }

 private:
  int Nx_{0};
  int Ny_{0};
  int Nz_{1};
  std::unique_ptr<detail::FieldImpl> impl_;
};

}  // namespace alouette

#include "alouette/core/Field.tpp"
