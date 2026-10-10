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
// HOST / DEVICE CONTRACT (accurate as of the audit -- the previous comment
// claimed M7 would merely "make this device-aware", which understated it).
//
// On this CPU build the backing store is a host-accessible Kokkos view, so
// `host(i, j, k)` returns a direct reference to it and sync_host/sync_device
// are no-ops. `host()` computes its offset BY HAND as i + Nx*(j + Ny*k), which
// is only valid while the view is host-accessible and LayoutLeft; and `data()`
// hands out the view's raw pointer, which on a device build is a DEVICE
// pointer. So a CUDA/HIP build is not a matter of switching a backend: it needs
// a real host mirror (a separate host view plus deep copies in sync_host /
// sync_device) before any physics kernel can run on the device. Until then,
// `host()` on a non-host-accessible view is a programming error and is
// reported as one rather than dereferencing device memory.
#pragma once

#include "alouette/core/Runtime.h"

#include <array>
#include <complex>
#include <cstddef>
#include <memory>
#include <string>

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
  //
  // The 2-argument form is the 2D accessor and is GUARDED: on a field with
  // Nz > 1 it would silently address the k = 0 plane, so it throws instead of
  // handing out a wrong element. Use host(i, j, k) for anything 3D.
  T& host(int i, int j);
  const T& host(int i, int j) const;
  T& host(int i, int j, int k);
  const T& host(int i, int j, int k) const;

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
  // host(i, j) is the 2D accessor. On a field with Nz > 1 it would silently
  // address the k = 0 plane, so it throws rather than returning a wrong
  // element. (This is a programming error, not a recoverable condition -- but
  // an `assert` would be compiled out in the Release build that is actually
  // tested, which is the whole reason the hazard survived this long.)
  void require_2d() const;

  // Refuses to hand out a host reference to storage that is not host memory.
  // On this CPU build it never fires; on a device build it turns what would be
  // a device-pointer dereference on the host into a clear error.
  void check_host_accessible() const;

  int Nx_{0};
  int Ny_{0};
  int Nz_{1};
  std::unique_ptr<detail::FieldImpl> impl_;
};

}  // namespace alouette
