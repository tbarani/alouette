// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Runtime.cxx
 * \brief Runtime lifecycle (MPI + Kokkos) and the type-erased 3D kernel
 *        dispatch.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"
#include "alouette/core/Collective.h"

#include <mpi.h>

#include <Kokkos_Core.hpp>
#ifdef ALOUETTE_HAVE_GPU
#include <cuda_runtime_api.h>
#include <algorithm>
#include <vector>
#endif

namespace alouette {

namespace detail {

void run_3d(int Nx, int Ny, int Nz, Kernel3D kernel, void* ctx) {
  if (Nx <= 0 || Ny <= 0 || Nz <= 0) {
    return;
  }
  Kokkos::parallel_for(
      "alouette::run_3d",
      Kokkos::MDRangePolicy<Kokkos::DefaultHostExecutionSpace, Kokkos::Rank<3>>(
          {0, 0, 0}, {Nx, Ny, Nz}),
      [kernel, ctx](int i, int j, int k) { kernel(i, j, k, ctx); });
}

}  // namespace detail

namespace {

// Whether THIS library performed the initialisation. If a host application (a
// pybind11 embedding, or a scheduler-launched GPU job) already brought MPI up,
// we must not finalise it on the way out -- tearing down someone else's
// runtime is a hard failure that is very hard to attribute.
bool g_initialized = false;
bool g_owns_mpi = false;
bool g_owns_kokkos = false;

// Set by finalize() when it actually tore down a runtime THIS library owns.
// Kokkos 4.7 refuses re-initialisation ("Kokkos can be initialized at most
// once"), and a second MPI_Init after an MPI_Finalize we performed is equally
// erroneous -- so a later init() refuses with a clear exception instead of
// aborting inside Kokkos. init/finalize is terminal once an OWNED teardown
// happened; when the host owns everything (nothing was torn down), init after
// finalize remains a legal no-op path. (Found by m8.embedding_contract, whose
// cycling case aborted inside Kokkos::initialize.)
bool g_torn_down = false;
Runtime::CudaPlacement g_cuda;

#ifdef ALOUETTE_HAVE_GPU
class NodeComm {
 public:
  explicit NodeComm(MPI_Comm parent) {
    int rank = 0;
    MPI_Comm_rank(parent, &rank);
    MPI_Comm_split_type(parent, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &comm);
  }
  ~NodeComm() { MPI_Comm_free(&comm); }
  NodeComm(const NodeComm&) = delete;
  NodeComm& operator=(const NodeComm&) = delete;
  MPI_Comm comm = MPI_COMM_NULL;
};

void require_cuda(cudaError_t status, const char* action) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
}

void read_uuid(Runtime::CudaPlacement& placement) {
  cudaDeviceProp prop{};
  require_cuda(cudaGetDeviceProperties(&prop, placement.ordinal), "CUDA device properties");
  static_assert(sizeof(prop.uuid.bytes) == std::tuple_size_v<decltype(placement.uuid)>);
  std::copy_n(prop.uuid.bytes, placement.uuid.size(), placement.uuid.begin());
}
#endif
}  // namespace

Runtime::CudaPlacement Runtime::configure_cuda(void* mpi_comm, bool allow_shared) {
#ifdef ALOUETTE_HAVE_GPU
  if (!mpi_comm) throw std::invalid_argument("configure_cuda: MPI communicator required");
  // Sanctioned opaque MPI boundary.
  const auto comm = reinterpret_cast<MPI_Comm>(mpi_comm);
  core::collective_guard(mpi_comm, "CUDA placement", [&] {
    if (Kokkos::is_initialized() || Kokkos::is_finalized())
      throw std::invalid_argument("configure_cuda must precede Kokkos initialization");
  });
  NodeComm node(comm);
  CudaPlacement placement;
  MPI_Comm_rank(node.comm, &placement.local_rank);
  int local_size = 0;
  MPI_Comm_size(node.comm, &local_size);
  std::vector<decltype(placement.uuid)> uuids;
  core::collective_guard(mpi_comm, "CUDA placement", [&] {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
      throw std::invalid_argument("execution cuda requires a visible CUDA device");
    // A scheduler may expose only one device per process. Ordinal zero then
    // means that device, and the UUID exchange distinguishes binding from sharing.
    if (!allow_shared && count > 1 && placement.local_rank >= count)
      throw std::invalid_argument("not enough visible CUDA devices for local ranks");
    placement.ordinal = placement.local_rank % count;
    read_uuid(placement);
    uuids.resize(static_cast<std::size_t>(local_size));
  });
  const int bytes = static_cast<int>(placement.uuid.size());
  MPI_Allgather(placement.uuid.data(), bytes, MPI_UNSIGNED_CHAR, uuids.data(),
                bytes, MPI_UNSIGNED_CHAR, node.comm);
  core::collective_guard(mpi_comm, "CUDA placement", [&] {
    if (!allow_shared && std::count(uuids.begin(), uuids.end(), placement.uuid) != 1)
      throw std::invalid_argument("CUDA device already assigned on this node; "
                                  "shared-device testing must be explicitly enabled");
    require_cuda(cudaSetDevice(placement.ordinal), "CUDA device selection");
  });
  g_cuda = placement;
  return placement;
#else
  (void)mpi_comm;
  (void)allow_shared;
  throw std::invalid_argument("configure_cuda requires ALOUETTE_WITH_GPU=ON");
#endif
}

bool Runtime::cuda_configured() noexcept { return g_cuda.ordinal >= 0; }

int Runtime::cuda_device_count() {
#ifdef ALOUETTE_HAVE_GPU
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) return -1;
  return count;
#else
  return 0;
#endif
}

Runtime::CudaPlacement Runtime::cuda_placement() {
#ifdef ALOUETTE_HAVE_GPU
  auto result = g_cuda;
  require_cuda(cudaGetDevice(&result.ordinal), "CUDA current device");
  if (cuda_configured() && result.ordinal != g_cuda.ordinal)
    throw std::runtime_error("current CUDA device disagrees with Runtime placement");
  read_uuid(result);
  return result;
#else
  throw std::invalid_argument("cuda_placement requires ALOUETTE_WITH_GPU=ON");
#endif
}

void Runtime::init(int& argc, char**& argv) {
  if (g_initialized) {
    return;  // idempotent: a second init is a no-op, not an MPI error
  }
  if (g_torn_down) {
    throw std::runtime_error(
        "Runtime::init: this process already finalised the runtime this "
        "library owns, and it cannot be re-initialised (Kokkos 4.7 refuses "
        "re-initialisation; MPI_Init after our MPI_Finalize is erroneous). "
        "init/finalize is terminal once the owned runtime was torn down.");
  }
  // MPI first, then Kokkos. The liveness checks run BEFORE either init:
  // MPI that is up but already finalised (and a backend that was finalised)
  // cannot be brought up, and MPI_Initialized still reads true in the first
  // case, so an unchecked MPI_Init skip would silently build a dead runtime.
  int mpi_up = 0;
  MPI_Initialized(&mpi_up);
  int mpi_done = 0;
  MPI_Finalized(&mpi_done);
  if (mpi_up != 0 && mpi_done != 0) {
    throw std::runtime_error(
        "Runtime::init: MPI is initialised but already finalised in this "
        "process (it was finalised externally to alouette), so there is no "
        "live communicator to initialise a runtime over. MPI_Initialized "
        "stays true after MPI_Finalize, which is why this is an explicit "
        "refusal and not a re-init. Run a fresh process.");
  }
  if (Kokkos::is_finalized()) {
    throw std::runtime_error(
        "Runtime::init: the backend (Kokkos) was initialised and finalised "
        "in this process (externally to alouette), and Kokkos 4.7 cannot be "
        "re-initialised, so no runtime can be brought up. Run a fresh "
        "process.");
  }
  if (mpi_up == 0) {
    MPI_Init(&argc, &argv);
    g_owns_mpi = true;
  }
  if (!Kokkos::is_initialized()) {
    if (cuda_configured()) {
      Kokkos::InitializationSettings settings;
      settings.set_device_id(g_cuda.ordinal);
      Kokkos::initialize(settings);
    } else {
      Kokkos::initialize(argc, argv);
    }
    g_owns_kokkos = true;
  }
  g_initialized = true;
}

void Runtime::init() {
  int argc = 0;
  char** argv = nullptr;
  init(argc, argv);
}

void Runtime::finalize() {
  if (!g_initialized) {
    return;  // idempotent
  }
  // Reverse of init, and only what we own.
  const bool owned_kokkos = g_owns_kokkos;
  const bool owned_mpi = g_owns_mpi;
  if (g_owns_kokkos && Kokkos::is_initialized()) {
    Kokkos::finalize();
  }
  int mpi_done = 0;
  MPI_Finalized(&mpi_done);
  if (g_owns_mpi && mpi_done == 0) {
    MPI_Finalize();
  }
  if (owned_kokkos || owned_mpi) {
    g_torn_down = true;
  }
  g_initialized = false;
  g_owns_mpi = false;
  g_owns_kokkos = false;
}

bool Runtime::usable() {
  int up = 0;
  int done = 0;
  MPI_Initialized(&up);
  MPI_Finalized(&done);
  return up != 0 && done == 0 && Kokkos::is_initialized();
}

void* Runtime::mpi_comm() {
  // reinterpreting because this is the documented MPI_Comm <-> void* boundary
  // that keeps mpi.h out of the public headers.
  return reinterpret_cast<void*>(MPI_COMM_WORLD);
}

}  // namespace alouette
