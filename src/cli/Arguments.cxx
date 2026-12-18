// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Arguments.cxx
 * \brief Strict range-checked CLI values with named-option errors.
 * \author Tommaso Barani
 */
#include "Arguments.h"
#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"

#include <mpi.h>

#include <charconv>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace alouette::cli {
namespace {
template<class T>
T integer(const std::string& text, const char* flag, bool positive) {
  bool digits = !text.empty();
  for (const char c : text) digits = digits && c >= '0' && c <= '9';
  T value{};
  const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
  if (!digits || result.ec != std::errc{} || result.ptr != text.data() + text.size() ||
      (positive && value == 0)) {
    throw std::invalid_argument(std::string(flag) + ": expected an integer (representable " +
        (positive ? "positive" : "non-negative") + " decimal value), got '" + text + "'");
  }
  return value;
}
enum class DoubleDomain { Finite, NonNegative, Positive };

double parse_double_domain(const std::string& text, const char* flag, DoubleDomain domain) {
  double value{};
  const auto result = std::from_chars(text.data(), text.data() + text.size(), value,
                                      std::chars_format::general);
  bool ok = result.ec == std::errc{} && result.ptr == text.data() + text.size() &&
            std::isfinite(value);
  const char* description = "finite decimal number";
  if (domain == DoubleDomain::Positive) {
    ok = ok && value > 0.0;
    description = "positive finite decimal number";
  } else if (domain == DoubleDomain::NonNegative) {
    ok = ok && value >= 0.0 && !std::signbit(value);
    description = "non-negative finite decimal number";
  }
  if (!ok) {
    throw std::invalid_argument(std::string(flag) + ": expected a " + description +
                                ", got '" + text + "'");
  }
  return value;
}
}  // namespace

std::string next_value(int argc, char** argv, int& index, const char* flag) {
  if (index + 1 >= argc || std::string(argv[index + 1]).starts_with("--")) {
    throw std::invalid_argument(std::string("missing value for ") + flag);
  }
  return argv[++index];
}
long nonnegative_long(const std::string& text, const char* flag) {
  return integer<long>(text, flag, false);
}
int positive_int(const std::string& text, const char* flag) {
  return integer<int>(text, flag, true);
}
unsigned unsigned_seed(const std::string& text, const char* flag) {
  return integer<unsigned>(text, flag, false);
}
double positive_double(const std::string& text, const char* flag) {
  return parse_double_domain(text, flag, DoubleDomain::Positive);
}
double nonnegative_double(const char* flag, const std::string& text) {
  return parse_double_domain(text, flag, DoubleDomain::NonNegative);
}
double finite_double(const char* flag, const std::string& text) {
  return parse_double_domain(text, flag, DoubleDomain::Finite);
}

alouette::ExecutionKind parse_execution(const std::string& text, const char* flag) {
  if (text == "device" || text == "cuda") {
    if (!alouette::device_execution_compiled()) {
      throw std::invalid_argument(std::string(flag) + " " + text +
                                  " requires ALOUETTE_WITH_GPU=ON");
    }
    return alouette::ExecutionKind::Device;
  }
  if (text == "host") {
    return alouette::ExecutionKind::Host;
  }
  throw std::invalid_argument("unknown " + std::string(flag) + " value '" + text +
                              "' (expected host, device, or cuda)");
}

alouette::CudaTransport parse_cuda_transport(const std::string& text, const char* flag) {
  if (text == "staged") {
    return alouette::CudaTransport::Staged;
  }
  if (text == "aware") {
    return alouette::CudaTransport::Aware;
  }
  throw std::invalid_argument("unknown " + std::string(flag) + " value '" + text +
                              "' (expected staged or aware)");
}

bool try_parse_execution_flag(int argc, char** argv, int& index, ExecutionOptions& opts) {
  const std::string arg = argv[index];
  if (arg == "--execution") {
    opts.execution = parse_execution(next_value(argc, argv, index, "--execution"), "--execution");
    return true;
  }
  if (arg == "--device-transport" || arg == "--cuda-transport") {
    opts.cuda_transport =
        parse_cuda_transport(next_value(argc, argv, index, arg.c_str()), arg.c_str());
    opts.cuda_transport_set = true;
    return true;
  }
  if (arg == "--device-share-device" || arg == "--cuda-share-device") {
    opts.cuda_share_device = true;
    return true;
  }
  return false;
}

void validate_execution_options(const ExecutionOptions& opts) {
  if (opts.execution != alouette::ExecutionKind::Cuda &&
      (opts.cuda_share_device || opts.cuda_transport_set ||
       opts.cuda_transport != alouette::CudaTransport::Staged)) {
    throw std::invalid_argument("device/CUDA options require --execution device|cuda");
  }
}

CliRuntime::CliRuntime(std::string command_name)
    : command_name_(std::move(command_name)) {}

CliRuntime::~CliRuntime() {
  if (started_) {
    alouette::Runtime::finalize();
  }
  int mpi_done = 0;
  MPI_Finalized(&mpi_done);
  if (owns_mpi_ && mpi_done == 0) {
    MPI_Finalize();
  }
}

void CliRuntime::start_mpi(int& argc, char**& argv) {
  int mpi_up = 0;
  MPI_Initialized(&mpi_up);
  if (mpi_up == 0) {
    MPI_Init(&argc, &argv);
    owns_mpi_ = true;
  }
  int ranks = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  if (ranks == 1) {
    return;
  }
  void* comm = alouette::Runtime::mpi_comm();
  const std::string arg_scope = command_name_ + " arguments";
  const std::string buf_scope = command_name_ + " argument buffer";
  try {
    std::string local;
    std::string root;
    int length = 0;
    alouette::core::collective_guard(comm, arg_scope.c_str(), [&] {
      for (int i = 1; i < argc; ++i) {
        local.append(argv[i]).push_back('\0');
      }
      if (local.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("arguments exceed MPI count limit");
      }
      length = static_cast<int>(local.size());
    });
    MPI_Bcast(&length, 1, MPI_INT, 0, MPI_COMM_WORLD);
    alouette::core::collective_guard(comm, buf_scope.c_str(), [&] {
      root = local;
      root.resize(static_cast<std::size_t>(length));
    });
    MPI_Bcast(root.data(), length, MPI_CHAR, 0, MPI_COMM_WORLD);
    alouette::core::collective_guard(comm, arg_scope.c_str(), [&] {
      if (local != root) {
        throw std::invalid_argument(
            "ranks must use identical CLI arguments (including --execution)");
      }
    });
  } catch (const std::runtime_error& e) {
    throw std::invalid_argument(e.what());
  }
}

void CliRuntime::start(int& argc, char**& argv, alouette::ExecutionKind execution,
                       bool share_cuda) {
  if (execution == alouette::ExecutionKind::Cuda) {
    try {
      alouette::Runtime::configure_cuda(alouette::Runtime::mpi_comm(), share_cuda);
    } catch (const std::runtime_error& e) {
      throw std::invalid_argument(e.what());
    }
  }
  alouette::Runtime::init(argc, argv);
  started_ = true;
}

void CliRuntime::start(int& argc, char**& argv, const ExecutionOptions& opts) {
  validate_execution_options(opts);
  start(argc, argv, opts.execution, opts.cuda_share_device);
}

}  // namespace alouette::cli
