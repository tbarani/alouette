// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Arguments.h
 * \brief Shared whole-token numeric parsing for simulation commands.
 * \author Tommaso Barani
 */
#pragma once
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"

#include <span>
#include <string>

namespace alouette::cli {

/** \brief Execution-backend and CUDA-transport options parsed from CLI flags. */
struct ExecutionOptions {
  alouette::ExecutionKind execution = alouette::ExecutionKind::Host;  ///< Selected execution backend.
  alouette::CudaTransport cuda_transport = alouette::CudaTransport::Staged;  ///< CUDA MPI buffer policy.
  bool cuda_share_device = false;  ///< Allow multiple ranks to share a GPU in tests.
  bool cuda_transport_set = false;  ///< Whether `--cuda-transport` was explicitly supplied.
};

/** \brief Consume a required option value, never another long option.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \param index Current option index, advanced to its value on success.
 * \param flag Option name for diagnostics.
 * \return The value token.
 */
std::string next_value(int argc, char** argv, int& index, const char* flag);
/** \brief Parse a non-negative decimal long without whitespace/sign/trailing data.
 * \param text Value token.
 * \param flag Option name for diagnostics.
 * \return The representable value; throws invalid_argument on refusal.
 */
long nonnegative_long(const std::string& text, const char* flag);
/** \brief Parse a strictly positive decimal int.
 * \param text Value token.
 * \param flag Option name for diagnostics.
 * \return The representable value; throws invalid_argument on refusal.
 */
int positive_int(const std::string& text, const char* flag);
/** \brief Parse an unsigned seed without narrowing or wrapping.
 * \param text Value token.
 * \param flag Option name for diagnostics.
 * \return The representable unsigned value; throws invalid_argument on refusal.
 */
unsigned unsigned_seed(const std::string& text, const char* flag);
/** \brief Parse a positive finite decimal/scientific double, locale independently.
 * \param text Value token.
 * \param flag Option name for diagnostics.
 * \return The representable value; throws invalid_argument on refusal.
 */
double positive_double(const std::string& text, const char* flag);
/** \brief Parse a non-negative finite decimal/scientific double, locale independently.
 * \param flag Option name for diagnostics.
 * \param text Value token.
 * \return The representable value; throws invalid_argument on refusal.
 */
double nonnegative_double(const char* flag, const std::string& text);
/** \brief Parse a finite decimal/scientific double, locale independently.
 * \param flag Option name for diagnostics.
 * \param text Value token.
 * \return The representable value; throws invalid_argument on refusal.
 */
double finite_double(const char* flag, const std::string& text);

/** \brief Parse an execution backend token (`host` or `cuda`).
 * \param text Value token.
 * \param flag Option name for diagnostics.
 * \return The parsed execution backend.
 * \throws std::invalid_argument On unknown value or CUDA requested without GPU support.
 */
alouette::ExecutionKind parse_execution(const std::string& text,
                                        const char* flag = "--execution");

/** \brief Parse a CUDA MPI transport token (`staged` or `aware`).
 * \param text Value token.
 * \param flag Option name for diagnostics.
 * \return The parsed transport policy.
 * \throws std::invalid_argument On unknown value.
 */
alouette::CudaTransport parse_cuda_transport(const std::string& text,
                                             const char* flag = "--cuda-transport");

/** \brief Parse `--execution`, `--cuda-transport`, or `--cuda-share-device` at `argv[index]`.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \param index Current option index, advanced past consumed value tokens on match.
 * \param opts Execution options updated on match.
 * \return True if `argv[index]` matched an execution flag; false otherwise.
 * \throws std::invalid_argument On missing or invalid option values.
 */
bool try_parse_execution_flag(int argc, char** argv, int& index,
                              ExecutionOptions& opts);

/** \brief Reject CUDA-only flags when `--execution` is not `cuda`.
 * \param opts Execution options to validate.
 * \throws std::invalid_argument If CUDA-only options are set with Host execution.
 */
void validate_execution_options(const ExecutionOptions& opts);

/**
 * \brief RAII CLI runtime guard managing MPI startup, rank-argument agreement,
 *        CUDA placement, and Kokkos/MPI teardown.
 */
class CliRuntime {
 public:
  /** \brief Construct a CLI runtime guard for a named subcommand.
   * \param command_name Subcommand label included in collective diagnostics.
   */
  explicit CliRuntime(std::string command_name);

  /** \brief Finalize Kokkos (if started) and MPI (if owned). */
  ~CliRuntime();

  CliRuntime(const CliRuntime&) = delete;
  CliRuntime& operator=(const CliRuntime&) = delete;
  CliRuntime(CliRuntime&&) = delete;
  CliRuntime& operator=(CliRuntime&&) = delete;

  /** \brief Initialize MPI if needed and verify identical CLI arguments across ranks.
   * \param argc Argument count forwarded to `MPI_Init`.
   * \param argv Argument vector forwarded to `MPI_Init` and compared across ranks.
   * \throws std::invalid_argument If ranks disagree on arguments or buffer limits are exceeded.
   */
  void start_mpi(int& argc, char**& argv);

  /** \brief Configure CUDA placement when requested, then initialize `alouette::Runtime`.
   * \param argc Argument count forwarded to `alouette::Runtime::init`.
   * \param argv Argument vector forwarded to `alouette::Runtime::init`.
   * \param execution Execution backend (`Host` or `Cuda`).
   * \param share_cuda Allow multiple local ranks to share a CUDA device.
   * \throws std::invalid_argument If CUDA placement fails.
   */
  void start(int& argc, char**& argv, alouette::ExecutionKind execution,
             bool share_cuda);

  /** \brief Validate execution options, configure CUDA when requested, and initialize `Runtime`.
   * \param argc Argument count forwarded to `alouette::Runtime::init`.
   * \param argv Argument vector forwarded to `alouette::Runtime::init`.
   * \param opts Validated execution and CUDA-transport options.
   * \throws std::invalid_argument If execution options are inconsistent or CUDA placement fails.
   */
  void start(int& argc, char**& argv, const ExecutionOptions& opts);

 private:
  std::string command_name_;
  bool owns_mpi_ = false;
  bool started_ = false;
};

/** \brief Invoke a callback with a read-only host span for either Host or CUDA fields.
 * \tparam Fn Callable accepting `std::span<const double>`.
 * \param field Source field (Host- or CUDA-resident).
 * \param fn Callback receiving a contiguous host span over `field`.
 */
template <class Fn>
void with_host_values(const alouette::Field<double>& field, Fn&& fn) {
  if (field.residency() == alouette::FieldResidency::Cuda) {
    const auto read = field.read_host();
    fn(read.values());
    return;
  }
  fn(std::span<const double>(field.host_data(), field.size()));
}

}  // namespace alouette::cli
