// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file MgisLawStateIo.cxx
 * \brief Parallel-HDF5 checkpoint save/load for MgisLaw internal state.
 * \author Tommaso Barani
 */
#include "alouette/materials/MgisLaw.h"

#include "../core/Hdf5Support.h"
#include "../core/MpiComm.h"
#include "MgisHelpers.h"
#include "alouette/core/Collective.h"
#include "alouette/core/Field.h"

#include <hdf5.h>
#include <mpi.h>

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "MGIS/Behaviour/Hypothesis.hxx"

namespace alouette {
namespace materials {
namespace {

constexpr int kStateFormatVersion = 1;
constexpr int kMaxStateComponents = 1024;
constexpr const char* kH5Prefix = "MgisLaw checkpoint";

using core::h5::H5Id;
using core::h5::makeDataTransferPlist;
using core::h5::makeFileAccessPlist;

hid_t requireH5(hid_t id, const std::string& what) {
  return core::h5::require(id, kH5Prefix, what);
}

void checkH5(herr_t status, const std::string& what) {
  core::h5::check(status, kH5Prefix, what);
}

void writeIntAttr(hid_t loc, const char* name, int value) {
  core::h5::writeIntAttr(loc, name, value, kH5Prefix);
}

void writeDoubleAttr(hid_t loc, const char* name, double value) {
  core::h5::writeDoubleAttr(loc, name, value, kH5Prefix);
}

void writeStringAttr(hid_t loc, const char* name, const std::string& value) {
  core::h5::writeStringAttr(loc, name, value, kH5Prefix);
}

int readIntAttr(hid_t loc, const char* name) {
  return core::h5::readIntAttr(loc, name, kH5Prefix);
}

double readDoubleAttr(hid_t loc, const char* name) {
  return core::h5::readDoubleAttr(loc, name, kH5Prefix);
}

std::string readStringAttr(hid_t loc, const char* name) {
  return core::h5::readStringAttr(loc, name, kH5Prefix);
}

void validateDatasetSpace3d(hid_t fspace, const std::string& name, int nx,
                            int ny, int nz) {
  core::h5::validateDatasetSpace3d(fspace, name, nx, ny, nz, kH5Prefix);
}

bool fitsAxis(int offset, int length, int extent) {
  return offset >= 0 && offset <= extent && length >= 0 &&
         length <= extent - offset;
}

int commSize(MPI_Comm comm) {
  int size = 1;
  MPI_Comm_size(comm, &size);
  return size;
}

}  // namespace

void MgisLaw::saveState(const std::string& path, const SpectralGrid& grid,
                         void* mpi_comm) const {
  MPI_Comm comm = core::toMpiComm(mpi_comm);
  void* const opaque_comm = core::fromMpiComm(comm);

  const int n_grad = static_cast<int>(manager_->s0.gradients_stride);
  const int n_force =
      static_cast<int>(manager_->s0.thermodynamic_forces_stride);
  const int n_isv =
      static_cast<int>(manager_->s0.internal_state_variables_stride);
  std::string tmp;
  std::vector<double> slab_buf;
  struct component {
    const mgis::real* source;
    std::size_t stride;
    std::size_t column;
    std::string name;
    std::string create_error;
    std::string write_error;
  };
  std::vector<component> components;
  core::collectiveGuard(opaque_comm, "MgisLaw::saveState preflight", [&] {
    if (path.empty()) {
      throw std::invalid_argument("MgisLaw::saveState: path must not be empty");
    }
    if (grid.Nx <= 0 || grid.Ny <= 0 || grid.Nz <= 0) {
      throw std::invalid_argument(
          "MgisLaw::saveState: global grid extents must be positive");
    }
    if (!fitsAxis(grid.ox0, nx_, grid.Nx) || !fitsAxis(grid.oy0, ny_, grid.Ny) ||
        !fitsAxis(grid.oz0, nz_, grid.Nz)) {
      throw std::invalid_argument(
          "MgisLaw::saveState: local slab does not fit global grid");
    }
    // Finish local staging before any rank opens the parallel temporary file.
    tmp = path + ".tmp";
    slab_buf.resize(fieldElementCount({nx_, ny_, nz_}));
    const auto append = [&](const char* prefix, const mgis::real* src, int count) {
      for (int c = 0; c < count; ++c) {
        const auto name = prefix + std::to_string(c);
        components.push_back(
            {src, static_cast<std::size_t>(count), static_cast<std::size_t>(c),
             name, "MgisLaw::saveState: HDF5 failed to create dataset " + name,
             "MgisLaw::saveState: HDF5 failed to write dataset " + name});
      }
    };
    append("s0_grad_", manager_->s0.gradients.data(), n_grad);
    append("s0_force_", manager_->s0.thermodynamic_forces.data(), n_force);
    append("s0_isv_", manager_->s0.internal_state_variables.data(), n_isv);
  });

  const int comm_size = commSize(comm);
  // H5Pset_fapl_mpio calls MPI_Comm_dup (collective), so it must run only
  // after every rank has passed the preflight guard above. For a single rank
  // we bypass MPI-IO and use the native POSIX file driver.
  H5Id fapl = makeFileAccessPlist(comm, opaque_comm, comm_size, kH5Prefix,
                                  "create file access list",
                                  "enable parallel file access");

  H5Id file(H5Fcreate(tmp.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, fapl.get()),
            H5Fclose);
  const std::string create_failure = core::collectiveFailure(
      file.get() >= 0, "MgisLaw::saveState: HDF5 failed to create " + tmp,
      opaque_comm);
  if (!create_failure.empty()) {
    throw std::runtime_error(create_failure);
  }

  writeIntAttr(file.get(), "format_version", kStateFormatVersion);
  writeIntAttr(file.get(), "nx", grid.Nx);
  writeIntAttr(file.get(), "ny", grid.Ny);
  writeIntAttr(file.get(), "nz", grid.Nz);
  writeDoubleAttr(file.get(), "dt", dt_);
  writeStringAttr(file.get(), "behaviour_name", behaviour_->behaviour);
  writeStringAttr(file.get(), "hypothesis",
                    mgis::behaviour::toString(hypothesis_));
  writeIntAttr(file.get(), "isFiniteStrain",
                 isFiniteStrain() ? 1 : 0);
  writeIntAttr(file.get(), "finiteStrainStress",
                 static_cast<int>(finite_strain_stress_));
  writeIntAttr(file.get(), "n_gradients", n_grad);
  writeIntAttr(file.get(), "n_thermodynamic_forces", n_force);
  writeIntAttr(file.get(), "n_isvs", n_isv);
  writeIntAttr(file.get(), "n_isv_vars",
                 static_cast<int>(behaviour_->isvs.size()));
  for (std::size_t i = 0; i < behaviour_->isvs.size(); ++i) {
    writeStringAttr(file.get(), ("isv_var_" + std::to_string(i)).c_str(),
                      behaviour_->isvs[i].name);
  }

  const hsize_t gdims[3] = {static_cast<hsize_t>(grid.Nz),
                            static_cast<hsize_t>(grid.Ny),
                            static_cast<hsize_t>(grid.Nx)};
  const hsize_t mdims[3] = {static_cast<hsize_t>(nz_),
                            static_cast<hsize_t>(ny_),
                            static_cast<hsize_t>(nx_)};
  const hsize_t start[3] = {static_cast<hsize_t>(grid.oz0),
                            static_cast<hsize_t>(grid.oy0),
                            static_cast<hsize_t>(grid.ox0)};

  H5Id fspace;
  H5Id mspace;
  H5Id dxpl;
  core::collectiveGuard(opaque_comm, "MgisLaw::saveState", [&] {
    fspace = H5Id(
        requireH5(H5Screate_simple(3, gdims, nullptr), "create dataspace"),
        H5Sclose);
    mspace = H5Id(
        requireH5(H5Screate_simple(3, mdims, nullptr), "create memory space"),
        H5Sclose);
    checkH5(H5Sselect_hyperslab(fspace.get(), H5S_SELECT_SET, start, nullptr,
                                 mdims, nullptr),
             "select hyperslab");
    dxpl = makeDataTransferPlist(comm_size, kH5Prefix, "create transfer list",
                                 "enable collective transfer");
  });

  for (const auto& item : components) {
    for (std::size_t p = 0; p < slab_buf.size(); ++p) {
      slab_buf[p] = static_cast<double>(item.source[p * item.stride + item.column]);
    }
    H5Id dset(H5Dcreate2(file.get(), item.name.c_str(), H5T_NATIVE_DOUBLE,
                         fspace.get(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
              H5Oclose);
    const std::string dcreate_fail = core::collectiveFailure(
        dset.get() >= 0, item.create_error, opaque_comm);
    if (!dcreate_fail.empty()) {
      throw std::runtime_error(dcreate_fail);
    }
    const herr_t write_status =
        H5Dwrite(dset.get(), H5T_NATIVE_DOUBLE, mspace.get(), fspace.get(),
                 dxpl.get(), slab_buf.data());
    core::collectiveGuard(opaque_comm, "MgisLaw::saveState", [&] {
      dset.close(kH5Prefix, ("close dataset " + item.name).c_str());
    });
    const std::string write_fail = core::collectiveFailure(
        write_status >= 0, item.write_error, opaque_comm);
    if (!write_fail.empty()) {
      throw std::runtime_error(write_fail);
    }
  }

  core::collectiveGuard(opaque_comm, "MgisLaw::saveState",
                         [&] { file.close(kH5Prefix, "close checkpoint file"); });
  MPI_Barrier(comm);

  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  bool renamed = true;
  std::string rename_error;
  try {
    if (rank == 0) {
      std::error_code ec;
      std::filesystem::rename(tmp, path, ec);
      if (ec) {
        renamed = false;
        rename_error = "MgisLaw::saveState: cannot rename " + tmp + " to " +
                       path + ": " + ec.message();
      }
    }
  } catch (const std::exception& error) {
    renamed = false;
    rename_error =
        std::string("MgisLaw::saveState: rename failed: ") + error.what();
  }
  const std::string rename_fail =
      core::collectiveFailure(renamed, rename_error, opaque_comm);
  if (!rename_fail.empty()) {
    throw std::runtime_error(rename_fail);
  }
}

void MgisLaw::loadState(const std::string& path, const SpectralGrid& grid,
                         void* mpi_comm) {
  MPI_Comm comm = core::toMpiComm(mpi_comm);
  void* const opaque_comm = core::fromMpiComm(comm);

  core::collectiveGuard(opaque_comm, "MgisLaw::loadState preflight", [&] {
    if (path.empty()) {
      throw std::invalid_argument("MgisLaw::loadState: path must not be empty");
    }
    if (grid.Nx <= 0 || grid.Ny <= 0 || grid.Nz <= 0) {
      throw std::invalid_argument(
          "MgisLaw::loadState: global grid extents must be positive");
    }
    if (!fitsAxis(grid.ox0, nx_, grid.Nx) || !fitsAxis(grid.oy0, ny_, grid.Ny) ||
        !fitsAxis(grid.oz0, nz_, grid.Nz)) {
      throw std::invalid_argument(
          "MgisLaw::loadState: local slab does not fit global grid");
    }
  });

  const int comm_size = commSize(comm);
  // H5Pset_fapl_mpio calls MPI_Comm_dup (collective), so it must run only
  // after every rank has passed the preflight guard above. For a single rank
  // we bypass MPI-IO and use the native POSIX file driver.
  H5Id fapl = makeFileAccessPlist(comm, opaque_comm, comm_size, kH5Prefix,
                                  "create file access list",
                                  "enable parallel file access");

  H5Id file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, fapl.get()), H5Fclose);
  const std::string open_fail = core::collectiveFailure(
      file.get() >= 0, "MgisLaw::loadState: cannot open " + path,
      opaque_comm);
  if (!open_fail.empty()) {
    throw std::runtime_error(open_fail);
  }

  double loaded_dt = 0.0;
  int n_grad = 0;
  int n_force = 0;
  int n_isv = 0;
  core::collectiveGuard(opaque_comm, "", [&] {
    const int version = readIntAttr(file.get(), "format_version");
    if (version != kStateFormatVersion) {
      throw std::runtime_error("MgisLaw::loadState: unsupported version " +
                               std::to_string(version));
    }
    const int fnx = readIntAttr(file.get(), "nx");
    const int fny = readIntAttr(file.get(), "ny");
    const int fnz = readIntAttr(file.get(), "nz");
    if (fnx != grid.Nx || fny != grid.Ny || fnz != grid.Nz) {
      throw std::runtime_error(
          "MgisLaw::loadState: grid mismatch (file " + std::to_string(fnx) +
          "x" + std::to_string(fny) + "x" + std::to_string(fnz) +
          ", solver " + std::to_string(grid.Nx) + "x" +
          std::to_string(grid.Ny) + "x" + std::to_string(grid.Nz) + ")");
    }
    loaded_dt = readDoubleAttr(file.get(), "dt");
    if (!detail::isPhysicalTimeStep(loaded_dt)) {
      throw std::runtime_error("MgisLaw::loadState: invalid dt in file");
    }
    const std::string fbeh = readStringAttr(file.get(), "behaviour_name");
    if (fbeh != behaviour_->behaviour) {
      throw std::runtime_error("MgisLaw::loadState: behaviour mismatch (file '" +
                               fbeh + "', law '" + behaviour_->behaviour + "')");
    }
    const std::string fhyp = readStringAttr(file.get(), "hypothesis");
    const std::string expected_hyp = mgis::behaviour::toString(hypothesis_);
    if (fhyp != expected_hyp) {
      throw std::runtime_error("MgisLaw::loadState: hypothesis mismatch (file '" +
                               fhyp + "', law '" + expected_hyp + "')");
    }
    const int f_fs = readIntAttr(file.get(), "isFiniteStrain");
    if ((f_fs != 0) != isFiniteStrain()) {
      throw std::runtime_error(
          "MgisLaw::loadState: finite-strain mode mismatch");
    }
    if (isFiniteStrain()) {
      const int f_fsm = readIntAttr(file.get(), "finiteStrainStress");
      if (f_fsm != static_cast<int>(finite_strain_stress_)) {
        throw std::runtime_error(
            "MgisLaw::loadState: finite-strain stress measure mismatch");
      }
    }
    n_grad = readIntAttr(file.get(), "n_gradients");
    n_force = readIntAttr(file.get(), "n_thermodynamic_forces");
    n_isv = readIntAttr(file.get(), "n_isvs");
    if (n_grad < 0 || n_grad > kMaxStateComponents || n_force < 0 ||
        n_force > kMaxStateComponents || n_isv < 0 ||
        n_isv > kMaxStateComponents) {
      throw std::runtime_error("MgisLaw::loadState: invalid component count");
    }
    if (n_grad != static_cast<int>(manager_->s0.gradients_stride) ||
        n_force !=
            static_cast<int>(manager_->s0.thermodynamic_forces_stride) ||
        n_isv !=
            static_cast<int>(manager_->s0.internal_state_variables_stride)) {
      throw std::runtime_error(
          "MgisLaw::loadState: state stride mismatch with loaded behaviour");
    }
    const int n_isv_vars = readIntAttr(file.get(), "n_isv_vars");
    if (n_isv_vars != static_cast<int>(behaviour_->isvs.size())) {
      throw std::runtime_error("MgisLaw::loadState: ISV variable count mismatch");
    }
    for (int i = 0; i < n_isv_vars; ++i) {
      const std::string fname =
          readStringAttr(file.get(), ("isv_var_" + std::to_string(i)).c_str());
      if (fname != behaviour_->isvs[static_cast<std::size_t>(i)].name) {
        throw std::runtime_error("MgisLaw::loadState: ISV name mismatch at " +
                                 std::to_string(i));
      }
    }
  });

  const std::size_t npoints = static_cast<std::size_t>(nx_) *
                              static_cast<std::size_t>(ny_) *
                              static_cast<std::size_t>(nz_);
  const hsize_t mdims[3] = {static_cast<hsize_t>(nz_),
                            static_cast<hsize_t>(ny_),
                            static_cast<hsize_t>(nx_)};
  const hsize_t start[3] = {static_cast<hsize_t>(grid.oz0),
                            static_cast<hsize_t>(grid.oy0),
                            static_cast<hsize_t>(grid.ox0)};

  H5Id mspace;
  H5Id dxpl;
  std::vector<std::vector<double>> grad_stage;
  std::vector<std::vector<double>> force_stage;
  std::vector<std::vector<double>> isv_stage;
  core::collectiveGuard(opaque_comm, "MgisLaw::loadState", [&] {
    mspace = H5Id(
        requireH5(H5Screate_simple(3, mdims, nullptr), "create memory space"),
        H5Sclose);
    dxpl = makeDataTransferPlist(comm_size, kH5Prefix, "create transfer list",
                                 "enable collective transfer");
    grad_stage.assign(static_cast<std::size_t>(n_grad),
                      std::vector<double>(npoints, 0.0));
    force_stage.assign(static_cast<std::size_t>(n_force),
                       std::vector<double>(npoints, 0.0));
    isv_stage.assign(static_cast<std::size_t>(n_isv),
                     std::vector<double>(npoints, 0.0));
  });

  auto read_component_group = [&](const std::string& prefix, int count,
                                  std::vector<std::vector<double>>& stage) {
    for (int c = 0; c < count; ++c) {
      const std::string dname = prefix + std::to_string(c);
      H5Id dset(H5Dopen2(file.get(), dname.c_str(), H5P_DEFAULT), H5Oclose);
      const std::string dopen_fail = core::collectiveFailure(
          dset.get() >= 0, "MgisLaw::loadState: missing dataset " + dname,
          opaque_comm);
      if (!dopen_fail.empty()) {
        throw std::runtime_error(dopen_fail);
      }
      H5Id fspace;
      core::collectiveGuard(opaque_comm, "MgisLaw::loadState", [&] {
        fspace = H5Id(
            requireH5(H5Dget_space(dset.get()), "get dataspace of " + dname),
            H5Sclose);
        validateDatasetSpace3d(fspace.get(), dname, grid.Nx, grid.Ny,
                                  grid.Nz);
        checkH5(H5Sselect_hyperslab(fspace.get(), H5S_SELECT_SET, start,
                                     nullptr, mdims, nullptr),
                 "select hyperslab");
      });
      const herr_t read_status =
          H5Dread(dset.get(), H5T_NATIVE_DOUBLE, mspace.get(), fspace.get(),
                  dxpl.get(), stage[static_cast<std::size_t>(c)].data());
      core::collectiveGuard(opaque_comm, "MgisLaw::loadState", [&] {
        dset.close(kH5Prefix, ("close dataset " + dname).c_str());
      });
      const std::string read_fail = core::collectiveFailure(
          read_status >= 0,
          "MgisLaw::loadState: HDF5 failed to read dataset " + dname,
          opaque_comm);
      if (!read_fail.empty()) {
        throw std::runtime_error(read_fail);
      }
      core::collectiveGuard(opaque_comm, "MgisLaw::loadState", [&] {
        for (double v : stage[static_cast<std::size_t>(c)]) {
          if (!std::isfinite(v)) {
            throw std::runtime_error("MgisLaw::loadState: non-finite entry in " +
                                     dname);
          }
        }
      });
    }
  };

  read_component_group("s0_grad_", n_grad, grad_stage);
  read_component_group("s0_force_", n_force, force_stage);
  read_component_group("s0_isv_", n_isv, isv_stage);

  core::collectiveGuard(opaque_comm, "MgisLaw::loadState",
                         [&] { file.close(kH5Prefix, "close checkpoint file"); });

  // Commit staged data to s0 and s1 only after all checks succeeded.
  dt_ = loaded_dt;
  auto scatter_group = [&](const std::vector<std::vector<double>>& stage,
                           mgis::real* dst0, mgis::real* dst1, int stride) {
    for (int c = 0; c < stride; ++c) {
      const auto& buf = stage[static_cast<std::size_t>(c)];
      for (std::size_t p = 0; p < npoints; ++p) {
        const auto val = static_cast<mgis::real>(buf[p]);
        dst0[p * static_cast<std::size_t>(stride) +
             static_cast<std::size_t>(c)] = val;
        dst1[p * static_cast<std::size_t>(stride) +
             static_cast<std::size_t>(c)] = val;
      }
    }
  };
  scatter_group(grad_stage, manager_->s0.gradients.data(),
                manager_->s1.gradients.data(), n_grad);
  scatter_group(force_stage, manager_->s0.thermodynamic_forces.data(),
                manager_->s1.thermodynamic_forces.data(), n_force);
  scatter_group(isv_stage, manager_->s0.internal_state_variables.data(),
                manager_->s1.internal_state_variables.data(), n_isv);
}



}  // namespace materials
}  // namespace alouette
