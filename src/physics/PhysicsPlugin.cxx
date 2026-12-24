// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PhysicsPlugin.cxx
 * \brief Implementation of physics registry, factory lookup, and plugin loader.
 * \author Tommaso Barani
 */
#include "alouette/physics/PhysicsPlugin.h"
#include "free_energy_registry.h"

#include <dlfcn.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace alouette {
namespace {

using AbiFn = int (*)();
using NameFn = const char* (*)();
using CreateFn = Model* (*)(const char*);
using DestroyFn = void (*)(Model*);

struct RegistryState {
  std::mutex mutex;
  std::map<std::string, PhysicsFactoryFn> factories;
};

RegistryState& registryState() {
  static RegistryState state;
  return state;
}

template <typename Fn>
Fn loadRequiredSymbol(void* handle, const char* symbol_name,
                        const std::string& library_path) {
  static_assert(std::is_pointer_v<Fn> &&
                    std::is_function_v<std::remove_pointer_t<Fn>>,
                "Fn must be a function pointer type");
  static_assert(sizeof(Fn) == sizeof(void*),
                "Function pointer size must match void* on POSIX");
  ::dlerror();
  void* raw_sym = ::dlsym(handle, symbol_name);
  const char* err = ::dlerror();
  if (err != nullptr || raw_sym == nullptr) {
    throw std::runtime_error(
        "loadPhysics: '" + library_path + "' missing required symbol '" +
        symbol_name + "'" +
        (err != nullptr ? std::string(": ") + err : std::string()));
  }
  Fn fn = nullptr;
  std::memcpy(&fn, &raw_sym, sizeof(fn));
  return fn;
}

std::string formatAvailableNames(const std::vector<std::string>& names) {
  std::ostringstream out;
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (i > 0) {
      out << ", ";
    }
    out << names[i];
  }
  return out.str();
}

/**
 * \brief Proxy Model keeping its backing plugin library alive until destruction.
 */
class PluginModel final : public Model {
 public:
  PluginModel(Model* raw, std::shared_ptr<void> lifetime_guard) noexcept
      : raw_(raw), lifetime_guard_(std::move(lifetime_guard)) {}

  ~PluginModel() override = default;

  PluginModel(const PluginModel&) = delete;
  PluginModel& operator=(const PluginModel&) = delete;
  PluginModel(PluginModel&&) = delete;
  PluginModel& operator=(PluginModel&&) = delete;

  int nNonconserved() const override { return raw_->nNonconserved(); }
  int nConserved() const override { return raw_->nConserved(); }

  void linearSymbol(int field, const SpectralGrid2D& grid,
                     Field<std::complex<double>>& L) const override {
    raw_->linearSymbol(field, grid, L);
  }

  void explicitRhs(const ConstFields& u, const Fields& N) const override {
    raw_->explicitRhs(u, N);
  }

  bool needsGradients() const override { return raw_->needsGradients(); }

  void explicitRhs(const ConstFields& u, const FieldDerivatives& d,
                    const Fields& N) const override {
    raw_->explicitRhs(u, d, N);
  }

  void nonlinearSymbol(int field, const SpectralGrid2D& grid,
                        Field<std::complex<double>>& P) const override {
    raw_->nonlinearSymbol(field, grid, P);
  }

  double stabilization(int field) const override {
    return raw_->stabilization(field);
  }

  void bulkDensity(const ConstFields& u, Field<double>& out) const override {
    raw_->bulkDensity(u, out);
  }

  double gradientCoeff(int field) const override {
    return raw_->gradientCoeff(field);
  }

  bool conservesMass(int field) const override {
    return raw_->conservesMass(field);
  }

  bool hasFlux(int field) const override { return raw_->hasFlux(field); }

  void fluxDensity(const ConstFields& u, const FieldDerivatives& d,
                    Fields& J) const override {
    raw_->fluxDensity(u, d, J);
  }

  bool hasSource() const override { return raw_->hasSource(); }

  void source(int field, const SpectralGrid2D& grid, double t,
              Field<double>& out) const override {
    raw_->source(field, grid, t, out);
  }

  bool derivedField(const std::string& field_name, const ConstFields& u,
                     Field<double>& out) const override {
    return raw_->derivedField(field_name, u, out);
  }

  void setMpiComm(void* mpi_comm) override { raw_->setMpiComm(mpi_comm); }

  std::string name() const override { return raw_->name(); }

  std::string physicsDefinition() const override {
    return raw_->physicsDefinition();
  }

 private:
  Model* raw_{nullptr};
  std::shared_ptr<void> lifetime_guard_;
};

}  // namespace

void registerPhysics(const std::string& name, PhysicsFactoryFn factory) {
  if (name.empty()) {
    throw std::invalid_argument("registerPhysics: name must not be empty");
  }
  if (factory == nullptr) {
    throw std::invalid_argument(
        "registerPhysics: factory for '" + name + "' must not be null");
  }
  RegistryState& state = registryState();
  std::lock_guard<std::mutex> lock(state.mutex);
  state.factories[name] = factory;
}

std::vector<std::string> registeredPhysicsNames() {
  std::set<std::string> unique_names;
  {
    RegistryState& state = registryState();
    std::lock_guard<std::mutex> lock(state.mutex);
    for (const auto& [name, factory] : state.factories) {
      (void)factory;
      unique_names.insert(name);
    }
  }
  for (const std::string& name : generated::modelNames()) {
    unique_names.insert(name);
  }
  return std::vector<std::string>(unique_names.begin(), unique_names.end());
}

std::unique_ptr<Model> makePhysics(const std::string& name,
                                    const Parameters& overrides) {
  PhysicsFactoryFn factory = nullptr;
  {
    RegistryState& state = registryState();
    std::lock_guard<std::mutex> lock(state.mutex);
    const auto it = state.factories.find(name);
    if (it != state.factories.end()) {
      factory = it->second;
    }
  }

  if (factory != nullptr) {
    std::unique_ptr<Model> model = factory(overrides);
    if (!model) {
      throw std::runtime_error(
          "makePhysics: registered factory for '" + name + "' returned null");
    }
    return model;
  }

  std::unique_ptr<Model> builtin = generated::makeModel(name);
  if (builtin) {
    if (!overrides.empty()) {
      throw std::invalid_argument(
          "makePhysics: legacy generated model '" + name +
          "' does not support runtime parameter overrides");
    }
    return builtin;
  }

  throw std::invalid_argument(
      "makePhysics: unknown physics '" + name + "'. Available: " +
      formatAvailableNames(registeredPhysicsNames()));
}

std::unique_ptr<Model> loadPhysics(const std::string& library_path,
                                    const std::string& expected_name,
                                    const Parameters& overrides) {
  if (library_path.empty()) {
    throw std::runtime_error("loadPhysics: library path must not be empty");
  }

  void* raw_handle = ::dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (raw_handle == nullptr) {
    const char* err = ::dlerror();
    throw std::runtime_error(
        "loadPhysics: dlopen failed for '" + library_path + "'" +
        (err != nullptr ? std::string(": ") + err : std::string()));
  }

  auto dl_handle = std::shared_ptr<void>(raw_handle, [](void* handle) noexcept {
    if (handle != nullptr) {
      ::dlclose(handle);
    }
  });

  const auto abi_fn =
      loadRequiredSymbol<AbiFn>(raw_handle, "alouettePhysicsPluginAbi",
                                  library_path);
  const auto name_fn =
      loadRequiredSymbol<NameFn>(raw_handle, "alouettePhysicsPluginName",
                                   library_path);
  const auto create_fn =
      loadRequiredSymbol<CreateFn>(raw_handle, "alouettePhysicsCreate",
                                     library_path);
  const auto destroy_fn =
      loadRequiredSymbol<DestroyFn>(raw_handle, "alouettePhysicsDestroy",
                                      library_path);

  const int plugin_abi = abi_fn();
  if (plugin_abi != ALOUETTE_PHYSICS_PLUGIN_ABI) {
    throw std::runtime_error(
        "loadPhysics: '" + library_path + "' ABI mismatch (got " +
        std::to_string(plugin_abi) + ", expected " +
        std::to_string(ALOUETTE_PHYSICS_PLUGIN_ABI) + ")");
  }

  const char* plugin_name_cstr = name_fn();
  if (plugin_name_cstr == nullptr || *plugin_name_cstr == '\0') {
    throw std::runtime_error(
        "loadPhysics: '" + library_path +
        "' alouettePhysicsPluginName returned null or empty");
  }
  const std::string plugin_name(plugin_name_cstr);
  if (!expected_name.empty() && plugin_name != expected_name) {
    throw std::runtime_error(
        "loadPhysics: '" + library_path + "' name mismatch (got '" +
        plugin_name + "', expected '" + expected_name + "')");
  }

  const std::string params_json = overrides.toJsonString();
  Model* raw_model = create_fn(params_json.c_str());
  if (raw_model == nullptr) {
    throw std::runtime_error(
        "loadPhysics: '" + library_path +
        "' alouettePhysicsCreate returned null");
  }

  std::shared_ptr<void> lifetime_guard;
  try {
    lifetime_guard = std::shared_ptr<void>(
        raw_model, [dl_handle, destroy_fn](void* ptr) noexcept {
          if (ptr != nullptr) {
            destroy_fn(static_cast<Model*>(ptr));
          }
          // dl_handle stays alive until after destroy_fn returns, then
          // drops refcount and calls dlclose.
        });
  } catch (...) {
    destroy_fn(raw_model);
    throw;
  }

  return std::make_unique<PluginModel>(raw_model, std::move(lifetime_guard));
}

}  // namespace alouette
