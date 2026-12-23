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

RegistryState& registry_state() {
  static RegistryState state;
  return state;
}

template <typename Fn>
Fn load_required_symbol(void* handle, const char* symbol_name,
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
        "load_physics: '" + library_path + "' missing required symbol '" +
        symbol_name + "'" +
        (err != nullptr ? std::string(": ") + err : std::string()));
  }
  Fn fn = nullptr;
  std::memcpy(&fn, &raw_sym, sizeof(fn));
  return fn;
}

std::string format_available_names(const std::vector<std::string>& names) {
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

  int n_nonconserved() const override { return raw_->n_nonconserved(); }
  int n_conserved() const override { return raw_->n_conserved(); }

  void linear_symbol(int field, const SpectralGrid2D& grid,
                     Field<std::complex<double>>& L) const override {
    raw_->linear_symbol(field, grid, L);
  }

  void explicit_rhs(const ConstFields& u, const Fields& N) const override {
    raw_->explicit_rhs(u, N);
  }

  bool needs_gradients() const override { return raw_->needs_gradients(); }

  void explicit_rhs(const ConstFields& u, const FieldDerivatives& d,
                    const Fields& N) const override {
    raw_->explicit_rhs(u, d, N);
  }

  void nonlinear_symbol(int field, const SpectralGrid2D& grid,
                        Field<std::complex<double>>& P) const override {
    raw_->nonlinear_symbol(field, grid, P);
  }

  double stabilization(int field) const override {
    return raw_->stabilization(field);
  }

  void bulk_density(const ConstFields& u, Field<double>& out) const override {
    raw_->bulk_density(u, out);
  }

  double gradient_coeff(int field) const override {
    return raw_->gradient_coeff(field);
  }

  bool conserves_mass(int field) const override {
    return raw_->conserves_mass(field);
  }

  bool has_flux(int field) const override { return raw_->has_flux(field); }

  void flux_density(const ConstFields& u, const FieldDerivatives& d,
                    Fields& J) const override {
    raw_->flux_density(u, d, J);
  }

  bool has_source() const override { return raw_->has_source(); }

  void source(int field, const SpectralGrid2D& grid, double t,
              Field<double>& out) const override {
    raw_->source(field, grid, t, out);
  }

  bool derived_field(const std::string& field_name, const ConstFields& u,
                     Field<double>& out) const override {
    return raw_->derived_field(field_name, u, out);
  }

  void set_mpi_comm(void* mpi_comm) override { raw_->set_mpi_comm(mpi_comm); }

  std::string name() const override { return raw_->name(); }

  std::string physics_definition() const override {
    return raw_->physics_definition();
  }

 private:
  Model* raw_{nullptr};
  std::shared_ptr<void> lifetime_guard_;
};

}  // namespace

void register_physics(const std::string& name, PhysicsFactoryFn factory) {
  if (name.empty()) {
    throw std::invalid_argument("register_physics: name must not be empty");
  }
  if (factory == nullptr) {
    throw std::invalid_argument(
        "register_physics: factory for '" + name + "' must not be null");
  }
  RegistryState& state = registry_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  state.factories[name] = factory;
}

std::vector<std::string> registered_physics_names() {
  std::set<std::string> unique_names;
  {
    RegistryState& state = registry_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    for (const auto& [name, factory] : state.factories) {
      (void)factory;
      unique_names.insert(name);
    }
  }
  for (const std::string& name : generated::model_names()) {
    unique_names.insert(name);
  }
  return std::vector<std::string>(unique_names.begin(), unique_names.end());
}

std::unique_ptr<Model> make_physics(const std::string& name,
                                    const Parameters& overrides) {
  PhysicsFactoryFn factory = nullptr;
  {
    RegistryState& state = registry_state();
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
          "make_physics: registered factory for '" + name + "' returned null");
    }
    return model;
  }

  std::unique_ptr<Model> builtin = generated::make_model(name);
  if (builtin) {
    if (!overrides.empty()) {
      throw std::invalid_argument(
          "make_physics: legacy generated model '" + name +
          "' does not support runtime parameter overrides");
    }
    return builtin;
  }

  throw std::invalid_argument(
      "make_physics: unknown physics '" + name + "'. Available: " +
      format_available_names(registered_physics_names()));
}

std::unique_ptr<Model> load_physics(const std::string& library_path,
                                    const std::string& expected_name,
                                    const Parameters& overrides) {
  if (library_path.empty()) {
    throw std::runtime_error("load_physics: library path must not be empty");
  }

  void* raw_handle = ::dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (raw_handle == nullptr) {
    const char* err = ::dlerror();
    throw std::runtime_error(
        "load_physics: dlopen failed for '" + library_path + "'" +
        (err != nullptr ? std::string(": ") + err : std::string()));
  }

  auto dl_handle = std::shared_ptr<void>(raw_handle, [](void* handle) noexcept {
    if (handle != nullptr) {
      ::dlclose(handle);
    }
  });

  const auto abi_fn =
      load_required_symbol<AbiFn>(raw_handle, "alouette_physics_plugin_abi",
                                  library_path);
  const auto name_fn =
      load_required_symbol<NameFn>(raw_handle, "alouette_physics_plugin_name",
                                   library_path);
  const auto create_fn =
      load_required_symbol<CreateFn>(raw_handle, "alouette_physics_create",
                                     library_path);
  const auto destroy_fn =
      load_required_symbol<DestroyFn>(raw_handle, "alouette_physics_destroy",
                                      library_path);

  const int plugin_abi = abi_fn();
  if (plugin_abi != ALOUETTE_PHYSICS_PLUGIN_ABI) {
    throw std::runtime_error(
        "load_physics: '" + library_path + "' ABI mismatch (got " +
        std::to_string(plugin_abi) + ", expected " +
        std::to_string(ALOUETTE_PHYSICS_PLUGIN_ABI) + ")");
  }

  const char* plugin_name_cstr = name_fn();
  if (plugin_name_cstr == nullptr || *plugin_name_cstr == '\0') {
    throw std::runtime_error(
        "load_physics: '" + library_path +
        "' alouette_physics_plugin_name returned null or empty");
  }
  const std::string plugin_name(plugin_name_cstr);
  if (!expected_name.empty() && plugin_name != expected_name) {
    throw std::runtime_error(
        "load_physics: '" + library_path + "' name mismatch (got '" +
        plugin_name + "', expected '" + expected_name + "')");
  }

  const std::string params_json = overrides.to_json_string();
  Model* raw_model = create_fn(params_json.c_str());
  if (raw_model == nullptr) {
    throw std::runtime_error(
        "load_physics: '" + library_path +
        "' alouette_physics_create returned null");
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
