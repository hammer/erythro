// Typed XLA FFI registration through the PJRT extension chain.
// ABI prefix from OpenXLA pjrt_c_api_ffi_extension.h, revision pinned in
// pjrt_artifacts.sh. Some plugins expose only earlier prefixes of the table.
#pragma once

namespace erythro {
struct RegisterHandler {
  size_t struct_size;
  const char* target_name;
  size_t target_name_size;
  void* handler;
  const char* platform_name;
  size_t platform_name_size;
  int traits;
};
struct FfiExtension {
  PJRT_Extension_Base base;
  void (*type_register)();
  void (*user_data_add)();
  PJRT_Error* (*register_handler)(RegisterHandler*);
};

inline void register_handler(Api api, const std::string& backend, const std::string& path,
                             const std::string& symbol, const std::string& target) {
  if (path.empty() || symbol.empty() || target.empty() ||
      path.find('\0') != path.npos || target.find('\0') != target.npos ||
      symbol.find('\0') != symbol.npos)
    throw std::invalid_argument("expected a trusted library, symbol and FFI target");
  auto* ext = api->extension_start;
  while (ext && ext->type != PJRT_Extension_Type_FFI) ext = ext->next;
  if (!ext || ext->struct_size < PJRT_STRUCT_SIZE(FfiExtension, register_handler) ||
      !reinterpret_cast<const FfiExtension*>(ext)->register_handler)
    throw std::runtime_error("PJRT plugin lacks typed FFI handler registration");
  auto* ffi = reinterpret_cast<const FfiExtension*>(ext);
  auto library = std::filesystem::canonical(path).string();
  std::string platform = backend == "gpu" || backend == "cuda" ? "CUDA" : backend;
  if (platform == "rocm") platform = "ROCM";
  if (platform == "cpu") platform = "Host";
  static std::mutex mutex;
  static std::map<std::tuple<Api, std::string, std::string>, std::string> registry;
  std::lock_guard<std::mutex> guard(mutex);
  auto key = std::make_tuple(api, platform, target);
  auto identity = file_identity(library) + ":" + symbol;
  auto it = registry.find(key);
  if (it != registry.end()) {
    if (it->second != identity) throw std::invalid_argument("conflicting FFI target " + target);
    return;
  }
  std::unique_ptr<void, decltype(&dlclose)> handle(
      dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL), dlclose);
  if (!handle) throw std::runtime_error(dlerror());
  auto fn = dlsym(handle.get(), symbol.c_str());
  if (!fn) throw std::runtime_error("missing FFI symbol " + symbol);
  RegisterHandler a{PJRT_STRUCT_SIZE(RegisterHandler, traits), target.data(), target.size(),
                    fn, platform.data(), platform.size(), 0};
  check(api, ffi->register_handler(&a));
  // The plugin may call the handler long after this client closes.
  handle.release();
  registry.emplace(std::move(key), std::move(identity));
}
}  // namespace erythro
