// Persistent, opt-in cache for a trusted single-user directory. Executables
// contain native code. A checksum detects damage, not malicious tampering.
#pragma once

#include <fcntl.h>
#include <openssl/sha.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <system_error>

namespace erythro {

inline std::string digest(std::string_view bytes) {
  unsigned char value[SHA256_DIGEST_LENGTH];
  if (!SHA256(reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size(), value))
    throw std::runtime_error("SHA256 failed");
  std::string out;
  constexpr char hex[] = "0123456789abcdef";
  for (auto b : value) {
    out.push_back(hex[b >> 4]);
    out.push_back(hex[b & 15]);
  }
  return out;
}

inline std::string file_identity(const std::string& path) {
  struct stat st{};
  auto real = std::filesystem::canonical(path);
  if (stat(real.c_str(), &st))
    throw std::system_error(errno, std::generic_category(), path);
  return real.string() + ":" + std::to_string(st.st_dev) + ":" +
         std::to_string(st.st_ino) + ":" + std::to_string(st.st_size) + ":" +
         std::to_string(st.st_ctim.tv_sec) + ":" + std::to_string(st.st_ctim.tv_nsec);
}

inline std::string cache_target(Api api, const Client& client, const std::string& path,
                                const std::vector<PJRT_Device*>& devices) {
  std::string key = "erythro-pjrt-v1";
  auto field = [&](std::string_view v) {
    key.append(std::to_string(v.size())).append(":").append(v);
  };
  field(file_identity(path));
  ARGS(v, Client_PlatformVersion);
  v.client = client.get();
  check(api, api->PJRT_Client_PlatformVersion(&v));
  field({v.platform_version, v.platform_version_size});
  for (auto* device : devices) {
    ARGS(d, Device_GetDescription);
    d.device = device;
    check(api, api->PJRT_Device_GetDescription(&d));
    ARGS(k, DeviceDescription_Kind);
    k.device_description = d.device_description;
    check(api, api->PJRT_DeviceDescription_Kind(&k));
    field({k.device_kind, k.device_kind_size});
  }
  std::ifstream cpu("/proc/cpuinfo");
  for (std::string line; std::getline(cpu, line) && !line.empty();)
    if (line.find("model name") == 0 || line.find("flags") == 0 ||
        line.find("microcode") == 0) field(line);
  for (auto name : {"XLA_FLAGS", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                    "LD_LIBRARY_PATH", "NVIDIA_TF32_OVERRIDE", "PJRT_DEVICE"}) {
    const char* value = std::getenv(name);
    field(value ? value : "");
  }
  return digest(key);
}

struct ExclusiveFile {
  int fd;
  explicit ExclusiveFile(const std::string& path)
      : fd(::open(path.c_str(), O_CREAT | O_CLOEXEC | O_RDWR | O_NOFOLLOW, 0600)) {
    if (fd < 0) throw std::system_error(errno, std::generic_category(), path);
    if (flock(fd, LOCK_EX) != 0) {
      int err = errno;
      close(fd);
      throw std::system_error(err, std::generic_category(), path);
    }
  }
  ~ExclusiveFile() { close(fd); }
  ExclusiveFile(const ExclusiveFile&) = delete;
  ExclusiveFile& operator=(const ExclusiveFile&) = delete;
};

inline auto compile_cached(Api api, const Client& client, PJRT_Client_Compile_Args& a,
                           const std::string& dir, const std::string& target) {
  auto compile = [&]() {
    check(api, api->PJRT_Client_Compile(&a));
    return own(api, a.executable);
  };
  if (dir.empty()) return compile();
  if (mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST)
    throw std::system_error(errno, std::generic_category(), dir);
  struct stat st{};
  if (lstat(dir.c_str(), &st) || !S_ISDIR(st.st_mode) || st.st_uid != geteuid() ||
      (st.st_mode & 0077))
    throw std::runtime_error("ERYTHRO_PJRT_CACHE_DIR must be a trusted private directory (chmod 700)");
  const auto key = digest(target + digest({a.program->code, a.program->code_size}) +
                          digest({a.compile_options, a.compile_options_size}));
  const std::string path = dir + "/" + key + ".pjrt";
  ExclusiveFile lock(path + ".lock");
  if (std::filesystem::exists(path)) {
    std::ifstream f(path, std::ios::binary);
    std::string bytes{std::istreambuf_iterator<char>(f), {}};
    // Bind the payload to its input key to reject swapped or truncated entries
    // before passing any bytes to the backend deserializer.
    if (bytes.size() <= 128 || bytes.compare(0, 64, key) ||
        bytes.compare(64, 64, digest(std::string_view(bytes).substr(128))))
      throw std::runtime_error("damaged PJRT executable cache entry, remove " + path);
    ARGS(d, Executable_DeserializeAndLoad);
    d.client = client.get();
    d.serialized_executable = bytes.data() + 128;
    d.serialized_executable_size = bytes.size() - 128;
    check(api, api->PJRT_Executable_DeserializeAndLoad(&d));
    std::fprintf(stderr, "PJRT cache hit %s\n", key.c_str());
    return own(api, d.loaded_executable);
  }
  auto loaded = compile();
  ARGS(e, LoadedExecutable_GetExecutable);
  e.loaded_executable = loaded.get();
  check(api, api->PJRT_LoadedExecutable_GetExecutable(&e));
  auto executable = own(api, e.executable);
  ARGS(s, Executable_Serialize);
  s.executable = executable.get();
  check(api, api->PJRT_Executable_Serialize(&s));
  std::unique_ptr<PJRT_SerializedExecutable, decltype(s.serialized_executable_deleter)>
      payload(s.serialized_executable, s.serialized_executable_deleter);
  if (!s.serialized_bytes_size) throw std::runtime_error("PJRT returned empty executable");
  auto tmp = path + ".tmp";
  try {
    std::ofstream f;
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f.open(tmp, std::ios::binary | std::ios::trunc);
    f << key << digest({s.serialized_bytes, s.serialized_bytes_size});
    f.write(s.serialized_bytes, s.serialized_bytes_size);
    f.close();
    std::filesystem::rename(tmp, path);
  } catch (...) {
    std::remove(tmp.c_str());
    throw;
  }
  std::fprintf(stderr, "PJRT cache stored %s\n", key.c_str());
  return loaded;
}

}  // namespace erythro
