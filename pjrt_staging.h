// One high-water-mark allocation per client. PJRT transfers from this area
// must complete before it is reused. Training executions can still overlap it.
#pragma once

#include <cstdlib>

struct Staging {
  Api api;
  Client client;
  void* data = nullptr;
  size_t capacity = 0;

  Staging(Api api, Client client) : api(api), client(std::move(client)) {}
  Staging(const Staging&) = delete;
  Staging& operator=(const Staging&) = delete;

  void release() {
    if (!data) return;
    ARGS(d, Client_DmaUnmap);
    d.client = client.get();
    d.data = data;
    check(api, api->PJRT_Client_DmaUnmap(&d));
    std::free(data);
    data = nullptr;
    capacity = 0;
  }

  ~Staging() {
    try {
      release();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "PJRT DMA unmap failed: %s\n", e.what());
    }
  }

  void* reserve(size_t n) {
    if (capacity >= n) return data;
    release();
    if (!api->PJRT_Client_DmaMap || !api->PJRT_Client_DmaUnmap)
      throw std::runtime_error("PJRT plugin lacks DMA mapping");
    if (n > SIZE_MAX - 4095) throw std::bad_alloc();
    const size_t size = (n + 4095) & ~size_t(4095);
    std::unique_ptr<void, decltype(&std::free)> mem(std::aligned_alloc(4096, size), std::free);
    if (!mem) throw std::bad_alloc();
    ARGS(d, Client_DmaMap);
    d.client = client.get();
    d.data = mem.get();
    d.size = size;
    if (auto* err = api->PJRT_Client_DmaMap(&d))
      throw std::runtime_error("PJRT pinned staging failed: " + message(api, err));
    data = mem.release();
    capacity = size;
    return data;
  }
};
