// Structured subset of OpenXLA's CompileOptionsProto. Use the same schema as
// pjrt_artifacts.sh without linking a second protobuf runtime into the plugin.
// https://github.com/openxla/xla/blob/571b44e57674194ab441648fa3feb3f43e43ef2a/xla/pjrt/proto/compile_options.proto
// https://github.com/openxla/xla/blob/571b44e57674194ab441648fa3feb3f43e43ef2a/xla/xla_data.proto
#pragma once

#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace erythro {

using OptionValue = std::variant<bool, std::int64_t, double, std::string>;
using Overrides = std::map<std::string, OptionValue>;

inline Overrides strict_options(std::string_view platform) {
  Overrides options{{"xla_allow_excess_precision", false}};
  if (platform == "cuda" || platform == "gpu") {
    // Recompilation on resume must preserve the order of repeated expert updates.
    options.emplace("xla_gpu_deterministic_ops", true);
    options.emplace("xla_gpu_autotune_level", std::int64_t{0});
  }
  return options;
}

namespace proto {

// Only the three wire types used by these messages. OptionOverrideProto is a
// oneof: a selected false or zero must still be serialized.
struct Message {
  std::string data;

  void varint(std::uint64_t n) {
    while (n >= 128) {
      data.push_back(static_cast<char>((n & 127) | 128));
      n >>= 7;
    }
    data.push_back(static_cast<char>(n));
  }

  void integer(unsigned field, std::uint64_t value) {
    varint(field << 3);
    varint(value);
  }

  void bytes(unsigned field, std::string_view value) {
    varint((field << 3) | 2);
    varint(value.size());
    data.append(value);
  }

  void floating(unsigned field, double value) {
    varint((field << 3) | 1);
    std::uint64_t bits;
    static_assert(sizeof(bits) == sizeof(value) && std::numeric_limits<double>::is_iec559);
    std::memcpy(&bits, &value, sizeof(bits));
    for (unsigned i = 0; i < 8; ++i)
      data.push_back(static_cast<char>((bits >> (i * 8)) & 255));
  }
};

struct OptionOverrideProto : Message {
  void operator()(const std::string& s) { bytes(1, s); }
  void operator()(bool b) { integer(2, b); }
  void operator()(std::int64_t i) { integer(3, static_cast<std::uint64_t>(i)); }
  void operator()(double d) { floating(4, d); }
};

inline Message device_assignment(const std::vector<int>& ids) {
  if (ids.empty() || ids.size() > std::numeric_limits<std::int32_t>::max())
    throw std::invalid_argument("invalid PJRT partition count");
  Message assignment;
  assignment.integer(1, 1);           // replica_count
  assignment.integer(2, ids.size());  // computation_count
  std::set<int> seen;
  for (int id : ids) {
    if (id < 0 || !seen.insert(id).second)
      throw std::invalid_argument("PJRT device IDs must be distinct and nonnegative");
    Message replicas, computation;
    replicas.varint(id);
    computation.bytes(1, replicas.data);    // packed replica_device_ids
    assignment.bytes(3, computation.data);  // computation_devices in partition order
  }
  return assignment;
}

}  // namespace proto

// One replica, one partition per physical device. Derive both counts from
// the same assignment so the compiler and the dispatch tables agree.
inline std::string compile_options(const std::vector<int>& device_ids, bool shardy,
                                   const Overrides& overrides) {
  proto::Message build, options;
  build.integer(4, 1);                  // num_replicas
  build.integer(5, device_ids.size());  // num_partitions
  build.integer(6, true);               // use_spmd_partitioning
  build.bytes(9, proto::device_assignment(device_ids).data);
  build.integer(19, shardy);  // use_shardy_partitioner
  options.bytes(3, build.data);
  for (const auto& [name, value] : overrides) {
    proto::Message entry;
    proto::OptionOverrideProto encoded;
    std::visit(encoded, value);
    entry.bytes(1, name);
    entry.bytes(2, encoded.data);
    options.bytes(7, entry.data);  // env_option_overrides
  }
  return options.data;
}

}  // namespace erythro
