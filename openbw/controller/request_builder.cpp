#include "request_builder.h"
#include "build_support.h"

#include <cmath>
#include <cstring>
#include <utility>

#include "pluto_wire.h"

namespace vector_bot {
namespace {
void u32(std::vector<unsigned char>* out, uint32_t value) {
  for (unsigned shift = 0; shift < 32; shift += 8)
    out->push_back(static_cast<unsigned char>(value >> shift));
}
void u64(std::vector<unsigned char>* out, uint64_t value) {
  for (unsigned shift = 0; shift < 64; shift += 8)
    out->push_back(static_cast<unsigned char>(value >> shift));
}
// All arrays in this protocol are contiguous and little-endian. Keep the
// scalar conversion for hosts with other byte orders.
template <typename T>
void append_array(std::vector<unsigned char>& out, const std::vector<T>& values) {
  if (values.empty()) return;
  const uint16_t one = 1;
  if (*reinterpret_cast<const unsigned char*>(&one) == 1) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(values.data());
    out.insert(out.end(), bytes, bytes + values.size() * sizeof(T));
  } else {
    for (const T& value : values) {
      const auto* bytes = reinterpret_cast<const unsigned char*>(&value);
      for (size_t i = sizeof(T); i > 0; --i) out.push_back(bytes[i - 1]);
    }
  }
}
static_assert(sizeof(float) == 4, "Pluto requests encode binary32 floats");
bool valid_mask(const std::vector<uint8_t>& mask) {
  for (uint8_t value : mask) if (value > 1) return false;
  return true;
}
}  // namespace

bool build_request(const RequestParts& p, int width, int height, const std::vector<BuildMask>& masks,
                   std::vector<unsigned char>* wire,
                   std::string* error) {
  if (!wire || !error || p.categorical.size() % 6) return false;
  const size_t n = p.categorical.size() / 6;
  if (n < 1 || n > kMaxUnits || p.continuous.size() != n * 109 ||
      p.actor_mask.size() != n || p.target_mask.size() != n ||
      p.action_mask.size() != 20 || p.argument_mask.size() != 233 ||
      p.globals.size() != 292 || p.map_bits.size() != 128 * 128 ||
      p.map_static.size() != 128 * 128 || p.history.size() != 4) {
    *error = "Pluto request array shape mismatch";
    return false;
  }
  if (!valid_mask(p.actor_mask) || !valid_mask(p.target_mask) ||
      !valid_mask(p.action_mask) || !valid_mask(p.argument_mask)) {
    *error = "Pluto request mask is not Boolean";
    return false;
  }
  const int categorical_limits[6] = {228, 3, 189, 20, 229, 108};
  for (size_t i = 0; i < p.categorical.size(); ++i)
    if (p.categorical[i] < 0 || p.categorical[i] >= categorical_limits[i % 6]) {
      *error = "Pluto categorical value outside vocabulary";
      return false;
    }
  for (float value : p.continuous) if (!std::isfinite(value)) {
    *error = "nonfinite Pluto continuous feature";
    return false;
  }
  for (float value : p.globals) if (!std::isfinite(value)) {
    *error = "nonfinite Pluto global feature";
    return false;
  }
  for (int64_t value : p.history) if (value < 0 || value >= 20) {
    *error = "Pluto history action outside vocabulary";
    return false;
  }
  std::vector<unsigned char> out;
  if (width < 1 || width > 128 || height < 1 || height > 128 || masks.size() > 40) {
    *error = "invalid spatial support dimensions";
    return false;
  }
  if ((!p.repair_mask.empty() && p.repair_mask.size() != n) ||
      (!p.attack_mask.empty() && (p.attack_mask.size() != n || p.repair_mask.empty()))) {
    *error = "invalid conditional target mask length";
    return false;
  }
  out.reserve(request_size(static_cast<uint32_t>(n)) + 8 + 2049 * masks.size() + p.repair_mask.size() + p.attack_mask.size());
  u32(&out, static_cast<uint32_t>(n));
  u32(&out, 128);
  u32(&out, 128);
  u32(&out, 2 | (p.repair_mask.empty() ? 0 : 4) | (p.attack_mask.empty() ? 0 : 8) |
            (p.landing_support ? 16 : 0));
  u64(&out, 0); u64(&out, 0); u64(&out, ~uint64_t(0)); u64(&out, ~uint64_t(0));
  append_array(out, p.categorical);
  append_array(out, p.continuous);
  out.insert(out.end(), p.actor_mask.begin(), p.actor_mask.end());
  out.insert(out.end(), p.target_mask.begin(), p.target_mask.end());
  out.insert(out.end(), p.action_mask.begin(), p.action_mask.end());
  out.insert(out.end(), p.argument_mask.begin(), p.argument_mask.end());
  append_array(out, p.globals);
  append_array(out, p.map_bits);
  out.insert(out.end(), p.map_static.begin(), p.map_static.end());
  append_array(out, p.history);
  out.insert(out.end(), {'M', 'S', 'K', '1', static_cast<uint8_t>(width),
                         static_cast<uint8_t>(height), static_cast<uint8_t>(masks.size()), 0});
  for (const auto& mask : masks) {
    out.push_back(static_cast<uint8_t>(mask.argument));
    out.insert(out.end(), mask.tokens.begin(), mask.tokens.end());
  }
  out.insert(out.end(), p.repair_mask.begin(), p.repair_mask.end());
  out.insert(out.end(), p.attack_mask.begin(), p.attack_mask.end());
  if (!validate_request(out.data(), out.size(), NULL)) {
    *error = "internal Pluto request serialization mismatch";
    return false;
  }
  *wire = std::move(out);
  return true;
}

}  // namespace vector_bot
