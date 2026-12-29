#include "pluto_wire.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace vector_bot {
namespace {
uint32_t u32(const unsigned char* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
         (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
int64_t i64(const unsigned char* p) {
  uint64_t value = 0;
  for (unsigned i = 0; i < 8; ++i) value |= uint64_t(p[i]) << (8 * i);
  int64_t result;
  std::memcpy(&result, &value, sizeof(result));
  return result;
}
float f32(const unsigned char* p) {
  uint32_t value = u32(p);
  float result;
  std::memcpy(&result, &value, sizeof(result));
  return result;
}
}  // namespace

size_t request_size(uint32_t units) {
  // Header, then 6 categorical i64 and 109 continuous f32 per unit,
  // two unit masks, action/argument masks, globals, two maps, history.
  if (units < 1 || units > kMaxUnits) return 0;
  return kRequestHeaderBytes + size_t(486) * units + 50605;
}

bool validate_request(const unsigned char* bytes, size_t size, uint32_t* units) {
  if (!bytes || size < kRequestHeaderBytes) return false;
  const uint32_t n = u32(bytes);
  const size_t base = request_size(n);
  const uint32_t flags = u32(bytes + 12);
  if (!base || size < base + 8 || u32(bytes + 4) != kWireGrid ||
      u32(bytes + 8) != kWireGrid || (flags != 2 && flags != 6 && flags != 14 && flags != 30)) return false;
  const unsigned char* footer = bytes + base;
  if (std::memcmp(footer, "MSK1", 4) != 0 || !footer[4] || footer[4] > 128 ||
      !footer[5] || footer[5] > 128 || footer[6] > 40 || footer[7] ||
      size != base + 8 + 2049u * footer[6] + ((flags & 4) ? n : 0) + ((flags & 8) ? n : 0)) return false;
  const unsigned char* action = bytes + kRequestHeaderBytes + 486u * n;
  const unsigned char* args = action + 20;
  size_t row = 0;
  for (int arg = 42; arg <= 80; ++arg) {
    if (!args[arg]) continue;
    if (row >= footer[6] || footer[8 + row * 2049] != arg) return false;
    ++row;
  }
  if (action[12] != (row != 0)) return false;
  if ((flags & 16) && args[189]) {
    if (!action[15] || args[189] != 1 || row >= footer[6] || footer[8 + row * 2049] != 189)
      return false;
    const unsigned char* sites = footer + 9 + row * 2049;
    if (std::none_of(sites, sites + 2048, [](unsigned char b) { return b != 0; })) return false;
    ++row;
  }
  if (row != footer[6]) return false;
  const unsigned char* slots = footer + 8 + 2049u * row;
  for (int bit = 4; bit <= 8 && (flags & bit); bit *= 2, slots += n) {
    const unsigned char* targets = action - n;
    bool any = false;
    if (slots[0] != 1) return false;
    for (uint32_t i = 1; i < n; ++i) {
      if (slots[i] > 1 || (slots[i] && !targets[i])) return false;
      any |= slots[i] != 0;
    }
    const int arg = bit == 4 ? 216 : 215;
    if (args[arg] > 1 || (bit == 4 && args[arg] != int(any)) || (any && !args[arg]) ||
        (args[arg] && !action[16])) return false;
  }
  // Live play never sends forced actions. The payload's individual feature
  // validity remains the encoder's responsibility.
  if (units) *units = n;
  return true;
}

bool parse_response(const unsigned char* bytes, size_t size,
                    ActionResponse* response) {
  if (!bytes || size != kResponseBytes || !response) return false;
  ActionResponse value = {i64(bytes), i64(bytes + 8), i64(bytes + 16),
                          i64(bytes + 24), f32(bytes + 32), f32(bytes + 36)};
  if (value.kind < 0 || value.kind >= 20 || value.argument < 0 ||
      value.argument >= 233 || !std::isfinite(value.win) ||
      !std::isfinite(value.log_probability)) return false;
  *response = value;
  return true;
}

bool parse_reselection(const unsigned char* bytes, size_t size,
                       const unsigned char* request, size_t request_size_bytes,
                       ActionResponse* response) {
  if (!response || !bytes || size != 4) return false;
  response->backup = {};
  if (!u32(bytes)) return true;
  uint32_t n = 0;
  if ((!retryable_ability(*response) && !retryable_click(*response)) ||
      !validate_request(request, request_size_bytes, &n) || u32(request + 12) != 30)
    return false;
  const uint8_t kind = bytes[0], arg = bytes[1];
  const uint16_t slot = static_cast<uint16_t>(u32(bytes) >> 16);
  const auto* selection = request + kRequestHeaderBytes + 484u * n;
  const auto* actions = selection + 2u * n;
  const auto* args = actions + 20;
  if (kind >= 1 && kind <= 4) {
    if (arg < 227 || arg > 232 || !slot || slot >= n || selection[slot] != 1) return false;
  } else if (kind != 18 || arg < 217 || arg > 226 || slot) return false;
  if (actions[kind] != 1 || args[arg] != 1 ||
      actions[response->kind] != 1) return false;
  if (retryable_click(*response)) {
    const auto* targets = selection + n;
    const auto target = static_cast<uint32_t>(response->unit) + 1;
    if (target >= n || targets[target] != 1) return false;
  } else if (args[response->argument] != 1) return false;
  response->backup = {kind, arg, slot};
  return true;
}

bool parse_hello(const unsigned char* bytes, size_t size, uint32_t* arm_bytes, uint32_t* mask_flags) {
  if (!bytes || size != kHelloFixedBytes || !arm_bytes) return false;
  if ((std::memcmp(bytes, "TPM", 3) != 0 || bytes[3] < '1' || bytes[3] > '6') || u32(bytes + 4) != 4 ||
      u32(bytes + 8) != 6 || u32(bytes + 12) > kMaxUnits) return false;
  const uint32_t arms = u32(bytes + 136);
  if (arms > 65536) return false;
  *arm_bytes = arms;
  if (mask_flags) {
    const uint32_t flags_by_version[] = {2, 6, 14, 30, 30, 30};
    *mask_flags = flags_by_version[bytes[3] - '1'];
  }
  return true;
}

}  // namespace vector_bot
