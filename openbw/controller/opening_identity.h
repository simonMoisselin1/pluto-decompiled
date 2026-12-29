#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace vector_bot {
// Read only the opening condition in the exact globals sent to the model.
inline bool opening_mask_from_globals(const std::vector<float>& globals,
                                      uint32_t* mask) {
  if (!mask || globals.size() != 292) return false;
  uint32_t value = 0;
  for (unsigned i = 0; i < 32; ++i) {
    const float bit = globals[4 + i];
    if (bit != 0.0f && bit != 1.0f) return false;
    if (bit == 1.0f) value |= uint32_t(1) << i;
  }
  *mask = value;
  return true;
}

inline std::string opening_chat_identity(uint32_t mask, bool valid) {
  if (!valid) return "Opening: unknown";
  if (!mask) return "Opening: free";
  char message[48] = {};
  if ((mask & (mask - 1)) == 0) {
    unsigned arm = 0;
    while ((mask >> arm) != 1) ++arm;
    std::snprintf(message, sizeof(message), "Opening: arm %u", arm);
  } else {
    std::snprintf(message, sizeof(message), "Opening: mask 0x%08x",
                  static_cast<unsigned>(mask));
  }
  return message;
}
}  // namespace vector_bot
