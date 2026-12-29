#pragma once

#include <stdint.h>
#include "build_support.h"
#include <string>
#include <vector>

namespace vector_bot {

struct RequestParts {
  std::vector<int64_t> categorical;  // N * 6, including null row 0.
  std::vector<float> continuous;     // N * 109.
  std::vector<uint8_t> actor_mask;   // N.
  std::vector<uint8_t> target_mask;  // N.
  std::vector<uint8_t> repair_mask;  // N for TPM2, empty for TPM1/legacy.
  std::vector<uint8_t> attack_mask;  // N for TPM3, empty for older helpers.
  bool landing_support = false;  // TPM4 adds a placement row for Land.
  std::vector<uint8_t> action_mask;  // 20.
  std::vector<uint8_t> argument_mask;// 233.
  std::vector<float> globals;        // 292.
  std::vector<uint16_t> map_bits;    // 128 * 128.
  std::vector<uint8_t> map_static;   // 128 * 128.
  std::vector<int64_t> history;      // 4.
};

// Writes an unforced Pluto v2 pipe request with explicit little-endian
// encoding. It checks structural bounds, but not whether the fields faithfully
// describe the current BWAPI game. That is the live adapter's responsibility.
bool build_request(const RequestParts& parts, int width, int height, const std::vector<BuildMask>& masks,
                   std::vector<unsigned char>* wire,
                   std::string* error);

}  // namespace vector_bot
