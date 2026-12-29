#pragma once

#include <stdint.h>
#include <vector>

namespace vector_bot {

struct StaticNeutral {
  int type, owner, x, y, footprint_width, footprint_height;
  bool building;
};

struct SpatialBullet { int x, y; bool storm; };
struct HistoryPosition { bool present; int x, y; };

struct SpatialInput {
  int width, height;
  std::vector<int> terrain_flags;   // Width*height, row major.
  std::vector<uint8_t> visible, explored;
  std::vector<int8_t> occupied, creep;  // -1 means unknown under fog.
  std::vector<StaticNeutral> static_neutrals;
  std::vector<SpatialBullet> bullets;
  HistoryPosition history[4];
};

struct SpatialOutput {
  uint16_t bits[128 * 128];
  uint8_t static_map[128 * 128];
};

bool encode_spatial(const SpatialInput& input, SpatialOutput* output);

}  // namespace vector_bot
