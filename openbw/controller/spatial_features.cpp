#include "spatial_features.h"

#include <algorithm>
#include <cstring>

namespace vector_bot {
namespace {
int trunc_div(int a, int b) { return a / b; }  // Native signed C++ division.
int floor_div(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }
int cell(int x, int y) { return y * 128 + x; }
bool bool_vector(const std::vector<uint8_t>& values) {
  for (uint8_t value : values) if (value > 1) return false;
  return true;
}
bool optional_bool_vector(const std::vector<int8_t>& values) {
  for (int8_t value : values) if (value < -1 || value > 1) return false;
  return true;
}
}  // namespace

bool encode_spatial(const SpatialInput& in, SpatialOutput* out) {
  if (!out || in.width < 1 || in.width > 128 || in.height < 1 ||
      in.height > 128) return false;
  const size_t count = size_t(in.width) * in.height;
  if (in.terrain_flags.size() != count || in.visible.size() != count ||
      in.explored.size() != count || in.occupied.size() != count ||
      in.creep.size() != count || !bool_vector(in.visible) ||
      !bool_vector(in.explored) || !optional_bool_vector(in.occupied) ||
      !optional_bool_vector(in.creep)) return false;
  std::memset(out, 0, sizeof(*out));
  for (int y = 0; y < in.height; ++y) {
    for (int x = 0; x < in.width; ++x) {
      const size_t source = size_t(y) * in.width + x;
      const int flag = in.terrain_flags[source];
      if (flag < 0) return false;
      if (in.visible[source] && (in.occupied[source] < 0 || in.creep[source] < 0))
        return false;
      uint16_t bit = 0;
      if (flag & 1) bit |= 1;
      if (!(flag & 0x80)) bit |= 2;
      if (flag & 0x200) bit |= 4;
      if (flag & 0x400) bit |= 8;
      if (flag & 0x100) bit |= 0x4000;
      if (flag & 0x10) bit |= 0x8000;
      if (in.visible[source] && in.occupied[source] == 1) bit |= 0x10;
      if (in.visible[source] && in.creep[source] == 1) bit |= 0x20;
      if (in.explored[source]) bit |= 0x40;
      if (in.visible[source]) bit |= 0x80;
      out->bits[cell(x, y)] = bit;
      if (flag & 0x2000) out->static_map[cell(x, y)] |= 2;
    }
  }
  for (const StaticNeutral& neutral : in.static_neutrals) {
    const uint8_t value = neutral.type == 176 || neutral.type == 177 ||
                          neutral.type == 178 || neutral.type == 188 ? 1 :
                          (neutral.owner == 11 && neutral.building ? 4 : 0);
    if (!value) continue;
    if (neutral.footprint_width <= 0 || neutral.footprint_height <= 0) return false;
    const int left = neutral.x - neutral.footprint_width / 2;
    const int top = neutral.y - neutral.footprint_height / 2;
    const int tx = trunc_div(left, 32), ty = trunc_div(top, 32);
    const int right = std::min(in.width, tx + trunc_div(neutral.footprint_width, 32));
    const int bottom = std::min(in.height, ty + trunc_div(neutral.footprint_height, 32));
    for (int y = std::max(0, ty); y < std::max(0, bottom); ++y)
      for (int x = std::max(0, tx); x < std::max(0, right); ++x)
        out->static_map[cell(x, y)] |= value;
  }
  for (int slot = 0; slot < 4; ++slot) {
    const HistoryPosition& pos = in.history[slot];
    if (!pos.present) continue;
    if (pos.x >= 0 && pos.y >= 0 && pos.x / 32 < in.width &&
        pos.y / 32 < in.height)
      out->bits[cell(pos.x / 32, pos.y / 32)] |= uint16_t(0x100 << slot);
  }
  for (const SpatialBullet& bullet : in.bullets) {
    const int tx = trunc_div(bullet.x, 32), ty = trunc_div(bullet.y, 32);
    if (bullet.x > -32 && bullet.y > -32 && tx < in.width && ty < in.height)
      out->bits[cell(tx, ty)] |= 0x2000;
    if (!bullet.storm) continue;
    const int left = std::max(0, floor_div(bullet.x - 48, 32));
    const int top = std::max(0, floor_div(bullet.y - 48, 32));
    const int right = std::min(in.width - 1, trunc_div(bullet.x + 48, 32));
    const int bottom = std::min(in.height - 1, trunc_div(bullet.y + 48, 32));
    for (int y = top; y <= bottom; ++y)
      for (int x = left; x <= right; ++x)
        out->bits[cell(x, y)] |= 0x1000;
  }
  return true;
}

}  // namespace vector_bot
