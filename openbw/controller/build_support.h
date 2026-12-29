#pragma once

#include <BWAPI.h>
#include <array>
#include <cstdint>
#include <vector>
#include "command_decode.h"
#include "virtual_controller.h"

namespace vector_bot {

struct SpatialInput;

struct BuildMask {
  int argument = 0;
  int builder_id = -1;
  int count = 0;
  std::array<uint8_t, 2048> tokens{};
  bool contains(int token) const {
    return token >= 0 && token < 16384 && (tokens[token / 8] & (1u << (token % 8)));
  }
};

template<class Visible>
bool visible_rectangle(int left, int top, int w, int h, int width, int height, Visible visible) {
  const int right = left + w, bottom = top + h;
  if (left < 0 || top < 0 || right > width || bottom > height) return false;
  for (int y = top; y < bottom; ++y)
    for (int x = left; x < right; ++x)
      if (!visible(x, y)) return false;
  return true;
}

// Use the command decoder for the policy token -> top-left conversion.
// Only test a site against the engine when the whole building is visible.
template<class Visible, class CanLand>
BuildMask landing_positions(int width, int height, int w, int h, int id,
                            Visible visible, CanLand can_land) {
  BuildMask row;
  row.argument = 189;
  row.builder_id = id;
  CommandInput input{};
  input.kind = 15;
  input.argument = row.argument;
  input.map_width_tiles = width;
  input.map_height_tiles = height;
  std::string error;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      if (!visible(x, y)) continue;
      const int token = input.spatial_token = spatial_token(x, y);
      CommandSpec cmd;
      if (!decode_command(input, &cmd, &error) ||
          !visible_rectangle(cmd.x, cmd.y, w, h, width, height, visible) ||
          !can_land(cmd.x, cmd.y)) continue;
      row.tokens[token / 8] |= 1u << (token % 8);
      ++row.count;
    }
  }
  return row;
}

std::vector<Point> observed_geysers(BWAPI::Game* game);
void restrict_build_positions(BWAPI::Game* game, const VirtualController& controller,
    const std::vector<ControllerUnit>& retained, const SpatialInput& spatial,
    std::vector<uint8_t>* actions, std::vector<uint8_t>* arguments,
    std::vector<BuildMask>* masks);

bool legal_build_at_issue(BWAPI::Game* game, BWAPI::Unit builder, int argument,
                          const CommandSpec& command, int token);
}
