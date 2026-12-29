#pragma once

#include <stdint.h>

namespace vector_bot {

struct GlobalInput {
  int minerals, gas;
  int supply_used_raw[3], supply_available_raw[3], supply_max_raw[3];
  uint8_t build_order[32], action_mask[20], argument_mask[233];
  int opponent_race;  // -1 unknown; 0 Zerg, 1 Terran, 2 Protoss.
};

bool encode_globals(const GlobalInput& input, float output[292]);

}  // namespace vector_bot
