#pragma once

#include <stdint.h>

namespace vector_bot {

enum class PseudoKind { Storm = 0, NukeDot = 1 };

struct PseudoUnit {
  int64_t categorical[6];
  float continuous[109];
  uint8_t actor_mask;
  uint8_t target_mask;
};

bool encode_pseudo_unit(PseudoKind kind, int x, int y, int alliance,
                        PseudoUnit* output);

}  // namespace vector_bot
