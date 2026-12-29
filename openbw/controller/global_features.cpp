#include "global_features.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace vector_bot {
namespace {
float clipped(double value) {
  return static_cast<float>(std::max(-5.0, std::min(5.0, value)));
}
template <size_t N>
bool valid_mask(const uint8_t (&mask)[N]) {
  for (uint8_t value : mask) if (value > 1) return false;
  return true;
}
}  // namespace

bool encode_globals(const GlobalInput& in, float out[292]) {
  if (!out || in.minerals < 0 || in.gas < 0 ||
      in.opponent_race < -1 || in.opponent_race > 2 ||
      !valid_mask(in.build_order) || !valid_mask(in.action_mask) ||
      !valid_mask(in.argument_mask)) return false;
  int64_t used = 0, available = 0;
  for (int i = 0; i < 3; ++i) {
    if (in.supply_used_raw[i] < 0 || in.supply_available_raw[i] < 0 ||
        in.supply_max_raw[i] < 0) return false;
    used += in.supply_used_raw[i];
    available += std::min(in.supply_available_raw[i], in.supply_max_raw[i]);
  }
  for (int i = 0; i < 292; ++i) out[i] = 0;
  const double divisor = 5.2983174324035645;
  out[0] = clipped(std::log1p(double(static_cast<float>(in.minerals))) / divisor);
  out[1] = clipped(std::log1p(double(static_cast<float>(in.gas))) / divisor);
  out[2] = clipped(double((used + 1) / 2) / 200);
  out[3] = clipped(double(available / 2) / 200);
  for (int i = 0; i < 32; ++i) out[4 + i] = in.build_order[i];
  for (int i = 0; i < 20; ++i) out[36 + i] = in.action_mask[i];
  for (int i = 0; i < 233; ++i) out[56 + i] = in.argument_mask[i];
  if (in.opponent_race >= 0) out[289 + in.opponent_race] = 1;
  return true;
}

}  // namespace vector_bot
