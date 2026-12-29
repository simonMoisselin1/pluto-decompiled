#include "pseudo_unit.h"

#include <algorithm>
#include <cmath>

namespace vector_bot {
namespace {
float clipped(double x) {
  return static_cast<float>(std::max(-5.0, std::min(5.0, x)));
}
}  // namespace

bool encode_pseudo_unit(PseudoKind kind, int x, int y, int alliance,
                        PseudoUnit* out) {
  if (!out || (kind != PseudoKind::Storm && kind != PseudoKind::NukeDot) ||
      alliance < 0 || alliance > 2) return false;
  out->categorical[0] = kind == PseudoKind::Storm ? 193 : 192;
  out->categorical[1] = kind == PseudoKind::Storm ? 2 : alliance;
  out->categorical[2] = 23;
  out->categorical[3] = 0;
  out->categorical[4] = 228;
  out->categorical[5] = 0;
  for (float& value : out->continuous) value = 0;
  out->continuous[0] = clipped(double(x) / 4096);
  out->continuous[1] = clipped(double(y) / 4096);
  out->continuous[18] = 1;
  const double tau_f32 = 6.2831854820251465;
  int at = 77;
  for (int i = 0; i < 8; ++i) {
    const double divisor = 32.0 * (1 << i);
    const int position[] = {x, y};
    for (int p : position) {
      const float phase = static_cast<float>(tau_f32 * p / divisor);
      out->continuous[at++] = clipped(std::sin(double(phase)));
      out->continuous[at++] = clipped(std::cos(double(phase)));
    }
  }
  out->actor_mask = 0;
  out->target_mask = 0;
  for (float value : out->continuous) if (!std::isfinite(value)) return false;
  return true;
}

}  // namespace vector_bot
