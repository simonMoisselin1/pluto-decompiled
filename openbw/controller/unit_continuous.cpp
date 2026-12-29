#include "unit_continuous.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>

namespace vector_bot {
namespace {
bool contains(int value, const int* list, size_t count) {
  for (size_t i = 0; i < count; ++i) if (list[i] == value) return true;
  return false;
}
bool last_matches(int action, int order) {
  switch (action) {
    case 5: return order == 6;
    case 6: return order == 14;
    case 8: return order == 1;
    case 9: return order == 107;
    case 7:
      return (order <= 14 && ((0x4d00u >> order) & 1u)) ||
             (order >= 9 && order < 35 &&
              !((0xfdfffff6u >> (order - 9)) & 1u)) ||
             (order >= 81 && order <= 87) || order == 90;
    default: return false;
  }
}
float clipped(double value) {
  return static_cast<float>(std::max(-5.0, std::min(5.0, value)));
}
}  // namespace

bool encode_unit_continuous(const UnitContinuousInput& in, float out[109]) {
  if (!out || in.frame < 0 || in.last_command_frame > in.frame ||
      in.x < 0 || in.y < 0) return false;
  UnitCategoryOutput category = {};
  if (!encode_unit_category(in.category, &category)) return false;
  for (int i = 0; i < 109; ++i) out[i] = 0;
  const bool own = in.category.owner == in.category.self_owner;
  const bool concealed = !own && !in.category.detected;
  const int alliance = static_cast<int>(category.categorical[1]);
  const int order = static_cast<int>(category.categorical[2]);
  const int typ = in.category.unit_type;
  out[0] = clipped(double(in.x) / 4096);
  out[1] = clipped(double(in.y) / 4096);
  const double max_hp = double(in.max_hp_raw) / 256;
  out[2] = concealed ? 1.0f : clipped(max_hp > 0 ? std::ceil(double(in.hp_raw) / 256) / max_hp : 0);
  if (in.max_shields > 0)
    out[3] = concealed ? 1.0f : clipped(std::ceil(double(in.shields_raw) / 256) / in.max_shields);
  if (own && in.has_energy && in.max_energy_raw > 0)
    out[4] = clipped(double(in.energy_raw >> 8) / (double(in.max_energy_raw) / 256));
  const int cooldown = std::max(in.stat_ground_cooldown, in.stat_air_cooldown);
  if (cooldown > 0)
    out[5] = clipped(std::min(2.0, double(std::max(in.weapon_ground_cooldown,
                                                in.weapon_air_cooldown)) /
                                      std::max(5, cooldown)));
  out[6] = clipped(double(in.spell_cooldown) / 45);
  out[7] = clipped(double(in.velocity_x_raw) / 1024);
  out[8] = clipped(double(in.velocity_y_raw) / 1024);
  const double heading_step = 0.02454369328916073;
  const float phase = static_cast<float>((in.heading_raw & 255) * heading_step);
  const float weapon_phase = static_cast<float>((in.weapon_heading_raw & 255) * heading_step);
  out[9] = clipped(std::sin(double(phase)));
  out[10] = clipped(std::cos(double(phase)));
  out[11] = clipped(std::sin(double(weapon_phase)));
  out[12] = clipped(std::cos(double(weapon_phase)));
  out[13] = in.flying;
  const int attacking[] = {8, 9, 10, 11, 12, 14};
  const int idle[] = {1, 2, 3, 4, 23, 156, 175};
  out[14] = contains(order, attacking, sizeof(attacking) / sizeof(attacking[0]));
  out[15] = order == 6 || order == 49;
  out[16] = !concealed && contains(order, idle, sizeof(idle) / sizeof(idle[0]));
  out[17] = order == 107;
  out[18] = 1;
  if (own && in.category.last_action >= 0) {
    if (in.last_command_frame < 0) return false;
    out[18] = clipped(std::min(1.0, double(in.frame - in.last_command_frame) / 240));
    out[19] = last_matches(in.category.last_action, order);
  }
  if (own) {
    const bool active = in.category.active_train_type < 228;
    out[20] = active || in.category.has_current_build_unit;
    const int remaining = in.remaining_build_time;
    if (remaining > 0 && remaining < 65535) {
      if (active && in.active_build_time > 0)
        out[21] = clipped(1.0 - double(remaining) / in.active_build_time);
      else if (!active && in.category.has_current_build_unit)
        out[21] = clipped(1.0 - remaining);
      else if (!in.completed && in.stat_build_time > 0)
        out[21] = clipped(1.0 - double(remaining) / in.stat_build_time);
    }
    out[23] = in.queue_valid_count >= 2;
    if (in.category.building && (order == 75 || order == 76)) {
      const int sentinel = order == 75 ? 44 : 61;
      const int value = order == 75 ? in.category.research_type : in.category.upgrade_type;
      const int total = order == 75 ? in.research_total : in.upgrade_total;
      if (value != sentinel && total > 0)
        out[24] = clipped(1.0 - double(in.research_remaining) / total);
    }
  } else if (!concealed) out[20] = in.category.has_current_build_unit;
  out[22] = in.completed;
  out[25] = in.category.sprite_hidden;
  out[26] = in.burrowed;
  out[27] = in.cloaked;
  out[28] = in.category.detected;
  out[29] = in.category.in_transport;
  out[30] = in.selected;
  for (int i = 0; i < 10; ++i) out[31 + i] = in.groups[i];
  out[41] = clipped(double(in.armor_level) / 2);
  out[42] = clipped(double(in.weapon_level) / 2);
  if (in.max_shields > 0) out[43] = clipped(double(in.shield_level) / 2);
  for (int i = 0; i < 4; ++i) {
    out[44 + i] = in.history_actors[i];
    out[48 + i] = in.history_targets[i];
  }
  if (alliance != 1 && in.resource)
    out[52] = clipped(std::log1p(double(in.resource_amount)) / 5.2983174324035645);
  if (!concealed) {
    for (int i = 0; i < 7; ++i) out[53 + i] = in.timers[i] != 0;
    out[60] = in.defensive_matrix_hp_raw != 0;
    out[62] = in.blind;
    out[63] = in.parasite_flags != 0;
    out[66] = (in.carrying_flags & 1) != 0;
    out[67] = (in.carrying_flags & 2) != 0;
    if (typ == 72 || typ == 82) out[68] = clipped(double(in.interceptor_count) / 8);
    if (typ == 81 || typ == 83) out[69] = clipped(double(in.scarab_count) / 10);
    if (typ == 2 || typ == 19) out[70] = clipped(double(in.mine_count) / 3);
    if (in.acid_spore_count)
      out[75] = clipped(double(in.acid_spore_count - 1) / 16 + .5);
  }
  if (own && in.space_provided > 0)
    out[71] = clipped(double(in.loaded_space) / in.space_provided);
  out[64] = in.speed_upgrade;
  const int ranged[] = {0, 38, 66, 3, 4};
  out[65] = contains(typ, ranged, sizeof(ranged) / sizeof(ranged[0])) && in.range_level != 0;
  out[72] = in.unpowered;
  out[61] = in.under_storm;
  out[73] = in.under_dark_swarm;
  out[74] = in.under_disruption_web;
  if (own) out[76] = in.hallucination;
  const double tau_f32 = 6.2831854820251465;
  int at = 77;
  for (int i = 0; i < 8; ++i) {
    const double divisor = 32.0 * (1 << i);
    for (int position : {in.x, in.y}) {
      const float angle = static_cast<float>(tau_f32 * position / divisor);
      out[at++] = clipped(std::sin(double(angle)));
      out[at++] = clipped(std::cos(double(angle)));
    }
  }
  for (int i = 0; i < 109; ++i) if (!std::isfinite(out[i])) return false;
  return true;
}

}  // namespace vector_bot
