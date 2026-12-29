#pragma once

#include "unit_category.h"

namespace vector_bot {

// Explicit raw fields used by the recovered 109-value unit packer. This is an
// intermediate representation; BWAPI getters are not assumed to have parity.
struct UnitContinuousInput {
  UnitCategoryInput category;
  int uid, frame, last_command_frame;
  int x, y;
  int hp_raw, shields_raw, energy_raw, max_energy_raw;
  int max_hp_raw, max_shields;
  bool has_energy;
  int stat_ground_cooldown, stat_air_cooldown;
  int weapon_ground_cooldown, weapon_air_cooldown;
  int spell_cooldown, velocity_x_raw, velocity_y_raw;
  int heading_raw, weapon_heading_raw;
  bool flying, completed;
  int remaining_build_time, active_build_time, stat_build_time;
  int queue_valid_count, research_total, upgrade_total, research_remaining;
  bool burrowed, cloaked;
  int armor_level, weapon_level, shield_level, range_level;
  bool selected, groups[10], history_actors[4], history_targets[4];
  bool resource;
  int resource_amount;
  int timers[7];  // stim, ensnare, lockdown, stasis, maelstrom, plague, irradiate.
  int defensive_matrix_hp_raw;
  bool blind;
  int parasite_flags, carrying_flags;
  int interceptor_count, scarab_count, mine_count, acid_spore_count;
  int space_provided, loaded_space;
  bool speed_upgrade, unpowered, under_storm, under_dark_swarm;
  bool under_disruption_web, hallucination;
};

bool encode_unit_continuous(const UnitContinuousInput& input, float output[109]);

}  // namespace vector_bot
