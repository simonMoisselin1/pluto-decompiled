#include "bwapi_approx_capture.h"
#include "bwapi_owner_normalize.h"

#include <algorithm>
#include <cmath>

namespace vector_bot {
bool public_unit_in_production(BWAPI::Unit unit) {
  if (!unit || !unit->exists() || unit->isCompleted() ||
      unit->getType().isBuilding() || unit->isLoaded()) return false;
  if (unit->getType() == BWAPI::UnitTypes::Terran_SCV) return true;
  BWAPI::Unit producer = unit->getBuildUnit();
  return producer && producer->exists() && producer->isCompleted() &&
         producer->getType().isBuilding() &&
         producer->getPlayer() == unit->getPlayer() &&
         producer->getBuildUnit() == unit;
}

BWAPI::Unit public_current_build_unit(BWAPI::Unit unit) {
  // BWAPI also returns the builder of an unfinished structure, the producer
  // of a trainee and the structure paired with a constructing SCV. Those
  // reverse/worker links are not CUnit.current_build_unit.
  if (!unit || !unit->isCompleted() || unit->getType().isWorker()) return nullptr;
  return unit->getBuildUnit();
}

bool capture_public_unit(BWAPI::Game* game, BWAPI::Unit unit, int frame,
                         UnitContinuousInput* output, std::string* error,
                         bool hidden_by_gas) {
  if (!game || !game->self() || !unit || !unit->exists() || !unit->getPlayer() ||
      !output || !error) return false;
  const BWAPI::UnitType type = unit->getType();
  const BWAPI::Position pos = unit->getPosition();
  if (pos.x < 0 || pos.y < 0 || type.getID() < 0 || type.getID() >= 228) {
    *error = "public unit has no valid Pluto type/position";
    return false;
  }
  UnitContinuousInput in = {};
  in.category.unit_type = type.getID();
  in.category.owner = observation_owner(unit->getPlayer()->getID(),
                                        unit->getPlayer()->isNeutral());
  in.category.self_owner = game->self()->getID();
  const int order = unit->getOrder().getID();
  in.category.order = order >= 0 && order < 189 ? order : 23;
  in.category.last_action = -1;  // Credited prior commands need receipt history.
  in.category.active_train_type = 228;
  for (BWAPI::UnitType queued : unit->getTrainingQueue()) {
    if (queued.getID() >= 0 && queued.getID() < 228) {
      if (in.category.active_train_type == 228)
        in.category.active_train_type = queued.getID();
      ++in.queue_valid_count;
    }
  }
  BWAPI::Unit build_unit = public_current_build_unit(unit);
  in.category.has_current_build_unit = build_unit && build_unit->exists();
  in.category.current_build_type = in.category.has_current_build_unit ?
      build_unit->getType().getID() : 228;
  if (in.category.current_build_type < 0 || in.category.current_build_type >= 228) {
    in.category.has_current_build_unit = false;
    in.category.current_build_type = 228;
  }
  in.category.research_type = unit->isResearching() ? unit->getTech().getID() : 44;
  in.category.upgrade_type = unit->isUpgrading() ? unit->getUpgrade().getID() : 61;
  if (in.category.research_type < 0 || in.category.research_type >= 44)
    in.category.research_type = 44;
  if (in.category.upgrade_type < 0 || in.category.upgrade_type >= 61)
    in.category.upgrade_type = 61;
  in.category.detected = unit->isDetected();
  in.category.building = type.isBuilding();
  in.category.sprite_hidden = !unit->isVisible(game->self()) ||
                              public_unit_in_production(unit) || hidden_by_gas;
  in.category.in_transport = unit->isLoaded();
  // Original Pluto scanner descriptors normalize these flags independently
  // of the engine sprite. BWAPI identifies the scanner by its unit type.
  if (type.getID() == BWAPI::UnitTypes::Enum::Spell_Scanner_Sweep) {
    in.category.sprite_hidden = false;
    in.category.in_transport = false;
    in.category.detected = true;
  }
  in.uid = unit->getID();
  in.frame = frame;
  in.last_command_frame = -1;
  in.x = pos.x; in.y = pos.y;
  // BWAPI reports rounded integer health/energy; raw 1/256 fractions are not
  // public. Multiplication by 256 preserves the visible integer value only.
  in.hp_raw = std::max(0, unit->getHitPoints()) * 256;
  in.shields_raw = std::max(0, unit->getShields()) * 256;
  in.energy_raw = std::max(0, unit->getEnergy()) * 256;
  in.max_hp_raw = type.maxHitPoints() * 256;
  in.max_shields = type.maxShields();
  in.max_energy_raw = unit->getPlayer()->maxEnergy(type) * 256;
  in.has_energy = type.maxEnergy() > 0;
  in.stat_ground_cooldown = type.groundWeapon().damageCooldown();
  in.stat_air_cooldown = type.airWeapon().damageCooldown();
  in.weapon_ground_cooldown = unit->getGroundWeaponCooldown();
  in.weapon_air_cooldown = unit->getAirWeaponCooldown();
  in.spell_cooldown = unit->getSpellCooldown();
  // BWAPI exposes pixels/frame and radians, not the CUnit fixed-point fields.
  in.velocity_x_raw = static_cast<int>(std::lround(unit->getVelocityX() * 256));
  in.velocity_y_raw = static_cast<int>(std::lround(unit->getVelocityY() * 256));
  // BWAPI subtracts 64 from CUnit's north-origin direction before returning
  // east-origin radians. Undo that rotation before the Pluto feature packer.
  in.heading_raw = (64 + static_cast<int>(std::lround(unit->getAngle() * 256 /
                                                   6.283185307179586))) & 255;
  in.weapon_heading_raw = in.heading_raw;  // No public weapon-subunit facing.
  in.flying = unit->isFlying();
  in.completed = unit->isCompleted();
  // Pluto encodes each unit's own build timer. BWAPI's train timer belongs to its child.
  in.remaining_build_time = unit->getRemainingBuildTime();
  in.active_build_time = in.category.active_train_type < 228 ?
      BWAPI::UnitType(in.category.active_train_type).buildTime() : 0;
  in.stat_build_time = type.buildTime();
  in.research_total = unit->isResearching() ? unit->getTech().researchTime() : 0;
  in.upgrade_total = unit->isUpgrading() ? unit->getUpgrade().upgradeTime(
      unit->getPlayer()->getUpgradeLevel(unit->getUpgrade()) + 1) : 0;
  in.research_remaining = std::max(unit->getRemainingResearchTime(),
                                   unit->getRemainingUpgradeTime());
  in.burrowed = unit->isBurrowed();
  in.cloaked = unit->isCloaked();
  // Upgrades belong to the observed unit's player, including enemy units.
  const BWAPI::Player owner = unit->getPlayer();
  in.armor_level = owner->getUpgradeLevel(type.armorUpgrade());
  // The recovered policy uses ground damage only, never an air-only fallback.
  in.weapon_level = owner->getUpgradeLevel(type.groundWeapon().upgradeType());
  in.shield_level = type.maxShields() > 0 ?
      owner->getUpgradeLevel(BWAPI::UpgradeTypes::Protoss_Plasma_Shields) : 0;
  in.range_level = 0;
  switch (type.getID()) {
    case BWAPI::UnitTypes::Enum::Terran_Marine:
      in.range_level = owner->getUpgradeLevel(BWAPI::UpgradeTypes::U_238_Shells); break;
    case BWAPI::UnitTypes::Enum::Zerg_Hydralisk:
      in.range_level = owner->getUpgradeLevel(BWAPI::UpgradeTypes::Grooved_Spines); break;
    case BWAPI::UnitTypes::Enum::Protoss_Dragoon:
      in.range_level = owner->getUpgradeLevel(BWAPI::UpgradeTypes::Singularity_Charge); break;
    case BWAPI::UnitTypes::Enum::Terran_Goliath:
    case BWAPI::UnitTypes::Enum::Terran_Goliath_Turret:
      in.range_level = owner->getUpgradeLevel(BWAPI::UpgradeTypes::Charon_Boosters); break;
  }
  in.resource = unit->getResources() > 0;
  in.resource_amount = std::max(0, unit->getResources());
  in.timers[0] = unit->getStimTimer();
  in.timers[1] = unit->getEnsnareTimer();
  in.timers[2] = unit->getLockdownTimer();
  in.timers[3] = unit->getStasisTimer();
  in.timers[4] = unit->getMaelstromTimer();
  in.timers[5] = unit->getPlagueTimer();
  in.timers[6] = unit->getIrradiateTimer();
  in.defensive_matrix_hp_raw = unit->getDefenseMatrixPoints() * 256;
  in.blind = unit->isBlind();
  in.parasite_flags = unit->isParasited();
  // Match the CUnit cargo bits used by Pluto and native OpenBW collection.
  in.carrying_flags = int(unit->isCarryingGas()) |
                      (int(unit->isCarryingMinerals()) << 1);
  in.interceptor_count = unit->getInterceptorCount();
  in.scarab_count = unit->getScarabCount();
  in.mine_count = unit->getSpiderMineCount();
  in.acid_spore_count = unit->getAcidSporeCount();
  in.space_provided = type.spaceProvided();
  in.loaded_space = std::max(0, in.space_provided - unit->getSpaceRemaining());
  in.speed_upgrade = false;
  in.unpowered = !unit->isPowered();
  in.under_storm = unit->isUnderStorm();
  in.under_dark_swarm = unit->isUnderDarkSwarm();
  in.under_disruption_web = unit->isUnderDisruptionWeb();
  in.hallucination = unit->isHallucination();
  *output = in;
  return true;
}
}  // namespace vector_bot
