#include "bwapi_adapter.h"

#include "bwapi_approx_capture.h"
#include "train_capacity.h"
#include "bwapi_approx_game.h"
#include "bwapi_command_executor.h"
#include "action_tables.h"
#include "command_decode.h"
#include "cancel_action.h"
#include "untargeted.h"
#include "observation_assemble.h"
#include "request_builder.h"
#include "opening_identity.h"

#include <algorithm>
#include <limits>
#include <tuple>

namespace {
vector_bot::ControllerUnit capture_controller_unit(BWAPI::Unit unit,
                                                  bool hidden_by_gas = false) {
  const BWAPI::Position pos = unit->getPosition();
  const bool in_production = vector_bot::public_unit_in_production(unit);
  return {unit->getID(), unit->getType().getID(),
          unit->getPlayer() ? unit->getPlayer()->getID() : -1,
          pos.x, pos.y, !unit->isVisible() || in_production || hidden_by_gas, unit->isLoaded(),
          unit->isDetected(), unit->getType().isBuilding(), in_production};
}

// BWAPI::Unitset hashes pointers. Its iteration order and getID assignment can
// vary between processes. Establish a public first-sighting order, then keep
// each unit's rank across movement, morphs, fog, selection and control groups.
std::vector<BWAPI::Unit> ordered_observation_units(
    BWAPI::Game* game, vector_bot::VirtualController* controller, bool trace_minerals) {
  std::vector<BWAPI::Unit> units, skipped;
  for (BWAPI::Unit u : game->getAllUnits()) {
    if (!u || !u->exists() || !u->getPlayer() ||
        (u->getPlayer() != game->self() && !u->isVisible(game->self()))) {
      if (trace_minerals) skipped.push_back(u);
      continue;
    }
    units.push_back(u);
  }
  auto public_key = [](BWAPI::Unit u) {
    const auto p = u->getPosition();
    const auto target = u->getOrderTargetPosition();
    return std::make_tuple(u->getPlayer()->getID(), u->getType().getID(),
        p.y, p.x, u->getOrder().getID(), target.y, target.x,
        u->getHitPoints(), u->getShields(), u->getEnergy(), u->getResources(),
        u->getRemainingBuildTime(), u->getAngle(), u->getID());
  };
  controller->order_observation_units(units, public_key);
  units.insert(units.end(), skipped.begin(), skipped.end());
  return units;
}

bool is_special(int type) {
  const int special[] = {14, 33, 85, 101, 105, 192, 193, 202};
  for (int value : special) if (type == value) return true;
  return false;
}

bool selected_actor(BWAPI::Game* game, BWAPI::Unit unit, bool hidden_by_gas) {
  return unit && unit->exists() && unit->getPlayer() == game->self() &&
         !is_special(unit->getType().getID()) &&
         !vector_bot::public_unit_in_production(unit) &&
         ((unit->isVisible() && !hidden_by_gas) || unit->isLoaded());
}

bool choose_option(BWAPI::Unit actor, int type_id,
                   vector_bot::UnitOption* option) {
  const BWAPI::UnitType type(type_id);
  if (train_capacity::available(actor, type)) { *option = vector_bot::UnitOption::Train; return true; }
  if (actor->canMorph(type)) { *option = vector_bot::UnitOption::Morph; return true; }
  if (actor->canBuildAddon(type)) { *option = vector_bot::UnitOption::Addon; return true; }
  return false;
}

const vector_bot::ControllerUnit* retained_by_id(
    const vector_bot::EncodedFrame& frame, int id) {
  for (const auto& unit : frame.retained_units) if (unit.id == id) return &unit;
  return nullptr;
}

vector_bot::HistoryPosition history_position(int token) {
  if (token < 0 || token >= 16384) return {false, 0, 0};
  const auto tile = vector_bot::spatial_tile(token);
  return {true, tile.x * 32 + 16, tile.y * 32 + 16};
}
}  // namespace

namespace vector_bot {

bool encode_frame(BWAPI::Game* game, VirtualController* controller,
                  EncodedFrame* frame, std::string* error,
                  bool trace_minerals, uint32_t mask_flags,
                  const GasWorkerTracker* gas_workers, RetailTerrainCache* terrain_cache) {
  if (!game || !frame || !error || !game->self() || !controller) return false;
  RequestParts partial;
  append_null_row(&partial);
  frame->slot_ids.clear();
  frame->slot_ids.push_back(-1);
  frame->retained_units.clear();
  frame->mineral_units_seen = 0;
  frame->mineral_probes.clear();
  frame->frame_count = game->getFrameCount();
  frame->player_id = game->self()->getID();
  frame->map_width_tiles = game->mapWidth();
  frame->map_height_tiles = game->mapHeight();
  for (BWAPI::Unit unit : ordered_observation_units(game, controller, trace_minerals)) {
    MineralProbe* probe = nullptr;
    if (trace_minerals && unit && unit->getType().isMineralField()) {
      ++frame->mineral_units_seen;
      if (frame->mineral_probes.size() < 9) {
        frame->mineral_probes.emplace_back();
        probe = &frame->mineral_probes.back();
        probe->id = unit->getID();
        probe->type = unit->getType().getID();
        probe->exists = unit->exists();
        probe->owner = unit->getPlayer() ? unit->getPlayer()->getID() : -1;
        probe->visible = unit->isVisible(game->self());
        probe->detected = unit->isDetected();
        const BWAPI::Position pos = unit->getPosition();
        probe->x = pos.x;
        probe->y = pos.y;
        probe->resources = unit->getResources();
      }
    }
    if (partial.actor_mask.size() >= kMaxUnits) {
      if (probe) probe->stage = "capacity";
      break;
    }
    if (!unit || !unit->exists() || !unit->getPlayer()) {
      if (probe) probe->stage = !unit->exists() ? "nonexistent" : "no_player";
      continue;
    }
    if (unit->getPlayer() != game->self() && !unit->isVisible(game->self())) {
      if (probe) probe->stage = "not_visible";
      continue;  // Public BWAPI does not expose the native fog-retained row.
    }
    // The original scanner enumeration includes Scanner Sweep only.
    if (unit->getType() == BWAPI::UnitTypes::Special_Map_Revealer) continue;
    UnitContinuousInput input = {};
    const bool hidden_by_gas = gas_workers &&
        gas_workers->hidden(unit->getID(), frame->frame_count);
    if (!capture_public_unit(game, unit, frame->frame_count, &input, error,
                             hidden_by_gas)) {
      if (probe) { probe->stage = "capture_rejected"; probe->error = *error; }
      continue;  // Unknown type/position is excluded rather than fabricated.
    }
    if (probe) probe->capture_ok = true;
    input.selected = controller->selected().count(unit->getID()) != 0;
    // Ring membership describes sampled intent, while last_command describes
    // only an accepted engine command. They are distinct original features.
    controller->last_command(unit->getID(), &input.category.last_action,
                             &input.last_command_frame);
    for (int i = 0; i < 4; ++i) {
      input.history_actors[i] = controller->history_actor(i, unit->getID());
      input.history_targets[i] = controller->history_target(i, unit->getID());
    }
    for (int i = 0; i < 10; ++i)
      input.groups[i] = controller->group(i).count(unit->getID()) != 0;
    if (!append_unit_row(input, &partial, error)) {
      if (probe) { probe->stage = "append_rejected"; probe->error = *error; }
      continue;
    }
    // BWAPI can expose a unit in its producer before it is a legal target.
    // Keep its observation and selection slot, and restrict only target sampling.
    if (partial.target_mask.back() && !unit->isTargetable())
      partial.target_mask.back() = 0;
    if (probe) {
      probe->append_ok = true;
      probe->target_mask = partial.target_mask.back();
      probe->stage = "included";
    }
    frame->slot_ids.push_back(unit->getID());
    frame->retained_units.push_back(capture_controller_unit(unit, hidden_by_gas));
    if (frame->retained_units.back().scv_in_production) partial.actor_mask.back() = 0;
  }
  frame->landing_support = partial.landing_support = (mask_flags & 16) != 0;
  if (mask_flags & 4) {
    partial.repair_mask.assign(frame->slot_ids.size(), 0);
    partial.repair_mask[0] = 1;
  }
  if (mask_flags & 8) {
    partial.attack_mask.assign(frame->slot_ids.size(), 0);
    partial.attack_mask[0] = 1;
  }
  if (!populate_public_game(game, *controller, frame->retained_units, &frame->build_masks,
                            &partial, error, terrain_cache)) return false;
  frame->opening_condition_valid = opening_mask_from_globals(
      partial.globals, &frame->opening_mask);
  frame->repair_mask = partial.repair_mask;
  frame->attack_mask = partial.attack_mask;
  frame->attack_enabled = partial.argument_mask[215] != 0;
  return build_request(partial, frame->map_width_tiles, frame->map_height_tiles,
                       frame->build_masks, &frame->request, error);
}

bool apply_action(BWAPI::Game* game, VirtualController* controller,
                  const EncodedFrame& frame, const ActionResponse& action,
                  std::string* error, ActionApplyTrace* trace,
                  const GasWorkerTracker* gas_workers, bool* request_reselection) {
  if (request_reselection) *request_reselection = false;
  if (trace) *trace = ActionApplyTrace();
  if (!game || !controller || !error || !game->self() ||
      game->self()->getID() != frame.player_id ||
      game->getFrameCount() < frame.frame_count ||
      action.kind < 0 || action.kind >= 20) {
    if (error) *error = "invalid controller frame/player/action";
    return false;
  }
  const int kind = static_cast<int>(action.kind);
  std::vector<ControllerUnit> current;
  for (BWAPI::Unit unit : game->getAllUnits()) {
    const bool hidden_by_gas = gas_workers &&
        gas_workers->hidden(unit->getID(), game->getFrameCount());
    current.push_back(capture_controller_unit(unit, hidden_by_gas));
  }
  if (kind <= 4 || kind >= 17)
    return controller->apply_pure(action, frame.slot_ids, frame.retained_units,
                                  &current, error);

  if (action.argument < 0 || action.argument > 232 ||
      ((kind == 5 || kind == 6 || kind == 12 || kind == 15) &&
       (action.position < 0 || action.position >= 16384))) {
    *error = "invalid command argument or spatial token";
    return false;
  }
  const int arg = static_cast<int>(action.argument);
  const bool repair = kind == 16 && arg == 216;
  const bool attack = kind == 16 && arg == 215 && !frame.attack_mask.empty();
  if (repair || attack) {
    const auto& mask = repair ? frame.repair_mask : frame.attack_mask;
    const bool enabled = attack ? frame.attack_enabled :
        (mask.size() > 1 && std::find(mask.begin() + 1, mask.end(), 1) != mask.end());
    if (!enabled || action.unit < -1 || (action.unit >= 0 &&
        (static_cast<uint64_t>(action.unit) >= mask.size() - 1 ||
         !mask[static_cast<size_t>(action.unit) + 1]))) {
      *error = "response outside observed conditional target support";
      return false;
    }
  }
  if (kind <= 9 && arg != 0) {
    *error = "nonzero argument for movement or stop action";
    return false;
  }
  const BuildMask* build_mask = nullptr;
  if (kind == 5 || kind == 6 || kind == 12 || kind == 15) {
    const Point tile = spatial_tile(static_cast<int>(action.position));
    if (tile.x >= frame.map_width_tiles || tile.y >= frame.map_height_tiles) {
      *error = "policy response outside real map";
      return false;
    }
  }
  const bool land = frame.landing_support && kind == 15 && arg == 189;
  if (kind == 12 || land) {
    for (const auto& mask : frame.build_masks)
      if (mask.argument == arg) build_mask = &mask;
    if (!build_mask || !build_mask->contains(static_cast<int>(action.position))) {
      *error = "response outside observed placement support";
      return false;
    }
    if (trace) {
      trace->build_snapshot_allowed = 1;
      trace->build_legal_tokens = build_mask->count;
      trace->builder_id = build_mask->builder_id;
      trace->build_suppressed = true;  // remains set if the builder is lost
    }
  }
  const bool no_command = kind >= 10 && arg == 0;
  BWAPI::Unit target = nullptr;
  const ControllerUnit* retained_target = nullptr;
  if ((kind == 7 || kind == 16) && action.unit != -1) {
    if (action.unit < 0 || static_cast<uint64_t>(action.unit) + 1 >= frame.slot_ids.size()) {
      *error = "invalid retained unit pointer";
      return false;
    }
    const int target_id = frame.slot_ids[static_cast<size_t>(action.unit) + 1];
    retained_target = retained_by_id(frame, target_id);
    target = game->getUnit(target_id);
    if (!target || !target->exists() || !retained_target ||
        !target->getPlayer() || target->getPlayer()->getID() != retained_target->owner)
      target = nullptr;
  }
  if (trace && target) {
    trace->target_id = target->getID();
    trace->target_type = target->getType().getID();
    trace->target_resources = target->getResources();
  }
  HistoryPosition position = {false, 0, 0};
  if (kind == 5 || kind == 6 || kind == 12 || kind == 15)
    position = history_position(static_cast<int>(action.position));
  else if (retained_target && (kind == 7 || kind == 16))
    position = {true, retained_target->x, retained_target->y};
  // Do not issue a guessed command or alter the virtual group when a
  // mixed selection contains actors that cannot use this ability.
  std::vector<BWAPI::Unit> selected;
  for (const ControllerUnit& retained : frame.retained_units) {
    const int id = retained.id;
    if (!controller->selected().count(id)) continue;
    BWAPI::Unit actor = game->getUnit(id);
    const bool hidden_by_gas = gas_workers && gas_workers->hidden(id, game->getFrameCount());
    if (!retained.scv_in_production && selected_actor(game, actor, hidden_by_gas) &&
        actor->getPlayer()->getID() == retained.owner)
      selected.push_back(actor);
  }
  if (trace) trace->selected_actors = static_cast<int>(selected.size());
  const bool suppressed_target = target &&
      (is_special(target->getType().getID()) || !target->isTargetable() ||
       !target->isVisible() || (target->getPlayer() != game->self() && !target->isDetected()));
  if (kind == 14 && arg >= 175 && arg <= 187) {
    selected.erase(std::remove_if(selected.begin(), selected.end(),
        [arg](BWAPI::Unit actor) { return !can_issue_untargeted(actor, arg); }),
        selected.end());
    if (trace) {
      trace->capability_skips = trace->selected_actors - static_cast<int>(selected.size());
      trace->no_eligible_actor = selected.empty();
    }
  }
  // No history change until a retryable click reaches its first issue
  // attempt. The existing per-actor guard is the only capability pass.
  bool pending_click = retryable_click(action) && target && !suppressed_target &&
      (action.can_reselect || action.backup.kind);
  const auto record_intent = [&] {
    controller->note_game_action(kind, position, controller->selected(),
                                 retained_target ? retained_target->id : -1);
  };
  const auto within_slot = [&] { return game->getFrameCount() - frame.frame_count < 6; };
  const auto defer = [&] {
    if (!action.can_reselect || !request_reselection) return false;
    *request_reselection = true;
    return true;
  };
  const auto replace = [&] {
    if (!controller->try_reselection(action, frame.slot_ids, frame.retained_units, current))
      return false;
    if (trace) trace->fallback_applied = true;
    return true;
  };
  if (retryable_ability(action) && selected.empty() && within_slot()) {
    if (defer()) return false;
    if (replace()) return true;
  }
  if (!pending_click) record_intent();
  if (no_command || ((kind == 7 || kind == 16) && !target)) {
    if (trace) {
      trace->null_argument_noop = no_command;
      trace->null_target_noop = (kind == 7 || kind == 16) && !target;
    }
    return true;
  }
  if (suppressed_target) {
    if (trace) trace->suppressed_target = true;
    return true;
  }

  if (kind == 10 || kind == 13) {
    std::stable_sort(selected.begin(), selected.end(),
      [kind](BWAPI::Unit a, BWAPI::Unit b) {
        const int a_busy = kind == 10 ? 2 * int(a->isTraining()) +
            int(a->getTrainingQueue().size() >= 2) :
            2 * int(a->isResearching() || a->isUpgrading()) + int(a->isTraining());
        const int b_busy = kind == 10 ? 2 * int(b->isTraining()) +
            int(b->getTrainingQueue().size() >= 2) :
            2 * int(b->isResearching() || b->isUpgrading()) + int(b->isTraining());
        return a_busy < b_busy;
      });
  }
  if (kind == 14 && arg >= 175 && arg <= 187 && selected.empty()) {
    *error = "no eligible actor for untargeted order";
    return false;
  }
  bool any_accepted = false;
  bool any_rejected = false;
  std::string last_error;
  for (BWAPI::Unit actor : selected) {
    const ControllerUnit* old = retained_by_id(frame, actor->getID());
    if (!old) continue;
    if ((repair && !actor->canRepair(target)) ||
        (attack && (actor == target || target->getType().isInvincible() || !actor->canAttackUnit()))) {
      if (trace) ++trace->capability_skips;
      continue;
    }
    if ((kind == 5 && !actor->canMove()) ||
        (kind == 6 && !actor->canAttackMove()) ||
        (kind == 7 && !actor->canRightClickUnit(target)) ||
        (kind == 8 && !actor->canStop()) ||
        (kind == 9 && !actor->canHoldPosition())) {
      if (trace) ++trace->capability_skips;
      continue;
    }
    if (land && actor->getID() != build_mask->builder_id) continue;
    if (kind == 12) {
      if (arg < 42 || arg > 80) { *error = "invalid build argument"; return false; }
      if (actor->getID() != build_mask->builder_id || !actor->canBuild(BWAPI::UnitType(tables::build_types[arg - 42]))) {
        if (trace) ++trace->capability_skips;
        continue;
      }
    }
    if (kind == 13 && arg >= 92 && arg <= 124 &&
        !actor->canResearch(BWAPI::TechType(tables::research_types[arg - 92]))) {
      if (trace) ++trace->capability_skips;
      continue;
    }
    if (kind == 13 && arg >= 125 && arg <= 174 &&
        !actor->canUpgrade(BWAPI::UpgradeType(tables::upgrade_types[arg - 125]))) {
      if (trace) ++trace->capability_skips;
      continue;
    }
    CommandInput input = {};
    input.kind = kind; input.argument = arg;
    input.spatial_token = static_cast<int>(action.position);
    input.actor_id = actor->getID(); input.actor_type = old->type;
    input.actor_x = old->x; input.actor_y = old->y;
    input.target_id = target ? target->getID() : -1;
    input.map_width_tiles = frame.map_width_tiles;
    input.map_height_tiles = frame.map_height_tiles;
    input.option = UnitOption::Train;
    if (kind == 10 || kind == 11 || (kind == 13 && arg >= 81 && arg <= 91)) {
      int type_id = -1;
      if (kind == 10 || kind == 11) {
        if (arg < 1 || arg > 41) { *error = "invalid train argument"; return false; }
        type_id = tables::train_types[arg - 1];
      } else type_id = tables::addon_morph_types[arg - 81];
      if (!choose_option(actor, type_id, &input.option)) {
        if (trace) ++trace->capability_skips;
        continue;
      }
    }
    if (kind == 12) input.geysers = observed_geysers(game);
    CommandSpec command;
    std::string local_error;
    if (!decode_command(input, &command, &local_error)) {
      *error = local_error;
      return false;
    }
    if (kind == 12 || land) {
      if (trace) {
        trace->build_tile_x = command.x;
        trace->build_tile_y = command.y;
      }
      if (land) {
        // A unit can enter the footprint while inference is in flight.
        const auto size = actor->getType().tileSize();
        if (!visible_rectangle(command.x, command.y, size.x, size.y, game->mapWidth(), game->mapHeight(),
                               [&](int x, int y) { return game->isVisible(x, y); }) ||
            !actor->canLand(BWAPI::TilePosition(command.x, command.y))) return true;
      } else if (!legal_build_at_issue(game, actor, arg, command, input.spatial_token)) return true;
      if (trace) trace->build_suppressed = false;
    }
    if (command.verb == CommandVerb::Cancel) {
      const CancelKind cancel = public_cancel_kind(actor);
      if (cancel == CancelKind::Unavailable) {
        if (trace) ++trace->capability_skips;
        continue;
      }
      if (cancel == CancelKind::NoCommand) continue;
    }
    // Recheck the chosen target and source now: the retained request can be
    // older, and another selected caster may have enabled the shared mask.
    if ((command.verb == CommandVerb::TargetOrder && command.tech_type >= 0 &&
         !actor->canUseTech(BWAPI::TechType(command.tech_type), target)) ||
        (command.verb == CommandVerb::PositionOrder && command.tech_type >= 0 &&
         !actor->canUseTech(BWAPI::TechType(command.tech_type),
                            BWAPI::Position(command.x, command.y))) ||
        (command.verb == CommandVerb::NuclearStrike &&
         !actor->canUseTech(BWAPI::TechTypes::Nuclear_Strike,
                            BWAPI::Position(command.x, command.y))) ||
        (command.verb == CommandVerb::Patrol && !actor->canPatrol())) {
      if (trace) ++trace->capability_skips;
      continue;
    }
    if (pending_click) {
      record_intent();
      pending_click = false;  // No retry after any attempt, even a refusal.
    }
    if (trace) ++trace->command_attempts;
    if (!issue_bwapi_command(game, actor, target, command, &local_error)) {
      if (trace) {
        ++trace->command_rejected;
        trace->bwapi_error_id = local_error == "BWAPI rejected command"
            ? game->getLastError().getID() : -1;
        trace->rejected_actor_id = actor->getID();
        trace->rejected_actor_type = actor->getType().getID();
        trace->rejected_actor_order = actor->getOrder().getID();
      }
      any_rejected = true;
      last_error = local_error;
    } else {
      any_accepted = true;
      controller->note_command_accepted(actor->getID(), kind, frame.frame_count);
      if (trace) ++trace->command_accepted;
    }
    if (kind == 10 || kind == 12 || kind == 13 || land) break;
  }
  if (pending_click) {
    // Every actor was skipped. Re-entering with a reply checks the live
    // primary first, so a newly eligible actor still gets the original order.
    if (trace) trace->no_eligible_actor = true;
    if (within_slot()) {
      if (defer()) return false;
      if (replace()) return true;
    }
    record_intent();
  }
  if (any_rejected && !any_accepted) {
    *error = "all attempted BWAPI commands rejected: " + last_error;
    return false;
  }
  return true;
}

}  // namespace vector_bot
