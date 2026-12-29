#include "virtual_controller.h"

#include <algorithm>
#include <map>
#include <tuple>
#include <utility>

namespace vector_bot {
namespace {
bool special_type(int type) {
  const int values[] = {14, 33, 85, 101, 105, 192, 193, 202};
  for (int value : values) if (type == value) return true;
  return false;
}
bool same_type_only(int type) {
  const int values[] = {13, 35, 36, 59, 73, 97};
  for (int value : values) if (type == value) return true;
  return false;
}
const ControllerUnit* find_id(const std::vector<ControllerUnit>& units, int id) {
  for (const ControllerUnit& unit : units) if (unit.id == id) return &unit;
  return NULL;
}
struct Candidate { long long distance; size_t index; int id; };
bool compare_candidate(const Candidate& a, const Candidate& b) {
  return std::tie(a.distance, a.index, a.id) < std::tie(b.distance, b.index, b.id);
}
}  // namespace

VirtualController::VirtualController(int self_owner) : self_owner_(self_owner) {
  for (int i = 0; i < 4; ++i) {
    history_kinds_[i] = 0;
    history_positions_[i] = {false, 0, 0};
    history_targets_[i] = -1;
  }
}

void VirtualController::note_game_action(int kind,
                                          const HistoryPosition& position,
                                          const std::set<int>& actors, int target_id) {
  shift_history(kind, position, actors, target_id);
}

void VirtualController::note_command_accepted(int unit_id, int kind, int frame) {
  if (unit_id >= 0 && kind >= 5 && kind <= 16 && frame >= 0)
    last_commands_[unit_id] = {kind, frame};
}

bool VirtualController::last_command(int unit_id, int* kind, int* frame) const {
  const auto it = last_commands_.find(unit_id);
  if (it == last_commands_.end() || !kind || !frame) return false;
  *kind = it->second.first;
  *frame = it->second.second;
  return true;
}

bool VirtualController::history_actor(int index, int unit_id) const {
  return index >= 0 && index < 4 && history_actors_[index].count(unit_id) != 0;
}

bool VirtualController::history_target(int index, int unit_id) const {
  return index >= 0 && index < 4 && unit_id >= 0 && history_targets_[index] == unit_id;
}

bool VirtualController::actor_allowed(const ControllerUnit& unit) const {
  return unit.owner == self_owner_ && !unit.scv_in_production && !special_type(unit.type) &&
         (!unit.sprite_hidden || unit.in_transport);
}

void VirtualController::shift_history(int kind, const HistoryPosition& position,
                                      const std::set<int>& actors, int target_id) {
  for (int i = 3; i > 0; --i) {
    history_kinds_[i] = history_kinds_[i - 1];
    history_positions_[i] = history_positions_[i - 1];
    history_actors_[i] = history_actors_[i - 1];
    history_targets_[i] = history_targets_[i - 1];
  }
  history_kinds_[0] = kind;
  history_positions_[0] = position;
  history_actors_[0] = actors;
  history_targets_[0] = target_id;
}

bool VirtualController::try_reselection(const ActionResponse& primary,
                                        const std::vector<int>& slot_ids,
                                        const std::vector<ControllerUnit>& retained,
                                        const std::vector<ControllerUnit>& current) {
  const auto& alt = primary.backup;
  if ((!retryable_ability(primary) && !retryable_click(primary)) ||
      !((alt.kind >= 1 && alt.kind <= 4 && alt.slot > 0 && alt.slot < slot_ids.size()) ||
        (alt.kind == 18 && alt.slot == 0 && alt.argument != 0))) return false;
  // A stale anchor or empty recall must leave both history and selection intact.
  VirtualController next(*this);
  const ActionResponse replacement = {alt.kind, alt.argument, -1, int(alt.slot) - 1, 0, 0};
  std::string error;
  if (!next.apply_pure(replacement, slot_ids, retained, &current, &error) ||
      next.selected_.empty() || next.selected_ == selected_) return false;
  for (int id : next.selected_) {
    const auto* live = find_id(current, id);
    if (!live || !actor_allowed(*live) || live->scv_in_production) return false;
  }
  *this = std::move(next);
  return true;
}

bool VirtualController::apply_pure(const ActionResponse& action,
                                   const std::vector<int>& slot_ids,
                                   const std::vector<ControllerUnit>& retained,
                                   const std::vector<ControllerUnit>* current_arg,
                                   std::string* error) {
  if (!error || action.kind < 0 || action.kind >= 20) return false;
  const int kind = static_cast<int>(action.kind);
  const int arg = static_cast<int>(action.argument);
  if (!(kind <= 4 || kind >= 17)) {
    *error = "game-command action requires full capability/controller implementation";
    return false;
  }
  if ((kind == 0 && arg != 0) ||
      (kind >= 1 && kind <= 4 && (arg < 227 || arg > 232)) ||
      (kind >= 17 && arg != 0 && (arg < 217 || arg > 226))) {
    *error = "invalid argument for pure Pluto action";
    return false;
  }
  const std::vector<ControllerUnit>& current = current_arg ? *current_arg : retained;
  // A repeated ID would break the original retained-ID and generation checks.
  std::set<int> seen;
  for (const ControllerUnit& unit : retained) if (!seen.insert(unit.id).second) {
    *error = "duplicate retained unit ID";
    return false;
  }
  seen.clear();
  for (const ControllerUnit& unit : current) if (!seen.insert(unit.id).second) {
    *error = "duplicate current unit ID";
    return false;
  }
  HistoryPosition position = {false, 0, 0};
  const ControllerUnit* anchor = NULL;
  if (kind >= 1 && kind <= 4 && action.unit != -1) {
    if (action.unit < 0 || uint64_t(action.unit) + 1 >= slot_ids.size()) {
      *error = "invalid retained unit pointer";
      return false;
    }
    const int id = slot_ids[static_cast<size_t>(action.unit) + 1];
    const ControllerUnit* old = find_id(retained, id);
    const ControllerUnit* live = find_id(current, id);
    // Spatial history describes the retained pointer even when the live
    // selection cannot be applied (death, ownership change, production).
    if (old) position = {true, old->x, old->y};
    if (old && live && old->owner == live->owner &&
        !old->scv_in_production && !live->scv_in_production) {
      anchor = old;
    }
  }
  if (kind >= 1 && kind <= 4 && anchor) {
    const ControllerUnit* live_anchor = find_id(current, anchor->id);
    if (live_anchor && actor_allowed(*live_anchor)) {
      std::set<int> candidates;
      if (anchor->building) {
        candidates.insert(anchor->id);
      } else {
        const bool same = kind == 3 || kind == 4 || same_type_only(anchor->type);
        std::vector<Candidate> ranked;
        for (size_t index = 0; index < retained.size(); ++index) {
          const ControllerUnit& unit = retained[index];
          const ControllerUnit* live = find_id(current, unit.id);
          if (!live || live->owner != unit.owner || !actor_allowed(unit) ||
              unit.sprite_hidden || live->scv_in_production) continue;
          if (same ? unit.type != anchor->type :
                     (unit.building || same_type_only(unit.type))) continue;
          const long long dx = static_cast<long long>(unit.x) - anchor->x;
          const long long dy = static_cast<long long>(unit.y) - anchor->y;
          const long long distance = dx * dx + dy * dy;
          if (distance <= 128 * 128) ranked.push_back({distance, index, unit.id});
        }
        std::sort(ranked.begin(), ranked.end(), compare_candidate);
        const int limits[] = {1, 2, 4, 8, 16, 2147483647};
        const size_t limit = std::min(ranked.size(), size_t(limits[arg - 227]));
        for (size_t i = 0; i < limit; ++i) candidates.insert(ranked[i].id);
      }
      if (kind == 2 || kind == 4) {
        if (selected_.count(anchor->id))
          for (int id : candidates) selected_.erase(id);
        else selected_.insert(candidates.begin(), candidates.end());
      } else selected_ = candidates;
    }
  } else if (kind >= 17 && arg != 0) {
    const int group_index = arg - 217;
    if (kind == 17) groups_[group_index] = selected_;
    else if (kind == 19)
      groups_[group_index].insert(selected_.begin(), selected_.end());
    else {
      selected_.clear();
      for (int id : groups_[group_index]) {
        const ControllerUnit* live = find_id(current, id);
        const ControllerUnit* old = find_id(retained, id);
        if (live && actor_allowed(*live) && !(old && old->scv_in_production))
          selected_.insert(id);
      }
    }
  }
  shift_history(kind, position);
  return true;
}

}  // namespace vector_bot
