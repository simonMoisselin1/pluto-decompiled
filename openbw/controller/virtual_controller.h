#pragma once

#include <algorithm>
#include <set>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "pluto_wire.h"
#include "spatial_features.h"

namespace vector_bot {

struct ControllerUnit {
  int id, type, owner, x, y;
  bool sprite_hidden, in_transport, detected, building;
  bool scv_in_production = false;
};

// Pure selection/group/history actions 0-4 and 17-19. Game commands 5-16
// require availability predicates and are deliberately not handled here.
class VirtualController {
 public:
  explicit VirtualController(int self_owner);
  bool apply_pure(const ActionResponse& action,
                  const std::vector<int>& slot_ids,
                  const std::vector<ControllerUnit>& retained,
                  const std::vector<ControllerUnit>* current,
                  std::string* error);
  // Only called before emission, when no actor can execute the primary.
  bool try_reselection(const ActionResponse& primary, const std::vector<int>& slot_ids,
                       const std::vector<ControllerUnit>& retained,
                       const std::vector<ControllerUnit>& current);
  // IDs are durable lookup handles within a game. BWAPI can assign different
  // IDs in different processes, so simultaneous sightings are ranked by their
  // public state before assigning a persistent ordinal.
  template<typename Unit, typename FirstSightKey>
  void order_observation_units(std::vector<Unit>& units, FirstSightKey first_sight_key) {
    std::vector<Unit> newly_seen;
    for (Unit unit : units) {
      if (!roster_ranks_.count(unit->getID())) newly_seen.push_back(unit);
    }
    std::sort(newly_seen.begin(), newly_seen.end(), [&](Unit a, Unit b) {
      return first_sight_key(a) < first_sight_key(b);
    });
    for (Unit unit : newly_seen) roster_ranks_.emplace(unit->getID(), roster_ranks_.size());
    std::sort(units.begin(), units.end(), [&](Unit a, Unit b) {
      return roster_ranks_.at(a->getID()) < roster_ranks_.at(b->getID());
    });
  }
  void note_game_action(int kind, const HistoryPosition& position,
                        const std::set<int>& actors = {}, int target_id = -1);
  void note_command_accepted(int unit_id, int kind, int observation_frame);
  bool last_command(int unit_id, int* kind, int* frame) const;
  bool history_actor(int index, int unit_id) const;
  bool history_target(int index, int unit_id) const;
  const std::set<int>& selected() const { return selected_; }
  const std::set<int>& group(int index) const { return groups_[index]; }
  const int* history_kinds() const { return history_kinds_; }
  const HistoryPosition* history_positions() const { return history_positions_; }
  void set_selected(const std::set<int>& selected) { selected_ = selected; }

 private:
  bool actor_allowed(const ControllerUnit& unit) const;
  void shift_history(int kind, const HistoryPosition& position,
                     const std::set<int>& actors = {}, int target_id = -1);
  std::unordered_map<int, size_t> roster_ranks_;
  int self_owner_;
  std::set<int> selected_;
  std::set<int> groups_[10];
  int history_kinds_[4];
  HistoryPosition history_positions_[4];
  std::set<int> history_actors_[4];
  int history_targets_[4];
  std::map<int, std::pair<int, int>> last_commands_;
};

}  // namespace vector_bot
