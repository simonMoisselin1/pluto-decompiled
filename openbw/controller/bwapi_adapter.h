#pragma once

#include <BWAPI.h>

#include <string>
#include <vector>

#include "pluto_wire.h"
#include "build_support.h"
#include "virtual_controller.h"
#include "gas_worker_tracker.h"

namespace vector_bot {

class RetailTerrainCache;

// Bounded, optional observation audit. Filled only for the first diagnostic
// requests; it has no effect on which units enter the model request.
struct MineralProbe {
  int id = -1;
  int type = -1;
  int owner = -1;
  int x = -1;
  int y = -1;
  int resources = -1;
  bool exists = false;
  bool visible = false;
  bool detected = false;
  bool capture_ok = false;
  bool append_ok = false;
  int target_mask = -1;
  std::string stage;
  std::string error;
};

struct EncodedFrame {
  std::vector<unsigned char> request;
  std::vector<int> slot_ids;
  std::vector<ControllerUnit> retained_units;
  uint32_t opening_mask = 0;
  bool opening_condition_valid = false;
  int frame_count = -1;
  int player_id = -1;
  int map_width_tiles = 0;
  int map_height_tiles = 0;
  std::vector<BuildMask> build_masks;
  std::vector<uint8_t> repair_mask;
  std::vector<uint8_t> attack_mask;
  bool attack_enabled = false;
  bool landing_support = false;
  int mineral_units_seen = 0;
  std::vector<MineralProbe> mineral_probes;
};

// Optional read-only command receipt for bounded bridge diagnostics. All
// counters are filled on the game thread and never affect action selection.
struct ActionApplyTrace {
  int target_id = -1;
  int target_type = -1;
  int target_resources = -1;
  int selected_actors = 0;
  int command_attempts = 0;
  int command_accepted = 0;
  int command_rejected = 0;
  int capability_skips = 0;
  int bwapi_error_id = -1;
  int rejected_actor_id = -1, rejected_actor_type = -1;
  int rejected_actor_order = -1;
  bool no_eligible_actor = false;
  bool fallback_applied = false;
  bool null_target_noop = false;
  bool null_argument_noop = false;
  bool build_suppressed = false;
  int build_legal_tokens = 0;
  int build_snapshot_allowed = 0;
  int build_tile_x = -1, build_tile_y = -1;
  int builder_id = -1;
  bool suppressed_target = false;
};

// This boundary must produce Pluto's exact categorical/continuous features,
// masks, maps, globals and history from current BWAPI state. Returning false
// prevents an unqualified observation from reaching the model.
bool encode_frame(BWAPI::Game* game, VirtualController* controller,
                  EncodedFrame* frame, std::string* error,
                  bool trace_minerals = false, uint32_t mask_flags = 2,
                  const GasWorkerTracker* gas_workers = nullptr,
                  RetailTerrainCache* terrain_cache = nullptr);

// This boundary must retain Pluto's selection/group/history state and decode
// its 20 action kinds. Partial acceptance counts as success. Inspect the trace
// for skipped actors, actual engine rejections and intentional no-ops.
bool apply_action(BWAPI::Game* game, VirtualController* controller,
                  const EncodedFrame& frame,
                  const ActionResponse& action, std::string* error,
                  ActionApplyTrace* trace = nullptr,
                  const GasWorkerTracker* gas_workers = nullptr,
                  bool* request_reselection = nullptr);

}  // namespace vector_bot
