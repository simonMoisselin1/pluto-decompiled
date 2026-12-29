#pragma once

#include <string>
#include <vector>

namespace vector_bot {

enum class CommandVerb {
  RightClickPosition, AttackMove, RightClickUnit, Stop, CarrierStop,
  ReaverStop, Hold, Train, Morph, BuildAddon, Build, Research, Upgrade,
  Stim, Siege, Unsiege, Cloak, Decloak, Burrow, Unburrow, Lift,
  UnloadAll, ReturnCargo, Archon, DarkArchon, Unload, Cancel,
  Land, PositionOrder, TargetOrder, Patrol, NuclearStrike
};

enum class UnitOption { Train, Morph, Addon };

struct Point { int x, y; };

inline int spatial_token(int x, int y) {
  return ((y / 16) * 8 + x / 16) * 256 + (y % 16) * 16 + x % 16;
}
inline Point spatial_tile(int token) {
  const int coarse = token / 256, fine = token % 256;
  return {(coarse % 8) * 16 + fine % 16, (coarse / 8) * 16 + fine / 16};
}

struct CommandSpec {
  CommandVerb verb;
  int x = 0, y = 0;  // pixel position or tile position according to verb.
  int target_id = -1;
  int unit_type = -1;
  int tech_type = -1;
  int upgrade_type = -1;
  int raw_order = -1;
};

struct CommandInput {
  int kind, argument, spatial_token;
  int actor_id, actor_type, actor_x, actor_y, target_id;
  int map_width_tiles, map_height_tiles;
  UnitOption option;
  std::vector<Point> geysers;
};

// Recovered action-table/coordinate decoding, independent of BWAPI. A live
// executor must still check per-unit availability and actual command receipts.
bool decode_command(const CommandInput& input, CommandSpec* output,
                    std::string* error);

}  // namespace vector_bot
