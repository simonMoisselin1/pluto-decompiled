#include "command_decode.h"

#include <algorithm>
#include <climits>

#include "action_tables.h"

namespace vector_bot {
namespace {
bool spatial_point(const CommandInput& in, Point* result, std::string* error) {
  if (in.spatial_token < 0 || in.spatial_token >= 16384 ||
      in.map_width_tiles <= 0 || in.map_height_tiles <= 0 ||
      in.map_width_tiles > INT_MAX / 32 || in.map_height_tiles > INT_MAX / 32) {
    *error = "invalid spatial token or map dimensions";
    return false;
  }
  const Point tile = spatial_tile(in.spatial_token);
  if (tile.x >= in.map_width_tiles || tile.y >= in.map_height_tiles) {
    *error = "policy token outside actual map";
    return false;
  }
  result->x = tile.x * 32 + 16;
  result->y = tile.y * 32 + 16;
  return true;
}
bool arg_range(int arg, int lo, int hi, std::string* error) {
  if (arg >= lo && arg < hi) return true;
  *error = "argument outside recovered action-table range";
  return false;
}
}  // namespace

bool decode_command(const CommandInput& in, CommandSpec* out,
                    std::string* error) {
  if (!out || !error || in.kind < 5 || in.kind > 16) return false;
  CommandSpec command = {};
  const int kind = in.kind, arg = in.argument;
  Point point = {0, 0};
  if ((kind == 5 || kind == 6 || kind == 12 || kind == 15) &&
      !spatial_point(in, &point, error)) return false;
  if (kind == 5) { command.verb = CommandVerb::RightClickPosition; command.x = point.x; command.y = point.y; }
  else if (kind == 6) { command.verb = CommandVerb::AttackMove; command.x = point.x; command.y = point.y; }
  else if (kind == 7) {
    if (in.target_id < 0) { *error = "missing unit target"; return false; }
    command.verb = CommandVerb::RightClickUnit; command.target_id = in.target_id;
  } else if (kind == 8) {
    command.verb = (in.actor_type == 72 || in.actor_type == 82) ? CommandVerb::CarrierStop :
                   (in.actor_type == 81 || in.actor_type == 83) ? CommandVerb::ReaverStop : CommandVerb::Stop;
  } else if (kind == 9) command.verb = CommandVerb::Hold;
  else if (kind == 10 || kind == 11) {
    if (!arg_range(arg, 1, 42, error)) return false;
    command.unit_type = tables::train_types[arg - 1];
    command.verb = in.option == UnitOption::Addon ? CommandVerb::BuildAddon :
                   in.option == UnitOption::Morph ? CommandVerb::Morph : CommandVerb::Train;
    if (command.verb == CommandVerb::BuildAddon) {
      command.x = (in.actor_x + 64) / 32;
      command.y = (in.actor_y - 16) / 32;
      command.raw_order = 36;
    }
  } else if (kind == 12) {
    if (!arg_range(arg, 42, 81, error)) return false;
    const int index = arg - 42;
    command.verb = CommandVerb::Build;
    command.unit_type = tables::build_types[index];
    if ((command.unit_type == 110 || command.unit_type == 149 || command.unit_type == 157) && !in.geysers.empty()) {
      long long best = LLONG_MAX;
      const Point desired = point;
      for (const Point& geyser : in.geysers) {
        const long long dx = static_cast<long long>(geyser.x) - desired.x;
        const long long dy = static_cast<long long>(geyser.y) - desired.y;
        const long long distance = dx * dx + dy * dy;
        if (distance < best) { best = distance; point = geyser; }
      }
    }
    command.x = (point.x - tables::build_footprints[index][0] / 2) / 32;
    command.y = (point.y - tables::build_footprints[index][1] / 2) / 32;
    command.raw_order = tables::build_races[index] == 0 ? 30 :
                        tables::build_races[index] == 1 ? 25 : 31;
  } else if (kind == 13) {
    if (!arg_range(arg, 81, 175, error)) return false;
    if (arg <= 91) {
      command.unit_type = tables::addon_morph_types[arg - 81];
      command.verb = in.option == UnitOption::Addon ? CommandVerb::BuildAddon :
                     in.option == UnitOption::Train ? CommandVerb::Train : CommandVerb::Morph;
      if (command.verb == CommandVerb::BuildAddon) {
        command.x = (in.actor_x + 64) / 32;
        command.y = (in.actor_y - 16) / 32;
        command.raw_order = 36;
      }
    } else if (arg <= 124) {
      command.verb = CommandVerb::Research;
      command.tech_type = tables::research_types[arg - 92];
    } else {
      command.verb = CommandVerb::Upgrade;
      command.upgrade_type = tables::upgrade_types[arg - 125];
    }
  } else if (kind == 14) {
    if (!arg_range(arg, 175, 189, error)) return false;
    const CommandVerb verbs[] = {CommandVerb::Stim, CommandVerb::Siege,
      CommandVerb::Unsiege, CommandVerb::Cloak, CommandVerb::Decloak,
      CommandVerb::Burrow, CommandVerb::Unburrow, CommandVerb::Lift,
      CommandVerb::UnloadAll, CommandVerb::ReturnCargo, CommandVerb::Archon,
      CommandVerb::DarkArchon, CommandVerb::Unload, CommandVerb::Cancel};
    command.verb = verbs[arg - 175];
    if (command.verb == CommandVerb::Unload) command.target_id = in.actor_id;
  } else if (kind == 15) {
    if (!arg_range(arg, 189, 203, error)) return false;
    const int index = arg - 189;
    if (!index) {
      command.verb = CommandVerb::Land;
      command.unit_type = in.actor_type;
      command.x = (point.x - 64) / 32;
      command.y = (point.y - 48) / 32;
      command.raw_order = 71;
    } else {
      command.verb = CommandVerb::PositionOrder;
      command.x = point.x; command.y = point.y;
      command.raw_order = tables::position_orders[index];
      command.tech_type = tables::position_tech[index];
      if (index == 4) command.verb = CommandVerb::NuclearStrike;
      else if (index == 13) command.verb = CommandVerb::Patrol;
    }
  } else {
    if (!arg_range(arg, 203, 217, error)) return false;
    if (in.target_id < 0) { *error = "missing unit target"; return false; }
    const int index = arg - 203;
    command.verb = CommandVerb::TargetOrder;
    command.target_id = in.target_id;
    command.raw_order = tables::target_orders[index];
    command.tech_type = tables::target_tech[index];
  }
  *out = command;
  return true;
}

}  // namespace vector_bot
