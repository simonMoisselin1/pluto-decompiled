#include "bwapi_approx_game.h"

#include <algorithm>
#ifdef PLUTO_OPENBW_TERRAIN_CACHE
#include <cstdlib>
#include <memory>
#include "BWAPI/GameImpl.h"
#include "BWAPI/PlayerImpl.h"
#endif

#include "action_tables.h"
#include "attack_target.h"
#include "cancel_action.h"
#include "global_features.h"
#include "spatial_features.h"
#include "retail_terrain_cache.h"
#include "train_capacity.h"

namespace vector_bot {
namespace {
void permit(RequestParts* parts, int kind, int arg) {
  parts->action_mask[kind] = 1;
  parts->argument_mask[arg] = 1;
}

void fill_masks(BWAPI::Game* game, const VirtualController& controller,
                const std::vector<ControllerUnit>& retained, RequestParts* parts) {
  parts->action_mask.assign(20, 0);
  parts->argument_mask.assign(233, 0);
  permit(parts, 0, 0);
  bool actors = false;
  for (BWAPI::Unit unit : game->getAllUnits())
    if (unit->getPlayer() == game->self() && unit->exists()) { actors = true; break; }
  if (actors) {
    for (int kind = 1; kind <= 4; ++kind) parts->action_mask[kind] = 1;
    for (int kind = 17; kind <= 19; ++kind) parts->action_mask[kind] = 1;
    for (int arg = 217; arg < 227; ++arg) parts->argument_mask[arg] = 1;
  }
  for (int arg = 227; arg < 233; ++arg) parts->argument_mask[arg] = 1;
  AttackSources attackers;
  for (int id : controller.selected()) {
    BWAPI::Unit unit = game->getUnit(id);
    if (!unit || !unit->exists() || unit->getPlayer() != game->self()) continue;
    const auto observed = std::find_if(retained.begin(), retained.end(),
        [id](const ControllerUnit& row) { return row.id == id; });
    if (observed != retained.end() && observed->sprite_hidden && !observed->in_transport)
      continue;
    if (unit->canMove()) parts->action_mask[5] = 1;
    if (unit->canAttackMove()) parts->action_mask[6] = 1;
    if (unit->canRightClick()) parts->action_mask[7] = 1;
    if (unit->canStop()) parts->action_mask[8] = 1;
    if (unit->canHoldPosition()) parts->action_mask[9] = 1;
    if (!parts->repair_mask.empty() && unit->getType() == BWAPI::UnitTypes::Terran_SCV &&
        unit->canRepair() && std::any_of(retained.begin(), retained.end(),
            [id](const ControllerUnit& row) { return row.id == id; })) {
      for (size_t i = 0; i < retained.size(); ++i) {
        const size_t slot = i + 1;  // Slot zero is the model's null target.
        if (!parts->target_mask[slot] || parts->repair_mask[slot]) continue;
        BWAPI::Unit target = game->getUnit(retained[i].id);
        if (target && unit->canRepair(target)) {
          parts->repair_mask[slot] = 1;
          permit(parts, 16, 216);
        }
      }
    }
    for (int i = 0; i < 41; ++i) {
      const BWAPI::UnitType type(tables::train_types[i]);
      if (train_capacity::available(unit, type) || unit->canMorph(type) || unit->canBuildAddon(type)) {
        permit(parts, 10, i + 1); permit(parts, 11, i + 1);
      }
    }
    for (int i = 0; i < 39; ++i)
      if (unit->canBuild(BWAPI::UnitType(tables::build_types[i])))
        permit(parts, 12, i + 42);
    for (int i = 0; i < 11; ++i) {
      const BWAPI::UnitType type(tables::addon_morph_types[i]);
      if (train_capacity::available(unit, type) || unit->canMorph(type) || unit->canBuildAddon(type))
        permit(parts, 13, i + 81);
    }
    for (int i = 0; i < 33; ++i)
      if (unit->canResearch(BWAPI::TechType(tables::research_types[i])))
        permit(parts, 13, i + 92);
    for (int i = 0; i < 50; ++i)
      if (unit->canUpgrade(BWAPI::UpgradeType(tables::upgrade_types[i])))
        permit(parts, 13, i + 125);
    const bool untargeted[] = {
      unit->canUseTech(BWAPI::TechTypes::Stim_Packs), unit->canSiege(),
      unit->canUnsiege(), unit->canCloak(), unit->canDecloak(),
      unit->canBurrow(), unit->canUnburrow(), unit->canLift(),
      unit->canUnloadAll(), unit->canReturnCargo(),
      unit->canUseTech(BWAPI::TechTypes::Archon_Warp),
      unit->canUseTech(BWAPI::TechTypes::Dark_Archon_Meld),
      unit->isLoaded(), public_cancel_kind(unit) != CancelKind::Unavailable
    };
    for (int i = 0; i < 14; ++i) if (untargeted[i]) permit(parts, 14, 175 + i);
    if (unit->canLand()) permit(parts, 15, 189);
    for (int i = 1; i < 14; ++i) {
      const int tech = tables::position_tech[i];
      if ((i == 4 && unit->canUseTechPosition(BWAPI::TechTypes::Nuclear_Strike)) ||
          (i == 13 && unit->canPatrol()) ||
          (tech >= 0 && unit->canUseTechPosition(BWAPI::TechType(tech))))
        permit(parts, 15, 189 + i);
    }
    for (int i = 0; i < 14; ++i) {
      const int tech = tables::target_tech[i];
      if (tech >= 0) {
        // Probe the source without inventing a target. canUseTech(tech)
        // means a null target and rejects spells that require a unit.
        if (unit->canUseTechUnit(BWAPI::TechType(tech))) permit(parts, 16, 203 + i);
      } else if (tables::target_orders[i] == 10) {
        if (parts->attack_mask.empty()) {
          if (unit->canAttack()) permit(parts, 16, 203 + i);
        } else if (unit->canAttackUnit() && std::any_of(retained.begin(), retained.end(),
                   [id](const ControllerUnit& row) { return row.id == id; })) {
          attackers.add(id);
          permit(parts, 16, 203 + i);
        }
      }
    }
  }
  if (attackers.count) {
    // Every source shares the original type gate. Only self-targeting varies by source.
    for (size_t i = 0; i < retained.size(); ++i) {
      const auto& target = retained[i];
      parts->attack_mask[i + 1] = parts->target_mask[i + 1] &&
          attackers.permits(target.id, BWAPI::UnitType(target.type).isInvincible());
    }
  }
}

int terrain_flags(BWAPI::Game* game, int x, int y) {
  int flags = 0;
  int walkable_count = 0;
  for (int dy = 0; dy < 4; ++dy)
    for (int dx = 0; dx < 4; ++dx)
      walkable_count += game->isWalkable(x * 4 + dx, y * 4 + dy);
  // Native map aggregation uses >12 walkable mini-tiles, with a separate
  // partial-walkability channel for 1..15. Public getters can still lose raw
  // terrain detail under creep; this does not certify full native-map parity.
  if (walkable_count > 12) flags |= 1;
  if (walkable_count > 0 && walkable_count < 16) flags |= 0x2000;
  // Building occupancy is encoded separately; it is not static terrain.
  if (!game->isBuildable(x, y, false)) flags |= 0x80;
  const int height = game->getGroundHeight(x, y);
  // BWAPI returns native 0x100/0x200/0x400 as integer bits 1/2/4.
  flags |= (height & 7) << 8;
  return flags;
}
#ifdef PLUTO_OPENBW_TERRAIN_CACHE
// OpenBW mini-tile walkability changes under creep. Buildability and fog
// are sampled every decision. Only the visible creep value enters the model.
struct OpenBwTerrainCache {
  struct Tile { int flags = 0; int creep = -1; };
  std::vector<Tile> tiles;
  std::string map_hash;
  int width = 0, height = 0, last_frame = -1;

  void prepare(BWAPI::Game* game, int w, int h) {
    const int frame = game->getFrameCount();
    const auto hash = game->mapHash();
    if (width != w || height != h || hash != map_hash || frame <= last_frame) {
      tiles.assign(static_cast<size_t>(w) * h, Tile{});
      map_hash = hash;
      width = w;
      height = h;
    }
    last_frame = frame;
  }

  int read(BWAPI::Game* game, size_t index, int x, int y, bool creep) {
    auto& tile = tiles[index];
    if (tile.creep != static_cast<int>(creep)) {
      tile.flags = terrain_flags(game, x, y) & ~0x80;
      tile.creep = creep;
    }
    return tile.flags | (game->isBuildable(x, y, false) ? 0 : 0x80);
  }
};
#endif
}  // namespace

bool populate_public_game(BWAPI::Game* game, const VirtualController& controller,
                          const std::vector<ControllerUnit>& retained,
                          std::vector<BuildMask>* build_masks,
                          RequestParts* parts, std::string* error,
                          RetailTerrainCache* terrain_cache) {
  if (!game || !game->self() || !parts || !error) return false;
  const int width = game->mapWidth(), height = game->mapHeight();
  if (width < 1 || width > 128 || height < 1 || height > 128) {
    *error = "map dimensions outside Pluto 128x128 limit";
    return false;
  }
  fill_masks(game, controller, retained, parts);
  SpatialInput spatial = {};
  spatial.width = width; spatial.height = height;
  const size_t tiles = static_cast<size_t>(width) * height;
  spatial.terrain_flags.resize(tiles);
  spatial.visible.resize(tiles);
  spatial.explored.resize(tiles);
  spatial.occupied.assign(tiles, 0);
  spatial.creep.assign(tiles, 0);
  if (terrain_cache && (game->isReplay() ||
      !terrain_cache->prepare(width, height, game->mapHash(), game->getFrameCount()))) {
    terrain_cache = nullptr;
  }
#ifdef PLUTO_OPENBW_TERRAIN_CACHE
  static thread_local OpenBwTerrainCache cache;
  // Replays use observer visibility. Preserve the public queries for them.
  auto& impl = BWAPI::BroodwarImpl;
  const bool live_openbw = game == &impl && !game->isReplay() && impl.BWAPIPlayer;
  if (live_openbw) cache.prepare(game, width, height);
  static const bool verify_tiles = std::getenv("PLUTO_VERIFY_OPENBW_TERRAIN") != nullptr;
  const unsigned player_bit = live_openbw ? 1u << impl.BWAPIPlayer->getIndex() : 0;
#endif
  for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
    const size_t index = static_cast<size_t>(y) * width + x;
#ifdef PLUTO_OPENBW_TERRAIN_CACHE
    if (live_openbw) {
      const auto tile = impl.bwgame.getActiveTile(x, y);
      spatial.terrain_flags[index] = cache.read(game, index, x, y, tile.bHasCreep);
      spatial.visible[index] = !(tile.bVisibilityFlags & player_bit);
      spatial.explored[index] = !(tile.bExploredFlags & player_bit);
      spatial.creep[index] = spatial.visible[index] && tile.bHasCreep;
      if (verify_tiles && (spatial.terrain_flags[index] != terrain_flags(game, x, y) ||
                           spatial.visible[index] != game->isVisible(x, y) ||
                           spatial.explored[index] != game->isExplored(x, y) ||
                           spatial.creep[index] != (game->isVisible(x, y) && game->hasCreep(x, y)))) {
        *error = "OpenBW tile observation differs from public BWAPI";
        return false;
      }
      continue;
    }
#endif
    if (!terrain_cache) spatial.terrain_flags[index] = terrain_flags(game, x, y);
    spatial.visible[index] = game->isVisible(x, y);
    spatial.explored[index] = game->isExplored(x, y);
    if (spatial.visible[index]) spatial.creep[index] = game->hasCreep(x, y);
    if (terrain_cache) {
      const int flags = terrain_cache->read(game, x, y, spatial.creep[index] != 0, terrain_flags);
      if (terrain_cache->verify() && flags != terrain_flags(game, x, y)) {
        *error = "Retail terrain mismatch at " + std::to_string(x) + "," + std::to_string(y);
        return false;
      }
      spatial.terrain_flags[index] = flags;
    }
  }
  restrict_build_positions(game, controller, retained, spatial,
                           &parts->action_mask, &parts->argument_mask, build_masks);
  if (parts->landing_support && parts->argument_mask[189]) {
    // Bind one site mask to one selected building, just like construction.
    parts->argument_mask[189] = 0;
    for (const auto& u : retained) {
      if (!controller.selected().count(u.id) || u.sprite_hidden) continue;
      auto actor = game->getUnit(u.id);
      if (!actor || !actor->exists() || actor->getPlayer() != game->self() || !actor->canLand()) continue;
      const auto size = actor->getType().tileSize();
      auto row = landing_positions(width, height, size.x, size.y, u.id,
          [&](int x, int y) { return spatial.visible[y * width + x]; },
          [&](int x, int y) { return actor->canLand(BWAPI::TilePosition(x, y)); });
      if (!row.count) continue;
      build_masks->push_back(row);
      parts->argument_mask[189] = 1;
      break;
    }
    const auto& args = parts->argument_mask;
    parts->action_mask[15] = std::any_of(args.begin() + 189, args.begin() + 203,
                                         [](uint8_t enabled) { return enabled != 0; });
  }
  GlobalInput globals = {};
  globals.minerals = std::max(0, game->self()->minerals());
  globals.gas = std::max(0, game->self()->gas());
  for (int race = 0; race < 3; ++race) {
    const BWAPI::Race bwapi_race(race);
    globals.supply_used_raw[race] = std::max(0, game->self()->supplyUsed(bwapi_race));
    const int total = std::max(0, game->self()->supplyTotal(bwapi_race));
    // Native supply_available is capacity, exposed by BWAPI as supplyTotal.
    // Remaining free supply would understate the model's capacity feature.
    globals.supply_available_raw[race] = total;
    globals.supply_max_raw[race] = 400;  // BWAPI doubled-supply cap.
  }
  std::copy(parts->action_mask.begin(), parts->action_mask.end(), globals.action_mask);
  std::copy(parts->argument_mask.begin(), parts->argument_mask.end(), globals.argument_mask);
  // These 32 bits condition the selected opening arm; they are not a history
  // of built units. Leave the valid free-opening condition at zero here.
  const BWAPI::Player enemy = game->enemy();
  const int enemy_race = enemy ? enemy->getRace().getID() : -1;
  globals.opponent_race = enemy_race >= 0 && enemy_race < 3 ? enemy_race : -1;
  float global_values[292];
  if (!encode_globals(globals, global_values)) {
    *error = "public global inputs rejected by Pluto packer";
    return false;
  }
  parts->globals.assign(global_values, global_values + 292);

  for (BWAPI::Unit unit : game->getAllUnits()) {
    if (!unit->exists() || !unit->isVisible(game->self()) || unit->isFlying()) continue;
    const BWAPI::UnitType type = unit->getType();
    if (!type.isBuilding() && !type.isResourceContainer()) continue;
    // Native occupied tiles cover a grounded structure's placement rectangle.
    // Mobile units have separate collision state; their centers are not this channel.
    const BWAPI::TilePosition tile = unit->getTilePosition();
    const int right = std::min(width, tile.x + type.tileWidth());
    const int bottom = std::min(height, tile.y + type.tileHeight());
    for (int y = std::max(0, tile.y); y < bottom; ++y)
      for (int x = std::max(0, tile.x); x < right; ++x)
        spatial.occupied[static_cast<size_t>(y) * width + x] = 1;
  }
  // BWAPI retains these map-start handles after the unit leaves vision or is depleted.
  for (BWAPI::Unit unit : game->getStaticNeutralUnits()) {
    const BWAPI::Position pos = unit->getInitialPosition();
    const BWAPI::UnitType type = unit->getInitialType();
    spatial.static_neutrals.push_back({type.getID(), 11, pos.x, pos.y,
      type.width(), type.height(), type.isBuilding()});
  }
  for (BWAPI::Bullet bullet : game->getBullets()) {
    if (!bullet || !bullet->isVisible(game->self())) continue;
    const BWAPI::Position pos = bullet->getPosition();
    spatial.bullets.push_back({pos.x, pos.y,
      bullet->getType() == BWAPI::BulletTypes::Psionic_Storm});
  }
  for (int i = 0; i < 4; ++i) spatial.history[i] = controller.history_positions()[i];
  SpatialOutput packed;
  if (!encode_spatial(spatial, &packed)) {
    *error = "public spatial inputs rejected by Pluto packer";
    return false;
  }
  parts->map_bits.assign(packed.bits, packed.bits + 128 * 128);
  parts->map_static.assign(packed.static_map, packed.static_map + 128 * 128);
  parts->history.assign(controller.history_kinds(), controller.history_kinds() + 4);
  return true;
}
}  // namespace vector_bot
