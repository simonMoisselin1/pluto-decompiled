#include "build_support.h"

#include "action_tables.h"
#include "spatial_features.h"
#include <algorithm>
#ifdef PLUTO_VERIFY_BUILD_MASK
#include <cstdio>
#include <cstdlib>
#include <chrono>
#endif

namespace vector_bot {
namespace {
template<class Visible>
bool footprint_visible(int left, int top, int arg, int width, int height, Visible visible) {
  const int* extent = tables::build_footprints[arg - 42];
  return visible_rectangle(left, top, extent[0] / 32, extent[1] / 32, width, height, visible);
}

// Mirrors the no-unit Terran branch of BWAPI 4.4.0 Templates::canBuildHere.
// Queries that might intersect a unit (including the builder) still use the engine.
class TerranBuildSpace {
 public:
  TerranBuildSpace(BWAPI::Game* game, const SpatialInput& spatial)
      : spatial_(spatial), blocked_(spatial.width * spatial.height) {
    const int width = spatial.width, height = spatial.height;
    // Use the same engine finder used by canBuildHere, including neutral and
    // undetected units that might participate in its occupancy check.
    for (auto unit : game->getUnitsInRectangle(0, 0, width * 32, height * 32)) {
      if (unit->isFlying() || unit->isLoaded()) continue;
      const int x0 = std::max(0, unit->getLeft() / 32);
      const int y0 = std::max(0, unit->getTop() / 32);
      const int x1 = std::min(width - 1, unit->getRight() / 32);
      const int y1 = std::min(height - 1, unit->getBottom() / 32);
      for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) blocked_[y * width + x] = 1;
    }
  }

  // Invert the strict distance inequalities in BWAPI 4.4.0's resource
  // clearance test. Each set cell is a prohibited top-left depot tile.
  void prepare_resource_clearance(BWAPI::Game* game) {
    depot_blocked_.assign(spatial_.width * spatial_.height, 0);
    auto exclude = [&](BWAPI::TilePosition resource, int right, int bottom) {
      const int x0 = std::max(0, resource.x - 6);
      const int y0 = std::max(0, resource.y - 5);
      const int x1 = std::min(spatial_.width - 1, resource.x + right);
      const int y1 = std::min(spatial_.height - 1, resource.y + bottom);
      for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) depot_blocked_[y * spatial_.width + x] = 1;
    };
    for (auto mineral : game->getStaticMinerals()) {
      const auto pos = mineral->getInitialTilePosition();
      if ((game->isVisible(pos) || game->isVisible(pos.x + 1, pos.y)) && !mineral->exists()) continue;
      exclude(pos, 4, 3);
    }
    for (auto geyser : game->getStaticGeysers())
      exclude(geyser->getInitialTilePosition(), 6, 4);
  }

  bool check(BWAPI::Game* game, BWAPI::TilePosition pos, BWAPI::UnitType type,
             BWAPI::Unit builder, bool ordinary) const {
    if (ordinary) {
      if (type.isResourceDepot() && depot_blocked_[pos.y * spatial_.width + pos.x]) return false;
      // The caller verified that both BWAPI dimensions and collision bounds
      // fit entirely inside the visible footprint.
      const auto size = type.tileSize();
      const auto target = BWAPI::Position(pos) + BWAPI::Position(size) / 2;
      bool uncertain = false;
      for (int y = pos.y; y < pos.y + size.y; ++y) {
        for (int x = pos.x; x < pos.x + size.x; ++x) {
          const int i = y * spatial_.width + x;
          if (spatial_.creep[i] || !spatial_.explored[i]) return false;
          // isBuildable(includeBuildings=true) can reject an otherwise
          // legal builder, so let the native implementation decide there.
          uncertain |= (spatial_.terrain_flags[i] & 0x80) || blocked_[i];
        }
      }
      if (!uncertain) return builder->hasPath(target);
    }
    return game->canBuildHere(pos, type, builder, true);
  }

 private:
  const SpatialInput& spatial_;
  std::vector<uint8_t> blocked_, depot_blocked_;
};

bool ordinary_terran(BWAPI::UnitType type, BWAPI::Unit builder, int arg) {
  if (type.getRace() != BWAPI::Races::Terran || type.isRefinery() ||
      type.isAddon() || type.requiresPsi() ||
      builder->getType().isBuilding()) return false;
  const auto size = type.tileSize();
  const auto* extent = tables::build_footprints[arg - 42];
  return size.x * 32 == extent[0] && size.y * 32 == extent[1] &&
         type.dimensionLeft() <= size.x * 16 && type.dimensionRight() < size.x * 16 &&
         type.dimensionUp() <= size.y * 16 && type.dimensionDown() < size.y * 16;
}

BWAPI::Unit first_builder(BWAPI::Game* game, const VirtualController& controller,
                          const std::vector<ControllerUnit>& retained, BWAPI::UnitType type) {
  for (const ControllerUnit& unit : retained) {
    if (!controller.selected().count(unit.id) || unit.owner != game->self()->getID()) continue;
    BWAPI::Unit actor = game->getUnit(unit.id);
    if (actor && actor->exists() && actor->getPlayer() == game->self() &&
        (actor->isVisible() || actor->isLoaded()) && actor->canBuild(type)) return actor;
  }
  return nullptr;
}
}  // namespace

std::vector<Point> observed_geysers(BWAPI::Game* game) {
  std::vector<Point> result;
  for (BWAPI::Unit unit : game->getAllUnits())
    if (unit->exists() && unit->getType().getID() == 188 && unit->isVisible()) {
      const auto pos = unit->getPosition();
      result.push_back({pos.x, pos.y});
    }
  return result;
}

void restrict_build_positions(BWAPI::Game* game, const VirtualController& controller,
    const std::vector<ControllerUnit>& retained, const SpatialInput& spatial,
    std::vector<uint8_t>* actions, std::vector<uint8_t>* arguments,
    std::vector<BuildMask>* masks) {
  masks->clear();
  if (!(*actions)[12]) return;
  CommandInput input{};
  input.kind = 12;
  const int width = input.map_width_tiles = game->mapWidth();
  const int height = input.map_height_tiles = game->mapHeight();
  input.geysers = observed_geysers(game);
#ifdef PLUTO_VERIFY_BUILD_MASK
  using Clock = std::chrono::steady_clock;
  auto start_space = Clock::now();
  long long engine_ns = 0, candidate_ns = 0;
  int checks = 0;
#endif
  TerranBuildSpace space(game, spatial);
#ifdef PLUTO_VERIFY_BUILD_MASK
  candidate_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start_space).count();
#endif
  auto seen = [&](int x, int y) { return spatial.visible[y * width + x] != 0; };
  std::vector<int> visible_tokens;
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x)
      if (seen(x, y)) visible_tokens.push_back(spatial_token(x, y));

  std::string error;
  for (int arg = 42; arg <= 80; ++arg) {
    if (!(*arguments)[arg]) continue;
    (*arguments)[arg] = 0;
    const BWAPI::UnitType type(tables::build_types[arg - 42]);
    BWAPI::Unit builder = first_builder(game, controller, retained, type);
    if (!builder) continue;
    const bool ordinary = ordinary_terran(type, builder, arg);
    if (ordinary && type.isResourceDepot()) space.prepare_resource_clearance(game);
#ifdef PLUTO_VERIFY_BUILD_MASK
    auto arg_start = candidate_ns;
    auto engine_arg_start = engine_ns;
    int checks_start = checks;
#endif
    input.argument = arg;
    BuildMask row;
    row.argument = arg;
    row.builder_id = builder->getID();
    // Refinery snapping and edge rounding can map many tokens to one tile.
    // This cache is local to one frame, building type and builder.
    std::vector<int8_t> available(width * height, -1);
    for (int token : visible_tokens) {
      input.spatial_token = token;
      CommandSpec command;
      if (!decode_command(input, &command, &error) || command.x < 0 || command.x >= width ||
          command.y < 0 || command.y >= height) continue;
      int8_t& cached = available[command.y * width + command.x];
      if (cached < 0) {
        const BWAPI::TilePosition pos(command.x, command.y);
        const bool visible = footprint_visible(pos.x, pos.y, arg, width, height, seen);
#ifdef PLUTO_VERIFY_BUILD_MASK
        auto start = Clock::now();
#endif
        cached = visible && space.check(game, pos, type, builder, ordinary);
#ifdef PLUTO_VERIFY_BUILD_MASK
        auto split = Clock::now();
        bool engine_result = visible && game->canBuildHere(pos, type, builder, true);
        engine_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-split).count();
        candidate_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(split-start).count();
        ++checks;
        if (cached != engine_result) {
          std::fprintf(stderr, "placement mismatch frame=%d arg=%d x=%d y=%d candidate=%d\n",
                       game->getFrameCount(), arg, pos.x, pos.y, int(cached));
          std::abort();
        }
#endif
      }
      if (cached) {
        row.tokens[token / 8] |= uint8_t(1u << (token % 8));
        ++row.count;
      }
    }
#ifdef PLUTO_VERIFY_BUILD_MASK
    if (ordinary && type.isResourceDepot()) {
      static FILE* depot_audit = std::fopen("placement-depot.csv", "w");
      if (depot_audit) {
        std::fprintf(depot_audit, "%d,%d,%lld,%lld\n",game->getFrameCount(),checks-checks_start,candidate_ns-arg_start,engine_ns-engine_arg_start);
        std::fflush(depot_audit);
      }
    }
#endif
    if (row.count) {
      (*arguments)[arg] = 1;
      masks->push_back(row);
    }
  }
  (*actions)[12] = !masks->empty();
#ifdef PLUTO_VERIFY_BUILD_MASK
  static FILE* audit = std::fopen("placement-parity.csv", "w");
  if (audit) {
    std::fprintf(audit, "%d,%d,%lld,%lld\n", game->getFrameCount(), checks, candidate_ns, engine_ns);
    std::fflush(audit);
  }
#endif
}

bool legal_build_at_issue(BWAPI::Game* game, BWAPI::Unit builder, int argument,
                          const CommandSpec& command, int token) {
  const Point tile = spatial_tile(token);
  auto seen = [&](int x, int y) { return game->isVisible(x, y); };
  return tile.x < game->mapWidth() && tile.y < game->mapHeight() && seen(tile.x, tile.y) &&
         footprint_visible(command.x, command.y, argument, game->mapWidth(), game->mapHeight(), seen) &&
         game->canBuildHere(BWAPI::TilePosition(command.x, command.y),
                            BWAPI::UnitType(command.unit_type), builder, true);
}
}
