#include "bwapi_category_capture.h"
#include "bwapi_owner_normalize.h"

namespace vector_bot {

bool capture_visible_category(BWAPI::Game* game, BWAPI::Unit unit,
                              int last_action, UnitCategoryOutput* category,
                              std::string* error) {
  if (!game || !game->self() || !unit || !unit->exists() || !unit->getPlayer()) {
    *error = "missing live BWAPI game, player or unit";
    return false;
  }
  // BWAPI exposes isVisible/isLoaded, but the recovered Pluto field is an
  // internal sprite-hidden flag. Restrict this slice to straightforward
  // visible, unloaded units rather than guessing hidden semantics.
  if (!unit->isVisible(game->self()) || unit->isLoaded()) {
    *error = "hidden or loaded unit needs native-sprite parity work";
    return false;
  }
  // Exact active/current production field mapping is still unverified. A
  // non-producing unit has the recovered sentinel 228 in category slot 4.
  if (unit->isTraining() || unit->isResearching() || unit->isUpgrading() ||
      unit->getBuildUnit()) {
    *error = "producing unit needs BWAPI-to-Pluto production parity work";
    return false;
  }
  UnitCategoryInput input = {};
  input.unit_type = unit->getType().getID();
  input.owner = observation_owner(unit->getPlayer()->getID(),
                                  unit->getPlayer()->isNeutral());
  input.self_owner = game->self()->getID();
  input.order = unit->getOrder().getID();
  input.last_action = last_action;
  input.active_train_type = 228;
  input.current_build_type = 228;
  input.research_type = 44;
  input.upgrade_type = 61;
  input.detected = unit->isDetected();
  input.has_current_build_unit = false;
  input.building = unit->getType().isBuilding();
  input.sprite_hidden = false;
  input.in_transport = false;
  if (!encode_unit_category(input, category)) {
    *error = "BWAPI category input outside Pluto vocabulary";
    return false;
  }
  return true;
}

}  // namespace vector_bot
