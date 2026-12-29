#include "bwapi_command_executor.h"
#include "cancel_action.h"

namespace vector_bot {
bool issue_bwapi_command(BWAPI::Game* game, BWAPI::Unit actor,
                         BWAPI::Unit target, const CommandSpec& command,
                         std::string* error) {
  if (!game || !actor || !error || actor->getPlayer() != game->self()) return false;
  const BWAPI::Position position(command.x, command.y);
  const BWAPI::TilePosition tile(command.x, command.y);
  bool accepted = false;
  switch (command.verb) {
    case CommandVerb::RightClickPosition: accepted = actor->rightClick(position); break;
    case CommandVerb::AttackMove: accepted = actor->attack(position); break;
    case CommandVerb::RightClickUnit:
      if (!target) { *error = "target vanished"; return false; }
      accepted = actor->rightClick(target); break;
    // BWAPI's stop() builds the carrier/reaver-specific unit command from
    // the actor type. The pure decoder still preserves the recovered choice.
    case CommandVerb::Stop:
    case CommandVerb::CarrierStop:
    case CommandVerb::ReaverStop: accepted = actor->stop(); break;
    case CommandVerb::Hold: accepted = actor->holdPosition(); break;
    case CommandVerb::Train: accepted = actor->train(BWAPI::UnitType(command.unit_type)); break;
    case CommandVerb::Morph: accepted = actor->morph(BWAPI::UnitType(command.unit_type)); break;
    case CommandVerb::BuildAddon: accepted = actor->buildAddon(BWAPI::UnitType(command.unit_type)); break;
    case CommandVerb::Build: accepted = actor->build(BWAPI::UnitType(command.unit_type), tile); break;
    case CommandVerb::Research: accepted = actor->research(BWAPI::TechType(command.tech_type)); break;
    case CommandVerb::Upgrade: accepted = actor->upgrade(BWAPI::UpgradeType(command.upgrade_type)); break;
    case CommandVerb::Stim: accepted = actor->useTech(BWAPI::TechTypes::Stim_Packs); break;
    case CommandVerb::Siege: accepted = actor->siege(); break;
    case CommandVerb::Unsiege: accepted = actor->unsiege(); break;
    case CommandVerb::Cloak: accepted = actor->cloak(); break;
    case CommandVerb::Decloak: accepted = actor->decloak(); break;
    case CommandVerb::Burrow: accepted = actor->burrow(); break;
    case CommandVerb::Unburrow: accepted = actor->unburrow(); break;
    case CommandVerb::Lift: accepted = actor->lift(); break;
    case CommandVerb::UnloadAll: accepted = actor->unloadAll(); break;
    case CommandVerb::ReturnCargo: accepted = actor->returnCargo(); break;
    case CommandVerb::Archon: accepted = actor->useTech(BWAPI::TechTypes::Archon_Warp); break;
    case CommandVerb::DarkArchon: accepted = actor->useTech(BWAPI::TechTypes::Dark_Archon_Meld); break;
    case CommandVerb::Unload: {
      BWAPI::Unit carrier = nullptr;
      for (BWAPI::Unit candidate : game->getAllUnits()) {
        if (candidate->getPlayer() != game->self()) continue;
        for (BWAPI::Unit loaded : candidate->getLoadedUnits()) {
          if (loaded == actor) {
            if (carrier) { *error = "multiple observed owning transports"; return false; }
            carrier = candidate;
          }
        }
      }
      if (!carrier) { *error = "owning transport not observed"; return false; }
      accepted = carrier->unload(actor);
      break;
    }
    case CommandVerb::Cancel:
      switch (public_cancel_kind(actor)) {
        case CancelKind::Construction: accepted = actor->cancelConstruction(); break;
        case CancelKind::Morph: accepted = actor->cancelMorph(); break;
        case CancelKind::Addon: accepted = actor->cancelAddon(); break;
        case CancelKind::Research: accepted = actor->cancelResearch(); break;
        case CancelKind::Upgrade: accepted = actor->cancelUpgrade(); break;
        case CancelKind::TrainLast: accepted = actor->cancelTrain(-2); break;
        case CancelKind::NoCommand: return true;
        case CancelKind::Unavailable:
          *error = "cancel unavailable for current unit state";
          return false;
      }
      break;
    case CommandVerb::Land: accepted = actor->land(tile); break;
    case CommandVerb::Patrol: accepted = actor->patrol(position); break;
    case CommandVerb::NuclearStrike:
      accepted = actor->useTech(BWAPI::TechTypes::Nuclear_Strike, position);
      break;
    case CommandVerb::PositionOrder:
      if (command.tech_type < 0) {
        *error = "position order has no proven BWAPI tech mapping";
        return false;
      }
      accepted = actor->useTech(BWAPI::TechType(command.tech_type), position);
      break;
    case CommandVerb::TargetOrder:
      if (!target) { *error = "target vanished"; return false; }
      if (command.tech_type >= 0)
        accepted = actor->useTech(BWAPI::TechType(command.tech_type), target);
      else if (command.raw_order == 10) accepted = actor->attack(target);
      else if (command.raw_order == 34) accepted = actor->repair(target);
      else { *error = "target order has no proven BWAPI mapping"; return false; }
      break;
  }
  if (!accepted) *error = "BWAPI rejected command";
  return accepted;
}
}  // namespace vector_bot
