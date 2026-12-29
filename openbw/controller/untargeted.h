#pragma once
#include <BWAPI.h>

namespace vector_bot {

// The observation mask is the union across the selection. At issue time,
// test the requested ability on each live actor, without changing selection.
// Cancel (188) has its own tri-state check in apply_action.
inline bool can_issue_untargeted(BWAPI::Unit actor, int arg) {
  switch (arg) {
    case 175: return actor->canUseTech(BWAPI::TechTypes::Stim_Packs);
    case 176: return actor->canSiege();
    case 177: return actor->canUnsiege();
    case 178: return actor->canCloak();
    case 179: return actor->canDecloak();
    case 180: return actor->canBurrow();
    case 181: return actor->canUnburrow();
    case 182: return actor->canLift();
    case 183: return actor->canUnloadAll();
    case 184: return actor->canReturnCargo();
    case 185: return actor->canUseTech(BWAPI::TechTypes::Archon_Warp);
    case 186: return actor->canUseTech(BWAPI::TechTypes::Dark_Archon_Meld);
    case 187: return actor->isLoaded();
    default: return false;
  }
}

}  // namespace vector_bot
