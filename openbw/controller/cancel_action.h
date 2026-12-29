#pragma once

#include <BWAPI.h>

namespace vector_bot {

enum class CancelKind {
  Unavailable, NoCommand, Construction, Morph, Addon, Research, Upgrade, TrainLast
};

// Original ability_source(kind=14,index=13), followed by the original cancel
// emitter's priority. BWAPI pairs one generic cancel with several commands.
inline CancelKind public_cancel_kind(BWAPI::Unit unit) {
  if (!unit || !unit->exists()) return CancelKind::Unavailable;
  const int type = unit->getType().getID();
  const bool building = unit->getType().isBuilding();
  const bool completed = unit->isCompleted();
  const int order = unit->getOrder().getID();
  const bool morph_order = (order == 41 || order == 42 || order == 43 || order == 45) &&
                           !unit->isHallucination();
  CancelKind kind = CancelKind::Unavailable;
  if (!completed && building) {
    kind = CancelKind::Construction;
  } else if (completed) {
    BWAPI::Unit child = unit->getBuildUnit();
    if (building && !unit->isFlying() && unit->getSecondaryOrder().getID() == 37 &&
        child && child->exists() && !child->isCompleted()) {
      kind = CancelKind::Addon;
    } else if (building && order == 75) {
      kind = CancelKind::Research;
    } else if (building && order == 76) {
      kind = CancelKind::Upgrade;
    } else {
      const bool queue_source =
          (type >= 106 && type < 134 && ((0x0f0001a1u >> (type - 106)) & 1u)) ||
          (type >= 154 && type < 168 && ((0x2043u >> (type - 154)) & 1u));
      unsigned queued = 0;
      if (queue_source) {
        for (BWAPI::UnitType item : unit->getTrainingQueue())
          if (item.getID() >= 0 && item.getID() < 228) ++queued;
      }
      if (queued > 1) kind = CancelKind::TrainLast;
      // A lone queue item has no cancel packet unless the morph fallback
      // below applies to the current order.
      else if (queued && !morph_order) kind = CancelKind::NoCommand;
    }
  }
  if (kind == CancelKind::Unavailable && morph_order)
    kind = building ? CancelKind::Construction : CancelKind::Morph;

  bool allowed = false;
  switch (kind) {
    case CancelKind::Construction: allowed = unit->canCancelConstruction(); break;
    case CancelKind::Morph: allowed = unit->canCancelMorph(); break;
    case CancelKind::Addon: allowed = unit->canCancelAddon(); break;
    case CancelKind::Research: allowed = unit->canCancelResearch(); break;
    case CancelKind::Upgrade: allowed = unit->canCancelUpgrade(); break;
    case CancelKind::TrainLast: allowed = unit->canCancelTrainSlot(-2); break;
    case CancelKind::NoCommand: return kind;
    case CancelKind::Unavailable: return kind;
  }
  return allowed ? kind : CancelKind::Unavailable;
}

}  // namespace vector_bot
