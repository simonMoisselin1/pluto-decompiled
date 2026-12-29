#pragma once

namespace vector_bot {

// BWAPI reports its neutral player's ID as -1. Pluto's observation schema
// represents that same neutral owner as 11. Keep raw BWAPI IDs in retained
// controller units so live target identity checks still use BWAPI semantics.
inline int observation_owner(int bwapi_id, bool is_neutral) {
  return bwapi_id == -1 && is_neutral ? 11 : bwapi_id;
}

}  // namespace vector_bot
