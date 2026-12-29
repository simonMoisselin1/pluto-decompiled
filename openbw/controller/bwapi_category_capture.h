#pragma once

#include <BWAPI.h>

#include <string>

#include "unit_category.h"

namespace vector_bot {

// Narrow live BWAPI field capture for a visible, unloaded, non-producing unit.
// This does not establish equivalence with Pluto's native CUnit enumeration.
bool capture_visible_category(BWAPI::Game* game, BWAPI::Unit unit,
                              int last_action, UnitCategoryOutput* category,
                              std::string* error);

}  // namespace vector_bot
