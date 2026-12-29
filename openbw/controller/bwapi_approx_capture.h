#pragma once

#include <BWAPI.h>

#include <string>

#include "unit_continuous.h"

namespace vector_bot {

bool public_unit_in_production(BWAPI::Unit unit);
BWAPI::Unit public_current_build_unit(BWAPI::Unit unit);

// Public-BWAPI approximation of the raw Pluto unit fields. This is intended
// to produce a structurally valid observation, not claim raw-CUnit parity.
bool capture_public_unit(BWAPI::Game* game, BWAPI::Unit unit, int frame,
                         UnitContinuousInput* output, std::string* error,
                         bool hidden_by_gas = false);

}  // namespace vector_bot
