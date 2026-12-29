#pragma once

#include <BWAPI.h>

#include <string>

#include "request_builder.h"
#include "build_support.h"
#include "virtual_controller.h"

namespace vector_bot {

class RetailTerrainCache;

// Conservative public-API substitutes for native raw map/global fields and
// legality. Every inferred field is documented in README.md.
bool populate_public_game(BWAPI::Game* game, const VirtualController& controller,
                          const std::vector<ControllerUnit>& retained,
                          std::vector<BuildMask>* build_masks,
                          RequestParts* parts, std::string* error,
                          RetailTerrainCache* terrain_cache = nullptr);

}  // namespace vector_bot
