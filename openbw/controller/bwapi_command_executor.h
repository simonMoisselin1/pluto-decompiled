#pragma once

#include <BWAPI.h>

#include <string>

#include "command_decode.h"

namespace vector_bot {

// Calls BWAPI only on the game thread. False includes ordinary BWAPI command
// rejection; no guessed fallback command is issued for unsupported orders.
bool issue_bwapi_command(BWAPI::Game* game, BWAPI::Unit actor,
                         BWAPI::Unit target, const CommandSpec& command,
                         std::string* error);

}  // namespace vector_bot
