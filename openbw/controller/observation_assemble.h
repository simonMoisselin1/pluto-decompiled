#pragma once

#include <string>

#include "request_builder.h"
#include "unit_continuous.h"

namespace vector_bot {

void append_null_row(RequestParts* parts);
bool append_unit_row(const UnitContinuousInput& input, RequestParts* parts,
                     std::string* error);

}  // namespace vector_bot
