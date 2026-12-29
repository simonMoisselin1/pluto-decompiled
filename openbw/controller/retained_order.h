#pragma once

#include <stdint.h>
#include <stddef.h>
#include <string>
#include <vector>

namespace vector_bot {

// Slot 0 is null; real rows follow an explicitly supplied native enumeration;
// storm rows then nuke-dot rows follow. -1 denotes null/pseudo in row IDs.
bool build_retained_slots(const std::vector<int>& all_unit_ids,
                          const std::vector<int>& native_order,
                          size_t storm_count, size_t nuke_dot_count,
                          size_t max_units, std::vector<int>* row_ids,
                          std::string* error);

}  // namespace vector_bot
