#include "retained_order.h"

#include <algorithm>
#include <set>

namespace vector_bot {

bool build_retained_slots(const std::vector<int>& all_unit_ids,
                          const std::vector<int>& native_order,
                          size_t storm_count, size_t nuke_dot_count,
                          size_t max_units, std::vector<int>* row_ids,
                          std::string* error) {
  if (!row_ids || !error || max_units < 1 || max_units > 1024 ||
      storm_count > 1024 || nuke_dot_count > 1024) return false;
  const std::set<int> all(all_unit_ids.begin(), all_unit_ids.end());
  const std::set<int> ordered(native_order.begin(), native_order.end());
  if (all.size() != all_unit_ids.size() ||
      ordered.size() != native_order.size() || all != ordered) {
    *error = "native enumeration must cover every retained unit exactly once";
    return false;
  }
  const size_t pseudo = storm_count + nuke_dot_count;
  const size_t room_real = max_units > 1 + pseudo ? max_units - 1 - pseudo : 0;
  const size_t count_real = std::min(native_order.size(), room_real);
  const size_t count_pseudo = std::min(pseudo, max_units - 1 - count_real);
  row_ids->clear();
  row_ids->reserve(1 + count_real + count_pseudo);
  row_ids->push_back(-1);
  row_ids->insert(row_ids->end(), native_order.begin(),
                  native_order.begin() + count_real);
  row_ids->insert(row_ids->end(), count_pseudo, -1);
  return true;
}

}  // namespace vector_bot
