#include "observation_assemble.h"

namespace vector_bot {
void append_null_row(RequestParts* parts) {
  if (!parts) return;
  parts->categorical.insert(parts->categorical.end(), 6, 0);
  parts->continuous.insert(parts->continuous.end(), 109, 0);
  parts->actor_mask.push_back(0);
  parts->target_mask.push_back(0);
}

bool append_unit_row(const UnitContinuousInput& input, RequestParts* parts,
                     std::string* error) {
  if (!parts || !error) return false;
  UnitCategoryOutput category = {};
  float continuous[109];
  if (!encode_unit_category(input.category, &category) ||
      !encode_unit_continuous(input, continuous)) {
    *error = "unit inputs rejected by Pluto packers";
    return false;
  }
  parts->categorical.insert(parts->categorical.end(),
                            category.categorical, category.categorical + 6);
  parts->continuous.insert(parts->continuous.end(), continuous, continuous + 109);
  parts->actor_mask.push_back(category.actor_mask);
  parts->target_mask.push_back(category.target_mask);
  return true;
}
}  // namespace vector_bot
