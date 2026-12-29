#pragma once

#include <stdint.h>

namespace vector_bot {

// Inputs match the recovered v2 `encode_unit` categorical/mask branch. The
// live BWAPI adapter must supply these fields with verified semantics.
struct UnitCategoryInput {
  int unit_type;
  int owner;
  int self_owner;
  int order;
  int last_action;  // -1 if there was no credited previous command.
  int active_train_type;
  int current_build_type;
  int research_type;
  int upgrade_type;
  bool detected;
  bool has_current_build_unit;
  bool building;
  bool sprite_hidden;
  bool in_transport;
};

struct UnitCategoryOutput {
  int64_t categorical[6];
  uint8_t actor_mask;
  uint8_t target_mask;
};

bool encode_unit_category(const UnitCategoryInput& input,
                          UnitCategoryOutput* output);

}  // namespace vector_bot
