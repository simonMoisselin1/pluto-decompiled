#include "unit_category.h"

namespace vector_bot {
namespace {
bool special_type(int type) {
  switch (type) {
    case 14: case 33: case 85: case 101:
    case 105: case 192: case 193: case 202:
      return true;
    default:
      return false;
  }
}
}  // namespace

bool encode_unit_category(const UnitCategoryInput& in,
                          UnitCategoryOutput* out) {
  if (!out || in.unit_type < 0 || in.unit_type >= 228 ||
      in.owner < 0 || in.self_owner < 0 || in.order < 0 ||
      in.order >= 189 || in.last_action < -1 || in.last_action >= 20 ||
      in.active_train_type < 0 || in.current_build_type < 0) return false;
  const bool own = in.owner == in.self_owner;
  const bool concealed = !own && !in.detected;
  const int alliance = own ? 0 : (in.owner < 8 ? 1 : 2);
  out->categorical[0] = in.unit_type;
  out->categorical[1] = alliance;
  out->categorical[2] = concealed ? 23 : in.order;
  out->categorical[3] = own && in.last_action >= 0 ? in.last_action : 0;
  out->categorical[4] = own ?
      (in.active_train_type < 228 ? in.active_train_type :
       (in.has_current_build_unit ? in.current_build_type : 228)) : 228;
  out->categorical[5] = 0;
  if (own && in.building && in.order == 75 && in.research_type != 44)
    out->categorical[5] = in.research_type + 1;
  if (own && in.building && in.order == 76 && in.upgrade_type != 61)
    out->categorical[5] = in.upgrade_type + 46;
  const bool special = special_type(in.unit_type);
  out->actor_mask = static_cast<uint8_t>(own && !special &&
                                         (!in.sprite_hidden || in.in_transport));
  out->target_mask = static_cast<uint8_t>(!special && !in.sprite_hidden &&
                                          (own || in.detected));
  return true;
}

}  // namespace vector_bot
