#pragma once

namespace vector_bot {
// Pluto drops an attack against the issuer itself or an invincible unit type.
// When several selected attackers can issue orders, any one of them is enough.
struct AttackSources {
  int count = 0;
  int last_id = -1;
  void add(int id) { ++count; last_id = id; }
  bool permits(int target_id, bool invincible_type) const {
    return count > 0 && !invincible_type && (count > 1 || target_id != last_id);
  }
};
}  // namespace vector_bot
