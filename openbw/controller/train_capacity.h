#pragma once
#include <cstddef>

namespace train_capacity {
// OpenBW and StarCraft reject a train command when all five queue slots are occupied.
constexpr bool has_room(std::size_t occupied) { return occupied < 5; }

template <class Unit, class Type>
bool available(Unit unit, Type type) {
  return unit->canTrain(type) && has_room(unit->getTrainingQueue().size());
}
}  // namespace train_capacity
