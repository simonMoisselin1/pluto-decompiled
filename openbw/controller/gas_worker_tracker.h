#pragma once

#include <BWAPI.h>
#include <map>

namespace vector_bot {

// Observe every game frame, including frames without a policy request.
// HarvestGas starts one frame before the engine hides the worker's sprite.
class GasWorkerTracker {
 public:
  void reset() { workers_.clear(); frame_ = -1; }

  void update(BWAPI::Game* game) {
    if (!game || !game->self()) return;
    const int frame = game->getFrameCount();
    if (frame == frame_) return;
    if (frame < frame_) reset();
    for (BWAPI::Unit unit : game->self()->getUnits()) {
      if (!unit || !unit->exists() || !unit->getType().isWorker() ||
          unit->isLoaded() || unit->getOrder().getID() != 83) continue;
      const int id = unit->getID();
      auto entry = workers_.find(id);
      if (entry == workers_.end() || entry->second.seen != frame - 1)
        workers_[id] = {frame, frame};
      else entry->second.seen = frame;
    }
    for (auto entry = workers_.begin(); entry != workers_.end();) {
      if (entry->second.seen != frame) entry = workers_.erase(entry);
      else ++entry;
    }
    frame_ = frame;
  }

  bool hidden(int id, int frame) const {
    const auto entry = workers_.find(id);
    return entry != workers_.end() && entry->second.seen == frame &&
           entry->second.entered < frame;
  }

 private:
  struct Entry { int entered, seen; };
  std::map<int, Entry> workers_;
  int frame_ = -1;
};

}  // namespace vector_bot
