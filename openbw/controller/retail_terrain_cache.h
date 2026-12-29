#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace vector_bot {

// Owned by one Windows AIModule for one game. Only walkability and height
// survive a frame. Buildability can change even without a unit on the tile.
class RetailTerrainCache {
 public:
  explicit RetailTerrainCache(bool verify) : verify_(verify) {}

  bool prepare(int width, int height, const std::string& map, int frame) {
    if (map.empty() || frame < 0) {
      tiles_.clear();
      return false;
    }
    if (tiles_.empty() || width != width_ || height != height_ ||
        map != map_ || frame <= last_frame_) {
      tiles_.assign(static_cast<std::size_t>(width) * height, Tile{});
      width_ = width;
      height_ = height;
      map_ = map;
    }
    last_frame_ = frame;
    return true;
  }

  template <class Game, class ReadFlags>
  int read(Game* game, int x, int y, bool creep, ReadFlags read_flags) {
    Tile& tile = tiles_[static_cast<std::size_t>(y) * width_ + x];
    if (tile.flags < 0 || tile.creep != creep) {
      const int flags = read_flags(game, x, y);
      tile.flags = flags & ~0x80;
      tile.creep = creep;
      return flags;
    }
    return tile.flags | (game->isBuildable(x, y, false) ? 0 : 0x80);
  }

  bool verify() const { return verify_; }

 private:
  struct Tile {
    int flags = -1;
    bool creep = false;
  };
  bool verify_;
  int width_ = 0, height_ = 0, last_frame_ = -1;
  std::string map_;
  std::vector<Tile> tiles_;
};

}  // namespace vector_bot
