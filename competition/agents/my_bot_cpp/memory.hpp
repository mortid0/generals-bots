#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace genbot {

constexpr int kBoardSize = 21;
constexpr int kCells = kBoardSize * kBoardSize;
constexpr int kNeverSeen = 10000;

constexpr int kTypeFog = 0;
constexpr int kTypePlain = 1;
constexpr int kTypeMountain = 2;
constexpr int kTypeCastle = 3;
constexpr int kTypeGeneral = 4;
constexpr int kTypeStructureInFog = 5;

constexpr int kOwnerNeutral = 0;
constexpr int kOwnerMe = 1;
constexpr int kOwnerOpp = 2;

struct Action {
  int kind = 1;
  int row = 0;
  int col = 0;
  int direction = 0;
  int split = 0;
};

inline bool operator==(const Action& lhs, const Action& rhs) {
  return lhs.kind == rhs.kind && lhs.row == rhs.row && lhs.col == rhs.col &&
         lhs.direction == rhs.direction && lhs.split == rhs.split;
}

constexpr Action kPass{1, 0, 0, 0, 0};

struct Observation {
  int player_id = 0;
  int height = 0;
  int width = 0;
  std::int32_t turn = 0;
  std::int32_t my_land = 0;
  std::int32_t my_army = 0;
  std::int32_t opp_land = 0;
  std::int32_t opp_army = 0;
  std::vector<std::int32_t> type_grid;
  std::vector<std::int32_t> owner_grid;
  std::vector<std::int32_t> army_grid;

  int exact_index(int row, int col) const { return row * width + col; }
};

inline constexpr int canvas_index(int row, int col) {
  return row * kBoardSize + col;
}

struct MemoryState {
  std::array<std::uint8_t, kCells> initial_mountains{};
  std::array<std::uint8_t, kCells> known_castles{};
  std::array<std::uint8_t, kCells> enemy_general{};
  std::array<std::int32_t, kCells> last_owner{};
  std::array<std::int32_t, kCells> last_army{};
  std::array<std::int32_t, kCells> turns_since_seen{};
  std::array<std::uint8_t, kCells> ever_seen{};
  bool initialized = false;

  MemoryState() { turns_since_seen.fill(kNeverSeen); }

  void observe(const Observation& frame) {
    if (!initialized) {
      // Bottom/right deployment padding is permanently impassable.
      initial_mountains.fill(1);
      for (int row = 0; row < frame.height; ++row) {
        for (int col = 0; col < frame.width; ++col) {
          const int src = frame.exact_index(row, col);
          const int dst = canvas_index(row, col);
          const std::int32_t type = frame.type_grid[src];
          initial_mountains[dst] = static_cast<std::uint8_t>(
              type == kTypeMountain || type == kTypeStructureInFog);
        }
      }
      initialized = true;
    }

    for (int row = 0; row < kBoardSize; ++row) {
      for (int col = 0; col < kBoardSize; ++col) {
        const int dst = canvas_index(row, col);
        if (row >= frame.height || col >= frame.width) {
          // Padding has the same state as training.features.pad_memory_state.
          continue;
        }
        const int src = frame.exact_index(row, col);
        const std::int32_t type = frame.type_grid[src];
        const std::int32_t owner = frame.owner_grid[src];
        const bool visible =
            type != kTypeFog && type != kTypeStructureInFog;
        if (type == kTypeCastle ||
            (type == kTypeStructureInFog && !initial_mountains[dst])) {
          known_castles[dst] = 1;
        }
        if (type == kTypeGeneral && owner == kOwnerOpp) {
          enemy_general[dst] = 1;
        }
        if (visible) {
          last_owner[dst] = owner;
          last_army[dst] = frame.army_grid[src];
          turns_since_seen[dst] = 0;
          ever_seen[dst] = 1;
        } else {
          turns_since_seen[dst] =
              std::min<std::int32_t>(turns_since_seen[dst] + 1,
                                     kNeverSeen);
        }
      }
    }
  }
};

}  // namespace genbot
