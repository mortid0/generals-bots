#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace genbot_run4 {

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

inline bool visible_type(std::int32_t type) {
  return type != kTypeFog && type != kTypeStructureInFog;
}

// Exact public-wire memory ABI v1, kept independent from the legacy v1 bot.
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
      // Bottom/right padding is permanently impassable, matching
      // training.features.pad_memory_state.
      initial_mountains.fill(1U);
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
    for (int row = 0; row < frame.height; ++row) {
      for (int col = 0; col < frame.width; ++col) {
        const int src = frame.exact_index(row, col);
        const int dst = canvas_index(row, col);
        const std::int32_t type = frame.type_grid[src];
        const std::int32_t owner = frame.owner_grid[src];
        const bool visible = visible_type(type);
        if (type == kTypeCastle ||
            (type == kTypeStructureInFog && !initial_mountains[dst])) {
          known_castles[dst] = 1U;
        }
        if (type == kTypeGeneral && owner == kOwnerOpp) {
          enemy_general[dst] = 1U;
        }
        if (visible) {
          last_owner[dst] = owner;
          last_army[dst] = frame.army_grid[src];
          turns_since_seen[dst] = 0;
          ever_seen[dst] = 1U;
        } else {
          turns_since_seen[dst] = std::min<std::int32_t>(
              turns_since_seen[dst] + 1, kNeverSeen);
        }
      }
    }
  }
};

// Exact Run4 history ABI v1. Spatial rings are newest-first; scoreboard
// rings are chronological oldest-to-newest.
struct HistoryState {
  int history_size = 0;
  int temporal_window = 0;
  std::array<std::int32_t, kCells> last_own_army{};
  std::array<std::int32_t, kCells> last_enemy_army{};
  std::vector<std::int32_t> own_army_deltas;
  std::vector<std::int32_t> enemy_army_deltas;
  std::vector<std::int32_t> opponent_army;
  std::vector<std::int32_t> opponent_land;
  std::vector<std::uint8_t> temporal_valid;
  bool initialized = false;

  void configure(int spatial, int temporal) {
    history_size = spatial;
    temporal_window = temporal;
    own_army_deltas.assign(
        static_cast<std::size_t>(history_size * kCells), 0);
    enemy_army_deltas.assign(
        static_cast<std::size_t>(history_size * kCells), 0);
    opponent_army.assign(static_cast<std::size_t>(temporal_window), 0);
    opponent_land.assign(static_cast<std::size_t>(temporal_window), 0);
    temporal_valid.assign(static_cast<std::size_t>(temporal_window), 0U);
  }

  void observe(const Observation& frame) {
    if (!initialized) {
      initialize(frame);
      return;
    }
    update(frame);
  }

 private:
  void initialize(const Observation& frame) {
    if (history_size <= 0 || temporal_window <= 0) {
      throw std::runtime_error("Run4 history was not configured");
    }
    for (int row = 0; row < frame.height; ++row) {
      for (int col = 0; col < frame.width; ++col) {
        const int src = frame.exact_index(row, col);
        const int dst = canvas_index(row, col);
        const std::int32_t owner = frame.owner_grid[src];
        const bool visible = visible_type(frame.type_grid[src]);
        last_own_army[dst] = owner == kOwnerMe ? frame.army_grid[src] : 0;
        last_enemy_army[dst] =
            visible && owner == kOwnerOpp ? frame.army_grid[src] : 0;
      }
    }
    const std::size_t newest =
        static_cast<std::size_t>(temporal_window - 1);
    opponent_army[newest] = frame.opp_army;
    opponent_land[newest] = frame.opp_land;
    temporal_valid[newest] = 1U;
    initialized = true;
  }

  void update(const Observation& frame) {
    if (history_size > 1) {
      std::move_backward(
          own_army_deltas.begin(),
          own_army_deltas.begin() +
              static_cast<std::ptrdiff_t>((history_size - 1) * kCells),
          own_army_deltas.end());
      std::move_backward(
          enemy_army_deltas.begin(),
          enemy_army_deltas.begin() +
              static_cast<std::ptrdiff_t>((history_size - 1) * kCells),
          enemy_army_deltas.end());
    }
    for (int cell = 0; cell < kCells; ++cell) {
      own_army_deltas[cell] = -last_own_army[cell];
      enemy_army_deltas[cell] = 0;
    }
    for (int row = 0; row < frame.height; ++row) {
      for (int col = 0; col < frame.width; ++col) {
        const int src = frame.exact_index(row, col);
        const int dst = canvas_index(row, col);
        const std::int32_t owner = frame.owner_grid[src];
        const std::int32_t own_now =
            owner == kOwnerMe ? frame.army_grid[src] : 0;
        own_army_deltas[dst] = own_now - last_own_army[dst];
        last_own_army[dst] = own_now;

        if (visible_type(frame.type_grid[src])) {
          const std::int32_t enemy_now =
              owner == kOwnerOpp ? frame.army_grid[src] : 0;
          enemy_army_deltas[dst] = enemy_now - last_enemy_army[dst];
          last_enemy_army[dst] = enemy_now;
        }
      }
    }
    if (temporal_window > 1) {
      std::move(opponent_army.begin() + 1, opponent_army.end(),
                opponent_army.begin());
      std::move(opponent_land.begin() + 1, opponent_land.end(),
                opponent_land.begin());
      std::move(temporal_valid.begin() + 1, temporal_valid.end(),
                temporal_valid.begin());
    }
    const std::size_t newest =
        static_cast<std::size_t>(temporal_window - 1);
    opponent_army[newest] = frame.opp_army;
    opponent_land[newest] = frame.opp_land;
    temporal_valid[newest] = 1U;
  }
};

}  // namespace genbot_run4
