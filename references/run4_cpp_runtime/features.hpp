#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "state.hpp"

namespace genbot_run4 {

constexpr int kLegacyInputPlanes = 31;
constexpr int kRun4CoordinatePlanes = 2;
constexpr int kRun4InputScalars = 16;
constexpr int kRun4MoveChannels = 8;
constexpr int kDistanceHorizon = 42;
constexpr int kThreatHorizon = 8;

struct ActorInputs {
  int plane_count = 0;
  int temporal_window = 0;
  std::vector<float> planes;
  std::array<float, kRun4InputScalars> scalars{};
  std::vector<float> temporal;  // (2,T), channel-major.
  std::vector<std::uint8_t> temporal_valid;
  std::array<std::uint8_t, kRun4MoveChannels * kCells> move_mask{};
  std::array<std::uint8_t, kCells> build_mask{};
  std::array<std::uint8_t, kCells> active{};
};

inline float& plane_at(ActorInputs& inputs, int channel, int cell) {
  return inputs.planes[static_cast<std::size_t>(channel * kCells + cell)];
}

inline float plane_at(const ActorInputs& inputs, int channel, int cell) {
  return inputs.planes[static_cast<std::size_t>(channel * kCells + cell)];
}

inline bool adjacent_any(const std::array<std::uint8_t, kCells>& mask,
                         int row, int col) {
  constexpr int dr[4] = {-1, 1, 0, 0};
  constexpr int dc[4] = {0, 0, -1, 1};
  for (int direction = 0; direction < 4; ++direction) {
    const int rr = row - dr[direction];
    const int cc = col - dc[direction];
    if (rr >= 0 && rr < kBoardSize && cc >= 0 && cc < kBoardSize &&
        mask[canvas_index(rr, cc)] != 0U) {
      return true;
    }
  }
  return false;
}

inline std::array<float, kCells> geodesic_distance(
    const std::array<std::uint8_t, kCells>& sources,
    const std::array<std::uint8_t, kCells>& passable) {
  std::array<float, kCells> current{};
  std::array<float, kCells> next{};
  for (int cell = 0; cell < kCells; ++cell) {
    current[cell] = sources[cell] != 0U && passable[cell] != 0U
                        ? 0.0F
                        : static_cast<float>(kDistanceHorizon);
  }
  constexpr int dr[4] = {-1, 1, 0, 0};
  constexpr int dc[4] = {0, 0, -1, 1};
  for (int iteration = 0; iteration < kDistanceHorizon; ++iteration) {
    for (int row = 0; row < kBoardSize; ++row) {
      for (int col = 0; col < kBoardSize; ++col) {
        const int cell = canvas_index(row, col);
        float best = current[cell];
        for (int direction = 0; direction < 4; ++direction) {
          const int rr = row - dr[direction];
          const int cc = col - dc[direction];
          const float neighbour =
              rr >= 0 && rr < kBoardSize && cc >= 0 && cc < kBoardSize
                  ? current[canvas_index(rr, cc)]
                  : static_cast<float>(kDistanceHorizon);
          best = std::min(best, neighbour + 1.0F);
        }
        next[cell] = passable[cell] != 0U
                         ? std::min(current[cell], best)
                         : static_cast<float>(kDistanceHorizon);
      }
    }
    current = next;
  }
  for (float& value : current) {
    value = std::min(value, static_cast<float>(kDistanceHorizon)) /
            static_cast<float>(kDistanceHorizon);
  }
  return current;
}

inline ActorInputs build_actor_inputs(const Observation& frame,
                                      const MemoryState& memory,
                                      const HistoryState& history) {
  ActorInputs out;
  out.plane_count = kLegacyInputPlanes + kRun4CoordinatePlanes +
                    2 * history.history_size;
  out.temporal_window = history.temporal_window;
  out.planes.assign(
      static_cast<std::size_t>(out.plane_count * kCells), 0.0F);
  out.temporal.assign(
      static_cast<std::size_t>(2 * out.temporal_window), 0.0F);
  out.temporal_valid = history.temporal_valid;

  std::array<std::int32_t, kCells> types{};
  std::array<std::int32_t, kCells> owners{};
  std::array<std::int32_t, kCells> armies{};
  std::array<std::int32_t, kCells> build_cost{};
  std::array<std::uint8_t, kCells> own_general{};
  std::array<std::uint8_t, kCells> own_castles{};
  std::array<std::uint8_t, kCells> own_structures{};
  std::array<std::uint8_t, kCells> passable{};
  std::array<std::uint8_t, kCells> visible_enemy_threat{};
  std::array<std::uint8_t, kCells> enemy_touch{};
  std::array<std::uint8_t, kCells> own_touch{};

  for (int row = 0; row < kBoardSize; ++row) {
    for (int col = 0; col < kBoardSize; ++col) {
      const int cell = canvas_index(row, col);
      const bool active = row < frame.height && col < frame.width;
      out.active[cell] = static_cast<std::uint8_t>(active);
      types[cell] = active
                        ? frame.type_grid[frame.exact_index(row, col)]
                        : kTypeMountain;
      owners[cell] = active
                         ? frame.owner_grid[frame.exact_index(row, col)]
                         : kOwnerNeutral;
      armies[cell] = active
                         ? frame.army_grid[frame.exact_index(row, col)]
                         : 0;
      passable[cell] = static_cast<std::uint8_t>(
          active && memory.initial_mountains[cell] == 0U);
      own_general[cell] = static_cast<std::uint8_t>(
          types[cell] == kTypeGeneral && owners[cell] == kOwnerMe);
      own_castles[cell] = static_cast<std::uint8_t>(
          types[cell] == kTypeCastle && owners[cell] == kOwnerMe);
      own_structures[cell] = static_cast<std::uint8_t>(
          own_general[cell] != 0U || own_castles[cell] != 0U);
    }
  }

  // Exact dynamic castle price.
  for (int row = 0; row < kBoardSize; ++row) {
    for (int col = 0; col < kBoardSize; ++col) {
      const int cell = canvas_index(row, col);
      if (out.active[cell] == 0U) continue;
      std::int32_t cost = 35;
      for (int source_row = std::max(0, row - 6);
           source_row <= std::min(kBoardSize - 1, row + 6); ++source_row) {
        for (int source_col = std::max(0, col - 6);
             source_col <= std::min(kBoardSize - 1, col + 6); ++source_col) {
          if (own_structures[canvas_index(source_row, source_col)] == 0U) {
            continue;
          }
          const int distance = std::abs(source_row - row) +
                               std::abs(source_col - col);
          cost += std::max(0, 14 - 2 * distance);
        }
      }
      build_cost[cell] = cost;
      out.build_mask[cell] = static_cast<std::uint8_t>(
          owners[cell] == kOwnerMe && types[cell] == kTypePlain &&
          armies[cell] >= cost);
    }
  }

  constexpr int dr[4] = {-1, 1, 0, 0};
  constexpr int dc[4] = {0, 0, -1, 1};
  for (int row = 0; row < kBoardSize; ++row) {
    for (int col = 0; col < kBoardSize; ++col) {
      const int cell = canvas_index(row, col);
      const bool source_ok = out.active[cell] != 0U &&
                             owners[cell] == kOwnerMe && armies[cell] >= 2;
      for (int direction = 0; direction < 4; ++direction) {
        const int rr = row + dr[direction];
        const int cc = col + dc[direction];
        const bool legal = source_ok && rr >= 0 && rr < kBoardSize &&
                           cc >= 0 && cc < kBoardSize &&
                           passable[canvas_index(rr, cc)] != 0U;
        out.move_mask[direction * kCells + cell] =
            static_cast<std::uint8_t>(legal);
        out.move_mask[(4 + direction) * kCells + cell] =
            static_cast<std::uint8_t>(legal && armies[cell] > 2);
      }
      const bool visible = visible_type(types[cell]);
      visible_enemy_threat[cell] = static_cast<std::uint8_t>(
          out.active[cell] != 0U && visible && owners[cell] == kOwnerOpp &&
          armies[cell] >= 2);
    }
  }

  for (int row = 0; row < kBoardSize; ++row) {
    for (int col = 0; col < kBoardSize; ++col) {
      const int cell = canvas_index(row, col);
      enemy_touch[cell] = static_cast<std::uint8_t>(
          visible_enemy_threat[cell] != 0U &&
          adjacent_any(own_general, row, col));
      own_touch[cell] = static_cast<std::uint8_t>(
          owners[cell] == kOwnerMe && armies[cell] >= 2 &&
          adjacent_any(memory.enemy_general, row, col));
    }
  }

  const auto dist_own_structures =
      geodesic_distance(own_structures, passable);
  const auto dist_own_general = geodesic_distance(own_general, passable);
  const auto dist_enemy_general =
      geodesic_distance(memory.enemy_general, passable);
  const float army_log_scale = std::log(500.0F);

  for (int cell = 0; cell < kCells; ++cell) {
    if (out.active[cell] == 0U) continue;
    const bool visible = visible_type(types[cell]);
    const float army = static_cast<float>(armies[cell]);
    const float last_army = static_cast<float>(memory.last_army[cell]);
    const float cost = static_cast<float>(build_cost[cell]);
    plane_at(out, 0, cell) = 1.0F;
    plane_at(out, 1, cell) = visible ? 1.0F : 0.0F;
    plane_at(out, 2, cell) = types[cell] == kTypeFog ? 1.0F : 0.0F;
    plane_at(out, 3, cell) =
        types[cell] == kTypeStructureInFog ? 1.0F : 0.0F;
    plane_at(out, 4, cell) = types[cell] == kTypePlain ? 1.0F : 0.0F;
    plane_at(out, 5, cell) =
        memory.initial_mountains[cell] != 0U ? 1.0F : 0.0F;
    plane_at(out, 6, cell) =
        memory.known_castles[cell] != 0U ? 1.0F : 0.0F;
    plane_at(out, 7, cell) = own_general[cell] != 0U ? 1.0F : 0.0F;
    plane_at(out, 8, cell) = own_castles[cell] != 0U ? 1.0F : 0.0F;
    plane_at(out, 9, cell) =
        memory.enemy_general[cell] != 0U ? 1.0F : 0.0F;
    plane_at(out, 10, cell) = owners[cell] == kOwnerMe ? 1.0F : 0.0F;
    plane_at(out, 11, cell) = owners[cell] == kOwnerOpp ? 1.0F : 0.0F;
    plane_at(out, 12, cell) =
        visible && owners[cell] == kOwnerNeutral ? 1.0F : 0.0F;
    plane_at(out, 13, cell) = std::log1p(army) / army_log_scale;
    plane_at(out, 14, cell) = std::clamp(army / 64.0F, 0.0F, 4.0F);
    plane_at(out, 15, cell) =
        memory.ever_seen[cell] != 0U &&
                memory.last_owner[cell] == kOwnerMe
            ? 1.0F
            : 0.0F;
    plane_at(out, 16, cell) =
        memory.ever_seen[cell] != 0U &&
                memory.last_owner[cell] == kOwnerOpp
            ? 1.0F
            : 0.0F;
    plane_at(out, 17, cell) = std::log1p(last_army) / army_log_scale;
    plane_at(out, 18, cell) =
        static_cast<float>(std::min<std::int32_t>(
            memory.turns_since_seen[cell], 64)) /
        64.0F;
    plane_at(out, 19, cell) = memory.ever_seen[cell] != 0U ? 0.0F : 1.0F;
    plane_at(out, 20, cell) = cost / 64.0F;
    plane_at(out, 21, cell) = out.build_mask[cell] != 0U ? 1.0F : 0.0F;
    plane_at(out, 22, cell) =
        std::clamp((army - cost) / 64.0F, -1.0F, 1.0F);
    plane_at(out, 23, cell) =
        std::log1p(out.build_mask[cell] != 0U ? army - cost : 0.0F) /
        army_log_scale;
    plane_at(out, 24, cell) = dist_own_structures[cell];
    plane_at(out, 25, cell) = dist_own_general[cell];
    plane_at(out, 26, cell) = dist_enemy_general[cell];
    plane_at(out, 27, cell) =
        visible_enemy_threat[cell] != 0U ? 1.0F : 0.0F;
    plane_at(out, 28, cell) =
        visible_enemy_threat[cell] != 0U
            ? std::clamp(1.0F - dist_own_general[cell] * (42.0F / 8.0F),
                         0.0F, 1.0F)
            : 0.0F;
    plane_at(out, 29, cell) = enemy_touch[cell] != 0U ? 1.0F : 0.0F;
    plane_at(out, 30, cell) = own_touch[cell] != 0U ? 1.0F : 0.0F;

    const int row = cell / kBoardSize;
    const int col = cell % kBoardSize;
    plane_at(out, 31, cell) = static_cast<float>(row) / 20.0F;
    plane_at(out, 32, cell) = static_cast<float>(col) / 20.0F;
  }

  const float delta_log_scale = std::log(500.0F);
  for (int index = 0; index < history.history_size; ++index) {
    for (int cell = 0; cell < kCells; ++cell) {
      if (out.active[cell] == 0U) continue;
      const std::int32_t own =
          history.own_army_deltas[static_cast<std::size_t>(index * kCells + cell)];
      const std::int32_t enemy =
          history.enemy_army_deltas[static_cast<std::size_t>(index * kCells + cell)];
      const auto normalized = [delta_log_scale](std::int32_t value) {
        if (value == 0) return 0.0F;
        const float magnitude = std::log1p(static_cast<float>(
            value < 0 ? -static_cast<std::int64_t>(value) : value));
        return (value < 0 ? -magnitude : magnitude) / delta_log_scale;
      };
      plane_at(out, 33 + index, cell) = normalized(own);
      plane_at(out, 33 + history.history_size + index, cell) =
          normalized(enemy);
    }
  }

  const float cells = static_cast<float>(frame.height * frame.width);
  int legal_builds = 0;
  for (std::uint8_t value : out.build_mask) legal_builds += value != 0U;
  const float my_army = static_cast<float>(frame.my_army);
  const float opp_army = static_cast<float>(frame.opp_army);
  const float army_log_hi = std::log(2000.0F);
  out.scalars = {{
      static_cast<float>(frame.turn) / 1200.0F,
      (1200.0F - static_cast<float>(frame.turn)) / 1200.0F,
      static_cast<float>(frame.turn % 2),
      static_cast<float>((frame.turn + 1) % 50) / 50.0F,
      std::clamp((static_cast<float>(frame.turn) - 800.0F) / 100.0F,
                 -1.0F, 1.0F),
      frame.turn >= 800 ? 1.0F : 0.0F,
      static_cast<float>(frame.player_id),
      cells / 441.0F,
      static_cast<float>(frame.my_land) / cells,
      static_cast<float>(frame.opp_land) / cells,
      std::log1p(my_army) / army_log_hi,
      std::log1p(opp_army) / army_log_hi,
      static_cast<float>(frame.my_land - frame.opp_land) / cells,
      (std::log1p(my_army) - std::log1p(opp_army)) / army_log_hi,
      legal_builds > 0 ? 1.0F : 0.0F,
      std::log1p(static_cast<float>(legal_builds)) / std::log(32.0F),
  }};

  for (int index = 0; index < history.temporal_window; ++index) {
    if (history.temporal_valid[static_cast<std::size_t>(index)] == 0U) continue;
    out.temporal[static_cast<std::size_t>(index)] =
        std::log1p(static_cast<float>(
            history.opponent_army[static_cast<std::size_t>(index)])) /
        army_log_hi;
    out.temporal[static_cast<std::size_t>(history.temporal_window + index)] =
        static_cast<float>(
            history.opponent_land[static_cast<std::size_t>(index)]) /
        cells;
  }
  return out;
}

}  // namespace genbot_run4
