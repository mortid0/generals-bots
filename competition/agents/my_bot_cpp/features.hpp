#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

#include "memory.hpp"

namespace genbot {

constexpr int kInputPlanes = 31;
constexpr int kInputScalars = 16;
constexpr int kMoveChannels = 8;
constexpr int kDistanceHorizon = 42;
constexpr int kThreatHorizon = 8;

inline constexpr std::array<const char*, kInputPlanes> kChannelNames{{
    "active", "visible", "fog", "structure_in_fog", "plain_visible",
    "mountains_known", "castles_known", "own_general", "own_castles",
    "enemy_general_known", "owner_me", "owner_opp_visible",
    "neutral_visible", "army_log", "army_lin", "last_owner_me",
    "last_owner_opp", "last_army_log", "staleness", "never_seen",
    "build_cost", "build_legal", "afford_margin", "post_build_army_log",
    "dist_own_structures", "dist_own_general", "dist_enemy_general",
    "visible_enemy_threat_sources", "enemy_threat_proximity_to_general",
    "touch_threat_sources", "own_touch_sources",
}};

inline constexpr std::array<const char*, kInputScalars> kScalarNames{{
    "turn_frac", "turns_left_frac", "structure_parity", "land_tick_phase",
    "deathtouch_countdown", "deathtouch_active", "seat", "active_frac",
    "my_land_frac", "opp_land_frac", "my_army_log", "opp_army_log",
    "land_diff_frac", "army_diff_log", "has_legal_build",
    "num_legal_builds_log",
}};

struct ActorInputs {
  std::array<float, kInputPlanes * kCells> planes{};
  std::array<float, kInputScalars> scalars{};
  std::array<std::uint8_t, kMoveChannels * kCells> move_mask{};
  std::array<std::uint8_t, kCells> build_mask{};
  std::array<std::uint8_t, kCells> active{};
};

inline float& plane_at(ActorInputs& inputs, int channel, int cell) {
  return inputs.planes[channel * kCells + cell];
}

inline float plane_at(const ActorInputs& inputs, int channel, int cell) {
  return inputs.planes[channel * kCells + cell];
}

inline std::int32_t padded_grid_value(const Observation& frame,
                                      const std::vector<std::int32_t>& grid,
                                      int row, int col,
                                      std::int32_t padding) {
  if (row < 0 || row >= frame.height || col < 0 || col >= frame.width) {
    return padding;
  }
  return grid[frame.exact_index(row, col)];
}

inline bool adjacent_any(const std::array<std::uint8_t, kCells>& mask,
                         int row, int col) {
  constexpr int dr[4] = {-1, 1, 0, 0};
  constexpr int dc[4] = {0, 0, -1, 1};
  for (int direction = 0; direction < 4; ++direction) {
    const int rr = row - dr[direction];
    const int cc = col - dc[direction];
    if (rr >= 0 && rr < kBoardSize && cc >= 0 && cc < kBoardSize &&
        mask[canvas_index(rr, cc)]) {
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
    current[cell] = (sources[cell] && passable[cell])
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
              (rr >= 0 && rr < kBoardSize && cc >= 0 && cc < kBoardSize)
                  ? current[canvas_index(rr, cc)]
                  : static_cast<float>(kDistanceHorizon);
          best = std::min(best, neighbour + 1.0F);
        }
        next[cell] = passable[cell]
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
                                      const MemoryState& memory) {
  ActorInputs out;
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
          active && !memory.initial_mountains[cell]);
      own_general[cell] = static_cast<std::uint8_t>(
          types[cell] == kTypeGeneral && owners[cell] == kOwnerMe);
      own_castles[cell] = static_cast<std::uint8_t>(
          types[cell] == kTypeCastle && owners[cell] == kOwnerMe);
      own_structures[cell] =
          static_cast<std::uint8_t>(own_general[cell] || own_castles[cell]);
    }
  }

  // Exact dynamic build price: 35 plus the compact radius-six surcharge.
  for (int row = 0; row < kBoardSize; ++row) {
    for (int col = 0; col < kBoardSize; ++col) {
      const int cell = canvas_index(row, col);
      if (!out.active[cell]) {
        build_cost[cell] = 0;
        continue;
      }
      std::int32_t cost = 35;
      for (int source_row = std::max(0, row - 6);
           source_row <= std::min(kBoardSize - 1, row + 6); ++source_row) {
        for (int source_col = std::max(0, col - 6);
             source_col <= std::min(kBoardSize - 1, col + 6); ++source_col) {
          if (!own_structures[canvas_index(source_row, source_col)]) {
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
      const bool source_ok = out.active[cell] && owners[cell] == kOwnerMe &&
                             armies[cell] >= 2;
      for (int direction = 0; direction < 4; ++direction) {
        const int rr = row + dr[direction];
        const int cc = col + dc[direction];
        const bool legal = source_ok && rr >= 0 && rr < kBoardSize && cc >= 0 &&
                           cc < kBoardSize &&
                           passable[canvas_index(rr, cc)];
        out.move_mask[direction * kCells + cell] =
            static_cast<std::uint8_t>(legal);
        out.move_mask[(4 + direction) * kCells + cell] =
            static_cast<std::uint8_t>(legal && armies[cell] > 2);
      }
      const bool visible = types[cell] != kTypeFog &&
                           types[cell] != kTypeStructureInFog;
      visible_enemy_threat[cell] = static_cast<std::uint8_t>(
          out.active[cell] && visible && owners[cell] == kOwnerOpp &&
          armies[cell] >= 2);
    }
  }

  for (int row = 0; row < kBoardSize; ++row) {
    for (int col = 0; col < kBoardSize; ++col) {
      const int cell = canvas_index(row, col);
      enemy_touch[cell] = static_cast<std::uint8_t>(
          visible_enemy_threat[cell] && adjacent_any(own_general, row, col));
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
    if (!out.active[cell]) {
      continue;
    }
    const bool visible = types[cell] != kTypeFog &&
                         types[cell] != kTypeStructureInFog;
    const float army = static_cast<float>(armies[cell]);
    const float last_army = static_cast<float>(memory.last_army[cell]);
    const float cost = static_cast<float>(build_cost[cell]);
    plane_at(out, 0, cell) = 1.0F;
    plane_at(out, 1, cell) = visible ? 1.0F : 0.0F;
    plane_at(out, 2, cell) = types[cell] == kTypeFog ? 1.0F : 0.0F;
    plane_at(out, 3, cell) =
        types[cell] == kTypeStructureInFog ? 1.0F : 0.0F;
    plane_at(out, 4, cell) = types[cell] == kTypePlain ? 1.0F : 0.0F;
    plane_at(out, 5, cell) = memory.initial_mountains[cell] ? 1.0F : 0.0F;
    plane_at(out, 6, cell) = memory.known_castles[cell] ? 1.0F : 0.0F;
    plane_at(out, 7, cell) = own_general[cell] ? 1.0F : 0.0F;
    plane_at(out, 8, cell) = own_castles[cell] ? 1.0F : 0.0F;
    plane_at(out, 9, cell) = memory.enemy_general[cell] ? 1.0F : 0.0F;
    plane_at(out, 10, cell) = owners[cell] == kOwnerMe ? 1.0F : 0.0F;
    plane_at(out, 11, cell) = owners[cell] == kOwnerOpp ? 1.0F : 0.0F;
    plane_at(out, 12, cell) =
        visible && owners[cell] == kOwnerNeutral ? 1.0F : 0.0F;
    plane_at(out, 13, cell) = std::log1p(army) / army_log_scale;
    plane_at(out, 14, cell) = std::clamp(army / 64.0F, 0.0F, 4.0F);
    plane_at(out, 15, cell) =
        memory.ever_seen[cell] && memory.last_owner[cell] == kOwnerMe ? 1.0F
                                                                     : 0.0F;
    plane_at(out, 16, cell) =
        memory.ever_seen[cell] && memory.last_owner[cell] == kOwnerOpp ? 1.0F
                                                                      : 0.0F;
    plane_at(out, 17, cell) = std::log1p(last_army) / army_log_scale;
    plane_at(out, 18, cell) =
        static_cast<float>(std::min<std::int32_t>(
            memory.turns_since_seen[cell], 64)) /
        64.0F;
    plane_at(out, 19, cell) = memory.ever_seen[cell] ? 0.0F : 1.0F;
    plane_at(out, 20, cell) = cost / 64.0F;
    plane_at(out, 21, cell) = out.build_mask[cell] ? 1.0F : 0.0F;
    plane_at(out, 22, cell) =
        std::clamp((army - cost) / 64.0F, -1.0F, 1.0F);
    plane_at(out, 23, cell) =
        std::log1p(out.build_mask[cell] ? army - cost : 0.0F) /
        army_log_scale;
    plane_at(out, 24, cell) = dist_own_structures[cell];
    plane_at(out, 25, cell) = dist_own_general[cell];
    plane_at(out, 26, cell) = dist_enemy_general[cell];
    plane_at(out, 27, cell) = visible_enemy_threat[cell] ? 1.0F : 0.0F;
    plane_at(out, 28, cell) = visible_enemy_threat[cell]
                                  ? std::clamp(
                                        1.0F - dist_own_general[cell] *
                                                   (42.0F / 8.0F),
                                        0.0F, 1.0F)
                                  : 0.0F;
    plane_at(out, 29, cell) = enemy_touch[cell] ? 1.0F : 0.0F;
    plane_at(out, 30, cell) = own_touch[cell] ? 1.0F : 0.0F;
  }

  const float cells = static_cast<float>(frame.height * frame.width);
  int legal_builds = 0;
  for (std::uint8_t value : out.build_mask) {
    legal_builds += value != 0;
  }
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
  return out;
}

inline std::pair<int, int> transform_coords(int row, int col, int symmetry) {
  for (int rotation = 0; rotation < symmetry % 4; ++rotation) {
    const int old_row = row;
    row = kBoardSize - 1 - col;
    col = old_row;
  }
  if (symmetry >= 4) {
    col = kBoardSize - 1 - col;
  }
  return {row, col};
}

inline int transform_direction(int direction, int symmetry) {
  constexpr int dr[4] = {-1, 1, 0, 0};
  constexpr int dc[4] = {0, 0, -1, 1};
  int rr = dr[direction];
  int cc = dc[direction];
  for (int rotation = 0; rotation < symmetry % 4; ++rotation) {
    const int old_rr = rr;
    rr = -cc;
    cc = old_rr;
  }
  if (symmetry >= 4) {
    cc = -cc;
  }
  for (int candidate = 0; candidate < 4; ++candidate) {
    if (dr[candidate] == rr && dc[candidate] == cc) {
      return candidate;
    }
  }
  return 0;
}

inline ActorInputs transform_actor_inputs(const ActorInputs& input,
                                          int symmetry) {
  ActorInputs output;
  output.scalars = input.scalars;
  for (int row = 0; row < kBoardSize; ++row) {
    for (int col = 0; col < kBoardSize; ++col) {
      const auto [new_row, new_col] = transform_coords(row, col, symmetry);
      const int old_cell = canvas_index(row, col);
      const int new_cell = canvas_index(new_row, new_col);
      output.active[new_cell] = input.active[old_cell];
      output.build_mask[new_cell] = input.build_mask[old_cell];
      for (int plane = 0; plane < kInputPlanes; ++plane) {
        plane_at(output, plane, new_cell) = plane_at(input, plane, old_cell);
      }
      for (int channel = 0; channel < kMoveChannels; ++channel) {
        const int split = channel / 4;
        const int new_direction =
            transform_direction(channel % 4, symmetry);
        const int new_channel = split * 4 + new_direction;
        output.move_mask[new_channel * kCells + new_cell] =
            input.move_mask[channel * kCells + old_cell];
      }
    }
  }
  return output;
}

}  // namespace genbot
