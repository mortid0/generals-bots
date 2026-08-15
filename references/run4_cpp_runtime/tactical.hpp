#pragma once

// Mechanical namespace port of my_bot_cpp/tactical.hpp, whose source SHA-256
// at the port boundary was
// 351fa35b99b98600ea7b05ef386fe0ede43d0dccf5714e63eade505e8c1b8e57.
// The resolver consumes only Observation, MemoryState, ActorInputs, and the
// actor fallback; it has no access to simulator or hidden-state data.

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

#include "features.hpp"

namespace genbot_run4 {

constexpr int kTacticalLoss = 0;
constexpr int kTacticalDraw = 1;
constexpr int kTacticalContinue = 2;
constexpr int kTacticalWin = 3;

struct TacticalDecision {
  Action action = kPass;
  int worst_outcome = kTacticalContinue;
  bool engaged = false;
  bool overrode_fallback = false;
  int own_candidate_count = 0;
  int opponent_candidate_count = 0;
};

struct TacticalState {
  std::array<std::int32_t, kCells> armies{};
  std::array<std::array<std::uint8_t, kCells>, 2> ownership{};
  std::array<std::uint8_t, kCells> generals{};
  std::array<std::uint8_t, kCells> passable{};
  std::array<std::uint8_t, kCells> known{};
  std::array<std::array<int, 2>, 2> general_positions{{{{-1, -1}}, {{-1, -1}}}};
  int turn = 0;
  int winner = -1;
  int height = kBoardSize;
  int width = kBoardSize;
};

inline TacticalState make_tactical_state(const Observation& frame,
                                          const MemoryState& memory) {
  TacticalState state;
  std::array<int, 2> own_position{{-1, -1}};
  std::array<int, 2> enemy_position{{-1, -1}};
  for (int row = 0; row < kBoardSize; ++row) {
    for (int col = 0; col < kBoardSize; ++col) {
      const int cell = canvas_index(row, col);
      const bool active = row < frame.height && col < frame.width;
      const std::int32_t type =
          active ? frame.type_grid[frame.exact_index(row, col)] : kTypeMountain;
      const std::int32_t owner =
          active ? frame.owner_grid[frame.exact_index(row, col)] : kOwnerNeutral;
      const bool known = active && type != kTypeFog &&
                         type != kTypeStructureInFog;
      state.known[cell] = static_cast<std::uint8_t>(known);
      state.passable[cell] = static_cast<std::uint8_t>(
          active && !memory.initial_mountains[cell]);
      state.armies[cell] =
          known ? frame.army_grid[frame.exact_index(row, col)] : 0;
      if (active && owner == kOwnerMe) {
        state.ownership[frame.player_id][cell] = 1;
      }
      if (known && owner == kOwnerOpp) {
        state.ownership[1 - frame.player_id][cell] = 1;
      }
      if (active && type == kTypeGeneral && owner == kOwnerMe) {
        own_position = {{row, col}};
        state.generals[cell] = 1;
      }
      if (active && memory.enemy_general[cell]) {
        enemy_position = {{row, col}};
        state.generals[cell] = 1;
      }
    }
  }
  state.general_positions[frame.player_id] = own_position;
  state.general_positions[1 - frame.player_id] = enemy_position;
  state.turn = frame.turn;
  state.height = frame.height;
  state.width = frame.width;
  return state;
}

inline Action canonicalize_action(const Action& action) {
  if (action.kind == 1) return kPass;
  if (action.kind == 2) return Action{2, action.row, action.col, 0, 0};
  return Action{0, action.row, action.col, action.direction, action.split};
}

inline bool in_bounds_cell(int row, int col) {
  return row >= 0 && row < kBoardSize && col >= 0 && col < kBoardSize;
}

inline std::pair<int, int> destination_of(const Action& action) {
  constexpr int dr[4] = {-1, 1, 0, 0};
  constexpr int dc[4] = {0, 0, -1, 1};
  const int direction = std::clamp(action.direction, 0, 3);
  return {action.row + dr[direction], action.col + dc[direction]};
}

inline int moved_army(const TacticalState& state, const Action& action) {
  if (!in_bounds_cell(action.row, action.col)) return 0;
  const int source = state.armies[canvas_index(action.row, action.col)];
  const int moved = action.split == 1 ? source / 2 : source - 1;
  return std::max(0, std::min(moved, source - 1));
}

inline bool move_valid_mechanics(const TacticalState& state, int seat,
                                 const Action& action) {
  if (action.kind != 0 || !in_bounds_cell(action.row, action.col) ||
      action.direction < 0 || action.direction >= 4 || action.split < 0 ||
      action.split >= 2) {
    return false;
  }
  const auto [dest_row, dest_col] = destination_of(action);
  return in_bounds_cell(dest_row, dest_col) &&
         state.ownership[seat][canvas_index(action.row, action.col)] &&
         moved_army(state, action) > 0 &&
         state.passable[canvas_index(dest_row, dest_col)];
}

inline bool move_legal(const TacticalState& state, int seat,
                       const Action& action) {
  return state.winner < 0 && move_valid_mechanics(state, seat, action);
}

inline bool fallback_legal(const TacticalState& state, int seat,
                           const Action& action,
                           const ActorInputs& inputs) {
  if (action.kind == 1) return true;
  if (action.kind == 0) return move_legal(state, seat, action);
  if (action.kind == 2 && in_bounds_cell(action.row, action.col)) {
    return inputs.build_mask[canvas_index(action.row, action.col)] != 0;
  }
  return false;
}

inline std::array<std::uint8_t, kCells> finishing_sources(
    const TacticalState& state, int attacker) {
  std::array<std::uint8_t, kCells> result{};
  const auto target = state.general_positions[1 - attacker];
  if (!in_bounds_cell(target[0], target[1])) return result;
  const int target_cell = canvas_index(target[0], target[1]);
  const bool target_known = state.known[target_cell] != 0;
  for (int row = 0; row < kBoardSize; ++row) {
    for (int col = 0; col < kBoardSize; ++col) {
      const int cell = canvas_index(row, col);
      const bool adjacent =
          std::abs(row - target[0]) + std::abs(col - target[1]) == 1;
      const bool can_finish = state.turn >= 800 ||
                              state.armies[cell] - 1 > state.armies[target_cell];
      result[cell] = static_cast<std::uint8_t>(
          state.ownership[attacker][cell] && state.armies[cell] > 1 &&
          adjacent && state.known[cell] && target_known && can_finish &&
          state.winner < 0);
    }
  }
  return result;
}

struct TacticalCandidate {
  Action action = kPass;
  bool finishes = false;
  bool fallback = false;
};

inline std::vector<Action> canonical_move_actions() {
  std::vector<Action> actions;
  actions.reserve(1 + 8 * kCells);
  actions.push_back(kPass);
  for (int split = 0; split < 2; ++split) {
    for (int direction = 0; direction < 4; ++direction) {
      for (int row = 0; row < kBoardSize; ++row) {
        for (int col = 0; col < kBoardSize; ++col) {
          actions.push_back(Action{0, row, col, direction, split});
        }
      }
    }
  }
  return actions;
}

inline std::vector<TacticalCandidate> enumerate_tactical_candidates(
    const TacticalState& state, int seat, const Action& fallback,
    const ActorInputs& inputs, bool enemy_general_known) {
  const auto enemy_sources = finishing_sources(state, 1 - seat);
  const bool enemy_finish_exists = std::any_of(
      enemy_sources.begin(), enemy_sources.end(),
      [](std::uint8_t value) { return value != 0; });
  const auto enemy_general = state.general_positions[1 - seat];
  const auto own_general = state.general_positions[seat];
  std::vector<TacticalCandidate> result;
  result.reserve(51);
  for (const Action& action : canonical_move_actions()) {
    if (action.kind == 1) {
      result.push_back({action, false, false});
      continue;
    }
    if (!move_legal(state, seat, action)) continue;
    const int source_cell = canvas_index(action.row, action.col);
    const auto [dest_row, dest_col] = destination_of(action);
    const int dest_cell = canvas_index(dest_row, dest_col);
    const bool known_move = state.known[source_cell] && state.known[dest_cell];
    const bool direct = known_move && enemy_general_known &&
                        dest_row == enemy_general[0] &&
                        dest_col == enemy_general[1];
    const bool direct_finish = direct &&
        (state.turn >= 800 ||
         moved_army(state, action) > state.armies[dest_cell]);
    const bool chase = known_move && enemy_sources[dest_cell];
    const bool reinforce = known_move && state.turn < 800 && enemy_finish_exists &&
                           dest_row == own_general[0] &&
                           dest_col == own_general[1];
    if (direct_finish || chase || reinforce) {
      result.push_back({action, direct_finish, false});
    }
  }
  const bool is_legal = fallback_legal(state, seat, fallback, inputs);
  const Action safe = is_legal ? canonicalize_action(fallback) : kPass;
  const bool duplicate = std::any_of(
      result.begin(), result.end(),
      [&](const TacticalCandidate& candidate) { return candidate.action == safe; });
  if (is_legal && !duplicate) result.push_back({safe, false, true});
  return result;
}

inline int determine_move_order(const TacticalState& state,
                                const std::array<Action, 2>& actions) {
  const auto dest0 = destination_of(actions[0]);
  const auto dest1 = destination_of(actions[1]);
  const bool only_p0_passes = actions[0].kind != 0 && actions[1].kind == 0;
  const bool p0_chasing =
      dest0.first == actions[1].row && dest0.second == actions[1].col;
  const bool p1_chasing =
      dest1.first == actions[0].row && dest1.second == actions[0].col;
  // game._determine_move_order indexes the canonical pass destination (-1,0)
  // directly; JAX/NumPy negative indexing therefore wraps to the last real
  // row. Preserve that quirk because it can affect reinforce tie-breaking.
  const auto reinforcing = [&](int seat, std::pair<int, int> destination) {
    int row = destination.first;
    int col = destination.second;
    if (row < 0) row += state.height;
    if (col < 0) col += state.width;
    return row >= 0 && row < state.height && col >= 0 && col < state.width &&
           state.ownership[seat][canvas_index(row, col)] != 0;
  };
  const bool p0_reinforcing = reinforcing(0, dest0);
  const bool p1_reinforcing = reinforcing(1, dest1);
  const int army0 = in_bounds_cell(actions[0].row, actions[0].col)
                        ? state.armies[canvas_index(actions[0].row, actions[0].col)]
                        : 0;
  const int army1 = in_bounds_cell(actions[1].row, actions[1].col)
                        ? state.armies[canvas_index(actions[1].row, actions[1].col)]
                        : 0;
  const bool p1_chase = p1_chasing && !p0_chasing;
  const bool chase_tie = p0_chasing == p1_chasing;
  const bool p1_reinforce =
      chase_tie && p1_reinforcing && !p0_reinforcing;
  const bool reinforce_tie = p0_reinforcing == p1_reinforcing;
  const bool p1_army = chase_tie && reinforce_tie && army1 < army0;
  return (p1_chase || p1_reinforce || p1_army || only_p0_passes) ? 1 : 0;
}

inline bool executes_onto_general(const TacticalState& state, int seat,
                                  const Action& action) {
  if (!move_valid_mechanics(state, seat, action)) return false;
  const auto destination = destination_of(action);
  const auto target = state.general_positions[1 - seat];
  return destination == std::pair<int, int>{target[0], target[1]};
}

inline TacticalState execute_action(TacticalState state, int seat,
                                    const Action& action) {
  if (!move_valid_mechanics(state, seat, action)) return state;
  const auto [dest_row, dest_col] = destination_of(action);
  const int source = canvas_index(action.row, action.col);
  const int destination = canvas_index(dest_row, dest_col);
  const int moved = moved_army(state, action);
  if (state.ownership[seat][destination]) {
    state.armies[destination] += moved;
    state.armies[source] -= moved;
    return state;
  }
  const int target_army = state.armies[destination];
  const bool wins = moved > target_army;
  state.armies[destination] = std::abs(target_army - moved);
  state.armies[source] -= moved;
  if (wins) {
    state.ownership[seat][destination] = 1;
    state.ownership[1 - seat][destination] = 0;
  }
  if (wins && state.generals[destination]) state.winner = seat;
  return state;
}

inline int predict_outcome(const TacticalState& initial,
                           std::array<Action, 2> actions, int perspective) {
  for (Action& action : actions) {
    if (action.kind == 2) action = kPass;
  }
  const int first = determine_move_order(initial, actions);
  const int second = 1 - first;
  const bool first_touch = initial.turn >= 800 &&
                           executes_onto_general(initial, first, actions[first]);
  TacticalState middle = execute_action(initial, first, actions[first]);
  const bool second_touch = initial.turn >= 800 &&
                            executes_onto_general(middle, second, actions[second]);
  TacticalState final = execute_action(middle, second, actions[second]);
  std::array<bool, 2> touches{{false, false}};
  touches[first] = first_touch;
  touches[second] = second_touch;
  std::array<bool, 2> captures{{false, false}};
  captures[first] = initial.winner < 0 && middle.winner == first &&
                    middle.winner != initial.winner;
  captures[second] = initial.winner < 0 && final.winner == second &&
                     final.winner != middle.winner;
  const bool both = (touches[0] && touches[1]) ||
                    (captures[0] && captures[1]);
  const bool exactly_one_touch = touches[0] != touches[1] &&
                                 !(captures[0] && captures[1]);
  int winner = final.winner;
  if (both) {
    winner = -1;
  } else if (exactly_one_touch) {
    winner = touches[0] ? 0 : 1;
  }
  const bool done = both || winner >= 0;
  if (!done) return kTacticalContinue;
  if (winner < 0) return kTacticalDraw;
  return winner == perspective ? kTacticalWin : kTacticalLoss;
}

inline TacticalDecision resolve_tactical_action(
    const Observation& frame, const MemoryState& memory,
    const ActorInputs& inputs, const Action& fallback) {
  const TacticalState state = make_tactical_state(frame, memory);
  const int seat = frame.player_id;
  const bool enemy_known = std::any_of(
      memory.enemy_general.begin(), memory.enemy_general.end(),
      [](std::uint8_t value) { return value != 0; });
  const auto own = enumerate_tactical_candidates(
      state, seat, fallback, inputs, enemy_known);
  const auto opponent = enumerate_tactical_candidates(
      state, 1 - seat, kPass, inputs, true);
  TacticalDecision decision;
  decision.own_candidate_count = static_cast<int>(own.size());
  decision.opponent_candidate_count = static_cast<int>(opponent.size());
  const Action safe_fallback = fallback_legal(state, seat, fallback, inputs)
                                   ? canonicalize_action(fallback)
                                   : kPass;
  bool own_finish = false;
  bool opponent_finish = false;
  for (const TacticalCandidate& candidate : own) own_finish |= candidate.finishes;
  for (const TacticalCandidate& candidate : opponent) {
    opponent_finish |= candidate.finishes;
  }
  decision.engaged = state.winner < 0 && (own_finish || opponent_finish);
  if (!decision.engaged || own.empty() || opponent.empty()) {
    decision.action = safe_fallback;
    return decision;
  }

  std::vector<int> worst(own.size(), kTacticalWin);
  for (std::size_t own_index = 0; own_index < own.size(); ++own_index) {
    for (const TacticalCandidate& reply : opponent) {
      std::array<Action, 2> joint;
      joint[seat] = own[own_index].action;
      joint[1 - seat] = reply.action;
      worst[own_index] =
          std::min(worst[own_index], predict_outcome(state, joint, seat));
    }
  }
  const int best = *std::max_element(worst.begin(), worst.end());
  std::size_t chosen = own.size();
  for (std::size_t index = 0; index < own.size(); ++index) {
    if (worst[index] == best && own[index].finishes) {
      chosen = index;
      break;
    }
  }
  if (chosen == own.size()) {
    for (std::size_t index = 0; index < own.size(); ++index) {
      if (worst[index] == best && own[index].fallback) {
        chosen = index;
        break;
      }
    }
  }
  if (chosen == own.size()) {
    for (std::size_t index = 0; index < own.size(); ++index) {
      if (worst[index] == best) {
        chosen = index;
        break;
      }
    }
  }
  decision.action = own[chosen].action;
  decision.worst_outcome = worst[chosen];
  decision.overrode_fallback = !(decision.action == safe_fallback);
  return decision;
}

}  // namespace genbot_run4
