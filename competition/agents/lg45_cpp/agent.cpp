#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include "../../../references/run4_cpp_runtime/features.hpp"
#include "../../../references/run4_cpp_runtime/protocol.hpp"
#include "../../../references/run4_cpp_runtime/tactical.hpp"
#include "lg45_runtime.hpp"

namespace {

lg45::Kernel configured_kernel() {
  const char* raw = std::getenv("LG45_KERNEL");
  if (raw == nullptr || std::string(raw) == "auto") return lg45::Kernel::kAuto;
  const std::string value(raw);
  if (value == "avx512" || value == "vnni") return lg45::Kernel::kAvx512Vnni;
  if (value == "avx2") return lg45::Kernel::kAvx2;
  if (value == "scalar") return lg45::Kernel::kScalar;
  throw std::runtime_error("LG45_KERNEL must be auto|avx512|avx2|scalar");
}

int configured_exit() {
  const char* raw = std::getenv("LG45_EXIT");
  if (raw == nullptr) return 7;
  const int value = std::stoi(raw);
  if (value != 7 && value != 9 && value != 11) {
    throw std::runtime_error("LG45_EXIT must be 7, 9, or 11");
  }
  return value;
}

std::string configured_weights() {
  const char* raw = std::getenv("LG45_WEIGHTS");
  return raw == nullptr ? "weights-random-q8.bin" : std::string(raw);
}

class LG45PublicHistory {
 public:
  LG45PublicHistory();
  void observe(const genbot_run4::Observation& frame);
  const genbot_run4::HistoryState& exposed() const { return exposed_; }
  void write_grouped_history(lg45::ActorInput* input) const;

 private:
  static bool visible(std::int32_t type) {
    return type != genbot_run4::kTypeFog &&
           type != genbot_run4::kTypeStructureInFog;
  }
  void refresh_exposed();
  void initialize(const genbot_run4::Observation& frame);
  void update(const genbot_run4::Observation& frame);

  std::vector<std::int32_t> own_deltas_;
  std::vector<std::int32_t> enemy_deltas_;
  std::array<std::int32_t, lg45::kCells> last_own_{};
  std::array<std::int32_t, lg45::kCells> last_enemy_{};
  std::array<std::int32_t, 4 * lg45::kScoreboardWindow> scoreboard_{};
  std::array<std::uint8_t, lg45::kScoreboardWindow> scoreboard_valid_{};
  genbot_run4::HistoryState exposed_;
  int delta_cursor_ = 0, delta_count_ = 0;
  int scoreboard_cursor_ = 0, scoreboard_count_ = 0;
  int active_cells_ = 1;
  bool initialized_ = false;
};

LG45PublicHistory::LG45PublicHistory()
    : own_deltas_(static_cast<std::size_t>(lg45::kSpatialRingTurns * lg45::kCells), 0),
      enemy_deltas_(static_cast<std::size_t>(lg45::kSpatialRingTurns * lg45::kCells), 0) {
  exposed_.configure(lg45::kHistoryPlanes, lg45::kScoreboardWindow);
}

void LG45PublicHistory::refresh_exposed() {
  // Stream the delta rings once, lag-outer, instead of per-cell random
  // strides across the 2x2 MB rings. Integer sums are exact, so every
  // exposed plane matches the per-cell formulation bit for bit.
  std::fill_n(exposed_.own_army_deltas.begin(), 4 * lg45::kCells, 0);
  std::fill_n(exposed_.enemy_army_deltas.begin(), 4 * lg45::kCells, 0);
  std::array<std::int64_t, static_cast<std::size_t>(8) * lg45::kCells> own_sums{};
  std::array<std::int64_t, static_cast<std::size_t>(8) * lg45::kCells> enemy_sums{};
  const int available = std::min(delta_count_, lg45::kSpatialRingTurns);
  for (int lag = 0; lag < available; ++lag) {
    const int slot = (delta_cursor_ - 1 - lag + lg45::kSpatialRingTurns) %
                     lg45::kSpatialRingTurns;
    const std::int32_t* own_row = own_deltas_.data() +
        static_cast<std::size_t>(slot) * lg45::kCells;
    const std::int32_t* enemy_row = enemy_deltas_.data() +
        static_cast<std::size_t>(slot) * lg45::kCells;
    if (lag < 4) {
      std::copy_n(own_row, lg45::kCells,
                  exposed_.own_army_deltas.begin() +
                      static_cast<std::ptrdiff_t>(lag * lg45::kCells));
      std::copy_n(enemy_row, lg45::kCells,
                  exposed_.enemy_army_deltas.begin() +
                      static_cast<std::ptrdiff_t>(lag * lg45::kCells));
    } else {
      const int window = lg45::window_of_lag(lag);
      std::int64_t* own_target = own_sums.data() +
          static_cast<std::size_t>(window) * lg45::kCells;
      std::int64_t* enemy_target = enemy_sums.data() +
          static_cast<std::size_t>(window) * lg45::kCells;
      for (int cell = 0; cell < lg45::kCells; ++cell) {
        own_target[cell] += own_row[cell];
        enemy_target[cell] += enemy_row[cell];
      }
    }
  }
  for (int window = 0; window < 8; ++window) {
    const int plane = 4 + window;
    for (int cell = 0; cell < lg45::kCells; ++cell) {
      exposed_.own_army_deltas[static_cast<std::size_t>(plane * lg45::kCells + cell)] =
          static_cast<std::int32_t>(own_sums[
              static_cast<std::size_t>(window) * lg45::kCells + cell]);
      exposed_.enemy_army_deltas[static_cast<std::size_t>(plane * lg45::kCells + cell)] =
          static_cast<std::int32_t>(enemy_sums[
              static_cast<std::size_t>(window) * lg45::kCells + cell]);
    }
  }
  std::fill(exposed_.opponent_army.begin(), exposed_.opponent_army.end(), 0);
  std::fill(exposed_.opponent_land.begin(), exposed_.opponent_land.end(), 0);
  std::fill(exposed_.temporal_valid.begin(), exposed_.temporal_valid.end(), 0U);
  const int left_padding = lg45::kScoreboardWindow - scoreboard_count_;
  for (int position = left_padding; position < lg45::kScoreboardWindow; ++position) {
    const int logical = position - left_padding;
    const int physical = (scoreboard_cursor_ - scoreboard_count_ + logical +
                          lg45::kScoreboardWindow) % lg45::kScoreboardWindow;
    exposed_.opponent_army[static_cast<std::size_t>(position)] = scoreboard_[
        static_cast<std::size_t>(lg45::kScoreboardWindow + physical)];
    exposed_.opponent_land[static_cast<std::size_t>(position)] = scoreboard_[
        static_cast<std::size_t>(3 * lg45::kScoreboardWindow + physical)];
    exposed_.temporal_valid[static_cast<std::size_t>(position)] =
        scoreboard_valid_[static_cast<std::size_t>(physical)];
  }
}

void LG45PublicHistory::initialize(const genbot_run4::Observation& frame) {
  active_cells_ = std::max(frame.height * frame.width, 1);
  for (int row = 0; row < frame.height; ++row) {
    for (int col = 0; col < frame.width; ++col) {
      const int source = frame.exact_index(row, col);
      const int cell = genbot_run4::canvas_index(row, col);
      const std::int32_t owner = frame.owner_grid[static_cast<std::size_t>(source)];
      last_own_[static_cast<std::size_t>(cell)] =
          owner == genbot_run4::kOwnerMe ? frame.army_grid[static_cast<std::size_t>(source)] : 0;
      last_enemy_[static_cast<std::size_t>(cell)] =
          visible(frame.type_grid[static_cast<std::size_t>(source)]) &&
                  owner == genbot_run4::kOwnerOpp
              ? frame.army_grid[static_cast<std::size_t>(source)]
              : 0;
    }
  }
  scoreboard_[0] = frame.my_army;
  scoreboard_[lg45::kScoreboardWindow] = frame.opp_army;
  scoreboard_[2 * lg45::kScoreboardWindow] = frame.my_land;
  scoreboard_[3 * lg45::kScoreboardWindow] = frame.opp_land;
  scoreboard_valid_[0] = 1U;
  scoreboard_cursor_ = 1;
  scoreboard_count_ = 1;
  initialized_ = true;
}

void LG45PublicHistory::update(const genbot_run4::Observation& frame) {
  std::array<std::int32_t, lg45::kCells> own_delta{};
  std::array<std::int32_t, lg45::kCells> enemy_delta{};
  for (int cell = 0; cell < lg45::kCells; ++cell) {
    own_delta[static_cast<std::size_t>(cell)] = -last_own_[static_cast<std::size_t>(cell)];
  }
  for (int row = 0; row < frame.height; ++row) {
    for (int col = 0; col < frame.width; ++col) {
      const int source = frame.exact_index(row, col);
      const int cell = genbot_run4::canvas_index(row, col);
      const std::int32_t owner = frame.owner_grid[static_cast<std::size_t>(source)];
      const std::int32_t own_now = owner == genbot_run4::kOwnerMe
          ? frame.army_grid[static_cast<std::size_t>(source)] : 0;
      own_delta[static_cast<std::size_t>(cell)] =
          own_now - last_own_[static_cast<std::size_t>(cell)];
      last_own_[static_cast<std::size_t>(cell)] = own_now;
      if (visible(frame.type_grid[static_cast<std::size_t>(source)])) {
        const std::int32_t enemy_now = owner == genbot_run4::kOwnerOpp
            ? frame.army_grid[static_cast<std::size_t>(source)] : 0;
        enemy_delta[static_cast<std::size_t>(cell)] =
            enemy_now - last_enemy_[static_cast<std::size_t>(cell)];
        last_enemy_[static_cast<std::size_t>(cell)] = enemy_now;
      }
    }
  }
  for (int cell = 0; cell < lg45::kCells; ++cell) {
    const std::size_t index = static_cast<std::size_t>(
        delta_cursor_ * lg45::kCells + cell);
    own_deltas_[index] = own_delta[static_cast<std::size_t>(cell)];
    enemy_deltas_[index] = enemy_delta[static_cast<std::size_t>(cell)];
  }
  delta_cursor_ = (delta_cursor_ + 1) % lg45::kSpatialRingTurns;
  delta_count_ = std::min(delta_count_ + 1, lg45::kSpatialRingTurns);
  const int slot = scoreboard_cursor_;
  scoreboard_[static_cast<std::size_t>(slot)] = frame.my_army;
  scoreboard_[static_cast<std::size_t>(lg45::kScoreboardWindow + slot)] = frame.opp_army;
  scoreboard_[static_cast<std::size_t>(2 * lg45::kScoreboardWindow + slot)] = frame.my_land;
  scoreboard_[static_cast<std::size_t>(3 * lg45::kScoreboardWindow + slot)] = frame.opp_land;
  scoreboard_valid_[static_cast<std::size_t>(slot)] = 1U;
  scoreboard_cursor_ = (scoreboard_cursor_ + 1) % lg45::kScoreboardWindow;
  scoreboard_count_ = std::min(scoreboard_count_ + 1, lg45::kScoreboardWindow);
}

void LG45PublicHistory::observe(const genbot_run4::Observation& frame) {
  if (!initialized_) initialize(frame);
  else update(frame);
  refresh_exposed();
}

void LG45PublicHistory::write_grouped_history(lg45::ActorInput* input) const {
  const int left_padding = lg45::kScoreboardWindow - scoreboard_count_;
  for (int position = left_padding; position < lg45::kScoreboardWindow;
       ++position) {
    const int logical = position - left_padding;
    const int physical = (scoreboard_cursor_ - scoreboard_count_ + logical +
                          lg45::kScoreboardWindow) % lg45::kScoreboardWindow;
    if (scoreboard_valid_[static_cast<std::size_t>(physical)] == 0U) continue;
    for (int series = 0; series < lg45::kHistorySeries; ++series) {
      for (int player = 0; player < 2; ++player) {
        const std::size_t source = static_cast<std::size_t>(
            (series * 2 + player) * lg45::kScoreboardWindow + physical);
        const std::size_t target = static_cast<std::size_t>(
            player * lg45::kScoreboardWindow + position);
        const float raw = static_cast<float>(scoreboard_[source]);
        input->history[static_cast<std::size_t>(series)][target] =
            series == 0 ? std::log1p(raw) / std::log(2000.0F)
                        : raw / static_cast<float>(active_cells_);
      }
    }
  }
}

lg45::ActorInput translate(const genbot_run4::ActorInputs& source,
                           const LG45PublicHistory& history, int turn) {
  if (source.plane_count != lg45::kPlanes ||
      source.temporal_window != lg45::kScoreboardWindow) {
    throw std::runtime_error(
        "public feature ABI did not produce LG-45-v2 K12/T1200 shape");
  }
  lg45::ActorInput result;
  result.turn = turn;
  if (source.planes.size() != result.planes.size()) {
    throw std::runtime_error("public feature planes do not match LG-45 shape");
  }
  std::copy(source.planes.begin(), source.planes.end(), result.planes.begin());
  std::copy(source.move_mask.begin(), source.move_mask.end(),
            result.move_legal.begin());
  std::copy(source.build_mask.begin(), source.build_mask.end(),
            result.build_legal.begin());
  history.write_grouped_history(&result);
  return result;
}

genbot_run4::Action legal_fallback(const lg45::ActorInput& input) {
  for (int channel = 0; channel < 8; ++channel) {
    for (int cell = 0; cell < lg45::kCells; ++cell) {
      if (input.move_legal[static_cast<std::size_t>(channel * lg45::kCells + cell)] != 0U) {
        return genbot_run4::Action{0, cell / lg45::kBoard, cell % lg45::kBoard,
                                   channel % 4, channel / 4};
      }
    }
  }
  for (int cell = 0; cell < lg45::kCells; ++cell) {
    if (input.build_legal[static_cast<std::size_t>(cell)] != 0U) {
      return genbot_run4::Action{2, cell / lg45::kBoard, cell % lg45::kBoard, 0, 0};
    }
  }
  return genbot_run4::kPass;
}

genbot_run4::Action decode(const lg45::ActorOutput& output,
                           const lg45::ActorInput& input) {
  float best = output.type_logits[2];
  genbot_run4::Action action = genbot_run4::kPass;
  if (!std::isfinite(best)) return legal_fallback(input);
  for (int cell = 0; cell < lg45::kCells; ++cell) {
    const float build = output.type_logits[1] +
                        output.build_logits[static_cast<std::size_t>(cell)];
    if (input.build_legal[static_cast<std::size_t>(cell)] != 0U &&
        std::isfinite(build) && build > best) {
      best = build;
      action = genbot_run4::Action{2, cell / lg45::kBoard,
                                    cell % lg45::kBoard, 0, 0};
    }
    for (int direction = 0; direction < 4; ++direction) {
      for (int split = 0; split < 2; ++split) {
        const int channel = 4 * split + direction;
        if (input.move_legal[static_cast<std::size_t>(
                channel * lg45::kCells + cell)] == 0U) continue;
        const std::size_t logit_index = static_cast<std::size_t>(
            (cell * 4 + direction) * 2 + split);
        const float move = output.type_logits[0] + output.move_logits[logit_index];
        if (std::isfinite(move) && move > best) {
          best = move;
          action = genbot_run4::Action{0, cell / lg45::kBoard,
                                        cell % lg45::kBoard, direction, split};
        }
      }
    }
  }
  return action;
}

void write_action(const genbot_run4::Action& action) {
  std::cout << action.kind << ' ' << action.row << ' ' << action.col << ' '
            << action.direction << ' ' << action.split << '\n' << std::flush;
}

}  // namespace

int main() {
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);
  try {
    int player_id = 0;
    int height = 0;
    int width = 0;
    if (!genbot_run4::read_handshake(std::cin, &player_id, &height, &width)) {
      std::cerr << "[lg45-agent] malformed or unsupported handshake\n";
      return 2;
    }
    lg45::Model model(configured_weights());
    const int exit_blocks = configured_exit();
    const lg45::Kernel kernel = configured_kernel();
    genbot_run4::MemoryState memory;
    LG45PublicHistory history;
    while (true) {
      genbot_run4::Observation observation;
      const genbot_run4::FrameRead status = genbot_run4::read_observation(
          std::cin, player_id, height, width, &observation);
      if (status == genbot_run4::FrameRead::kEnd) break;
      if (status != genbot_run4::FrameRead::kValid) {
        write_action(genbot_run4::kPass);
        if (status == genbot_run4::FrameRead::kIncomplete) break;
        continue;
      }
      memory.observe(observation);
      history.observe(observation);
      const genbot_run4::ActorInputs features =
          genbot_run4::build_actor_inputs(observation, memory,
                                          history.exposed());
      const lg45::ActorInput input =
          translate(features, history, observation.turn);
      const genbot_run4::Action raw_action =
          decode(model.forward(input, exit_blocks, kernel), input);
      write_action(genbot_run4::resolve_tactical_action(
                       observation, memory, features, raw_action)
                       .action);
    }
    return 0;
  } catch (const std::exception& exception) {
    std::cerr << "[lg45-agent] " << exception.what() << '\n';
    return 2;
  }
}
