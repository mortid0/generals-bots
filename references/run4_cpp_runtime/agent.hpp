#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

#include "model.hpp"
#include "tactical.hpp"

namespace genbot_run4 {

struct Evaluation {
  ActorInputs inputs;
  ActorOutputs outputs;
  PolicyDistribution distribution;
  Action raw_action = kPass;
  TacticalDecision tactical;
  Action action = kPass;
  bool used_model = false;
  double elapsed_ms = 0.0;
};

class Agent {
 public:
  Agent(int player_id, int height, int width,
        const std::string& explicit_weights = std::string())
      : player_id_(player_id), height_(height), width_(width) {
    const char* configured = std::getenv("GENBOT_RUN4_WEIGHTS");
    const std::string path = !explicit_weights.empty()
                                 ? explicit_weights
                                 : (configured != nullptr ? configured
                                                          : "weights-v2.bin");
    std::string error;
    if (model_.load(path, &error)) {
      history_.configure(model_.config().history_size,
                         model_.config().temporal_window);
    } else {
      // Keep state evolution valid even if the authenticated actor is absent.
      history_.configure(7, 512);
      std::cerr << "[genbot-run4] actor disabled; pass fallback: " << error
                << '\n';
    }
  }

  Action act(const Observation& observation) {
    return evaluate(observation).action;
  }

  Evaluation evaluate(const Observation& observation) {
    const auto started = std::chrono::steady_clock::now();
    memory_.observe(observation);
    history_.observe(observation);
    Evaluation result;
    result.inputs = build_actor_inputs(observation, memory_, history_);
    if (model_.ready()) {
        result.outputs = model_.forward(result.inputs);
      if (finite(result.outputs)) {
        result.distribution = make_distribution(result.outputs, result.inputs);
        result.raw_action = greedy_action(result.distribution);
        result.used_model = legal(result.raw_action, result.inputs);
      }
    }
    if (!result.used_model) result.raw_action = legal_fallback(result.inputs);
    result.tactical = resolve_tactical_action(
        observation, memory_, result.inputs, result.raw_action);
    result.action = result.tactical.action;
    if (!legal(result.action, result.inputs)) result.action = result.raw_action;
    const auto finished = std::chrono::steady_clock::now();
    result.elapsed_ms = std::chrono::duration<double, std::milli>(
                            finished - started)
                            .count();
    return result;
  }

  const ActorModel& model() const { return model_; }
  const MemoryState& memory() const { return memory_; }
  const HistoryState& history() const { return history_; }

 private:
  static bool finite(const ActorOutputs& output) {
    for (float value : output.move_logits) {
      if (!std::isfinite(value)) return false;
    }
    for (float value : output.build_logits) {
      if (!std::isfinite(value)) return false;
    }
    for (float value : output.type_logits) {
      if (!std::isfinite(value)) return false;
    }
    for (float value : output.value_logits) {
      if (!std::isfinite(value)) return false;
    }
    return std::isfinite(output.value);
  }

  static bool legal(const Action& action, const ActorInputs& inputs) {
    if (action.kind == 1) return true;
    if (action.row < 0 || action.row >= kBoardSize || action.col < 0 ||
        action.col >= kBoardSize) {
      return false;
    }
    const int cell = canvas_index(action.row, action.col);
    if (action.kind == 2) return inputs.build_mask[cell] != 0U;
    if (action.kind != 0 || action.direction < 0 || action.direction >= 4 ||
        action.split < 0 || action.split >= 2) {
      return false;
    }
    const int channel = 4 * action.split + action.direction;
    return inputs.move_mask[channel * kCells + cell] != 0U;
  }

  static Action legal_fallback(const ActorInputs& inputs) {
    for (int index = 0; index < kMoveChannels * kCells; ++index) {
      if (inputs.move_mask[static_cast<std::size_t>(index)] == 0U) continue;
      const int channel = index / kCells;
      const int cell = index % kCells;
      return Action{0, cell / kBoardSize, cell % kBoardSize, channel % 4,
                    channel / 4};
    }
    for (int cell = 0; cell < kCells; ++cell) {
      if (inputs.build_mask[static_cast<std::size_t>(cell)] != 0U) {
        return Action{2, cell / kBoardSize, cell % kBoardSize, 0, 0};
      }
    }
    return kPass;
  }

  int player_id_;
  int height_;
  int width_;
  MemoryState memory_;
  HistoryState history_;
  ActorModel model_;
};

}  // namespace genbot_run4
