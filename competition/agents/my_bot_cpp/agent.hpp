#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <utility>

#include "model.hpp"
#include "tactical.hpp"

namespace genbot {

struct Evaluation {
  ActorInputs inputs;
  ActorOutputs raw_outputs;
  PolicyDistribution distribution;
  Action network_action = kPass;
  TacticalDecision tactical;
  Action final_action = kPass;
  bool used_model = false;
  // True only when expensive model inference was skipped for this frame.
  // Memory, features, the legal heuristic, and cheap tactical resolution
  // still run so deadline degradation does not discard forced finishes.
  bool budget_bypassed = false;
  bool budget_recovery_probe = false;
  bool budget_guard_active = false;
  double elapsed_ms = 0.0;
  double runtime_ema_ms = 0.0;
};

// The arena's ordinary per-turn deadline is 150 ms. Entering the guard at
// 60% leaves room for slower/contended arena cores; a guarded bot uses the
// sub-millisecond legal heuristic plus tactical resolver for 64 frames before
// one recovery probe.
// Only full model+tactical samples feed the EMA, so fast bypass frames cannot
// falsely claim that the expensive path recovered.
struct RuntimeBudgetConfig {
  double deadline_ms = 150.0;
  double enter_fraction = 0.60;
  double recovery_fraction = 0.45;
  double ema_alpha = 0.35;
  int minimum_full_samples = 2;
  int cooldown_frames = 64;

  static RuntimeBudgetConfig from_environment() {
    RuntimeBudgetConfig config;
    read_double("GENBOT_RUNTIME_DEADLINE_MS", 20.0, 10000.0,
                &config.deadline_ms);
    read_double("GENBOT_RUNTIME_ENTER_FRACTION", 0.10, 0.95,
                &config.enter_fraction);
    read_double("GENBOT_RUNTIME_RECOVERY_FRACTION", 0.05, 0.90,
                &config.recovery_fraction);
    read_double("GENBOT_RUNTIME_EMA_ALPHA", 0.01, 1.0,
                &config.ema_alpha);
    read_integer("GENBOT_RUNTIME_MIN_SAMPLES", 1, 100,
                 &config.minimum_full_samples);
    read_integer("GENBOT_RUNTIME_COOLDOWN_FRAMES", 1, 10000,
                 &config.cooldown_frames);
    if (config.recovery_fraction >= config.enter_fraction) {
      std::cerr << "[genbot] runtime recovery fraction must be below enter "
                   "fraction; using defaults\n";
      config.enter_fraction = 0.60;
      config.recovery_fraction = 0.45;
    }
    return config;
  }

 private:
  static void read_double(const char* name, double minimum, double maximum,
                          double* destination) {
    const char* text = std::getenv(name);
    if (text == nullptr) return;
    char* end = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !std::isfinite(value) ||
        value < minimum || value > maximum) {
      std::cerr << "[genbot] invalid " << name << "; using default\n";
      return;
    }
    *destination = value;
  }

  static void read_integer(const char* name, int minimum, int maximum,
                           int* destination) {
    const char* text = std::getenv(name);
    if (text == nullptr) return;
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < minimum || value > maximum) {
      std::cerr << "[genbot] invalid " << name << "; using default\n";
      return;
    }
    *destination = static_cast<int>(value);
  }
};

class Agent {
 public:
  using TimePoint = std::chrono::steady_clock::time_point;
  using MonotonicNow = std::function<TimePoint()>;

  Agent(int player_id, int height, int width,
        const std::string& explicit_weights = std::string(),
        RuntimeBudgetConfig budget_config =
            RuntimeBudgetConfig::from_environment(),
        MonotonicNow monotonic_now = MonotonicNow())
      : player_id_(player_id),
        height_(height),
        width_(width),
        budget_config_(budget_config),
        monotonic_now_(std::move(monotonic_now)) {
    if (!monotonic_now_) {
      monotonic_now_ = [] { return std::chrono::steady_clock::now(); };
    }
    // Weight loading is intentionally outside per-frame timing. A slow first
    // filesystem read cannot poison the runtime EMA or suppress frame zero.
    const char* configured = std::getenv("GENBOT_ACTOR_WEIGHTS");
    const std::string path = !explicit_weights.empty()
                                 ? explicit_weights
                                 : (configured != nullptr ? configured
                                                          : "weights.bin");
    std::string error;
    if (!model_.load(path, &error)) {
      std::cerr << "[genbot] actor disabled; legal heuristic fallback: "
                << error << '\n';
    }
    const char* ensemble = std::getenv("GENBOT_D4_ENSEMBLE");
    if (ensemble != nullptr) {
      const std::string requested(ensemble);
      if (requested == "1" || requested == "2" || requested == "4" ||
          requested == "8") {
        ensemble_size_ = std::stoi(requested);
      } else {
        std::cerr << "[genbot] GENBOT_D4_ENSEMBLE must be 1, 2, 4, or 8; "
                     "using 8\n";
      }
    }
  }

  Action act(const Observation& observation) {
    return evaluate(observation).final_action;
  }

  Evaluation evaluate(const Observation& observation) {
    const TimePoint started = monotonic_now_();
    memory_.observe(observation);
    Evaluation evaluation;
    evaluation.inputs = build_actor_inputs(observation, memory_);
    const Action heuristic = heuristic_action(observation, evaluation.inputs);

    const bool recovery_probe = guard_active_ && cooldown_remaining_ == 0;
    if (guard_active_ && !recovery_probe) {
      --cooldown_remaining_;
      evaluation.budget_bypassed = true;
      evaluation.network_action = heuristic;
      evaluation.tactical = resolve_tactical_action(
          observation, memory_, evaluation.inputs, heuristic);
      evaluation.final_action = evaluation.tactical.action;
      if (!action_legal_from_inputs(evaluation.final_action,
                                    evaluation.inputs)) {
        evaluation.final_action = heuristic;
      }
      finish_timing(&evaluation, started, false, false);
      return evaluation;
    }
    evaluation.budget_recovery_probe = recovery_probe;

    Action fallback = heuristic;
    if (model_.ready()) {
      evaluation.distribution = infer_policy(
          model_, evaluation.inputs, ensemble_size_, &evaluation.raw_outputs);
      if (inference_is_finite(evaluation)) {
        fallback = greedy_action(evaluation.distribution);
        evaluation.used_model = true;
      } else {
        std::cerr << "[genbot] non-finite inference; using heuristic\n";
      }
      if (evaluation.used_model &&
          !action_legal_from_inputs(fallback, evaluation.inputs)) {
        std::cerr << "[genbot] network emitted illegal action; using heuristic\n";
        fallback = heuristic;
      }
    }
    evaluation.network_action = fallback;
    evaluation.tactical = resolve_tactical_action(
        observation, memory_, evaluation.inputs, fallback);
    evaluation.final_action = evaluation.tactical.action;
    if (!action_legal_from_inputs(evaluation.final_action, evaluation.inputs)) {
      std::cerr << "[genbot] tactical action failed legality guard; using heuristic\n";
      evaluation.final_action = heuristic;
    }
    finish_timing(&evaluation, started, true, recovery_probe);
    return evaluation;
  }

  const MemoryState& memory() const { return memory_; }
  const ActorModel& model() const { return model_; }
  int ensemble_size() const { return ensemble_size_; }
  bool runtime_guard_active() const { return guard_active_; }
  double runtime_ema_ms() const { return runtime_ema_ms_; }
  int runtime_cooldown_remaining() const { return cooldown_remaining_; }

 private:
  void finish_timing(Evaluation* evaluation, TimePoint started,
                     bool full_path, bool recovery_probe) {
    const TimePoint finished = monotonic_now_();
    evaluation->elapsed_ms = std::max(
        0.0, std::chrono::duration<double, std::milli>(finished - started)
                 .count());
    if (full_path) {
      if (full_sample_count_ == 0) {
        runtime_ema_ms_ = evaluation->elapsed_ms;
      } else {
        runtime_ema_ms_ =
            budget_config_.ema_alpha * evaluation->elapsed_ms +
            (1.0 - budget_config_.ema_alpha) * runtime_ema_ms_;
      }
      ++full_sample_count_;

      const double enter_ms =
          budget_config_.deadline_ms * budget_config_.enter_fraction;
      const double recovery_ms =
          budget_config_.deadline_ms * budget_config_.recovery_fraction;
      if (recovery_probe) {
        if (evaluation->elapsed_ms <= recovery_ms) {
          guard_active_ = false;
          cooldown_remaining_ = 0;
        } else {
          guard_active_ = true;
          cooldown_remaining_ = budget_config_.cooldown_frames;
        }
      } else if (!guard_active_ &&
                 full_sample_count_ >= budget_config_.minimum_full_samples &&
                 runtime_ema_ms_ >= enter_ms) {
        guard_active_ = true;
        cooldown_remaining_ = budget_config_.cooldown_frames;
      }
    }
    evaluation->runtime_ema_ms = runtime_ema_ms_;
    evaluation->budget_guard_active = guard_active_;
  }

  static bool inference_is_finite(const Evaluation& evaluation) {
    for (float value : evaluation.raw_outputs.move_logits) {
      if (!std::isfinite(value)) return false;
    }
    for (float value : evaluation.raw_outputs.build_logits) {
      if (!std::isfinite(value)) return false;
    }
    for (float value : evaluation.raw_outputs.type_logits) {
      if (!std::isfinite(value)) return false;
    }
    for (float value : evaluation.distribution.type_logp) {
      if (std::isnan(value) || value == std::numeric_limits<float>::infinity()) {
        return false;
      }
    }
    for (std::size_t index = 0;
         index < evaluation.distribution.move_logp.size(); ++index) {
      const float value = evaluation.distribution.move_logp[index];
      if ((evaluation.inputs.move_mask[index] && !std::isfinite(value)) ||
          std::isnan(value) || value == std::numeric_limits<float>::infinity()) {
        return false;
      }
    }
    for (std::size_t index = 0;
         index < evaluation.distribution.build_logp.size(); ++index) {
      const float value = evaluation.distribution.build_logp[index];
      if ((evaluation.inputs.build_mask[index] && !std::isfinite(value)) ||
          std::isnan(value) || value == std::numeric_limits<float>::infinity()) {
        return false;
      }
    }
    return true;
  }

  static bool action_legal_from_inputs(const Action& action,
                                       const ActorInputs& inputs) {
    if (action.kind == 1) return true;
    if (!in_bounds_cell(action.row, action.col)) return false;
    const int cell = canvas_index(action.row, action.col);
    if (action.kind == 2) return inputs.build_mask[cell] != 0;
    if (action.kind != 0 || action.direction < 0 || action.direction >= 4 ||
        action.split < 0 || action.split >= 2) {
      return false;
    }
    const int channel = 4 * action.split + action.direction;
    return inputs.move_mask[channel * kCells + cell] != 0;
  }

  static Action heuristic_action(const Observation& observation,
                                 const ActorInputs& inputs) {
    Action first = kPass;
    Action best = kPass;
    bool have_first = false;
    std::int64_t best_score = -1;
    constexpr int dr[4] = {-1, 1, 0, 0};
    constexpr int dc[4] = {0, 0, -1, 1};
    for (int row = 0; row < observation.height; ++row) {
      for (int col = 0; col < observation.width; ++col) {
        const int exact = observation.exact_index(row, col);
        const int cell = canvas_index(row, col);
        if (observation.owner_grid[exact] != kOwnerMe) continue;
        const int source_army = observation.army_grid[exact];
        for (int direction = 0; direction < 4; ++direction) {
          if (!inputs.move_mask[direction * kCells + cell]) continue;
          const Action candidate{0, row, col, direction, 0};
          if (!have_first) {
            first = candidate;
            have_first = true;
          }
          const int dest_row = row + dr[direction];
          const int dest_col = col + dc[direction];
          const int dest_exact = observation.exact_index(dest_row, dest_col);
          const int target_army = observation.army_grid[dest_exact];
          if (source_army <= target_army + 1) continue;
          const int target_owner = observation.owner_grid[dest_exact];
          const int target_type = observation.type_grid[dest_exact];
          const bool opponent = target_owner == kOwnerOpp;
          const bool neutral_visible = target_owner == kOwnerNeutral &&
              target_type != kTypeFog &&
              target_type != kTypeStructureInFog;
          const bool expansion = opponent || neutral_visible;
          std::int64_t score = source_army;
          if (expansion) score *= 10;
          if (opponent) score *= 2;
          if (score > best_score) {
            best_score = score;
            best = candidate;
          }
        }
      }
    }
    if (best_score >= 0) return best;
    return have_first ? first : kPass;
  }

  int player_id_;
  int height_;
  int width_;
  int ensemble_size_ = 8;
  RuntimeBudgetConfig budget_config_;
  MonotonicNow monotonic_now_;
  bool guard_active_ = false;
  int cooldown_remaining_ = 0;
  int full_sample_count_ = 0;
  double runtime_ema_ms_ = 0.0;
  MemoryState memory_;
  ActorModel model_;
};

}  // namespace genbot
