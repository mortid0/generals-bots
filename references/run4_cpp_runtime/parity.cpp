#include <array>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "agent.hpp"
#include "protocol.hpp"

namespace {

template <class Values>
void write_numbers(const Values& values) {
  std::cout << '[';
  bool first = true;
  for (const auto& raw : values) {
    if (!first) std::cout << ',';
    first = false;
    std::cout << +raw;
  }
  std::cout << ']';
}

void write_report(const genbot_run4::Evaluation& evaluation,
                  const genbot_run4::HistoryState& history) {
  const genbot_run4::Action& action = evaluation.action;
  std::cout << std::setprecision(9) << '{';
  std::cout << "\"deployment_compute\":\"float32\",";
  std::cout << "\"planes\":";
  write_numbers(evaluation.inputs.planes);
  std::cout << ",\"scalars\":";
  write_numbers(evaluation.inputs.scalars);
  std::cout << ",\"temporal\":";
  write_numbers(evaluation.inputs.temporal);
  std::cout << ",\"temporal_valid\":";
  write_numbers(evaluation.inputs.temporal_valid);
  std::cout << ",\"move_mask\":";
  write_numbers(evaluation.inputs.move_mask);
  std::cout << ",\"build_mask\":";
  write_numbers(evaluation.inputs.build_mask);
  std::cout << ",\"active\":";
  write_numbers(evaluation.inputs.active);
  std::cout << ",\"history_last_own\":";
  write_numbers(history.last_own_army);
  std::cout << ",\"history_last_enemy\":";
  write_numbers(history.last_enemy_army);
  std::cout << ",\"history_own_deltas\":";
  write_numbers(history.own_army_deltas);
  std::cout << ",\"history_enemy_deltas\":";
  write_numbers(history.enemy_army_deltas);
  std::cout << ",\"history_opponent_army\":";
  write_numbers(history.opponent_army);
  std::cout << ",\"history_opponent_land\":";
  write_numbers(history.opponent_land);
  std::cout << ",\"move_logits\":";
  write_numbers(evaluation.outputs.move_logits);
  std::cout << ",\"build_logits\":";
  write_numbers(evaluation.outputs.build_logits);
  std::cout << ",\"type_logits\":";
  write_numbers(evaluation.outputs.type_logits);
  std::cout << ",\"value_logits\":";
  write_numbers(evaluation.outputs.value_logits);
  std::cout << ",\"value\":" << evaluation.outputs.value;
  const genbot_run4::Action& raw = evaluation.raw_action;
  std::cout << ",\"raw_action\":[" << raw.kind << ',' << raw.row << ','
            << raw.col << ',' << raw.direction << ',' << raw.split << ']';
  std::cout << ",\"tactical\":{";
  std::cout << "\"engaged\":"
            << (evaluation.tactical.engaged ? "true" : "false") << ',';
  std::cout << "\"overrode_fallback\":"
            << (evaluation.tactical.overrode_fallback ? "true" : "false")
            << ',';
  std::cout << "\"worst_outcome\":" << evaluation.tactical.worst_outcome
            << ',';
  std::cout << "\"own_candidate_count\":"
            << evaluation.tactical.own_candidate_count << ',';
  std::cout << "\"opponent_candidate_count\":"
            << evaluation.tactical.opponent_candidate_count << '}';
  std::cout << ",\"action\":[" << action.kind << ',' << action.row << ','
            << action.col << ',' << action.direction << ',' << action.split
            << ']';
  std::cout << ",\"used_model\":"
            << (evaluation.used_model ? "true" : "false") << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: run4-parity ACTOR_V2.bin < trajectory.txt\n";
    return 2;
  }
  int player_id = 0;
  int height = 0;
  int width = 0;
  if (!genbot_run4::read_handshake(std::cin, &player_id, &height, &width)) {
    std::cerr << "[run4-parity] malformed handshake\n";
    return 2;
  }
  genbot_run4::Agent agent(player_id, height, width, argv[1]);
  if (!agent.model().ready()) return 2;
  genbot_run4::Evaluation final;
  int frames = 0;
  while (true) {
    genbot_run4::Observation observation;
    const genbot_run4::FrameRead status = genbot_run4::read_observation(
        std::cin, player_id, height, width, &observation);
    if (status == genbot_run4::FrameRead::kEnd) break;
    if (status != genbot_run4::FrameRead::kValid) {
      std::cerr << "[run4-parity] invalid trajectory frame\n";
      return 2;
    }
    final = agent.evaluate(observation);
    ++frames;
  }
  if (frames == 0) {
    std::cerr << "[run4-parity] trajectory contains no frames\n";
    return 2;
  }
  write_report(final, agent.history());
  return 0;
}
