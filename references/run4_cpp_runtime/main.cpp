#include <iostream>

#include "agent.hpp"
#include "protocol.hpp"

namespace {

void write_action(const genbot_run4::Action& action) {
  std::cout << action.kind << ' ' << action.row << ' ' << action.col << ' '
            << action.direction << ' ' << action.split << '\n'
            << std::flush;
}

}  // namespace

int main() {
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);
  int player_id = 0;
  int height = 0;
  int width = 0;
  if (!genbot_run4::read_handshake(std::cin, &player_id, &height, &width)) {
    std::cerr << "[genbot-run4] malformed or unsupported handshake\n";
    return 2;
  }
  genbot_run4::Agent agent(player_id, height, width);
  while (true) {
    genbot_run4::Observation observation;
    const genbot_run4::FrameRead status = genbot_run4::read_observation(
        std::cin, player_id, height, width, &observation);
    if (status == genbot_run4::FrameRead::kEnd) break;
    if (status != genbot_run4::FrameRead::kValid) {
      std::cerr << "[genbot-run4] malformed observation; emitting pass\n";
      write_action(genbot_run4::kPass);
      if (status == genbot_run4::FrameRead::kIncomplete) break;
      continue;
    }
    write_action(agent.act(observation));
  }
  return 0;
}
