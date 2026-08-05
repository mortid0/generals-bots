#include <charconv>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <system_error>
#include <vector>

#include "agent.hpp"

namespace {

bool parse_integer_line(const std::string& line, std::size_t expected,
                        std::vector<std::int32_t>* values) {
  values->clear();
  const char* cursor = line.data();
  const char* end = cursor + line.size();
  while (cursor < end) {
    while (cursor < end &&
           (*cursor == ' ' || *cursor == '\t' || *cursor == '\r')) {
      ++cursor;
    }
    if (cursor == end) break;
    std::int32_t value = 0;
    const auto parsed = std::from_chars(cursor, end, value, 10);
    if (parsed.ec != std::errc() || parsed.ptr == cursor) return false;
    if (parsed.ptr < end && *parsed.ptr != ' ' && *parsed.ptr != '\t' &&
        *parsed.ptr != '\r') {
      return false;
    }
    values->push_back(value);
    if (values->size() > expected) return false;
    cursor = parsed.ptr;
  }
  return values->size() == expected;
}

struct GridReadResult {
  bool complete = true;
  bool valid = true;
};

GridReadResult read_grid(std::istream& input, int height, int width,
                         int minimum, int maximum,
                         std::vector<std::int32_t>* grid) {
  GridReadResult result;
  grid->clear();
  grid->reserve(static_cast<std::size_t>(height * width));
  std::string line;
  std::vector<std::int32_t> row;
  for (int index = 0; index < height; ++index) {
    if (!std::getline(input, line)) {
      result.complete = false;
      result.valid = false;
      continue;
    }
    if (!parse_integer_line(line, static_cast<std::size_t>(width), &row)) {
      result.valid = false;
      continue;
    }
    for (std::int32_t value : row) {
      if (value < minimum || value > maximum) result.valid = false;
      grid->push_back(value);
    }
  }
  return result;
}

void write_action(const genbot::Action& action) {
  std::cout << action.kind << ' ' << action.row << ' ' << action.col << ' '
            << action.direction << ' ' << action.split << '\n'
            << std::flush;
}

}  // namespace

int main() {
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);

  std::string line;
  std::vector<std::int32_t> fields;
  if (!std::getline(std::cin, line)) return 0;
  if (!parse_integer_line(line, 3, &fields)) {
    std::cerr << "[genbot] malformed handshake\n";
    return 2;
  }
  const int player_id = fields[0];
  const int height = fields[1];
  const int width = fields[2];
  if ((player_id != 0 && player_id != 1) || height < 1 ||
      height > genbot::kBoardSize || width < 1 ||
      width > genbot::kBoardSize) {
    std::cerr << "[genbot] unsupported handshake values\n";
    return 2;
  }

  genbot::Agent agent(player_id, height, width);
  while (std::getline(std::cin, line)) {
    const bool scalar_parsed = parse_integer_line(line, 5, &fields);
    genbot::Observation observation;
    observation.player_id = player_id;
    observation.height = height;
    observation.width = width;
    if (scalar_parsed) {
      observation.turn = fields[0];
      observation.my_land = fields[1];
      observation.my_army = fields[2];
      observation.opp_land = fields[3];
      observation.opp_army = fields[4];
    }

    // A frame always owns exactly 3 * height grid lines. Consume every slot
    // even after finding an invalid row so the next scalar line remains
    // synchronized. EOF is the sole case where recovery is impossible.
    const GridReadResult type_result = read_grid(
        std::cin, height, width, genbot::kTypeFog,
        genbot::kTypeStructureInFog, &observation.type_grid);
    const GridReadResult owner_result = read_grid(
        std::cin, height, width, genbot::kOwnerNeutral,
        genbot::kOwnerOpp, &observation.owner_grid);
    const GridReadResult army_result = read_grid(
        std::cin, height, width, 0,
        std::numeric_limits<std::int32_t>::max(), &observation.army_grid);
    const bool complete = type_result.complete && owner_result.complete &&
                          army_result.complete;
    const bool valid_scalars =
        scalar_parsed && observation.turn >= 0 && observation.my_land >= 0 &&
        observation.my_army >= 0 && observation.opp_land >= 0 &&
        observation.opp_army >= 0;
    const bool valid = valid_scalars && type_result.valid &&
                       owner_result.valid && army_result.valid;
    if (!valid) {
      std::cerr << "[genbot] malformed or incomplete observation frame; "
                   "emitting pass\n";
      write_action(genbot::kPass);
      if (!complete) break;
      continue;
    }

    const genbot::Action action = agent.act(observation);
    write_action(action);
  }
  return 0;
}
