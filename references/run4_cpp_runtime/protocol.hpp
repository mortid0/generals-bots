#pragma once

#include <charconv>
#include <cstdint>
#include <istream>
#include <limits>
#include <string>
#include <system_error>
#include <vector>

#include "state.hpp"

namespace genbot_run4 {

inline bool parse_integer_line(const std::string& line, std::size_t expected,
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

inline GridReadResult read_grid(std::istream& input, int height, int width,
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

inline bool read_handshake(std::istream& input, int* player_id, int* height,
                           int* width) {
  std::string line;
  std::vector<std::int32_t> fields;
  if (!std::getline(input, line) || !parse_integer_line(line, 3U, &fields)) {
    return false;
  }
  *player_id = fields[0];
  *height = fields[1];
  *width = fields[2];
  return (*player_id == 0 || *player_id == 1) && *height >= 1 &&
         *height <= kBoardSize && *width >= 1 && *width <= kBoardSize;
}

enum class FrameRead { kEnd, kValid, kInvalid, kIncomplete };

inline FrameRead read_observation(std::istream& input, int player_id,
                                  int height, int width,
                                  Observation* observation) {
  std::string line;
  if (!std::getline(input, line)) return FrameRead::kEnd;
  std::vector<std::int32_t> fields;
  const bool scalar_parsed = parse_integer_line(line, 5U, &fields);
  *observation = Observation{};
  observation->player_id = player_id;
  observation->height = height;
  observation->width = width;
  if (scalar_parsed) {
    observation->turn = fields[0];
    observation->my_land = fields[1];
    observation->my_army = fields[2];
    observation->opp_land = fields[3];
    observation->opp_army = fields[4];
  }
  const GridReadResult type =
      read_grid(input, height, width, kTypeFog, kTypeStructureInFog,
                &observation->type_grid);
  const GridReadResult owner =
      read_grid(input, height, width, kOwnerNeutral, kOwnerOpp,
                &observation->owner_grid);
  const GridReadResult army =
      read_grid(input, height, width, 0,
                std::numeric_limits<std::int32_t>::max(),
                &observation->army_grid);
  const bool complete = type.complete && owner.complete && army.complete;
  const bool scalars_valid =
      scalar_parsed && observation->turn >= 0 && observation->my_land >= 0 &&
      observation->my_army >= 0 && observation->opp_land >= 0 &&
      observation->opp_army >= 0;
  if (!complete) return FrameRead::kIncomplete;
  if (!scalars_valid || !type.valid || !owner.valid || !army.valid) {
    return FrameRead::kInvalid;
  }
  return FrameRead::kValid;
}

}  // namespace genbot_run4
