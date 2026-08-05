// Scriptable C++ parity surface.
//
//   parity memory-golden PATH
//     Replays the strict Stage1 text fixture and exits nonzero on mismatch.
//
//   parity dump WEIGHTS_PATH
//     Reads one ordinary handshake and one or more ordinary frames from stdin.
//     Each output section is one keyword followed by its indices/values on the
//     same line. Arrays are flat C-order (channel,row,col for planes/moves;
//     row,col otherwise). BEGIN_FRAME/END_FRAME delimit observations.
//
//   parity tactical-selftest
//     Verifies that the second preselected move still executes after the first
//     general capture and that mutual capture is scored as a draw.
//
//   parity tactical-batch
//     Reads the versioned, model-free wire/frame + full-memory + fallback
//     format documented by tactical_batch() and emits the complete resolver
//     decision for each case.
//
//   parity tactical-outcome-batch
//     Reads versioned TacticalState records with grouped joint actions and
//     emits the chosen first mover and predicted outcome for each joint.

#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "agent.hpp"

namespace {

class Tokens {
 public:
  explicit Tokens(const std::string& path) : input_(path) {}
  bool open() const { return input_.is_open(); }

  bool expect(const std::string& wanted) {
    std::string actual;
    return static_cast<bool>(input_ >> actual) && actual == wanted;
  }

  template <typename T>
  bool value(T* output) {
    return static_cast<bool>(input_ >> *output);
  }

  bool done() {
    std::string extra;
    return !(input_ >> extra);
  }

 private:
  std::ifstream input_;
};

bool read_grid(Tokens* tokens, const std::string& label, int height, int width,
               std::vector<std::int32_t>* result) {
  if (!tokens->expect(label)) return false;
  result->resize(static_cast<std::size_t>(height * width));
  for (std::int32_t& value : *result) {
    if (!tokens->value(&value)) return false;
  }
  return true;
}

template <typename Actual>
bool compare_grid(Tokens* tokens, const std::string& label, int height,
                  int width, const Actual& actual, int scenario, int step) {
  if (!tokens->expect(label)) return false;
  for (int row = 0; row < height; ++row) {
    for (int col = 0; col < width; ++col) {
      std::int32_t expected = 0;
      if (!tokens->value(&expected)) return false;
      const std::int32_t observed = static_cast<std::int32_t>(
          actual[genbot::canvas_index(row, col)]);
      if (observed != expected) {
        std::cerr << "memory mismatch scenario=" << scenario
                  << " step=" << step << " field=" << label
                  << " row=" << row << " col=" << col
                  << " got=" << observed << " expected=" << expected
                  << '\n';
        return false;
      }
    }
  }
  return true;
}

int memory_golden(const std::string& path) {
  Tokens tokens(path);
  if (!tokens.open()) {
    std::cerr << "cannot open memory golden: " << path << '\n';
    return 2;
  }
  int value = 0;
  int scenario_count = 0;
  if (!tokens.expect("STAGE1_GOLDEN") || !tokens.value(&value) || value != 1 ||
      !tokens.expect("WIRE_ABI_VERSION") || !tokens.value(&value) || value != 1 ||
      !tokens.expect("MEMORY_ABI_VERSION") || !tokens.value(&value) || value != 1 ||
      !tokens.expect("NEVER_SEEN") || !tokens.value(&value) ||
      value != genbot::kNeverSeen || !tokens.expect("SCENARIO_COUNT") ||
      !tokens.value(&scenario_count) || scenario_count < 0) {
    std::cerr << "invalid Stage1 golden header\n";
    return 2;
  }
  int total_steps = 0;
  for (int scenario = 0; scenario < scenario_count; ++scenario) {
    std::string name;
    int height = 0;
    int width = 0;
    int step_count = 0;
    if (!tokens.expect("SCENARIO") || !tokens.value(&name) ||
        !tokens.value(&height) || !tokens.value(&width) ||
        !tokens.value(&step_count) || height < 1 ||
        height > genbot::kBoardSize || width < 1 ||
        width > genbot::kBoardSize || step_count < 1) {
      std::cerr << "invalid scenario descriptor at " << scenario << '\n';
      return 2;
    }
    genbot::MemoryState memory;
    for (int step = 0; step < step_count; ++step) {
      int step_id = -1;
      std::string operation;
      std::string step_name;
      if (!tokens.expect("STEP") || !tokens.value(&step_id) || step_id != step ||
          !tokens.value(&operation) || !tokens.value(&step_name) ||
          !tokens.expect("FRAME")) {
        std::cerr << "invalid step descriptor in " << name << '\n';
        return 2;
      }
      genbot::Observation frame;
      frame.player_id = 0;
      frame.height = height;
      frame.width = width;
      if (!tokens.value(&frame.turn) || !tokens.value(&frame.my_land) ||
          !tokens.value(&frame.my_army) || !tokens.value(&frame.opp_land) ||
          !tokens.value(&frame.opp_army) ||
          !read_grid(&tokens, "TYPE", height, width, &frame.type_grid) ||
          !read_grid(&tokens, "OWNER", height, width, &frame.owner_grid) ||
          !read_grid(&tokens, "ARMY", height, width, &frame.army_grid)) {
        std::cerr << "invalid frame payload in " << name << '\n';
        return 2;
      }
      if (operation == "INIT" || operation == "RESET") {
        memory = genbot::MemoryState{};
        memory.observe(frame);
      } else if (operation == "UPDATE") {
        memory.observe(frame);
      } else if (operation != "RESUME") {
        std::cerr << "unknown memory operation " << operation << '\n';
        return 2;
      }
      if (!tokens.expect("EXPECTED") ||
          !compare_grid(&tokens, "INITIAL_MOUNTAINS", height, width,
                        memory.initial_mountains, scenario, step) ||
          !compare_grid(&tokens, "KNOWN_CASTLES", height, width,
                        memory.known_castles, scenario, step) ||
          !compare_grid(&tokens, "ENEMY_GENERAL", height, width,
                        memory.enemy_general, scenario, step) ||
          !compare_grid(&tokens, "LAST_OWNER", height, width,
                        memory.last_owner, scenario, step) ||
          !compare_grid(&tokens, "LAST_ARMY", height, width,
                        memory.last_army, scenario, step) ||
          !compare_grid(&tokens, "TURNS_SINCE_SEEN", height, width,
                        memory.turns_since_seen, scenario, step) ||
          !compare_grid(&tokens, "EVER_SEEN", height, width,
                        memory.ever_seen, scenario, step) ||
          !tokens.expect("END_STEP")) {
        std::cerr << "invalid expected memory payload in " << name << '\n';
        return 2;
      }
      ++total_steps;
    }
    if (!tokens.expect("END_SCENARIO")) {
      std::cerr << "missing END_SCENARIO for " << name << '\n';
      return 2;
    }
  }
  if (!tokens.expect("END_STAGE1_GOLDEN") || !tokens.done()) {
    std::cerr << "invalid Stage1 golden trailer\n";
    return 2;
  }
  std::cout << "MEMORY_GOLDEN_OK scenarios " << scenario_count
            << " steps " << total_steps << '\n';
  return 0;
}

bool read_wire_frame(std::istream& input, int player, int height, int width,
                     genbot::Observation* frame) {
  frame->player_id = player;
  frame->height = height;
  frame->width = width;
  if (!(input >> frame->turn >> frame->my_land >> frame->my_army >>
        frame->opp_land >> frame->opp_army)) {
    return false;
  }
  const int count = height * width;
  frame->type_grid.resize(static_cast<std::size_t>(count));
  frame->owner_grid.resize(static_cast<std::size_t>(count));
  frame->army_grid.resize(static_cast<std::size_t>(count));
  for (auto* grid : {&frame->type_grid, &frame->owner_grid, &frame->army_grid}) {
    for (std::int32_t& value : *grid) {
      if (!(input >> value)) return false;
    }
  }
  return true;
}

template <typename Values>
void dump_values(const std::string& label, const Values& values) {
  std::cout << label;
  for (const auto& value : values) {
    std::cout << ' ' << +value;
  }
  std::cout << '\n';
}

void dump_action(const std::string& label, const genbot::Action& action) {
  std::cout << label << ' ' << action.kind << ' ' << action.row << ' '
            << action.col << ' ' << action.direction << ' ' << action.split
            << '\n';
}

bool expect_stdin(const std::string& wanted) {
  std::string actual;
  if (!(std::cin >> actual) || actual != wanted) {
    std::cerr << "tactical batch expected " << wanted;
    if (std::cin) std::cerr << ", got " << actual;
    std::cerr << '\n';
    return false;
  }
  return true;
}

bool read_action(std::istream& input, genbot::Action* action) {
  return static_cast<bool>(input >> action->kind >> action->row >> action->col >>
                           action->direction >> action->split);
}

template <typename Array, typename Validator>
bool read_fixed_array(const std::string& label, Array* output,
                      Validator valid) {
  if (!expect_stdin(label)) return false;
  for (auto& item : *output) {
    int value = 0;
    if (!(std::cin >> value) || !valid(value)) {
      std::cerr << "invalid " << label << " value\n";
      return false;
    }
    item = static_cast<typename Array::value_type>(value);
  }
  return true;
}

bool read_memory(genbot::MemoryState* memory) {
  const auto bit = [](int value) { return value == 0 || value == 1; };
  const auto owner = [](int value) { return value >= 0 && value <= 2; };
  const auto army = [](int value) { return value >= 0; };
  const auto age = [](int value) {
    return value >= 0 && value <= genbot::kNeverSeen;
  };
  int initialized = 0;
  return expect_stdin("MEMORY") &&
         read_fixed_array("INITIAL_MOUNTAINS", &memory->initial_mountains,
                          bit) &&
         read_fixed_array("KNOWN_CASTLES", &memory->known_castles, bit) &&
         read_fixed_array("ENEMY_GENERAL", &memory->enemy_general, bit) &&
         read_fixed_array("LAST_OWNER", &memory->last_owner, owner) &&
         read_fixed_array("LAST_ARMY", &memory->last_army, army) &&
         read_fixed_array("TURNS_SINCE_SEEN", &memory->turns_since_seen,
                          age) &&
         read_fixed_array("EVER_SEEN", &memory->ever_seen, bit) &&
         expect_stdin("INITIALIZED") && (std::cin >> initialized) &&
         (initialized == 0 || initialized == 1) &&
         ((memory->initialized = initialized != 0), true) &&
         expect_stdin("END_MEMORY");
}

bool read_exact_grid(const std::string& label, int count, int minimum,
                     int maximum, std::vector<std::int32_t>* output) {
  if (!expect_stdin(label)) return false;
  output->resize(static_cast<std::size_t>(count));
  for (std::int32_t& item : *output) {
    int value = 0;
    if (!(std::cin >> value) || value < minimum || value > maximum) {
      std::cerr << "invalid " << label << " value\n";
      return false;
    }
    item = static_cast<std::int32_t>(value);
  }
  return true;
}

// Version 1 input grammar (all values are whitespace-separated ASCII ints):
//
//   STAGE11_TACTICAL_BATCH 1 CASE_COUNT n
//   CASE id seat height width
//   FRAME turn my_land my_army opp_land opp_army
//   TYPE <height*width> OWNER <height*width> ARMY <height*width>
//   MEMORY
//   INITIAL_MOUNTAINS <441 bits> KNOWN_CASTLES <441 bits>
//   ENEMY_GENERAL <441 bits> LAST_OWNER <441 owner codes>
//   LAST_ARMY <441 nonnegative ints> TURNS_SINCE_SEEN <441 [0,10000]>
//   EVER_SEEN <441 bits> INITIALIZED <bit> END_MEMORY
//   FALLBACK kind row col direction split END_CASE
//   ... END_STAGE11_TACTICAL_BATCH
//
// Every memory grid uses the padded 21x21 deployment canvas.  Frame grids use
// the exact handshake dimensions.  This intentionally bypasses both the actor
// model and MemoryState::observe: it tests the production tactical boundary
// with arbitrary valid continuation snapshots, including aged/fogged memory.
int tactical_batch() {
  int version = 0;
  int case_count = 0;
  if (!expect_stdin("STAGE11_TACTICAL_BATCH") || !(std::cin >> version) ||
      version != 1 || !expect_stdin("CASE_COUNT") ||
      !(std::cin >> case_count) || case_count < 1 || case_count > 100000) {
    std::cerr << "invalid Stage11 tactical batch header\n";
    return 2;
  }
  std::cout << "STAGE11_TACTICAL_RESULTS 1\nCASE_COUNT " << case_count
            << '\n';
  for (int index = 0; index < case_count; ++index) {
    int case_id = -1;
    int seat = -1;
    int height = 0;
    int width = 0;
    genbot::Observation frame;
    if (!expect_stdin("CASE") ||
        !(std::cin >> case_id >> seat >> height >> width) || case_id < 0 ||
        (seat != 0 && seat != 1) || height < 1 ||
        height > genbot::kBoardSize || width < 1 ||
        width > genbot::kBoardSize || !expect_stdin("FRAME") ||
        !(std::cin >> frame.turn >> frame.my_land >> frame.my_army >>
          frame.opp_land >> frame.opp_army) ||
        frame.turn < 0 || frame.my_land < 0 || frame.my_army < 0 ||
        frame.opp_land < 0 || frame.opp_army < 0) {
      std::cerr << "invalid tactical CASE descriptor at index " << index
                << '\n';
      return 2;
    }
    frame.player_id = seat;
    frame.height = height;
    frame.width = width;
    const int count = height * width;
    if (!read_exact_grid("TYPE", count, genbot::kTypeFog,
                         genbot::kTypeStructureInFog, &frame.type_grid) ||
        !read_exact_grid("OWNER", count, genbot::kOwnerNeutral,
                         genbot::kOwnerOpp, &frame.owner_grid) ||
        !read_exact_grid("ARMY", count, 0,
                         std::numeric_limits<std::int32_t>::max(),
                         &frame.army_grid)) {
      return 2;
    }
    genbot::MemoryState memory;
    genbot::Action fallback;
    if (!read_memory(&memory) || !expect_stdin("FALLBACK") ||
        !read_action(std::cin, &fallback) || !expect_stdin("END_CASE")) {
      std::cerr << "invalid tactical CASE payload at index " << index << '\n';
      return 2;
    }
    const genbot::ActorInputs inputs = genbot::build_actor_inputs(frame, memory);
    const genbot::TacticalDecision decision =
        genbot::resolve_tactical_action(frame, memory, inputs, fallback);
    std::cout << "RESULT " << case_id << '\n';
    dump_action("TACTICAL_ACTION", decision.action);
    std::cout << "TACTICAL_META " << decision.engaged << ' '
              << decision.overrode_fallback << ' ' << decision.worst_outcome
              << ' ' << decision.own_candidate_count << ' '
              << decision.opponent_candidate_count << '\n';
    std::cout << "END_RESULT " << case_id << '\n';
  }
  if (!expect_stdin("END_STAGE11_TACTICAL_BATCH")) return 2;
  std::string trailing;
  if (std::cin >> trailing) {
    std::cerr << "trailing tactical batch token " << trailing << '\n';
    return 2;
  }
  std::cout << "END_STAGE11_TACTICAL_RESULTS\n";
  return 0;
}

bool read_tactical_state(int height, int width, int turn, int winner,
                         genbot::TacticalState* state) {
  const auto bit = [](int value) { return value == 0 || value == 1; };
  const auto army = [](int value) { return value >= 0; };
  if (!read_fixed_array("ARMIES", &state->armies, army) ||
      !read_fixed_array("OWNERSHIP_0", &state->ownership[0], bit) ||
      !read_fixed_array("OWNERSHIP_1", &state->ownership[1], bit) ||
      !read_fixed_array("GENERALS", &state->generals, bit) ||
      !read_fixed_array("PASSABLE", &state->passable, bit) ||
      !read_fixed_array("KNOWN", &state->known, bit) ||
      !expect_stdin("GENERAL_POSITIONS")) {
    return false;
  }
  for (auto& position : state->general_positions) {
    for (int& coordinate : position) {
      if (!(std::cin >> coordinate) || coordinate < -1 ||
          coordinate >= genbot::kBoardSize) {
        std::cerr << "invalid GENERAL_POSITIONS value\n";
        return false;
      }
    }
  }
  state->height = height;
  state->width = width;
  state->turn = turn;
  state->winner = winner;
  return true;
}

// Version 1 input grammar groups many joints under one full TacticalState:
//
//   STAGE11_TACTICAL_OUTCOME_BATCH 1 STATE_COUNT n
//   STATE id height width turn winner
//   ARMIES <441> OWNERSHIP_0 <441 bits> OWNERSHIP_1 <441 bits>
//   GENERALS <441 bits> PASSABLE <441 bits> KNOWN <441 bits>
//   GENERAL_POSITIONS r0 c0 r1 c1
//   JOINT_COUNT m
//   JOINT id perspective <action0 fields> <action1 fields>
//   ... END_STATE
//   ... END_STAGE11_TACTICAL_OUTCOME_BATCH
//
// Output supplies determine_move_order as well as the public predictor result,
// making the engine's deliberate negative-index pass quirk directly testable.
int tactical_outcome_batch() {
  int version = 0;
  int state_count = 0;
  if (!expect_stdin("STAGE11_TACTICAL_OUTCOME_BATCH") ||
      !(std::cin >> version) || version != 1 ||
      !expect_stdin("STATE_COUNT") || !(std::cin >> state_count) ||
      state_count < 1 || state_count > 10000) {
    std::cerr << "invalid Stage11 tactical outcome header\n";
    return 2;
  }
  std::cout << "STAGE11_TACTICAL_OUTCOMES 1\nSTATE_COUNT " << state_count
            << '\n';
  std::size_t total_joints = 0;
  for (int state_index = 0; state_index < state_count; ++state_index) {
    int state_id = -1;
    int height = 0;
    int width = 0;
    int turn = 0;
    int winner = -1;
    if (!expect_stdin("STATE") ||
        !(std::cin >> state_id >> height >> width >> turn >> winner) ||
        state_id < 0 || height < 1 || height > genbot::kBoardSize ||
        width < 1 || width > genbot::kBoardSize || turn < 0 || winner < -1 ||
        winner > 1) {
      std::cerr << "invalid tactical STATE descriptor at index " << state_index
                << '\n';
      return 2;
    }
    genbot::TacticalState state;
    if (!read_tactical_state(height, width, turn, winner, &state) ||
        !expect_stdin("JOINT_COUNT")) {
      return 2;
    }
    int joint_count = 0;
    if (!(std::cin >> joint_count) || joint_count < 1 ||
        joint_count > 1000000 ||
        total_joints + static_cast<std::size_t>(joint_count) > 2000000U) {
      std::cerr << "invalid JOINT_COUNT\n";
      return 2;
    }
    total_joints += static_cast<std::size_t>(joint_count);
    std::cout << "STATE " << state_id << " JOINT_COUNT " << joint_count
              << '\n';
    for (int joint_index = 0; joint_index < joint_count; ++joint_index) {
      int joint_id = -1;
      int perspective = -1;
      std::array<genbot::Action, 2> actions;
      if (!expect_stdin("JOINT") ||
          !(std::cin >> joint_id >> perspective) || joint_id < 0 ||
          (perspective != 0 && perspective != 1) ||
          !read_action(std::cin, &actions[0]) ||
          !read_action(std::cin, &actions[1])) {
        std::cerr << "invalid JOINT at state " << state_id << " index "
                  << joint_index << '\n';
        return 2;
      }
      std::array<genbot::Action, 2> order_actions = actions;
      for (genbot::Action& action : order_actions) {
        if (action.kind == 2) action = genbot::kPass;
      }
      const int first = genbot::determine_move_order(state, order_actions);
      const int outcome = genbot::predict_outcome(state, actions, perspective);
      std::cout << "OUTCOME " << joint_id << ' ' << first << ' ' << outcome
                << '\n';
    }
    if (!expect_stdin("END_STATE")) return 2;
    std::cout << "END_STATE " << state_id << '\n';
  }
  if (!expect_stdin("END_STAGE11_TACTICAL_OUTCOME_BATCH")) return 2;
  std::string trailing;
  if (std::cin >> trailing) {
    std::cerr << "trailing tactical outcome token " << trailing << '\n';
    return 2;
  }
  std::cout << "END_STAGE11_TACTICAL_OUTCOMES joints " << total_joints << '\n';
  return 0;
}

int dump(const std::string& weights) {
  int player = 0;
  int height = 0;
  int width = 0;
  if (!(std::cin >> player >> height >> width) ||
      (player != 0 && player != 1) || height < 1 ||
      height > genbot::kBoardSize || width < 1 ||
      width > genbot::kBoardSize) {
    std::cerr << "dump requires a valid ordinary handshake on stdin\n";
    return 2;
  }
  genbot::Agent agent(player, height, width, weights);
  if (!agent.model().ready()) return 2;
  std::cout << std::setprecision(9) << std::scientific;
  int frame_index = 0;
  while (true) {
    genbot::Observation frame;
    if (!read_wire_frame(std::cin, player, height, width, &frame)) {
      if (std::cin.eof()) break;
      std::cerr << "malformed dump frame\n";
      return 2;
    }
    const genbot::Evaluation evaluation = agent.evaluate(frame);
    genbot::ModelTrace trace;
    const genbot::ActorOutputs traced =
        agent.model().forward(evaluation.inputs, &trace);
    (void)traced;
    std::cout << "BEGIN_FRAME " << frame_index << " TURN " << frame.turn
              << '\n';
    const genbot::MemoryState& memory = agent.memory();
    dump_values("MEMORY initial_mountains", memory.initial_mountains);
    dump_values("MEMORY known_castles", memory.known_castles);
    dump_values("MEMORY enemy_general", memory.enemy_general);
    dump_values("MEMORY last_owner", memory.last_owner);
    dump_values("MEMORY last_army", memory.last_army);
    dump_values("MEMORY turns_since_seen", memory.turns_since_seen);
    dump_values("MEMORY ever_seen", memory.ever_seen);
    for (int channel = 0; channel < genbot::kInputPlanes; ++channel) {
      std::cout << "PLANE " << channel << ' '
                << genbot::kChannelNames[channel];
      for (int cell = 0; cell < genbot::kCells; ++cell) {
        std::cout << ' ' << genbot::plane_at(evaluation.inputs, channel, cell);
      }
      std::cout << '\n';
    }
    for (int scalar = 0; scalar < genbot::kInputScalars; ++scalar) {
      std::cout << "SCALAR " << scalar << ' '
                << genbot::kScalarNames[scalar] << ' '
                << evaluation.inputs.scalars[scalar] << '\n';
    }
    dump_values("ACTIVE", evaluation.inputs.active);
    dump_values("BUILD_MASK", evaluation.inputs.build_mask);
    for (int channel = 0; channel < genbot::kMoveChannels; ++channel) {
      std::cout << "MOVE_MASK " << channel;
      for (int cell = 0; cell < genbot::kCells; ++cell) {
        std::cout << ' '
                  << +evaluation.inputs.move_mask[channel * genbot::kCells + cell];
      }
      std::cout << '\n';
    }
    dump_values("TRACE scalar_embedding", trace.scalar_embedding);
    dump_values("TRACE stem", trace.stem);
    for (int block = 0; block < 6; ++block) {
      dump_values("TRACE block_" + std::to_string(block), trace.blocks[block]);
    }
    dump_values("TRACE type_hidden", trace.type_hidden);
    dump_values("RAW_MOVE", evaluation.raw_outputs.move_logits);
    dump_values("RAW_BUILD", evaluation.raw_outputs.build_logits);
    dump_values("RAW_TYPE", evaluation.raw_outputs.type_logits);
    dump_values("LOGP_MOVE", evaluation.distribution.move_logp);
    dump_values("LOGP_BUILD", evaluation.distribution.build_logp);
    dump_values("LOGP_TYPE", evaluation.distribution.type_logp);
    dump_action("NETWORK_ACTION", evaluation.network_action);
    std::cout << "TACTICAL_META " << evaluation.tactical.engaged << ' '
              << evaluation.tactical.overrode_fallback << ' '
              << evaluation.tactical.worst_outcome << ' '
              << evaluation.tactical.own_candidate_count << ' '
              << evaluation.tactical.opponent_candidate_count << '\n';
    dump_action("TACTICAL_ACTION", evaluation.tactical.action);
    dump_action("FINAL_ACTION", evaluation.final_action);
    std::cout << "END_FRAME " << frame_index << '\n';
    ++frame_index;
  }
  if (frame_index == 0) {
    std::cerr << "dump requires at least one complete frame\n";
    return 2;
  }
  return 0;
}

int tactical_selftest() {
  genbot::TacticalState state;
  state.passable.fill(1);
  state.known.fill(1);
  state.turn = 799;
  state.general_positions[0] = {{1, 1}};
  state.general_positions[1] = {{1, 3}};
  state.generals[genbot::canvas_index(1, 1)] = 1;
  state.generals[genbot::canvas_index(1, 3)] = 1;
  state.ownership[0][genbot::canvas_index(1, 1)] = 1;
  state.ownership[0][genbot::canvas_index(1, 2)] = 1;
  state.ownership[1][genbot::canvas_index(1, 0)] = 1;
  state.ownership[1][genbot::canvas_index(1, 3)] = 1;
  state.armies[genbot::canvas_index(1, 1)] = 1;
  state.armies[genbot::canvas_index(1, 2)] = 10;
  state.armies[genbot::canvas_index(1, 0)] = 10;
  state.armies[genbot::canvas_index(1, 3)] = 1;
  const std::array<genbot::Action, 2> actions{{
      {0, 1, 2, 3, 0},
      {0, 1, 0, 3, 0},
  }};
  const int outcome = genbot::predict_outcome(state, actions, 0);
  if (outcome != genbot::kTacticalDraw) {
    std::cerr << "mutual capture expected draw, got " << outcome << '\n';
    return 2;
  }
  std::cout << "TACTICAL_SELFTEST_OK mutual_capture draw\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "memory-golden") {
    return memory_golden(argv[2]);
  }
  if (argc == 3 && std::string(argv[1]) == "dump") {
    return dump(argv[2]);
  }
  if (argc == 2 && std::string(argv[1]) == "tactical-selftest") {
    return tactical_selftest();
  }
  if (argc == 2 && std::string(argv[1]) == "tactical-batch") {
    return tactical_batch();
  }
  if (argc == 2 && std::string(argv[1]) == "tactical-outcome-batch") {
    return tactical_outcome_batch();
  }
  std::cerr << "usage: parity memory-golden PATH | dump WEIGHTS_PATH | "
               "tactical-selftest | tactical-batch | "
               "tactical-outcome-batch\n";
  return 2;
}
