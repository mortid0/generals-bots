#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#ifdef __linux__
#include <sched.h>
#include <sys/resource.h>
#endif

#include "agent.hpp"

namespace {

int positive_argument(const char* text, const char* name) {
  char* end = nullptr;
  const long value = std::strtol(text, &end, 10);
  if (end == text || *end != '\0' || value < 1 || value > 100000) {
    throw std::runtime_error(std::string(name) + " must be in 1..100000");
  }
  return static_cast<int>(value);
}

genbot_run4::Observation observation_for(int turn) {
  genbot_run4::Observation frame;
  frame.player_id = 0;
  frame.height = genbot_run4::kBoardSize;
  frame.width = genbot_run4::kBoardSize;
  frame.turn = turn;
  frame.my_land = 12;
  frame.my_army = 97 + turn / 50;
  frame.opp_land = 11;
  frame.opp_army = 83 + turn / 50;
  frame.type_grid.assign(genbot_run4::kCells, genbot_run4::kTypePlain);
  frame.owner_grid.assign(genbot_run4::kCells, genbot_run4::kOwnerNeutral);
  frame.army_grid.assign(genbot_run4::kCells, 1);
  for (int row = 0; row < genbot_run4::kBoardSize; ++row) {
    for (int col = 0; col < genbot_run4::kBoardSize; ++col) {
      const int cell = genbot_run4::canvas_index(row, col);
      if ((row * 7 + col * 11) % 41 == 0 && !(row == 2 && col == 2)) {
        frame.type_grid[static_cast<std::size_t>(cell)] =
            genbot_run4::kTypeMountain;
        frame.army_grid[static_cast<std::size_t>(cell)] = 0;
      } else if (row >= 12 && col >= 11) {
        frame.type_grid[static_cast<std::size_t>(cell)] =
            genbot_run4::kTypeFog;
        frame.army_grid[static_cast<std::size_t>(cell)] = 0;
      }
    }
  }
  const int general = genbot_run4::canvas_index(2, 2);
  frame.type_grid[static_cast<std::size_t>(general)] =
      genbot_run4::kTypeGeneral;
  frame.owner_grid[static_cast<std::size_t>(general)] =
      genbot_run4::kOwnerMe;
  frame.army_grid[static_cast<std::size_t>(general)] = 63 + turn / 20;
  for (int col = 3; col < 14; ++col) {
    const int cell = genbot_run4::canvas_index(2, col);
    if (frame.type_grid[static_cast<std::size_t>(cell)] ==
        genbot_run4::kTypeMountain) {
      continue;
    }
    frame.owner_grid[static_cast<std::size_t>(cell)] =
        genbot_run4::kOwnerMe;
    frame.army_grid[static_cast<std::size_t>(cell)] = 3 + (col % 9);
  }
  return frame;
}

double percentile(const std::vector<double>& sorted, double fraction) {
  const std::size_t rank = static_cast<std::size_t>(
      std::ceil(fraction * static_cast<double>(sorted.size())));
  return sorted[std::max<std::size_t>(1U, rank) - 1U];
}

int affinity_cpu_count() {
#ifdef __linux__
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) == 0) return CPU_COUNT(&set);
#endif
  return -1;
}

std::int64_t peak_rss_bytes() {
#ifdef __linux__
  // ru_maxrss survives execve and can therefore contain the high-water mark
  // of a large Python/JAX parent. VmHWM belongs to this fresh address space.
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    if (line.rfind("VmHWM:", 0) != 0) continue;
    std::istringstream fields(line.substr(6));
    std::int64_t kib = 0;
    std::string unit;
    if ((fields >> kib >> unit) && kib > 0 && unit == "kB") {
      return kib * 1024;
    }
  }
  struct rusage usage {};
  if (getrusage(RUSAGE_SELF, &usage) == 0) {
    return static_cast<std::int64_t>(usage.ru_maxrss) * 1024;
  }
#endif
  return -1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc > 4) {
    std::cerr << "usage: run4-benchmark ACTOR_V2.bin [iterations] [warmup]\n";
    return 2;
  }
  try {
    const int iterations = argc >= 3 ? positive_argument(argv[2], "iterations")
                                     : 200;
    const int warmup = argc >= 4 ? positive_argument(argv[3], "warmup") : 20;
    genbot_run4::Agent agent(0, genbot_run4::kBoardSize,
                             genbot_run4::kBoardSize, argv[1]);
    if (!agent.model().ready()) return 2;
    if (agent.model().config().embed_dim != 256 ||
        agent.model().config().depth != 6 ||
        agent.model().actor().metadata.parameter_count != 4920276ULL) {
      std::cerr << "[run4-benchmark] actor is not the 4.92M campaign model\n";
      return 2;
    }
    std::int64_t checksum = 0;
    for (int index = 0; index < warmup; ++index) {
      const auto evaluation = agent.evaluate(observation_for(index));
      checksum += evaluation.action.kind + evaluation.action.row +
                  evaluation.action.col + evaluation.action.direction +
                  evaluation.action.split;
    }
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(iterations));
    for (int index = 0; index < iterations; ++index) {
      const auto started = std::chrono::steady_clock::now();
      const auto evaluation = agent.evaluate(
          observation_for((warmup + index) % 1200));
      const auto finished = std::chrono::steady_clock::now();
      samples.push_back(std::chrono::duration<double, std::milli>(
                            finished - started)
                            .count());
      checksum += evaluation.action.kind + evaluation.action.row +
                  evaluation.action.col + evaluation.action.direction +
                  evaluation.action.split;
    }
    std::sort(samples.begin(), samples.end());
    const double mean =
        std::accumulate(samples.begin(), samples.end(), 0.0) /
        static_cast<double>(samples.size());
    const double p99 = percentile(samples, 0.99);
    const std::int64_t peak_rss = peak_rss_bytes();
    constexpr std::int64_t kRssLimitBytes = 2LL * 1024LL * 1024LL * 1024LL;
    std::cout << std::setprecision(9) << '{'
              << "\"format\":\"generals-bots.run4-native-benchmark\","
              << "\"version\":1,"
              << "\"deployment_compute\":\"float32\","
              << "\"dense_kernel\":\""
              << agent.model().deployment_kernel() << "\","
              << "\"affinity_cpu_count\":" << affinity_cpu_count() << ','
              << "\"parameter_count\":4920276,"
              << "\"estimated_macs_per_view\":"
              << genbot_run4::estimated_macs(agent.model().config()) << ','
              << "\"iterations\":" << iterations << ','
              << "\"warmup\":" << warmup << ','
              << "\"mean_ms\":" << mean << ','
              << "\"p50_ms\":" << percentile(samples, 0.50) << ','
              << "\"p95_ms\":" << percentile(samples, 0.95) << ','
              << "\"p99_ms\":" << p99 << ','
              << "\"max_ms\":" << samples.back() << ','
              << "\"target_ms\":100,"
              << "\"deadline_ms\":150,"
              << "\"target_eligible\":" << (p99 <= 100.0 ? "true" : "false")
              << ",\"deadline_eligible\":"
              << (p99 <= 150.0 ? "true" : "false") << ','
              << "\"peak_rss_source\":\"proc-self-status-vmhwm\","
              << "\"peak_rss_bytes\":" << peak_rss << ','
              << "\"rss_limit_bytes\":" << kRssLimitBytes << ','
              << "\"rss_eligible\":"
              << (peak_rss > 0 && peak_rss <= kRssLimitBytes ? "true"
                                                               : "false")
              << ','
              << "\"action_checksum\":" << checksum << "}\n";
    return 0;
  } catch (const std::exception& exception) {
    std::cerr << "[run4-benchmark] " << exception.what() << '\n';
    return 2;
  }
}
