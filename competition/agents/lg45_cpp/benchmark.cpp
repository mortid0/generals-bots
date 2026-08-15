#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __linux__
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

#include "lg45_runtime.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
  int iterations = 5;
  int warmup = 1;
  lg45::Kernel kernel = lg45::Kernel::kAuto;
  std::vector<int> exits{7, 9, 11};
  std::vector<int> turns{1, 200, 400, 795, 800, 850, 1199};
  bool pin = true;
  std::string weights;
};

int parse_positive(const std::string& text, const char* name) {
  std::size_t consumed = 0;
  const long value = std::stol(text, &consumed);
  if (consumed != text.size() || value < 1 || value > 100000) {
    throw std::runtime_error(std::string(name) + " must be in 1..100000");
  }
  return static_cast<int>(value);
}

std::vector<int> parse_list(const std::string& text, bool exits) {
  std::vector<int> result;
  std::istringstream stream(text);
  std::string field;
  while (std::getline(stream, field, ',')) {
    const int value = parse_positive(field, exits ? "exit" : "turn");
    if (exits && value != 7 && value != 9 && value != 11) {
      throw std::runtime_error("exit list accepts only 7,9,11");
    }
    if (!exits && value > 1199) throw std::runtime_error("turn exceeds 1199");
    result.push_back(value);
  }
  if (result.empty()) throw std::runtime_error("empty integer list");
  return result;
}

Options parse_options(int argc, char** argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string argument(argv[index]);
    auto value = [&](const char* name) -> std::string {
      if (++index >= argc) throw std::runtime_error(std::string(name) + " needs a value");
      return argv[index];
    };
    if (argument == "--iterations") {
      options.iterations = parse_positive(value("--iterations"), "iterations");
    } else if (argument == "--warmup") {
      options.warmup = parse_positive(value("--warmup"), "warmup");
    } else if (argument == "--exits") {
      options.exits = parse_list(value("--exits"), true);
    } else if (argument == "--turns") {
      options.turns = parse_list(value("--turns"), false);
    } else if (argument == "--kernel") {
      const std::string selected = value("--kernel");
      if (selected == "auto") options.kernel = lg45::Kernel::kAuto;
      else if (selected == "avx512" || selected == "vnni") {
        options.kernel = lg45::Kernel::kAvx512Vnni;
      } else if (selected == "avx2") options.kernel = lg45::Kernel::kAvx2;
      else if (selected == "scalar") options.kernel = lg45::Kernel::kScalar;
      else throw std::runtime_error("kernel must be auto|avx512|avx2|scalar");
    } else if (argument == "--weights") {
      options.weights = value("--weights");
    } else if (argument == "--no-pin") {
      options.pin = false;
    } else if (argument == "--help") {
      std::cout << "usage: lg45-benchmark [--iterations N] [--warmup N] "
                   "[--kernel auto|avx512|avx2|scalar] [--exits 7,9,11] "
                   "[--turns 1,200,400,795,800,850,1199] [--weights FILE] "
                   "[--no-pin]\n";
      std::exit(0);
    } else {
      throw std::runtime_error("unknown option: " + argument);
    }
  }
  return options;
}

std::int64_t status_bytes(const std::string& key) {
#ifdef __linux__
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    if (line.rfind(key, 0) != 0) continue;
    std::istringstream fields(line.substr(key.size()));
    std::int64_t kib = 0;
    std::string unit;
    if ((fields >> kib >> unit) && unit == "kB") return kib * 1024;
  }
#endif
  return -1;
}

std::int64_t peak_rss_bytes() {
  const std::int64_t proc = status_bytes("VmHWM:");
  if (proc >= 0) return proc;
#ifdef __linux__
  struct rusage usage {};
  if (getrusage(RUSAGE_SELF, &usage) == 0) {
    return static_cast<std::int64_t>(usage.ru_maxrss) * 1024;
  }
#endif
  return -1;
}

int pin_one_cpu() {
#ifdef __linux__
  cpu_set_t available;
  CPU_ZERO(&available);
  if (sched_getaffinity(0, sizeof(available), &available) != 0) return -1;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (!CPU_ISSET(cpu, &available)) continue;
    cpu_set_t selected;
    CPU_ZERO(&selected);
    CPU_SET(cpu, &selected);
    return sched_setaffinity(0, sizeof(selected), &selected) == 0 ? cpu : -1;
  }
#endif
  return -1;
}

double percentile(std::vector<double> values, double fraction) {
  std::sort(values.begin(), values.end());
  const std::size_t rank = static_cast<std::size_t>(
      std::ceil(fraction * static_cast<double>(values.size())));
  return values[std::max<std::size_t>(rank, 1) - 1];
}

double mean(const std::vector<double>& values) {
  return std::accumulate(values.begin(), values.end(), 0.0) /
         static_cast<double>(values.size());
}

std::uint64_t macs_for_exit(int blocks) {
  constexpr std::uint64_t full = 3326498112ULL;
  constexpr std::uint64_t per_block = 219988992ULL;
  return full - static_cast<std::uint64_t>(11 - blocks) * per_block;
}

std::uint64_t parameters_for_exit(int blocks) {
  constexpr std::uint64_t per_block = 3803136ULL;
  return lg45::kExpectedParameters -
         static_cast<std::uint64_t>(11 - blocks) * per_block;
}

std::string stage_name(int turn) {
  if (turn < 50) return "opening";
  if (turn < 700) return "mid";
  if (turn < 795) return "late";
  if (turn <= 850) return "turn800_window";
  return "endgame";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = parse_options(argc, argv);
    const int pinned_cpu = options.pin ? pin_one_cpu() : -1;
    const lg45::Kernel kernel = lg45::resolve_kernel(options.kernel);

    const auto init_started = Clock::now();
    lg45::Model model(options.weights);
    const auto init_finished = Clock::now();
    const double init_ms = std::chrono::duration<double, std::milli>(
                               init_finished - init_started).count();
    const lg45::Accounting& accounting = model.accounting();
    const std::uint64_t logical_nonmatrix_parameters =
        accounting.fp32_parameter_bytes / sizeof(float);
    const std::uint64_t output_scales =
        accounting.q8_scale_bytes / sizeof(float);
    const std::uint64_t packed_q8_matrix_bytes =
        accounting.q8_weight_bytes + accounting.packed_padding_bytes;
    constexpr std::uint64_t kProductionHeaderBytes = 4096;
    const std::uint64_t production_serialized_estimate_bytes =
        packed_q8_matrix_bytes + 2 * logical_nonmatrix_parameters +
        2 * output_scales + kProductionHeaderBytes;

    // Advance one long-lived public-memory instance through the complete game,
    // retaining only requested snapshots. No reset occurs between checkpoints.
    lg45::GameMemory game_memory;
    std::map<int, lg45::ActorInput> snapshots;
    for (int turn = 0; turn < 1200; ++turn) {
      lg45::ActorInput input = lg45::synthetic_input(turn, &game_memory);
      if (std::find(options.turns.begin(), options.turns.end(), turn) !=
          options.turns.end()) {
        snapshots.emplace(turn, std::move(input));
      }
    }

    const std::int64_t model_rss = status_bytes("VmRSS:");
    std::cout << std::setprecision(9) << '{'
              << "\"format\":\"generals-bots.lg45-q8-benchmark-meta\","
              << "\"version\":1,"
              << "\"kernel\":\"" << lg45::kernel_name(kernel) << "\","
              << "\"single_threaded\":true,"
              << "\"file_backed_weights\":" << (!options.weights.empty() ? "true" : "false") << ','
              << "\"pinned_cpu\":" << pinned_cpu << ','
              << "\"parameter_count\":" << accounting.parameters << ','
              << "\"q8_weight_bytes\":" << accounting.q8_weight_bytes << ','
              << "\"fp32_parameter_bytes\":" << accounting.fp32_parameter_bytes << ','
              << "\"q8_scale_bytes\":" << accounting.q8_scale_bytes << ','
              << "\"packed_padding_bytes\":" << accounting.packed_padding_bytes << ','
              << "\"random_stream_bytes\":" << accounting.parameters << ','
              << "\"packed_q8_matrix_bytes\":" << packed_q8_matrix_bytes << ','
              << "\"production_fp16_nonmatrix_bytes\":"
              << 2 * logical_nonmatrix_parameters << ','
              << "\"production_fp16_scale_bytes\":" << 2 * output_scales << ','
              << "\"production_header_allowance_bytes\":" << kProductionHeaderBytes << ','
              << "\"production_serialized_estimate_bytes\":"
              << production_serialized_estimate_bytes << ','
              << "\"game_memory_bytes\":" << lg45::game_memory_bytes(game_memory) << ','
              << "\"full_history_payload_bytes\":"
              << lg45::full_history_payload_bytes() << ','
              << "\"init_ms\":" << init_ms << ','
              << "\"rss_after_init_bytes\":" << model_rss << ','
              << "\"rss_limit_bytes\":2147483648}\n";

    std::uint64_t checksum = 0;
    bool first_actor_call = true;
    for (int exit_blocks : options.exits) {
      for (int turn : options.turns) {
        const auto found = snapshots.find(turn);
        if (found == snapshots.end()) throw std::runtime_error("missing requested snapshot");
        double first_call_ms = -1.0;
        if (first_actor_call) {
          lg45::PhaseTimes phase;
          const auto started = Clock::now();
          const auto output = model.forward(found->second, exit_blocks, kernel, &phase);
          first_call_ms = std::chrono::duration<double, std::milli>(
                              Clock::now() - started).count();
          checksum ^= output.checksum;
          first_actor_call = false;
        }
        for (int iteration = 0; iteration < options.warmup; ++iteration) {
          checksum ^= model.forward(found->second, exit_blocks, kernel).checksum;
        }

        std::vector<double> feature_samples, model_samples, total_samples;
        std::vector<double> local_encode_samples, global_samples;
        std::vector<double> local_decode_samples, head_samples;
        feature_samples.reserve(static_cast<std::size_t>(options.iterations));
        model_samples.reserve(static_cast<std::size_t>(options.iterations));
        total_samples.reserve(static_cast<std::size_t>(options.iterations));
        local_encode_samples.reserve(static_cast<std::size_t>(options.iterations));
        global_samples.reserve(static_cast<std::size_t>(options.iterations));
        local_decode_samples.reserve(static_cast<std::size_t>(options.iterations));
        head_samples.reserve(static_cast<std::size_t>(options.iterations));
        lg45::GameMemory stage_memory = game_memory;
        for (int iteration = 0; iteration < options.iterations; ++iteration) {
          const auto total_started = Clock::now();
          const auto feature_started = total_started;
          const lg45::ActorInput input = lg45::synthetic_input(turn, &stage_memory);
          const auto feature_finished = Clock::now();
          lg45::PhaseTimes phase;
          const auto output = model.forward(input, exit_blocks, kernel, &phase);
          const auto finished = Clock::now();
          feature_samples.push_back(std::chrono::duration<double, std::milli>(
                                        feature_finished - feature_started).count());
          model_samples.push_back(std::chrono::duration<double, std::milli>(
                                      finished - feature_finished).count());
          total_samples.push_back(std::chrono::duration<double, std::milli>(
                                      finished - total_started).count());
          local_encode_samples.push_back(phase.local_encode_and_tokenize_ms);
          global_samples.push_back(phase.global_ms);
          local_decode_samples.push_back(phase.local_decode_ms);
          head_samples.push_back(phase.heads_and_legal_decode_ms);
          checksum ^= output.checksum + static_cast<std::uint64_t>(iteration);
        }
        const std::int64_t current_rss = status_bytes("VmRSS:");
        const std::int64_t peak_rss = peak_rss_bytes();
        std::cout << '{'
                  << "\"format\":\"generals-bots.lg45-q8-stage\","
                  << "\"version\":1,"
                  << "\"kernel\":\"" << lg45::kernel_name(kernel) << "\","
                  << "\"exit_blocks\":" << exit_blocks << ','
                  << "\"active_parameters\":" << parameters_for_exit(exit_blocks) << ','
                  << "\"macs\":" << macs_for_exit(exit_blocks) << ','
                  << "\"turn\":" << turn << ','
                  << "\"stage\":\"" << stage_name(turn) << "\","
                  << "\"iterations\":" << options.iterations << ','
                  << "\"warmup\":" << options.warmup << ','
                  << "\"cold_first_call_ms\":" << first_call_ms << ','
                  << "\"feature_mean_ms\":" << mean(feature_samples) << ','
                  << "\"model_mean_ms\":" << mean(model_samples) << ','
                  << "\"total_mean_ms\":" << mean(total_samples) << ','
                  << "\"total_p50_ms\":" << percentile(total_samples, 0.50) << ','
                  << "\"total_p95_ms\":" << percentile(total_samples, 0.95) << ','
                  << "\"total_p99_ms\":" << percentile(total_samples, 0.99) << ','
                  << "\"total_max_ms\":" << *std::max_element(total_samples.begin(), total_samples.end()) << ','
                  << "\"local_encode_and_tokenize_mean_ms\":" << mean(local_encode_samples) << ','
                  << "\"global_mean_ms\":" << mean(global_samples) << ','
                  << "\"local_decode_mean_ms\":" << mean(local_decode_samples) << ','
                  << "\"heads_and_legal_decode_mean_ms\":" << mean(head_samples) << ','
                  << "\"rss_bytes\":" << current_rss << ','
                  << "\"peak_rss_bytes\":" << peak_rss << ','
                  << "\"deadline_ms\":150,"
                  << "\"deadline_eligible\":"
                  << (percentile(total_samples, 0.99) <= 150.0 ? "true" : "false")
                  << "}\n";
      }
    }
    std::cout << "{\"format\":\"generals-bots.lg45-q8-complete\","
              << "\"checksum\":" << checksum << ","
              << "\"peak_rss_bytes\":" << peak_rss_bytes() << "}\n";
    return 0;
  } catch (const std::exception& exception) {
    std::cerr << "[lg45-benchmark] " << exception.what() << '\n';
    return 2;
  }
}
