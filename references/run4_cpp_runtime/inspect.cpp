#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#include "run4_v2.hpp"

namespace {

std::string fingerprint(const genbot_run4::LoadedActor& actor) {
  genbot_run4::Sha256 hash;
  for (const genbot_run4::Tensor& tensor : actor.tensors) {
    for (float value : tensor.values) {
      std::uint32_t bits = 0U;
      std::memcpy(&bits, &value, sizeof(bits));
      const std::array<std::uint8_t, 4> encoded{{
          static_cast<std::uint8_t>(bits),
          static_cast<std::uint8_t>(bits >> 8U),
          static_cast<std::uint8_t>(bits >> 16U),
          static_cast<std::uint8_t>(bits >> 24U)}};
      hash.update(encoded.data(), encoded.size());
    }
  }
  const auto digest = hash.finish();
  std::ostringstream result;
  result << std::hex << std::setfill('0');
  for (std::uint8_t byte : digest) {
    result << std::setw(2) << static_cast<unsigned int>(byte);
  }
  return result.str();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: run4-inspect ACTOR_V2.bin\n";
    return 2;
  }
  try {
    const auto started = std::chrono::steady_clock::now();
    const genbot_run4::LoadedActor actor =
        genbot_run4::load_export(argv[1]);
    const auto finished = std::chrono::steady_clock::now();
    const double load_ms =
        std::chrono::duration<double, std::milli>(
            finished - started).count();
    std::cout << "{"
              << "\"format_version\":2,"
              << "\"header_bytes\":" << genbot_run4::kHeaderBytes << ","
              << "\"file_bytes\":" << actor.metadata.file_bytes << ","
              << "\"storage_dtype\":\""
              << (actor.metadata.storage_dtype ==
                          genbot_run4::kFloat16Code
                      ? "float16" : "float32")
              << "\","
              << "\"tensor_count\":" << actor.metadata.tensor_count << ","
              << "\"parameter_count\":"
              << actor.metadata.parameter_count << ","
              << "\"estimated_macs_per_view\":"
              << genbot_run4::estimated_macs(actor.config) << ","
              << "\"load_ms\":" << std::setprecision(9) << load_ms << ","
              << "\"parameter_fingerprint\":\""
              << fingerprint(actor) << "\","
              << "\"native_runtime_available\":true,"
              << "\"deployment_compute\":\"float32\","
              << "\"training_compute\":\""
              << (actor.config.use_bfloat16 ? "bfloat16" : "float32")
              << "\","
              << "\"native_runtime_eligible\":false,"
              << "\"blocker\":\""
              << genbot_run4::deployment_blocker(actor.config)
              << "\"}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[run4-v2] rejected: " << error.what() << '\n';
    return 2;
  }
}
