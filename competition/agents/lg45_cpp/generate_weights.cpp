#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include "lg45_runtime.hpp"

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: lg45-generate-weights PATH\n";
    return 2;
  }
  try {
    std::ofstream output(argv[1], std::ios::binary | std::ios::trunc);
    if (!output) throw std::runtime_error("cannot create output weight file");
    lg45::SplitMix64 random(0x4c473435ULL);
    std::array<char, 8192> buffer{};
    std::uint64_t written = 0;
    // Exactly one high-entropy q8 code per logical deployed parameter. Packed
    // alignment zeros and runtime scales are derived and never duplicate this
    // payload.
    while (written < lg45::kExpectedParameters) {
      for (std::size_t offset = 0; offset < buffer.size(); offset += 8) {
        const std::uint64_t value = random.next();
        std::memcpy(buffer.data() + offset, &value, sizeof(value));
      }
      const std::uint64_t remaining = lg45::kExpectedParameters - written;
      const std::size_t chunk = static_cast<std::size_t>(
          std::min<std::uint64_t>(remaining, buffer.size()));
      output.write(buffer.data(), static_cast<std::streamsize>(chunk));
      written += chunk;
    }
    output.close();
    std::cout << "{\"format\":\"generals-bots.lg45-random-stream\","
              << "\"bytes\":" << written << "}\n";
    return 0;
  } catch (const std::exception& exception) {
    std::cerr << "[lg45-generate-weights] " << exception.what() << '\n';
    return 2;
  }
}
