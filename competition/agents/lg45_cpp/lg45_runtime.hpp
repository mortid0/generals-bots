#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define LG45_X86 1
#else
#define LG45_X86 0
#endif

namespace lg45 {

// Frozen training/lg45/spec.py ABI.
constexpr int kBoard = 21;
constexpr int kCells = 441;
constexpr int kPlanes = 57;
constexpr int kHistoryPlanes = 12;
constexpr int kLocal = 192;
constexpr int kExpansion = 384;
constexpr int kLocalKernel = 5;
constexpr int kEncoderBlocks = 4;
constexpr int kDecoderBlocks = 3;
constexpr int kPatch = 3;
constexpr int kPatchSide = 7;
constexpr int kPatchTokens = 49;
constexpr int kWidth = 512;
constexpr int kHeads = 8;
constexpr int kHeadWidth = 64;
constexpr int kGlobalBlocks = 11;
constexpr int kFfn = 1792;
constexpr int kHistorySeries = 2;
constexpr int kSpatialRingTurns = 1200;
constexpr int kScoreboardWindow = 1200;
constexpr int kHistoryInput = 2 * kScoreboardWindow;
constexpr int kHistoryHidden = 192;
constexpr int kSpecialTokens = 6;
constexpr int kTokens = 57;
constexpr int kDirection = 32;
constexpr int kEdgeHidden = 128;
constexpr int kBuildHidden = 64;
constexpr int kTypeHidden = 256;
constexpr int kActionTypes = 3;
constexpr int kValueBins = 128;
constexpr std::uint64_t kExpectedParameters = 45933583ULL;

static_assert(kPatchTokens + kHistorySeries + kSpecialTokens == kTokens);

// Derived hot-path shapes. Every intermediate tensor a reply touches is sized
// from these at compile time, so the forward pass never allocates.
constexpr int kStemInputs = kPlanes * 3 * 3;             // 513
constexpr int kPatchInputs = kLocal * kPatch * kPatch;   // 1728
constexpr int kEdgeInputs = 2 * kLocal + kDirection;     // 416
constexpr int kEdgeRows = kCells * 4;                    // 1764
constexpr int kLocalGate = 2 * kExpansion;               // 768
constexpr int kGlobalGate = 2 * kFfn;                    // 3584
constexpr int kRopeFrequencies = kHeadWidth / 4;         // 16
constexpr int kRopePairs = kHeadWidth / 2;               // 32
constexpr int kBiasSpan = 2 * kPatchSide - 1;            // 13
constexpr int kBiasBase = kBoard - 1 - (kPatchSide - 1); // 14

constexpr int padded64(int values) { return (values + 63) / 64 * 64; }

constexpr std::size_t quant_rows_bytes(int rows, int inputs) {
  return static_cast<std::size_t>(rows) *
         static_cast<std::size_t>(padded64(inputs));
}

constexpr std::size_t kQuantCapacity = std::max({
    quant_rows_bytes(kCells, kStemInputs),
    quant_rows_bytes(kCells, kLocal),
    quant_rows_bytes(kCells, kExpansion),
    quant_rows_bytes(kPatchTokens, kPatchInputs),
    quant_rows_bytes(1, kHistoryInput),
    quant_rows_bytes(kTokens, kWidth),
    quant_rows_bytes(kTokens, kFfn),
    quant_rows_bytes(kEdgeRows, kEdgeInputs),
});
constexpr int kMaxQuantRows = kEdgeRows;

enum class Kernel { kAuto, kAvx512Vnni, kAvx2, kScalar };

inline const char* kernel_name(Kernel kernel) {
  switch (kernel) {
    case Kernel::kAvx512Vnni: return "avx512-vnni";
    case Kernel::kAvx2: return "avx2";
    case Kernel::kScalar: return "scalar";
    case Kernel::kAuto: return "auto";
  }
  return "unknown";
}

inline bool has_avx512_vnni() {
#if LG45_X86 && (defined(__GNUC__) || defined(__clang__))
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx512f") &&
         __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("avx512vnni");
#else
  return false;
#endif
}

inline bool has_avx2() {
#if LG45_X86 && (defined(__GNUC__) || defined(__clang__))
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2");
#else
  return false;
#endif
}

inline Kernel resolve_kernel(Kernel requested) {
  if (requested == Kernel::kAuto) {
    if (has_avx512_vnni()) return Kernel::kAvx512Vnni;
    if (has_avx2()) return Kernel::kAvx2;
    return Kernel::kScalar;
  }
  if (requested == Kernel::kAvx512Vnni && !has_avx512_vnni()) {
    throw std::runtime_error("AVX-512 VNNI requested but unavailable");
  }
  if (requested == Kernel::kAvx2 && !has_avx2()) {
    throw std::runtime_error("AVX2 requested but unavailable");
  }
  return requested;
}

struct SplitMix64 {
  explicit SplitMix64(std::uint64_t seed, const std::int8_t* source = nullptr,
                      std::size_t source_size = 0)
      : state(seed), bytes(source), size(source_size) {}
  std::uint64_t next() {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
  }
  float symmetric(float magnitude) {
    const std::uint32_t bits = static_cast<std::uint32_t>(next() >> 40U);
    return (static_cast<float>(bits) / 8388607.5F - 1.0F) * magnitude;
  }
  std::int8_t q8() {
    if (bytes != nullptr) {
      if (consumed >= size) {
        throw std::runtime_error("LG-45 q8 weight file is truncated");
      }
      // Reserve -128 as -127 to keep symmetric quantization exact.
      const std::int8_t signed_value = bytes[consumed++];
      return signed_value == std::numeric_limits<std::int8_t>::min()
                 ? static_cast<std::int8_t>(-127)
                 : signed_value;
    }
    return static_cast<std::int8_t>(static_cast<int>(next() % 255U) - 127);
  }
  std::uint64_t state;
  const std::int8_t* bytes;
  std::size_t size = 0;
  std::uint64_t consumed = 0;
};

struct Accounting {
  std::uint64_t parameters = 0;
  std::uint64_t q8_weight_bytes = 0;
  std::uint64_t fp32_parameter_bytes = 0;
  std::uint64_t q8_scale_bytes = 0;
  std::uint64_t packed_padding_bytes = 0;

  void matrix(std::size_t logical_weights, std::size_t packed_weights,
              std::size_t outputs) {
    parameters += logical_weights;
    q8_weight_bytes += logical_weights;
    packed_padding_bytes += packed_weights - logical_weights;
    q8_scale_bytes += outputs * sizeof(float);
  }
  void floats(std::size_t count) {
    parameters += count;
    fp32_parameter_bytes += count * sizeof(float);
  }
};

inline std::vector<float> parameter_vector(std::size_t count, float value,
                                           Accounting* accounting,
                                           SplitMix64* random) {
  accounting->floats(count);
  std::vector<float> result(count);
  const float span = value == 0.0F ? 0.01F
      : (std::abs(value) < 0.1F ? 0.002F : 0.02F);
  for (float& output : result) {
    output = value + span * static_cast<float>(random->q8()) / 127.0F;
  }
  return result;
}

// Round to nearest, ties to even, without libm or SSE4.1. Exact for
// |value| < 2^22 under the default rounding mode, so it matches
// std::nearbyint on every quantization input (which is clamped to ±127).
inline float round_nearest(float value) {
  return (value + 12582912.0F) - 12582912.0F;
}

// Branch-free Cephes-style expf: deterministic across kernels and hosts and
// autovectorizable under baseline SSE2 (~2 ulp worst case on the actor's
// range). Building with -DLG45_REFERENCE_LIBM restores std::exp so the
// restructured runtime can be A/B checked bit-for-bit against libm builds.
inline float exp_activation(float value) {
#if defined(LG45_REFERENCE_LIBM)
  return std::exp(value);
#else
  const float clamped = std::min(87.0F, std::max(-87.33654F, value));
  const float shifted = clamped * 1.44269504088896341F + 12582912.0F;
  const float rounded = shifted - 12582912.0F;
  float reduced = clamped - rounded * 0.693359375F;
  reduced -= rounded * -2.12194440e-4F;
  float polynomial = 1.9875691500e-4F;
  polynomial = polynomial * reduced + 1.3981999507e-3F;
  polynomial = polynomial * reduced + 8.3334519073e-3F;
  polynomial = polynomial * reduced + 4.1665795894e-2F;
  polynomial = polynomial * reduced + 1.6666665459e-1F;
  polynomial = polynomial * reduced + 5.0000001201e-1F;
  polynomial = polynomial * reduced * reduced + reduced + 1.0F;
  const std::int32_t exponent = static_cast<std::int32_t>(rounded);
  return polynomial * std::bit_cast<float>((exponent + 127) << 23);
#endif
}

inline float silu(float value) {
  return value / (1.0F + exp_activation(-value));
}

// Shared activation quantization; round_nearest matches std::nearbyint, so
// every kernel sees identical signed-q8 codes.
inline float quantize_row_q8(const float* source, int count,
                             std::int8_t* target) {
  float maximum = 0.0F;
  for (int index = 0; index < count; ++index) {
    maximum = std::max(maximum, std::abs(source[index]));
  }
  const float scale = maximum > 1.0e-20F ? maximum / 127.0F : 1.0F;
  const float inverse = 1.0F / scale;
  for (int index = 0; index < count; ++index) {
    target[index] = static_cast<std::int8_t>(static_cast<int>(round_nearest(
        std::clamp(source[index] * inverse, -127.0F, 127.0F))));
  }
  return scale;
}

// Per-model scratch arena. Allocated (and page-touched) once at construction;
// forward() performs zero heap allocations. Padding lanes in `quantized` may
// hold stale bytes; every kernel multiplies them by zero weight padding.
struct Scratch {
  std::array<std::int8_t, kQuantCapacity> quantized;
  std::array<float, kMaxQuantRows> quant_scales;
  std::array<float, static_cast<std::size_t>(kCells) * kStemInputs> image_rows;
  std::array<float, static_cast<std::size_t>(kCells) * kLocal> local;
  std::array<float, static_cast<std::size_t>(kCells) * kLocal> local_skip;
  std::array<float, static_cast<std::size_t>(kCells) * kLocal> cells_norm;
  std::array<std::int8_t, static_cast<std::size_t>(kCells) * kLocal> cells_q8;
  std::array<float, static_cast<std::size_t>(kCells) * kLocal> conv_out;
  std::array<float, static_cast<std::size_t>(kCells) * kLocalGate> local_gate_up;
  std::array<float, static_cast<std::size_t>(kCells) * kExpansion> local_hidden;
  std::array<float, static_cast<std::size_t>(kCells) * kLocal> local_update;
  std::array<float, static_cast<std::size_t>(kPatchTokens) * kPatchInputs> patch_rows;
  std::array<float, static_cast<std::size_t>(kPatchTokens) * kWidth> patches;
  std::array<float, static_cast<std::size_t>(kTokens) * kWidth> tokens;
  std::array<float, static_cast<std::size_t>(kTokens) * kWidth> tokens_norm;
  std::array<float, static_cast<std::size_t>(kTokens) * kWidth> attn_q;
  std::array<float, static_cast<std::size_t>(kTokens) * kWidth> attn_k;
  std::array<float, static_cast<std::size_t>(kTokens) * kWidth> attn_v;
  std::array<float, static_cast<std::size_t>(kTokens) * kWidth> attended;
  std::array<float, static_cast<std::size_t>(kTokens) * kWidth> token_update;
  std::array<float, static_cast<std::size_t>(kTokens) * kGlobalGate> global_gate_up;
  std::array<float, static_cast<std::size_t>(kTokens) * kFfn> global_hidden;
  std::array<float, kHistoryHidden> history_hidden;
  std::array<float, kWidth> history_out;
  std::array<float, static_cast<std::size_t>(kPatchTokens) * kLocal> context;
  std::array<float, static_cast<std::size_t>(kCells) * kLocal> skip;
  std::array<float, static_cast<std::size_t>(kEdgeRows) * kEdgeInputs> edge_rows;
  std::array<float, static_cast<std::size_t>(kEdgeRows) * kEdgeHidden> edge_hidden;
  std::array<float, static_cast<std::size_t>(kEdgeRows) * kEdgeHidden> edge_norm;
  std::array<float, static_cast<std::size_t>(kCells) * kBuildHidden> build_hidden;
  std::array<float, kTypeHidden> type_hidden;
};

// ---------------------------------------------------------------------------
// Integer dot kernels. All variants compute the same exact int32 dot, so the
// float epilogue (shared expressions, contraction disabled in build flags)
// yields bit-identical activations for scalar, AVX2, and VNNI dispatch.
// ---------------------------------------------------------------------------

inline std::int32_t dot_scalar(const std::int8_t* activations,
                               const std::int8_t* weights, int count) {
  std::int32_t total = 0;
  for (int index = 0; index < count; ++index) {
    total += static_cast<std::int32_t>(activations[index]) *
             static_cast<std::int32_t>(weights[index]);
  }
  return total;
}

#if LG45_X86 && (defined(__GNUC__) || defined(__clang__))

// SSE2 is part of the x86-64 base ISA, so the "scalar" kernel uses it as the
// universal fallback; a host without AVX2 still clears the reply deadline.

inline std::int32_t hsum_epi32_sse2(__m128i value) {
  value = _mm_add_epi32(value, _mm_shuffle_epi32(value, 0x4E));
  value = _mm_add_epi32(value, _mm_shuffle_epi32(value, 0xB1));
  return _mm_cvtsi128_si32(value);
}

inline std::int32_t dot1_sse2(const std::int8_t* activations,
                              const std::int8_t* weights, int count) {
  __m128i accumulator = _mm_setzero_si128();
  for (int index = 0; index < count; index += 16) {
    const __m128i a = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(activations + index));
    const __m128i w = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(weights + index));
    const __m128i a_lo = _mm_srai_epi16(_mm_unpacklo_epi8(a, a), 8);
    const __m128i a_hi = _mm_srai_epi16(_mm_unpackhi_epi8(a, a), 8);
    const __m128i w_lo = _mm_srai_epi16(_mm_unpacklo_epi8(w, w), 8);
    const __m128i w_hi = _mm_srai_epi16(_mm_unpackhi_epi8(w, w), 8);
    accumulator = _mm_add_epi32(accumulator, _mm_madd_epi16(a_lo, w_lo));
    accumulator = _mm_add_epi32(accumulator, _mm_madd_epi16(a_hi, w_hi));
  }
  return hsum_epi32_sse2(accumulator);
}

inline void gemm_sse2(const std::int8_t* quantized, const float* row_scales,
                      int rows, const std::int8_t* weights,
                      const float* weight_scales, int outputs, int stride,
                      float* output) {
  int row = 0;
  for (; row + 3 < rows; row += 4) {
    const std::int8_t* a[4] = {
        quantized + static_cast<std::size_t>(row + 0) * stride,
        quantized + static_cast<std::size_t>(row + 1) * stride,
        quantized + static_cast<std::size_t>(row + 2) * stride,
        quantized + static_cast<std::size_t>(row + 3) * stride};
    int out = 0;
    for (; out + 1 < outputs; out += 2) {
      const std::int8_t* w0 = weights + static_cast<std::size_t>(out) * stride;
      const std::int8_t* w1 = w0 + stride;
      __m128i acc[4][2];
      for (int r = 0; r < 4; ++r) {
        acc[r][0] = _mm_setzero_si128();
        acc[r][1] = _mm_setzero_si128();
      }
      for (int index = 0; index < stride; index += 16) {
        const __m128i vw0 = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(w0 + index));
        const __m128i vw1 = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(w1 + index));
        const __m128i w0_lo = _mm_srai_epi16(_mm_unpacklo_epi8(vw0, vw0), 8);
        const __m128i w0_hi = _mm_srai_epi16(_mm_unpackhi_epi8(vw0, vw0), 8);
        const __m128i w1_lo = _mm_srai_epi16(_mm_unpacklo_epi8(vw1, vw1), 8);
        const __m128i w1_hi = _mm_srai_epi16(_mm_unpackhi_epi8(vw1, vw1), 8);
        for (int r = 0; r < 4; ++r) {
          const __m128i va = _mm_loadu_si128(
              reinterpret_cast<const __m128i*>(a[r] + index));
          const __m128i a_lo = _mm_srai_epi16(_mm_unpacklo_epi8(va, va), 8);
          const __m128i a_hi = _mm_srai_epi16(_mm_unpackhi_epi8(va, va), 8);
          acc[r][0] = _mm_add_epi32(acc[r][0], _mm_madd_epi16(a_lo, w0_lo));
          acc[r][0] = _mm_add_epi32(acc[r][0], _mm_madd_epi16(a_hi, w0_hi));
          acc[r][1] = _mm_add_epi32(acc[r][1], _mm_madd_epi16(a_lo, w1_lo));
          acc[r][1] = _mm_add_epi32(acc[r][1], _mm_madd_epi16(a_hi, w1_hi));
        }
      }
      for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 2; ++c) {
          output[static_cast<std::size_t>(row + r) * outputs + out + c] =
              static_cast<float>(hsum_epi32_sse2(acc[r][c])) *
              row_scales[row + r] * weight_scales[out + c];
        }
      }
    }
    for (; out < outputs; ++out) {
      const std::int8_t* w0 = weights + static_cast<std::size_t>(out) * stride;
      for (int r = 0; r < 4; ++r) {
        output[static_cast<std::size_t>(row + r) * outputs + out] =
            static_cast<float>(dot1_sse2(a[r], w0, stride)) *
            row_scales[row + r] * weight_scales[out];
      }
    }
  }
  for (; row < rows; ++row) {
    const std::int8_t* a0 = quantized + static_cast<std::size_t>(row) * stride;
    for (int out = 0; out < outputs; ++out) {
      output[static_cast<std::size_t>(row) * outputs + out] =
          static_cast<float>(dot1_sse2(
              a0, weights + static_cast<std::size_t>(out) * stride, stride)) *
          row_scales[row] * weight_scales[out];
    }
  }
}

__attribute__((target("avx2")))
inline std::int32_t hsum_epi32_avx2(__m256i value) {
  __m128i folded = _mm_add_epi32(_mm256_castsi256_si128(value),
                                 _mm256_extracti128_si256(value, 1));
  folded = _mm_add_epi32(folded, _mm_shuffle_epi32(folded, 0x4E));
  folded = _mm_add_epi32(folded, _mm_shuffle_epi32(folded, 0xB1));
  return _mm_cvtsi128_si32(folded);
}

// |a|·(w·sign(a)) keeps every i16 pair within ±32258, so maddubs cannot
// saturate; the dot stays exact.
__attribute__((target("avx2")))
inline std::int32_t dot1_avx2(const std::int8_t* activations,
                              const std::int8_t* weights, int count) {
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i accumulator = _mm256_setzero_si256();
  for (int index = 0; index < count; index += 32) {
    const __m256i a = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(activations + index));
    const __m256i w = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(weights + index));
    const __m256i magnitude = _mm256_abs_epi8(a);
    const __m256i signed_w = _mm256_sign_epi8(w, a);
    accumulator = _mm256_add_epi32(
        accumulator,
        _mm256_madd_epi16(_mm256_maddubs_epi16(magnitude, signed_w), ones));
  }
  return hsum_epi32_avx2(accumulator);
}

__attribute__((target("avx2")))
inline void gemm_avx2(const std::int8_t* quantized, const float* row_scales,
                      int rows, const std::int8_t* weights,
                      const float* weight_scales, int outputs, int stride,
                      float* output) {
  const __m256i ones = _mm256_set1_epi16(1);
  int row = 0;
  for (; row + 3 < rows; row += 4) {
    const std::int8_t* a[4] = {
        quantized + static_cast<std::size_t>(row + 0) * stride,
        quantized + static_cast<std::size_t>(row + 1) * stride,
        quantized + static_cast<std::size_t>(row + 2) * stride,
        quantized + static_cast<std::size_t>(row + 3) * stride};
    int out = 0;
    for (; out + 1 < outputs; out += 2) {
      const std::int8_t* w0 = weights + static_cast<std::size_t>(out) * stride;
      const std::int8_t* w1 = w0 + stride;
      __m256i acc[4][2];
      for (int r = 0; r < 4; ++r) {
        acc[r][0] = _mm256_setzero_si256();
        acc[r][1] = _mm256_setzero_si256();
      }
      for (int index = 0; index < stride; index += 32) {
        const __m256i vw0 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(w0 + index));
        const __m256i vw1 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(w1 + index));
        for (int r = 0; r < 4; ++r) {
          const __m256i va = _mm256_loadu_si256(
              reinterpret_cast<const __m256i*>(a[r] + index));
          const __m256i magnitude = _mm256_abs_epi8(va);
          acc[r][0] = _mm256_add_epi32(
              acc[r][0],
              _mm256_madd_epi16(
                  _mm256_maddubs_epi16(magnitude, _mm256_sign_epi8(vw0, va)),
                  ones));
          acc[r][1] = _mm256_add_epi32(
              acc[r][1],
              _mm256_madd_epi16(
                  _mm256_maddubs_epi16(magnitude, _mm256_sign_epi8(vw1, va)),
                  ones));
        }
      }
      for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 2; ++c) {
          output[static_cast<std::size_t>(row + r) * outputs + out + c] =
              static_cast<float>(hsum_epi32_avx2(acc[r][c])) *
              row_scales[row + r] * weight_scales[out + c];
        }
      }
    }
    for (; out < outputs; ++out) {
      const std::int8_t* w0 = weights + static_cast<std::size_t>(out) * stride;
      for (int r = 0; r < 4; ++r) {
        output[static_cast<std::size_t>(row + r) * outputs + out] =
            static_cast<float>(dot1_avx2(a[r], w0, stride)) *
            row_scales[row + r] * weight_scales[out];
      }
    }
  }
  for (; row < rows; ++row) {
    const std::int8_t* a0 = quantized + static_cast<std::size_t>(row) * stride;
    for (int out = 0; out < outputs; ++out) {
      output[static_cast<std::size_t>(row) * outputs + out] =
          static_cast<float>(dot1_avx2(
              a0, weights + static_cast<std::size_t>(out) * stride, stride)) *
          row_scales[row] * weight_scales[out];
    }
  }
}

// dpbusd needs unsigned bytes on one side: flip activations by +128 and
// subtract 128·Σw afterwards, which keeps the dot exact.
__attribute__((target("avx512f,avx512bw,avx512vnni")))
inline std::int32_t dot1_vnni(const std::int8_t* activations,
                              const std::int8_t* weights, int count,
                              std::int32_t weight_sum) {
  const __m512i flip = _mm512_set1_epi8(static_cast<char>(0x80));
  __m512i accumulator = _mm512_setzero_si512();
  for (int index = 0; index < count; index += 64) {
    const __m512i a = _mm512_xor_si512(
        _mm512_loadu_si512(reinterpret_cast<const void*>(activations + index)),
        flip);
    const __m512i w = _mm512_loadu_si512(
        reinterpret_cast<const void*>(weights + index));
    accumulator = _mm512_dpbusd_epi32(accumulator, a, w);
  }
  return _mm512_reduce_add_epi32(accumulator) - 128 * weight_sum;
}

__attribute__((target("avx512f,avx512bw,avx512vnni")))
inline void gemm_vnni(const std::int8_t* quantized, const float* row_scales,
                      int rows, const std::int8_t* weights,
                      const float* weight_scales,
                      const std::int32_t* weight_sums, int outputs, int stride,
                      float* output) {
  const __m512i flip = _mm512_set1_epi8(static_cast<char>(0x80));
  int row = 0;
  for (; row + 3 < rows; row += 4) {
    const std::int8_t* a[4] = {
        quantized + static_cast<std::size_t>(row + 0) * stride,
        quantized + static_cast<std::size_t>(row + 1) * stride,
        quantized + static_cast<std::size_t>(row + 2) * stride,
        quantized + static_cast<std::size_t>(row + 3) * stride};
    int out = 0;
    for (; out + 3 < outputs; out += 4) {
      const std::int8_t* w0 = weights + static_cast<std::size_t>(out) * stride;
      const std::int8_t* w1 = w0 + stride;
      const std::int8_t* w2 = w1 + stride;
      const std::int8_t* w3 = w2 + stride;
      __m512i acc[4][4];
      for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) acc[r][c] = _mm512_setzero_si512();
      }
      for (int index = 0; index < stride; index += 64) {
        const __m512i vw[4] = {
            _mm512_loadu_si512(reinterpret_cast<const void*>(w0 + index)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(w1 + index)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(w2 + index)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(w3 + index))};
        for (int r = 0; r < 4; ++r) {
          const __m512i va = _mm512_xor_si512(
              _mm512_loadu_si512(
                  reinterpret_cast<const void*>(a[r] + index)),
              flip);
          for (int c = 0; c < 4; ++c) {
            acc[r][c] = _mm512_dpbusd_epi32(acc[r][c], va, vw[c]);
          }
        }
      }
      for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
          const std::int32_t dot = _mm512_reduce_add_epi32(acc[r][c]) -
                                   128 * weight_sums[out + c];
          output[static_cast<std::size_t>(row + r) * outputs + out + c] =
              static_cast<float>(dot) * row_scales[row + r] *
              weight_scales[out + c];
        }
      }
    }
    for (; out < outputs; ++out) {
      const std::int8_t* w0 = weights + static_cast<std::size_t>(out) * stride;
      for (int r = 0; r < 4; ++r) {
        output[static_cast<std::size_t>(row + r) * outputs + out] =
            static_cast<float>(dot1_vnni(a[r], w0, stride,
                                         weight_sums[out])) *
            row_scales[row + r] * weight_scales[out];
      }
    }
  }
  for (; row < rows; ++row) {
    const std::int8_t* a0 = quantized + static_cast<std::size_t>(row) * stride;
    for (int out = 0; out < outputs; ++out) {
      output[static_cast<std::size_t>(row) * outputs + out] =
          static_cast<float>(dot1_vnni(
              a0, weights + static_cast<std::size_t>(out) * stride, stride,
              weight_sums[out])) *
          row_scales[row] * weight_scales[out];
    }
  }
}
#endif  // LG45_X86

class Q8Matrix {
 public:
  Q8Matrix() = default;
  Q8Matrix(int inputs, int outputs, float target_stddev, SplitMix64* random,
           Accounting* accounting)
      : inputs_(inputs), outputs_(outputs),
        padded_inputs_((inputs + 63) / 64 * 64),
        weights_(static_cast<std::size_t>(outputs_) * padded_inputs_, 0),
        scales_(static_cast<std::size_t>(outputs_)),
        weight_sums_(static_cast<std::size_t>(outputs_), 0) {
    accounting->matrix(static_cast<std::size_t>(inputs_) * outputs_,
                       weights_.size(), scales_.size());
    for (int output = 0; output < outputs_; ++output) {
      // Cover the complete signed-q8 range. This makes the random payload
      // essentially incompressible, like trained weights, while the explicit
      // scale keeps residual streams numerically stable.
      scales_[static_cast<std::size_t>(output)] =
          target_stddev * (0.90F + 0.20F *
                                      static_cast<float>(random->next() & 0xffffU) /
                                      65535.0F) /
          73.5F;
      std::int32_t sum = 0;
      std::int8_t* row = weights_.data() +
                         static_cast<std::size_t>(output) * padded_inputs_;
      for (int input = 0; input < inputs_; ++input) {
        row[input] = random->q8();
        sum += static_cast<int>(row[input]);
      }
      weight_sums_[static_cast<std::size_t>(output)] = sum;
    }
  }

  int inputs() const { return inputs_; }
  int outputs() const { return outputs_; }
  int padded_inputs() const { return padded_inputs_; }

  void quantize_rows(const float* input, int rows, Scratch* scratch) const {
    if (rows > kMaxQuantRows ||
        static_cast<std::size_t>(rows) *
                static_cast<std::size_t>(padded_inputs_) >
            scratch->quantized.size()) {
      throw std::runtime_error("LG-45 quantization scratch overflow");
    }
    for (int row = 0; row < rows; ++row) {
      scratch->quant_scales[static_cast<std::size_t>(row)] = quantize_row_q8(
          input + static_cast<std::size_t>(row) * inputs_, inputs_,
          scratch->quantized.data() +
              static_cast<std::size_t>(row) * padded_inputs_);
    }
  }

  void gemm_quantized(const Scratch& scratch, int rows, float* output,
                      Kernel kernel) const {
    const std::int8_t* quantized = scratch.quantized.data();
    const float* row_scales = scratch.quant_scales.data();
#if LG45_X86 && (defined(__GNUC__) || defined(__clang__))
    if (kernel == Kernel::kAvx512Vnni) {
      gemm_vnni(quantized, row_scales, rows, weights_.data(), scales_.data(),
                weight_sums_.data(), outputs_, padded_inputs_, output);
      return;
    }
    if (kernel == Kernel::kAvx2) {
      gemm_avx2(quantized, row_scales, rows, weights_.data(), scales_.data(),
                outputs_, padded_inputs_, output);
      return;
    }
    gemm_sse2(quantized, row_scales, rows, weights_.data(), scales_.data(),
              outputs_, padded_inputs_, output);
#else
    (void)kernel;
    for (int row = 0; row < rows; ++row) {
      const std::int8_t* activations =
          quantized + static_cast<std::size_t>(row) * padded_inputs_;
      for (int out = 0; out < outputs_; ++out) {
        const std::int32_t dot = dot_scalar(
            activations,
            weights_.data() + static_cast<std::size_t>(out) * padded_inputs_,
            padded_inputs_);
        output[static_cast<std::size_t>(row) * outputs_ + out] =
            static_cast<float>(dot) * row_scales[row] *
            scales_[static_cast<std::size_t>(out)];
      }
    }
#endif
  }

  void apply(const float* input, int rows, float* output, Kernel kernel,
             Scratch* scratch) const {
    quantize_rows(input, rows, scratch);
    gemm_quantized(*scratch, rows, output, kernel);
  }

 private:
  int inputs_ = 0;
  int outputs_ = 0;
  int padded_inputs_ = 0;
  std::vector<std::int8_t> weights_;
  std::vector<float> scales_;
  std::vector<std::int32_t> weight_sums_;
};

inline void add_bias(float* values, int rows, const std::vector<float>& bias) {
  const int width = static_cast<int>(bias.size());
  for (int row = 0; row < rows; ++row) {
    float* target = values + static_cast<std::size_t>(row) * width;
    for (int channel = 0; channel < width; ++channel) {
      target[channel] += bias[static_cast<std::size_t>(channel)];
    }
  }
}

// Safe in place (output may alias input).
inline void rms_norm(const float* input, int rows, int width,
                     const std::vector<float>& gain, float* output) {
  for (int row = 0; row < rows; ++row) {
    const float* source = input + static_cast<std::size_t>(row) * width;
    float* target = output + static_cast<std::size_t>(row) * width;
    double square_sum = 0.0;
    for (int channel = 0; channel < width; ++channel) {
      square_sum += static_cast<double>(source[channel]) * source[channel];
    }
    const float inverse = 1.0F /
        std::sqrt(static_cast<float>(square_sum / width) + 1.0e-6F);
    for (int channel = 0; channel < width; ++channel) {
      target[channel] = source[channel] * inverse *
                        gain[static_cast<std::size_t>(channel)];
    }
  }
}

struct ActorInput {
  std::array<float, static_cast<std::size_t>(kPlanes) * kCells> planes{};
  std::array<std::array<float, kHistoryInput>, kHistorySeries> history{};
  // Eight channel-major masks: four all-but-one directions, then four half.
  std::array<std::uint8_t, 8 * kCells> move_legal{};
  std::array<std::uint8_t, kCells> build_legal{};
  int turn = 0;
};

// Persistent public state carried between turns. This is intentionally much
// richer than the two grouped model inputs. This synthetic fixture is not the
// live adapter's exact history layout; report both sizes separately.
struct GameMemory {
  std::vector<std::int32_t> spatial_deltas = std::vector<std::int32_t>(
      static_cast<std::size_t>(2 * kSpatialRingTurns * kCells));
  std::array<std::int32_t, 4 * kScoreboardWindow> complete_scoreboard{};
  std::array<std::int16_t, kCells> last_armies{};
  std::array<std::uint16_t, kCells> turns_since_seen{};
  std::array<std::uint8_t, kCells> last_owner{};
  std::array<std::uint8_t, kCells> last_terrain{};
  std::array<std::uint8_t, kCells> ever_seen{};
  std::uint32_t current_turn = 0;
  std::uint32_t history_count = 0;
};

inline std::size_t game_memory_bytes(const GameMemory& memory) {
  return memory.spatial_deltas.size() * sizeof(std::int32_t) +
         memory.complete_scoreboard.size() * sizeof(std::int32_t) +
         memory.last_armies.size() * sizeof(std::int16_t) +
         memory.turns_since_seen.size() * sizeof(std::uint16_t) +
         memory.last_owner.size() * sizeof(std::uint8_t) +
         memory.last_terrain.size() * sizeof(std::uint8_t) +
         memory.ever_seen.size() * sizeof(std::uint8_t) +
         sizeof(memory.current_turn) +
         sizeof(memory.history_count);
}

constexpr std::size_t full_history_payload_bytes() {
  return 2ULL * kSpatialRingTurns * kCells * sizeof(std::int32_t) +
         2ULL * kCells * sizeof(std::int32_t) +
         4ULL * kScoreboardWindow * sizeof(std::int32_t) +
         kScoreboardWindow * sizeof(std::uint8_t);
}

// Signed log-spaced aggregation windows over delta lags: 4-7, 8-15, 16-31,
// 32-63, 64-127, 128-255, 256-511, 512-1199. Callers only pass lag >= 4.
constexpr int window_of_lag(int lag) {
  if (lag < 8) return 0;
  if (lag < 16) return 1;
  if (lag < 32) return 2;
  if (lag < 64) return 3;
  if (lag < 128) return 4;
  if (lag < 256) return 5;
  if (lag < 512) return 6;
  return 7;
}

inline ActorInput synthetic_input(int turn, GameMemory* memory) {
  ActorInput result;
  result.turn = turn;
  memory->current_turn = static_cast<std::uint32_t>(turn);
  const float phase = std::clamp(static_cast<float>(turn) / 800.0F, 0.0F, 1.0F);
  const int visible_radius = turn < 50 ? 4 : (turn < 600 ? 11 : 20);
  for (int row = 0; row < kBoard; ++row) {
    for (int col = 0; col < kBoard; ++col) {
      const int cell = row * kBoard + col;
      const bool mountain = ((row * 7 + col * 11) % 41 == 0) && cell != 44;
      const bool visible = row + col <= visible_radius ||
                           (turn >= 400 && row >= 11 && col >= 9);
      const int owner = !mountain && (row < 3 + turn / 130)
                            ? 1
                            : (!mountain && turn >= 300 && row > 15 ? 2 : 0);
      const float army = mountain ? 0.0F
                                  : static_cast<float>(1 +
                                      ((row * 13 + col * 17 + turn / 10) % 97));
      auto set = [&](int plane, float value) {
        result.planes[static_cast<std::size_t>(plane * kCells + cell)] = value;
      };
      set(0, mountain ? 1.0F : 0.0F);
      set(1, visible ? 1.0F : 0.0F);
      set(2, visible && owner == 1 ? 1.0F : 0.0F);
      set(3, visible && owner == 2 ? 1.0F : 0.0F);
      set(4, visible && owner == 0 ? 1.0F : 0.0F);
      set(5, std::log1p(army) / std::log(2000.0F));
      set(6, std::clamp(army / 64.0F, 0.0F, 4.0F));
      set(7, static_cast<float>(row) / 20.0F);
      set(8, static_cast<float>(col) / 20.0F);
      for (int plane = 9; plane < 33; ++plane) {
        const float hash = static_cast<float>(
            ((cell * (plane + 3) + turn * (plane + 1)) % 101)) /
            100.0F;
        set(plane, (plane % 3 == 0 ? phase : 1.0F - phase) * hash);
      }
      constexpr int move_dr[4] = {-1, 1, 0, 0};
      constexpr int move_dc[4] = {0, 0, -1, 1};
      for (int direction = 0; direction < 4; ++direction) {
        const int destination_row = row + move_dr[direction];
        const int destination_col = col + move_dc[direction];
        const bool destination_ok = destination_row >= 0 &&
            destination_row < kBoard && destination_col >= 0 &&
            destination_col < kBoard &&
            ((destination_row * 7 + destination_col * 11) % 41 != 0);
        const bool source_ok = !mountain && owner == 1 && army > 1.0F;
        result.move_legal[static_cast<std::size_t>(direction * kCells + cell)] =
            static_cast<std::uint8_t>(source_ok && destination_ok);
        result.move_legal[static_cast<std::size_t>((4 + direction) * kCells + cell)] =
            static_cast<std::uint8_t>(source_ok && destination_ok && army > 2.0F);
      }
      result.build_legal[static_cast<std::size_t>(cell)] =
          static_cast<std::uint8_t>(turn >= 40 && !mountain && owner == 1 &&
                                    army >= 20.0F);
      memory->last_armies[static_cast<std::size_t>(cell)] =
          static_cast<std::int16_t>(army);
      memory->last_owner[static_cast<std::size_t>(cell)] =
          static_cast<std::uint8_t>(owner);
      memory->last_terrain[static_cast<std::size_t>(cell)] =
          static_cast<std::uint8_t>(mountain);
      memory->ever_seen[static_cast<std::size_t>(cell)] =
          static_cast<std::uint8_t>(visible);
      memory->turns_since_seen[static_cast<std::size_t>(cell)] =
          static_cast<std::uint16_t>(visible ? 0 : std::min(turn, 65535));
      const std::size_t ring_slot =
          static_cast<std::size_t>(turn % kSpatialRingTurns);
      const std::int32_t own_delta = turn > 0
          ? static_cast<std::int32_t>(std::lround(
                std::sin(static_cast<float>(cell + turn) * 0.071F) * 200.0F))
          : 0;
      const std::int32_t enemy_delta = turn > 0 && visible
          ? static_cast<std::int32_t>(std::lround(
                std::cos(static_cast<float>(cell * 3 + turn) * 0.047F) * 200.0F))
          : 0;
      memory->spatial_deltas[ring_slot * kCells + cell] = own_delta;
      memory->spatial_deltas[(kSpatialRingTurns + ring_slot) * kCells + cell] = enemy_delta;
    }
  }
  memory->history_count = static_cast<std::uint32_t>(
      std::min(turn + 1, kSpatialRingTurns));
  // History planes stream the delta ring once, lag-outer, instead of taking
  // per-cell random strides. Integer sums are exact, so every plane matches
  // the per-cell formulation bit for bit.
  std::array<std::int32_t, static_cast<std::size_t>(2 * 4) * kCells> exact{};
  std::array<std::int64_t, static_cast<std::size_t>(2 * 8) * kCells> window_sums{};
  const int available = static_cast<int>(memory->history_count);
  for (int lag = 0; lag < available; ++lag) {
    const int slot = (turn - lag) % kSpatialRingTurns;
    for (int side = 0; side < 2; ++side) {
      const std::int32_t* ring = memory->spatial_deltas.data() +
          static_cast<std::size_t>((side * kSpatialRingTurns + slot)) * kCells;
      if (lag < 4) {
        std::int32_t* target = exact.data() +
            static_cast<std::size_t>(side * 4 + lag) * kCells;
        for (int cell = 0; cell < kCells; ++cell) target[cell] = ring[cell];
      } else {
        std::int64_t* target = window_sums.data() +
            static_cast<std::size_t>(side * 8 + window_of_lag(lag)) * kCells;
        for (int cell = 0; cell < kCells; ++cell) target[cell] += ring[cell];
      }
    }
  }
  const auto normalize_delta = [](std::int64_t value) {
    if (value == 0) return 0.0F;
    const float magnitude = std::log1p(static_cast<float>(
        value < 0 ? -value : value));
    return (value < 0 ? -magnitude : magnitude) / std::log(500.0F);
  };
  for (int side = 0; side < 2; ++side) {
    for (int lag = 0; lag < 4; ++lag) {
      const int plane = 33 + side * kHistoryPlanes + lag;
      const std::int32_t* source = exact.data() +
          static_cast<std::size_t>(side * 4 + lag) * kCells;
      for (int cell = 0; cell < kCells; ++cell) {
        result.planes[static_cast<std::size_t>(plane * kCells + cell)] =
            normalize_delta(source[cell]);
      }
    }
    for (int window = 0; window < 8; ++window) {
      const int plane = 33 + side * kHistoryPlanes + 4 + window;
      const std::int64_t* source = window_sums.data() +
          static_cast<std::size_t>(side * 8 + window) * kCells;
      for (int cell = 0; cell < kCells; ++cell) {
        result.planes[static_cast<std::size_t>(plane * kCells + cell)] =
            normalize_delta(source[cell]);
      }
    }
  }
  const int capped = std::min(turn, kScoreboardWindow - 1);
  for (int tick = 0; tick <= capped; ++tick) {
    memory->complete_scoreboard[static_cast<std::size_t>(
        0 * kScoreboardWindow + tick)] =
        32 + tick / 2;
    memory->complete_scoreboard[static_cast<std::size_t>(
        1 * kScoreboardWindow + tick)] =
        30 + tick / 3;
    memory->complete_scoreboard[static_cast<std::size_t>(
        2 * kScoreboardWindow + tick)] =
        20 + tick / 20;
    memory->complete_scoreboard[static_cast<std::size_t>(
        3 * kScoreboardWindow + tick)] =
        18 + tick / 24;
  }
  for (int series = 0; series < kHistorySeries; ++series) {
    for (int player = 0; player < 2; ++player) {
      for (int slot = 0; slot < kScoreboardWindow; ++slot) {
        const int source_turn = turn - (kScoreboardWindow - 1 - slot);
        const std::size_t output_index = static_cast<std::size_t>(
            player * kScoreboardWindow + slot);
        if (source_turn < 0) {
          result.history[static_cast<std::size_t>(series)][output_index] =
              0.0F;
          continue;
        }
        const float raw = static_cast<float>(memory->complete_scoreboard[
            static_cast<std::size_t>((series * 2 + player) *
                                     kScoreboardWindow + source_turn)]);
        result.history[static_cast<std::size_t>(series)][output_index] =
            series == 0
                ? std::log1p(raw) / std::log(2000.0F)
                : raw / static_cast<float>(kCells);
      }
    }
  }
  return result;
}

struct LocalBlock {
  std::vector<float> norm;
  std::vector<std::int8_t> depthwise;
  std::vector<float> depthwise_scale;
  std::vector<float> depthwise_bias;
  Q8Matrix gate_up;
  Q8Matrix down;
  std::vector<float> layer_scale;
  // Derived [tap][channel] copy of `depthwise` for contiguous accumulation;
  // carries no additional logical parameters.
  std::vector<std::int8_t> depthwise_taps;

  LocalBlock(SplitMix64* random, Accounting* accounting)
      : norm(parameter_vector(kLocal, 1.0F, accounting, random)),
        depthwise(static_cast<std::size_t>(kLocal * kLocalKernel * kLocalKernel)),
        depthwise_scale(static_cast<std::size_t>(kLocal)),
        depthwise_bias(parameter_vector(kLocal, 0.0F, accounting, random)),
        gate_up(kLocal, 2 * kExpansion, std::sqrt(2.0F / kLocal), random,
                accounting),
        down(kExpansion, kLocal, std::sqrt(1.0F / kExpansion), random,
             accounting),
        layer_scale(parameter_vector(kLocal, 0.02F, accounting, random)) {
    accounting->parameters += depthwise.size();
    accounting->q8_weight_bytes += depthwise.size();
    accounting->q8_scale_bytes += depthwise_scale.size() * sizeof(float);
    for (int channel = 0; channel < kLocal; ++channel) {
      depthwise_scale[static_cast<std::size_t>(channel)] = 0.005F;
      for (int tap = 0; tap < kLocalKernel * kLocalKernel; ++tap) {
        depthwise[static_cast<std::size_t>(channel * kLocalKernel * kLocalKernel + tap)] =
            random->q8();
      }
    }
    depthwise_taps.resize(depthwise.size());
    for (int channel = 0; channel < kLocal; ++channel) {
      for (int tap = 0; tap < kLocalKernel * kLocalKernel; ++tap) {
        depthwise_taps[static_cast<std::size_t>(tap * kLocal + channel)] =
            depthwise[static_cast<std::size_t>(
                channel * kLocalKernel * kLocalKernel + tap)];
      }
    }
  }

  void apply(float* state, Kernel kernel, Scratch* scratch) const {
    rms_norm(state, kCells, kLocal, norm, scratch->cells_norm.data());
    // One shared activation scale across the whole board, as the spec's
    // depthwise stage defines.
    float max_value = 0.0F;
    for (std::size_t index = 0; index < scratch->cells_norm.size(); ++index) {
      max_value = std::max(max_value, std::abs(scratch->cells_norm[index]));
    }
    const float activation_scale = max_value > 1.0e-20F ? max_value / 127.0F : 1.0F;
    const float inverse = 1.0F / activation_scale;
    for (std::size_t index = 0; index < scratch->cells_norm.size(); ++index) {
      scratch->cells_q8[index] = static_cast<std::int8_t>(
          static_cast<int>(round_nearest(std::clamp(
              scratch->cells_norm[index] * inverse, -127.0F, 127.0F))));
    }
    constexpr int radius = kLocalKernel / 2;
    for (int row = 0; row < kBoard; ++row) {
      const int kr_low = std::max(-radius, -row);
      const int kr_high = std::min(radius, kBoard - 1 - row);
      for (int col = 0; col < kBoard; ++col) {
        const int cell = row * kBoard + col;
        const int kc_low = std::max(-radius, -col);
        const int kc_high = std::min(radius, kBoard - 1 - col);
        std::int32_t accumulator[kLocal];
        std::memset(accumulator, 0, sizeof(accumulator));
        for (int kr = kr_low; kr <= kr_high; ++kr) {
          for (int kc = kc_low; kc <= kc_high; ++kc) {
            const int source_cell = (row + kr) * kBoard + col + kc;
            const int tap = (kr + radius) * kLocalKernel + kc + radius;
            const std::int8_t* source = scratch->cells_q8.data() +
                static_cast<std::size_t>(source_cell) * kLocal;
            const std::int8_t* taps = depthwise_taps.data() +
                static_cast<std::size_t>(tap) * kLocal;
            for (int channel = 0; channel < kLocal; ++channel) {
              accumulator[channel] +=
                  static_cast<std::int32_t>(source[channel]) *
                  static_cast<std::int32_t>(taps[channel]);
            }
          }
        }
        float* target = scratch->conv_out.data() +
            static_cast<std::size_t>(cell) * kLocal;
        for (int channel = 0; channel < kLocal; ++channel) {
          target[channel] =
              static_cast<float>(accumulator[channel]) * activation_scale *
                  depthwise_scale[static_cast<std::size_t>(channel)] +
              depthwise_bias[static_cast<std::size_t>(channel)];
        }
      }
    }
    gate_up.apply(scratch->conv_out.data(), kCells,
                  scratch->local_gate_up.data(), kernel, scratch);
    for (int cell = 0; cell < kCells; ++cell) {
      const float* source = scratch->local_gate_up.data() +
                            static_cast<std::size_t>(cell) * kLocalGate;
      float* target = scratch->local_hidden.data() +
                      static_cast<std::size_t>(cell) * kExpansion;
      for (int channel = 0; channel < kExpansion; ++channel) {
        target[channel] = silu(source[channel]) * source[kExpansion + channel];
      }
    }
    down.apply(scratch->local_hidden.data(), kCells,
               scratch->local_update.data(), kernel, scratch);
    for (int cell = 0; cell < kCells; ++cell) {
      for (int channel = 0; channel < kLocal; ++channel) {
        const std::size_t index = static_cast<std::size_t>(cell * kLocal + channel);
        state[index] += scratch->local_update[index] *
                        layer_scale[static_cast<std::size_t>(channel)];
      }
    }
  }
};

struct GlobalBlock {
  std::vector<float> attention_norm;
  Q8Matrix query;
  Q8Matrix key;
  Q8Matrix value;
  Q8Matrix attention_out;
  std::vector<float> attention_scale;
  std::vector<float> ffn_norm;
  Q8Matrix gate_up;
  Q8Matrix down;
  std::vector<float> ffn_scale;

  GlobalBlock(SplitMix64* random, Accounting* accounting)
      : attention_norm(parameter_vector(kWidth, 1.0F, accounting, random)),
        query(kWidth, kWidth, std::sqrt(1.0F / kWidth), random, accounting),
        key(kWidth, kWidth, std::sqrt(1.0F / kWidth), random, accounting),
        value(kWidth, kWidth, std::sqrt(1.0F / kWidth), random, accounting),
        attention_out(kWidth, kWidth, std::sqrt(1.0F / kWidth), random,
                      accounting),
        attention_scale(parameter_vector(kWidth, 0.02F, accounting, random)),
        ffn_norm(parameter_vector(kWidth, 1.0F, accounting, random)),
        gate_up(kWidth, 2 * kFfn, std::sqrt(2.0F / kWidth), random, accounting),
        down(kFfn, kWidth, std::sqrt(1.0F / kFfn), random, accounting),
        ffn_scale(parameter_vector(kWidth, 0.02F, accounting, random)) {}

  void apply(float* tokens, Kernel kernel, const float* rope_cos,
             const float* rope_sin, const float* attention_bias,
             Scratch* scratch) const {
    rms_norm(tokens, kTokens, kWidth, attention_norm,
             scratch->tokens_norm.data());
    // One quantization pass feeds all three projections: identical rows,
    // identical scale rule, identical codes.
    query.quantize_rows(scratch->tokens_norm.data(), kTokens, scratch);
    query.gemm_quantized(*scratch, kTokens, scratch->attn_q.data(), kernel);
    key.gemm_quantized(*scratch, kTokens, scratch->attn_k.data(), kernel);
    value.gemm_quantized(*scratch, kTokens, scratch->attn_v.data(), kernel);
    // 2-D RoPE on spatial tokens, from tables built once at load. Nonspatial
    // tokens intentionally do not get an invented coordinate.
    for (int token = 0; token < kPatchTokens; ++token) {
      const int row = token / kPatchSide;
      const int col = token % kPatchSide;
      const float* cos_row = rope_cos + static_cast<std::size_t>(row) * kRopeFrequencies;
      const float* sin_row = rope_sin + static_cast<std::size_t>(row) * kRopeFrequencies;
      const float* cos_col = rope_cos + static_cast<std::size_t>(col) * kRopeFrequencies;
      const float* sin_col = rope_sin + static_cast<std::size_t>(col) * kRopeFrequencies;
      for (int head = 0; head < kHeads; ++head) {
        float* qh = scratch->attn_q.data() +
            static_cast<std::size_t>(token * kWidth + head * kHeadWidth);
        float* kh = scratch->attn_k.data() +
            static_cast<std::size_t>(token * kWidth + head * kHeadWidth);
        for (int pair = 0; pair < kRopePairs; ++pair) {
          const int frequency_index = pair % kRopeFrequencies;
          const float cosine = (pair < kRopeFrequencies ? cos_row : cos_col)[frequency_index];
          const float sine = (pair < kRopeFrequencies ? sin_row : sin_col)[frequency_index];
          const int a = 2 * pair;
          const int b = a + 1;
          const float q0 = qh[a], q1 = qh[b], k0 = kh[a], k1 = kh[b];
          qh[a] = q0 * cosine - q1 * sine;
          qh[b] = q0 * sine + q1 * cosine;
          kh[a] = k0 * cosine - k1 * sine;
          kh[b] = k0 * sine + k1 * cosine;
        }
      }
    }
    std::memset(scratch->attended.data(), 0,
                scratch->attended.size() * sizeof(float));
    std::array<float, kTokens> logits{};
    const float inverse_sqrt = 1.0F / std::sqrt(static_cast<float>(kHeadWidth));
    for (int head = 0; head < kHeads; ++head) {
      for (int destination = 0; destination < kTokens; ++destination) {
        const float* qh = scratch->attn_q.data() +
            static_cast<std::size_t>(destination * kWidth + head * kHeadWidth);
        float maximum = -std::numeric_limits<float>::infinity();
        for (int source = 0; source < kTokens; ++source) {
          const float* kh = scratch->attn_k.data() +
              static_cast<std::size_t>(source * kWidth + head * kHeadWidth);
          float dot = 0.0F;
          for (int channel = 0; channel < kHeadWidth; ++channel) dot += qh[channel] * kh[channel];
          float bias = 0.0F;
          if (destination < kPatchTokens && source < kPatchTokens) {
            const int dr = destination / kPatchSide - source / kPatchSide +
                           kPatchSide - 1;
            const int dc = destination % kPatchSide - source % kPatchSide +
                           kPatchSide - 1;
            bias = attention_bias[static_cast<std::size_t>(
                (head * kBiasSpan + dr) * kBiasSpan + dc)];
          }
          logits[static_cast<std::size_t>(source)] = dot * inverse_sqrt + bias;
          maximum = std::max(maximum, logits[static_cast<std::size_t>(source)]);
        }
        float denominator = 0.0F;
        for (int source = 0; source < kTokens; ++source) {
          logits[static_cast<std::size_t>(source)] =
              exp_activation(logits[static_cast<std::size_t>(source)] - maximum);
          denominator += logits[static_cast<std::size_t>(source)];
        }
        float* target = scratch->attended.data() +
            static_cast<std::size_t>(destination * kWidth + head * kHeadWidth);
        for (int source = 0; source < kTokens; ++source) {
          const float probability = logits[static_cast<std::size_t>(source)] / denominator;
          const float* vh = scratch->attn_v.data() +
              static_cast<std::size_t>(source * kWidth + head * kHeadWidth);
          for (int channel = 0; channel < kHeadWidth; ++channel) {
            target[channel] += probability * vh[channel];
          }
        }
      }
    }
    attention_out.apply(scratch->attended.data(), kTokens,
                        scratch->token_update.data(), kernel, scratch);
    for (int token = 0; token < kTokens; ++token) {
      for (int channel = 0; channel < kWidth; ++channel) {
        const std::size_t index = static_cast<std::size_t>(token * kWidth + channel);
        tokens[index] += scratch->token_update[index] *
                         attention_scale[static_cast<std::size_t>(channel)];
      }
    }
    rms_norm(tokens, kTokens, kWidth, ffn_norm, scratch->tokens_norm.data());
    gate_up.apply(scratch->tokens_norm.data(), kTokens,
                  scratch->global_gate_up.data(), kernel, scratch);
    for (int token = 0; token < kTokens; ++token) {
      const float* source = scratch->global_gate_up.data() +
          static_cast<std::size_t>(token) * kGlobalGate;
      float* target = scratch->global_hidden.data() +
          static_cast<std::size_t>(token) * kFfn;
      for (int channel = 0; channel < kFfn; ++channel) {
        target[channel] = silu(source[channel]) * source[kFfn + channel];
      }
    }
    down.apply(scratch->global_hidden.data(), kTokens,
               scratch->token_update.data(), kernel, scratch);
    for (int token = 0; token < kTokens; ++token) {
      for (int channel = 0; channel < kWidth; ++channel) {
        const std::size_t index = static_cast<std::size_t>(token * kWidth + channel);
        tokens[index] += scratch->token_update[index] *
                         ffn_scale[static_cast<std::size_t>(channel)];
      }
    }
  }
};

struct ActorOutput {
  std::array<float, static_cast<std::size_t>(kEdgeRows) * 2> move_logits{};
  std::array<float, kCells> build_logits{};
  std::array<float, kActionTypes> type_logits{};
  std::array<float, kValueBins> value_logits{};
  std::uint64_t checksum = 0;
};

struct PhaseTimes {
  double local_encode_and_tokenize_ms = 0.0;
  double global_ms = 0.0;
  double local_decode_ms = 0.0;
  double heads_and_legal_decode_ms = 0.0;
};

class Model {
 public:
  explicit Model(const std::string& q8_path = "")
      : weight_bytes_(load_weights(q8_path)),
        random_(0x4c473435ULL,
                weight_bytes_.empty() ? nullptr : weight_bytes_.data(),
                weight_bytes_.size()),
        input_gains_(parameter_vector(kPlanes, 1.0F, &accounting_, &random_)),
        stem_(kPlanes * 3 * 3, kLocal, std::sqrt(2.0F / (kPlanes * 9)),
              &random_, &accounting_),
        stem_bias_(parameter_vector(kLocal, 0.0F, &accounting_, &random_)),
        stem_norm_(parameter_vector(kLocal, 1.0F, &accounting_, &random_)),
        patch_projection_(kLocal * kPatch * kPatch, kWidth,
                          std::sqrt(2.0F / (kLocal * 9)), &random_,
                          &accounting_),
        patch_bias_(parameter_vector(kWidth, 0.0F, &accounting_, &random_)),
        patch_norm_(parameter_vector(kWidth, 1.0F, &accounting_, &random_)),
        context_projection_(kWidth, kLocal, std::sqrt(1.0F / kWidth),
                            &random_, &accounting_),
        skip_projection_(kLocal, kLocal, std::sqrt(1.0F / kLocal),
                         &random_, &accounting_),
        fusion_bias_(parameter_vector(kLocal, 0.0F, &accounting_, &random_)),
        edge_hidden_(2 * kLocal + kDirection, kEdgeHidden,
                     std::sqrt(2.0F / (2 * kLocal + kDirection)), &random_,
                     &accounting_),
        edge_hidden_bias_(parameter_vector(kEdgeHidden, 0.0F, &accounting_, &random_)),
        edge_norm_(parameter_vector(kEdgeHidden, 1.0F, &accounting_, &random_)),
        edge_output_(kEdgeHidden, 2, std::sqrt(1.0F / kEdgeHidden), &random_,
                     &accounting_),
        edge_output_bias_(parameter_vector(2, 0.0F, &accounting_, &random_)),
        build_hidden_(kLocal, kBuildHidden, std::sqrt(2.0F / kLocal), &random_,
                      &accounting_),
        build_hidden_bias_(parameter_vector(kBuildHidden, 0.0F, &accounting_, &random_)),
        build_output_(kBuildHidden, 1, std::sqrt(1.0F / kBuildHidden), &random_,
                      &accounting_),
        build_output_bias_(parameter_vector(1, 0.0F, &accounting_, &random_)),
        type_hidden_(kWidth, kTypeHidden, std::sqrt(2.0F / kWidth), &random_,
                     &accounting_),
        type_hidden_bias_(parameter_vector(kTypeHidden, 0.0F, &accounting_, &random_)),
        type_output_(kTypeHidden, kActionTypes,
                     std::sqrt(1.0F / kTypeHidden), &random_, &accounting_),
        type_output_bias_(parameter_vector(kActionTypes, 0.0F, &accounting_, &random_)),
        value_output_(kWidth, kValueBins, std::sqrt(1.0F / kWidth), &random_,
                      &accounting_),
        value_bias_(parameter_vector(kValueBins, 0.0F, &accounting_, &random_)),
        learned_tokens_(parameter_vector(kSpecialTokens * kWidth, 0.0F,
                                         &accounting_, &random_)),
        token_types_(parameter_vector(8 * kWidth, 0.0F, &accounting_, &random_)),
        relative_bias_(parameter_vector(2 * (2 * kBoard - 1) * kHeads, 0.0F,
                                         &accounting_, &random_)),
        final_global_norm_(parameter_vector(kWidth, 1.0F, &accounting_, &random_)),
        final_local_norm_(parameter_vector(kLocal, 1.0F, &accounting_, &random_)) {
    encoder_.reserve(kEncoderBlocks);
    for (int index = 0; index < kEncoderBlocks; ++index) {
      encoder_.emplace_back(&random_, &accounting_);
    }
    history_.reserve(kHistorySeries);
    for (int index = 0; index < kHistorySeries; ++index) {
      history_.emplace_back(&random_, &accounting_);
    }
    global_.reserve(kGlobalBlocks);
    for (int index = 0; index < kGlobalBlocks; ++index) {
      global_.emplace_back(&random_, &accounting_);
    }
    decoder_.reserve(kDecoderBlocks);
    for (int index = 0; index < kDecoderBlocks; ++index) {
      decoder_.emplace_back(&random_, &accounting_);
    }
    if (accounting_.parameters != kExpectedParameters) {
      throw std::runtime_error("LG-45 runtime parameter ledger drift: got " +
                               std::to_string(accounting_.parameters));
    }
    if (random_.bytes != nullptr && random_.consumed != kExpectedParameters) {
      throw std::runtime_error("LG-45 q8 payload consumption drift: got " +
                               std::to_string(random_.consumed));
    }
    // Derived runtime tables; identical values to the previously inlined
    // per-reply libm expressions, computed once.
    for (int position = 0; position < kPatchSide; ++position) {
      for (int frequency_index = 0; frequency_index < kRopeFrequencies;
           ++frequency_index) {
        const float angle = static_cast<float>(position) *
            std::pow(10000.0F,
                     -2.0F * static_cast<float>(frequency_index) /
                         (kHeadWidth / 2));
        rope_cos_[static_cast<std::size_t>(
            position * kRopeFrequencies + frequency_index)] = std::cos(angle);
        rope_sin_[static_cast<std::size_t>(
            position * kRopeFrequencies + frequency_index)] = std::sin(angle);
      }
    }
    for (int head = 0; head < kHeads; ++head) {
      for (int dr = 0; dr < kBiasSpan; ++dr) {
        for (int dc = 0; dc < kBiasSpan; ++dc) {
          attention_bias_[static_cast<std::size_t>(
              (head * kBiasSpan + dr) * kBiasSpan + dc)] =
              relative_bias_[static_cast<std::size_t>(
                  head * (2 * kBoard - 1) + dr + kBiasBase)] +
              relative_bias_[static_cast<std::size_t>(
                  kHeads * (2 * kBoard - 1) + head * (2 * kBoard - 1) + dc +
                  kBiasBase)];
        }
      }
    }
    for (int direction = 0; direction < 4; ++direction) {
      for (int index = 0; index < kDirection; ++index) {
        direction_encoding_[static_cast<std::size_t>(
            direction * kDirection + index)] =
            std::sin(static_cast<float>((direction + 1) * (index + 1)) * 0.17F);
      }
    }
    scratch_ = std::make_unique<Scratch>();
    weight_bytes_.clear();
    weight_bytes_.shrink_to_fit();
    random_.bytes = nullptr;
    random_.size = 0;
  }

  const Accounting& accounting() const { return accounting_; }

  ActorOutput forward(const ActorInput& input, int exit_blocks,
                      Kernel requested_kernel,
                      PhaseTimes* phase_times = nullptr) const {
    if (exit_blocks != 7 && exit_blocks != 9 && exit_blocks != 11) {
      throw std::runtime_error("LG-45 deployment exit must be 7, 9, or 11");
    }
    const Kernel kernel = resolve_kernel(requested_kernel);
    Scratch& s = *scratch_;
    using Clock = std::chrono::steady_clock;
    const auto phase_started = Clock::now();
    for (int row = 0; row < kBoard; ++row) {
      for (int col = 0; col < kBoard; ++col) {
        float* target = s.image_rows.data() +
            static_cast<std::size_t>((row * kBoard + col) * kStemInputs);
        int index = 0;
        for (int plane = 0; plane < kPlanes; ++plane) {
          for (int kr = -1; kr <= 1; ++kr) {
            for (int kc = -1; kc <= 1; ++kc) {
              const int source_row = row + kr;
              const int source_col = col + kc;
              target[index++] = source_row >= 0 && source_row < kBoard &&
                                        source_col >= 0 && source_col < kBoard
                  ? input.planes[static_cast<std::size_t>(
                        plane * kCells + source_row * kBoard + source_col)] *
                        input_gains_[static_cast<std::size_t>(plane)]
                  : 0.0F;
            }
          }
        }
      }
    }
    stem_.apply(s.image_rows.data(), kCells, s.local.data(), kernel, &s);
    add_bias(s.local.data(), kCells, stem_bias_);
    rms_norm(s.local.data(), kCells, kLocal, stem_norm_, s.local.data());
    for (const LocalBlock& block : encoder_) block.apply(s.local.data(), kernel, &s);
    std::memcpy(s.local_skip.data(), s.local.data(),
                s.local.size() * sizeof(float));

    for (int pr = 0; pr < kPatchSide; ++pr) {
      for (int pc = 0; pc < kPatchSide; ++pc) {
        float* target = s.patch_rows.data() +
            static_cast<std::size_t>((pr * kPatchSide + pc) * kPatchInputs);
        int index = 0;
        for (int channel = 0; channel < kLocal; ++channel) {
          for (int kr = 0; kr < kPatch; ++kr) {
            for (int kc = 0; kc < kPatch; ++kc) {
              const int cell = (pr * kPatch + kr) * kBoard + pc * kPatch + kc;
              target[index++] =
                  s.local[static_cast<std::size_t>(cell * kLocal + channel)];
            }
          }
        }
      }
    }
    patch_projection_.apply(s.patch_rows.data(), kPatchTokens,
                            s.patches.data(), kernel, &s);
    add_bias(s.patches.data(), kPatchTokens, patch_bias_);
    rms_norm(s.patches.data(), kPatchTokens, kWidth, patch_norm_,
             s.patches.data());

    std::memcpy(s.tokens.data(), s.patches.data(),
                s.patches.size() * sizeof(float));
    for (int series = 0; series < kHistorySeries; ++series) {
      history_[static_cast<std::size_t>(series)].apply(
          input.history[static_cast<std::size_t>(series)].data(), kernel, &s,
          s.tokens.data() +
              static_cast<std::size_t>((kPatchTokens + series) * kWidth));
    }
    std::memcpy(
        s.tokens.data() +
            static_cast<std::size_t>((kPatchTokens + kHistorySeries) * kWidth),
        learned_tokens_.data(), learned_tokens_.size() * sizeof(float));
    for (int token = 0; token < kTokens; ++token) {
      const int type = token < kPatchTokens ? 0
          : (token == kPatchTokens ? 1
          : (token == kPatchTokens + 1 ? 2
          : std::min(7, token - kPatchTokens + 1)));
      for (int channel = 0; channel < kWidth; ++channel) {
        s.tokens[static_cast<std::size_t>(token * kWidth + channel)] +=
            token_types_[static_cast<std::size_t>(type * kWidth + channel)];
      }
    }
    const auto local_encode_finished = Clock::now();
    for (int index = 0; index < exit_blocks; ++index) {
      global_[static_cast<std::size_t>(index)].apply(
          s.tokens.data(), kernel, rope_cos_.data(), rope_sin_.data(),
          attention_bias_.data(), &s);
    }
    rms_norm(s.tokens.data(), kTokens, kWidth, final_global_norm_,
             s.tokens.data());
    const auto global_finished = Clock::now();

    context_projection_.apply(s.tokens.data(), kPatchTokens,
                              s.context.data(), kernel, &s);
    skip_projection_.apply(s.local_skip.data(), kCells, s.skip.data(), kernel,
                           &s);
    for (int row = 0; row < kBoard; ++row) {
      for (int col = 0; col < kBoard; ++col) {
        const int cell = row * kBoard + col;
        const int patch = (row / kPatch) * kPatchSide + col / kPatch;
        for (int channel = 0; channel < kLocal; ++channel) {
          const std::size_t index = static_cast<std::size_t>(cell * kLocal + channel);
          s.local[index] = silu(s.skip[index] +
              s.context[static_cast<std::size_t>(patch * kLocal + channel)] +
              fusion_bias_[static_cast<std::size_t>(channel)]);
        }
      }
    }
    for (const LocalBlock& block : decoder_) block.apply(s.local.data(), kernel, &s);
    rms_norm(s.local.data(), kCells, kLocal, final_local_norm_,
             s.local.data());
    const auto local_decode_finished = Clock::now();

    ActorOutput output;
    for (int cell = 0; cell < kCells; ++cell) {
      const int row = cell / kBoard;
      const int col = cell % kBoard;
      constexpr int dr[4] = {-1, 1, 0, 0};
      constexpr int dc[4] = {0, 0, -1, 1};
      for (int direction = 0; direction < 4; ++direction) {
        float* target = s.edge_rows.data() + static_cast<std::size_t>(
            (cell * 4 + direction) * kEdgeInputs);
        std::copy_n(s.local.data() + static_cast<std::ptrdiff_t>(cell * kLocal),
                    kLocal, target);
        const int nr = row + dr[direction], nc = col + dc[direction];
        if (nr >= 0 && nr < kBoard && nc >= 0 && nc < kBoard) {
          std::copy_n(s.local.data() +
                          static_cast<std::ptrdiff_t>((nr * kBoard + nc) * kLocal),
                      kLocal, target + kLocal);
        } else {
          std::fill_n(target + kLocal, kLocal, 0.0F);
        }
        std::copy_n(direction_encoding_.data() +
                        static_cast<std::size_t>(direction * kDirection),
                    kDirection, target + 2 * kLocal);
      }
    }
    edge_hidden_.apply(s.edge_rows.data(), kEdgeRows, s.edge_hidden.data(),
                       kernel, &s);
    add_bias(s.edge_hidden.data(), kEdgeRows, edge_hidden_bias_);
    rms_norm(s.edge_hidden.data(), kEdgeRows, kEdgeHidden, edge_norm_,
             s.edge_norm.data());
    for (std::size_t index = 0; index < s.edge_norm.size(); ++index) {
      s.edge_norm[index] = silu(s.edge_norm[index]);
    }
    edge_output_.apply(s.edge_norm.data(), kEdgeRows,
                       output.move_logits.data(), kernel, &s);
    add_bias(output.move_logits.data(), kEdgeRows, edge_output_bias_);

    build_hidden_.apply(s.local.data(), kCells, s.build_hidden.data(), kernel,
                        &s);
    add_bias(s.build_hidden.data(), kCells, build_hidden_bias_);
    for (std::size_t index = 0; index < s.build_hidden.size(); ++index) {
      s.build_hidden[index] = silu(s.build_hidden[index]);
    }
    build_output_.apply(s.build_hidden.data(), kCells,
                        output.build_logits.data(), kernel, &s);
    add_bias(output.build_logits.data(), kCells, build_output_bias_);

    const int policy_token = kPatchTokens + kHistorySeries;
    const int value_token = policy_token + 1;
    type_hidden_.apply(
        s.tokens.data() + static_cast<std::size_t>(policy_token * kWidth), 1,
        s.type_hidden.data(), kernel, &s);
    add_bias(s.type_hidden.data(), 1, type_hidden_bias_);
    for (std::size_t index = 0; index < s.type_hidden.size(); ++index) {
      s.type_hidden[index] = silu(s.type_hidden[index]);
    }
    type_output_.apply(s.type_hidden.data(), 1, output.type_logits.data(),
                       kernel, &s);
    add_bias(output.type_logits.data(), 1, type_output_bias_);
    value_output_.apply(
        s.tokens.data() + static_cast<std::size_t>(value_token * kWidth), 1,
        output.value_logits.data(), kernel, &s);
    add_bias(output.value_logits.data(), 1, value_bias_);

    // Exercise exact mask/action decoding without making the benchmark depend
    // on arbitrary random action identities.
    float best = output.type_logits[2];
    std::uint64_t selected = 2;
    for (int cell = 0; cell < kCells; ++cell) {
      if (input.build_legal[static_cast<std::size_t>(cell)] &&
          output.build_logits[static_cast<std::size_t>(cell)] + output.type_logits[1] > best) {
        best = output.build_logits[static_cast<std::size_t>(cell)] + output.type_logits[1];
        selected = static_cast<std::uint64_t>(3 + cell);
      }
      for (int direction = 0; direction < 4; ++direction) {
        for (int split = 0; split < 2; ++split) {
          const int mask_channel = 4 * split + direction;
          if (!input.move_legal[static_cast<std::size_t>(
                  mask_channel * kCells + cell)]) continue;
          const std::size_t index = static_cast<std::size_t>((cell * 4 + direction) * 2 + split);
          if (output.move_logits[index] + output.type_logits[0] > best) {
            best = output.move_logits[index] + output.type_logits[0];
            selected = static_cast<std::uint64_t>(500 + index);
          }
        }
      }
    }
    std::uint32_t best_value = 0;
    for (std::uint32_t index = 1; index < kValueBins; ++index) {
      if (output.value_logits[index] > output.value_logits[best_value]) best_value = index;
    }
    output.checksum = selected * 1315423911ULL + best_value;
    if (phase_times != nullptr) {
      const auto finished = Clock::now();
      phase_times->local_encode_and_tokenize_ms =
          std::chrono::duration<double, std::milli>(local_encode_finished -
                                                    phase_started).count();
      phase_times->global_ms =
          std::chrono::duration<double, std::milli>(global_finished -
                                                    local_encode_finished).count();
      phase_times->local_decode_ms =
          std::chrono::duration<double, std::milli>(local_decode_finished -
                                                    global_finished).count();
      phase_times->heads_and_legal_decode_ms =
          std::chrono::duration<double, std::milli>(finished -
                                                    local_decode_finished).count();
    }
    return output;
  }

 private:
  static std::vector<std::int8_t> load_weights(const std::string& path) {
    if (path.empty()) return {};
    const std::uintmax_t size = std::filesystem::file_size(path);
    if (size != kExpectedParameters) {
      throw std::runtime_error("LG-45 q8 payload must contain exactly " +
                               std::to_string(kExpectedParameters) +
                               " bytes; got " + std::to_string(size));
    }
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("cannot open LG-45 q8 weight file: " + path);
    std::vector<std::int8_t> bytes(static_cast<std::size_t>(size));
    stream.read(reinterpret_cast<char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
    if (!stream) throw std::runtime_error("LG-45 q8 weight file is truncated");
    return bytes;
  }

  struct HistoryEncoder {
    Q8Matrix hidden;
    std::vector<float> hidden_bias;
    Q8Matrix output;
    std::vector<float> output_bias;
    std::vector<float> norm;
    HistoryEncoder(SplitMix64* random, Accounting* accounting)
        : hidden(kHistoryInput, kHistoryHidden,
                 std::sqrt(2.0F / kHistoryInput), random, accounting),
          hidden_bias(parameter_vector(kHistoryHidden, 0.0F, accounting, random)),
          output(kHistoryHidden, kWidth, std::sqrt(1.0F / kHistoryHidden),
                 random, accounting),
          output_bias(parameter_vector(kWidth, 0.0F, accounting, random)),
          norm(parameter_vector(kWidth, 1.0F, accounting, random)) {}
    void apply(const float* input, Kernel kernel, Scratch* scratch,
               float* target) const {
      hidden.apply(input, 1, scratch->history_hidden.data(), kernel, scratch);
      add_bias(scratch->history_hidden.data(), 1, hidden_bias);
      for (std::size_t index = 0; index < scratch->history_hidden.size(); ++index) {
        scratch->history_hidden[index] = silu(scratch->history_hidden[index]);
      }
      output.apply(scratch->history_hidden.data(), 1,
                   scratch->history_out.data(), kernel, scratch);
      add_bias(scratch->history_out.data(), 1, output_bias);
      rms_norm(scratch->history_out.data(), 1, kWidth, norm, target);
    }
  };

  std::vector<std::int8_t> weight_bytes_;
  mutable SplitMix64 random_;
  Accounting accounting_;
  std::vector<float> input_gains_;
  Q8Matrix stem_;
  std::vector<float> stem_bias_;
  std::vector<float> stem_norm_;
  std::vector<LocalBlock> encoder_;
  Q8Matrix patch_projection_;
  std::vector<float> patch_bias_;
  std::vector<float> patch_norm_;
  std::vector<HistoryEncoder> history_;
  std::vector<GlobalBlock> global_;
  Q8Matrix context_projection_;
  Q8Matrix skip_projection_;
  std::vector<float> fusion_bias_;
  std::vector<LocalBlock> decoder_;
  Q8Matrix edge_hidden_;
  std::vector<float> edge_hidden_bias_;
  std::vector<float> edge_norm_;
  Q8Matrix edge_output_;
  std::vector<float> edge_output_bias_;
  Q8Matrix build_hidden_;
  std::vector<float> build_hidden_bias_;
  Q8Matrix build_output_;
  std::vector<float> build_output_bias_;
  Q8Matrix type_hidden_;
  std::vector<float> type_hidden_bias_;
  Q8Matrix type_output_;
  std::vector<float> type_output_bias_;
  Q8Matrix value_output_;
  std::vector<float> value_bias_;
  std::vector<float> learned_tokens_;
  std::vector<float> token_types_;
  std::vector<float> relative_bias_;
  std::vector<float> final_global_norm_;
  std::vector<float> final_local_norm_;
  // Derived tables and scratch; no logical parameters live here.
  std::array<float, static_cast<std::size_t>(kPatchSide) * kRopeFrequencies> rope_cos_{};
  std::array<float, static_cast<std::size_t>(kPatchSide) * kRopeFrequencies> rope_sin_{};
  std::array<float, static_cast<std::size_t>(kHeads) * kBiasSpan * kBiasSpan> attention_bias_{};
  std::array<float, static_cast<std::size_t>(4) * kDirection> direction_encoding_{};
  std::unique_ptr<Scratch> scratch_;
};

}  // namespace lg45
