#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define GENBOT_X86_RUNTIME_SIMD 1
#else
#define GENBOT_X86_RUNTIME_SIMD 0
#endif

#include "features.hpp"
#include "sha256.hpp"

namespace genbot {

constexpr int kTrunkChannels = 48;
constexpr int kScalarHidden = 64;
constexpr int kScalarEmbed = 32;
constexpr int kTypeHidden = 64;
constexpr int kActionTypes = 3;
constexpr int kHeadSummaries = 8;
constexpr int kTensorCount = 56;
constexpr std::uint64_t kParameterCount = 308396;
constexpr std::size_t kExportHeaderBytes = 120;

struct TensorSpec {
  std::string name;
  std::vector<std::uint32_t> shape;
};

inline std::uint64_t element_count(const std::vector<std::uint32_t>& shape) {
  std::uint64_t count = 1;
  for (std::uint32_t dimension : shape) count *= dimension;
  return count;
}

inline std::vector<TensorSpec> actor_tensor_schema() {
  std::vector<TensorSpec> result;
  for (int block = 0; block < 6; ++block) {
    const std::string root = "blocks." + std::to_string(block) + ".";
    result.push_back({root + "conv1.b", {48}});
    result.push_back({root + "conv1.w", {48, 48, 3, 3}});
    result.push_back({root + "conv2.b", {48}});
    result.push_back({root + "conv2.w", {48, 48, 3, 3}});
    result.push_back({root + "film.b", {96}});
    result.push_back({root + "film.w", {96, 32}});
    if (block == 1 || block == 3 || block == 5) {
      result.push_back({root + "pool.b", {48}});
      result.push_back({root + "pool.w", {48, 96}});
    }
  }
  result.push_back({"build_head.b", {1}});
  result.push_back({"build_head.w", {1, 48, 1, 1}});
  result.push_back({"move_head.b", {8}});
  result.push_back({"move_head.w", {8, 48, 1, 1}});
  result.push_back({"scalar_mlp.hidden.b", {64}});
  result.push_back({"scalar_mlp.hidden.w", {64, 16}});
  result.push_back({"scalar_mlp.out.b", {32}});
  result.push_back({"scalar_mlp.out.w", {32, 64}});
  result.push_back({"stem.b", {48}});
  result.push_back({"stem.w", {48, 31, 3, 3}});
  result.push_back({"type_mlp.hidden.b", {64}});
  result.push_back({"type_mlp.hidden.w", {64, 136}});
  result.push_back({"type_mlp.out.b", {3}});
  result.push_back({"type_mlp.out.w", {3, 64}});
  return result;
}

struct Tensor {
  std::vector<std::uint32_t> shape;
  std::vector<float> values;
};

struct DenseLayer {
  const Tensor* weights = nullptr;
  const Tensor* bias = nullptr;
  std::size_t input_size = 0;
};

// Convolution weights are packed with output channels contiguous. That layout
// lets one source scalar update eight output accumulators with a single AVX2
// load/FMA while preserving each output channel's Python accumulation order.
struct PackedConv {
  int input_channels = 0;
  int output_channels = 0;
  int kernel = 0;
  std::vector<float> weights;
  std::vector<float> bias;
};

struct ResidualLayers {
  PackedConv conv1;
  PackedConv conv2;
  DenseLayer film;
  DenseLayer pool;
  bool has_pool = false;
};

struct ActorOutputs {
  std::array<float, kMoveChannels * kCells> move_logits{};
  std::array<float, kCells> build_logits{};
  std::array<float, kActionTypes> type_logits{};
};

// Optional parity surface. Production passes nullptr and pays no copy cost.
struct ModelTrace {
  std::vector<float> scalar_embedding;
  std::vector<float> stem;
  std::array<std::vector<float>, 6> blocks;
  std::vector<float> type_hidden;
};

struct PolicyDistribution {
  std::array<float, kActionTypes> type_logp{};
  std::array<float, kMoveChannels * kCells> move_logp{};
  std::array<float, kCells> build_logp{};
  bool move_any = false;
  bool build_any = false;
};

class ByteReader {
 public:
  ByteReader(const std::vector<std::uint8_t>& data, std::size_t begin,
             std::size_t end)
      : data_(data), offset_(begin), end_(end) {}

  bool take(std::size_t size, const std::uint8_t** output) {
    if (size > end_ - offset_) return false;
    *output = data_.data() + offset_;
    offset_ += size;
    return true;
  }

  bool u8(std::uint8_t* value) {
    const std::uint8_t* bytes = nullptr;
    if (!take(1, &bytes)) return false;
    *value = bytes[0];
    return true;
  }

  bool u16(std::uint16_t* value) {
    const std::uint8_t* bytes = nullptr;
    if (!take(2, &bytes)) return false;
    *value = static_cast<std::uint16_t>(bytes[0]) |
             static_cast<std::uint16_t>(bytes[1] << 8U);
    return true;
  }

  bool u32(std::uint32_t* value) {
    const std::uint8_t* bytes = nullptr;
    if (!take(4, &bytes)) return false;
    *value = static_cast<std::uint32_t>(bytes[0]) |
             (static_cast<std::uint32_t>(bytes[1]) << 8U) |
             (static_cast<std::uint32_t>(bytes[2]) << 16U) |
             (static_cast<std::uint32_t>(bytes[3]) << 24U);
    return true;
  }

  bool u64(std::uint64_t* value) {
    const std::uint8_t* bytes = nullptr;
    if (!take(8, &bytes)) return false;
    *value = 0;
    for (int index = 7; index >= 0; --index) {
      *value = (*value << 8U) | bytes[index];
    }
    return true;
  }

  std::size_t offset() const { return offset_; }
  std::size_t end() const { return end_; }

 private:
  const std::vector<std::uint8_t>& data_;
  std::size_t offset_;
  std::size_t end_;
};

class ActorModel {
 public:
  bool load(const std::string& path, std::string* error) {
    ready_ = false;
    tensors_.clear();
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return fail(error, "cannot open actor weights: " + path);
    stream.seekg(0, std::ios::end);
    const std::streamoff length = stream.tellg();
    stream.seekg(0, std::ios::beg);
    if (length < static_cast<std::streamoff>(kExportHeaderBytes + 32) ||
        length > static_cast<std::streamoff>(16 * 1024 * 1024)) {
      return fail(error, "actor export length is outside the strict bound");
    }
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(length));
    if (!stream.read(reinterpret_cast<char*>(bytes.data()), length)) {
      return fail(error, "could not read complete actor export");
    }
    static constexpr std::array<std::uint8_t, 16> magic{{
        'G', 'E', 'N', 'B', 'O', 'T', '_', 'A', 'C', 'T', 'O', 'R', 0, 0, 0, 0}};
    if (!std::equal(magic.begin(), magic.end(), bytes.begin())) {
      return fail(error, "actor export magic mismatch");
    }
    const std::size_t content_size = bytes.size() - 32;
    const auto digest = Sha256::digest(bytes, content_size);
    if (!std::equal(digest.begin(), digest.end(), bytes.begin() + content_size)) {
      return fail(error, "actor export SHA-256 mismatch");
    }

    ByteReader header(bytes, 16, kExportHeaderBytes);
    constexpr std::array<std::uint32_t, 22> expected_u32{{
        1, static_cast<std::uint32_t>(kExportHeaderBytes),
        1, 1, 1, 1, 1, 1, 1, 1,
        21, 31, 16, 48, 6, 64, 32, 64, 8, 3, 8, 56,
    }};
    for (std::size_t index = 0; index < expected_u32.size(); ++index) {
      std::uint32_t observed = 0;
      if (!header.u32(&observed) || observed != expected_u32[index]) {
        return fail(error, "actor export fixed metadata mismatch at field " +
                               std::to_string(index));
      }
    }
    std::uint64_t parameters = 0;
    std::uint64_t section_bytes = 0;
    if (!header.u64(&parameters) || !header.u64(&section_bytes) ||
        parameters != kParameterCount || header.offset() != kExportHeaderBytes) {
      return fail(error, "actor export parameter/header metadata mismatch");
    }
    if (section_bytes != content_size - kExportHeaderBytes) {
      return fail(error, "actor export tensor section length mismatch");
    }

    const auto schema = actor_tensor_schema();
    if (schema.size() != kTensorCount) {
      return fail(error, "compiled actor tensor schema is inconsistent");
    }
    ByteReader records(bytes, kExportHeaderBytes, content_size);
    std::uint64_t parsed_parameters = 0;
    for (const TensorSpec& expected : schema) {
      std::uint16_t name_length = 0;
      std::uint8_t rank = 0;
      std::uint8_t dtype = 0;
      if (!records.u16(&name_length) || !records.u8(&rank) ||
          !records.u8(&dtype) || name_length == 0 || dtype != 1 ||
          rank != expected.shape.size()) {
        return fail(error, "actor export tensor prefix mismatch");
      }
      const std::uint8_t* name_bytes = nullptr;
      if (!records.take(name_length, &name_bytes)) {
        return fail(error, "actor export truncated tensor name");
      }
      const std::string name(reinterpret_cast<const char*>(name_bytes),
                             name_length);
      if (name != expected.name || tensors_.count(name) != 0) {
        return fail(error, "actor export tensor name/order mismatch: " + name);
      }
      std::vector<std::uint32_t> shape;
      for (std::uint8_t axis = 0; axis < rank; ++axis) {
        std::uint32_t dimension = 0;
        if (!records.u32(&dimension)) {
          return fail(error, "actor export truncated tensor shape");
        }
        shape.push_back(dimension);
      }
      if (shape != expected.shape) {
        return fail(error, "actor export tensor shape mismatch: " + name);
      }
      std::uint64_t count = 0;
      std::uint64_t data_bytes = 0;
      const std::uint64_t wanted_count = element_count(shape);
      if (!records.u64(&count) || !records.u64(&data_bytes) ||
          count != wanted_count || data_bytes != count * sizeof(float)) {
        return fail(error, "actor export tensor count mismatch: " + name);
      }
      const std::uint8_t* payload = nullptr;
      if (!records.take(static_cast<std::size_t>(data_bytes), &payload)) {
        return fail(error, "actor export truncated tensor data: " + name);
      }
      Tensor tensor;
      tensor.shape = shape;
      tensor.values.resize(static_cast<std::size_t>(count));
      for (std::size_t index = 0; index < tensor.values.size(); ++index) {
        const std::uint8_t* raw = payload + index * 4;
        const std::uint32_t bits = static_cast<std::uint32_t>(raw[0]) |
                                   (static_cast<std::uint32_t>(raw[1]) << 8U) |
                                   (static_cast<std::uint32_t>(raw[2]) << 16U) |
                                   (static_cast<std::uint32_t>(raw[3]) << 24U);
        float value = 0.0F;
        static_assert(sizeof(float) == sizeof(std::uint32_t) &&
                          std::numeric_limits<float>::is_iec559,
                      "actor requires IEEE-754 binary32");
        std::memcpy(&value, &bits, sizeof(value));
        if (!std::isfinite(value)) {
          return fail(error, "actor export contains non-finite tensor: " + name);
        }
        tensor.values[index] = value;
      }
      parsed_parameters += count;
      tensors_.emplace(name, std::move(tensor));
    }
    if (records.offset() != records.end() ||
        parsed_parameters != kParameterCount) {
      return fail(error, "actor export has trailing bytes or wrong count");
    }
    prepare_layers();
    ready_ = true;
    return true;
  }

  bool ready() const { return ready_; }

  ActorOutputs forward(const ActorInputs& inputs,
                       ModelTrace* trace = nullptr) const {
    ActorOutputs result;
    if (!ready_) return result;
    std::vector<float> scalar_hidden;
    linear(scalar_hidden_layer_, inputs.scalars.data(), &scalar_hidden);
    relu(&scalar_hidden);
    std::vector<float> scalar_embed;
    linear(scalar_out_layer_, scalar_hidden.data(), &scalar_embed);
    relu(&scalar_embed);
    if (trace != nullptr) trace->scalar_embedding = scalar_embed;

    std::vector<float> trunk;
    conv(stem_, inputs.planes.data(), 1, &trunk);
    relu(&trunk);
    if (trace != nullptr) trace->stem = trunk;
    constexpr int dilations[6] = {1, 2, 4, 1, 2, 4};
    std::vector<float> hidden;
    std::vector<float> gamma_beta;
    std::vector<float> branch;
    std::vector<float> broadcast;
    for (int block = 0; block < 6; ++block) {
      const ResidualLayers& layers = blocks_[block];
      conv(layers.conv1, trunk.data(), dilations[block], &hidden);
      linear(layers.film, scalar_embed.data(), &gamma_beta);
      for (int channel = 0; channel < kTrunkChannels; ++channel) {
        const float gamma = 1.0F + gamma_beta[channel];
        const float beta = gamma_beta[kTrunkChannels + channel];
        float* values = hidden.data() + channel * kCells;
        for (int cell = 0; cell < kCells; ++cell) {
          values[cell] = std::max(0.0F, values[cell] * gamma + beta);
        }
      }
      conv(layers.conv2, hidden.data(), dilations[block], &branch);
      for (std::size_t index = 0; index < trunk.size(); ++index) {
        trunk[index] = std::max(0.0F, trunk[index] + branch[index]);
      }
      if (layers.has_pool) {
        const std::vector<float> stats = masked_pool(trunk, inputs.active);
        linear(layers.pool, stats.data(), &broadcast);
        for (int channel = 0; channel < kTrunkChannels; ++channel) {
          for (int cell = 0; cell < kCells; ++cell) {
            trunk[channel * kCells + cell] += broadcast[channel];
          }
        }
      }
      if (trace != nullptr) trace->blocks[block] = trunk;
    }

    std::vector<float> move;
    conv(move_head_, trunk.data(), 1, &move);
    std::copy(move.begin(), move.end(), result.move_logits.begin());
    std::vector<float> build;
    conv(build_head_, trunk.data(), 1, &build);
    std::copy(build.begin(), build.end(), result.build_logits.begin());

    std::vector<float> type_input = masked_pool(trunk, inputs.active);
    type_input.insert(type_input.end(), scalar_embed.begin(), scalar_embed.end());
    const auto move_summary = masked_summary(result.move_logits,
                                             inputs.move_mask);
    const auto build_summary = masked_summary(result.build_logits,
                                              inputs.build_mask);
    type_input.insert(type_input.end(), move_summary.begin(), move_summary.end());
    type_input.insert(type_input.end(), build_summary.begin(), build_summary.end());
    std::vector<float> type_hidden;
    linear(type_hidden_layer_, type_input.data(), &type_hidden);
    relu(&type_hidden);
    if (trace != nullptr) trace->type_hidden = type_hidden;
    std::vector<float> type;
    linear(type_out_layer_, type_hidden.data(), &type);
    std::copy(type.begin(), type.end(), result.type_logits.begin());
    return result;
  }

 private:
  static bool fail(std::string* error, const std::string& message) {
    if (error != nullptr) *error = message;
    return false;
  }

  const Tensor& tensor(const std::string& name) const {
    return tensors_.at(name);
  }

  DenseLayer dense_layer(const std::string& root) const {
    const Tensor& weights = tensor(root + ".w");
    return DenseLayer{&weights, &tensor(root + ".b"), weights.shape[1]};
  }

  PackedConv packed_conv(const std::string& root) const {
    const Tensor& source = tensor(root + ".w");
    PackedConv packed;
    packed.output_channels = static_cast<int>(source.shape[0]);
    packed.input_channels = static_cast<int>(source.shape[1]);
    packed.kernel = static_cast<int>(source.shape[2]);
    packed.bias = tensor(root + ".b").values;
    packed.weights.resize(source.values.size());
    for (int in = 0; in < packed.input_channels; ++in) {
      for (int kr = 0; kr < packed.kernel; ++kr) {
        for (int kc = 0; kc < packed.kernel; ++kc) {
          for (int out = 0; out < packed.output_channels; ++out) {
            const std::size_t source_index =
                (((static_cast<std::size_t>(out) * packed.input_channels + in) *
                   packed.kernel + kr) * packed.kernel + kc);
            const std::size_t packed_index =
                (((static_cast<std::size_t>(in) * packed.kernel + kr) *
                   packed.kernel + kc) * packed.output_channels + out);
            packed.weights[packed_index] = source.values[source_index];
          }
        }
      }
    }
    return packed;
  }

  void prepare_layers() {
    scalar_hidden_layer_ = dense_layer("scalar_mlp.hidden");
    scalar_out_layer_ = dense_layer("scalar_mlp.out");
    type_hidden_layer_ = dense_layer("type_mlp.hidden");
    type_out_layer_ = dense_layer("type_mlp.out");
    stem_ = packed_conv("stem");
    move_head_ = packed_conv("move_head");
    build_head_ = packed_conv("build_head");
    for (int block = 0; block < 6; ++block) {
      const std::string root = "blocks." + std::to_string(block) + ".";
      blocks_[block].conv1 = packed_conv(root + "conv1");
      blocks_[block].conv2 = packed_conv(root + "conv2");
      blocks_[block].film = dense_layer(root + "film");
      blocks_[block].has_pool = block == 1 || block == 3 || block == 5;
      if (blocks_[block].has_pool) {
        blocks_[block].pool = dense_layer(root + "pool");
      }
    }
  }

  static void relu(std::vector<float>* values) {
    for (float& value : *values) value = std::max(0.0F, value);
  }

  static void linear(const DenseLayer& layer, const float* input,
                     std::vector<float>* output) {
    const std::size_t out_size = layer.bias->values.size();
    output->assign(layer.bias->values.begin(), layer.bias->values.end());
    for (std::size_t out = 0; out < out_size; ++out) {
      float sum = (*output)[out];
      const float* row =
          layer.weights->values.data() + out * layer.input_size;
      for (std::size_t in = 0; in < layer.input_size; ++in) {
        sum += row[in] * input[in];
      }
      (*output)[out] = sum;
    }
  }

  static void conv_portable(const PackedConv& layer, const float* input,
                            int dilation, std::vector<float>* output) {
    output->resize(static_cast<std::size_t>(layer.output_channels) * kCells);
    for (int out = 0; out < layer.output_channels; ++out) {
      std::fill(output->begin() + out * kCells,
                output->begin() + (out + 1) * kCells, layer.bias[out]);
    }
    const int padding = dilation * (layer.kernel - 1) / 2;
    for (int out = 0; out < layer.output_channels; ++out) {
      float* destination = output->data() + out * kCells;
      for (int in = 0; in < layer.input_channels; ++in) {
        const float* source = input + in * kCells;
        for (int kr = 0; kr < layer.kernel; ++kr) {
          const int row_offset = kr * dilation - padding;
          const int first_row = std::max(0, -row_offset);
          const int last_row = std::min(kBoardSize, kBoardSize - row_offset);
          for (int kc = 0; kc < layer.kernel; ++kc) {
            const int col_offset = kc * dilation - padding;
            const int first_col = std::max(0, -col_offset);
            const int last_col = std::min(kBoardSize, kBoardSize - col_offset);
            const std::size_t weight_index =
                (((static_cast<std::size_t>(in) * layer.kernel + kr) *
                  layer.kernel + kc) * layer.output_channels + out);
            const float weight = layer.weights[weight_index];
            for (int row = first_row; row < last_row; ++row) {
              const int output_base = row * kBoardSize;
              const int input_base = (row + row_offset) * kBoardSize;
              for (int col = first_col; col < last_col; ++col) {
                destination[output_base + col] +=
                    source[input_base + col + col_offset] * weight;
              }
            }
          }
        }
      }
    }
  }

#if GENBOT_X86_RUNTIME_SIMD
  __attribute__((target("avx2,fma")))
  static void conv_avx2_fma(const PackedConv& layer, const float* input,
                            int dilation, std::vector<float>* output) {
    output->resize(static_cast<std::size_t>(layer.output_channels) * kCells);
    const int padding = dilation * (layer.kernel - 1) / 2;
    for (int row = 0; row < kBoardSize; ++row) {
      for (int col = 0; col < kBoardSize; ++col) {
        const int cell = row * kBoardSize + col;
        if (layer.output_channels == kTrunkChannels) {
          __m256 sum0 = _mm256_loadu_ps(layer.bias.data());
          __m256 sum1 = _mm256_loadu_ps(layer.bias.data() + 8);
          __m256 sum2 = _mm256_loadu_ps(layer.bias.data() + 16);
          __m256 sum3 = _mm256_loadu_ps(layer.bias.data() + 24);
          __m256 sum4 = _mm256_loadu_ps(layer.bias.data() + 32);
          __m256 sum5 = _mm256_loadu_ps(layer.bias.data() + 40);
          for (int in = 0; in < layer.input_channels; ++in) {
            for (int kr = 0; kr < layer.kernel; ++kr) {
              const int source_row = row + kr * dilation - padding;
              if (source_row < 0 || source_row >= kBoardSize) continue;
              for (int kc = 0; kc < layer.kernel; ++kc) {
                const int source_col = col + kc * dilation - padding;
                if (source_col < 0 || source_col >= kBoardSize) continue;
                const __m256 value = _mm256_set1_ps(
                    input[in * kCells + source_row * kBoardSize + source_col]);
                const std::size_t weight_index =
                    (((static_cast<std::size_t>(in) * layer.kernel + kr) *
                      layer.kernel + kc) * layer.output_channels);
                const float* weights = layer.weights.data() + weight_index;
                sum0 = _mm256_fmadd_ps(
                    value, _mm256_loadu_ps(weights), sum0);
                sum1 = _mm256_fmadd_ps(
                    value, _mm256_loadu_ps(weights + 8), sum1);
                sum2 = _mm256_fmadd_ps(
                    value, _mm256_loadu_ps(weights + 16), sum2);
                sum3 = _mm256_fmadd_ps(
                    value, _mm256_loadu_ps(weights + 24), sum3);
                sum4 = _mm256_fmadd_ps(
                    value, _mm256_loadu_ps(weights + 32), sum4);
                sum5 = _mm256_fmadd_ps(
                    value, _mm256_loadu_ps(weights + 40), sum5);
              }
            }
          }
          alignas(32) float lanes[kTrunkChannels];
          _mm256_store_ps(lanes, sum0);
          _mm256_store_ps(lanes + 8, sum1);
          _mm256_store_ps(lanes + 16, sum2);
          _mm256_store_ps(lanes + 24, sum3);
          _mm256_store_ps(lanes + 32, sum4);
          _mm256_store_ps(lanes + 40, sum5);
          for (int out = 0; out < kTrunkChannels; ++out) {
            (*output)[out * kCells + cell] = lanes[out];
          }
          continue;
        }
        for (int out = 0; out < layer.output_channels; out += 8) {
          __m256 sums = _mm256_loadu_ps(layer.bias.data() + out);
          for (int in = 0; in < layer.input_channels; ++in) {
            for (int kr = 0; kr < layer.kernel; ++kr) {
              const int source_row = row + kr * dilation - padding;
              if (source_row < 0 || source_row >= kBoardSize) continue;
              for (int kc = 0; kc < layer.kernel; ++kc) {
                const int source_col = col + kc * dilation - padding;
                if (source_col < 0 || source_col >= kBoardSize) continue;
                const float value =
                    input[in * kCells + source_row * kBoardSize + source_col];
                const std::size_t weight_index =
                    (((static_cast<std::size_t>(in) * layer.kernel + kr) *
                      layer.kernel + kc) * layer.output_channels + out);
                sums = _mm256_fmadd_ps(
                    _mm256_set1_ps(value),
                    _mm256_loadu_ps(layer.weights.data() + weight_index), sums);
              }
            }
          }
          alignas(32) float lanes[8];
          _mm256_store_ps(lanes, sums);
          for (int lane = 0; lane < 8; ++lane) {
            (*output)[(out + lane) * kCells + cell] = lanes[lane];
          }
        }
      }
    }
  }

  static bool runtime_has_avx2_fma() {
    static const bool supported = std::getenv("GENBOT_DISABLE_SIMD") == nullptr &&
                                  __builtin_cpu_supports("avx2") &&
                                  __builtin_cpu_supports("fma");
    return supported;
  }
#endif

  static void conv(const PackedConv& layer, const float* input, int dilation,
                   std::vector<float>* output) {
#if GENBOT_X86_RUNTIME_SIMD
    if (layer.output_channels >= 8 && layer.output_channels % 8 == 0 &&
        runtime_has_avx2_fma()) {
      conv_avx2_fma(layer, input, dilation, output);
      return;
    }
#endif
    conv_portable(layer, input, dilation, output);
  }

  static std::vector<float> masked_pool(
      const std::vector<float>& values,
      const std::array<std::uint8_t, kCells>& active) {
    int count = 0;
    for (std::uint8_t value : active) count += value != 0;
    std::vector<float> result(kTrunkChannels * 2, 0.0F);
    if (count == 0) return result;
    for (int channel = 0; channel < kTrunkChannels; ++channel) {
      float sum = 0.0F;
      float maximum = -std::numeric_limits<float>::infinity();
      for (int cell = 0; cell < kCells; ++cell) {
        if (!active[cell]) continue;
        const float value = values[channel * kCells + cell];
        sum += value;
        maximum = std::max(maximum, value);
      }
      result[channel] = sum / static_cast<float>(count);
      result[kTrunkChannels + channel] = maximum;
    }
    return result;
  }

  template <std::size_t N>
  static std::array<float, 4> masked_summary(
      const std::array<float, N>& logits,
      const std::array<std::uint8_t, N>& mask) {
    int count = 0;
    float sum = 0.0F;
    float maximum = -std::numeric_limits<float>::infinity();
    for (std::size_t index = 0; index < N; ++index) {
      if (!mask[index]) continue;
      ++count;
      sum += logits[index];
      maximum = std::max(maximum, logits[index]);
    }
    if (count == 0) return {{0.0F, 0.0F, 0.0F, 0.0F}};
    return {{maximum, sum / static_cast<float>(count),
             std::log1p(static_cast<float>(count)) / std::log(32.0F), 1.0F}};
  }

  std::map<std::string, Tensor> tensors_;
  DenseLayer scalar_hidden_layer_;
  DenseLayer scalar_out_layer_;
  DenseLayer type_hidden_layer_;
  DenseLayer type_out_layer_;
  PackedConv stem_;
  PackedConv move_head_;
  PackedConv build_head_;
  std::array<ResidualLayers, 6> blocks_{};
  bool ready_ = false;
};

template <std::size_t N>
inline void masked_log_softmax(const std::array<float, N>& logits,
                               const std::array<std::uint8_t, N>& mask,
                               std::array<float, N>* output, bool* any) {
  *any = false;
  float maximum = -std::numeric_limits<float>::infinity();
  for (std::size_t index = 0; index < N; ++index) {
    if (mask[index]) {
      *any = true;
      maximum = std::max(maximum, logits[index]);
    }
  }
  if (!*any) {
    output->fill(0.0F);
    return;
  }
  float total = 0.0F;
  for (std::size_t index = 0; index < N; ++index) {
    if (mask[index]) total += std::exp(logits[index] - maximum);
  }
  const float normalizer = maximum + std::log(total);
  for (std::size_t index = 0; index < N; ++index) {
    (*output)[index] = mask[index]
                           ? logits[index] - normalizer
                           : -std::numeric_limits<float>::infinity();
  }
}

inline PolicyDistribution make_distribution(const ActorOutputs& output,
                                            const ActorInputs& input) {
  PolicyDistribution distribution;
  masked_log_softmax(output.move_logits, input.move_mask,
                     &distribution.move_logp, &distribution.move_any);
  masked_log_softmax(output.build_logits, input.build_mask,
                     &distribution.build_logp, &distribution.build_any);
  const std::array<std::uint8_t, 3> type_mask{{
      static_cast<std::uint8_t>(distribution.move_any),
      static_cast<std::uint8_t>(distribution.build_any), 1}};
  bool ignored = false;
  masked_log_softmax(output.type_logits, type_mask, &distribution.type_logp,
                     &ignored);
  return distribution;
}

inline Action greedy_action(const PolicyDistribution& distribution) {
  std::size_t move_index = 0;
  for (std::size_t index = 1; index < distribution.move_logp.size(); ++index) {
    if (distribution.move_logp[index] > distribution.move_logp[move_index]) {
      move_index = index;
    }
  }
  std::size_t build_index = 0;
  for (std::size_t index = 1; index < distribution.build_logp.size(); ++index) {
    if (distribution.build_logp[index] > distribution.build_logp[build_index]) {
      build_index = index;
    }
  }
  const float move_score = distribution.move_any
                               ? distribution.type_logp[0] +
                                     distribution.move_logp[move_index]
                               : -std::numeric_limits<float>::infinity();
  const float build_score = distribution.build_any
                                ? distribution.type_logp[1] +
                                      distribution.build_logp[build_index]
                                : -std::numeric_limits<float>::infinity();
  const float pass_score = distribution.type_logp[2];
  int type = 0;
  float best = move_score;
  if (build_score > best) {
    type = 1;
    best = build_score;
  }
  if (pass_score > best) type = 2;
  if (type == 2) return kPass;
  if (type == 1) {
    return Action{2, static_cast<int>(build_index / kBoardSize),
                  static_cast<int>(build_index % kBoardSize), 0, 0};
  }
  const std::size_t channel = move_index / kCells;
  const std::size_t site = move_index % kCells;
  return Action{0, static_cast<int>(site / kBoardSize),
                static_cast<int>(site % kBoardSize),
                static_cast<int>(channel % 4),
                static_cast<int>(channel / 4)};
}

inline PolicyDistribution infer_policy(const ActorModel& model,
                                       const ActorInputs& inputs,
                                       int ensemble_size,
                                       ActorOutputs* identity_outputs = nullptr) {
  PolicyDistribution aggregate;
  aggregate.type_logp.fill(0.0F);
  aggregate.move_logp.fill(0.0F);
  aggregate.build_logp.fill(0.0F);
  const int count = ensemble_size == 2 || ensemble_size == 4 ||
                            ensemble_size == 8
                        ? ensemble_size
                        : 1;
  for (int member = 0; member < count; ++member) {
    // Two-way pairs identity with a reflection; four-way averages rotations;
    // eight-way covers the full dihedral group.
    const int symmetry = count == 2 && member == 1 ? 4 : member;
    const ActorInputs transformed =
        symmetry == 0 ? inputs : transform_actor_inputs(inputs, symmetry);
    const ActorOutputs outputs = model.forward(transformed);
    if (symmetry == 0 && identity_outputs != nullptr) *identity_outputs = outputs;
    const PolicyDistribution distribution =
        make_distribution(outputs, transformed);
    for (int type = 0; type < kActionTypes; ++type) {
      aggregate.type_logp[type] += distribution.type_logp[type];
    }
    for (int row = 0; row < kBoardSize; ++row) {
      for (int col = 0; col < kBoardSize; ++col) {
        const auto [new_row, new_col] = transform_coords(row, col, symmetry);
        const int original_cell = canvas_index(row, col);
        const int transformed_cell = canvas_index(new_row, new_col);
        aggregate.build_logp[original_cell] +=
            distribution.build_logp[transformed_cell];
        for (int channel = 0; channel < kMoveChannels; ++channel) {
          const int new_channel = (channel / 4) * 4 +
                                  transform_direction(channel % 4, symmetry);
          aggregate.move_logp[channel * kCells + original_cell] +=
              distribution.move_logp[new_channel * kCells + transformed_cell];
        }
      }
    }
  }
  const float divisor = static_cast<float>(count);
  for (float& value : aggregate.type_logp) value /= divisor;
  for (float& value : aggregate.move_logp) value /= divisor;
  for (float& value : aggregate.build_logp) value /= divisor;
  aggregate.move_any = std::any_of(inputs.move_mask.begin(),
                                   inputs.move_mask.end(),
                                   [](std::uint8_t value) { return value != 0; });
  aggregate.build_any = std::any_of(inputs.build_mask.begin(),
                                    inputs.build_mask.end(),
                                    [](std::uint8_t value) { return value != 0; });
  return aggregate;
}

}  // namespace genbot

#undef GENBOT_X86_RUNTIME_SIMD
