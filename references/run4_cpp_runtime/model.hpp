#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define GENBOT_RUN4_X86_SIMD 1
#else
#define GENBOT_RUN4_X86_SIMD 0
#endif

#include "features.hpp"
#include "run4_v2.hpp"

namespace genbot_run4 {

constexpr int kActionTypes = 3;

struct ActorOutputs {
  std::array<float, kMoveChannels * kCells> move_logits{};
  std::array<float, kCells> build_logits{};
  std::array<float, kActionTypes> type_logits{};
  std::vector<float> value_logits;
  float value = 0.0F;
};

struct PolicyDistribution {
  std::array<float, kActionTypes> type_logp{};
  std::array<float, kMoveChannels * kCells> move_logp{};
  std::array<float, kCells> build_logp{};
  bool move_any = false;
  bool build_any = false;
};

struct DenseLayer {
  int inputs = 0;
  int outputs = 0;
  int padded_outputs = 0;
  std::vector<float> weights;  // [output-block-16, input, lane]
  std::vector<float> bias;     // padded to 16
};

struct TransformerBlock {
  const Tensor* attention_norm_bias = nullptr;
  const Tensor* attention_norm_scale = nullptr;
  DenseLayer qkv;
  DenseLayer attention_out;
  const Tensor* ff_norm_bias = nullptr;
  const Tensor* ff_norm_scale = nullptr;
  DenseLayer ff_in;
  DenseLayer ff_out;
};

class ActorModel {
 public:
  bool load(const std::string& path, std::string* error = nullptr) {
    ready_ = false;
    try {
      actor_ = load_export(path);
      prepare();
      ready_ = true;
      return true;
    } catch (const std::exception& exception) {
      if (error != nullptr) *error = exception.what();
      return false;
    }
  }

  bool ready() const { return ready_; }
  const ModelConfig& config() const { return actor_.config; }
  const LoadedActor& actor() const { return actor_; }
  const char* deployment_kernel() const {
#if GENBOT_RUN4_X86_SIMD
    if (avx512_available()) return "avx512f-fma";
    if (avx2_available()) return "avx2-fma";
#endif
    return "portable-fp32";
  }

  // Deployment compute is deliberately FP32, even when the embedded training
  // config used BF16 products. Python parity must pass compute_dtype=float32.
  ActorOutputs forward(const ActorInputs& inputs) const {
    if (!ready_) throw std::runtime_error("Run4 actor is not loaded");
    const ModelConfig& config = actor_.config;
    if (inputs.plane_count !=
            kLegacyPlanes + kCoordinatePlanes + 2 * config.history_size ||
        inputs.temporal_window != config.temporal_window) {
      throw std::runtime_error("Run4 actor input/config shape mismatch");
    }
    const int patch = config.patch_size;
    const int side = config.board_size / patch;
    const int spatial_count = side * side;
    const int token_count = spatial_count + kExtraTokens;
    const int width = config.embed_dim;

    // Flatten each non-overlapping patch in C,kr,kc order, then use the same
    // dense kernel as the OIHW stride-patch convolution.
    const int patch_inputs = inputs.plane_count * patch * patch;
    std::vector<float> patch_values(
        static_cast<std::size_t>(spatial_count * patch_inputs));
    for (int pr = 0; pr < side; ++pr) {
      for (int pc = 0; pc < side; ++pc) {
        const int row = pr * side + pc;
        float* destination =
            patch_values.data() + static_cast<std::size_t>(row * patch_inputs);
        int index = 0;
        for (int channel = 0; channel < inputs.plane_count; ++channel) {
          for (int kr = 0; kr < patch; ++kr) {
            for (int kc = 0; kc < patch; ++kc) {
              destination[index++] = plane_at(
                  inputs, channel,
                  canvas_index(pr * patch + kr, pc * patch + kc));
            }
          }
        }
      }
    }
    std::vector<float> spatial;
    linear(patch_embed_, patch_values.data(), spatial_count, &spatial);

    std::vector<float> army_token;
    std::vector<float> land_token;
    temporal_token(temporal_army_hidden_, temporal_army_out_,
                   inputs.temporal.data(), &army_token);
    temporal_token(
        temporal_land_hidden_, temporal_land_out_,
        inputs.temporal.data() + config.temporal_window, &land_token);
    std::vector<float> scalar_token;
    linear(scalar_, inputs.scalars.data(), 1, &scalar_token);

    std::vector<float> tokens(
        static_cast<std::size_t>(token_count * width), 0.0F);
    std::copy(spatial.begin(), spatial.end(), tokens.begin());
    std::copy(army_token.begin(), army_token.end(),
              tokens.begin() + static_cast<std::ptrdiff_t>(spatial_count * width));
    std::copy(land_token.begin(), land_token.end(),
              tokens.begin() +
                  static_cast<std::ptrdiff_t>((spatial_count + 1) * width));
    std::copy(scalar_token.begin(), scalar_token.end(),
              tokens.begin() +
                  static_cast<std::ptrdiff_t>((spatial_count + 2) * width));
    std::copy(value_token_->values.begin(), value_token_->values.end(),
              tokens.begin() +
                  static_cast<std::ptrdiff_t>((spatial_count + 3) * width));
    for (std::size_t index = 0; index < tokens.size(); ++index) {
      tokens[index] += position_->values[index];
    }

    std::vector<std::uint8_t> token_valid(
        static_cast<std::size_t>(token_count), 1U);
    for (int pr = 0; pr < side; ++pr) {
      for (int pc = 0; pc < side; ++pc) {
        bool valid = false;
        for (int kr = 0; kr < patch; ++kr) {
          for (int kc = 0; kc < patch; ++kc) {
            valid = valid ||
                    inputs.active[canvas_index(pr * patch + kr,
                                               pc * patch + kc)] != 0U;
          }
        }
        token_valid[static_cast<std::size_t>(pr * side + pc)] =
            static_cast<std::uint8_t>(valid);
      }
    }
    for (const TransformerBlock& block : blocks_) {
      attention(block, token_valid, &tokens);
      feed_forward(block, &tokens);
    }
    layer_norm(*final_norm_scale_, *final_norm_bias_, tokens.data(),
               token_count, width, &tokens);

    std::vector<float> move_patch;
    std::vector<float> build_patch;
    linear(move_head_, tokens.data(), spatial_count, &move_patch);
    linear(build_head_, tokens.data(), spatial_count, &build_patch);
    ActorOutputs output;
    for (int pr = 0; pr < side; ++pr) {
      for (int pc = 0; pc < side; ++pc) {
        const int token = pr * side + pc;
        for (int channel = 0; channel < kMoveChannels; ++channel) {
          for (int kr = 0; kr < patch; ++kr) {
            for (int kc = 0; kc < patch; ++kc) {
              const int head_index =
                  channel * patch * patch + kr * patch + kc;
              const int cell =
                  canvas_index(pr * patch + kr, pc * patch + kc);
              output.move_logits[static_cast<std::size_t>(
                  channel * kCells + cell)] =
                  move_patch[static_cast<std::size_t>(
                      token * move_head_.outputs + head_index)];
            }
          }
        }
        for (int kr = 0; kr < patch; ++kr) {
          for (int kc = 0; kc < patch; ++kc) {
            const int head_index = kr * patch + kc;
            const int cell =
                canvas_index(pr * patch + kr, pc * patch + kc);
            output.build_logits[static_cast<std::size_t>(cell)] =
                build_patch[static_cast<std::size_t>(
                    token * build_head_.outputs + head_index)];
          }
        }
      }
    }
    std::vector<float> type;
    linear(type_head_,
           tokens.data() +
               static_cast<std::ptrdiff_t>((spatial_count + 2) * width),
           1, &type);
    std::copy(type.begin(), type.end(), output.type_logits.begin());
    linear(value_head_,
           tokens.data() +
               static_cast<std::ptrdiff_t>((spatial_count + 3) * width),
           1, &output.value_logits);
    output.value = expected_value(output.value_logits, config);
    return output;
  }

 private:
  const Tensor& tensor(const std::string& name) const {
    for (const Tensor& value : actor_.tensors) {
      if (value.name == name) return value;
    }
    throw std::runtime_error("Run4 tensor missing after parse: " + name);
  }

  DenseLayer dense(const std::string& root) const {
    const Tensor& source = tensor(root + ".w");
    const Tensor& source_bias = tensor(root + ".b");
    DenseLayer result;
    result.outputs = static_cast<int>(source.shape[0]);
    result.inputs = static_cast<int>(source.shape[1]);
    result.padded_outputs = (result.outputs + 15) / 16 * 16;
    result.bias.assign(static_cast<std::size_t>(result.padded_outputs), 0.0F);
    std::copy(source_bias.values.begin(), source_bias.values.end(),
              result.bias.begin());
    result.weights.assign(
        static_cast<std::size_t>(result.padded_outputs * result.inputs),
        0.0F);
    for (int output = 0; output < result.outputs; ++output) {
      const int block = output / 16;
      const int lane = output % 16;
      for (int input = 0; input < result.inputs; ++input) {
        result.weights[static_cast<std::size_t>(
            (block * result.inputs + input) * 16 + lane)] =
            source.values[static_cast<std::size_t>(
                output * result.inputs + input)];
      }
    }
    return result;
  }

  DenseLayer patch_dense() const {
    const Tensor& source = tensor("patch_embed.w");
    const Tensor& source_bias = tensor("patch_embed.b");
    DenseLayer result;
    result.outputs = static_cast<int>(source.shape[0]);
    result.inputs = static_cast<int>(source.shape[1] * source.shape[2] *
                                     source.shape[3]);
    result.padded_outputs = (result.outputs + 15) / 16 * 16;
    result.bias.assign(static_cast<std::size_t>(result.padded_outputs), 0.0F);
    std::copy(source_bias.values.begin(), source_bias.values.end(),
              result.bias.begin());
    result.weights.assign(
        static_cast<std::size_t>(result.padded_outputs * result.inputs),
        0.0F);
    for (int output = 0; output < result.outputs; ++output) {
      const int block = output / 16;
      const int lane = output % 16;
      for (int input = 0; input < result.inputs; ++input) {
        result.weights[static_cast<std::size_t>(
            (block * result.inputs + input) * 16 + lane)] =
            source.values[static_cast<std::size_t>(
                output * result.inputs + input)];
      }
    }
    return result;
  }

  void prepare() {
    patch_embed_ = patch_dense();
    position_ = &tensor("position");
    value_token_ = &tensor("value_token");
    scalar_ = dense("scalar");
    temporal_army_hidden_ = dense("temporal.army.hidden");
    temporal_army_out_ = dense("temporal.army.out");
    temporal_land_hidden_ = dense("temporal.land.hidden");
    temporal_land_out_ = dense("temporal.land.out");
    blocks_.clear();
    blocks_.reserve(static_cast<std::size_t>(actor_.config.depth));
    for (int index = 0; index < actor_.config.depth; ++index) {
      const std::string root = "blocks." + std::to_string(index) + ".";
      TransformerBlock block;
      block.attention_norm_bias = &tensor(root + "attention_norm.bias");
      block.attention_norm_scale = &tensor(root + "attention_norm.scale");
      block.qkv = dense(root + "qkv");
      block.attention_out = dense(root + "attention_out");
      block.ff_norm_bias = &tensor(root + "ff_norm.bias");
      block.ff_norm_scale = &tensor(root + "ff_norm.scale");
      block.ff_in = dense(root + "ff_in");
      block.ff_out = dense(root + "ff_out");
      blocks_.push_back(std::move(block));
    }
    final_norm_bias_ = &tensor("final_norm.bias");
    final_norm_scale_ = &tensor("final_norm.scale");
    move_head_ = dense("heads.move");
    build_head_ = dense("heads.build");
    type_head_ = dense("heads.type");
    value_head_ = dense("heads.value");
  }

  static void linear_portable(const DenseLayer& layer, const float* input,
                              int rows, std::vector<float>* output) {
    output->assign(
        static_cast<std::size_t>(rows * layer.outputs), 0.0F);
    for (int row = 0; row < rows; ++row) {
      for (int out = 0; out < layer.outputs; ++out) {
        float sum = layer.bias[static_cast<std::size_t>(out)];
        const int block = out / 16;
        const int lane = out % 16;
        for (int in = 0; in < layer.inputs; ++in) {
          sum += input[static_cast<std::size_t>(row * layer.inputs + in)] *
                 layer.weights[static_cast<std::size_t>(
                     (block * layer.inputs + in) * 16 + lane)];
        }
        (*output)[static_cast<std::size_t>(row * layer.outputs + out)] = sum;
      }
    }
  }

#if GENBOT_RUN4_X86_SIMD
  __attribute__((target("avx512f,fma")))
  static void linear_avx512(const DenseLayer& layer, const float* input,
                            int rows, std::vector<float>* output) {
    output->resize(static_cast<std::size_t>(rows * layer.outputs));
    alignas(64) float tail[16];
    for (int block = 0; block < layer.padded_outputs / 16; ++block) {
      const int output_offset = block * 16;
      for (int row_begin = 0; row_begin < rows; row_begin += 8) {
        const int count = std::min(8, rows - row_begin);
        __m512 sums[8];
        const __m512 bias = _mm512_loadu_ps(
            layer.bias.data() + static_cast<std::ptrdiff_t>(output_offset));
        for (int row = 0; row < count; ++row) sums[row] = bias;
        for (int in = 0; in < layer.inputs; ++in) {
          const __m512 weights = _mm512_loadu_ps(
              layer.weights.data() + static_cast<std::ptrdiff_t>(
                  (block * layer.inputs + in) * 16));
          for (int row = 0; row < count; ++row) {
            sums[row] = _mm512_fmadd_ps(
                _mm512_set1_ps(input[static_cast<std::size_t>(
                    (row_begin + row) * layer.inputs + in)]),
                weights, sums[row]);
          }
        }
        for (int row = 0; row < count; ++row) {
          float* destination = output->data() + static_cast<std::ptrdiff_t>(
              (row_begin + row) * layer.outputs + output_offset);
          if (output_offset + 16 <= layer.outputs) {
            _mm512_storeu_ps(destination, sums[row]);
          } else {
            _mm512_store_ps(tail, sums[row]);
            std::copy(tail, tail + (layer.outputs - output_offset),
                      destination);
          }
        }
      }
    }
  }

  __attribute__((target("avx2,fma")))
  static void linear_avx2(const DenseLayer& layer, const float* input,
                          int rows, std::vector<float>* output) {
    output->resize(static_cast<std::size_t>(rows * layer.outputs));
    alignas(32) float tail[8];
    for (int output_offset = 0; output_offset < layer.padded_outputs;
         output_offset += 8) {
      const int block = output_offset / 16;
      const int lane = output_offset % 16;
      for (int row_begin = 0; row_begin < rows; row_begin += 4) {
        const int count = std::min(4, rows - row_begin);
        __m256 sums[4];
        const __m256 bias = _mm256_loadu_ps(
            layer.bias.data() + static_cast<std::ptrdiff_t>(output_offset));
        for (int row = 0; row < count; ++row) sums[row] = bias;
        for (int in = 0; in < layer.inputs; ++in) {
          const __m256 weights = _mm256_loadu_ps(
              layer.weights.data() + static_cast<std::ptrdiff_t>(
                  (block * layer.inputs + in) * 16 + lane));
          for (int row = 0; row < count; ++row) {
            sums[row] = _mm256_fmadd_ps(
                _mm256_set1_ps(input[static_cast<std::size_t>(
                    (row_begin + row) * layer.inputs + in)]),
                weights, sums[row]);
          }
        }
        for (int row = 0; row < count; ++row) {
          float* destination = output->data() + static_cast<std::ptrdiff_t>(
              (row_begin + row) * layer.outputs + output_offset);
          if (output_offset + 8 <= layer.outputs) {
            _mm256_storeu_ps(destination, sums[row]);
          } else if (output_offset < layer.outputs) {
            _mm256_store_ps(tail, sums[row]);
            std::copy(tail, tail + (layer.outputs - output_offset),
                      destination);
          }
        }
      }
    }
  }

  static bool avx512_available() {
    static const bool value =
        std::getenv("GENBOT_RUN4_DISABLE_SIMD") == nullptr &&
        std::getenv("GENBOT_RUN4_DISABLE_AVX512") == nullptr &&
        __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma");
    return value;
  }

  static bool avx2_available() {
    static const bool value =
        std::getenv("GENBOT_RUN4_DISABLE_SIMD") == nullptr &&
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return value;
  }
#endif

  static void linear(const DenseLayer& layer, const float* input, int rows,
                     std::vector<float>* output) {
#if GENBOT_RUN4_X86_SIMD
    if (avx512_available()) {
      linear_avx512(layer, input, rows, output);
      return;
    }
    if (avx2_available()) {
      linear_avx2(layer, input, rows, output);
      return;
    }
#endif
    linear_portable(layer, input, rows, output);
  }

  static void gelu(std::vector<float>* values) {
    constexpr float coefficient = 0.7978845608028654F;
    for (float& value : *values) {
      const float cube = value * value * value;
      value = 0.5F * value *
              (1.0F + std::tanh(coefficient *
                                (value + 0.044715F * cube)));
    }
  }

  static void temporal_token(const DenseLayer& hidden,
                             const DenseLayer& output,
                             const float* sequence,
                             std::vector<float>* token) {
    std::vector<float> values;
    linear(hidden, sequence, 1, &values);
    gelu(&values);
    linear(output, values.data(), 1, token);
  }

  static void layer_norm(const Tensor& scale, const Tensor& bias,
                         const float* input, int rows, int width,
                         std::vector<float>* output) {
    output->resize(static_cast<std::size_t>(rows * width));
    for (int row = 0; row < rows; ++row) {
      const float* source = input + static_cast<std::ptrdiff_t>(row * width);
      float mean = 0.0F;
      for (int index = 0; index < width; ++index) mean += source[index];
      mean /= static_cast<float>(width);
      float variance = 0.0F;
      for (int index = 0; index < width; ++index) {
        const float centered = source[index] - mean;
        variance += centered * centered;
      }
      variance /= static_cast<float>(width);
      const float inverse = 1.0F / std::sqrt(variance + 1.0e-5F);
      float* destination =
          output->data() + static_cast<std::ptrdiff_t>(row * width);
      for (int index = 0; index < width; ++index) {
        destination[index] = (source[index] - mean) * inverse *
                                 scale.values[static_cast<std::size_t>(index)] +
                             bias.values[static_cast<std::size_t>(index)];
      }
    }
  }

  void attention(const TransformerBlock& block,
                 const std::vector<std::uint8_t>& token_valid,
                 std::vector<float>* tokens) const {
    const int count = static_cast<int>(token_valid.size());
    const int width = actor_.config.embed_dim;
    const int heads = actor_.config.num_heads;
    const int head_width = width / heads;
    std::vector<float> normalized;
    layer_norm(*block.attention_norm_scale, *block.attention_norm_bias,
               tokens->data(), count, width, &normalized);
    std::vector<float> qkv;
    linear(block.qkv, normalized.data(), count, &qkv);
    std::vector<float> attended(
        static_cast<std::size_t>(count * width), 0.0F);
    std::vector<float> logits(static_cast<std::size_t>(count));
    const float scale = 1.0F / std::sqrt(static_cast<float>(head_width));
    for (int head = 0; head < heads; ++head) {
      for (int target = 0; target < count; ++target) {
        float maximum = -std::numeric_limits<float>::infinity();
        for (int source = 0; source < count; ++source) {
          if (token_valid[static_cast<std::size_t>(source)] == 0U) {
            logits[static_cast<std::size_t>(source)] =
                -std::numeric_limits<float>::infinity();
            continue;
          }
          float sum = 0.0F;
          const int qbase = target * 3 * width + head * head_width;
          const int kbase = source * 3 * width + width + head * head_width;
          for (int index = 0; index < head_width; ++index) {
            sum += qkv[static_cast<std::size_t>(qbase + index)] *
                   qkv[static_cast<std::size_t>(kbase + index)];
          }
          const float value = sum * scale;
          logits[static_cast<std::size_t>(source)] = value;
          maximum = std::max(maximum, value);
        }
        float total = 0.0F;
        for (int source = 0; source < count; ++source) {
          if (token_valid[static_cast<std::size_t>(source)] == 0U) continue;
          const float probability = std::exp(
              logits[static_cast<std::size_t>(source)] - maximum);
          logits[static_cast<std::size_t>(source)] = probability;
          total += probability;
        }
        const float inverse = 1.0F / total;
        float* destination = attended.data() + static_cast<std::ptrdiff_t>(
            target * width + head * head_width);
        for (int source = 0; source < count; ++source) {
          if (token_valid[static_cast<std::size_t>(source)] == 0U) continue;
          const float probability =
              logits[static_cast<std::size_t>(source)] * inverse;
          const int vbase = source * 3 * width + 2 * width +
                            head * head_width;
          for (int index = 0; index < head_width; ++index) {
            destination[index] += probability *
                qkv[static_cast<std::size_t>(vbase + index)];
          }
        }
      }
    }
    std::vector<float> projected;
    linear(block.attention_out, attended.data(), count, &projected);
    for (std::size_t index = 0; index < tokens->size(); ++index) {
      (*tokens)[index] += projected[index];
    }
  }

  void feed_forward(const TransformerBlock& block,
                    std::vector<float>* tokens) const {
    const int count = static_cast<int>(tokens->size()) / actor_.config.embed_dim;
    const int width = actor_.config.embed_dim;
    std::vector<float> normalized;
    layer_norm(*block.ff_norm_scale, *block.ff_norm_bias, tokens->data(),
               count, width, &normalized);
    std::vector<float> hidden;
    linear(block.ff_in, normalized.data(), count, &hidden);
    gelu(&hidden);
    std::vector<float> projected;
    linear(block.ff_out, hidden.data(), count, &projected);
    for (std::size_t index = 0; index < tokens->size(); ++index) {
      (*tokens)[index] += projected[index];
    }
  }

  static float expected_value(const std::vector<float>& logits,
                              const ModelConfig& config) {
    const float maximum = *std::max_element(logits.begin(), logits.end());
    float total = 0.0F;
    float weighted = 0.0F;
    const float step = static_cast<float>(config.value_max - config.value_min) /
                       static_cast<float>(config.value_bins - 1);
    for (int index = 0; index < config.value_bins; ++index) {
      const float probability =
          std::exp(logits[static_cast<std::size_t>(index)] - maximum);
      total += probability;
      weighted += probability *
                  (static_cast<float>(config.value_min) +
                   step * static_cast<float>(index));
    }
    return weighted / total;
  }

  LoadedActor actor_;
  DenseLayer patch_embed_;
  const Tensor* position_ = nullptr;
  const Tensor* value_token_ = nullptr;
  DenseLayer scalar_;
  DenseLayer temporal_army_hidden_;
  DenseLayer temporal_army_out_;
  DenseLayer temporal_land_hidden_;
  DenseLayer temporal_land_out_;
  std::vector<TransformerBlock> blocks_;
  const Tensor* final_norm_bias_ = nullptr;
  const Tensor* final_norm_scale_ = nullptr;
  DenseLayer move_head_;
  DenseLayer build_head_;
  DenseLayer type_head_;
  DenseLayer value_head_;
  bool ready_ = false;
};

template <std::size_t N>
inline void masked_log_softmax(const std::array<float, N>& logits,
                               const std::array<std::uint8_t, N>& mask,
                               std::array<float, N>* output, bool* any) {
  *any = false;
  float maximum = -std::numeric_limits<float>::infinity();
  for (std::size_t index = 0; index < N; ++index) {
    if (mask[index] != 0U) {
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
    if (mask[index] != 0U) total += std::exp(logits[index] - maximum);
  }
  const float normalizer = maximum + std::log(total);
  for (std::size_t index = 0; index < N; ++index) {
    (*output)[index] = mask[index] != 0U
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
  const std::array<std::uint8_t, kActionTypes> type_mask{{
      static_cast<std::uint8_t>(distribution.move_any),
      static_cast<std::uint8_t>(distribution.build_any), 1U}};
  bool ignored = false;
  masked_log_softmax(output.type_logits, type_mask, &distribution.type_logp,
                     &ignored);
  return distribution;
}

inline Action greedy_action(const PolicyDistribution& distribution) {
  std::size_t move_index = 0U;
  for (std::size_t index = 1U; index < distribution.move_logp.size(); ++index) {
    if (distribution.move_logp[index] > distribution.move_logp[move_index]) {
      move_index = index;
    }
  }
  std::size_t build_index = 0U;
  for (std::size_t index = 1U; index < distribution.build_logp.size(); ++index) {
    if (distribution.build_logp[index] > distribution.build_logp[build_index]) {
      build_index = index;
    }
  }
  const float move_score =
      distribution.move_any
          ? distribution.type_logp[0] + distribution.move_logp[move_index]
          : -std::numeric_limits<float>::infinity();
  const float build_score =
      distribution.build_any
          ? distribution.type_logp[1] + distribution.build_logp[build_index]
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
  const std::size_t channel = move_index / static_cast<std::size_t>(kCells);
  const std::size_t site = move_index % static_cast<std::size_t>(kCells);
  return Action{0, static_cast<int>(site / kBoardSize),
                static_cast<int>(site % kBoardSize),
                static_cast<int>(channel % 4U),
                static_cast<int>(channel / 4U)};
}

}  // namespace genbot_run4

#undef GENBOT_RUN4_X86_SIMD
