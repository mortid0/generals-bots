#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sha256.hpp"

namespace genbot_run4 {

constexpr std::size_t kHeaderBytes = 84U;
static_assert(16U + 11U * sizeof(std::uint32_t) +
                      3U * sizeof(std::uint64_t) ==
                  kHeaderBytes,
              "Run4 v2 header layout must remain exactly 84 bytes");
constexpr std::size_t kDigestBytes = 32U;
constexpr std::size_t kMaximumExportBytes = 256U << 20U;
constexpr std::uint32_t kFormatVersion = 2U;
constexpr std::uint32_t kAbiVersion = 1U;
constexpr std::uint32_t kFloat16Code = 1U;
constexpr std::uint32_t kFloat32Code = 2U;
constexpr int kLegacyPlanes = 31;
constexpr int kCoordinatePlanes = 2;
constexpr int kInputScalars = 16;
constexpr int kMoveChannels = 8;
constexpr int kExtraTokens = 4;

class FormatError : public std::runtime_error {
 public:
  explicit FormatError(const std::string& message) : std::runtime_error(message) {}
};

class ByteReader {
 public:
  ByteReader(const std::vector<std::uint8_t>& bytes, std::size_t begin,
             std::size_t end)
      : bytes_(bytes), offset_(begin), end_(end) {
    if (begin > end || end > bytes.size()) throw FormatError("invalid reader range");
  }

  const std::uint8_t* take(std::size_t size, const char* context) {
    if (size > end_ - offset_) {
      throw FormatError(std::string("truncated while reading ") + context);
    }
    const std::uint8_t* result = bytes_.data() + offset_;
    offset_ += size;
    return result;
  }

  std::uint8_t u8(const char* context) { return *take(1U, context); }

  std::uint16_t u16(const char* context) {
    const std::uint8_t* p = take(2U, context);
    return static_cast<std::uint16_t>(p[0]) |
           static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[1]) << 8U);
  }

  std::uint32_t u32(const char* context) {
    const std::uint8_t* p = take(4U, context);
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8U) |
           (static_cast<std::uint32_t>(p[2]) << 16U) |
           (static_cast<std::uint32_t>(p[3]) << 24U);
  }

  std::uint64_t u64(const char* context) {
    const std::uint8_t* p = take(8U, context);
    std::uint64_t result = 0U;
    for (int index = 7; index >= 0; --index) {
      result = (result << 8U) | p[static_cast<std::size_t>(index)];
    }
    return result;
  }

  std::size_t offset() const { return offset_; }
  std::size_t end() const { return end_; }

 private:
  const std::vector<std::uint8_t>& bytes_;
  std::size_t offset_;
  std::size_t end_;
};

struct JsonValue {
  enum class Kind { kNull, kBool, kNumber, kString, kArray, kObject };
  Kind kind = Kind::kNull;
  bool boolean = false;
  std::string text;
  std::vector<JsonValue> array;
  std::map<std::string, JsonValue> object;
};

// Small JSON parser for the authenticated config. It rejects whitespace,
// duplicate/unsorted object keys, non-ASCII strings, and non-JSON numbers.
// Those restrictions match Python's canonical v2 writer exactly.
class CanonicalJsonParser {
 public:
  explicit CanonicalJsonParser(std::string input) : input_(std::move(input)) {}

  JsonValue parse() {
    if (input_.empty()) throw FormatError("empty config JSON");
    JsonValue result = value(0U);
    if (cursor_ != input_.size()) throw FormatError("trailing config JSON bytes");
    return result;
  }

 private:
  static bool digit(char value) { return value >= '0' && value <= '9'; }

  char peek() const {
    if (cursor_ == input_.size()) throw FormatError("truncated config JSON");
    return input_[cursor_];
  }

  bool consume(char wanted) {
    if (cursor_ < input_.size() && input_[cursor_] == wanted) {
      ++cursor_;
      return true;
    }
    return false;
  }

  void literal(const char* token) {
    for (const char* p = token; *p != '\0'; ++p) {
      if (cursor_ == input_.size() || input_[cursor_] != *p) {
        throw FormatError("invalid config JSON literal");
      }
      ++cursor_;
    }
  }

  std::string string() {
    if (!consume('"')) throw FormatError("expected config JSON string");
    std::string result;
    while (true) {
      if (cursor_ == input_.size()) throw FormatError("truncated config string");
      const unsigned char raw = static_cast<unsigned char>(input_[cursor_++]);
      if (raw == static_cast<unsigned char>('"')) break;
      if (raw < 0x20U || raw > 0x7eU) {
        throw FormatError("config strings must be printable ASCII");
      }
      if (raw != static_cast<unsigned char>('\\')) {
        result.push_back(static_cast<char>(raw));
        continue;
      }
      if (cursor_ == input_.size()) throw FormatError("truncated config escape");
      const char escaped = input_[cursor_++];
      switch (escaped) {
        case '"': result.push_back('"'); break;
        case '\\': result.push_back('\\'); break;
        case 'b': result.push_back('\b'); break;
        case 'f': result.push_back('\f'); break;
        case 'n': result.push_back('\n'); break;
        case 'r': result.push_back('\r'); break;
        case 't': result.push_back('\t'); break;
        case 'u': append_unicode_escape(&result); break;
        default: throw FormatError("unsupported config string escape");
      }
    }
    return result;
  }

  static int hex(char value) {
    if (value >= '0' && value <= '9') return value - '0';
    if (value >= 'a' && value <= 'f') return value - 'a' + 10;
    throw FormatError("config unicode escape is not canonical lowercase hex");
  }

  std::uint32_t unicode_unit() {
    if (input_.size() - cursor_ < 4U) {
      throw FormatError("truncated config unicode escape");
    }
    std::uint32_t result = 0U;
    for (int index = 0; index < 4; ++index) {
      result = (result << 4U) |
               static_cast<std::uint32_t>(hex(input_[cursor_++]));
    }
    return result;
  }

  static void append_utf8(std::string* output, std::uint32_t codepoint) {
    if (codepoint <= 0x7fU) {
      output->push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7ffU) {
      output->push_back(static_cast<char>(0xc0U | (codepoint >> 6U)));
      output->push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    } else if (codepoint <= 0xffffU) {
      output->push_back(static_cast<char>(0xe0U | (codepoint >> 12U)));
      output->push_back(
          static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3fU)));
      output->push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    } else {
      output->push_back(static_cast<char>(0xf0U | (codepoint >> 18U)));
      output->push_back(
          static_cast<char>(0x80U | ((codepoint >> 12U) & 0x3fU)));
      output->push_back(
          static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3fU)));
      output->push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    }
  }

  void append_unicode_escape(std::string* output) {
    std::uint32_t codepoint = unicode_unit();
    if (codepoint >= 0xd800U && codepoint <= 0xdbffU) {
      if (input_.size() - cursor_ < 6U ||
          input_[cursor_] != '\\' || input_[cursor_ + 1U] != 'u') {
        throw FormatError("config high surrogate lacks a low surrogate");
      }
      cursor_ += 2U;
      const std::uint32_t low = unicode_unit();
      if (low < 0xdc00U || low > 0xdfffU) {
        throw FormatError("config high surrogate lacks a low surrogate");
      }
      codepoint =
          0x10000U + ((codepoint - 0xd800U) << 10U) + (low - 0xdc00U);
    } else if (codepoint >= 0xdc00U && codepoint <= 0xdfffU) {
      throw FormatError("config contains an unpaired low surrogate");
    }
    if (codepoint >= 0x20U && codepoint <= 0x7eU) {
      throw FormatError("config unicode-escapes printable ASCII");
    }
    append_utf8(output, codepoint);
  }

  JsonValue number() {
    const std::size_t begin = cursor_;
    consume('-');
    if (consume('0')) {
      if (cursor_ < input_.size() && digit(input_[cursor_])) {
        throw FormatError("config number has a leading zero");
      }
    } else {
      if (!digit(peek()) || peek() == '0') throw FormatError("invalid config number");
      while (cursor_ < input_.size() && digit(input_[cursor_])) ++cursor_;
    }
    if (consume('.')) {
      if (cursor_ == input_.size() || !digit(input_[cursor_])) {
        throw FormatError("invalid config fraction");
      }
      while (cursor_ < input_.size() && digit(input_[cursor_])) ++cursor_;
    }
    if (cursor_ < input_.size() &&
        (input_[cursor_] == 'e' || input_[cursor_] == 'E')) {
      ++cursor_;
      if (cursor_ < input_.size() &&
          (input_[cursor_] == '+' || input_[cursor_] == '-')) ++cursor_;
      if (cursor_ == input_.size() || !digit(input_[cursor_])) {
        throw FormatError("invalid config exponent");
      }
      while (cursor_ < input_.size() && digit(input_[cursor_])) ++cursor_;
    }
    JsonValue result;
    result.kind = JsonValue::Kind::kNumber;
    result.text = input_.substr(begin, cursor_ - begin);
    return result;
  }

  JsonValue value(std::size_t depth) {
    if (depth > 64U) throw FormatError("config JSON nesting is too deep");
    const char initial = peek();
    if (initial == '{') return object(depth + 1U);
    if (initial == '[') return array(depth + 1U);
    if (initial == '"') {
      JsonValue result;
      result.kind = JsonValue::Kind::kString;
      result.text = string();
      return result;
    }
    if (initial == 't') {
      literal("true");
      JsonValue result;
      result.kind = JsonValue::Kind::kBool;
      result.boolean = true;
      return result;
    }
    if (initial == 'f') {
      literal("false");
      JsonValue result;
      result.kind = JsonValue::Kind::kBool;
      return result;
    }
    if (initial == 'n') {
      literal("null");
      return JsonValue{};
    }
    if (initial == '-' || digit(initial)) return number();
    throw FormatError("invalid or noncanonical config JSON byte");
  }

  JsonValue array(std::size_t depth) {
    consume('[');
    JsonValue result;
    result.kind = JsonValue::Kind::kArray;
    if (consume(']')) return result;
    while (true) {
      result.array.push_back(value(depth));
      if (consume(']')) return result;
      if (!consume(',')) throw FormatError("invalid config array separator");
    }
  }

  JsonValue object(std::size_t depth) {
    consume('{');
    JsonValue result;
    result.kind = JsonValue::Kind::kObject;
    if (consume('}')) return result;
    std::string previous;
    bool have_previous = false;
    while (true) {
      const std::string key = string();
      if (have_previous && key <= previous) {
        throw FormatError("config object keys are duplicate or unsorted");
      }
      previous = key;
      have_previous = true;
      if (!consume(':')) throw FormatError("invalid config object separator");
      result.object.emplace(key, value(depth));
      if (consume('}')) return result;
      if (!consume(',')) throw FormatError("invalid config object separator");
    }
  }

  std::string input_;
  std::size_t cursor_ = 0;
};

inline const JsonValue& member(const JsonValue& object, const char* key) {
  if (object.kind != JsonValue::Kind::kObject) throw FormatError("config value is not an object");
  const auto found = object.object.find(key);
  if (found == object.object.end()) {
    throw FormatError("config is missing " + std::string(key));
  }
  return found->second;
}

inline int positive_int(const JsonValue& object, const char* key) {
  const JsonValue& item = member(object, key);
  if (item.kind != JsonValue::Kind::kNumber || item.text.find_first_of(".-eE") != std::string::npos) {
    throw FormatError(
        "config " + std::string(key) + " is not a positive integer");
  }
  int result = 0;
  const auto parsed = std::from_chars(item.text.data(), item.text.data() + item.text.size(), result);
  if (parsed.ec != std::errc() || parsed.ptr != item.text.data() + item.text.size() || result <= 0) {
    throw FormatError(
        "config " + std::string(key) + " is outside the integer range");
  }
  return result;
}

inline double finite_number(const JsonValue& object, const char* key) {
  const JsonValue& item = member(object, key);
  if (item.kind != JsonValue::Kind::kNumber) {
    throw FormatError("config " + std::string(key) + " is not numeric");
  }
  double result = 0.0;
  const auto parsed = std::from_chars(
      item.text.data(), item.text.data() + item.text.size(), result);
  if (parsed.ec != std::errc() ||
      parsed.ptr != item.text.data() + item.text.size() ||
      !std::isfinite(result)) {
    throw FormatError(
        "config " + std::string(key) + " is outside the finite range");
  }
  return result;
}

struct ModelConfig {
  int board_size = 0;
  int depth = 0;
  int embed_dim = 0;
  int ff_factor = 0;
  int history_size = 0;
  int num_heads = 0;
  int patch_size = 0;
  int temporal_hidden = 0;
  int temporal_window = 0;
  bool use_bfloat16 = false;
  int value_bins = 0;
  double value_min = 0.0;
  double value_max = 0.0;
};

inline ModelConfig parse_model_config(const std::string& config_bytes) {
  JsonValue root = CanonicalJsonParser(config_bytes).parse();
  static const std::array<const char*, 35> root_fields_v1{{
      "adam_beta1", "adam_beta2", "adam_epsilon",
      "advantage_top_fraction", "checkpoint_every_updates",
      "clip_epsilon", "curriculum", "ema_decay", "entropy_exponent",
      "entropy_min", "entropy_start", "eval_every_updates", "eval_games",
      "format", "gae_lambda", "gamma", "gradient_clip", "hl_gauss_sigma",
      "learning_rate_exponent", "learning_rate_max", "learning_rate_min",
      "learning_rate_numerator", "max_pool_generation_attempts",
      "minibatch_size", "model", "num_envs", "num_epochs",
      "pool_refresh_updates", "pool_size", "rollout_length", "run_name",
      "seed", "segment_length", "value_coefficient", "version"}};
  static const std::array<const char*, 36> root_fields_v2{{
      "adam_beta1", "adam_beta2", "adam_epsilon",
      "advantage_top_fraction", "checkpoint_every_samples",
      "clip_epsilon", "curriculum", "ema_decay", "entropy_exponent",
      "entropy_min", "entropy_start", "eval_every_samples", "eval_games",
      "format", "gae_lambda", "gamma", "gradient_clip", "hl_gauss_sigma",
      "learning_rate_exponent", "learning_rate_max", "learning_rate_min",
      "learning_rate_numerator", "max_pool_generation_attempts",
      "minibatch_size", "model", "num_envs", "num_epochs",
      "pool_refresh_updates", "pool_size", "reference_batch_samples",
      "rollout_length", "run_name", "seed", "segment_length",
      "value_coefficient", "version"}};
  if (root.kind != JsonValue::Kind::kObject) {
    throw FormatError("config root fields mismatch");
  }
  const int config_version = positive_int(root, "version");
  const bool legacy = config_version == 1;
  if ((!legacy && config_version != 2) ||
      root.object.size() != (legacy ? root_fields_v1.size()
                                    : root_fields_v2.size())) {
    throw FormatError("config root fields mismatch");
  }
  const auto require_field = [&root](const char* key) {
    if (root.object.count(key) != 1U) {
      throw FormatError("config root fields mismatch");
    }
  };
  if (legacy) {
    for (const char* key : root_fields_v1) require_field(key);
  } else {
    for (const char* key : root_fields_v2) require_field(key);
  }
  const JsonValue& format = member(root, "format");
  if (format.kind != JsonValue::Kind::kString ||
      format.text != "generals-bots.run4-config") {
    throw FormatError("config format mismatch");
  }
  const JsonValue& model = member(root, "model");
  static const std::array<const char*, 13> expected{{
      "board_size", "depth", "embed_dim", "ff_factor", "history_size",
      "num_heads", "patch_size", "temporal_hidden", "temporal_window",
      "use_bfloat16", "value_bins", "value_max", "value_min"}};
  if (model.kind != JsonValue::Kind::kObject || model.object.size() != expected.size()) {
    throw FormatError("config model fields mismatch");
  }
  for (const char* key : expected) {
    if (model.object.count(key) != 1U) throw FormatError("config model fields mismatch");
  }
  ModelConfig result;
  result.board_size = positive_int(model, "board_size");
  result.depth = positive_int(model, "depth");
  result.embed_dim = positive_int(model, "embed_dim");
  result.ff_factor = positive_int(model, "ff_factor");
  result.history_size = positive_int(model, "history_size");
  result.num_heads = positive_int(model, "num_heads");
  result.patch_size = positive_int(model, "patch_size");
  result.temporal_hidden = positive_int(model, "temporal_hidden");
  result.temporal_window = positive_int(model, "temporal_window");
  const JsonValue& bf16 = member(model, "use_bfloat16");
  if (bf16.kind != JsonValue::Kind::kBool) throw FormatError("config use_bfloat16 is not boolean");
  result.use_bfloat16 = bf16.boolean;
  result.value_bins = positive_int(model, "value_bins");
  result.value_max = finite_number(model, "value_max");
  result.value_min = finite_number(model, "value_min");
  if (result.board_size != 21 || result.history_size > 64 ||
      result.temporal_window > 4096 || result.patch_size > 21 ||
      result.depth > 32 || result.embed_dim > 2048 || result.num_heads > 64 ||
      result.ff_factor > 16 || result.temporal_hidden > 4096 ||
      result.value_bins > 4096 || result.board_size % result.patch_size != 0 ||
      result.embed_dim % result.num_heads != 0 ||
      !(result.value_min < result.value_max)) {
    throw FormatError("config model is outside native parser limits");
  }
  return result;
}

struct TensorSpec {
  std::string name;
  std::vector<std::uint32_t> shape;
};

inline std::uint64_t elements(const std::vector<std::uint32_t>& shape) {
  std::uint64_t result = 1U;
  for (std::uint32_t dimension : shape) {
    if (dimension == 0U || result > 100000000ULL / dimension) {
      throw FormatError("tensor shape exceeds parameter limit");
    }
    result *= dimension;
  }
  return result;
}

inline void add_linear(std::vector<TensorSpec>* result, const std::string& root,
                       int outputs, int inputs) {
  result->push_back({root + ".b", {static_cast<std::uint32_t>(outputs)}});
  result->push_back({root + ".w", {static_cast<std::uint32_t>(outputs),
                                    static_cast<std::uint32_t>(inputs)}});
}

inline std::vector<TensorSpec> tensor_schema(const ModelConfig& config) {
  std::vector<TensorSpec> result;
  const int width = config.embed_dim;
  const int ff_width = config.ff_factor * width;
  for (int block = 0; block < config.depth; ++block) {
    const std::string root = "blocks." + std::to_string(block) + ".";
    result.push_back({root + "attention_norm.bias", {static_cast<std::uint32_t>(width)}});
    result.push_back({root + "attention_norm.scale", {static_cast<std::uint32_t>(width)}});
    add_linear(&result, root + "attention_out", width, width);
    add_linear(&result, root + "ff_in", ff_width, width);
    result.push_back({root + "ff_norm.bias", {static_cast<std::uint32_t>(width)}});
    result.push_back({root + "ff_norm.scale", {static_cast<std::uint32_t>(width)}});
    add_linear(&result, root + "ff_out", width, ff_width);
    add_linear(&result, root + "qkv", 3 * width, width);
  }
  result.push_back({"final_norm.bias", {static_cast<std::uint32_t>(width)}});
  result.push_back({"final_norm.scale", {static_cast<std::uint32_t>(width)}});
  const int patch_cells = config.patch_size * config.patch_size;
  add_linear(&result, "heads.build", patch_cells, width);
  add_linear(&result, "heads.move", kMoveChannels * patch_cells, width);
  add_linear(&result, "heads.type", 3, width);
  add_linear(&result, "heads.value", config.value_bins, width);
  const int planes = kLegacyPlanes + kCoordinatePlanes + 2 * config.history_size;
  result.push_back({"patch_embed.b", {static_cast<std::uint32_t>(width)}});
  result.push_back({"patch_embed.w", {static_cast<std::uint32_t>(width),
      static_cast<std::uint32_t>(planes), static_cast<std::uint32_t>(config.patch_size),
      static_cast<std::uint32_t>(config.patch_size)}});
  const int side = config.board_size / config.patch_size;
  result.push_back({"position", {static_cast<std::uint32_t>(side * side + kExtraTokens),
                                  static_cast<std::uint32_t>(width)}});
  add_linear(&result, "scalar", width, kInputScalars);
  add_linear(&result, "temporal.army.hidden", config.temporal_hidden,
             config.temporal_window);
  add_linear(&result, "temporal.army.out", width, config.temporal_hidden);
  add_linear(&result, "temporal.land.hidden", config.temporal_hidden,
             config.temporal_window);
  add_linear(&result, "temporal.land.out", width, config.temporal_hidden);
  result.push_back({"value_token", {static_cast<std::uint32_t>(width)}});
  return result;
}

struct Tensor {
  std::string name;
  std::vector<std::uint32_t> shape;
  std::vector<float> values;
};

struct ExportMetadata {
  std::uint32_t storage_dtype = 0U;
  std::uint32_t tensor_count = 0U;
  std::uint64_t parameter_count = 0U;
  std::uint64_t config_bytes = 0U;
  std::uint64_t tensor_bytes = 0U;
  std::size_t file_bytes = 0U;
};

struct LoadedActor {
  ExportMetadata metadata;
  ModelConfig config;
  std::vector<Tensor> tensors;
};

inline float binary16_to_float(std::uint16_t half) {
  const std::uint32_t sign = static_cast<std::uint32_t>(half >> 15U);
  std::uint32_t exponent = static_cast<std::uint32_t>((half >> 10U) & 0x1fU);
  std::uint32_t mantissa = static_cast<std::uint32_t>(half & 0x03ffU);
  std::uint32_t bits = sign << 31U;
  if (exponent == 0U) {
    if (mantissa != 0U) {
      int unbiased = -14;
      while ((mantissa & 0x0400U) == 0U) {
        mantissa <<= 1U;
        --unbiased;
      }
      mantissa &= 0x03ffU;
      bits |= static_cast<std::uint32_t>(unbiased + 127) << 23U;
      bits |= mantissa << 13U;
    }
  } else {
    if (exponent == 0x1fU) {
      throw FormatError("tensor contains non-finite binary16");
    }
    exponent = exponent - 15U + 127U;
    bits |= exponent << 23U;
    bits |= mantissa << 13U;
  }
  float result = 0.0F;
  static_assert(sizeof(result) == sizeof(bits) &&
                    std::numeric_limits<float>::is_iec559,
                "Run4 requires IEEE-754 binary32");
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

inline float binary32(const std::uint8_t* raw) {
  const std::uint32_t bits = static_cast<std::uint32_t>(raw[0]) |
      (static_cast<std::uint32_t>(raw[1]) << 8U) |
      (static_cast<std::uint32_t>(raw[2]) << 16U) |
      (static_cast<std::uint32_t>(raw[3]) << 24U);
  float result = 0.0F;
  std::memcpy(&result, &bits, sizeof(result));
  if (!std::isfinite(result)) {
    throw FormatError("tensor contains non-finite binary32");
  }
  return result;
}

inline LoadedActor parse_export(const std::vector<std::uint8_t>& bytes) {
  if (bytes.size() < kHeaderBytes + kDigestBytes ||
      bytes.size() > kMaximumExportBytes) {
    throw FormatError("Run4 export length is outside the strict bound");
  }
  static constexpr std::array<std::uint8_t, 16> magic{{
      'G', 'E', 'N', 'B', 'O', 'T', '_', 'R', 'U', 'N', '4', '_', 'V', '2',
      0, 0}};
  if (!std::equal(magic.begin(), magic.end(), bytes.begin())) {
    throw FormatError("Run4 export magic mismatch");
  }
  const std::size_t content_end = bytes.size() - kDigestBytes;
  const auto digest = Sha256::digest(bytes, content_end);
  std::uint8_t difference = 0U;
  for (std::size_t index = 0; index < digest.size(); ++index) {
    difference = static_cast<std::uint8_t>(
        difference |
        static_cast<std::uint8_t>(digest[index] ^ bytes[content_end + index]));
  }
  if (difference != 0U) throw FormatError("Run4 export SHA-256 mismatch");

  ByteReader header(bytes, 16U, kHeaderBytes);
  const std::array<std::uint32_t, 9> fixed{{
      kFormatVersion, static_cast<std::uint32_t>(kHeaderBytes),
      kAbiVersion, kAbiVersion, kAbiVersion, kAbiVersion, kAbiVersion,
      kAbiVersion, kAbiVersion}};
  for (std::size_t index = 0; index < fixed.size(); ++index) {
    if (header.u32("fixed header") != fixed[index]) {
      throw FormatError("Run4 export fixed metadata mismatch at field " +
                        std::to_string(index));
    }
  }
  LoadedActor result;
  result.metadata.storage_dtype = header.u32("storage dtype");
  result.metadata.tensor_count = header.u32("tensor count");
  result.metadata.parameter_count = header.u64("parameter count");
  result.metadata.config_bytes = header.u64("config size");
  result.metadata.tensor_bytes = header.u64("tensor section size");
  result.metadata.file_bytes = bytes.size();
  if (header.offset() != kHeaderBytes) {
    throw FormatError("Run4 header size mismatch");
  }
  if (result.metadata.storage_dtype != kFloat16Code &&
      result.metadata.storage_dtype != kFloat32Code) {
    throw FormatError("Run4 storage dtype is unsupported");
  }
  if (result.metadata.tensor_count == 0U ||
      result.metadata.tensor_count > 4096U ||
      result.metadata.parameter_count == 0U ||
      result.metadata.parameter_count > 100000000ULL ||
      result.metadata.config_bytes == 0U ||
      result.metadata.config_bytes > (1U << 20U)) {
    throw FormatError("Run4 header counts exceed strict limits");
  }
  if (result.metadata.config_bytes > content_end - kHeaderBytes) {
    throw FormatError("Run4 config length exceeds the payload");
  }
  const std::size_t config_size =
      static_cast<std::size_t>(result.metadata.config_bytes);
  const std::size_t tensor_begin = kHeaderBytes + config_size;
  if (result.metadata.tensor_bytes != content_end - tensor_begin) {
    throw FormatError("Run4 tensor section length mismatch");
  }
  const char* config_start =
      reinterpret_cast<const char*>(bytes.data() + kHeaderBytes);
  result.config =
      parse_model_config(std::string(config_start, config_size));
  const std::vector<TensorSpec> schema = tensor_schema(result.config);
  if (schema.size() != result.metadata.tensor_count) {
    throw FormatError("Run4 tensor count disagrees with config schema");
  }

  ByteReader records(bytes, tensor_begin, content_end);
  result.tensors.reserve(schema.size());
  std::uint64_t parsed_parameters = 0U;
  const std::uint64_t item_size =
      result.metadata.storage_dtype == kFloat16Code ? 2U : 4U;
  for (const TensorSpec& expected : schema) {
    const std::uint16_t name_size =
        records.u16("tensor name length");
    const std::uint8_t rank = records.u8("tensor rank");
    const std::uint8_t dtype = records.u8("tensor dtype");
    if (name_size == 0U || rank > 8U ||
        dtype != result.metadata.storage_dtype) {
      throw FormatError("Run4 tensor prefix mismatch");
    }
    const std::uint8_t* raw_name =
        records.take(name_size, "tensor name");
    const std::string name(
        reinterpret_cast<const char*>(raw_name), name_size);
    if (name != expected.name || rank != expected.shape.size()) {
      throw FormatError("Run4 tensor name/order/rank mismatch: " + name);
    }
    std::vector<std::uint32_t> shape;
    shape.reserve(rank);
    for (std::uint8_t axis = 0U; axis < rank; ++axis) {
      shape.push_back(records.u32("tensor dimension"));
    }
    if (shape != expected.shape) {
      throw FormatError("Run4 tensor shape mismatch: " + name);
    }
    const std::uint64_t count =
        records.u64("tensor element count");
    const std::uint64_t data_size =
        records.u64("tensor byte count");
    const std::uint64_t expected_count = elements(shape);
    if (count != expected_count || data_size != count * item_size ||
        count >
            static_cast<std::uint64_t>(
                std::numeric_limits<std::size_t>::max())) {
      throw FormatError("Run4 tensor counts mismatch: " + name);
    }
    const std::uint8_t* payload = records.take(
        static_cast<std::size_t>(data_size), "tensor payload");
    Tensor tensor;
    tensor.name = name;
    tensor.shape = std::move(shape);
    tensor.values.resize(static_cast<std::size_t>(count));
    for (std::size_t index = 0; index < tensor.values.size(); ++index) {
      if (result.metadata.storage_dtype == kFloat16Code) {
        const std::uint16_t half =
            static_cast<std::uint16_t>(payload[2U * index]) |
            static_cast<std::uint16_t>(
                static_cast<std::uint16_t>(
                    payload[2U * index + 1U])
                << 8U);
        tensor.values[index] = binary16_to_float(half);
      } else {
        tensor.values[index] = binary32(payload + 4U * index);
      }
    }
    parsed_parameters += count;
    result.tensors.push_back(std::move(tensor));
  }
  if (records.offset() != records.end() ||
      parsed_parameters != result.metadata.parameter_count) {
    throw FormatError(
        "Run4 tensor section has trailing bytes or wrong parameter count");
  }
  return result;
}

inline LoadedActor load_export(const std::string& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw FormatError("cannot open Run4 export: " + path);
  }
  stream.seekg(0, std::ios::end);
  const std::streamoff length = stream.tellg();
  if (length < 0 ||
      static_cast<std::uint64_t>(length) > kMaximumExportBytes) {
    throw FormatError("Run4 export length is outside the strict bound");
  }
  stream.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> bytes(
      static_cast<std::size_t>(length));
  if (!bytes.empty() &&
      !stream.read(reinterpret_cast<char*>(bytes.data()),
                   static_cast<std::streamsize>(bytes.size()))) {
    throw FormatError("could not read complete Run4 export");
  }
  return parse_export(bytes);
}

inline std::uint64_t estimated_macs(const ModelConfig& config) {
  const std::uint64_t width =
      static_cast<std::uint64_t>(config.embed_dim);
  const std::uint64_t side =
      static_cast<std::uint64_t>(
          config.board_size / config.patch_size);
  const std::uint64_t patches = side * side;
  const std::uint64_t tokens =
      patches + static_cast<std::uint64_t>(kExtraTokens);
  const std::uint64_t patch =
      static_cast<std::uint64_t>(config.patch_size);
  const std::uint64_t planes = static_cast<std::uint64_t>(
      kLegacyPlanes + kCoordinatePlanes +
      2 * config.history_size);
  const std::uint64_t hidden =
      static_cast<std::uint64_t>(config.temporal_hidden);
  const std::uint64_t temporal =
      static_cast<std::uint64_t>(config.temporal_window);
  const std::uint64_t ff =
      static_cast<std::uint64_t>(config.ff_factor);
  const std::uint64_t patch_embed =
      patches * width * planes * patch * patch;
  const std::uint64_t temporal_mlp =
      2U * (hidden * temporal + width * hidden);
  const std::uint64_t scalar =
      width * static_cast<std::uint64_t>(kInputScalars);
  const std::uint64_t block =
      tokens * width * 3U * width +
      2U * tokens * tokens * width +
      tokens * width * width +
      2U * tokens * ff * width * width;
  const std::uint64_t heads =
      patches * width *
          static_cast<std::uint64_t>(
              (kMoveChannels + 1) *
              config.patch_size * config.patch_size) +
      3U * width +
      static_cast<std::uint64_t>(config.value_bins) * width;
  return patch_embed + temporal_mlp + scalar +
      static_cast<std::uint64_t>(config.depth) * block + heads;
}

inline const char* deployment_blocker(
    const ModelConfig&) {
  return "actor_specific_parity_and_pinned_core_latency_required";
}

}  // namespace genbot_run4
