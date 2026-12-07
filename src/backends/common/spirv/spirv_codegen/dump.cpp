#include "dump.h"

#include <cstddef>
#include <sstream>
#include <string>
#include <vector>

#include <SPIRV/disassemble.h>

#include <luisa/core/stl/format.h>

#include "../../dump_artifact.h"

namespace lc::spirv {

namespace {

constexpr auto spirv_magic_word = 0x07230203u;
constexpr auto spirv_header_word_count = 5u;
// Keeps `<label>.<hash16>.<stage>.spvasm` inside the sanitizer's length budget.
constexpr auto label_length_limit = 48u;
constexpr auto stage_length_limit = 24u;
constexpr auto words_per_line = 8u;

// glslang's disassembler trusts the instruction stream, so a truncated module
// (exactly what a failed optimizer can leave behind) is checked here first: every
// instruction must declare a non-zero word count that fits in the remaining
// words. Anything else is dumped as hex instead of risking a crash.
[[nodiscard]] bool has_consistent_instruction_stream(
    luisa::span<const uint32_t> words) noexcept {
    for (auto offset = spirv_header_word_count; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) {
            return false;
        }
        offset += word_count;
    }
    return true;
}

[[nodiscard]] luisa::string hex_listing(
    luisa::span<const uint32_t> words) noexcept {
    luisa::string text;
    for (size_t i = 0u; i < words.size(); ++i) {
        if (i % words_per_line == 0u) {
            if (i != 0u) { text.push_back('\n'); }
            text.append("    ");
        }
        text.append(luisa::format("{:08x} ", words[i]));
    }
    text.push_back('\n');
    return text;
}

[[nodiscard]] luisa::string disassemble(
    luisa::span<const uint32_t> words) noexcept {
    std::ostringstream stream;
    spv::Disassemble(stream, std::vector<uint32_t>{words.begin(), words.end()});
    auto text = stream.str();
    return luisa::string{luisa::string_view{text}};
}

[[nodiscard]] luisa::string dump_stem(
    luisa::string_view label, uint64_t hash, luisa::string_view stage) noexcept {
    using luisa::compute::detail::sanitize_dump_name;
    return luisa::format(
        "spv_error_{}.{:016x}.{}",
        sanitize_dump_name(label.empty() ? "unnamed" : label,
                           label_length_limit),
        hash,
        sanitize_dump_name(stage.empty() ? "error" : stage,
                           stage_length_limit));
}

}// namespace

luisa::string dump_spirv_artifact(
    luisa::span<const uint32_t> words, luisa::string_view label,
    uint64_t hash, luisa::string_view stage) noexcept {
    if (!luisa::compute::detail::dump_enabled()) { return {}; }
    auto stem = dump_stem(label, hash, stage);
    luisa::string text = luisa::format(
        "; === label={} hash={:016x} stage={} words={} ===\n",
        label, hash, stage, words.size());
    if (words.size() >= spirv_header_word_count &&
        words.front() == spirv_magic_word &&
        has_consistent_instruction_stream(words)) {
        text.append(disassemble(words));
    } else {
        text.append(luisa::format(
            "; the module has {} word(s) and is not a well-formed SPIR-V "
            "binary (magic 0x{:08x}, >= {} header words, consistent "
            "instruction stream); raw words:\n",
            words.size(), spirv_magic_word, spirv_header_word_count));
        text.append(hex_listing(words));
    }
    auto text_path = luisa::compute::detail::write_dump_text(
        luisa::format("{}.spvasm", stem), text);
    // The raw words are always written: they are the exact bytes the validator or
    // the optimizer rejected, and a driver-side reproduction may need them.
    auto binary_path = luisa::compute::detail::write_dump_binary(
        luisa::format("{}.spv", stem),
        luisa::span<const std::byte>{
            reinterpret_cast<const std::byte *>(words.data()),
            words.size() * sizeof(uint32_t)});
    return text_path.empty() ? binary_path : text_path;
}

}// namespace lc::spirv
