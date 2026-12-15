// Test for Fallback Schedule-to-LLVM lowering and host JIT execution.
// This test covers fixed-vector IR shape, runtime semantics, and machine-code
// boundaries across uniform, varying, memory, control-flow, and resource ops.

#include "llvm_schedule_codegen.h"
#include "llvm_jit.h"
#include "buffer_read_latency_hiding.h"
#include "predicated_if_conversion.h"
#include "fallback_compiler.h"
#include "warp_uniformity.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <csignal>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <llvm/Config/llvm-config.h>
#include <llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/raw_ostream.h>

#include <luisa/ast/type_registry.h>
#include <luisa/dsl/sugar.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/metadata/strided_mma.h>
#include <luisa/xir/metadata/contiguous_copy.h>
#include <luisa/xir/module.h>
#include <luisa/xir/verifier.h>
#include <luisa/core/stl/algorithm.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>

#include "xir_to_schedule.h"

using namespace luisa::compute;
using namespace luisa::compute::fallback;

struct FallbackAggregatePromotionProbe {
    float x;
    float y;
    float z;
    uint32_t tag;
};

LUISA_STRUCT(FallbackAggregatePromotionProbe, x, y, z, tag) {};

namespace {

[[nodiscard]] bool check(bool condition, const char *expression,
                         const char *file, int line) noexcept {
    if (!condition) {
        std::cerr << file << ':' << line << ": check failed: "
                  << expression << '\n';
    }
    return condition;
}

#define CHECK(EXPR)                                                       \
    do {                                                                  \
        if (!check(static_cast<bool>(EXPR), #EXPR, __FILE__, __LINE__)) { \
            return false;                                                 \
        }                                                                 \
    } while (false)

void set_environment_variable(
    const char *name, const char *value) noexcept {
#ifdef _WIN32
    _putenv_s(name, value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

struct ScopedEnvironmentVariable {
    std::string name;
    luisa::optional<std::string> previous;

    explicit ScopedEnvironmentVariable(
        const char *env_name, const char *value)
        : name{env_name} {
        if (auto *old_value = std::getenv(env_name)) {
            previous.emplace(old_value);
        }
        set_environment_variable(name.c_str(), value);
    }

    ~ScopedEnvironmentVariable() noexcept {
        set_environment_variable(
            name.c_str(),
            previous ? previous->c_str() : nullptr);
    }

    ScopedEnvironmentVariable(
        const ScopedEnvironmentVariable &) = delete;
    ScopedEnvironmentVariable &operator=(
        const ScopedEnvironmentVariable &) = delete;
};

[[nodiscard]] FallbackPacketLaunchConfig launch_1d(
    uint32_t dispatch_size, uint32_t block_size) noexcept {
    FallbackPacketLaunchConfig config{};
    config.dispatch_size[0u] = dispatch_size;
    config.dispatch_size[1u] = 1u;
    config.dispatch_size[2u] = 1u;
    config.block_size[0u] = block_size;
    config.block_size[1u] = 1u;
    config.block_size[2u] = 1u;
    return config;
}

[[nodiscard]] std::string diagnostics_text(
    const schedule::XIRToScheduleResult &result) {
    std::string text;
    for (auto &&diagnostic : result.diagnostics) {
        text += schedule::to_string(diagnostic.code);
        text += ": ";
        text += diagnostic.message;
        text += '\n';
    }
    return text;
}

[[nodiscard]] size_t count_occurrences(
    luisa::string_view text, luisa::string_view needle) noexcept {
    auto count = size_t{0u};
    for (auto position = text.find(needle);
         position != luisa::string_view::npos;
         position = text.find(needle, position + needle.size())) {
        count++;
    }
    return count;
}

[[nodiscard]] luisa::string_view line_containing(
    luisa::string_view text, luisa::string_view needle) noexcept {
    auto position = text.find(needle);
    if (position == luisa::string_view::npos) { return {}; }
    auto begin = text.rfind('\n', position);
    begin = begin == luisa::string_view::npos ? 0u : begin + 1u;
    auto end = text.find('\n', position);
    if (end == luisa::string_view::npos) { end = text.size(); }
    return text.substr(begin, end - begin);
}

[[nodiscard]] luisa::optional<schedule::Function>
make_divergent_collective(uint32_t width) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("divergent_collective");
    auto *entry = kernel->create_body_block();
    auto *left = kernel->create_basic_block();
    auto *right = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    entry->set_name("entry");
    left->set_name("left");
    right->set_name("right");
    merge->set_name("merge");

    auto *lane = module.create_warp_lane_id();
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    uint32_t two_value = 2u;
    auto *two = module.create_constant(Type::of<uint32_t>(), &two_value);
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS, {lane, two});
    builder.cond_br(condition, left, right);
    builder.set_insertion_point(left);
    auto *left_value = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD, {lane, two});
    auto *left_first = builder.call(
        Type::of<uint32_t>(),
        xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE,
        {left_value});
    builder.br(merge);
    builder.set_insertion_point(right);
    auto *right_value = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_SUB, {lane, one});
    auto *right_first = builder.call(
        Type::of<uint32_t>(),
        xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE,
        {right_value});
    builder.br(merge);
    builder.set_insertion_point(merge);
    auto *selected = builder.phi(
        Type::of<uint32_t>(),
        {{left_first, left}, {right_first, right}});
    selected->set_name("selected");
    auto *sum = builder.call(
        Type::of<uint32_t>(), xir::ThreadGroupOp::WARP_ACTIVE_SUM,
        {selected});
    sum->set_name("sum");
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    auto function = std::move(*lowered.function);
    luisa::optional<schedule::ValueId> sum_id;
    for (auto &&value : function.values()) {
        if (value.name == "sum") { sum_id = value.id; }
    }
    if (!sum_id) { return luisa::nullopt; }
    for (auto &block : function.blocks()) {
        if (block.name == "merge") {
            block.terminator = schedule::ReturnTerminator{sum_id};
        }
    }
    if (!schedule::verify(function).succeeded()) {
        return luisa::nullopt;
    }
    return function;
}

[[nodiscard]] luisa::optional<schedule::Function>
make_varying_shape_changing_bitcast(uint32_t width) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("varying_shape_changing_bitcast");
    auto *entry = kernel->create_body_block();
    auto *even = kernel->create_basic_block();
    auto *odd = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    entry->set_name("entry");
    even->set_name("even");
    odd->set_name("odd");
    merge->set_name("merge");

    auto *lane = module.create_warp_lane_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    float quarter_value = 0.25f;
    float half_value = 100.5f;
    auto *quarter = module.create_constant(
        Type::of<float>(), &quarter_value);
    auto *half = module.create_constant(
        Type::of<float>(), &half_value);
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *lane_f32 = builder.cast_(
        Type::of<float>(), xir::CastOp::STATIC_CAST, lane);
    auto *parity = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {lane, one});
    auto *condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
        {parity, zero});
    builder.cond_br(condition, even, odd);

    builder.set_insertion_point(even);
    auto *even_x = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
        {lane_f32, quarter});
    auto *even_y = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
        {lane_f32, half});
    auto *even_value = builder.call(
        Type::of<float2>(), xir::ArithmeticOp::AGGREGATE,
        {even_x, even_y});
    builder.br(merge);

    builder.set_insertion_point(odd);
    auto *odd_x = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_SUB,
        {quarter, lane_f32});
    auto *odd_y = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_SUB,
        {half, lane_f32});
    auto *odd_value = builder.call(
        Type::of<float2>(), xir::ArithmeticOp::AGGREGATE,
        {odd_x, odd_y});
    builder.br(merge);

    builder.set_insertion_point(merge);
    auto *selected = builder.phi(
        Type::of<float2>(),
        {{even_value, even}, {odd_value, odd}});
    selected->set_name("selected_float2");
    auto *packed = builder.bit_cast_(
        Type::of<uint64_t>(), selected);
    auto *round_trip = builder.bit_cast_(
        Type::of<float2>(), packed);
    auto *result = builder.bit_cast_(
        Type::of<uint64_t>(), round_trip);
    result->set_name("packed_result");
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    luisa::optional<schedule::ValueId> result_id;
    for (auto &&value : lowered.function->values()) {
        if (value.name == "packed_result") { result_id = value.id; }
    }
    if (!result_id) { return luisa::nullopt; }
    for (auto &block : lowered.function->blocks()) {
        if (block.name == "merge") {
            block.terminator = schedule::ReturnTerminator{result_id};
        }
    }
    if (!schedule::verify(*lowered.function).succeeded()) {
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

[[nodiscard]] luisa::optional<schedule::Function>
make_cold_state_pressure(uint32_t width) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("cold_state_pressure");
    auto *entry = kernel->create_body_block();
    auto *left = kernel->create_basic_block();
    auto *right = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    entry->set_name("entry");
    left->set_name("left");
    right->set_name("right");
    merge->set_name("merge");

    auto *lane = module.create_warp_lane_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    std::array<xir::Value *, 8u> values{};
    for (auto i = size_t{0u}; i < values.size(); i++) {
        auto constant_value = static_cast<uint32_t>(i + 1u);
        auto *constant = module.create_constant(
            Type::of<uint32_t>(), &constant_value);
        values[i] = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
            {lane, constant});
        values[i]->set_name("cold_" + std::to_string(i));
    }
    auto *parity = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {lane, one});
    auto *take_left = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
        {parity, zero});
    builder.cond_br(take_left, left, right);

    builder.set_insertion_point(left);
    auto *left01 = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {values[0u], values[1u]});
    auto *left23 = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {values[2u], values[3u]});
    auto *left_sum = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {left01, left23});
    builder.br(merge);

    builder.set_insertion_point(right);
    auto *right45 = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {values[4u], values[5u]});
    auto *right67 = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {values[6u], values[7u]});
    auto *right_sum = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {right45, right67});
    builder.br(merge);

    builder.set_insertion_point(merge);
    auto *selected = builder.phi(
        Type::of<uint32_t>(),
        {{left_sum, left}, {right_sum, right}});
    selected->set_name("cold_state_result");
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    luisa::optional<schedule::ValueId> result_id;
    for (auto &&value : lowered.function->values()) {
        if (value.name == "cold_state_result") {
            result_id = value.id;
        }
    }
    if (!result_id) { return luisa::nullopt; }
    for (auto &block : lowered.function->blocks()) {
        if (block.name == "merge") {
            block.terminator = schedule::ReturnTerminator{result_id};
        }
    }
    if (!schedule::verify(*lowered.function).succeeded()) {
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

[[nodiscard]] luisa::optional<schedule::Function>
make_state_phi_coalescing(uint32_t width) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("state_phi_coalescing");
    auto *entry = kernel->create_body_block();
    auto *first_true = kernel->create_basic_block();
    auto *first_false = kernel->create_basic_block();
    auto *first_merge = kernel->create_basic_block();
    auto *second_true = kernel->create_basic_block();
    auto *second_false = kernel->create_basic_block();
    auto *second_merge = kernel->create_basic_block();
    entry->set_name("entry");
    first_true->set_name("first_true");
    first_false->set_name("first_false");
    first_merge->set_name("first_merge");
    second_true->set_name("second_true");
    second_false->set_name("second_false");
    second_merge->set_name("second_merge");

    auto *lane = module.create_warp_lane_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    uint32_t two_value = 2u;
    uint32_t ten_value = 10u;
    uint32_t hundred_value = 100u;
    uint32_t two_hundred_value = 200u;
    uint32_t thousand_value = 1000u;
    auto *two = module.create_constant(
        Type::of<uint32_t>(), &two_value);
    auto *ten = module.create_constant(
        Type::of<uint32_t>(), &ten_value);
    auto *hundred = module.create_constant(
        Type::of<uint32_t>(), &hundred_value);
    auto *two_hundred = module.create_constant(
        Type::of<uint32_t>(), &two_hundred_value);
    auto *thousand = module.create_constant(
        Type::of<uint32_t>(), &thousand_value);

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *initial = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, ten});
    auto *parity = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {lane, one});
    auto *first_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
        {parity, zero});
    builder.cond_br(first_condition, first_true, first_false);

    builder.set_insertion_point(first_true);
    auto *first_true_value = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {initial, hundred});
    auto *first_true_left = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {initial, ten});
    auto *first_true_right = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {initial, two_hundred});
    builder.br(first_merge);
    builder.set_insertion_point(first_false);
    auto *first_false_value = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {initial, two_hundred});
    auto *first_false_left = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {initial, hundred});
    auto *first_false_right = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {initial, thousand});
    builder.br(first_merge);

    builder.set_insertion_point(first_merge);
    auto *first_state = builder.phi(
        Type::of<uint32_t>(),
        {{first_true_value, first_true},
         {first_false_value, first_false}});
    first_state->set_name("state_chain");
    auto *first_left = builder.phi(
        Type::of<uint32_t>(),
        {{first_true_left, first_true},
         {first_false_left, first_false}});
    auto *first_right = builder.phi(
        Type::of<uint32_t>(),
        {{first_true_right, first_true},
         {first_false_right, first_false}});
    first_left->set_name("parallel_chain");
    first_right->set_name("parallel_chain");
    auto *second_bits = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {lane, two});
    auto *second_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
        {second_bits, zero});
    builder.cond_br(second_condition, second_true, second_false);

    builder.set_insertion_point(second_true);
    auto *second_true_value = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {first_state, thousand});
    builder.br(second_merge);
    builder.set_insertion_point(second_false);
    builder.br(second_merge);

    builder.set_insertion_point(second_merge);
    auto *second_state = builder.phi(
        Type::of<uint32_t>(),
        {{second_true_value, second_true},
         {first_state, second_false}});
    second_state->set_name("state_chain");
    auto *second_left = builder.phi(
        Type::of<uint32_t>(),
        {{first_right, second_true},
         {first_left, second_false}});
    auto *second_right = builder.phi(
        Type::of<uint32_t>(),
        {{first_left, second_true},
         {first_right, second_false}});
    second_left->set_name("parallel_chain");
    second_right->set_name("parallel_chain");
    auto *scaled_state = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_MUL,
        {second_state, thousand});
    auto *result = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {scaled_state, second_right});
    result->set_name("coalescing_result");
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    for (auto &block : lowered.function->blocks()) {
        if (block.name != "second_merge") { continue; }
        for (auto &&value : lowered.function->values()) {
            if (value.defining_block == block.id &&
                value.name == "coalescing_result") {
                block.terminator = schedule::ReturnTerminator{value.id};
                break;
            }
        }
    }
    if (!schedule::verify(*lowered.function).succeeded()) {
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

[[nodiscard]] luisa::optional<schedule::Function>
make_general_state_coloring_pressure(uint32_t width) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("general_state_coloring_pressure");
    auto *entry = kernel->create_body_block();
    auto *first_low = kernel->create_basic_block();
    auto *first_high = kernel->create_basic_block();
    auto *first_merge = kernel->create_basic_block();
    auto *first_consume = kernel->create_basic_block();
    auto *second_prepare = kernel->create_basic_block();
    auto *second_low = kernel->create_basic_block();
    auto *second_high = kernel->create_basic_block();
    auto *exit = kernel->create_basic_block();
    entry->set_name("entry");
    first_low->set_name("first_low");
    first_high->set_name("first_high");
    first_merge->set_name("first_merge");
    first_consume->set_name("first_consume");
    second_prepare->set_name("second_prepare");
    second_low->set_name("second_low");
    second_high->set_name("second_high");
    exit->set_name("exit");

    auto *lane = module.create_warp_lane_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    uint32_t two_value = 2u;
    auto *two = module.create_constant(
        Type::of<uint32_t>(), &two_value);
    xir::XIRBuilder builder;
    auto make_sum = [&](const std::array<xir::Value *, 16u> &values) noexcept {
        auto *sum = values.front();
        for (auto i = size_t{1u}; i < values.size(); i++) {
            sum = builder.call(
                Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
                {sum, values[i]});
        }
        return sum;
    };

    builder.set_insertion_point(entry);
    auto *parity = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {lane, one});
    auto *first_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
        {parity, zero});
    builder.cond_br(first_condition, first_low, first_high);

    std::array<xir::Value *, 16u> first_low_values{};
    builder.set_insertion_point(first_low);
    for (auto i = size_t{0u}; i < first_low_values.size(); i++) {
        auto constant_value = static_cast<uint32_t>(i + 1u);
        auto *constant = module.create_constant(
            Type::of<uint32_t>(), &constant_value);
        first_low_values[i] = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
            {lane, constant});
    }
    builder.br(first_merge);

    std::array<xir::Value *, 16u> first_high_values{};
    builder.set_insertion_point(first_high);
    for (auto i = size_t{0u}; i < first_high_values.size(); i++) {
        auto constant_value = static_cast<uint32_t>(i + 101u);
        auto *constant = module.create_constant(
            Type::of<uint32_t>(), &constant_value);
        first_high_values[i] = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
            {lane, constant});
    }
    builder.br(first_merge);

    std::array<xir::Value *, 16u> first_states{};
    builder.set_insertion_point(first_merge);
    for (auto i = size_t{0u}; i < first_states.size(); i++) {
        first_states[i] = builder.phi(
            Type::of<uint32_t>(),
            {{first_low_values[i], first_low},
             {first_high_values[i], first_high}});
        first_states[i]->set_name(
            "first_state_" + std::to_string(i));
    }
    builder.br(first_consume);

    builder.set_insertion_point(first_consume);
    static_cast<void>(make_sum(first_states));
    builder.br(second_prepare);

    builder.set_insertion_point(second_prepare);
    auto *second_bits = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {lane, two});
    auto *second_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
        {second_bits, zero});
    builder.cond_br(second_condition, second_low, second_high);

    std::array<xir::Value *, 16u> second_low_values{};
    builder.set_insertion_point(second_low);
    for (auto i = size_t{0u}; i < second_low_values.size(); i++) {
        auto constant_value = static_cast<uint32_t>(i + 201u);
        auto *constant = module.create_constant(
            Type::of<uint32_t>(), &constant_value);
        second_low_values[i] = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
            {lane, constant});
    }
    builder.br(exit);

    std::array<xir::Value *, 16u> second_high_values{};
    builder.set_insertion_point(second_high);
    for (auto i = size_t{0u}; i < second_high_values.size(); i++) {
        auto constant_value = static_cast<uint32_t>(i + 301u);
        auto *constant = module.create_constant(
            Type::of<uint32_t>(), &constant_value);
        second_high_values[i] = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
            {lane, constant});
    }
    builder.br(exit);

    std::array<xir::Value *, 16u> second_states{};
    builder.set_insertion_point(exit);
    for (auto i = size_t{0u}; i < second_states.size(); i++) {
        second_states[i] = builder.phi(
            Type::of<uint32_t>(),
            {{second_low_values[i], second_low},
             {second_high_values[i], second_high}});
        second_states[i]->set_name(
            "second_state_" + std::to_string(i));
    }
    auto *result = make_sum(second_states);
    result->set_name("general_coloring_result");
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    for (auto &block : lowered.function->blocks()) {
        if (block.name != "exit") { continue; }
        for (auto &&value : lowered.function->values()) {
            if (value.defining_block == block.id &&
                value.name == "general_coloring_result") {
                block.terminator =
                    schedule::ReturnTerminator{value.id};
                break;
            }
        }
    }
    if (!schedule::verify(*lowered.function).succeeded()) {
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

[[nodiscard]] luisa::optional<schedule::Function>
make_single_general_state_coloring_candidate(uint32_t width) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("single_general_state_coloring_candidate");
    auto *entry = kernel->create_body_block();
    auto *first_low = kernel->create_basic_block();
    auto *first_high = kernel->create_basic_block();
    auto *middle = kernel->create_basic_block();
    auto *first_consume = kernel->create_basic_block();
    auto *second_prepare = kernel->create_basic_block();
    auto *second_low = kernel->create_basic_block();
    auto *second_high = kernel->create_basic_block();
    auto *exit = kernel->create_basic_block();
    entry->set_name("entry");
    first_low->set_name("first_low");
    first_high->set_name("first_high");
    middle->set_name("middle");
    first_consume->set_name("first_consume");
    second_prepare->set_name("second_prepare");
    second_low->set_name("second_low");
    second_high->set_name("second_high");
    exit->set_name("exit");

    auto *lane = module.create_warp_lane_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    uint32_t two_value = 2u;
    auto *two = module.create_constant(
        Type::of<uint32_t>(), &two_value);
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *parity = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {lane, one});
    auto *first_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
        {parity, zero});
    builder.cond_br(first_condition, first_low, first_high);

    builder.set_insertion_point(first_low);
    auto *first_low_value = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, one});
    builder.br(middle);
    builder.set_insertion_point(first_high);
    auto *first_high_value = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, two});
    builder.br(middle);

    builder.set_insertion_point(middle);
    auto *first_state = builder.phi(
        Type::of<uint32_t>(),
        {{first_low_value, first_low},
         {first_high_value, first_high}});
    first_state->set_name("single_first_state");
    builder.br(first_consume);

    builder.set_insertion_point(first_consume);
    static_cast<void>(builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {first_state, one}));
    builder.br(second_prepare);

    builder.set_insertion_point(second_prepare);
    auto *second_bits = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {lane, two});
    auto *second_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
        {second_bits, zero});
    builder.cond_br(second_condition, second_low, second_high);

    std::array<xir::Value *, 31u> second_low_values{};
    builder.set_insertion_point(second_low);
    for (auto i = size_t{0u}; i < second_low_values.size(); i++) {
        auto constant_value = static_cast<uint32_t>(i + 101u);
        auto *constant = module.create_constant(
            Type::of<uint32_t>(), &constant_value);
        second_low_values[i] = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
            {lane, constant});
    }
    builder.br(exit);

    std::array<xir::Value *, 31u> second_high_values{};
    builder.set_insertion_point(second_high);
    for (auto i = size_t{0u}; i < second_high_values.size(); i++) {
        auto constant_value = static_cast<uint32_t>(i + 201u);
        auto *constant = module.create_constant(
            Type::of<uint32_t>(), &constant_value);
        second_high_values[i] = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
            {lane, constant});
    }
    builder.br(exit);

    builder.set_insertion_point(exit);
    std::array<xir::Value *, 31u> second_states{};
    for (auto i = size_t{0u}; i < second_states.size(); i++) {
        second_states[i] = builder.phi(
            Type::of<uint32_t>(),
            {{second_low_values[i], second_low},
             {second_high_values[i], second_high}});
        second_states[i]->set_name(
            "single_second_state_" + std::to_string(i));
    }
    auto *result = second_states.front();
    for (auto i = size_t{1u}; i < second_states.size(); i++) {
        result = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
            {result, second_states[i]});
    }
    result->set_name("single_general_coloring_result");
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    for (auto &block : lowered.function->blocks()) {
        if (block.name != "exit") { continue; }
        for (auto &&value : lowered.function->values()) {
            if (value.defining_block == block.id &&
                value.name == "single_general_coloring_result") {
                block.terminator =
                    schedule::ReturnTerminator{value.id};
                break;
            }
        }
    }
    if (!schedule::verify(*lowered.function).succeeded()) {
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

[[nodiscard]] luisa::optional<schedule::Function>
make_varying_loop(uint32_t width) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("varying_loop");
    auto *entry = kernel->create_body_block();
    auto *header = kernel->create_basic_block();
    auto *body = kernel->create_basic_block();
    auto *exit = kernel->create_basic_block();
    entry->set_name("entry");
    header->set_name("header");
    body->set_name("body");
    exit->set_name("exit");
    auto *lane = module.create_warp_lane_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    builder.br(header);
    builder.set_insertion_point(header);
    auto *index = builder.phi(Type::of<uint32_t>());
    index->set_name("index");
    auto *bound = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, one});
    auto *condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {index, bound});
    builder.cond_br(condition, body, exit);
    builder.set_insertion_point(body);
    auto *next = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {index, one});
    builder.br(header);
    builder.set_insertion_point(exit);
    builder.return_void();
    index->add_incoming(zero, entry);
    index->add_incoming(next, body);

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    auto function = std::move(*lowered.function);
    luisa::optional<schedule::ValueId> index_id;
    for (auto &&value : function.values()) {
        if (value.name == "index") { index_id = value.id; }
    }
    if (!index_id) { return luisa::nullopt; }
    for (auto &block : function.blocks()) {
        if (block.name == "exit") {
            block.terminator = schedule::ReturnTerminator{index_id};
        }
    }
    if (!schedule::verify(function).succeeded()) {
        return luisa::nullopt;
    }
    return function;
}

[[nodiscard]] luisa::optional<schedule::Function>
make_local_predicated_sqrt_loop(uint32_t width) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("local_predicated_sqrt_loop");
    auto *entry = kernel->create_body_block();
    auto *header = kernel->create_basic_block();
    auto *body = kernel->create_basic_block();
    auto *sqrt_arm = kernel->create_basic_block();
    auto *miss_arm = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    auto *second_body = kernel->create_basic_block();
    auto *second_sqrt_arm = kernel->create_basic_block();
    auto *second_miss_arm = kernel->create_basic_block();
    auto *second_merge = kernel->create_basic_block();
    auto *nested_outer = kernel->create_basic_block();
    auto *nested_calc = kernel->create_basic_block();
    auto *inner_true = kernel->create_basic_block();
    auto *inner_false = kernel->create_basic_block();
    auto *inner_merge = kernel->create_basic_block();
    auto *outer_false = kernel->create_basic_block();
    auto *outer_merge = kernel->create_basic_block();
    auto *exit = kernel->create_basic_block();
    entry->set_name("entry");
    header->set_name("header");
    body->set_name("body");
    sqrt_arm->set_name("sqrt_arm");
    miss_arm->set_name("miss_arm");
    merge->set_name("merge");
    second_body->set_name("second_body");
    second_sqrt_arm->set_name("second_sqrt_arm");
    second_miss_arm->set_name("second_miss_arm");
    second_merge->set_name("second_merge");
    nested_outer->set_name("nested_outer");
    nested_calc->set_name("nested_calc");
    inner_true->set_name("inner_true");
    inner_false->set_name("inner_false");
    inner_merge->set_name("inner_merge");
    outer_false->set_name("outer_false");
    outer_merge->set_name("outer_merge");
    exit->set_name("exit");

    auto *lane = module.create_warp_lane_id();
    auto *zero_u32 = module.create_constant_zero(Type::of<uint32_t>());
    auto *one_u32 = module.create_constant_one(Type::of<uint32_t>());
    uint32_t two_u32_value = 2u;
    auto *two_u32 = module.create_constant(
        Type::of<uint32_t>(), &two_u32_value);
    float zero_f32_value = 0.0f;
    float one_f32_value = 1.0f;
    float two_f32_value = 2.0f;
    auto *zero_f32 = module.create_constant(
        Type::of<float>(), &zero_f32_value);
    auto *one_f32 = module.create_constant(
        Type::of<float>(), &one_f32_value);
    auto *two_f32 = module.create_constant(
        Type::of<float>(), &two_f32_value);

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *lane_f32 = builder.cast_(
        Type::of<float>(), xir::CastOp::STATIC_CAST, lane);
    auto *initial = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
        {lane_f32, one_f32});
    builder.br(header);

    builder.set_insertion_point(header);
    auto *index = builder.phi(Type::of<uint32_t>());
    auto *value = builder.phi(Type::of<float>());
    value->set_name("local_region_result");
    auto *parity = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {lane, one_u32});
    auto *bound = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {parity, two_u32});
    auto *loop_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {index, bound});
    builder.cond_br(loop_condition, body, exit);

    builder.set_insertion_point(body);
    auto *square = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_MUL,
        {value, value});
    auto *discriminant = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_SUB,
        {square, one_f32});
    auto *hit = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_GREATER,
        {discriminant, zero_f32});
    builder.cond_br(hit, sqrt_arm, miss_arm);

    builder.set_insertion_point(sqrt_arm);
    auto *root = builder.call(
        Type::of<float>(), xir::ArithmeticOp::SQRT,
        {discriminant});
    auto *negative = builder.call(
        Type::of<float>(), xir::ArithmeticOp::UNARY_MINUS,
        {root});
    auto *offset = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
        {value, negative});
    auto *scaled = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_MUL,
        {offset, two_f32});
    builder.br(merge);

    builder.set_insertion_point(miss_arm);
    builder.br(merge);

    builder.set_insertion_point(merge);
    auto *first_value = builder.phi(
        Type::of<float>(),
        {{scaled, sqrt_arm}, {value, miss_arm}});
    builder.br(second_body);

    builder.set_insertion_point(second_body);
    auto *second_square = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_MUL,
        {first_value, first_value});
    auto *second_discriminant = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_SUB,
        {second_square, one_f32});
    auto *second_hit = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_GREATER,
        {second_discriminant, zero_f32});
    builder.cond_br(
        second_hit, second_sqrt_arm, second_miss_arm);

    builder.set_insertion_point(second_sqrt_arm);
    auto *second_quotient = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_DIV,
        {second_discriminant, two_f32});
    auto *second_clamped = builder.call(
        Type::of<float>(), xir::ArithmeticOp::MAX,
        {second_quotient, one_f32});
    auto *second_offset = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
        {first_value, second_clamped});
    auto *second_scaled = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_MUL,
        {second_offset, two_f32});
    builder.br(second_merge);

    builder.set_insertion_point(second_miss_arm);
    builder.br(second_merge);

    builder.set_insertion_point(second_merge);
    auto *second_value = builder.phi(
        Type::of<float>(),
        {{second_scaled, second_sqrt_arm},
         {first_value, second_miss_arm}});
    builder.br(nested_outer);

    builder.set_insertion_point(nested_outer);
    auto *outer_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_NOT_EQUAL,
        {parity, zero_u32});
    builder.cond_br(outer_condition, nested_calc, outer_false);

    builder.set_insertion_point(nested_calc);
    auto *advanced = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
        {second_value, lane_f32});
    auto *inner_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_GREATER,
        {advanced, two_f32});
    builder.cond_br(inner_condition, inner_true, inner_false);

    builder.set_insertion_point(inner_true);
    builder.br(inner_merge);
    builder.set_insertion_point(inner_false);
    builder.br(inner_merge);

    builder.set_insertion_point(inner_merge);
    auto *inner_value = builder.phi(
        Type::of<float>(),
        {{advanced, inner_true}, {second_value, inner_false}});
    builder.br(outer_merge);

    builder.set_insertion_point(outer_false);
    builder.br(outer_merge);

    builder.set_insertion_point(outer_merge);
    auto *next_value = builder.phi(
        Type::of<float>(),
        {{inner_value, inner_merge}, {second_value, outer_false}});
    auto *next_index = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {index, one_u32});
    builder.br(header);

    builder.set_insertion_point(exit);
    builder.return_void();
    index->add_incoming(zero_u32, entry);
    index->add_incoming(next_index, outer_merge);
    value->add_incoming(initial, entry);
    value->add_incoming(next_value, outer_merge);

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    luisa::optional<schedule::ValueId> result_id;
    for (auto &&schedule_value : lowered.function->values()) {
        if (schedule_value.name == "local_region_result") {
            result_id = schedule_value.id;
        }
    }
    if (!result_id) { return luisa::nullopt; }
    for (auto &schedule_block : lowered.function->blocks()) {
        if (schedule_block.name == "exit") {
            schedule_block.terminator =
                schedule::ReturnTerminator{result_id};
        }
    }
    if (!schedule::verify(*lowered.function).succeeded()) {
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

[[nodiscard]] luisa::optional<schedule::Function>
make_local_predicated_terminal_bridge_loop(uint32_t width) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("local_predicated_terminal_bridge_loop");
    auto *entry = kernel->create_body_block();
    auto *header = kernel->create_basic_block();
    auto *body = kernel->create_basic_block();
    auto *sqrt_arm = kernel->create_basic_block();
    auto *miss_arm = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    auto *exit = kernel->create_basic_block();
    entry->set_name("terminal_entry");
    header->set_name("terminal_header");
    body->set_name("terminal_body");
    sqrt_arm->set_name("terminal_sqrt_arm");
    miss_arm->set_name("terminal_miss_arm");
    merge->set_name("terminal_merge");
    exit->set_name("terminal_exit");

    auto *lane = module.create_warp_lane_id();
    auto *zero_u32 = module.create_constant_zero(Type::of<uint32_t>());
    auto *one_u32 = module.create_constant_one(Type::of<uint32_t>());
    uint32_t two_u32_value = 2u;
    auto *two_u32 = module.create_constant(
        Type::of<uint32_t>(), &two_u32_value);
    float zero_f32_value = 0.0f;
    float half_f32_value = 0.5f;
    float one_f32_value = 1.0f;
    float two_f32_value = 2.0f;
    auto *zero_f32 = module.create_constant(
        Type::of<float>(), &zero_f32_value);
    auto *half_f32 = module.create_constant(
        Type::of<float>(), &half_f32_value);
    auto *one_f32 = module.create_constant(
        Type::of<float>(), &one_f32_value);
    auto *two_f32 = module.create_constant(
        Type::of<float>(), &two_f32_value);

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *lane_f32 = builder.cast_(
        Type::of<float>(), xir::CastOp::STATIC_CAST, lane);
    auto *initial = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
        {lane_f32, one_f32});
    builder.br(header);

    builder.set_insertion_point(header);
    auto *index = builder.phi(Type::of<uint32_t>());
    auto *value = builder.phi(Type::of<float>());
    value->set_name("terminal_bridge_result");
    auto *parity = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {lane, one_u32});
    auto *bound = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {parity, two_u32});
    auto *loop_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {index, bound});
    builder.cond_br(loop_condition, body, exit);

    builder.set_insertion_point(body);
    auto *selector = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, index});
    auto *selector_bit = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {selector, one_u32});
    auto *take_sqrt = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_NOT_EQUAL,
        {selector_bit, zero_u32});
    builder.cond_br(take_sqrt, sqrt_arm, miss_arm);

    builder.set_insertion_point(sqrt_arm);
    auto *square = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_MUL,
        {value, value});
    auto *discriminant = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
        {square, one_f32});
    auto *root = builder.call(
        Type::of<float>(), xir::ArithmeticOp::SQRT,
        {discriminant});
    auto *scaled = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_MUL,
        {root, half_f32});
    builder.br(merge);

    builder.set_insertion_point(miss_arm);
    builder.br(merge);

    builder.set_insertion_point(merge);
    auto *next_value = static_cast<xir::Value *>(builder.phi(
        Type::of<float>(),
        {{scaled, sqrt_arm}, {value, miss_arm}}));
    for (auto i = 0u; i < 20u; i++) {
        next_value = builder.call(
            Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
            {next_value, lane_f32});
        next_value = builder.call(
            Type::of<float>(), xir::ArithmeticOp::BINARY_MUL,
            {next_value, half_f32});
    }
    auto *next_index = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {index, one_u32});
    builder.br(header);

    builder.set_insertion_point(exit);
    auto *positive = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_GREATER,
        {value, zero_f32});
    auto *result = builder.call(
        Type::of<float>(), xir::ArithmeticOp::SELECT,
        {value, two_f32, positive});
    result->set_name("terminal_bridge_return");
    builder.return_void();
    index->add_incoming(zero_u32, entry);
    index->add_incoming(next_index, merge);
    value->add_incoming(initial, entry);
    value->add_incoming(next_value, merge);

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    luisa::optional<schedule::ValueId> result_id;
    for (auto &&schedule_value : lowered.function->values()) {
        if (schedule_value.name == "terminal_bridge_return") {
            result_id = schedule_value.id;
        }
    }
    if (!result_id) { return luisa::nullopt; }
    for (auto &schedule_block : lowered.function->blocks()) {
        if (schedule_block.name == "terminal_exit") {
            schedule_block.terminator =
                schedule::ReturnTerminator{result_id};
        }
    }
    if (!schedule::verify(*lowered.function).succeeded()) {
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

[[nodiscard]] luisa::optional<schedule::Function>
make_two_sided_local_predicated_loop(uint32_t width) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("two_sided_local_predicated_loop");
    auto *entry = kernel->create_body_block();
    auto *header = kernel->create_basic_block();
    auto *body = kernel->create_basic_block();
    auto *true_arm = kernel->create_basic_block();
    auto *false_arm = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    auto *exit = kernel->create_basic_block();
    entry->set_name("two_sided_entry");
    header->set_name("two_sided_header");
    body->set_name("two_sided_body");
    true_arm->set_name("two_sided_true");
    false_arm->set_name("two_sided_false");
    merge->set_name("two_sided_merge");
    exit->set_name("two_sided_exit");

    auto *lane = module.create_warp_lane_id();
    auto *zero_u32 = module.create_constant_zero(Type::of<uint32_t>());
    auto *one_u32 = module.create_constant_one(Type::of<uint32_t>());
    uint32_t two_u32_value = 2u;
    auto *two_u32 = module.create_constant(
        Type::of<uint32_t>(), &two_u32_value);
    float zero_f32_value = 0.0f;
    float half_f32_value = 0.5f;
    float one_f32_value = 1.0f;
    float nan_f32_value = luisa::bit_cast<float>(0x7fc01234u);
    auto *zero_f32 = module.create_constant(
        Type::of<float>(), &zero_f32_value);
    auto *half_f32 = module.create_constant(
        Type::of<float>(), &half_f32_value);
    auto *one_f32 = module.create_constant(
        Type::of<float>(), &one_f32_value);
    auto *nan_f32 = module.create_constant(
        Type::of<float>(), &nan_f32_value);

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *lane_f32 = builder.cast_(
        Type::of<float>(), xir::CastOp::STATIC_CAST, lane);
    auto *initial = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
        {lane_f32, one_f32});
    builder.br(header);

    builder.set_insertion_point(header);
    auto *index = builder.phi(Type::of<uint32_t>());
    auto *value = builder.phi(Type::of<float>());
    auto *parity = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {lane, one_u32});
    auto *bound = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {parity, two_u32});
    auto *loop_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {index, bound});
    builder.cond_br(loop_condition, body, exit);

    builder.set_insertion_point(body);
    auto *selector = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, index});
    auto *selector_bit = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {selector, one_u32});
    auto *take_true = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_NOT_EQUAL,
        {selector_bit, zero_u32});
    auto *true_cast_source = builder.call(
        Type::of<float>(), xir::ArithmeticOp::SELECT,
        {nan_f32, value, take_true});
    builder.cond_br(take_true, true_arm, false_arm);

    builder.set_insertion_point(true_arm);
    auto *integer_value = builder.cast_(
        Type::of<uint32_t>(), xir::CastOp::STATIC_CAST,
        true_cast_source);
    auto *rounded_value = builder.cast_(
        Type::of<float>(), xir::CastOp::STATIC_CAST,
        integer_value);
    auto *true_offset = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
        {rounded_value, one_f32});
    auto *true_value = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_MUL,
        {true_offset, half_f32});
    builder.br(merge);

    builder.set_insertion_point(false_arm);
    auto *negative = builder.call(
        Type::of<float>(), xir::ArithmeticOp::UNARY_MINUS,
        {value});
    auto *square = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_MUL,
        {negative, negative});
    auto *false_offset = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
        {square, one_f32});
    auto *false_value = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_MUL,
        {false_offset, half_f32});
    builder.br(merge);

    builder.set_insertion_point(merge);
    auto *selected_value = builder.phi(
        Type::of<float>(),
        {{true_value, true_arm}, {false_value, false_arm}});
    auto *next_value = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
        {selected_value, half_f32});
    auto *next_index = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {index, one_u32});
    builder.br(header);

    builder.set_insertion_point(exit);
    auto *positive = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_GREATER,
        {value, zero_f32});
    auto *result = builder.call(
        Type::of<float>(), xir::ArithmeticOp::SELECT,
        {one_f32, value, positive});
    result->set_name("two_sided_return");
    builder.return_void();
    index->add_incoming(zero_u32, entry);
    index->add_incoming(next_index, merge);
    value->add_incoming(initial, entry);
    value->add_incoming(next_value, merge);

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    luisa::optional<schedule::ValueId> result_id;
    for (auto &&schedule_value : lowered.function->values()) {
        if (schedule_value.name == "two_sided_return") {
            result_id = schedule_value.id;
        }
    }
    if (!result_id) { return luisa::nullopt; }
    for (auto &schedule_block : lowered.function->blocks()) {
        if (schedule_block.name == "two_sided_exit") {
            schedule_block.terminator =
                schedule::ReturnTerminator{result_id};
        }
    }
    if (!schedule::verify(*lowered.function).succeeded()) {
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

[[nodiscard]] luisa::optional<schedule::Function>
make_nested_local_predicated_loop(
    uint32_t width, bool tiny_inner = false,
    bool pad_for_production = false) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("nested_local_predicated_loop");
    auto *entry = kernel->create_body_block();
    auto *header = kernel->create_basic_block();
    auto *body = kernel->create_basic_block();
    auto *outer_test = pad_for_production ?
                           kernel->create_basic_block() :
                           body;
    auto *nested = kernel->create_basic_block();
    auto *inner_true = kernel->create_basic_block();
    auto *inner_false = kernel->create_basic_block();
    auto *inner_merge = kernel->create_basic_block();
    auto *outer_false = kernel->create_basic_block();
    auto *outer_merge = kernel->create_basic_block();
    std::vector<xir::BasicBlock *> padding;
    if (pad_for_production) {
        constexpr auto padding_block_count = size_t{17u};
        padding.reserve(padding_block_count);
        for (auto i = size_t{0u}; i < padding_block_count; i++) {
            auto *block = kernel->create_basic_block();
            block->set_name("padding_" + std::to_string(i));
            padding.emplace_back(block);
        }
    }
    auto *exit = kernel->create_basic_block();
    entry->set_name("entry");
    header->set_name("header");
    body->set_name("body");
    if (pad_for_production) {
        outer_test->set_name("outer_test");
    }
    nested->set_name("nested");
    inner_true->set_name("inner_true");
    inner_false->set_name("inner_false");
    inner_merge->set_name("inner_merge");
    outer_false->set_name("outer_false");
    outer_merge->set_name("outer_merge");
    exit->set_name("exit");

    auto *lane = module.create_warp_lane_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    uint32_t two_value = 2u;
    uint32_t three_value = 3u;
    uint32_t eleven_value = 11u;
    auto *two = module.create_constant(
        Type::of<uint32_t>(), &two_value);
    auto *three = module.create_constant(
        Type::of<uint32_t>(), &three_value);
    auto *eleven = module.create_constant(
        Type::of<uint32_t>(), &eleven_value);

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *initial = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, eleven});
    builder.br(header);

    builder.set_insertion_point(header);
    auto *index = builder.phi(Type::of<uint32_t>());
    auto *value = builder.phi(Type::of<uint32_t>());
    value->set_name("nested_local_region_result");
    auto *parity = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {lane, one});
    auto *bound = static_cast<xir::Value *>(two);
    if (!pad_for_production) {
        bound = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
            {parity, two});
    }
    auto *loop_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {index, bound});
    builder.cond_br(loop_condition, body, exit);

    builder.set_insertion_point(body);
    if (pad_for_production) {
        auto *leave_early = builder.call(
            Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
            {index, lane});
        builder.cond_br(leave_early, exit, outer_test);
        builder.set_insertion_point(outer_test);
    }
    auto *outer_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_NOT_EQUAL,
        {parity, zero});
    builder.cond_br(outer_condition, nested, outer_false);

    builder.set_insertion_point(nested);
    auto *advanced = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {value, index});
    auto *inner_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {advanced, lane});
    builder.cond_br(
        inner_condition, inner_true, inner_false);

    builder.set_insertion_point(inner_true);
    builder.br(inner_merge);
    builder.set_insertion_point(inner_false);
    auto *inner_false_value = static_cast<xir::Value *>(three);
    if (tiny_inner) {
        auto *choose_advanced = builder.call(
            Type::of<bool>(), xir::ArithmeticOp::BINARY_GREATER,
            {value, lane});
        inner_false_value = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::SELECT,
            {three, advanced, choose_advanced});
    }
    builder.br(inner_merge);

    builder.set_insertion_point(inner_merge);
    auto *inner_value = builder.phi(
        Type::of<uint32_t>(),
        {{advanced, inner_true}, {inner_false_value, inner_false}});
    builder.br(outer_merge);

    builder.set_insertion_point(outer_false);
    builder.br(outer_merge);

    builder.set_insertion_point(outer_merge);
    auto *next_value = builder.phi(
        Type::of<uint32_t>(),
        {{inner_value, inner_merge}, {value, outer_false}});
    auto *next_index = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {index, one});
    auto *backedge = outer_merge;
    if (padding.empty()) {
        builder.br(header);
    } else {
        builder.br(padding.front());
        for (auto i = size_t{0u}; i < padding.size(); i++) {
            builder.set_insertion_point(padding[i]);
            builder.br(i + 1u == padding.size() ?
                           header :
                           padding[i + 1u]);
        }
        backedge = padding.back();
    }

    builder.set_insertion_point(exit);
    builder.return_void();
    index->add_incoming(zero, entry);
    index->add_incoming(next_index, backedge);
    value->add_incoming(initial, entry);
    value->add_incoming(next_value, backedge);

    auto lowering_options = schedule::XIRToScheduleOptions{
        .logical_warp_width = width};
    if (pad_for_production) {
        lowering_options
            .cohort_uniform_induction_min_loop_block_count = 4u;
    }
    auto lowered = schedule::lower_xir_to_schedule(
        kernel, lowering_options);
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    luisa::optional<schedule::ValueId> result_id;
    for (auto &&schedule_value : lowered.function->values()) {
        if (schedule_value.name ==
            "nested_local_region_result") {
            result_id = schedule_value.id;
        }
    }
    if (!result_id) { return luisa::nullopt; }
    for (auto &schedule_block : lowered.function->blocks()) {
        if (schedule_block.name == "exit") {
            schedule_block.terminator =
                schedule::ReturnTerminator{result_id};
        }
    }
    if (!schedule::verify(*lowered.function).succeeded()) {
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

[[nodiscard]] luisa::optional<schedule::Function>
make_varying_loop_collective(uint32_t width) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("varying_loop_collective");
    auto *entry = kernel->create_body_block();
    auto *header = kernel->create_basic_block();
    auto *body = kernel->create_basic_block();
    auto *exit = kernel->create_basic_block();
    entry->set_name("entry");
    header->set_name("header");
    body->set_name("body");
    exit->set_name("exit");
    auto *lane = module.create_warp_lane_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    builder.br(header);
    builder.set_insertion_point(header);
    auto *index = builder.phi(Type::of<uint32_t>());
    auto *bound = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, one});
    auto *condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {index, bound});
    builder.cond_br(condition, body, exit);
    builder.set_insertion_point(body);
    auto *next = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {index, one});
    builder.br(header);
    builder.set_insertion_point(exit);
    auto *sum = builder.call(
        Type::of<uint32_t>(),
        xir::ThreadGroupOp::WARP_ACTIVE_SUM, {one});
    sum->set_name("loop_exit_sum");
    builder.return_void();
    index->add_incoming(zero, entry);
    index->add_incoming(next, body);

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    luisa::optional<schedule::ValueId> sum_id;
    for (auto &&value : lowered.function->values()) {
        if (value.name == "loop_exit_sum") { sum_id = value.id; }
    }
    // A post-dominator definition that treats the natural back-edge as a
    // virtual exit omits this gate. The first lane leaving the loop would then
    // execute the collective alone and observe one participant.
    auto header_has_exit_gate = false;
    for (auto &block : lowered.function->blocks()) {
        if (block.name == "header") {
            if (auto *split = std::get_if<schedule::SplitTerminator>(
                    &block.terminator)) {
                header_has_exit_gate = split->convergence.has_value();
            }
        } else if (block.name == "exit") {
            block.terminator = schedule::ReturnTerminator{sum_id};
        }
    }
    if (!sum_id || !header_has_exit_gate ||
        !schedule::verify(*lowered.function).succeeded()) {
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

[[nodiscard]] luisa::optional<schedule::Function>
make_multiple_exit_loop_collective(uint32_t width) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    auto *entry = kernel->create_body_block();
    auto *header = kernel->create_basic_block();
    auto *dispatch = kernel->create_basic_block();
    auto *latch = kernel->create_basic_block();
    auto *side_exit = kernel->create_basic_block();
    auto *normal_exit = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    header->set_name("header");
    dispatch->set_name("dispatch");
    side_exit->set_name("side_exit");
    normal_exit->set_name("normal_exit");
    merge->set_name("merge");
    auto *lane = module.create_warp_lane_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    builder.br(header);
    builder.set_insertion_point(header);
    auto *index = builder.phi(Type::of<uint32_t>());
    auto *bound = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, one});
    auto *running = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {index, bound});
    builder.cond_br(running, dispatch, normal_exit);
    builder.set_insertion_point(dispatch);
    auto *parity = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {lane, one});
    auto *take_latch = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
        {parity, zero});
    builder.cond_br(take_latch, latch, side_exit);
    builder.set_insertion_point(latch);
    auto *next = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {index, one});
    builder.br(header);
    builder.set_insertion_point(side_exit);
    builder.br(merge);
    builder.set_insertion_point(normal_exit);
    builder.br(merge);
    builder.set_insertion_point(merge);
    auto *sum = builder.call(
        Type::of<uint32_t>(),
        xir::ThreadGroupOp::WARP_ACTIVE_SUM, {one});
    sum->set_name("multiple_exit_sum");
    builder.return_void();
    index->add_incoming(zero, entry);
    index->add_incoming(next, latch);

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    luisa::optional<schedule::ValueId> sum_id;
    auto gated_splits = 0u;
    for (auto &&value : lowered.function->values()) {
        if (value.name == "multiple_exit_sum") { sum_id = value.id; }
    }
    for (auto &block : lowered.function->blocks()) {
        if (block.name == "header" || block.name == "dispatch") {
            auto *split = std::get_if<schedule::SplitTerminator>(
                &block.terminator);
            if (split != nullptr && split->convergence) {
                ++gated_splits;
            }
        } else if (block.name == "merge") {
            block.terminator = schedule::ReturnTerminator{sum_id};
        }
    }
    if (!sum_id || gated_splits != 2u ||
        !schedule::verify(*lowered.function).succeeded()) {
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

template<size_t BodyBlockCount = 24u>
[[nodiscard]] luisa::optional<schedule::Function>
make_cohort_uniform_loop_collective(
    uint32_t width, bool enable_specialization,
    bool uniform_bound = true) {
    static_assert(BodyBlockCount >= 2u);
    xir::Module module;
    auto *kernel = module.create_kernel();
    auto *entry = kernel->create_body_block();
    auto *header = kernel->create_basic_block();
    std::array<xir::BasicBlock *, BodyBlockCount> body{};
    for (auto &block : body) {
        block = kernel->create_basic_block();
    }
    auto *side_exit = kernel->create_basic_block();
    auto *normal_exit = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    header->set_name("cohort_loop_header");
    merge->set_name("cohort_loop_merge");

    auto *lane = module.create_warp_lane_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    uint32_t eight_value = 8u;
    uint32_t fifteen_value = 15u;
    auto *eight = module.create_constant(
        Type::of<uint32_t>(), &eight_value);
    auto *fifteen = module.create_constant(
        Type::of<uint32_t>(), &fifteen_value);
    xir::Value *bound = lane;
    if (uniform_bound) { bound = eight; }

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    builder.br(header);
    builder.set_insertion_point(header);
    auto *index = builder.phi(Type::of<uint32_t>());
    auto *running = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {index, bound});
    running->set_name("cohort_loop_running");
    builder.cond_br(running, body.front(), normal_exit);

    builder.set_insertion_point(body.front());
    auto *lane_epoch = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {lane, fifteen});
    auto *leave_early = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
        {lane_epoch, index});
    builder.cond_br(leave_early, side_exit, body[1u]);
    for (auto i = 1u; i + 1u < body.size(); i++) {
        builder.set_insertion_point(body[i]);
        builder.br(body[i + 1u]);
    }
    builder.set_insertion_point(body.back());
    auto *next = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {index, one});
    builder.br(header);
    index->add_incoming(zero, entry);
    index->add_incoming(next, body.back());

    builder.set_insertion_point(side_exit);
    builder.br(merge);
    builder.set_insertion_point(normal_exit);
    builder.br(merge);
    builder.set_insertion_point(merge);
    auto *sum = builder.call(
        Type::of<uint32_t>(),
        xir::ThreadGroupOp::WARP_ACTIVE_SUM, {one});
    sum->set_name("cohort_loop_sum");
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel,
        {.logical_warp_width = width,
         .enable_cohort_uniform_induction =
             enable_specialization});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    luisa::optional<schedule::ValueId> sum_id;
    const schedule::Value *condition = nullptr;
    const schedule::SplitTerminator *header_split = nullptr;
    for (auto &&value : lowered.function->values()) {
        if (value.name == "cohort_loop_sum") { sum_id = value.id; }
        if (value.name == "cohort_loop_running") {
            condition = &value;
        }
    }
    for (auto &block : lowered.function->blocks()) {
        if (block.name == "cohort_loop_header") {
            header_split = std::get_if<schedule::SplitTerminator>(
                &block.terminator);
        } else if (block.name == "cohort_loop_merge") {
            block.terminator = schedule::ReturnTerminator{sum_id};
        }
    }
    constexpr auto statically_profitable = BodyBlockCount + 1u >= 25u;
    auto expect_specialization =
        enable_specialization && uniform_bound && statically_profitable;
    if (!sum_id || condition == nullptr ||
        condition->value_class != schedule::ValueClass::varying ||
        header_split == nullptr || !header_split->convergence ||
        header_split->cohort_uniform_condition != expect_specialization ||
        !schedule::verify(*lowered.function).succeeded()) {
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

[[nodiscard]] luisa::optional<schedule::Function>
make_nested_divergence(uint32_t width) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("nested_divergence");
    auto *entry = kernel->create_body_block();
    auto *nested = kernel->create_basic_block();
    auto *outer_right = kernel->create_basic_block();
    auto *inner_left = kernel->create_basic_block();
    auto *inner_right = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    entry->set_name("entry");
    nested->set_name("nested");
    outer_right->set_name("outer_right");
    inner_left->set_name("inner_left");
    inner_right->set_name("inner_right");
    merge->set_name("merge");
    auto *lane = module.create_warp_lane_id();
    uint32_t one_value = 1u;
    uint32_t three_value = 3u;
    auto *one = module.create_constant(
        Type::of<uint32_t>(), &one_value);
    auto *three = module.create_constant(
        Type::of<uint32_t>(), &three_value);
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *outer_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {lane, three});
    builder.cond_br(outer_condition, nested, outer_right);
    builder.set_insertion_point(nested);
    auto *inner_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {lane, one});
    builder.cond_br(inner_condition, inner_left, inner_right);
    builder.set_insertion_point(outer_right);
    builder.br(merge);
    builder.set_insertion_point(inner_left);
    builder.br(merge);
    builder.set_insertion_point(inner_right);
    builder.br(merge);
    builder.set_insertion_point(merge);
    auto *result = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, one});
    result->set_name("result");
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    auto function = std::move(*lowered.function);
    luisa::optional<schedule::ValueId> result_id;
    for (auto &&value : function.values()) {
        if (value.name == "result") { result_id = value.id; }
    }
    if (!result_id) { return luisa::nullopt; }
    for (auto &block : function.blocks()) {
        if (block.name == "merge") {
            block.terminator = schedule::ReturnTerminator{result_id};
        }
    }
    if (!schedule::verify(function).succeeded()) {
        return luisa::nullopt;
    }
    return function;
}

[[nodiscard]] luisa::optional<schedule::Function>
make_large_cfg(uint32_t width, uint32_t block_count) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("large_cfg");
    std::vector<xir::BasicBlock *> blocks;
    blocks.reserve(block_count);
    blocks.emplace_back(kernel->create_body_block());
    for (auto i = uint32_t{1u}; i < block_count; i++) {
        blocks.emplace_back(kernel->create_basic_block());
    }
    auto *lane = module.create_warp_lane_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    xir::XIRBuilder builder;
    for (auto i = uint32_t{0u}; i + 1u < block_count; i++) {
        blocks[i]->set_name("chain_" + std::to_string(i));
        builder.set_insertion_point(blocks[i]);
        builder.br(blocks[i + 1u]);
    }
    blocks.back()->set_name("exit");
    builder.set_insertion_point(blocks.back());
    auto *result = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, zero});
    result->set_name("result");
    builder.return_void();
    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    auto function = std::move(*lowered.function);
    luisa::optional<schedule::ValueId> result_id;
    for (auto &&value : function.values()) {
        if (value.name == "result") { result_id = value.id; }
    }
    if (!result_id) { return luisa::nullopt; }
    function.block(schedule::BlockId{block_count - 1u})->terminator =
        schedule::ReturnTerminator{result_id};
    return function;
}

[[nodiscard]] luisa::optional<schedule::Function>
make_runtime_coherent_branch(uint32_t width) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("runtime_coherent_branch");
    auto *entry = kernel->create_body_block();
    auto *true_block = kernel->create_basic_block();
    auto *false_block = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    entry->set_name("entry");
    true_block->set_name("true_block");
    false_block->set_name("false_block");
    merge->set_name("merge");

    auto *lane = module.create_warp_lane_id();
    auto *dispatch_id = module.create_dispatch_id();
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    uint32_t threshold_value = 2u;
    uint32_t true_addend_value = 10u;
    uint32_t false_addend_value = 20u;
    auto *threshold = module.create_constant(
        Type::of<uint32_t>(), &threshold_value);
    auto *true_addend = module.create_constant(
        Type::of<uint32_t>(), &true_addend_value);
    auto *false_addend = module.create_constant(
        Type::of<uint32_t>(), &false_addend_value);
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *selector = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, one});
    auto *condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {selector, threshold});
    builder.cond_br(condition, true_block, false_block);
    builder.set_insertion_point(true_block);
    auto *true_result = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, true_addend});
    builder.br(merge);
    builder.set_insertion_point(false_block);
    auto *false_result = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, false_addend});
    builder.br(merge);
    builder.set_insertion_point(merge);
    auto *selected = builder.phi(
        Type::of<uint32_t>(),
        {{true_result, true_block}, {false_result, false_block}});
    selected->set_name("runtime_coherent_branch_result");
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    luisa::optional<schedule::ValueId> result_id;
    auto saw_varying_split = false;
    for (auto &&value : lowered.function->values()) {
        if (value.name == "runtime_coherent_branch_result") {
            result_id = value.id;
        }
    }
    for (auto &block : lowered.function->blocks()) {
        if (auto *terminator = std::get_if<schedule::SplitTerminator>(
                &block.terminator)) {
            auto *schedule_condition =
                lowered.function->value(terminator->condition);
            saw_varying_split =
                terminator->convergence.has_value() &&
                schedule_condition != nullptr &&
                schedule_condition->value_class ==
                    schedule::ValueClass::varying;
        }
        if (block.name == "merge") {
            block.terminator = schedule::ReturnTerminator{result_id};
        }
    }
    if (!result_id || !saw_varying_split ||
        !schedule::verify(*lowered.function).succeeded()) {
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

[[nodiscard]] luisa::optional<schedule::Function>
make_coherent_all_on_region(uint32_t width,
                            bool divergent_entry,
                            bool short_region = false) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("coherent_all_on_region");
    auto *entry = kernel->create_body_block();
    auto *true_arm = kernel->create_basic_block();
    auto *false_arm = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    auto *next_test = short_region ?
                          nullptr :
                          kernel->create_basic_block();
    auto *next_true = kernel->create_basic_block();
    auto *next_false = kernel->create_basic_block();
    auto *exit = kernel->create_basic_block();
    entry->set_name("all_on_entry");
    true_arm->set_name("all_on_expensive_arm");
    false_arm->set_name("all_on_cheap_arm");
    merge->set_name("all_on_merge");
    if (next_test != nullptr) {
        next_test->set_name("all_on_next_test");
    }
    next_true->set_name("all_on_next_true");
    next_false->set_name("all_on_next_false");
    exit->set_name("all_on_exit");

    auto *lane = module.create_warp_lane_id();
    auto *dispatch_id = module.create_dispatch_id();
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    auto two_value = uint32_t{2u};
    auto ten_value = uint32_t{10u};
    auto thousand_value = uint32_t{1000u};
    auto two_thousand_value = uint32_t{2000u};
    auto half_value = std::max(1u, width / 2u);
    auto *two = module.create_constant(
        Type::of<uint32_t>(), &two_value);
    auto *ten = module.create_constant(
        Type::of<uint32_t>(), &ten_value);
    auto *thousand = module.create_constant(
        Type::of<uint32_t>(), &thousand_value);
    auto *two_thousand = module.create_constant(
        Type::of<uint32_t>(), &two_thousand_value);
    auto *half = module.create_constant(
        Type::of<uint32_t>(), &half_value);

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *selector = static_cast<xir::Value *>(lane);
    if (!divergent_entry) {
        selector = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
            {dispatch_id, one});
    }
    auto *condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {selector, half});
    builder.cond_br(condition, true_arm, false_arm);

    builder.set_insertion_point(true_arm);
    auto *true_result = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_DIV,
        {lane, two});
    builder.br(merge);

    builder.set_insertion_point(false_arm);
    auto *false_result = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, ten});
    builder.br(merge);

    builder.set_insertion_point(merge);
    auto *selected = builder.phi(
        Type::of<uint32_t>(),
        {{true_result, true_arm}, {false_result, false_arm}});
    auto *advanced = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {selected, one});
    if (next_test != nullptr) {
        builder.br(next_test);
        builder.set_insertion_point(next_test);
    }
    auto *next_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {lane, half});
    builder.cond_br(next_condition, next_true, next_false);

    builder.set_insertion_point(next_true);
    auto *upper = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {advanced, thousand});
    builder.br(exit);

    builder.set_insertion_point(next_false);
    auto *lower = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {advanced, two_thousand});
    builder.br(exit);

    builder.set_insertion_point(exit);
    auto *result = builder.phi(
        Type::of<uint32_t>(),
        {{upper, next_true}, {lower, next_false}});
    result->set_name("all_on_region_result");
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    luisa::optional<schedule::ValueId> result_id;
    for (auto &&value : lowered.function->values()) {
        if (value.name == "all_on_region_result") {
            result_id = value.id;
        }
    }
    for (auto &block : lowered.function->blocks()) {
        if (block.name == "all_on_exit") {
            block.terminator = schedule::ReturnTerminator{result_id};
        }
    }
    if (!result_id ||
        !schedule::verify(*lowered.function).succeeded()) {
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

[[nodiscard]] luisa::optional<schedule::Function>
make_varying_switch(uint32_t width,
                    bool runtime_coherent = false) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name(runtime_coherent ?
                         "runtime_coherent_switch" :
                         "varying_switch");
    auto *entry = kernel->create_body_block();
    auto *case_zero = kernel->create_basic_block();
    auto *case_two = kernel->create_basic_block();
    auto *case_five = kernel->create_basic_block();
    auto *default_case = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    entry->set_name("entry");
    case_zero->set_name("case_zero");
    case_two->set_name("case_two");
    case_five->set_name("case_five");
    default_case->set_name("default_case");
    merge->set_name("merge");
    auto *lane = module.create_warp_lane_id();
    uint32_t ten_value = 10u;
    uint32_t twenty_value = 20u;
    uint32_t thirty_value = 30u;
    uint32_t forty_value = 40u;
    auto *ten = module.create_constant(
        Type::of<uint32_t>(), &ten_value);
    auto *twenty = module.create_constant(
        Type::of<uint32_t>(), &twenty_value);
    auto *thirty = module.create_constant(
        Type::of<uint32_t>(), &thirty_value);
    auto *forty = module.create_constant(
        Type::of<uint32_t>(), &forty_value);

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *selector = static_cast<xir::Value *>(lane);
    if (runtime_coherent) {
        auto *dispatch_id = module.create_dispatch_id();
        auto *one = module.create_constant_one(Type::of<uint32_t>());
        selector = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
            {dispatch_id, one});
    }
    auto *branch = builder.indexed_branch(selector);
    branch->set_default_block(default_case);
    branch->add_case(0u, case_zero);
    branch->add_case(2u, case_two);
    branch->add_case(5u, case_five);
    builder.set_insertion_point(case_zero);
    auto *zero_result = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, ten});
    builder.br(merge);
    builder.set_insertion_point(case_two);
    auto *two_result = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, twenty});
    builder.br(merge);
    builder.set_insertion_point(case_five);
    auto *five_result = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, thirty});
    builder.br(merge);
    builder.set_insertion_point(default_case);
    auto *default_result = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, forty});
    builder.br(merge);
    builder.set_insertion_point(merge);
    auto *selected = builder.phi(
        Type::of<uint32_t>(),
        {{zero_result, case_zero},
         {two_result, case_two},
         {five_result, case_five},
         {default_result, default_case}});
    selected->set_name("varying_switch_result");
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    luisa::optional<schedule::ValueId> result_id;
    auto saw_convergent_switch = false;
    for (auto &&value : lowered.function->values()) {
        if (value.name == "varying_switch_result") {
            result_id = value.id;
            if (value.value_class != schedule::ValueClass::varying) {
                return luisa::nullopt;
            }
        }
    }
    for (auto &block : lowered.function->blocks()) {
        if (auto *terminator = std::get_if<schedule::SwitchTerminator>(
                &block.terminator)) {
            auto *schedule_selector =
                lowered.function->value(terminator->selector);
            saw_convergent_switch =
                terminator->convergence.has_value() &&
                schedule_selector != nullptr &&
                schedule_selector->value_class ==
                    schedule::ValueClass::varying;
        }
        if (block.name == "merge") {
            block.terminator = schedule::ReturnTerminator{result_id};
        }
    }
    if (!result_id || !saw_convergent_switch ||
        !schedule::verify(*lowered.function).succeeded()) {
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

[[nodiscard]] luisa::optional<schedule::Function>
make_switch_loop_with_exits(uint32_t width) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("switch_loop_with_exits");
    auto *entry = kernel->create_body_block();
    auto *header = kernel->create_basic_block();
    auto *dispatch = kernel->create_basic_block();
    auto *continue_zero = kernel->create_basic_block();
    auto *early_return = kernel->create_basic_block();
    auto *break_return = kernel->create_basic_block();
    auto *continue_default = kernel->create_basic_block();
    auto *latch = kernel->create_basic_block();
    auto *normal_return = kernel->create_basic_block();
    entry->set_name("entry");
    header->set_name("header");
    dispatch->set_name("dispatch");
    continue_zero->set_name("continue_zero");
    early_return->set_name("early_return");
    break_return->set_name("break_return");
    continue_default->set_name("continue_default");
    latch->set_name("latch");
    normal_return->set_name("normal_return");
    auto *lane = module.create_warp_lane_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    uint32_t three_value = 3u;
    uint32_t four_value = 4u;
    uint32_t hundred_value = 100u;
    uint32_t two_hundred_value = 200u;
    uint32_t three_hundred_value = 300u;
    auto *three = module.create_constant(
        Type::of<uint32_t>(), &three_value);
    auto *four = module.create_constant(
        Type::of<uint32_t>(), &four_value);
    auto *hundred = module.create_constant(
        Type::of<uint32_t>(), &hundred_value);
    auto *two_hundred = module.create_constant(
        Type::of<uint32_t>(), &two_hundred_value);
    auto *three_hundred = module.create_constant(
        Type::of<uint32_t>(), &three_hundred_value);

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    builder.br(header);
    builder.set_insertion_point(header);
    auto *index = builder.phi(Type::of<uint32_t>());
    index->set_name("switch_loop_index");
    auto *keep_running = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {index, four});
    builder.cond_br(keep_running, dispatch, normal_return);
    builder.set_insertion_point(dispatch);
    auto *lane_and_index = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, index});
    auto *selector = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {lane_and_index, three});
    auto *switch_inst = builder.indexed_branch(selector);
    switch_inst->set_default_block(continue_default);
    switch_inst->add_case(0u, continue_zero);
    switch_inst->add_case(1u, early_return);
    switch_inst->add_case(2u, break_return);
    builder.set_insertion_point(continue_zero);
    builder.br(latch);
    builder.set_insertion_point(continue_default);
    builder.br(latch);
    builder.set_insertion_point(latch);
    auto *next = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {index, one});
    builder.br(header);
    builder.set_insertion_point(early_return);
    auto *early_value = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, hundred});
    early_value->set_name("early_value");
    builder.return_void();
    builder.set_insertion_point(break_return);
    auto *break_value = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, two_hundred});
    break_value->set_name("break_value");
    builder.return_void();
    builder.set_insertion_point(normal_return);
    auto *normal_value = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, three_hundred});
    normal_value->set_name("normal_value");
    builder.return_void();
    index->add_incoming(zero, entry);
    index->add_incoming(next, latch);

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    luisa::optional<schedule::ValueId> early_id;
    luisa::optional<schedule::ValueId> break_id;
    luisa::optional<schedule::ValueId> normal_id;
    for (auto &&value : lowered.function->values()) {
        if (value.name == "early_value") { early_id = value.id; }
        if (value.name == "break_value") { break_id = value.id; }
        if (value.name == "normal_value") { normal_id = value.id; }
    }
    if (!early_id || !break_id || !normal_id ||
        lowered.function->loops().empty()) {
        return luisa::nullopt;
    }
    for (auto &block : lowered.function->blocks()) {
        if (block.name == "early_return") {
            block.terminator = schedule::ReturnTerminator{early_id};
        } else if (block.name == "break_return") {
            block.terminator = schedule::ReturnTerminator{break_id};
        } else if (block.name == "normal_return") {
            block.terminator = schedule::ReturnTerminator{normal_id};
        }
    }
    if (!schedule::verify(*lowered.function).succeeded()) {
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

[[nodiscard]] luisa::optional<schedule::Function>
make_multiple_backedge_loop(uint32_t width) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("multiple_backedge_loop");
    auto *entry = kernel->create_body_block();
    auto *header = kernel->create_basic_block();
    auto *body = kernel->create_basic_block();
    auto *increment_one = kernel->create_basic_block();
    auto *increment_two = kernel->create_basic_block();
    auto *exit = kernel->create_basic_block();
    entry->set_name("entry");
    header->set_name("header");
    body->set_name("body");
    increment_one->set_name("increment_one");
    increment_two->set_name("increment_two");
    exit->set_name("exit");
    auto *lane = module.create_warp_lane_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    uint32_t two_value = 2u;
    auto *two = module.create_constant(
        Type::of<uint32_t>(), &two_value);

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    builder.br(header);
    builder.set_insertion_point(header);
    auto *index = builder.phi(Type::of<uint32_t>());
    index->set_name("multiple_backedge_index");
    auto *bound = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, one});
    auto *keep_running = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {index, bound});
    builder.cond_br(keep_running, body, exit);
    builder.set_insertion_point(body);
    auto *parity = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {lane, one});
    auto *take_one = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
        {parity, zero});
    builder.cond_br(take_one, increment_one, increment_two);
    builder.set_insertion_point(increment_one);
    auto *next_one = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {index, one});
    builder.br(header);
    builder.set_insertion_point(increment_two);
    auto *next_two = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {index, two});
    builder.br(header);
    builder.set_insertion_point(exit);
    builder.return_void();
    index->add_incoming(zero, entry);
    index->add_incoming(next_one, increment_one);
    index->add_incoming(next_two, increment_two);

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    luisa::optional<schedule::ValueId> result_id;
    auto loop_back_count = size_t{0u};
    for (auto &&value : lowered.function->values()) {
        if (value.name == "multiple_backedge_index") {
            result_id = value.id;
        }
    }
    for (auto &block : lowered.function->blocks()) {
        if (auto *branch = std::get_if<schedule::BranchTerminator>(
                &block.terminator);
            branch != nullptr && branch->edge.loop_back) {
            ++loop_back_count;
        }
        if (block.name == "exit") {
            block.terminator = schedule::ReturnTerminator{result_id};
        }
    }
    if (!result_id || lowered.function->loops().size() != 1u ||
        loop_back_count != 2u ||
        !schedule::verify(*lowered.function).succeeded()) {
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

[[nodiscard]] luisa::optional<schedule::Function>
make_non_dominating_convergence(uint32_t width) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("non_dominating_convergence");
    auto *entry = kernel->create_body_block();
    auto *split = kernel->create_basic_block();
    auto *bypass = kernel->create_basic_block();
    auto *shared = kernel->create_basic_block();
    auto *other = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    entry->set_name("entry");
    split->set_name("split");
    bypass->set_name("bypass");
    shared->set_name("shared");
    other->set_name("other");
    merge->set_name("merge");
    auto *lane = module.create_warp_lane_id();
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    uint32_t three_value = 3u;
    uint32_t six_value = 6u;
    auto *three = module.create_constant(
        Type::of<uint32_t>(), &three_value);
    auto *six = module.create_constant(
        Type::of<uint32_t>(), &six_value);

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *enter_split = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {lane, six});
    builder.cond_br(enter_split, split, bypass);
    builder.set_insertion_point(split);
    auto *take_shared = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {lane, three});
    builder.cond_br(take_shared, shared, other);
    builder.set_insertion_point(bypass);
    builder.br(shared);
    builder.set_insertion_point(shared);
    builder.br(merge);
    builder.set_insertion_point(other);
    builder.br(merge);
    builder.set_insertion_point(merge);
    auto *sum = builder.call(
        Type::of<uint32_t>(),
        xir::ThreadGroupOp::WARP_ACTIVE_SUM, {one});
    sum->set_name("non_dominating_sum");
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    luisa::optional<schedule::ValueId> sum_id;
    luisa::optional<schedule::ConvergenceId> inner_convergence;
    for (auto &&value : lowered.function->values()) {
        if (value.name == "non_dominating_sum") { sum_id = value.id; }
    }
    for (auto &block : lowered.function->blocks()) {
        if (block.name == "split") {
            auto *terminator = std::get_if<schedule::SplitTerminator>(
                &block.terminator);
            if (terminator != nullptr) {
                inner_convergence = terminator->convergence;
            }
        }
        if (block.name == "merge") {
            block.terminator = schedule::ReturnTerminator{sum_id};
        }
    }
    if (!sum_id || !inner_convergence) { return luisa::nullopt; }

    // `shared` is intentionally not dominated by `split`, so the old static
    // dominator-subtree annotation does not mention the still-live inner
    // token on shared -> merge. Dynamic target matching must nevertheless
    // rendezvous that cohort before executing the collective at merge.
    auto static_join_is_missing = false;
    for (auto &&block : lowered.function->blocks()) {
        if (block.name != "shared") { continue; }
        auto *branch = std::get_if<schedule::BranchTerminator>(
            &block.terminator);
        if (branch != nullptr) {
            static_join_is_missing = std::find(
                                         branch->edge.joins.begin(),
                                         branch->edge.joins.end(),
                                         *inner_convergence) == branch->edge.joins.end();
        }
    }
    if (!static_join_is_missing ||
        !schedule::verify(*lowered.function).succeeded()) {
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

[[nodiscard]] luisa::optional<schedule::Function>
make_return_convergence_cascade(uint32_t width) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("return_convergence_cascade");
    auto *entry = kernel->create_body_block();
    auto *nested = kernel->create_basic_block();
    auto *inner_live = kernel->create_basic_block();
    auto *early_return = kernel->create_basic_block();
    auto *outer_right = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    entry->set_name("entry");
    nested->set_name("nested");
    inner_live->set_name("inner_live");
    early_return->set_name("early_return");
    outer_right->set_name("outer_right");
    merge->set_name("merge");

    auto *lane = module.create_warp_lane_id();
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    uint32_t two_value = 2u;
    uint32_t four_value = 4u;
    uint32_t hundred_value = 100u;
    auto *two = module.create_constant(
        Type::of<uint32_t>(), &two_value);
    auto *four = module.create_constant(
        Type::of<uint32_t>(), &four_value);
    auto *hundred = module.create_constant(
        Type::of<uint32_t>(), &hundred_value);

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *outer_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {lane, four});
    builder.cond_br(outer_condition, nested, outer_right);
    builder.set_insertion_point(nested);
    auto *inner_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {lane, two});
    builder.cond_br(inner_condition, inner_live, early_return);
    builder.set_insertion_point(inner_live);
    builder.br(merge);
    builder.set_insertion_point(early_return);
    auto *early_value = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lane, hundred});
    early_value->set_name("early_value");
    builder.br(merge);
    builder.set_insertion_point(outer_right);
    builder.br(merge);
    builder.set_insertion_point(merge);
    auto *sum = builder.call(
        Type::of<uint32_t>(),
        xir::ThreadGroupOp::WARP_ACTIVE_SUM, {one});
    sum->set_name("return_cascade_sum");
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    luisa::optional<schedule::ValueId> early_id;
    luisa::optional<schedule::ValueId> sum_id;
    luisa::optional<schedule::ConvergenceId> outer_convergence;
    luisa::optional<schedule::ConvergenceId> inner_convergence;
    for (auto &&value : lowered.function->values()) {
        if (value.name == "early_value") { early_id = value.id; }
        if (value.name == "return_cascade_sum") { sum_id = value.id; }
    }
    for (auto &block : lowered.function->blocks()) {
        if (block.name == "entry") {
            if (auto *split = std::get_if<schedule::SplitTerminator>(
                    &block.terminator)) {
                outer_convergence = split->convergence;
            }
        } else if (block.name == "nested") {
            if (auto *split = std::get_if<schedule::SplitTerminator>(
                    &block.terminator)) {
                inner_convergence = split->convergence;
            }
        } else if (block.name == "early_return") {
            block.terminator = schedule::ReturnTerminator{early_id};
        } else if (block.name == "merge") {
            block.terminator = schedule::ReturnTerminator{sum_id};
        }
    }
    if (!early_id || !sum_id || !outer_convergence ||
        !inner_convergence) {
        return luisa::nullopt;
    }
    auto *outer = lowered.function->convergence(*outer_convergence);
    auto *inner = lowered.function->convergence(*inner_convergence);
    if (outer == nullptr || inner == nullptr ||
        outer->target != inner->target ||
        inner->parent != outer_convergence ||
        !schedule::verify(*lowered.function).succeeded()) {
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

template<size_t Width>
[[nodiscard]] bool run_codegen() {
    auto schedule_function = make_divergent_collective(Width);
    CHECK(schedule_function.has_value());
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto module = luisa::make_unique<::llvm::Module>(
        "simd-schedule-codegen", *context);
    auto name = std::string{"schedule_divergent_w"} +
                std::to_string(Width);
    auto codegen = lower_schedule_to_llvm(
        *module, *schedule_function, Width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    CHECK(codegen.argument_buffer_size == 0u);
    CHECK(codegen.direct_divergent_child_count == 0u);
    CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));

    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    module->print(stream, nullptr);
    stream.flush();
    auto lane_type = std::string{"<"} + std::to_string(Width) +
                     " x i32>";
    CHECK(ir.find(lane_type) != std::string::npos);
    CHECK(ir.find("llvm.vector.reduce.add.v" +
                  std::to_string(Width) + "i32") != std::string::npos);
    CHECK(ir.find("llvm.masked.store.v" +
                  std::to_string(Width) + "i32") != std::string::npos);
    CHECK(ir.find("llvm.x86.") == std::string::npos);
    CHECK(ir.find("llvm.aarch64.") == std::string::npos);
    CHECK(ir.find("llvm.arm.neon.") == std::string::npos);
    if constexpr (Width == 1u) {
        CHECK(ir.find("scheduler.loop") == std::string::npos);
        CHECK(ir.find("lane.convergence.token") == std::string::npos);
        CHECK(ir.find("frame.expected") == std::string::npos);
    } else {
        CHECK(ir.find("scheduler.loop") != std::string::npos);
        CHECK(ir.find("lane.pc") == std::string::npos);
        CHECK(ir.find("loop.epoch") == std::string::npos);
        CHECK(ir.find("lane.convergence.token") == std::string::npos);
        CHECK(ir.find("current.token") != std::string::npos);
        CHECK(ir.find("ready.mask") != std::string::npos);
        CHECK(ir.find("ready.token") != std::string::npos);
        CHECK(ir.find("frame.active = alloca i" +
                      std::to_string(Width)) != std::string::npos);
        CHECK(ir.find("frame.active = alloca <") == std::string::npos);
    }

    LLVMJIT jit;
    if (!jit.succeeded()) {
        std::cerr << jit.error() << '\n';
        return false;
    }
    if (!jit.add_module(std::move(module), std::move(context))) {
        std::cerr << jit.error() << '\n';
        return false;
    }
    using Entry = void(
        const void *, uint32_t *, const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(jit.lookup(name));
    if (entry == nullptr) { std::cerr << jit.error() << '\n'; }
    CHECK(entry != nullptr);

    auto expected_sum = [](uint32_t active_lanes) noexcept {
        return active_lanes <= 2u ? active_lanes * 2u :
                                    active_lanes + 2u;
    };
    for (auto active_lanes :
         {static_cast<uint32_t>(Width),
          static_cast<uint32_t>(Width - 1u), uint32_t{0u}}) {
        std::array<uint32_t, Width> output{};
        output.fill(0xdeadbeefu);
        auto config = launch_1d(active_lanes, Width);
        entry(nullptr, output.data(), &config, active_lanes);
        auto sum = expected_sum(active_lanes);
        for (auto lane = uint32_t{0u}; lane < Width; lane++) {
            CHECK(output[lane] ==
                  (lane < active_lanes ? sum : 0xdeadbeefu));
        }
    }
    return true;
}

template<size_t Width>
[[nodiscard]] bool run_varying_shape_changing_bitcast_codegen_width() {
    auto schedule_function =
        make_varying_shape_changing_bitcast(Width);
    CHECK(schedule_function.has_value());
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto module = luisa::make_unique<::llvm::Module>(
        "simd-varying-shape-changing-bitcast", *context);
    auto name = std::string{"fallback_varying_shape_changing_bitcast_w"} +
                std::to_string(Width);
    auto codegen = lower_schedule_to_llvm(
        *module, *schedule_function, Width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));

    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(module), std::move(context)));
    using Entry = void(
        const void *, uint64_t *,
        const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(entry != nullptr);
    for (auto active_lanes :
         {static_cast<uint32_t>(Width),
          static_cast<uint32_t>(Width - 1u), uint32_t{0u}}) {
        std::array<uint64_t, Width> output{};
        output.fill(0xdeadbeefcafebabeull);
        auto config = launch_1d(active_lanes, Width);
        entry(nullptr, output.data(), &config, active_lanes);
        for (auto lane = uint32_t{0u}; lane < Width; lane++) {
            auto lane_f32 = static_cast<float>(lane);
            auto expected_value = lane % 2u == 0u ?
                                      make_float2(
                                          lane_f32 + 0.25f,
                                          lane_f32 + 100.5f) :
                                      make_float2(
                                          0.25f - lane_f32,
                                          100.5f - lane_f32);
            auto expected = lane < active_lanes ?
                                luisa::bit_cast<uint64_t>(expected_value) :
                                0xdeadbeefcafebabeull;
            CHECK(output[lane] == expected);
        }
    }
    return true;
}

[[nodiscard]] bool run_varying_shape_changing_bitcast_codegen() {
    return run_varying_shape_changing_bitcast_codegen_width<1u>() &&
           run_varying_shape_changing_bitcast_codegen_width<2u>() &&
           run_varying_shape_changing_bitcast_codegen_width<4u>() &&
           run_varying_shape_changing_bitcast_codegen_width<8u>() &&
           run_varying_shape_changing_bitcast_codegen_width<16u>();
}

[[nodiscard]] bool run_direct_divergent_child_codegen() {
    for (auto width : {2u, 4u, 8u, 16u}) {
        auto schedule_function = make_divergent_collective(width);
        CHECK(schedule_function.has_value());
        std::string candidate_ir;
        std::string oracle_ir;
        for (auto disable_direct_child : {false, true}) {
            ScopedEnvironmentVariable force{
                "LUISA_SIMD_FORCE_DIRECT_DIVERGENT_CHILD",
                disable_direct_child ? nullptr : "1"};
            ScopedEnvironmentVariable disable{
                "LUISA_SIMD_DISABLE_DIRECT_DIVERGENT_CHILD",
                disable_direct_child ? "1" : nullptr};
            auto context = luisa::make_unique<::llvm::LLVMContext>();
            auto module = luisa::make_unique<::llvm::Module>(
                "simd-direct-divergent-child", *context);
            auto name =
                std::string{"fallback_direct_divergent_child_w"} +
                std::to_string(width);
            auto codegen = lower_schedule_to_llvm(
                *module, *schedule_function, width, name);
            if (!codegen.succeeded()) {
                std::cerr << codegen.error << '\n';
                return false;
            }
            auto expected_count =
                width >= 4u && !disable_direct_child ? 1u : 0u;
            CHECK(codegen.direct_divergent_child_count == expected_count);
            CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));
            auto &ir = disable_direct_child ? oracle_ir : candidate_ir;
            ::llvm::raw_string_ostream stream{ir};
            module->print(stream, nullptr);
            stream.flush();
            LLVMJIT jit;
            CHECK(jit.succeeded());
            CHECK(jit.add_module(
                std::move(module), std::move(context)));
            using Entry = void(
                const void *, uint32_t *,
                const FallbackPacketLaunchConfig *, uint32_t);
            auto function = reinterpret_cast<Entry *>(jit.lookup(name));
            CHECK(function != nullptr);
            for (auto active_lanes = uint32_t{0u};
                 active_lanes <= width; active_lanes++) {
                std::vector<uint32_t> output(width, 0xdeadbeefu);
                auto config = launch_1d(active_lanes, width);
                function(
                    nullptr, output.data(),
                    &config, active_lanes);
                auto expected_sum = active_lanes <= 2u ?
                                        active_lanes * 2u :
                                        active_lanes + 2u;
                for (auto lane = uint32_t{0u}; lane < width; lane++) {
                    auto expected = lane < active_lanes ?
                                        expected_sum :
                                        0xdeadbeefu;
                    CHECK(output[lane] == expected);
                }
            }
        }
        if (width == 2u) {
            CHECK(candidate_ir == oracle_ir);
        } else {
            CHECK(candidate_ir != oracle_ir);
        }
    }
    return true;
}

[[nodiscard]] bool run_static_block_size_codegen() {
    static constexpr auto width = 8u;
    auto schedule_function = make_divergent_collective(width);
    CHECK(schedule_function.has_value());
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto module = luisa::make_unique<::llvm::Module>(
        "simd-static-block-size", *context);
    auto codegen = lower_schedule_to_llvm(
        *module, *schedule_function, width,
        "schedule_static_block_size", false, {32u, 2u, 1u});
    CHECK(codegen.succeeded());
    CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));

    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    module->print(stream, nullptr);
    stream.flush();
    CHECK(ir.find("thread.id.x") != std::string::npos);
    CHECK(ir.find("thread.id.yz") != std::string::npos);
    CHECK(ir.find("thread.id.y") != std::string::npos);
    CHECK(ir.find("thread.id.z") != std::string::npos);
    CHECK(ir.find(" urem ") == std::string::npos);
    CHECK(ir.find(" udiv ") == std::string::npos);

    auto invalid_context = luisa::make_unique<::llvm::LLVMContext>();
    auto invalid_module = luisa::make_unique<::llvm::Module>(
        "simd-invalid-static-block-size", *invalid_context);
    auto invalid = lower_schedule_to_llvm(
        *invalid_module, *schedule_function, width,
        "schedule_invalid_static_block_size", false,
        {48u, 2u, 1u});
    CHECK(!invalid.succeeded());
    CHECK(invalid.error.find("powers of two") != std::string::npos);
    return true;
}

template<size_t Width>
[[nodiscard]] bool run_loop_codegen() {
    auto schedule_function = make_varying_loop(Width);
    CHECK(schedule_function.has_value());
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto module = luisa::make_unique<::llvm::Module>(
        "simd-loop-codegen", *context);
    auto name = std::string{"schedule_loop_w"} +
                std::to_string(Width);
    auto codegen = lower_schedule_to_llvm(
        *module, *schedule_function, Width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));
    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(module), std::move(context)));
    using Entry = void(
        const void *, uint32_t *, const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(entry != nullptr);
    std::array<uint32_t, Width> output{};
    output.fill(0xdeadbeefu);
    auto config = launch_1d(Width, Width);
    entry(nullptr, output.data(), &config, Width);
    for (auto lane = uint32_t{0u}; lane < Width; lane++) {
        CHECK(output[lane] == lane + 1u);
    }
    return true;
}

[[nodiscard]] bool run_local_predicated_region_codegen() {
    for (auto width : {2u, 4u, 8u, 16u}) {
        auto schedule_function =
            make_local_predicated_sqrt_loop(width);
        CHECK(schedule_function.has_value());
        auto run_variant = [&](bool disable_regions,
                               bool disable_chaining,
                               bool disable_nested_tail,
                               bool disable_terminal_bridge,
                               std::array<float, 16u> &output,
                               LLVMScheduleCodegenResult &result) {
            auto context = luisa::make_unique<::llvm::LLVMContext>();
            auto module = luisa::make_unique<::llvm::Module>(
                disable_regions ?
                    "simd-local-region-oracle" :
                disable_chaining ?
                    "simd-local-region-chain-oracle" :
                disable_nested_tail ?
                    "simd-local-region-tail-oracle" :
                    "simd-local-region",
                *context);
            auto name = std::string{
                            disable_regions ?
                                "schedule_local_region_oracle_w" :
                            disable_chaining ?
                                "schedule_local_region_chain_oracle_w" :
                            disable_nested_tail ?
                                "schedule_local_region_tail_oracle_w" :
                                "schedule_local_region_w"} +
                        std::to_string(width);
            {
                ScopedEnvironmentVariable policy{
                    "LUISA_SIMD_DISABLE_LOCAL_PREDICATED_REGIONS",
                    disable_regions ? "1" : nullptr};
                ScopedEnvironmentVariable chain_policy{
                    "LUISA_SIMD_DISABLE_LOCAL_PREDICATED_CHAINING",
                    disable_chaining ? "1" : nullptr};
                ScopedEnvironmentVariable nested_tail_policy{
                    "LUISA_SIMD_DISABLE_CHAINED_NESTED_TAIL",
                    disable_nested_tail ? "1" : nullptr};
                ScopedEnvironmentVariable terminal_bridge_policy{
                    "LUISA_SIMD_DISABLE_LOCAL_PREDICATED_TERMINAL_BRIDGE",
                    disable_terminal_bridge ? "1" : nullptr};
                result = lower_schedule_to_llvm(
                    *module, *schedule_function, width, name);
            }
            if (!result.succeeded() ||
                ::llvm::verifyModule(*module, &::llvm::errs())) {
                return false;
            }
            LLVMJIT jit;
            if (!jit.succeeded() ||
                !jit.add_module(
                    std::move(module), std::move(context))) {
                return false;
            }
            using Entry = void(
                const void *, float *,
                const FallbackPacketLaunchConfig *, uint32_t);
            auto entry = reinterpret_cast<Entry *>(jit.lookup(name));
            if (entry == nullptr) { return false; }
            output.fill(luisa::bit_cast<float>(0x7fc01234u));
            auto active_lanes = width - 1u;
            auto config = launch_1d(active_lanes, 16u);
            entry(nullptr, output.data(), &config, active_lanes);
            return true;
        };

        std::array<float, 16u> candidate_output{};
        std::array<float, 16u> tail_oracle_output{};
        std::array<float, 16u> chain_oracle_output{};
        std::array<float, 16u> terminal_oracle_output{};
        std::array<float, 16u> oracle_output{};
        LLVMScheduleCodegenResult candidate;
        LLVMScheduleCodegenResult tail_oracle;
        LLVMScheduleCodegenResult chain_oracle;
        LLVMScheduleCodegenResult terminal_oracle;
        LLVMScheduleCodegenResult oracle;
        CHECK(run_variant(
            false, false, false, false, candidate_output, candidate));
        CHECK(run_variant(
            false, false, true, false, tail_oracle_output, tail_oracle));
        CHECK(run_variant(
            false, true, false, true,
            chain_oracle_output, chain_oracle));
        CHECK(run_variant(
            false, false, false, true,
            terminal_oracle_output, terminal_oracle));
        CHECK(run_variant(
            true, false, false, false, oracle_output, oracle));
        CHECK(candidate.local_predicated_diamond_count == 3u);
        CHECK(candidate.local_predicated_assignment_diamond_count == 1u);
        CHECK(candidate.local_predicated_block_count >= 6u);
        CHECK(candidate.local_predicated_instruction_count == 8u);
        CHECK(candidate.nested_predicated_region_count == 1u);
        CHECK(candidate.nested_predicated_instruction_count == 2u);
        CHECK(candidate.chained_predicated_region_count ==
              (width >= 4u ? 1u : 0u));
        CHECK(candidate.chained_predicated_transition_count ==
              ((width == 4u || width == 8u) ? 2u : width >= 4u ? 1u :
                                                                 0u));
        CHECK(candidate.chained_predicated_nested_tail_count ==
              ((width == 4u || width == 8u) ? 1u : 0u));
        CHECK(candidate.chained_predicated_terminal_block_count == 0u ||
              width >= 8u);
        CHECK(candidate.chained_predicated_terminal_instruction_count == 0u ||
              width >= 8u);
        if (width >= 4u) {
            CHECK(candidate.chained_predicated_block_count >= 5u);
        } else {
            CHECK(candidate.chained_predicated_block_count == 0u);
        }
        CHECK(tail_oracle.local_predicated_diamond_count == 3u);
        CHECK(tail_oracle.nested_predicated_region_count == 1u);
        CHECK(tail_oracle.chained_predicated_region_count ==
              (width >= 4u ? 1u : 0u));
        CHECK(tail_oracle.chained_predicated_transition_count ==
              (width >= 4u ? 1u : 0u));
        CHECK(tail_oracle.chained_predicated_nested_tail_count == 0u);
        CHECK(chain_oracle.local_predicated_diamond_count == 3u);
        CHECK(chain_oracle.local_predicated_assignment_diamond_count == 1u);
        CHECK(chain_oracle.local_predicated_instruction_count == 8u);
        CHECK(chain_oracle.nested_predicated_region_count == 1u);
        CHECK(chain_oracle.chained_predicated_region_count == 0u);
        CHECK(chain_oracle.chained_predicated_transition_count == 0u);
        CHECK(chain_oracle.chained_predicated_block_count == 0u);
        CHECK(chain_oracle.chained_predicated_terminal_block_count == 0u);
        CHECK(chain_oracle.chained_predicated_terminal_instruction_count == 0u);
        CHECK(terminal_oracle.local_predicated_diamond_count == 3u);
        CHECK(terminal_oracle.chained_predicated_terminal_block_count == 0u);
        CHECK(terminal_oracle.chained_predicated_terminal_instruction_count ==
              0u);
        CHECK(oracle.local_predicated_diamond_count == 0u);
        CHECK(oracle.local_predicated_assignment_diamond_count == 0u);
        CHECK(oracle.local_predicated_block_count == 0u);
        CHECK(oracle.local_predicated_instruction_count == 0u);
        CHECK(oracle.nested_predicated_region_count == 0u);
        CHECK(oracle.chained_predicated_nested_tail_count == 0u);
        for (auto lane = size_t{0u}; lane < candidate_output.size(); lane++) {
            CHECK(luisa::bit_cast<uint32_t>(candidate_output[lane]) ==
                  luisa::bit_cast<uint32_t>(oracle_output[lane]));
            CHECK(luisa::bit_cast<uint32_t>(candidate_output[lane]) ==
                  luisa::bit_cast<uint32_t>(chain_oracle_output[lane]));
            CHECK(luisa::bit_cast<uint32_t>(candidate_output[lane]) ==
                  luisa::bit_cast<uint32_t>(tail_oracle_output[lane]));
            CHECK(luisa::bit_cast<uint32_t>(candidate_output[lane]) ==
                  luisa::bit_cast<uint32_t>(terminal_oracle_output[lane]));
        }
    }
    return true;
}

[[nodiscard]] bool run_local_predicated_terminal_bridge_codegen() {
    for (auto width : {2u, 4u, 8u, 16u}) {
        auto schedule_function =
            make_local_predicated_terminal_bridge_loop(width);
        CHECK(schedule_function.has_value());
        auto run_variant = [&](bool disable_terminal_bridge,
                               std::array<float, 16u> &output,
                               LLVMScheduleCodegenResult &result) {
            auto context = luisa::make_unique<::llvm::LLVMContext>();
            auto module = luisa::make_unique<::llvm::Module>(
                disable_terminal_bridge ?
                    "simd-local-terminal-bridge-oracle" :
                    "simd-local-terminal-bridge",
                *context);
            auto name = std::string{
                            disable_terminal_bridge ?
                                "schedule_local_terminal_bridge_oracle_w" :
                                "schedule_local_terminal_bridge_w"} +
                        std::to_string(width);
            {
                ScopedEnvironmentVariable force{
                    "LUISA_SIMD_FORCE_LOCAL_PREDICATED_TERMINAL_BRIDGE",
                    width == 2u ? "1" : nullptr};
                ScopedEnvironmentVariable disable{
                    "LUISA_SIMD_DISABLE_LOCAL_PREDICATED_TERMINAL_BRIDGE",
                    disable_terminal_bridge ? "1" : nullptr};
                result = lower_schedule_to_llvm(
                    *module, *schedule_function, width, name);
            }
            if (!result.succeeded() ||
                ::llvm::verifyModule(*module, &::llvm::errs())) {
                return false;
            }
            LLVMJIT jit;
            if (!jit.succeeded()) { return false; }
            auto assembly = jit.emit_assembly_copy(*module);
            if (assembly.empty() ||
                assembly.find("sqrtf") != std::string::npos ||
                !jit.add_module(std::move(module), std::move(context))) {
                return false;
            }
            using Entry = void(
                const void *, float *,
                const FallbackPacketLaunchConfig *, uint32_t);
            auto entry = reinterpret_cast<Entry *>(jit.lookup(name));
            if (entry == nullptr) { return false; }
            output.fill(luisa::bit_cast<float>(0x7fc01234u));
            auto active_lanes = width - 1u;
            auto config = launch_1d(active_lanes, 16u);
            entry(nullptr, output.data(), &config, active_lanes);
            return true;
        };

        std::array<float, 16u> candidate_output{};
        std::array<float, 16u> oracle_output{};
        LLVMScheduleCodegenResult candidate;
        LLVMScheduleCodegenResult oracle;
        CHECK(run_variant(false, candidate_output, candidate));
        CHECK(run_variant(true, oracle_output, oracle));
        CHECK(candidate.local_predicated_diamond_count == 1u);
        CHECK(candidate.chained_predicated_region_count == 1u);
        CHECK(candidate.chained_predicated_transition_count == 0u);
        CHECK(candidate.chained_predicated_terminal_block_count == 1u);
        CHECK(candidate.chained_predicated_terminal_instruction_count >= 40u);
        CHECK(oracle.local_predicated_diamond_count == 1u);
        CHECK(oracle.chained_predicated_region_count == 0u);
        CHECK(oracle.chained_predicated_terminal_block_count == 0u);
        CHECK(oracle.chained_predicated_terminal_instruction_count == 0u);
        for (auto lane = size_t{0u}; lane < candidate_output.size(); lane++) {
            CHECK(luisa::bit_cast<uint32_t>(candidate_output[lane]) ==
                  luisa::bit_cast<uint32_t>(oracle_output[lane]));
        }
    }
    return true;
}

[[nodiscard]] bool run_two_sided_local_predicated_codegen() {
    for (auto width : {2u, 4u, 8u, 16u}) {
        auto schedule_function =
            make_two_sided_local_predicated_loop(width);
        CHECK(schedule_function.has_value());
        auto run_variant = [&](bool disable,
                               std::array<float, 16u> &output,
                               LLVMScheduleCodegenResult &result) {
            auto context = luisa::make_unique<::llvm::LLVMContext>();
            auto module = luisa::make_unique<::llvm::Module>(
                disable ? "simd-two-sided-local-oracle" :
                          "simd-two-sided-local",
                *context);
            auto name = std::string{
                            disable ?
                                "schedule_two_sided_local_oracle_w" :
                                "schedule_two_sided_local_w"} +
                        std::to_string(width);
            {
                ScopedEnvironmentVariable force{
                    "LUISA_SIMD_FORCE_TWO_SIDED_LOCAL_PREDICATION",
                    width == 16u ? "1" : nullptr};
                ScopedEnvironmentVariable policy{
                    "LUISA_SIMD_DISABLE_TWO_SIDED_LOCAL_PREDICATION",
                    disable ? "1" : nullptr};
                result = lower_schedule_to_llvm(
                    *module, *schedule_function, width, name);
            }
            if (!result.succeeded() ||
                ::llvm::verifyModule(*module, &::llvm::errs())) {
                return false;
            }
            LLVMJIT jit;
            if (!jit.succeeded() ||
                !jit.add_module(std::move(module), std::move(context))) {
                return false;
            }
            using Entry = void(
                const void *, float *,
                const FallbackPacketLaunchConfig *, uint32_t);
            auto entry = reinterpret_cast<Entry *>(jit.lookup(name));
            if (entry == nullptr) { return false; }
            output.fill(luisa::bit_cast<float>(0x7fc01234u));
            auto active_lanes = width - 1u;
            auto config = launch_1d(active_lanes, 16u);
            entry(nullptr, output.data(), &config, active_lanes);
            return true;
        };

        std::array<float, 16u> candidate_output{};
        std::array<float, 16u> oracle_output{};
        LLVMScheduleCodegenResult candidate;
        LLVMScheduleCodegenResult oracle;
        CHECK(run_variant(false, candidate_output, candidate));
        CHECK(run_variant(true, oracle_output, oracle));
        CHECK(candidate.local_predicated_diamond_count == 1u);
        CHECK(candidate.local_predicated_two_sided_diamond_count == 1u);
        CHECK(candidate.local_predicated_assignment_diamond_count == 0u);
        CHECK(candidate.local_predicated_block_count == 2u);
        CHECK(candidate.local_predicated_instruction_count == 8u);
        CHECK(candidate.chained_predicated_region_count ==
              (width >= 8u ? 1u : 0u));
        CHECK(candidate.chained_predicated_terminal_block_count ==
              (width >= 8u ? 1u : 0u));
        CHECK(candidate.chained_predicated_terminal_instruction_count ==
              (width >= 8u ? 2u : 0u));
        CHECK(oracle.local_predicated_diamond_count == 0u);
        CHECK(oracle.local_predicated_two_sided_diamond_count == 0u);
        CHECK(oracle.chained_predicated_region_count == 0u);
        auto active_lanes = static_cast<size_t>(width - 1u);
        for (auto lane = size_t{0u}; lane < candidate_output.size(); lane++) {
            if (luisa::bit_cast<uint32_t>(candidate_output[lane]) !=
                luisa::bit_cast<uint32_t>(oracle_output[lane])) {
                std::cerr << "two-sided local mismatch: width=" << width
                          << ", lane=" << lane
                          << ", candidate=0x" << std::hex
                          << luisa::bit_cast<uint32_t>(candidate_output[lane])
                          << ", oracle=0x"
                          << luisa::bit_cast<uint32_t>(oracle_output[lane])
                          << std::dec << '\n';
            }
            CHECK(luisa::bit_cast<uint32_t>(candidate_output[lane]) ==
                  luisa::bit_cast<uint32_t>(oracle_output[lane]));
            if (lane >= active_lanes) {
                CHECK(luisa::bit_cast<uint32_t>(candidate_output[lane]) ==
                      0x7fc01234u);
            }
        }
    }
    return true;
}

[[nodiscard]] bool run_nested_local_predicated_region_codegen() {
    for (auto width : {2u, 4u, 8u, 16u}) {
        auto schedule_function =
            make_nested_local_predicated_loop(width);
        CHECK(schedule_function.has_value());
        auto run_variant = [&](bool disable,
                               std::array<uint32_t, 16u> &output,
                               LLVMScheduleCodegenResult &result) {
            auto context = luisa::make_unique<::llvm::LLVMContext>();
            auto module = luisa::make_unique<::llvm::Module>(
                disable ? "simd-nested-local-region-oracle" :
                          "simd-nested-local-region",
                *context);
            auto name = std::string{
                            disable ?
                                "schedule_nested_local_region_oracle_w" :
                                "schedule_nested_local_region_w"} +
                        std::to_string(width);
            {
                ScopedEnvironmentVariable policy{
                    "LUISA_SIMD_DISABLE_LOCAL_PREDICATED_REGIONS",
                    disable ? "1" : nullptr};
                result = lower_schedule_to_llvm(
                    *module, *schedule_function, width, name);
            }
            if (!result.succeeded() ||
                ::llvm::verifyModule(*module, &::llvm::errs())) {
                return false;
            }
            LLVMJIT jit;
            if (!jit.succeeded() ||
                !jit.add_module(
                    std::move(module), std::move(context))) {
                return false;
            }
            using Entry = void(
                const void *, uint32_t *,
                const FallbackPacketLaunchConfig *, uint32_t);
            auto entry = reinterpret_cast<Entry *>(jit.lookup(name));
            if (entry == nullptr) { return false; }
            output.fill(0xdeadbeefu);
            auto active_lanes = width - 1u;
            auto config = launch_1d(active_lanes, 16u);
            entry(nullptr, output.data(), &config, active_lanes);
            return true;
        };

        std::array<uint32_t, 16u> candidate_output{};
        std::array<uint32_t, 16u> oracle_output{};
        LLVMScheduleCodegenResult candidate;
        LLVMScheduleCodegenResult oracle;
        CHECK(run_variant(false, candidate_output, candidate));
        CHECK(run_variant(true, oracle_output, oracle));
        CHECK(candidate.local_predicated_diamond_count == 1u);
        CHECK(candidate.local_predicated_assignment_diamond_count == 1u);
        CHECK(candidate.local_predicated_instruction_count == 0u);
        CHECK(candidate.nested_predicated_region_count == 1u);
        CHECK(candidate.nested_predicated_block_count >= 5u);
        CHECK(candidate.nested_predicated_instruction_count == 2u);
        CHECK(candidate.chained_predicated_region_count == 0u);
        CHECK(candidate.chained_predicated_transition_count == 0u);
        CHECK(oracle.local_predicated_diamond_count == 0u);
        CHECK(oracle.local_predicated_assignment_diamond_count == 0u);
        CHECK(oracle.local_predicated_instruction_count == 0u);
        CHECK(oracle.nested_predicated_region_count == 0u);
        CHECK(oracle.nested_predicated_block_count == 0u);
        CHECK(oracle.nested_predicated_instruction_count == 0u);
        CHECK(candidate_output == oracle_output);
    }
    return true;
}

[[nodiscard]] bool run_w16_structured_tiny_nested_loop_codegen() {
    static constexpr auto width = 16u;
    static constexpr auto active_lanes = 13u;
    auto schedule_function = make_nested_local_predicated_loop(
        width, true, true);
    CHECK(schedule_function.has_value());
    CHECK(schedule_function->loops().size() == 1u);
    CHECK(schedule_function->loops().front().blocks.size() >= 25u);

    auto run_variant = [&](bool disable_structured,
                           std::array<uint32_t, width> &output,
                           LLVMScheduleCodegenResult &result) {
        auto context = luisa::make_unique<::llvm::LLVMContext>();
        auto module = luisa::make_unique<::llvm::Module>(
            disable_structured ?
                "simd-structured-tiny-nested-oracle" :
                "simd-structured-tiny-nested",
            *context);
        auto name = std::string{
            disable_structured ?
                "schedule_structured_tiny_nested_oracle_w16" :
                "schedule_structured_tiny_nested_w16"};
        {
            ScopedEnvironmentVariable disable{
                "LUISA_SIMD_DISABLE_STRUCTURED_EARLY_EXIT_LOOP",
                disable_structured ? "1" : nullptr};
            result = lower_schedule_to_llvm(
                *module, *schedule_function, width, name);
        }
        if (!result.succeeded() ||
            ::llvm::verifyModule(*module, &::llvm::errs())) {
            return false;
        }
        LLVMJIT jit;
        if (!jit.succeeded() ||
            !jit.add_module(std::move(module), std::move(context))) {
            return false;
        }
        using Entry = void(
            const void *, uint32_t *,
            const FallbackPacketLaunchConfig *, uint32_t);
        auto entry = reinterpret_cast<Entry *>(jit.lookup(name));
        if (entry == nullptr) { return false; }
        output.fill(0xdeadbeefu);
        auto config = launch_1d(active_lanes, width);
        entry(nullptr, output.data(), &config, active_lanes);
        return true;
    };

    std::array<uint32_t, width> candidate_output{};
    std::array<uint32_t, width> oracle_output{};
    LLVMScheduleCodegenResult candidate;
    LLVMScheduleCodegenResult oracle;
    CHECK(run_variant(false, candidate_output, candidate));
    CHECK(run_variant(true, oracle_output, oracle));
    CHECK(candidate.structured_early_exit_loop_count == 1u);
    CHECK(candidate.structured_early_exit_loop_block_count >= 25u);
    CHECK(candidate.local_predicated_diamond_count == 1u);
    CHECK(candidate.local_predicated_instruction_count == 2u);
    CHECK(candidate.nested_predicated_region_count == 1u);
    CHECK(candidate.nested_predicated_instruction_count == 4u);
    CHECK(oracle.structured_early_exit_loop_count == 0u);
    CHECK(oracle.nested_predicated_region_count == 0u);
    CHECK(candidate_output == oracle_output);
    for (auto lane = uint32_t{0u}; lane < width; lane++) {
        auto expected = lane < active_lanes ?
                            lane + 11u +
                                static_cast<uint32_t>(
                                    (lane & 1u) != 0u && lane != 1u) :
                            0xdeadbeefu;
        CHECK(candidate_output[lane] == expected);
    }
    return true;
}

[[nodiscard]] bool run_loop_collective_codegen(
    luisa::optional<schedule::Function> schedule_function,
    std::string name) {
    static constexpr auto width = 8u;
    CHECK(schedule_function.has_value());
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto module = luisa::make_unique<::llvm::Module>(name, *context);
    auto codegen = lower_schedule_to_llvm(
        *module, *schedule_function, width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));
    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(module), std::move(context)));
    using Entry = void(
        const void *, uint32_t *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(function != nullptr);
    for (auto active_lanes : {uint32_t{5u}, uint32_t{8u}}) {
        std::array<uint32_t, width> output{};
        output.fill(0xdeadbeefu);
        auto config = launch_1d(active_lanes, width);
        function(nullptr, output.data(), &config, active_lanes);
        for (auto lane = uint32_t{0u}; lane < width; lane++) {
            CHECK(output[lane] ==
                  (lane < active_lanes ? active_lanes : 0xdeadbeefu));
        }
    }
    return true;
}

[[nodiscard]] bool run_varying_loop_collective_codegen() {
    return run_loop_collective_codegen(
        make_varying_loop_collective(8u),
        "fallback_varying_loop_collective");
}

[[nodiscard]] bool run_multiple_exit_loop_collective_codegen() {
    return run_loop_collective_codegen(
        make_multiple_exit_loop_collective(8u),
        "fallback_multiple_exit_loop_collective");
}

[[nodiscard]] bool run_cohort_uniform_loop_collective_codegen() {
    CHECK(make_cohort_uniform_loop_collective<23u>(8u, true).has_value());
    CHECK(make_cohort_uniform_loop_collective(8u, true, false).has_value());
    for (auto width : {1u, 2u, 4u, 8u, 16u}) {
        auto run_variant = [&](bool enable_specialization,
                               std::array<uint32_t, 16u> &output,
                               LLVMScheduleCodegenResult &result) {
            auto schedule_function =
                make_cohort_uniform_loop_collective(
                    width, enable_specialization);
            if (!schedule_function) { return false; }
            auto context = luisa::make_unique<::llvm::LLVMContext>();
            auto name = std::string{
                            enable_specialization ?
                                "fallback_cohort_loop_w" :
                                "fallback_cohort_loop_oracle_w"} +
                        std::to_string(width);
            auto module = luisa::make_unique<::llvm::Module>(
                name, *context);
            result = lower_schedule_to_llvm(
                *module, *schedule_function, width, name);
            if (!result.succeeded() ||
                ::llvm::verifyModule(*module, &::llvm::errs())) {
                return false;
            }
            std::string ir;
            ::llvm::raw_string_ostream stream{ir};
            module->print(stream, nullptr);
            stream.flush();
            auto emitted_specialization =
                ir.find("cohort.uniform.true") != std::string::npos;
            if (emitted_specialization !=
                (enable_specialization && width != 1u)) {
                return false;
            }
            LLVMJIT jit;
            if (!jit.succeeded() ||
                !jit.add_module(
                    std::move(module), std::move(context))) {
                return false;
            }
            using Entry = void(
                const void *, uint32_t *,
                const FallbackPacketLaunchConfig *, uint32_t);
            auto entry = reinterpret_cast<Entry *>(jit.lookup(name));
            if (entry == nullptr) { return false; }
            output.fill(0xdeadbeefu);
            auto active_lanes = width == 1u ? 1u : width - 1u;
            auto config = launch_1d(active_lanes, 16u);
            entry(nullptr, output.data(), &config, active_lanes);
            return true;
        };

        std::array<uint32_t, 16u> candidate_output{};
        std::array<uint32_t, 16u> oracle_output{};
        LLVMScheduleCodegenResult candidate;
        LLVMScheduleCodegenResult oracle;
        CHECK(run_variant(true, candidate_output, candidate));
        CHECK(run_variant(false, oracle_output, oracle));
        CHECK(candidate.cohort_uniform_loop_branch_count ==
              (width == 1u ? 0u : 1u));
        CHECK(oracle.cohort_uniform_loop_branch_count == 0u);
        CHECK(candidate_output == oracle_output);
        auto active_lanes = width == 1u ? 1u : width - 1u;
        for (auto lane = 0u; lane < candidate_output.size(); lane++) {
            CHECK(candidate_output[lane] ==
                  (lane < active_lanes ? active_lanes : 0xdeadbeefu));
        }
    }
    return true;
}

template<size_t Width>
[[nodiscard]] bool run_control_fixture(
    luisa::optional<schedule::Function> schedule_function,
    std::string name, uint32_t increment) {
    CHECK(schedule_function.has_value());
    std::vector<uint8_t> convergence_targets(
        schedule_function->blocks().size(), uint8_t{0u});
    for (auto &&point : schedule_function->convergence_points()) {
        convergence_targets[point.target.value] = 1u;
    }
    auto convergence_target_count = static_cast<size_t>(std::count(
        convergence_targets.begin(), convergence_targets.end(),
        uint8_t{1u}));
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto module = luisa::make_unique<::llvm::Module>(name, *context);
    auto codegen = lower_schedule_to_llvm(
        *module, *schedule_function, Width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));
    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    module->print(stream, nullptr);
    stream.flush();
    CHECK(ir.find("lane.convergence.token") == std::string::npos);
    if (codegen.direct_control_flow) {
        CHECK(ir.find("ready.token") == std::string::npos);
        CHECK(convergence_target_count == 0u);
        CHECK(count_occurrences(ir, "\nconvergence.cascade") == 0u);
    } else {
        CHECK(ir.find("ready.token") != std::string::npos);
        CHECK(count_occurrences(ir, "\nconvergence.cascade") ==
              2u * convergence_target_count);
        if constexpr (Width >= 4u) {
            CHECK(ir.find(
                      "@convergence.targets = private unnamed_addr "
                      "constant") != std::string::npos);
            CHECK(ir.find(
                      "convergence.dynamic.target = load i32") !=
                  std::string::npos);
        } else {
            CHECK(ir.find("@convergence.targets =") ==
                  std::string::npos);
            CHECK(ir.find(
                      "convergence.dynamic.target = extractelement") !=
                  std::string::npos);
        }
    }
    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(module), std::move(context)));
    using Entry = void(
        const void *, uint32_t *, const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(entry != nullptr);
    std::array<uint32_t, Width> output{};
    output.fill(0xdeadbeefu);
    auto config = launch_1d(Width, Width);
    entry(nullptr, output.data(), &config, Width);
    for (auto lane = uint32_t{0u}; lane < Width; lane++) {
        CHECK(output[lane] == lane + increment);
    }
    return true;
}

[[nodiscard]] bool run_nested_codegen() {
    return run_control_fixture<8u>(
        make_nested_divergence(8u), "schedule_nested_w8", 1u);
}

[[nodiscard]] bool run_nested_w2_codegen() {
    return run_control_fixture<2u>(
        make_nested_divergence(2u), "schedule_nested_w2", 1u);
}

[[nodiscard]] bool run_large_cfg_codegen() {
    return run_control_fixture<4u>(
        make_large_cfg(4u, 96u), "schedule_large_cfg_w4", 0u);
}

[[nodiscard]] bool run_jit_optimization_policy() {
    CHECK(!LLVMJIT::selects_size_bounded_pipeline(65535u, 1048575u));
    CHECK(LLVMJIT::selects_size_bounded_pipeline(65536u, 1u));
    CHECK(LLVMJIT::selects_size_bounded_pipeline(1u, 1048576u));
    return true;
}

[[nodiscard]] bool run_state_residency_codegen() {
    static constexpr auto width = 8u;
    auto schedule_function = make_cold_state_pressure(width);
    CHECK(schedule_function.has_value());
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto module = luisa::make_unique<::llvm::Module>(
        "schedule-state-residency", *context);
    auto name = std::string{"schedule_state_residency_w8"};
    auto codegen = lower_schedule_to_llvm(
        *module, *schedule_function, width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));
    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    module->print(stream, nullptr);
    stream.flush();
    CHECK(ir.find("load volatile") == std::string::npos);
    CHECK(ir.find("store volatile") == std::string::npos);
    CHECK(ir.find("cold_0.spill") != std::string::npos);
    {
        ScopedEnvironmentVariable pin{"LUISA_SIMD_VOLATILE_STATE_PIN", "1"};
        auto pin_ctx = luisa::make_unique<::llvm::LLVMContext>();
        auto pin_mod = luisa::make_unique<::llvm::Module>(
            "schedule-state-residency-pinned", *pin_ctx);
        auto pin_cg = lower_schedule_to_llvm(
            *pin_mod, *schedule_function, width, name);
        CHECK(pin_cg.succeeded());
        std::string pin_ir;
        ::llvm::raw_string_ostream pin_stream{pin_ir};
        pin_mod->print(pin_stream, nullptr);
        pin_stream.flush();
        CHECK(pin_ir.find("load volatile") != std::string::npos);
        CHECK(pin_ir.find("store volatile") != std::string::npos);
    }

    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(module), std::move(context)));
    using Entry = void(
        const void *, uint32_t *, const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(entry != nullptr);
    for (auto active_lanes : {uint32_t{5u}, uint32_t{8u}}) {
        std::array<uint32_t, width> output{};
        output.fill(0xdeadbeefu);
        auto config = launch_1d(active_lanes, width);
        entry(nullptr, output.data(), &config, active_lanes);
        for (auto lane = uint32_t{0u}; lane < width; lane++) {
            auto expected = lane % 2u == 0u ?
                                4u * lane + 10u :
                                4u * lane + 26u;
            CHECK(output[lane] ==
                  (lane < active_lanes ? expected : 0xdeadbeefu));
        }
    }
    return true;
}

template<size_t Width>
[[nodiscard]] bool run_state_phi_coalescing_width() {
    auto schedule_function = make_state_phi_coalescing(Width);
    CHECK(schedule_function.has_value());
    struct RunResult {
        size_t state_slots{0u};
        size_t coalesced_slots{0u};
        bool direct_control_flow{false};
        std::string assembly{};
        std::array<std::array<uint32_t, Width>, Width + 1u> outputs{};
    };
    auto run = [&](bool disable) -> luisa::optional<RunResult> {
        ScopedEnvironmentVariable setting{
            "LUISA_SIMD_DISABLE_STATE_PHI_COALESCING",
            disable ? "1" : "0"};
        auto context = luisa::make_unique<::llvm::LLVMContext>();
        auto module = luisa::make_unique<::llvm::Module>(
            "state-phi-coalescing", *context);
        auto name = std::string{"state_phi_coalescing_w"} +
                    std::to_string(Width);
        auto codegen = lower_schedule_to_llvm(
            *module, *schedule_function, Width, name);
        if (!codegen.succeeded() ||
            ::llvm::verifyModule(*module, &::llvm::errs())) {
            if (!codegen.error.empty()) {
                std::cerr << codegen.error << '\n';
            }
            return luisa::nullopt;
        }
        LLVMJIT jit;
        if (!jit.succeeded()) { return luisa::nullopt; }
        auto assembly = jit.emit_assembly_copy(*module);
        if (assembly.empty() ||
            !jit.add_module(std::move(module), std::move(context))) {
            return luisa::nullopt;
        }
        using Entry = void(
            const void *, uint32_t *,
            const FallbackPacketLaunchConfig *, uint32_t);
        auto *entry = reinterpret_cast<Entry *>(jit.lookup(name));
        if (entry == nullptr) { return luisa::nullopt; }
        RunResult result{
            .state_slots = codegen.state_slot_count,
            .coalesced_slots = codegen.coalesced_state_slot_count,
            .direct_control_flow = codegen.direct_control_flow,
            .assembly = std::move(assembly),
        };
        for (auto active_lanes = uint32_t{0u};
             active_lanes <= Width; active_lanes++) {
            auto &output = result.outputs[active_lanes];
            output.fill(0xdeadbeefu);
            auto config = launch_1d(active_lanes, Width);
            entry(nullptr, output.data(), &config, active_lanes);
        }
        return result;
    };

    auto candidate = run(false);
    auto oracle = run(true);
    CHECK(candidate.has_value());
    CHECK(oracle.has_value());
    CHECK(candidate->state_slots == oracle->state_slots);
    CHECK(oracle->coalesced_slots == 0u);
    if constexpr (Width == 1u) {
        CHECK(candidate->direct_control_flow);
        CHECK(candidate->coalesced_slots == 0u);
        CHECK(candidate->assembly == oracle->assembly);
    } else {
        CHECK(!candidate->direct_control_flow);
        CHECK(candidate->coalesced_slots != 0u);
        CHECK(candidate->assembly != oracle->assembly);
    }
    CHECK(candidate->outputs == oracle->outputs);
    for (auto active_lanes = uint32_t{0u};
         active_lanes <= Width; active_lanes++) {
        for (auto lane = uint32_t{0u}; lane < Width; lane++) {
            auto initial = lane + 10u;
            auto even = lane % 2u == 0u;
            auto low_pair = (lane & 2u) == 0u;
            auto first_state = initial + (even ? 100u : 200u);
            auto second_state = first_state +
                                (low_pair ? 1000u : 0u);
            auto first_left = initial + (even ? 10u : 100u);
            auto first_right = initial + (even ? 200u : 1000u);
            auto expected = second_state * 1000u +
                            (low_pair ? first_left : first_right);
            CHECK(candidate->outputs[active_lanes][lane] ==
                  (lane < active_lanes ? expected : 0xdeadbeefu));
        }
    }
    return true;
}

[[nodiscard]] bool run_state_phi_coalescing_codegen() {
    return run_state_phi_coalescing_width<1u>() &&
           run_state_phi_coalescing_width<2u>() &&
           run_state_phi_coalescing_width<4u>() &&
           run_state_phi_coalescing_width<8u>() &&
           run_state_phi_coalescing_width<16u>();
}

template<size_t Width>
[[nodiscard]] bool run_general_state_coloring_width() {
    auto schedule_function =
        make_general_state_coloring_pressure(Width);
    CHECK(schedule_function.has_value());
    enum class Mode : uint8_t { production,
                                forced,
                                disabled };
    struct RunResult {
        size_t state_slots{0u};
        size_t coalesced_slots{0u};
        size_t general_colored_slots{0u};
        bool direct_control_flow{false};
        std::string assembly{};
        std::array<std::array<uint32_t, Width>, Width + 1u> outputs{};
    };
    auto run = [&](Mode mode) -> luisa::optional<RunResult> {
        ScopedEnvironmentVariable master{
            "LUISA_SIMD_DISABLE_STATE_PHI_COALESCING", "0"};
        ScopedEnvironmentVariable force{
            "LUISA_SIMD_FORCE_GENERAL_STATE_COLORING",
            mode == Mode::forced ? "1" : "0"};
        ScopedEnvironmentVariable disable{
            "LUISA_SIMD_DISABLE_GENERAL_STATE_COLORING",
            mode == Mode::disabled ? "1" : "0"};
        auto context = luisa::make_unique<::llvm::LLVMContext>();
        auto module = luisa::make_unique<::llvm::Module>(
            "general-state-coloring", *context);
        auto name = std::string{"general_state_coloring_w"} +
                    std::to_string(Width);
        auto codegen = lower_schedule_to_llvm(
            *module, *schedule_function, Width, name);
        if (!codegen.succeeded() ||
            ::llvm::verifyModule(*module, &::llvm::errs())) {
            if (!codegen.error.empty()) {
                std::cerr << codegen.error << '\n';
            }
            return luisa::nullopt;
        }
        LLVMJIT jit;
        if (!jit.succeeded()) { return luisa::nullopt; }
        auto assembly = jit.emit_assembly_copy(*module);
        if (assembly.empty() ||
            !jit.add_module(std::move(module), std::move(context))) {
            return luisa::nullopt;
        }
        using Entry = void(
            const void *, uint32_t *,
            const FallbackPacketLaunchConfig *, uint32_t);
        auto *entry = reinterpret_cast<Entry *>(jit.lookup(name));
        if (entry == nullptr) { return luisa::nullopt; }
        RunResult result{
            .state_slots = codegen.state_slot_count,
            .coalesced_slots = codegen.coalesced_state_slot_count,
            .general_colored_slots =
                codegen.general_colored_state_slot_count,
            .direct_control_flow = codegen.direct_control_flow,
            .assembly = std::move(assembly),
        };
        for (auto active_lanes = uint32_t{0u};
             active_lanes <= Width; active_lanes++) {
            auto &output = result.outputs[active_lanes];
            output.fill(0xdeadbeefu);
            auto config = launch_1d(active_lanes, Width);
            entry(nullptr, output.data(), &config, active_lanes);
        }
        return result;
    };

    auto production = run(Mode::production);
    auto forced = run(Mode::forced);
    auto oracle = run(Mode::disabled);
    CHECK(production.has_value());
    CHECK(forced.has_value());
    CHECK(oracle.has_value());
    CHECK(production->state_slots == forced->state_slots);
    CHECK(production->state_slots == oracle->state_slots);
    CHECK(oracle->general_colored_slots == 0u);
    CHECK(production->outputs == oracle->outputs);
    CHECK(forced->outputs == oracle->outputs);
    if constexpr (Width == 1u) {
        CHECK(production->direct_control_flow);
        CHECK(forced->general_colored_slots == 0u);
        CHECK(production->assembly == oracle->assembly);
        CHECK(forced->assembly == oracle->assembly);
    } else {
        CHECK(!production->direct_control_flow);
        CHECK(production->state_slots >= 32u);
        CHECK(forced->general_colored_slots != 0u);
        CHECK(forced->coalesced_slots ==
              oracle->coalesced_slots +
                  forced->general_colored_slots);
        CHECK(forced->assembly != oracle->assembly);
        if constexpr (Width == 16u) {
            CHECK(production->general_colored_slots != 0u);
            CHECK(production->coalesced_slots ==
                  forced->coalesced_slots);
            CHECK(production->assembly == forced->assembly);
        } else {
            CHECK(production->general_colored_slots == 0u);
            CHECK(production->coalesced_slots ==
                  oracle->coalesced_slots);
            CHECK(production->assembly == oracle->assembly);
        }
    }
    for (auto active_lanes = uint32_t{0u};
         active_lanes <= Width; active_lanes++) {
        for (auto lane = uint32_t{0u}; lane < Width; lane++) {
            auto expected = 16u * lane +
                            ((lane & 2u) == 0u ? 3336u : 4936u);
            CHECK(production->outputs[active_lanes][lane] ==
                  (lane < active_lanes ? expected : 0xdeadbeefu));
        }
    }
    return true;
}

[[nodiscard]] bool run_single_general_state_coloring_candidate() {
    static constexpr auto width = size_t{16u};
    auto schedule_function =
        make_single_general_state_coloring_candidate(width);
    CHECK(schedule_function.has_value());
    enum class Mode : uint8_t { production,
                                forced,
                                disabled };
    struct RunResult {
        size_t state_slots{0u};
        size_t coalesced_slots{0u};
        size_t general_colored_slots{0u};
        std::string assembly{};
        std::array<std::array<uint32_t, width>, width + 1u> outputs{};
    };
    auto run = [&](Mode mode) -> luisa::optional<RunResult> {
        ScopedEnvironmentVariable master{
            "LUISA_SIMD_DISABLE_STATE_PHI_COALESCING", "0"};
        ScopedEnvironmentVariable force{
            "LUISA_SIMD_FORCE_GENERAL_STATE_COLORING",
            mode == Mode::forced ? "1" : "0"};
        ScopedEnvironmentVariable disable{
            "LUISA_SIMD_DISABLE_GENERAL_STATE_COLORING",
            mode == Mode::disabled ? "1" : "0"};
        auto context = luisa::make_unique<::llvm::LLVMContext>();
        auto module = luisa::make_unique<::llvm::Module>(
            "single-general-state-coloring", *context);
        auto name = std::string{"single_general_state_coloring"};
        auto codegen = lower_schedule_to_llvm(
            *module, *schedule_function, width, name);
        if (!codegen.succeeded() ||
            ::llvm::verifyModule(*module, &::llvm::errs())) {
            if (!codegen.error.empty()) {
                std::cerr << codegen.error << '\n';
            }
            return luisa::nullopt;
        }
        LLVMJIT jit;
        if (!jit.succeeded()) { return luisa::nullopt; }
        auto assembly = jit.emit_assembly_copy(*module);
        if (assembly.empty() ||
            !jit.add_module(std::move(module), std::move(context))) {
            return luisa::nullopt;
        }
        using Entry = void(
            const void *, uint32_t *,
            const FallbackPacketLaunchConfig *, uint32_t);
        auto *entry = reinterpret_cast<Entry *>(jit.lookup(name));
        if (entry == nullptr) { return luisa::nullopt; }
        RunResult result{
            .state_slots = codegen.state_slot_count,
            .coalesced_slots = codegen.coalesced_state_slot_count,
            .general_colored_slots =
                codegen.general_colored_state_slot_count,
            .assembly = std::move(assembly),
        };
        for (auto active_lanes = uint32_t{0u};
             active_lanes <= width; active_lanes++) {
            auto &output = result.outputs[active_lanes];
            output.fill(0xdeadbeefu);
            auto config = launch_1d(active_lanes, width);
            entry(nullptr, output.data(), &config, active_lanes);
        }
        return result;
    };

    auto production = run(Mode::production);
    auto forced = run(Mode::forced);
    auto oracle = run(Mode::disabled);
    CHECK(production.has_value());
    CHECK(forced.has_value());
    CHECK(oracle.has_value());
    CHECK(production->state_slots >= 32u);
    CHECK(production->state_slots == forced->state_slots);
    CHECK(production->state_slots == oracle->state_slots);
    CHECK(forced->general_colored_slots == 1u);
    CHECK(production->general_colored_slots == 0u);
    CHECK(oracle->general_colored_slots == 0u);
    CHECK(production->coalesced_slots == oracle->coalesced_slots);
    CHECK(forced->coalesced_slots == oracle->coalesced_slots + 1u);
    CHECK(production->assembly == oracle->assembly);
    CHECK(production->outputs == forced->outputs);
    CHECK(production->outputs == oracle->outputs);
    for (auto active_lanes = uint32_t{0u};
         active_lanes <= width; active_lanes++) {
        for (auto lane = uint32_t{0u}; lane < width; lane++) {
            auto expected = 31u * lane +
                            ((lane & 2u) == 0u ? 3596u : 6696u);
            CHECK(production->outputs[active_lanes][lane] ==
                  (lane < active_lanes ? expected : 0xdeadbeefu));
        }
    }
    return true;
}

[[nodiscard]] bool run_general_state_coloring_codegen() {
    return run_general_state_coloring_width<1u>() &&
           run_general_state_coloring_width<2u>() &&
           run_general_state_coloring_width<4u>() &&
           run_general_state_coloring_width<8u>() &&
           run_general_state_coloring_width<16u>() &&
           run_single_general_state_coloring_candidate();
}

[[nodiscard]] bool run_uniform_value_codegen() {
    static constexpr auto width = 8u;
    static constexpr auto left_addend = uint32_t{0x13579bdfu};
    static constexpr auto right_addend = uint32_t{0x2468ace0u};
    xir::Module xir_module;
    auto *kernel = xir_module.create_kernel();
    kernel->set_name("uniform_values");
    auto *condition = kernel->create_value_argument(Type::of<bool>());
    auto *bias = kernel->create_value_argument(Type::of<uint32_t>());
    auto *entry = kernel->create_body_block();
    auto *left = kernel->create_basic_block();
    auto *right = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    entry->set_name("entry");
    left->set_name("left");
    right->set_name("right");
    merge->set_name("merge");
    auto *left_constant = xir_module.create_constant(
        Type::of<uint32_t>(), &left_addend);
    auto *right_constant = xir_module.create_constant(
        Type::of<uint32_t>(), &right_addend);

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    builder.cond_br(condition, left, right);
    builder.set_insertion_point(left);
    auto *left_value = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {bias, left_constant});
    left_value->set_name("left_uniform_add");
    builder.br(merge);
    builder.set_insertion_point(right);
    auto *right_value = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {bias, right_constant});
    right_value->set_name("right_uniform_add");
    builder.br(merge);
    builder.set_insertion_point(merge);
    auto *selected = builder.phi(
        Type::of<uint32_t>(),
        {{left_value, left}, {right_value, right}});
    selected->set_name("selected_uniform_phi");
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return false;
    }
    luisa::optional<schedule::ValueId> selected_id;
    for (auto &&value : lowered.function->values()) {
        if (value.origin == schedule::ValueOrigin::parameter) {
            CHECK(value.value_class == schedule::ValueClass::warp_uniform);
        }
        if (value.name == "left_uniform_add" ||
            value.name == "right_uniform_add") {
            CHECK(value.value_class == schedule::ValueClass::warp_uniform);
        }
        if (value.name == "selected_uniform_phi") {
            CHECK(value.value_class == schedule::ValueClass::warp_uniform);
            selected_id = value.id;
        }
    }
    CHECK(selected_id.has_value());
    for (auto &block : lowered.function->blocks()) {
        if (block.name == "merge") {
            block.terminator = schedule::ReturnTerminator{selected_id};
        }
    }

    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto module = luisa::make_unique<::llvm::Module>(
        "simd-uniform-values", *context);
    auto name = std::string{"fallback_uniform_values"};
    auto codegen = lower_schedule_to_llvm(
        *module, *lowered.function, width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    CHECK(codegen.argument_buffer_size == 32u);
    CHECK(codegen.direct_control_flow);
    CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));

    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    module->print(stream, nullptr);
    stream.flush();
    CHECK(ir.find("selected_uniform_phi.slot = alloca i32") !=
          std::string::npos);
    auto check_scalar_add = [&](uint32_t addend) noexcept {
        auto literal = std::to_string(addend);
        auto position = ir.find(literal);
        while (position != std::string::npos) {
            auto line_begin = ir.rfind('\n', position);
            line_begin = line_begin == std::string::npos ?
                             0u :
                             line_begin + 1u;
            auto line_end = ir.find('\n', position);
            auto line = luisa::string_view{ir}.substr(
                line_begin, line_end - line_begin);
            if (line.find("add i32") != luisa::string_view::npos) {
                return line.find("<8 x i32>") == luisa::string_view::npos;
            }
            position = ir.find(literal, position + literal.size());
        }
        return false;
    };
    CHECK(check_scalar_add(left_addend));
    CHECK(check_scalar_add(right_addend));

    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(module), std::move(context)));
    using Entry = void(
        const void *, uint32_t *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(function != nullptr);
    alignas(16) std::array<std::byte, 32u> arguments{};
    auto config = launch_1d(width, 32u);
    for (auto take_left : {false, true}) {
        arguments[0u] = static_cast<std::byte>(take_left);
        auto bias_value = uint32_t{17u};
        std::memcpy(arguments.data() + 16u,
                    &bias_value, sizeof(bias_value));
        std::array<uint32_t, width> output{};
        output.fill(0xdeadbeefu);
        function(arguments.data(), output.data(), &config, width);
        auto expected = bias_value +
                        (take_left ? left_addend : right_addend);
        for (auto value : output) { CHECK(value == expected); }
    }
    return true;
}

[[nodiscard]] bool run_uniform_switch_codegen() {
    static constexpr auto width = 8u;
    xir::Module xir_module;
    auto *kernel = xir_module.create_kernel();
    kernel->set_name("uniform_switch");
    auto *selector = kernel->create_value_argument(Type::of<uint32_t>());
    auto *bias = kernel->create_value_argument(Type::of<uint32_t>());
    auto *entry = kernel->create_body_block();
    auto *case_zero = kernel->create_basic_block();
    auto *case_two = kernel->create_basic_block();
    auto *default_case = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    entry->set_name("entry");
    case_zero->set_name("case_zero");
    case_two->set_name("case_two");
    default_case->set_name("default_case");
    merge->set_name("merge");
    uint32_t eleven_value = 11u;
    uint32_t twenty_two_value = 22u;
    uint32_t thirty_three_value = 33u;
    auto *eleven = xir_module.create_constant(
        Type::of<uint32_t>(), &eleven_value);
    auto *twenty_two = xir_module.create_constant(
        Type::of<uint32_t>(), &twenty_two_value);
    auto *thirty_three = xir_module.create_constant(
        Type::of<uint32_t>(), &thirty_three_value);

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *switch_inst = builder.indexed_branch(selector);
    switch_inst->set_default_block(default_case);
    switch_inst->add_case(0u, case_zero);
    switch_inst->add_case(2u, case_two);
    builder.set_insertion_point(case_zero);
    auto *zero_result = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {bias, eleven});
    builder.br(merge);
    builder.set_insertion_point(case_two);
    auto *two_result = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {bias, twenty_two});
    builder.br(merge);
    builder.set_insertion_point(default_case);
    auto *default_result = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {bias, thirty_three});
    builder.br(merge);
    builder.set_insertion_point(merge);
    auto *selected = builder.phi(
        Type::of<uint32_t>(),
        {{zero_result, case_zero},
         {two_result, case_two},
         {default_result, default_case}});
    selected->set_name("uniform_switch_result");
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return false;
    }
    luisa::optional<schedule::ValueId> result_id;
    auto saw_uniform_switch = false;
    for (auto &&value : lowered.function->values()) {
        if (value.origin == schedule::ValueOrigin::parameter) {
            CHECK(value.value_class == schedule::ValueClass::warp_uniform);
        }
        if (value.name == "uniform_switch_result") {
            CHECK(value.value_class == schedule::ValueClass::warp_uniform);
            result_id = value.id;
        }
    }
    for (auto &block : lowered.function->blocks()) {
        if (std::holds_alternative<schedule::SwitchTerminator>(
                block.terminator)) {
            saw_uniform_switch =
                block.strategy == schedule::RegionStrategy::uniform_control;
        }
        if (block.name == "merge") {
            block.terminator = schedule::ReturnTerminator{result_id};
        }
    }
    CHECK(result_id.has_value());
    CHECK(saw_uniform_switch);

    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto module = luisa::make_unique<::llvm::Module>(
        "simd-uniform-switch", *context);
    auto name = std::string{"fallback_uniform_switch"};
    auto codegen = lower_schedule_to_llvm(
        *module, *lowered.function, width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    CHECK(codegen.argument_buffer_size == 32u);
    CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));
    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    module->print(stream, nullptr);
    stream.flush();
    CHECK(ir.find("uniform_switch_result.slot = alloca i32") !=
          std::string::npos);
    CHECK(ir.find("direct.switch.default") != std::string::npos);

    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(module), std::move(context)));
    using Entry = void(
        const void *, uint32_t *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(function != nullptr);
    alignas(16) std::array<std::byte, 32u> arguments{};
    auto config = launch_1d(width, 32u);
    auto bias_value = uint32_t{7u};
    std::memcpy(arguments.data() + 16u,
                &bias_value, sizeof(bias_value));
    for (auto selector_value : {0u, 2u, 99u}) {
        std::memcpy(arguments.data(),
                    &selector_value, sizeof(selector_value));
        std::array<uint32_t, width> output{};
        output.fill(0xdeadbeefu);
        function(arguments.data(), output.data(), &config, width);
        auto addend = selector_value == 0u ? 11u :
                      selector_value == 2u ? 22u :
                                             33u;
        for (auto value : output) {
            CHECK(value == bias_value + addend);
        }
    }
    return true;
}

[[nodiscard]] bool run_varying_switch_codegen() {
    static constexpr auto width = 8u;
    auto schedule_function = make_varying_switch(width);
    CHECK(schedule_function.has_value());
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto module = luisa::make_unique<::llvm::Module>(
        "simd-varying-switch", *context);
    auto name = std::string{"fallback_varying_switch"};
    auto codegen = lower_schedule_to_llvm(
        *module, *schedule_function, width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    CHECK(codegen.coherent_mask_reuse_count == 4u);
    CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));
    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    module->print(stream, nullptr);
    stream.flush();
    CHECK(ir.find("varying.switch.coherent") != std::string::npos);
    CHECK(ir.find("varying.switch.divergent") != std::string::npos);
    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(module), std::move(context)));
    using Entry = void(
        const void *, uint32_t *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(function != nullptr);
    for (auto active_lanes :
         {uint32_t{8u}, uint32_t{6u}, uint32_t{1u}}) {
        std::array<uint32_t, width> output{};
        output.fill(0xdeadbeefu);
        auto config = launch_1d(active_lanes, width);
        function(nullptr, output.data(), &config, active_lanes);
        for (auto lane = uint32_t{0u}; lane < width; lane++) {
            if (lane >= active_lanes) {
                CHECK(output[lane] == 0xdeadbeefu);
                continue;
            }
            auto addend = lane == 0u ? 10u :
                          lane == 2u ? 20u :
                          lane == 5u ? 30u :
                                       40u;
            CHECK(output[lane] == lane + addend);
        }
    }
    return true;
}

[[nodiscard]] bool run_runtime_coherent_control_codegen() {
    for (auto width : {2u, 4u, 8u, 16u}) {
        for (auto use_switch : {false, true}) {
            auto schedule_function = use_switch ?
                                         make_varying_switch(width, true) :
                                         make_runtime_coherent_branch(width);
            CHECK(schedule_function.has_value());
            for (auto disable_reuse : {false, true}) {
                ScopedEnvironmentVariable disable{
                    "LUISA_SIMD_DISABLE_COHERENT_MASK_REUSE",
                    disable_reuse ? "1" : nullptr};
                auto context = luisa::make_unique<::llvm::LLVMContext>();
                auto module = luisa::make_unique<::llvm::Module>(
                    "simd-runtime-coherent-control", *context);
                auto name = std::string{
                                use_switch ?
                                    "fallback_runtime_coherent_switch_w" :
                                    "fallback_runtime_coherent_branch_w"} +
                            std::to_string(width) + (disable_reuse ? "_oracle" : "_reuse");
                auto codegen = lower_schedule_to_llvm(
                    *module, *schedule_function, width, name);
                if (!codegen.succeeded()) {
                    std::cerr << codegen.error << '\n';
                    return false;
                }
                CHECK(codegen.coherent_mask_reuse_count ==
                      (disable_reuse ? 0u :
                       use_switch    ? 4u :
                                       2u));
                CHECK(!codegen.direct_control_flow);
                CHECK(!::llvm::verifyModule(
                    *module, &::llvm::errs()));
                LLVMJIT jit;
                CHECK(jit.succeeded());
                CHECK(jit.add_module(
                    std::move(module), std::move(context)));
                using Entry = void(
                    const void *, uint32_t *,
                    const FallbackPacketLaunchConfig *, uint32_t);
                auto function = reinterpret_cast<Entry *>(
                    jit.lookup(name));
                CHECK(function != nullptr);
                auto selector_count = use_switch ? 4u : 2u;
                std::array<uint32_t, 4u> selectors{0u, 2u, 5u, 3u};
                for (auto selector_index = uint32_t{0u};
                     selector_index < selector_count;
                     selector_index++) {
                    auto selector = selectors[selector_index];
                    for (auto active_lanes :
                         {width, std::max(1u, width - 2u), 1u}) {
                        std::vector<uint32_t> output(
                            width, 0xdeadbeefu);
                        auto config = launch_1d(
                            active_lanes, width);
                        config.block_id[1u] = selector;
                        config.dispatch_size[1u] = 6u;
                        function(
                            nullptr, output.data(),
                            &config, active_lanes);
                        auto addend = use_switch ?
                                          selector == 0u ? 10u :
                                          selector == 2u ? 20u :
                                          selector == 5u ? 30u :
                                                           40u :
                                      selector < 2u ? 10u :
                                                      20u;
                        for (auto lane = uint32_t{0u};
                             lane < width; lane++) {
                            auto expected = lane < active_lanes ?
                                                lane + addend :
                                                0xdeadbeefu;
                            CHECK(output[lane] == expected);
                        }
                    }
                }
            }
        }
    }
    return true;
}

[[nodiscard]] bool run_coherent_all_on_region_codegen() {
    for (auto width : {2u, 4u, 8u, 16u}) {
        for (auto divergent_entry : {false, true}) {
            auto schedule_function = make_coherent_all_on_region(
                width, divergent_entry);
            CHECK(schedule_function.has_value());
            for (auto disable_versioning : {false, true}) {
                ScopedEnvironmentVariable disable{
                    "LUISA_SIMD_DISABLE_ALL_ON_REGION_VERSIONING",
                    disable_versioning ? "1" : nullptr};
                auto context = luisa::make_unique<::llvm::LLVMContext>();
                auto module = luisa::make_unique<::llvm::Module>(
                    "simd-coherent-all-on-region", *context);
                auto name = std::string{"fallback_all_on_region_w"} +
                            std::to_string(width) +
                            (divergent_entry ? "_divergent" : "_coherent") +
                            (disable_versioning ? "_oracle" : "_candidate");
                auto codegen = lower_schedule_to_llvm(
                    *module, *schedule_function, width, name);
                if (!codegen.succeeded()) {
                    std::cerr << codegen.error << '\n';
                    return false;
                }
                auto enabled = width == 2u || width == 4u || width == 8u;
                CHECK(codegen.all_on_region_version_count ==
                      (disable_versioning || !enabled ? 0u : 1u));
                CHECK(codegen.all_on_region_block_count ==
                      (disable_versioning || !enabled ? 0u : 3u));
                CHECK(codegen.all_on_region_instruction_count ==
                      (disable_versioning || !enabled ? 0u : 3u));
                CHECK(!codegen.direct_control_flow);
                CHECK(!::llvm::verifyModule(
                    *module, &::llvm::errs()));
                std::string ir;
                ::llvm::raw_string_ostream stream{ir};
                module->print(stream, nullptr);
                stream.flush();
                CHECK((ir.find("all.on.region.version") !=
                       std::string::npos) ==
                      (!disable_versioning && enabled));

                LLVMJIT jit;
                CHECK(jit.succeeded());
                CHECK(jit.add_module(
                    std::move(module), std::move(context)));
                using Entry = void(
                    const void *, uint32_t *,
                    const FallbackPacketLaunchConfig *, uint32_t);
                auto function = reinterpret_cast<Entry *>(
                    jit.lookup(name));
                CHECK(function != nullptr);
                auto half = std::max(1u, width / 2u);
                for (auto selector : {0u, width}) {
                    for (auto active_lanes :
                         {width, std::max(1u, width - 1u), 1u}) {
                        std::vector<uint32_t> output(
                            width, 0xdeadbeefu);
                        auto config = launch_1d(
                            active_lanes, width);
                        config.block_id[1u] = selector;
                        config.dispatch_size[1u] = width + 1u;
                        function(
                            nullptr, output.data(),
                            &config, active_lanes);
                        for (auto lane = uint32_t{0u};
                             lane < width; lane++) {
                            if (lane >= active_lanes) {
                                CHECK(output[lane] == 0xdeadbeefu);
                                continue;
                            }
                            auto first_true = divergent_entry ?
                                                  lane < half :
                                                  selector < half;
                            auto base = first_true ?
                                            lane / 2u :
                                            lane + 10u;
                            auto expected = base + 1u +
                                            (lane < half ? 1000u :
                                                           2000u);
                            CHECK(output[lane] == expected);
                        }
                    }
                }
            }
        }
    }

    // The fixed all-on test and code clone do not amortize over a two-block
    // W8 region. W2 retains that case because its paired Voxel measurements
    // are profitable; W8 must fail closed to the scheduler oracle.
    for (auto width : {2u, 8u}) {
        auto schedule_function = make_coherent_all_on_region(
            width, false, true);
        CHECK(schedule_function.has_value());
        auto context = luisa::make_unique<::llvm::LLVMContext>();
        auto module = luisa::make_unique<::llvm::Module>(
            "simd-short-coherent-all-on-region", *context);
        auto codegen = lower_schedule_to_llvm(
            *module, *schedule_function, width,
            "fallback_short_all_on_region_w" +
                std::to_string(width));
        CHECK(codegen.succeeded());
        CHECK(codegen.all_on_region_version_count ==
              (width == 2u ? 1u : 0u));
        CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));
    }
    return true;
}

template<size_t Width>
[[nodiscard]] bool run_switch_loop_exits_codegen() {
    auto schedule_function = make_switch_loop_with_exits(Width);
    CHECK(schedule_function.has_value());
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto module = luisa::make_unique<::llvm::Module>(
        "simd-switch-loop-exits", *context);
    auto name = std::string{"fallback_switch_loop_exits_w"} +
                std::to_string(Width);
    auto codegen = lower_schedule_to_llvm(
        *module, *schedule_function, Width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));
    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(module), std::move(context)));
    using Entry = void(
        const void *, uint32_t *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(function != nullptr);
    std::array<uint32_t, Width> output{};
    output.fill(0xdeadbeefu);
    auto config = launch_1d(Width, Width);
    function(nullptr, output.data(), &config, Width);
    for (auto lane = uint32_t{0u}; lane < Width; lane++) {
        auto expected = lane % 4u == 2u ? lane + 200u :
                                          lane + 100u;
        CHECK(output[lane] == expected);
    }
    return true;
}

[[nodiscard]] bool run_multiple_backedge_loop_codegen() {
    static constexpr auto width = 8u;
    auto schedule_function = make_multiple_backedge_loop(width);
    CHECK(schedule_function.has_value());
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto module = luisa::make_unique<::llvm::Module>(
        "simd-multiple-backedge-loop", *context);
    auto name = std::string{"fallback_multiple_backedge_loop"};
    auto codegen = lower_schedule_to_llvm(
        *module, *schedule_function, width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));
    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(module), std::move(context)));
    using Entry = void(
        const void *, uint32_t *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(function != nullptr);
    std::array<uint32_t, width> output{};
    output.fill(0xdeadbeefu);
    auto config = launch_1d(width, width);
    function(nullptr, output.data(), &config, width);
    for (auto lane = uint32_t{0u}; lane < width; lane++) {
        CHECK(output[lane] == lane + 1u);
    }
    return true;
}

[[nodiscard]] bool run_non_dominating_convergence_codegen() {
    static constexpr auto width = 8u;
    auto schedule_function = make_non_dominating_convergence(width);
    CHECK(schedule_function.has_value());
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto module = luisa::make_unique<::llvm::Module>(
        "simd-non-dominating-convergence", *context);
    auto name = std::string{"fallback_non_dominating_convergence"};
    auto codegen = lower_schedule_to_llvm(
        *module, *schedule_function, width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));
    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(module), std::move(context)));
    using Entry = void(
        const void *, uint32_t *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(function != nullptr);
    for (auto active_lanes : {uint32_t{5u}, uint32_t{8u}}) {
        std::array<uint32_t, width> output{};
        output.fill(0xdeadbeefu);
        auto config = launch_1d(active_lanes, width);
        function(nullptr, output.data(), &config, active_lanes);
        for (auto lane = uint32_t{0u}; lane < width; lane++) {
            CHECK(output[lane] ==
                  (lane < active_lanes ? active_lanes : 0xdeadbeefu));
        }
    }
    return true;
}

[[nodiscard]] bool run_return_convergence_cascade_codegen() {
    for (auto width : {2u, 4u, 8u, 16u}) {
        auto schedule_function =
            make_return_convergence_cascade(width);
        CHECK(schedule_function.has_value());
        auto return_count = std::count_if(
            schedule_function->blocks().begin(),
            schedule_function->blocks().end(),
            [](const schedule::BasicBlock &block) noexcept {
                return std::holds_alternative<
                    schedule::ReturnTerminator>(block.terminator);
            });
        CHECK(return_count != 0u);
        for (auto disable_return_guard : {false, true}) {
            ScopedEnvironmentVariable disable_return{
                "LUISA_SIMD_DISABLE_RETURN_FRAME_GUARD",
                disable_return_guard ? "1" : nullptr};
            for (auto disable_guard : {false, true}) {
                ScopedEnvironmentVariable disable{
                    "LUISA_SIMD_DISABLE_CONVERGENCE_TOKEN_GUARD",
                    disable_guard ? "1" : nullptr};
                auto context = luisa::make_unique<::llvm::LLVMContext>();
                auto module = luisa::make_unique<::llvm::Module>(
                    "simd-return-convergence-cascade", *context);
                auto name =
                    std::string{"fallback_return_convergence_cascade_w"} +
                    std::to_string(width) +
                    (disable_guard ? "_cascade_oracle" : "_cascade_guarded") +
                    (disable_return_guard ?
                         "_return_oracle" :
                         "_return_guarded");
                auto codegen = lower_schedule_to_llvm(
                    *module, *schedule_function, width, name);
                if (!codegen.succeeded()) {
                    std::cerr << codegen.error << '\n';
                    return false;
                }
                CHECK(codegen.convergence_token_guard_count ==
                      (disable_guard ? 0u : 1u));
                CHECK(codegen.return_frame_guard_count ==
                      (disable_return_guard ? 0u : return_count));
                CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));
                std::string ir;
                ::llvm::raw_string_ostream stream{ir};
                module->print(stream, nullptr);
                stream.flush();
                CHECK((ir.find("convergence.token.present") !=
                       std::string::npos) == !disable_guard);
                CHECK((ir.find("convergence.parent.present") !=
                       std::string::npos) == !disable_guard);
                CHECK((ir.find("convergence.cascade.result") !=
                       std::string::npos) == !disable_guard);
                CHECK((ir.find("return.frames.present") !=
                       std::string::npos) == !disable_return_guard);
                CHECK((ir.find("return.frame.cleanup") !=
                       std::string::npos) == !disable_return_guard);
                LLVMJIT jit;
                CHECK(jit.succeeded());
                CHECK(jit.add_module(
                    std::move(module), std::move(context)));
                using Entry = void(
                    const void *, uint32_t *,
                    const FallbackPacketLaunchConfig *, uint32_t);
                auto function = reinterpret_cast<Entry *>(
                    jit.lookup(name));
                CHECK(function != nullptr);
                for (auto active_lanes = uint32_t{1u};
                     active_lanes <= width; active_lanes++) {
                    std::vector<uint32_t> output(
                        width, 0xdeadbeefu);
                    auto config = launch_1d(active_lanes, width);
                    function(
                        nullptr, output.data(),
                        &config, active_lanes);
                    auto early_count =
                        std::min(active_lanes, 4u) -
                        std::min(active_lanes, 2u);
                    auto expected_live = active_lanes - early_count;
                    for (auto lane = uint32_t{0u};
                         lane < width; lane++) {
                        auto expected =
                            lane >= active_lanes    ? 0xdeadbeefu :
                            lane >= 2u && lane < 4u ? lane + 100u :
                                                      expected_live;
                        CHECK(output[lane] == expected);
                    }
                }
            }
        }
    }
    return true;
}

[[nodiscard]] bool run_scalar_frame_metadata_codegen() {
    for (auto width : {1u, 2u, 4u, 8u, 16u}) {
        auto schedule_function =
            make_return_convergence_cascade(width);
        CHECK(schedule_function.has_value());
        struct RunResult {
            bool scalar_frame_metadata{false};
            std::string ir;
            std::string assembly;
            std::vector<std::vector<uint32_t>> outputs;
        };
        auto run = [&](bool disable) -> luisa::optional<RunResult> {
            ScopedEnvironmentVariable setting{
                "LUISA_SIMD_DISABLE_SCALAR_FRAME_METADATA",
                disable ? "1" : nullptr};
            auto context = luisa::make_unique<::llvm::LLVMContext>();
            auto module = luisa::make_unique<::llvm::Module>(
                "simd-scalar-frame-metadata", *context);
            auto name =
                std::string{"fallback_scalar_frame_metadata_w"} +
                std::to_string(width);
            auto codegen = lower_schedule_to_llvm(
                *module, *schedule_function, width, name);
            if (!codegen.succeeded() ||
                ::llvm::verifyModule(*module, &::llvm::errs())) {
                if (!codegen.error.empty()) {
                    std::cerr << codegen.error << '\n';
                }
                return luisa::nullopt;
            }
            RunResult result{
                .scalar_frame_metadata =
                    codegen.scalar_frame_metadata,
            };
            ::llvm::raw_string_ostream stream{result.ir};
            module->print(stream, nullptr);
            stream.flush();
            LLVMJIT jit;
            if (!jit.succeeded()) { return luisa::nullopt; }
            result.assembly = jit.emit_assembly_copy(*module);
            if (result.assembly.empty() ||
                !jit.add_module(
                    std::move(module), std::move(context))) {
                return luisa::nullopt;
            }
            using Entry = void(
                const void *, uint32_t *,
                const FallbackPacketLaunchConfig *, uint32_t);
            auto *function = reinterpret_cast<Entry *>(
                jit.lookup(name));
            if (function == nullptr) { return luisa::nullopt; }
            result.outputs.reserve(width + 1u);
            for (auto active_lanes = uint32_t{0u};
                 active_lanes <= width; active_lanes++) {
                auto &output = result.outputs.emplace_back(
                    width, 0xdeadbeefu);
                auto config = launch_1d(active_lanes, width);
                function(
                    nullptr, output.data(),
                    &config, active_lanes);
            }
            return result;
        };

        auto candidate = run(false);
        auto oracle = run(true);
        CHECK(candidate.has_value());
        CHECK(oracle.has_value());
        CHECK(!oracle->scalar_frame_metadata);
        CHECK(candidate->scalar_frame_metadata == (width >= 8u));
        CHECK(candidate->outputs == oracle->outputs);
        if (width >= 8u) {
            auto w_str = std::to_string(width);
            CHECK(candidate->ir != oracle->ir);
            CHECK(candidate->assembly != oracle->assembly);
            CHECK(candidate->ir.find(
                      "frame.static.id = alloca [" + w_str + " x i32]") !=
                  std::string::npos);
            CHECK(candidate->ir.find(
                      "frame.parent.token = alloca [" + w_str + " x i32]") !=
                  std::string::npos);
            CHECK(oracle->ir.find(
                      "frame.static.id = alloca <" + w_str + " x i32>") !=
                  std::string::npos);
            CHECK(oracle->ir.find(
                      "frame.parent.token = alloca <" + w_str + " x i32>") !=
                  std::string::npos);
        } else {
            CHECK(candidate->ir == oracle->ir);
            CHECK(candidate->assembly == oracle->assembly);
        }
        for (auto active_lanes = uint32_t{0u};
             active_lanes <= width; active_lanes++) {
            auto early_count =
                std::min(active_lanes, 4u) -
                std::min(active_lanes, 2u);
            auto expected_live = active_lanes - early_count;
            for (auto lane = uint32_t{0u}; lane < width; lane++) {
                auto expected =
                    lane >= active_lanes    ? 0xdeadbeefu :
                    lane >= 2u && lane < 4u ? lane + 100u :
                                              expected_live;
                CHECK(candidate->outputs[active_lanes][lane] ==
                      expected);
            }
        }
    }
    return true;
}

[[nodiscard]] bool run_compiler_facade() {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("compiler_facade");
    auto *entry_block = kernel->create_body_block();
    auto *left = kernel->create_basic_block();
    auto *right = kernel->create_basic_block();
    auto *lane = module.create_warp_lane_id();
    uint32_t two_value = 2u;
    auto *two = module.create_constant(Type::of<uint32_t>(), &two_value);
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry_block);
    auto *condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS, {lane, two});
    builder.cond_br(condition, left, right);
    builder.set_insertion_point(left);
    builder.return_void();
    builder.set_insertion_point(right);
    builder.return_void();

    auto compiled = compile_fallback_kernel(
        kernel, 8u, "fallback_compiler_facade", false,
        true, true, true);
    if (!compiled.succeeded()) {
        for (auto &&diagnostic : compiled.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    CHECK(compiled.argument_buffer_size == 0u);
    CHECK(!compiled.target_triple.empty());
    CHECK(!compiled.direct_control_flow);
    CHECK(!compiled.assembly.empty());
    CHECK(compiled.assembly.find("fallback_compiler_facade") !=
          std::string::npos);
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(compiled.entry);
    auto config = launch_1d(8u, 8u);
    entry(nullptr, nullptr, &config, 8u);
    return true;
}

[[nodiscard]] bool run_buffer_vector_codegen_width(uint32_t width) {
    static constexpr auto count = 13u;
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("buffer_vector_add");
    auto *buffer_type = Type::buffer(Type::of<luisa::uint4>());
    auto *lhs_argument = kernel->create_resource_argument(buffer_type);
    auto *rhs_argument = kernel->create_resource_argument(buffer_type);
    auto *output_argument = kernel->create_resource_argument(buffer_type);
    auto *entry_block = kernel->create_body_block();
    auto *dispatch_id = module.create_dispatch_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry_block);
    auto *index = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero});
    auto *lhs = builder.call(
        Type::of<luisa::uint4>(), xir::ResourceReadOp::BUFFER_READ,
        {lhs_argument, index});
    auto *rhs = builder.call(
        Type::of<luisa::uint4>(), xir::ResourceReadOp::BUFFER_READ,
        {rhs_argument, index});
    auto *sum = builder.call(
        Type::of<luisa::uint4>(), xir::ArithmeticOp::BINARY_ADD,
        {lhs, rhs});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {output_argument, index, sum});
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    CHECK(lowered.succeeded());
    auto make_ir = [&](bool enable_lane_affine)
        -> luisa::optional<std::string> {
        auto context = luisa::make_unique<::llvm::LLVMContext>();
        auto llvm_module = luisa::make_unique<::llvm::Module>(
            enable_lane_affine ? "lane-value-transpose" :
                                 "lane-value-transpose-oracle",
            *context);
        auto codegen = lower_schedule_to_llvm(
            *llvm_module, *lowered.function, width,
            enable_lane_affine ? "fallback_lane_value_transpose" :
                                 "fallback_lane_value_transpose_oracle",
            false, {64u, 1u, 1u}, true,
            enable_lane_affine);
        auto expect_transpose = enable_lane_affine && width >= 2u;
        if (!codegen.succeeded() ||
            codegen.transposed_buffer_read_count !=
                (expect_transpose ? 2u : 0u) ||
            codegen.transposed_buffer_write_count !=
                (expect_transpose ? 1u : 0u) ||
            ::llvm::verifyModule(*llvm_module, &::llvm::errs())) {
            return luisa::nullopt;
        }
        std::string ir;
        ::llvm::raw_string_ostream stream{ir};
        llvm_module->print(stream, nullptr);
        stream.flush();
        return luisa::optional<std::string>{std::move(ir)};
    };
    auto candidate_ir = make_ir(true);
    auto oracle_ir = make_ir(false);
    CHECK(candidate_ir.has_value());
    CHECK(oracle_ir.has_value());
    if (width >= 2u) {
        CHECK(count_occurrences(
                  *candidate_ir,
                  "call <" + std::to_string(width * 4u) +
                      " x i32> @llvm.masked.load") == 2u);
        CHECK(count_occurrences(
                  *candidate_ir,
                  "call void @llvm.masked.store") == 1u);
        CHECK(candidate_ir->find("@llvm.masked.gather") ==
              std::string::npos);
        CHECK(candidate_ir->find("@llvm.masked.scatter") ==
              std::string::npos);
    }
    if (width == 1u) {
        // W1 still uses a contiguous uint4 per lane with transposition disabled.
        CHECK(count_occurrences(*oracle_ir, " = load <4 x i32>") +
                  count_occurrences(*oracle_ir, "call <4 x i32> @llvm.masked.load") == 2u);
        CHECK(count_occurrences(*oracle_ir, "store <4 x i32>") +
                  count_occurrences(*oracle_ir, "call void @llvm.masked.store.v4i32") == 1u);
        CHECK(oracle_ir->find("@llvm.masked.gather") == std::string::npos);
        CHECK(oracle_ir->find("@llvm.masked.scatter") == std::string::npos);
    } else if (width == 4u || width == 8u) {
        CHECK(count_occurrences(
                  *oracle_ir, "call <" + std::to_string(width) +
                                  " x i32> @llvm.masked.gather") == 0u);
        ScopedEnvironmentVariable disable_aos{
            "LUISA_SIMD_DISABLE_AOS_TRANSPOSE_GATHER", "1"};
        auto scalar_oracle_ir = make_ir(false);
        CHECK(scalar_oracle_ir.has_value());
        CHECK(count_occurrences(
                  *scalar_oracle_ir, "call <" + std::to_string(width) +
                                         " x i32> @llvm.masked.gather") == 8u);
    } else {
        CHECK(count_occurrences(
                  *oracle_ir, "call <" + std::to_string(width) +
                                  " x i32> @llvm.masked.gather") == 8u);
    }
    if (width > 1u) {
        CHECK(count_occurrences(
                  *oracle_ir, "call void @llvm.masked.scatter") == 4u);
    }

    auto compiled = compile_fallback_kernel(
        kernel, width, "fallback_buffer_vector_add",
        false, true, true, true);
    if (!compiled.succeeded()) {
        for (auto &&diagnostic : compiled.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    CHECK(compiled.argument_buffer_size ==
          3u * sizeof(FallbackHostBufferView));
    CHECK(compiled.uniform_buffer_broadcast_count == 0u);
    auto expect_transpose = width >= 2u;
    CHECK(compiled.transposed_buffer_read_count ==
          (expect_transpose ? 2u : 0u));
    CHECK(compiled.transposed_buffer_write_count ==
          (expect_transpose ? 1u : 0u));
    CHECK(compiled.paired_leaf_gather_count == 0u);
    if (expect_transpose) {
        CHECK(compiled.assembly.find("gather") == std::string::npos);
        CHECK(compiled.assembly.find("scatter") == std::string::npos);
    }

    ScopedEnvironmentVariable disable_paired{
        "LUISA_SIMD_DISABLE_PAIRED_LEAF_GATHER", "1"};
    auto oracle = compile_fallback_kernel(
        kernel, width, "fallback_buffer_vector_add_oracle",
        false, true, false, true);
    CHECK(oracle.succeeded());
    CHECK(oracle.transposed_buffer_read_count == 0u);
    CHECK(oracle.transposed_buffer_write_count == 0u);
    CHECK(oracle.paired_leaf_gather_count == 0u);

    std::array<luisa::uint4, count> lhs_data{};
    std::array<luisa::uint4, count> rhs_data{};
    std::array<luisa::uint4, count> output_data{};
    std::array<luisa::uint4, count> oracle_output{};
    for (auto i = uint32_t{0u}; i < count; i++) {
        lhs_data[i] = luisa::make_uint4(i, i + 1u, i + 2u, i + 3u);
        rhs_data[i] = luisa::make_uint4(10u, 20u, 30u, 40u);
        output_data[i] = luisa::make_uint4(0xdeadbeefu);
        oracle_output[i] = luisa::make_uint4(0xdeadbeefu);
    }
    alignas(16) std::array<FallbackHostBufferView, 3u> arguments{
        FallbackHostBufferView{lhs_data.data(), sizeof(lhs_data)},
        FallbackHostBufferView{rhs_data.data(), sizeof(rhs_data)},
        FallbackHostBufferView{output_data.data(), sizeof(output_data)},
    };
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(compiled.entry);
    auto oracle_entry = reinterpret_cast<Entry *>(oracle.entry);
    CHECK(entry != nullptr);
    CHECK(oracle_entry != nullptr);
    auto config = launch_1d(count, 16u);
    for (auto first = uint32_t{0u}; first < 16u; first += width) {
        config.thread_index = first;
        entry(arguments.data(), nullptr, &config, width);
    }
    arguments[2u] = FallbackHostBufferView{
        oracle_output.data(), sizeof(oracle_output)};
    for (auto first = uint32_t{0u}; first < 16u; first += width) {
        config.thread_index = first;
        oracle_entry(arguments.data(), nullptr, &config, width);
    }
    CHECK(std::memcmp(
              output_data.data(), oracle_output.data(),
              sizeof(output_data)) == 0);
    for (auto i = uint32_t{0u}; i < count; i++) {
        CHECK(output_data[i].x == lhs_data[i].x + rhs_data[i].x);
        CHECK(output_data[i].y == lhs_data[i].y + rhs_data[i].y);
        CHECK(output_data[i].z == lhs_data[i].z + rhs_data[i].z);
        CHECK(output_data[i].w == lhs_data[i].w + rhs_data[i].w);
    }
    return true;
}

[[nodiscard]] bool run_buffer_vector_codegen() {
    for (auto width : {1u, 2u, 4u, 8u, 16u}) {
        if (!run_buffer_vector_codegen_width(width)) { return false; }
    }
    return true;
}

[[nodiscard]] bool run_interleaved_scalar_buffer_read_codegen_width(
    uint32_t width) {
    static constexpr auto count = uint32_t{13u};
    static constexpr auto storage_lane_count = uint32_t{16u};
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("interleaved_scalar_buffer_read");
    kernel->set_block_size(luisa::make_uint3(64u, 1u, 1u));
    auto *buffer_type = Type::buffer(Type::of<float>());
    auto *input = kernel->create_resource_argument(buffer_type);
    std::array<xir::Argument *, 4u> outputs{};
    for (auto &output : outputs) {
        output = kernel->create_resource_argument(buffer_type);
    }
    auto *entry = kernel->create_body_block();
    auto *dispatch_id = module.create_dispatch_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto four_value = uint32_t{4u};
    auto *four = module.create_constant(
        Type::of<uint32_t>(), &four_value);
    std::array<xir::Constant *, 4u> fields{};
    for (auto field = uint32_t{0u}; field < fields.size(); field++) {
        fields[field] = module.create_constant(
            Type::of<uint32_t>(), &field);
    }
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *x = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero});
    auto *base = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_MUL,
        {x, four});
    for (auto field = uint32_t{0u}; field < fields.size(); field++) {
        auto *index = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
            {base, fields[field]});
        auto *value = builder.call(
            Type::of<float>(), xir::ResourceReadOp::BUFFER_READ,
            {input, index});
        builder.call(
            xir::ResourceWriteOp::BUFFER_WRITE,
            {outputs[field], x, value});
    }
    builder.return_void();

    auto compile = [&](bool disable, luisa::string_view suffix) {
        ScopedEnvironmentVariable setting{
            "LUISA_SIMD_DISABLE_INTERLEAVED_SCALAR_BUFFER_READS",
            disable ? "1" : nullptr};
        return compile_fallback_kernel(
            kernel, width,
            "fallback_interleaved_scalar_buffer_read_" +
                std::string{suffix} + "_w" +
                std::to_string(width),
            false, true, true, true);
    };
    auto candidate = compile(false, "candidate");
    auto oracle = compile(true, "oracle");
    CHECK(candidate.succeeded());
    CHECK(oracle.succeeded());
    auto expect_group = width == 4u || width == 8u || width == 16u;
    CHECK(candidate.interleaved_scalar_buffer_read_group_count ==
          (expect_group ? 1u : 0u));
    CHECK(candidate.interleaved_scalar_buffer_read_count ==
          (expect_group ? 4u : 0u));
    CHECK(candidate.interleaved_scalar_buffer_read_alias_guard_count ==
          (expect_group ? 1u : 0u));
    CHECK(oracle.interleaved_scalar_buffer_read_group_count == 0u);
    CHECK(oracle.interleaved_scalar_buffer_read_count == 0u);
    CHECK(oracle.interleaved_scalar_buffer_read_alias_guard_count == 0u);
    CHECK((candidate.llvm_ir.find(
               "buffer.interleaved.scalar.load") !=
           std::string::npos) == expect_group);
    CHECK((candidate.llvm_ir.find(
               "buffer.interleaved.alias.guard") !=
           std::string::npos) == expect_group);
    CHECK(oracle.llvm_ir.find("buffer.interleaved.scalar.load") ==
          std::string::npos);
    CHECK(oracle.llvm_ir.find("buffer.interleaved.alias.guard") ==
          std::string::npos);
    if (expect_group) {
        CHECK(candidate.llvm_ir.find("@llvm.masked.load") !=
              std::string::npos);
        CHECK(candidate.llvm_ir.find("@llvm.masked.gather") !=
              std::string::npos);
        CHECK(candidate.assembly.find("sinf") == std::string::npos);
        CHECK(candidate.assembly.find("cosf") == std::string::npos);
    }

    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto *candidate_entry = reinterpret_cast<Entry *>(candidate.entry);
    auto *oracle_entry = reinterpret_cast<Entry *>(oracle.entry);
    CHECK(candidate_entry != nullptr);
    CHECK(oracle_entry != nullptr);
    auto execute = [&](Entry *function,
                       std::array<FallbackHostBufferView, 5u> &arguments) {
        auto config = launch_1d(count, 64u);
        for (auto first = uint32_t{0u}; first < count; first += width) {
            config.thread_index = first;
            function(
                arguments.data(), nullptr, &config,
                std::min(width, count - first));
        }
    };

    std::array<float, storage_lane_count * 4u> input_data{};
    for (auto i = uint32_t{0u}; i < input_data.size(); i++) {
        input_data[i] = 1000.0f + static_cast<float>(i);
    }
    using Outputs = std::array<std::array<float, storage_lane_count>, 4u>;
    auto make_outputs = []() noexcept {
        Outputs values{};
        for (auto &field : values) { field.fill(-999.0f); }
        return values;
    };
    auto candidate_outputs = make_outputs();
    auto oracle_outputs = make_outputs();
    auto make_arguments = [&](float *source, size_t source_size,
                              Outputs &values) {
        return std::array<FallbackHostBufferView, 5u>{
            FallbackHostBufferView{source, source_size},
            FallbackHostBufferView{values[0u].data(), sizeof(values[0u])},
            FallbackHostBufferView{values[1u].data(), sizeof(values[1u])},
            FallbackHostBufferView{values[2u].data(), sizeof(values[2u])},
            FallbackHostBufferView{values[3u].data(), sizeof(values[3u])},
        };
    };
    auto candidate_arguments = make_arguments(
        input_data.data(), sizeof(input_data), candidate_outputs);
    auto oracle_arguments = make_arguments(
        input_data.data(), sizeof(input_data), oracle_outputs);
    execute(candidate_entry, candidate_arguments);
    execute(oracle_entry, oracle_arguments);
    CHECK(candidate_outputs == oracle_outputs);
    for (auto field = uint32_t{0u}; field < 4u; field++) {
        for (auto lane = uint32_t{0u}; lane < storage_lane_count; lane++) {
            auto expected = lane < count ? input_data[lane * 4u + field] :
                                           -999.0f;
            CHECK(candidate_outputs[field][lane] == expected);
        }
    }

    struct AliasStorage {
        std::array<float, 96u> backing{};
        std::array<std::array<float, storage_lane_count>, 3u> outputs{};
    };
    auto initialize_alias_storage = []() noexcept {
        AliasStorage storage{};
        for (auto i = uint32_t{0u}; i < storage.backing.size(); i++) {
            storage.backing[i] = 2000.0f + static_cast<float>(i);
        }
        for (auto &output : storage.outputs) {
            output.fill(-777.0f);
        }
        return storage;
    };
    auto run_alias_case = [&](size_t source_offset,
                              size_t output_offset) {
        auto candidate_storage = initialize_alias_storage();
        auto oracle_storage = candidate_storage;
        auto make_alias_arguments = [&](AliasStorage &storage) {
            auto *source = storage.backing.data() + source_offset;
            auto *overlapping_output =
                storage.backing.data() + output_offset;
            return std::array<FallbackHostBufferView, 5u>{
                FallbackHostBufferView{
                    source,
                    storage_lane_count * 4u * sizeof(float)},
                FallbackHostBufferView{
                    overlapping_output,
                    storage_lane_count * sizeof(float)},
                FallbackHostBufferView{
                    storage.outputs[0u].data(),
                    sizeof(storage.outputs[0u])},
                FallbackHostBufferView{
                    storage.outputs[1u].data(),
                    sizeof(storage.outputs[1u])},
                FallbackHostBufferView{
                    storage.outputs[2u].data(),
                    sizeof(storage.outputs[2u])},
            };
        };
        auto candidate_alias_arguments =
            make_alias_arguments(candidate_storage);
        auto oracle_alias_arguments =
            make_alias_arguments(oracle_storage);
        execute(candidate_entry, candidate_alias_arguments);
        execute(oracle_entry, oracle_alias_arguments);
        CHECK(std::memcmp(
                  &candidate_storage, &oracle_storage,
                  sizeof(AliasStorage)) == 0);
        return true;
    };
    CHECK(run_alias_case(0u, 0u));
    CHECK(run_alias_case(8u, 10u));
    return true;
}

[[nodiscard]] bool run_interleaved_scalar_buffer_read_codegen() {
    for (auto width : {1u, 2u, 4u, 8u, 16u}) {
        if (!run_interleaved_scalar_buffer_read_codegen_width(width)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool run_sparse_lane_value_transpose_codegen() {
    static constexpr auto count = 13u;
    Kernel1D kernel = [](
                          BufferFloat2 input2, BufferFloat3 input3,
                          BufferFloat4 input4, BufferFloat2 output2,
                          BufferFloat3 output3,
                          BufferFloat4 output4) noexcept {
        auto index = dispatch_id().x;
        $if ((index & 1u) == 0u) {
            output2.write(index, input2.read(index));
            output3.write(index, input3.read(index));
            output4.write(index, input4.read(index));
        };
    };
    auto compile = [&](uint32_t width, bool disable,
                       luisa::string_view name) {
        ScopedEnvironmentVariable setting{
            "LUISA_SIMD_DISABLE_LANE_AFFINE_BUFFER",
            disable ? "1" : "0"};
        return compile_fallback_kernel(
            kernel.function()->function(), width, name,
            false, true);
    };
    std::array<luisa::float2, count> input2{};
    std::array<luisa::float3, count> input3{};
    std::array<luisa::float4, count> input4{};
    for (auto i = uint32_t{0u}; i < count; i++) {
        auto value = static_cast<float>(i);
        input2[i] = luisa::make_float2(
            value + 0.125f, value + 0.25f);
        input3[i] = luisa::make_float3(
            value + 1.0f, value + 2.0f, value + 3.0f);
        input4[i] = luisa::make_float4(
            value + 4.0f, value + 5.0f,
            value + 6.0f, value + 7.0f);
    }
    struct Outputs {
        std::array<luisa::float2, count> output2{};
        std::array<luisa::float3, count> output3{};
        std::array<luisa::float4, count> output4{};
    };
    static constexpr auto padding_sentinel = uint32_t{0x5aa55aa5u};
    auto execute = [&](const FallbackCompiledKernel &compiled,
                       uint32_t width, Outputs &outputs) {
        outputs.output2.fill(luisa::make_float2(-999.0f));
        outputs.output3.fill(luisa::make_float3(-999.0f));
        outputs.output4.fill(luisa::make_float4(-999.0f));
        if constexpr (sizeof(luisa::float3) == 4u * sizeof(float)) {
            for (auto &value : outputs.output3) {
                std::memcpy(
                    reinterpret_cast<std::byte *>(&value) +
                        3u * sizeof(float),
                    &padding_sentinel, sizeof(padding_sentinel));
            }
        }
        alignas(16) std::array<FallbackHostBufferView, 6u> arguments{
            FallbackHostBufferView{input2.data(), sizeof(input2)},
            FallbackHostBufferView{input3.data(), sizeof(input3)},
            FallbackHostBufferView{input4.data(), sizeof(input4)},
            FallbackHostBufferView{outputs.output2.data(),
                                   sizeof(outputs.output2)},
            FallbackHostBufferView{outputs.output3.data(),
                                   sizeof(outputs.output3)},
            FallbackHostBufferView{outputs.output4.data(),
                                   sizeof(outputs.output4)},
        };
        using Entry = void(
            const void *, void *, const FallbackPacketLaunchConfig *,
            uint32_t);
        auto entry = reinterpret_cast<Entry *>(compiled.entry);
        CHECK(entry != nullptr);
        auto config = launch_1d(count, 16u);
        for (auto first = uint32_t{0u}; first < 16u;
             first += width) {
            config.thread_index = first;
            entry(arguments.data(), nullptr, &config, width);
        }
        return true;
    };
    for (auto width : {1u, 2u, 4u, 8u, 16u}) {
        auto suffix = "_w" + std::to_string(width);
        auto candidate = compile(
            width, false,
            "fallback_sparse_lane_value_transpose" + suffix);
        auto oracle = compile(
            width, true,
            "fallback_sparse_lane_value_transpose_oracle" + suffix);
        CHECK(candidate.succeeded());
        CHECK(oracle.succeeded());
        auto expect_transpose = width >= 2u;
        CHECK(candidate.transposed_buffer_read_count ==
              (expect_transpose ? 3u : 0u));
        CHECK(candidate.transposed_buffer_write_count ==
              (expect_transpose ? 3u : 0u));
        CHECK(oracle.transposed_buffer_read_count == 0u);
        CHECK(oracle.transposed_buffer_write_count == 0u);
        if (expect_transpose) {
            CHECK(candidate.assembly.find("gather") ==
                  std::string::npos);
            CHECK(candidate.assembly.find("scatter") ==
                  std::string::npos);
        }
        Outputs candidate_outputs;
        Outputs oracle_outputs;
        CHECK(execute(candidate, width, candidate_outputs));
        CHECK(execute(oracle, width, oracle_outputs));
        for (auto i = uint32_t{0u}; i < count; i++) {
            auto even = (i & 1u) == 0u;
            auto expected2 = even ? input2[i] :
                                    luisa::make_float2(-999.0f);
            auto expected3 = even ? input3[i] :
                                    luisa::make_float3(-999.0f);
            auto expected4 = even ? input4[i] :
                                    luisa::make_float4(-999.0f);
            CHECK(luisa::all(
                candidate_outputs.output2[i] == expected2));
            CHECK(luisa::all(
                candidate_outputs.output3[i] == expected3));
            CHECK(luisa::all(
                candidate_outputs.output4[i] == expected4));
            CHECK(luisa::all(
                candidate_outputs.output2[i] ==
                oracle_outputs.output2[i]));
            CHECK(luisa::all(
                candidate_outputs.output3[i] ==
                oracle_outputs.output3[i]));
            CHECK(luisa::all(
                candidate_outputs.output4[i] ==
                oracle_outputs.output4[i]));
            if constexpr (sizeof(luisa::float3) ==
                          4u * sizeof(float)) {
                auto read_padding = [](const luisa::float3 &value) {
                    auto padding = uint32_t{0u};
                    std::memcpy(
                        &padding,
                        reinterpret_cast<const std::byte *>(&value) +
                            3u * sizeof(float),
                        sizeof(padding));
                    return padding;
                };
                CHECK(read_padding(candidate_outputs.output3[i]) ==
                      padding_sentinel);
                CHECK(read_padding(oracle_outputs.output3[i]) ==
                      padding_sentinel);
            }
        }
    }
    return true;
}

[[nodiscard]] bool run_paired_leaf_gather_ir() {
    static constexpr auto width = 8u;
    xir::Module xir_module;
    auto *kernel = xir_module.create_kernel();
    kernel->set_block_size(luisa::make_uint3(64u, 1u, 1u));
    auto *buffer_type = Type::buffer(Type::of<luisa::uint3>());
    auto *input = kernel->create_resource_argument(buffer_type);
    auto *entry = kernel->create_body_block();
    auto *dispatch_id = xir_module.create_dispatch_id();
    auto *zero = xir_module.create_constant_zero(Type::of<uint32_t>());
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *index = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero});
    static_cast<void>(builder.call(
        Type::of<luisa::uint3>(), xir::ResourceReadOp::BUFFER_READ,
        {input, index}));
    builder.return_void();
    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    CHECK(lowered.succeeded());

    auto make_ir = [&](bool enabled)
        -> luisa::optional<std::string> {
        auto context = luisa::make_unique<::llvm::LLVMContext>();
        auto module = luisa::make_unique<::llvm::Module>(
            enabled ? "paired-leaf-gather" :
                      "scalar-leaf-gather",
            *context);
        auto codegen = lower_schedule_to_llvm(
            *module, *lowered.function, width,
            enabled ? "fallback_paired_leaf_gather" :
                      "fallback_scalar_leaf_gather",
            false, {64u, 1u, 1u}, true, false, enabled);
        if (!codegen.succeeded() ||
            codegen.paired_leaf_gather_count !=
                (enabled ? 1u : 0u) ||
            ::llvm::verifyModule(*module, &::llvm::errs())) {
            return luisa::nullopt;
        }
        std::string text;
        ::llvm::raw_string_ostream stream{text};
        module->print(stream, nullptr);
        stream.flush();
        return luisa::optional<std::string>{std::move(text)};
    };
    auto paired = make_ir(true);
    auto ordinary = make_ir(false);
    CHECK(paired.has_value());
    CHECK(ordinary.has_value());
    CHECK(count_occurrences(
              *paired, "call <8 x i64> @llvm.masked.gather") == 1u);
    CHECK(count_occurrences(
              *paired, "call <8 x i32> @llvm.masked.gather") == 1u);
    CHECK(count_occurrences(
              *ordinary, "call <8 x i64> @llvm.masked.gather") == 0u);
    CHECK(count_occurrences(
              *ordinary, "call <8 x i32> @llvm.masked.gather") == 0u);
    {
        ScopedEnvironmentVariable disable_aos{
            "LUISA_SIMD_DISABLE_AOS_TRANSPOSE_GATHER", "1"};
        auto scalar_ordinary = make_ir(false);
        CHECK(scalar_ordinary.has_value());
        CHECK(count_occurrences(
                  *scalar_ordinary, "call <8 x i64> @llvm.masked.gather") == 0u);
        CHECK(count_occurrences(
                  *scalar_ordinary, "call <8 x i32> @llvm.masked.gather") == 3u);
    }
    return true;
}

[[nodiscard]] bool run_biased_narrow_buffer_gather_ir() {
    static constexpr auto width = 8u;
    static constexpr auto count = 13u;
    static constexpr auto input_count = 64u;
    static constexpr auto output_count = 16u;
    static constexpr auto sign_bias = uint32_t{1u} << 31u;
    for (auto index : std::array{
             0u, 1u, sign_bias - 1u, sign_bias,
             sign_bias + 1u, std::numeric_limits<uint32_t>::max()}) {
        auto biased = static_cast<int64_t>(
            static_cast<int32_t>(index ^ sign_bias));
        CHECK(static_cast<uint64_t>(
                  static_cast<int64_t>(sign_bias) + biased) == index);
        CHECK(static_cast<uint64_t>(
                  static_cast<int64_t>(sign_bias) * 4 + biased * 4) ==
              static_cast<uint64_t>(index) * 4u);
    }

    xir::Module xir_module;
    auto *kernel = xir_module.create_kernel();
    kernel->set_name("biased_narrow_buffer_gather");
    kernel->set_block_size(luisa::make_uint3(64u, 1u, 1u));
    auto *buffer_type = Type::buffer(Type::of<uint32_t>());
    auto *input = kernel->create_resource_argument(buffer_type);
    auto *output = kernel->create_resource_argument(buffer_type);
    auto *entry = kernel->create_body_block();
    auto *header = kernel->create_basic_block();
    auto *body = kernel->create_basic_block();
    auto *exit = kernel->create_basic_block();
    entry->set_name("entry");
    header->set_name("gather_loop_header");
    body->set_name("gather_loop_body");
    exit->set_name("exit");
    auto *dispatch_id = xir_module.create_dispatch_id();
    auto *zero = xir_module.create_constant_zero(Type::of<uint32_t>());
    auto *one = xir_module.create_constant_one(Type::of<uint32_t>());
    auto make_u32 = [&](uint32_t value) {
        return xir_module.create_constant(
            Type::of<uint32_t>(), &value);
    };
    auto *three = make_u32(3u);

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *dispatch_x = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero});
    auto *base_index = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_MUL,
        {dispatch_x, three});
    builder.br(header);

    builder.set_insertion_point(header);
    auto *iteration = builder.phi(Type::of<uint32_t>());
    auto *sum = builder.phi(Type::of<uint32_t>());
    auto *keep_going = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {iteration, three});
    builder.cond_br(keep_going, body, exit);

    builder.set_insertion_point(body);
    auto *read_index = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {base_index, iteration});
    auto *read = builder.call(
        Type::of<uint32_t>(), xir::ResourceReadOp::BUFFER_READ,
        {input, read_index});
    auto *next_sum = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {sum, read});
    auto *next_iteration = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {iteration, one});
    builder.br(header);

    builder.set_insertion_point(exit);
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {output, dispatch_x, sum});
    builder.return_void();
    iteration->add_incoming(zero, entry);
    iteration->add_incoming(next_iteration, body);
    sum->add_incoming(zero, entry);
    sum->add_incoming(next_sum, body);

    auto make_schedule = [&](uint32_t logical_width)
        -> luisa::optional<schedule::Function> {
        auto lowered = schedule::lower_xir_to_schedule(
            kernel, {.logical_warp_width = logical_width});
        if (!lowered.succeeded()) {
            std::cerr << diagnostics_text(lowered);
            return luisa::nullopt;
        }
        return std::move(*lowered.function);
    };
    auto schedule_w8 = make_schedule(width);
    auto schedule_w16 = make_schedule(16u);
    CHECK(schedule_w8.has_value());
    CHECK(schedule_w16.has_value());

    struct ModuleBundle {
        luisa::unique_ptr<::llvm::LLVMContext> context;
        luisa::unique_ptr<::llvm::Module> module;
        LLVMScheduleCodegenResult codegen;
        std::string name;
    };
    auto compile = [&](const schedule::Function &source,
                       uint32_t logical_width, bool enabled,
                       std::string name) {
        auto context = luisa::make_unique<::llvm::LLVMContext>();
        auto module = luisa::make_unique<::llvm::Module>(name, *context);
        auto codegen = lower_schedule_to_llvm(
            *module, source, logical_width, name, false,
            {64u, 1u, 1u}, true, true, false, 1u, true,
            false, false, false, {}, 0u, false, enabled);
        return ModuleBundle{
            std::move(context), std::move(module),
            std::move(codegen), std::move(name)};
    };
    auto candidate_w8 = compile(
        *schedule_w8, width, true,
        "fallback_biased_narrow_buffer_gather_w8");
    auto oracle_w8 = compile(
        *schedule_w8, width, false,
        "fallback_wide_buffer_gather_w8");
    auto candidate_w16 = compile(
        *schedule_w16, 16u, true,
        "fallback_split_biased_narrow_buffer_gather_w16");
    auto oracle_w16 = compile(
        *schedule_w16, 16u, false,
        "fallback_wide_buffer_gather_w16");
    CHECK(candidate_w8.codegen.succeeded());
    CHECK(oracle_w8.codegen.succeeded());
    CHECK(candidate_w16.codegen.succeeded());
    CHECK(oracle_w16.codegen.succeeded());
    CHECK(candidate_w8.codegen.biased_narrow_buffer_gather_count == 1u);
    CHECK(oracle_w8.codegen.biased_narrow_buffer_gather_count == 0u);
    CHECK(candidate_w16.codegen.biased_narrow_buffer_gather_count == 1u);
    CHECK(oracle_w16.codegen.biased_narrow_buffer_gather_count == 0u);
    CHECK(!::llvm::verifyModule(*candidate_w8.module, &::llvm::errs()));
    CHECK(!::llvm::verifyModule(*oracle_w8.module, &::llvm::errs()));
    CHECK(!::llvm::verifyModule(*candidate_w16.module, &::llvm::errs()));
    CHECK(!::llvm::verifyModule(*oracle_w16.module, &::llvm::errs()));

    auto module_ir = [](const ::llvm::Module &module) {
        std::string ir;
        ::llvm::raw_string_ostream stream{ir};
        module.print(stream, nullptr);
        stream.flush();
        return ir;
    };
    auto candidate_w8_ir = module_ir(*candidate_w8.module);
    auto oracle_w8_ir = module_ir(*oracle_w8.module);
    auto candidate_w16_ir = module_ir(*candidate_w16.module);
    auto oracle_w16_ir = module_ir(*oracle_w16.module);
    CHECK(candidate_w8_ir.find("buffer.narrow.gather.biased.base") !=
          std::string::npos);
    CHECK(candidate_w8_ir.find("buffer.narrow.gather.biased.index") !=
          std::string::npos);
    CHECK(candidate_w8_ir.find("i64 8589934592") !=
          std::string::npos);
    CHECK(candidate_w8_ir.find("<8 x i32>") != std::string::npos);
    CHECK(candidate_w8_ir.find("@llvm.masked.gather.v8i32") !=
          std::string::npos);
    CHECK(candidate_w8_ir.find("llvm.x86.") == std::string::npos);
    CHECK(oracle_w8_ir.find("buffer.narrow.gather") ==
          std::string::npos);
    CHECK(oracle_w8_ir.find("zext <8 x i32>") !=
          std::string::npos);
    CHECK(candidate_w16_ir.find(
              "buffer.narrow.gather.half.index") !=
          std::string::npos);
    CHECK(candidate_w16_ir.find(
              "buffer.narrow.gather.join") !=
          std::string::npos);
    CHECK(count_occurrences(
              candidate_w16_ir,
              "call <8 x i32> @llvm.masked.gather") == 2u);
    CHECK(candidate_w16_ir.find(
              "call <16 x i32> @llvm.masked.gather") ==
          std::string::npos);
    CHECK(candidate_w16_ir.find("llvm.x86.") ==
          std::string::npos);
    CHECK(oracle_w16_ir.find("buffer.narrow.gather") ==
          std::string::npos);
    CHECK(oracle_w16_ir.find("zext <16 x i32>") !=
          std::string::npos);

    LLVMJIT assembly_target;
    CHECK(assembly_target.succeeded());
    CHECK(!assembly_target.supports_native_biased_narrow_buffer_gather(
        1u));
    CHECK(!assembly_target.supports_native_biased_narrow_buffer_gather(
        2u));
    CHECK(!assembly_target.supports_native_biased_narrow_buffer_gather(
        4u));
    CHECK(assembly_target.supports_native_biased_narrow_buffer_gather(
              16u) ==
          assembly_target.supports_native_biased_narrow_buffer_gather(
              width));
    auto candidate_w8_assembly =
        assembly_target.emit_assembly_copy(*candidate_w8.module);
    auto oracle_w8_assembly =
        assembly_target.emit_assembly_copy(*oracle_w8.module);
    auto candidate_w16_assembly =
        assembly_target.emit_assembly_copy(*candidate_w16.module);
    auto oracle_w16_assembly =
        assembly_target.emit_assembly_copy(*oracle_w16.module);
    CHECK(!candidate_w8_assembly.empty());
    CHECK(!oracle_w8_assembly.empty());
    CHECK(!candidate_w16_assembly.empty());
    CHECK(!oracle_w16_assembly.empty());
    if (assembly_target.target_triple().starts_with("x86_64") &&
        assembly_target.supports_native_biased_narrow_buffer_gather(
            width)) {
        std::ranges::transform(
            candidate_w8_assembly, candidate_w8_assembly.begin(),
            [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
        std::ranges::transform(
            oracle_w8_assembly, oracle_w8_assembly.begin(),
            [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
        std::ranges::transform(
            candidate_w16_assembly, candidate_w16_assembly.begin(),
            [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
        std::ranges::transform(
            oracle_w16_assembly, oracle_w16_assembly.begin(),
            [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
        CHECK(candidate_w8_assembly.find("vpgatherdd") !=
              std::string::npos);
        CHECK(candidate_w8_assembly.find("vpgatherqd") ==
              std::string::npos);
        CHECK(oracle_w8_assembly.find("vpgatherqd") !=
              std::string::npos);
        CHECK(candidate_w16_assembly.find("vpgatherdd") !=
              std::string::npos);
        CHECK(candidate_w16_assembly.find("vpgatherqd") ==
              std::string::npos);
        CHECK(oracle_w16_assembly.find("vpgatherqd") !=
              std::string::npos);
    }

    std::array<uint32_t, input_count> input_values{};
    std::array<uint32_t, output_count> candidate_w8_output{};
    std::array<uint32_t, output_count> oracle_w8_output{};
    std::array<uint32_t, output_count> candidate_w16_output{};
    std::array<uint32_t, output_count> oracle_w16_output{};
    for (auto i = uint32_t{0u}; i < input_count; i++) {
        input_values[i] = i * 17u + 5u;
    }
    auto execute = [&](ModuleBundle &bundle,
                       uint32_t logical_width,
                       std::array<uint32_t, output_count> &result) {
        result.fill(0xdeadbeefu);
        LLVMJIT jit;
        if (!jit.succeeded() ||
            !jit.add_module(
                std::move(bundle.module),
                std::move(bundle.context))) {
            return false;
        }
        using Entry = void(
            const void *, void *, const FallbackPacketLaunchConfig *,
            uint32_t);
        auto function = reinterpret_cast<Entry *>(
            jit.lookup(bundle.name));
        if (function == nullptr) { return false; }
        alignas(16) std::array<FallbackHostBufferView, 2u> arguments{
            FallbackHostBufferView{
                input_values.data(), sizeof(input_values)},
            FallbackHostBufferView{result.data(), sizeof(result)},
        };
        auto config = launch_1d(count, 64u);
        for (auto first = uint32_t{0u}; first < count;
             first += logical_width) {
            config.thread_index = first;
            auto active = std::min(logical_width, count - first);
            function(
                arguments.data(), nullptr, &config, active);
        }
        return true;
    };
    CHECK(execute(candidate_w8, width, candidate_w8_output));
    CHECK(execute(oracle_w8, width, oracle_w8_output));
    CHECK(execute(candidate_w16, 16u, candidate_w16_output));
    CHECK(execute(oracle_w16, 16u, oracle_w16_output));
    for (auto i = uint32_t{0u}; i < count; i++) {
        auto expected = input_values[i * 3u] +
                        input_values[i * 3u + 1u] +
                        input_values[i * 3u + 2u];
        CHECK(candidate_w8_output[i] == expected);
        CHECK(oracle_w8_output[i] == expected);
        CHECK(candidate_w16_output[i] == expected);
        CHECK(oracle_w16_output[i] == expected);
    }
    for (auto i = count; i < output_count; i++) {
        CHECK(candidate_w8_output[i] == 0xdeadbeefu);
        CHECK(oracle_w8_output[i] == 0xdeadbeefu);
        CHECK(candidate_w16_output[i] == 0xdeadbeefu);
        CHECK(oracle_w16_output[i] == 0xdeadbeefu);
    }
    return true;
}

[[nodiscard]] float pow_integer_reference(
    float base, int32_t exponent) noexcept {
    auto negative = exponent < 0;
    auto magnitude = negative ?
                         uint32_t{0u} - static_cast<uint32_t>(exponent) :
                         static_cast<uint32_t>(exponent);
    auto factor = negative ? 1.0f / base : base;
    auto result = 1.0f;
    while (magnitude != 0u) {
        if ((magnitude & 1u) != 0u) { result *= factor; }
        magnitude >>= 1u;
        factor *= factor;
    }
    return result;
}

[[nodiscard]] bool run_integer_rotate_and_pow_codegen_width(
    uint32_t width) {
    static constexpr auto count = 13u;
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("integer_rotate_and_pow");
    kernel->set_block_size(luisa::make_uint3(64u, 1u, 1u));
    auto *uint_buffer = Type::buffer(Type::of<uint32_t>());
    auto *int_buffer = Type::buffer(Type::of<int32_t>());
    auto *float_buffer = Type::buffer(Type::of<float>());
    auto *uint2_buffer = Type::buffer(Type::of<luisa::uint2>());
    auto *values_argument = kernel->create_resource_argument(uint_buffer);
    auto *shifts_argument = kernel->create_resource_argument(uint_buffer);
    auto *bases_argument = kernel->create_resource_argument(float_buffer);
    auto *exponents_argument = kernel->create_resource_argument(int_buffer);
    auto *rotates_argument = kernel->create_resource_argument(uint2_buffer);
    auto *powers_argument = kernel->create_resource_argument(float_buffer);
    auto *entry = kernel->create_body_block();
    auto *dispatch_id = module.create_dispatch_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *index = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero});
    auto *value = builder.call(
        Type::of<uint32_t>(), xir::ResourceReadOp::BUFFER_READ,
        {values_argument, index});
    auto *shift = builder.call(
        Type::of<uint32_t>(), xir::ResourceReadOp::BUFFER_READ,
        {shifts_argument, index});
    auto *base = builder.call(
        Type::of<float>(), xir::ResourceReadOp::BUFFER_READ,
        {bases_argument, index});
    auto *exponent = builder.call(
        Type::of<int32_t>(), xir::ResourceReadOp::BUFFER_READ,
        {exponents_argument, index});
    auto *rotated_left = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ROTATE_LEFT,
        {value, shift});
    auto *rotated_right = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ROTATE_RIGHT,
        {value, shift});
    auto *rotate_pair = builder.call(
        Type::of<luisa::uint2>(), xir::ArithmeticOp::AGGREGATE,
        {rotated_left, rotated_right});
    auto *power = builder.call(
        Type::of<float>(), xir::ArithmeticOp::POW_INT,
        {base, exponent});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {rotates_argument, index, rotate_pair});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {powers_argument, index, power});
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return false;
    }
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto llvm_module = luisa::make_unique<::llvm::Module>(
        "simd-integer-rotate-and-pow", *context);
    auto name = std::string{"fallback_integer_rotate_and_pow_w"} +
                std::to_string(width);
    auto codegen = lower_schedule_to_llvm(
        *llvm_module, *lowered.function, width, name,
        false, {64u, 1u, 1u});
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    CHECK(codegen.argument_buffer_size ==
          6u * sizeof(FallbackHostBufferView));
    CHECK(!::llvm::verifyModule(*llvm_module, &::llvm::errs()));

    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    llvm_module->print(stream, nullptr);
    stream.flush();
    auto vector_suffix = "v" + std::to_string(width);
    CHECK(ir.find("@llvm.fshl." + vector_suffix + "i32") !=
          std::string::npos);
    CHECK(ir.find("@llvm.fshr." + vector_suffix + "i32") !=
          std::string::npos);
    auto helper_name =
        "@luisa.simd.pow_int.s32.f32.v" + std::to_string(width);
    auto helper_reference = ir.find(helper_name);
    CHECK(helper_reference != std::string::npos);
    auto helper_begin = ir.find("define private", helper_reference);
    CHECK(helper_begin != std::string::npos);
    auto helper_header_end = ir.find('\n', helper_begin);
    CHECK(helper_header_end != std::string::npos);
    CHECK(luisa::string_view{ir}.substr(
                                  helper_begin, helper_header_end - helper_begin)
              .find(helper_name) != luisa::string_view::npos);
    auto helper_end = ir.find("\n}", helper_begin);
    CHECK(helper_end != std::string::npos);
    auto helper_ir = luisa::string_view{ir}.substr(
        helper_begin, helper_end + 2u - helper_begin);
    CHECK(helper_ir.find("extractelement") == luisa::string_view::npos);
    CHECK(helper_ir.find("insertelement") == luisa::string_view::npos);
    CHECK(helper_ir.find("fmul <" + std::to_string(width) +
                         " x float>") != luisa::string_view::npos);
    CHECK(helper_ir.find("lshr <" + std::to_string(width) +
                         " x i32>") != luisa::string_view::npos);
    CHECK(helper_ir.find("@llvm.vector.reduce.or." + vector_suffix +
                         "i1") != luisa::string_view::npos);
    CHECK(ir.find("llvm.x86.") == std::string::npos);
    CHECK(ir.find("llvm.aarch64.") == std::string::npos);
    CHECK(ir.find("llvm.arm.neon.") == std::string::npos);

    LLVMJIT jit{true};
    CHECK(jit.succeeded());
    auto assembly = jit.emit_assembly_copy(*llvm_module);
    luisa::transform(
        assembly.begin(), assembly.end(), assembly.begin(),
        [](unsigned char c) noexcept {
            return static_cast<char>(std::tolower(c));
        });
    CHECK(!assembly.empty());
    CHECK(assembly.find("powf") == std::string::npos);
    CHECK(jit.add_module(std::move(llvm_module), std::move(context)));
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(function != nullptr);
    CHECK(!jit.object().empty());
    CHECK(jit.object().find("powf") == std::string::npos);

    std::array<uint32_t, count + 16u> values{};
    std::array<uint32_t, count + 16u> shifts{};
    std::array<float, count + 16u> bases{};
    std::array<int32_t, count + 16u> exponents{};
    std::array<luisa::uint2, count + 16u> rotates{};
    std::array<float, count + 16u> powers{};
    for (auto i = uint32_t{0u}; i < values.size(); i++) {
        values[i] = 0x81234567u ^ (i * 0x01010101u);
        shifts[i] = i * 7u + 33u;
        bases[i] = i == count - 1u ?
                       -1.0f :
                       0.75f + static_cast<float>(i % 7u) * 0.125f;
        exponents[i] = i == count - 1u ?
                           std::numeric_limits<int32_t>::min() :
                           static_cast<int32_t>(i % 9u) - 4;
        rotates[i] = luisa::make_uint2(0xdeadbeefu);
        powers[i] = -12345.0f;
    }
    alignas(16) std::array<FallbackHostBufferView, 6u> arguments{
        FallbackHostBufferView{values.data(), sizeof(values)},
        FallbackHostBufferView{shifts.data(), sizeof(shifts)},
        FallbackHostBufferView{bases.data(), sizeof(bases)},
        FallbackHostBufferView{exponents.data(), sizeof(exponents)},
        FallbackHostBufferView{rotates.data(), sizeof(rotates)},
        FallbackHostBufferView{powers.data(), sizeof(powers)},
    };
    auto config = launch_1d(count, 64u);
    for (auto first = uint32_t{0u}; first < count; first += width) {
        config.thread_index = first;
        function(arguments.data(), nullptr, &config, width);
    }
    for (auto i = uint32_t{0u}; i < count; i++) {
        CHECK(rotates[i].x ==
              std::rotl(values[i], static_cast<int>(shifts[i])));
        CHECK(rotates[i].y ==
              std::rotr(values[i], static_cast<int>(shifts[i])));
        CHECK(luisa::bit_cast<uint32_t>(powers[i]) ==
              luisa::bit_cast<uint32_t>(
                  pow_integer_reference(bases[i], exponents[i])));
    }
    for (auto i = count; i < values.size(); i++) {
        CHECK(luisa::all(
            rotates[i] == luisa::make_uint2(0xdeadbeefu)));
        CHECK(powers[i] == -12345.0f);
    }
    return true;
}

[[nodiscard]] bool run_integer_rotate_and_pow_codegen() {
    for (auto width : {1u, 2u, 4u, 8u, 16u}) {
        if (!run_integer_rotate_and_pow_codegen_width(width)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool run_faceforward_codegen() {
    static constexpr auto width = 8u;
    static constexpr auto count = 13u;
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("faceforward");
    auto *buffer_type = Type::buffer(Type::of<luisa::float3>());
    auto *normal_argument = kernel->create_resource_argument(buffer_type);
    auto *incident_argument = kernel->create_resource_argument(buffer_type);
    auto *reference_argument = kernel->create_resource_argument(buffer_type);
    auto *output_argument = kernel->create_resource_argument(buffer_type);
    auto *entry_block = kernel->create_body_block();
    auto *dispatch_id = module.create_dispatch_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry_block);
    auto *index = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero});
    auto *normal = builder.call(
        Type::of<luisa::float3>(), xir::ResourceReadOp::BUFFER_READ,
        {normal_argument, index});
    auto *incident = builder.call(
        Type::of<luisa::float3>(), xir::ResourceReadOp::BUFFER_READ,
        {incident_argument, index});
    auto *reference = builder.call(
        Type::of<luisa::float3>(), xir::ResourceReadOp::BUFFER_READ,
        {reference_argument, index});
    auto *result = builder.call(
        Type::of<luisa::float3>(), xir::ArithmeticOp::FACEFORWARD,
        {normal, incident, reference});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {output_argument, index, result});
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return false;
    }
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto llvm_module = luisa::make_unique<::llvm::Module>(
        "simd-faceforward", *context);
    auto name = std::string{"fallback_faceforward"};
    auto codegen = lower_schedule_to_llvm(
        *llvm_module, *lowered.function, width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    CHECK(codegen.argument_buffer_size ==
          4u * sizeof(FallbackHostBufferView));
    CHECK(!::llvm::verifyModule(*llvm_module, &::llvm::errs()));
    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    llvm_module->print(stream, nullptr);
    stream.flush();
    CHECK(count_occurrences(ir, "fcmp olt <8 x float>") == 1u);
    CHECK(count_occurrences(ir, "select <8 x i1>") >= 3u);
    CHECK(count_occurrences(ir, "fneg <8 x float>") == 3u);
    CHECK(ir.find("llvm.x86.") == std::string::npos);
    CHECK(ir.find("llvm.aarch64.") == std::string::npos);
    CHECK(ir.find("llvm.arm.neon.") == std::string::npos);

    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(llvm_module), std::move(context)));
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(function != nullptr);
    std::array<luisa::float3, count> normals{};
    std::array<luisa::float3, count> incidents{};
    std::array<luisa::float3, count> references{};
    std::array<luisa::float3, count> output{};
    for (auto i = uint32_t{0u}; i < count; i++) {
        normals[i] = luisa::make_float3(
            static_cast<float>(i) + 0.25f,
            1.0f - static_cast<float>(i) * 0.125f,
            -0.75f);
        incidents[i] = luisa::make_float3(
            (i & 1u) == 0u ? -1.0f : 1.0f, 0.0f, 0.0f);
        references[i] = luisa::make_float3(1.0f, 0.0f, 0.0f);
        output[i] = luisa::make_float3(1234.0f);
    }
    alignas(16) std::array<FallbackHostBufferView, 4u> arguments{
        FallbackHostBufferView{normals.data(), sizeof(normals)},
        FallbackHostBufferView{incidents.data(), sizeof(incidents)},
        FallbackHostBufferView{references.data(), sizeof(references)},
        FallbackHostBufferView{output.data(), sizeof(output)},
    };
    auto config = launch_1d(count, 16u);
    for (auto first = uint32_t{0u}; first < 16u; first += width) {
        config.thread_index = first;
        function(arguments.data(), nullptr, &config, width);
    }
    for (auto i = uint32_t{0u}; i < count; i++) {
        auto expected = (i & 1u) == 0u ? normals[i] : -normals[i];
        CHECK(output[i].x == expected.x);
        CHECK(output[i].y == expected.y);
        CHECK(output[i].z == expected.z);
    }
    return true;
}

[[nodiscard]] luisa::optional<schedule::Function>
make_lane_affine_buffer_schedule(uint32_t width) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("lane_affine_buffer");
    kernel->set_block_size(luisa::make_uint3(64u, 1u, 1u));
    auto *buffer_type = Type::buffer(Type::of<float>());
    auto *lhs = kernel->create_resource_argument(buffer_type);
    auto *rhs = kernel->create_resource_argument(buffer_type);
    auto *output = kernel->create_resource_argument(buffer_type);
    auto *entry = kernel->create_body_block();
    auto *dispatch_id = module.create_dispatch_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    uint32_t two_value = 2u;
    uint32_t five_value = 5u;
    uint32_t nine_value = 9u;
    auto *two = module.create_constant(
        Type::of<uint32_t>(), &two_value);
    auto *five = module.create_constant(
        Type::of<uint32_t>(), &five_value);
    auto *nine = module.create_constant(
        Type::of<uint32_t>(), &nine_value);
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *column = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero});
    auto *row = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, one});
    auto *lhs_row = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_MUL,
        {row, five});
    auto *lhs_index = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {lhs_row, two});
    auto *rhs_row = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_MUL,
        {two, nine});
    auto *rhs_index = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {rhs_row, column});
    auto *output_row = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_MUL,
        {row, nine});
    auto *output_index = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {output_row, column});
    auto *a = builder.call(
        Type::of<float>(), xir::ResourceReadOp::BUFFER_READ,
        {lhs, lhs_index});
    auto *b = builder.call(
        Type::of<float>(), xir::ResourceReadOp::BUFFER_READ,
        {rhs, rhs_index});
    auto *product = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_MUL, {a, b});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {output, output_index, product});
    builder.return_void();
    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

[[nodiscard]] bool run_lane_affine_buffer_codegen() {
    static constexpr auto width = 8u;
    static constexpr auto count = 9u;
    auto schedule_function =
        make_lane_affine_buffer_schedule(width);
    CHECK(schedule_function.has_value());

    auto check_packet_wrapper_attributes = [&](
                                               bool enabled) {
        auto context = luisa::make_unique<::llvm::LLVMContext>();
        auto module = luisa::make_unique<::llvm::Module>(
            enabled ? "simd-packet-wrapper-attributes" :
                      "simd-packet-wrapper-attributes-disabled",
            *context);
        auto codegen = lower_schedule_to_llvm(
            *module, *schedule_function, width,
            enabled ? "fallback_packet_wrapper_attributes" :
                      "fallback_packet_wrapper_attributes_disabled",
            false, {64u, 1u, 1u}, true, true, false, 1u, true,
            true, true, true);
        CHECK(codegen.succeeded());
        CHECK(codegen.packet_batch_entry != nullptr);
        CHECK(codegen.block_batch_entry != nullptr);
        for (auto *wrapper : {codegen.packet_batch_entry,
                              codegen.block_batch_entry}) {
            CHECK(wrapper->hasParamAttribute(
                      0u, ::llvm::Attribute::NoAlias) == enabled);
            CHECK(wrapper->hasParamAttribute(
                      0u, ::llvm::Attribute::ReadOnly) == enabled);
            CHECK(wrapper->hasParamAttribute(
                      2u, ::llvm::Attribute::NoAlias) == enabled);
            CHECK(wrapper->hasParamAttribute(
                      2u, ::llvm::Attribute::NonNull) == enabled);
            CHECK(!wrapper->hasParamAttribute(
                2u, ::llvm::Attribute::ReadOnly));
        }
        CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));
        return true;
    };
    CHECK(check_packet_wrapper_attributes(true));
    {
        ScopedEnvironmentVariable disable_attributes{
            "LUISA_SIMD_DISABLE_PACKET_ABI_ALIAS_ATTRIBUTES", "1"};
        CHECK(check_packet_wrapper_attributes(false));
    }

    struct ModuleBundle {
        luisa::unique_ptr<::llvm::LLVMContext> context;
        luisa::unique_ptr<::llvm::Module> module;
        LLVMScheduleCodegenResult codegen;
    };
    auto make_module = [&](luisa::string_view module_name,
                           luisa::string_view entry_name,
                           bool enable_lane_affine) {
        auto context = luisa::make_unique<::llvm::LLVMContext>();
        auto module = luisa::make_unique<::llvm::Module>(
            std::string{module_name}, *context);
        auto codegen = lower_schedule_to_llvm(
            *module, *schedule_function, width, entry_name,
            false, {64u, 1u, 1u}, true,
            enable_lane_affine);
        return ModuleBundle{
            std::move(context), std::move(module),
            std::move(codegen)};
    };

    auto enabled_bundle = make_module(
        "simd-lane-affine-buffer",
        "fallback_lane_affine_buffer", true);
    CHECK(enabled_bundle.codegen.succeeded());
    CHECK(enabled_bundle.codegen.uniform_buffer_broadcast_count == 1u);
    CHECK(enabled_bundle.codegen.contiguous_buffer_read_count == 1u);
    CHECK(enabled_bundle.codegen.contiguous_buffer_write_count == 1u);
    CHECK(!::llvm::verifyModule(
        *enabled_bundle.module, &::llvm::errs()));
    std::string enabled_ir;
    ::llvm::raw_string_ostream enabled_stream{enabled_ir};
    enabled_bundle.module->print(enabled_stream, nullptr);
    enabled_stream.flush();
    CHECK(enabled_ir.find("llvm.masked.load") != std::string::npos);
    CHECK(enabled_ir.find("llvm.masked.store") != std::string::npos);
    CHECK(enabled_ir.find("llvm.masked.gather") == std::string::npos);
    CHECK(enabled_ir.find("llvm.masked.scatter") == std::string::npos);

    auto assembly_bundle = make_module(
        "simd-lane-affine-assembly",
        "fallback_lane_affine_assembly", true);
    CHECK(assembly_bundle.codegen.succeeded());
    LLVMJIT assembly_target;
    CHECK(assembly_target.succeeded());
    auto assembly = assembly_target.emit_assembly(
        std::move(assembly_bundle.module),
        std::move(assembly_bundle.context));
    CHECK(!assembly.empty());
    CHECK(assembly.find("gather") == std::string::npos);
    CHECK(assembly.find("scatter") == std::string::npos);

    auto disabled_bundle = make_module(
        "simd-lane-affine-disabled",
        "fallback_lane_affine_disabled", false);
    CHECK(disabled_bundle.codegen.succeeded());
    CHECK(disabled_bundle.codegen.uniform_buffer_broadcast_count == 1u);
    CHECK(disabled_bundle.codegen.contiguous_buffer_read_count == 0u);
    CHECK(disabled_bundle.codegen.contiguous_buffer_write_count == 0u);
    std::string disabled_ir;
    ::llvm::raw_string_ostream disabled_stream{disabled_ir};
    disabled_bundle.module->print(disabled_stream, nullptr);
    disabled_stream.flush();
    CHECK(disabled_ir.find("llvm.masked.gather") != std::string::npos);
    CHECK(disabled_ir.find("llvm.masked.scatter") != std::string::npos);

    std::array<float, 5u> lhs{};
    std::array<float, 45u> rhs{};
    std::array<float, count> output{};
    for (auto i = size_t{0u}; i < lhs.size(); i++) {
        lhs[i] = static_cast<float>(i + 1u);
    }
    for (auto i = size_t{0u}; i < rhs.size(); i++) {
        rhs[i] = static_cast<float>(i) * 0.25f - 3.0f;
    }
    output.fill(-1234.0f);
    alignas(16) std::array<FallbackHostBufferView, 3u> arguments{
        FallbackHostBufferView{lhs.data(), sizeof(lhs)},
        FallbackHostBufferView{rhs.data(), sizeof(rhs)},
        FallbackHostBufferView{output.data(), sizeof(output)},
    };
    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(
        std::move(enabled_bundle.module),
        std::move(enabled_bundle.context)));
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(
        jit.lookup("fallback_lane_affine_buffer"));
    CHECK(function != nullptr);
    auto config = launch_1d(count, 64u);
    for (auto first = uint32_t{0u}; first < 16u; first += width) {
        config.thread_index = first;
        function(arguments.data(), nullptr, &config, width);
    }
    for (auto i = size_t{0u}; i < output.size(); i++) {
        CHECK(output[i] == lhs[2u] * rhs[18u + i]);
    }

    auto w2_schedule = make_lane_affine_buffer_schedule(2u);
    CHECK(w2_schedule.has_value());
    auto w2_context = luisa::make_unique<::llvm::LLVMContext>();
    auto w2_module = luisa::make_unique<::llvm::Module>(
        "simd-lane-affine-w2-policy", *w2_context);
    auto w2_codegen = lower_schedule_to_llvm(
        *w2_module, *w2_schedule, 2u,
        "fallback_lane_affine_w2_policy",
        false, {64u, 1u, 1u}, true, true);
    CHECK(w2_codegen.succeeded());
    CHECK(w2_codegen.contiguous_buffer_read_count == 0u);
    CHECK(w2_codegen.contiguous_buffer_write_count == 0u);
    std::string w2_ir;
    ::llvm::raw_string_ostream w2_stream{w2_ir};
    w2_module->print(w2_stream, nullptr);
    w2_stream.flush();
    CHECK(w2_ir.find("llvm.masked.gather") != std::string::npos);
    CHECK(w2_ir.find("llvm.masked.scatter") != std::string::npos);

    Kernel1D sparse_kernel = [](BufferFloat input,
                                BufferFloat result) noexcept {
        auto lane = dispatch_id().x;
        $if ((lane & 1u) != 0u) {
            auto index = lane - 1u;
            result.write(index, input.read(index));
        };
    };
    auto sparse = compile_fallback_kernel(
        sparse_kernel.function()->function(), width,
        "fallback_lane_affine_sparse_cohort");
    CHECK(sparse.succeeded());
    CHECK(sparse.contiguous_buffer_read_count == 1u);
    CHECK(sparse.contiguous_buffer_write_count == 1u);
    std::array<float, width> sparse_input{};
    std::array<float, width> sparse_output{};
    for (auto i = size_t{0u}; i < width; i++) {
        sparse_input[i] = static_cast<float>(i) + 0.25f;
    }
    sparse_output.fill(-777.0f);
    alignas(16) std::array<FallbackHostBufferView, 2u> sparse_arguments{
        FallbackHostBufferView{sparse_input.data(), sizeof(sparse_input)},
        FallbackHostBufferView{sparse_output.data(), sizeof(sparse_output)},
    };
    auto sparse_entry = reinterpret_cast<Entry *>(sparse.entry);
    CHECK(sparse_entry != nullptr);
    auto sparse_config = launch_1d(width, 64u);
    sparse_entry(
        sparse_arguments.data(), nullptr, &sparse_config, width);
    for (auto i = size_t{0u}; i < width; i++) {
        auto expected = (i & 1u) == 0u ?
                            sparse_input[i] :
                            -777.0f;
        CHECK(sparse_output[i] == expected);
    }
    return true;
}

[[nodiscard]] bool run_flat_packet_buffer_codegen() {
    using Entry = void(const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    constexpr uint32_t count = 81u;
    for (auto width : {4u, 8u, 16u}) {
        for (auto columns : {32, 33}) {
            for (auto sparse : {false, true}) {
                xir::Module source;
                auto *kernel = source.create_kernel();
                kernel->set_block_size(luisa::make_uint3(64u, 1u, 1u));
                auto *buffer_type = Type::buffer(Type::of<float>());
                auto *a = kernel->create_resource_argument(buffer_type);
                auto *b = kernel->create_resource_argument(buffer_type);
                auto *c = kernel->create_resource_argument(buffer_type);
                auto *entry = kernel->create_body_block();
                auto *body = kernel->create_basic_block();
                auto *exit = kernel->create_basic_block();
                xir::XIRBuilder builder;
                builder.set_insertion_point(entry);
                auto *zero = source.create_constant_zero(Type::of<uint32_t>());
                auto *x = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT, {source.create_dispatch_id(), zero});
                if (sparse) {
                    auto *odd = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
                                             {x, source.create_constant_one(Type::of<uint32_t>())});
                    auto *condition = builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_NOT_EQUAL, {odd, zero});
                    builder.cond_br(condition, body, exit);
                } else {
                    builder.br(body);
                }
                builder.set_insertion_point(body);
                auto *index = builder.static_cast_(Type::of<int64_t>(), x);
                auto columns_i64 = static_cast<int64_t>(columns);
                auto *divisor = source.create_constant(Type::of<int64_t>(), &columns_i64);
                auto *row = builder.call(Type::of<int64_t>(), xir::ArithmeticOp::BINARY_DIV, {index, divisor});
                auto *col = builder.call(Type::of<int64_t>(), xir::ArithmeticOp::BINARY_MOD, {index, divisor});
                auto *lhs = builder.call(Type::of<float>(), xir::ResourceReadOp::BUFFER_READ, {a, builder.static_cast_(Type::of<uint64_t>(), row)});
                auto *rhs = builder.call(Type::of<float>(), xir::ResourceReadOp::BUFFER_READ, {b, builder.static_cast_(Type::of<uint64_t>(), col)});
                auto *product = builder.call(Type::of<float>(), xir::ArithmeticOp::BINARY_MUL, {lhs, rhs});
                builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {c, builder.static_cast_(Type::of<uint64_t>(), index), product});
                builder.br(exit);
                builder.set_insertion_point(exit);
                builder.return_void();
                auto lowered = schedule::lower_xir_to_schedule(kernel, {.logical_warp_width = width});
                CHECK(lowered.succeeded());
                for (auto enabled : {false, true}) {
                    auto context = luisa::make_unique<::llvm::LLVMContext>();
                    auto module = luisa::make_unique<::llvm::Module>("flat-packet-buffer", *context);
                    auto codegen = lower_schedule_to_llvm(*module, *lowered.function, width, "flat_packet_buffer",
                                                          false, {64u, 1u, 1u}, enabled, enabled);
                    CHECK(codegen.succeeded());
                    CHECK(codegen.uniform_buffer_broadcast_count == (enabled && columns == 32 ? 1u : 0u));
                    CHECK(codegen.contiguous_buffer_read_count == (enabled && columns == 32 ? 1u : 0u));
                    CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));
                    LLVMJIT jit;
                    CHECK(jit.succeeded());
                    CHECK(jit.add_module(std::move(module), std::move(context)));
                    auto function = reinterpret_cast<Entry *>(jit.lookup("flat_packet_buffer"));
                    CHECK(function != nullptr);
                    std::array<float, 3u> lhs{0.5f, 1.25f, -2.0f};
                    std::array<float, 33u> rhs{};
                    std::array<float, count + 2u> output{};
                    output.fill(-777.0f);
                    for (auto i = size_t{0u}; i < rhs.size(); i++) { rhs[i] = static_cast<float>(i) * 0.25f - 3.0f; }
                    alignas(16) std::array<FallbackHostBufferView, 3u> arguments{
                        FallbackHostBufferView{lhs.data(), sizeof(lhs)},
                        FallbackHostBufferView{rhs.data(), sizeof(rhs)},
                        FallbackHostBufferView{output.data() + 1u, count * sizeof(float)},
                    };
                    auto config = launch_1d(count, 64u);
                    for (uint32_t first = 0u; first < count; first += width) {
                        config.block_id[0u] = first / 64u;
                        config.thread_index = first % 64u;
                        function(arguments.data(), nullptr, &config, width);
                    }
                    CHECK(output.front() == -777.0f && output.back() == -777.0f);
                    for (uint32_t i = 0u; i < count; i++) {
                        auto expected = sparse && i % 2u == 0u ? -777.0f : lhs[i / columns] * rhs[i % columns];
                        CHECK(output[i + 1u] == expected);
                    }
                }
            }
        }
    }
    return true;
}

[[nodiscard]] luisa::optional<schedule::Function>
make_uniform_buffer_broadcast_schedule(
    uint32_t width, bool volatile_read) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name(volatile_read ?
                         "volatile_uniform_buffer_read" :
                         "uniform_buffer_broadcast");
    auto *buffer_type = Type::buffer(Type::of<uint32_t>());
    auto *input = kernel->create_resource_argument(buffer_type);
    auto *output = kernel->create_resource_argument(buffer_type);
    auto *uniform_index = kernel->create_value_argument(
        Type::of<uint32_t>());
    auto *entry = kernel->create_body_block();
    auto *dispatch_id = module.create_dispatch_id();
    auto *lane = module.create_warp_lane_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *output_index = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero});
    auto read_op = volatile_read ?
                       xir::ResourceReadOp::BUFFER_VOLATILE_READ :
                       xir::ResourceReadOp::BUFFER_READ;
    auto *argument_read = builder.call(
        Type::of<uint32_t>(), read_op,
        {input, uniform_index});
    auto *cohort_index = builder.call(
        Type::of<uint32_t>(),
        xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE,
        {lane});
    auto *cohort_read = builder.call(
        Type::of<uint32_t>(), read_op,
        {input, cohort_index});
    auto *sum = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {argument_read, cohort_read});
    auto *result = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {sum, output_index});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {output, output_index, result});
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

[[nodiscard]] bool run_uniform_buffer_broadcast_codegen() {
    static constexpr auto width = 8u;
    static constexpr auto count = 11u;
    auto schedule_function =
        make_uniform_buffer_broadcast_schedule(width, false);
    CHECK(schedule_function.has_value());

    struct ModuleBundle {
        luisa::unique_ptr<::llvm::LLVMContext> context;
        luisa::unique_ptr<::llvm::Module> module;
        LLVMScheduleCodegenResult codegen;
    };
    auto make_module = [&](const schedule::Function &source,
                           luisa::string_view module_name,
                           luisa::string_view entry_name,
                           bool enable_broadcast) {
        auto context = luisa::make_unique<::llvm::LLVMContext>();
        auto module = luisa::make_unique<::llvm::Module>(
            std::string{module_name}, *context);
        auto codegen = lower_schedule_to_llvm(
            *module, source, width, entry_name,
            false, {}, enable_broadcast);
        return ModuleBundle{
            std::move(context), std::move(module),
            std::move(codegen)};
    };

    auto enabled_bundle = make_module(
        *schedule_function,
        "simd-uniform-buffer-broadcast",
        "fallback_uniform_buffer_broadcast", true);
    auto &enabled = enabled_bundle.codegen;
    auto &enabled_module = enabled_bundle.module;
    CHECK(enabled.succeeded());
    CHECK(enabled.argument_buffer_size == 48u);
    CHECK(enabled.uniform_buffer_broadcast_count == 2u);
    CHECK(enabled.contiguous_buffer_write_count == 1u);
    CHECK(!::llvm::verifyModule(*enabled_module, &::llvm::errs()));
    std::string enabled_ir;
    ::llvm::raw_string_ostream enabled_stream{enabled_ir};
    enabled_module->print(enabled_stream, nullptr);
    enabled_stream.flush();
    CHECK(enabled_ir.find("llvm.masked.gather") == std::string::npos);
    CHECK(enabled_ir.find("llvm.masked.load") == std::string::npos);
    CHECK(enabled_ir.find("llvm.masked.store") != std::string::npos);
    CHECK(enabled_ir.find("llvm.masked.scatter") == std::string::npos);

    auto use_site_schedule =
        make_uniform_buffer_broadcast_schedule(width, false);
    CHECK(use_site_schedule.has_value());
    auto annotated_read_count = size_t{0u};
    for (auto &block : use_site_schedule->blocks()) {
        for (auto &instruction : block.instructions) {
            if (instruction.opcode != schedule::Opcode::resource_read ||
                instruction.operands.size() != 2u) {
                continue;
            }
            auto *index = use_site_schedule->value(
                instruction.operands[1u]);
            if (index == nullptr ||
                index->origin != schedule::ValueOrigin::instruction) {
                continue;
            }
            index->value_class = schedule::ValueClass::varying;
            instruction.cohort_uniform_operand_index = 1u;
            annotated_read_count++;
        }
    }
    CHECK(annotated_read_count == 1u);
    auto assembly_bundle = make_module(
        *use_site_schedule,
        "simd-uniform-buffer-broadcast-assembly",
        "fallback_uniform_buffer_broadcast_assembly", true);
    CHECK(assembly_bundle.codegen.succeeded());
    LLVMJIT assembly_target;
    CHECK(assembly_target.succeeded());
    auto assembly = assembly_target.emit_assembly(
        std::move(assembly_bundle.module),
        std::move(assembly_bundle.context));
    CHECK(!assembly.empty());
    CHECK(assembly.find("gather") == std::string::npos);

    auto disabled_bundle = make_module(
        *schedule_function,
        "simd-uniform-buffer-gather",
        "fallback_uniform_buffer_gather", false);
    auto &disabled = disabled_bundle.codegen;
    auto &disabled_module = disabled_bundle.module;
    CHECK(disabled.succeeded());
    CHECK(disabled.uniform_buffer_broadcast_count == 0u);
    CHECK(!::llvm::verifyModule(*disabled_module, &::llvm::errs()));
    std::string disabled_ir;
    ::llvm::raw_string_ostream disabled_stream{disabled_ir};
    disabled_module->print(disabled_stream, nullptr);
    disabled_stream.flush();
    CHECK(count_occurrences(
              disabled_ir, "llvm.masked.gather") >= 2u);

    auto volatile_schedule =
        make_uniform_buffer_broadcast_schedule(width, true);
    CHECK(volatile_schedule.has_value());
    auto volatile_context =
        luisa::make_unique<::llvm::LLVMContext>();
    auto volatile_module = luisa::make_unique<::llvm::Module>(
        "simd-volatile-uniform-buffer-read",
        *volatile_context);
    auto volatile_codegen = lower_schedule_to_llvm(
        *volatile_module, *volatile_schedule, width,
        "fallback_volatile_uniform_buffer_read",
        false, {}, true);
    CHECK(volatile_codegen.succeeded());
    CHECK(volatile_codegen.uniform_buffer_broadcast_count == 0u);
    std::string volatile_ir;
    ::llvm::raw_string_ostream volatile_stream{volatile_ir};
    volatile_module->print(volatile_stream, nullptr);
    volatile_stream.flush();
    CHECK(count_occurrences(
              volatile_ir, "llvm.masked.gather") >= 2u);

    struct alignas(16) Arguments {
        FallbackHostBufferView input{};
        FallbackHostBufferView output{};
        uint32_t index{0u};
        std::array<std::byte, 12u> padding{};
    };
    static_assert(sizeof(Arguments) == 48u);
    std::array<uint32_t, 16u> input{};
    std::array<uint32_t, count> output{};
    for (auto i = uint32_t{0u}; i < input.size(); i++) {
        input[i] = 7u + i * 13u;
    }
    output.fill(0xdeadbeefu);
    Arguments arguments{
        .input = {input.data(), sizeof(input)},
        .output = {output.data(), sizeof(output)},
        .index = 5u,
    };
    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(
        std::move(enabled_module),
        std::move(enabled_bundle.context)));
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(
        jit.lookup("fallback_uniform_buffer_broadcast"));
    CHECK(function != nullptr);
    auto config = launch_1d(count, 16u);
    for (auto first = uint32_t{0u}; first < 16u; first += width) {
        config.thread_index = first;
        function(&arguments, nullptr, &config, width);
    }
    for (auto i = uint32_t{0u}; i < count; i++) {
        CHECK(output[i] == input[5u] + input[0u] + i);
    }
    return true;
}

[[nodiscard]] bool run_byte_buffer_uniform_broadcast_codegen() {
    static constexpr auto width = 8u;
    static constexpr auto count = 11u;
    auto make_schedule = [&](bool volatile_read) -> luisa::optional<schedule::Function> {
        xir::Module module;
        auto *kernel = module.create_kernel();
        kernel->set_name(volatile_read ?
                             "volatile_uniform_byte_buffer_read" :
                             "uniform_byte_buffer_broadcast");
        auto *byte_buf_type = Type::buffer(Type::of<void>());
        auto *out_buf_type = Type::buffer(Type::of<uint32_t>());
        auto *input = kernel->create_resource_argument(byte_buf_type);
        auto *output = kernel->create_resource_argument(out_buf_type);
        auto *byte_offset = kernel->create_value_argument(Type::of<uint32_t>());
        auto *entry = kernel->create_body_block();
        auto *dispatch_id = module.create_dispatch_id();
        auto *lane = module.create_warp_lane_id();
        auto *zero = module.create_constant_zero(Type::of<uint32_t>());
        xir::XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *output_index = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
            {dispatch_id, zero});
        auto read_op = volatile_read ?
                           xir::ResourceReadOp::BYTE_BUFFER_VOLATILE_READ :
                           xir::ResourceReadOp::BYTE_BUFFER_READ;
        auto *arg_read = builder.call(
            Type::of<uint32_t>(), read_op, {input, byte_offset});
        auto *cohort_offset = builder.call(
            Type::of<uint32_t>(),
            xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE,
            {lane});
        auto *cohort_read = builder.call(
            Type::of<uint32_t>(), read_op, {input, cohort_offset});
        auto *sum = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
            {arg_read, cohort_read});
        auto *result = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
            {sum, output_index});
        builder.call(
            xir::ResourceWriteOp::BUFFER_WRITE,
            {output, output_index, result});
        builder.return_void();
        auto lowered = schedule::lower_xir_to_schedule(
            kernel, {.logical_warp_width = width});
        if (!lowered.succeeded()) {
            std::cerr << diagnostics_text(lowered);
            return luisa::nullopt;
        }
        return std::move(*lowered.function);
    };

    auto schedule_fn = make_schedule(false);
    CHECK(schedule_fn.has_value());
    auto ctx = luisa::make_unique<::llvm::LLVMContext>();
    auto mod = luisa::make_unique<::llvm::Module>("simd-byte-buf-broadcast", *ctx);
    auto codegen = lower_schedule_to_llvm(
        *mod, *schedule_fn, width, "fallback_byte_buf_broadcast", false, {}, true);
    CHECK(codegen.succeeded());
    CHECK(codegen.uniform_buffer_broadcast_count == 2u);
    CHECK(!::llvm::verifyModule(*mod, &::llvm::errs()));
    std::string ir;
    ::llvm::raw_string_ostream ir_stream{ir};
    mod->print(ir_stream, nullptr);
    ir_stream.flush();
    CHECK(ir.find("llvm.masked.gather") == std::string::npos);

    auto vol_schedule = make_schedule(true);
    CHECK(vol_schedule.has_value());
    auto vol_ctx = luisa::make_unique<::llvm::LLVMContext>();
    auto vol_mod = luisa::make_unique<::llvm::Module>("simd-byte-buf-volatile", *vol_ctx);
    auto vol_codegen = lower_schedule_to_llvm(
        *vol_mod, *vol_schedule, width, "fallback_byte_buf_volatile", false, {}, true);
    CHECK(vol_codegen.succeeded());
    CHECK(vol_codegen.uniform_buffer_broadcast_count == 0u);

    // Execute with an intentionally unaligned byte offset (offset = 1) to verify align-1 safety.
    struct alignas(16) Args {
        FallbackHostBufferView input{};
        FallbackHostBufferView output{};
        uint32_t byte_offset{0u};
        std::array<std::byte, 12u> padding{};
    };
    std::array<uint8_t, 32u> raw_bytes{};
    for (auto i = size_t{0u}; i < raw_bytes.size(); i++) {
        raw_bytes[i] = static_cast<uint8_t>(i + 1u);
    }
    uint32_t expected_at_1 = 0u;
    uint32_t expected_at_0 = 0u;
    std::memcpy(&expected_at_1, raw_bytes.data() + 1u, sizeof(uint32_t));
    std::memcpy(&expected_at_0, raw_bytes.data() + 0u, sizeof(uint32_t));
    std::array<uint32_t, count> output{};
    output.fill(0xdeadbeefu);
    Args args{
        .input = {raw_bytes.data(), sizeof(raw_bytes)},
        .output = {output.data(), sizeof(output)},
        .byte_offset = 1u,
    };
    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(mod), std::move(ctx)));
    using Entry = void(const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(jit.lookup("fallback_byte_buf_broadcast"));
    CHECK(entry != nullptr);
    auto config = launch_1d(count, 16u);
    for (auto first = uint32_t{0u}; first < 16u; first += width) {
        config.thread_index = first;
        entry(&args, nullptr, &config, width);
    }
    for (auto i = size_t{0u}; i < count; i++) {
        CHECK(output[i] == expected_at_1 + expected_at_0 + static_cast<uint32_t>(i));
    }
    return true;
}

struct TexturePacketProbe {
    bool valid{true};
    uint32_t read_calls{0u};
    uint32_t write_calls{0u};
    uint32_t sample_calls{0u};
    uint32_t lane_count{0u};
    uint64_t read_mask{0u};
    uint64_t write_mask{0u};
    uint64_t varying_sample_mask{0u};
    uint64_t uniform_sample_mask{0u};
    std::array<uint32_t, 8u> x{};
    std::array<uint32_t, 8u> y{};
    std::array<uint32_t, 8u> z{};
};

void texture_packet_read_probe(
    void *texture, uint32_t level, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *x,
    const uint32_t *y, const uint32_t *z, void *values) {
    auto *probe = static_cast<TexturePacketProbe *>(texture);
    probe->read_calls++;
    probe->lane_count = lane_count;
    probe->read_mask = active_mask_bits;
    probe->valid &= level == 3u && lane_count == 8u;
    auto *components = static_cast<float *>(values);
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        if ((active_mask_bits & (uint64_t{1u} << lane)) == 0u) {
            continue;
        }
        probe->x[lane] = x[lane];
        probe->y[lane] = y[lane];
        probe->z[lane] = z[lane];
        for (auto component = uint32_t{0u}; component < 4u;
             component++) {
            components[component * lane_count + lane] =
                static_cast<float>(100u * component + x[lane]);
        }
    }
}

void texture_packet_write_probe(
    void *texture, uint32_t level, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *x,
    const uint32_t *y, const uint32_t *z, const void *values) {
    auto *probe = static_cast<TexturePacketProbe *>(texture);
    probe->write_calls++;
    probe->write_mask = active_mask_bits;
    probe->valid &= level == 3u && lane_count == 8u;
    auto *components = static_cast<const float *>(values);
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        if ((active_mask_bits & (uint64_t{1u} << lane)) == 0u) {
            continue;
        }
        probe->valid &= x[lane] == probe->x[lane] &&
                        y[lane] == probe->y[lane] &&
                        z[lane] == probe->z[lane];
        for (auto component = uint32_t{0u}; component < 4u;
             component++) {
            probe->valid &=
                components[component * lane_count + lane] ==
                static_cast<float>(100u * component + x[lane]);
        }
    }
}

struct NativeTexturePacketProbe {
    bool valid{true};
    uint32_t read_calls{0u};
    uint32_t write_calls{0u};
    uint32_t gathered_native_width{0u};
};

struct Byte4TexturePacketProbe {
    bool valid{true};
    uint32_t expected_width{0u};
    uint32_t write_calls{0u};
};

struct Int1TexturePacketProbe {
    bool valid{true};
    uint32_t expected_width{0u};
    uint32_t read_calls{0u};
    uint32_t write_calls{0u};
    uint64_t read_mask{0u};
    uint64_t write_mask{0u};
    uint32_t *pixels{nullptr};
};

using Half4PixelBits = std::array<uint16_t, 4u>;

struct Half4TexturePacketProbe {
    bool valid{true};
    uint32_t expected_width{0u};
    uint32_t read_calls{0u};
    uint32_t write_calls{0u};
    Half4PixelBits *pixels{nullptr};
    size_t pixel_count{0u};
};

struct alignas(16) Byte4TexturePacketArguments {
    FallbackHostBufferView source;
    FallbackHostTextureViewABI texture;
};

struct alignas(16) Int1TexturePacketArguments {
    FallbackHostTextureViewABI texture;
    FallbackHostBufferView output;
};

struct alignas(16) Half4TexturePacketArguments {
    FallbackHostTextureViewABI texture;
    FallbackHostBufferView source;
    FallbackHostBufferView output;
};

[[nodiscard]] float half_bits_to_float(uint16_t bits) noexcept {
    auto value = luisa::half{};
    std::memcpy(&value, &bits, sizeof(bits));
    return static_cast<float>(value);
}

[[nodiscard]] uint16_t float_to_half_bits(float value) noexcept {
    auto converted = luisa::half{value};
    auto bits = uint16_t{0u};
    std::memcpy(&bits, &converted, sizeof(bits));
    return bits;
}

void half4_texture_packet_read_probe(
    void *texture, uint32_t level, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *x,
    const uint32_t *y, const uint32_t *, void *values) {
    auto *probe = static_cast<Half4TexturePacketProbe *>(texture);
    probe->read_calls++;
    probe->valid &= level == 0u && lane_count == probe->expected_width;
    auto *components = static_cast<float *>(values);
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        if ((active_mask_bits & (uint64_t{1u} << lane)) == 0u) {
            continue;
        }
        probe->valid &= y[lane] == 0u;
        auto in_bounds = x[lane] < probe->pixel_count;
        for (auto component = uint32_t{0u}; component < 4u;
             component++) {
            components[component * lane_count + lane] =
                in_bounds ?
                    half_bits_to_float(
                        probe->pixels[x[lane]][component]) :
                    0.0f;
        }
    }
}

void half4_texture_packet_write_probe(
    void *texture, uint32_t level, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *x,
    const uint32_t *y, const uint32_t *, const void *values) {
    auto *probe = static_cast<Half4TexturePacketProbe *>(texture);
    probe->write_calls++;
    probe->valid &= level == 0u && lane_count == probe->expected_width;
    auto *components = static_cast<const float *>(values);
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        if ((active_mask_bits & (uint64_t{1u} << lane)) == 0u) {
            continue;
        }
        probe->valid &= y[lane] == 0u;
        if (x[lane] >= probe->pixel_count) { continue; }
        for (auto component = uint32_t{0u}; component < 4u;
             component++) {
            probe->pixels[x[lane]][component] = float_to_half_bits(
                components[component * lane_count + lane]);
        }
    }
}

void int1_texture_packet_read_probe(
    void *texture, uint32_t level, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *x,
    const uint32_t *y, const uint32_t *, void *values) {
    auto *probe = static_cast<Int1TexturePacketProbe *>(texture);
    probe->read_calls++;
    probe->read_mask = active_mask_bits;
    probe->valid &= level == 0u && lane_count == probe->expected_width;
    auto *components = static_cast<uint32_t *>(values);
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        if ((active_mask_bits & (uint64_t{1u} << lane)) == 0u) {
            continue;
        }
        probe->valid &= x[lane] < probe->expected_width && y[lane] == 0u;
        components[lane] = probe->pixels[x[lane]];
        components[lane_count + lane] = 0u;
        components[2u * lane_count + lane] = 0u;
        components[3u * lane_count + lane] = 0u;
    }
}

void int1_texture_packet_write_probe(
    void *texture, uint32_t level, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *x,
    const uint32_t *y, const uint32_t *, const void *values) {
    auto *probe = static_cast<Int1TexturePacketProbe *>(texture);
    probe->write_calls++;
    probe->write_mask = active_mask_bits;
    probe->valid &= level == 0u && lane_count == probe->expected_width;
    auto *components = static_cast<const uint32_t *>(values);
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        if ((active_mask_bits & (uint64_t{1u} << lane)) == 0u) {
            continue;
        }
        probe->valid &= x[lane] < probe->expected_width && y[lane] == 0u;
        probe->valid &= components[lane_count + lane] == 2u;
        probe->valid &= components[2u * lane_count + lane] == 3u;
        probe->valid &= components[3u * lane_count + lane] == 4u;
        probe->pixels[x[lane]] = components[lane];
    }
}

void byte4_texture_packet_write_probe(
    void *texture, uint32_t level, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *x,
    const uint32_t *y, const uint32_t *, const void *) {
    auto *probe = static_cast<Byte4TexturePacketProbe *>(texture);
    probe->write_calls++;
    probe->valid &= level == 0u;
    probe->valid &= lane_count == probe->expected_width;
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        if ((active_mask_bits & (uint64_t{1u} << lane)) == 0u) {
            continue;
        }
        probe->valid &= x[lane] == lane;
        probe->valid &= y[lane] == 0u;
    }
}

void native_texture_packet_read_probe(
    void *texture, uint32_t level, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *x,
    const uint32_t *y, const uint32_t *, void *values) {
    auto *probe = static_cast<NativeTexturePacketProbe *>(texture);
    probe->read_calls++;
    probe->valid &= level == 0u;
    auto *components = static_cast<float *>(values);
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        if ((active_mask_bits & (uint64_t{1u} << lane)) == 0u) {
            continue;
        }
        for (auto component = uint32_t{0u}; component < 4u;
             component++) {
            components[component * lane_count + lane] =
                static_cast<float>(
                    100u * component + 10u * y[lane] + x[lane]);
        }
    }
}

void native_texture_packet_write_probe(
    void *texture, uint32_t level, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *x,
    const uint32_t *y, const uint32_t *, const void *values) {
    auto *probe = static_cast<NativeTexturePacketProbe *>(texture);
    probe->write_calls++;
    probe->valid &= level == 0u;
    auto *components = static_cast<const float *>(values);
    constexpr auto delta = std::array{1.0f, 2.0f, 3.0f, 4.0f};
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        if ((active_mask_bits & (uint64_t{1u} << lane)) == 0u) {
            continue;
        }
        for (auto component = uint32_t{0u}; component < 4u;
             component++) {
            auto out_of_bounds =
                probe->gathered_native_width != 0u &&
                x[lane] >= probe->gathered_native_width;
            auto expected =
                (out_of_bounds ?
                     0.0f :
                     static_cast<float>(
                         100u * component +
                         10u * y[lane] + x[lane])) +
                delta[component];
            probe->valid &=
                components[component * lane_count + lane] == expected;
        }
    }
}

uint32_t texture_packet_size_probe(
    void *, uint32_t, uint32_t) {
    return 8u;
}

void texture_packet_sample_probe(
    void *texture, uint32_t base_level, uint32_t dimension,
    uint32_t lane_count, uint64_t active_mask_bits,
    const uint32_t *sampler_codes, const float *u,
    const float *v, const float *w, const float *levels,
    float *values) {
    auto *probe = static_cast<TexturePacketProbe *>(texture);
    probe->sample_calls++;
    probe->valid &= base_level == 3u && dimension == 2u &&
                    lane_count == 8u && sampler_codes != nullptr &&
                    u != nullptr && v != nullptr && w != nullptr &&
                    values != nullptr;
    auto uniform = levels == nullptr;
    if (uniform) {
        probe->uniform_sample_mask = active_mask_bits;
        probe->valid &= active_mask_bits == 0x01u;
    } else {
        probe->varying_sample_mask = active_mask_bits;
        probe->valid &= active_mask_bits == 0x1fu;
    }
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        if ((active_mask_bits & (uint64_t{1u} << lane)) == 0u) {
            continue;
        }
        if (uniform) {
            probe->valid &= sampler_codes[lane] ==
                            Sampler::point_edge().code();
            probe->valid &= std::abs(u[lane] - 0.75f) < 1.0e-6f &&
                            std::abs(v[lane] - 0.25f) < 1.0e-6f &&
                            w[lane] == 0.0f;
        } else {
            probe->valid &= sampler_codes[lane] ==
                            Sampler::linear_point_edge().code();
            auto expected_u =
                (static_cast<float>(lane) + 0.5f) * 0.125f;
            // Gradients scale by extent * 2^base_level (8 * 8 = 64 here),
            // matching scalar fallback, CUDA LLVM, and test_direct_texture_sampling:
            // 0.5 * log2((0.25 * 64)^2) = 4 and 0.5 * log2((0.5 * 64)^2) = 5.
            auto expected_level = (lane & 1u) == 0u ? 4.0f : 5.0f;
            probe->valid &= std::abs(u[lane] - expected_u) < 1.0e-6f &&
                            std::abs(v[lane] - 0.0625f) < 1.0e-6f &&
                            w[lane] == 0.0f &&
                            std::abs(levels[lane] - expected_level) <
                                2.0e-5f;
        }
        for (auto component = uint32_t{0u}; component < 4u;
             component++) {
            values[component * lane_count + lane] =
                uniform ? static_cast<float>(1u + component) :
                          static_cast<float>(
                              100u + 10u * component + lane);
        }
    }
}

[[nodiscard]] bool run_texture_packet_codegen() {
    static constexpr auto width = 8u;
    static constexpr auto active_lanes = 5u;
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("texture_packet_read_write");
    auto *texture_type = Type::texture(Type::of<float>(), 2u);
    auto *texture = kernel->create_resource_argument(texture_type);
    auto *entry_block = kernel->create_body_block();
    auto *dispatch_id = module.create_dispatch_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry_block);
    auto *x = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero});
    auto *y = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, one});
    auto *coordinate = builder.call(
        Type::of<luisa::uint2>(), xir::ArithmeticOp::AGGREGATE,
        {x, y});
    auto *pixel = builder.call(
        Type::of<luisa::float4>(),
        xir::ResourceReadOp::TEXTURE2D_READ,
        {texture, coordinate});
    builder.call(
        xir::ResourceWriteOp::TEXTURE2D_WRITE,
        {texture, coordinate, pixel});
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return false;
    }
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto llvm_module = luisa::make_unique<::llvm::Module>(
        "simd-texture-packet", *context);
    auto name = std::string{"fallback_texture_packet"};
    auto codegen = lower_schedule_to_llvm(
        *llvm_module, *lowered.function, width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    CHECK(codegen.argument_buffer_size == sizeof(FallbackHostTextureViewABI));
    CHECK(codegen.guarded_native_texture_read_count == 1u);
    CHECK(codegen.guarded_native_texture_write_count == 1u);
    CHECK(!::llvm::verifyModule(*llvm_module, &::llvm::errs()));
    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    llvm_module->print(stream, nullptr);
    stream.flush();
    CHECK(ir.find("texture.read.packet") != std::string::npos);
    CHECK(ir.find("texture.write.packet") != std::string::npos);
    CHECK(ir.find("texture.read.lane") == std::string::npos);
    CHECK(ir.find("texture.write.lane") == std::string::npos);

    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(llvm_module), std::move(context)));
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(function != nullptr);
    TexturePacketProbe probe;
    auto texture_view = FallbackHostTextureViewABI{
        .texture = &probe,
        .read_float = texture_packet_read_probe,
        .read_uint = texture_packet_read_probe,
        .write_float = texture_packet_write_probe,
        .write_uint = texture_packet_write_probe,
        .size = texture_packet_size_probe,
        .level = 3u,
        .dimension = 2u,
    };
    auto config = launch_1d(active_lanes, width);
    function(&texture_view, nullptr, &config, active_lanes);
    CHECK(probe.valid);
    CHECK(probe.read_calls == 1u);
    CHECK(probe.write_calls == 1u);
    CHECK(probe.lane_count == width);
    CHECK(probe.read_mask == 0x1fu);
    CHECK(probe.write_mask == 0x1fu);
    for (auto lane = uint32_t{0u}; lane < active_lanes; lane++) {
        CHECK(probe.x[lane] == lane);
        CHECK(probe.y[lane] == 0u);
        CHECK(probe.z[lane] == 0u);
    }
    return true;
}

[[nodiscard]] bool run_native_texture_packet_codegen() {
    for (auto width : {2u, 4u, 8u, 16u}) {
        xir::Module module;
        auto *kernel = module.create_kernel();
        kernel->set_name("native_texture_packet");
        auto *texture = kernel->create_resource_argument(
            Type::texture(Type::of<float>(), 2u));
        auto *entry_block = kernel->create_body_block();
        auto *dispatch_id = module.create_dispatch_id();
        auto *zero = module.create_constant_zero(Type::of<uint32_t>());
        auto *one = module.create_constant_one(Type::of<uint32_t>());
        auto delta_value = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
        auto *delta = module.create_constant(
            Type::of<float4>(), &delta_value);
        xir::XIRBuilder builder;
        builder.set_insertion_point(entry_block);
        auto *x = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
            {dispatch_id, zero});
        auto *y = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
            {dispatch_id, one});
        auto *coordinate = builder.call(
            Type::of<uint2>(), xir::ArithmeticOp::AGGREGATE,
            {x, y});
        auto *pixel = builder.call(
            Type::of<float4>(), xir::ResourceReadOp::TEXTURE2D_READ,
            {texture, coordinate});
        auto *updated = builder.call(
            Type::of<float4>(), xir::ArithmeticOp::BINARY_ADD,
            {pixel, delta});
        builder.call(
            xir::ResourceWriteOp::TEXTURE2D_WRITE,
            {texture, coordinate, updated});
        builder.return_void();

        auto lowered = schedule::lower_xir_to_schedule(
            kernel, {.logical_warp_width = width});
        if (!lowered.succeeded()) {
            std::cerr << diagnostics_text(lowered);
            return false;
        }
        auto context = luisa::make_unique<::llvm::LLVMContext>();
        auto llvm_module = luisa::make_unique<::llvm::Module>(
            "simd-native-texture-packet", *context);
        auto name = "fallback_native_texture_packet_w" +
                    std::to_string(width);
        auto codegen = lower_schedule_to_llvm(
            *llvm_module, *lowered.function, width, name,
            false, {}, true, true, false, 1u, true,
            false, false, false, {}, 0u, false, false, true);
        if (!codegen.succeeded()) {
            std::cerr << codegen.error << '\n';
            return false;
        }
        auto expect_native = width >= 4u;
        CHECK(codegen.guarded_native_texture_read_count ==
              static_cast<size_t>(expect_native));
        CHECK(codegen.guarded_gathered_native_texture_read_count ==
              static_cast<size_t>(width == 8u));
        CHECK(codegen.guarded_native_texture_write_count ==
              static_cast<size_t>(expect_native));
        CHECK(!::llvm::verifyModule(*llvm_module, &::llvm::errs()));
        std::string ir;
        ::llvm::raw_string_ostream stream{ir};
        llvm_module->print(stream, nullptr);
        stream.flush();
        CHECK((ir.find("texture.read.native.aos") !=
               std::string::npos) == expect_native);
        CHECK((ir.find("texture.write.native.aos") !=
               std::string::npos) == expect_native);
        CHECK((ir.find("texture.read.gather.byte.offsets") !=
               std::string::npos) == (width == 8u));
        CHECK((count_occurrences(
                   ir, "llvm.masked.gather") >= 2u) ==
              (width == 8u));
        if (width == 8u) {
            CHECK(count_occurrences(
                      ir, "call <8 x i64> @llvm.masked.gather") ==
                  2u);
            auto sanitized = ir.find("texture.native.safe.x");
            auto bounds = ir.find("texture.read.gather.in.bounds");
            auto address =
                ir.find("texture.read.gather.byte.offsets");
            CHECK(sanitized != std::string::npos);
            CHECK(bounds != std::string::npos);
            CHECK(address != std::string::npos);
            CHECK(sanitized < bounds);
            CHECK(bounds < address);
        }
        if (!expect_native) { continue; }

        LLVMJIT jit{true};
        CHECK(jit.succeeded());
        auto assembly = jit.emit_assembly_copy(*llvm_module);
        CHECK(!assembly.empty());
        if (jit.target_triple().starts_with("x86_64")) {
            auto native_gather =
                jit.supports_native_paired_leaf_gather(width);
            if (native_gather) {
                CHECK(count_occurrences(
                          assembly, "vpgatherqq") == 2u);
                CHECK(assembly.find("vpgatherdd") ==
                      std::string::npos);
                CHECK(assembly.find("vpgatherqd") ==
                      std::string::npos);
            } else if (width == 8u) {
                // The module above deliberately forces portable gather IR for
                // semantic coverage. AVX2 may legally split it into narrower
                // gathers even though the measured W8/ZMM policy rejects it.
                // Check the no-gather contract on the production policy input.
                ::llvm::LLVMContext policy_context;
                ::llvm::Module policy_module{
                    "simd-native-texture-packet-host-policy", policy_context};
                auto policy_codegen = lower_schedule_to_llvm(
                    policy_module, *lowered.function, width,
                    "fallback_native_texture_packet_host_policy",
                    false, {}, true, true, false, 1u, true,
                    false, false, false, {}, 0u, false, false,
                    native_gather);
                CHECK(policy_codegen.succeeded());
                CHECK(policy_codegen.guarded_native_texture_read_count == 1u);
                CHECK(policy_codegen.guarded_native_texture_write_count == 1u);
                CHECK(policy_codegen.guarded_gathered_native_texture_read_count == 0u);
                CHECK(!::llvm::verifyModule(policy_module, &::llvm::errs()));
                std::string policy_ir;
                ::llvm::raw_string_ostream policy_stream{policy_ir};
                policy_module.print(policy_stream, nullptr);
                policy_stream.flush();
                CHECK(policy_ir.find("llvm.masked.gather") ==
                      std::string::npos);
                auto policy_assembly = jit.emit_assembly_copy(policy_module);
                CHECK(!policy_assembly.empty());
                CHECK(policy_assembly.find("vpgather") ==
                      std::string::npos);
            } else {
                CHECK(assembly.find("vpgather") ==
                      std::string::npos);
            }
        }
        CHECK(assembly.find("sinf") == std::string::npos);
        CHECK(assembly.find("cosf") == std::string::npos);
        CHECK(assembly.find("powf") == std::string::npos);
        CHECK(jit.add_module(std::move(llvm_module),
                             std::move(context)));
        using Entry = void(
            const void *, void *, const FallbackPacketLaunchConfig *,
            uint32_t);
        auto function = reinterpret_cast<Entry *>(jit.lookup(name));
        CHECK(function != nullptr);
        CHECK(!jit.object().empty());
        CHECK(jit.object().find("sinf") == std::string::npos);
        CHECK(jit.object().find("cosf") == std::string::npos);
        CHECK(jit.object().find("powf") == std::string::npos);
        NativeTexturePacketProbe probe;
        luisa::vector<float4> pixels(width * 2u);
        for (auto i = uint32_t{0u}; i < pixels.size(); i++) {
            pixels[i] = make_float4(
                static_cast<float>(i),
                static_cast<float>(100u + i),
                static_cast<float>(200u + i),
                static_cast<float>(300u + i));
        }
        auto original = pixels;
        auto texture_view = FallbackHostTextureViewABI{
            .texture = &probe,
            .read_float = native_texture_packet_read_probe,
            .read_uint = native_texture_packet_read_probe,
            .write_float = native_texture_packet_write_probe,
            .write_uint = native_texture_packet_write_probe,
            .level = 0u,
            .dimension = 2u,
            .native_data = pixels.data(),
            .native_width = width,
            .native_height = 2u,
            .native_depth = 1u,
            .native_storage = static_cast<uint32_t>(
                PixelStorage::FLOAT4),
        };
        auto config = launch_1d(width, width);
        function(&texture_view, nullptr, &config, width);
        CHECK(probe.valid);
        CHECK(probe.read_calls == 0u);
        CHECK(probe.write_calls == 0u);
        for (auto lane = uint32_t{0u}; lane < width; lane++) {
            CHECK(all(pixels[lane] ==
                      original[lane] + delta_value));
        }

        auto run_callback_case = [&](auto configure) -> bool {
            probe = {};
            texture_view.native_data = pixels.data();
            texture_view.native_width = width;
            texture_view.native_height = 2u;
            texture_view.native_storage = static_cast<uint32_t>(
                PixelStorage::FLOAT4);
            config = launch_1d(width, width);
            auto active_lanes = width;
            configure(texture_view, config, active_lanes);
            function(
                &texture_view, nullptr, &config, active_lanes);
            CHECK(probe.valid);
            CHECK(probe.read_calls == 1u);
            CHECK(probe.write_calls == 1u);
            return true;
        };
        CHECK(run_callback_case(
            [&](auto &, auto &, auto &active_lanes) {
                active_lanes = width - 1u;
            }));
        CHECK(run_callback_case(
            [&](auto &, auto &launch, auto &) {
                launch.dispatch_size[0u] = width - 1u;
                launch.dispatch_size[1u] = 2u;
            }));
        CHECK(run_callback_case(
            [&](auto &view, auto &, auto &) {
                view.native_storage = static_cast<uint32_t>(
                    PixelStorage::BYTE4);
            }));
        CHECK(run_callback_case(
            [&](auto &view, auto &, auto &) {
                view.native_width = width - 1u;
            }));
        CHECK(run_callback_case(
            [&](auto &view, auto &, auto &) {
                view.native_data = nullptr;
            }));
        if (width == 8u) {
            probe = {};
            pixels = original;
            texture_view.native_data = pixels.data();
            texture_view.native_width = width;
            texture_view.native_height = 2u;
            texture_view.native_storage = static_cast<uint32_t>(
                PixelStorage::FLOAT4);
            texture_view.native_capabilities =
                fallback_host_texture_capability_gathered_native_read;
            config = launch_1d(width, width);
            auto active_lanes = width - 1u;
            function(
                &texture_view, nullptr, &config, active_lanes);
            CHECK(probe.valid);
            CHECK(probe.read_calls == 0u);
            CHECK(probe.write_calls == 1u);

            probe = {};
            probe.gathered_native_width = width - 1u;
            texture_view.native_width = width - 1u;
            config = launch_1d(width, width);
            function(&texture_view, nullptr, &config, width);
            CHECK(probe.valid);
            CHECK(probe.read_calls == 0u);
            CHECK(probe.write_calls == 1u);

            probe = {};
            probe.gathered_native_width = width;
            texture_view.native_width = width;
            config = launch_1d(
                std::numeric_limits<uint32_t>::max(), width);
            config.block_id[0u] =
                std::numeric_limits<uint32_t>::max() / width;
            function(&texture_view, nullptr, &config, width);
            CHECK(probe.valid);
            CHECK(probe.read_calls == 0u);
            CHECK(probe.write_calls == 1u);
        }
    }
    return true;
}

[[nodiscard]] bool run_byte4_texture_packet_codegen() {
    for (auto width : {2u, 4u, 8u, 16u}) {
        xir::Module module;
        auto *kernel = module.create_kernel();
        kernel->set_name("byte4_texture_packet");
        auto *source = kernel->create_resource_argument(
            Type::buffer(Type::of<float4>()));
        auto *texture = kernel->create_resource_argument(
            Type::texture(Type::of<float>(), 2u));
        auto *entry_block = kernel->create_body_block();
        auto *dispatch_id = module.create_dispatch_id();
        auto *zero = module.create_constant_zero(Type::of<uint32_t>());
        xir::XIRBuilder builder;
        builder.set_insertion_point(entry_block);
        auto *x = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
            {dispatch_id, zero});
        auto *coordinate = builder.call(
            Type::of<uint2>(), xir::ArithmeticOp::AGGREGATE,
            {x, zero});
        auto *value = builder.call(
            Type::of<float4>(), xir::ResourceReadOp::BUFFER_READ,
            {source, x});
        builder.call(
            xir::ResourceWriteOp::TEXTURE2D_WRITE,
            {texture, coordinate, value});
        builder.return_void();

        auto lowered = schedule::lower_xir_to_schedule(
            kernel, {.logical_warp_width = width});
        if (!lowered.succeeded()) {
            std::cerr << diagnostics_text(lowered);
            return false;
        }
        auto context = luisa::make_unique<::llvm::LLVMContext>();
        auto llvm_module = luisa::make_unique<::llvm::Module>(
            "simd-byte4-texture-packet", *context);
        auto name = "fallback_byte4_texture_packet_w" +
                    std::to_string(width);
        auto codegen = lower_schedule_to_llvm(
            *llvm_module, *lowered.function, width, name);
        if (!codegen.succeeded()) {
            std::cerr << codegen.error << '\n';
            return false;
        }
        auto expect_native = width >= 4u;
        CHECK(codegen.guarded_native_texture_read_count == 0u);
        CHECK(codegen.guarded_native_texture_write_count ==
              static_cast<size_t>(expect_native));
        CHECK(codegen.guarded_byte4_texture_write_count ==
              static_cast<size_t>(expect_native));
        CHECK(codegen.argument_buffer_size ==
              sizeof(Byte4TexturePacketArguments));
        CHECK(!::llvm::verifyModule(*llvm_module, &::llvm::errs()));
        std::string ir;
        ::llvm::raw_string_ostream stream{ir};
        llvm_module->print(stream, nullptr);
        stream.flush();
        CHECK((ir.find("texture.write.byte4.aos") !=
               std::string::npos) == expect_native);
        CHECK((ir.find("texture.write.byte4.safe.nan") !=
               std::string::npos) == expect_native);
        if (!expect_native) { continue; }
        CHECK(ir.find(
                  "fptoui <" + std::to_string(width) +
                  " x float>") != std::string::npos);
        CHECK(ir.find("fptoui float ") == std::string::npos);
        CHECK(ir.find("@roundf") == std::string::npos);

        LLVMJIT jit;
        CHECK(jit.succeeded());
        CHECK(jit.add_module(std::move(llvm_module),
                             std::move(context)));
        using Entry = void(
            const void *, void *, const FallbackPacketLaunchConfig *,
            uint32_t);
        auto function = reinterpret_cast<Entry *>(jit.lookup(name));
        CHECK(function != nullptr);

        luisa::vector<float4> values(width);
        auto infinity = std::numeric_limits<float>::infinity();
        for (auto lane = uint32_t{0u}; lane < width; lane++) {
            auto t = static_cast<float>(lane) /
                     static_cast<float>(width - 1u);
            values[lane] = make_float4(
                t, t * 1.5f - 0.25f,
                0.5f / 255.0f, 127.5f / 255.0f);
        }
        values[0u].x = -infinity;
        values[1u].x = infinity;
        luisa::vector<std::array<std::byte, 4u>> pixels(width);
        for (auto &pixel : pixels) { pixel.fill(std::byte{0xcdu}); }
        Byte4TexturePacketProbe probe{
            .expected_width = width};
        Byte4TexturePacketArguments arguments{
            .source = FallbackHostBufferView{
                values.data(), values.size() * sizeof(float4)},
            .texture = FallbackHostTextureViewABI{
                .texture = &probe,
                .write_float = byte4_texture_packet_write_probe,
                .level = 0u,
                .dimension = 2u,
                .native_data = pixels.data(),
                .native_width = width,
                .native_height = 1u,
                .native_depth = 1u,
                .native_storage = static_cast<uint32_t>(PixelStorage::BYTE4),
                .native_capabilities = fallback_host_texture_capability_byte4_float_write,
            }};
        auto config = launch_1d(width, width);
        function(&arguments, nullptr, &config, width);
        CHECK(probe.valid);
        CHECK(probe.write_calls == 0u);
        auto encode = [](float value) noexcept {
            auto rounded = std::round(value * 255.0f);
            return static_cast<uint8_t>(
                std::clamp(rounded, 0.0f, 255.0f));
        };
        for (auto lane = uint32_t{0u}; lane < width; lane++) {
            for (auto component = uint32_t{0u}; component < 4u;
                 component++) {
                CHECK(std::to_integer<uint8_t>(
                          pixels[lane][component]) ==
                      encode(values[lane][component]));
            }
        }

        auto run_callback_case = [&](auto configure) -> bool {
            probe = {.expected_width = width};
            arguments.texture.native_storage =
                static_cast<uint32_t>(PixelStorage::BYTE4);
            arguments.texture.native_capabilities =
                fallback_host_texture_capability_byte4_float_write;
            config = launch_1d(width, width);
            auto active_lanes = width;
            configure(arguments, config, active_lanes);
            function(
                &arguments, nullptr, &config, active_lanes);
            CHECK(probe.valid);
            CHECK(probe.write_calls == 1u);
            return true;
        };
        auto finite_x = values[0u].x;
        CHECK(run_callback_case(
            [&](auto &, auto &, auto &) {
                values[0u].x =
                    std::numeric_limits<float>::quiet_NaN();
            }));
        values[0u].x = finite_x;
        CHECK(run_callback_case(
            [](auto &args, auto &, auto &) {
                args.texture.native_capabilities = 0u;
            }));
        CHECK(run_callback_case(
            [](auto &, auto &, auto &active_lanes) {
                active_lanes--;
            }));
        CHECK(run_callback_case(
            [](auto &args, auto &, auto &) {
                args.texture.native_storage =
                    static_cast<uint32_t>(PixelStorage::BYTE4_SRGB);
            }));
    }
    return true;
}

[[nodiscard]] bool run_byte4_texture_read_packet_codegen() {
    static constexpr auto width = 8u;
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("byte4_texture_read_packet");
    auto *texture = kernel->create_resource_argument(
        Type::texture(Type::of<float>(), 2u));
    auto *output = kernel->create_resource_argument(
        Type::buffer(Type::of<float4>()));
    auto *entry_block = kernel->create_body_block();
    auto *dispatch_id = module.create_dispatch_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry_block);
    auto *x = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero});
    auto *coord = builder.call(
        Type::of<uint2>(), xir::ArithmeticOp::AGGREGATE,
        {x, zero});
    auto *px = builder.call(
        Type::of<float4>(), xir::ResourceReadOp::TEXTURE2D_READ,
        {texture, coord});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {output, x, px});
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    CHECK(lowered.succeeded());
    auto ctx = luisa::make_unique<::llvm::LLVMContext>();
    auto mod = luisa::make_unique<::llvm::Module>("simd-byte4-tex-read", *ctx);
    auto codegen = lower_schedule_to_llvm(
        *mod, *lowered.function, width, "fallback_byte4_tex_read_w8",
        false, {}, true, true, false, 1u, true,
        false, false, false, {}, 0u, false, false, true);
    CHECK(codegen.succeeded());
    CHECK(codegen.guarded_byte4_texture_read_count == 1u);
    CHECK(!::llvm::verifyModule(*mod, &::llvm::errs()));
    std::string ir;
    ::llvm::raw_string_ostream ir_stream{ir};
    mod->print(ir_stream, nullptr);
    ir_stream.flush();
    CHECK(ir.find("texture.read.byte4.aos") != std::string::npos);

    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(mod), std::move(ctx)));
    using Entry = void(const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(jit.lookup("fallback_byte4_tex_read_w8"));
    CHECK(entry != nullptr);

    std::array<std::array<uint8_t, 4u>, width> texels{};
    for (auto i = 0u; i < width; i++) {
        texels[i] = {
            static_cast<uint8_t>(i * 31u),
            static_cast<uint8_t>(255u - i * 17u),
            static_cast<uint8_t>(i * 13u + 7u),
            static_cast<uint8_t>(255u)};
    }
    struct alignas(16) Args {
        FallbackHostTextureViewABI texture{};
        FallbackHostBufferView output{};
    };
    NativeTexturePacketProbe probe{};
    std::array<float4, width> out{};
    Args args{
        .texture = FallbackHostTextureViewABI{
            .texture = &probe,
            .read_float = native_texture_packet_read_probe,
            .level = 0u,
            .dimension = 2u,
            .native_data = texels.data(),
            .native_width = width,
            .native_height = 1u,
            .native_depth = 1u,
            .native_storage = static_cast<uint32_t>(PixelStorage::BYTE4),
            .native_capabilities = fallback_host_texture_capability_byte4_float_read,
        },
        .output = {out.data(), sizeof(out)},
    };
    // 1. Full contiguous packet hits byte4_block with 0 callback calls.
    auto config = launch_1d(width, width);
    entry(&args, nullptr, &config, width);
    CHECK(probe.read_calls == 0u);
    for (auto i = 0u; i < width; i++) {
        CHECK(std::fabs(out[i].x - static_cast<float>(texels[i][0]) * (1.0f / 255.0f)) < 1e-6f);
        CHECK(std::fabs(out[i].y - static_cast<float>(texels[i][1]) * (1.0f / 255.0f)) < 1e-6f);
        CHECK(std::fabs(out[i].z - static_cast<float>(texels[i][2]) * (1.0f / 255.0f)) < 1e-6f);
        CHECK(std::fabs(out[i].w - static_cast<float>(texels[i][3]) * (1.0f / 255.0f)) < 1e-6f);
    }
    // 2. Partial active mask (5 of 8 lanes) hits byte4_gather_block with 0 callback calls.
    out.fill(make_float4(-1.0f));
    config = launch_1d(5u, width);
    entry(&args, nullptr, &config, 5u);
    CHECK(probe.read_calls == 0u);
    for (auto i = 0u; i < 5u; i++) {
        CHECK(std::fabs(out[i].x - static_cast<float>(texels[i][0]) * (1.0f / 255.0f)) < 1e-6f);
        CHECK(std::fabs(out[i].y - static_cast<float>(texels[i][1]) * (1.0f / 255.0f)) < 1e-6f);
    }
    // 3. Clearing capability falls back cleanly to callback.
    args.texture.native_capabilities = 0u;
    config = launch_1d(width, width);
    entry(&args, nullptr, &config, width);
    CHECK(probe.read_calls == 1u);
    return true;
}

[[nodiscard]] bool run_half4_texture_packet_codegen() {
    for (auto width : {2u, 4u, 8u, 16u}) {
        xir::Module module;
        auto *kernel = module.create_kernel();
        kernel->set_name("half4_texture_packet");
        auto *texture = kernel->create_resource_argument(
            Type::texture(Type::of<float>(), 2u));
        auto *source = kernel->create_resource_argument(
            Type::buffer(Type::of<float4>()));
        auto *output = kernel->create_resource_argument(
            Type::buffer(Type::of<float4>()));
        auto *entry_block = kernel->create_body_block();
        auto *dispatch_id = module.create_dispatch_id();
        auto *zero = module.create_constant_zero(Type::of<uint32_t>());
        xir::XIRBuilder builder;
        builder.set_insertion_point(entry_block);
        auto *x = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
            {dispatch_id, zero});
        auto *coordinate = builder.call(
            Type::of<uint2>(), xir::ArithmeticOp::AGGREGATE,
            {x, zero});
        auto *pixel = builder.call(
            Type::of<float4>(), xir::ResourceReadOp::TEXTURE2D_READ,
            {texture, coordinate});
        builder.call(
            xir::ResourceWriteOp::BUFFER_WRITE,
            {output, x, pixel});
        auto *replacement = builder.call(
            Type::of<float4>(), xir::ResourceReadOp::BUFFER_READ,
            {source, x});
        builder.call(
            xir::ResourceWriteOp::TEXTURE2D_WRITE,
            {texture, coordinate, replacement});
        builder.return_void();

        auto lowered = schedule::lower_xir_to_schedule(
            kernel, {.logical_warp_width = width});
        if (!lowered.succeeded()) {
            std::cerr << diagnostics_text(lowered);
            return false;
        }
        LLVMJIT jit{true};
        CHECK(jit.succeeded());
        auto enable_native =
            jit.supports_native_half_conversion(width);
        CHECK(!jit.supports_native_half_conversion(2u));
        auto context = luisa::make_unique<::llvm::LLVMContext>();
        auto llvm_module = luisa::make_unique<::llvm::Module>(
            "simd-half4-texture-packet", *context);
        auto name = "fallback_half4_texture_packet_w" +
                    std::to_string(width);
        auto codegen = lower_schedule_to_llvm(
            *llvm_module, *lowered.function, width, name,
            false, {}, true, true, false, 1u, true,
            false, false, false, {}, 0u, false, false,
            false, enable_native);
        if (!codegen.succeeded()) {
            std::cerr << codegen.error << '\n';
            return false;
        }
        CHECK(codegen.argument_buffer_size ==
              sizeof(Half4TexturePacketArguments));
        CHECK(codegen.guarded_native_texture_read_count ==
              static_cast<size_t>(enable_native));
        CHECK(codegen.guarded_half4_texture_read_count ==
              static_cast<size_t>(enable_native));
        CHECK(codegen.guarded_native_texture_write_count ==
              static_cast<size_t>(enable_native));
        CHECK(codegen.guarded_half4_texture_write_count ==
              static_cast<size_t>(enable_native));
        CHECK(!::llvm::verifyModule(*llvm_module, &::llvm::errs()));
        std::string ir;
        ::llvm::raw_string_ostream stream{ir};
        llvm_module->print(stream, nullptr);
        stream.flush();
        CHECK((ir.find("texture.read.half4.aos") !=
               std::string::npos) == enable_native);
        CHECK((ir.find("texture.write.half4.aos") !=
               std::string::npos) == enable_native);
        CHECK((ir.find("texture.half4.packet.guard") !=
               std::string::npos) == enable_native);
        if (!enable_native) { continue; }
        CHECK(ir.find(
                  "fpext <" + std::to_string(width) +
                  " x half>") != std::string::npos);
        CHECK(ir.find(
                  "fptrunc <" + std::to_string(width) +
                  " x float>") != std::string::npos);
        CHECK(ir.find("fpext half ") == std::string::npos);
        CHECK(ir.find("fptrunc float ") == std::string::npos);
        CHECK(ir.find("texture.read.half4.value") !=
              std::string::npos);
        CHECK(ir.find("texture.write.half4.safe.active") !=
              std::string::npos);

        auto assembly = jit.emit_assembly_copy(*llvm_module);
        CHECK(!assembly.empty());
        for (auto symbol : {
                 "__extendhfsf2", "__truncsfhf2",
                 "__gnu_h2f_ieee", "__gnu_f2h_ieee"}) {
            CHECK(assembly.find(symbol) == std::string::npos);
        }
        if (jit.target_triple().starts_with("x86_64")) {
            CHECK(assembly.find("vcvtph2ps") != std::string::npos);
            CHECK(assembly.find("vcvtps2ph") != std::string::npos);
        }
        CHECK(jit.add_module(
            std::move(llvm_module), std::move(context)));
        using Entry = void(
            const void *, void *, const FallbackPacketLaunchConfig *,
            uint32_t);
        auto function = reinterpret_cast<Entry *>(jit.lookup(name));
        CHECK(function != nullptr);
        CHECK(!jit.object().empty());
        for (auto symbol : {
                 "__extendhfsf2", "__truncsfhf2",
                 "__gnu_h2f_ieee", "__gnu_f2h_ieee"}) {
            CHECK(jit.object().find(symbol) == std::string::npos);
        }

        constexpr auto value_count = uint32_t{1u} << 16u;
        constexpr auto pixel_count = value_count / 4u;
        luisa::vector<Half4PixelBits> original_pixels(pixel_count);
        luisa::vector<float4> source_values(pixel_count);
        for (auto value_index = uint32_t{0u};
             value_index < value_count; value_index++) {
            auto pixel_index = value_index / 4u;
            auto component = value_index % 4u;
            original_pixels[pixel_index][component] =
                static_cast<uint16_t>(value_index);
            auto source_bits =
                value_index * 0x9e3779b9u + 0x7f4a7c15u;
            source_values[pixel_index][component] =
                luisa::bit_cast<float>(source_bits);
        }
        constexpr std::array special_float_bits{
            0x00000000u,
            0x80000000u,
            0x7f800000u,
            0xff800000u,
            0x7fc00000u,
            0xffc00000u,
            0x7f800001u,
            0xff800001u,
            0x7fffffffu,
            0xffffffffu,
            0x00000001u,
            0x80000001u,
            0x007fffffu,
            0x807fffffu,
            0x00800000u,
            0x80800000u,
            0x32ffffffu,
            0x33000000u,
            0x337fffffu,
            0x33800000u,
            0x33800001u,
            0x387fffffu,
            0x38800000u,
            0x38800001u,
            0x3f7fffffu,
            0x3f800000u,
            0x3f800fffu,
            0x3f801000u,
            0x3f801001u,
            0x477fdfffu,
            0x477fe000u,
            0x477fefffu,
            0x477ff000u,
            0x477ff001u,
            0x7f7fffffu,
            0xff7fffffu,
        };
        for (auto i = size_t{0u}; i < special_float_bits.size(); i++) {
            source_values[i / 4u][i % 4u] =
                luisa::bit_cast<float>(special_float_bits[i]);
        }

        auto direct_pixels = original_pixels;
        auto callback_pixels = original_pixels;
        auto output_sentinel = make_float4(-123.25f);
        luisa::vector<float4> direct_output(
            pixel_count, output_sentinel);
        luisa::vector<float4> callback_output(
            pixel_count, output_sentinel);
        Half4TexturePacketProbe direct_probe{
            .expected_width = width,
            .pixels = direct_pixels.data(),
            .pixel_count = pixel_count};
        Half4TexturePacketProbe callback_probe{
            .expected_width = width,
            .pixels = callback_pixels.data(),
            .pixel_count = pixel_count};
        auto make_arguments = [&](Half4TexturePacketProbe &probe,
                                  Half4PixelBits *pixels,
                                  float4 *output_values,
                                  uint32_t capabilities) {
            return Half4TexturePacketArguments{
                .texture = FallbackHostTextureViewABI{
                    .texture = &probe,
                    .read_float = half4_texture_packet_read_probe,
                    .write_float = half4_texture_packet_write_probe,
                    .level = 0u,
                    .dimension = 2u,
                    .native_data = pixels,
                    .native_width = static_cast<uint32_t>(
                        probe.pixel_count),
                    .native_height = 1u,
                    .native_depth = 1u,
                    .native_storage = static_cast<uint32_t>(
                        PixelStorage::HALF4),
                    .native_capabilities = capabilities,
                },
                .source = FallbackHostBufferView{source_values.data(), source_values.size() * sizeof(float4)},
                .output = FallbackHostBufferView{output_values, probe.pixel_count * sizeof(float4)},
            };
        };
        auto direct_arguments = make_arguments(
            direct_probe, direct_pixels.data(), direct_output.data(),
            fallback_host_texture_capability_half4_float_packet);
        auto callback_arguments = make_arguments(
            callback_probe, callback_pixels.data(),
            callback_output.data(), 0u);
        // Keep the exhaustive corpus in one synthetic block. thread_index is
        // block-local, so using `width` here would make every packet after the
        // first one an inactive out-of-block launch rather than advancing
        // across the corpus.
        auto config = launch_1d(pixel_count, pixel_count);
        auto expected_direct_read_callbacks = uint32_t{0u};
        auto expected_direct_write_callbacks = uint32_t{0u};
        for (auto first = uint32_t{0u}; first < pixel_count;
             first += width) {
            auto read_nan = false;
            auto write_nan = false;
            for (auto lane = uint32_t{0u}; lane < width; lane++) {
                for (auto component = uint32_t{0u}; component < 4u;
                     component++) {
                    auto half_bits = original_pixels[first + lane][component];
                    read_nan |= (half_bits & 0x7fffu) > 0x7c00u;
                    write_nan |= std::isnan(
                        source_values[first + lane][component]);
                }
            }
            expected_direct_read_callbacks += read_nan;
            expected_direct_write_callbacks += write_nan;
            config.thread_index = first;
            function(&direct_arguments, nullptr, &config, width);
            function(&callback_arguments, nullptr, &config, width);
        }
        CHECK(direct_probe.valid);
        CHECK(callback_probe.valid);
        CHECK(direct_probe.read_calls ==
              expected_direct_read_callbacks);
        CHECK(direct_probe.write_calls ==
              expected_direct_write_callbacks);
        CHECK(callback_probe.read_calls == pixel_count / width);
        CHECK(callback_probe.write_calls == pixel_count / width);
        for (auto pixel_index = uint32_t{0u};
             pixel_index < pixel_count; pixel_index++) {
            for (auto component = uint32_t{0u}; component < 4u;
                 component++) {
                auto direct_read_bits = luisa::bit_cast<uint32_t>(
                    direct_output[pixel_index][component]);
                auto callback_read_bits = luisa::bit_cast<uint32_t>(
                    callback_output[pixel_index][component]);
                auto expected_read_bits = luisa::bit_cast<uint32_t>(
                    half_bits_to_float(
                        original_pixels[pixel_index][component]));
                CHECK(direct_read_bits == callback_read_bits);
                CHECK(direct_read_bits == expected_read_bits);
                auto expected_write_bits = float_to_half_bits(
                    source_values[pixel_index][component]);
                CHECK(direct_pixels[pixel_index][component] ==
                      callback_pixels[pixel_index][component]);
                CHECK(direct_pixels[pixel_index][component] ==
                      expected_write_bits);
            }
        }

        direct_pixels.assign(width, Half4PixelBits{});
        direct_output.assign(width, output_sentinel);
        direct_probe = {
            .expected_width = width,
            .pixels = direct_pixels.data(),
            .pixel_count = width};
        direct_arguments = make_arguments(
            direct_probe, direct_pixels.data(), direct_output.data(),
            fallback_host_texture_capability_half4_float_packet);
        direct_arguments.texture.native_width = width;
        config = launch_1d(width - 1u, width);
        function(
            &direct_arguments, nullptr, &config, width - 1u);
        CHECK(direct_probe.valid);
        CHECK(direct_probe.read_calls == 1u);
        CHECK(direct_probe.write_calls == 1u);
        CHECK(all(direct_output[width - 1u] == output_sentinel));
    }
    return true;
}

[[nodiscard]] bool run_int1_texture_packet_codegen() {
    for (auto width : {2u, 4u, 8u, 16u}) {
        xir::Module module;
        auto *kernel = module.create_kernel();
        kernel->set_name("int1_texture_packet");
        auto *texture = kernel->create_resource_argument(
            Type::texture(Type::of<uint32_t>(), 2u));
        auto *output = kernel->create_resource_argument(
            Type::buffer(Type::of<uint4>()));
        auto *entry_block = kernel->create_body_block();
        auto *dispatch_id = module.create_dispatch_id();
        auto *zero = module.create_constant_zero(Type::of<uint32_t>());
        auto *one = module.create_constant_one(Type::of<uint32_t>());
        auto delta_value = make_uint4(1u, 2u, 3u, 4u);
        auto *delta = module.create_constant(
            Type::of<uint4>(), &delta_value);
        xir::XIRBuilder builder;
        builder.set_insertion_point(entry_block);
        auto *x = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
            {dispatch_id, zero});
        auto *y = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
            {dispatch_id, one});
        auto *coordinate = builder.call(
            Type::of<uint2>(), xir::ArithmeticOp::AGGREGATE,
            {x, y});
        auto *pixel = builder.call(
            Type::of<uint4>(), xir::ResourceReadOp::TEXTURE2D_READ,
            {texture, coordinate});
        builder.call(
            xir::ResourceWriteOp::BUFFER_WRITE,
            {output, x, pixel});
        auto *updated = builder.call(
            Type::of<uint4>(), xir::ArithmeticOp::BINARY_ADD,
            {pixel, delta});
        builder.call(
            xir::ResourceWriteOp::TEXTURE2D_WRITE,
            {texture, coordinate, updated});
        builder.return_void();

        auto lowered = schedule::lower_xir_to_schedule(
            kernel, {.logical_warp_width = width});
        if (!lowered.succeeded()) {
            std::cerr << diagnostics_text(lowered);
            return false;
        }
        auto context = luisa::make_unique<::llvm::LLVMContext>();
        auto llvm_module = luisa::make_unique<::llvm::Module>(
            "simd-int1-texture-packet", *context);
        auto name = "fallback_int1_texture_packet_w" +
                    std::to_string(width);
        auto codegen = lower_schedule_to_llvm(
            *llvm_module, *lowered.function, width, name);
        if (!codegen.succeeded()) {
            std::cerr << codegen.error << '\n';
            return false;
        }
        auto expect_native = width >= 4u;
        CHECK(codegen.argument_buffer_size ==
              sizeof(Int1TexturePacketArguments));
        CHECK(codegen.guarded_native_texture_read_count ==
              static_cast<size_t>(expect_native));
        CHECK(codegen.guarded_int1_texture_read_count ==
              static_cast<size_t>(expect_native));
        CHECK(codegen.guarded_native_texture_write_count ==
              static_cast<size_t>(expect_native));
        CHECK(codegen.guarded_int1_texture_write_count ==
              static_cast<size_t>(expect_native));
        CHECK(!::llvm::verifyModule(*llvm_module, &::llvm::errs()));
        std::string ir;
        ::llvm::raw_string_ostream stream{ir};
        llvm_module->print(stream, nullptr);
        stream.flush();
        CHECK((ir.find("texture.read.int1.lanes") !=
               std::string::npos) == expect_native);
        CHECK((ir.find("texture.write.int1.pointer") !=
               std::string::npos) == expect_native);
        CHECK((ir.find("texture.int1.packet.guard") !=
               std::string::npos) == expect_native);
        CHECK(ir.find("texture.read.lane") == std::string::npos);
        CHECK(ir.find("texture.write.lane") == std::string::npos);

        LLVMJIT jit{true};
        CHECK(jit.succeeded());
        auto assembly = jit.emit_assembly_copy(*llvm_module);
        CHECK(!assembly.empty());
        CHECK(assembly.find("sinf") == std::string::npos);
        CHECK(assembly.find("cosf") == std::string::npos);
        CHECK(assembly.find("powf") == std::string::npos);
        CHECK(jit.add_module(
            std::move(llvm_module), std::move(context)));
        using Entry = void(
            const void *, void *, const FallbackPacketLaunchConfig *,
            uint32_t);
        auto function = reinterpret_cast<Entry *>(jit.lookup(name));
        CHECK(function != nullptr);
        CHECK(!jit.object().empty());

        luisa::vector<uint32_t> pixels(width);
        luisa::vector<uint4> output_values(width);
        for (auto lane = uint32_t{0u}; lane < width; lane++) {
            pixels[lane] = 0x81234567u + lane * 0x01020305u;
        }
        auto original = pixels;
        constexpr auto output_sentinel =
            make_uint4(0xdeadbeefu);
        Int1TexturePacketProbe probe{
            .expected_width = width,
            .pixels = pixels.data()};
        Int1TexturePacketArguments arguments{
            .texture = FallbackHostTextureViewABI{
                .texture = &probe,
                .read_uint = int1_texture_packet_read_probe,
                .write_uint = int1_texture_packet_write_probe,
                .level = 0u,
                .dimension = 2u,
                .native_data = pixels.data(),
                .native_width = width,
                .native_height = 1u,
                .native_depth = 1u,
                .native_storage = static_cast<uint32_t>(
                    PixelStorage::INT1),
                .native_capabilities =
                    fallback_host_texture_capability_int1_packet,
            },
            .output = FallbackHostBufferView{output_values.data(), output_values.size() * sizeof(uint4)},
        };
        auto reset = [&] {
            pixels = original;
            std::fill(
                output_values.begin(), output_values.end(),
                output_sentinel);
            probe = {
                .expected_width = width,
                .pixels = pixels.data()};
            arguments.texture.native_data = pixels.data();
            arguments.texture.native_width = width;
            arguments.texture.native_capabilities =
                fallback_host_texture_capability_int1_packet;
        };
        auto check_values = [&](uint32_t active_lanes) -> bool {
            CHECK(probe.valid);
            for (auto lane = uint32_t{0u}; lane < active_lanes; lane++) {
                CHECK(all(output_values[lane] ==
                          make_uint4(original[lane], 0u, 0u, 0u)));
                CHECK(pixels[lane] == original[lane] + 1u);
            }
            for (auto lane = active_lanes; lane < width; lane++) {
                CHECK(all(output_values[lane] == output_sentinel));
                CHECK(pixels[lane] == original[lane]);
            }
            return true;
        };

        reset();
        auto config = launch_1d(width, width);
        function(&arguments, nullptr, &config, width);
        CHECK(probe.read_calls == static_cast<uint32_t>(!expect_native));
        CHECK(probe.write_calls == static_cast<uint32_t>(!expect_native));
        CHECK(check_values(width));

        if (expect_native) {
            reset();
            arguments.texture.native_capabilities = 0u;
            function(&arguments, nullptr, &config, width);
            CHECK(probe.read_calls == 1u);
            CHECK(probe.write_calls == 1u);
            CHECK(probe.read_mask == ((uint64_t{1u} << width) - 1u));
            CHECK(probe.write_mask == ((uint64_t{1u} << width) - 1u));
            CHECK(check_values(width));

            reset();
            auto active_lanes = width - 1u;
            function(&arguments, nullptr, &config, active_lanes);
            CHECK(probe.read_calls == 1u);
            CHECK(probe.write_calls == 1u);
            CHECK(probe.read_mask ==
                  ((uint64_t{1u} << active_lanes) - 1u));
            CHECK(probe.write_mask ==
                  ((uint64_t{1u} << active_lanes) - 1u));
            CHECK(check_values(active_lanes));
        }
    }
    return true;
}

[[nodiscard]] bool run_direct_texture_sample_codegen() {
    static constexpr auto width = 8u;
    static constexpr auto active_lanes = 5u;
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("direct_texture_sample");
    auto *texture = kernel->create_resource_argument(
        Type::texture(Type::of<float>(), 2u));
    auto *output = kernel->create_resource_argument(
        Type::buffer(Type::of<luisa::float4>()));
    auto *entry_block = kernel->create_body_block();
    auto *dispatch_id = module.create_dispatch_id();
    auto *zero_u32 = module.create_constant_zero(Type::of<uint32_t>());
    auto *one_u32 = module.create_constant_one(Type::of<uint32_t>());
    auto *zero_f32 = module.create_constant_zero(Type::of<float>());
    auto half_value = 0.5f;
    auto eighth_value = 0.125f;
    auto quarter_value = 0.25f;
    auto sixteenth_value = 0.0625f;
    auto uniform_uv_value = make_float2(0.75f, 0.25f);
    auto linear_filter_value = static_cast<uint32_t>(
        Sampler::Filter::LINEAR_POINT);
    auto point_filter_value = static_cast<uint32_t>(
        Sampler::Filter::POINT);
    auto edge_address_value = static_cast<uint32_t>(
        Sampler::Address::EDGE);
    auto *half = module.create_constant(
        Type::of<float>(), &half_value);
    auto *eighth = module.create_constant(
        Type::of<float>(), &eighth_value);
    auto *quarter = module.create_constant(
        Type::of<float>(), &quarter_value);
    auto *sixteenth = module.create_constant(
        Type::of<float>(), &sixteenth_value);
    auto *uniform_uv = module.create_constant(
        Type::of<luisa::float2>(), &uniform_uv_value);
    auto *linear_filter = module.create_constant(
        Type::of<uint32_t>(), &linear_filter_value);
    auto *point_filter = module.create_constant(
        Type::of<uint32_t>(), &point_filter_value);
    auto *edge_address = module.create_constant(
        Type::of<uint32_t>(), &edge_address_value);

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry_block);
    auto *x = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero_u32});
    auto *x_f32 = builder.cast_(
        Type::of<float>(), xir::CastOp::STATIC_CAST, x);
    auto *u = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_MUL,
        {builder.call(
             Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
             {x_f32, half}),
         eighth});
    auto *coordinate = builder.call(
        Type::of<luisa::float2>(), xir::ArithmeticOp::AGGREGATE,
        {u, sixteenth});
    auto *parity = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {x, one_u32});
    auto *parity_f32 = builder.cast_(
        Type::of<float>(), xir::CastOp::STATIC_CAST, parity);
    auto *gradient_scale = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_MUL,
        {builder.call(
             Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
             {parity_f32, module.create_constant_one(Type::of<float>())}),
         quarter});
    auto *ddx = builder.call(
        Type::of<luisa::float2>(), xir::ArithmeticOp::AGGREGATE,
        {gradient_scale, zero_f32});
    auto *ddy = builder.call(
        Type::of<luisa::float2>(), xir::ArithmeticOp::AGGREGATE,
        {zero_f32, gradient_scale});
    auto *varying_sample = builder.call(
        Type::of<luisa::float4>(),
        xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD,
        {texture, coordinate, ddx, ddy,
         linear_filter, edge_address});
    auto *uniform_sample = builder.call(
        Type::of<luisa::float4>(),
        xir::ResourceQueryOp::TEXTURE2D_SAMPLE,
        {texture, uniform_uv, point_filter, edge_address});
    auto *sum = builder.call(
        Type::of<luisa::float4>(), xir::ArithmeticOp::BINARY_ADD,
        {varying_sample, uniform_sample});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {output, x, sum});
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return false;
    }
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto llvm_module = luisa::make_unique<::llvm::Module>(
        "simd-direct-texture-sample", *context);
    auto name = std::string{"fallback_direct_texture_sample"};
    auto codegen = lower_schedule_to_llvm(
        *llvm_module, *lowered.function, width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    struct alignas(16) Arguments {
        FallbackHostTextureViewABI texture;
        FallbackHostBufferView output;
    };
    CHECK(codegen.argument_buffer_size == sizeof(Arguments));
    CHECK(!::llvm::verifyModule(*llvm_module, &::llvm::errs()));
    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    llvm_module->print(stream, nullptr);
    stream.flush();
    CHECK(ir.find("texture.sample.result") != std::string::npos);
    CHECK(ir.find("texture.sample.safe.gradient") !=
          std::string::npos);
    CHECK(ir.find("__luisa_cpu_native_log2_f32_v8_u35") !=
          std::string::npos);
    CHECK(ir.find("texture.sample.lane") == std::string::npos);
    CHECK(ir.find("bindless.uniform.callback.mask") !=
          std::string::npos);

    LLVMJIT jit{true};
    CHECK(jit.succeeded());
    auto assembly = jit.emit_assembly_copy(*llvm_module);
    luisa::transform(
        assembly.begin(), assembly.end(), assembly.begin(),
        [](unsigned char c) noexcept {
            return static_cast<char>(std::tolower(c));
        });
    CHECK(assembly.find("log2f") == std::string::npos);
    CHECK(assembly.find("_zgv") == std::string::npos);
    CHECK(jit.add_module(std::move(llvm_module), std::move(context)));
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(function != nullptr);
    CHECK(!jit.object().empty());

    TexturePacketProbe probe;
    std::array<luisa::float4, active_lanes> output_values{};
    Arguments arguments{
        .texture = {
            .texture = &probe,
            .read_float = texture_packet_read_probe,
            .read_uint = texture_packet_read_probe,
            .write_float = texture_packet_write_probe,
            .write_uint = texture_packet_write_probe,
            .size = texture_packet_size_probe,
            .level = 3u,
            .dimension = 2u,
            .sample_float = texture_packet_sample_probe,
        },
        .output = {output_values.data(), sizeof(output_values)},
    };
    auto config = launch_1d(active_lanes, width);
    function(&arguments, nullptr, &config, active_lanes);
    CHECK(probe.valid);
    CHECK(probe.sample_calls == 2u);
    CHECK(probe.varying_sample_mask == 0x1fu);
    CHECK(probe.uniform_sample_mask == 0x01u);
    for (auto lane = uint32_t{0u}; lane < active_lanes; lane++) {
        for (auto component = uint32_t{0u}; component < 4u;
             component++) {
            CHECK(output_values[lane][component] ==
                  static_cast<float>(
                      101u + 11u * component + lane));
        }
    }
    return true;
}

[[nodiscard]] bool run_accel_instance_metadata_codegen() {
    static constexpr auto width = 8u;
    static constexpr auto active_lanes = 5u;
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("accel_instance_metadata");
    auto *accel = kernel->create_resource_argument(Type::of<Accel>());
    auto *metadata_output = kernel->create_resource_argument(
        Type::buffer(Type::of<luisa::uint4>()));
    auto *transform_output = kernel->create_resource_argument(
        Type::buffer(Type::of<luisa::float4x4>()));
    auto *entry_block = kernel->create_body_block();
    auto *dispatch_id = module.create_dispatch_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    auto two_value = uint32_t{2u};
    auto *two = module.create_constant(
        Type::of<uint32_t>(), &two_value);
    auto *true_value = module.create_constant_one(Type::of<bool>());
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry_block);
    auto *x = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero});
    auto *instance_id = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {x, one});
    auto *user_id = builder.call(
        Type::of<uint32_t>(),
        xir::ResourceQueryOp::RAY_TRACING_INSTANCE_USER_ID,
        {accel, instance_id});
    auto *visibility = builder.call(
        Type::of<uint32_t>(),
        xir::ResourceQueryOp::RAY_TRACING_INSTANCE_VISIBILITY_MASK,
        {accel, instance_id});
    auto *uniform_user_id = builder.call(
        Type::of<uint32_t>(),
        xir::ResourceQueryOp::RAY_TRACING_INSTANCE_USER_ID,
        {accel, zero});
    auto *metadata = builder.call(
        Type::of<luisa::uint4>(), xir::ArithmeticOp::AGGREGATE,
        {instance_id, user_id, visibility, uniform_user_id});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {metadata_output, x, metadata});
    auto *transform = builder.call(
        Type::of<luisa::float4x4>(),
        xir::ResourceQueryOp::RAY_TRACING_INSTANCE_TRANSFORM,
        {accel, instance_id});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {transform_output, x, transform});
    builder.call(
        xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_TRANSFORM,
        {accel, instance_id, transform});
    builder.call(
        xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_VISIBILITY_MASK,
        {accel, instance_id, visibility});
    builder.call(
        xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_USER_ID,
        {accel, instance_id, user_id});
    builder.call(
        xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_USER_ID,
        {accel, zero, uniform_user_id});
    auto *varying_opacity = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
        {instance_id, zero});
    builder.call(
        xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_OPACITY,
        {accel, instance_id, varying_opacity});
    builder.call(
        xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_OPACITY,
        {accel, two, true_value});
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return false;
    }
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto llvm_module = luisa::make_unique<::llvm::Module>(
        "simd-accel-instance-metadata", *context);
    auto name = std::string{"fallback_accel_instance_metadata"};
    auto codegen = lower_schedule_to_llvm(
        *llvm_module, *lowered.function, width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    struct alignas(16) Arguments {
        FallbackHostAccelView accel;
        FallbackHostBufferView metadata_output;
        FallbackHostBufferView transform_output;
    };
    CHECK(codegen.argument_buffer_size == sizeof(Arguments));
    CHECK(!::llvm::verifyModule(*llvm_module, &::llvm::errs()));
    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    llvm_module->print(stream, nullptr);
    stream.flush();
    CHECK(count_occurrences(ir, "llvm.masked.gather") >= 14u);
    CHECK(count_occurrences(ir, "llvm.masked.scatter") >= 17u);
    CHECK(ir.find("accel.instance.scalar.load") != std::string::npos);
    CHECK(ir.find("accel.instance.scalar.store") != std::string::npos);
    CHECK(ir.find("accel.instance.opacity.byte") != std::string::npos);
    CHECK(ir.find("call void %") == std::string::npos);

    LLVMJIT jit{true};
    CHECK(jit.succeeded());
    auto assembly = jit.emit_assembly_copy(*llvm_module);
    CHECK(!assembly.empty());
    CHECK(assembly.find("accel_set_instance_opacity") ==
          std::string::npos);
    CHECK(jit.add_module(std::move(llvm_module), std::move(context)));
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(function != nullptr);
    CHECK(!jit.object().empty());

    std::array<FallbackHostAccelInstance, 3u> instances{};
    std::array affine0{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f};
    std::array affine1{
        2.0f, 7.0f, 17.0f, 29.0f,
        3.0f, 11.0f, 19.0f, 31.0f,
        5.0f, 13.0f, 23.0f, 37.0f};
    std::memcpy(
        instances[0u].affine, affine0.data(), sizeof(affine0));
    std::memcpy(
        instances[1u].affine, affine1.data(), sizeof(affine1));
    instances[0u].user_id = 11u;
    instances[0u].mask = 0x1u;
    instances[0u].opaque = 0u;
    instances[1u].user_id = 22u;
    instances[1u].mask = 0x2u;
    instances[1u].opaque = 0u;
    instances[2u].opaque = 0u;
    FallbackHostAccelInstanceTable instance_table{
        .data = instances.data(),
        .size = instances.size(),
    };
    std::array<luisa::uint4, width> metadata_values{};
    std::array<luisa::float4x4, width> transform_values{};
    Arguments arguments{
        .accel = {
            .instances = &instance_table,
        },
        .metadata_output = {metadata_values.data(), sizeof(metadata_values)},
        .transform_output = {transform_values.data(), sizeof(transform_values)},
    };
    auto config = launch_1d(active_lanes, width);
    function(&arguments, nullptr, &config, active_lanes);
    auto expected0 = luisa::make_float4x4(1.0f);
    auto expected1 = luisa::make_float4x4(
        luisa::make_float4(2.0f, 3.0f, 5.0f, 0.0f),
        luisa::make_float4(7.0f, 11.0f, 13.0f, 0.0f),
        luisa::make_float4(17.0f, 19.0f, 23.0f, 0.0f),
        luisa::make_float4(29.0f, 31.0f, 37.0f, 1.0f));
    for (auto lane = uint32_t{0u}; lane < active_lanes; lane++) {
        auto instance_id = lane & 1u;
        CHECK(luisa::all(
            metadata_values[lane] == luisa::make_uint4(
                                         instance_id,
                                         instance_id == 0u ? 11u : 22u,
                                         instance_id == 0u ? 0x1u : 0x2u,
                                         11u)));
        auto expected = instance_id == 0u ? expected0 : expected1;
        for (auto column = uint32_t{0u}; column < 4u; column++) {
            CHECK(luisa::all(
                transform_values[lane][column] == expected[column]));
        }
    }
    CHECK(instances[0u].dirty == 1u);
    CHECK(instances[1u].dirty == 1u);
    CHECK(instances[2u].dirty == 1u);
    CHECK(instances[0u].opaque == 1u);
    CHECK(instances[1u].opaque == 0u);
    CHECK(instances[2u].opaque == 1u);
    return true;
}

struct AccelDirectPacketProbe {
    uint32_t closest_calls{0u};
    uint32_t any_calls{0u};
    uint32_t failure_code{0u};
    uint32_t expected_lane_count{0u};
    uint32_t expected_active_mask{0u};
    bool valid{true};
};

void accel_direct_closest_probe(
    void *accel, uint32_t lane_count,
    void *packet_storage) {
    auto *probe = static_cast<AccelDirectPacketProbe *>(accel);
    auto *words = static_cast<uint32_t *>(packet_storage);
    auto *floats = static_cast<float *>(packet_storage);
    auto *valid = reinterpret_cast<const int *>(
        words + fallback_host_accel_ray_id_field * lane_count);
    probe->closest_calls++;
    auto verify = [&](bool condition, uint32_t code) {
        if (!condition && probe->failure_code == 0u) {
            probe->failure_code = code;
        }
        probe->valid &= condition;
    };
    verify(lane_count == probe->expected_lane_count, 1u);
    verify(valid != nullptr, 2u);
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        auto active =
            (probe->expected_active_mask & (1u << lane)) != 0u;
        verify(valid[lane] == (active ? -1 : 0), 3u + lane);
        verify(
            words[fallback_host_accel_ray_id_field * lane_count + lane] ==
                (active ? ~0u : 0u),
            10u + lane);
        verify(words[11u * lane_count + lane] == 0u, 20u + lane);
        verify(
            words[9u * lane_count + lane] == (active ? 0x5au : 0u),
            30u + lane);
        for (auto component = uint32_t{0u}; component < 7u;
             component++) {
            static constexpr std::array expected_components{
                1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f};
            auto expected = active ?
                                expected_components[component] :
                            component == 6u ? 1.0f :
                                              0.0f;
            verify(
                floats[component * lane_count + lane] == expected,
                100u + component * lane_count + lane);
        }
        verify(floats[7u * lane_count + lane] == 0.0f, 200u + lane);
        verify(
            floats[fallback_host_accel_ray_tfar_field * lane_count + lane] ==
                (active ? 8.0f : 0.0f),
            210u + lane);
        if (!active) { continue; }
        words[fallback_host_accel_hit_inst_field * lane_count + lane] =
            10u + lane;
        words[fallback_host_accel_hit_prim_field * lane_count + lane] =
            20u + lane;
        floats[fallback_host_accel_hit_u_field * lane_count + lane] =
            0.125f + static_cast<float>(lane);
        floats[fallback_host_accel_hit_v_field * lane_count + lane] =
            0.25f + static_cast<float>(lane);
        floats[fallback_host_accel_ray_tfar_field * lane_count + lane] =
            30.0f + static_cast<float>(lane);
    }
}

void accel_direct_any_probe(
    void *accel, uint32_t lane_count,
    void *packet_storage) {
    auto *probe = static_cast<AccelDirectPacketProbe *>(accel);
    auto *floats = static_cast<float *>(packet_storage);
    auto *valid = reinterpret_cast<const int *>(
        static_cast<uint32_t *>(packet_storage) +
        fallback_host_accel_ray_id_field * lane_count);
    probe->any_calls++;
    probe->valid &= lane_count == probe->expected_lane_count &&
                    valid != nullptr;
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        probe->valid &=
            valid[lane] ==
            ((probe->expected_active_mask & (1u << lane)) != 0u ?
                 -1 :
                 0);
    }
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        if ((probe->expected_active_mask & (1u << lane)) == 0u) {
            continue;
        }
        floats[fallback_host_accel_ray_tfar_field * lane_count + lane] =
            (lane & 1u) == 0u ? -1.0f : 1.0f;
    }
}

[[nodiscard]] bool check_accel_direct_packet_ir_shape() {
    static constexpr auto width = 8u;
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("accel_direct_packet_shape");
    auto *accel = kernel->create_resource_argument(Type::of<Accel>());
    auto *ray = kernel->create_value_argument(Type::of<Ray>());
    auto *visibility = kernel->create_value_argument(Type::of<uint32_t>());
    auto *entry = kernel->create_body_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    static_cast<void>(builder.call(
        Type::of<SurfaceHit>(),
        xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST,
        {accel, ray, visibility}));
    builder.return_void();
    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return false;
    }
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto llvm_module = luisa::make_unique<::llvm::Module>(
        "simd-accel-direct-packet-shape", *context);
    auto codegen = lower_schedule_to_llvm(
        *llvm_module, *lowered.function, width,
        "fallback_accel_direct_packet_shape");
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    CHECK(!::llvm::verifyModule(*llvm_module, &::llvm::errs()));
    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    llvm_module->print(stream, nullptr);
    stream.flush();
    CHECK(ir.find("accel.rayhit.packet") != std::string::npos);
    CHECK(ir.find("accel.valid") == std::string::npos);
    CHECK(ir.find("accel.closest.ids") == std::string::npos);
    CHECK(ir.find("accel.closest.values") == std::string::npos);
    CHECK(count_occurrences(ir, "call void %") == 1u);
    return true;
}

[[nodiscard]] bool run_accel_direct_packet_codegen_case(
    uint32_t width, uint32_t active_lanes) {
    Kernel1D kernel = [](
                          AccelVar accel,
                          BufferVar<Ray> rays,
                          BufferUInt visibility,
                          BufferVar<SurfaceHit> hits,
                          BufferUInt any_hits) noexcept {
        auto index = dispatch_x();
        auto ray = rays.read(index);
        auto options = AccelTraceOptions{
            .visibility_mask = visibility.read(index)};
        hits.write(index, accel.intersect(ray, options));
        any_hits.write(
            index, cast<uint>(accel.intersect_any(ray, options)));
    };
    auto compiled = compile_fallback_kernel(
        kernel.function()->function(), width,
        "fallback_accel_direct_packet_w" + std::to_string(width));
    if (!compiled.succeeded()) {
        for (auto &&diagnostic : compiled.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    struct alignas(16) Arguments {
        FallbackHostAccelView accel;
        FallbackHostBufferView rays;
        FallbackHostBufferView visibility;
        FallbackHostBufferView hits;
        FallbackHostBufferView any_hits;
    };
    CHECK(compiled.argument_buffer_size == sizeof(Arguments));
    std::array<Ray, 16u> rays{};
    std::array<uint32_t, 16u> visibility{};
    std::array<SurfaceHit, 16u> hits{};
    std::array<uint32_t, 16u> any_hits{};
    for (auto lane = uint32_t{0u}; lane < active_lanes; lane++) {
        rays[lane] = Ray{
            .compressed_origin = {1.0f, 2.0f, 3.0f},
            .compressed_t_min = 4.0f,
            .compressed_direction = {5.0f, 6.0f, 7.0f},
            .compressed_t_max = 8.0f,
        };
        visibility[lane] = 0x5au;
    }
    AccelDirectPacketProbe probe{
        .expected_lane_count = width,
        .expected_active_mask =
            (1u << active_lanes) - 1u,
    };
    Arguments arguments{
        .accel = {
            .accel = &probe,
            .trace_closest = accel_direct_closest_probe,
            .trace_any = accel_direct_any_probe,
        },
        .rays = {rays.data(), sizeof(rays)},
        .visibility = {visibility.data(), sizeof(visibility)},
        .hits = {hits.data(), sizeof(hits)},
        .any_hits = {any_hits.data(), sizeof(any_hits)},
    };
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(compiled.entry);
    auto config = launch_1d(active_lanes, width);
    entry(&arguments, nullptr, &config, width);
    if (!probe.valid) {
        std::cerr << "direct packet failure code: "
                  << probe.failure_code << '\n';
    }
    CHECK(probe.valid);
    CHECK(probe.closest_calls == 1u);
    CHECK(probe.any_calls == 1u);
    for (auto lane = uint32_t{0u}; lane < active_lanes; lane++) {
        CHECK(hits[lane].inst == 10u + lane);
        CHECK(hits[lane].prim == 20u + lane);
        CHECK(hits[lane].bary.x ==
              0.125f + static_cast<float>(lane));
        CHECK(hits[lane].bary.y ==
              0.25f + static_cast<float>(lane));
        CHECK(hits[lane].committed_ray_t ==
              30.0f + static_cast<float>(lane));
        CHECK(any_hits[lane] == ((lane & 1u) == 0u ? 1u : 0u));
    }
    return true;
}

[[nodiscard]] bool run_accel_direct_sparse_packet_codegen() {
    static constexpr auto width = 8u;
    static constexpr auto active_mask = 0x55u;
    Kernel1D kernel = [](
                          AccelVar accel,
                          BufferVar<Ray> rays,
                          BufferUInt visibility,
                          BufferVar<SurfaceHit> hits,
                          BufferUInt any_hits) noexcept {
        auto index = dispatch_x();
        if_(index % 2u == 0u, [&] {
            auto ray = rays.read(index);
            auto options = AccelTraceOptions{
                .visibility_mask = visibility.read(index)};
            hits.write(index, accel.intersect(ray, options));
            any_hits.write(
                index, cast<uint>(accel.intersect_any(ray, options)));
        });
    };
    auto compiled = compile_fallback_kernel(
        kernel.function()->function(), width,
        "fallback_accel_direct_sparse_packet_w8");
    if (!compiled.succeeded()) {
        for (auto &&diagnostic : compiled.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    struct alignas(16) Arguments {
        FallbackHostAccelView accel;
        FallbackHostBufferView rays;
        FallbackHostBufferView visibility;
        FallbackHostBufferView hits;
        FallbackHostBufferView any_hits;
    };
    CHECK(compiled.argument_buffer_size == sizeof(Arguments));
    std::array<Ray, width> rays{};
    std::array<uint32_t, width> visibility{};
    std::array<SurfaceHit, width> hits{};
    std::array<uint32_t, width> any_hits{};
    for (auto lane = uint32_t{0u}; lane < width; lane++) {
        rays[lane] = Ray{
            .compressed_origin = {1.0f, 2.0f, 3.0f},
            .compressed_t_min = 4.0f,
            .compressed_direction = {5.0f, 6.0f, 7.0f},
            .compressed_t_max = 8.0f,
        };
        visibility[lane] = 0x5au;
        hits[lane] = SurfaceHit{
            .inst = 0xdeadbeefu,
            .prim = 0xcafebabeu,
            .bary = {-1.0f, -2.0f},
            .committed_ray_t = -3.0f,
        };
        any_hits[lane] = 0xabcdef01u;
    }
    AccelDirectPacketProbe probe{
        .expected_lane_count = width,
        .expected_active_mask = active_mask,
    };
    Arguments arguments{
        .accel = {
            .accel = &probe,
            .trace_closest = accel_direct_closest_probe,
            .trace_any = accel_direct_any_probe,
        },
        .rays = {rays.data(), sizeof(rays)},
        .visibility = {visibility.data(), sizeof(visibility)},
        .hits = {hits.data(), sizeof(hits)},
        .any_hits = {any_hits.data(), sizeof(any_hits)},
    };
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(compiled.entry);
    auto config = launch_1d(width, width);
    entry(&arguments, nullptr, &config, width);
    if (!probe.valid) {
        std::cerr << "sparse direct packet failure code: "
                  << probe.failure_code << '\n';
    }
    CHECK(probe.valid);
    CHECK(probe.closest_calls == 1u);
    CHECK(probe.any_calls == 1u);
    for (auto lane = uint32_t{0u}; lane < width; lane++) {
        if ((active_mask & (1u << lane)) != 0u) {
            CHECK(hits[lane].inst == 10u + lane);
            CHECK(hits[lane].prim == 20u + lane);
            CHECK(hits[lane].bary.x ==
                  0.125f + static_cast<float>(lane));
            CHECK(hits[lane].bary.y ==
                  0.25f + static_cast<float>(lane));
            CHECK(hits[lane].committed_ray_t ==
                  30.0f + static_cast<float>(lane));
            CHECK(any_hits[lane] == 1u);
        } else {
            CHECK(hits[lane].inst == 0xdeadbeefu);
            CHECK(hits[lane].prim == 0xcafebabeu);
            CHECK(hits[lane].bary.x == -1.0f);
            CHECK(hits[lane].bary.y == -2.0f);
            CHECK(hits[lane].committed_ray_t == -3.0f);
            CHECK(any_hits[lane] == 0xabcdef01u);
        }
    }
    return true;
}

[[nodiscard]] bool run_accel_direct_packet_codegen() {
    return check_accel_direct_packet_ir_shape() &&
           run_accel_direct_packet_codegen_case(1u, 1u) &&
           run_accel_direct_packet_codegen_case(2u, 1u) &&
           run_accel_direct_packet_codegen_case(4u, 3u) &&
           run_accel_direct_packet_codegen_case(8u, 5u) &&
           run_accel_direct_packet_codegen_case(16u, 3u) &&
           run_accel_direct_sparse_packet_codegen();
}

struct RayQueryPacketProbe {
    uint32_t calls{0u};
    uint32_t lane_count{0u};
    uint64_t mask{0u};
    uint32_t expected_lane_count{0u};
    uint64_t expected_mask{0u};
    FallbackHostAccelRayQueryProceed *expected_proceed{nullptr};
    bool valid{true};
};

void ray_query_packet_probe_impl(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) {
    auto *probe = static_cast<RayQueryPacketProbe *>(states[0u]->accel);
    probe->calls++;
    probe->lane_count = lane_count;
    probe->mask = active_mask_bits;
    probe->valid &= lane_count == probe->expected_lane_count &&
                    active_mask_bits == probe->expected_mask;
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        auto active = (active_mask_bits & (uint64_t{1u} << lane)) != 0u;
        if (!active) {
            probe->valid &= states[lane] == nullptr;
            continue;
        }
        auto *state = states[lane];
        probe->valid &= state != nullptr && state->accel == probe &&
                        state->proceed == probe->expected_proceed &&
                        state->time == 0.0f &&
                        state->visibility_mask == 0x5au &&
                        state->terminate_on_first == 0u &&
                        state->cursor_valid == 0u &&
                        state->candidate_kind == 0u &&
                        state->candidate_committed == 0u &&
                        state->terminated == 0u &&
                        state->procedural_cursor_valid == 0u &&
                        state->candidate_batch_initialized == 0u &&
                        state->procedural_batch_initialized == 0u &&
                        state->committed.inst == ~0u &&
                        state->committed.prim == ~0u &&
                        luisa::bit_cast<uint32_t>(
                            state->committed.bary[0u]) == 0u &&
                        luisa::bit_cast<uint32_t>(
                            state->committed.bary[1u]) == 0u &&
                        state->committed.kind == 0u &&
                        luisa::bit_cast<uint32_t>(
                            state->committed.t) == 0u;
        constexpr std::array expected_ray{
            1.0f, 2.0f, 3.0f, 0.25f,
            4.0f, 5.0f, 6.0f, 7.0f};
        for (auto component = uint32_t{0u};
             component < expected_ray.size(); component++) {
            probe->valid &=
                state->world_ray[component] == expected_ray[component];
        }
        for (auto previous = uint32_t{0u}; previous < lane; previous++) {
            probe->valid &= states[previous] != state;
        }
        state->committed = FallbackHostRayQueryCommittedHit{
            .inst = 10u + lane,
            .prim = 20u + lane,
            .bary = {0.125f, 0.25f},
            .kind = static_cast<uint32_t>(
                FallbackHostRayQueryCandidateKind::surface),
            .t = 30.0f + static_cast<float>(lane),
        };
        state->terminated = 1u;
    }
}

void ray_query_packet_probe_narrow(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) {
    ray_query_packet_probe_impl(
        lane_count, active_mask_bits, states);
}

void ray_query_packet_probe_wide(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) {
    ray_query_packet_probe_impl(
        lane_count, active_mask_bits, states);
}

[[nodiscard]] bool run_ray_query_packet_codegen_case(
    uint32_t width, uint32_t active_lanes,
    bool expect_wide, bool disable_lazy_batch_init = false,
    bool disable_packed_init = false) {
    ScopedEnvironmentVariable lazy_batch_init{
        "LUISA_SIMD_DISABLE_RAY_QUERY_LAZY_BATCH_INIT",
        disable_lazy_batch_init ? "1" : nullptr};
    ScopedEnvironmentVariable packed_init{
        "LUISA_SIMD_DISABLE_RAY_QUERY_PACKED_INIT",
        disable_packed_init ? "1" : nullptr};
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("ray_query_packet");
    auto *accel = kernel->create_resource_argument(Type::of<Accel>());
    auto *ray = kernel->create_value_argument(Type::of<Ray>());
    auto *output = kernel->create_resource_argument(
        Type::buffer(Type::of<luisa::uint4>()));
    auto *entry_block = kernel->create_body_block();
    auto *dispatch_id = module.create_dispatch_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    auto three_value = uint32_t{3u};
    auto visibility_value = uint32_t{0x5au};
    auto *three = module.create_constant(
        Type::of<uint32_t>(), &three_value);
    auto *visibility = module.create_constant(
        Type::of<uint32_t>(), &visibility_value);
    auto *query_type = Type::custom("LC_RayQueryAll");
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry_block);
    auto *x = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero});
    auto *query_value = builder.call(
        query_type, xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL,
        {accel, ray, visibility});
    auto *query = builder.alloca_local(query_type);
    builder.store(query, query_value);
    builder.call(
        xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_PROCEED,
        {query});
    auto *committed = builder.call(
        Type::of<CommittedHit>(),
        xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_COMMITTED_HIT,
        {query});
    auto *inst = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {committed, zero});
    auto *prim = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {committed, one});
    auto *kind = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {committed, three});
    auto *metadata = builder.call(
        Type::of<luisa::uint4>(), xir::ArithmeticOp::AGGREGATE,
        {inst, prim, kind, x});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {output, x, metadata});
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return false;
    }
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto llvm_module = luisa::make_unique<::llvm::Module>(
        "simd-ray-query-packet", *context);
    auto name = std::string{"fallback_ray_query_packet"};
    auto codegen = lower_schedule_to_llvm(
        *llvm_module, *lowered.function, width, name,
        false, {}, true, false);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    struct alignas(16) Arguments {
        FallbackHostAccelView accel;
        Ray ray;
        FallbackHostBufferView output;
    };
    CHECK(codegen.argument_buffer_size == sizeof(Arguments));
    CHECK(!::llvm::verifyModule(*llvm_module, &::llvm::errs()));
    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    llvm_module->print(stream, nullptr);
    stream.flush();
    CHECK(ir.find("ray.query.state") != std::string::npos);
    CHECK(ir.find("ray.query.packet") != std::string::npos);
    CHECK(ir.find("ray.query.proceed.lane") == std::string::npos);
    CHECK(count_occurrences(ir, "call void %") == 1u);
    auto scatter_calls =
        count_occurrences(ir, "call void @llvm.masked.scatter");
    auto expect_packed = width != 2u && !disable_packed_init;
    // W1 writes the result uint4 as one contiguous store, not four scatters.
    CHECK(scatter_calls ==
          (width == 2u || disable_lazy_batch_init ? 38u : 32u) -
              (expect_packed ? 5u : 0u) - (width == 1u ? 4u : 0u));
    CHECK(count_occurrences(ir, "llvm.masked.gather") >= 9u);

    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(llvm_module), std::move(context)));
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(function != nullptr);

    RayQueryPacketProbe probe;
    luisa::vector<luisa::uint4> values(width);
    std::fill(
        values.begin(), values.end(),
        luisa::make_uint4(0xdeadbeefu));
    auto expected_proceed = expect_wide ?
                                ray_query_packet_probe_wide :
                                ray_query_packet_probe_narrow;
    probe.expected_lane_count = width;
    probe.expected_mask = (uint64_t{1u} << active_lanes) - 1u;
    probe.expected_proceed = expected_proceed;
    Arguments arguments{
        .accel = {
            .accel = &probe,
            .ray_query_proceed = ray_query_packet_probe_narrow,
            .ray_query_proceed_wide = ray_query_packet_probe_wide,
        },
        .ray = {
            .compressed_origin = {1.0f, 2.0f, 3.0f},
            .compressed_t_min = 0.25f,
            .compressed_direction = {4.0f, 5.0f, 6.0f},
            .compressed_t_max = 7.0f,
        },
        .output = {values.data(), sizeof(values)},
    };
    auto config = launch_1d(active_lanes, width);
    function(&arguments, nullptr, &config, active_lanes);
    CHECK(probe.valid);
    CHECK(probe.calls == 1u);
    CHECK(probe.lane_count == width);
    CHECK(probe.mask == probe.expected_mask);
    for (auto lane = uint32_t{0u}; lane < width; lane++) {
        auto expected = lane < active_lanes ?
                            luisa::make_uint4(
                                10u + lane, 20u + lane,
                                static_cast<uint32_t>(
                                    FallbackHostRayQueryCandidateKind::surface),
                                lane) :
                            luisa::make_uint4(0xdeadbeefu);
        CHECK(luisa::all(values[lane] == expected));
    }
    return true;
}

[[nodiscard]] bool run_ray_query_packet_codegen() {
    return run_ray_query_packet_codegen_case(1u, 1u, false) &&
           run_ray_query_packet_codegen_case(1u, 1u, false, false, true) &&
           run_ray_query_packet_codegen_case(2u, 2u, false) &&
           run_ray_query_packet_codegen_case(4u, 3u, false) &&
           run_ray_query_packet_codegen_case(8u, 5u, true) &&
           run_ray_query_packet_codegen_case(8u, 5u, true, true) &&
           run_ray_query_packet_codegen_case(
               8u, 5u, true, false, true) &&
           run_ray_query_packet_codegen_case(16u, 3u, true);
}

struct RayQueryStatusProbe {
    uint32_t calls{0u};
    uint64_t mask{0u};
    uint32_t expected_lane_count{0u};
    FallbackHostAccelRayQueryProceed *expected_proceed{nullptr};
    bool valid{true};
};

[[nodiscard]] uint64_t ray_query_status_reference(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) noexcept {
    auto lane_mask = (uint64_t{1u} << lane_count) - 1u;
    auto active = active_mask_bits & lane_mask;
    auto status = uint64_t{0u};
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        auto bit = uint64_t{1u} << lane;
        if ((active & bit) == 0u) { continue; }
        auto *state = states[lane];
        if (state->terminated != 0u) {
            status |= bit << fallback_host_ray_query_terminated_status_shift;
        }
        switch (static_cast<FallbackHostRayQueryCandidateKind>(
            state->candidate_kind)) {
            case FallbackHostRayQueryCandidateKind::surface:
                status |= bit << fallback_host_ray_query_surface_status_shift;
                break;
            case FallbackHostRayQueryCandidateKind::procedural:
                status |= bit << fallback_host_ray_query_procedural_status_shift;
                break;
            default: break;
        }
    }
    return status;
}

[[nodiscard]] bool run_ray_query_status_pack() {
    constexpr std::array widths{1u, 2u, 4u, 8u, 16u};
    for (auto width : widths) {
        std::array<FallbackHostRayQueryState, 16u> storage{};
        std::array<FallbackHostRayQueryState *, 16u> states{};
        for (auto lane = uint32_t{0u}; lane < width; lane++) {
            auto &state = storage[lane];
            state.terminated = (lane % 3u) == 0u ? 1u : 0u;
            state.candidate_kind = lane % 4u;
            states[lane] = &state;
        }
        auto lane_mask = (uint64_t{1u} << width) - 1u;
        constexpr std::array sparse_patterns{
            uint64_t{0u}, uint64_t{1u}, uint64_t{0xaaaau},
            uint64_t{0x8421u}, ~uint64_t{0u}};
        for (auto pattern : sparse_patterns) {
            auto mask = pattern & lane_mask;
            auto sparse_states = states;
            for (auto lane = uint32_t{0u}; lane < width; lane++) {
                if ((mask & (uint64_t{1u} << lane)) == 0u) {
                    sparse_states[lane] = nullptr;
                }
            }
            auto input_mask = mask | (uint64_t{1u} << 63u);
            CHECK(fallback_host_ray_query_pack_status(
                      width, input_mask, sparse_states.data()) ==
                  ray_query_status_reference(
                      width, input_mask, sparse_states.data()));
        }
        CHECK(fallback_host_ray_query_pack_status(
                  width, lane_mask, states.data()) ==
              ray_query_status_reference(
                  width, lane_mask, states.data()));
        if (width == 16u) {
            for (auto pattern : sparse_patterns) {
                auto mask = pattern & lane_mask;
                auto sparse_states = states;
                for (auto lane = uint32_t{0u}; lane < width; lane++) {
                    if ((mask & (uint64_t{1u} << lane)) == 0u) {
                        sparse_states[lane] = nullptr;
                    }
                }
                auto input_mask = mask | (uint64_t{1u} << 63u);
                CHECK(fallback_host_ray_query_pack_procedural_wide_status(
                          width, input_mask, sparse_states.data()) ==
                      ray_query_status_reference(
                          width, input_mask, sparse_states.data()));
            }
        }
    }
    CHECK(!fallback_host_ray_query_use_procedural_wide_status(
        8u, true, true));
    CHECK(!fallback_host_ray_query_use_procedural_wide_status(
        16u, false, false));
    CHECK(!fallback_host_ray_query_use_procedural_wide_status(
        16u, false, true));
    CHECK(!fallback_host_ray_query_use_procedural_wide_status(
        16u, true, false));
    CHECK(fallback_host_ray_query_use_procedural_wide_status(
        16u, true, true));
    return true;
}

[[nodiscard]] uint32_t embree_tnear_bits_for_probe(
    float tnear) noexcept {
    constexpr auto sign_bit = 0x80000000u;
    constexpr auto magnitude_mask = 0x7fffffffu;
    constexpr auto minimum_normal_bits = 0x00800000u;
    constexpr auto infinity_bits = 0x7f800000u;
    auto bits = luisa::bit_cast<uint32_t>(tnear);
    auto magnitude = bits & magnitude_mask;
    if (magnitude >= infinity_bits) { return bits; }
    if (magnitude == 0u) { return sign_bit | minimum_normal_bits; }
    bits = (bits & sign_bit) != 0u ? bits + 1u : bits - 1u;
    if ((bits & magnitude_mask) < minimum_normal_bits) {
        bits = sign_bit | minimum_normal_bits;
    }
    return bits;
}

struct RayQueryFilterProbe {
    uint32_t calls{0u};
    uint32_t surface_pipeline_calls{0u};
    uint32_t direct_surface_pipeline_calls{0u};
    uint32_t output_only_surface_pipeline_calls{0u};
    uint32_t output_only_closest_calls{0u};
    uint32_t output_only_any_calls{0u};
    uint32_t direct_output_surface_pipeline_calls{0u};
    uint32_t direct_output_closest_calls{0u};
    uint32_t direct_output_any_calls{0u};
    uint32_t expected_lane_count{0u};
    FallbackHostAccelRayQueryProceed *expected_proceed{nullptr};
    uint32_t expected_direct_output_packet_width{0u};
    size_t expected_state_stride{sizeof(FallbackHostRayQueryState)};
    uint64_t surface_pipeline_candidate_mask{0u};
    bool valid{true};
};

void ray_query_filter_probe_impl(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) noexcept {
    auto *first_state = static_cast<FallbackHostRayQueryState *>(nullptr);
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        if (states[lane] != nullptr) {
            first_state = states[lane];
            break;
        }
    }
    if (first_state == nullptr) { return; }
    auto *probe = static_cast<RayQueryFilterProbe *>(first_state->accel);
    probe->calls++;
    probe->valid &= lane_count == probe->expected_lane_count;
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        auto active =
            (active_mask_bits & (uint64_t{1u} << lane)) != 0u;
        if (!active) {
            probe->valid &= states[lane] == nullptr;
            continue;
        }
        auto *state = states[lane];
        auto valid_state =
            state != nullptr && state->accel == probe &&
            state->proceed == probe->expected_proceed &&
            std::isfinite(state->world_ray[0u]) &&
            state->world_ray[0u] >= 0.0f;
        probe->valid &= valid_state;
        if (!valid_state) { continue; }
        if (state->terminated != 0u) {
            state->candidate_kind = static_cast<uint32_t>(
                FallbackHostRayQueryCandidateKind::none);
            continue;
        }
        if (state->candidate_committed != 0u) {
            state->committed = FallbackHostRayQueryCommittedHit{
                .inst = state->candidate.inst,
                .prim = state->candidate.prim,
                .bary = {
                    state->candidate.bary[0u],
                    state->candidate.bary[1u]},
                .kind = state->candidate_kind,
                .t = state->candidate.t,
            };
            state->candidate_committed = 0u;
            state->candidate_kind = static_cast<uint32_t>(
                FallbackHostRayQueryCandidateKind::none);
            state->terminated = 1u;
            continue;
        }
        auto index = static_cast<uint32_t>(state->world_ray[0u]);
        probe->valid &= state->world_ray[0u] ==
                        static_cast<float>(index);
        auto phase_even = ((index / 3u) & 1u) == 0u;
        auto instance = index % 3u == 0u ? 6u :
                        index % 3u == 1u ? 5u :
                                           99u;
        state->candidate = FallbackHostRayQuerySurfaceHit{
            .inst = instance,
            .prim = index,
            .bary = {
                phase_even ? 0.04f : 0.08f,
                phase_even ? 0.05f : 0.15f},
            .t = 1.0f,
        };
        state->candidate_kind = static_cast<uint32_t>(
            FallbackHostRayQueryCandidateKind::surface);
        state->candidate_committed = 0u;
        state->terminated = 0u;
    }
}

void ray_query_filter_plain_probe(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) noexcept {
    ray_query_filter_probe_impl(
        lane_count, active_mask_bits, states);
}

[[nodiscard]] uint64_t ray_query_filter_status_probe(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) noexcept {
    ray_query_filter_probe_impl(
        lane_count, active_mask_bits, states);
    return fallback_host_ray_query_pack_status(
        lane_count, active_mask_bits, states);
}

void ray_query_filter_pipeline_w1_probe(
    FallbackHostRayQueryState *state, const void *capture,
    const FallbackPacketLaunchConfig *launch_config,
    FallbackHostRayQueryPipelineHandlerW1 *on_candidate) noexcept {
    if (state == nullptr || launch_config == nullptr ||
        on_candidate == nullptr) {
        std::abort();
    }
    std::array states{state};
    // Reuse the explicit-loop oracle's two state transitions: the first
    // publishes one candidate, the JIT callback handles it synchronously,
    // and the second commits or observes termination. This proves that the
    // opaque capture thunk is behaviorally identical without teaching the
    // host probe its layout.
    ray_query_filter_probe_impl(1u, 1u, states.data());
    on_candidate(
        state, capture, launch_config,
        static_cast<uint32_t>(
            FallbackHostRayQueryCandidateKind::surface));
    ray_query_filter_probe_impl(1u, 1u, states.data());
    state->candidate_kind = static_cast<uint32_t>(
        FallbackHostRayQueryCandidateKind::none);
    state->candidate_committed = 0u;
    state->terminated = 1u;
}

void ray_query_surface_filter_plain_probe(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) noexcept {
    auto *first_state = static_cast<FallbackHostRayQueryState *>(nullptr);
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        if (((active_mask_bits >> lane) & 1u) != 0u) {
            first_state = states[lane];
            break;
        }
    }
    if (first_state == nullptr) { return; }
    auto *probe = static_cast<RayQueryFilterProbe *>(
        first_state->accel);
    probe->calls++;
    probe->valid &= lane_count == probe->expected_lane_count;
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        auto active =
            (active_mask_bits & (uint64_t{1u} << lane)) != 0u;
        if (!active) { continue; }
        auto *state = states[lane];
        auto valid_state =
            state != nullptr && state->accel == probe &&
            state->proceed == probe->expected_proceed;
        probe->valid &= valid_state;
        if (!valid_state) { continue; }
        if (state->candidate_kind == static_cast<uint32_t>(
                                         FallbackHostRayQueryCandidateKind::surface)) {
            if (state->candidate_committed != 0u) {
                state->committed = FallbackHostRayQueryCommittedHit{
                    .inst = state->candidate.inst,
                    .prim = state->candidate.prim,
                    .bary = {
                        state->candidate.bary[0u],
                        state->candidate.bary[1u]},
                    .kind = state->candidate_kind,
                    .t = state->candidate.t,
                };
            }
            state->candidate_kind = static_cast<uint32_t>(
                FallbackHostRayQueryCandidateKind::none);
            state->candidate_committed = 0u;
            state->terminated = 1u;
            continue;
        }
        auto index = static_cast<uint32_t>(state->world_ray[0u]);
        probe->valid &= state->world_ray[0u] ==
                        static_cast<float>(index);
        if ((index & 1u) != 0u) {
            state->terminated = 1u;
            continue;
        }
        auto accepted = (index & 3u) == 0u;
        state->candidate = FallbackHostRayQuerySurfaceHit{
            .inst = accepted ? 6u : 5u,
            .prim = index,
            .bary = {
                accepted ? 0.04f : 0.08f,
                accepted ? 0.05f : 0.15f},
            .t = 1.0f,
        };
        state->candidate_kind = static_cast<uint32_t>(
            FallbackHostRayQueryCandidateKind::surface);
        state->candidate_committed = 0u;
        state->terminated = 0u;
    }
}

[[nodiscard]] uint64_t ray_query_surface_filter_status_probe(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) noexcept {
    ray_query_surface_filter_plain_probe(
        lane_count, active_mask_bits, states);
    return fallback_host_ray_query_pack_status(
        lane_count, active_mask_bits, states);
}

void ray_query_surface_filter_pipeline_probe_impl(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states,
    void *ray_packet,
    const FallbackPacketLaunchConfig *launch_config,
    FallbackHostRayQuerySurfaceFilterHandler *on_surface,
    FallbackHostRayQueryDirectSurfaceFilterHandler *on_surface_direct,
    bool use_direct_surface_candidate) noexcept {
    if (states == nullptr || launch_config == nullptr ||
        on_surface == nullptr ||
        (use_direct_surface_candidate &&
         on_surface_direct == nullptr)) {
        std::abort();
    }
    auto *first_state = static_cast<FallbackHostRayQueryState *>(nullptr);
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        if (((active_mask_bits >> lane) & 1u) != 0u) {
            first_state = states[lane];
            break;
        }
    }
    if (first_state == nullptr) { std::abort(); }
    auto *probe = static_cast<RayQueryFilterProbe *>(
        first_state->accel);
    probe->surface_pipeline_calls++;
    probe->direct_surface_pipeline_calls +=
        use_direct_surface_candidate;
    probe->valid &= lane_count == probe->expected_lane_count;
    FallbackHostRayQueryState *previous_state = nullptr;
    auto previous_lane = uint32_t{0u};
    probe->valid &= lane_count == 2u ?
                        ray_packet == nullptr :
                        ray_packet != nullptr;
    auto candidates = uint64_t{0u};
    std::array<FallbackHostRayQuerySurfaceHit, 16u> candidate_hits{};
    std::array<uint32_t,
               fallback_host_accel_ray_packet_field_count * 16u>
        direct_ray_packet{};
    std::array<uint32_t, 8u * 16u> direct_hit_packet{};
    if (ray_packet != nullptr) {
        auto *packet_words = static_cast<uint32_t *>(ray_packet);
        for (auto field = uint32_t{0u};
             field < fallback_host_accel_ray_packet_field_count;
             field++) {
            for (auto lane = uint32_t{0u};
                 lane < lane_count; lane++) {
                direct_ray_packet[field * lane_count + lane] =
                    packet_words[field * lane_count + lane];
            }
        }
    }
    if (use_direct_surface_candidate) {
        for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
            direct_ray_packet[fallback_host_accel_ray_tfar_field * lane_count + lane] =
                luisa::bit_cast<uint32_t>(1.0f);
            direct_hit_packet[3u * lane_count + lane] =
                luisa::bit_cast<uint32_t>(0.04f);
            direct_hit_packet[4u * lane_count + lane] =
                luisa::bit_cast<uint32_t>(0.05f);
            direct_hit_packet[5u * lane_count + lane] = 0u;
            direct_hit_packet[7u * lane_count + lane] = 6u;
        }
    }
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        auto active =
            (active_mask_bits & (uint64_t{1u} << lane)) != 0u;
        if (!active) {
            probe->valid &= states[lane] == nullptr;
            if (ray_packet != nullptr) {
                auto *packet_words =
                    static_cast<uint32_t *>(ray_packet);
                for (auto field = uint32_t{0u};
                     field < fallback_host_accel_ray_packet_field_count;
                     field++) {
                    auto safe_bits =
                        field == 6u ? 0x3f800000u : 0u;
                    probe->valid &=
                        packet_words[field * lane_count + lane] ==
                        safe_bits;
                }
            }
            continue;
        }
        auto *state = states[lane];
        if (previous_state != nullptr) {
            auto previous_address = reinterpret_cast<uintptr_t>(
                previous_state);
            auto state_address = reinterpret_cast<uintptr_t>(state);
            probe->valid &= state_address - previous_address ==
                            (lane - previous_lane) *
                                probe->expected_state_stride;
        }
        previous_state = state;
        previous_lane = lane;
        auto valid_state =
            state != nullptr && state->accel == probe &&
            state->proceed == probe->expected_proceed &&
            state->terminated == 0u;
        probe->valid &= valid_state;
        if (!valid_state) { continue; }
        auto index = static_cast<uint32_t>(state->world_ray[0u]);
        probe->valid &= state->world_ray[0u] ==
                        static_cast<float>(index);
        if (ray_packet != nullptr) {
            auto *packet_words = static_cast<uint32_t *>(ray_packet);
            auto packet_word = [&](uint32_t field) noexcept {
                return packet_words[field * lane_count + lane];
            };
            probe->valid &= packet_word(0u) ==
                            luisa::bit_cast<uint32_t>(
                                state->world_ray[0u]);
            probe->valid &= packet_word(1u) ==
                            luisa::bit_cast<uint32_t>(
                                state->world_ray[1u]);
            probe->valid &= packet_word(2u) ==
                            luisa::bit_cast<uint32_t>(
                                state->world_ray[2u]);
            probe->valid &= packet_word(3u) ==
                            embree_tnear_bits_for_probe(
                                state->world_ray[3u]);
            probe->valid &= packet_word(4u) ==
                            luisa::bit_cast<uint32_t>(
                                state->world_ray[4u]);
            probe->valid &= packet_word(5u) ==
                            luisa::bit_cast<uint32_t>(
                                state->world_ray[5u]);
            probe->valid &= packet_word(6u) ==
                            luisa::bit_cast<uint32_t>(
                                state->world_ray[6u]);
            probe->valid &= packet_word(7u) ==
                            luisa::bit_cast<uint32_t>(state->time);
            probe->valid &= packet_word(8u) ==
                            luisa::bit_cast<uint32_t>(
                                state->world_ray[7u]);
            probe->valid &= packet_words[9u * lane_count + lane] ==
                            state->visibility_mask;
            probe->valid &= packet_words[10u * lane_count + lane] == lane;
            probe->valid &= packet_word(11u) == 0u;
        }
        if ((index & 1u) != 0u) {
            state->terminated = 1u;
            continue;
        }
        auto accepted = (index & 3u) == 0u;
        auto candidate = FallbackHostRayQuerySurfaceHit{
            .inst = accepted ? 6u : 5u,
            .prim = index,
            .bary = {
                accepted ? 0.04f : 0.08f,
                accepted ? 0.05f : 0.15f},
            .t = 1.0f,
        };
        candidate_hits[lane] = candidate;
        if (use_direct_surface_candidate) {
            direct_ray_packet[fallback_host_accel_ray_tfar_field * lane_count + lane] =
                luisa::bit_cast<uint32_t>(candidate.t);
            direct_hit_packet[3u * lane_count + lane] =
                luisa::bit_cast<uint32_t>(candidate.bary[0u]);
            direct_hit_packet[4u * lane_count + lane] =
                luisa::bit_cast<uint32_t>(candidate.bary[1u]);
            direct_hit_packet[5u * lane_count + lane] = candidate.prim;
            direct_hit_packet[7u * lane_count + lane] = candidate.inst;
        } else {
            state->candidate = candidate;
            state->candidate_kind = static_cast<uint32_t>(
                FallbackHostRayQueryCandidateKind::surface);
            state->candidate_committed = 0u;
        }
        candidates |= uint64_t{1u} << lane;
    }
    probe->surface_pipeline_candidate_mask |= candidates;
    auto committed = uint64_t{0u};
    if (candidates != 0u) {
        if (use_direct_surface_candidate) {
            on_surface_direct(
                lane_count, candidates,
                direct_ray_packet.data(), direct_hit_packet.data(),
                &committed);
            probe->valid &= (committed & ~candidates) == 0u;
        } else {
            on_surface(
                lane_count, candidates, states, launch_config);
        }
    }
    auto remaining = candidates;
    while (remaining != 0u) {
        auto lane = static_cast<uint32_t>(
            std::countr_zero(remaining));
        remaining &= remaining - 1u;
        auto *state = states[lane];
        auto accepted = use_direct_surface_candidate ?
                            ((committed >> lane) & 1u) != 0u :
                            state->candidate_committed != 0u;
        if (accepted) {
            auto candidate = use_direct_surface_candidate ?
                                 candidate_hits[lane] :
                                 state->candidate;
            state->committed = FallbackHostRayQueryCommittedHit{
                .inst = candidate.inst,
                .prim = candidate.prim,
                .bary = {
                    candidate.bary[0u],
                    candidate.bary[1u]},
                .kind = static_cast<uint32_t>(FallbackHostRayQueryCandidateKind::surface),
                .t = candidate.t,
            };
        }
        state->candidate_kind = static_cast<uint32_t>(
            FallbackHostRayQueryCandidateKind::none);
        state->candidate_committed = 0u;
        state->terminated = 1u;
    }
}

void ray_query_surface_filter_pipeline_probe(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states,
    const FallbackPacketLaunchConfig *launch_config,
    FallbackHostRayQuerySurfaceFilterHandler *on_surface) noexcept {
    ray_query_surface_filter_pipeline_probe_impl(
        lane_count, active_mask_bits, states, nullptr,
        launch_config, on_surface, nullptr, false);
}

void ray_query_surface_filter_packet_pipeline_probe(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states,
    void *ray_packet,
    const FallbackPacketLaunchConfig *launch_config,
    FallbackHostRayQuerySurfaceFilterHandler *on_surface,
    FallbackHostRayQueryDirectSurfaceFilterHandler *on_surface_direct) noexcept {
    ray_query_surface_filter_pipeline_probe_impl(
        lane_count, active_mask_bits, states, ray_packet,
        launch_config, on_surface, on_surface_direct, true);
}

void ray_query_surface_filter_packet_pipeline_oracle_probe(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states,
    void *ray_packet,
    const FallbackPacketLaunchConfig *launch_config,
    FallbackHostRayQuerySurfaceFilterHandler *on_surface,
    FallbackHostRayQueryDirectSurfaceFilterHandler *on_surface_direct) noexcept {
    ray_query_surface_filter_pipeline_probe_impl(
        lane_count, active_mask_bits, states, ray_packet,
        launch_config, on_surface, on_surface_direct, false);
}

void ray_query_empty_surface_filter_packet_pipeline_probe(
    uint32_t lane_count, uint32_t ray_packet_width,
    uint64_t active_mask_bits,
    void *accel, FallbackHostRayQueryOutputPacket *outputs,
    void *ray_packet, uint32_t terminate_on_first) noexcept {
    if (accel == nullptr || outputs == nullptr || ray_packet == nullptr ||
        terminate_on_first > 1u) {
        std::abort();
    }
    auto *probe = static_cast<RayQueryFilterProbe *>(accel);
    probe->output_only_surface_pipeline_calls++;
    probe->output_only_closest_calls += terminate_on_first == 0u;
    probe->output_only_any_calls += terminate_on_first != 0u;
    probe->valid &= lane_count == probe->expected_lane_count;
    probe->valid &= ray_packet_width == lane_count ||
                    (lane_count == 16u &&
                     (ray_packet_width == 4u ||
                      ray_packet_width == 8u));
    auto *packet_words = static_cast<uint32_t *>(ray_packet);
    auto packet_word = [&](uint32_t field, uint32_t lane) noexcept {
        return packet_words[field * ray_packet_width + lane];
    };
    auto lane_mask = (uint64_t{1u} << lane_count) - 1u;
    auto expected_mask = active_mask_bits & lane_mask;
    auto active_count = static_cast<uint32_t>(
        std::popcount(expected_mask));
    auto compact = ray_packet_width < lane_count;
    auto observed_mask = uint64_t{0u};
    for (auto packet_lane = uint32_t{0u};
         packet_lane < ray_packet_width; packet_lane++) {
        auto active = compact ? packet_lane < active_count :
                                (expected_mask &
                                 (uint64_t{1u} << packet_lane)) != 0u;
        if (!active) {
            for (auto field = uint32_t{0u};
                 field < fallback_host_accel_ray_packet_field_count;
                 field++) {
                auto safe_bits = field == 6u ? 0x3f800000u : 0u;
                probe->valid &=
                    packet_word(field, packet_lane) == safe_bits;
            }
            continue;
        }
        auto lane = packet_word(10u, packet_lane);
        probe->valid &= lane < lane_count &&
                        (expected_mask & (uint64_t{1u} << lane)) != 0u &&
                        (observed_mask & (uint64_t{1u} << lane)) == 0u;
        if (lane >= lane_count) { continue; }
        observed_mask |= uint64_t{1u} << lane;
        probe->valid &= outputs->t_min[lane] == 0.0f;
        probe->valid &= outputs->t_max[lane] == 100.0f;
        probe->valid &= outputs->committed_inst[lane] == ~0u;
        probe->valid &= outputs->committed_prim[lane] == ~0u;
        probe->valid &= outputs->committed_bary_x[lane] == 0.0f;
        probe->valid &= outputs->committed_bary_y[lane] == 0.0f;
        probe->valid &= outputs->committed_kind[lane] == 0u;
        probe->valid &= outputs->committed_t[lane] == 0.0f;
        auto index = packet_word(0u, packet_lane);
        probe->valid &= packet_word(1u, packet_lane) == 0u;
        probe->valid &= packet_word(2u, packet_lane) == 0u;
        probe->valid &= packet_word(3u, packet_lane) ==
                        embree_tnear_bits_for_probe(0.0f);
        probe->valid &= packet_word(4u, packet_lane) == 0u;
        probe->valid &= packet_word(5u, packet_lane) == 0u;
        probe->valid &= packet_word(6u, packet_lane) ==
                        luisa::bit_cast<uint32_t>(1.0f);
        probe->valid &= packet_word(7u, packet_lane) == 0u;
        probe->valid &= packet_word(8u, packet_lane) ==
                        luisa::bit_cast<uint32_t>(100.0f);
        probe->valid &= packet_word(9u, packet_lane) == 0xffu;
        probe->valid &= packet_word(11u, packet_lane) == 0u;
        probe->valid &= luisa::bit_cast<float>(index) >= 0.0f;
    }
    probe->valid &= observed_mask == expected_mask;
}

void ray_query_direct_output_surface_filter_packet_pipeline_probe(
    uint32_t lane_count, uint32_t ray_packet_width,
    uint64_t active_mask_bits,
    void *accel, FallbackHostRayQueryOutputPacket *outputs,
    void *ray_packet, uint32_t terminate_on_first,
    FallbackHostRayQueryDirectSurfaceFilterHandler *on_surface_direct) noexcept {
    if (accel == nullptr || outputs == nullptr || ray_packet == nullptr ||
        on_surface_direct == nullptr || terminate_on_first > 1u) {
        std::abort();
    }
    auto *probe = static_cast<RayQueryFilterProbe *>(accel);
    probe->direct_output_surface_pipeline_calls++;
    probe->direct_output_closest_calls += terminate_on_first == 0u;
    probe->direct_output_any_calls += terminate_on_first != 0u;
    probe->valid &= lane_count == probe->expected_lane_count;
    probe->valid &=
        probe->expected_direct_output_packet_width == 0u ||
        ray_packet_width ==
            probe->expected_direct_output_packet_width;
    probe->valid &= ray_packet_width == lane_count ||
                    (lane_count == 16u &&
                     (ray_packet_width == 4u ||
                      ray_packet_width == 8u));
    auto *packet_words = static_cast<uint32_t *>(ray_packet);
    auto packet_word = [&](uint32_t field,
                           uint32_t packet_lane) noexcept {
        return packet_words[field * ray_packet_width + packet_lane];
    };
    auto physical_packet_width =
        ray_packet_width == 2u ? 4u : ray_packet_width;
    std::array<uint32_t,
               fallback_host_accel_ray_packet_field_count * 16u>
        candidate_ray_packet{};
    std::array<uint32_t, 8u * 16u> candidate_hit_packet{};
    for (auto lane = uint32_t{0u}; lane < physical_packet_width; lane++) {
        candidate_ray_packet[6u * physical_packet_width + lane] =
            luisa::bit_cast<uint32_t>(1.0f);
    }
    for (auto field = uint32_t{0u};
         field < fallback_host_accel_ray_packet_field_count; field++) {
        for (auto packet_lane = uint32_t{0u};
             packet_lane < ray_packet_width; packet_lane++) {
            candidate_ray_packet[field * physical_packet_width + packet_lane] =
                packet_word(field, packet_lane);
        }
    }
    auto lane_mask = (uint64_t{1u} << lane_count) - 1u;
    auto expected_mask = active_mask_bits & lane_mask;
    auto active_count = static_cast<uint32_t>(
        std::popcount(expected_mask));
    auto compact = ray_packet_width < lane_count;
    auto candidates = uint64_t{0u};
    auto logical_candidates = uint64_t{0u};
    auto observed_mask = uint64_t{0u};
    for (auto packet_lane = uint32_t{0u};
         packet_lane < ray_packet_width; packet_lane++) {
        auto active = compact ? packet_lane < active_count :
                                (expected_mask &
                                 (uint64_t{1u} << packet_lane)) != 0u;
        if (!active) {
            for (auto field = uint32_t{0u};
                 field < fallback_host_accel_ray_packet_field_count;
                 field++) {
                auto safe_bits = field == 6u ? 0x3f800000u : 0u;
                probe->valid &=
                    packet_word(field, packet_lane) == safe_bits;
            }
            continue;
        }
        auto lane = packet_word(10u, packet_lane);
        probe->valid &= lane < lane_count &&
                        (expected_mask & (uint64_t{1u} << lane)) != 0u &&
                        (observed_mask & (uint64_t{1u} << lane)) == 0u;
        if (lane >= lane_count) { continue; }
        observed_mask |= uint64_t{1u} << lane;
        probe->valid &= packet_word(3u, packet_lane) ==
                        embree_tnear_bits_for_probe(
                            outputs->t_min[lane]);
        probe->valid &= outputs->t_max[lane] == 100.0f;
        probe->valid &= outputs->committed_inst[lane] == ~0u;
        probe->valid &= outputs->committed_prim[lane] == ~0u;
        probe->valid &= outputs->committed_bary_x[lane] == 0.0f;
        probe->valid &= outputs->committed_bary_y[lane] == 0.0f;
        probe->valid &= outputs->committed_kind[lane] == 0u;
        probe->valid &= outputs->committed_t[lane] == 0.0f;
        auto origin_x = luisa::bit_cast<float>(
            packet_word(0u, packet_lane));
        auto dispatch_index = static_cast<uint32_t>(origin_x);
        probe->valid &= origin_x ==
                        static_cast<float>(dispatch_index);
        if ((dispatch_index & 1u) != 0u) { continue; }
        candidates |= uint64_t{1u} << packet_lane;
        logical_candidates |= uint64_t{1u} << lane;
        candidate_ray_packet[fallback_host_accel_ray_tfar_field * physical_packet_width + packet_lane] =
            luisa::bit_cast<uint32_t>(1.0f);
        candidate_hit_packet[3u * physical_packet_width + packet_lane] =
            luisa::bit_cast<uint32_t>(0.04f);
        candidate_hit_packet[4u * physical_packet_width + packet_lane] =
            luisa::bit_cast<uint32_t>(0.05f);
        candidate_hit_packet[5u * physical_packet_width + packet_lane] =
            dispatch_index;
        candidate_hit_packet[7u * physical_packet_width + packet_lane] = 6u;
    }
    probe->valid &= observed_mask == expected_mask;
    probe->surface_pipeline_candidate_mask |= logical_candidates;
    auto committed = uint64_t{0u};
    if (candidates != 0u) {
        on_surface_direct(
            ray_packet_width, candidates,
            candidate_ray_packet.data(), candidate_hit_packet.data(),
            &committed);
    }
    probe->valid &= (committed & ~candidates) == 0u;
    auto remaining = committed;
    while (remaining != 0u) {
        auto packet_lane = static_cast<uint32_t>(
            std::countr_zero(remaining));
        remaining &= remaining - 1u;
        auto lane = candidate_ray_packet[10u * physical_packet_width + packet_lane];
        probe->valid &= lane < lane_count;
        if (lane >= lane_count) { continue; }
        auto dispatch_index =
            candidate_hit_packet[5u * physical_packet_width + packet_lane];
        outputs->committed_inst[lane] = 6u;
        outputs->committed_prim[lane] = dispatch_index;
        outputs->committed_bary_x[lane] = 0.04f;
        outputs->committed_bary_y[lane] = 0.05f;
        outputs->committed_kind[lane] = static_cast<uint32_t>(
            FallbackHostRayQueryCandidateKind::surface);
        outputs->committed_t[lane] = 1.0f;
    }
}

[[nodiscard]] bool run_ast_ray_query_filter_predication() {
    static constexpr auto count = uint32_t{13u};
    Kernel1D kernel = [](AccelVar accel, BufferUInt output) noexcept {
        auto index = dispatch_x();
        auto ray = make_ray(
            make_float3(cast<float>(index), 0.0f, 0.0f),
            make_float3(0.0f, 0.0f, 1.0f), 0.0f, 100.0f);
        static_cast<void>(
            accel.traverse(ray, {})
                .on_surface_candidate(
                    [&](SurfaceCandidate &candidate) noexcept {
                        auto hit = candidate.hit();
                        Bool valid = def(true);
                        $if (hit.inst == 6u) {
                            valid = fract(6.0f * hit.bary.y) < 0.6f;
                        }
                        $elif (hit.inst == 5u) {
                            valid = fract(10.0f * hit.bary.x) < 0.5f;
                        };
                        output.write(index, cast<uint>(valid));
                        candidate.terminate();
                    })
                .trace());
    };

    auto compile = [&](uint32_t width, bool disable) {
        ScopedEnvironmentVariable retain_captured_loop{
            "LUISA_SIMD_DISABLE_CAPTURED_RAY_QUERY_PIPELINE", "1"};
        ScopedEnvironmentVariable force{
            "LUISA_SIMD_FORCE_RAY_QUERY_FILTER_PREDICATION",
            width != 1u && width != 8u ? "1" : nullptr};
        ScopedEnvironmentVariable oracle{
            "LUISA_SIMD_DISABLE_RAY_QUERY_FILTER_PREDICATION",
            disable ? "1" : nullptr};
        return compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_ray_query_filter_w" +
                std::to_string(width) +
                (disable ? "_oracle" : "_candidate"),
            false, width == 8u);
    };

    struct alignas(16) Arguments {
        FallbackHostAccelView accel;
        FallbackHostBufferView output;
    };
    auto execute = [&](const FallbackCompiledKernel &compiled,
                       uint32_t width,
                       std::array<uint32_t, 16u> &output) {
        output.fill(0xdeadbeefu);
        RayQueryFilterProbe probe{
            .expected_lane_count = width,
            .expected_proceed = ray_query_filter_plain_probe,
        };
        FallbackHostAccelInstanceTable instance_table{
            .ray_query_proceed_status =
                ray_query_filter_status_probe,
            .ray_query_proceed_wide_status =
                ray_query_filter_status_probe,
        };
        Arguments arguments{
            .accel = {
                .accel = &probe,
                .instances = &instance_table,
                .ray_query_proceed =
                    ray_query_filter_plain_probe,
                .ray_query_proceed_wide =
                    ray_query_filter_plain_probe,
            },
            .output = {output.data(), sizeof(output)},
        };
        CHECK(compiled.argument_buffer_size == sizeof(Arguments));
        using Entry = void(
            const void *, void *, const FallbackPacketLaunchConfig *,
            uint32_t);
        auto *entry = reinterpret_cast<Entry *>(compiled.entry);
        CHECK(entry != nullptr);
        auto config = launch_1d(count, 16u);
        for (auto first = uint32_t{0u}; first < count;
             first += width) {
            config.thread_index = first;
            entry(&arguments, nullptr, &config, width);
        }
        CHECK(probe.valid);
        CHECK(probe.calls ==
              2u * ((count + width - 1u) / width));
        return true;
    };

    for (auto width : {1u, 2u, 4u, 8u, 16u}) {
        auto candidate = compile(width, false);
        auto oracle = compile(width, true);
        if (!candidate.succeeded() || !oracle.succeeded()) {
            for (auto *compiled : {&candidate, &oracle}) {
                for (auto &&diagnostic : compiled->diagnostics) {
                    std::cerr << diagnostic << '\n';
                }
            }
            return false;
        }
        auto expected_diamonds = width == 1u ? 0u : 2u;
        CHECK(candidate.predicated_ray_query_filter_diamond_count ==
              expected_diamonds);
        CHECK(candidate.direct_output_surface_filter_state_count == 0u);
        CHECK(oracle.predicated_ray_query_filter_diamond_count == 0u);
        CHECK(oracle.direct_output_surface_filter_state_count == 0u);
        CHECK(candidate.predicated_diamond_count ==
              oracle.predicated_diamond_count + expected_diamonds);
        if (width == 8u) {
            CHECK(candidate.schedule_block_count <
                  oracle.schedule_block_count);
            CHECK(candidate.convergence_point_count <
                  oracle.convergence_point_count);
            CHECK(candidate.state_slot_count <= oracle.state_slot_count);
            if (candidate.target_triple.starts_with("x86_64")) {
                CHECK(candidate.assembly.size() <
                      oracle.assembly.size());
            }
        }
        std::array<uint32_t, 16u> candidate_output{};
        std::array<uint32_t, 16u> oracle_output{};
        CHECK(execute(candidate, width, candidate_output));
        CHECK(execute(oracle, width, oracle_output));
        CHECK(std::memcmp(
                  candidate_output.data(), oracle_output.data(),
                  sizeof(candidate_output)) == 0);
        for (auto index = uint32_t{0u}; index < count; index++) {
            auto phase_even = ((index / 3u) & 1u) == 0u;
            auto expected = index % 3u == 2u || phase_even;
            CHECK(candidate_output[index] == expected);
        }
        for (auto index = count; index < candidate_output.size();
             index++) {
            CHECK(candidate_output[index] == 0xdeadbeefu);
        }
    }

    // An equal-shaped filter on SurfaceHit::prim is semantically safe but is
    // outside the measured instance-ID specialization and must fail closed.
    Kernel1D wrong_member = [](
                                AccelVar accel,
                                BufferUInt output) noexcept {
        auto index = dispatch_x();
        auto ray = make_ray(
            make_float3(cast<float>(index), 0.0f, 0.0f),
            make_float3(0.0f, 0.0f, 1.0f), 0.0f, 100.0f);
        static_cast<void>(
            accel.traverse(ray, {})
                .on_surface_candidate(
                    [&](SurfaceCandidate &candidate) noexcept {
                        auto hit = candidate.hit();
                        Bool valid = def(true);
                        $if (hit.prim == 6u) {
                            valid = fract(6.0f * hit.bary.y) < 0.6f;
                        }
                        $elif (hit.prim == 5u) {
                            valid = fract(10.0f * hit.bary.x) < 0.5f;
                        };
                        output.write(index, cast<uint>(valid));
                        candidate.terminate();
                    })
                .trace());
    };
    auto wrong = compile_fallback_kernel(
        wrong_member.function()->function(), 8u,
        "fallback_ast_ray_query_filter_wrong_member");
    CHECK(wrong.succeeded());
    CHECK(wrong.predicated_ray_query_filter_diamond_count == 0u);
    return true;
}

[[nodiscard]] bool run_ast_direct_ray_query_pipeline() {
    static constexpr auto count = uint32_t{13u};
    Callable filter_triangle_hit = [](
                                       Var<TriangleHit> hit) noexcept {
        Bool valid = def(true);
        $if (hit.inst == 6u) {
            valid = fract(6.0f * hit.bary.y) < 0.6f;
        }
        $elif (hit.inst == 5u) {
            valid = fract(10.0f * hit.bary.x) < 0.5f;
        };
        return valid;
    };
    Kernel1D kernel = [&](AccelVar accel, BufferUInt output) noexcept {
        auto index = dispatch_x();
        auto ray = make_ray(
            make_float3(cast<float>(index), 0.0f, 0.0f),
            make_float3(0.0f, 0.0f, 1.0f), 0.0f, 100.0f);
        auto hit = accel.traverse(ray, {})
                       .on_surface_candidate(
                           [&](SurfaceCandidate &candidate) noexcept {
                               $if (filter_triangle_hit(candidate.hit())) {
                                   candidate.commit();
                               }
                               $else {
                                   candidate.terminate();
                               };
                           })
                       .on_procedural_candidate(
                           [](ProceduralCandidate &) noexcept {})
                       .trace();
        output.write(index, hit->inst);
    };

    struct alignas(16) Arguments {
        FallbackHostAccelView accel;
        FallbackHostBufferView output;
    };
    for (auto width : {1u, 2u, 4u, 8u, 16u}) {
        ScopedEnvironmentVariable disable_profitability{
            "LUISA_SIMD_DISABLE_RAY_QUERY_PIPELINE_PROFITABILITY", "1"};
        auto candidate = compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_direct_ray_query_pipeline_w" +
                std::to_string(width));
        FallbackCompiledKernel oracle;
        {
            ScopedEnvironmentVariable disable{
                "LUISA_SIMD_DISABLE_DIRECT_RAY_QUERY_PIPELINE", "1"};
            oracle = compile_fallback_kernel(
                kernel.function()->function(), width,
                "fallback_ast_direct_ray_query_pipeline_oracle_w" +
                    std::to_string(width));
        }
        if (!candidate.succeeded() || !oracle.succeeded()) {
            for (auto *compiled : {&candidate, &oracle}) {
                for (auto &&diagnostic : compiled->diagnostics) {
                    std::cerr << diagnostic << '\n';
                }
            }
            return false;
        }
        CHECK(candidate.direct_ray_query_pipeline_count == 1u);
        CHECK(candidate.surface_filter_ray_query_pipeline_count == 0u);
        CHECK(candidate.compact_surface_filter_state_count == 0u);
        CHECK(candidate.resident_ray_query_pipeline_count ==
              (width == 1u ? 1u : 0u));
        CHECK(oracle.direct_ray_query_pipeline_count == 0u);
        CHECK(oracle.surface_filter_ray_query_pipeline_count == 0u);
        CHECK(oracle.compact_surface_filter_state_count == 0u);
        CHECK(oracle.resident_ray_query_pipeline_count == 0u);
        auto execute = [&](const FallbackCompiledKernel &compiled,
                           std::array<uint32_t, 16u> &values) {
            values.fill(0xdeadbeefu);
            RayQueryFilterProbe probe{
                .expected_lane_count = width,
                .expected_proceed = ray_query_filter_plain_probe,
            };
            FallbackHostAccelInstanceTable instance_table{
                .ray_query_proceed_status =
                    ray_query_filter_status_probe,
                .ray_query_proceed_wide_status =
                    ray_query_filter_status_probe,
                .ray_query_pipeline_w1 =
                    ray_query_filter_pipeline_w1_probe,
            };
            Arguments arguments{
                .accel = {
                    .accel = &probe,
                    .instances = &instance_table,
                    .ray_query_proceed =
                        ray_query_filter_plain_probe,
                    .ray_query_proceed_wide =
                        ray_query_filter_plain_probe,
                },
                .output = {values.data(), sizeof(values)},
            };
            using Entry = void(
                const void *, void *,
                const FallbackPacketLaunchConfig *, uint32_t);
            auto *entry = reinterpret_cast<Entry *>(compiled.entry);
            CHECK(entry != nullptr);
            auto config = launch_1d(count, 16u);
            for (auto first = uint32_t{0u}; first < count;
                 first += width) {
                config.thread_index = first;
                entry(&arguments, nullptr, &config,
                      std::min(width, count - first));
            }
            CHECK(probe.valid);
            CHECK(probe.calls ==
                  2u * ((count + width - 1u) / width));
            return true;
        };
        std::array<uint32_t, 16u> candidate_output{};
        std::array<uint32_t, 16u> oracle_output{};
        CHECK(execute(candidate, candidate_output));
        CHECK(execute(oracle, oracle_output));
        CHECK(std::memcmp(
                  candidate_output.data(), oracle_output.data(),
                  sizeof(candidate_output)) == 0);
        for (auto index = uint32_t{0u}; index < count; index++) {
            auto phase_even = ((index / 3u) & 1u) == 0u;
            auto instance = index % 3u == 0u ? 6u :
                            index % 3u == 1u ? 5u :
                                               99u;
            auto valid = instance == 6u ?
                             (phase_even ? 0.3f : 0.9f) < 0.6f :
                         instance == 5u ?
                             (phase_even ? 0.4f : 0.8f) < 0.5f :
                             true;
            CHECK(candidate_output[index] ==
                  (valid ? instance : ~0u));
        }
        for (auto index = count; index < candidate_output.size();
             index++) {
            CHECK(candidate_output[index] == 0xdeadbeefu);
        }
    }
    auto scalar_default = compile_fallback_kernel(
        kernel.function()->function(), 1u,
        "fallback_ast_default_scalar_ray_query_pipeline_w1");
    CHECK(scalar_default.succeeded());
    CHECK(scalar_default.direct_ray_query_pipeline_count == 1u);
    CHECK(scalar_default.resident_ray_query_pipeline_count == 1u);
    Kernel1D explicit_proceed = [](
                                    AccelVar accel,
                                    BufferUInt output) noexcept {
        auto index = dispatch_x();
        auto ray = make_ray(
            make_float3(cast<float>(index), 0.0f, 0.0f),
            make_float3(0.0f, 0.0f, 1.0f), 0.0f, 100.0f);
        auto query = accel.query(ray, {});
        $while (query.proceed()) {
            $if (query.is_surface_candidate()) {
                query.terminate();
            }
            $else {
                query.terminate();
            };
        };
        output.write(index, query.committed_hit()->inst);
    };
    auto explicit_compiled = compile_fallback_kernel(
        explicit_proceed.function()->function(), 8u,
        "fallback_ast_explicit_proceed_profitability_loop_w8");
    if (!explicit_compiled.succeeded()) {
        for (auto &&diagnostic : explicit_compiled.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    CHECK(explicit_compiled.direct_ray_query_pipeline_count == 1u);
    CHECK(explicit_compiled.post_reconstruction_ray_query_pipeline_count == 0u);
    CHECK(explicit_compiled.resident_ray_query_pipeline_count == 0u);
    {
        ScopedEnvironmentVariable disable_live{
            "LUISA_SIMD_DISABLE_LIVE_RAY_QUERY_PIPELINE", "1"};
        auto legacy_w8 = compile_fallback_kernel(
            explicit_proceed.function()->function(), 8u,
            "fallback_ast_explicit_proceed_legacy_w8");
        CHECK(legacy_w8.succeeded());
        CHECK(legacy_w8.direct_ray_query_pipeline_count == 0u);
    }
    auto explicit_compiled_w2 = compile_fallback_kernel(
        explicit_proceed.function()->function(), 2u,
        "fallback_ast_explicit_proceed_preserved_pipeline_w2");
    CHECK(explicit_compiled_w2.succeeded());
    CHECK(explicit_compiled_w2.direct_ray_query_pipeline_count == 1u);
    CHECK(explicit_compiled_w2.post_reconstruction_ray_query_pipeline_count == 0u);
    CHECK(explicit_compiled_w2.resident_ray_query_pipeline_count == 0u);
    auto direct_assembly = compile_fallback_kernel(
        explicit_proceed.function()->function(), 2u,
        "fallback_ast_explicit_proceed_assembly_oracle_w2",
        false, true);
    FallbackCompiledKernel legacy_assembly;
    {
        ScopedEnvironmentVariable disable_frontend_preservation{
            "LUISA_SIMD_DISABLE_FRONTEND_RAY_QUERY_PRESERVATION",
            "1"};
        legacy_assembly = compile_fallback_kernel(
            explicit_proceed.function()->function(), 2u,
            "fallback_ast_explicit_proceed_assembly_oracle_w2",
            false, true);
    }
    CHECK(direct_assembly.succeeded());
    CHECK(legacy_assembly.succeeded());
    CHECK(direct_assembly.post_reconstruction_ray_query_pipeline_count ==
          0u);
    CHECK(legacy_assembly.post_reconstruction_ray_query_pipeline_count ==
          1u);
    CHECK(!direct_assembly.assembly.empty());
    CHECK(direct_assembly.assembly == legacy_assembly.assembly);

    Kernel1D two_explicit_queries = [](
                                        AccelVar accel,
                                        BufferUInt output) noexcept {
        auto index = dispatch_x();
        auto ray = make_ray(
            make_float3(cast<float>(index), 0.0f, 0.0f),
            make_float3(0.0f, 0.0f, 1.0f), 0.0f, 100.0f);
        UInt result = 0u;
        {
            auto query = accel.query(ray, {});
            $while (query.proceed()) {
                $if (query.is_surface_candidate()) {
                    query.surface_candidate().terminate();
                }
                $else {
                    query.procedural_candidate().terminate();
                };
            };
            result += query.committed_hit()->inst;
        }
        {
            auto query = accel.query(ray, {});
            $while (query.proceed()) {
                $if (query.is_surface_candidate()) {
                    query.surface_candidate().terminate();
                }
                $else {
                    query.procedural_candidate().terminate();
                };
            };
            result += query.committed_hit()->inst;
        }
        output.write(index, result);
    };
    auto two_explicit_compiled = compile_fallback_kernel(
        two_explicit_queries.function()->function(), 8u,
        "fallback_ast_two_explicit_preserved_pipelines_w8");
    CHECK(two_explicit_compiled.succeeded());
    CHECK(two_explicit_compiled.direct_ray_query_pipeline_count == 2u);
    CHECK(two_explicit_compiled.post_reconstruction_ray_query_pipeline_count == 0u);

    Kernel1D explicit_captured = [](
                                     AccelVar accel,
                                     BufferUInt output) noexcept {
        auto index = dispatch_x();
        auto ray = make_ray(
            make_float3(cast<float>(index), 0.0f, 0.0f),
            make_float3(0.0f, 0.0f, 1.0f), 0.0f, 100.0f);
        auto query = accel.query(ray, {});
        UInt callbacks = 0u;
        $while (query.proceed()) {
            $if (query.is_surface_candidate()) {
                callbacks += 1u;
                query.surface_candidate().commit();
            }
            $else {
                callbacks += 2u;
                query.procedural_candidate().commit(1.0f);
            };
        };
        output.write(
            index,
            callbacks + query.committed_hit()->prim);
    };
    auto explicit_captured_w1 = compile_fallback_kernel(
        explicit_captured.function()->function(), 1u,
        "fallback_ast_explicit_captured_resident_pipeline_w1");
    auto explicit_captured_w4 = compile_fallback_kernel(
        explicit_captured.function()->function(), 4u,
        "fallback_ast_explicit_captured_pipeline_w4");
    CHECK(explicit_captured_w1.succeeded());
    CHECK(explicit_captured_w4.succeeded());
    CHECK(explicit_captured_w1.direct_ray_query_pipeline_count == 1u);
    CHECK(explicit_captured_w1.post_reconstruction_ray_query_pipeline_count == 0u);
    CHECK(explicit_captured_w1.resident_ray_query_pipeline_count == 1u);
    CHECK(explicit_captured_w4.direct_ray_query_pipeline_count == 1u);
    CHECK(explicit_captured_w4.post_reconstruction_ray_query_pipeline_count == 0u);
    {
        ScopedEnvironmentVariable disable_live{
            "LUISA_SIMD_DISABLE_LIVE_RAY_QUERY_PIPELINE", "1"};
        auto explicit_captured_w4_legacy = compile_fallback_kernel(
            explicit_captured.function()->function(), 4u,
            "fallback_ast_explicit_captured_loop_w4");
        CHECK(explicit_captured_w4_legacy.succeeded());
        CHECK(explicit_captured_w4_legacy.direct_ray_query_pipeline_count == 0u);
    }

    Kernel1D explicit_complex_captured = [](
                                             AccelVar accel,
                                             BufferUInt output) noexcept {
        auto index = dispatch_x();
        auto ray = make_ray(
            make_float3(cast<float>(index), 0.0f, 0.0f),
            make_float3(0.0f, 0.0f, 1.0f), 0.0f, 100.0f);
        auto query = accel.query(ray, {});
        UInt value = index;
        $while (query.proceed()) {
            $if (query.is_surface_candidate()) {
                auto candidate = query.surface_candidate();
                auto hit = candidate.hit();
                value += hit->inst + 1u;
                value ^= hit->prim + 3u;
                value += value << 1u;
                value ^= value >> 3u;
                value += hit->inst * 5u;
                value ^= hit->prim * 7u;
                candidate.commit();
            }
            $else {
                auto candidate = query.procedural_candidate();
                value += candidate.hit()->prim + 11u;
                candidate.commit(1.0f);
            };
        };
        output.write(
            index,
            value + query.committed_hit()->prim);
    };
    auto explicit_complex_w4 = compile_fallback_kernel(
        explicit_complex_captured.function()->function(), 4u,
        "fallback_ast_explicit_complex_captured_pipeline_w4");
    CHECK(explicit_complex_w4.succeeded());
    CHECK(explicit_complex_w4.direct_ray_query_pipeline_count == 1u);
    CHECK(explicit_complex_w4.post_reconstruction_ray_query_pipeline_count == 0u);

    Callable trace_callable = [](
                                  AccelVar accel,
                                  Var<Ray> ray) noexcept {
        auto hit = accel.traverse(ray, {})
                       .on_surface_candidate(
                           [](SurfaceCandidate &candidate) noexcept {
                               candidate.terminate();
                           })
                       .trace();
        return hit->inst;
    };
    Kernel1D reused_callable = [&](
                                   AccelVar accel,
                                   BufferUInt output) noexcept {
        auto index = dispatch_x();
        auto ray = make_ray(
            make_float3(cast<float>(index), 0.0f, 0.0f),
            make_float3(0.0f, 0.0f, 1.0f), 0.0f, 100.0f);
        auto first = trace_callable(accel, ray);
        auto second = trace_callable(accel, ray);
        output.write(index, first + second);
    };
    FallbackCompiledKernel reused_compiled;
    {
        ScopedEnvironmentVariable disable_profitability{
            "LUISA_SIMD_DISABLE_RAY_QUERY_PIPELINE_PROFITABILITY", "1"};
        reused_compiled = compile_fallback_kernel(
            reused_callable.function()->function(), 8u,
            "fallback_ast_reused_callable_direct_ray_query_pipeline_w8");
    }
    if (!reused_compiled.succeeded()) {
        for (auto &&diagnostic : reused_compiled.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    CHECK(reused_compiled.direct_ray_query_pipeline_count == 2u);
    CHECK(reused_compiled.surface_filter_ray_query_pipeline_count == 0u);
    CHECK(reused_compiled.compact_surface_filter_state_count == 0u);
    CHECK(reused_compiled.direct_output_surface_filter_state_count == 0u);
    return true;
}

[[nodiscard]] bool run_ast_surface_filter_ray_query_pipeline() {
    static constexpr auto count = uint32_t{13u};
    ScopedEnvironmentVariable retain_scheduler_oracle{
        "LUISA_SIMD_RETAIN_ACYCLIC_SURFACE_FILTER_SCHEDULER_ORACLE", "1"};
    Kernel1D kernel = [](AccelVar accel, BufferUInt output) noexcept {
        auto index = dispatch_x();
        Float t_min = 0.0f;
        $if (index == 1u) {
            t_min = luisa::bit_cast<float>(0x80000000u);
        };
        $if (index == 2u) {
            t_min = luisa::bit_cast<float>(0x00000001u);
        };
        $if (index == 3u) {
            t_min = luisa::bit_cast<float>(0x80000001u);
        };
        $if (index == 4u) {
            t_min = luisa::bit_cast<float>(0x00800000u);
        };
        $if (index == 5u) {
            t_min = luisa::bit_cast<float>(0x80800000u);
        };
        $if (index == 6u) { t_min = 1.0f; };
        $if (index == 7u) { t_min = -1.0f; };
        $if (index == 8u) {
            t_min = luisa::bit_cast<float>(0x7f800000u);
        };
        $if (index == 9u) {
            t_min = luisa::bit_cast<float>(0xff800000u);
        };
        $if (index == 10u) {
            t_min = luisa::bit_cast<float>(0x7fc12345u);
        };
        $if (index == 11u) {
            t_min = luisa::bit_cast<float>(0x7f7fffffu);
        };
        $if (index == 12u) {
            t_min = luisa::bit_cast<float>(0xff7fffffu);
        };
        auto ray = make_ray(
            make_float3(cast<float>(index), 0.0f, 0.0f),
            make_float3(0.0f, 0.0f, 1.0f), t_min, 100.0f);
        auto hit = accel.traverse(ray, {})
                       .on_surface_candidate(
                           [](SurfaceCandidate &candidate) noexcept {
                               auto candidate_hit = candidate.hit();
                               $if (candidate_hit.inst == 6u) {
                                   $if ((candidate_hit.prim & 3u) == 0u &
                                        candidate_hit.committed_ray_t == 1.0f &
                                        fract(
                                            6.0f * candidate_hit.bary.y) <
                                            0.6f) {
                                       candidate.commit();
                                   };
                               }
                               $elif (candidate_hit.inst == 5u) {
                                   $if (fract(
                                            10.0f * candidate_hit.bary.x) <
                                        0.5f) {
                                       candidate.commit();
                                   };
                               };
                           })
                       .on_procedural_candidate(
                           [](ProceduralCandidate &) noexcept {})
                       .trace();
        output.write(index, hit->inst);
    };

    LLVMJIT vector_compress_probe;
    CHECK(vector_compress_probe.succeeded());
    auto native_w16_vector_compress =
        vector_compress_probe.supports_native_vector_compress(16u);

    struct alignas(16) Arguments {
        FallbackHostAccelView accel;
        FallbackHostBufferView output;
    };
    for (auto width : {2u, 4u, 8u, 16u}) {
        ScopedEnvironmentVariable disable_profitability{
            "LUISA_SIMD_DISABLE_RAY_QUERY_PIPELINE_PROFITABILITY", "1"};
        auto candidate = compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_surface_filter_ray_query_pipeline_w" +
                std::to_string(width),
            false, width == 2u || width >= 8u);
        FallbackCompiledKernel oracle;
        {
            ScopedEnvironmentVariable disable{
                "LUISA_SIMD_DISABLE_DIRECT_RAY_QUERY_PIPELINE", "1"};
            oracle = compile_fallback_kernel(
                kernel.function()->function(), width,
                "fallback_ast_surface_filter_ray_query_pipeline_oracle_w" +
                    std::to_string(width));
        }
        if (!candidate.succeeded() || !oracle.succeeded()) {
            for (auto *compiled : {&candidate, &oracle}) {
                for (auto &&diagnostic : compiled->diagnostics) {
                    std::cerr << diagnostic << '\n';
                }
            }
            return false;
        }
        CHECK(candidate.direct_ray_query_pipeline_count == 1u);
        CHECK(candidate.surface_filter_ray_query_pipeline_count == 1u);
        CHECK(candidate.compact_surface_filter_state_count ==
              (width >= 4u ? 1u : 0u));
        CHECK(candidate.direct_output_surface_filter_state_count ==
              1u);
        CHECK(candidate.predicated_acyclic_surface_filter_handler_count ==
              (width >= 4u ? 1u : 0u));
        CHECK(oracle.direct_ray_query_pipeline_count == 0u);
        CHECK(oracle.surface_filter_ray_query_pipeline_count == 0u);
        CHECK(oracle.compact_surface_filter_state_count == 0u);
        CHECK(oracle.direct_output_surface_filter_state_count == 0u);
        CHECK(oracle.predicated_acyclic_surface_filter_handler_count == 0u);
        if (width == 16u) {
            auto has_vector_compress = candidate.llvm_ir.find(
                                           "llvm.masked.compressstore") !=
                                       std::string::npos;
            CHECK(has_vector_compress == native_w16_vector_compress);
            if (native_w16_vector_compress) {
                CHECK(candidate.llvm_ir.find(
                          ".surface_filter.narrow.fallback_w4_for_w16") !=
                      std::string::npos);
                CHECK(candidate.llvm_ir.find(
                          ".surface_filter.narrow.fallback_w8_for_w16") !=
                      std::string::npos);
                CHECK(candidate.llvm_ir.find(
                          "ray.query.direct.packet.w4") !=
                      std::string::npos);
                CHECK(candidate.llvm_ir.find(
                          "ray.query.direct.packet.w8") !=
                      std::string::npos);
            }
        }
        if (width == 2u) {
            CHECK(candidate.llvm_ir.find(
                      "ray.query.surface.filter.ray.packet.slot") !=
                  std::string::npos);
            CHECK(candidate.llvm_ir.find(
                      "ray.query.output.packet.slot") !=
                  std::string::npos);
            auto symbol =
                "fallback_ast_surface_filter_ray_query_pipeline_w2.ray_query.0.surface_filter.fallback_w2";
            auto symbol_position = candidate.llvm_ir.find(symbol);
            CHECK(symbol_position != std::string::npos);
            auto function_begin = candidate.llvm_ir.rfind(
                "define internal void", symbol_position);
            auto function_end = candidate.llvm_ir.find(
                "\n}", symbol_position);
            CHECK(function_begin != std::string::npos);
            CHECK(function_end != std::string::npos);
            auto direct_ir = luisa::string_view{candidate.llvm_ir}.substr(
                function_begin,
                function_end + 2u - function_begin);
            CHECK(count_occurrences(
                      direct_ir, "load <2 x i32>") >= 5u);
            CHECK(direct_ir.find(
                      "getelementptr i8, ptr %ray_packet, i64 128") !=
                  luisa::string_view::npos);
            CHECK(direct_ir.find(
                      "getelementptr i8, ptr %hit_packet, i64 48") !=
                  luisa::string_view::npos);
            CHECK(direct_ir.find("llvm.masked.gather") ==
                  luisa::string_view::npos);
            CHECK(direct_ir.find("llvm.masked.scatter") ==
                  luisa::string_view::npos);
            CHECK(direct_ir.find("state_pointer_lanes") ==
                  luisa::string_view::npos);

            auto direct_call_begin = candidate.llvm_ir.find(
                "ray.query.pipeline.direct.output:");
            auto direct_call_end = candidate.llvm_ir.find(
                "ray.query.pipeline.direct.output.regular:",
                direct_call_begin);
            CHECK(direct_call_begin != std::string::npos);
            CHECK(direct_call_end != std::string::npos);
            auto direct_call_ir = luisa::string_view{candidate.llvm_ir}.substr(
                direct_call_begin,
                direct_call_end - direct_call_begin);
            CHECK(direct_call_ir.find("store <2 x ptr>") ==
                  luisa::string_view::npos);
            CHECK(direct_call_ir.find(
                      "ray.query.cached.state.handles") ==
                  luisa::string_view::npos);
            CHECK(direct_call_ir.find(
                      "ray.query.pipeline.status.callbacks") ==
                  luisa::string_view::npos);
        }
        if (width == 8u) {
            CHECK(candidate.llvm_ir.find("ray.query.full.state.init") !=
                  std::string::npos);
            CHECK(candidate.llvm_ir.find(
                      "ray.query.output.packet.init") !=
                  std::string::npos);
            CHECK(candidate.llvm_ir.find(
                      "ray.query.output.packet.slot") !=
                  std::string::npos);
            CHECK(candidate.llvm_ir.find(
                      "ray.query.direct.output.read.mask") !=
                  std::string::npos);
            CHECK(candidate.llvm_ir.find(
                      "ray.query.pipeline.direct.output") !=
                  std::string::npos);
            CHECK(candidate.llvm_ir.find("ray.query.full.state.mask") ==
                  std::string::npos);
            auto symbol =
                "fallback_ast_surface_filter_ray_query_pipeline_w8.ray_query.0.surface_filter.fallback_w8";
            auto symbol_position = candidate.llvm_ir.find(symbol);
            CHECK(symbol_position != std::string::npos);
            auto function_begin = candidate.llvm_ir.rfind(
                "define internal void", symbol_position);
            auto function_end = candidate.llvm_ir.find(
                "\n}", symbol_position);
            CHECK(function_begin != std::string::npos);
            CHECK(function_end != std::string::npos);
            auto direct_ir = luisa::string_view{candidate.llvm_ir}.substr(
                function_begin,
                function_end + 2u - function_begin);
            CHECK(count_occurrences(
                      direct_ir, "load <8 x i32>") >= 5u);
            CHECK(count_occurrences(
                      direct_ir, "select <8 x i1>") >= 5u);
            CHECK(direct_ir.find("llvm.masked.gather") ==
                  luisa::string_view::npos);
            CHECK(direct_ir.find("llvm.masked.scatter") ==
                  luisa::string_view::npos);
            CHECK(direct_ir.find("state_pointer_lanes") ==
                  luisa::string_view::npos);
            CHECK(direct_ir.find("launch_config") ==
                  luisa::string_view::npos);
            CHECK(direct_ir.find("scheduler.") ==
                  luisa::string_view::npos);
            CHECK(direct_ir.find("ready.") ==
                  luisa::string_view::npos);
            CHECK(direct_ir.find("frame.") ==
                  luisa::string_view::npos);
            CHECK(direct_ir.find("predicated.acyclic") !=
                  luisa::string_view::npos);
            CHECK(direct_ir.find("llvm.x86.") ==
                  luisa::string_view::npos);
            CHECK(direct_ir.find("llvm.aarch64.") ==
                  luisa::string_view::npos);

            auto direct_init_begin = candidate.llvm_ir.find(
                "ray.query.output.packet.init:");
            auto direct_init_end = candidate.llvm_ir.find(
                "ray.query.operational.state.init:",
                direct_init_begin);
            CHECK(direct_init_begin != std::string::npos);
            CHECK(direct_init_end != std::string::npos);
            auto direct_init_ir = luisa::string_view{candidate.llvm_ir}.substr(
                direct_init_begin,
                direct_init_end - direct_init_begin);
            CHECK(count_occurrences(
                      direct_init_ir, "llvm.masked.store") == 8u);
            CHECK(direct_init_ir.find("llvm.masked.scatter") ==
                  luisa::string_view::npos);
            CHECK(direct_init_ir.find("ray.query.full.states") ==
                  luisa::string_view::npos);

            auto direct_call_begin = candidate.llvm_ir.find(
                "ray.query.pipeline.direct.output:");
            auto direct_call_end = candidate.llvm_ir.find(
                "ray.query.pipeline.direct.output.regular:",
                direct_call_begin);
            CHECK(direct_call_begin != std::string::npos);
            CHECK(direct_call_end != std::string::npos);
            auto direct_call_ir = luisa::string_view{candidate.llvm_ir}.substr(
                direct_call_begin,
                direct_call_end - direct_call_begin);
            CHECK(direct_call_ir.find("store <8 x ptr>") ==
                  luisa::string_view::npos);
            CHECK(direct_call_ir.find("ray.query.cached.state.handles") ==
                  luisa::string_view::npos);
            CHECK(direct_call_ir.find("ray.query.pipeline.status.callbacks") ==
                  luisa::string_view::npos);
            auto direct_ready_begin = candidate.llvm_ir.find(
                "ray.query.surface.filter.packet.ready:",
                direct_call_begin);
            auto direct_ready_end = candidate.llvm_ir.find(
                "\n\n", direct_ready_begin);
            CHECK(direct_ready_begin != std::string::npos);
            CHECK(direct_ready_end != std::string::npos);
            auto direct_ready_ir = luisa::string_view{candidate.llvm_ir}.substr(
                direct_ready_begin,
                direct_ready_end - direct_ready_begin);
            CHECK(direct_ready_ir.find("store <8 x ptr>") ==
                  luisa::string_view::npos);
            CHECK(direct_ready_ir.find("ray.query.cached.state.handles") ==
                  luisa::string_view::npos);
            CHECK(direct_ready_ir.find(
                      "ray.query.output.packet.slot") !=
                  luisa::string_view::npos);

            auto direct_read_begin = candidate.llvm_ir.find(
                "ray.query.output.read.output:");
            auto direct_read_end = candidate.llvm_ir.find(
                "\n\n", direct_read_begin);
            CHECK(direct_read_begin != std::string::npos);
            CHECK(direct_read_end != std::string::npos);
            auto direct_read_ir = luisa::string_view{candidate.llvm_ir}.substr(
                direct_read_begin,
                direct_read_end - direct_read_begin);
            CHECK(count_occurrences(
                      direct_read_ir, "llvm.masked.load") >= 5u);
            CHECK(direct_read_ir.find("llvm.masked.gather") ==
                  luisa::string_view::npos);
            CHECK(direct_read_ir.find("ray.query.cached.state.handles") ==
                  luisa::string_view::npos);

            auto scheduler_symbol =
                "fallback_ast_surface_filter_ray_query_pipeline_w8.ray_query.0.surface_filter.scheduler_oracle.fallback_w8";
            auto scheduler_symbol_position =
                candidate.llvm_ir.find(scheduler_symbol);
            CHECK(scheduler_symbol_position != std::string::npos);
            auto scheduler_function_begin = candidate.llvm_ir.rfind(
                "define internal void", scheduler_symbol_position);
            auto scheduler_function_end = candidate.llvm_ir.find(
                "\n}", scheduler_symbol_position);
            CHECK(scheduler_function_begin != std::string::npos);
            CHECK(scheduler_function_end != std::string::npos);
            auto scheduler_ir = luisa::string_view{candidate.llvm_ir}.substr(
                scheduler_function_begin,
                scheduler_function_end + 2u - scheduler_function_begin);
            CHECK(scheduler_ir.find("scheduler.") !=
                  luisa::string_view::npos);
            CHECK(scheduler_ir.find("predicated.acyclic") ==
                  luisa::string_view::npos);
        }

        auto execute = [&](const FallbackCompiledKernel &compiled,
                           bool enable_surface_pipeline,
                           bool direct_surface_candidate,
                           bool enable_direct_output_pipeline,
                           std::array<uint32_t, 16u> &values,
                           bool enable_predicated_acyclic = true,
                           bool enable_compact_state = false,
                           uint32_t execution_count = 13u,
                           bool enable_sparse_w16_narrowing = true,
                           uint32_t expected_packet_width = 0u) {
            values.fill(0xdeadbeefu);
            RayQueryFilterProbe probe{
                .expected_lane_count = width,
                .expected_proceed =
                    ray_query_surface_filter_plain_probe,
                .expected_direct_output_packet_width =
                    expected_packet_width,
                .expected_state_stride =
                    enable_compact_state && enable_surface_pipeline &&
                            width >= 4u ?
                        fallback_host_ray_query_hot_state_stride :
                        sizeof(FallbackHostRayQueryState),
            };
            FallbackHostAccelInstanceTable instance_table{
                .ray_query_proceed_status =
                    ray_query_surface_filter_status_probe,
                .ray_query_proceed_wide_status =
                    ray_query_surface_filter_status_probe,
            };
            if (enable_surface_pipeline) {
                if (width >= 4u) {
                    instance_table.ray_query_surface_filter_packet_pipeline =
                        direct_surface_candidate ?
                            ray_query_surface_filter_packet_pipeline_probe :
                            ray_query_surface_filter_packet_pipeline_oracle_probe;
                } else {
                    instance_table.ray_query_surface_filter_pipeline =
                        ray_query_surface_filter_pipeline_probe;
                }
            }
            if (enable_direct_output_pipeline) {
                instance_table
                    .ray_query_direct_output_surface_filter_packet_pipeline =
                    ray_query_direct_output_surface_filter_packet_pipeline_probe;
            }
            Arguments arguments{
                .accel = {
                    .accel = &probe,
                    .instances = &instance_table,
                    .ray_query_proceed =
                        ray_query_surface_filter_plain_probe,
                    .ray_query_proceed_wide =
                        ray_query_surface_filter_plain_probe,
                },
                .output = {values.data(), sizeof(values)},
            };
            using Entry = void(
                const void *, void *,
                const FallbackPacketLaunchConfig *, uint32_t);
            auto *entry = reinterpret_cast<Entry *>(compiled.entry);
            CHECK(entry != nullptr);
            auto config = launch_1d(execution_count, 16u);
            config.enable_predicated_acyclic_surface_filter =
                enable_predicated_acyclic;
            config.reserved_runtime_flags = enable_compact_state ?
                                                fallback_packet_launch_flag_compact_surface_filter_state :
                                                0u;
            if (enable_sparse_w16_narrowing) {
                config.reserved_runtime_flags |=
                    fallback_packet_launch_flag_w16_sparse_direct_output_surface_filter_packet_narrowing;
            }
            for (auto first = uint32_t{0u}; first < execution_count;
                 first += width) {
                config.thread_index = first;
                entry(&arguments, nullptr, &config,
                      std::min(width, execution_count - first));
            }
            CHECK(probe.valid);
            if (enable_direct_output_pipeline) {
                CHECK(probe.calls == 0u);
                CHECK(probe.surface_pipeline_calls == 0u);
                CHECK(probe.direct_surface_pipeline_calls == 0u);
                CHECK(probe.direct_output_surface_pipeline_calls ==
                      (execution_count + width - 1u) / width);
                CHECK(probe.direct_output_closest_calls ==
                      probe.direct_output_surface_pipeline_calls);
                CHECK(probe.direct_output_any_calls == 0u);
                auto expected_mask = uint64_t{0u};
                for (auto lane = uint32_t{0u};
                     lane < std::min(width, execution_count); lane += 2u) {
                    expected_mask |= uint64_t{1u} << lane;
                }
                CHECK(probe.surface_pipeline_candidate_mask ==
                      expected_mask);
            } else if (enable_surface_pipeline) {
                CHECK(probe.calls == 0u);
                CHECK(probe.surface_pipeline_calls ==
                      (execution_count + width - 1u) / width);
                CHECK(probe.direct_surface_pipeline_calls ==
                      (direct_surface_candidate ?
                           probe.surface_pipeline_calls :
                           0u));
                auto expected_mask = uint64_t{0u};
                for (auto lane = uint32_t{0u};
                     lane < std::min(width, execution_count); lane += 2u) {
                    expected_mask |= uint64_t{1u} << lane;
                }
                CHECK(probe.surface_pipeline_candidate_mask ==
                      expected_mask);
            } else {
                CHECK(probe.calls != 0u);
                CHECK(probe.surface_pipeline_calls == 0u);
                CHECK(probe.direct_surface_pipeline_calls == 0u);
                CHECK(probe.direct_output_surface_pipeline_calls == 0u);
            }
            return true;
        };

        std::array<uint32_t, 16u> direct_output{};
        std::array<uint32_t, 16u> pipeline_output{};
        std::array<uint32_t, 16u> full_state_output{};
        std::array<uint32_t, 16u> scheduler_direct_output{};
        std::array<uint32_t, 16u> state_pipeline_output{};
        std::array<uint32_t, 16u> null_provider_output{};
        std::array<uint32_t, 16u> oracle_output{};
        CHECK(execute(
            candidate, true, true, true,
            direct_output,
            true, width >= 4u));
        CHECK(execute(
            candidate, true, width >= 4u, false,
            pipeline_output, true, width >= 4u));
        CHECK(execute(
            candidate, true, width >= 4u, false,
            full_state_output));
        if (width >= 2u) {
            CHECK(execute(
                candidate, true, true, true,
                scheduler_direct_output, false, width >= 4u));
            CHECK(direct_output == scheduler_direct_output);
        }
        CHECK(execute(
            candidate, true, false, false, state_pipeline_output,
            true, width >= 4u));
        CHECK(execute(
            candidate, false, false, false, null_provider_output,
            true, width >= 4u));
        CHECK(execute(oracle, false, false, false, oracle_output));
        CHECK(direct_output == pipeline_output);
        CHECK(pipeline_output == full_state_output);
        CHECK(pipeline_output == state_pipeline_output);
        CHECK(pipeline_output == null_provider_output);
        CHECK(pipeline_output == oracle_output);
        if (width == 16u && native_w16_vector_compress) {
            std::array<uint32_t, 16u> narrow_w4_output{};
            std::array<uint32_t, 16u> full_w16_w4_oracle{};
            std::array<uint32_t, 16u> scheduler_w16_output{};
            CHECK(execute(
                candidate, true, true, true, narrow_w4_output,
                true, true, 3u, true, 4u));
            CHECK(execute(
                candidate, true, true, true, full_w16_w4_oracle,
                true, true, 3u, false, 16u));
            CHECK(execute(
                candidate, true, true, true, scheduler_w16_output,
                false, true, 3u, true, 16u));
            CHECK(narrow_w4_output == full_w16_w4_oracle);
            CHECK(narrow_w4_output == scheduler_w16_output);

            std::array<uint32_t, 16u> narrow_w8_output{};
            std::array<uint32_t, 16u> full_w16_w8_oracle{};
            CHECK(execute(
                candidate, true, true, true, narrow_w8_output,
                true, true, 7u, true, 8u));
            CHECK(execute(
                candidate, true, true, true, full_w16_w8_oracle,
                true, true, 7u, false, 16u));
            CHECK(narrow_w8_output == full_w16_w8_oracle);
        }
        for (auto index = uint32_t{0u}; index < count; index++) {
            CHECK(pipeline_output[index] ==
                  ((index & 3u) == 0u ? 6u : ~0u));
        }
        for (auto index = count; index < pipeline_output.size();
             index++) {
            CHECK(pipeline_output[index] == 0xdeadbeefu);
        }
    }

    Kernel1D switch_filter = [](AccelVar accel, BufferUInt output) noexcept {
        auto index = dispatch_x();
        auto ray = make_ray(
            make_float3(cast<float>(index), 0.0f, 0.0f),
            make_float3(0.0f, 0.0f, 1.0f), 0.0f, 100.0f);
        auto hit = accel.traverse(ray, {})
                       .on_surface_candidate(
                           [](SurfaceCandidate &candidate) noexcept {
                               $switch (candidate.hit()->inst) {
                                   $case (5u) {
                                       $if (candidate.hit()->bary.x < 0.5f) {
                                           candidate.commit();
                                       };
                                   };
                                   $case (6u) {
                                       $if (candidate.hit()->bary.y < 0.6f) {
                                           candidate.commit();
                                       };
                                   };
                                   $default {};
                               };
                           })
                       .on_procedural_candidate(
                           [](ProceduralCandidate &) noexcept {})
                       .trace();
        output.write(index, hit->inst);
    };
    FallbackCompiledKernel switch_compiled;
    {
        ScopedEnvironmentVariable disable_profitability{
            "LUISA_SIMD_DISABLE_RAY_QUERY_PIPELINE_PROFITABILITY", "1"};
        ScopedEnvironmentVariable production_module{
            "LUISA_SIMD_RETAIN_ACYCLIC_SURFACE_FILTER_SCHEDULER_ORACLE",
            nullptr};
        ScopedEnvironmentVariable enable_compact{
            "LUISA_SIMD_DISABLE_ACYCLIC_SURFACE_FILTER_PREDICATION",
            nullptr};
        switch_compiled = compile_fallback_kernel(
            switch_filter.function()->function(), 8u,
            "fallback_ast_surface_filter_predicated_acyclic_switch_w8",
            false, true);
    }
    CHECK(switch_compiled.succeeded());
    CHECK(switch_compiled.surface_filter_ray_query_pipeline_count == 1u);
    CHECK(switch_compiled.compact_surface_filter_state_count == 1u);
    CHECK(switch_compiled.direct_output_surface_filter_state_count == 1u);
    CHECK(switch_compiled.predicated_acyclic_surface_filter_handler_count ==
          1u);
    CHECK(switch_compiled.llvm_ir.find("predicated.acyclic") !=
          std::string::npos);
    CHECK(switch_compiled.llvm_ir.find(".scheduler_oracle.") ==
          std::string::npos);

    Kernel1D loop_filter = [](AccelVar accel, BufferUInt output) noexcept {
        auto index = dispatch_x();
        auto ray = make_ray(
            make_float3(cast<float>(index), 0.0f, 0.0f),
            make_float3(0.0f, 0.0f, 1.0f), 0.0f, 100.0f);
        auto hit = accel.traverse(ray, {})
                       .on_surface_candidate(
                           [](SurfaceCandidate &candidate) noexcept {
                               UInt iteration = 0u;
                               auto limit =
                                   (candidate.hit()->inst & 1u) + 1u;
                               $while (iteration < limit) {
                                   iteration += 1u;
                               };
                               $if (candidate.hit()->inst + iteration > 2u) {
                                   candidate.commit();
                               };
                           })
                       .on_procedural_candidate(
                           [](ProceduralCandidate &) noexcept {})
                       .trace();
        output.write(index, hit->inst);
    };
    FallbackCompiledKernel loop_compiled;
    {
        ScopedEnvironmentVariable disable_profitability{
            "LUISA_SIMD_DISABLE_RAY_QUERY_PIPELINE_PROFITABILITY", "1"};
        loop_compiled = compile_fallback_kernel(
            loop_filter.function()->function(), 8u,
            "fallback_ast_surface_filter_predicated_acyclic_loop_rejection_w8");
    }
    CHECK(loop_compiled.succeeded());
    CHECK(loop_compiled.surface_filter_ray_query_pipeline_count == 1u);
    CHECK(loop_compiled.compact_surface_filter_state_count == 1u);
    CHECK(loop_compiled.direct_output_surface_filter_state_count == 1u);
    CHECK(loop_compiled.predicated_acyclic_surface_filter_handler_count ==
          0u);

    // Empty handlers are still semantic filters: opaque triangles commit
    // automatically, while non-opaque triangles are rejected. They neither
    // observe nor communicate candidate order, so the triangle-only packet
    // provider can execute them without the explicit proceed/status loop.
    Kernel1D empty_handlers = [](AccelVar accel,
                                 BufferUInt2 output) noexcept {
        auto index = dispatch_x();
        auto ray = make_ray(
            make_float3(cast<float>(index), 0.0f, 0.0f),
            make_float3(0.0f, 0.0f, 1.0f), 0.0f, 100.0f);
        UInt2 query_result = make_uint2(0x13579bdfu);
        $if ((index & 1u) == 0u) {
            auto closest = accel.traverse(ray, {}).trace();
            auto any = accel.traverse_any(ray, {}).trace();
            query_result = make_uint2(closest->inst, any->inst);
        };
        output.write(index, query_result);
    };
    for (auto width : {2u, 4u, 8u, 16u}) {
        auto candidate = compile_fallback_kernel(
            empty_handlers.function()->function(), width,
            "fallback_ast_empty_surface_filter_pipeline_w" +
                std::to_string(width),
            false, width == 2u || width >= 8u);
        FallbackCompiledKernel oracle;
        {
            ScopedEnvironmentVariable disable{
                "LUISA_SIMD_DISABLE_DIRECT_RAY_QUERY_PIPELINE", "1"};
            oracle = compile_fallback_kernel(
                empty_handlers.function()->function(), width,
                "fallback_ast_empty_surface_filter_pipeline_oracle_w" +
                    std::to_string(width));
        }
        if (!candidate.succeeded() || !oracle.succeeded()) {
            for (auto *compiled : {&candidate, &oracle}) {
                for (auto &&diagnostic : compiled->diagnostics) {
                    std::cerr << diagnostic << '\n';
                }
            }
            return false;
        }
        CHECK(candidate.direct_ray_query_pipeline_count == 2u);
        CHECK(candidate.surface_filter_ray_query_pipeline_count == 2u);
        CHECK(candidate.compact_surface_filter_state_count ==
              (width >= 4u ? 2u : 0u));
        CHECK(candidate.output_only_empty_surface_filter_state_count == 2u);
        CHECK(candidate.direct_output_surface_filter_state_count == 0u);
        CHECK(oracle.direct_ray_query_pipeline_count == 0u);
        CHECK(oracle.surface_filter_ray_query_pipeline_count == 0u);
        CHECK(oracle.compact_surface_filter_state_count == 0u);
        CHECK(oracle.output_only_empty_surface_filter_state_count == 0u);
        CHECK(oracle.direct_output_surface_filter_state_count == 0u);
        auto has_vector_compress = candidate.llvm_ir.find(
                                       "llvm.masked.compressstore") !=
                                   std::string::npos;
        auto expect_vector_compress =
            width == 16u && native_w16_vector_compress;
        if (has_vector_compress != expect_vector_compress) {
            std::cerr << "empty surface-filter vector-compress W"
                      << width << ": actual=" << has_vector_compress
                      << " expected=" << expect_vector_compress
                      << " host_native="
                      << native_w16_vector_compress << '\n';
        }
        CHECK(has_vector_compress == expect_vector_compress);
        CHECK(oracle.llvm_ir.find(
                  "llvm.masked.compressstore") ==
              std::string::npos);
        if (width == 2u) {
            CHECK(candidate.llvm_ir.find(
                      "ray.query.surface.filter.ray.packet.slot") !=
                  std::string::npos);
            CHECK(candidate.llvm_ir.find(
                      "ray.query.output.packet.slot") !=
                  std::string::npos);
            auto output_call_begin = candidate.llvm_ir.find(
                "ray.query.pipeline.empty.output:");
            auto output_call_end = candidate.llvm_ir.find(
                "ray.query.pipeline.empty.output.regular:",
                output_call_begin);
            CHECK(output_call_begin != std::string::npos);
            CHECK(output_call_end != std::string::npos);
            auto output_call_ir =
                luisa::string_view{candidate.llvm_ir}.substr(
                    output_call_begin,
                    output_call_end - output_call_begin);
            CHECK(output_call_ir.find("store <2 x ptr>") ==
                  luisa::string_view::npos);
            CHECK(output_call_ir.find(
                      "ray.query.cached.state.handles") ==
                  luisa::string_view::npos);
            CHECK(output_call_ir.find(
                      "ray.query.pipeline.status.callbacks") ==
                  luisa::string_view::npos);
            CHECK(output_call_ir.find("ray.query.pipeline.packet") ==
                  luisa::string_view::npos);
        }
        if (width == 8u) {
            CHECK(candidate.llvm_ir.find(
                      "ray.query.output.packet.slot") !=
                  std::string::npos);
            auto output_init_begin = candidate.llvm_ir.find(
                "ray.query.output.packet.init:");
            auto output_init_end = candidate.llvm_ir.find(
                "ray.query.operational.state.init:",
                output_init_begin);
            CHECK(output_init_begin != std::string::npos);
            CHECK(output_init_end != std::string::npos);
            auto output_init_ir =
                luisa::string_view{candidate.llvm_ir}.substr(
                    output_init_begin,
                    output_init_end - output_init_begin);
            CHECK(count_occurrences(
                      output_init_ir, "llvm.masked.store") == 8u);
            CHECK(output_init_ir.find("llvm.masked.scatter") ==
                  luisa::string_view::npos);
            CHECK(output_init_ir.find("ray.query.full.states") ==
                  luisa::string_view::npos);

            auto output_call_begin = candidate.llvm_ir.find(
                "ray.query.pipeline.empty.output:");
            auto output_call_end = candidate.llvm_ir.find(
                "ray.query.pipeline.empty.output.regular:",
                output_call_begin);
            CHECK(output_call_begin != std::string::npos);
            CHECK(output_call_end != std::string::npos);
            auto output_call_ir =
                luisa::string_view{candidate.llvm_ir}.substr(
                    output_call_begin,
                    output_call_end - output_call_begin);
            CHECK(output_call_ir.find("store <8 x ptr>") ==
                  luisa::string_view::npos);
            CHECK(output_call_ir.find(
                      "ray.query.cached.state.handles") ==
                  luisa::string_view::npos);
            CHECK(output_call_ir.find(
                      "ray.query.pipeline.status.callbacks") ==
                  luisa::string_view::npos);
            CHECK(output_call_ir.find("ray.query.pipeline.packet") ==
                  luisa::string_view::npos);

            CHECK(candidate.llvm_ir.find(
                      "ray.query.empty.output.read.mask") !=
                  std::string::npos);
            auto output_read_begin = candidate.llvm_ir.find(
                "ray.query.output.read.output:");
            auto output_read_end = candidate.llvm_ir.find(
                "\n\n", output_read_begin);
            CHECK(output_read_begin != std::string::npos);
            CHECK(output_read_end != std::string::npos);
            auto output_read_ir =
                luisa::string_view{candidate.llvm_ir}.substr(
                    output_read_begin,
                    output_read_end - output_read_begin);
            CHECK(count_occurrences(
                      output_read_ir, "llvm.masked.load") >= 5u);
            CHECK(output_read_ir.find("llvm.masked.gather") ==
                  luisa::string_view::npos);
        }

        auto execute = [&](const FallbackCompiledKernel &compiled,
                           bool enable_surface_pipeline,
                           bool enable_output_only_pipeline,
                           std::array<uint2, 16u> &values,
                           uint32_t execution_count,
                           bool enable_sparse_w16_narrowing = true) {
            values.fill(make_uint2(0xdeadbeefu));
            RayQueryFilterProbe probe{
                .expected_lane_count = width,
                .expected_proceed =
                    ray_query_surface_filter_plain_probe,
                .expected_state_stride =
                    enable_surface_pipeline && width >= 4u ?
                        fallback_host_ray_query_hot_state_stride :
                        sizeof(FallbackHostRayQueryState),
            };
            FallbackHostAccelInstanceTable instance_table{
                .ray_query_proceed_status =
                    ray_query_surface_filter_status_probe,
                .ray_query_proceed_wide_status =
                    ray_query_surface_filter_status_probe,
            };
            if (enable_surface_pipeline) {
                if (width >= 4u) {
                    instance_table.ray_query_surface_filter_packet_pipeline =
                        ray_query_surface_filter_packet_pipeline_probe;
                } else {
                    instance_table.ray_query_surface_filter_pipeline =
                        ray_query_surface_filter_pipeline_probe;
                }
            }
            if (enable_output_only_pipeline) {
                instance_table
                    .ray_query_empty_surface_filter_packet_pipeline =
                    ray_query_empty_surface_filter_packet_pipeline_probe;
            }
            Arguments arguments{
                .accel = {
                    .accel = &probe,
                    .instances = &instance_table,
                    .ray_query_proceed =
                        ray_query_surface_filter_plain_probe,
                    .ray_query_proceed_wide =
                        ray_query_surface_filter_plain_probe,
                },
                .output = {values.data(), sizeof(values)},
            };
            using Entry = void(
                const void *, void *,
                const FallbackPacketLaunchConfig *, uint32_t);
            auto *entry = reinterpret_cast<Entry *>(compiled.entry);
            CHECK(entry != nullptr);
            auto config = launch_1d(execution_count, 16u);
            config.reserved_runtime_flags =
                fallback_packet_launch_flag_compact_surface_filter_state;
            if (enable_sparse_w16_narrowing) {
                config.reserved_runtime_flags |=
                    fallback_packet_launch_flag_w16_sparse_empty_surface_filter_packet_narrowing;
            }
            for (auto first = uint32_t{0u}; first < execution_count;
                 first += width) {
                config.thread_index = first;
                entry(&arguments, nullptr, &config,
                      std::min(width, execution_count - first));
            }
            CHECK(probe.valid);
            auto expected_packet_count =
                2u * ((execution_count + width - 1u) / width);
            if (enable_output_only_pipeline) {
                CHECK(probe.calls == 0u);
                CHECK(probe.surface_pipeline_calls == 0u);
                CHECK(probe.direct_surface_pipeline_calls == 0u);
                CHECK(probe.output_only_surface_pipeline_calls ==
                      expected_packet_count);
                CHECK(probe.output_only_closest_calls ==
                      expected_packet_count / 2u);
                CHECK(probe.output_only_any_calls ==
                      expected_packet_count / 2u);
            } else if (enable_surface_pipeline) {
                CHECK(probe.calls == 0u);
                CHECK(probe.surface_pipeline_calls == expected_packet_count);
                CHECK(probe.direct_surface_pipeline_calls ==
                      (width >= 4u ?
                           probe.surface_pipeline_calls :
                           0u));
                CHECK(probe.output_only_surface_pipeline_calls == 0u);
            } else {
                CHECK(probe.calls != 0u);
                CHECK(probe.surface_pipeline_calls == 0u);
                CHECK(probe.output_only_surface_pipeline_calls == 0u);
            }
            return true;
        };
        std::array<uint2, 16u> output_only_output{};
        std::array<uint2, 16u> pipeline_output{};
        std::array<uint2, 16u> null_provider_output{};
        std::array<uint2, 16u> oracle_output{};
        CHECK(execute(
            candidate, true, true, output_only_output, count));
        CHECK(execute(
            candidate, true, false, pipeline_output, count));
        CHECK(execute(
            candidate, false, false, null_provider_output, count));
        CHECK(execute(
            oracle, false, false, oracle_output, count));
        CHECK(std::memcmp(
                  output_only_output.data(), pipeline_output.data(),
                  sizeof(output_only_output)) == 0);
        CHECK(std::memcmp(
                  pipeline_output.data(),
                  null_provider_output.data(),
                  sizeof(pipeline_output)) == 0);
        CHECK(std::memcmp(
                  pipeline_output.data(), oracle_output.data(),
                  sizeof(pipeline_output)) == 0);
        if (width == 16u && native_w16_vector_compress) {
            std::array<uint2, 16u> full_w16_output{};
            CHECK(execute(
                candidate, true, true, full_w16_output,
                count, false));
            CHECK(std::memcmp(
                      output_only_output.data(),
                      full_w16_output.data(),
                      sizeof(output_only_output)) == 0);
            std::array<uint2, 16u> w4_output{};
            CHECK(execute(
                candidate, true, true, w4_output, 7u));
            for (auto index = uint32_t{0u}; index < 7u; index++) {
                CHECK(static_cast<bool>(
                    all(w4_output[index] ==
                        make_uint2(
                            (index & 1u) == 0u ? ~0u :
                                                 0x13579bdfu))));
            }
            for (auto index = 7u; index < w4_output.size(); index++) {
                CHECK(static_cast<bool>(
                    all(w4_output[index] ==
                        make_uint2(0xdeadbeefu))));
            }
        }
        for (auto index = uint32_t{0u}; index < count; index++) {
            CHECK(static_cast<bool>(
                all(pipeline_output[index] ==
                    make_uint2(
                        (index & 1u) == 0u ? ~0u : 0x13579bdfu))));
        }
        for (auto index = count; index < pipeline_output.size();
             index++) {
            CHECK(static_cast<bool>(
                all(pipeline_output[index] ==
                    make_uint2(0xdeadbeefu))));
        }
    }
    return true;
}

[[nodiscard]] bool run_ast_captured_direct_ray_query_pipeline() {
    static constexpr auto count = uint32_t{13u};
    Kernel1D kernel = [](
                          AccelVar accel, BufferUInt accepted_instances,
                          BufferUInt2 output) noexcept {
        auto index = dispatch_x();
        auto ray = make_ray(
            make_float3(cast<float>(index), 0.0f, 0.0f),
            make_float3(0.0f, 0.0f, 1.0f), 0.0f, 100.0f);
        UInt callback_count = 0u;
        auto hit = accel.traverse(ray, {})
                       .on_surface_candidate(
                           [&](SurfaceCandidate &candidate) noexcept {
                               callback_count += 1u;
                               auto candidate_hit = candidate.hit();
                               $if (accepted_instances.read(
                                        candidate_hit.inst) != 0u) {
                                   candidate.commit();
                               }
                               $else {
                                   candidate.terminate();
                               };
                           })
                       .on_procedural_candidate(
                           [](ProceduralCandidate &) noexcept {})
                       .trace();
        output.write(
            index, make_uint2(hit->inst, callback_count));
    };

    struct alignas(16) Arguments {
        FallbackHostAccelView accel;
        FallbackHostBufferView accepted_instances;
        FallbackHostBufferView output;
    };
    for (auto width : {1u, 2u, 4u, 8u, 16u}) {
        ScopedEnvironmentVariable enable_captures{
            "LUISA_SIMD_FORCE_CAPTURED_RAY_QUERY_PIPELINE", "1"};
        auto candidate = compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_captured_direct_ray_query_pipeline_w" +
                std::to_string(width),
            false, width == 8u);
        FallbackCompiledKernel oracle;
        {
            ScopedEnvironmentVariable disable{
                "LUISA_SIMD_DISABLE_DIRECT_RAY_QUERY_PIPELINE", "1"};
            oracle = compile_fallback_kernel(
                kernel.function()->function(), width,
                "fallback_ast_captured_direct_ray_query_pipeline_oracle_w" +
                    std::to_string(width));
        }
        if (!candidate.succeeded() || !oracle.succeeded()) {
            for (auto *compiled : {&candidate, &oracle}) {
                for (auto &&diagnostic : compiled->diagnostics) {
                    std::cerr << diagnostic << '\n';
                }
            }
            return false;
        }
        CHECK(candidate.direct_ray_query_pipeline_count == 1u);
        CHECK(candidate.surface_filter_ray_query_pipeline_count == 0u);
        CHECK(candidate.compact_surface_filter_state_count == 0u);
        CHECK(candidate.direct_output_surface_filter_state_count == 0u);
        CHECK(candidate.resident_ray_query_pipeline_count ==
              (width == 1u ? 1u : 0u));
        CHECK(oracle.direct_ray_query_pipeline_count == 0u);
        CHECK(oracle.surface_filter_ray_query_pipeline_count == 0u);
        CHECK(oracle.compact_surface_filter_state_count == 0u);
        CHECK(oracle.direct_output_surface_filter_state_count == 0u);
        CHECK(oracle.resident_ray_query_pipeline_count == 0u);
        if (width == 8u) {
            CHECK(candidate.schedule_block_count <
                  oracle.schedule_block_count);
            CHECK(candidate.convergence_point_count <
                  oracle.convergence_point_count);
        }

        auto execute = [&](const FallbackCompiledKernel &compiled,
                           std::array<uint2, 16u> &values) {
            values.fill(make_uint2(0xdeadbeefu));
            std::array<uint32_t, 128u> accepted{};
            accepted.fill(1u);
            accepted[5u] = 0u;
            RayQueryFilterProbe probe{
                .expected_lane_count = width,
                .expected_proceed = ray_query_filter_plain_probe,
            };
            FallbackHostAccelInstanceTable instance_table{
                .ray_query_proceed_status =
                    ray_query_filter_status_probe,
                .ray_query_proceed_wide_status =
                    ray_query_filter_status_probe,
                .ray_query_pipeline_w1 =
                    ray_query_filter_pipeline_w1_probe,
            };
            Arguments arguments{
                .accel = {
                    .accel = &probe,
                    .instances = &instance_table,
                    .ray_query_proceed =
                        ray_query_filter_plain_probe,
                    .ray_query_proceed_wide =
                        ray_query_filter_plain_probe,
                },
                .accepted_instances = {accepted.data(), sizeof(accepted)},
                .output = {values.data(), sizeof(values)},
            };
            CHECK(compiled.argument_buffer_size == sizeof(Arguments));
            using Entry = void(
                const void *, void *,
                const FallbackPacketLaunchConfig *, uint32_t);
            auto *entry = reinterpret_cast<Entry *>(compiled.entry);
            CHECK(entry != nullptr);
            auto config = launch_1d(count, 16u);
            for (auto first = uint32_t{0u}; first < count;
                 first += width) {
                config.thread_index = first;
                entry(&arguments, nullptr, &config,
                      std::min(width, count - first));
            }
            CHECK(probe.valid);
            CHECK(probe.calls ==
                  2u * ((count + width - 1u) / width));
            return true;
        };

        std::array<uint2, 16u> candidate_output{};
        std::array<uint2, 16u> oracle_output{};
        CHECK(execute(candidate, candidate_output));
        CHECK(execute(oracle, oracle_output));
        CHECK(std::memcmp(
                  candidate_output.data(), oracle_output.data(),
                  sizeof(candidate_output)) == 0);
        for (auto index = uint32_t{0u}; index < count; index++) {
            auto instance = index % 3u == 0u ? 6u :
                            index % 3u == 1u ? 5u :
                                               99u;
            CHECK(candidate_output[index].x ==
                  (instance == 5u ? ~0u : instance));
            CHECK(candidate_output[index].y == 1u);
        }
        for (auto index = count; index < candidate_output.size();
             index++) {
            CHECK(candidate_output[index].x == 0xdeadbeefu);
            CHECK(candidate_output[index].y == 0xdeadbeefu);
        }
    }
    auto w1_default = compile_fallback_kernel(
        kernel.function()->function(), 1u,
        "fallback_ast_captured_direct_ray_query_pipeline_default_w1");
    auto w4_default = compile_fallback_kernel(
        kernel.function()->function(), 4u,
        "fallback_ast_captured_direct_ray_query_pipeline_default_w4");
    auto w8_default = compile_fallback_kernel(
        kernel.function()->function(), 8u,
        "fallback_ast_captured_direct_ray_query_pipeline_default_w8");
    FallbackCompiledKernel w1_disabled;
    FallbackCompiledKernel w4_disabled;
    {
        ScopedEnvironmentVariable disable_captures{
            "LUISA_SIMD_DISABLE_CAPTURED_RAY_QUERY_PIPELINE", "1"};
        w1_disabled = compile_fallback_kernel(
            kernel.function()->function(), 1u,
            "fallback_ast_captured_direct_ray_query_pipeline_disabled_w1");
        w4_disabled = compile_fallback_kernel(
            kernel.function()->function(), 4u,
            "fallback_ast_captured_direct_ray_query_pipeline_disabled_w4");
    }
    CHECK(w1_default.succeeded());
    CHECK(w4_default.succeeded());
    CHECK(w8_default.succeeded());
    CHECK(w1_disabled.succeeded());
    CHECK(w4_disabled.succeeded());
    CHECK(w1_default.direct_ray_query_pipeline_count == 1u);
    CHECK(w1_default.resident_ray_query_pipeline_count == 1u);
    CHECK(w4_default.direct_ray_query_pipeline_count == 1u);
    CHECK(w4_default.resident_ray_query_pipeline_count == 0u);
    CHECK(w8_default.direct_ray_query_pipeline_count == 1u);
    {
        ScopedEnvironmentVariable disable_live{
            "LUISA_SIMD_DISABLE_LIVE_RAY_QUERY_PIPELINE", "1"};
        auto w4_legacy = compile_fallback_kernel(
            kernel.function()->function(), 4u,
            "fallback_ast_captured_direct_ray_query_pipeline_legacy_w4");
        auto w8_legacy = compile_fallback_kernel(
            kernel.function()->function(), 8u,
            "fallback_ast_captured_direct_ray_query_pipeline_legacy_w8");
        CHECK(w4_legacy.succeeded());
        CHECK(w4_legacy.direct_ray_query_pipeline_count == 0u);
        CHECK(w8_legacy.succeeded());
        CHECK(w8_legacy.direct_ray_query_pipeline_count == 0u);
    }
    CHECK(w1_disabled.direct_ray_query_pipeline_count == 0u);
    CHECK(w1_disabled.resident_ray_query_pipeline_count == 0u);
    CHECK(w4_disabled.direct_ray_query_pipeline_count == 0u);

    Kernel1D resource_captures = [](
                                     AccelVar accel,
                                     BufferFloat buffer,
                                     ImageFloat image,
                                     BindlessVar heap) noexcept {
        auto index = dispatch_x();
        auto ray = make_ray(
            make_float3(cast<float>(index), 0.0f, 0.0f),
            make_float3(0.0f, 0.0f, 1.0f), 0.0f, 100.0f);
        static_cast<void>(
            accel.traverse(ray, {})
                .on_surface_candidate(
                    [&](SurfaceCandidate &candidate) noexcept {
                        auto hit = candidate.hit();
                        auto direct_value = buffer.read(index);
                        auto image_value = image.read(
                            make_uint2(index & 1u, 0u));
                        auto bindless_value =
                            heap->buffer<float>(0u).read(index);
                        auto visibility =
                            accel.instance_visibility_mask(hit.inst);
                        $if (direct_value + image_value.x +
                                 bindless_value +
                                 cast<float>(visibility) >
                             0.0f) {
                            candidate.commit();
                        }
                        $else {
                            candidate.terminate();
                        };
                    })
                .trace());
    };
    FallbackCompiledKernel resource_compiled;
    {
        ScopedEnvironmentVariable force_captures{
            "LUISA_SIMD_FORCE_CAPTURED_RAY_QUERY_PIPELINE", "1"};
        resource_compiled = compile_fallback_kernel(
            resource_captures.function()->function(), 8u,
            "fallback_ast_resource_captured_ray_query_pipeline_w8");
    }
    if (!resource_compiled.succeeded()) {
        for (auto &&diagnostic : resource_compiled.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    CHECK(resource_compiled.direct_ray_query_pipeline_count == 1u);
    CHECK(resource_compiled.surface_filter_ray_query_pipeline_count == 0u);
    CHECK(resource_compiled.compact_surface_filter_state_count == 0u);
    CHECK(resource_compiled.direct_output_surface_filter_state_count == 0u);
    return true;
}

[[nodiscard]] uint64_t ray_query_status_probe_impl(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) {
    FallbackHostRayQueryState *first_state = nullptr;
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        if (states[lane] != nullptr) {
            first_state = states[lane];
            break;
        }
    }
    if (first_state == nullptr) { return 0u; }
    auto *probe = static_cast<RayQueryStatusProbe *>(
        first_state->accel);
    probe->calls++;
    probe->mask |= active_mask_bits;
    probe->valid &= lane_count == probe->expected_lane_count;
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        auto active =
            (active_mask_bits & (uint64_t{1u} << lane)) != 0u;
        if (!active) {
            probe->valid &= states[lane] == nullptr;
            continue;
        }
        auto *state = states[lane];
        auto valid_state =
            state != nullptr && state->accel == probe &&
            state->proceed == probe->expected_proceed;
        probe->valid &= valid_state;
        if (!valid_state) { std::abort(); }
        state->terminated = 0u;
        state->candidate_kind =
            lane % 2u == 0u ?
                static_cast<uint32_t>(
                    FallbackHostRayQueryCandidateKind::surface) :
                static_cast<uint32_t>(
                    FallbackHostRayQueryCandidateKind::procedural);
    }
    return fallback_host_ray_query_pack_status(
        lane_count, active_mask_bits, states);
}

void ray_query_status_plain_probe(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) {
    (void)ray_query_status_probe_impl(
        lane_count, active_mask_bits, states);
}

[[nodiscard]] uint64_t ray_query_status_probe(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) {
    return ray_query_status_probe_impl(
        lane_count, active_mask_bits, states);
}

void ray_query_status_mismatched_plain_probe(
    uint32_t, uint64_t,
    FallbackHostRayQueryState *const *) noexcept {}

[[nodiscard]] bool run_ray_query_status_pairing_fail_closed() noexcept {
#if defined(__unix__) || defined(__APPLE__)
    auto child = fork();
    if (child < 0) { return false; }
    if (child == 0) {
        const rlimit no_core{0u, 0u};
        static_cast<void>(setrlimit(RLIMIT_CORE, &no_core));
        RayQueryStatusProbe probe{
            .expected_lane_count = 2u,
            .expected_proceed = ray_query_status_plain_probe,
        };
        std::array<FallbackHostRayQueryState, 2u> state_storage{};
        state_storage[0u].accel = &probe;
        state_storage[0u].proceed = ray_query_status_plain_probe;
        state_storage[1u].accel = &probe;
        state_storage[1u].proceed =
            ray_query_status_mismatched_plain_probe;
        std::array<FallbackHostRayQueryState *, 2u> states{
            &state_storage[0u], &state_storage[1u]};
        static_cast<void>(ray_query_status_probe(
            2u, 0b11u, states.data()));
        _exit(EXIT_SUCCESS);
    }
    auto status = 0;
    while (waitpid(child, &status, 0) < 0) {
        if (errno != EINTR) { return false; }
    }
    return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
#else
    return true;
#endif
}

[[nodiscard]] bool run_ray_query_status_cache_codegen_case(
    uint32_t width, uint32_t active_lanes,
    bool disable_cache, bool disable_coloring = false,
    bool disable_state_handles = false,
    bool disable_status_pairing = false) {
    ScopedEnvironmentVariable cache{
        "LUISA_SIMD_DISABLE_RAY_QUERY_STATUS_CACHE",
        disable_cache ? "1" : nullptr};
    ScopedEnvironmentVariable coloring{
        "LUISA_SIMD_DISABLE_RAY_QUERY_SCRATCH_COLORING",
        disable_coloring ? "1" : nullptr};
    ScopedEnvironmentVariable state_handles{
        "LUISA_SIMD_DISABLE_RAY_QUERY_STATE_HANDLE_CACHE",
        disable_state_handles ? "1" : nullptr};
    ScopedEnvironmentVariable status_pairing{
        "LUISA_SIMD_DISABLE_RAY_QUERY_STATUS_CALLBACK_PAIRING",
        disable_status_pairing ? "1" : nullptr};
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("ray_query_status_cache");
    auto *accel = kernel->create_resource_argument(Type::of<Accel>());
    auto *ray = kernel->create_value_argument(Type::of<Ray>());
    auto *output = kernel->create_resource_argument(
        Type::buffer(Type::of<luisa::uint4>()));
    auto *entry = kernel->create_body_block();
    auto *left = kernel->create_basic_block();
    auto *right = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    auto *dispatch_id = module.create_dispatch_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto visibility_value = uint32_t{0xffu};
    auto split_value = std::max(active_lanes / 2u, 1u);
    auto *visibility = module.create_constant(
        Type::of<uint32_t>(), &visibility_value);
    auto *split = module.create_constant(
        Type::of<uint32_t>(), &split_value);
    auto *query_type = Type::custom("LC_RayQueryAll");
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *x = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero});
    auto *query_value = builder.call(
        query_type, xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL,
        {accel, ray, visibility});
    auto *query = builder.alloca_local(query_type);
    builder.store(query, query_value);
    auto *condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {x, split});
    builder.cond_br(condition, left, right);
    builder.set_insertion_point(left);
    builder.call(
        xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_PROCEED,
        {query});
    builder.call(
        xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_TERMINATE,
        {query});
    builder.br(merge);
    builder.set_insertion_point(right);
    builder.call(
        xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_PROCEED,
        {query});
    builder.br(merge);
    builder.set_insertion_point(merge);
    auto *terminated = builder.call(
        Type::of<bool>(),
        xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TERMINATED,
        {query});
    auto *surface = builder.call(
        Type::of<bool>(),
        xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TRIANGLE_CANDIDATE,
        {query});
    auto *procedural = builder.call(
        Type::of<bool>(),
        xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_PROCEDURAL_CANDIDATE,
        {query});
    auto *terminated_u32 = builder.cast_(
        Type::of<uint32_t>(), xir::CastOp::STATIC_CAST, terminated);
    auto *surface_u32 = builder.cast_(
        Type::of<uint32_t>(), xir::CastOp::STATIC_CAST, surface);
    auto *procedural_u32 = builder.cast_(
        Type::of<uint32_t>(), xir::CastOp::STATIC_CAST, procedural);
    auto *result = builder.call(
        Type::of<luisa::uint4>(), xir::ArithmeticOp::AGGREGATE,
        {terminated_u32, surface_u32, procedural_u32, x});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {output, x, result});
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return false;
    }
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto llvm_module = luisa::make_unique<::llvm::Module>(
        "simd-ray-query-status-cache", *context);
    auto name = std::string{"fallback_ray_query_status_cache_"} +
                std::to_string(width) +
                (disable_cache ? "_disabled" : "_enabled") +
                (disable_coloring ? "_uncolored" : "_colored") +
                (disable_state_handles ? "_handles_disabled" :
                                         "_handles_enabled") +
                (disable_status_pairing ? "_pairing_disabled" :
                                          "_pairing_enabled");
    auto codegen = lower_schedule_to_llvm(
        *llvm_module, *lowered.function, width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    CHECK(codegen.ray_query_count == 1u);
    CHECK(codegen.ray_query_scratch_slot_count == 1u);
    auto expect_cache =
        !disable_cache && !disable_coloring && width >= 4u;
    CHECK(codegen.ray_query_status_slot_count ==
          (expect_cache ? 1u : 0u));
    auto expect_state_handles = expect_cache && !disable_state_handles;
    CHECK(codegen.ray_query_state_handle_slot_count ==
          (expect_state_handles ? 1u : 0u));
    CHECK(!::llvm::verifyModule(*llvm_module, &::llvm::errs()));
    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    llvm_module->print(stream, nullptr);
    stream.flush();
    CHECK((ir.find("ray.query.status.slot.0") != std::string::npos) ==
          expect_cache);
    CHECK((ir.find("ray.query.state.handles.slot.0") != std::string::npos) ==
          expect_state_handles);
    if (expect_state_handles) {
        auto state_alloca = line_containing(
            ir, "ray.query.state.handles.slot.0 = alloca");
        auto state_load = line_containing(
            ir, "ray.query.cached.state.handles = load");
        auto callback_load = line_containing(
            ir, "ray.query.status.callbacks = load");
        CHECK(state_alloca.find("align 8") != luisa::string_view::npos);
        CHECK(state_load.find("align 8") != luisa::string_view::npos);
        CHECK(callback_load.find("align 8") != luisa::string_view::npos);
    }
    auto gather_count = count_occurrences(ir, "llvm.masked.gather");
    auto expect_status_pairing =
        expect_cache && !disable_status_pairing;
    CHECK((ir.find("ray.query.proceed.callback.mismatch") ==
           std::string::npos) == expect_status_pairing);
    CHECK((ir.find("ray.query.proceed.status.callback.mismatch") !=
           std::string::npos) == expect_cache);
    auto expected_gather_count = expect_cache ?
                                     (expect_state_handles ? 3u : 6u) :
                                     13u;
    if (expect_status_pairing) {
        expected_gather_count -= expect_state_handles ? 3u : 2u;
    }
    if (gather_count != expected_gather_count) {
        std::cerr << "ray-query gather count W" << width
                  << " cache=" << expect_cache
                  << " handles=" << expect_state_handles
                  << ": " << gather_count << " expected "
                  << expected_gather_count << '\n';
    }
    CHECK(gather_count == expected_gather_count);
    CHECK(count_occurrences(ir, expect_cache ? "call i64 %" : "call void %") == 2u);

    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(llvm_module), std::move(context)));
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(function != nullptr);
    struct alignas(16) Arguments {
        FallbackHostAccelView accel;
        Ray ray;
        FallbackHostBufferView output;
    };
    RayQueryStatusProbe probe{
        .expected_lane_count = width,
        .expected_proceed = ray_query_status_plain_probe,
    };
    FallbackHostAccelInstanceTable instance_table{
        .ray_query_proceed_status = ray_query_status_probe,
        .ray_query_proceed_wide_status = ray_query_status_probe};
    luisa::vector<luisa::uint4> values(width);
    std::fill(
        values.begin(), values.end(),
        luisa::make_uint4(0xdeadbeefu));
    Arguments arguments{
        .accel = {
            .accel = &probe,
            .instances = &instance_table,
            .ray_query_proceed = ray_query_status_plain_probe,
            .ray_query_proceed_wide = ray_query_status_plain_probe,
        },
        .ray = {
            .compressed_origin = {1.0f, 2.0f, 3.0f},
            .compressed_t_min = 0.25f,
            .compressed_direction = {4.0f, 5.0f, 6.0f},
            .compressed_t_max = 7.0f,
        },
        .output = {values.data(), sizeof(luisa::uint4) * values.size()},
    };
    auto config = launch_1d(active_lanes, width);
    function(&arguments, nullptr, &config, active_lanes);
    CHECK(probe.valid);
    CHECK(probe.calls == (active_lanes > 1u ? 2u : 1u));
    CHECK(probe.mask == (uint64_t{1u} << active_lanes) - 1u);
    for (auto lane = uint32_t{0u}; lane < width; lane++) {
        auto expected = lane < active_lanes ?
                            luisa::make_uint4(
                                lane < split_value,
                                lane % 2u == 0u,
                                lane % 2u == 1u, lane) :
                            luisa::make_uint4(0xdeadbeefu);
        CHECK(luisa::all(values[lane] == expected));
    }
    return true;
}

[[nodiscard]] bool run_ray_query_status_cache_codegen() {
    if (!run_ray_query_status_pairing_fail_closed()) { return false; }
    for (auto disable_cache : {false, true}) {
        if (!run_ray_query_status_cache_codegen_case(
                1u, 1u, disable_cache) ||
            !run_ray_query_status_cache_codegen_case(
                2u, 2u, disable_cache) ||
            !run_ray_query_status_cache_codegen_case(
                4u, 3u, disable_cache) ||
            !run_ray_query_status_cache_codegen_case(
                8u, 5u, disable_cache) ||
            !run_ray_query_status_cache_codegen_case(
                16u, 3u, disable_cache)) {
            return false;
        }
    }
    return run_ray_query_status_cache_codegen_case(
               8u, 5u, false, true) &&
           run_ray_query_status_cache_codegen_case(
               4u, 3u, false, false, true) &&
           run_ray_query_status_cache_codegen_case(
               8u, 5u, false, false, true) &&
           run_ray_query_status_cache_codegen_case(
               16u, 3u, false, false, true) &&
           run_ray_query_status_cache_codegen_case(
               4u, 3u, false, false, false, true) &&
           run_ray_query_status_cache_codegen_case(
               8u, 5u, false, false, false, true) &&
           run_ray_query_status_cache_codegen_case(
               16u, 3u, false, false, false, true);
}

struct RayQueryScratchProbe {
    uint32_t calls{0u};
    uint64_t mask{0u};
    FallbackHostAccelRayQueryProceed *expected_proceed{nullptr};
    bool valid{true};
};

[[nodiscard]] uint64_t ray_query_scratch_probe_impl(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) {
    FallbackHostRayQueryState *first_state = nullptr;
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        if (states[lane] != nullptr) {
            first_state = states[lane];
            break;
        }
    }
    if (first_state == nullptr) { return 0u; }
    auto *probe = static_cast<RayQueryScratchProbe *>(first_state->accel);
    probe->calls++;
    probe->mask |= active_mask_bits;
    probe->valid &= lane_count == 8u && active_mask_bits != 0u;
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        auto active = (active_mask_bits & (uint64_t{1u} << lane)) != 0u;
        if (!active) {
            probe->valid &= states[lane] == nullptr;
            continue;
        }
        auto *state = states[lane];
        probe->valid &= state != nullptr && state->accel == probe &&
                        state->proceed == probe->expected_proceed &&
                        (state->visibility_mask == 0x31u ||
                         state->visibility_mask == 0x72u);
        state->committed = FallbackHostRayQueryCommittedHit{
            .inst = state->visibility_mask,
            .prim = lane,
            .bary = {0.0f, 0.0f},
            .kind = static_cast<uint32_t>(
                FallbackHostRayQueryCandidateKind::surface),
            .t = 1.0f,
        };
        state->terminated = state->visibility_mask == 0x31u ? 1u : 0u;
        state->candidate_kind =
            state->visibility_mask == 0x72u ?
                static_cast<uint32_t>(
                    FallbackHostRayQueryCandidateKind::surface) :
                static_cast<uint32_t>(
                    FallbackHostRayQueryCandidateKind::none);
    }
    return fallback_host_ray_query_pack_status(
        lane_count, active_mask_bits, states);
}

void ray_query_scratch_plain_probe(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) {
    (void)ray_query_scratch_probe_impl(
        lane_count, active_mask_bits, states);
}

[[nodiscard]] uint64_t ray_query_scratch_probe(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) {
    return ray_query_scratch_probe_impl(
        lane_count, active_mask_bits, states);
}

[[nodiscard]] bool run_ray_query_scratch_coloring_codegen(
    bool overlapping, bool disable_coloring = false) {
    static constexpr auto width = 8u;
    static constexpr auto active_lanes = 5u;
    ScopedEnvironmentVariable coloring{
        "LUISA_SIMD_DISABLE_RAY_QUERY_SCRATCH_COLORING",
        disable_coloring ? "1" : nullptr};
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name(
        overlapping ? "ray_query_scratch_overlap" :
                      "ray_query_scratch_sequential");
    auto *accel = kernel->create_resource_argument(Type::of<Accel>());
    auto *ray = kernel->create_value_argument(Type::of<Ray>());
    auto *output = kernel->create_resource_argument(
        Type::buffer(Type::of<luisa::uint4>()));
    auto *entry_block = kernel->create_body_block();
    auto *dispatch_id = module.create_dispatch_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    auto visibility1_value = uint32_t{0x31u};
    auto visibility2_value = uint32_t{0x72u};
    auto *visibility1 = module.create_constant(
        Type::of<uint32_t>(), &visibility1_value);
    auto *visibility2 = module.create_constant(
        Type::of<uint32_t>(), &visibility2_value);
    auto *query_type = Type::custom("LC_RayQueryAll");
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry_block);
    auto *x = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero});
    auto *query_value1 = builder.call(
        query_type, xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL,
        {accel, ray, visibility1});
    auto *query1 = builder.alloca_local(query_type);
    builder.store(query1, query_value1);
    xir::Value *committed1 = nullptr;
    if (!overlapping) {
        builder.call(
            xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_PROCEED,
            {query1});
        committed1 = builder.call(
            Type::of<CommittedHit>(),
            xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_COMMITTED_HIT,
            {query1});
    }
    auto *query_value2 = builder.call(
        query_type, xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL,
        {accel, ray, visibility2});
    auto *query2 = builder.alloca_local(query_type);
    builder.store(query2, query_value2);
    if (overlapping) {
        builder.call(
            xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_PROCEED,
            {query1});
        committed1 = builder.call(
            Type::of<CommittedHit>(),
            xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_COMMITTED_HIT,
            {query1});
    }
    builder.call(
        xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_PROCEED,
        {query2});
    auto *committed2 = builder.call(
        Type::of<CommittedHit>(),
        xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_COMMITTED_HIT,
        {query2});
    auto *inst1 = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {committed1, zero});
    auto *inst2 = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {committed2, zero});
    auto *metadata = builder.call(
        Type::of<luisa::uint4>(), xir::ArithmeticOp::AGGREGATE,
        {inst1, inst2, x, one});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {output, x, metadata});
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return false;
    }
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto llvm_module = luisa::make_unique<::llvm::Module>(
        overlapping ? "simd-ray-query-scratch-overlap" :
                      "simd-ray-query-scratch-sequential",
        *context);
    auto name = std::string{
        overlapping ? "fallback_ray_query_scratch_overlap" :
                      "fallback_ray_query_scratch_sequential"};
    auto codegen = lower_schedule_to_llvm(
        *llvm_module, *lowered.function, width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    auto expected_slots = overlapping || disable_coloring ? 2u : 1u;
    CHECK(codegen.ray_query_count == 2u);
    CHECK(codegen.ray_query_scratch_slot_count == expected_slots);
    CHECK(codegen.ray_query_scratch_bytes ==
          expected_slots * width * sizeof(FallbackHostRayQueryState));
    CHECK(codegen.ray_query_status_slot_count == 0u);
    CHECK(codegen.ray_query_state_handle_slot_count == 0u);
    CHECK(!::llvm::verifyModule(*llvm_module, &::llvm::errs()));
    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    llvm_module->print(stream, nullptr);
    stream.flush();
    auto state_alloca = luisa::format(
        "alloca [{} x i8]", width * sizeof(FallbackHostRayQueryState));
    CHECK(count_occurrences(ir, state_alloca) ==
          expected_slots);
    CHECK(count_occurrences(ir, "call void %") == 2u);

    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(llvm_module), std::move(context)));
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(function != nullptr);
    struct alignas(16) Arguments {
        FallbackHostAccelView accel;
        Ray ray;
        FallbackHostBufferView output;
    };
    RayQueryScratchProbe probe{
        .expected_proceed = ray_query_scratch_plain_probe};
    FallbackHostAccelInstanceTable instance_table{
        .ray_query_proceed_status = ray_query_scratch_probe,
        .ray_query_proceed_wide_status = ray_query_scratch_probe};
    std::array<luisa::uint4, width> values{};
    values.fill(luisa::make_uint4(0xdeadbeefu));
    Arguments arguments{
        .accel = {
            .accel = &probe,
            .instances = &instance_table,
            .ray_query_proceed = ray_query_scratch_plain_probe,
            .ray_query_proceed_wide = ray_query_scratch_plain_probe,
        },
        .ray = {
            .compressed_origin = {1.0f, 2.0f, 3.0f},
            .compressed_t_min = 0.25f,
            .compressed_direction = {4.0f, 5.0f, 6.0f},
            .compressed_t_max = 7.0f,
        },
        .output = {values.data(), sizeof(values)},
    };
    auto config = launch_1d(active_lanes, width);
    function(&arguments, nullptr, &config, active_lanes);
    CHECK(probe.valid);
    CHECK(probe.calls == 2u);
    CHECK(probe.mask == 0x1fu);
    for (auto lane = uint32_t{0u}; lane < width; lane++) {
        auto expected = lane < active_lanes ?
                            luisa::make_uint4(
                                visibility1_value,
                                visibility2_value, lane, 1u) :
                            luisa::make_uint4(0xdeadbeefu);
        CHECK(luisa::all(values[lane] == expected));
    }
    return true;
}

[[nodiscard]] bool run_sequential_ray_query_scratch_coloring_codegen() {
    return run_ray_query_scratch_coloring_codegen(false);
}

[[nodiscard]] bool run_overlapping_ray_query_scratch_coloring_codegen() {
    return run_ray_query_scratch_coloring_codegen(true);
}

[[nodiscard]] bool run_disabled_ray_query_scratch_coloring_codegen() {
    return run_ray_query_scratch_coloring_codegen(false, true);
}

[[nodiscard]] bool run_divergent_ray_query_scratch_coloring_codegen() {
    static constexpr auto width = 8u;
    static constexpr auto active_lanes = 5u;
    ScopedEnvironmentVariable coloring{
        "LUISA_SIMD_DISABLE_RAY_QUERY_SCRATCH_COLORING", nullptr};
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("ray_query_scratch_divergent");
    auto *accel = kernel->create_resource_argument(Type::of<Accel>());
    auto *ray = kernel->create_value_argument(Type::of<Ray>());
    auto *output = kernel->create_resource_argument(
        Type::buffer(Type::of<luisa::uint4>()));
    auto *entry = kernel->create_body_block();
    auto *left = kernel->create_basic_block();
    auto *right = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    auto *dispatch_id = module.create_dispatch_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    auto two_value = uint32_t{2u};
    auto visibility1_value = uint32_t{0x31u};
    auto visibility2_value = uint32_t{0x72u};
    auto *two = module.create_constant(
        Type::of<uint32_t>(), &two_value);
    auto *visibility1 = module.create_constant(
        Type::of<uint32_t>(), &visibility1_value);
    auto *visibility2 = module.create_constant(
        Type::of<uint32_t>(), &visibility2_value);
    auto *query_type = Type::custom("LC_RayQueryAll");
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *x = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero});
    auto *condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {x, two});
    builder.cond_br(condition, left, right);

    auto emit_query = [&](xir::BasicBlock *block,
                          xir::Value *visibility) {
        builder.set_insertion_point(block);
        auto *query_value = builder.call(
            query_type,
            xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL,
            {accel, ray, visibility});
        auto *query = builder.alloca_local(query_type);
        builder.store(query, query_value);
        builder.call(
            xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_PROCEED,
            {query});
        auto *committed = builder.call(
            Type::of<CommittedHit>(),
            xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_COMMITTED_HIT,
            {query});
        auto *inst = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
            {committed, zero});
        auto *terminated = builder.call(
            Type::of<bool>(),
            xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TERMINATED,
            {query});
        auto *surface = builder.call(
            Type::of<bool>(),
            xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TRIANGLE_CANDIDATE,
            {query});
        auto *terminated_u32 = builder.cast_(
            Type::of<uint32_t>(), xir::CastOp::STATIC_CAST,
            terminated);
        auto *surface_u32 = builder.cast_(
            Type::of<uint32_t>(), xir::CastOp::STATIC_CAST,
            surface);
        builder.br(merge);
        return std::array<xir::Value *, 3u>{
            inst, terminated_u32, surface_u32};
    };
    auto result1 = emit_query(left, visibility1);
    auto result2 = emit_query(right, visibility2);
    builder.set_insertion_point(merge);
    auto *inst = builder.phi(
        Type::of<uint32_t>(), {{result1[0u], left}, {result2[0u], right}});
    auto *terminated = builder.phi(
        Type::of<uint32_t>(),
        {{result1[1u], left}, {result2[1u], right}});
    auto *surface = builder.phi(
        Type::of<uint32_t>(),
        {{result1[2u], left}, {result2[2u], right}});
    auto *metadata = builder.call(
        Type::of<luisa::uint4>(), xir::ArithmeticOp::AGGREGATE,
        {inst, x, terminated, surface});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {output, x, metadata});
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return false;
    }
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto llvm_module = luisa::make_unique<::llvm::Module>(
        "simd-ray-query-scratch-divergent", *context);
    auto name = std::string{"fallback_ray_query_scratch_divergent"};
    auto codegen = lower_schedule_to_llvm(
        *llvm_module, *lowered.function, width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    CHECK(codegen.ray_query_count == 2u);
    CHECK(codegen.ray_query_scratch_slot_count == 1u);
    CHECK(codegen.ray_query_scratch_bytes ==
          width * sizeof(FallbackHostRayQueryState));
    CHECK(codegen.ray_query_status_slot_count == 1u);
    CHECK(codegen.ray_query_state_handle_slot_count == 1u);
    CHECK(!::llvm::verifyModule(*llvm_module, &::llvm::errs()));
    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    llvm_module->print(stream, nullptr);
    stream.flush();
    auto state_alloca = luisa::format(
        "alloca [{} x i8]", width * sizeof(FallbackHostRayQueryState));
    CHECK(count_occurrences(ir, state_alloca) == 1u);
    CHECK(count_occurrences(ir, "ray.query.status.slot.0") >= 1u);
    CHECK(count_occurrences(
              ir, "ray.query.state.handles.slot.0") >= 1u);
    CHECK(count_occurrences(ir, "call i64 %") == 2u);

    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(llvm_module), std::move(context)));
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(function != nullptr);
    struct alignas(16) Arguments {
        FallbackHostAccelView accel;
        Ray ray;
        FallbackHostBufferView output;
    };
    RayQueryScratchProbe probe{
        .expected_proceed = ray_query_scratch_plain_probe};
    FallbackHostAccelInstanceTable instance_table{
        .ray_query_proceed_status = ray_query_scratch_probe,
        .ray_query_proceed_wide_status = ray_query_scratch_probe};
    std::array<luisa::uint4, width> values{};
    values.fill(luisa::make_uint4(0xdeadbeefu));
    Arguments arguments{
        .accel = {
            .accel = &probe,
            .instances = &instance_table,
            .ray_query_proceed = ray_query_scratch_plain_probe,
            .ray_query_proceed_wide = ray_query_scratch_plain_probe,
        },
        .ray = {
            .compressed_origin = {1.0f, 2.0f, 3.0f},
            .compressed_t_min = 0.25f,
            .compressed_direction = {4.0f, 5.0f, 6.0f},
            .compressed_t_max = 7.0f,
        },
        .output = {values.data(), sizeof(values)},
    };
    auto config = launch_1d(active_lanes, width);
    function(&arguments, nullptr, &config, active_lanes);
    CHECK(probe.valid);
    CHECK(probe.calls == 2u);
    CHECK(probe.mask == 0x1fu);
    for (auto lane = uint32_t{0u}; lane < width; lane++) {
        auto expected = lane < active_lanes ?
                            luisa::make_uint4(
                                lane < two_value ?
                                    visibility1_value :
                                    visibility2_value,
                                lane,
                                lane < two_value ? 1u : 0u,
                                lane < two_value ? 0u : 1u) :
                            luisa::make_uint4(0xdeadbeefu);
        CHECK(luisa::all(values[lane] == expected));
    }
    return true;
}

[[nodiscard]] bool run_accel_motion_metadata_codegen() {
    static constexpr auto width = 8u;
    static constexpr auto active_lanes = 5u;
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("accel_motion_metadata");
    auto *accel = kernel->create_resource_argument(Type::of<Accel>());
    auto *matrix_output = kernel->create_resource_argument(
        Type::buffer(Type::of<luisa::float4x4>()));
    auto *srt_type = Type::of<MotionInstanceTransformSRT>();
    auto *srt_output = kernel->create_resource_argument(
        Type::buffer(srt_type));
    auto *entry_block = kernel->create_body_block();
    auto *dispatch_id = module.create_dispatch_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    auto eight_value = uint32_t{8u};
    auto *eight = module.create_constant(
        Type::of<uint32_t>(), &eight_value);
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry_block);
    auto *x = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero});
    auto *keyframe = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {x, one});
    auto *srt_instance = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {x, eight});
    auto *matrix = builder.call(
        Type::of<luisa::float4x4>(),
        xir::ResourceQueryOp::RAY_TRACING_INSTANCE_MOTION_MATRIX,
        {accel, x, keyframe});
    auto *srt = builder.call(
        srt_type,
        xir::ResourceQueryOp::RAY_TRACING_INSTANCE_MOTION_SRT,
        {accel, srt_instance, keyframe});
    auto *uniform_matrix = builder.call(
        Type::of<luisa::float4x4>(),
        xir::ResourceQueryOp::RAY_TRACING_INSTANCE_MOTION_MATRIX,
        {accel, zero, zero});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {matrix_output, x, matrix});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {srt_output, x, srt});
    builder.call(
        xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_MOTION_MATRIX,
        {accel, x, keyframe, matrix});
    builder.call(
        xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_MOTION_SRT,
        {accel, srt_instance, keyframe, srt});
    builder.call(
        xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_MOTION_MATRIX,
        {accel, zero, zero, uniform_matrix});
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return false;
    }
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto llvm_module = luisa::make_unique<::llvm::Module>(
        "simd-accel-motion-metadata", *context);
    auto name = std::string{"fallback_accel_motion_metadata"};
    auto codegen = lower_schedule_to_llvm(
        *llvm_module, *lowered.function, width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    struct alignas(16) Arguments {
        FallbackHostAccelView accel;
        FallbackHostBufferView matrix_output;
        FallbackHostBufferView srt_output;
    };
    CHECK(codegen.argument_buffer_size == sizeof(Arguments));
    CHECK(!::llvm::verifyModule(*llvm_module, &::llvm::errs()));
    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    llvm_module->print(stream, nullptr);
    stream.flush();
    CHECK(ir.find("accel.safe.motion.keyframe") != std::string::npos);
    CHECK(ir.find("accel.motion.scalar.frame") != std::string::npos);
    CHECK(count_occurrences(ir, "llvm.masked.gather") >= 32u);
    CHECK(count_occurrences(ir, "llvm.masked.scatter") >= 32u);
    CHECK(ir.find("call void %") == std::string::npos);

    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(llvm_module), std::move(context)));
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(function != nullptr);

    std::array<FallbackHostAccelInstance, 16u> instances{};
    std::array<std::array<MotionInstanceTransform, 2u>, 16u> frames{};
    for (auto instance = uint32_t{0u}; instance < 8u; instance++) {
        for (auto key = uint32_t{0u}; key < 2u; key++) {
            auto matrix = luisa::make_float4x4(1.0f);
            matrix[3u].x = 1.0f + static_cast<float>(instance);
            matrix[3u].y = 2.0f + static_cast<float>(key);
            frames[instance][key].as_matrix() = matrix;
            auto &srt = frames[instance + 8u][key].as_srt();
            srt.pivot[0u] = static_cast<float>(instance) + 0.25f;
            srt.pivot[1u] = static_cast<float>(key) + 0.5f;
            srt.translation[2u] =
                static_cast<float>(10u * instance + key);
        }
        instances[instance].motion_frames = frames[instance].data();
        instances[instance].motion_keyframe_count = 2u;
        instances[instance].motion_mode = static_cast<uint32_t>(
            FallbackHostAccelMotionMode::matrix);
        instances[instance + 8u].motion_frames =
            frames[instance + 8u].data();
        instances[instance + 8u].motion_keyframe_count = 2u;
        instances[instance + 8u].motion_mode = static_cast<uint32_t>(
            FallbackHostAccelMotionMode::srt);
    }
    FallbackHostAccelInstanceTable instance_table{
        .data = instances.data(),
        .size = instances.size(),
    };
    std::array<luisa::float4x4, width> matrix_values{};
    std::array<MotionInstanceTransformSRT, width> srt_values{};
    Arguments arguments{
        .accel = {
            .instances = &instance_table,
        },
        .matrix_output = {matrix_values.data(), sizeof(matrix_values)},
        .srt_output = {srt_values.data(), sizeof(srt_values)},
    };
    auto config = launch_1d(active_lanes, width);
    function(&arguments, nullptr, &config, active_lanes);
    for (auto lane = uint32_t{0u}; lane < active_lanes; lane++) {
        auto key = lane & 1u;
        auto &expected_matrix = frames[lane][key].as_matrix();
        for (auto column = uint32_t{0u}; column < 4u; column++) {
            CHECK(luisa::all(
                matrix_values[lane][column] ==
                expected_matrix[column]));
        }
        CHECK(std::memcmp(
                  &srt_values[lane],
                  &frames[lane + 8u][key].as_srt(),
                  sizeof(MotionInstanceTransformSRT)) == 0);
        CHECK(instances[lane].dirty == 1u);
        CHECK(instances[lane + 8u].dirty == 1u);
    }
    for (auto lane = active_lanes; lane < 8u; lane++) {
        CHECK(instances[lane].dirty == 0u);
        CHECK(instances[lane + 8u].dirty == 0u);
    }
    return true;
}

struct BindlessTexturePacketProbe {
    bool valid{true};
    uint32_t calls{0u};
    std::array<uint64_t, 4u> masks{};
    std::array<std::array<uint32_t, 8u>, 4u> slots{};
};

void bindless_texture_sample_probe(
    const FallbackHostBindlessSlot *slots, size_t slot_count,
    uint32_t dimension, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *slot_indices,
    const uint32_t *sampler_codes,
    const float *u, const float *v, const float *w,
    const float *levels, float *values) {
    auto *probe = static_cast<BindlessTexturePacketProbe *>(
        slots[0u].texture2d.texture);
    auto call = probe->calls++;
    auto gradient_call = call == 1u;
    probe->valid &= call < probe->masks.size() && slot_count == 2u &&
                    dimension == 2u && lane_count == 8u &&
                    u != nullptr && v != nullptr && w != nullptr;
    if (gradient_call) {
        probe->valid &= sampler_codes != nullptr && levels != nullptr;
        for (auto lane = uint32_t{5u}; lane < lane_count; lane++) {
            probe->valid &= sampler_codes[lane] == 0u &&
                            levels[lane] == 0.0f;
        }
    } else {
        probe->valid &= sampler_codes == nullptr && levels == nullptr &&
                        u != nullptr;
    }
    if (call >= probe->masks.size()) { return; }
    probe->masks[call] = active_mask_bits;
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        if ((active_mask_bits & (uint64_t{1u} << lane)) == 0u) {
            continue;
        }
        probe->slots[call][lane] = slot_indices[lane];
        if (gradient_call) {
            probe->valid &= sampler_codes[lane] ==
                                Sampler::linear_linear_edge().code() &&
                            levels[lane] == 1.25f;
        }
        for (auto component = uint32_t{0u}; component < 4u;
             component++) {
            values[component * lane_count + lane] =
                static_cast<float>(
                    call * 100u + component * 10u + slot_indices[lane]);
        }
    }
}

[[nodiscard]] bool run_bindless_texture_packet_codegen() {
    static constexpr auto width = 8u;
    static constexpr auto active_lanes = 5u;
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("bindless_texture_packet");
    auto *bindless = kernel->create_resource_argument(
        Type::of<BindlessArray>());
    auto *output = kernel->create_resource_argument(
        Type::buffer(Type::of<luisa::float4>()));
    auto *entry_block = kernel->create_body_block();
    auto *dispatch_id = module.create_dispatch_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    auto uv_value = luisa::make_float2(0.25f, 0.75f);
    auto *uv = module.create_constant(
        Type::of<luisa::float2>(), &uv_value);
    auto output_offset_value = uint32_t{8u};
    auto *output_offset = module.create_constant(
        Type::of<uint32_t>(), &output_offset_value);
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry_block);
    auto *x = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero});
    auto *slot = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {x, one});
    auto *varying_pixel = builder.call(
        Type::of<luisa::float4>(),
        xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE,
        {bindless, slot, uv});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {output, x, varying_pixel});
    auto ddx_value = luisa::make_float2(0.5f, 0.0f);
    auto ddy_value = luisa::make_float2(0.0f, 0.5f);
    auto minimum_level_value = 1.25f;
    auto filter_value = static_cast<uint32_t>(
        Sampler::Filter::LINEAR_LINEAR);
    auto address_value = static_cast<uint32_t>(
        Sampler::Address::EDGE);
    auto *ddx = module.create_constant(
        Type::of<luisa::float2>(), &ddx_value);
    auto *ddy = module.create_constant(
        Type::of<luisa::float2>(), &ddy_value);
    auto *minimum_level = module.create_constant(
        Type::of<float>(), &minimum_level_value);
    auto *filter = module.create_constant(
        Type::of<uint32_t>(), &filter_value);
    auto *address = module.create_constant(
        Type::of<uint32_t>(), &address_value);
    auto *gradient_pixel = builder.call(
        Type::of<luisa::float4>(),
        xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER,
        {bindless, slot, uv, ddx, ddy, minimum_level, filter, address});
    auto gradient_output_offset_value = uint32_t{16u};
    auto *gradient_output_offset = module.create_constant(
        Type::of<uint32_t>(), &gradient_output_offset_value);
    auto *gradient_output_index = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {x, gradient_output_offset});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {output, gradient_output_index, gradient_pixel});
    auto *uniform_pixel = builder.call(
        Type::of<luisa::float4>(),
        xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE,
        {bindless, zero, uv});
    auto *uniform_output_index = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {x, output_offset});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {output, uniform_output_index, uniform_pixel});
    auto *x_float = builder.cast_(
        Type::of<float>(), xir::CastOp::STATIC_CAST, x);
    auto *varying_uv = builder.call(
        Type::of<luisa::float2>(), xir::ArithmeticOp::AGGREGATE,
        {x_float, x_float});
    auto *direct_pixel = builder.call(
        Type::of<luisa::float4>(),
        xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE,
        {bindless, zero, varying_uv});
    auto direct_output_offset_value = uint32_t{24u};
    auto *direct_output_offset = module.create_constant(
        Type::of<uint32_t>(), &direct_output_offset_value);
    auto *direct_output_index = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {x, direct_output_offset});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {output, direct_output_index, direct_pixel});
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return false;
    }
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto llvm_module = luisa::make_unique<::llvm::Module>(
        "simd-bindless-texture-packet", *context);
    auto name = std::string{"fallback_bindless_texture_packet"};
    auto codegen = lower_schedule_to_llvm(
        *llvm_module, *lowered.function, width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    struct alignas(16) Arguments {
        FallbackHostBindlessArrayView bindless;
        FallbackHostBufferView output;
    };
    CHECK(codegen.argument_buffer_size == sizeof(Arguments));
    CHECK(!::llvm::verifyModule(*llvm_module, &::llvm::errs()));
    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    llvm_module->print(stream, nullptr);
    stream.flush();
    CHECK(ir.find("bindless.texture.sample.result") != std::string::npos);
    CHECK(ir.find("bindless.texture.sample.safe.gradient") != std::string::npos);
    CHECK(ir.find("llvm.masked.gather") != std::string::npos);
    CHECK(ir.find("__luisa_cpu_native_log2_f32_v8_u35") !=
          std::string::npos);
    CHECK(ir.find("bindless.texture.sample.gradient.levels") ==
          std::string::npos);
    CHECK(ir.find("bindless.texture.sample.lane") == std::string::npos);
    CHECK(ir.find("bindless.uniform.callback.mask") != std::string::npos);
    CHECK(ir.find("bindless.texture.byte1.direct") != std::string::npos);
    CHECK(ir.find("bindless.texture.byte1.sample.mask") !=
          std::string::npos);
    CHECK(ir.find("bindless.texture.byte1.reduced.valid") !=
          std::string::npos);
    CHECK(ir.find("bindless.texture.byte1.wide.eligible") !=
          std::string::npos);
    CHECK(ir.find("bindless.texture.byte1.narrow") != std::string::npos);
    CHECK(ir.find("bindless.texture.byte1.v00") != std::string::npos);
    CHECK(ir.find("bindless.texture.byte4.direct") != std::string::npos);
    CHECK(ir.find("bindless.texture.float4.direct") != std::string::npos);
    CHECK(ir.find("bindless.texture.mip0.callback") != std::string::npos);

    LLVMJIT jit{true};
    CHECK(jit.succeeded());
    auto assembly = jit.emit_assembly_copy(*llvm_module);
    luisa::transform(
        assembly.begin(), assembly.end(), assembly.begin(),
        [](unsigned char c) noexcept {
            return static_cast<char>(std::tolower(c));
        });
    CHECK(assembly.find("log2f") == std::string::npos);
    CHECK(assembly.find("_zgv") == std::string::npos);
    CHECK(jit.add_module(std::move(llvm_module), std::move(context)));
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(function != nullptr);
    CHECK(!jit.object().empty());

    BindlessTexturePacketProbe probe;
    std::array<FallbackHostBindlessSlot, 2u> slots{};
    for (auto &slot_descriptor : slots) {
        slot_descriptor.texture2d.texture = &probe;
        slot_descriptor.texture2d.metadata =
            fallback_bindless_texture_metadata(
                Sampler::point_edge().code(), 4u, 4u, 1u);
    }
    std::array<luisa::float4, 32u> output_values{};
    Arguments arguments{
        .bindless = {
            .slots = slots.data(),
            .size = slots.size(),
            .sample_texture = bindless_texture_sample_probe,
        },
        .output = {output_values.data(), sizeof(output_values)},
    };
    auto config = launch_1d(active_lanes, width);
    function(&arguments, nullptr, &config, active_lanes);
    CHECK(probe.valid);
    CHECK(probe.calls == 4u);
    CHECK(probe.masks[0u] == 0x1fu);
    CHECK(probe.masks[1u] == 0x1fu);
    CHECK(probe.masks[2u] == 0x01u);
    CHECK(probe.masks[3u] == 0x1fu);
    for (auto lane = uint32_t{0u}; lane < active_lanes; lane++) {
        auto expected_slot = lane & 1u;
        CHECK(probe.slots[0u][lane] == expected_slot);
        CHECK(luisa::all(output_values[lane] == luisa::make_float4(
                                                    static_cast<float>(expected_slot),
                                                    static_cast<float>(10u + expected_slot),
                                                    static_cast<float>(20u + expected_slot),
                                                    static_cast<float>(30u + expected_slot))));
        CHECK(luisa::all(output_values[8u + lane] ==
                         luisa::make_float4(
                             200.0f, 210.0f, 220.0f, 230.0f)));
        CHECK(luisa::all(output_values[16u + lane] ==
                         luisa::make_float4(
                             static_cast<float>(100u + expected_slot),
                             static_cast<float>(110u + expected_slot),
                             static_cast<float>(120u + expected_slot),
                             static_cast<float>(130u + expected_slot))));
        CHECK(luisa::all(output_values[24u + lane] ==
                         luisa::make_float4(
                             300.0f, 310.0f, 320.0f, 330.0f)));
    }
    return true;
}

struct BindlessUniformGradientProbe {
    bool valid{true};
    uint32_t calls{0u};
};

void bindless_uniform_gradient_probe(
    const FallbackHostBindlessSlot *slots, size_t slot_count,
    uint32_t dimension, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *slot_indices,
    const uint32_t *sampler_codes,
    const float *u, const float *v, const float *w,
    const float *levels, float *values) {
    auto *probe = static_cast<BindlessUniformGradientProbe *>(
        slots[0u].texture2d.texture);
    probe->calls++;
    probe->valid &= slot_count == 1u && dimension == 2u &&
                    lane_count == 8u && active_mask_bits == 0x1fu &&
                    slot_indices != nullptr && sampler_codes == nullptr &&
                    u != nullptr && v != nullptr && w != nullptr &&
                    levels != nullptr && values != nullptr;
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        auto active = lane < 5u;
        probe->valid &= slot_indices[lane] == 0u;
        probe->valid &= levels[lane] == (active ? 1.25f : 0.0f);
        if (!active) { continue; }
        for (auto component = uint32_t{0u}; component < 4u;
             component++) {
            values[component * lane_count + lane] =
                static_cast<float>(100u + component * 10u + lane);
        }
    }
}

[[nodiscard]] bool run_bindless_uniform_gradient_lod_codegen() {
    static constexpr auto width = 8u;
    static constexpr auto active_lanes = 5u;
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("bindless_uniform_gradient_lod");
    auto *bindless = kernel->create_resource_argument(
        Type::of<BindlessArray>());
    auto *output = kernel->create_resource_argument(
        Type::buffer(Type::of<luisa::float4>()));
    auto *entry_block = kernel->create_body_block();
    auto *dispatch_id = module.create_dispatch_id();
    auto *zero_u32 = module.create_constant_zero(Type::of<uint32_t>());
    auto zero_f32_value = 0.0f;
    auto *zero_f32 = module.create_constant(
        Type::of<float>(), &zero_f32_value);
    auto ddx_value = luisa::make_float2(0.5f, 0.0f);
    auto ddy_value = luisa::make_float2(0.0f, 0.5f);
    auto minimum_level_value = 1.25f;
    auto *ddx = module.create_constant(
        Type::of<luisa::float2>(), &ddx_value);
    auto *ddy = module.create_constant(
        Type::of<luisa::float2>(), &ddy_value);
    auto *minimum_level = module.create_constant(
        Type::of<float>(), &minimum_level_value);
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry_block);
    auto *x = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero_u32});
    auto *x_f32 = builder.cast_(
        Type::of<float>(), xir::CastOp::STATIC_CAST, x);
    auto *uv = builder.call(
        Type::of<luisa::float2>(), xir::ArithmeticOp::AGGREGATE,
        {x_f32, zero_f32});
    auto *pixel = builder.call(
        Type::of<luisa::float4>(),
        xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL,
        {bindless, zero_u32, uv, ddx, ddy, minimum_level});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {output, x, pixel});
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return false;
    }
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto llvm_module = luisa::make_unique<::llvm::Module>(
        "simd-bindless-uniform-gradient-lod", *context);
    auto name = std::string{"fallback_bindless_uniform_gradient_lod"};
    auto codegen = lower_schedule_to_llvm(
        *llvm_module, *lowered.function, width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    struct alignas(16) Arguments {
        FallbackHostBindlessArrayView bindless;
        FallbackHostBufferView output;
    };
    CHECK(codegen.argument_buffer_size == sizeof(Arguments));
    CHECK(!::llvm::verifyModule(*llvm_module, &::llvm::errs()));
    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    llvm_module->print(stream, nullptr);
    stream.flush();
    CHECK(count_occurrences(ir, "call float @llvm.log2.f32") == 1u);
    CHECK(ir.find("__luisa_cpu_native_log2") == std::string::npos);
    CHECK(ir.find("bindless.texture.sample.uniform.metadata") !=
          std::string::npos);
    CHECK(ir.find(
              "bindless.texture.sample.uniform.gradient.minimum.splat") !=
          std::string::npos);
    CHECK(ir.find("llvm.masked.gather") == std::string::npos);

    LLVMJIT jit;
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(llvm_module), std::move(context)));
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(function != nullptr);

    BindlessUniformGradientProbe probe;
    std::array<FallbackHostBindlessSlot, 1u> slots{};
    slots[0u].texture2d.texture = &probe;
    slots[0u].texture2d.metadata = fallback_bindless_texture_metadata(
        Sampler::point_edge().code(), 4u, 4u, 1u);
    std::array<luisa::float4, width> output_values{};
    Arguments arguments{
        .bindless = {
            .slots = slots.data(),
            .size = slots.size(),
            .sample_texture = bindless_uniform_gradient_probe,
        },
        .output = {output_values.data(), sizeof(output_values)},
    };
    auto config = launch_1d(active_lanes, width);
    function(&arguments, nullptr, &config, active_lanes);
    CHECK(probe.valid);
    CHECK(probe.calls == 1u);
    for (auto lane = uint32_t{0u}; lane < active_lanes; lane++) {
        CHECK(luisa::all(
            output_values[lane] ==
            luisa::make_float4(
                static_cast<float>(100u + lane),
                static_cast<float>(110u + lane),
                static_cast<float>(120u + lane),
                static_cast<float>(130u + lane))));
    }
    return true;
}

struct BindlessW4ExplicitSamplerProbe {
    bool valid{true};
    uint32_t calls{0u};
    uint64_t active_mask_bits{0u};
    std::array<uint32_t, 4u> sampler_codes{};
};

void bindless_w4_explicit_sampler_probe(
    const FallbackHostBindlessSlot *slots, size_t slot_count,
    uint32_t dimension, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *slot_indices,
    const uint32_t *sampler_codes,
    const float *u, const float *v, const float *w,
    const float *levels, float *values) {
    auto *probe = static_cast<BindlessW4ExplicitSamplerProbe *>(
        slots[0u].texture2d.texture);
    probe->calls++;
    probe->active_mask_bits = active_mask_bits;
    probe->valid &= slot_count == 1u && dimension == 2u &&
                    lane_count == 4u && active_mask_bits == 0x7u &&
                    slot_indices != nullptr && sampler_codes != nullptr &&
                    u != nullptr && v != nullptr && w != nullptr &&
                    levels == nullptr && values != nullptr;
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++) {
        if ((active_mask_bits & (uint64_t{1u} << lane)) == 0u) {
            continue;
        }
        probe->valid &= slot_indices[lane] == 0u;
        probe->sampler_codes[lane] = sampler_codes[lane];
        for (auto component = uint32_t{0u}; component < 4u;
             component++) {
            values[component * lane_count + lane] =
                static_cast<float>(500u + component * 10u + lane);
        }
    }
}

[[nodiscard]] bool run_bindless_texture_w4_explicit_sampler_mip0_codegen() {
    static constexpr auto width = 4u;
    static constexpr auto active_lanes = 3u;
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("bindless_w4_explicit_sampler_mip0");
    auto *bindless = kernel->create_resource_argument(
        Type::of<BindlessArray>());
    auto *output = kernel->create_resource_argument(
        Type::buffer(Type::of<luisa::float4>()));
    auto *entry_block = kernel->create_body_block();
    auto *dispatch_id = module.create_dispatch_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    auto four_value = uint32_t{4u};
    auto *four = module.create_constant(Type::of<uint32_t>(), &four_value);
    auto quarter_value = 0.25f;
    auto half_value = 0.5f;
    auto *quarter = module.create_constant(Type::of<float>(), &quarter_value);
    auto *half = module.create_constant(Type::of<float>(), &half_value);
    auto filter_value = static_cast<uint32_t>(
        Sampler::Filter::LINEAR_POINT);
    auto *filter = module.create_constant(
        Type::of<uint32_t>(), &filter_value);
    auto repeat_addr_value = static_cast<uint32_t>(
        Sampler::Address::REPEAT);
    auto *repeat_addr = module.create_constant(
        Type::of<uint32_t>(), &repeat_addr_value);

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry_block);
    auto *x = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero});
    auto *x_low = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {x, one});
    auto *x_high = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_SHIFT_RIGHT,
        {x, one});
    auto *x_low_f = builder.cast_(
        Type::of<float>(), xir::CastOp::STATIC_CAST, x_low);
    auto *x_high_f = builder.cast_(
        Type::of<float>(), xir::CastOp::STATIC_CAST, x_high);
    auto *u = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
        {quarter, builder.call(
                      Type::of<float>(), xir::ArithmeticOp::BINARY_MUL,
                      {x_low_f, half})});
    auto *v = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
        {quarter, builder.call(
                      Type::of<float>(), xir::ArithmeticOp::BINARY_MUL,
                      {x_high_f, half})});
    auto *uv = builder.call(
        Type::of<luisa::float2>(), xir::ArithmeticOp::AGGREGATE,
        {u, v});
    auto *uniform_sample = builder.call(
        Type::of<luisa::float4>(),
        xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER,
        {bindless, zero, uv, filter, repeat_addr});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {output, x, uniform_sample});
    auto *divergent_sample = builder.call(
        Type::of<luisa::float4>(),
        xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER,
        {bindless, zero, uv, filter, x_low});
    auto *divergent_idx = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {x, four});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {output, divergent_idx, divergent_sample});
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = width});
    if (!lowered.succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return false;
    }
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto llvm_module = luisa::make_unique<::llvm::Module>(
        "simd-w4-explicit-sampler-mip0", *context);
    auto name = std::string{"fallback_w4_explicit_sampler_mip0"};
    auto codegen = lower_schedule_to_llvm(
        *llvm_module, *lowered.function, width, name);
    if (!codegen.succeeded()) {
        std::cerr << codegen.error << '\n';
        return false;
    }
    struct alignas(16) Arguments {
        FallbackHostBindlessArrayView bindless;
        FallbackHostBufferView output;
    };
    CHECK(codegen.argument_buffer_size == sizeof(Arguments));
    CHECK(!::llvm::verifyModule(*llvm_module, &::llvm::errs()));
    std::string ir;
    ::llvm::raw_string_ostream stream{ir};
    llvm_module->print(stream, nullptr);
    stream.flush();
    CHECK(ir.find("bindless.texture.mip0.samplers.active.same") !=
          std::string::npos);
    CHECK(ir.find("bindless.texture.explicit.sampler.scalar") !=
          std::string::npos);
    CHECK(ir.find("bindless.texture.byte4.direct") != std::string::npos);

    LLVMJIT jit{true};
    CHECK(jit.succeeded());
    CHECK(jit.add_module(std::move(llvm_module), std::move(context)));
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto function = reinterpret_cast<Entry *>(jit.lookup(name));
    CHECK(function != nullptr);

    std::array<std::byte, 16u> texels{
        std::byte{0u},   std::byte{255u}, std::byte{0u},   std::byte{255u},
        std::byte{255u}, std::byte{0u},   std::byte{0u},   std::byte{255u},
        std::byte{0u},   std::byte{0u},   std::byte{255u}, std::byte{255u},
        std::byte{255u}, std::byte{255u}, std::byte{255u}, std::byte{255u},
    };
    BindlessW4ExplicitSamplerProbe probe;
    std::array<FallbackHostBindlessSlot, 1u> slots{};
    slots[0u].texture2d.texture = &probe;
    slots[0u].texture2d.byte1_mip0 = texels.data();
    slots[0u].texture2d.metadata = fallback_bindless_texture_metadata(
        Sampler::point_edge().code(), 2u, 2u, 1u,
        fallback_bindless_texture_mip0_format_byte4);
    std::array<luisa::float4, 8u> output_values{};
    Arguments arguments{
        .bindless = {
            .slots = slots.data(),
            .size = slots.size(),
            .sample_texture = bindless_w4_explicit_sampler_probe,
        },
        .output = {output_values.data(), sizeof(output_values)},
    };
    auto config = launch_1d(active_lanes, width);
    function(&arguments, nullptr, &config, active_lanes);
    CHECK(probe.valid);
    CHECK(probe.calls == 1u);
    CHECK(probe.active_mask_bits == 0x7u);
    CHECK(luisa::all(output_values[0u] ==
                     luisa::make_float4(0.0f, 1.0f, 0.0f, 1.0f)));
    CHECK(luisa::all(output_values[1u] ==
                     luisa::make_float4(1.0f, 0.0f, 0.0f, 1.0f)));
    CHECK(luisa::all(output_values[2u] ==
                     luisa::make_float4(0.0f, 0.0f, 1.0f, 1.0f)));
    for (auto lane = uint32_t{0u}; lane < active_lanes; lane++) {
        auto expected_sampler =
            (filter_value << 2u) | (lane & 1u);
        CHECK(probe.sampler_codes[lane] == expected_sampler);
        CHECK(luisa::all(
            output_values[4u + lane] ==
            luisa::make_float4(
                static_cast<float>(500u + lane),
                static_cast<float>(510u + lane),
                static_cast<float>(520u + lane),
                static_cast<float>(530u + lane))));
    }
    return true;
}

[[nodiscard]] bool run_ast_buffer_codegen() {
    static constexpr auto width = 8u;
    static constexpr auto count = 13u;
    Kernel1D kernel = [](BufferUInt lhs, BufferUInt rhs,
                         BufferUInt output) noexcept {
        auto index = dispatch_id().x;
        output.write(index, lhs.read(index) + rhs.read(index));
    };
    auto compiled = compile_fallback_kernel(
        kernel.function()->function(), width, "fallback_ast_buffer_add");
    if (!compiled.succeeded()) {
        for (auto &&diagnostic : compiled.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    std::array<uint32_t, count> lhs{};
    std::array<uint32_t, count> rhs{};
    std::array<uint32_t, count> output{};
    for (auto i = uint32_t{0u}; i < count; i++) {
        lhs[i] = i * 3u;
        rhs[i] = 100u - i;
        output[i] = 0xdeadbeefu;
    }
    alignas(16) std::array<FallbackHostBufferView, 3u> arguments{
        FallbackHostBufferView{lhs.data(), sizeof(lhs)},
        FallbackHostBufferView{rhs.data(), sizeof(rhs)},
        FallbackHostBufferView{output.data(), sizeof(output)},
    };
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(compiled.entry);
    auto config = launch_1d(count, 16u);
    for (auto first = uint32_t{0u}; first < 16u; first += width) {
        config.thread_index = first;
        entry(arguments.data(), nullptr, &config, width);
    }
    for (auto i = uint32_t{0u}; i < count; i++) {
        CHECK(output[i] == lhs[i] + rhs[i]);
    }
    return true;
}

[[nodiscard]] bool run_full_packet_specialization_mode(bool simplified) {
    // Full and partial wrappers must share the original per-packet resource
    // lifetime. Exercise promoted workspace as well as stack-private storage;
    // odd origins prevent the test from assuming aligned logical packets.
    ScopedEnvironmentVariable enable{"LUISA_SIMD_ENABLE_FULL_PACKET_SPECIALIZATION", "1"};
    ScopedEnvironmentVariable simplify{"LUISA_SIMD_ENABLE_SIMPLIFIED_FULL_PACKET_SPECIALIZATION", simplified ? "1" : nullptr};
    for (auto width : {2u, 4u, 8u, 16u}) {
        constexpr auto block_size = 32u;
        xir::Module module;
        auto kernel = module.create_kernel();
        kernel->set_block_size(luisa::make_uint3(block_size, 1u, 1u));
        auto output_arg = kernel->create_resource_argument(Type::of<Buffer<uint32_t>>());
        xir::XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        auto constant = [&](uint32_t value) { return module.create_constant(Type::of<uint32_t>(), &value); };
        auto add = [&](xir::Value *a, xir::Value *b) { return builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD, {a, b}); };
        auto extract_x = [&](xir::Value *v) { return builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT, {v, constant(0u)}); };
        auto global = extract_x(module.create_dispatch_id());
        auto block = extract_x(module.create_block_id());
        auto thread = extract_x(module.create_thread_id());
        auto value = add(add(global, block), thread);
        auto storage = builder.alloca_local(Type::array(Type::of<uint32_t>(), 5u));
        for (auto i = 0u; i < 5u; i++) {
            auto pointer = builder.gep(Type::of<uint32_t>(), storage, {constant(i)});
            builder.store(pointer, add(value, constant(i)));
        }
        auto slot = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_MOD, {global, constant(5u)});
        auto pointer = builder.gep(Type::of<uint32_t>(), storage, {slot});
        auto loaded = builder.load(Type::of<uint32_t>(), pointer);
        builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output_arg, global, loaded});
        builder.return_void();

        for (auto workspace : {false, true}) {
            for (auto blocks : {false, true}) {
                auto compile = [&](bool specialize) {
                    ScopedEnvironmentVariable disable{"LUISA_SIMD_DISABLE_FULL_PACKET_SPECIALIZATION", specialize ? nullptr : "1"};
                    return compile_fallback_kernel(kernel, width, "full_packet_probe", false, true, true, false, 1u, true, blocks, true, workspace ? 1u : 0u, true);
                };
                auto baseline = compile(false);
                auto candidate = compile(true);
                CHECK(baseline.succeeded() && candidate.succeeded());
                CHECK(baseline.full_packet_specialization_count == 0u);
                CHECK(candidate.full_packet_specialization_count == 1u);
                CHECK(candidate.full_packet_cloned_instruction_count > 0u);
                CHECK(candidate.full_packet_cloned_instruction_count <= 4096u);
                CHECK(candidate.full_packet_source_instruction_count == candidate.full_packet_cloned_instruction_count);
                CHECK(candidate.full_packet_candidate_instruction_count <= candidate.full_packet_source_instruction_count);
                CHECK(candidate.full_packet_candidate_instruction_count <= 4096u);
                CHECK(candidate.full_packet_simplification_requested == simplified);
                CHECK(candidate.full_packet_specialization_decision == (simplified ? FullPacketSpecializationDecision::simplified_selected : FullPacketSpecializationDecision::legacy_selected));
                CHECK(baseline.full_packet_specialization_decision == FullPacketSpecializationDecision::disabled);
                CHECK(baseline.full_packet_source_instruction_count == 0u);
                CHECK(candidate.llvm_ir.find("define internal void @full_packet_probe.full_packet(") != std::string::npos);
                CHECK(line_containing(candidate.llvm_ir, "define internal void @full_packet_probe.full_packet(").find("active_lane_count") == luisa::string_view::npos);
                CHECK(candidate.private_workspace_size == baseline.private_workspace_size);
                CHECK((candidate.private_workspace_size != 0u) == workspace);
                CHECK(candidate.linear_1d_block_coalescing_count == 0u);
                struct alignas(64) Chunk {
                    std::byte bytes[64];
                };
                auto bytes = candidate.private_workspace_size;
                auto chunks = (bytes + 63u) / 64u + 2u;
                std::vector<Chunk> scratch(chunks);
                auto memory = reinterpret_cast<std::byte *>(scratch.data());
                constexpr auto sentinel = uint32_t{0xdeadbeefu};
                auto capacity = 3u * block_size;
                std::vector<uint32_t> outputs[2] = {std::vector<uint32_t>(capacity + 2u), std::vector<uint32_t>(capacity + 2u)};
                using Entry = void(const void *, void *, FallbackPacketLaunchConfig *, uint32_t);
                // All residues 0..W-1, empty ranges, full ranges, and a partial
                // last block. The descriptor capacity exceeds dispatch size,
                // so an erroneously executed inactive lane changes a sentinel.
                for (auto dispatch = 0u; dispatch <= 2u * block_size + 1u; dispatch++) {
                    for (auto origin : {0u, 1u, 3u, block_size - 2u, block_size, block_size + 1u}) {
                        for (auto count : {0u, 1u, 2u, block_size / width}) {
                            if (blocks && (origin > 1u || count > 2u)) { continue; }
                            auto initial = launch_1d(dispatch, block_size);
                            initial.grid_size[0u] = 3u;
                            initial.grid_size[1u] = initial.grid_size[2u] = 1u;
                            initial.block_id[0u] = blocks ? origin : 0u;
                            initial.thread_index = blocks ? 3u : origin;
                            FallbackPacketLaunchConfig configs[2] = {initial, initial};
                            FallbackCompiledKernel *compiled[2] = {&baseline, &candidate};
                            for (auto v = 0u; v < 2u; v++) {
                                std::fill(outputs[v].begin(), outputs[v].end(), sentinel);
                                std::memset(memory, 0xa5, chunks * sizeof(Chunk));
                                configs[v].private_workspace = workspace ? memory + 64u : nullptr;
                                alignas(16) FallbackHostBufferView argument{outputs[v].data() + 1u, capacity * sizeof(uint32_t)};
                                auto address = blocks ? compiled[v]->block_batch_entry : compiled[v]->packet_batch_entry;
                                CHECK(address != nullptr);
                                reinterpret_cast<Entry *>(address)(&argument, nullptr, &configs[v], count);
                                if (workspace) {
                                    for (auto j = size_t{0u}; j < 64u; j++) { CHECK(memory[j] == std::byte{0xa5}); }
                                    for (auto j = 64u + bytes; j < chunks * sizeof(Chunk); j++) { CHECK(memory[j] == std::byte{0xa5}); }
                                }
                            }
                            CHECK(outputs[0] == outputs[1]);
                            CHECK(std::memcmp(&configs[0], &configs[1], sizeof(initial)) == 0);
                            CHECK(outputs[1].front() == sentinel && outputs[1].back() == sentinel);
                            auto start = blocks ? origin * block_size : origin;
                            auto end = blocks ? (origin + count) * block_size : std::min(block_size, origin + count * width);
                            for (auto i = 0u; i < capacity; i++) {
                                auto visited = i >= start && i < end && i < dispatch;
                                auto expected = visited ? i + i / block_size + i % block_size + i % 5u : sentinel;
                                CHECK(outputs[1][i + 1u] == expected);
                            }
                        }
                    }
                }
            }
        }
        {
            ScopedEnvironmentVariable disable_tail{"LUISA_SIMD_DISABLE_LINEAR_1D_PACKET_TAIL_NARROWING", "1"};
            auto excluded = compile_fallback_kernel(kernel, width, "full_packet_no_tail", false, true, true, false, 1u, true);
            CHECK(excluded.succeeded() && excluded.full_packet_specialization_count == 0u);
        }
        {
            auto standalone = compile_fallback_kernel(kernel, width, "full_packet_standalone");
            CHECK(standalone.succeeded() && standalone.full_packet_specialization_count == 0u);
            ScopedEnvironmentVariable disable_direct{"LUISA_SIMD_DISABLE_COHERENT_DIRECT_CFG", "1"};
            auto scheduled = compile_fallback_kernel(kernel, width, "full_packet_scheduled", false, true, true, false, 1u, true);
            CHECK(scheduled.succeeded() && scheduled.full_packet_specialization_count == 0u);
        }
    }
    return true;
}

[[nodiscard]] bool run_full_packet_specialization() {
    return run_full_packet_specialization_mode(false) && run_full_packet_specialization_mode(true);
}

[[nodiscard]] bool run_full_packet_specialization_rejections() {
    ScopedEnvironmentVariable enable{"LUISA_SIMD_ENABLE_FULL_PACKET_SPECIALIZATION", "1"};
    ScopedEnvironmentVariable simplify{"LUISA_SIMD_ENABLE_SIMPLIFIED_FULL_PACKET_SPECIALIZATION", nullptr};
    for (auto variant : {0u, 1u, 2u}) {
        auto width = variant == 0u ? 1u : 8u;
        auto shape = variant == 1u ? std::array{16u, 2u, 1u} : std::array{32u, 1u, 1u};
        xir::Module source;
        auto kernel = source.create_kernel();
        kernel->set_block_size(luisa::make_uint3(shape[0], shape[1], shape[2]));
        auto output = kernel->create_resource_argument(Type::of<Buffer<uint32_t>>());
        xir::XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        auto zero = source.create_constant_zero(Type::of<uint32_t>());
        auto global = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT, {source.create_dispatch_id(), zero});
        auto value = global;
        for (auto i = 0u; i < (variant == 2u ? 5000u : 1u); i++) {
            value = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD, {value, global});
        }
        builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output, global, value});
        builder.return_void();
        auto schedule = schedule::lower_xir_to_schedule(kernel, {.logical_warp_width = width});
        CHECK(schedule.succeeded());
        ::llvm::LLVMContext context;
        ::llvm::Module module{"full_packet_rejection", context};
        auto codegen = lower_schedule_to_llvm(module, *schedule.function, width, "full_packet_rejection", false, shape, true, true, false, 1u, true, true);
        CHECK(codegen.succeeded() && codegen.direct_control_flow);
        CHECK(codegen.packet_batch_entry != nullptr);
        CHECK(codegen.full_packet_specialization_count == 0u);
        CHECK(codegen.full_packet_cloned_instruction_count == 0u);
        CHECK(module.getFunction("full_packet_rejection.full_packet") == nullptr);
        CHECK(!codegen.full_packet_simplification_requested);
        CHECK(codegen.full_packet_specialization_decision == (variant == 2u ? FullPacketSpecializationDecision::source_budget_exceeded : FullPacketSpecializationDecision::ineligible));
        CHECK(!::llvm::verifyModule(module, &::llvm::errs()));
        if (variant == 2u) {
            auto count = size_t{0u};
            for (auto &block : *codegen.entry) { count += block.size(); }
            CHECK(count > 4096u);
        }
    }
    return true;
}

[[nodiscard]] bool run_simplified_full_packet_specialization_budgets() {
    // Deliberately lower Schedule directly, without the production XIR passes:
    // the removable xor chain must still exist at the LLVM admission boundary.
    // The live add chain is a negative control, not dead filler that any local
    // simplification can remove to conceal an ineffective accepted-body gate.
    for (auto variant : {0u, 1u, 2u}) {
        auto repetitions = variant == 2u ? 9000u : 5000u;
        auto removable = variant != 1u;
        xir::Module source;
        auto *kernel = source.create_kernel();
        kernel->set_block_size(luisa::make_uint3(32u, 1u, 1u));
        auto *output = kernel->create_resource_argument(Type::of<Buffer<uint32_t>>());
        xir::XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        auto *zero = source.create_constant_zero(Type::of<uint32_t>());
        auto *global = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT, {source.create_dispatch_id(), zero});
        auto *value = global;
        for (auto i = 0u; i < repetitions; i++) {
            value = builder.call(Type::of<uint32_t>(), removable ? xir::ArithmeticOp::BINARY_BIT_XOR : xir::ArithmeticOp::BINARY_ADD,
                                 {value, removable ? static_cast<xir::Value *>(zero) : global});
        }
        builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output, global, value});
        builder.return_void();
        auto lowered = schedule::lower_xir_to_schedule(kernel, {.logical_warp_width = 8u});
        CHECK(lowered.succeeded());
        std::array<std::string, 5u> original_bodies;
        std::vector<std::string> baseline_function_names;
        for (auto mode = 0u; mode < original_bodies.size(); mode++) {
            // 0: neither; 1: legacy; 2: simplified; 3: disable overrides both;
            // 4: simplification alone must not enable the full-packet feature.
            auto requested = mode != 0u && mode != 4u;
            auto simplified = mode >= 2u;
            auto disabled = mode == 3u;
            ScopedEnvironmentVariable enable{"LUISA_SIMD_ENABLE_FULL_PACKET_SPECIALIZATION", requested ? "1" : nullptr};
            ScopedEnvironmentVariable simplify{"LUISA_SIMD_ENABLE_SIMPLIFIED_FULL_PACKET_SPECIALIZATION", simplified ? "1" : nullptr};
            ScopedEnvironmentVariable disable{"LUISA_SIMD_DISABLE_FULL_PACKET_SPECIALIZATION", disabled ? "1" : nullptr};
            ::llvm::LLVMContext context;
            ::llvm::Module module{"full-packet-budget", context};
            auto result = lower_schedule_to_llvm(module, *lowered.function, 8u, "budget_probe", false, {32u, 1u, 1u}, true, true, false, 1u, true, true);
            CHECK(result.succeeded() && result.direct_control_flow);
            CHECK(result.packet_batch_entry != nullptr);
            CHECK(result.full_packet_simplification_requested == simplified);
            auto raw_count = size_t{0u};
            for (auto &block : *result.entry) { raw_count += block.size(); }
            CHECK(raw_count > 4096u);
            CHECK((raw_count > 8192u) == (variant == 2u));
            auto selected = mode == 2u && variant == 0u;
            CHECK(result.full_packet_specialization_count == (selected ? 1u : 0u));
            CHECK((module.getFunction("budget_probe.full_packet") != nullptr) == selected);
            std::vector<std::string> function_names;
            for (auto &function : module) { function_names.emplace_back(function.getName().str()); }
            luisa::sort(function_names.begin(), function_names.end());
            if (mode == 0u) { baseline_function_names = function_names; }
            auto expected_function_names = baseline_function_names;
            if (selected) {
                expected_function_names.emplace_back("budget_probe.full_packet");
                luisa::sort(expected_function_names.begin(), expected_function_names.end());
            }
            CHECK(function_names == expected_function_names);
            CHECK(result.full_packet_cloned_instruction_count == (selected ? raw_count : 0u));
            CHECK(result.full_packet_source_instruction_count == (requested && !disabled ? raw_count : 0u));
            auto decision = FullPacketSpecializationDecision::not_requested;
            if (disabled) {
                decision = FullPacketSpecializationDecision::disabled;
            } else if (requested) {
                if (!simplified || variant == 2u) {
                    decision = FullPacketSpecializationDecision::source_budget_exceeded;
                } else {
                    decision = selected ? FullPacketSpecializationDecision::simplified_selected : FullPacketSpecializationDecision::candidate_budget_exceeded;
                }
            }
            CHECK(result.full_packet_specialization_decision == decision);
            CHECK(full_packet_specialization_decision_name(decision) != "invalid");
            auto attempted = mode == 2u && variant != 2u;
            CHECK((result.full_packet_simplification_round_count != 0u) == attempted);
            CHECK(result.full_packet_simplification_round_count <= 4u);
            if (attempted) {
                CHECK(result.full_packet_candidate_instruction_count != 0u);
                CHECK(result.full_packet_candidate_instruction_count <= raw_count);
                CHECK((result.full_packet_candidate_instruction_count <= 4096u) == selected);
            } else {
                CHECK(result.full_packet_candidate_instruction_count == 0u);
            }
            ::llvm::raw_string_ostream original{original_bodies[mode]};
            result.entry->print(original);
            CHECK(!::llvm::verifyModule(module, &::llvm::errs()));
        }
        // Rejected temporary bodies leave no helper/clone residue. Accepted
        // bodies also never rewrite the authoritative tail even as dead-code
        // cleanup changes the provisional clone's values and predecessors.
        for (auto &body : original_bodies) { CHECK(body == original_bodies.front()); }
    }
    return true;
}

[[nodiscard]] bool run_full_packet_specialization_predicated_memory_mode(bool simplified) {
    ScopedEnvironmentVariable enable{"LUISA_SIMD_ENABLE_FULL_PACKET_SPECIALIZATION", "1"};
    ScopedEnvironmentVariable simplify{"LUISA_SIMD_ENABLE_SIMPLIFIED_FULL_PACKET_SPECIALIZATION", simplified ? "1" : nullptr};
    static constexpr auto width = 8u;
    static constexpr auto block_size = 32u;
    static constexpr auto sentinel = uint32_t{0xdeadbeefu};
    static constexpr auto initial_value = uint32_t{0x12345678u};
    using Entry = void(const void *, void *, FallbackPacketLaunchConfig *, uint32_t);
    struct TestCase {
        bool counted_loop;
        uint32_t iterations;
        uint32_t row_bound{4u};
    };
    for (auto [counted_loop, iterations, row_bound] : {TestCase{false, 1u}, TestCase{true, 0u}, TestCase{true, 1u}, TestCase{true, 3u}, TestCase{false, 1u, 3u}, TestCase{true, 3u, 3u}}) {
        // The standalone diamond explicitly exercises legacy read-only rules.
        // A varying branch inside a counted loop conservatively taints the
        // induction PHI; the production default supplies the header use-site
        // uniformity fact required for direct CFG and full-packet admission.
        ScopedEnvironmentVariable enable_memory_effects{"LUISA_SIMD_ENABLE_PREDICATED_MEMORY_EFFECTS", nullptr};
        ScopedEnvironmentVariable disable_memory_effects{"LUISA_SIMD_DISABLE_PREDICATED_MEMORY_EFFECTS", counted_loop ? nullptr : "1"};
        Kernel1D kernel = [counted_loop, iterations, row_bound](BufferUInt input, BufferUInt mask, BufferUInt output) noexcept {
            set_block_size(block_size, 1u, 1u);
            auto index = dispatch_id().x;
            $uint value = initial_value;
            auto masked_read = [&](auto &&iteration) noexcept {
                auto read = [&] {
                    // Lane zero's UINT_MAX address must remain unobserved,
                    // even when the containing packet has all lanes active.
                    value = input.read(index - 1u) + 7u + iteration;
                };
                if (row_bound == 4u) {
                    $if (mask.read(index) != 0u) { read(); };
                } else {
                    // This is a logical subview limit, deliberately narrower
                    // than physical buffer capacity, not an entry-lane mask.
                    $if ((mask.read(index) != 0u) & (index % 4u < row_bound)) { read(); };
                };
            };
            if (counted_loop) {
                $for (iteration, iterations) { masked_read(iteration); };
            } else {
                masked_read(0u);
            }
            output.write(index, value);
        };
        auto compile = [&](bool specialize) {
            ScopedEnvironmentVariable disable{"LUISA_SIMD_DISABLE_FULL_PACKET_SPECIALIZATION", specialize ? nullptr : "1"};
            return compile_fallback_kernel(kernel.function()->function(), width, "full_packet_predicated_memory", false, false, 1u, true);
        };
        auto baseline = compile(false);
        auto candidate = compile(true);
        if (!baseline.succeeded() || !candidate.succeeded() ||
            !candidate.direct_control_flow || candidate.full_packet_specialization_count != 1u ||
            (iterations != 0u && candidate.predicated_memory_diamond_count != 1u)) {
            std::cerr << "full-packet predicated memory: counted_loop=" << counted_loop
                      << ", iterations=" << iterations
                      << ", direct=" << candidate.direct_control_flow
                      << ", diamonds=" << candidate.predicated_memory_diamond_count
                      << ", clones=" << candidate.full_packet_specialization_count
                      << ", cloned_instructions=" << candidate.full_packet_cloned_instruction_count
                      << ", schedule_blocks=" << candidate.schedule_block_count << '\n';
            for (auto &&diagnostic : baseline.diagnostics) { std::cerr << "baseline: " << diagnostic << '\n'; }
            for (auto &&diagnostic : candidate.diagnostics) { std::cerr << "candidate: " << diagnostic << '\n'; }
        }
        CHECK(baseline.succeeded() && candidate.succeeded());
        CHECK(baseline.full_packet_specialization_count == 0u);
        CHECK(candidate.full_packet_specialization_count == 1u);
        CHECK(candidate.full_packet_simplification_requested == simplified);
        CHECK(candidate.full_packet_specialization_decision == (simplified ? FullPacketSpecializationDecision::simplified_selected : FullPacketSpecializationDecision::legacy_selected));
        CHECK(candidate.direct_control_flow);
        CHECK(iterations == 0u || candidate.predicated_memory_diamond_count == 1u);
        CHECK(baseline.packet_batch_entry != nullptr && candidate.packet_batch_entry != nullptr);
        std::array<uint32_t, block_size> input{};
        for (auto i = 0u; i < block_size; i++) { input[i] = i * 11u + 5u; }
        auto original_input = input;
        for (auto dispatch : {0u, width - 1u, width, width + 1u, 2u * width + 1u}) {
            for (auto pattern : {0u, 1u, 2u}) {
                std::array<uint32_t, block_size> mask{};
                for (auto i = 1u; i < block_size; i++) {
                    mask[i] = pattern == 2u || (pattern == 1u && i % 3u == 0u);
                }
                auto original_mask = mask;
                std::array<uint32_t, block_size + 2u> outputs[2];
                auto initial = launch_1d(dispatch, block_size);
                FallbackPacketLaunchConfig configs[2] = {initial, initial};
                FallbackCompiledKernel *compiled[2] = {&baseline, &candidate};
                for (auto variant = 0u; variant < 2u; variant++) {
                    outputs[variant].fill(sentinel);
                    // An empty inner read arm must not touch a null input.
                    alignas(16) std::array<FallbackHostBufferView, 3u> arguments{
                        FallbackHostBufferView{pattern == 0u ? nullptr : input.data(), pattern == 0u ? 0u : sizeof(input)},
                        FallbackHostBufferView{mask.data(), sizeof(mask)},
                        FallbackHostBufferView{outputs[variant].data() + 1u, block_size * sizeof(uint32_t)},
                    };
                    reinterpret_cast<Entry *>(compiled[variant]->packet_batch_entry)(arguments.data(), nullptr, &configs[variant], block_size / width);
                }
                CHECK(outputs[0] == outputs[1]);
                CHECK(std::memcmp(&configs[0], &configs[1], sizeof(initial)) == 0);
                CHECK(input == original_input && mask == original_mask);
                CHECK(outputs[1].front() == sentinel && outputs[1].back() == sentinel);
                for (auto i = 0u; i < block_size; i++) {
                    auto value = iterations != 0u && mask[i] != 0u && i % 4u < row_bound ? input[i - 1u] + 7u + iterations - 1u : initial_value;
                    CHECK(outputs[1][i + 1u] == (i < dispatch ? value : sentinel));
                }
            }
        }
    }
    return true;
}

[[nodiscard]] bool run_full_packet_specialization_predicated_memory() {
    return run_full_packet_specialization_predicated_memory_mode(false) && run_full_packet_specialization_predicated_memory_mode(true);
}

[[nodiscard]] bool run_full_packet_specialization_multidimensional_dispatch() {
    ScopedEnvironmentVariable enable{"LUISA_SIMD_ENABLE_FULL_PACKET_SPECIALIZATION", "1"};
    static constexpr auto width = 8u;
    static constexpr auto block_size = 32u;
    static constexpr auto size_x = 35u, size_y = 3u, max_size_z = 2u;
    static constexpr auto capacity = size_x * size_y * max_size_z;
    static constexpr auto grid_x = 2u;
    static constexpr auto sentinel = uint32_t{0xdeadbeefu};
    Kernel3D kernel = [](BufferUInt output) noexcept {
        set_block_size(block_size, 1u, 1u);
        auto dispatch = dispatch_id();
        auto block = block_id();
        auto thread = thread_id();
        auto index = (dispatch.z * size_y + dispatch.y) * size_x + dispatch.x;
        output.write(index, index + block.x * 11u + block.y * 19u + block.z * 23u + thread.x * 7u);
    };
    auto compile = [&](bool specialize) {
        ScopedEnvironmentVariable disable{"LUISA_SIMD_DISABLE_FULL_PACKET_SPECIALIZATION", specialize ? nullptr : "1"};
        return compile_fallback_kernel(kernel.function()->function(), width, "full_packet_multidimensional_dispatch", false, false, 1u, true, true);
    };
    auto baseline = compile(false);
    auto candidate = compile(true);
    CHECK(baseline.succeeded() && candidate.succeeded());
    CHECK(baseline.full_packet_specialization_count == 0u);
    CHECK(candidate.full_packet_specialization_count == 1u);
    CHECK(baseline.block_batch_entry != nullptr && candidate.block_batch_entry != nullptr);
    CHECK(baseline.linear_1d_block_coalescing_count == 0u && candidate.linear_1d_block_coalescing_count == 0u);
    using Entry = void(const void *, void *, FallbackPacketLaunchConfig *, uint32_t);
    // The admission condition requires a one-dimensional block, not a
    // one-dimensional dispatch. Cross row/plane boundaries with ragged X.
    for (auto size_z : {1u, max_size_z}) {
        for (auto first : {0u, 1u}) {
            for (auto count : {0u, grid_x * size_y * size_z - first}) {
                auto initial = launch_1d(size_x, block_size);
                initial.dispatch_size[1u] = size_y;
                initial.dispatch_size[2u] = size_z;
                initial.grid_size[0u] = grid_x;
                initial.grid_size[1u] = size_y;
                initial.grid_size[2u] = size_z;
                initial.block_id[0u] = first;
                initial.thread_index = 13u;
                FallbackPacketLaunchConfig configs[2] = {initial, initial};
                std::array<uint32_t, capacity + 2u> outputs[2];
                FallbackCompiledKernel *compiled[2] = {&baseline, &candidate};
                for (auto variant = 0u; variant < 2u; variant++) {
                    outputs[variant].fill(sentinel);
                    alignas(16) FallbackHostBufferView argument{outputs[variant].data() + 1u, capacity * sizeof(uint32_t)};
                    reinterpret_cast<Entry *>(compiled[variant]->block_batch_entry)(&argument, nullptr, &configs[variant], count);
                }
                CHECK(outputs[0] == outputs[1]);
                CHECK(std::memcmp(&configs[0], &configs[1], sizeof(initial)) == 0);
                CHECK(outputs[1].front() == sentinel && outputs[1].back() == sentinel);
                if (count == 0u) {
                    CHECK(std::memcmp(&configs[1], &initial, sizeof(initial)) == 0);
                } else {
                    auto last = first + count - 1u;
                    CHECK(configs[1].block_id[0u] == last % grid_x);
                    CHECK(configs[1].block_id[1u] == (last / grid_x) % size_y);
                    CHECK(configs[1].block_id[2u] == last / (grid_x * size_y));
                    CHECK(configs[1].thread_index == block_size - width);
                }
                for (auto i = 0u; i < capacity; i++) {
                    auto x = i % size_x, y = (i / size_x) % size_y, z = i / (size_x * size_y);
                    auto linear_block = (z * size_y + y) * grid_x + x / block_size;
                    auto visited = z < size_z && linear_block >= first && linear_block < first + count;
                    auto value = i + x / block_size * 11u + y * 19u + z * 23u + x % block_size * 7u;
                    CHECK(outputs[1][i + 1u] == (visited ? value : sentinel));
                }
            }
        }
    }
    return true;
}

[[nodiscard]] bool run_full_packet_specialization_block_coalescing() {
    ScopedEnvironmentVariable enable{"LUISA_SIMD_ENABLE_FULL_PACKET_SPECIALIZATION", "1"};
    static constexpr auto width = 8u;
    static constexpr auto block_size = 32u;
    static constexpr auto dispatch = 2u * block_size + 1u;
    static constexpr auto sentinel = uint32_t{0xdeadbeefu};
    Kernel1D kernel = [](BufferUInt output) noexcept {
        set_block_size(block_size, 1u, 1u);
        auto index = dispatch_id().x;
        auto value = index * 11u + 5u;
        value = value ^ (index * 3u + 7u);
        output.write(index, value + index * index);
    };
    LLVMJIT target_capabilities;
    CHECK(target_capabilities.succeeded());
    using Entry = void(const void *, void *, FallbackPacketLaunchConfig *, uint32_t);
    for (auto coalesce : {false, true}) {
        ScopedEnvironmentVariable disable_coalescing{"LUISA_SIMD_DISABLE_LINEAR_1D_BLOCK_COALESCING", coalesce ? nullptr : "1"};
        auto compile = [&](bool specialize) {
            ScopedEnvironmentVariable disable{"LUISA_SIMD_DISABLE_FULL_PACKET_SPECIALIZATION", specialize ? nullptr : "1"};
            return compile_fallback_kernel(kernel.function()->function(), width, "full_packet_block_coalescing", false, false, 1u, true, true);
        };
        auto baseline = compile(false);
        auto candidate = compile(true);
        CHECK(baseline.succeeded() && candidate.succeeded());
        CHECK(baseline.full_packet_specialization_count == 0u);
        CHECK(candidate.full_packet_specialization_count == 1u);
        CHECK(baseline.block_batch_entry != nullptr && candidate.block_batch_entry != nullptr);
        auto expected_coalescing = coalesce && target_capabilities.supports_inlined_packet_batch(width) ? 1u : 0u;
        CHECK(baseline.linear_1d_block_coalescing_count == expected_coalescing);
        CHECK(candidate.linear_1d_block_coalescing_count == expected_coalescing);
        // Two full blocks followed by one live tail lane; also begin in the
        // middle of the grid to exercise the nonzero block-origin contract.
        for (auto first : {0u, 1u}) {
            for (auto count : {0u, 3u - first}) {
                auto initial = launch_1d(dispatch, block_size);
                initial.grid_size[0u] = 3u;
                initial.grid_size[1u] = initial.grid_size[2u] = 1u;
                initial.block_id[0u] = first;
                initial.thread_index = 3u;
                FallbackPacketLaunchConfig configs[2] = {initial, initial};
                std::array<uint32_t, dispatch + 2u> outputs[2];
                FallbackCompiledKernel *compiled[2] = {&baseline, &candidate};
                for (auto variant = 0u; variant < 2u; variant++) {
                    outputs[variant].fill(sentinel);
                    alignas(16) FallbackHostBufferView argument{outputs[variant].data() + 1u, dispatch * sizeof(uint32_t)};
                    reinterpret_cast<Entry *>(compiled[variant]->block_batch_entry)(&argument, nullptr, &configs[variant], count);
                }
                CHECK(outputs[0] == outputs[1]);
                CHECK(std::memcmp(&configs[0], &configs[1], sizeof(initial)) == 0);
                CHECK(outputs[1].front() == sentinel && outputs[1].back() == sentinel);
                if (count == 0u) {
                    CHECK(std::memcmp(&configs[1], &initial, sizeof(initial)) == 0);
                } else {
                    CHECK(configs[1].block_id[0u] == first + count - 1u);
                    CHECK(configs[1].block_id[1u] == 0u && configs[1].block_id[2u] == 0u);
                    CHECK(configs[1].thread_index == block_size - width);
                }
                for (auto i = 0u; i < dispatch; i++) {
                    auto value = ((i * 11u + 5u) ^ (i * 3u + 7u)) + i * i;
                    auto visited = i >= first * block_size && i < (first + count) * block_size;
                    CHECK(outputs[1][i + 1u] == (visited ? value : sentinel));
                }
            }
        }
    }
    return true;
}

[[nodiscard]] bool run_ast_packet_batch_entry() {
    static constexpr auto width = 8u;
    static constexpr auto count = 22u;
    Kernel1D kernel = [](BufferUInt output) noexcept {
        set_block_size(32u, 1u, 1u);
        auto index = dispatch_id().x;
        output.write(index, index * 7u + 3u);
    };
    auto compiled = compile_fallback_kernel(
        kernel.function()->function(), width,
        "fallback_ast_packet_batch_entry", false, false, 1u, true);
    if (!compiled.succeeded()) {
        for (auto &&diagnostic : compiled.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    CHECK(compiled.entry == nullptr);
    CHECK(compiled.packet_batch_entry != nullptr);
    CHECK(compiled.linear_1d_thread_id_count == 1u);
    CHECK(compiled.linear_1d_packet_tail_narrowing_count == 1u);
    CHECK(compiled.linear_1d_block_coalescing_count == 0u);
    std::array<uint32_t, count> output{};
    output.fill(0xdeadbeefu);
    alignas(16) FallbackHostBufferView argument{
        output.data(), sizeof(output)};
    using PacketBatchEntry = void(
        const void *, void *, FallbackPacketLaunchConfig *, uint32_t);
    auto packet_batch_entry = reinterpret_cast<PacketBatchEntry *>(
        compiled.packet_batch_entry);
    auto config = launch_1d(count, 32u);
    config.thread_index = 3u;
    packet_batch_entry(&argument, nullptr, &config, 4u);
    CHECK(config.thread_index == 3u + 3u * width);
    for (auto index = uint32_t{0u}; index < count; index++) {
        auto expected = index < 3u ? 0xdeadbeefu : index * 7u + 3u;
        CHECK(output[index] == expected);
    }
    {
        ScopedEnvironmentVariable disable_tail_narrowing{
            "LUISA_SIMD_DISABLE_LINEAR_1D_PACKET_TAIL_NARROWING",
            "1"};
        auto oracle = compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_packet_batch_entry_oracle", false, false,
            1u, true);
        CHECK(oracle.succeeded());
        CHECK(oracle.linear_1d_thread_id_count == 1u);
        CHECK(oracle.linear_1d_packet_tail_narrowing_count == 0u);
        CHECK(oracle.packet_batch_entry != nullptr);
        std::array<uint32_t, count> oracle_output{};
        oracle_output.fill(0xdeadbeefu);
        alignas(16) FallbackHostBufferView oracle_argument{
            oracle_output.data(), sizeof(oracle_output)};
        auto oracle_entry = reinterpret_cast<PacketBatchEntry *>(
            oracle.packet_batch_entry);
        auto oracle_config = launch_1d(count, 32u);
        oracle_config.thread_index = 3u;
        oracle_entry(
            &oracle_argument, nullptr, &oracle_config, 4u);
        CHECK(oracle_config.thread_index == 3u + 3u * width);
        CHECK(oracle_output == output);
    }
    {
        // The standalone packet ABI deliberately accepts an arbitrary packet
        // offset. Keep its block decomposition so lanes past the end of a 1D
        // block remain inactive when a packet crosses the boundary.
        auto standalone = compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_packet_entry_arbitrary_offset", false, false,
            1u, false, false);
        CHECK(standalone.succeeded());
        CHECK(standalone.linear_1d_thread_id_count == 0u);
        CHECK(standalone.linear_1d_packet_tail_narrowing_count == 0u);
        CHECK(standalone.entry != nullptr);
        std::array<uint32_t, 64u> standalone_output{};
        standalone_output.fill(0xdeadbeefu);
        alignas(16) FallbackHostBufferView standalone_argument{
            standalone_output.data(), sizeof(standalone_output)};
        using PacketEntry = void(
            const void *, void *, const FallbackPacketLaunchConfig *,
            uint32_t);
        auto standalone_entry = reinterpret_cast<PacketEntry *>(
            standalone.entry);
        auto standalone_config = launch_1d(64u, 32u);
        standalone_config.thread_index = 29u;
        standalone_entry(
            &standalone_argument, nullptr, &standalone_config,
            3u);
        for (auto index = uint32_t{0u}; index < 64u; index++) {
            auto visited = index >= 29u && index < 32u;
            auto expected = visited ? index * 7u + 3u : 0xdeadbeefu;
            CHECK(standalone_output[index] == expected);
        }
    }

    return true;
}

[[nodiscard]] bool run_ast_cooperative_block_codegen() {
    ScopedEnvironmentVariable enable{"LUISA_SIMD_ENABLE_FULL_PACKET_SPECIALIZATION", "1"};
    static constexpr auto width = 8u;
    Kernel1D kernel = [](BufferUInt output) noexcept {
        set_block_size(32u, 1u, 1u);
        Shared<uint> tile{32u};
        tile.write(thread_x(), dispatch_x() + 1u);
        sync_block();
        output.write(dispatch_x(), tile.read(thread_x()));
    };
    auto compiled = compile_fallback_kernel(
        kernel.function()->function(), width,
        "fallback_ast_cooperative_block", false, true, 1u, true);
    if (!compiled.succeeded()) {
        for (auto &&diagnostic : compiled.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    CHECK(compiled.cooperative_block);
    CHECK(compiled.full_packet_specialization_count == 0u);
    CHECK(compiled.entry == nullptr);
    CHECK(compiled.packet_batch_entry != nullptr);
    CHECK(compiled.block_batch_entry == nullptr);
    CHECK(compiled.shared_memory_size == 32u * sizeof(uint32_t));
    CHECK(compiled.block_barrier_count == 1u);
    // Cooperative wrappers issue every static packet in a block. They must
    // keep the packet body's exact dispatch-extent mask rather than claiming
    // the ordinary 1D wrapper has narrowed the final packet.
    CHECK(compiled.linear_1d_packet_tail_narrowing_count == 0u);
    CHECK(!compiled.assembly.empty());
    CHECK(compiled.assembly.find(
              "fallback_ast_cooperative_block.cooperative_block") !=
          std::string::npos);
    CHECK(compiled.assembly.find(
              "fallback_ast_cooperative_block.resume") !=
          std::string::npos);
    CHECK(compiled.assembly.find(
              "fallback_ast_cooperative_block.destroy") !=
          std::string::npos);
    CHECK(compiled.assembly.find("llvm.coro") == std::string::npos);
    CHECK(!compiled.jit->object().empty());
    CHECK(compiled.jit->object().find(
              "cooperative_frame_alloc") == std::string::npos);
    CHECK(compiled.jit->object().find(
              "cooperative_block_begin") == std::string::npos);

    Kernel1D repeated = [](BufferUInt output, UInt outer_count,
                           UInt inner_count) noexcept {
        set_block_size(32u, 1u, 1u);
        Shared<uint> tile{32u};
        UInt outer = 0u;
        $while (outer < outer_count) {
            UInt inner = 0u;
            $while (inner < inner_count) {
                tile.write(thread_x(), dispatch_x() + outer + inner);
                sync_block();
                inner += 1u;
            };
            outer += 1u;
        };
        output.write(dispatch_x(), tile.read(thread_x()));
    };
    auto repeated_compiled = compile_fallback_kernel(
        repeated.function()->function(), width,
        "fallback_ast_repeated_cooperative_block", false, true,
        1u, true);
    if (!repeated_compiled.succeeded()) {
        for (auto &&diagnostic : repeated_compiled.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    CHECK(repeated_compiled.cooperative_block);
    CHECK(repeated_compiled.block_barrier_count == 1u);
    CHECK(repeated_compiled.block_barrier_loop_epoch_count == 2u);
    CHECK(repeated_compiled.packet_batch_entry != nullptr);
    return true;
}

[[nodiscard]] bool run_ast_block_batch_entry() {
    static constexpr auto width = 8u;
    static constexpr auto dispatch_x = 19u;
    static constexpr auto dispatch_y = 7u;
    static constexpr auto dispatch_z = 2u;
    static constexpr auto block_x = 8u;
    static constexpr auto block_y = 4u;
    static constexpr auto grid_x = 3u;
    static constexpr auto grid_y = 2u;
    static constexpr auto grid_z = 2u;
    static constexpr auto first_block = 1u;
    static constexpr auto block_count = 7u;
    static constexpr auto sentinel = 0xdeadbeefu;
    Kernel3D kernel = [](BufferUInt output) noexcept {
        set_block_size(block_x, block_y, 1u);
        auto dispatch = dispatch_id();
        auto block = block_id();
        auto thread = thread_id();
        auto index = (dispatch.z * dispatch_y + dispatch.y) *
                         dispatch_x +
                     dispatch.x;
        auto value = 1u + block.x + block.y * 10u +
                     block.z * 100u + thread.x * 1000u +
                     thread.y * 10000u;
        output.write(index, value);
    };
    auto compiled = compile_fallback_kernel(
        kernel.function()->function(), width,
        "fallback_ast_block_batch_entry", false, false, 1u, true, true);
    if (!compiled.succeeded()) {
        for (auto &&diagnostic : compiled.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    CHECK(compiled.entry == nullptr);
    CHECK(compiled.packet_batch_entry == nullptr);
    CHECK(compiled.block_batch_entry != nullptr);
    CHECK(compiled.unit_dimension_mask_elision_count == 1u);
    CHECK(compiled.linear_1d_block_coalescing_count == 0u);
    std::array<uint32_t, dispatch_x * dispatch_y * dispatch_z> output{};
    output.fill(sentinel);
    alignas(16) FallbackHostBufferView argument{
        output.data(), sizeof(output)};
    using BlockBatchEntry = void(
        const void *, void *, FallbackPacketLaunchConfig *, uint32_t);
    auto block_batch_entry = reinterpret_cast<BlockBatchEntry *>(
        compiled.block_batch_entry);
    FallbackPacketLaunchConfig config{};
    config.block_id[0u] = first_block % grid_x;
    config.block_id[1u] = (first_block / grid_x) % grid_y;
    config.block_id[2u] = first_block / (grid_x * grid_y);
    config.dispatch_size[0u] = dispatch_x;
    config.dispatch_size[1u] = dispatch_y;
    config.dispatch_size[2u] = dispatch_z;
    config.block_size[0u] = block_x;
    config.block_size[1u] = block_y;
    config.block_size[2u] = 1u;
    config.thread_index = 29u;
    config.grid_size[0u] = grid_x;
    config.grid_size[1u] = grid_y;
    config.grid_size[2u] = grid_z;
    auto initial_config = config;
    block_batch_entry(&argument, nullptr, &config, 0u);
    CHECK(std::ranges::all_of(output, [](auto value) {
        return value == sentinel;
    }));
    block_batch_entry(
        &argument, nullptr, &config, block_count);
    for (auto z = 0u; z < dispatch_z; z++) {
        for (auto y = 0u; y < dispatch_y; y++) {
            for (auto x = 0u; x < dispatch_x; x++) {
                auto bx = x / block_x;
                auto by = y / block_y;
                auto bz = z;
                auto linear_block =
                    (bz * grid_y + by) * grid_x + bx;
                auto expected = sentinel;
                if (linear_block >= first_block &&
                    linear_block < first_block + block_count) {
                    expected = 1u + bx + by * 10u + bz * 100u +
                               (x % block_x) * 1000u +
                               (y % block_y) * 10000u;
                }
                auto index = (z * dispatch_y + y) * dispatch_x + x;
                CHECK(output[index] == expected);
            }
        }
    }
    {
        ScopedEnvironmentVariable disable_elision{
            "LUISA_SIMD_DISABLE_UNIT_DIMENSION_MASK_ELISION", "1"};
        auto oracle = compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_block_batch_mask_oracle", false, false,
            1u, true, true);
        CHECK(oracle.succeeded());
        CHECK(oracle.unit_dimension_mask_elision_count == 0u);
        CHECK(oracle.block_batch_entry != nullptr);
        std::array<uint32_t,
                   dispatch_x * dispatch_y * dispatch_z>
            oracle_output{};
        oracle_output.fill(sentinel);
        alignas(16) FallbackHostBufferView oracle_argument{
            oracle_output.data(), sizeof(oracle_output)};
        auto oracle_entry = reinterpret_cast<BlockBatchEntry *>(
            oracle.block_batch_entry);
        auto oracle_config = initial_config;
        oracle_entry(
            &oracle_argument, nullptr, &oracle_config,
            block_count);
        CHECK(oracle_output == output);
    }
    {
        ScopedEnvironmentVariable disable_direct{
            "LUISA_SIMD_DISABLE_COHERENT_DIRECT_CFG", "1"};
        auto scheduled = compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_block_batch_scheduled", false, false,
            1u, true, true);
        CHECK(scheduled.succeeded());
        CHECK(!scheduled.direct_control_flow);
        CHECK(scheduled.entry == nullptr);
        CHECK(scheduled.packet_batch_entry != nullptr);
        CHECK(scheduled.block_batch_entry == nullptr);
    }
    return true;
}

[[nodiscard]] bool run_ast_linear_1d_block_coalescing() {
    static constexpr auto width = 8u;
    static constexpr auto dispatch_size = 93u;
    static constexpr auto block_size = 32u;
    static constexpr auto first_block = 1u;
    static constexpr auto block_count = 2u;
    static constexpr auto sentinel = 0xdeadbeefu;
    Kernel1D kernel = [](BufferUInt output) noexcept {
        set_block_size(block_size, 1u, 1u);
        auto index = dispatch_id().x;
        auto value = index * 11u + 5u;
        value = value ^ (index * 3u + 7u);
        value = value + index * index;
        output.write(index, value);
    };
    auto compile = [&](luisa::string_view name) {
        return compile_fallback_kernel(
            kernel.function()->function(), width, name,
            false, false, 1u, true, true);
    };
    LLVMJIT target_capabilities;
    CHECK(target_capabilities.succeeded());
    auto expected_coalescing =
        target_capabilities.supports_inlined_packet_batch(width) ? 1u : 0u;
    auto candidate = compile("fallback_ast_linear_block_coalescing");
    if (!candidate.succeeded()) {
        for (auto &&diagnostic : candidate.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    CHECK(candidate.entry == nullptr);
    CHECK(candidate.packet_batch_entry == nullptr);
    CHECK(candidate.block_batch_entry != nullptr);
    CHECK(candidate.linear_1d_packet_tail_narrowing_count == 1u);
    CHECK(candidate.linear_1d_block_coalescing_count ==
          expected_coalescing);

    using BlockBatchEntry = void(
        const void *, void *, FallbackPacketLaunchConfig *, uint32_t);
    auto run = [&](FallbackCompiledKernel &compiled,
                   std::array<uint32_t, dispatch_size> &output,
                   FallbackPacketLaunchConfig &config) {
        alignas(16) FallbackHostBufferView argument{
            output.data(), sizeof(output)};
        auto entry = reinterpret_cast<BlockBatchEntry *>(
            compiled.block_batch_entry);
        entry(&argument, nullptr, &config, block_count);
    };
    auto initial_config = launch_1d(dispatch_size, block_size);
    initial_config.block_id[0u] = first_block;
    initial_config.grid_size[0u] =
        (dispatch_size + block_size - 1u) / block_size;
    std::array<uint32_t, dispatch_size> output{};
    output.fill(sentinel);
    auto config = initial_config;
    run(candidate, output, config);
    CHECK(config.block_id[0u] == first_block + block_count - 1u);
    CHECK(config.block_id[1u] == 0u);
    CHECK(config.block_id[2u] == 0u);
    CHECK(config.thread_index == block_size - width);
    for (auto index = uint32_t{0u}; index < dispatch_size; index++) {
        auto value = index * 11u + 5u;
        value = value ^ (index * 3u + 7u);
        value = value + index * index;
        auto expected = index < first_block * block_size ?
                            sentinel :
                            value;
        CHECK(output[index] == expected);
    }
    {
        ScopedEnvironmentVariable disable_coalescing{
            "LUISA_SIMD_DISABLE_LINEAR_1D_BLOCK_COALESCING", "1"};
        auto oracle = compile("fallback_ast_linear_block_coalescing_oracle");
        CHECK(oracle.succeeded());
        CHECK(oracle.block_batch_entry != nullptr);
        CHECK(oracle.linear_1d_block_coalescing_count == 0u);
        std::array<uint32_t, dispatch_size> oracle_output{};
        oracle_output.fill(sentinel);
        auto oracle_config = initial_config;
        run(oracle, oracle_output, oracle_config);
        CHECK(oracle_output == output);
        CHECK(std::memcmp(
                  &oracle_config, &config,
                  sizeof(FallbackPacketLaunchConfig)) == 0);
    }
    {
        static constexpr auto wide_width = 16u;
        auto compile_wide = [&](luisa::string_view name) {
            return compile_fallback_kernel(
                kernel.function()->function(), wide_width, name,
                false, false, 1u, true, true);
        };
        auto wide = compile_wide(
            "fallback_ast_linear_block_coalescing_w16");
        CHECK(wide.succeeded());
        CHECK(wide.block_batch_entry != nullptr);
        CHECK(wide.linear_1d_packet_tail_narrowing_count == 1u);
        auto expected_wide_coalescing =
            target_capabilities.supports_inlined_packet_batch(
                wide_width) ?
                1u :
                0u;
        CHECK(wide.linear_1d_block_coalescing_count ==
              expected_wide_coalescing);
        std::array<uint32_t, dispatch_size> wide_output{};
        wide_output.fill(sentinel);
        auto wide_config = initial_config;
        run(wide, wide_output, wide_config);
        CHECK(wide_output == output);
        CHECK(wide_config.block_id[0u] ==
              first_block + block_count - 1u);
        CHECK(wide_config.thread_index == block_size - wide_width);
        ScopedEnvironmentVariable disable_coalescing{
            "LUISA_SIMD_DISABLE_LINEAR_1D_BLOCK_COALESCING", "1"};
        auto wide_oracle = compile_wide(
            "fallback_ast_linear_block_coalescing_w16_oracle");
        CHECK(wide_oracle.succeeded());
        CHECK(wide_oracle.linear_1d_block_coalescing_count == 0u);
        std::array<uint32_t, dispatch_size> wide_oracle_output{};
        wide_oracle_output.fill(sentinel);
        auto wide_oracle_config = initial_config;
        run(wide_oracle, wide_oracle_output, wide_oracle_config);
        CHECK(wide_oracle_output == wide_output);
        CHECK(std::memcmp(
                  &wide_oracle_config, &wide_config,
                  sizeof(FallbackPacketLaunchConfig)) == 0);
    }
    {
        Kernel1D block_sensitive = [](BufferUInt sensitive_output) noexcept {
            set_block_size(block_size, 1u, 1u);
            auto index = dispatch_id().x;
            auto block = block_id().x;
            auto thread = thread_id().x;
            sensitive_output.write(index, block * block_size + thread);
        };
        auto sensitive = compile_fallback_kernel(
            block_sensitive.function()->function(), width,
            "fallback_ast_linear_block_sensitive", false, false,
            1u, true, true);
        CHECK(sensitive.succeeded());
        CHECK(sensitive.block_batch_entry != nullptr);
        CHECK(sensitive.linear_1d_block_coalescing_count == 0u);
    }
    {
        Kernel2D multidimensional = [](
                                        BufferUInt multidimensional_output) noexcept {
            set_block_size(block_size, 1u, 1u);
            auto coordinate = dispatch_id().xy();
            auto index = coordinate.y * block_size + coordinate.x;
            multidimensional_output.write(index, index + 1u);
        };
        auto compiled = compile_fallback_kernel(
            multidimensional.function()->function(), width,
            "fallback_ast_multidimensional_block_batch", false, false,
            1u, true, true);
        CHECK(compiled.succeeded());
        CHECK(compiled.block_batch_entry != nullptr);
        CHECK(compiled.linear_1d_block_coalescing_count == 0u);
    }
    return true;
}

[[nodiscard]] bool run_ast_aggregate_promotion() {
    static constexpr auto count = 13u;
    Kernel1D kernel = [](BufferFloat4 output) noexcept {
        auto index = dispatch_id().x;
        auto index_f32 = cast<float>(index);
        Var<FallbackAggregatePromotionProbe> state =
            def<FallbackAggregatePromotionProbe>(
                index_f32 + 0.25f, index_f32 * 2.0f + 0.5f,
                1.0f, index + 100u);
        $if ((index & 1u) == 0u) {
            state.x += 10.0f;
            state.tag += 3u;
        }
        $else {
            state.y -= 4.0f;
            state.tag += 5u;
        };
        $for (iteration, 3u) {
            state.z += (cast<float>(iteration) + 0.5f) *
                       (index_f32 + 1.0f);
        };
        output.write(
            index,
            make_float4(state.x, state.y, state.z,
                        cast<float>(state.tag)));
    };

    auto compile = [&](uint32_t width, bool disable,
                       luisa::string_view name) {
        ScopedEnvironmentVariable setting{
            "LUISA_SIMD_DISABLE_AGGREGATE_PROMOTION",
            disable ? "1" : "0"};
        return compile_fallback_kernel(
            kernel.function()->function(), width, name);
    };
    auto execute = [&](const FallbackCompiledKernel &compiled,
                       uint32_t width,
                       std::array<luisa::float4, count> &output) {
        output.fill(luisa::make_float4(-999.0f));
        alignas(16) FallbackHostBufferView argument{
            output.data(), sizeof(output)};
        using Entry = void(
            const void *, void *, const FallbackPacketLaunchConfig *,
            uint32_t);
        auto entry = reinterpret_cast<Entry *>(compiled.entry);
        auto config = launch_1d(count, 16u);
        for (auto first = uint32_t{0u}; first < 16u;
             first += width) {
            config.thread_index = first;
            entry(&argument, nullptr, &config, width);
        }
    };
    for (auto width : {1u, 2u, 4u, 8u, 16u}) {
        auto suffix = "_w" + std::to_string(width);
        auto promoted = compile(
            width, false, "fallback_ast_aggregate_promoted" + suffix);
        auto baseline = compile(
            width, true, "fallback_ast_aggregate_baseline" + suffix);
        CHECK(promoted.succeeded());
        CHECK(baseline.succeeded());
        CHECK(promoted.decomposed_aggregate_alloca_count != 0u);
        CHECK(promoted.inserted_aggregate_leaf_alloca_count >
              promoted.decomposed_aggregate_alloca_count);
        CHECK(baseline.decomposed_aggregate_alloca_count == 0u);
        CHECK(baseline.inserted_aggregate_leaf_alloca_count == 0u);

        std::array<luisa::float4, count> promoted_output{};
        std::array<luisa::float4, count> baseline_output{};
        execute(promoted, width, promoted_output);
        execute(baseline, width, baseline_output);
        for (auto i = uint32_t{0u}; i < count; i++) {
            auto i_f32 = static_cast<float>(i);
            auto even = (i & 1u) == 0u;
            auto expected = luisa::make_float4(
                i_f32 + 0.25f + (even ? 10.0f : 0.0f),
                i_f32 * 2.0f + 0.5f -
                    (even ? 0.0f : 4.0f),
                1.0f + 4.5f * (i_f32 + 1.0f),
                static_cast<float>(
                    i + 100u + (even ? 3u : 5u)));
            CHECK(luisa::all(promoted_output[i] == expected));
            CHECK(luisa::all(baseline_output[i] == expected));
            CHECK(luisa::all(
                promoted_output[i] == baseline_output[i]));
        }
    }
    return true;
}

[[nodiscard]] bool run_ast_single_block_vector_promotion() {
    static constexpr auto count = 13u;
    Kernel1D kernel = [](BufferFloat4 output) noexcept {
        auto index = dispatch_id().x;
        auto x = cast<float>(index);
        Var<float3> scratch = make_float3(
            x + 0.25f, x * 2.0f + 0.5f,
            x * 3.0f + 0.75f);
        scratch.x += 1.0f;
        scratch.y -= scratch.x * 0.25f;
        output.write(
            index,
            make_float4(scratch, cast<float>(index + 1u)));
    };

    auto compile = [&](uint32_t width, bool disable) {
        ScopedEnvironmentVariable setting{
            "LUISA_SIMD_DISABLE_VECTOR_ALLOCA_PROMOTION",
            disable ? "1" : "0"};
        return compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_single_block_vector_promotion", false, true);
    };
    auto execute = [&](const FallbackCompiledKernel &compiled,
                       uint32_t width,
                       std::array<luisa::float4, count + 3u> &output) {
        output.fill(luisa::make_float4(-999.0f));
        alignas(16) FallbackHostBufferView argument{
            output.data(), sizeof(output)};
        using Entry = void(
            const void *, void *, const FallbackPacketLaunchConfig *,
            uint32_t);
        auto *entry = reinterpret_cast<Entry *>(compiled.entry);
        CHECK(entry != nullptr);
        auto config = launch_1d(count, 16u);
        for (auto first = uint32_t{0u}; first < 16u;
             first += width) {
            config.thread_index = first;
            entry(&argument, nullptr, &config, width);
        }
        return true;
    };

    for (auto width : {1u, 2u, 4u, 8u, 16u}) {
        auto candidate = compile(width, false);
        auto oracle = compile(width, true);
        CHECK(candidate.succeeded());
        CHECK(oracle.succeeded());
        if (width >= 4u) {
            CHECK(candidate.decomposed_aggregate_alloca_count >
                  oracle.decomposed_aggregate_alloca_count);
            CHECK(candidate.inserted_aggregate_leaf_alloca_count >
                  oracle.inserted_aggregate_leaf_alloca_count);
        } else {
            CHECK(candidate.decomposed_aggregate_alloca_count ==
                  oracle.decomposed_aggregate_alloca_count);
            CHECK(candidate.inserted_aggregate_leaf_alloca_count ==
                  oracle.inserted_aggregate_leaf_alloca_count);
            CHECK(candidate.assembly == oracle.assembly);
        }

        std::array<luisa::float4, count + 3u> candidate_output{};
        std::array<luisa::float4, count + 3u> oracle_output{};
        CHECK(execute(candidate, width, candidate_output));
        CHECK(execute(oracle, width, oracle_output));
        for (auto index = uint32_t{0u};
             index < candidate_output.size(); index++) {
            CHECK(luisa::all(
                candidate_output[index] == oracle_output[index]));
        }
        for (auto index = uint32_t{0u}; index < count; index++) {
            auto x = static_cast<float>(index);
            auto expected_x = x + 1.25f;
            auto expected = luisa::make_float4(
                expected_x,
                x * 2.0f + 0.5f - expected_x * 0.25f,
                x * 3.0f + 0.75f,
                static_cast<float>(index + 1u));
            CHECK(luisa::all(candidate_output[index] == expected));
        }
        for (auto index = count; index < candidate_output.size();
             index++) {
            CHECK(luisa::all(
                candidate_output[index] ==
                luisa::make_float4(-999.0f)));
        }
    }
    return true;
}

[[nodiscard]] bool run_ast_uniform_loop_buffer_broadcast_width(
    uint32_t width, uint64_t expected_broadcast_count) {
    static constexpr auto count = 13u;
    static constexpr auto input_count = 16u;
    Kernel1D kernel = [](BufferUInt input, BufferUInt output) noexcept {
        auto index = dispatch_id().x;
        $uint sum = 0u;
        $for (other, input_count) {
            $if (other != index) {
                sum += input.read(other);
            };
        };
        output.write(index, sum);
    };
    auto compiled = compile_fallback_kernel(
        kernel.function()->function(), width,
        "fallback_ast_uniform_loop_buffer_broadcast_w" +
            std::to_string(width));
    if (!compiled.succeeded()) {
        for (auto &&diagnostic : compiled.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    CHECK(compiled.uniform_buffer_broadcast_count ==
          expected_broadcast_count);
    if (width == 8u) {
        ScopedEnvironmentVariable disable{
            "LUISA_SIMD_DISABLE_UNIFORM_BUFFER_BROADCAST", "1"};
        auto gathered = compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_uniform_loop_buffer_gather_w8");
        CHECK(gathered.succeeded());
        CHECK(gathered.uniform_buffer_broadcast_count == 0u);
    }

    std::array<uint32_t, input_count> input{};
    std::array<uint32_t, count> output{};
    auto total = uint32_t{0u};
    for (auto i = uint32_t{0u}; i < input_count; i++) {
        input[i] = i + 1u;
        total += input[i];
    }
    output.fill(0xdeadbeefu);
    alignas(16) std::array<FallbackHostBufferView, 2u> arguments{
        FallbackHostBufferView{input.data(), sizeof(input)},
        FallbackHostBufferView{output.data(), sizeof(output)},
    };
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(compiled.entry);
    CHECK(entry != nullptr);
    auto config = launch_1d(count, 16u);
    for (auto first = uint32_t{0u}; first < 16u; first += width) {
        config.thread_index = first;
        entry(arguments.data(), nullptr, &config, width);
    }
    for (auto i = uint32_t{0u}; i < count; i++) {
        CHECK(output[i] == total - input[i]);
    }
    return true;
}

[[nodiscard]] bool run_ast_uniform_loop_buffer_broadcast() {
    return run_ast_uniform_loop_buffer_broadcast_width(1u, 1u) &&
           run_ast_uniform_loop_buffer_broadcast_width(2u, 0u) &&
           run_ast_uniform_loop_buffer_broadcast_width(4u, 1u) &&
           run_ast_uniform_loop_buffer_broadcast_width(8u, 1u) &&
           run_ast_uniform_loop_buffer_broadcast_width(16u, 1u);
}

[[nodiscard]] bool run_ast_coherent_loop_direct_control() {
    static constexpr auto count = 13u;
    static constexpr auto input_count = 16u;
    Kernel1D kernel = [](BufferUInt input, BufferUInt output) noexcept {
        auto index = dispatch_id().x;
        $uint sum = 0u;
        $for (inner, input_count) {
            sum += input.read(inner) * (index + 1u);
        };
        output.write(index, sum);
    };
    for (auto width : {1u, 2u, 4u, 8u, 16u}) {
        auto compiled = compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_coherent_loop_direct_w" +
                std::to_string(width),
            false, width == 8u);
        CHECK(compiled.succeeded());
        CHECK(compiled.direct_control_flow);
        if (width == 8u) {
            CHECK(!compiled.assembly.empty());
            CHECK(compiled.assembly.find(".LJTI") ==
                  std::string::npos);
            CHECK(compiled.assembly.find("jmpq\t*") ==
                  std::string::npos);
        }

        std::array<uint32_t, input_count> input{};
        std::array<uint32_t, count> output{};
        auto total = uint32_t{0u};
        for (auto i = uint32_t{0u}; i < input_count; i++) {
            input[i] = i + 1u;
            total += input[i];
        }
        output.fill(0xdeadbeefu);
        alignas(16) std::array<FallbackHostBufferView, 2u> arguments{
            FallbackHostBufferView{input.data(), sizeof(input)},
            FallbackHostBufferView{output.data(), sizeof(output)},
        };
        using Entry = void(
            const void *, void *, const FallbackPacketLaunchConfig *,
            uint32_t);
        auto entry = reinterpret_cast<Entry *>(compiled.entry);
        auto config = launch_1d(count, 16u);
        for (auto first = uint32_t{0u}; first < 16u;
             first += width) {
            config.thread_index = first;
            entry(arguments.data(), nullptr, &config, width);
        }
        for (auto i = uint32_t{0u}; i < count; i++) {
            CHECK(output[i] == total * (i + 1u));
        }
    }
    {
        ScopedEnvironmentVariable disable{
            "LUISA_SIMD_DISABLE_COHERENT_DIRECT_CFG", "1"};
        auto scheduled = compile_fallback_kernel(
            kernel.function()->function(), 8u,
            "fallback_ast_coherent_loop_scheduled_w8");
        CHECK(scheduled.succeeded());
        CHECK(!scheduled.direct_control_flow);
    }
    {
        Kernel1D cohort_branch = [](BufferUInt output) noexcept {
            auto index = dispatch_id().x;
            auto enabled =
                warp_active_sum(warp_lane_id()) > 20u;
            $if (enabled) {
                output.write(index, index + 7u);
            }
            $else {
                output.write(index, index + 11u);
            };
        };
        auto compiled = compile_fallback_kernel(
            cohort_branch.function()->function(), 8u,
            "fallback_ast_cohort_branch_direct_w8");
        CHECK(compiled.succeeded());
        CHECK(compiled.direct_control_flow);

        std::array<uint32_t, count> output{};
        alignas(16) std::array<FallbackHostBufferView, 1u> arguments{
            FallbackHostBufferView{output.data(), sizeof(output)},
        };
        using Entry = void(
            const void *, void *, const FallbackPacketLaunchConfig *,
            uint32_t);
        auto entry = reinterpret_cast<Entry *>(compiled.entry);
        auto config = launch_1d(count, 16u);
        output.fill(0xdeadbeefu);
        for (auto first = uint32_t{0u}; first < 16u;
             first += 8u) {
            config.thread_index = first;
            entry(arguments.data(), nullptr, &config, 8u);
        }
        for (auto i = uint32_t{0u}; i < count; i++) {
            auto expected_offset = i < 8u ? 7u : 11u;
            CHECK(output[i] == i + expected_offset);
        }
    }
    return true;
}

[[nodiscard]] bool run_ast_select_codegen() {
    static constexpr auto width = 8u;
    static constexpr auto count = 13u;
    Kernel1D kernel = [](BufferUInt output) noexcept {
        auto index = dispatch_id().x;
        auto even = (index & 1u) == 0u;
        output.write(index, ite(even, 17u, 29u));
    };
    auto compiled = compile_fallback_kernel(
        kernel.function()->function(), width, "fallback_ast_select");
    if (!compiled.succeeded()) {
        for (auto &&diagnostic : compiled.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    std::array<uint32_t, count> output{};
    output.fill(0xdeadbeefu);
    alignas(16) FallbackHostBufferView argument{
        output.data(), sizeof(output)};
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(compiled.entry);
    auto config = launch_1d(count, 16u);
    for (auto first = uint32_t{0u}; first < 16u; first += width) {
        config.thread_index = first;
        entry(&argument, nullptr, &config, width);
    }
    for (auto i = uint32_t{0u}; i < count; i++) {
        CHECK(output[i] == (i % 2u == 0u ? 17u : 29u));
    }
    return true;
}

[[nodiscard]] bool run_ast_fast_math_canonicalization() {
    static constexpr auto width = 8u;
    static constexpr auto count = 13u;
    Kernel1D kernel = [](BufferFloat output) noexcept {
        auto index = dispatch_id().x;
        auto exponent = cast<float>(index) * 0.25f - 1.0f;
        output.write(
            index,
            pow(2.0f, exponent) + pow(10.0f, exponent));
    };
    auto precise = compile_fallback_kernel(
        kernel.function()->function(), width,
        "fallback_ast_radix_pow_precise", false);
    CHECK(precise.succeeded());
    CHECK(precise.fast_math_identity_count == 0u);
    CHECK(precise.fast_math_radix_pow_count == 0u);

    auto fast = compile_fallback_kernel(
        kernel.function()->function(), width,
        "fallback_ast_radix_pow_fast", true);
    if (!fast.succeeded()) {
        for (auto &&diagnostic : fast.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    CHECK(fast.fast_math_identity_count == 0u);
    CHECK(fast.fast_math_radix_pow_count == 2u);
    CHECK(fast.argument_buffer_size == sizeof(FallbackHostBufferView));

    std::array<float, count> output{};
    output.fill(-1.0f);
    alignas(16) FallbackHostBufferView argument{
        output.data(), sizeof(output)};
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(fast.entry);
    CHECK(entry != nullptr);
    auto config = launch_1d(count, 16u);
    for (auto first = uint32_t{0u}; first < 16u; first += width) {
        config.thread_index = first;
        entry(&argument, nullptr, &config, width);
    }
    for (auto i = uint32_t{0u}; i < count; i++) {
        auto exponent = static_cast<float>(i) * 0.25f - 1.0f;
        auto expected =
            std::exp2(exponent) + std::pow(10.0f, exponent);
        auto error = std::abs(output[i] - expected);
        CHECK(error <= 2.0e-3f * (1.0f + std::abs(expected)));
    }
    return true;
}

[[nodiscard]] bool run_ast_predicated_diamond() {
    static constexpr auto width = 8u;
    static constexpr auto count = 13u;
    Kernel1D varying_kernel = [](BufferUInt output) noexcept {
        auto index = dispatch_id().x;
        $uint value = 0u;
        $if ((index & 1u) == 0u) {
            value = index * 3u + 1u;
        }
        $else {
            value = index * 5u + 1u;
        };
        output.write(index, value);
    };
    auto varying = compile_fallback_kernel(
        varying_kernel.function()->function(), width,
        "fallback_ast_predicated_diamond");
    if (!varying.succeeded()) {
        for (auto &&diagnostic : varying.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    CHECK(varying.predicated_diamond_count == 1u);
    CHECK(varying.predicated_instruction_count == 4u);
    CHECK(varying.predicated_phi_count == 1u);
    CHECK(varying.factored_select_count == 2u);

    auto scalar = compile_fallback_kernel(
        varying_kernel.function()->function(), 1u,
        "fallback_ast_scalar_diamond");
    CHECK(scalar.succeeded());
    CHECK(scalar.predicated_diamond_count == 0u);
    CHECK(scalar.predicated_instruction_count == 0u);
    CHECK(scalar.predicated_phi_count == 0u);
    CHECK(scalar.factored_select_count == 0u);

    {
        ScopedEnvironmentVariable disable_predication{
            "LUISA_SIMD_DISABLE_PREDICATED_IF", "1"};
        auto scheduled = compile_fallback_kernel(
            varying_kernel.function()->function(), width,
            "fallback_ast_scheduled_diamond");
        CHECK(scheduled.succeeded());
        CHECK(scheduled.predicated_diamond_count == 0u);
        CHECK(scheduled.predicated_instruction_count == 0u);
        CHECK(scheduled.predicated_phi_count == 0u);
        CHECK(scheduled.factored_select_count == 0u);
    }

    std::array<uint32_t, count> output{};
    output.fill(0xdeadbeefu);
    alignas(16) FallbackHostBufferView argument{
        output.data(), sizeof(output)};
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(varying.entry);
    CHECK(entry != nullptr);
    auto config = launch_1d(count, 16u);
    for (auto first = uint32_t{0u}; first < 16u; first += width) {
        config.thread_index = first;
        entry(&argument, nullptr, &config, width);
    }
    for (auto i = uint32_t{0u}; i < count; i++) {
        auto expected = (i & 1u) == 0u ?
                            i * 3u + 1u :
                            i * 5u + 1u;
        CHECK(output[i] == expected);
    }

    Kernel1D total_cast_kernel = [](BufferFloat output) noexcept {
        auto index = dispatch_id().x;
        auto signed_index = cast<int>(index);
        $float value = 0.0f;
        $if ((index & 1u) == 0u) {
            value = cast<float>(signed_index) + 1.0f;
        }
        $else {
            value = cast<float>(-signed_index) + 2.0f;
        };
        output.write(index, value);
    };
    auto total_cast = compile_fallback_kernel(
        total_cast_kernel.function()->function(), width,
        "fallback_ast_predicated_total_cast_diamond");
    CHECK(total_cast.succeeded());
    CHECK(total_cast.predicated_diamond_count == 1u);
    CHECK(total_cast.predicated_phi_count == 1u);
    std::array<float, count> cast_output{};
    cast_output.fill(-1234.0f);
    alignas(16) FallbackHostBufferView cast_argument{
        cast_output.data(), sizeof(cast_output)};
    auto cast_entry = reinterpret_cast<Entry *>(total_cast.entry);
    CHECK(cast_entry != nullptr);
    for (auto first = uint32_t{0u}; first < 16u; first += width) {
        config.thread_index = first;
        cast_entry(&cast_argument, nullptr, &config, width);
    }
    for (auto i = uint32_t{0u}; i < count; i++) {
        auto expected = (i & 1u) == 0u ?
                            static_cast<float>(i) + 1.0f :
                            -static_cast<float>(i) + 2.0f;
        CHECK(cast_output[i] == expected);
    }

    Kernel1D uniform_kernel = [](BufferUInt output,
                                 UInt selector) noexcept {
        auto index = dispatch_id().x;
        $uint value = 0u;
        $if (selector == 0u) {
            value = index * 3u + 1u;
        }
        $else {
            value = index * 5u + 7u;
        };
        output.write(index, value);
    };
    auto uniform = compile_fallback_kernel(
        uniform_kernel.function()->function(), width,
        "fallback_ast_uniform_diamond");
    CHECK(uniform.succeeded());
    CHECK(uniform.predicated_diamond_count == 0u);
    CHECK(uniform.predicated_instruction_count == 0u);
    CHECK(uniform.predicated_phi_count == 0u);
    CHECK(uniform.factored_select_count == 0u);

    xir::Module cohort_module;
    auto *cohort_kernel = cohort_module.create_kernel();
    auto *cohort_entry = cohort_kernel->create_body_block();
    auto *cohort_true = cohort_kernel->create_basic_block();
    auto *cohort_false = cohort_kernel->create_basic_block();
    auto *cohort_merge = cohort_kernel->create_basic_block();
    auto *lane = cohort_module.create_warp_lane_id();
    auto *zero = cohort_module.create_constant_zero(
        Type::of<uint32_t>());
    auto *one = cohort_module.create_constant_one(
        Type::of<uint32_t>());
    xir::XIRBuilder builder;
    builder.set_insertion_point(cohort_entry);
    auto *lane_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_NOT_EQUAL,
        {lane, zero});
    auto *cohort_condition = builder.call(
        Type::of<bool>(),
        xir::ThreadGroupOp::WARP_ACTIVE_ANY,
        {lane_condition});
    builder.cond_br(
        cohort_condition, cohort_true, cohort_false);
    builder.set_insertion_point(cohort_true);
    builder.br(cohort_merge);
    builder.set_insertion_point(cohort_false);
    builder.br(cohort_merge);
    builder.set_insertion_point(cohort_merge);
    static_cast<void>(builder.phi(
        Type::of<uint32_t>(),
        {{one, cohort_true}, {zero, cohort_false}}));
    builder.return_void();
    schedule::WarpUniformityAnalysis cohort_uniformity;
    cohort_uniformity.analyze(cohort_kernel);
    CHECK(cohort_uniformity.classify(cohort_condition) ==
          schedule::ValueClass::cohort_uniform);
    auto cohort =
        schedule::predicate_small_varying_diamonds(cohort_kernel);
    CHECK(!cohort.changed());
    CHECK(cohort_entry->terminator()->isa<xir::ConditionalBranchInst>());
    return true;
}

[[nodiscard]] bool run_ast_predicated_select_ladder() {
    static constexpr auto count = 13u;
    Kernel1D kernel = [](BufferUInt output) noexcept {
        auto index = dispatch_id().x;
        auto selector = index & 7u;
        $uint value = 71u;
        $if (selector == 1u) {
            value = 11u;
        }
        $elif (selector == 2u) {
            value = 22u;
        }
        $elif (selector == 3u) {
            value = 33u;
        }
        $elif (selector == 4u) {
            value = 44u;
        }
        $elif (selector == 5u) {
            value = 55u;
        };
        output.write(index, value);
    };
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    constexpr std::array widths{2u, 4u, 8u, 16u};
    for (auto width : widths) {
        auto compiled = compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_predicated_select_ladder");
        if (!compiled.succeeded()) {
            for (auto &&diagnostic : compiled.diagnostics) {
                std::cerr << diagnostic << '\n';
            }
            return false;
        }
        auto refinement_enabled = width == 4u || width == 8u;
        CHECK((compiled.predicated_forwarding_block_count != 0u) ==
              refinement_enabled);
        CHECK((compiled.predicated_forwarded_phi_count != 0u) ==
              refinement_enabled);

        std::array<uint32_t, count> output{};
        output.fill(0xdeadbeefu);
        alignas(16) FallbackHostBufferView argument{
            output.data(), sizeof(output)};
        auto *entry = reinterpret_cast<Entry *>(compiled.entry);
        CHECK(entry != nullptr);
        auto config = launch_1d(count, 16u);
        for (auto first = uint32_t{0u}; first < 16u;
             first += width) {
            config.thread_index = first;
            entry(&argument, nullptr, &config, width);
        }
        for (auto index = uint32_t{0u}; index < count; index++) {
            auto expected = 71u;
            switch (index & 7u) {
                case 1u: expected = 11u; break;
                case 2u: expected = 22u; break;
                case 3u: expected = 33u; break;
                case 4u: expected = 44u; break;
                case 5u: expected = 55u; break;
                default: break;
            }
            CHECK(output[index] == expected);
        }

        if (refinement_enabled) {
            ScopedEnvironmentVariable disable_refinement{
                "LUISA_SIMD_DISABLE_PREDICATED_IF_REFINEMENT", "1"};
            auto oracle = compile_fallback_kernel(
                kernel.function()->function(), width,
                "fallback_ast_scheduled_select_ladder");
            CHECK(oracle.succeeded());
            CHECK(oracle.predicated_forwarding_block_count == 0u);
            CHECK(oracle.predicated_forwarded_phi_count == 0u);
            std::array<uint32_t, count> oracle_output{};
            oracle_output.fill(0xdeadbeefu);
            alignas(16) FallbackHostBufferView oracle_argument{
                oracle_output.data(), sizeof(oracle_output)};
            auto *oracle_entry =
                reinterpret_cast<Entry *>(oracle.entry);
            CHECK(oracle_entry != nullptr);
            for (auto first = uint32_t{0u}; first < 16u;
                 first += width) {
                config.thread_index = first;
                oracle_entry(
                    &oracle_argument, nullptr, &config, width);
            }
            CHECK(output == oracle_output);
        }
    }
    return true;
}

[[nodiscard]] bool run_ast_deep_predicated_select_ladder() {
    static constexpr auto count = 13u;
    Kernel1D kernel = [](BufferFloat4 output) noexcept {
        auto index = dispatch_id().x;
        auto selector = index & 7u;
        Var<float3> value = make_float3(71.0f, 72.0f, 73.0f);
        $if (selector == 1u) {
            value = make_float3(11.0f, 12.0f, 13.0f);
        }
        $elif (selector == 2u) {
            value = make_float3(21.0f, 22.0f, 23.0f);
        }
        $elif (selector == 3u) {
            value = make_float3(31.0f, 32.0f, 33.0f);
        }
        $elif (selector == 4u) {
            value = make_float3(41.0f, 42.0f, 43.0f);
        }
        $elif (selector == 5u) {
            value = make_float3(51.0f, 52.0f, 53.0f);
        };
        output.write(index, make_float4(value, 1.0f));
    };
    auto compile = [&](uint32_t width, bool disable_deep,
                       bool disable_wide) {
        ScopedEnvironmentVariable deep_setting{
            "LUISA_SIMD_DISABLE_DEEP_PREDICATED_IF_REFINEMENT",
            disable_deep ? "1" : "0"};
        ScopedEnvironmentVariable wide_setting{
            "LUISA_SIMD_DISABLE_WIDE_PREDICATED_IF_REFINEMENT",
            disable_wide ? "1" : "0"};
        return compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_deep_select_ladder", false, true);
    };
    auto execute = [&](const FallbackCompiledKernel &compiled,
                       uint32_t width,
                       std::array<luisa::float4, count> &output) {
        output.fill(luisa::make_float4(-999.0f));
        alignas(16) FallbackHostBufferView argument{
            output.data(), sizeof(output)};
        using Entry = void(
            const void *, void *, const FallbackPacketLaunchConfig *,
            uint32_t);
        auto *entry = reinterpret_cast<Entry *>(compiled.entry);
        CHECK(entry != nullptr);
        auto config = launch_1d(count, 16u);
        for (auto first = uint32_t{0u}; first < 16u;
             first += width) {
            config.thread_index = first;
            entry(&argument, nullptr, &config, width);
        }
        return true;
    };

    for (auto width : {2u, 4u, 8u, 16u}) {
        auto candidate = compile(width, false, true);
        auto oracle = compile(width, true, true);
        CHECK(candidate.succeeded());
        CHECK(oracle.succeeded());
        if (width == 8u) {
            CHECK(candidate.predicated_diamond_count ==
                  oracle.predicated_diamond_count + 1u);
            CHECK(candidate.predicated_refinement_round_count ==
                  oracle.predicated_refinement_round_count + 1u);
            CHECK(candidate.predicated_forwarded_phi_count ==
                  oracle.predicated_forwarded_phi_count + 1u);
            CHECK(candidate.predicated_forwarding_block_count ==
                  oracle.predicated_forwarding_block_count + 1u);
            CHECK(candidate.schedule_block_count <
                  oracle.schedule_block_count);
            CHECK(candidate.convergence_point_count <
                  oracle.convergence_point_count);
            CHECK(candidate.state_slot_count < oracle.state_slot_count);
            if (candidate.target_triple.starts_with("x86_64")) {
                CHECK(candidate.assembly.size() < oracle.assembly.size());
            }
        } else {
            CHECK(candidate.predicated_diamond_count ==
                  oracle.predicated_diamond_count);
            CHECK(candidate.predicated_refinement_round_count ==
                  oracle.predicated_refinement_round_count);
            CHECK(candidate.predicated_forwarded_phi_count ==
                  oracle.predicated_forwarded_phi_count);
            CHECK(candidate.predicated_forwarding_block_count ==
                  oracle.predicated_forwarding_block_count);
            CHECK(candidate.schedule_block_count ==
                  oracle.schedule_block_count);
            CHECK(candidate.convergence_point_count ==
                  oracle.convergence_point_count);
            CHECK(candidate.state_slot_count == oracle.state_slot_count);
            CHECK(candidate.assembly == oracle.assembly);
        }

        std::array<luisa::float4, count> output{};
        std::array<luisa::float4, count> oracle_output{};
        CHECK(execute(candidate, width, output));
        CHECK(execute(oracle, width, oracle_output));
        CHECK(std::memcmp(
                  output.data(), oracle_output.data(),
                  sizeof(output)) == 0);
        auto wide_candidate = compile(width, false, false);
        CHECK(wide_candidate.succeeded());
        if (width == 8u) {
            CHECK(wide_candidate.predicated_wide_select_ladder_diamond_count ==
                  1u);
            CHECK(wide_candidate.predicated_diamond_count ==
                  candidate.predicated_diamond_count + 1u);
            CHECK(wide_candidate.predicated_instruction_count ==
                  candidate.predicated_instruction_count + 6u);
            CHECK(wide_candidate.predicated_phi_count ==
                  candidate.predicated_phi_count + 1u);
            CHECK(wide_candidate.predicated_refinement_round_count ==
                  candidate.predicated_refinement_round_count + 1u);
            CHECK(wide_candidate.predicated_forwarded_phi_count ==
                  candidate.predicated_forwarded_phi_count + 1u);
            CHECK(wide_candidate.predicated_forwarding_block_count ==
                  candidate.predicated_forwarding_block_count + 1u);
            CHECK(wide_candidate.schedule_block_count <
                  candidate.schedule_block_count);
            CHECK(wide_candidate.convergence_point_count <
                  candidate.convergence_point_count);
            CHECK(wide_candidate.state_slot_count <
                  candidate.state_slot_count);
            if (wide_candidate.target_triple.starts_with("x86_64")) {
                CHECK(wide_candidate.assembly.size() <
                      candidate.assembly.size());
            }
        } else {
            CHECK(wide_candidate.predicated_wide_select_ladder_diamond_count ==
                  0u);
            CHECK(wide_candidate.predicated_diamond_count ==
                  candidate.predicated_diamond_count);
            CHECK(wide_candidate.predicated_instruction_count ==
                  candidate.predicated_instruction_count);
            CHECK(wide_candidate.predicated_phi_count ==
                  candidate.predicated_phi_count);
            CHECK(wide_candidate.predicated_refinement_round_count ==
                  candidate.predicated_refinement_round_count);
            CHECK(wide_candidate.predicated_forwarded_phi_count ==
                  candidate.predicated_forwarded_phi_count);
            CHECK(wide_candidate.predicated_forwarding_block_count ==
                  candidate.predicated_forwarding_block_count);
            CHECK(wide_candidate.schedule_block_count ==
                  candidate.schedule_block_count);
            CHECK(wide_candidate.convergence_point_count ==
                  candidate.convergence_point_count);
            CHECK(wide_candidate.state_slot_count ==
                  candidate.state_slot_count);
            CHECK(wide_candidate.assembly == candidate.assembly);
        }
        std::array<luisa::float4, count> wide_output{};
        CHECK(execute(wide_candidate, width, wide_output));
        CHECK(std::memcmp(
                  output.data(), wide_output.data(),
                  sizeof(output)) == 0);
        for (auto index = uint32_t{0u}; index < count; index++) {
            auto base = 71.0f;
            switch (index & 7u) {
                case 1u: base = 11.0f; break;
                case 2u: base = 21.0f; break;
                case 3u: base = 31.0f; break;
                case 4u: base = 41.0f; break;
                case 5u: base = 51.0f; break;
                default: break;
            }
            CHECK(output[index].x == base);
            CHECK(output[index].y == base + 1.0f);
            CHECK(output[index].z == base + 2.0f);
            CHECK(output[index].w == 1.0f);
        }
    }
    return true;
}

[[nodiscard]] bool run_ast_widened_predicated_update() {
    static constexpr auto count = 13u;
    Kernel1D kernel = [](BufferFloat4 output,
                         BufferUInt material_output) noexcept {
        auto index = dispatch_id().x;
        auto discriminant = cast<float>(index) - 4.0f;
        Float hit = 1000.0f;
        Float3 normal = make_float3(0.0f);
        UInt material = 0xffffffffu;
        $if (discriminant > 0.0f) {
            auto root = sqrt(discriminant);
            $if (root < 2.0f) {
                auto scaled = make_float3(root) *
                              make_float3(2.0f, 3.0f, 4.0f);
                auto shifted = scaled -
                               make_float3(0.5f, 0.25f, 0.125f);
                auto denominator = 2.0f - root;
                normal = shifted / make_float3(denominator);
                hit = root;
                material = 7u;
            };
        };
        output.write(index, make_float4(normal, hit));
        material_output.write(index, material);
    };
    auto compile = [&](uint32_t width, bool disable) {
        ScopedEnvironmentVariable setting{
            "LUISA_SIMD_DISABLE_WIDENED_PREDICATED_UPDATE",
            disable ? "1" : "0"};
        return compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_widened_update",
            false, true);
    };
    auto execute = [&](const FallbackCompiledKernel &compiled,
                       uint32_t width,
                       std::array<luisa::float4, count> &output,
                       std::array<uint32_t, count> &materials) {
        output.fill(luisa::make_float4(-999.0f));
        materials.fill(0xdeadbeefu);
        std::array<FallbackHostBufferView, 2u> arguments{
            FallbackHostBufferView{output.data(), sizeof(output)},
            FallbackHostBufferView{materials.data(), sizeof(materials)}};
        using Entry = void(
            const void *, void *, const FallbackPacketLaunchConfig *,
            uint32_t);
        auto *entry = reinterpret_cast<Entry *>(compiled.entry);
        CHECK(entry != nullptr);
        auto config = launch_1d(count, 16u);
        for (auto first = uint32_t{0u}; first < 16u;
             first += width) {
            config.thread_index = first;
            entry(arguments.data(), nullptr, &config, width);
        }
        return true;
    };

    for (auto width : {1u, 2u, 4u, 8u, 16u}) {
        auto candidate = compile(width, false);
        auto oracle = compile(width, true);
        CHECK(candidate.succeeded());
        CHECK(oracle.succeeded());
        if (width == 1u) {
            CHECK(candidate.predicated_widened_update_diamond_count ==
                  0u);
            CHECK(oracle.predicated_widened_update_diamond_count == 0u);
            CHECK(candidate.predicated_diamond_count ==
                  oracle.predicated_diamond_count);
            CHECK(candidate.schedule_block_count ==
                  oracle.schedule_block_count);
            CHECK(candidate.convergence_point_count ==
                  oracle.convergence_point_count);
            CHECK(candidate.state_slot_count == oracle.state_slot_count);
            CHECK(candidate.assembly == oracle.assembly);
        } else {
            CHECK(candidate.predicated_widened_update_diamond_count ==
                  1u);
            CHECK(oracle.predicated_widened_update_diamond_count == 0u);
            CHECK(candidate.predicated_diamond_count ==
                  oracle.predicated_diamond_count + 1u);
            CHECK(candidate.schedule_block_count + 2u ==
                  oracle.schedule_block_count);
            CHECK(candidate.convergence_point_count + 1u ==
                  oracle.convergence_point_count);
            CHECK(candidate.state_slot_count < oracle.state_slot_count);
            if (candidate.target_triple.starts_with("x86_64")) {
                CHECK(candidate.assembly.size() < oracle.assembly.size());
            }
        }

        std::array<luisa::float4, count> output{};
        std::array<luisa::float4, count> oracle_output{};
        std::array<uint32_t, count> materials{};
        std::array<uint32_t, count> oracle_materials{};
        CHECK(execute(candidate, width, output, materials));
        CHECK(execute(
            oracle, width, oracle_output, oracle_materials));
        CHECK(std::memcmp(
                  output.data(), oracle_output.data(),
                  sizeof(output)) == 0);
        CHECK(materials == oracle_materials);
        for (auto index = uint32_t{0u}; index < count; index++) {
            auto updated = index > 4u && index < 8u;
            CHECK(materials[index] ==
                  (updated ? 7u : 0xffffffffu));
            CHECK(std::isfinite(output[index].x));
            CHECK(std::isfinite(output[index].y));
            CHECK(std::isfinite(output[index].z));
            if (updated) {
                CHECK(std::abs(
                          output[index].w -
                          std::sqrt(static_cast<float>(index) - 4.0f)) <
                      1.0e-6f);
            } else {
                CHECK(luisa::all(
                    output[index] == luisa::make_float4(
                                         0.0f, 0.0f, 0.0f,
                                         1000.0f)));
            }
        }
    }
    return true;
}

[[nodiscard]] bool run_predicated_select_forwarding_metadata() {
    xir::Module module;
    auto *kernel = module.create_kernel();
    auto *entry = kernel->create_body_block();
    auto *outer_true = kernel->create_basic_block();
    auto *outer_false = kernel->create_basic_block();
    auto *inner_true = kernel->create_basic_block();
    auto *inner_false = kernel->create_basic_block();
    auto *inner_merge = kernel->create_basic_block();
    auto *outer_merge = kernel->create_basic_block();
    auto *lane = module.create_warp_lane_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    auto two_value = uint32_t{2u};
    auto three_value = uint32_t{3u};
    auto *two = module.create_constant(
        Type::of<uint32_t>(), &two_value);
    auto *three = module.create_constant(
        Type::of<uint32_t>(), &three_value);
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *outer_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
        {lane, zero});
    builder.cond_br(
        outer_condition, outer_true, outer_false);
    builder.set_insertion_point(outer_true);
    builder.br(outer_merge);
    builder.set_insertion_point(outer_false);
    auto *inner_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
        {lane, one});
    builder.cond_br(
        inner_condition, inner_true, inner_false);
    builder.set_insertion_point(inner_true);
    builder.br(inner_merge);
    builder.set_insertion_point(inner_false);
    builder.br(inner_merge);
    builder.set_insertion_point(inner_merge);
    auto *inner_phi = builder.phi(
        Type::of<uint32_t>(),
        {{two, inner_true}, {three, inner_false}});
    inner_phi->add_comment(
        "select forwarding must preserve this owner");
    builder.br(outer_merge);
    builder.set_insertion_point(outer_merge);
    static_cast<void>(builder.phi(
        Type::of<uint32_t>(),
        {{one, outer_true}, {inner_phi, inner_merge}}));
    builder.return_void();
    CHECK(xir::xir_verify_module(&module).succeeded());

    auto predication =
        schedule::predicate_small_varying_diamonds(kernel);
    CHECK(predication.if_conversion.converted_diamond_count == 1u);
    CHECK(predication.refinement_round_count == 0u);
    CHECK(predication.forwarded_phi_count == 0u);
    CHECK(predication.removed_forwarding_block_count == 0u);
    CHECK(entry->terminator()->isa<xir::ConditionalBranchInst>());
    CHECK(inner_phi->is_linked());
    CHECK(!inner_phi->metadata_list().empty());
    CHECK(xir::xir_verify_module(&module).succeeded());
    return true;
}

[[nodiscard]] bool run_buffer_read_latency_hiding_metadata() {
    xir::Module module;
    auto *kernel = module.create_kernel();
    auto *buffer_type = Type::buffer(Type::of<uint32_t>());
    auto *input = kernel->create_resource_argument(buffer_type);
    auto *output = kernel->create_resource_argument(buffer_type);
    auto *entry = kernel->create_body_block();
    auto *header = kernel->create_basic_block();
    auto *load = kernel->create_basic_block();
    auto *hit = kernel->create_basic_block();
    auto *bridge = kernel->create_basic_block();
    auto *step = kernel->create_basic_block();
    auto *step_true = kernel->create_basic_block();
    auto *step_false = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    auto *exit = kernel->create_basic_block();
    auto *lane = module.create_warp_lane_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    auto make_u32 = [&](uint32_t value) noexcept {
        return module.create_constant(Type::of<uint32_t>(), &value);
    };
    auto *two = make_u32(2u);
    auto *four = make_u32(4u);

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    builder.br(header);

    builder.set_insertion_point(header);
    auto *iteration = builder.phi(Type::of<uint32_t>());
    auto *state = builder.phi(Type::of<uint32_t>());
    auto *keep_going = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {iteration, four});
    builder.cond_br(keep_going, load, exit);

    builder.set_insertion_point(load);
    auto *read = builder.call(
        Type::of<uint32_t>(), xir::ResourceReadOp::BUFFER_READ,
        {input, lane});
    auto *is_hit = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_GREATER,
        {read, zero});
    builder.cond_br(is_hit, hit, bridge);

    builder.set_insertion_point(hit);
    builder.br(exit);

    builder.set_insertion_point(bridge);
    builder.br(step);

    builder.set_insertion_point(step);
    auto *step_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {lane, one});
    auto *annotated_step =
        builder.cond_br(step_condition, step_true, step_false);
    annotated_step->add_comment(
        "latency hiding must retain the folded step provenance");

    builder.set_insertion_point(step_true);
    auto *true_value = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {state, one});
    auto *unsafe_division = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_DIV,
        {state, one});
    builder.br(merge);

    builder.set_insertion_point(step_false);
    auto *false_value = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {state, two});
    auto *annotated_exit = builder.br(merge);
    annotated_exit->add_comment(
        "latency hiding must retain this arm provenance");

    builder.set_insertion_point(merge);
    auto *next_state = builder.phi(
        Type::of<uint32_t>(),
        {{true_value, step_true}, {false_value, step_false}});
    auto *next_iteration = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {iteration, one});
    builder.br(header);

    builder.set_insertion_point(exit);
    auto *result = builder.phi(
        Type::of<uint32_t>(),
        {{state, header}, {read, hit}});
    builder.call(
        xir::ResourceWriteOp::BUFFER_WRITE,
        {output, lane, result});
    builder.return_void();
    iteration->add_incoming(zero, entry);
    iteration->add_incoming(next_iteration, merge);
    state->add_incoming(zero, entry);
    state->add_incoming(next_state, merge);
    CHECK(xir::xir_verify_module(&module).succeeded());
    auto rejected =
        schedule::hide_innermost_buffer_read_latency(kernel);
    CHECK(!rejected.changed());
    CHECK(unsafe_division->is_linked());
    CHECK(xir::xir_verify_module(&module).succeeded());
    {
        [[maybe_unused]] auto removed_unsafe_division =
            unsafe_division->remove_self();
    }
    CHECK(xir::xir_verify_module(&module).succeeded());
    auto block_count_before =
        kernel->definition()->basic_blocks().count_size();

    auto info = schedule::hide_innermost_buffer_read_latency(kernel);
    CHECK(info.hidden_diamond_count == 1u);
    CHECK(info.moved_instruction_count == 4u);
    CHECK(info.generated_select_count == 1u);
    CHECK(kernel->definition()->basic_blocks().count_size() + 4u ==
          block_count_before);
    CHECK(step_condition->parent_block() == load);
    CHECK(step_condition->find_metadata(
              xir::DerivedMetadataTag::COMMENT) != nullptr);
    CHECK(true_value->parent_block() == load);
    CHECK(false_value->parent_block() == load);
    CHECK(false_value->find_metadata(
              xir::DerivedMetadataTag::COMMENT) != nullptr);
    auto moved_before_read = size_t{0u};
    for (auto *instruction : load->instructions()) {
        if (instruction == read) { break; }
        moved_before_read +=
            instruction == step_condition ||
            instruction == true_value ||
            instruction == false_value ||
            (instruction->isa<xir::ArithmeticInst>() &&
             static_cast<xir::ArithmeticInst *>(instruction)->op() ==
                 xir::ArithmeticOp::SELECT);
    }
    CHECK(moved_before_read == 4u);
    CHECK(xir::xir_verify_module(&module).succeeded());
    return true;
}

[[nodiscard]] bool run_ast_buffer_read_latency_hiding() {
    static constexpr auto count = uint32_t{13u};
    static constexpr auto max_steps = uint32_t{8u};
    Kernel1D kernel = [](BufferUInt input,
                         BufferUInt output) noexcept {
        auto index = dispatch_id().x;
        Float vx = cast<float>(index & 3u);
        Float vy = cast<float>((index + 1u) & 3u);
        Float vz = cast<float>((index + 2u) & 3u);
        Float next_tx = cast<float>((index * 3u) % 7u) + 0.25f;
        Float next_ty = cast<float>((index * 5u + 1u) % 7u) + 0.5f;
        Float next_tz = cast<float>((index * 7u + 2u) % 9u) + 0.75f;
        Int step_x = cast<int>((index & 1u) + 1u);
        Int step_y = cast<int>(((index >> 1u) & 1u) + 1u);
        Int step_z = cast<int>(((index >> 2u) & 1u) + 1u);
        UInt hit = 0u;
        $for (iteration, max_steps) {
            auto sample = input.read(index * max_steps + iteration);
            $if (sample > 0u) {
                hit = sample;
                $break;
            };
            $if (next_tx < next_ty & next_tx < next_tz) {
                vx = vx + cast<float>(step_x);
                next_tx = next_tx + 1.25f;
            }
            $else {
                $if (next_ty < next_tz) {
                    vy = vy + cast<float>(step_y);
                    next_ty = next_ty + 1.5f;
                }
                $else {
                    vz = vz + cast<float>(step_z);
                    next_tz = next_tz + 1.75f;
                };
            };
        };
        auto checksum = cast<uint>(
            (vx + vy + vz + next_tx + next_ty + next_tz) *
            16.0f);
        output.write(index, hit ^ checksum);
    };

    std::array<uint32_t, count * max_steps> input{};
    for (auto index = uint32_t{0u}; index < count; index++) {
        if (index % 3u != 0u) {
            input[index * max_steps +
                  ((index * 5u + 1u) % max_steps)] =
                0x100u + index;
        }
    }
    auto expected_value = [&](uint32_t index) noexcept {
        auto vx = static_cast<float>(index & 3u);
        auto vy = static_cast<float>((index + 1u) & 3u);
        auto vz = static_cast<float>((index + 2u) & 3u);
        auto next_tx =
            static_cast<float>((index * 3u) % 7u) + 0.25f;
        auto next_ty =
            static_cast<float>((index * 5u + 1u) % 7u) + 0.5f;
        auto next_tz =
            static_cast<float>((index * 7u + 2u) % 9u) + 0.75f;
        auto step_x = static_cast<int>((index & 1u) + 1u);
        auto step_y = static_cast<int>(((index >> 1u) & 1u) + 1u);
        auto step_z = static_cast<int>(((index >> 2u) & 1u) + 1u);
        auto hit = uint32_t{0u};
        for (auto iteration = uint32_t{0u};
             iteration < max_steps; iteration++) {
            auto sample = input[index * max_steps + iteration];
            if (sample > 0u) {
                hit = sample;
                break;
            }
            if (next_tx < next_ty && next_tx < next_tz) {
                vx += static_cast<float>(step_x);
                next_tx += 1.25f;
            } else if (next_ty < next_tz) {
                vy += static_cast<float>(step_y);
                next_ty += 1.5f;
            } else {
                vz += static_cast<float>(step_z);
                next_tz += 1.75f;
            }
        }
        auto checksum = static_cast<uint32_t>(
            (vx + vy + vz + next_tx + next_ty + next_tz) *
            16.0f);
        return hit ^ checksum;
    };

    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    FallbackCompiledKernel candidate_w8;
    FallbackCompiledKernel oracle_w8;
    for (auto width : {2u, 4u, 8u, 16u}) {
        auto candidate = compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_buffer_read_latency_hiding", false,
            width == 8u);
        FallbackCompiledKernel oracle;
        {
            ScopedEnvironmentVariable disable{
                "LUISA_SIMD_DISABLE_BUFFER_READ_LATENCY_HIDING", "1"};
            oracle = compile_fallback_kernel(
                kernel.function()->function(), width,
                "fallback_ast_buffer_read_latency_hiding", false,
                width == 8u);
        }
        CHECK(candidate.succeeded());
        CHECK(oracle.succeeded());
        if (width == 4u || width == 8u) {
            CHECK(candidate.buffer_read_latency_hidden_diamond_count ==
                  1u);
            CHECK(candidate.buffer_read_latency_moved_instruction_count ==
                  23u);
            CHECK(candidate.buffer_read_latency_generated_select_count ==
                  6u);
            CHECK(oracle.buffer_read_latency_hidden_diamond_count == 0u);
            CHECK(candidate.schedule_block_count + 4u ==
                  oracle.schedule_block_count);
            CHECK(candidate.convergence_point_count + 1u ==
                  oracle.convergence_point_count);
        } else {
            CHECK(candidate.buffer_read_latency_hidden_diamond_count ==
                  0u);
            CHECK(oracle.buffer_read_latency_hidden_diamond_count == 0u);
            CHECK(candidate.schedule_block_count ==
                  oracle.schedule_block_count);
            CHECK(candidate.convergence_point_count ==
                  oracle.convergence_point_count);
        }

        std::array<uint32_t, count + 3u> candidate_output{};
        std::array<uint32_t, count + 3u> oracle_output{};
        candidate_output.fill(0xdeadbeefu);
        oracle_output.fill(0xdeadbeefu);
        std::array<FallbackHostBufferView, 2u> candidate_arguments{
            FallbackHostBufferView{input.data(), sizeof(input)},
            FallbackHostBufferView{
                candidate_output.data(), sizeof(candidate_output)}};
        std::array<FallbackHostBufferView, 2u> oracle_arguments{
            FallbackHostBufferView{input.data(), sizeof(input)},
            FallbackHostBufferView{
                oracle_output.data(), sizeof(oracle_output)}};
        auto *candidate_entry =
            reinterpret_cast<Entry *>(candidate.entry);
        auto *oracle_entry = reinterpret_cast<Entry *>(oracle.entry);
        CHECK(candidate_entry != nullptr);
        CHECK(oracle_entry != nullptr);
        auto config = launch_1d(count, 16u);
        for (auto first = uint32_t{0u}; first < 16u;
             first += width) {
            config.thread_index = first;
            candidate_entry(
                candidate_arguments.data(), nullptr, &config, width);
            oracle_entry(
                oracle_arguments.data(), nullptr, &config, width);
        }
        CHECK(candidate_output == oracle_output);
        for (auto index = uint32_t{0u}; index < count; index++) {
            CHECK(candidate_output[index] == expected_value(index));
        }
        for (auto index = count; index < candidate_output.size(); index++) {
            CHECK(candidate_output[index] == 0xdeadbeefu);
        }
        std::cout << "[pass] buffer-read latency hiding W" << width
                  << " candidate/oracle, scalar reference and tail canaries\n";
        if (width == 8u) {
            candidate_w8 = std::move(candidate);
            oracle_w8 = std::move(oracle);
        }
    }

    // The pass statistics and metadata test check the latency-hiding rewrite.
    // Require portable masked-vector reads as well, but leave native opcode
    // selection to LLVM's host-specific legality and cost model: x86_64 alone
    // does not guarantee a gather instruction. Audit codegen only after every
    // width has completed the numerical and inactive-lane checks above.
    CHECK(candidate_w8.llvm_ir.find("call <8 x i32> @llvm.masked.gather") !=
          std::string::npos);
    CHECK(oracle_w8.llvm_ir.find("call <8 x i32> @llvm.masked.gather") !=
          std::string::npos);
    auto host = ::llvm::orc::JITTargetMachineBuilder::detectHost();
    if (!host) {
        std::cerr << ::llvm::toString(host.takeError()) << '\n';
        return false;
    }
    std::cout << "[codegen] buffer-read latency hiding W8: LLVM="
              << LLVM_VERSION_STRING << ", target=" << candidate_w8.target_triple
              << ", cpu=" << host->getCPU()
              << ", features=" << host->getFeatures().getString() << '\n'
              << "[codegen] assembly gather token: candidate="
              << (candidate_w8.assembly.find("gather") != std::string::npos)
              << ", oracle="
              << (oracle_w8.assembly.find("gather") != std::string::npos) << '\n';
    // CTest retains this evidence even on success; opcode choice is an audit,
    // not a substitute for a throughput measurement or the checks above.
    std::cout << "[codegen] latency-hiding candidate assembly:\n"
              << candidate_w8.assembly
              << "[codegen] latency-hiding oracle assembly:\n"
              << oracle_w8.assembly;
    return true;
}

[[nodiscard]] bool run_predicated_select_forwarding_provenance() {
    xir::Module module;
    auto *kernel = module.create_kernel();
    auto *entry = kernel->create_body_block();
    auto *outer_true = kernel->create_basic_block();
    auto *outer_false = kernel->create_basic_block();
    auto *inner_true = kernel->create_basic_block();
    auto *inner_false = kernel->create_basic_block();
    auto *inner_merge = kernel->create_basic_block();
    auto *outer_merge = kernel->create_basic_block();
    auto *preexisting_select_block = kernel->create_basic_block();
    auto *preexisting_forwarder = kernel->create_basic_block();
    auto *exit = kernel->create_basic_block();
    auto *lane = module.create_warp_lane_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    auto two_value = uint32_t{2u};
    auto three_value = uint32_t{3u};
    auto *two = module.create_constant(
        Type::of<uint32_t>(), &two_value);
    auto *three = module.create_constant(
        Type::of<uint32_t>(), &three_value);
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *outer_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
        {lane, zero});
    builder.cond_br(
        outer_condition, outer_true, outer_false);
    builder.set_insertion_point(outer_true);
    builder.br(outer_merge);
    builder.set_insertion_point(outer_false);
    auto *inner_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
        {lane, one});
    builder.cond_br(
        inner_condition, inner_true, inner_false);
    builder.set_insertion_point(inner_true);
    builder.br(inner_merge);
    builder.set_insertion_point(inner_false);
    builder.br(inner_merge);
    builder.set_insertion_point(inner_merge);
    auto *inner_phi = builder.phi(
        Type::of<uint32_t>(),
        {{two, inner_true}, {three, inner_false}});
    inner_phi->set_name("generated_inner_value");
    builder.br(outer_merge);
    builder.set_insertion_point(outer_merge);
    auto *outer_phi = builder.phi(
        Type::of<uint32_t>(),
        {{one, outer_true}, {inner_phi, inner_merge}});
    outer_phi->set_name("generated_outer_value");
    builder.br(preexisting_select_block);
    builder.set_insertion_point(preexisting_select_block);
    auto *preexisting_condition = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
        {lane, three});
    auto *preexisting_select = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::SELECT,
        {two, three, preexisting_condition});
    builder.br(preexisting_forwarder);
    builder.set_insertion_point(preexisting_forwarder);
    auto *preexisting_phi = builder.phi(
        Type::of<uint32_t>(),
        {{preexisting_select, preexisting_select_block}});
    preexisting_phi->set_name("preexisting_value");
    builder.br(exit);
    builder.set_insertion_point(exit);
    builder.return_void();
    CHECK(xir::xir_verify_module(&module).succeeded());

    auto predication =
        schedule::predicate_small_varying_diamonds(kernel);
    CHECK(predication.if_conversion.converted_diamond_count == 2u);
    CHECK(predication.refinement_round_count == 1u);
    CHECK(predication.removed_forwarding_block_count == 1u);
    CHECK(outer_merge->is_linked());
    CHECK(preexisting_forwarder->is_linked());
    CHECK(preexisting_phi->is_linked());
    CHECK(preexisting_phi->incoming(0u).value == preexisting_select);
    CHECK(xir::xir_verify_module(&module).succeeded());
    return true;
}

[[nodiscard]] bool run_ast_predicated_memory_diamond() {
    static constexpr auto width = 8u;
    static constexpr auto count = 13u;
    Kernel1D kernel = [](BufferUInt input, BufferUInt output) noexcept {
        auto index = dispatch_id().x;
        $uint value = 0x12345678u;
        $if (index != 0u) {
            // Lane zero forms UINT_MAX here. The address is legal to form but
            // must be masked before the gather touches memory.
            value = input.read(index - 1u) + 7u;
        };
        output.write(index, value);
    };
    auto compiled = compile_fallback_kernel(
        kernel.function()->function(), width,
        "fallback_ast_predicated_memory_diamond");
    if (!compiled.succeeded()) {
        for (auto &&diagnostic : compiled.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    CHECK(compiled.predicated_memory_diamond_count == 1u);
    CHECK(compiled.predicated_memory_instruction_count == 3u);
    CHECK(compiled.direct_control_flow);
    // One value crosses the ordinary direct-CFG block boundary. LLVM's
    // mem2reg removes this logical spill; the stackless shape below audits
    // the optimized machine code separately.
    CHECK(compiled.spilled_instruction_count == 1u);
    CHECK(compiled.contiguous_buffer_read_count == 1u);

    Kernel1D stackless_kernel = [](
                                    BufferUInt input, BufferUInt mask,
                                    BufferUInt output) noexcept {
        auto index = dispatch_id().x;
        $uint value = 0u;
        $if (mask.read(index) != 0u) {
            value = input.read(index) + 7u;
        };
        output.write(index, value);
    };
    auto stackless = compile_fallback_kernel(
        stackless_kernel.function()->function(), width,
        "fallback_ast_stackless_predicated_memory_diamond", false, true);
    CHECK(stackless.succeeded());
    CHECK(stackless.predicated_memory_diamond_count == 1u);
    CHECK(stackless.spilled_instruction_count == 1u);
    CHECK(stackless.contiguous_buffer_read_count == 2u);
    CHECK(!stackless.assembly.empty());
    if (stackless.target_triple.starts_with("x86_64")) {
        CHECK(stackless.assembly.find("%rsp") == std::string::npos);
        CHECK(stackless.assembly.find("%rbp") == std::string::npos);
    }

    // Exercise a completely empty read arm with an invalid input pointer.
    // Masked lowering must sanitize the dynamic seed before extraction and
    // must not touch the input address in any lane.
    std::array<uint32_t, count> zero_mask{};
    std::array<uint32_t, count> zero_output{};
    zero_output.fill(0xdeadbeefu);
    alignas(16) std::array<FallbackHostBufferView, 3u> stackless_arguments{
        FallbackHostBufferView{nullptr, 0u},
        FallbackHostBufferView{zero_mask.data(), sizeof(zero_mask)},
        FallbackHostBufferView{zero_output.data(), sizeof(zero_output)},
    };
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto stackless_entry = reinterpret_cast<Entry *>(stackless.entry);
    CHECK(stackless_entry != nullptr);
    auto stackless_config = launch_1d(count, 16u);
    for (auto first = uint32_t{0u}; first < 16u; first += width) {
        stackless_config.thread_index = first;
        stackless_entry(
            stackless_arguments.data(), nullptr,
            &stackless_config, width);
    }
    CHECK(std::all_of(
        zero_output.begin(), zero_output.end(),
        [](uint32_t value) noexcept { return value == 0u; }));

    auto scalar = compile_fallback_kernel(
        kernel.function()->function(), 1u,
        "fallback_ast_scalar_memory_diamond");
    CHECK(scalar.succeeded());
    CHECK(scalar.predicated_memory_diamond_count == 0u);
    CHECK(scalar.direct_control_flow);

    {
        ScopedEnvironmentVariable disable_predication{
            "LUISA_SIMD_DISABLE_PREDICATED_IF", "1"};
        auto scheduled = compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_scheduled_memory_diamond");
        CHECK(scheduled.succeeded());
        CHECK(scheduled.predicated_memory_diamond_count == 0u);
        CHECK(scheduled.predicated_memory_instruction_count == 0u);
        CHECK(!scheduled.direct_control_flow);
    }

    Kernel1D volatile_kernel = [](BufferUInt input,
                                  BufferUInt output) noexcept {
        auto index = dispatch_id().x;
        $uint value = 0u;
        $if (index != 0u) {
            value = input.volatile_read(index - 1u);
        };
        output.write(index, value);
    };
    auto volatile_read = compile_fallback_kernel(
        volatile_kernel.function()->function(), width,
        "fallback_ast_volatile_memory_diamond");
    CHECK(volatile_read.succeeded());
    CHECK(volatile_read.predicated_memory_diamond_count == 0u);
    CHECK(!volatile_read.direct_control_flow);

    Kernel1D unsafe_arithmetic_kernel = [](
                                            BufferUInt input,
                                            BufferUInt output) noexcept {
        auto index = dispatch_id().x;
        $uint value = 0u;
        $if (index != 0u) {
            value = input.read(index - 1u) / index;
        };
        output.write(index, value);
    };
    auto unsafe_arithmetic = compile_fallback_kernel(
        unsafe_arithmetic_kernel.function()->function(), width,
        "fallback_ast_unsafe_arithmetic_memory_diamond");
    CHECK(unsafe_arithmetic.succeeded());
    CHECK(unsafe_arithmetic.predicated_memory_diamond_count == 0u);
    CHECK(!unsafe_arithmetic.direct_control_flow);

    std::array<uint32_t, count> input{};
    std::array<uint32_t, count> output{};
    for (auto i = uint32_t{0u}; i < count; i++) {
        input[i] = i * 11u + 5u;
        output[i] = 0xdeadbeefu;
    }
    alignas(16) std::array<FallbackHostBufferView, 2u> arguments{
        FallbackHostBufferView{input.data(), sizeof(input)},
        FallbackHostBufferView{output.data(), sizeof(output)},
    };
    auto entry = reinterpret_cast<Entry *>(compiled.entry);
    CHECK(entry != nullptr);
    auto config = launch_1d(count, 16u);
    for (auto first = uint32_t{0u}; first < 16u; first += width) {
        config.thread_index = first;
        entry(arguments.data(), nullptr, &config, width);
    }
    CHECK(output[0u] == 0x12345678u);
    for (auto i = uint32_t{1u}; i < count; i++) {
        CHECK(output[i] == input[i - 1u] + 7u);
    }

    for (auto test_width : {2u, 4u, 16u}) {
        auto candidate = compile_fallback_kernel(
            kernel.function()->function(), test_width,
            "fallback_ast_predicated_memory_diamond_w" +
                std::to_string(test_width));
        CHECK(candidate.succeeded());
        CHECK(candidate.predicated_memory_diamond_count == 1u);
        CHECK(candidate.direct_control_flow);
        CHECK(candidate.contiguous_buffer_read_count ==
              (test_width >= 4u ? 1u : 0u));
        output.fill(0xdeadbeefu);
        auto candidate_entry = reinterpret_cast<Entry *>(candidate.entry);
        CHECK(candidate_entry != nullptr);
        auto candidate_config = launch_1d(count, 16u);
        for (auto first = uint32_t{0u}; first < 16u;
             first += test_width) {
            candidate_config.thread_index = first;
            candidate_entry(
                arguments.data(), nullptr,
                &candidate_config, test_width);
        }
        CHECK(output[0u] == 0x12345678u);
        for (auto i = uint32_t{1u}; i < count; i++) {
            CHECK(output[i] == input[i - 1u] + 7u);
        }
    }

    Kernel1D nested_kernel = [](BufferUInt input,
                                BufferUInt output) noexcept {
        auto index = dispatch_id().x;
        $uint value = 0x11111111u;
        $if ((index & 1u) == 0u) {
            $if (index != 0u) {
                value = input.read(index - 1u) + 9u;
            };
        }
        $else {
            value = 0x22222222u;
        };
        output.write(index, value);
    };
    auto nested = compile_fallback_kernel(
        nested_kernel.function()->function(), width,
        "fallback_ast_nested_predicated_memory_diamond");
    CHECK(nested.succeeded());
    CHECK(nested.predicated_memory_diamond_count == 1u);
    CHECK(!nested.direct_control_flow);
    output.fill(0xdeadbeefu);
    auto nested_entry = reinterpret_cast<Entry *>(nested.entry);
    CHECK(nested_entry != nullptr);
    auto nested_config = launch_1d(count, 16u);
    for (auto first = uint32_t{0u}; first < 16u; first += width) {
        nested_config.thread_index = first;
        nested_entry(
            arguments.data(), nullptr,
            &nested_config, width);
    }
    CHECK(output[0u] == 0x11111111u);
    for (auto i = uint32_t{1u}; i < count; i++) {
        auto expected = (i & 1u) == 0u ? input[i - 1u] + 9u :
                                         0x22222222u;
        CHECK(output[i] == expected);
    }
    return true;
}

[[nodiscard]] bool run_ast_predicated_loop_batch() {
    static constexpr auto width = 16u;
    static constexpr auto count = 13u;
    static constexpr auto max_iterations = 32u;
    Kernel1D kernel = [](BufferUInt limits, BufferUInt input,
                         BufferFloat cast_input,
                         BufferUInt output) noexcept {
        set_block_size(32u, 1u, 1u);
        auto index = dispatch_id().x;
        auto limit = limits.read(index);
        auto cast_source = cast_input.read(index);
        auto cast_lane = (index & 1u) == 0u;
        $uint value = index * 0x9e3779b9u + 17u;
        $for (iteration, 32u) {
            $if (iteration >= limit) { $break; };
            auto address = index * 32u + iteration;
            auto sample = input.read(address);
            $if ((sample & 0xffu) == 0x7fu) {
                value = value + sample + iteration;
                $break;
            };
            $if (cast_lane) {
                value = value + cast<uint>(cast_source);
            }
            $else {
                value = value ^ 0x51ed270bu;
            };
            $if ((sample & 1u) == 0u) {
                value = value * 3u + sample + iteration;
            }
            $else {
                value = (value ^ sample) + iteration + 5u;
            };
        };
        auto sum = warp_active_sum(value);
        output.write(index, value ^ sum);
    };

    FallbackCompiledKernel candidate;
    {
        ScopedEnvironmentVariable force{
            "LUISA_SIMD_FORCE_PREDICATED_LOOP", "1"};
        candidate = compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_predicated_loop_batch");
    }
    if (!candidate.succeeded()) {
        for (auto &&diagnostic : candidate.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    CHECK(candidate.predicated_loop_count == 1u);
    CHECK(candidate.predicated_loop_block_count >= 6u);
    CHECK(candidate.predicated_loop_instruction_count != 0u);
    CHECK(candidate.predicated_loop_batch_iteration_count ==
          max_iterations + 1u);

    FallbackCompiledKernel oracle;
    {
        ScopedEnvironmentVariable disable{
            "LUISA_SIMD_DISABLE_PREDICATED_LOOP", "1"};
        oracle = compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_predicated_loop_batch_oracle");
    }
    CHECK(oracle.succeeded());
    CHECK(oracle.predicated_loop_count == 0u);
    CHECK(oracle.predicated_loop_block_count == 0u);
    CHECK(oracle.predicated_loop_instruction_count == 0u);
    CHECK(oracle.predicated_loop_batch_iteration_count == 0u);

    auto narrow = compile_fallback_kernel(
        kernel.function()->function(), 8u,
        "fallback_ast_predicated_loop_batch_w8");
    CHECK(narrow.succeeded());
    CHECK(narrow.predicated_loop_count == 0u);
    auto w8_parallel = compile_fallback_kernel(
        kernel.function()->function(), 8u,
        "fallback_ast_predicated_loop_batch_w8_parallel",
        false, false, 24u);
    CHECK(w8_parallel.succeeded());
    CHECK(w8_parallel.predicated_loop_count ==
          static_cast<size_t>(w8_parallel.native_predicated_loop));
    auto w8_below_crossover = compile_fallback_kernel(
        kernel.function()->function(), 8u,
        "fallback_ast_predicated_loop_batch_w8_below_crossover",
        false, false, 23u);
    CHECK(w8_below_crossover.succeeded());
    CHECK(w8_below_crossover.predicated_loop_count == 0u);

    // Side effects and volatile reads must keep the ordinary scheduler. These
    // kernels retain the same finite, multi-block loop shape as the accepted
    // case so a zero counter exercises the instruction whitelist rather than
    // merely missing the structural profitability threshold.
    Kernel1D writing_kernel = [](BufferUInt input,
                                 BufferUInt output) noexcept {
        auto index = dispatch_id().x;
        $uint value = index + 1u;
        $for (iteration, 32u) {
            auto sample = input.read(index * 32u + iteration);
            $if ((sample & 0xffu) == 0x7fu) { $break; };
            $if ((sample & 1u) == 0u) {
                value = value * 3u + sample;
            }
            $else {
                value = value ^ sample;
            };
            output.write(index, value);
        };
        output.write(index, value);
    };
    auto writing = compile_fallback_kernel(
        writing_kernel.function()->function(), width,
        "fallback_ast_predicated_loop_writing_rejection");
    CHECK(writing.succeeded());
    CHECK(writing.predicated_loop_count == 0u);

    Kernel1D volatile_kernel = [](BufferUInt input,
                                  BufferUInt output) noexcept {
        auto index = dispatch_id().x;
        $uint value = index + 1u;
        $for (iteration, 32u) {
            auto sample = input.volatile_read(
                index * 32u + iteration);
            $if ((sample & 0xffu) == 0x7fu) { $break; };
            $if ((sample & 1u) == 0u) {
                value = value * 3u + sample;
            }
            $else {
                value = value ^ sample;
            };
        };
        output.write(index, value);
    };
    auto volatile_read = compile_fallback_kernel(
        volatile_kernel.function()->function(), width,
        "fallback_ast_predicated_loop_volatile_rejection");
    CHECK(volatile_read.succeeded());
    CHECK(volatile_read.predicated_loop_count == 0u);

    std::array<uint32_t, count> limits{};
    std::array<uint32_t, count * max_iterations> input{};
    std::array<float, count> cast_input{};
    std::array<uint32_t, count> values{};
    std::array<uint32_t, count> expected{};
    std::array<uint32_t, count> candidate_output{};
    std::array<uint32_t, count> oracle_output{};
    for (auto index = uint32_t{0u}; index < count; index++) {
        limits[index] = (index * 11u) % (max_iterations + 1u);
        cast_input[index] = (index & 1u) == 0u ?
                                3.75f :
                                luisa::bit_cast<float>(0x7fc00000u);
        for (auto iteration = uint32_t{0u};
             iteration < max_iterations; iteration++) {
            input[index * max_iterations + iteration] =
                (index + 3u) * 131u + iteration * 17u + 2u;
        }
        if (index % 3u == 1u && limits[index] > 2u) {
            auto sentinel_iteration = limits[index] / 2u;
            input[index * max_iterations + sentinel_iteration] =
                0x127fu;
        }
        auto value = index * 0x9e3779b9u + 17u;
        for (auto iteration = uint32_t{0u};
             iteration < max_iterations &&
             iteration < limits[index];
             iteration++) {
            auto sample =
                input[index * max_iterations + iteration];
            if ((sample & 0xffu) == 0x7fu) {
                value = value + sample + iteration;
                break;
            }
            value = (index & 1u) == 0u ?
                        value + static_cast<uint32_t>(cast_input[index]) :
                        value ^ 0x51ed270bu;
            value = (sample & 1u) == 0u ?
                        value * 3u + sample + iteration :
                        (value ^ sample) + iteration + 5u;
        }
        values[index] = value;
    }
    auto sum = uint32_t{0u};
    for (auto value : values) { sum += value; }
    for (auto index = uint32_t{0u}; index < count; index++) {
        expected[index] = values[index] ^ sum;
    }
    candidate_output.fill(0xdeadbeefu);
    oracle_output.fill(0xdeadbeefu);
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto run = [&](FallbackCompiledKernel &compiled,
                   std::array<uint32_t, count> &output) noexcept {
        alignas(16) std::array<FallbackHostBufferView, 4u> arguments{
            FallbackHostBufferView{limits.data(), sizeof(limits)},
            FallbackHostBufferView{input.data(), sizeof(input)},
            FallbackHostBufferView{cast_input.data(), sizeof(cast_input)},
            FallbackHostBufferView{output.data(), sizeof(output)},
        };
        auto entry = reinterpret_cast<Entry *>(compiled.entry);
        CHECK(entry != nullptr);
        auto config = launch_1d(count, width);
        entry(arguments.data(), nullptr, &config, width);
        return true;
    };
    CHECK(run(candidate, candidate_output));
    CHECK(run(oracle, oracle_output));
    CHECK(candidate_output == expected);
    CHECK(oracle_output == expected);
    CHECK(candidate_output == oracle_output);
    return true;
}

[[nodiscard]] luisa::optional<schedule::Function>
make_structured_early_exit_foreign_convergence_fixture() {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("structured_early_exit_foreign_convergence_fixture");
    auto *entry = kernel->create_body_block();
    auto *header = kernel->create_basic_block();
    auto *dispatch = kernel->create_basic_block();
    auto *middle = kernel->create_basic_block();
    auto *latch = kernel->create_basic_block();
    auto *side_exit = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    header->set_name("structured_fixture_header");
    dispatch->set_name("structured_fixture_dispatch");
    middle->set_name("structured_fixture_middle");
    latch->set_name("structured_fixture_latch");
    side_exit->set_name("structured_fixture_side_exit");
    merge->set_name("structured_fixture_merge");

    auto *lane = module.create_warp_lane_id();
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    uint32_t seven_value = 7u;
    uint32_t eight_value = 8u;
    auto *seven = module.create_constant(
        Type::of<uint32_t>(), &seven_value);
    auto *eight = module.create_constant(
        Type::of<uint32_t>(), &eight_value);

    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    builder.br(header);
    builder.set_insertion_point(header);
    auto *index = builder.phi(Type::of<uint32_t>());
    auto *running = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
        {index, eight});
    builder.cond_br(running, dispatch, merge);
    builder.set_insertion_point(dispatch);
    auto *lane_epoch = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
        {lane, seven});
    auto *leave_early = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
        {lane_epoch, index});
    builder.cond_br(leave_early, side_exit, middle);
    builder.set_insertion_point(middle);
    builder.br(latch);
    builder.set_insertion_point(latch);
    auto *next = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {index, one});
    builder.br(header);
    index->add_incoming(zero, entry);
    index->add_incoming(next, latch);
    builder.set_insertion_point(side_exit);
    static_cast<void>(builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
        {index, one}));
    builder.br(merge);
    builder.set_insertion_point(merge);
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel,
        {.logical_warp_width = 8u,
         .cohort_uniform_induction_min_loop_block_count = 4u});
    if (!lowered.succeeded() ||
        !schedule::verify(*lowered.function).succeeded()) {
        std::cerr << diagnostics_text(lowered);
        return luisa::nullopt;
    }
    return std::move(*lowered.function);
}

[[nodiscard]] bool run_ast_structured_early_exit_loop() {
    static constexpr auto width = 8u;
    static constexpr auto count = 13u;
    Kernel1D kernel = [](BufferUInt output) noexcept {
        set_block_size(32u, 1u, 1u);
        auto index = dispatch_id().x;
        Float cast_source = luisa::bit_cast<float>(0x7fc01234u);
        $if (index < count) {
            cast_source = cast<float>(index) + 0.75f;
        };
        UInt state = index * 747796405u + 2891336453u;
        UInt value = index * 17u + 11u;
        for (auto depth : dynamic_range(8u)) {
            $if ((state & 7u) == 0u) {
                value += depth * 13u + 3u;
                $break;
            };
            $if ((state & 1u) == 0u) {
                value = value * 3u + depth + 5u;
            }
            $else {
                value = value * 5u + depth + 7u;
            };
            state = state * 1664525u + 1013904223u;
            $if (depth >= 3u) {
                $if ((state & 15u) == 1u) {
                    value ^= depth * 19u + 0x51edu;
                    $break;
                };
                $if ((index & 1u) == 0u) {
                    value += cast<uint>(cast_source);
                    value = value * 9u + depth;
                }
                $else {
                    value += 0x9e3779b9u;
                    value = value * 11u + depth;
                };
            };
        }
        output.write(index, value);
    };

    FallbackCompiledKernel candidate;
    {
        ScopedEnvironmentVariable force{
            "LUISA_SIMD_FORCE_STRUCTURED_EARLY_EXIT_LOOP", "1"};
        candidate = compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_structured_early_exit_loop");
    }
    if (!candidate.succeeded()) {
        for (auto &&diagnostic : candidate.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    CHECK(candidate.structured_early_exit_loop_count == 1u);
    CHECK(candidate.structured_early_exit_loop_block_count >= 4u);
    CHECK(candidate.structured_early_exit_loop_instruction_count != 0u);
    CHECK(candidate.structured_early_exit_loop_absorbed_block_count != 0u);

    FallbackCompiledKernel oracle;
    {
        ScopedEnvironmentVariable force{
            "LUISA_SIMD_FORCE_STRUCTURED_EARLY_EXIT_LOOP", "1"};
        ScopedEnvironmentVariable disable{
            "LUISA_SIMD_DISABLE_STRUCTURED_EARLY_EXIT_LOOP", "1"};
        oracle = compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_structured_early_exit_loop_oracle");
    }
    CHECK(oracle.succeeded());
    CHECK(oracle.structured_early_exit_loop_count == 0u);
    CHECK(oracle.structured_early_exit_loop_block_count == 0u);
    CHECK(oracle.structured_early_exit_loop_instruction_count == 0u);
    CHECK(oracle.structured_early_exit_loop_absorbed_block_count == 0u);

    std::array<uint32_t, count> expected{};
    std::array<uint32_t, count> candidate_output{};
    std::array<uint32_t, count> oracle_output{};
    for (auto index = uint32_t{0u}; index < count; index++) {
        auto state = index * 747796405u + 2891336453u;
        auto value = index * 17u + 11u;
        for (auto depth = uint32_t{0u}; depth < 8u; depth++) {
            if ((state & 7u) == 0u) {
                value += depth * 13u + 3u;
                break;
            }
            value = (state & 1u) == 0u ?
                        value * 3u + depth + 5u :
                        value * 5u + depth + 7u;
            state = state * 1664525u + 1013904223u;
            if (depth >= 3u) {
                if ((state & 15u) == 1u) {
                    value ^= depth * 19u + 0x51edu;
                    break;
                }
                value = (index & 1u) == 0u ?
                            (value + static_cast<uint32_t>(
                                         static_cast<float>(index) + 0.75f)) *
                                    9u +
                                depth :
                            (value + 0x9e3779b9u) * 11u + depth;
            }
        }
        expected[index] = value;
    }

    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto run = [&](FallbackCompiledKernel &compiled,
                   std::array<uint32_t, count> &output) noexcept {
        output.fill(0xdeadbeefu);
        alignas(16) FallbackHostBufferView argument{
            output.data(), sizeof(output)};
        auto *entry = reinterpret_cast<Entry *>(compiled.entry);
        CHECK(entry != nullptr);
        auto config = launch_1d(count, 32u);
        for (auto first = uint32_t{0u}; first < count; first += width) {
            config.thread_index = first;
            entry(&argument, nullptr, &config, width);
        }
        return true;
    };
    CHECK(run(candidate, candidate_output));
    CHECK(run(oracle, oracle_output));
    CHECK(candidate_output == expected);
    CHECK(oracle_output == expected);
    CHECK(candidate_output == oracle_output);
    return true;
}

[[nodiscard]] bool run_ast_structured_early_exit_loop_rejections() {
    static constexpr auto width = 8u;
    auto compile_rejected = [](bool use_memory) noexcept {
        Kernel1D kernel = [use_memory](BufferUInt input,
                                       BufferUInt output) noexcept {
            set_block_size(32u, 1u, 1u);
            auto index = dispatch_id().x;
            UInt state = index * 747796405u + 2891336453u;
            UInt value = index * 17u + 11u;
            for (auto depth : dynamic_range(8u)) {
                $if ((state & 7u) == 0u) {
                    value += depth * 13u + 3u;
                    $break;
                };
                if (use_memory) {
                    value += input.read((index + depth) & 15u);
                } else {
                    value /= (index & 3u) + 1u;
                }
                $if ((state & 1u) == 0u) {
                    value = value * 3u + depth;
                    value += 5u;
                }
                $else {
                    value = value * 5u + depth;
                    value += 7u;
                };
                state = state * 1664525u + 1013904223u;
                $if (depth >= 3u) {
                    $if ((state & 15u) == 1u) {
                        value += depth * 19u + 0x51edu;
                        $break;
                    };
                };
            }
            output.write(index, value);
        };
        ScopedEnvironmentVariable force{
            "LUISA_SIMD_FORCE_STRUCTURED_EARLY_EXIT_LOOP", "1"};
        return compile_fallback_kernel(
            kernel.function()->function(), width,
            use_memory ?
                "fallback_ast_structured_early_exit_loop_memory_rejection" :
                "fallback_ast_structured_early_exit_loop_integer_div_rejection");
    };

    auto memory = compile_rejected(true);
    CHECK(memory.succeeded());
    CHECK(memory.structured_early_exit_loop_count == 0u);
    auto integer_division = compile_rejected(false);
    CHECK(integer_division.succeeded());
    CHECK(integer_division.structured_early_exit_loop_count == 0u);

    auto foreign_convergence =
        make_structured_early_exit_foreign_convergence_fixture();
    CHECK(foreign_convergence.has_value());
    auto lower_fixture = [&](luisa::string_view name,
                             LLVMScheduleCodegenResult &result) {
        auto context = luisa::make_unique<::llvm::LLVMContext>();
        auto module = luisa::make_unique<::llvm::Module>(name, *context);
        {
            ScopedEnvironmentVariable force{
                "LUISA_SIMD_FORCE_STRUCTURED_EARLY_EXIT_LOOP", "1"};
            result = lower_schedule_to_llvm(
                *module, *foreign_convergence, width, name);
        }
        return result.succeeded() &&
               !::llvm::verifyModule(*module, &::llvm::errs());
    };
    LLVMScheduleCodegenResult eligible_result;
    CHECK(lower_fixture(
        "fallback_structured_early_exit_eligible_fixture",
        eligible_result));
    CHECK(eligible_result.structured_early_exit_loop_count == 1u);

    CHECK(foreign_convergence->loops().size() == 1u);
    auto &source_loop = foreign_convergence->loops().front();
    auto in_source_loop = [&](schedule::BlockId target) noexcept {
        return std::find(source_loop.blocks.cbegin(),
                         source_loop.blocks.cend(), target) !=
               source_loop.blocks.cend();
    };
    schedule::SplitTerminator *exit_split = nullptr;
    schedule::BlockId foreign_target{};
    for (auto block_id : source_loop.blocks) {
        if (block_id == source_loop.header) { continue; }
        auto *block = foreign_convergence->block(block_id);
        auto *split = block == nullptr ? nullptr :
                                         std::get_if<schedule::SplitTerminator>(
                                             &block->terminator);
        if (split == nullptr) { continue; }
        auto true_inside = in_source_loop(split->true_edge.target);
        auto false_inside = in_source_loop(split->false_edge.target);
        if (true_inside == false_inside) { continue; }
        exit_split = split;
        foreign_target = true_inside ? split->true_edge.target :
                                       split->false_edge.target;
        break;
    }
    CHECK(exit_split != nullptr);
    exit_split->convergence =
        foreign_convergence->add_convergence(foreign_target);
    CHECK(schedule::verify(*foreign_convergence).succeeded());
    LLVMScheduleCodegenResult foreign_result;
    CHECK(lower_fixture(
        "fallback_structured_early_exit_foreign_convergence",
        foreign_result));
    CHECK(foreign_result.structured_early_exit_loop_count == 0u);
    return true;
}

[[nodiscard]] bool run_ast_loop_unswitch() {
    static constexpr auto width = 8u;
    static constexpr auto count = 13u;
    Kernel1D varying_kernel = [](BufferUInt output) noexcept {
        auto index = dispatch_id().x;
        auto choose_left = (index & 1u) == 0u;
        $uint value = 1u;
        $for (iteration, 8u) {
            $if (choose_left) {
                value = value * 3u + index;
                value = value ^ (iteration + 9u);
            }
            $else {
                value = value * 5u + index;
                value = value ^ (iteration + 17u);
            };
        };
        output.write(index, value);
    };
    auto varying = compile_fallback_kernel(
        varying_kernel.function()->function(), width,
        "fallback_ast_loop_unswitch");
    if (!varying.succeeded()) {
        for (auto &&diagnostic : varying.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    CHECK(varying.predicated_diamond_count == 0u);
    CHECK(varying.unswitched_loop_count == 1u);
    CHECK(varying.unswitched_cloned_block_count != 0u);
    CHECK(varying.unswitched_cloned_instruction_count != 0u);
    CHECK(varying.unswitched_live_out_count != 0u);

    {
        ScopedEnvironmentVariable disable_loop_unswitch{
            "LUISA_SIMD_DISABLE_LOOP_UNSWITCH", "1"};
        auto scheduled = compile_fallback_kernel(
            varying_kernel.function()->function(), width,
            "fallback_ast_scheduled_loop");
        CHECK(scheduled.succeeded());
        CHECK(scheduled.unswitched_loop_count == 0u);
        CHECK(scheduled.unswitched_cloned_block_count == 0u);
        CHECK(scheduled.unswitched_cloned_instruction_count == 0u);
        CHECK(scheduled.unswitched_live_out_count == 0u);
    }

    std::array<uint32_t, count> output{};
    output.fill(0xdeadbeefu);
    alignas(16) FallbackHostBufferView argument{
        output.data(), sizeof(output)};
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(varying.entry);
    CHECK(entry != nullptr);
    auto config = launch_1d(count, 16u);
    for (auto first = uint32_t{0u}; first < 16u; first += width) {
        config.thread_index = first;
        entry(&argument, nullptr, &config, width);
    }
    for (auto index = uint32_t{0u}; index < count; index++) {
        auto value = uint32_t{1u};
        auto choose_left = (index & 1u) == 0u;
        for (auto iteration = uint32_t{0u}; iteration < 8u;
             iteration++) {
            if (choose_left) {
                value = value * 3u + index;
                value = value ^ (iteration + 9u);
            } else {
                value = value * 5u + index;
                value = value ^ (iteration + 17u);
            }
        }
        CHECK(output[index] == value);
    }

    // Unknown per-lane trip counts use an entry guard: zero-trip lanes leave
    // before the invariant varying selector is evaluated, while entering
    // cohorts choose one specialized innermost-loop version. Exercise all
    // packet widths and a partial W8 tail against the scheduled oracle.
    Kernel1D dynamic_kernel = [](BufferUInt trip_counts,
                                 BufferUInt dynamic_output) noexcept {
        auto index = dispatch_id().x;
        auto trip_count = trip_counts.read(index);
        auto choose_left = (index & 1u) == 0u;
        $uint value = 1u;
        $uint iteration = 0u;
        $while (iteration < trip_count) {
            $if (choose_left) {
                value = value * 3u + index;
                value = value ^ (iteration + 9u);
            }
            $else {
                value = value * 5u + index;
                value = value ^ (iteration + 17u);
            };
            iteration += 1u;
        };
        dynamic_output.write(index, value);
    };
    std::array<uint32_t, count> trip_counts{};
    for (auto i = uint32_t{0u}; i < count; i++) {
        trip_counts[i] = (i * 5u) % 9u;
    }
    auto run_dynamic = [&](uint32_t test_width,
                           bool disable_guarded,
                           std::array<uint32_t, count> &dynamic_output) noexcept {
        ScopedEnvironmentVariable disable{
            "LUISA_SIMD_DISABLE_GUARDED_LOOP_UNSWITCH",
            disable_guarded ? "1" : nullptr};
        auto compiled = compile_fallback_kernel(
            dynamic_kernel.function()->function(), test_width,
            "fallback_ast_dynamic_loop_unswitch_w" +
                std::to_string(test_width) +
                (disable_guarded ? "_oracle" : "_candidate"));
        CHECK(compiled.succeeded());
        CHECK(compiled.unswitched_loop_count ==
              (disable_guarded ? 0u : 1u));
        CHECK(compiled.guarded_unswitched_loop_count ==
              (disable_guarded ? 0u : 1u));
        dynamic_output.fill(0xdeadbeefu);
        alignas(16) std::array<FallbackHostBufferView, 2u> arguments{
            FallbackHostBufferView{trip_counts.data(), sizeof(trip_counts)},
            FallbackHostBufferView{dynamic_output.data(),
                                   sizeof(dynamic_output)},
        };
        auto dynamic_entry = reinterpret_cast<Entry *>(compiled.entry);
        CHECK(dynamic_entry != nullptr);
        auto dynamic_config = launch_1d(count, 16u);
        for (auto first = uint32_t{0u}; first < 16u;
             first += test_width) {
            dynamic_config.thread_index = first;
            dynamic_entry(
                arguments.data(), nullptr,
                &dynamic_config, test_width);
        }
        for (auto index = uint32_t{0u}; index < count; index++) {
            auto expected = uint32_t{1u};
            auto choose_left = (index & 1u) == 0u;
            for (auto iteration = uint32_t{0u};
                 iteration < trip_counts[index]; iteration++) {
                if (choose_left) {
                    expected = expected * 3u + index;
                    expected ^= iteration + 9u;
                } else {
                    expected = expected * 5u + index;
                    expected ^= iteration + 17u;
                }
            }
            CHECK(dynamic_output[index] == expected);
        }
        return true;
    };
    for (auto test_width : {2u, 4u, 8u, 16u}) {
        std::array<uint32_t, count> candidate{};
        CHECK(run_dynamic(test_width, false, candidate));
        if (test_width == width) {
            std::array<uint32_t, count> oracle{};
            CHECK(run_dynamic(test_width, true, oracle));
            CHECK(candidate == oracle);
        }
    }
    return true;
}

[[nodiscard]] bool run_ast_shader_execution_reorder() {
    static constexpr auto width = 8u;
    static constexpr auto count = 13u;
    Kernel1D kernel = [](BufferUInt output) noexcept {
        auto index = dispatch_id().x;
        reorder_shader_execution(index & 3u, 2u);
        output.write(index, index * 7u + 3u);
    };
    auto compiled = compile_fallback_kernel(
        kernel.function()->function(), width,
        "fallback_ast_shader_execution_reorder");
    if (!compiled.succeeded()) {
        for (auto &&diagnostic : compiled.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    std::array<uint32_t, count> output{};
    alignas(16) FallbackHostBufferView argument{
        output.data(), sizeof(output)};
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(compiled.entry);
    CHECK(entry != nullptr);
    auto config = launch_1d(count, 16u);
    for (auto first = uint32_t{0u}; first < 16u; first += width) {
        config.thread_index = first;
        entry(&argument, nullptr, &config, width);
    }
    for (auto index = uint32_t{0u}; index < count; index++) {
        CHECK(output[index] == index * 7u + 3u);
    }
    return true;
}

[[nodiscard]] bool run_ast_boolean_vector_reduction() {
    static constexpr auto width = 8u;
    static constexpr auto count = 13u;
    Kernel1D kernel = [](BufferUInt2 output) noexcept {
        auto index = dispatch_id().x;
        auto bits = make_bool3(
            (index & 1u) != 0u,
            (index & 2u) != 0u,
            (index & 4u) != 0u);
        output.write(
            index,
            make_uint2(cast<uint>(any(bits)), cast<uint>(all(bits))));
    };
    auto compiled = compile_fallback_kernel(
        kernel.function()->function(), width,
        "fallback_ast_boolean_vector_reduction");
    if (!compiled.succeeded()) {
        for (auto &&diagnostic : compiled.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    std::array<uint2, count> output{};
    alignas(16) FallbackHostBufferView argument{
        output.data(), sizeof(output)};
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(compiled.entry);
    CHECK(entry != nullptr);
    auto config = launch_1d(count, 16u);
    for (auto first = uint32_t{0u}; first < 16u; first += width) {
        config.thread_index = first;
        entry(&argument, nullptr, &config, width);
    }
    for (auto index = uint32_t{0u}; index < count; index++) {
        CHECK(output[index].x == ((index & 7u) != 0u));
        CHECK(output[index].y == ((index & 7u) == 7u));
    }
    return true;
}

[[nodiscard]] bool run_ast_outline_noinline_legalization() {
    static constexpr auto width = 8u;
    static constexpr auto count = 13u;
    Kernel1D kernel = [](BufferUInt output) noexcept {
        auto index = dispatch_id().x;
        assume(index < 1024u);
        UInt acc = 0u;
        $outline_with_name("outer_outline") {
            $for (step, 3u) {
                assume(step < 4u);
                UInt contribution = 0u;
                $switch (step & 1u) {
                    $comment("even_step_case");
                    $case (0u) {
                        $outline_with_name("inner_outline_even") {
                            $if ((index & 1u) != 0u) {
                                contribution = index + step;
                            }
                            $else {
                                contribution = index * 2u + step;
                            };
                        };
                    };
                    $comment("odd_step_case");
                    $default {
                        $outline_with_name("inner_outline_odd") {
                            $if ((index & 1u) != 0u) {
                                contribution = index + step;
                            }
                            $else {
                                contribution = index * 2u + step;
                            };
                        };
                    };
                };
                acc += contribution;
            };
        };
        output.write(index, acc);
    };
    auto compiled = compile_fallback_kernel(
        kernel.function()->function(), width,
        "fallback_ast_outline_noinline_legalization");
    if (!compiled.succeeded()) {
        for (auto &&diagnostic : compiled.diagnostics) {
            std::cerr << diagnostic << '\n';
        }
        return false;
    }
    std::array<uint32_t, count> output{};
    alignas(16) FallbackHostBufferView argument{
        output.data(), sizeof(output)};
    using Entry = void(
        const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(compiled.entry);
    CHECK(entry != nullptr);
    auto config = launch_1d(count, 16u);
    for (auto first = uint32_t{0u}; first < 16u; first += width) {
        config.thread_index = first;
        entry(&argument, nullptr, &config, width);
    }
    for (auto index = uint32_t{0u}; index < count; index++) {
        auto expected = 0u;
        for (auto step = 0u; step < 3u; step++) {
            expected += ((index & 1u) != 0u) ? (index + step) : (index * 2u + step);
        }
        CHECK(output[index] == expected);
    }
    return true;
}

template<typename T>
[[nodiscard]] bool run_contiguous_private_accesses() {
    for (auto width : {2u, 4u, 8u, 16u}) {
        for (auto enabled : {false, true}) {
            for (auto variant : {0u, 1u, 2u, 3u, 4u}) {
                xir::Module module;
                auto kernel = module.create_kernel();
                kernel->set_block_size(luisa::make_uint3(32u, 1u, 1u));
                auto type = Type::of<T>();
                auto output = kernel->create_resource_argument(Type::buffer(type));
                auto body = kernel->create_body_block();
                auto odd = kernel->create_basic_block();
                auto even = kernel->create_basic_block();
                auto exit = kernel->create_basic_block();
                xir::XIRBuilder builder;
                auto constant = [&](auto value) { return module.create_constant(Type::of<decltype(value)>(), &value); };
                builder.set_insertion_point(body);
                auto lane = module.create_warp_lane_id();
                xir::Value *index = constant(uint32_t{variant == 3u ? 16u : 2u});
                if (variant == 1u) { index = lane; }
                if (variant == 4u) { index = builder.call(Type::of<uint32_t>(), xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE, {lane}); }
                auto storage = builder.alloca_local(Type::array(type, 17u));
                auto pointer = builder.gep(type, storage, {index});
                auto value = builder.static_cast_if_necessary(type, lane);
                auto add = [&](T bias) { return builder.call(type, xir::ArithmeticOp::BINARY_ADD, {value, constant(bias)}); };
                builder.store(pointer, add(T{10u}));
                auto bit = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND, {lane, constant(uint32_t{1u})});
                auto condition = builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_NOT_EQUAL, {bit, constant(uint32_t{0u})});
                builder.cond_br(condition, odd, even);
                builder.set_insertion_point(odd);
                // This arm excludes lane zero and is empty for a one-lane
                // launch. The first-active slot is only cohort-uniform.
                auto slot = variant == 2u ? builder.call(Type::of<uint32_t>(), xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE, {lane}) : index;
                // Variant 3 touches the last complete packet slot. Variant
                // 4 reuses a cohort-uniform GEP in another Schedule block:
                // its accesses must keep the conservative gather fallback.
                auto odd_pointer = variant == 4u ? pointer : builder.gep(type, storage, {slot});
                builder.store(odd_pointer, add(T{100u}));
                auto odd_value = builder.load(type, odd_pointer);
                builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output, lane, odd_value});
                builder.br(exit);
                builder.set_insertion_point(even);
                auto even_value = builder.load(type, pointer);
                builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output, lane, even_value});
                builder.br(exit);
                builder.set_insertion_point(exit);
                builder.return_void();
                auto compiled = compile_fallback_kernel(kernel, width, "contiguous_private", false, true, true, false, 1u, false, false, true, 1u, true, enabled);
                if (!compiled.succeeded()) {
                    for (auto &error : compiled.diagnostics) { std::cerr << error << '\n'; }
                    return false;
                }
                CHECK(compiled.interleaved_private_arrays == 1u);
                auto optimized_access = enabled && variant != 1u && variant != 4u;
                CHECK((compiled.contiguous_private_read_count != 0u) == optimized_access);
                CHECK((compiled.contiguous_private_write_count != 0u) == optimized_access);
                CHECK((compiled.llvm_ir.find("private.contiguous.load") != std::string::npos) == optimized_access);
                auto bytes = size_t{17u} * width * sizeof(T);
                CHECK(compiled.private_workspace_size == bytes);
                struct alignas(64) Chunk {
                    std::byte bytes[64];
                };
                std::vector<Chunk> workspace((bytes + 63u) / 64u + 2u);
                auto memory = reinterpret_cast<std::byte *>(workspace.data());
                using Entry = void(const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
                auto entry = reinterpret_cast<Entry *>(compiled.entry);
                CHECK(entry != nullptr);
                for (auto active = 0u; active <= width; active++) {
                    std::memset(memory, 0xa5, workspace.size() * sizeof(Chunk));
                    std::vector<std::byte> expected(workspace.size() * sizeof(Chunk), std::byte{0xa5});
                    std::vector<T> result(width + 2u, T{731u});
                    alignas(16) FallbackHostBufferView argument{result.data() + 1u, width * sizeof(T)};
                    auto config = launch_1d(active, 32u);
                    config.private_workspace = memory + 64u;
                    entry(&argument, nullptr, &config, active);
                    for (auto l = 0u; l < width; l++) {
                        CHECK(result[l + 1u] == (l < active ? T{l} + ((l & 1u) ? T{100u} : T{10u}) : T{731u}));
                        if (l >= active) { continue; }
                        auto write = [&](uint32_t q, T x) { std::memcpy(expected.data() + 64u + (q * width + l) * sizeof(T), &x, sizeof(T)); };
                        auto q = variant == 1u ? l : variant == 3u ? 16u :
                                                 variant == 4u     ? 0u :
                                                                     2u;
                        write(q, T{l} + T{10u});
                        if (l & 1u) { write(variant == 2u ? 1u : q, T{l} + T{100u}); }
                    }
                    CHECK(result.front() == T{731u} && result.back() == T{731u});
                    CHECK(std::memcmp(memory, expected.data(), expected.size()) == 0);
                }
            }
        }
    }
    return true;
}

[[nodiscard]] bool run_private_workspace_policy() {
    constexpr auto width = uint32_t{8u};
    constexpr auto budget = size_t{64u * 1024u};
    for (auto interleave : {false, true}) {
        for (auto count : {size_t{2048u}, size_t{2049u}, fallback_max_private_workspace_bytes / sizeof(float) / width + 1u}) {
            xir::Module module;
            auto *kernel = module.create_kernel();
            kernel->set_name("private_workspace_policy");
            kernel->set_block_size(luisa::make_uint3(32u, 1u, 1u));
            xir::XIRBuilder builder;
            builder.set_insertion_point(kernel->create_body_block());
            auto *storage = builder.alloca_local(Type::array(Type::of<float>(), count));
            auto *pointer = builder.gep(Type::of<float>(), storage, {module.create_warp_lane_id()});
            builder.store(pointer, module.create_constant_one(Type::of<float>()));
            builder.return_void();
            auto compiled = compile_fallback_kernel(kernel, width, "private_workspace_policy", false, true, true, false, 1u, false, false, true, budget, interleave);
            if (count * sizeof(float) * width > fallback_max_private_workspace_bytes) {
                CHECK(!compiled.succeeded());
                CHECK(!compiled.diagnostics.empty());
                continue;
            }
            CHECK(compiled.succeeded());
            CHECK(compiled.interleaved_private_arrays == (interleave ? 1u : 0u));
            auto bytes = count * sizeof(float) * width;
            CHECK(compiled.private_workspace_size == (bytes > budget ? bytes : 0u));
            CHECK((compiled.llvm_ir.find("private.workspace") != std::string::npos) == (bytes > budget));
            if (bytes > budget) {
                struct alignas(64) Chunk {
                    std::byte bytes[64];
                };
                std::vector<Chunk> workspace((bytes + 63u) / 64u);
                auto config = launch_1d(width, 32u);
                config.private_workspace = workspace.data();
                using Entry = void(const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
                auto entry = reinterpret_cast<Entry *>(compiled.entry);
                CHECK(entry != nullptr);
                entry(nullptr, nullptr, &config, width);
                for (uint32_t lane = 0u; lane < width; lane++) {
                    float actual = 0.0f;
                    auto offset = interleave ? lane * width + lane : lane * count + lane;
                    std::memcpy(&actual, reinterpret_cast<const std::byte *>(workspace.data()) + offset * sizeof(float), sizeof(float));
                    CHECK(actual == 1.0f);
                }
            }
        }
    }
    // Whole-array aggregate stores decompose into per-leaf uniform SoA stores,
    // so the array remains eligible for lane-interleaved SoA lowering.
    xir::Module module;
    auto kernel = module.create_kernel();
    kernel->set_block_size(luisa::make_uint3(32u, 1u, 1u));
    xir::XIRBuilder builder;
    builder.set_insertion_point(kernel->create_body_block());
    auto type = Type::array(Type::of<float>(), 17u);
    auto storage = builder.alloca_local(type);
    builder.store(storage, module.create_constant_zero(type));
    builder.return_void();
    auto compiled = compile_fallback_kernel(kernel, width, "private_aggregate", false, true, true, false, 1u, false, false, true, budget, true);
    CHECK(compiled.succeeded());
    CHECK(compiled.interleaved_private_arrays == 1u);
    return true;
}

[[nodiscard]] bool run_nested_cohort_aggregate_exit_values() {
    auto all_correct = true;
    for (auto width : {2u, 4u, 8u, 16u}) {
        xir::Module module;
        auto kernel = module.create_kernel();
        kernel->set_block_size(luisa::make_uint3(32u, 1u, 1u));
        auto type = Type::of<uint32_t>();
        auto vector_type = Type::of<luisa::uint4>();
        auto output = kernel->create_resource_argument(Type::buffer(vector_type));
        auto entry_block = kernel->create_body_block();
        auto outer_header = kernel->create_basic_block();
        auto inner_entry = kernel->create_basic_block();
        auto inner_header = kernel->create_basic_block();
        auto inner_latch = kernel->create_basic_block();
        auto outer_latch = kernel->create_basic_block();
        auto exit = kernel->create_basic_block();
        auto constant = [&](uint32_t value) { return module.create_constant(type, &value); };
        auto lane = module.create_warp_lane_id();
        xir::XIRBuilder builder;
        auto add = [&](xir::Value *a, xir::Value *b) { return builder.call(type, xir::ArithmeticOp::BINARY_ADD, {a, b}); };
        auto mul = [&](xir::Value *a, xir::Value *b) { return builder.call(type, xir::ArithmeticOp::BINARY_MUL, {a, b}); };
        builder.set_insertion_point(entry_block);
        builder.br(outer_header);
        builder.set_insertion_point(outer_header);
        auto outer_iteration = builder.phi(type, {{constant(0u), entry_block}});
        builder.cond_br(builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS, {outer_iteration, constant(2u)}), inner_entry, exit);
        builder.set_insertion_point(inner_entry);
        auto limit = add(lane, outer_iteration);
        builder.br(inner_header);
        builder.set_insertion_point(inner_header);
        auto inner_iteration = builder.phi(type, {{constant(0u), inner_entry}});
        auto parity = builder.call(type, xir::ArithmeticOp::BINARY_MOD, {lane, constant(2u)});
        auto predicate = builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL, {parity, outer_iteration});
        auto bit_mask = builder.call(vector_type, xir::ThreadGroupOp::WARP_ACTIVE_BIT_MASK, {predicate});
        bit_mask->set_name("inner_epoch_uint4_mask");
        auto payload = builder.call(vector_type, xir::ArithmeticOp::AGGREGATE,
                                    {add(lane, constant(1u)), add(inner_iteration, constant(17u)), add(outer_iteration, constant(29u)),
                                     add(mul(add(outer_iteration, constant(1u)), constant(100u)), add(mul(lane, constant(3u)), mul(inner_iteration, constant(5u))))});
        auto first_payload = builder.call(vector_type, xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE, {payload});
        first_payload->set_name("inner_epoch_uint4_first_payload");
        builder.cond_br(builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS, {inner_iteration, limit}), inner_latch, outer_latch);
        builder.set_insertion_point(inner_latch);
        inner_iteration->add_incoming(add(inner_iteration, constant(1u)), inner_latch);
        builder.br(inner_header);
        builder.set_insertion_point(outer_latch);
        // These stores are in the outer loop but outside the inner loop.
        // Every lane must retain its own final inner-header snapshot, not
        // the first active lane's snapshot after inner-loop reconvergence.
        auto offset = add(mul(outer_iteration, constant(2u * width)), lane);
        builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output, offset, bit_mask});
        builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output, add(offset, constant(width)), first_payload});
        outer_iteration->add_incoming(add(outer_iteration, constant(1u)), outer_latch);
        builder.br(outer_header);
        builder.set_insertion_point(exit);
        builder.return_void();
        CHECK(xir::xir_verify_module(&module).succeeded());

        auto lowered = schedule::lower_xir_to_schedule(kernel, {.logical_warp_width = width});
        CHECK(lowered.succeeded());
        auto aggregate_results = 0u;
        for (auto &value : lowered.function->values()) {
            if (value.name == "inner_epoch_uint4_mask" || value.name == "inner_epoch_uint4_first_payload") {
                // Preserve the four-component logical payload independently
                // of its cohort/varying execution-lane representation.
                CHECK(value.type == vector_type);
                CHECK(value.type->is_vector() && value.type->dimension() == 4u);
                aggregate_results++;
            }
        }
        CHECK(aggregate_results == 2u);
        for (auto enabled : {false, true}) {
            ScopedEnvironmentVariable disable{"LUISA_SIMD_DISABLE_UNIFORM_READ_LANE", enabled ? nullptr : "1"};
            auto compiled = compile_fallback_kernel(kernel, width, "nested_cohort_aggregate_exit", false, true, true, false, 1u, false, false, true);
            if (!compiled.succeeded()) {
                for (auto &error : compiled.diagnostics) { std::cerr << error << '\n'; }
                return false;
            }
            using Entry = void(const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
            auto entry = reinterpret_cast<Entry *>(compiled.entry);
            CHECK(entry != nullptr);
            auto reported_mask = false;
            auto reported_payload = false;
            auto reported_canary = false;
            for (auto active = 0u; active <= width; active++) {
                auto canary = luisa::make_uint4(0x731badf0u, 0xa9b2c3d4u, 0x17283940u, 0xfeed4321u);
                std::vector<luisa::uint4> result(4u * width + 34u, canary);
                alignas(16) std::array<FallbackHostBufferView, 1u> arguments{
                    FallbackHostBufferView{result.data() + 17u, 4u * width * sizeof(luisa::uint4)}};
                auto config = launch_1d(active, 32u);
                entry(arguments.data(), nullptr, &config, active);
                auto compare = [&](luisa::uint4 actual, luisa::uint4 expected, uint32_t destination, uint32_t outer, const char *stage, bool &reported) {
                    for (auto component = 0u; component < 4u; component++) {
                        if (actual[component] != expected[component]) {
                            all_correct = false;
                            if (!reported) {
                                std::cerr << "nested cohort aggregate oracle: stage=" << stage << ", width=" << width
                                          << ", enabled=" << enabled << ", active=" << active << ", lane=" << destination
                                          << ", outer=" << outer << ", component=" << component
                                          << ", actual=" << actual[component] << ", expected=" << expected[component]
                                          << ", direct=" << compiled.direct_control_flow << '\n';
                                reported = true;
                            }
                        }
                    }
                };
                for (auto outer = 0u; outer < 2u; outer++) {
                    for (auto destination = 0u; destination < width; destination++) {
                        auto expected_mask = canary;
                        auto expected_payload = canary;
                        if (destination < active) {
                            // Lane l exits inner epoch l+outer. Participants
                            // are then [l, active), and read_first chooses l.
                            auto bits = 0u;
                            for (auto source = destination; source < active; source++) {
                                if (source % 2u == outer) { bits |= 1u << source; }
                            }
                            expected_mask = luisa::make_uint4(bits, 0u, 0u, 0u);
                            auto iteration = destination + outer;
                            expected_payload = luisa::make_uint4(destination + 1u, iteration + 17u, outer + 29u,
                                                                 100u * (outer + 1u) + 3u * destination + 5u * iteration);
                        }
                        auto offset = 17u + outer * 2u * width + destination;
                        compare(result[offset], expected_mask, destination, outer, "active mask", reported_mask);
                        compare(result[offset + width], expected_payload, destination, outer, "read-first payload", reported_payload);
                    }
                }
                for (auto i = 0u; i < 17u; i++) {
                    compare(result[i], canary, i, 0u, "prefix canary", reported_canary);
                    compare(result[17u + 4u * width + i], canary, i, 0u, "suffix canary", reported_canary);
                }
            }
        }
    }
    CHECK(all_correct);
    return true;
}

[[nodiscard]] bool run_cohort_collective_exit_values() {
    auto all_correct = true;
    for (auto width : {2u, 4u, 8u, 16u}) {
        xir::Module module;
        auto kernel = module.create_kernel();
        kernel->set_block_size(luisa::make_uint3(32u, 1u, 1u));
        auto type = Type::of<uint32_t>();
        auto output = kernel->create_resource_argument(Type::buffer(type));
        auto entry_block = kernel->create_body_block();
        auto first_header = kernel->create_basic_block();
        auto first_latch = kernel->create_basic_block();
        auto between = kernel->create_basic_block();
        auto second_header = kernel->create_basic_block();
        auto second_latch = kernel->create_basic_block();
        auto exit = kernel->create_basic_block();
        auto constant = [&](uint32_t value) { return module.create_constant(type, &value); };
        auto lane = module.create_warp_lane_id();
        xir::XIRBuilder builder;
        auto add = [&](xir::Value *a, xir::Value *b) { return builder.call(type, xir::ArithmeticOp::BINARY_ADD, {a, b}); };
        builder.set_insertion_point(entry_block);
        builder.br(first_header);
        builder.set_insertion_point(first_header);
        auto first_iteration = builder.phi(type, {{constant(0u), entry_block}});
        auto population = builder.call(type, xir::ThreadGroupOp::WARP_ACTIVE_SUM, {constant(1u)});
        population->set_name("first_loop_population");
        builder.cond_br(builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS, {first_iteration, lane}), first_latch, between);
        builder.set_insertion_point(first_latch);
        first_iteration->add_incoming(add(first_iteration, constant(1u)), first_latch);
        builder.br(first_header);
        builder.set_insertion_point(between);
        // Observe the escaped collective directly, independently of the
        // READ_LANE optimization and the second loop's recurrence metadata.
        builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output, lane, population});
        builder.br(second_header);
        builder.set_insertion_point(second_header);
        auto second_iteration = builder.phi(type, {{population, between}});
        auto sum = builder.phi(type, {{constant(0u), between}});
        second_iteration->set_name("mixed_epoch_start_iv");
        builder.cond_br(builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS, {second_iteration, constant(width + 1u)}), second_latch, exit);
        builder.set_insertion_point(second_latch);
        auto source = builder.call(type, xir::ArithmeticOp::BINARY_SUB, {second_iteration, constant(1u)});
        auto payload = add(add(constant(100u), lane), builder.call(type, xir::ArithmeticOp::BINARY_MUL, {constant(10u), second_iteration}));
        auto read = builder.call(type, xir::ThreadGroupOp::WARP_READ_LANE, {payload, source});
        read->set_name("mixed_epoch_loop_read");
        sum->add_incoming(add(sum, read), second_latch);
        second_iteration->add_incoming(add(second_iteration, constant(1u)), second_latch);
        builder.br(second_header);
        builder.set_insertion_point(exit);
        builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output, add(lane, constant(width)), sum});
        builder.return_void();
        CHECK(xir::xir_verify_module(&module).succeeded());

        for (auto enabled : {false, true}) {
            ScopedEnvironmentVariable disable{"LUISA_SIMD_DISABLE_UNIFORM_READ_LANE", enabled ? nullptr : "1"};
            auto compiled = compile_fallback_kernel(kernel, width, "cohort_collective_exit", false, true, true, false, 1u, false, false, true);
            if (!compiled.succeeded()) {
                for (auto &error : compiled.diagnostics) { std::cerr << error << '\n'; }
                return false;
            }
            using Entry = void(const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
            auto entry = reinterpret_cast<Entry *>(compiled.entry);
            CHECK(entry != nullptr);
            auto reported_exit = false;
            auto reported_sum = false;
            auto reported_canary = false;
            for (auto active = 0u; active <= width; active++) {
                constexpr auto canary = uint32_t{0x731badf0u};
                std::vector<uint32_t> result(2u * width + 34u, canary);
                std::vector<uint32_t> starts(width, 0u), sums(width, 0u);
                for (auto destination = 0u; destination < active; destination++) {
                    // At header epoch r, lanes [r, active) participate and
                    // lane r exits. Its retained population is active-r.
                    starts[destination] = active - destination;
                }
                // Independent SIMT-round oracle, not the disabled compiler's
                // result: both source and destination must still participate.
                for (auto round = 0u; round <= width; round++) {
                    for (auto destination = 0u; destination < active; destination++) {
                        auto iteration = starts[destination] + round;
                        if (iteration >= width + 1u) { continue; }
                        auto source_lane = iteration - 1u;
                        if (source_lane < active && starts[source_lane] + round < width + 1u) {
                            sums[destination] += 100u + source_lane + 10u * (starts[source_lane] + round);
                        }
                    }
                }
                alignas(16) std::array<FallbackHostBufferView, 1u> arguments{
                    FallbackHostBufferView{result.data() + 17u, 2u * width * sizeof(uint32_t)}};
                auto config = launch_1d(active, 32u);
                entry(arguments.data(), nullptr, &config, active);
                auto compare = [&](uint32_t actual, uint32_t expected, uint32_t destination, const char *stage, bool &reported) {
                    if (actual != expected) {
                        all_correct = false;
                        if (!reported) {
                            std::cerr << "cohort exit oracle: stage=" << stage << ", width=" << width
                                      << ", enabled=" << enabled << ", active=" << active << ", lane=" << destination
                                      << ", actual=" << actual << ", expected=" << expected
                                      << ", direct=" << compiled.direct_control_flow << '\n';
                            reported = true;
                        }
                    }
                };
                for (auto destination = 0u; destination < width; destination++) {
                    compare(result[17u + destination], destination < active ? starts[destination] : canary, destination, "escaped population", reported_exit);
                    compare(result[17u + width + destination], destination < active ? sums[destination] : canary, destination, "second loop sum", reported_sum);
                }
                for (auto i = 0u; i < 17u; i++) {
                    compare(result[i], canary, i, "prefix canary", reported_canary);
                    compare(result[17u + 2u * width + i], canary, i, "suffix canary", reported_canary);
                }
            }
        }
    }
    CHECK(all_correct);
    return true;
}

[[nodiscard]] bool run_uniform_read_lane_use_sites() {
    for (auto width : {2u, 4u, 8u, 16u}) {
        for (auto variant : {0u, 1u, 2u}) {
            // Uniform starts with fixed/varying bounds are equal within each
            // loop cohort. Varying starts and post-exit indices are not.
            Kernel1D kernel = [width, variant](BufferUInt flags, BufferUInt output) noexcept {
                set_block_size(32u, 1u, 1u);
                auto lane = warp_lane_id();
                UInt seed = 100u * (lane + 1u);
                $if (flags.read(lane) != 0u) { seed += 7u; };
                UInt iteration = 0u;
                UInt limit = width + 2u;
                if (variant == 1u) { limit -= lane % 5u; }
                if (variant == 2u) { iteration = lane % 3u; }
                UInt sum = 0u;
                $while (iteration < limit) {
                    sum += warp_read_lane(seed + iteration, iteration);
                    iteration += 1u;
                };
                output.write(lane, sum);
                output.write(width + lane, warp_read_lane(seed + iteration, iteration % width));
            };
            std::vector<uint32_t> oracle;
            for (auto enabled : {false, true}) {
                ScopedEnvironmentVariable disable{"LUISA_SIMD_DISABLE_UNIFORM_READ_LANE", enabled ? nullptr : "1"};
                auto compiled = compile_fallback_kernel(kernel.function()->function(), width, "uniform_read_lane_use", false, true);
                if (!compiled.succeeded()) {
                    for (auto &error : compiled.diagnostics) { std::cerr << error << '\n'; }
                    return false;
                }
                if (variant != 2u) {
                    auto has_source_fact = compiled.llvm_ir.find("warp.source.uniform") != std::string::npos;
                    auto has_broadcast = compiled.llvm_ir.find("warp.broadcast.read") != std::string::npos;
                    if (has_source_fact != enabled || has_broadcast != enabled) {
                        std::cerr << "uniform read-lane IR shape: width=" << width << ", variant=" << variant
                                  << ", enabled=" << enabled << ", direct=" << compiled.direct_control_flow
                                  << ", source_fact=" << has_source_fact << ", broadcast=" << has_broadcast
                                  << ", schedule_blocks=" << compiled.schedule_block_count
                                  << ", pre_jit_ir_bytes=" << compiled.llvm_ir.size() << '\n';
                        // Preserve actual pre-JIT evidence on a shape failure,
                        // without an unbounded generated-module log dump.
                        auto ir = luisa::string_view{compiled.llvm_ir};
                        constexpr auto prefix_limit = size_t{64u * 1024u};
                        std::cerr << ir.substr(0u, prefix_limit);
                        if (ir.size() > prefix_limit) {
                            auto suffix_size = std::min(size_t{16u * 1024u}, ir.size() - prefix_limit);
                            std::cerr << "\n[pre-JIT IR middle omitted: " << ir.size() - prefix_limit - suffix_size << " bytes]\n"
                                      << ir.substr(ir.size() - suffix_size);
                        }
                    }
                    CHECK((compiled.llvm_ir.find("warp.source.uniform") != std::string::npos) == enabled);
                    CHECK((compiled.llvm_ir.find("warp.broadcast.read") != std::string::npos) == enabled);
                }
                using Entry = void(const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
                auto entry = reinterpret_cast<Entry *>(compiled.entry);
                CHECK(entry != nullptr);
                auto visit = size_t{0u};
                for (auto active = 0u; active <= width; active++) {
                    for (auto pattern = 0u; pattern < 3u; pattern++) {
                        std::vector<uint32_t> flags(width), result(2u * width + 34u, 731u);
                        std::vector<uint32_t> starts(width), limits(width), seeds(width), sums(width, 0u);
                        for (auto lane = 0u; lane < width; lane++) {
                            flags[lane] = pattern == 2u || (pattern == 1u && (lane & 1u));
                            starts[lane] = variant == 2u ? lane % 3u : 0u;
                            limits[lane] = width + 2u - (variant == 1u ? lane % 5u : 0u);
                            seeds[lane] = 100u * (lane + 1u) + (flags[lane] ? 7u : 0u);
                        }
                        // Independent SIMT epoch oracle. Source and
                        // destination must both participate in this round;
                        // loop exits reconverge only after all rounds finish.
                        for (auto round = 0u; round < width + 2u; round++) {
                            for (auto lane = 0u; lane < active; lane++) {
                                auto index = starts[lane] + round;
                                if (index < limits[lane] && index < active && starts[index] + round < limits[index]) {
                                    sums[lane] += seeds[index] + starts[index] + round;
                                }
                            }
                        }
                        alignas(16) std::array<FallbackHostBufferView, 2u> arguments{
                            FallbackHostBufferView{flags.data(), width * sizeof(uint32_t)},
                            FallbackHostBufferView{result.data() + 17u, 2u * width * sizeof(uint32_t)}};
                        auto config = launch_1d(active, 32u);
                        entry(arguments.data(), nullptr, &config, active);
                        for (auto lane = 0u; lane < width; lane++) {
                            auto source = limits[lane] % width;
                            auto exit_value = source < active ? seeds[source] + limits[source] : 0u;
                            CHECK(result[17u + lane] == (lane < active ? sums[lane] : 731u));
                            CHECK(result[17u + width + lane] == (lane < active ? exit_value : 731u));
                            if (!enabled) {
                                oracle.emplace_back(result[17u + lane]);
                                oracle.emplace_back(result[17u + width + lane]);
                            } else {
                                CHECK(result[17u + lane] == oracle[visit++]);
                                CHECK(result[17u + width + lane] == oracle[visit++]);
                            }
                        }
                        for (auto i = 0u; i < 17u; i++) {
                            CHECK(result[i] == 731u && result[17u + 2u * width + i] == 731u);
                        }
                    }
                }
            }
        }
    }
    return true;
}

template<typename T>
[[nodiscard]] bool run_byte_private_accesses() {
    static_assert(std::is_same_v<T, bool> || std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>);
    ScopedEnvironmentVariable effects{"LUISA_SIMD_ENABLE_PREDICATED_MEMORY_EFFECTS", "1"};
    ScopedEnvironmentVariable cohort_default{"LUISA_SIMD_ENABLE_COHORT_PRIVATE_ACCESS", nullptr};
    auto encode = [](int32_t value) noexcept {
        if constexpr (std::is_same_v<T, bool>) {
            return static_cast<uint8_t>(value != 0);
        } else {
            return static_cast<uint8_t>(value);
        }
    };
    auto decode = [](uint8_t value) noexcept {
        if constexpr (std::is_same_v<T, bool>) {
            return static_cast<int32_t>(value != 0u);
        } else if constexpr (std::is_same_v<T, int8_t>) {
            return static_cast<int32_t>(value) - (value >= 128u ? 256 : 0);
        } else {
            return static_cast<int32_t>(value);
        }
    };
    for (auto width : {2u, 4u, 8u, 16u}) {
        xir::Module module;
        auto kernel = module.create_kernel();
        kernel->set_block_size(luisa::make_uint3(32u, 1u, 1u));
        auto type = Type::of<T>();
        auto index_type = Type::of<uint32_t>();
        auto integer_type = Type::of<int32_t>();
        auto flags = kernel->create_resource_argument(Type::buffer(index_type));
        auto output = kernel->create_resource_argument(Type::buffer(integer_type));
        auto entry_block = kernel->create_body_block();
        auto arm = kernel->create_basic_block();
        auto merge = kernel->create_basic_block();
        auto header = kernel->create_basic_block();
        auto body = kernel->create_basic_block();
        auto exit = kernel->create_basic_block();
        xir::XIRBuilder builder;
        auto constant = [&](auto value) { return module.create_constant(Type::of<decltype(value)>(), &value); };
        auto alu = [&](const Type *t, xir::ArithmeticOp op, xir::Value *a, xir::Value *b) {
            return builder.call(t, op, {a, b});
        };
        builder.set_insertion_point(entry_block);
        auto lane = module.create_warp_lane_id();
        auto lane_integer = builder.static_cast_if_necessary(integer_type, lane);
        auto payload = [&](int32_t scale, int32_t bias) {
            return alu(integer_type, xir::ArithmeticOp::BINARY_ADD,
                       alu(integer_type, xir::ArithmeticOp::BINARY_MUL, lane_integer, constant(scale)), constant(bias));
        };
        auto storage = builder.alloca_local(Type::array(type, 17u));
        auto store = [&](xir::Value *slot, xir::Value *value) {
            auto pointer = builder.gep(type, storage, {slot});
            builder.store(pointer, builder.static_cast_if_necessary(type, value));
            return pointer;
        };
        auto write_output = [&](uint32_t field, xir::Value *value) {
            auto index = alu(index_type, xir::ArithmeticOp::BINARY_ADD, lane, constant(field * width));
            builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output, index, builder.static_cast_if_necessary(integer_type, value)});
        };
        // Only these exit-observable slots need initialization. Slot 15 is
        // written inside a non-prefix cohort, leaving genuine 0xa5 bytes in
        // the other lanes for the host workspace oracle to inspect.
        store(constant(2u), payload(0, 0));
        store(constant(3u), payload(0, 1));
        auto initial = store(constant(16u), payload(7, -40));
        write_output(0u, builder.load(type, initial));
        auto flag = builder.call(index_type, xir::ResourceReadOp::BUFFER_READ, {flags, lane});
        builder.cond_br(alu(Type::of<bool>(), xir::ArithmeticOp::BINARY_NOT_EQUAL, flag, constant(0u)), arm, merge);
        builder.set_insertion_point(arm);
        auto fixed = store(constant(15u), payload(5, -20));
        write_output(1u, builder.load(type, fixed));
        auto varying = store(lane, payload(3, -19));
        write_output(2u, builder.load(type, varying));
        auto first = builder.call(index_type, xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE, {lane});
        auto cohort = store(first, payload(1, -7));
        write_output(3u, builder.load(type, cohort));
        builder.br(merge);
        builder.set_insertion_point(merge);
        auto limit = alu(index_type, xir::ArithmeticOp::BINARY_ADD,
                         alu(index_type, xir::ArithmeticOp::BINARY_MOD, lane, constant(5u)), constant(1u));
        builder.br(header);
        builder.set_insertion_point(header);
        auto iteration = builder.phi(index_type, {{constant(0u), merge}});
        auto sum = builder.phi(integer_type, {{constant(int32_t{0}), merge}});
        auto population = builder.call(index_type, xir::ThreadGroupOp::WARP_ACTIVE_SUM, {constant(1u)});
        builder.cond_br(alu(Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS, iteration, limit), body, exit);
        builder.set_insertion_point(body);
        auto slot = alu(index_type, xir::ArithmeticOp::BINARY_ADD,
                        alu(index_type, xir::ArithmeticOp::BINARY_MUL, iteration, constant(2u)), constant(1u));
        auto value = alu(integer_type, xir::ArithmeticOp::BINARY_ADD,
                         payload(3, -25), builder.static_cast_if_necessary(integer_type, iteration));
        auto loop_pointer = store(slot, value);
        auto loaded = builder.static_cast_if_necessary(integer_type, builder.load(type, loop_pointer));
        sum->add_incoming(alu(integer_type, xir::ArithmeticOp::BINARY_ADD, sum, loaded), body);
        iteration->add_incoming(alu(index_type, xir::ArithmeticOp::BINARY_ADD, iteration, constant(1u)), body);
        builder.br(header);
        builder.set_insertion_point(exit);
        // The header collective leaves at different epochs. Its derived
        // index must keep per-lane snapshots, not pick one first-active slot.
        auto exit_slot = alu(index_type, xir::ArithmeticOp::BINARY_ADD, constant(2u),
                             alu(index_type, xir::ArithmeticOp::BINARY_BIT_AND, population, constant(1u)));
        write_output(4u, sum);
        write_output(5u, builder.load(type, builder.gep(type, storage, {exit_slot})));
        builder.return_void();
        CHECK(xir::xir_verify_module(&module).succeeded());

        std::vector<int32_t> lane_wise_oracle;
        auto gathered_byte_reads = size_t{0u};
        std::pair<size_t, size_t> without_loop_cohorts;
        // 0: lane-major gather/scatter; 1: interleaved gather/scatter;
        // 2: contiguous private accesses without recurrence inference;
        // 3: contiguous accesses plus the production cohort-index analysis.
        for (auto mode : {0u, 1u, 2u, 3u}) {
            ScopedEnvironmentVariable disable_cohort{"LUISA_SIMD_DISABLE_COHORT_PRIVATE_ACCESS", mode == 2u ? "1" : nullptr};
            auto compiled = compile_fallback_kernel(kernel, width, "byte_private_accesses", false, true, true, false, 1u, false, false, true, 1u, mode != 0u, mode >= 2u);
            if (!compiled.succeeded()) {
                for (auto &error : compiled.diagnostics) { std::cerr << error << '\n'; }
                return false;
            }
            CHECK(compiled.interleaved_private_arrays == (mode == 0u ? 0u : 1u));
            CHECK(compiled.private_workspace_size == size_t{17u} * width);
            CHECK((compiled.contiguous_private_read_count != 0u) == (mode >= 2u));
            CHECK((compiled.contiguous_private_write_count != 0u) == (mode >= 2u));
            if (mode == 2u) {
                without_loop_cohorts = {compiled.contiguous_private_read_count, compiled.contiguous_private_write_count};
            } else if (mode == 3u) {
                CHECK(compiled.contiguous_private_read_count > without_loop_cohorts.first);
                CHECK(compiled.contiguous_private_write_count > without_loop_cohorts.second);
            }
            auto byte_lanes = "<" + std::to_string(width) + " x i8>";
            auto bool_lanes = "<" + std::to_string(width) + " x i1>";
            auto gather = "@llvm.masked.gather.v" + std::to_string(width) + "i8";
            auto gather_count = size_t{0u};
            for (auto pos = compiled.llvm_ir.find(gather); pos != std::string::npos; pos = compiled.llvm_ir.find(gather, pos + gather.size())) { gather_count++; }
            if (mode == 1u) {
                gathered_byte_reads = gather_count;
            } else if (mode >= 2u) {
                CHECK(gather_count < gathered_byte_reads);
                CHECK(compiled.llvm_ir.find("private.contiguous.load = load " + byte_lanes) != std::string::npos);
            }
            // Scheduler mask spills may themselves store i1 vectors. Check
            // the private address operands, not unrelated mask-state memory.
            for (auto begin = size_t{0u}; begin < compiled.llvm_ir.size();) {
                auto end = compiled.llvm_ir.find('\n', begin);
                if (end == std::string::npos) { end = compiled.llvm_ir.size(); }
                auto line = luisa::string_view{compiled.llvm_ir}.substr(begin, end - begin);
                if (line.find("private.contiguous.") != luisa::string_view::npos &&
                    (line.find("load ") != luisa::string_view::npos || line.find("store ") != luisa::string_view::npos)) {
                    CHECK(line.find(byte_lanes) != luisa::string_view::npos);
                    CHECK(line.find(bool_lanes) == luisa::string_view::npos);
                }
                begin = end + 1u;
            }
            struct alignas(64) Chunk {
                std::byte bytes[64];
            };
            std::vector<Chunk> workspace((compiled.private_workspace_size + 63u) / 64u + 2u);
            auto memory = reinterpret_cast<std::byte *>(workspace.data());
            using Entry = void(const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
            auto entry = reinterpret_cast<Entry *>(compiled.entry);
            CHECK(entry != nullptr);
            auto visit = size_t{0u};
            for (auto active = 0u; active <= width; active++) {
                for (auto pattern = 0u; pattern < 4u; pattern++) {
                    std::vector<uint32_t> mask(width);
                    auto first_lane = width;
                    for (auto l = 0u; l < width; l++) {
                        mask[l] = pattern == 3u || (pattern == 1u && (l & 1u)) || (pattern == 2u && !(l & 1u));
                        if (l < active && mask[l]) { first_lane = std::min(first_lane, l); }
                    }
                    std::vector<int32_t> result(6u * width + 34u, 731);
                    auto expected_output = result;
                    std::vector<std::byte> expected(workspace.size() * sizeof(Chunk), std::byte{0xa5});
                    for (auto l = 0u; l < active; l++) {
                        std::array<uint8_t, 17u> cells;
                        cells.fill(0xa5u);
                        auto lane_int = static_cast<int32_t>(l);
                        cells[2u] = encode(0);
                        cells[3u] = encode(1);
                        cells[16u] = encode(7 * lane_int - 40);
                        expected_output[17u + l] = decode(cells[16u]);
                        if (mask[l]) {
                            cells[15u] = encode(5 * lane_int - 20);
                            expected_output[17u + width + l] = decode(cells[15u]);
                            cells[l] = encode(3 * lane_int - 19);
                            expected_output[17u + 2u * width + l] = decode(cells[l]);
                            cells[first_lane] = encode(lane_int - 7);
                            expected_output[17u + 3u * width + l] = decode(cells[first_lane]);
                        }
                        auto limit_value = l % 5u + 1u;
                        auto expected_sum = int32_t{0};
                        for (auto i = 0u; i < limit_value; i++) {
                            auto q = 2u * i + 1u;
                            cells[q] = encode(3 * lane_int + static_cast<int32_t>(i) - 25);
                            expected_sum += decode(cells[q]);
                        }
                        auto exit_population = 0u;
                        for (auto other = 0u; other < active; other++) { exit_population += other % 5u + 1u >= limit_value; }
                        expected_output[17u + 4u * width + l] = expected_sum;
                        expected_output[17u + 5u * width + l] = decode(cells[2u + (exit_population & 1u)]);
                        for (auto q = 0u; q < 17u; q++) {
                            auto offset = mode == 0u ? l * 17u + q : q * width + l;
                            expected[64u + offset] = static_cast<std::byte>(cells[q]);
                        }
                    }
                    alignas(16) std::array<FallbackHostBufferView, 2u> arguments{
                        FallbackHostBufferView{mask.data(), width * sizeof(uint32_t)},
                        FallbackHostBufferView{result.data() + 17u, 6u * width * sizeof(int32_t)}};
                    std::memset(memory, 0xa5, workspace.size() * sizeof(Chunk));
                    auto config = launch_1d(active, 32u);
                    config.private_workspace = memory + 64u;
                    entry(arguments.data(), nullptr, &config, active);
                    CHECK(result == expected_output);
                    // The kernel's address tree stays closed. This byte-level
                    // observation is through the host-owned packet workspace
                    // ABI after execution, never a kernel-side escaping alias
                    // or a comparison through potentially noncanonical bools.
                    CHECK(std::memcmp(memory, expected.data(), expected.size()) == 0);
                    for (auto value : result) {
                        if (mode == 0u) {
                            lane_wise_oracle.emplace_back(value);
                        } else {
                            CHECK(value == lane_wise_oracle[visit++]);
                        }
                    }
                }
            }
        }
    }
    return true;
}

template<typename T>
[[nodiscard]] bool run_cohort_private_loop_accesses() {
    ScopedEnvironmentVariable effects{"LUISA_SIMD_ENABLE_PREDICATED_MEMORY_EFFECTS", "1"};
    // Exercise the production default; the explicit DISABLE arm below is
    // still the independent lane-wise private-access oracle.
    ScopedEnvironmentVariable enable{"LUISA_SIMD_ENABLE_COHORT_PRIVATE_ACCESS", nullptr};
    for (auto width : {2u, 4u, 8u, 16u}) {
        // Varying bounds retain equality inside the current loop cohort,
        // but not after exit. Cross-block handles and varying starts must
        // retain their original lane-wise address representation.
        for (auto variant : {0u, 1u, 2u, 3u}) {
            xir::Module module;
            auto kernel = module.create_kernel();
            kernel->set_block_size(luisa::make_uint3(32u, 1u, 1u));
            auto type = Type::of<T>();
            auto index_type = Type::of<uint32_t>();
            auto flags = kernel->create_resource_argument(Type::buffer(index_type));
            auto output = kernel->create_resource_argument(Type::buffer(type));
            auto entry_block = kernel->create_body_block();
            auto initial_arm = kernel->create_basic_block();
            auto merge = kernel->create_basic_block();
            auto header = kernel->create_basic_block();
            auto body = kernel->create_basic_block();
            auto access = kernel->create_basic_block();
            auto latch = kernel->create_basic_block();
            auto exit = kernel->create_basic_block();
            xir::XIRBuilder builder;
            auto constant = [&](auto value) { return module.create_constant(Type::of<decltype(value)>(), &value); };
            auto add = [&](const Type *t, xir::Value *a, xir::Value *b) { return builder.call(t, xir::ArithmeticOp::BINARY_ADD, {a, b}); };
            builder.set_insertion_point(entry_block);
            auto lane = module.create_warp_lane_id();
            auto lane_value = builder.static_cast_if_necessary(type, lane);
            auto flag = builder.call(index_type, xir::ResourceReadOp::BUFFER_READ, {flags, lane});
            auto condition = builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_NOT_EQUAL, {flag, constant(0u)});
            auto storage = builder.alloca_local(Type::array(type, 17u));
            auto base_value = builder.call(type, xir::ArithmeticOp::BINARY_MUL, {lane_value, constant(T{100u})});
            for (auto slot = 0u; slot < 17u; slot++) {
                builder.store(builder.gep(type, storage, {constant(slot)}), add(type, base_value, constant(T{slot})));
            }
            xir::Value *start = constant(0u);
            xir::Value *limit = constant(4u);
            if (variant == 3u) { start = builder.call(index_type, xir::ArithmeticOp::BINARY_MOD, {lane, constant(3u)}); }
            if (variant == 1u) { limit = add(index_type, builder.call(index_type, xir::ArithmeticOp::BINARY_MOD, {lane, constant(5u)}), constant(1u)); }
            builder.cond_br(condition, initial_arm, merge);
            builder.set_insertion_point(initial_arm);
            builder.store(builder.gep(type, storage, {constant(16u)}), add(type, lane_value, constant(T{1000u})));
            builder.br(merge);
            builder.set_insertion_point(merge);
            builder.br(header);
            builder.set_insertion_point(header);
            auto iteration = builder.phi(index_type, {{start, merge}});
            auto sum = builder.phi(type, {{constant(T{0u}), merge}});
            builder.cond_br(builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS, {iteration, limit}), body, exit);
            builder.set_insertion_point(body);
            auto slot = add(index_type, builder.call(index_type, xir::ArithmeticOp::BINARY_MUL, {iteration, constant(2u)}), constant(1u));
            xir::GEPInst *pointer = variant == 2u ? builder.gep(type, storage, {slot}) : nullptr;
            builder.cond_br(condition, access, latch);
            builder.set_insertion_point(access);
            if (pointer == nullptr) { pointer = builder.gep(type, storage, {slot}); }
            auto updated = add(type, builder.load(type, pointer), add(type, lane_value, constant(T{1u})));
            builder.store(pointer, updated);
            auto next_sum = add(type, sum, updated);
            builder.br(latch);
            builder.set_insertion_point(latch);
            auto carried = builder.phi(type, {{sum, body}, {next_sum, access}});
            sum->add_incoming(carried, latch);
            iteration->add_incoming(add(index_type, iteration, constant(1u)), latch);
            builder.br(header);
            builder.set_insertion_point(exit);
            // Distinct exit epochs produce different even slots for variant
            // 1. No common-index fact may escape to this use after the loop.
            auto exit_slot = builder.call(index_type, xir::ArithmeticOp::BINARY_MUL, {iteration, constant(2u)});
            auto exit_value = builder.load(type, builder.gep(type, storage, {exit_slot}));
            builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output, lane, sum});
            builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output, add(index_type, lane, constant(width)), exit_value});
            builder.return_void();
            CHECK(xir::xir_verify_module(&module).succeeded());

            std::pair<size_t, size_t> old_access_counts;
            for (auto enabled : {false, true}) {
                ScopedEnvironmentVariable disable{"LUISA_SIMD_DISABLE_COHORT_PRIVATE_ACCESS", enabled ? nullptr : "1"};
                auto compiled = compile_fallback_kernel(kernel, width, "cohort_private_loop", false, true, true, false, 1u, false, false, true, 1u, true, true);
                if (!compiled.succeeded()) {
                    for (auto &error : compiled.diagnostics) { std::cerr << error << '\n'; }
                    return false;
                }
                CHECK(compiled.direct_control_flow == (variant == 0u || variant == 2u));
                CHECK(compiled.private_workspace_size == size_t{17u} * width * sizeof(T));
                if (!enabled) {
                    old_access_counts = {compiled.contiguous_private_read_count, compiled.contiguous_private_write_count};
                } else if (variant <= 1u) {
                    CHECK(compiled.contiguous_private_read_count > old_access_counts.first);
                    CHECK(compiled.contiguous_private_write_count > old_access_counts.second);
                } else {
                    CHECK(compiled.contiguous_private_read_count == old_access_counts.first);
                    CHECK(compiled.contiguous_private_write_count == old_access_counts.second);
                }
                struct alignas(64) Chunk {
                    std::byte bytes[64];
                };
                std::vector<Chunk> workspace((compiled.private_workspace_size + 63u) / 64u + 2u);
                auto memory = reinterpret_cast<std::byte *>(workspace.data());
                using Entry = void(const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
                auto entry = reinterpret_cast<Entry *>(compiled.entry);
                CHECK(entry != nullptr);
                for (auto active = 0u; active <= width; active++) {
                    for (auto pattern = 0u; pattern < 4u; pattern++) {
                        std::vector<uint32_t> mask(width);
                        std::vector<T> result(2u * width + 34u, T{731u});
                        for (auto lane = 0u; lane < width; lane++) {
                            mask[lane] = pattern == 3u || (pattern == 1u && (lane & 1u)) || (pattern == 2u && !(lane & 1u));
                        }
                        alignas(16) std::array<FallbackHostBufferView, 2u> arguments{
                            FallbackHostBufferView{mask.data(), width * sizeof(uint32_t)},
                            FallbackHostBufferView{result.data() + 17u, 2u * width * sizeof(T)}};
                        std::memset(memory, 0xa5, workspace.size() * sizeof(Chunk));
                        auto config = launch_1d(active, 32u);
                        config.private_workspace = memory + 64u;
                        entry(arguments.data(), nullptr, &config, active);
                        for (auto lane = 0u; lane < width; lane++) {
                            auto begin = variant == 3u ? lane % 3u : 0u;
                            auto end = variant == 1u ? lane % 5u + 1u : 4u;
                            auto sum = T{0u};
                            if (mask[lane]) {
                                for (auto i = begin; i < end; i++) { sum += T{100u * lane + 2u * i + 1u + lane + 1u}; }
                            }
                            CHECK(result[17u + lane] == (lane < active ? sum : T{731u}));
                            CHECK(result[17u + width + lane] == (lane < active ? T{100u * lane + 2u * end} : T{731u}));
                            for (auto slot = 0u; slot < 17u; slot++) {
                                T expected;
                                std::memset(&expected, 0xa5, sizeof(T));
                                if (lane < active) {
                                    expected = T{100u * lane + slot};
                                    if (mask[lane] && slot == 16u) { expected = T{1000u + lane}; }
                                    if (mask[lane] && (slot & 1u) && slot / 2u >= begin && slot / 2u < end) { expected += T{lane + 1u}; }
                                }
                                T actual;
                                std::memcpy(&actual, memory + 64u + (slot * width + lane) * sizeof(T), sizeof(T));
                                CHECK(actual == expected);
                            }
                        }
                        for (auto i = 0u; i < 17u; i++) {
                            CHECK(result[i] == T{731u} && result[17u + 2u * width + i] == T{731u});
                        }
                        for (auto i = size_t{0u}; i < 64u; i++) {
                            CHECK(memory[i] == std::byte{0xa5});
                            CHECK(memory[64u + compiled.private_workspace_size + i] == std::byte{0xa5});
                        }
                    }
                }
            }
        }
    }
    return true;
}

[[nodiscard]] bool run_predicated_private_memory_effects() {
    // Check the production default, with explicit DISABLE below retaining the
    // scheduler oracle even if this executable inherits an experimental flag.
    ScopedEnvironmentVariable enable{"LUISA_SIMD_ENABLE_PREDICATED_MEMORY_EFFECTS", nullptr};
    for (auto width : {2u, 4u, 8u, 16u}) {
        for (auto variant : {0u, 1u, 2u}) {
            xir::Module module;
            auto kernel = module.create_kernel();
            kernel->set_block_size(luisa::make_uint3(32u, 1u, 1u));
            auto type = Type::of<uint32_t>();
            auto flags = kernel->create_resource_argument(Type::buffer(type));
            auto input = kernel->create_resource_argument(Type::buffer(type));
            auto tail_output = kernel->create_resource_argument(Type::buffer(type));
            auto output = kernel->create_resource_argument(Type::buffer(type));
            auto entry_block = kernel->create_body_block();
            auto arm = kernel->create_basic_block();
            auto merge = kernel->create_basic_block();
            auto header = kernel->create_basic_block();
            auto body = kernel->create_basic_block();
            auto exit = kernel->create_basic_block();
            xir::XIRBuilder builder;
            auto constant = [&](uint32_t value) { return module.create_constant(type, &value); };
            auto alu = [&](xir::ArithmeticOp op, xir::Value *a, xir::Value *b) {
                return builder.call(type, op, {a, b});
            };
            builder.set_insertion_point(entry_block);
            auto index = alu(xir::ArithmeticOp::EXTRACT, module.create_dispatch_id(), constant(0u));
            auto storage = builder.alloca_local(Type::array(type, 17u));
            auto pointer = builder.gep(type, storage, {constant(16u)});
            auto initial = alu(xir::ArithmeticOp::BINARY_ADD, index, constant(10u));
            builder.store(pointer, initial);
            auto flag = builder.call(type, xir::ResourceReadOp::BUFFER_READ, {flags, index});
            auto condition = builder.call(Type::of<bool>(), variant == 1u ? xir::ArithmeticOp::BINARY_EQUAL : xir::ArithmeticOp::BINARY_NOT_EQUAL, {flag, constant(0u)});
            builder.cond_br(condition, variant == 1u ? merge : arm, variant == 1u ? arm : merge);
            builder.set_insertion_point(arm);
            // Lane zero forms UINT_MAX. An empty arm additionally receives
            // null input/output buffers. Neither memory effect may execute.
            auto address = alu(xir::ArithmeticOp::BINARY_SUB, index, constant(1u));
            auto loaded = builder.call(type, xir::ResourceReadOp::BUFFER_READ, {input, address});
            auto value = alu(xir::ArithmeticOp::BINARY_MUL, loaded, constant(2u));
            auto arm_pointer = builder.gep(type, storage, {constant(16u)});
            builder.store(arm_pointer, value);
            auto saved = builder.load(type, arm_pointer);
            builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {tail_output, address, saved});
            builder.br(merge);
            builder.set_insertion_point(merge);
            auto carried = builder.phi(type, {{initial, entry_block}, {saved, arm}});
            xir::Value *limit = constant(3u);
            if (variant == 2u) {
                limit = alu(xir::ArithmeticOp::BINARY_ADD, alu(xir::ArithmeticOp::BINARY_MOD, index, constant(3u)), constant(1u));
            }
            builder.br(header);
            builder.set_insertion_point(header);
            auto iteration = builder.phi(type, {{constant(0u), merge}});
            auto sum = builder.phi(type, {{carried, merge}});
            auto loop_condition = builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS, {iteration, limit});
            builder.cond_br(loop_condition, body, exit);
            builder.set_insertion_point(body);
            iteration->add_incoming(alu(xir::ArithmeticOp::BINARY_ADD, iteration, constant(1u)), body);
            sum->add_incoming(alu(xir::ArithmeticOp::BINARY_ADD, sum, index), body);
            builder.br(header);
            builder.set_insertion_point(exit);
            builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output, index, sum});
            builder.return_void();
            CHECK(xir::xir_verify_module(&module).succeeded());

            std::vector<uint32_t> oracle;
            for (auto enabled : {false, true}) {
                ScopedEnvironmentVariable disable{"LUISA_SIMD_DISABLE_PREDICATED_MEMORY_EFFECTS", enabled ? nullptr : "1"};
                auto compiled = compile_fallback_kernel(kernel, width, "private_memory_triangle", false, true, true, false, 1u, false, false, true, 1u, true, true);
                if (!compiled.succeeded()) {
                    for (auto &error : compiled.diagnostics) { std::cerr << error << '\n'; }
                    return false;
                }
                CHECK(compiled.direct_control_flow == (enabled && variant != 2u));
                CHECK(compiled.private_workspace_size == size_t{17u} * width * sizeof(uint32_t));
                struct alignas(64) Chunk {
                    std::byte bytes[64];
                };
                std::vector<Chunk> workspace((compiled.private_workspace_size + 63u) / 64u + 2u);
                auto memory = reinterpret_cast<std::byte *>(workspace.data());
                using Entry = void(const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
                auto entry = reinterpret_cast<Entry *>(compiled.entry);
                CHECK(entry != nullptr);
                auto visit = size_t{0u};
                for (auto active = 0u; active <= width; active++) {
                    for (auto pattern = 0u; pattern < 4u; pattern++) {
                        std::vector<uint32_t> mask(width), data(width), result(width + 34u, 731u), tail(width + 34u, 731u);
                        for (auto lane = 0u; lane < width; lane++) {
                            mask[lane] = lane != 0u && (pattern == 3u || (pattern == 1u && (lane & 1u)) || (pattern == 2u && !(lane & 1u)));
                            data[lane] = lane * 11u + 5u;
                        }
                        alignas(16) std::array<FallbackHostBufferView, 4u> arguments{
                            FallbackHostBufferView{mask.data(), width * sizeof(uint32_t)},
                            FallbackHostBufferView{pattern == 0u ? nullptr : data.data(), width * sizeof(uint32_t)},
                            FallbackHostBufferView{pattern == 0u ? nullptr : tail.data() + 17u, width * sizeof(uint32_t)},
                            FallbackHostBufferView{result.data() + 17u, width * sizeof(uint32_t)}};
                        std::memset(memory, 0xa5, workspace.size() * sizeof(Chunk));
                        auto config = launch_1d(active, 32u);
                        config.private_workspace = memory + 64u;
                        entry(arguments.data(), nullptr, &config, active);
                        for (auto lane = 0u; lane < width; lane++) {
                            auto expected = uint32_t{731u};
                            if (lane < active) {
                                auto seed = mask[lane] ? data[lane - 1u] * 2u : lane + 10u;
                                expected = seed + (variant == 2u ? lane % 3u + 1u : 3u) * lane;
                            }
                            CHECK(result[17u + lane] == expected);
                            auto next = lane + 1u;
                            CHECK(tail[17u + lane] == (next < active && mask[next] ? data[lane] * 2u : 731u));
                            if (!enabled) {
                                oracle.emplace_back(result[17u + lane]);
                            } else {
                                CHECK(result[17u + lane] == oracle[visit++]);
                            }
                        }
                        for (auto i = 0u; i < 17u; i++) {
                            CHECK(result[i] == 731u && result[17u + width + i] == 731u);
                            CHECK(tail[i] == 731u && tail[17u + width + i] == 731u);
                        }
                        for (auto i = size_t{0u}; i < 64u; i++) {
                            CHECK(memory[i] == std::byte{0xa5});
                            CHECK(memory[64u + compiled.private_workspace_size + i] == std::byte{0xa5});
                        }
                    }
                }
            }
        }
    }
    // Existing two-arm, non-prefix-mask, 32/64-bit private-byte oracles and
    // volatile/integer-division rejection tests also run with the extension.
    CHECK(run_contiguous_private_accesses<uint32_t>());
    CHECK(run_contiguous_private_accesses<uint64_t>());
    CHECK(run_ast_predicated_memory_diamond());
    return true;
}

// Return an owned Schedule after destroying the source XIR module. The native
// boundary must copy semantic metadata, not retain compiler object pointers.
[[nodiscard]] schedule::XIRToScheduleResult make_strided_mma_schedule(
    uint32_t width, bool contraction, bool strict, unsigned malformed = 0u) {
    xir::Module module;
    auto kernel = module.create_kernel();
    auto entry = kernel->create_body_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto external = module.create_external_function(nullptr);
    external->set_name("tile_strided_mma");// The name alone is never authority.
    auto terms = contraction ? 2u * width + 1u : width + 1u;
    xir::StridedMmaDescriptor descriptor{
        .output_extents = {width + 1u},
        .lhs_output_strides = {contraction ? terms : 0u},
        .rhs_output_strides = {contraction ? terms : 1u},
        .contraction_extent = terms,
        .lhs_contraction_stride = 1u,
        .rhs_contraction_stride = contraction ? 1u : width + 1u,
        .vector_width = width,
        .allow_reassociation = !strict,
        .vectorization = contraction ? xir::StridedMmaVectorization::CONTRACTION : xir::StridedMmaVectorization::OUTPUT};
    switch (malformed) {
        case 2u: descriptor.vector_width = 3u; break;
        case 5u: descriptor.rhs_output_strides[0u] = 0u; break;
        case 6u: descriptor.output_extents[0u] = 0u; break;
        case 7u: descriptor.lhs_output_strides.clear(); break;
        case 8u: descriptor.vectorization = static_cast<xir::StridedMmaVectorization>(255u); break;
        case 9u: descriptor.vectorization = xir::StridedMmaVectorization::CONTRACTION; break;
        case 13u: descriptor.lhs_contraction_stride = std::numeric_limits<uint64_t>::max(); break;
        default: break;
    }
    if (malformed != 1u) { external->create_metadata<xir::StridedMmaMD>()->descriptor = descriptor; }
    if (malformed == 15u) { external->create_metadata<xir::StridedMmaMD>()->descriptor = descriptor; }
    std::array<xir::Value *, 4u> arguments{};
    for (auto i = size_t{0u}; i < arguments.size(); i++) {
        auto scalar = malformed == 3u && i == 0u ? Type::of<int32_t>() : Type::of<float>();
        auto capacity = malformed == 4u && i == 0u ? 1u : malformed == 14u && i == 3u ? 1u :
                                                                                        256u;
        auto type = Type::array(scalar, capacity);
        if (malformed == 12u && i == 0u) {
            external->create_value_argument(type);
        } else {
            external->create_reference_argument(type);
        }
        arguments[i] = malformed == 11u && i == 0u ? builder.alloca_shared(type) : builder.alloca_local(type);
    }
    if (malformed == 10u) { arguments[3u] = arguments[2u]; }
    builder.call(nullptr, external, arguments);
    builder.return_void();
    return schedule::lower_xir_to_schedule(kernel, {.logical_warp_width = 8u});
}

[[nodiscard]] bool run_strided_mma_projection_boundary() {
    for (auto malformed = 1u; malformed <= 15u; malformed++) {
        auto result = make_strided_mma_schedule(4u, false, true, malformed);
        if (result.succeeded()) { std::cerr << "unexpected MMA admission: " << malformed << '\n'; }
        CHECK(!result.succeeded());
        CHECK(!result.diagnostics.empty());
        CHECK(diagnostics_text(result).find("strided MMA") != std::string::npos);
    }
    return true;
}

[[nodiscard]] bool run_strided_mma_codegen_boundary() {
    for (auto width : {2u, 4u, 8u}) {
        for (auto mode : {0u, 1u, 2u}) {
            auto contraction = mode == 2u;
            auto strict = mode == 0u;
            auto result = make_strided_mma_schedule(width, contraction, strict);
            if (!result.succeeded()) { std::cerr << diagnostics_text(result); }
            CHECK(result.succeeded());
            CHECK(schedule::verify(*result.function).succeeded());
            auto context = luisa::make_unique<::llvm::LLVMContext>();
            auto module = luisa::make_unique<::llvm::Module>("strided-mma-boundary", *context);
            auto codegen = lower_schedule_to_llvm(*module, *result.function, 8u, "strided_mma_entry");
            if (!codegen.succeeded()) { std::cerr << codegen.error << '\n'; }
            CHECK(codegen.succeeded());
            CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));
            CHECK(module->getFunction("tile_strided_mma") == nullptr);
            auto helpers = size_t{0u};
            for (auto &function : *module) {
                if (!function.getName().contains(".strided_mma")) { continue; }
                helpers++;
                CHECK(function.hasPrivateLinkage());
                CHECK(!function.isDeclaration());
                auto vector_multiply = false;
                auto vector_add = false;
                for (auto &block : function) {
                    for (auto &instruction : block) {
                        if (instruction.getOpcode() == ::llvm::Instruction::FMul ||
                            instruction.getOpcode() == ::llvm::Instruction::FAdd) {
                            CHECK(!instruction.getFastMathFlags().allowContract());
                            CHECK(!instruction.getFastMathFlags().allowReassoc());
                            if (instruction.getType()->isVectorTy()) {
                                vector_multiply |= instruction.getOpcode() == ::llvm::Instruction::FMul;
                                vector_add |= instruction.getOpcode() == ::llvm::Instruction::FAdd;
                            }
                        }
                    }
                }
                CHECK(vector_multiply && vector_add);
            }
            CHECK(helpers == 1u);
            // Revalidate independently at the Schedule -> LLVM boundary. An
            // intervening Schedule transform cannot forge the trusted XIR call.
            if (width != 4u || mode != 0u) { continue; }
            for (auto malformed = 0u; malformed < 9u; malformed++) {
                auto forged = *result.function;
                auto call = static_cast<schedule::Instruction *>(nullptr);
                for (auto &block : forged.blocks()) {
                    for (auto &instruction : block.instructions) {
                        if (instruction.opcode == schedule::Opcode::call) { call = &instruction; }
                    }
                }
                CHECK(call != nullptr);
                switch (malformed) {
                    case 0u: call->strided_mma.reset(); break;
                    case 1u: call->strided_mma->vector_width = 3u; break;
                    case 2u: call->strided_mma->vectorization = schedule::StridedMmaVectorization::contraction; break;
                    case 3u: call->operands[3u] = call->operands[0u]; break;
                    case 4u: forged.value(call->operands[0u])->type = Type::array(Type::of<int32_t>(), 256u); break;
                    case 5u: forged.value(call->operands[3u])->type = Type::array(Type::of<float>(), 1u); break;
                    case 6u: call->strided_mma->rhs_output_strides[0u] = 0u; break;
                    case 7u: call->strided_mma->lhs_contraction_stride = std::numeric_limits<uint64_t>::max(); break;
                    case 8u:
                        for (auto &block : forged.blocks()) {
                            for (auto &instruction : block.instructions) {
                                if (instruction.result == call->operands[0u]) {
                                    instruction.source_op = static_cast<uint32_t>(xir::AllocaOp::SHARED);
                                }
                            }
                        }
                        break;
                }
                auto rejected_module = luisa::make_unique<::llvm::Module>("forged-strided-mma", *context);
                auto rejected = lower_schedule_to_llvm(*rejected_module, forged, 8u, "forged_mma_entry");
                CHECK(!rejected.succeeded());
                CHECK(!rejected.error.empty());
            }
        }
    }
    return true;
}

// Keep the source XIR ephemeral, just like the MMA test above. A runtime mask
// exercises non-prefix cohorts; the final destination element is a sentinel
// which the fixed-count helper must never overwrite. Optionally consume the
// snapshot with an identity native MMA, whose reference ABI requires the old
// lane-major private layout even when interleaving is requested.
[[nodiscard]] schedule::XIRToScheduleResult make_contiguous_copy_schedule(
    uint32_t width, uint32_t count, bool uniform_offset,
    uint32_t packet_width = 8u, bool native_mma = false) {
    xir::Module module;
    auto *kernel = module.create_kernel();
    auto *source = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *offsets = kernel->create_resource_argument(Type::buffer(Type::of<uint64_t>()));
    auto *output = kernel->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
    auto *mask = kernel->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
    auto *entry = kernel->create_body_block();
    auto *copy = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    xir::XIRBuilder builder;
    auto constant = [&](auto value) { return module.create_constant(Type::of<decltype(value)>(), &value); };
    builder.set_insertion_point(entry);
    auto *lane = module.create_warp_lane_id();
    auto *storage = builder.alloca_local(Type::array(Type::of<float>(), count + 1u));
    auto *initial = constant(luisa::bit_cast<float>(uint32_t{0x4f123456u}));
    for (auto i = 0u; i <= count; i++) {
        builder.store(builder.gep(Type::of<float>(), storage, {constant(i)}), initial);
    }
    constexpr auto mma_width = 4u;
    std::array<xir::Value *, 3u> mma_storage{};
    if (native_mma) {
        mma_storage[0u] = builder.alloca_local(Type::array(Type::of<float>(), 1u));
        mma_storage[1u] = builder.alloca_local(Type::array(Type::of<float>(), mma_width));
        mma_storage[2u] = builder.alloca_local(Type::array(Type::of<float>(), mma_width + 1u));
        builder.store(builder.gep(Type::of<float>(), mma_storage[0u], {constant(0u)}), constant(1.0f));
        for (auto i = 0u; i < mma_width; i++) {
            builder.store(builder.gep(Type::of<float>(), mma_storage[1u], {constant(i)}), constant(0.0f));
        }
        for (auto i = 0u; i <= mma_width; i++) {
            builder.store(builder.gep(Type::of<float>(), mma_storage[2u], {constant(i)}), initial);
        }
    }
    xir::Value *offset = uniform_offset ? static_cast<xir::Value *>(constant(uint64_t{64u - count})) :
                                          builder.call(Type::of<uint64_t>(), xir::ResourceReadOp::BUFFER_READ, {offsets, lane});
    auto *flag = builder.call(Type::of<uint32_t>(), xir::ResourceReadOp::BUFFER_READ, {mask, lane});
    auto *condition = builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_NOT_EQUAL, {flag, constant(0u)});
    builder.cond_br(condition, copy, merge);
    builder.set_insertion_point(copy);
    auto *external = module.create_external_function(nullptr);
    external->set_name("tile_contiguous_snapshot");
    external->create_resource_argument(source->type());
    external->create_value_argument(Type::of<uint64_t>());
    external->create_reference_argument(storage->type());
    external->create_metadata<xir::ContiguousCopyMD>()->descriptor = {.element_count = count, .vector_width = width};
    builder.call(nullptr, external, {source, offset, storage});
    builder.br(merge);
    builder.set_insertion_point(merge);
    if (native_mma) {
        auto *mma = module.create_external_function(nullptr);
        mma->set_name("copy_snapshot_identity_mma");
        mma->create_reference_argument(storage->type());
        for (auto *argument : mma_storage) { mma->create_reference_argument(argument->type()); }
        mma->create_metadata<xir::StridedMmaMD>()->descriptor = {
            .output_extents = {mma_width},
            .lhs_output_strides = {1u},
            .rhs_output_strides = {0u},
            .contraction_extent = 1u,
            .lhs_contraction_stride = 1u,
            .rhs_contraction_stride = 1u,
            .vector_width = mma_width,
            .allow_reassociation = false,
            .vectorization = xir::StridedMmaVectorization::OUTPUT};
        builder.call(nullptr, mma, {storage, mma_storage[0u], mma_storage[1u], mma_storage[2u]});
    }
    auto output_stride = count + 1u + (native_mma ? mma_width + 1u : 0u);
    auto *base = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_MUL, {lane, constant(output_stride)});
    for (auto i = 0u; i <= count; i++) {
        auto *value = builder.load(Type::of<float>(), builder.gep(Type::of<float>(), storage, {constant(i)}));
        auto *bits = builder.cast_(Type::of<uint32_t>(), xir::CastOp::BITWISE_CAST, value);
        auto *index = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD, {base, constant(i)});
        builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output, index, bits});
    }
    if (native_mma) {
        for (auto i = 0u; i <= mma_width; i++) {
            auto *value = builder.load(Type::of<float>(), builder.gep(Type::of<float>(), mma_storage[2u], {constant(i)}));
            auto *bits = builder.cast_(Type::of<uint32_t>(), xir::CastOp::BITWISE_CAST, value);
            auto *index = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD, {base, constant(count + 1u + i)});
            builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output, index, bits});
        }
    }
    builder.return_void();
    return schedule::lower_xir_to_schedule(kernel, {.logical_warp_width = packet_width});
}

[[nodiscard]] bool run_contiguous_copy_codegen_boundary() {
    // Packet width W and source-copy width R are independent. This layout
    // extension does not expand the backend's R = 2/4/8 capability boundary.
    auto unsupported = make_contiguous_copy_schedule(16u, 17u, false, 16u);
    CHECK(!unsupported.succeeded());
    CHECK(!unsupported.diagnostics.empty());
    auto result = make_contiguous_copy_schedule(4u, 9u, false);
    if (!result.succeeded()) { std::cerr << diagnostics_text(result); }
    CHECK(result.succeeded());
    for (auto malformed = 0u; malformed < 17u; malformed++) {
        auto forged = *result.function;
        auto *call = static_cast<schedule::Instruction *>(nullptr);
        for (auto &block : forged.blocks()) {
            for (auto &instruction : block.instructions) {
                if (instruction.contiguous_copy) { call = &instruction; }
            }
        }
        CHECK(call != nullptr);
        auto destination = call->operands[2u];
        switch (malformed) {
            case 0u: call->contiguous_copy.reset(); break;
            case 1u: call->strided_mma.emplace(); break;
            case 2u: call->contiguous_copy->vector_width = 3u; break;
            case 3u: call->contiguous_copy->element_count = 0u; break;
            case 4u: call->contiguous_copy->element_count = 11u; break;
            case 5u: call->contiguous_copy->element_count = std::numeric_limits<uint64_t>::max(); break;
            case 6u: forged.value(call->operands[0u])->type = Type::buffer(Type::of<uint32_t>()); break;
            case 7u: forged.value(call->operands[1u])->type = Type::of<uint32_t>(); break;
            case 8u: forged.value(destination)->type = Type::array(Type::of<uint32_t>(), 10u); break;
            case 9u:
            case 10u:
                for (auto &block : forged.blocks()) {
                    for (auto &instruction : block.instructions) {
                        if (instruction.result != destination) { continue; }
                        if (malformed == 9u) {
                            instruction.source_op = static_cast<uint32_t>(xir::AllocaOp::SHARED);
                        } else {
                            instruction.opcode = schedule::Opcode::gep;
                            instruction.operands = {call->operands[0u], call->operands[1u]};
                        }
                    }
                }
                break;
            case 11u: call->result = destination; break;
            case 12u: call->operands.emplace_back(destination); break;
            case 13u:
                std::get<schedule::ParameterValueMetadata>(forged.value(call->operands[0u])->metadata).argument_tag =
                    static_cast<uint32_t>(xir::DerivedArgumentTag::VALUE);
                break;
            case 14u: call->opcode = schedule::Opcode::opaque; break;
            case 15u: call->operands[1u] = destination; break;
            case 16u: call->contiguous_copy->vector_width = 16u; break;
            default: return false;
        }
        ::llvm::LLVMContext context;
        ::llvm::Module module{"forged-contiguous-copy", context};
        auto rejected = lower_schedule_to_llvm(module, forged, 8u, "forged_copy");
        CHECK(!rejected.succeeded());
        CHECK(!rejected.error.empty());
    }
    return true;
}

[[nodiscard]] bool run_contiguous_copy_bitwise_and_masks() {
    constexpr auto source_count = 64u;
    constexpr std::array patterns{
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
        0x7f800000u, 0xff800000u, 0x7fc12345u, 0x7f812345u,
        0xffc54321u, 0xff854321u, 0x3f800000u, 0xbf800000u};
    std::array<uint32_t, source_count> fallback_source{};
    auto *source = fallback_source.data();
#if defined(__unix__) || defined(__APPLE__)
    struct GuardedPages {
        void *pointer{MAP_FAILED};
        size_t bytes{0u};
        ~GuardedPages() noexcept {
            if (pointer != MAP_FAILED) { munmap(pointer, bytes); }
        }
    } pages;
    auto page_size = sysconf(_SC_PAGESIZE);
    CHECK(page_size > static_cast<int64_t>(sizeof(fallback_source)));
    pages.bytes = 2u * static_cast<size_t>(page_size);
    pages.pointer = mmap(nullptr, pages.bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(pages.pointer != MAP_FAILED);
    auto *boundary = static_cast<std::byte *>(pages.pointer) + page_size;
    CHECK(mprotect(boundary, static_cast<size_t>(page_size), PROT_NONE) == 0);
    source = reinterpret_cast<uint32_t *>(boundary - sizeof(fallback_source));
#endif
    for (auto native_mma : {false, true}) {
        for (auto i = 0u; i < source_count; i++) {
            // MMA arithmetic has its own numerical contract; finite nonzero
            // values make the identity oracle bit-exact without granting it
            // the copy helper's NaN-payload preservation guarantee.
            source[i] = native_mma ? luisa::bit_cast<uint32_t>(static_cast<float>(i + 1u) * 0.25f) : patterns[i % patterns.size()];
        }
        std::array<uint32_t, source_count> original{};
        std::memcpy(original.data(), source, sizeof(original));
        for (auto packet_width : {2u, 4u, 8u, 16u}) {
            for (auto width : {2u, 4u, 8u}) {
                for (auto count : {1u, width, width + 1u}) {
                    for (auto uniform : {false, true}) {
                        // Retain the original W8 R/count/offset matrix. Other
                        // W cover every R with a vector chunk plus exact tail;
                        // masks and active counts vary without recompilation.
                        if (native_mma) {
                            if (width != 4u || count != 5u || uniform) { continue; }
                        } else if (packet_width != 8u && (count != width + 1u || uniform)) {
                            continue;
                        }
                        auto result = make_contiguous_copy_schedule(width, count, uniform, packet_width, native_mma);
                        if (!result.succeeded()) { std::cerr << diagnostics_text(result); }
                        CHECK(result.succeeded());
                        CHECK(schedule::verify(*result.function).succeeded());
                        for (auto enable_interleaving : {false, true}) {
                            auto interleaved = enable_interleaving && !native_mma;
                            auto context = luisa::make_unique<::llvm::LLVMContext>();
                            auto module = luisa::make_unique<::llvm::Module>("contiguous-copy-bits", *context);
                            auto codegen = lower_schedule_to_llvm(
                                *module, *result.function, packet_width, "copy_bits", true,
                                {}, true, true, false, 1u, true, false, false, false,
                                {}, 0u, false, false, false, false, 1u, enable_interleaving);
                            if (!codegen.succeeded()) { std::cerr << codegen.error << '\n'; }
                            CHECK(codegen.succeeded());
                            CHECK(codegen.interleaved_private_arrays == (interleaved ? 1u : 0u));
                            CHECK((codegen.contiguous_private_read_count != 0u) == interleaved);
                            CHECK((codegen.contiguous_private_write_count != 0u) == interleaved);
                            CHECK(codegen.private_workspace_size == packet_width * (count + 1u + (native_mma ? 10u : 0u)) * sizeof(float));
                            CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));
                            CHECK(module->getFunction("tile_contiguous_snapshot") == nullptr);
                            CHECK(module->getFunction("copy_snapshot_identity_mma") == nullptr);
                            auto helpers = 0u;
                            auto mma_helpers = 0u;
                            for (auto &function : *module) {
                                if (function.getName().contains(".strided_mma")) {
                                    CHECK(function.hasPrivateLinkage() && !function.isDeclaration());
                                    mma_helpers++;
                                }
                                if (!function.getName().contains(".contiguous_copy")) { continue; }
                                helpers++;
                                CHECK(function.hasPrivateLinkage() && !function.isDeclaration());
                                auto vector_loads = 0u;
                                auto scalar_loads = 0u;
                                auto vector_stores = 0u;
                                auto scalar_stores = 0u;
                                auto vector_extracts = 0u;
                                for (auto &argument : function.args()) {
                                    CHECK(!argument.hasNoAliasAttr());
                                    CHECK(!argument.hasAttribute(::llvm::Attribute::ReadOnly));
                                }
                                for (auto &block : function) {
                                    for (auto &instruction : block) {
                                        CHECK(!::llvm::isa<::llvm::CallBase>(instruction));
                                        if (auto *load = ::llvm::dyn_cast<::llvm::LoadInst>(&instruction)) {
                                            if (auto *type = ::llvm::dyn_cast<::llvm::FixedVectorType>(load->getType())) {
                                                CHECK(type->getNumElements() == width && type->getElementType()->isIntegerTy(32u));
                                                vector_loads++;
                                            } else {
                                                CHECK(load->getType()->isIntegerTy(32u));
                                                scalar_loads++;
                                            }
                                        }
                                        if (auto *store = ::llvm::dyn_cast<::llvm::StoreInst>(&instruction)) {
                                            if (store->getValueOperand()->getType()->isVectorTy()) {
                                                vector_stores++;
                                            } else {
                                                CHECK(store->getValueOperand()->getType()->isIntegerTy(32u));
                                                scalar_stores++;
                                            }
                                        }
                                        vector_extracts += ::llvm::isa<::llvm::ExtractElementInst>(instruction);
                                    }
                                }
                                CHECK(vector_loads == (count >= width ? 1u : 0u));
                                CHECK(scalar_loads == (count % width != 0u ? 1u : 0u));
                                CHECK(vector_stores == (interleaved ? 0u : vector_loads));
                                CHECK(scalar_stores == scalar_loads + (interleaved ? width * vector_loads : 0u));
                                CHECK(vector_extracts == (interleaved ? width * vector_loads : 0u));
                            }
                            CHECK(helpers == 1u);
                            CHECK(mma_helpers == (native_mma ? 1u : 0u));
                            LLVMJIT jit;
                            CHECK(jit.succeeded());
                            CHECK(jit.add_module(std::move(module), std::move(context)));
                            using Entry = void(const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
                            auto *entry = reinterpret_cast<Entry *>(jit.lookup("copy_bits"));
                            CHECK(entry != nullptr);
                            struct alignas(64) Chunk {
                                std::byte bytes[64];
                            };
                            std::vector<Chunk> workspace((codegen.private_workspace_size + 63u) / 64u + 2u);
                            auto *memory = reinterpret_cast<std::byte *>(workspace.data());
                            auto private_word = [&](size_t index) {
                                auto bits = uint32_t{0u};
                                std::memcpy(&bits, memory + 64u + index * sizeof(bits), sizeof(bits));
                                return bits;
                            };
                            for (auto active = 0u; active <= packet_width; active++) {
                                for (auto pattern = 0u; pattern < 4u; pattern++) {
                                    std::memset(memory, 0xa5, workspace.size() * sizeof(Chunk));
                                    std::vector<uint64_t> offsets(packet_width);
                                    std::vector<uint32_t> mask(packet_width);
                                    auto any_copy = false;
                                    for (auto lane = 0u; lane < packet_width; lane++) {
                                        mask[lane] = pattern == 3u || (pattern == 1u && (lane & 1u)) || (pattern == 2u && !(lane & 1u));
                                        auto copy_active = lane < active && mask[lane] != 0u;
                                        any_copy |= copy_active;
                                        offsets[lane] = copy_active ? source_count - count - lane % 3u : std::numeric_limits<uint64_t>::max();
                                    }
                                    auto output_stride = count + 1u + (native_mma ? 5u : 0u);
                                    auto output_count = packet_width * output_stride;
                                    std::vector<uint32_t> output(output_count + 2u, 0xdeadbeefu);
                                    alignas(16) std::array arguments{
                                        FallbackHostBufferView{any_copy ? source : nullptr, sizeof(original)},
                                        FallbackHostBufferView{offsets.data(), offsets.size() * sizeof(uint64_t)},
                                        FallbackHostBufferView{output.data() + 1u, output_count * sizeof(uint32_t)},
                                        FallbackHostBufferView{mask.data(), mask.size() * sizeof(uint32_t)}};
                                    auto config = launch_1d(active, packet_width);
                                    config.private_workspace = memory + 64u;
                                    entry(arguments.data(), nullptr, &config, active);
                                    for (auto lane = 0u; lane < packet_width; lane++) {
                                        auto snapshot_bits = [&](uint32_t i) {
                                            if (lane < active && mask[lane] != 0u && i < count) {
                                                auto offset = uniform ? source_count - count : offsets[lane];
                                                return original[offset + i];
                                            }
                                            return 0x4f123456u;
                                        };
                                        for (auto i = 0u; i <= count; i++) {
                                            auto expected = snapshot_bits(i);
                                            CHECK(output[1u + lane * output_stride + i] == (lane < active ? expected : 0xdeadbeefu));
                                            auto slot = interleaved ? i * packet_width + lane : lane * (count + 1u) + i;
                                            CHECK(private_word(slot) == (lane < active ? expected : 0xa5a5a5a5u));
                                        }
                                        if (native_mma) {
                                            // All four native-MMA references retain lane-major
                                            // storage, including the shared copy destination.
                                            auto rhs_base = packet_width * (count + 1u);
                                            auto seed_base = rhs_base + packet_width;
                                            auto mma_base = seed_base + packet_width * 4u;
                                            CHECK(private_word(rhs_base + lane) == (lane < active ? 0x3f800000u : 0xa5a5a5a5u));
                                            for (auto i = 0u; i < 4u; i++) {
                                                CHECK(private_word(seed_base + lane * 4u + i) == (lane < active ? 0u : 0xa5a5a5a5u));
                                            }
                                            for (auto i = 0u; i <= 4u; i++) {
                                                auto expected = i == 4u ? 0x4f123456u : snapshot_bits(i);
                                                CHECK(output[1u + lane * output_stride + count + 1u + i] == (lane < active ? expected : 0xdeadbeefu));
                                                CHECK(private_word(mma_base + lane * 5u + i) == (lane < active ? expected : 0xa5a5a5a5u));
                                            }
                                        }
                                    }
                                    CHECK(output.front() == 0xdeadbeefu && output.back() == 0xdeadbeefu);
                                    CHECK(std::memcmp(source, original.data(), sizeof(original)) == 0);
                                    for (auto i = size_t{0u}; i < 64u; i++) {
                                        CHECK(memory[i] == std::byte{0xa5});
                                        CHECK(memory[64u + codegen.private_workspace_size + i] == std::byte{0xa5});
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return true;
}

[[nodiscard]] bool run_ast_assume_and_noinline_legalization() {
    // Regression for Psycles Coro Fallback blockers:
    // 1) Uniform and varying XIR ASSUME instructions (including tail packets
    //    and divergent branches where inactive lanes have condition == false).
    // 2) NoInline callables that Fallback must legalize away before scheduling.
    static constexpr auto count = 13u;
    Callable helper = [](UInt x) noexcept {
        luisa::compute::detail::FunctionBuilder::current()->mark_noinline();
        auto result = def(0u);
        $if ((x & 1u) == 0u) {
            assume((x & 1u) == 0u);
            result = x * 3u + 1u;
        } $else {
            assume((x & 1u) != 0u);
            result = x * 5u + 2u;
        };
        return result;
    };
    Kernel1D kernel = [&](BufferUInt output) noexcept {
        assume(dispatch_size().x == count);
        auto index = dispatch_id().x;
        assume(index < count);
        output.write(index, helper(index));
    };
    for (auto width : {1u, 4u, 8u}) {
        auto compiled = compile_fallback_kernel(
            kernel.function()->function(), width,
            "fallback_ast_assume_and_noinline");
        if (!compiled.succeeded()) {
            for (auto &&diagnostic : compiled.diagnostics) {
                std::cerr << diagnostic << '\n';
            }
            return false;
        }
        std::array<uint32_t, count> output{};
        alignas(16) FallbackHostBufferView argument{
            output.data(), sizeof(output)};
        using Entry = void(
            const void *, void *, const FallbackPacketLaunchConfig *, uint32_t);
        auto entry = reinterpret_cast<Entry *>(compiled.entry);
        CHECK(entry != nullptr);
        auto config = launch_1d(count, 16u);
        for (auto first = uint32_t{0u}; first < 16u; first += width) {
            config.thread_index = first;
            entry(&argument, nullptr, &config, width);
        }
        for (auto index = uint32_t{0u}; index < count; index++) {
            auto expected = (index & 1u) == 0u ?
                                index * 3u + 1u :
                                index * 5u + 2u;
            CHECK(output[index] == expected);
        }
    }
    return true;
}

[[nodiscard]] bool run_simd_fmod_f32_regression() {
    xir::Module module;
    auto *kernel = module.create_kernel();
    kernel->set_name("fallback_fmod_f32_test");
    kernel->set_block_size(luisa::make_uint3(32u, 1u, 1u));
    auto *buf_ty = Type::buffer(Type::of<float>());
    auto *lhs_arg = kernel->create_resource_argument(buf_ty);
    auto *rhs_arg = kernel->create_resource_argument(buf_ty);
    auto *out_arg = kernel->create_resource_argument(buf_ty);
    auto *entry_block = kernel->create_body_block();
    auto *dispatch_id = module.create_dispatch_id();
    auto *zero_u32 = module.create_constant_zero(Type::of<uint32_t>());
    xir::XIRBuilder builder;
    builder.set_insertion_point(entry_block);
    auto *idx = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero_u32});
    auto *lv = builder.call(
        Type::of<float>(), xir::ResourceReadOp::BUFFER_READ, {lhs_arg, idx});
    auto *rv = builder.call(
        Type::of<float>(), xir::ResourceReadOp::BUFFER_READ, {rhs_arg, idx});
    auto *rem = builder.call(
        Type::of<float>(), xir::ArithmeticOp::BINARY_MOD, {lv, rv});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {out_arg, idx, rem});
    builder.return_void();

    const auto inf = std::numeric_limits<float>::infinity();
    const auto qnan = std::numeric_limits<float>::quiet_NaN();
    const std::array<float, 16u> lhs_vals{
        0.25f, -0.25f, -0.0f, 0.0f,
        7.5f, -7.5f, 7.5f, -7.5f,
        10.0f, -10.0f, 1.0e12f, -1.0e12f,
        1.0f, inf, 1.0f, qnan};
    const std::array<float, 16u> rhs_vals{
        1.0f, 1.0f, 1.0f, 1.0f,
        2.0f, 2.0f, -2.0f, -2.0f,
        5.0f, 5.0f, 1.5f, 1.5f,
        0.0f, 1.0f, inf, 1.0f};
    for (auto width : {1u, 4u, 8u, 16u}) {
        auto compiled = compile_fallback_kernel(
            kernel, width,
            "fallback_fmod_f32_w" + std::to_string(width), false, true, true,
            false, 1u, false, false, /*capture_ir=*/true);
        if (!compiled.succeeded()) {
            for (auto &&d : compiled.diagnostics) { std::cerr << d << '\n'; }
            return false;
        }
        auto helper_name = "luisa.simd.fmod.v" + std::to_string(width) + "f32";
        CHECK(compiled.llvm_ir.find(helper_name) != std::string::npos);
        CHECK(compiled.llvm_ir.find("define private fastcc <" +
                                    std::to_string(width) +
                                    " x float> @" + helper_name) !=
              std::string::npos);
        CHECK(compiled.llvm_ir.find("preserve_allcc <" +
                                    std::to_string(width) +
                                    " x float> @" + helper_name) ==
              std::string::npos);
        std::array<float, 16u> out_vals{};
        out_vals.fill(12345.0f);
        alignas(16) std::array arguments{
            FallbackHostBufferView{const_cast<float *>(lhs_vals.data()),
                                   sizeof(lhs_vals)},
            FallbackHostBufferView{const_cast<float *>(rhs_vals.data()),
                                   sizeof(rhs_vals)},
            FallbackHostBufferView{out_vals.data(), sizeof(out_vals)}};
        using Entry = void(const void *, void *,
                           const FallbackPacketLaunchConfig *, uint32_t);
        auto entry = reinterpret_cast<Entry *>(compiled.entry);
        CHECK(entry != nullptr);
        for (uint32_t base = 0u; base < 16u; base += width) {
            auto config = launch_1d(16u, 32u);
            config.thread_index = base;
            entry(arguments.data(), nullptr, &config, width);
        }
        for (uint32_t i = 0u; i < 16u; ++i) {
            auto expected = std::fmod(lhs_vals[i], rhs_vals[i]);
            if (std::isnan(expected)) {
                CHECK(std::isnan(out_vals[i]));
            } else {
                uint32_t got_bits = 0u;
                uint32_t exp_bits = 0u;
                std::memcpy(&got_bits, &out_vals[i], sizeof(got_bits));
                std::memcpy(&exp_bits, &expected, sizeof(exp_bits));
                CHECK(got_bits == exp_bits);
            }
        }
    }
    return true;
}

[[nodiscard]] bool run_w1_scalarize_slp_regression() {
    using namespace luisa::compute;
    Kernel1D kernel = [](BufferFloat in, BufferFloat out) noexcept {
        auto i = dispatch_x();
        Float acc = 0.0f;
        $outline_with_name("w1_trilinear_slp_probe") {
            auto base = i * 12u;
            auto v0 = in.read(base + 0u);
            auto v1 = in.read(base + 1u);
            auto v2 = in.read(base + 2u);
            auto v3 = in.read(base + 3u);
            auto v4 = in.read(base + 4u);
            auto v5 = in.read(base + 5u);
            auto v6 = in.read(base + 6u);
            auto v7 = in.read(base + 7u);
            auto x = in.read(base + 8u);
            auto y = in.read(base + 9u);
            auto z = in.read(base + 10u);
            auto ox = 1.0f - x;
            auto oy = 1.0f - y;
            auto oz = 1.0f - z;
            auto w00 = oy * oz;
            auto w10 = y * oz;
            auto w01 = oy * z;
            auto w11 = y * z;
            auto lo = (v0 * w00 + v2 * w10) + (v4 * w01 + v6 * w11);
            auto hi = (v1 * w00 + v3 * w10) + (v5 * w01 + v7 * w11);
            acc = lo * ox + hi * x;
        };
        out.write(i, acc);
    };
    auto compiled = compile_fallback_kernel(
        kernel.function()->function(), 1u,
        "fallback_w1_scalarize_slp", false, /*capture_assembly=*/true);
    if (!compiled.succeeded()) {
        for (auto &&d : compiled.diagnostics) { std::cerr << d << '\n'; }
        return false;
    }
    std::array<float, 12u> in_vals{
        1.0f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 7.0f, 8.0f,
        0.25f, 0.5f, 0.75f, 0.0f};
    std::array<float, 1u> out_vals{0.0f};
    alignas(16) std::array arguments{
        FallbackHostBufferView{in_vals.data(), sizeof(in_vals)},
        FallbackHostBufferView{out_vals.data(), sizeof(out_vals)}};
    using Entry = void(const void *, void *,
                       const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(compiled.entry);
    CHECK(entry != nullptr);
    auto config = launch_1d(1u, 32u);
    entry(arguments.data(), nullptr, &config, 1u);
    const float ox = 0.75f, oy = 0.5f, oz = 0.25f;
    const float w00 = oy * oz, w10 = 0.5f * oz, w01 = oy * 0.75f, w11 = 0.5f * 0.75f;
    const float expected =
        ((1.0f * w00 + 3.0f * w10) + (5.0f * w01 + 7.0f * w11)) * ox +
        ((2.0f * w00 + 4.0f * w10) + (6.0f * w01 + 8.0f * w11)) * 0.25f;
    CHECK(std::fabs(out_vals[0u] - expected) < 1.0e-5f);
    return true;
}

[[nodiscard]] bool run_pure_gpr_sched_helper_regression() {
    // 14 divergent stages (> 32 Schedule IR blocks) with buffer writes to
    // prevent if-conversion and force outlined scheduler helpers on W=8.
    xir::Module xir_mod;
    auto *kernel = xir_mod.create_kernel();
    kernel->set_name("fallback_pure_gpr_sched_w8");
    kernel->set_block_size(luisa::make_uint3(32u, 1u, 1u));
    auto *out_arg = kernel->create_resource_argument(
        Type::buffer(Type::of<uint32_t>()));
    auto *dispatch_id = xir_mod.create_dispatch_id();
    auto *zero_u32 = xir_mod.create_constant_zero(Type::of<uint32_t>());
    auto make_const = [&](uint32_t v) {
        return xir_mod.create_constant(Type::of<uint32_t>(), &v);
    };
    auto *one_u32 = make_const(1u);

    auto *cur_bb = kernel->create_body_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(cur_bb);
    auto *lane = builder.call(
        Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
        {dispatch_id, zero_u32});
    auto *acc_slot = builder.alloca_local(Type::of<uint32_t>());
    builder.store(acc_slot, lane);
    for (uint32_t s = 0u; s < 10u; ++s) {
        auto *outer_then = kernel->create_basic_block();
        auto *inner_then = kernel->create_basic_block();
        auto *inner_else = kernel->create_basic_block();
        auto *outer_else = kernel->create_basic_block();
        auto *merge_bb = kernel->create_basic_block();
        auto *sum = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
            {lane, make_const(s)});
        auto *bit0 = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
            {sum, one_u32});
        auto *cond0 = builder.call(
            Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
            {bit0, zero_u32});
        builder.cond_br(cond0, outer_then, outer_else);

        builder.set_insertion_point(outer_then);
        auto *bit1 = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
            {sum, make_const(2u)});
        auto *cond1 = builder.call(
            Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
            {bit1, zero_u32});
        builder.cond_br(cond1, inner_then, inner_else);

        builder.set_insertion_point(inner_then);
        auto *it_old = builder.load(Type::of<uint32_t>(), acc_slot);
        auto *it_new = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
            {it_old, make_const(s + 1u)});
        builder.store(acc_slot, it_new);
        builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {out_arg, lane, it_new});
        builder.br(merge_bb);

        builder.set_insertion_point(inner_else);
        auto *ie_old = builder.load(Type::of<uint32_t>(), acc_slot);
        auto *ie_new = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
            {ie_old, make_const(s + 10u)});
        builder.store(acc_slot, ie_new);
        builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {out_arg, lane, ie_new});
        builder.br(merge_bb);

        builder.set_insertion_point(outer_else);
        auto *e_old = builder.load(Type::of<uint32_t>(), acc_slot);
        auto *e_new = builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
            {e_old, make_const(s + 100u)});
        builder.store(acc_slot, e_new);
        builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {out_arg, lane, e_new});
        builder.br(merge_bb);

        builder.set_insertion_point(merge_bb);
    }
    builder.return_void();

    auto lowered = schedule::lower_xir_to_schedule(
        kernel, {.logical_warp_width = 8u});
    CHECK(lowered.succeeded());
    auto context = luisa::make_unique<::llvm::LLVMContext>();
    auto module = luisa::make_unique<::llvm::Module>(
        "pure-gpr-sched-helpers", *context);
    auto codegen = lower_schedule_to_llvm(
        *module, *lowered.function, 8u, "schedule_pure_gpr_w8");
    CHECK(codegen.succeeded());
    CHECK(!::llvm::verifyModule(*module, &::llvm::errs()));
    for (const char *helper_name : {
             "__luisa_simd_sched_declare_w8",
             "__luisa_simd_sched_resume_w8",
             "__luisa_simd_sched_cascade_w8"}) {
        auto *fn = module->getFunction(helper_name);
        CHECK(fn != nullptr);
        CHECK(fn->getCallingConv() == ::llvm::CallingConv::PreserveAll);
        std::string fn_ir;
        ::llvm::raw_string_ostream fn_stream{fn_ir};
        fn->print(fn_stream);
        fn_stream.flush();
        CHECK(fn_ir.find("<8 x i1>") == std::string::npos);
        CHECK(fn_ir.find("<8 x ") == std::string::npos);
    }
    auto compiled = compile_fallback_kernel(
        kernel, 8u, "fallback_pure_gpr_sched_w8");
    if (!compiled.succeeded()) {
        for (auto &&d : compiled.diagnostics) { std::cerr << d << '\n'; }
        return false;
    }
    std::array<uint32_t, 8u> out_vals{};
    out_vals.fill(0u);
    alignas(16) FallbackHostBufferView arg{out_vals.data(), sizeof(out_vals)};
    using Entry = void(const void *, void *,
                       const FallbackPacketLaunchConfig *, uint32_t);
    auto entry = reinterpret_cast<Entry *>(compiled.entry);
    CHECK(entry != nullptr);
    auto config = launch_1d(8u, 32u);
    entry(&arg, nullptr, &config, 8u);
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t expected = i;
        for (uint32_t s = 0u; s < 10u; ++s) {
            if (((i + s) & 1u) == 0u) {
                expected += (((i + s) & 2u) == 0u) ? (s + 1u) : (s + 10u);
            } else {
                expected += s + 100u;
            }
        }
        CHECK(out_vals[i] == expected);
    }
    return true;
}

}// namespace

int main() {
    std::cout << std::unitbuf;
    struct Test {
        luisa::string_view name;
        bool (*run)();
    };
    constexpr Test tests[]{
        {"nested cohort uint4 mask and read-first exit snapshots", &run_nested_cohort_aggregate_exit_values},
        {"cohort collective exit values and subsequent recurrence", &run_cohort_collective_exit_values},
        {"uniform read-lane source indices and loop epochs", &run_uniform_read_lane_use_sites},
        {"typed contiguous copy Schedule admission boundary", &run_contiguous_copy_codegen_boundary},
        {"typed contiguous copy exact bits, tails and active lanes", &run_contiguous_copy_bitwise_and_masks},
        {"typed strided MMA XIR admission boundary", &run_strided_mma_projection_boundary},
        {"typed strided MMA owned metadata and private vector codegen", &run_strided_mma_codegen_boundary},
        {"cohort private 32-bit loop indices and exit epochs", &run_cohort_private_loop_accesses<uint32_t>},
        {"cohort private 64-bit loop indices and exit epochs", &run_cohort_private_loop_accesses<uint64_t>},
        {"private bool byte storage, masks and loop exit snapshots", &run_byte_private_accesses<bool>},
        {"private int8 storage, masks and loop exit snapshots", &run_byte_private_accesses<int8_t>},
        {"private uint8 storage, masks and loop exit snapshots", &run_byte_private_accesses<uint8_t>},
        {"predicated private memory triangles and counted loops", &run_predicated_private_memory_effects},
        {"contiguous private 32-bit masks and slots", &run_contiguous_private_accesses<uint32_t>},
        {"contiguous private 64-bit masks and slots", &run_contiguous_private_accesses<uint64_t>},
        {"private workspace capacity and lane intervals", &run_private_workspace_policy},
        {"Schedule IR vector warp1", &run_codegen<1u>},
        {"Schedule IR vector warp2", &run_codegen<2u>},
        {"Schedule IR vector warp4", &run_codegen<4u>},
        {"Schedule IR vector warp8", &run_codegen<8u>},
        {"Schedule IR vector warp16", &run_codegen<16u>},
        {"varying shape-changing bitwise cast",
         &run_varying_shape_changing_bitcast_codegen},
        {"direct divergent child", &run_direct_divergent_child_codegen},
        {"static power-of-two block size",
         &run_static_block_size_codegen},
        {"Schedule IR loop warp1", &run_loop_codegen<1u>},
        {"Schedule IR loop warp2", &run_loop_codegen<2u>},
        {"Schedule IR loop warp4", &run_loop_codegen<4u>},
        {"Schedule IR loop warp8", &run_loop_codegen<8u>},
        {"innermost-loop local predicated regions",
         &run_local_predicated_region_codegen},
        {"innermost-loop local predicated terminal bridge",
         &run_local_predicated_terminal_bridge_codegen},
        {"innermost-loop two-sided local predication",
         &run_two_sided_local_predicated_codegen},
        {"nested innermost-loop local predicated regions",
         &run_nested_local_predicated_region_codegen},
        {"W16 structured tiny nested predication",
         &run_w16_structured_tiny_nested_loop_codegen},
        {"varying loop exit collective",
         &run_varying_loop_collective_codegen},
        {"multiple-exit loop collective",
         &run_multiple_exit_loop_collective_codegen},
        {"cohort-uniform loop collective",
         &run_cohort_uniform_loop_collective_codegen},
        {"Schedule IR nested convergence", &run_nested_codegen},
        {"Schedule IR nested convergence W2", &run_nested_w2_codegen},
        {"Schedule IR 96-block CFG", &run_large_cfg_codegen},
        {"size-bounded JIT optimization policy",
         &run_jit_optimization_policy},
        {"scheduler state residency", &run_state_residency_codegen},
        {"scheduler state PHI coalescing",
         &run_state_phi_coalescing_codegen},
        {"scheduler general state coloring",
         &run_general_state_coloring_codegen},
        {"scalar uniform values", &run_uniform_value_codegen},
        {"scalar uniform switch", &run_uniform_switch_codegen},
        {"varying switch convergence", &run_varying_switch_codegen},
        {"runtime coherent varying control",
         &run_runtime_coherent_control_codegen},
        {"coherent all-on region versioning",
         &run_coherent_all_on_region_codegen},
        {"scalar switch loop exits",
         &run_switch_loop_exits_codegen<1u>},
        {"switch loop exits", &run_switch_loop_exits_codegen<8u>},
        {"multiple loop backedges", &run_multiple_backedge_loop_codegen},
        {"dynamic non-dominating convergence",
         &run_non_dominating_convergence_codegen},
        {"return convergence cascade",
         &run_return_convergence_cascade_codegen},
        {"W16 scalar frame metadata",
         &run_scalar_frame_metadata_codegen},
        {"XIR compiler facade", &run_compiler_facade},
        {"lane/value transposed direct buffer",
         &run_buffer_vector_codegen},
        {"interleaved scalar direct-buffer read",
         &run_interleaved_scalar_buffer_read_codegen},
        {"sparse lane/value transposed direct buffer",
         &run_sparse_lane_value_transpose_codegen},
        {"paired direct-buffer leaf gather",
         &run_paired_leaf_gather_ir},
        {"biased narrow loop buffer gather",
         &run_biased_narrow_buffer_gather_ir},
        {"XIR integer rotate and pow_int fixed-vector arithmetic",
         &run_integer_rotate_and_pow_codegen},
        {"XIR faceforward fixed-vector arithmetic",
         &run_faceforward_codegen},
        {"lane-affine scalar buffer load/store",
         &run_lane_affine_buffer_codegen},
        {"bounded flat packet buffer load/store",
         &run_flat_packet_buffer_codegen},
        {"uniform buffer read broadcast",
         &run_uniform_buffer_broadcast_codegen},
        {"uniform byte buffer read broadcast",
         &run_byte_buffer_uniform_broadcast_codegen},
        {"XIR texture packet callback", &run_texture_packet_codegen},
        {"XIR native texture packet",
         &run_native_texture_packet_codegen},
        {"XIR BYTE4 texture packet",
         &run_byte4_texture_packet_codegen},
        {"XIR BYTE4 texture read packet",
         &run_byte4_texture_read_packet_codegen},
        {"XIR HALF4 texture packet",
         &run_half4_texture_packet_codegen},
        {"XIR INT1 texture packet",
         &run_int1_texture_packet_codegen},
        {"XIR direct texture sample callback",
         &run_direct_texture_sample_codegen},
        {"XIR accel instance metadata",
         &run_accel_instance_metadata_codegen},
        {"XIR accel direct packet ABI",
         &run_accel_direct_packet_codegen},
        {"XIR ray-query packet callback",
         &run_ray_query_packet_codegen},
        {"ray-query status packing", &run_ray_query_status_pack},
        {"AST ray-query filter predication",
         &run_ast_ray_query_filter_predication},
        {"AST capture-free direct ray-query pipeline",
         &run_ast_direct_ray_query_pipeline},
        {"AST surface-filter ray-query pipeline",
         &run_ast_surface_filter_ray_query_pipeline},
        {"AST captured direct ray-query pipeline",
         &run_ast_captured_direct_ray_query_pipeline},
        {"XIR ray-query status cache",
         &run_ray_query_status_cache_codegen},
        {"sequential ray-query scratch coloring",
         &run_sequential_ray_query_scratch_coloring_codegen},
        {"overlapping ray-query scratch coloring",
         &run_overlapping_ray_query_scratch_coloring_codegen},
        {"disabled ray-query scratch coloring",
         &run_disabled_ray_query_scratch_coloring_codegen},
        {"divergent ray-query scratch coloring",
         &run_divergent_ray_query_scratch_coloring_codegen},
        {"XIR accel motion metadata",
         &run_accel_motion_metadata_codegen},
        {"XIR bindless texture packet callback",
         &run_bindless_texture_packet_codegen},
        {"XIR bindless uniform gradient LOD",
         &run_bindless_uniform_gradient_lod_codegen},
        {"XIR bindless W4 explicit sampler mip0",
         &run_bindless_texture_w4_explicit_sampler_mip0_codegen},
        {"AST buffer dispatch", &run_ast_buffer_codegen},
        {"AST packet-batch runtime entry", &run_ast_packet_batch_entry},
        {"full-packet specialization and tail isolation", &run_full_packet_specialization},
        {"full-packet specialization rejection bounds", &run_full_packet_specialization_rejections},
        {"simplified full-packet specialization budgets and rollback", &run_simplified_full_packet_specialization_budgets},
        {"full-packet specialization predicated memory", &run_full_packet_specialization_predicated_memory},
        {"full-packet specialization multidimensional dispatch", &run_full_packet_specialization_multidimensional_dispatch},
        {"full-packet specialization block coalescing", &run_full_packet_specialization_block_coalescing},
        {"AST cooperative block codegen",
         &run_ast_cooperative_block_codegen},
        {"AST block-batch runtime entry", &run_ast_block_batch_entry},
        {"AST linear 1D block coalescing",
         &run_ast_linear_1d_block_coalescing},
        {"AST aggregate local promotion",
         &run_ast_aggregate_promotion},
        {"AST single-block vector promotion",
         &run_ast_single_block_vector_promotion},
        {"AST uniform-loop buffer broadcast",
         &run_ast_uniform_loop_buffer_broadcast},
        {"AST coherent-loop direct control",
         &run_ast_coherent_loop_direct_control},
        {"AST select operand order", &run_ast_select_codegen},
        {"AST fast radix pow canonicalization",
         &run_ast_fast_math_canonicalization},
        {"AST predicated varying diamond",
         &run_ast_predicated_diamond},
        {"AST predicated select ladder",
         &run_ast_predicated_select_ladder},
        {"AST deep predicated select ladder",
         &run_ast_deep_predicated_select_ladder},
        {"AST widened predicated update",
         &run_ast_widened_predicated_update},
        {"predicated select forwarding metadata",
         &run_predicated_select_forwarding_metadata},
        {"buffer-read latency hiding metadata",
         &run_buffer_read_latency_hiding_metadata},
        {"AST buffer-read latency hiding",
         &run_ast_buffer_read_latency_hiding},
        {"predicated select forwarding provenance",
         &run_predicated_select_forwarding_provenance},
        {"AST predicated memory diamond",
         &run_ast_predicated_memory_diamond},
        {"AST bounded predicated loop batch",
         &run_ast_predicated_loop_batch},
        {"AST structured early-exit loop",
         &run_ast_structured_early_exit_loop},
        {"AST structured early-exit loop rejections",
         &run_ast_structured_early_exit_loop_rejections},
        {"AST invariant varying loop unswitch",
         &run_ast_loop_unswitch},
        {"AST shader execution reorder hint",
         &run_ast_shader_execution_reorder},
        {"AST boolean-vector all/any",
         &run_ast_boolean_vector_reduction},
        {"AST assume and noinline legalization",
         &run_ast_assume_and_noinline_legalization},
        {"AST $outline_with_name nested multi-block legalization",
         &run_ast_outline_noinline_legalization},
        {"Fallback fmod f32 IEEE-exact fast path and fallback",
         &run_simd_fmod_f32_regression},
        {"W1 scalarize + SLP vectorization pass",
         &run_w1_scalarize_slp_regression},
        {"pure-GPR PreserveAll scheduler helpers",
         &run_pure_gpr_sched_helper_regression},
    };
    auto failures = 0u;
    for (auto test : tests) {
        std::cout << "[run] " << test.name << '\n';
        if (test.run()) {
            std::cout << "[pass] " << test.name << '\n';
        } else {
            std::cerr << "[fail] " << test.name << '\n';
            ++failures;
        }
    }
    return failures == 0u ? 0 : 1;
}
