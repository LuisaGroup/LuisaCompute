// Test for the XIR wave-aggregated atomic optimizer (Plan 11).
// This test covers:
// - uniform-address const-1 FETCH_ADD/FETCH_SUB (used and unused return values)
// - signed/unsigned 32-bit and 64-bit type handling and casts
// - general FETCH_ADD/FETCH_SUB reduction/prefix reconstruction
// - FETCH_MIN/MAX/AND/OR/XOR unused-return rewriting and used-return rejection
// - divergent address skipping (`skipped_divergent_addr_count`)
// - float32 fast-math gating (requires enable_fast_math + allow_float_atomic_add)
// - shared/local/global memory scope gating
// - EXCHANGE and COMPARE_EXCHANGE rejection
// - already single-lane-guarded atomics (direct and negated) are not double-aggregated
// - multiple eligible atomics in one block and successor PHI edge updates
// - verifier cleanliness, SPIR-V reg2mem + restructure_cfg compatibility
// - structured-CFG and coroutine fail-closed behavior
// - pass report counters and function/module entry points

#include "ut/ut.hpp"

#include <array>
#include <cstdint>
#include <tuple>
#include <utility>

#include <luisa/ast/type_registry.h>
#include <luisa/core/basic_types.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/reg2mem.h>
#include <luisa/xir/passes/restructure_cfg.h>
#include <luisa/xir/passes/wave_atomic_optimizer.h>
#include <luisa/xir/special_register.h>
#include <luisa/xir/verifier.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

template<typename T>
[[nodiscard]] Constant *make_const(Module &m, T value) noexcept {
    return m.create_constant(Type::of<T>(), &value);
}

[[nodiscard]] KernelFunction *make_kernel(
    Module &m, BasicBlock *&body) noexcept {
    auto *kernel = m.create_kernel();
    body = kernel->create_body_block();
    return kernel;
}

[[nodiscard]] size_t count_thread_group_ops(
    const Function *function, ThreadGroupOp op) noexcept {
    auto count = size_t{0u};
    if (function == nullptr || function->definition() == nullptr) {
        return count;
    }
    for (auto *block : function->definition()->basic_blocks()) {
        if (block == nullptr) { continue; }
        for (auto *inst : block->instructions()) {
            if (inst != nullptr && inst->isa<ThreadGroupInst>() &&
                static_cast<const ThreadGroupInst *>(inst)->op() == op) {
                ++count;
            }
        }
    }
    return count;
}

[[nodiscard]] size_t count_thread_group_insts(
    const Function *function) noexcept {
    auto count = size_t{0u};
    if (function == nullptr || function->definition() == nullptr) {
        return count;
    }
    for (auto *block : function->definition()->basic_blocks()) {
        if (block == nullptr) { continue; }
        for (auto *inst : block->instructions()) {
            if (inst != nullptr && inst->isa<ThreadGroupInst>()) {
                ++count;
            }
        }
    }
    return count;
}

[[nodiscard]] size_t count_arithmetic_ops(
    const Function *function, ArithmeticOp op) noexcept {
    auto count = size_t{0u};
    if (function == nullptr || function->definition() == nullptr) {
        return count;
    }
    for (auto *block : function->definition()->basic_blocks()) {
        if (block == nullptr) { continue; }
        for (auto *inst : block->instructions()) {
            if (inst != nullptr && inst->isa<ArithmeticInst>() &&
                static_cast<const ArithmeticInst *>(inst)->op() == op) {
                ++count;
            }
        }
    }
    return count;
}

[[nodiscard]] size_t count_atomics(const Function *function) noexcept {
    auto count = size_t{0u};
    if (function == nullptr || function->definition() == nullptr) {
        return count;
    }
    for (auto *block : function->definition()->basic_blocks()) {
        if (block == nullptr) { continue; }
        for (auto *inst : block->instructions()) {
            if (inst != nullptr && inst->isa<AtomicInst>()) { ++count; }
        }
    }
    return count;
}

[[nodiscard]] size_t count_casts(
    const Function *function, CastOp op,
    const Type *result_type, const Type *operand_type) noexcept {
    auto count = size_t{0u};
    if (function == nullptr || function->definition() == nullptr) {
        return count;
    }
    for (auto *block : function->definition()->basic_blocks()) {
        if (block == nullptr) { continue; }
        for (auto *inst : block->instructions()) {
            if (inst == nullptr || !inst->isa<CastInst>()) { continue; }
            auto *cast = static_cast<const CastInst *>(inst);
            auto *value = cast->value();
            if (cast->op() == op && cast->type() == result_type &&
                value != nullptr && value->type() == operand_type) {
                ++count;
            }
        }
    }
    return count;
}

[[nodiscard]] size_t count_phis(const Function *function) noexcept {
    auto count = size_t{0u};
    if (function == nullptr || function->definition() == nullptr) {
        return count;
    }
    for (auto *block : function->definition()->basic_blocks()) {
        if (block == nullptr) { continue; }
        for (auto *inst : block->instructions()) {
            if (inst != nullptr && inst->isa<PhiInst>()) { ++count; }
        }
    }
    return count;
}

[[nodiscard]] const PhiInst *find_first_phi(const Function *function) noexcept {
    if (function == nullptr || function->definition() == nullptr) {
        return nullptr;
    }
    for (auto *block : function->definition()->basic_blocks()) {
        if (block == nullptr) { continue; }
        for (auto *inst : block->instructions()) {
            if (inst != nullptr && inst->isa<PhiInst>()) {
                return static_cast<const PhiInst *>(inst);
            }
        }
    }
    return nullptr;
}

[[nodiscard]] bool is_zero_constant(const Value *value) noexcept {
    auto bits = uint64_t{~0ull};
    return value != nullptr && value->isa<Constant>() &&
           try_decode_constant_nonnegative_integer(value, bits) &&
           bits == 0u;
}

[[nodiscard]] uint64_t report_value(
    const PassReport &report, luisa::string_view key) noexcept {
    for (auto &&entry : report.entries()) {
        if (luisa::string_view{entry.key} == key) { return entry.value; }
    }
    return 0u;
}

void expect_verifies(Module &m) noexcept {
    auto result = xir_verify_module(&m);
    expect(result.succeeded());
}

void expect_lowers_and_restructures(Module &m) noexcept {
    expect_verifies(m);
    auto reg2mem = reg2mem_pass_run_on_module(&m);
    static_cast<void>(reg2mem);
    expect_verifies(m);
    auto restructured = restructure_cfg_pass_run_on_module(&m);
    expect(restructured.succeeded());
    expect_verifies(m);
}

[[nodiscard]] AtomicInst *emit_fetch_op(
    XIRBuilder &builder, AtomicOp op, const Type *type,
    Value *base, Value *index, Value *value) noexcept {
    std::array<Value *, 1u> indices{index};
    auto index_span = luisa::span<Value *const>{indices};
    switch (op) {
        case AtomicOp::FETCH_ADD:
            return builder.atomic_fetch_add(type, base, index_span, value);
        case AtomicOp::FETCH_SUB:
            return builder.atomic_fetch_sub(type, base, index_span, value);
        case AtomicOp::FETCH_MIN:
            return builder.atomic_fetch_min(type, base, index_span, value);
        case AtomicOp::FETCH_MAX:
            return builder.atomic_fetch_max(type, base, index_span, value);
        case AtomicOp::FETCH_AND:
            return builder.atomic_fetch_and(type, base, index_span, value);
        case AtomicOp::FETCH_OR:
            return builder.atomic_fetch_or(type, base, index_span, value);
        case AtomicOp::FETCH_XOR:
            return builder.atomic_fetch_xor(type, base, index_span, value);
        default: break;
    }
    return nullptr;
}

}// namespace

void reg_wave_atomic_optimizer() {

    "wave_atomic_const_inc_uint32_used_return"_test = [] {
        Module m;
        BasicBlock *body = nullptr;
        auto *kernel = make_kernel(m, body);
        auto *buffer = kernel->create_resource_argument(
            Type::buffer(Type::of<uint32_t>()));
        auto *zero = make_const<uint32_t>(m, 0u);
        auto *one = make_const<uint32_t>(m, 1u);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *out = b.alloca_local(Type::of<uint32_t>());
        auto *atomic = emit_fetch_op(
            b, AtomicOp::FETCH_ADD, Type::of<uint32_t>(),
            buffer, zero, one);
        auto *store = b.store(out, atomic);
        static_cast<void>(store);
        b.return_void();
        expect_verifies(m);

        PassReport report;
        auto info = wave_atomic_optimizer_pass_run_on_module(&m, {}, &report);
        expect(info.changed());
        expect(info.optimized_atomic_count == 1u);
        expect(info.optimized_const_inc_count == 1u);
        expect(info.optimized_float_add_count == 0u);
        expect(info.skipped_divergent_addr_count == 0u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_ACTIVE_COUNT_BITS) == 1u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_PREFIX_COUNT_BITS) == 1u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE) == 1u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE) == 1u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_ACTIVE_SUM) == 0u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_PREFIX_SUM) == 0u);
        expect(count_arithmetic_ops(kernel, ArithmeticOp::BINARY_ADD) == 1u);
        expect(count_arithmetic_ops(kernel, ArithmeticOp::BINARY_SUB) == 0u);
        expect(count_atomics(kernel) == 1u);

        auto *phi = find_first_phi(kernel);
        expect(phi != nullptr);
        if (phi != nullptr) {
            expect(phi->incoming_count() == 2u);
            expect(phi->type() == Type::of<uint32_t>());
            auto has_zero = false;
            auto has_atomic = false;
            for (auto i = 0u; i < phi->incoming_count(); ++i) {
                auto incoming = phi->incoming(i);
                has_zero |= is_zero_constant(incoming.value);
                has_atomic |= incoming.value != nullptr &&
                              incoming.value->isa<AtomicInst>();
            }
            expect(has_zero);
            expect(has_atomic);
        }
        expect(report_value(report, "optimized_atomic") == 1u);
        expect(report_value(report, "optimized_const_inc") == 1u);
        expect(report_value(report, "optimized_float_add") == 0u);
        expect(report_value(report, "skipped_divergent_addr") == 0u);
        expect_lowers_and_restructures(m);
    };

    "wave_atomic_const_inc_int32_used_return_bitwise_cast"_test = [] {
        Module m;
        BasicBlock *body = nullptr;
        auto *kernel = make_kernel(m, body);
        auto *buffer = kernel->create_resource_argument(
            Type::buffer(Type::of<int32_t>()));
        auto *zero = make_const<uint32_t>(m, 0u);
        auto *one = make_const<int32_t>(m, 1);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *out = b.alloca_local(Type::of<int32_t>());
        auto *atomic = emit_fetch_op(
            b, AtomicOp::FETCH_ADD, Type::of<int32_t>(),
            buffer, zero, one);
        static_cast<void>(b.store(out, atomic));
        b.return_void();
        expect_verifies(m);

        PassReport report;
        auto info = wave_atomic_optimizer_pass_run_on_function(
            kernel, {}, &report);
        expect(info.optimized_atomic_count == 1u);
        expect(info.optimized_const_inc_count == 1u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_ACTIVE_COUNT_BITS) == 1u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_PREFIX_COUNT_BITS) == 1u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE) == 1u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_ACTIVE_SUM) == 0u);
        // Both the total count and the prefix count are bitwise-cast from
        // uint32 to int32.
        expect(count_casts(kernel, CastOp::BITWISE_CAST,
                           Type::of<int32_t>(), Type::of<uint32_t>()) == 2u);
        expect(count_casts(kernel, CastOp::STATIC_CAST,
                           Type::of<int32_t>(), Type::of<uint32_t>()) == 0u);
        expect(report_value(report, "optimized_atomic") == 1u);
        expect_verifies(m);
        expect_lowers_and_restructures(m);
    };

    "wave_atomic_general_add_unused_omits_prefix_and_broadcast"_test = [] {
        Module m;
        BasicBlock *body = nullptr;
        auto *kernel = make_kernel(m, body);
        auto *buffer = kernel->create_resource_argument(
            Type::buffer(Type::of<uint32_t>()));
        auto *uniform_index = kernel->create_value_argument(Type::of<uint32_t>());
        auto *lane = m.create_warp_lane_id();
        XIRBuilder b;
        b.set_insertion_point(body);
        static_cast<void>(emit_fetch_op(
            b, AtomicOp::FETCH_ADD, Type::of<uint32_t>(),
            buffer, uniform_index, lane));
        b.return_void();
        expect_verifies(m);

        auto info = wave_atomic_optimizer_pass_run_on_module(&m);
        expect(info.optimized_atomic_count == 1u);
        expect(info.optimized_const_inc_count == 0u);
        expect(info.optimized_float_add_count == 0u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_ACTIVE_SUM) == 1u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_PREFIX_SUM) == 0u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_ACTIVE_COUNT_BITS) == 0u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_PREFIX_COUNT_BITS) == 0u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE) == 1u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE) == 0u);
        expect(count_phis(kernel) == 0u);
        expect_verifies(m);
        expect_lowers_and_restructures(m);
    };

    "wave_atomic_fetch_sub_used_return_reconstructs_with_subtract"_test = [] {
        Module m;
        BasicBlock *body = nullptr;
        auto *kernel = make_kernel(m, body);
        auto *buffer = kernel->create_resource_argument(
            Type::buffer(Type::of<uint32_t>()));
        auto *zero = make_const<uint32_t>(m, 0u);
        auto *lane = m.create_warp_lane_id();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *out = b.alloca_local(Type::of<uint32_t>());
        auto *atomic = emit_fetch_op(
            b, AtomicOp::FETCH_SUB, Type::of<uint32_t>(),
            buffer, zero, lane);
        static_cast<void>(b.store(out, atomic));
        b.return_void();
        expect_verifies(m);

        auto info = wave_atomic_optimizer_pass_run_on_module(&m);
        expect(info.optimized_atomic_count == 1u);
        expect(info.optimized_const_inc_count == 0u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_ACTIVE_SUM) == 1u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_PREFIX_SUM) == 1u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE) == 1u);
        expect(count_arithmetic_ops(kernel, ArithmeticOp::BINARY_SUB) == 1u);
        expect(count_arithmetic_ops(kernel, ArithmeticOp::BINARY_ADD) == 0u);
        expect_verifies(m);
        expect_lowers_and_restructures(m);
    };

    "wave_atomic_bitwise_and_minmax_unused_only"_test = [] {
        struct OpCase {
            AtomicOp atomic_op;
            ThreadGroupOp group_op;
        };
        const std::array cases{
            OpCase{AtomicOp::FETCH_MIN, ThreadGroupOp::WARP_ACTIVE_MIN},
            OpCase{AtomicOp::FETCH_MAX, ThreadGroupOp::WARP_ACTIVE_MAX},
            OpCase{AtomicOp::FETCH_AND, ThreadGroupOp::WARP_ACTIVE_BIT_AND},
            OpCase{AtomicOp::FETCH_OR, ThreadGroupOp::WARP_ACTIVE_BIT_OR},
            OpCase{AtomicOp::FETCH_XOR, ThreadGroupOp::WARP_ACTIVE_BIT_XOR},
        };
        for (auto &&op_case : cases) {
            {
                Module m;
                BasicBlock *body = nullptr;
                auto *kernel = make_kernel(m, body);
                auto *buffer = kernel->create_resource_argument(
                    Type::buffer(Type::of<uint32_t>()));
                auto *zero = make_const<uint32_t>(m, 0u);
                auto *lane = m.create_warp_lane_id();
                XIRBuilder b;
                b.set_insertion_point(body);
                static_cast<void>(emit_fetch_op(
                    b, op_case.atomic_op, Type::of<uint32_t>(),
                    buffer, zero, lane));
                b.return_void();
                expect_verifies(m);
                auto info = wave_atomic_optimizer_pass_run_on_module(&m);
                expect(info.optimized_atomic_count == 1u);
                expect(info.optimized_const_inc_count == 0u);
                expect(count_thread_group_ops(kernel, op_case.group_op) == 1u);
                expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE) == 1u);
                expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE) == 0u);
                expect_verifies(m);
            }
            {
                Module m;
                BasicBlock *body = nullptr;
                auto *kernel = make_kernel(m, body);
                auto *buffer = kernel->create_resource_argument(
                    Type::buffer(Type::of<uint32_t>()));
                auto *zero = make_const<uint32_t>(m, 0u);
                auto *lane = m.create_warp_lane_id();
                XIRBuilder b;
                b.set_insertion_point(body);
                auto *out = b.alloca_local(Type::of<uint32_t>());
                auto *atomic = emit_fetch_op(
                    b, op_case.atomic_op, Type::of<uint32_t>(),
                    buffer, zero, lane);
                static_cast<void>(b.store(out, atomic));
                b.return_void();
                expect_verifies(m);
                auto info = wave_atomic_optimizer_pass_run_on_module(&m);
                expect(!info.changed());
                expect(info.optimized_atomic_count == 0u);
                expect(count_thread_group_insts(kernel) == 0u);
                expect_verifies(m);
            }
        }
    };

    "wave_atomic_divergent_address_is_skipped_and_counted"_test = [] {
        Module m;
        BasicBlock *body = nullptr;
        auto *kernel = make_kernel(m, body);
        auto *buffer = kernel->create_resource_argument(
            Type::buffer(Type::of<uint32_t>()));
        auto *zero = make_const<uint32_t>(m, 0u);
        auto *one = make_const<uint32_t>(m, 1u);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *thread_id = m.create_thread_id();
        auto *thread_id_x = b.call(
            Type::of<uint32_t>(), ArithmeticOp::EXTRACT,
            {thread_id, zero});
        static_cast<void>(emit_fetch_op(
            b, AtomicOp::FETCH_ADD, Type::of<uint32_t>(),
            buffer, thread_id_x, one));
        b.return_void();
        expect_verifies(m);

        PassReport report;
        auto info = wave_atomic_optimizer_pass_run_on_module(&m, {}, &report);
        expect(!info.changed());
        expect(info.optimized_atomic_count == 0u);
        expect(info.skipped_divergent_addr_count == 1u);
        expect(count_thread_group_insts(kernel) == 0u);
        expect(report_value(report, "skipped_divergent_addr") == 1u);
        expect(report_value(report, "optimized_atomic") == 0u);
        expect_verifies(m);
    };

    "wave_atomic_float_add_fast_math_gating"_test = [] {
        auto run_case = [](WaveAtomicOptimizerOptions options, bool used) {
            Module m;
            BasicBlock *body = nullptr;
            auto *kernel = make_kernel(m, body);
            auto *buffer = kernel->create_resource_argument(
                Type::buffer(Type::of<float>()));
            auto *value = kernel->create_value_argument(Type::of<float>());
            auto *zero = make_const<uint32_t>(m, 0u);
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *atomic = emit_fetch_op(
                b, AtomicOp::FETCH_ADD, Type::of<float>(),
                buffer, zero, value);
            if (used) {
                auto *out = b.alloca_local(Type::of<float>());
                static_cast<void>(b.store(out, atomic));
            }
            b.return_void();
            expect_verifies(m);
            auto info = wave_atomic_optimizer_pass_run_on_module(&m, options);
            expect_verifies(m);
            return std::tuple{
                info.optimized_atomic_count,
                info.optimized_float_add_count,
                count_thread_group_ops(kernel, ThreadGroupOp::WARP_ACTIVE_SUM),
                count_thread_group_ops(kernel, ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE),
            };
        };
        // Disabled by either flag.
        {
            auto [optimized, float_add, sum, first] =
                run_case({.enable_fast_math = false,
                          .allow_float_atomic_add = false}, false);
            expect(optimized == 0u && float_add == 0u && sum == 0u && first == 0u);
        }
        {
            auto [optimized, float_add, sum, first] =
                run_case({.enable_fast_math = true,
                          .allow_float_atomic_add = false}, false);
            expect(optimized == 0u && float_add == 0u && sum == 0u && first == 0u);
        }
        {
            auto [optimized, float_add, sum, first] =
                run_case({.enable_fast_math = false,
                          .allow_float_atomic_add = true}, false);
            expect(optimized == 0u && float_add == 0u && sum == 0u && first == 0u);
        }
        // Used return value is never aggregated, even under fast math.
        {
            auto [optimized, float_add, sum, first] =
                run_case({.enable_fast_math = true,
                          .allow_float_atomic_add = true}, true);
            expect(optimized == 0u && float_add == 0u && sum == 0u && first == 0u);
        }
        // Enabled with unused return value.
        {
            auto [optimized, float_add, sum, first] =
                run_case({.enable_fast_math = true,
                          .allow_float_atomic_add = true}, false);
            expect(optimized == 1u && float_add == 1u && sum == 1u && first == 1u);
        }
    };

    "wave_atomic_int64_gated_on_allow_int64_atomics"_test = [] {
        {
            // Disabled: neither int64 nor uint64 is rewritten.
            for (auto is_signed : {true, false}) {
                Module m;
                BasicBlock *body = nullptr;
                auto *kernel = make_kernel(m, body);
                auto *type = is_signed ? Type::of<int64_t>() : Type::of<uint64_t>();
                auto *buffer = kernel->create_resource_argument(Type::buffer(type));
                auto *zero = make_const<uint32_t>(m, 0u);
                auto *one = is_signed ? static_cast<Value *>(make_const<int64_t>(m, 1)) :
                                        static_cast<Value *>(make_const<uint64_t>(m, 1ull));
                XIRBuilder b;
                b.set_insertion_point(body);
                static_cast<void>(emit_fetch_op(
                    b, AtomicOp::FETCH_ADD, type, buffer, zero, one));
                b.return_void();
                expect_verifies(m);
                auto info = wave_atomic_optimizer_pass_run_on_module(
                    &m, {.allow_int64_atomics = false});
                expect(!info.changed());
                expect(count_thread_group_insts(kernel) == 0u);
                expect_verifies(m);
            }
        }
        {
            // Signed int64 const-1 used: count bits cast with STATIC_CAST.
            Module m;
            BasicBlock *body = nullptr;
            auto *kernel = make_kernel(m, body);
            auto *buffer = kernel->create_resource_argument(
                Type::buffer(Type::of<int64_t>()));
            auto *zero = make_const<uint32_t>(m, 0u);
            auto *one = make_const<int64_t>(m, 1);
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *out = b.alloca_local(Type::of<int64_t>());
            auto *atomic = emit_fetch_op(
                b, AtomicOp::FETCH_ADD, Type::of<int64_t>(),
                buffer, zero, one);
            static_cast<void>(b.store(out, atomic));
            b.return_void();
            expect_verifies(m);
            auto info = wave_atomic_optimizer_pass_run_on_module(
                &m, {.allow_int64_atomics = true});
            expect(info.optimized_atomic_count == 1u);
            expect(info.optimized_const_inc_count == 1u);
            expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_ACTIVE_COUNT_BITS) == 1u);
            expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_PREFIX_COUNT_BITS) == 1u);
            expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE) == 1u);
            expect(count_casts(kernel, CastOp::STATIC_CAST,
                               Type::of<int64_t>(), Type::of<uint32_t>()) == 2u);
            expect_verifies(m);
        }
        {
            // Unsigned uint64 general sum with unused return.
            Module m;
            BasicBlock *body = nullptr;
            auto *kernel = make_kernel(m, body);
            auto *buffer = kernel->create_resource_argument(
                Type::buffer(Type::of<uint64_t>()));
            auto *index = kernel->create_value_argument(Type::of<uint32_t>());
            auto *value = kernel->create_value_argument(Type::of<uint64_t>());
            XIRBuilder b;
            b.set_insertion_point(body);
            static_cast<void>(emit_fetch_op(
                b, AtomicOp::FETCH_ADD, Type::of<uint64_t>(),
                buffer, index, value));
            b.return_void();
            expect_verifies(m);
            auto info = wave_atomic_optimizer_pass_run_on_module(
                &m, {.allow_int64_atomics = true});
            expect(info.optimized_atomic_count == 1u);
            expect(info.optimized_const_inc_count == 0u);
            expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_ACTIVE_SUM) == 1u);
            expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_PREFIX_SUM) == 0u);
            expect_verifies(m);
        }
    };

    "wave_atomic_memory_scope_gating"_test = [] {
        {
            // Shared memory gated on allow_shared_memory_atomics.
            auto run_shared = [](bool allow_shared) {
                Module m;
                BasicBlock *body = nullptr;
                auto *kernel = make_kernel(m, body);
                auto *zero = make_const<uint32_t>(m, 0u);
                auto *one = make_const<uint32_t>(m, 1u);
                XIRBuilder b;
                b.set_insertion_point(body);
                auto *shared = b.alloca_shared(
                    Type::array(Type::of<uint32_t>(), 4u));
                static_cast<void>(emit_fetch_op(
                    b, AtomicOp::FETCH_ADD, Type::of<uint32_t>(),
                    shared, zero, one));
                b.return_void();
                expect_verifies(m);
                auto info = wave_atomic_optimizer_pass_run_on_module(
                    &m, {.allow_shared_memory_atomics = allow_shared});
                expect_verifies(m);
                return std::pair{info.optimized_atomic_count,
                                 count_thread_group_insts(kernel)};
            };
            {
                auto [optimized, group_ops] = run_shared(true);
                expect(optimized == 1u);
                expect(group_ops != 0u);
            }
            {
                auto [optimized, group_ops] = run_shared(false);
                expect(optimized == 0u);
                expect(group_ops == 0u);
            }
        }
        {
            // Local private alloca is never aggregated. Note that the XIR
            // verifier itself rejects atomics on private allocas, so the pass
            // guard is defense-in-depth for malformed inputs; this case
            // deliberately skips module verification.
            Module m;
            BasicBlock *body = nullptr;
            auto *kernel = make_kernel(m, body);
            auto *zero = make_const<uint32_t>(m, 0u);
            auto *one = make_const<uint32_t>(m, 1u);
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *local = b.alloca_local(
                Type::array(Type::of<uint32_t>(), 4u));
            static_cast<void>(emit_fetch_op(
                b, AtomicOp::FETCH_ADD, Type::of<uint32_t>(),
                local, zero, one));
            b.return_void();
            auto info = wave_atomic_optimizer_pass_run_on_module(&m);
            expect(!info.changed());
            expect(info.optimized_atomic_count == 0u);
            expect(info.skipped_divergent_addr_count == 0u);
            expect(count_thread_group_insts(kernel) == 0u);
        }
        {
            // Global resource memory gated on allow_global_memory_atomics.
            auto run_global = [](bool allow_global) {
                Module m;
                BasicBlock *body = nullptr;
                auto *kernel = make_kernel(m, body);
                auto *buffer = kernel->create_resource_argument(
                    Type::buffer(Type::of<uint32_t>()));
                auto *zero = make_const<uint32_t>(m, 0u);
                auto *one = make_const<uint32_t>(m, 1u);
                XIRBuilder b;
                b.set_insertion_point(body);
                static_cast<void>(emit_fetch_op(
                    b, AtomicOp::FETCH_ADD, Type::of<uint32_t>(),
                    buffer, zero, one));
                b.return_void();
                expect_verifies(m);
                auto info = wave_atomic_optimizer_pass_run_on_module(
                    &m, {.allow_global_memory_atomics = allow_global});
                expect_verifies(m);
                return std::pair{info.optimized_atomic_count,
                                 count_thread_group_insts(kernel)};
            };
            {
                auto [optimized, group_ops] = run_global(true);
                expect(optimized == 1u);
                expect(group_ops != 0u);
            }
            {
                auto [optimized, group_ops] = run_global(false);
                expect(optimized == 0u);
                expect(group_ops == 0u);
            }
        }
    };

    "wave_atomic_exchange_and_compare_exchange_never_rewritten"_test = [] {
        Module m;
        BasicBlock *body = nullptr;
        auto *kernel = make_kernel(m, body);
        auto *buffer = kernel->create_resource_argument(
            Type::buffer(Type::of<uint32_t>()));
        auto *zero = make_const<uint32_t>(m, 0u);
        auto *one = make_const<uint32_t>(m, 1u);
        XIRBuilder b;
        b.set_insertion_point(body);
        std::array<Value *, 1u> indices{zero};
        auto index_span = luisa::span<Value *const>{indices};
        static_cast<void>(b.atomic_exchange(
            Type::of<uint32_t>(), buffer, index_span, one));
        static_cast<void>(b.atomic_compare_exchange(
            Type::of<uint32_t>(), buffer, index_span, zero, one));
        b.return_void();
        expect_verifies(m);
        auto info = wave_atomic_optimizer_pass_run_on_module(&m);
        expect(!info.changed());
        expect(info.optimized_atomic_count == 0u);
        expect(count_thread_group_insts(kernel) == 0u);
        expect(count_atomics(kernel) == 2u);
        expect_verifies(m);
    };

    "wave_atomic_already_single_lane_guarded_not_double_aggregated"_test = [] {
        {
            // if (WARP_IS_FIRST_ACTIVE_LANE()) { atomic; }
            Module m;
            BasicBlock *body = nullptr;
            auto *kernel = make_kernel(m, body);
            auto *then_block = kernel->create_basic_block();
            auto *merge_block = kernel->create_basic_block();
            auto *buffer = kernel->create_resource_argument(
                Type::buffer(Type::of<uint32_t>()));
            auto *zero = make_const<uint32_t>(m, 0u);
            auto *one = make_const<uint32_t>(m, 1u);
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *flag = b.call(
                Type::of<bool>(), ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE,
                luisa::span<Value *const>{});
            b.cond_br(flag, then_block, merge_block);
            b.set_insertion_point(then_block);
            static_cast<void>(emit_fetch_op(
                b, AtomicOp::FETCH_ADD, Type::of<uint32_t>(),
                buffer, zero, one));
            b.br(merge_block);
            b.set_insertion_point(merge_block);
            b.return_void();
            expect_verifies(m);
            auto info = wave_atomic_optimizer_pass_run_on_module(&m);
            expect(!info.changed());
            expect(info.optimized_atomic_count == 0u);
            // Only the original explicit WARP_IS_FIRST_ACTIVE_LANE remains.
            expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE) == 1u);
            expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_ACTIVE_COUNT_BITS) == 0u);
            expect_verifies(m);
        }
        {
            // if (!WARP_IS_FIRST_ACTIVE_LANE()) { skip } else { atomic; }
            Module m;
            BasicBlock *body = nullptr;
            auto *kernel = make_kernel(m, body);
            auto *skip_block = kernel->create_basic_block();
            auto *then_block = kernel->create_basic_block();
            auto *merge_block = kernel->create_basic_block();
            auto *buffer = kernel->create_resource_argument(
                Type::buffer(Type::of<uint32_t>()));
            auto *zero = make_const<uint32_t>(m, 0u);
            auto *one = make_const<uint32_t>(m, 1u);
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *flag = b.call(
                Type::of<bool>(), ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE,
                luisa::span<Value *const>{});
            auto *negated = b.call(
                Type::of<bool>(), ArithmeticOp::UNARY_BIT_NOT,
                std::initializer_list<Value *>{flag});
            b.cond_br(negated, skip_block, then_block);
            b.set_insertion_point(skip_block);
            b.br(merge_block);
            b.set_insertion_point(then_block);
            static_cast<void>(emit_fetch_op(
                b, AtomicOp::FETCH_ADD, Type::of<uint32_t>(),
                buffer, zero, one));
            b.br(merge_block);
            b.set_insertion_point(merge_block);
            b.return_void();
            expect_verifies(m);
            auto info = wave_atomic_optimizer_pass_run_on_module(&m);
            expect(!info.changed());
            expect(info.optimized_atomic_count == 0u);
            expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_ACTIVE_COUNT_BITS) == 0u);
            expect_verifies(m);
        }
    };

    "wave_atomic_multiple_in_block_and_successor_phi_update"_test = [] {
        Module m;
        BasicBlock *entry = nullptr;
        auto *kernel = make_kernel(m, entry);
        auto *succ = kernel->create_basic_block();
        auto *buffer = kernel->create_resource_argument(
            Type::buffer(Type::of<uint32_t>()));
        auto *zero = make_const<uint32_t>(m, 0u);
        auto *one = make_const<uint32_t>(m, 1u);
        auto *val = kernel->create_value_argument(Type::of<uint32_t>());
        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *out = b.alloca_local(Type::of<uint32_t>());
        auto *a1 = emit_fetch_op(
            b, AtomicOp::FETCH_ADD, Type::of<uint32_t>(),
            buffer, zero, one);
        auto *a2 = emit_fetch_op(
            b, AtomicOp::FETCH_ADD, Type::of<uint32_t>(),
            buffer, zero, val);
        auto *sum = b.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
            std::initializer_list<Value *>{a1, a2});
        b.br(succ);
        b.set_insertion_point(succ);
        auto *phi1 = b.phi(Type::of<uint32_t>(), {{a1, entry}});
        auto *phi2 = b.phi(Type::of<uint32_t>(), {{a2, entry}});
        auto *phi3 = b.phi(Type::of<uint32_t>(), {{sum, entry}});
        auto *t = b.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
            std::initializer_list<Value *>{phi1, phi2});
        auto *u = b.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
            std::initializer_list<Value *>{t, phi3});
        static_cast<void>(b.store(out, u));
        b.return_void();
        expect_verifies(m);

        auto info = wave_atomic_optimizer_pass_run_on_module(&m);
        expect(info.optimized_atomic_count == 2u);
        expect(info.optimized_const_inc_count == 1u);
        expect(info.optimized_float_add_count == 0u);
        expect(info.skipped_divergent_addr_count == 0u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE) == 2u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE) == 2u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_ACTIVE_COUNT_BITS) == 1u);
        expect(count_thread_group_ops(kernel, ThreadGroupOp::WARP_ACTIVE_SUM) == 1u);
        // Three original successor PHIs + two PHIs for the two rewritten atomics.
        expect(count_phis(kernel) == 5u);
        // Every successor PHI must now be fed by the final split block, whose
        // terminator branches to `succ`.
        for (auto *phi : {phi1, phi2, phi3}) {
            expect(phi->incoming_count() == 1u);
            auto incoming = phi->incoming(0u);
            expect(incoming.block != nullptr);
            expect(incoming.block != entry);
            if (incoming.block != nullptr) {
                expect(incoming.block->is_terminated());
                if (incoming.block->is_terminated()) {
                    auto *terminator = incoming.block->terminator();
                    expect(terminator->isa<BranchInst>());
                    if (terminator->isa<BranchInst>()) {
                        expect(static_cast<BranchInst *>(terminator)->target_block() == succ);
                    }
                }
            }
        }
        expect_verifies(m);
        expect_lowers_and_restructures(m);
    };

    "wave_atomic_structured_cfg_and_coro_fail_closed"_test = [] {
        {
            // Structured control flow: must reject without mutation.
            Module m;
            BasicBlock *body = nullptr;
            auto *kernel = make_kernel(m, body);
            auto *buffer = kernel->create_resource_argument(
                Type::buffer(Type::of<uint32_t>()));
            auto *zero = make_const<uint32_t>(m, 0u);
            auto *one = make_const<uint32_t>(m, 1u);
            auto *true_const = m.create_constant_one(Type::of<bool>());
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *loop = b.loop();
            auto *prep = loop->create_prepare_block();
            auto *loop_body = loop->create_body_block();
            auto *update = loop->create_update_block();
            auto *merge = loop->create_merge_block();
            b.set_insertion_point(prep);
            b.cond_br(true_const, loop_body, merge);
            b.set_insertion_point(loop_body);
            static_cast<void>(emit_fetch_op(
                b, AtomicOp::FETCH_ADD, Type::of<uint32_t>(),
                buffer, zero, one));
            b.br(update);
            b.set_insertion_point(update);
            b.cond_br(true_const, prep, merge);
            b.set_insertion_point(merge);
            b.return_void();
            expect_verifies(m);
            auto info = wave_atomic_optimizer_pass_run_on_module(&m);
            expect(!info.changed());
            expect(info.optimized_atomic_count == 0u);
            expect(count_thread_group_insts(kernel) == 0u);
            expect_verifies(m);
        }
        {
            // Coroutine control flow: must reject without mutation.
            Module m;
            BasicBlock *entry = nullptr;
            auto *kernel = make_kernel(m, entry);
            auto *resume = kernel->create_basic_block();
            auto *buffer = kernel->create_resource_argument(
                Type::buffer(Type::of<uint32_t>()));
            auto *zero = make_const<uint32_t>(m, 0u);
            auto *one = make_const<uint32_t>(m, 1u);
            XIRBuilder b;
            b.set_insertion_point(entry);
            static_cast<void>(emit_fetch_op(
                b, AtomicOp::FETCH_ADD, Type::of<uint32_t>(),
                buffer, zero, one));
            b.coro_suspend(1u, "edge", nullptr);
            b.set_insertion_point(resume);
            b.coro_resume(1u, nullptr);
            b.return_void();
            expect_verifies(m);
            auto info = wave_atomic_optimizer_pass_run_on_module(&m);
            expect(!info.changed());
            expect(info.optimized_atomic_count == 0u);
            expect(count_thread_group_insts(kernel) == 0u);
            expect_verifies(m);
        }
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    reg_wave_atomic_optimizer();
    return 0;
}
