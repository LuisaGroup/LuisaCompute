// Test for the GPU speculative_execution pass and uniformity-filtered
// if_conversion / loop_unswitch policies (Plan 10 Part B).
// This test covers:
// - hoisting cheap ADD/MUL/FMA from a divergent single-arm conditional into
//   the header and collapsing the branch to SELECT via simplify_cfg
// - the subgroup-uniformity gate (kernel arguments and WARP_ACTIVE_ANY)
// - rejection of unsafe/expensive operations (integer div/mod, buffer reads,
//   loads/stores, barriers, warp collectives, clock, transcendentals, float to
//   int casts) and opt-in float division
// - speculation cost/count/not-hoisted budgets
// - metadata preservation, verifier cleanliness, idempotency, and pass reports
// - fail-closed behavior for structured CFG, coroutine boundaries, and
//   unterminated blocks
// - uniformity-filtered if_conversion (divergent vs uniform vs cheap uniform)
// - uniformity-filtered loop_unswitch (require_uniform_condition)

#include "ut/ut.hpp"

#include <cstdint>

#include <luisa/ast/type_registry.h>
#include <luisa/core/basic_types.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/clock.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/metadata/comment.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/if_conversion.h>
#include <luisa/xir/passes/loop_unswitch.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/simplify_cfg.h>
#include <luisa/xir/passes/speculative_execution.h>
#include <luisa/xir/special_register.h>
#include <luisa/xir/verifier.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

[[nodiscard]] Value *make_divergent_cond(
    Module &m, XIRBuilder &b) noexcept {
    auto *lane =
        m.create_special_register(DerivedSpecialRegisterTag::WARP_LANE_ID);
    auto *zero = m.create_constant_zero(Type::of<uint32_t>());
    return b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                  {lane, zero});
}

[[nodiscard]] Value *make_warp_any_cond(
    Module &m, XIRBuilder &b) noexcept {
    auto *bool_false = m.create_constant_zero(Type::of<bool>());
    return b.call(Type::of<bool>(), ThreadGroupOp::WARP_ACTIVE_ANY,
                  {bool_false});
}

struct TriangleRun {
    KernelFunction *kernel{nullptr};
    BasicBlock *entry{nullptr};
    BasicBlock *then_block{nullptr};
    BasicBlock *merge{nullptr};
    SpeculativeExecutionInfo info;
};

template<typename BuildArm>
[[nodiscard]] TriangleRun build_and_run_triangle(
    Module &m, const Type *phi_type,
    BuildArm &&build_arm,
    SpeculativeExecutionOptions options = {}) noexcept {
    TriangleRun run;
    run.kernel = m.create_kernel();
    run.entry = run.kernel->create_body_block();
    run.then_block = run.kernel->create_basic_block();
    run.merge = run.kernel->create_basic_block();
    XIRBuilder b;
    b.set_insertion_point(run.entry);
    auto *cond = make_divergent_cond(m, b);
    b.cond_br(cond, run.then_block, run.merge);
    b.set_insertion_point(run.then_block);
    auto *result = build_arm(m, run.kernel, b);
    b.br(run.merge);
    b.set_insertion_point(run.merge);
    if (phi_type != nullptr && result != nullptr) {
        auto *initial = m.create_constant_zero(phi_type);
        b.phi(phi_type,
              {{initial, run.entry}, {result, run.then_block}});
    }
    b.return_void();
    run.info =
        speculative_execution_pass_run_on_function(run.kernel, options);
    return run;
}

[[nodiscard]] size_t instruction_count(const BasicBlock *block) noexcept {
    size_t count = 0u;
    for (auto *inst : block->instructions()) {
        static_cast<void>(inst);
        ++count;
    }
    return count;
}

[[nodiscard]] size_t reachable_block_count(Function *function) noexcept {
    size_t count = 0u;
    if (function == nullptr) { return 0u; }
    if (auto *def = function->definition()) {
        def->traverse_basic_blocks(
            [&](BasicBlock *) noexcept { ++count; });
    }
    return count;
}

[[nodiscard]] bool has_arithmetic_op(
    const BasicBlock *block, ArithmeticOp op) noexcept {
    for (auto *inst : block->instructions()) {
        if (inst->isa<ArithmeticInst>() &&
            static_cast<const ArithmeticInst *>(inst)->op() == op) {
            return true;
        }
    }
    return false;
}

template<typename BuildArm>
void expect_not_hoisted(const char *label, const Type *phi_type,
                        BuildArm &&build_arm) {
    Module m;
    Instruction *planted = nullptr;
    auto run = build_and_run_triangle(
        m, phi_type,
        [&](Module &mod, KernelFunction *kernel,
            XIRBuilder &b) -> Value * {
            planted = build_arm(mod, kernel, b);
            return phi_type != nullptr &&
                           planted != nullptr &&
                           planted->type() != nullptr ?
                       static_cast<Value *>(planted) :
                       nullptr;
        });
    expect(!run.info.changed()) << label;
    expect(run.info.hoisted_inst_count == 0u) << label;
    expect(planted != nullptr) << label;
    if (planted != nullptr) {
        expect(planted->parent_block() == run.then_block) << label;
    }
    expect(xir_verify_module(&m).succeeded()) << label;
}

struct DiamondFixture {
    KernelFunction *kernel{nullptr};
    BasicBlock *entry{nullptr};
    BasicBlock *true_block{nullptr};
    BasicBlock *false_block{nullptr};
    BasicBlock *merge{nullptr};
    ConditionalBranchInst *branch{nullptr};
};

void build_if_conversion_diamond(
    Module &m, DiamondFixture &fx,
    bool divergent_cond, bool warp_uniform_cond,
    size_t ops_per_side, bool put_sin_in_true_arm = false) noexcept {
    fx = {};
    fx.kernel = m.create_kernel();
    auto *kernel = fx.kernel;
    fx.entry = kernel->create_body_block();
    fx.true_block = kernel->create_basic_block();
    fx.false_block = kernel->create_basic_block();
    fx.merge = kernel->create_basic_block();
    auto *a = kernel->create_value_argument(Type::of<uint32_t>());
    auto *one = m.create_constant_one(Type::of<uint32_t>());
    XIRBuilder b;
    b.set_insertion_point(fx.entry);
    Value *cond = nullptr;
    if (divergent_cond) {
        cond = make_divergent_cond(m, b);
    } else if (warp_uniform_cond) {
        cond = make_warp_any_cond(m, b);
    } else {
        cond = kernel->create_value_argument(Type::of<bool>());
    }
    fx.branch = b.cond_br(cond, fx.true_block, fx.false_block);
    b.set_insertion_point(fx.true_block);
    Value *true_value = nullptr;
    if (put_sin_in_true_arm) {
        auto *one_f = m.create_constant_one(Type::of<float>());
        true_value = b.call(Type::of<float>(), ArithmeticOp::SIN, {one_f});
    } else {
        true_value = a;
        for (size_t i = 0u; i < ops_per_side; ++i) {
            true_value = b.call(Type::of<uint32_t>(),
                                ArithmeticOp::BINARY_ADD,
                                {true_value, one});
        }
    }
    b.br(fx.merge);
    b.set_insertion_point(fx.false_block);
    Value *false_value = nullptr;
    if (put_sin_in_true_arm) {
        false_value = m.create_constant_zero(Type::of<float>());
    } else {
        false_value = a;
        for (size_t i = 0u; i < ops_per_side; ++i) {
            false_value = b.call(Type::of<uint32_t>(),
                                 ArithmeticOp::BINARY_ADD,
                                 {false_value, one});
        }
    }
    b.br(fx.merge);
    b.set_insertion_point(fx.merge);
    b.phi(put_sin_in_true_arm ? Type::of<float>() : Type::of<uint32_t>(),
          {{true_value, fx.true_block},
           {false_value, fx.false_block}});
    b.return_void();
}

struct UnswitchFixture {
    CallableFunction *function{nullptr};
    BasicBlock *preheader{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *exit{nullptr};
    ConditionalBranchInst *candidate{nullptr};
};

void build_loop_unswitch_fixture(
    Module &m, UnswitchFixture &fx,
    bool divergent_condition) noexcept {
    fx = {};
    fx.function = m.create_callable(Type::of<uint32_t>());
    auto *function = fx.function;
    auto *input =
        function->create_value_argument(Type::of<uint32_t>());
    auto *bool_input =
        function->create_value_argument(Type::of<bool>());
    fx.preheader = function->create_body_block();
    fx.header = function->create_basic_block();
    auto *body = function->create_basic_block();
    auto *true_block = function->create_basic_block();
    auto *false_block = function->create_basic_block();
    auto *latch = function->create_basic_block();
    fx.exit = function->create_basic_block();
    auto *zero = m.create_constant_zero(Type::of<uint32_t>());
    auto *one = m.create_constant_one(Type::of<uint32_t>());
    uint32_t two_value = 2u;
    uint32_t four_value = 4u;
    auto *two = m.create_constant(Type::of<uint32_t>(), &two_value);
    auto *four = m.create_constant(Type::of<uint32_t>(), &four_value);
    XIRBuilder b;
    b.set_insertion_point(fx.preheader);
    Value *selector = nullptr;
    if (divergent_condition) {
        auto *lane = m.create_special_register(
            DerivedSpecialRegisterTag::WARP_LANE_ID);
        selector = b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                          {lane, zero});
    } else {
        // Subgroup-uniform but not workgroup-uniform: exercises SUBGROUP scope.
        selector = b.call(Type::of<bool>(), ThreadGroupOp::WARP_ACTIVE_ANY,
                          {bool_input});
    }
    b.br(fx.header);
    b.set_insertion_point(fx.header);
    auto *index = b.phi(Type::of<uint32_t>());
    auto *accumulator = b.phi(Type::of<uint32_t>());
    auto *continue_condition = b.call(
        Type::of<bool>(), ArithmeticOp::BINARY_LESS, {index, four});
    b.cond_br(continue_condition, body, fx.exit);
    b.set_insertion_point(body);
    fx.candidate = b.cond_br(selector, true_block, false_block);
    b.set_insertion_point(true_block);
    auto *true_value = b.call(
        Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
        {accumulator, input});
    b.br(latch);
    b.set_insertion_point(false_block);
    auto *false_value = b.call(
        Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
        {accumulator, two});
    b.br(latch);
    b.set_insertion_point(latch);
    auto *next_accumulator = b.phi(
        Type::of<uint32_t>(),
        {{true_value, true_block}, {false_value, false_block}});
    auto *next_index = b.call(
        Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {index, one});
    b.br(fx.header);
    index->add_incoming(zero, fx.preheader);
    index->add_incoming(next_index, latch);
    accumulator->add_incoming(zero, fx.preheader);
    accumulator->add_incoming(next_accumulator, latch);
    b.set_insertion_point(fx.exit);
    b.return_(accumulator);
}

}// namespace

void reg_speculative_execution() {

    "speculative_execution_hoists_cheap_alu_and_folds_to_select"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *entry = kernel->create_body_block();
        auto *then_block = kernel->create_basic_block();
        auto *merge = kernel->create_basic_block();
        auto *a = kernel->create_value_argument(Type::of<float>());
        auto *b = kernel->create_value_argument(Type::of<float>());
        auto *c = kernel->create_value_argument(Type::of<float>());
        auto *zero = m.create_constant_zero(Type::of<float>());
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *cond = make_divergent_cond(m, builder);
        auto *branch = builder.cond_br(cond, then_block, merge);
        builder.set_insertion_point(then_block);
        auto *add = builder.call(
            Type::of<float>(), ArithmeticOp::BINARY_ADD, {a, b});
        auto *mul = builder.call(
            Type::of<float>(), ArithmeticOp::BINARY_MUL, {add, c});
        auto *fma = builder.call(
            Type::of<float>(), ArithmeticOp::FMA, {mul, a, b});
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.phi(Type::of<float>(),
                    {{zero, entry}, {fma, then_block}});
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = speculative_execution_pass_run_on_function(kernel);
        expect(info.changed());
        expect(info.hoisted_inst_count == 3u);
        expect(info.simplified_branch_count == 1u);
        expect(add->parent_block() == entry);
        expect(mul->parent_block() == entry);
        expect(fma->parent_block() == entry);
        expect(add->next() == mul);
        expect(mul->next() == fma);
        expect(fma->next() == branch);
        expect(instruction_count(then_block) == 1u);
        expect(xir_verify_module(&m).succeeded());

        auto second = speculative_execution_pass_run_on_function(kernel);
        expect(!second.changed());
        expect(second.hoisted_inst_count == 0u);
        expect(second.simplified_branch_count == 0u);

        auto cleanup = simplify_cfg_pass_run_on_function(kernel);
        expect(cleanup.changed());
        expect(cleanup.folded_empty_diamond_to_select_count >= 1u);
        size_t conditional_branch_count = 0u;
        kernel->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->isa<ConditionalBranchInst>()) {
                ++conditional_branch_count;
            }
        });
        expect(conditional_branch_count == 0u);
        expect(has_arithmetic_op(entry, ArithmeticOp::SELECT));
        expect(reachable_block_count(kernel) <= 2u);
        expect(xir_verify_module(&m).succeeded());
    };

    "speculative_execution_uniformity_gate_and_opt_out"_test = [] {
        {
            Module m;
            auto *kernel = m.create_kernel();
            auto *entry = kernel->create_body_block();
            auto *then_block = kernel->create_basic_block();
            auto *merge = kernel->create_basic_block();
            auto *uniform_cond =
                kernel->create_value_argument(Type::of<bool>());
            auto *zero = m.create_constant_zero(Type::of<uint32_t>());
            auto *one = m.create_constant_one(Type::of<uint32_t>());
            XIRBuilder builder;
            builder.set_insertion_point(entry);
            builder.cond_br(uniform_cond, then_block, merge);
            builder.set_insertion_point(then_block);
            auto *add = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                {zero, one});
            builder.br(merge);
            builder.set_insertion_point(merge);
            builder.phi(Type::of<uint32_t>(),
                        {{zero, entry}, {add, then_block}});
            builder.return_void();
            expect(xir_verify_module(&m).succeeded());

            auto skipped =
                speculative_execution_pass_run_on_function(kernel);
            expect(!skipped.changed());
            expect(add->parent_block() == then_block);
            expect(xir_verify_module(&m).succeeded());

            auto forced = speculative_execution_pass_run_on_function(
                kernel, {.only_divergent_branches = false});
            expect(forced.hoisted_inst_count == 1u);
            expect(forced.simplified_branch_count == 1u);
            expect(add->parent_block() == entry);
            expect(xir_verify_module(&m).succeeded());
        }
        {
            // WARP_ACTIVE_ANY is subgroup-uniform (but not workgroup-uniform):
            // the default SUBGROUP gate must skip it.
            Module m;
            auto *kernel = m.create_kernel();
            auto *entry = kernel->create_body_block();
            auto *then_block = kernel->create_basic_block();
            auto *merge = kernel->create_basic_block();
            auto *zero = m.create_constant_zero(Type::of<uint32_t>());
            auto *one = m.create_constant_one(Type::of<uint32_t>());
            XIRBuilder builder;
            builder.set_insertion_point(entry);
            auto *cond = make_warp_any_cond(m, builder);
            builder.cond_br(cond, then_block, merge);
            builder.set_insertion_point(then_block);
            auto *add = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                {zero, one});
            builder.br(merge);
            builder.set_insertion_point(merge);
            builder.phi(Type::of<uint32_t>(),
                        {{zero, entry}, {add, then_block}});
            builder.return_void();
            expect(xir_verify_module(&m).succeeded());

            auto skipped =
                speculative_execution_pass_run_on_function(kernel);
            expect(!skipped.changed());
            expect(add->parent_block() == then_block);

            auto forced = speculative_execution_pass_run_on_function(
                kernel, {.only_divergent_branches = false});
            expect(forced.hoisted_inst_count == 1u);
            expect(add->parent_block() == entry);
            expect(xir_verify_module(&m).succeeded());
        }
    };

    "speculative_execution_rejects_unsafe_and_expensive_ops"_test = [] {
    expect_not_hoisted(
        "integer BINARY_DIV", Type::of<int>(),
        [](Module &, KernelFunction *kernel, XIRBuilder &b) -> Instruction * {
            auto *dividend = kernel->create_value_argument(Type::of<int>());
            auto *divisor = kernel->create_value_argument(Type::of<int>());
            return b.call(Type::of<int>(), ArithmeticOp::BINARY_DIV,
                          {dividend, divisor});
        });

    expect_not_hoisted(
        "integer BINARY_MOD", Type::of<int>(),
        [](Module &, KernelFunction *kernel, XIRBuilder &b) -> Instruction * {
            auto *dividend = kernel->create_value_argument(Type::of<int>());
            auto *divisor = kernel->create_value_argument(Type::of<int>());
            return b.call(Type::of<int>(), ArithmeticOp::BINARY_MOD,
                          {dividend, divisor});
        });

        expect_not_hoisted(
            "variable BINARY_SHIFT_LEFT", Type::of<uint32_t>(),
            [](Module &m, KernelFunction *, XIRBuilder &b) -> Instruction * {
                auto *zero = m.create_constant_zero(Type::of<uint32_t>());
                auto *one = m.create_constant_one(Type::of<uint32_t>());
                return b.call(Type::of<uint32_t>(),
                              ArithmeticOp::BINARY_SHIFT_LEFT,
                              {one, zero});
            });

        expect_not_hoisted(
            "BUFFER_READ", Type::of<uint32_t>(),
            [](Module &m, KernelFunction *kernel,
               XIRBuilder &b) -> Instruction * {
                auto *buffer = kernel->create_resource_argument(
                    Type::buffer(Type::of<uint32_t>()));
                auto *zero = m.create_constant_zero(Type::of<uint32_t>());
                return b.call(Type::of<uint32_t>(),
                              ResourceReadOp::BUFFER_READ,
                              {buffer, zero});
            });

        expect_not_hoisted(
            "LoadInst", Type::of<uint32_t>(),
            [](Module &, KernelFunction *, XIRBuilder &b) -> Instruction * {
                auto *local = b.alloca_local(Type::of<uint32_t>());
                return b.load(Type::of<uint32_t>(), local);
            });

        expect_not_hoisted(
            "StoreInst", nullptr,
            [](Module &m, KernelFunction *, XIRBuilder &b) -> Instruction * {
                auto *local = b.alloca_local(Type::of<uint32_t>());
                auto *zero = m.create_constant_zero(Type::of<uint32_t>());
                return b.store(local, zero);
            });

        expect_not_hoisted(
            "SYNCHRONIZE_BLOCK", nullptr,
            [](Module &, KernelFunction *, XIRBuilder &b) -> Instruction * {
                return b.synchronize_block();
            });

        expect_not_hoisted(
            "WARP_ACTIVE_SUM", Type::of<uint32_t>(),
            [](Module &m, KernelFunction *, XIRBuilder &b) -> Instruction * {
                auto *zero = m.create_constant_zero(Type::of<uint32_t>());
                return b.call(Type::of<uint32_t>(),
                              ThreadGroupOp::WARP_ACTIVE_SUM, {zero});
            });

        expect_not_hoisted(
            "CLOCK", nullptr,
            [](Module &, KernelFunction *, XIRBuilder &b) -> Instruction * {
                return b.clock();
            });

        expect_not_hoisted(
            "float SIN exceeds default budget", Type::of<float>(),
            [](Module &m, KernelFunction *, XIRBuilder &b) -> Instruction * {
                float one = 1.0f;
                auto *x = m.create_constant(Type::of<float>(), &one);
                return b.call(Type::of<float>(), ArithmeticOp::SIN, {x});
            });

        expect_not_hoisted(
            "float EXP exceeds default budget", Type::of<float>(),
            [](Module &m, KernelFunction *, XIRBuilder &b) -> Instruction * {
                float one = 1.0f;
                auto *x = m.create_constant(Type::of<float>(), &one);
                return b.call(Type::of<float>(), ArithmeticOp::EXP, {x});
            });

        expect_not_hoisted(
            "float-to-int STATIC_CAST", Type::of<int>(),
            [](Module &m, KernelFunction *, XIRBuilder &b) -> Instruction * {
                float value = 1.5f;
                auto *x = m.create_constant(Type::of<float>(), &value);
                return b.cast_(Type::of<int>(), CastOp::STATIC_CAST, x);
            });

        expect_not_hoisted(
            "float BINARY_DIV default opt-out", Type::of<float>(),
            [](Module &m, KernelFunction *, XIRBuilder &b) -> Instruction * {
                float one = 1.0f;
                float two = 2.0f;
                auto *lhs = m.create_constant(Type::of<float>(), &one);
                auto *rhs = m.create_constant(Type::of<float>(), &two);
                return b.call(Type::of<float>(), ArithmeticOp::BINARY_DIV,
                              {lhs, rhs});
            });
    };

    "speculative_execution_accepts_safe_casts_gep_and_opt_in_costs"_test = [] {
        // Total integer-to-float static cast is hoistable.
        {
            Module m;
            int32_t integer_value = 7;
            auto *integer =
                m.create_constant(Type::of<int>(), &integer_value);
            auto run = build_and_run_triangle(
                m, Type::of<float>(),
                [&](Module &, KernelFunction *, XIRBuilder &b) -> Value * {
                    return b.cast_(Type::of<float>(),
                                   CastOp::STATIC_CAST, integer);
                });
            expect(run.info.hoisted_inst_count == 1u);
            expect(run.info.simplified_branch_count == 1u);
            expect(xir_verify_module(&m).succeeded());
        }
        // Bitwise cast is hoistable.
        {
            Module m;
            auto *u = m.create_constant_zero(Type::of<uint32_t>());
            auto run = build_and_run_triangle(
                m, Type::of<float>(),
                [&](Module &, KernelFunction *, XIRBuilder &b) -> Value * {
                    return b.cast_(Type::of<float>(),
                                   CastOp::BITWISE_CAST, u);
                });
            expect(run.info.hoisted_inst_count == 1u);
            expect(xir_verify_module(&m).succeeded());
        }
        // GEP whose alloca base dominates the header is hoistable.
        {
            Module m;
            auto *kernel = m.create_kernel();
            auto *entry = kernel->create_body_block();
            auto *then_block = kernel->create_basic_block();
            auto *merge = kernel->create_basic_block();
            auto *zero = m.create_constant_zero(Type::of<uint32_t>());
            auto *array_type =
                Type::array(Type::of<uint32_t>(), 4u);
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *local = b.alloca_local(array_type);
            auto *cond = make_divergent_cond(m, b);
            b.cond_br(cond, then_block, merge);
            b.set_insertion_point(then_block);
            auto *gep = b.gep(Type::of<uint32_t>(), local, {zero});
            b.br(merge);
            b.set_insertion_point(merge);
            b.return_void();
            expect(xir_verify_module(&m).succeeded());
            auto info =
                speculative_execution_pass_run_on_function(kernel);
            expect(info.hoisted_inst_count == 1u);
            expect(gep->parent_block() == entry);
            expect(xir_verify_module(&m).succeeded());
        }
        // Float division is opt-in and costs 3; integer division stays out.
        {
            Module m;
            float one = 1.0f;
            float two = 2.0f;
            auto *lhs = m.create_constant(Type::of<float>(), &one);
            auto *rhs = m.create_constant(Type::of<float>(), &two);
            auto run = build_and_run_triangle(
                m, Type::of<float>(),
                [&](Module &, KernelFunction *, XIRBuilder &b) -> Value * {
                    return b.call(Type::of<float>(),
                                  ArithmeticOp::BINARY_DIV, {lhs, rhs});
                },
                {.max_hoist_cost = 4u, .allow_float_div = true});
            expect(run.info.hoisted_inst_count == 1u);
            expect(xir_verify_module(&m).succeeded());
        }
    {
        Module m;
        auto run = build_and_run_triangle(
            m, Type::of<int>(),
            [&](Module &, KernelFunction *kernel, XIRBuilder &b) -> Value * {
                auto *lhs = kernel->create_value_argument(Type::of<int>());
                auto *rhs = kernel->create_value_argument(Type::of<int>());
                return b.call(Type::of<int>(),
                              ArithmeticOp::BINARY_DIV, {lhs, rhs});
            },
            {.max_hoist_cost = 8u, .allow_float_div = true});
        expect(!run.info.changed());
        expect(xir_verify_module(&m).succeeded());
    }
        // SQRT costs 3 (rejected under budget 2, accepted by default 4).
        {
            Module m;
            float four = 4.0f;
            auto *x = m.create_constant(Type::of<float>(), &four);
            auto rejected = build_and_run_triangle(
                m, Type::of<float>(),
                [&](Module &, KernelFunction *, XIRBuilder &b) -> Value * {
                    return b.call(Type::of<float>(), ArithmeticOp::SQRT, {x});
                },
                {.max_hoist_cost = 2u});
            expect(!rejected.info.changed());
            expect(xir_verify_module(&m).succeeded());
        }
        {
            Module m;
            float four = 4.0f;
            auto *x = m.create_constant(Type::of<float>(), &four);
            auto accepted = build_and_run_triangle(
                m, Type::of<float>(),
                [&](Module &, KernelFunction *, XIRBuilder &b) -> Value * {
                    return b.call(Type::of<float>(), ArithmeticOp::SQRT, {x});
                });
            expect(accepted.info.hoisted_inst_count == 1u);
            expect(xir_verify_module(&m).succeeded());
        }
        // SIN costs 5: accepted once max_hoist_cost reaches 5.
        {
            Module m;
            float one = 1.0f;
            auto *x = m.create_constant(Type::of<float>(), &one);
            auto accepted = build_and_run_triangle(
                m, Type::of<float>(),
                [&](Module &, KernelFunction *, XIRBuilder &b) -> Value * {
                    return b.call(Type::of<float>(), ArithmeticOp::SIN, {x});
                },
                {.max_hoist_cost = 5u});
            expect(accepted.info.hoisted_inst_count == 1u);
            expect(xir_verify_module(&m).succeeded());
        }
    };

    "speculative_execution_respects_budgets"_test = [] {
        {
            Module m;
            Instruction *first = nullptr;
            auto *zero = m.create_constant_zero(Type::of<uint32_t>());
            auto *one = m.create_constant_one(Type::of<uint32_t>());
            auto run = build_and_run_triangle(
                m, Type::of<uint32_t>(),
                [&](Module &, KernelFunction *, XIRBuilder &b) -> Value * {
                    Value *current = zero;
                    for (size_t i = 0u; i < 5u; ++i) {
                        auto *add = b.call(Type::of<uint32_t>(),
                                           ArithmeticOp::BINARY_ADD,
                                           {current, one});
                        if (first == nullptr) { first = add; }
                        current = add;
                    }
                    return current;
                },
                {.max_hoist_cost = 8u, .max_hoist_count = 8u});
            expect(run.info.hoisted_inst_count == 5u);
            expect(run.info.simplified_branch_count == 1u);
            expect(first != nullptr && first->parent_block() == run.entry);
            expect(xir_verify_module(&m).succeeded());
        }
        {
            Module m;
            Instruction *first = nullptr;
            auto *zero = m.create_constant_zero(Type::of<uint32_t>());
            auto *one = m.create_constant_one(Type::of<uint32_t>());
            first = nullptr;
            auto run = build_and_run_triangle(
                m, Type::of<uint32_t>(),
                [&](Module &, KernelFunction *, XIRBuilder &b) -> Value * {
                    Value *current = zero;
                    for (size_t i = 0u; i < 5u; ++i) {
                        auto *add = b.call(Type::of<uint32_t>(),
                                           ArithmeticOp::BINARY_ADD,
                                           {current, one});
                        if (first == nullptr) { first = add; }
                        current = add;
                    }
                    return current;
                },
                {.max_hoist_cost = 3u, .max_hoist_count = 10u});
            expect(run.info.hoisted_inst_count == 3u);
            expect(run.info.simplified_branch_count == 0u);
            expect(first != nullptr && first->parent_block() == run.entry);
            expect(xir_verify_module(&m).succeeded());
        }
        {
            Module m;
            Instruction *first = nullptr;
            auto *zero = m.create_constant_zero(Type::of<uint32_t>());
            auto *one = m.create_constant_one(Type::of<uint32_t>());
            first = nullptr;
            auto run = build_and_run_triangle(
                m, Type::of<uint32_t>(),
                [&](Module &, KernelFunction *, XIRBuilder &b) -> Value * {
                    Value *current = zero;
                    for (size_t i = 0u; i < 5u; ++i) {
                        auto *add = b.call(Type::of<uint32_t>(),
                                           ArithmeticOp::BINARY_ADD,
                                           {current, one});
                        if (first == nullptr) { first = add; }
                        current = add;
                    }
                    return current;
                },
                {.max_hoist_cost = 10u, .max_hoist_count = 2u});
            expect(run.info.hoisted_inst_count == 2u);
            expect(xir_verify_module(&m).succeeded());
        }
// max_not_hoisted breaks the scan on the first unsafe instruction.
{
    Module m;
    Instruction *second_add = nullptr;
    auto *zero = m.create_constant_zero(Type::of<uint32_t>());
    auto *one = m.create_constant_one(Type::of<uint32_t>());
    auto run = build_and_run_triangle(
        m, Type::of<uint32_t>(),
        [&](Module &, KernelFunction *kernel, XIRBuilder &b) -> Value * {
            auto *dividend = kernel->create_value_argument(Type::of<int>());
            auto *divisor = kernel->create_value_argument(Type::of<int>());
            auto *safe1 = b.call(Type::of<uint32_t>(),
                                 ArithmeticOp::BINARY_ADD,
                                 {zero, one});
            auto *unsafe = b.call(Type::of<int>(),
                                  ArithmeticOp::BINARY_DIV,
                                  {dividend, divisor});
            second_add = b.call(Type::of<uint32_t>(),
                                ArithmeticOp::BINARY_ADD,
                                {safe1, one});
            static_cast<void>(unsafe);
            return second_add;
        },
        {.max_not_hoisted = 1u});
    expect(run.info.hoisted_inst_count == 1u);
    expect(second_add != nullptr &&
           second_add->parent_block() == run.then_block);
    expect(xir_verify_module(&m).succeeded());
}
// With tolerance 2 the scan continues past the unsafe op.
{
    Module m;
    Instruction *second_add = nullptr;
    auto *zero = m.create_constant_zero(Type::of<uint32_t>());
    auto *one = m.create_constant_one(Type::of<uint32_t>());
    auto run = build_and_run_triangle(
        m, Type::of<uint32_t>(),
        [&](Module &, KernelFunction *kernel, XIRBuilder &b) -> Value * {
            auto *dividend = kernel->create_value_argument(Type::of<int>());
            auto *divisor = kernel->create_value_argument(Type::of<int>());
            auto *safe1 = b.call(Type::of<uint32_t>(),
                                 ArithmeticOp::BINARY_ADD,
                                 {zero, one});
            auto *unsafe = b.call(Type::of<int>(),
                                  ArithmeticOp::BINARY_DIV,
                                  {dividend, divisor});
            second_add = b.call(Type::of<uint32_t>(),
                                ArithmeticOp::BINARY_ADD,
                                {safe1, one});
            static_cast<void>(unsafe);
            return second_add;
        },
        {.max_not_hoisted = 2u});
    expect(run.info.hoisted_inst_count == 2u);
    expect(second_add != nullptr &&
           second_add->parent_block() == run.entry);
    expect(xir_verify_module(&m).succeeded());
}
    };

    "speculative_execution_preserves_metadata_and_reports"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *entry = kernel->create_body_block();
        auto *then_block = kernel->create_basic_block();
        auto *merge = kernel->create_basic_block();
        auto *zero = m.create_constant_zero(Type::of<uint32_t>());
        auto *one = m.create_constant_one(Type::of<uint32_t>());
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *cond = make_divergent_cond(m, builder);
        builder.cond_br(cond, then_block, merge);
        builder.set_insertion_point(then_block);
        auto *add = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {zero, one});
        add->add_comment("speculation metadata");
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.phi(Type::of<uint32_t>(),
                    {{zero, entry}, {add, then_block}});
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        PassReport report;
        auto info =
            speculative_execution_pass_run_on_module(&m, &report);
        expect(info.changed());
        expect(info.hoisted_inst_count == 1u);
        expect(info.simplified_branch_count == 1u);
        expect(add->parent_block() == entry);
        auto *comment = add->find_metadata<CommentMD>();
        expect(comment != nullptr);
        expect(comment != nullptr &&
               comment->comment() == "speculation metadata");
        auto report_value = [](const PassReport &r,
                               luisa::string_view key) noexcept -> uint64_t {
            for (auto &&entry : r.entries()) {
                if (luisa::string_view{entry.key} == key) {
                    return entry.value;
                }
            }
            return 0u;
        };
        expect(report_value(report, "hoisted_inst") == 1u);
        expect(report_value(report, "simplified_branch") == 1u);
        expect(xir_verify_module(&m).succeeded());

        PassReport second_report;
        auto second =
            speculative_execution_pass_run_on_module(&m, &second_report);
        expect(!second.changed());
        expect(second.hoisted_inst_count == 0u);
        expect(second.simplified_branch_count == 0u);
        expect(report_value(second_report, "hoisted_inst") == 0u);
        expect(report_value(second_report, "simplified_branch") == 0u);
        expect(xir_verify_module(&m).succeeded());
    };

    "speculative_execution_structured_coro_and_unterminated_fail_closed"_test = [] {
        // Structured CFG fails closed (function and module).
        {
            Module m;
            auto *kernel = m.create_kernel();
            auto *entry = kernel->create_body_block();
            auto *cond = kernel->create_value_argument(Type::of<bool>());
            auto *zero = m.create_constant_zero(Type::of<uint32_t>());
            auto *one = m.create_constant_one(Type::of<uint32_t>());
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *if_inst = b.if_(cond);
            auto *true_block = if_inst->create_true_block();
            auto *false_block = if_inst->create_false_block();
            auto *merge = if_inst->create_merge_block();
            b.set_insertion_point(true_block);
            auto *add = b.call(Type::of<uint32_t>(),
                               ArithmeticOp::BINARY_ADD, {zero, one});
            b.br(merge);
            b.set_insertion_point(false_block);
            b.br(merge);
            b.set_insertion_point(merge);
            b.return_void();
            expect(xir_verify_module(&m).succeeded());

            auto info =
                speculative_execution_pass_run_on_function(kernel);
            expect(!info.changed());
            expect(add->parent_block() == true_block);
            PassReport report;
            auto module_info =
                speculative_execution_pass_run_on_module(&m, &report);
            expect(!module_info.changed());
            expect(add->parent_block() == true_block);
            expect(xir_verify_module(&m).succeeded());
        }
        // Coroutine boundary fails closed.
        {
            Module m;
            auto *callable = m.create_callable(nullptr);
            auto *entry = callable->create_body_block();
            auto *then_block = callable->create_basic_block();
            auto *merge = callable->create_basic_block();
            auto *suspend_block = callable->create_basic_block();
            auto *resume_block = callable->create_basic_block();
            auto *zero = m.create_constant_zero(Type::of<uint32_t>());
            auto *one = m.create_constant_one(Type::of<uint32_t>());
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *cond = make_divergent_cond(m, b);
            b.cond_br(cond, then_block, merge);
            b.set_insertion_point(then_block);
            auto *add = b.call(Type::of<uint32_t>(),
                               ArithmeticOp::BINARY_ADD, {zero, one});
            b.br(merge);
            b.set_insertion_point(merge);
            b.cond_br(m.create_constant_one(Type::of<bool>()),
                      suspend_block, resume_block);
            b.set_insertion_point(suspend_block);
            b.coro_suspend(9u, "edge", nullptr);
            b.set_insertion_point(resume_block);
            b.coro_resume(9u, nullptr);
            b.coro_terminate();
            expect(xir_verify_module(&m).succeeded());

            auto info =
                speculative_execution_pass_run_on_function(callable);
            expect(!info.changed());
            expect(add->parent_block() == then_block);
            expect(xir_verify_module(&m).succeeded());
        }
        // Unterminated block fails closed without mutation.
        {
            Module m;
            auto *kernel = m.create_kernel();
            auto *entry = kernel->create_body_block();
            auto *then_block = kernel->create_basic_block();
            auto *merge = kernel->create_basic_block();
            auto *zero = m.create_constant_zero(Type::of<uint32_t>());
            auto *one = m.create_constant_one(Type::of<uint32_t>());
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *cond = make_divergent_cond(m, b);
            b.cond_br(cond, then_block, merge);
            b.set_insertion_point(then_block);
            auto *add = b.call(Type::of<uint32_t>(),
                               ArithmeticOp::BINARY_ADD, {zero, one});
            b.br(merge);
            // merge intentionally left unterminated.
            auto info =
                speculative_execution_pass_run_on_function(kernel);
            expect(!info.changed());
            expect(add->parent_block() == then_block);
        }
    };

    "speculative_execution_does_not_hoist_loop_exit_into_loop_header"_test = [] {
        // A natural loop whose header exits to a unique-predecessor, PHI-free
        // exit block. Hoisting the exit block's pure ALU into the loop header
        // would run post-loop work on every iteration (anti-LICM); the pass
        // must leave the exit block untouched.
        Module m;
        auto *kernel = m.create_kernel();
        auto *entry = kernel->create_body_block();
        auto *header = kernel->create_basic_block();
        auto *body = kernel->create_basic_block();
        auto *latch = kernel->create_basic_block();
        auto *exit_block = kernel->create_basic_block();
        auto *merge = kernel->create_basic_block();
        auto *zero = m.create_constant_zero(Type::of<uint32_t>());
        auto *one = m.create_constant_one(Type::of<uint32_t>());
        auto bound_value = uint32_t{4u};
        auto *bound = m.create_constant(Type::of<uint32_t>(), &bound_value);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(header);
        b.set_insertion_point(header);
        auto *index = b.phi(Type::of<uint32_t>());
        auto *condition = b.call(Type::of<bool>(),
                                 ArithmeticOp::BINARY_LESS,
                                 {index, bound});
        b.cond_br(condition, body, exit_block);
        b.set_insertion_point(body);
        b.br(latch);
        b.set_insertion_point(latch);
        auto *next = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                            {index, one});
        b.br(header);
        index->add_incoming(zero, entry);
        index->add_incoming(next, latch);
        b.set_insertion_point(exit_block);
        auto *exit_add = b.call(Type::of<uint32_t>(),
                                ArithmeticOp::BINARY_ADD, {index, one});
        b.br(merge);
        b.set_insertion_point(merge);
        b.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = speculative_execution_pass_run_on_function(
            kernel, {.only_divergent_branches = false});
        expect(info.hoisted_inst_count == 0u);
        expect(info.simplified_branch_count == 0u);
        expect(!info.changed());
        expect(exit_add->parent_block() == exit_block);
        expect(xir_verify_module(&m).succeeded());
    };

    "speculative_execution_require_empty_arm_is_all_or_nothing"_test = [] {
        auto options = SpeculativeExecutionOptions{
            .only_divergent_branches = true,
            .max_not_hoisted = 5u,
            .max_hoist_cost = 2u,
            .max_hoist_count = 2u,
            .allow_float_div = false,
            .require_empty_arm = true};
        // A non-hoistable instruction remains in the arm: move nothing.
        {
            Module m;
            Instruction *safe_add = nullptr;
            Instruction *unsafe_div = nullptr;
            auto *zero = m.create_constant_zero(Type::of<uint32_t>());
            auto *one = m.create_constant_one(Type::of<uint32_t>());
            auto run = build_and_run_triangle(
                m, nullptr,
                [&](Module &, KernelFunction *kernel,
                    XIRBuilder &b) -> Value * {
                    auto *dividend =
                        kernel->create_value_argument(Type::of<int>());
                    auto *divisor =
                        kernel->create_value_argument(Type::of<int>());
                    safe_add = b.call(Type::of<uint32_t>(),
                                      ArithmeticOp::BINARY_ADD,
                                      {zero, one});
                    unsafe_div = b.call(Type::of<int>(),
                                        ArithmeticOp::BINARY_DIV,
                                        {dividend, divisor});
                    return nullptr;
                },
                options);
            expect(!run.info.changed());
            expect(run.info.hoisted_inst_count == 0u);
            expect(run.info.simplified_branch_count == 0u);
            expect(safe_add != nullptr &&
                   safe_add->parent_block() == run.then_block);
            expect(unsafe_div != nullptr &&
                   unsafe_div->parent_block() == run.then_block);
            expect(xir_verify_module(&m).succeeded());
        }
        // Every instruction is hoistable: the whole arm becomes empty.
        {
            Module m;
            Instruction *first = nullptr;
            Instruction *second = nullptr;
            auto *zero = m.create_constant_zero(Type::of<uint32_t>());
            auto *one = m.create_constant_one(Type::of<uint32_t>());
            auto run = build_and_run_triangle(
                m, Type::of<uint32_t>(),
                [&](Module &, KernelFunction *, XIRBuilder &b) -> Value * {
                    first = b.call(Type::of<uint32_t>(),
                                   ArithmeticOp::BINARY_ADD,
                                   {zero, one});
                    second = b.call(Type::of<uint32_t>(),
                                    ArithmeticOp::BINARY_ADD,
                                    {first, one});
                    return second;
                },
                options);
            expect(run.info.changed());
            expect(run.info.hoisted_inst_count == 2u);
            expect(run.info.simplified_branch_count == 1u);
            expect(first != nullptr && first->parent_block() == run.entry);
            expect(second != nullptr && second->parent_block() == run.entry);
            expect(instruction_count(run.then_block) == 1u);
            expect(xir_verify_module(&m).succeeded());
        }
        // Whole-arm cost over budget: still move nothing.
        {
            Module m;
            Instruction *first = nullptr;
            auto *zero = m.create_constant_zero(Type::of<uint32_t>());
            auto *one = m.create_constant_one(Type::of<uint32_t>());
            auto budget_options = options;
            budget_options.max_hoist_cost = 1u;
            auto run = build_and_run_triangle(
                m, Type::of<uint32_t>(),
                [&](Module &, KernelFunction *, XIRBuilder &b) -> Value * {
                    first = b.call(Type::of<uint32_t>(),
                                   ArithmeticOp::BINARY_ADD,
                                   {zero, one});
                    auto *second = b.call(Type::of<uint32_t>(),
                                          ArithmeticOp::BINARY_ADD,
                                          {first, one});
                    return second;
                },
                budget_options);
            expect(!run.info.changed());
            expect(run.info.hoisted_inst_count == 0u);
            expect(first != nullptr && first->parent_block() == run.then_block);
            expect(xir_verify_module(&m).succeeded());
        }
    };
}

void reg_uniformity_filtered_policies() {

    "if_conversion_uniformity_filter_policy"_test = [] {
        // Divergent diamond with 6 ALU ops is converted under the full budget.
        {
            Module m;
            DiamondFixture fx;
            build_if_conversion_diamond(m, fx, true, false, 3u);
            expect(xir_verify_module(&m).succeeded());
            auto info = if_conversion_pass_run_on_function(
                fx.kernel, {.enable_uniformity_filter = true});
            expect(info.converted_diamond_count == 1u);
            expect(xir_verify_module(&m).succeeded());
        }
        // Subgroup-uniform diamond with 6 ALU ops is retained.
        {
            Module m;
            DiamondFixture fx;
            build_if_conversion_diamond(m, fx, false, false, 3u);
            expect(xir_verify_module(&m).succeeded());
            auto info = if_conversion_pass_run_on_function(
                fx.kernel, {.enable_uniformity_filter = true});
            expect(!info.changed());
            expect(fx.entry->terminator()->isa<ConditionalBranchInst>());
            expect(xir_verify_module(&m).succeeded());

            // Control: the same uniform diamond converts when the filter is off.
            auto info_default =
                if_conversion_pass_run_on_function(fx.kernel);
            expect(info_default.converted_diamond_count == 1u);
            expect(xir_verify_module(&m).succeeded());
        }
        // WARP_ACTIVE_ANY is subgroup-uniform: the filter must retain a large
        // diamond even though it is not workgroup-uniform.
        {
            Module m;
            DiamondFixture fx;
            build_if_conversion_diamond(m, fx, false, true, 3u);
            expect(xir_verify_module(&m).succeeded());
            auto info = if_conversion_pass_run_on_function(
                fx.kernel, {.enable_uniformity_filter = true});
            expect(!info.changed());
            expect(xir_verify_module(&m).succeeded());
        }
        // Subgroup-uniform tiny diamond (2 cheap ALU ops total) is converted.
        {
            Module m;
            DiamondFixture fx;
            build_if_conversion_diamond(m, fx, false, false, 1u);
            expect(xir_verify_module(&m).succeeded());
            auto info = if_conversion_pass_run_on_function(
                fx.kernel, {.enable_uniformity_filter = true});
            expect(info.converted_diamond_count == 1u);
            expect(xir_verify_module(&m).succeeded());
        }
        // Subgroup-uniform diamond with a costly SFU op is retained.
        {
            Module m;
            DiamondFixture fx;
            build_if_conversion_diamond(m, fx, false, false, 0u, true);
            expect(xir_verify_module(&m).succeeded());
            auto info = if_conversion_pass_run_on_function(
                fx.kernel, {.enable_uniformity_filter = true});
            expect(!info.changed());
            expect(fx.entry->terminator()->isa<ConditionalBranchInst>());
            expect(xir_verify_module(&m).succeeded());

            auto info_default =
                if_conversion_pass_run_on_function(fx.kernel);
            expect(info_default.converted_diamond_count == 1u);
            expect(xir_verify_module(&m).succeeded());
        }
        // max_uniform_total_instruction_count == 0 still allows an empty
        // uniform diamond (pure select of existing values) but keeps any
        // uniform diamond with arm instructions as a scalar branch.
        {
            Module m;
            DiamondFixture fx;
            build_if_conversion_diamond(m, fx, false, false, 0u);
            expect(xir_verify_module(&m).succeeded());
            auto info = if_conversion_pass_run_on_function(
                fx.kernel,
                {.enable_uniformity_filter = true,
                 .max_uniform_total_instruction_count = 0u});
            expect(info.converted_diamond_count == 1u);
            expect(xir_verify_module(&m).succeeded());
        }
        {
            Module m;
            DiamondFixture fx;
            build_if_conversion_diamond(m, fx, false, false, 1u);
            expect(xir_verify_module(&m).succeeded());
            auto info = if_conversion_pass_run_on_function(
                fx.kernel,
                {.enable_uniformity_filter = true,
                 .max_uniform_total_instruction_count = 0u});
            expect(!info.changed());
            expect(fx.entry->terminator()->isa<ConditionalBranchInst>());
            expect(xir_verify_module(&m).succeeded());
        }
    };

    "loop_unswitch_require_uniform_condition_policy"_test = [] {
        // Subgroup-uniform loop-invariant selector is accepted.
        {
            Module m;
            UnswitchFixture fx;
            build_loop_unswitch_fixture(m, fx, false);
            expect(xir_verify_module(&m).succeeded());
            auto info = loop_unswitch_pass_run_on_function(
                fx.function, {.require_uniform_condition = true});
            expect(info.succeeded());
            expect(info.unswitched_loop_count == 1u);
            expect(fx.preheader->terminator()->isa<ConditionalBranchInst>());
            expect(xir_verify_module(&m).succeeded());
        }
        // Divergent (WARP_LANE_ID-dependent) selector is rejected by the
        // uniformity filter but still accepted by default options.
        {
            Module m;
            UnswitchFixture fx;
            build_loop_unswitch_fixture(m, fx, true);
            expect(xir_verify_module(&m).succeeded());
            auto filtered = loop_unswitch_pass_run_on_function(
                fx.function, {.require_uniform_condition = true});
            expect(filtered.succeeded());
            expect(filtered.unswitched_loop_count == 0u);
            expect(fx.preheader->terminator()->isa<BranchInst>());
            expect(xir_verify_module(&m).succeeded());

            auto unfiltered =
                loop_unswitch_pass_run_on_function(fx.function);
            expect(unfiltered.succeeded());
            expect(unfiltered.unswitched_loop_count == 1u);
            expect(xir_verify_module(&m).succeeded());
        }
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    reg_speculative_execution();
    reg_uniformity_filtered_policies();
    return 0;
}
