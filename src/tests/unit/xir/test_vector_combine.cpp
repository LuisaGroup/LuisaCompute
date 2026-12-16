// Test for the XIR VectorCombine pass and its internal TransformCostEstimator.
// This test covers:
// - TargetTransformPolicy GPU-default vs CPU-SIMD transform costs
// - dead-lane scalarization (including SELECT scalar/vector conditions)
// - extract-binop AGGREGATE/INSERT recombination and splat operands
// - SHUFFLE / EXTRACT / INSERT / AGGREGATE / widening-CAST simplifications
// - vector bitcast-extract narrowing and single-lane local load narrowing
// - fast-math-gated DOT / opt-in DOT2ADD recognition
// - structured CFG safety, metadata preservation, idempotence, verifier checks

#include "ut/ut.hpp"

#include <luisa/ast/type_registry.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/metadata/comment.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/target_transform_info.h>
#include <luisa/xir/passes/vector_combine.h>
#include <luisa/xir/verifier.h>

#include "../../../xir/passes/transform_cost.h"

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

[[nodiscard]] bool verify_module(Module &module) noexcept {
    auto result = xir_verify_module(&module);
    if (!result.succeeded()) {
        for (auto &&error : result.errors) {
            LUISA_WARNING("vector_combine test verify error: {}", error.message);
        }
    }
    return result.succeeded();
}

[[nodiscard]] Constant *make_u32(Module &m, uint32_t value) noexcept {
    return m.create_constant(Type::of<uint32_t>(), &value);
}

[[nodiscard]] Constant *make_f32(Module &m, float value) noexcept {
    return m.create_constant(Type::of<float>(), &value);
}

[[nodiscard]] Constant *make_bool(Module &m, bool value) noexcept {
    bool stored = value;
    return m.create_constant(Type::of<bool>(), &stored);
}

[[nodiscard]] ArithmeticInst *extract_lane(
    XIRBuilder &b, Module &m, const Type *element_type,
    Value *vector, uint32_t lane) noexcept {
    return b.call(element_type, ArithmeticOp::EXTRACT,
                  {vector, make_u32(m, lane)});
}

[[nodiscard]] ArithmeticInst *make_shuffle(
    XIRBuilder &b, Module &m, const Type *result_type, Value *source,
    std::initializer_list<uint32_t> indices) noexcept {
    luisa::vector<Value *> operands;
    operands.reserve(1u + indices.size());
    operands.emplace_back(source);
    for (auto index : indices) {
        operands.emplace_back(make_u32(m, index));
    }
    return b.call(result_type, ArithmeticOp::SHUFFLE, operands);
}

template<typename Pred>
[[nodiscard]] size_t count_instructions(
    Function *function, Pred &&pred) noexcept {
    size_t count = 0u;
    if (auto *definition = function->definition()) {
        definition->traverse_instructions([&](Instruction *inst) noexcept {
            if (pred(inst)) { ++count; }
        });
    }
    return count;
}

[[nodiscard]] size_t count_arith(Function *function, ArithmeticOp op) noexcept {
    return count_instructions(function, [op](Instruction *inst) noexcept {
        return inst->isa<ArithmeticInst>() &&
               static_cast<ArithmeticInst *>(inst)->op() == op;
    });
}

[[nodiscard]] size_t count_arith_with_type(
    Function *function, ArithmeticOp op, const Type *type) noexcept {
    return count_instructions(function, [op, type](Instruction *inst) noexcept {
        if (!inst->isa<ArithmeticInst>()) { return false; }
        auto *arith = static_cast<ArithmeticInst *>(inst);
        return arith->op() == op && arith->type() == type;
    });
}

[[nodiscard]] size_t count_cast(Function *function, CastOp op) noexcept {
    return count_instructions(function, [op](Instruction *inst) noexcept {
        return inst->isa<CastInst>() &&
               static_cast<CastInst *>(inst)->op() == op;
    });
}

[[nodiscard]] size_t count_cast_with_type(
    Function *function, CastOp op, const Type *type) noexcept {
    return count_instructions(function, [op, type](Instruction *inst) noexcept {
        if (!inst->isa<CastInst>()) { return false; }
        auto *cast = static_cast<CastInst *>(inst);
        return cast->op() == op && cast->type() == type;
    });
}

[[nodiscard]] size_t count_loads_with_type(
    Function *function, const Type *type) noexcept {
    return count_instructions(function, [type](Instruction *inst) noexcept {
        return inst->isa<LoadInst>() &&
               static_cast<LoadInst *>(inst)->type() == type;
    });
}

[[nodiscard]] size_t count_geps(Function *function) noexcept {
    return count_instructions(function, [](Instruction *inst) noexcept {
        return inst->isa<GEPInst>();
    });
}

[[nodiscard]] ArithmeticInst *find_arith(
    Function *function, ArithmeticOp op,
    const Type *type = nullptr) noexcept {
    ArithmeticInst *found = nullptr;
    if (auto *definition = function->definition()) {
        definition->traverse_instructions([&](Instruction *inst) noexcept {
            if (found != nullptr || !inst->isa<ArithmeticInst>()) { return; }
            auto *arith = static_cast<ArithmeticInst *>(inst);
            if (arith->op() == op &&
                (type == nullptr || arith->type() == type)) {
                found = arith;
            }
        });
    }
    return found;
}

[[nodiscard]] CastInst *find_cast(
    Function *function, CastOp op, const Type *type = nullptr) noexcept {
    CastInst *found = nullptr;
    if (auto *definition = function->definition()) {
        definition->traverse_instructions([&](Instruction *inst) noexcept {
            if (found != nullptr || !inst->isa<CastInst>()) { return; }
            auto *cast = static_cast<CastInst *>(inst);
            if (cast->op() == op &&
                (type == nullptr || cast->type() == type)) {
                found = cast;
            }
        });
    }
    return found;
}

[[nodiscard]] LoadInst *find_load(
    Function *function, const Type *type = nullptr) noexcept {
    LoadInst *found = nullptr;
    if (auto *definition = function->definition()) {
        definition->traverse_instructions([&](Instruction *inst) noexcept {
            if (found != nullptr || !inst->isa<LoadInst>()) { return; }
            auto *load = static_cast<LoadInst *>(inst);
            if (type == nullptr || load->type() == type) {
                found = load;
            }
        });
    }
    return found;
}

[[nodiscard]] bool decode_index_operand(
    const Value *value, uint32_t &out) noexcept {
    uint64_t decoded = 0u;
    if (value == nullptr ||
        !try_decode_constant_nonnegative_integer(value, decoded) ||
        decoded > 0xFFFFFFFFull) {
        return false;
    }
    out = static_cast<uint32_t>(decoded);
    return true;
}

[[nodiscard]] bool report_has(
    const PassReport &report, luisa::string_view key,
    uint64_t expected) noexcept {
    for (auto &&entry : report.entries()) {
        if (luisa::string_view{entry.key} == key) {
            return entry.value == expected;
        }
    }
    return false;
}

void reg_transform_cost_estimator() {
    "cost_estimator_policy_costs"_test = [] {
        using luisa::compute::xir::detail::TransformCostEstimator;
        TransformCostEstimator gpu{TargetTransformPolicy::gpu_default()};
        TransformCostEstimator cpu{TargetTransformPolicy::cpu_simd()};
        auto *f32 = Type::of<float>();
        auto *f16 = Type::of<half>();
        auto *f32x4 = Type::of<float4>();
        auto *f16x2 = Type::of<half2>();
        expect(gpu.scalar_op_cost(ArithmeticOp::BINARY_ADD, f32) == 1u);
        expect(gpu.scalar_op_cost(ArithmeticOp::BINARY_MUL, f32) == 2u);
        expect(gpu.scalar_op_cost(ArithmeticOp::BINARY_DIV, f32) == 4u);
        expect(gpu.vector_op_cost(ArithmeticOp::BINARY_ADD, f16, 2u) ==
               1u * gpu.scalar_op_cost(ArithmeticOp::BINARY_ADD, f16));
        expect(gpu.vector_op_cost(ArithmeticOp::BINARY_ADD, f16, 4u) ==
               2u * gpu.scalar_op_cost(ArithmeticOp::BINARY_ADD, f16));
        expect(gpu.vector_op_cost(ArithmeticOp::BINARY_ADD, f16, 2u) <
               2u * gpu.scalar_op_cost(ArithmeticOp::BINARY_ADD, f16));
        expect(gpu.vector_op_cost(ArithmeticOp::BINARY_ADD, f32, 4u) ==
               4u * gpu.scalar_op_cost(ArithmeticOp::BINARY_ADD, f32));
        expect(cpu.vector_op_cost(ArithmeticOp::BINARY_ADD, f32, 4u) <
               4u * gpu.scalar_op_cost(ArithmeticOp::BINARY_ADD, f32));
        expect(gpu.scalar_memory_cost(f32) == 4u);
        expect(gpu.vector_memory_cost(f32, 2u) == 5u);
        expect(gpu.vector_memory_cost(f32, 4u) == 6u);
        expect(gpu.vector_memory_cost(f32, 2u) <
               2u * gpu.scalar_memory_cost(f32));
        expect(gpu.vector_memory_cost(f32, 4u) <
               4u * gpu.scalar_memory_cost(f32));
        expect(gpu.extract_cost(1u) == 1u);
        expect(gpu.insert_cost(2u) == 2u);
        expect(gpu.shuffle_cost(4u) >= 1u);
        expect(gpu.gather_cost(4u) >
               4u * gpu.scalar_memory_cost(f32));
        auto scalar_sum_tree =
            3u * gpu.scalar_op_cost(ArithmeticOp::BINARY_ADD, f32);
        expect(gpu.reduction_cost(ArithmeticOp::REDUCE_SUM, f32, 4u) <
               scalar_sum_tree);
        expect(gpu.reduction_cost(ArithmeticOp::REDUCE_MIN, f32, 4u) <
               scalar_sum_tree);
        expect(gpu.reduction_cost(ArithmeticOp::REDUCE_SUM, f32, 2u) <=
               gpu.scalar_op_cost(ArithmeticOp::BINARY_ADD, f32));
        expect(gpu.register_slots_32b(Type::of<bool>()) == 1u);
        expect(gpu.register_slots_32b(f32) == 1u);
        expect(gpu.register_slots_32b(f16x2) == 1u);
        expect(gpu.register_slots_32b(f32x4) == 4u);
        expect(gpu.register_slots_32b(Type::of<double>()) == 2u);
        expect(gpu.is_legal_vector_type(f32, 4u));
        expect(!gpu.is_legal_vector_type(f32, 5u));
        expect(!gpu.is_legal_vector_type(Type::of<double>(), 4u));
        expect(gpu.is_legal_vector_type(Type::of<double>(), 2u));
        expect(!gpu.is_legal_vector_type(nullptr, 4u));
    };
}

void reg_vector_combine_dead_lane_scalarization() {
    "dead_lane_scalarization_basic"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float>());
        auto *body = fn->create_body_block();
        auto *a = fn->create_value_argument(Type::of<float4>());
        auto *b = fn->create_value_argument(Type::of<float4>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *v = builder.call(Type::of<float4>(), ArithmeticOp::BINARY_ADD, {a, b});
        auto *ex = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                {v, make_u32(m, 2u)});
        auto *ret = builder.return_(ex);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(info.dead_lane_scalarized_count == 1u);
        expect(count_arith(fn, ArithmeticOp::BINARY_ADD) == 1u);
        expect(count_arith_with_type(fn, ArithmeticOp::BINARY_ADD, Type::of<float4>()) == 0u);
        auto *scalar_add = find_arith(fn, ArithmeticOp::BINARY_ADD, Type::of<float>());
        expect(scalar_add != nullptr);
        expect(ret->return_value() == scalar_add);
        expect(count_arith(fn, ArithmeticOp::EXTRACT) == 2u);

        auto again = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!again.changed());
    };

    "dead_lane_scalarization_rejects_full_lane_use"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float4>());
        auto *body = fn->create_body_block();
        auto *a = fn->create_value_argument(Type::of<float4>());
        auto *b = fn->create_value_argument(Type::of<float4>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *v = builder.call(Type::of<float4>(), ArithmeticOp::BINARY_ADD, {a, b});
        luisa::vector<Value *> lanes;
        for (uint32_t i = 0u; i < 4u; ++i) {
            lanes.emplace_back(extract_lane(builder, m, Type::of<float>(), v, i));
        }
        auto *aggregate = builder.call(Type::of<float4>(), ArithmeticOp::AGGREGATE, lanes);
        builder.return_(aggregate);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!info.changed());
        expect(count_arith(fn, ArithmeticOp::EXTRACT) == 4u);
        expect(count_arith_with_type(fn, ArithmeticOp::BINARY_ADD, Type::of<float4>()) == 1u);
    };

    "dead_lane_scalarization_skips_div"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float>());
        auto *body = fn->create_body_block();
        auto *a = fn->create_value_argument(Type::of<float4>());
        auto *b = fn->create_value_argument(Type::of<float4>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *v = builder.call(Type::of<float4>(), ArithmeticOp::BINARY_DIV, {a, b});
        auto *ex = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                {v, make_u32(m, 0u)});
        builder.return_(ex);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!info.changed());
        expect(count_arith_with_type(fn, ArithmeticOp::BINARY_DIV, Type::of<float4>()) == 1u);
    };

    "dead_lane_scalarization_select_conditions"_test = [] {
        // Scalar bool condition is passed through directly.
        {
            Module m;
            auto *fn = m.create_callable(Type::of<float>());
            auto *body = fn->create_body_block();
            auto *a = fn->create_value_argument(Type::of<float4>());
            auto *b = fn->create_value_argument(Type::of<float4>());
            auto *cond = fn->create_value_argument(Type::of<bool>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *sel = builder.call(Type::of<float4>(), ArithmeticOp::SELECT, {a, b, cond});
            auto *ex = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                    {sel, make_u32(m, 1u)});
            builder.return_(ex);
            expect(verify_module(m));

            auto info = vector_combine_pass_run_on_function(fn);
            expect(verify_module(m));
            expect(info.dead_lane_scalarized_count == 1u);
            auto *scalar_sel = find_arith(fn, ArithmeticOp::SELECT, Type::of<float>());
            expect(scalar_sel != nullptr);
            expect(scalar_sel->operand(2) == cond);
            expect(count_arith(fn, ArithmeticOp::EXTRACT) == 2u);
        }
        // Vector bool4 condition is extracted per lane.
        {
            Module m;
            auto *fn = m.create_callable(Type::of<float>());
            auto *body = fn->create_body_block();
            auto *a = fn->create_value_argument(Type::of<float4>());
            auto *b = fn->create_value_argument(Type::of<float4>());
            auto *bool4 = Type::vector(Type::of<bool>(), 4u);
            auto *cond = fn->create_value_argument(bool4);
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *sel = builder.call(Type::of<float4>(), ArithmeticOp::SELECT, {a, b, cond});
            auto *ex = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                    {sel, make_u32(m, 1u)});
            builder.return_(ex);
            expect(verify_module(m));

            auto info = vector_combine_pass_run_on_function(fn);
            expect(verify_module(m));
            expect(info.dead_lane_scalarized_count == 1u);
            auto *scalar_sel = find_arith(fn, ArithmeticOp::SELECT, Type::of<float>());
            expect(scalar_sel != nullptr);
            expect(scalar_sel->operand(2) != cond);
            expect(scalar_sel->operand(2)->type() == Type::of<bool>());
            expect(count_arith(fn, ArithmeticOp::EXTRACT) == 3u);
            auto again = vector_combine_pass_run_on_function(fn);
            expect(verify_module(m));
            expect(!again.changed());
        }
    };

    "dead_lane_scalarization_gpu_subset_vs_cpu_simd"_test = [] {
        auto build = [](Module &m) {
            auto *fn = m.create_callable(Type::of<float>());
            auto *body = fn->create_body_block();
            auto *a = fn->create_value_argument(Type::of<float4>());
            auto *b = fn->create_value_argument(Type::of<float4>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *v = builder.call(Type::of<float4>(), ArithmeticOp::BINARY_ADD, {a, b});
            auto *e0 = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                    {v, make_u32(m, 0u)});
            auto *e1 = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                    {v, make_u32(m, 1u)});
            auto *sum = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {e0, e1});
            builder.return_(sum);
            return fn;
        };
        {
            // SIMT GPU scalarizes vector ALU anyway: two of four lanes is a win.
            Module m;
            auto *fn = build(m);
            expect(verify_module(m));
            auto info = vector_combine_pass_run_on_function(
                fn, VectorCombineOptions{
                        .target_policy = TargetTransformPolicy::gpu_default()});
            expect(verify_module(m));
            expect(info.dead_lane_scalarized_count == 1u);
            expect(count_arith_with_type(fn, ArithmeticOp::BINARY_ADD, Type::of<float4>()) == 0u);
            expect(count_arith_with_type(fn, ArithmeticOp::BINARY_ADD, Type::of<float>()) == 3u);
        }
        {
            // CPU SIMD keeps the 4-lane vector op when two lanes are used.
            Module m;
            auto *fn = build(m);
            expect(verify_module(m));
            auto info = vector_combine_pass_run_on_function(
                fn, VectorCombineOptions{
                        .target_policy = TargetTransformPolicy::cpu_simd()});
            expect(verify_module(m));
            expect(!info.changed());
            expect(count_arith_with_type(fn, ArithmeticOp::BINARY_ADD, Type::of<float4>()) == 1u);
        }
    };

    "dead_lane_scalarization_preserves_single_use_metadata"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float>());
        auto *body = fn->create_body_block();
        auto *a = fn->create_value_argument(Type::of<float4>());
        auto *b = fn->create_value_argument(Type::of<float4>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *v = builder.call(Type::of<float4>(), ArithmeticOp::BINARY_ADD, {a, b});
        auto *ex = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                {v, make_u32(m, 1u)});
        ex->add_comment("lane one");
        builder.return_(ex);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(info.dead_lane_scalarized_count == 1u);
        auto *scalar_add = find_arith(fn, ArithmeticOp::BINARY_ADD, Type::of<float>());
        expect(scalar_add != nullptr);
        expect(scalar_add->find_metadata<CommentMD>() != nullptr);
    };
}

void reg_vector_combine_recombination() {
    "recombine_aggregate_vector_add"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float4>());
        auto *body = fn->create_body_block();
        auto *a = fn->create_value_argument(Type::of<float4>());
        auto *b = fn->create_value_argument(Type::of<float4>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        luisa::vector<Value *> lanes;
        for (uint32_t i = 0u; i < 4u; ++i) {
            auto *ai = extract_lane(builder, m, Type::of<float>(), a, i);
            auto *bi = extract_lane(builder, m, Type::of<float>(), b, i);
            lanes.emplace_back(builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {ai, bi}));
        }
        auto *aggregate = builder.call(Type::of<float4>(), ArithmeticOp::AGGREGATE, lanes);
        auto *ret = builder.return_(aggregate);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(info.recombined_vector_op_count == 1u);
        expect(count_arith(fn, ArithmeticOp::AGGREGATE) == 0u);
        expect(count_arith(fn, ArithmeticOp::EXTRACT) == 0u);
        expect(count_arith(fn, ArithmeticOp::BINARY_ADD) == 1u);
        auto *vec_add = find_arith(fn, ArithmeticOp::BINARY_ADD, Type::of<float4>());
        expect(vec_add != nullptr);
        expect(vec_add->operand(0) == a && vec_add->operand(1) == b);
        expect(ret->return_value() == vec_add);

        auto again = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!again.changed());
    };

    "recombine_aggregate_half2_mul"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<half2>());
        auto *body = fn->create_body_block();
        auto *a = fn->create_value_argument(Type::of<half2>());
        auto *b = fn->create_value_argument(Type::of<half2>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        luisa::vector<Value *> lanes;
        for (uint32_t i = 0u; i < 2u; ++i) {
            auto *ai = extract_lane(builder, m, Type::of<half>(), a, i);
            auto *bi = extract_lane(builder, m, Type::of<half>(), b, i);
            lanes.emplace_back(builder.call(Type::of<half>(), ArithmeticOp::BINARY_MUL, {ai, bi}));
        }
        auto *aggregate = builder.call(Type::of<half2>(), ArithmeticOp::AGGREGATE, lanes);
        auto *ret = builder.return_(aggregate);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(info.recombined_vector_op_count == 1u);
        auto *vec_mul = find_arith(fn, ArithmeticOp::BINARY_MUL, Type::of<half2>());
        expect(vec_mul != nullptr);
        expect(vec_mul->operand(0) == a && vec_mul->operand(1) == b);
        expect(ret->return_value() == vec_mul);
        expect(count_arith(fn, ArithmeticOp::AGGREGATE) == 0u);

        auto again = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!again.changed());
    };

    "recombine_aggregate_splat_operand"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float4>());
        auto *body = fn->create_body_block();
        auto *a = fn->create_value_argument(Type::of<float4>());
        auto *s = fn->create_value_argument(Type::of<float>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        luisa::vector<Value *> lanes;
        for (uint32_t i = 0u; i < 4u; ++i) {
            auto *ai = extract_lane(builder, m, Type::of<float>(), a, i);
            lanes.emplace_back(builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {ai, s}));
        }
        auto *aggregate = builder.call(Type::of<float4>(), ArithmeticOp::AGGREGATE, lanes);
        builder.return_(aggregate);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(info.recombined_vector_op_count == 1u);
        auto *vec_add = find_arith(fn, ArithmeticOp::BINARY_ADD, Type::of<float4>());
        expect(vec_add != nullptr);
        expect(vec_add->operand(0) == a);
        auto *splat = find_arith(fn, ArithmeticOp::AGGREGATE, Type::of<float4>());
        expect(splat != nullptr);
        expect(vec_add->operand(1) == splat);
        expect(splat->operand_count() == 4u);
        for (uint32_t i = 0u; i < 4u; ++i) {
            expect(splat->operand(i) == s);
        }
        expect(count_arith(fn, ArithmeticOp::EXTRACT) == 0u);

        auto again = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!again.changed());
    };

    "recombine_insert_chain_vector_add"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float4>());
        auto *body = fn->create_body_block();
        auto *a = fn->create_value_argument(Type::of<float4>());
        auto *b = fn->create_value_argument(Type::of<float4>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        Value *chain = m.create_undefined(Type::of<float4>());
        for (uint32_t i = 0u; i < 4u; ++i) {
            auto *ai = extract_lane(builder, m, Type::of<float>(), a, i);
            auto *bi = extract_lane(builder, m, Type::of<float>(), b, i);
            auto *sum = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {ai, bi});
            chain = builder.call(Type::of<float4>(), ArithmeticOp::INSERT,
                                 {chain, sum, make_u32(m, i)});
        }
        auto *ret = builder.return_(chain);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(info.recombined_vector_op_count == 1u);
        expect(count_arith(fn, ArithmeticOp::INSERT) == 0u);
        expect(count_arith(fn, ArithmeticOp::EXTRACT) == 0u);
        expect(count_arith(fn, ArithmeticOp::BINARY_ADD) == 1u);
        auto *vec_add = find_arith(fn, ArithmeticOp::BINARY_ADD, Type::of<float4>());
        expect(vec_add != nullptr);
        expect(vec_add->operand(0) == a && vec_add->operand(1) == b);
        expect(ret->return_value() == vec_add);

        auto again = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!again.changed());
    };

    "recombine_preserves_root_metadata"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float2>());
        auto *body = fn->create_body_block();
        auto *a = fn->create_value_argument(Type::of<float2>());
        auto *b = fn->create_value_argument(Type::of<float2>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        luisa::vector<Value *> lanes;
        for (uint32_t i = 0u; i < 2u; ++i) {
            auto *ai = extract_lane(builder, m, Type::of<float>(), a, i);
            auto *bi = extract_lane(builder, m, Type::of<float>(), b, i);
            lanes.emplace_back(builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {ai, bi}));
        }
        auto *aggregate = builder.call(Type::of<float2>(), ArithmeticOp::AGGREGATE, lanes);
        aggregate->add_comment("keep vector op");
        builder.return_(aggregate);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(info.recombined_vector_op_count == 1u);
        auto *vec_add = find_arith(fn, ArithmeticOp::BINARY_ADD, Type::of<float2>());
        expect(vec_add != nullptr);
        expect(vec_add->find_metadata<CommentMD>() != nullptr);
    };
}

void reg_vector_combine_shuffle() {
    "shuffle_of_aggregate_reduces_to_aggregate"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float4>());
        auto *body = fn->create_body_block();
        auto *a0 = fn->create_value_argument(Type::of<float>());
        auto *a1 = fn->create_value_argument(Type::of<float>());
        auto *a2 = fn->create_value_argument(Type::of<float>());
        auto *a3 = fn->create_value_argument(Type::of<float>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *aggregate = builder.call(Type::of<float4>(), ArithmeticOp::AGGREGATE, {a0, a1, a2, a3});
        auto *shuffle = make_shuffle(builder, m, Type::of<float4>(), aggregate, {3u, 1u, 0u, 2u});
        auto *ret = builder.return_(shuffle);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(info.simplified_shuffle_count == 1u);
        expect(count_arith(fn, ArithmeticOp::SHUFFLE) == 0u);
        expect(count_arith(fn, ArithmeticOp::AGGREGATE) == 1u);
        auto *new_aggregate = find_arith(fn, ArithmeticOp::AGGREGATE, Type::of<float4>());
        expect(new_aggregate != nullptr);
        expect(ret->return_value() == new_aggregate);
        expect(new_aggregate->operand(0) == a3);
        expect(new_aggregate->operand(1) == a1);
        expect(new_aggregate->operand(2) == a0);
        expect(new_aggregate->operand(3) == a2);

        auto again = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!again.changed());
    };

    "extract_of_aggregate_and_insert"_test = [] {
        {
            Module m;
            auto *fn = m.create_callable(Type::of<float>());
            auto *body = fn->create_body_block();
            auto *a0 = fn->create_value_argument(Type::of<float>());
            auto *a1 = fn->create_value_argument(Type::of<float>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *aggregate = builder.call(Type::of<float2>(), ArithmeticOp::AGGREGATE, {a0, a1});
            auto *ex = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                    {aggregate, make_u32(m, 1u)});
            auto *ret = builder.return_(ex);
            expect(verify_module(m));

            auto info = vector_combine_pass_run_on_function(fn);
            expect(verify_module(m));
            expect(info.simplified_shuffle_count == 1u);
            expect(count_arith(fn, ArithmeticOp::AGGREGATE) == 0u);
            expect(ret->return_value() == a1);
        }
        {
            // Inserted lane matches extraction.
            Module m;
            auto *fn = m.create_callable(Type::of<float>());
            auto *body = fn->create_body_block();
            auto *base = fn->create_value_argument(Type::of<float4>());
            auto *val = fn->create_value_argument(Type::of<float>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *insert = builder.call(Type::of<float4>(), ArithmeticOp::INSERT,
                                        {base, val, make_u32(m, 1u)});
            auto *ex = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                    {insert, make_u32(m, 1u)});
            auto *ret = builder.return_(ex);
            expect(verify_module(m));

            auto info = vector_combine_pass_run_on_function(fn);
            expect(verify_module(m));
            expect(info.simplified_shuffle_count == 1u);
            expect(count_arith(fn, ArithmeticOp::INSERT) == 0u);
            expect(ret->return_value() == val);
        }
        {
            // Different lane reads through the insert base in place.
            Module m;
            auto *fn = m.create_callable(Type::of<float>());
            auto *body = fn->create_body_block();
            auto *base = fn->create_value_argument(Type::of<float4>());
            auto *val = fn->create_value_argument(Type::of<float>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *insert = builder.call(Type::of<float4>(), ArithmeticOp::INSERT,
                                        {base, val, make_u32(m, 1u)});
            auto *ex = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                    {insert, make_u32(m, 2u)});
            auto *ret = builder.return_(ex);
            expect(verify_module(m));

            auto info = vector_combine_pass_run_on_function(fn);
            expect(verify_module(m));
            expect(info.simplified_shuffle_count == 1u);
            expect(ex->is_linked());
            expect(ex->operand(0) == base);
            uint32_t index = 99u;
            expect(decode_index_operand(ex->operand(1), index));
            expect(index == 2u);
            expect(ret->return_value() == ex);
            expect(count_arith(fn, ArithmeticOp::INSERT) == 0u);

            auto again = vector_combine_pass_run_on_function(fn);
            expect(verify_module(m));
            expect(!again.changed());
        }
    };

    "extract_fold_skips_annotated_extract"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float>());
        auto *body = fn->create_body_block();
        auto *a0 = fn->create_value_argument(Type::of<float>());
        auto *a1 = fn->create_value_argument(Type::of<float>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *aggregate = builder.call(Type::of<float2>(), ArithmeticOp::AGGREGATE, {a0, a1});
        auto *ex = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                {aggregate, make_u32(m, 0u)});
        ex->add_comment("annotated extract");
        builder.return_(ex);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!info.changed());
        expect(ex->is_linked());
        expect(ex->find_metadata<CommentMD>() != nullptr);
    };

    "extract_of_shuffle_rewrites_to_source_extract"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float>());
        auto *body = fn->create_body_block();
        auto *v = fn->create_value_argument(Type::of<float4>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *shuffle = make_shuffle(builder, m, Type::of<float4>(), v, {2u, 0u, 3u, 1u});
        auto *ex = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                {shuffle, make_u32(m, 1u)});
        auto *ret = builder.return_(ex);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(info.simplified_shuffle_count == 1u);
        expect(count_arith(fn, ArithmeticOp::SHUFFLE) == 0u);
        expect(count_arith(fn, ArithmeticOp::EXTRACT) == 1u);
        expect(ex->is_linked());
        expect(ex->operand(0) == v);
        uint32_t index = 99u;
        expect(decode_index_operand(ex->operand(1), index));
        expect(index == 0u);
        expect(ret->return_value() == ex);

        auto again = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!again.changed());
    };

    "shuffle_of_shuffle_composes_mask"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float4>());
        auto *body = fn->create_body_block();
        auto *v = fn->create_value_argument(Type::of<float4>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *inner = make_shuffle(builder, m, Type::of<float4>(), v, {2u, 0u, 3u, 1u});
        auto *outer = make_shuffle(builder, m, Type::of<float4>(), inner, {1u, 0u, 2u, 3u});
        auto *ret = builder.return_(outer);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(info.simplified_shuffle_count == 1u);
        expect(count_arith(fn, ArithmeticOp::SHUFFLE) == 1u);
        auto *composed = find_arith(fn, ArithmeticOp::SHUFFLE, Type::of<float4>());
        expect(composed != nullptr);
        expect(ret->return_value() == composed);
        expect(composed->operand(0) == v);
        uint32_t expected_mask[4] = {0u, 2u, 3u, 1u};
        for (uint32_t i = 0u; i < 4u; ++i) {
            uint32_t index = 99u;
            expect(decode_index_operand(composed->operand(1u + i), index));
            expect(index == expected_mask[i]);
        }

        auto again = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!again.changed());
    };

    "shuffle_of_shuffle_with_shared_inner"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float4>());
        auto *body = fn->create_body_block();
        auto *v = fn->create_value_argument(Type::of<float4>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *inner = make_shuffle(builder, m, Type::of<float4>(), v, {2u, 0u, 3u, 1u});
        auto *outer0 = make_shuffle(builder, m, Type::of<float4>(), inner, {1u, 2u, 3u, 0u});
        auto *outer1 = make_shuffle(builder, m, Type::of<float4>(), inner, {0u, 3u, 2u, 1u});
        auto *sum = builder.call(Type::of<float4>(), ArithmeticOp::BINARY_ADD, {outer0, outer1});
        auto *ret = builder.return_(sum);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(info.simplified_shuffle_count == 2u);
        expect(count_arith(fn, ArithmeticOp::SHUFFLE) == 2u);
        auto *sum_inst = find_arith(fn, ArithmeticOp::BINARY_ADD, Type::of<float4>());
        expect(sum_inst != nullptr);
        expect(ret->return_value() == sum_inst);
        for (uint32_t operand_index = 0u; operand_index < 2u; ++operand_index) {
            auto *operand = sum_inst->operand(operand_index);
            expect(operand->isa<ArithmeticInst>());
            auto *shuffle = static_cast<ArithmeticInst *>(operand);
            expect(shuffle->op() == ArithmeticOp::SHUFFLE);
            expect(shuffle->operand(0) == v);
        }

        auto again = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!again.changed());
    };

    "identity_shuffle_elimination"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float4>());
        auto *body = fn->create_body_block();
        auto *v = fn->create_value_argument(Type::of<float4>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *shuffle = make_shuffle(builder, m, Type::of<float4>(), v, {0u, 1u, 2u, 3u});
        auto *ret = builder.return_(shuffle);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(info.simplified_shuffle_count == 1u);
        expect(count_arith(fn, ArithmeticOp::SHUFFLE) == 0u);
        expect(ret->return_value() == v);

        auto again = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!again.changed());
    };

    "fold_shuffle_of_binops_with_identical_mask"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float4>());
        auto *body = fn->create_body_block();
        auto *a = fn->create_value_argument(Type::of<float4>());
        auto *b = fn->create_value_argument(Type::of<float4>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *lhs = make_shuffle(builder, m, Type::of<float4>(), a, {1u, 0u, 3u, 2u});
        auto *rhs = make_shuffle(builder, m, Type::of<float4>(), b, {1u, 0u, 3u, 2u});
        auto *sum = builder.call(Type::of<float4>(), ArithmeticOp::BINARY_ADD, {lhs, rhs});
        auto *ret = builder.return_(sum);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(info.simplified_shuffle_count == 1u);
        expect(count_arith(fn, ArithmeticOp::SHUFFLE) == 1u);
        expect(count_arith(fn, ArithmeticOp::BINARY_ADD) == 1u);
        auto *vec_add = find_arith(fn, ArithmeticOp::BINARY_ADD, Type::of<float4>());
        expect(vec_add != nullptr);
        expect(vec_add->operand(0) == a && vec_add->operand(1) == b);
        auto *new_shuffle = find_arith(fn, ArithmeticOp::SHUFFLE, Type::of<float4>());
        expect(new_shuffle != nullptr);
        expect(new_shuffle->operand(0) == vec_add);
        expect(ret->return_value() == new_shuffle);

        auto again = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!again.changed());
    };

    "shuffle_of_widening_cast_hoists_shuffle_before_cast"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float4>());
        auto *body = fn->create_body_block();
        auto *half4 = Type::vector(Type::of<half>(), 4u);
        auto *v = fn->create_value_argument(half4);
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *cast = builder.cast_(Type::of<float4>(), CastOp::STATIC_CAST, v);
        auto *shuffle = make_shuffle(builder, m, Type::of<float4>(), cast, {1u, 0u, 1u, 0u});
        auto *ret = builder.return_(shuffle);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(info.simplified_shuffle_count == 1u);
        expect(count_cast(fn, CastOp::STATIC_CAST) == 1u);
        expect(count_arith(fn, ArithmeticOp::SHUFFLE) == 1u);
        auto *new_cast = find_cast(fn, CastOp::STATIC_CAST, Type::of<float4>());
        expect(new_cast != nullptr);
        expect(ret->return_value() == new_cast);
        expect(new_cast->value()->isa<ArithmeticInst>());
        auto *narrow_shuffle = static_cast<ArithmeticInst *>(new_cast->value());
        expect(narrow_shuffle->op() == ArithmeticOp::SHUFFLE);
        expect(narrow_shuffle->type() == half4);
        expect(narrow_shuffle->operand(0) == v);

        auto again = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!again.changed());
    };
}

void reg_vector_combine_bitcast_and_load_narrowing() {
    "bitcast_extract_narrow_single_lane"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float>());
        auto *body = fn->create_body_block();
        auto *u = fn->create_value_argument(Type::of<uint4>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *cast = builder.bit_cast_(Type::of<float4>(), u);
        auto *ex = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                {cast, make_u32(m, 1u)});
        auto *ret = builder.return_(ex);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(info.narrowed_bitcast_count == 1u);
        expect(count_cast(fn, CastOp::BITWISE_CAST) == 1u);
        expect(count_cast_with_type(fn, CastOp::BITWISE_CAST, Type::of<float4>()) == 0u);
        auto *scalar_cast = find_cast(fn, CastOp::BITWISE_CAST, Type::of<float>());
        expect(scalar_cast != nullptr);
        expect(ret->return_value() == scalar_cast);
        expect(scalar_cast->value()->isa<ArithmeticInst>());
        auto *lane_extract = static_cast<ArithmeticInst *>(scalar_cast->value());
        expect(lane_extract->op() == ArithmeticOp::EXTRACT);
        expect(lane_extract->type() == Type::of<uint32_t>());
        expect(lane_extract->operand(0) == u);
        uint32_t lane = 99u;
        expect(decode_index_operand(lane_extract->operand(1), lane));
        expect(lane == 1u);

        auto again = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!again.changed());
    };

    "bitcast_extract_narrow_subset_lanes"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float>());
        auto *body = fn->create_body_block();
        auto *u = fn->create_value_argument(Type::of<uint4>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *cast = builder.bit_cast_(Type::of<float4>(), u);
        auto *e0 = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                {cast, make_u32(m, 0u)});
        auto *e1 = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                {cast, make_u32(m, 1u)});
        auto *sum = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {e0, e1});
        builder.return_(sum);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(info.narrowed_bitcast_count == 1u);
        expect(count_cast(fn, CastOp::BITWISE_CAST) == 2u);
        expect(count_cast_with_type(fn, CastOp::BITWISE_CAST, Type::of<float4>()) == 0u);
        expect(count_cast_with_type(fn, CastOp::BITWISE_CAST, Type::of<float>()) == 2u);
        expect(count_arith(fn, ArithmeticOp::EXTRACT) == 2u);

        auto again = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!again.changed());
    };

    "bitcast_extract_narrow_rejects_all_lanes"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float4>());
        auto *body = fn->create_body_block();
        auto *u = fn->create_value_argument(Type::of<uint4>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *cast = builder.bit_cast_(Type::of<float4>(), u);
        luisa::vector<Value *> lanes;
        for (uint32_t i = 0u; i < 4u; ++i) {
            lanes.emplace_back(extract_lane(builder, m, Type::of<float>(), cast, i));
        }
        auto *aggregate = builder.call(Type::of<float4>(), ArithmeticOp::AGGREGATE, lanes);
        builder.return_(aggregate);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!info.changed());
        expect(count_cast_with_type(fn, CastOp::BITWISE_CAST, Type::of<float4>()) == 1u);
        expect(count_arith(fn, ArithmeticOp::EXTRACT) == 4u);
    };

    "narrow_single_lane_local_vector_load"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float>());
        auto *body = fn->create_body_block();
        auto *a = fn->create_value_argument(Type::of<float4>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *slot = builder.alloca_local(Type::of<float4>());
        builder.store(slot, a);
        auto *load = builder.load(Type::of<float4>(), slot);
        auto *ex = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                {load, make_u32(m, 2u)});
        auto *ret = builder.return_(ex);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(info.narrowed_local_load_count == 1u);
        expect(count_loads_with_type(fn, Type::of<float4>()) == 0u);
        expect(count_loads_with_type(fn, Type::of<float>()) == 1u);
        auto *scalar_load = find_load(fn, Type::of<float>());
        expect(scalar_load != nullptr);
        expect(ret->return_value() == scalar_load);
        expect(scalar_load->variable()->isa<GEPInst>());
        auto *gep = static_cast<GEPInst *>(scalar_load->variable());
        expect(gep->base() == slot);
        expect(gep->index_count() == 1u);
        uint32_t lane = 99u;
        expect(decode_index_operand(gep->index(0), lane));
        expect(lane == 2u);
        expect(count_arith(fn, ArithmeticOp::EXTRACT) == 0u);

        auto again = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!again.changed());
    };

    "narrow_local_load_rejects_multiple_lanes"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float>());
        auto *body = fn->create_body_block();
        auto *a = fn->create_value_argument(Type::of<float4>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *slot = builder.alloca_local(Type::of<float4>());
        builder.store(slot, a);
        auto *load = builder.load(Type::of<float4>(), slot);
        auto *e1 = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                {load, make_u32(m, 1u)});
        auto *e2 = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                {load, make_u32(m, 2u)});
        auto *sum = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {e1, e2});
        builder.return_(sum);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!info.changed());
        expect(count_loads_with_type(fn, Type::of<float4>()) == 1u);
        expect(count_loads_with_type(fn, Type::of<float>()) == 0u);
        expect(load->is_linked());
    };

    "narrow_local_load_multiple_uses_same_lane"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float>());
        auto *body = fn->create_body_block();
        auto *a = fn->create_value_argument(Type::of<float4>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *slot = builder.alloca_local(Type::of<float4>());
        builder.store(slot, a);
        auto *load = builder.load(Type::of<float4>(), slot);
        auto *e1 = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                {load, make_u32(m, 3u)});
        auto *e2 = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                {load, make_u32(m, 3u)});
        auto *sum = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {e1, e2});
        builder.return_(sum);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(info.narrowed_local_load_count == 1u);
        expect(count_loads_with_type(fn, Type::of<float4>()) == 0u);
        expect(count_loads_with_type(fn, Type::of<float>()) == 1u);
        auto *scalar_load = find_load(fn, Type::of<float>());
        expect(scalar_load != nullptr);
        expect(sum->operand(0) == scalar_load);
        expect(sum->operand(1) == scalar_load);
        expect(count_arith(fn, ArithmeticOp::EXTRACT) == 0u);

        auto again = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!again.changed());
    };
}

void reg_vector_combine_dot_recognition() {
    "dot_recognition_vec3_add_mul_tree"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float>());
        auto *body = fn->create_body_block();
        auto *a = fn->create_value_argument(Type::of<float3>());
        auto *b = fn->create_value_argument(Type::of<float3>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        luisa::vector<ArithmeticInst *> as;
        luisa::vector<ArithmeticInst *> bs;
        for (uint32_t i = 0u; i < 3u; ++i) {
            as.emplace_back(extract_lane(builder, m, Type::of<float>(), a, i));
            bs.emplace_back(extract_lane(builder, m, Type::of<float>(), b, i));
        }
        auto *m0 = builder.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {as[0], bs[0]});
        auto *m1 = builder.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {as[1], bs[1]});
        auto *m2 = builder.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {as[2], bs[2]});
        auto *s01 = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {m0, m1});
        auto *sum = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {s01, m2});
        auto *ret = builder.return_(sum);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(
            fn, VectorCombineOptions{.enable_fast_math = true});
        expect(verify_module(m));
        expect(info.dot_recognized_count == 1u);
        expect(count_arith(fn, ArithmeticOp::DOT) == 1u);
        expect(count_arith(fn, ArithmeticOp::BINARY_MUL) == 0u);
        expect(count_arith(fn, ArithmeticOp::BINARY_ADD) == 0u);
        expect(count_arith(fn, ArithmeticOp::EXTRACT) == 0u);
        auto *dot = find_arith(fn, ArithmeticOp::DOT, Type::of<float>());
        expect(dot != nullptr);
        expect(dot->operand(0) == a);
        expect(dot->operand(1) == b);
        expect(ret->return_value() == dot);

        auto again = vector_combine_pass_run_on_function(
            fn, VectorCombineOptions{.enable_fast_math = true});
        expect(verify_module(m));
        expect(!again.changed());
    };

    "dot_recognition_strict_and_disabled_refusals"_test = [] {
        auto build_module = [](Module &m) {
            auto *fn = m.create_callable(Type::of<float>());
            auto *body = fn->create_body_block();
            auto *a = fn->create_value_argument(Type::of<float3>());
            auto *b = fn->create_value_argument(Type::of<float3>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            luisa::vector<ArithmeticInst *> as;
            luisa::vector<ArithmeticInst *> bs;
            for (uint32_t i = 0u; i < 3u; ++i) {
                as.emplace_back(extract_lane(builder, m, Type::of<float>(), a, i));
                bs.emplace_back(extract_lane(builder, m, Type::of<float>(), b, i));
            }
            auto *m0 = builder.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {as[0], bs[0]});
            auto *m1 = builder.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {as[1], bs[1]});
            auto *m2 = builder.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {as[2], bs[2]});
            auto *s01 = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {m0, m1});
            auto *sum = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {s01, m2});
            builder.return_(sum);
            return fn;
        };

        {
            // Strict math must refuse the reassociation.
            Module m;
            auto *fn = build_module(m);
            expect(verify_module(m));
            auto info = vector_combine_pass_run_on_function(fn);
            expect(verify_module(m));
            expect(!info.changed());
            expect(count_arith(fn, ArithmeticOp::DOT) == 0u);
            expect(count_arith(fn, ArithmeticOp::BINARY_MUL) == 3u);
        }
        {
            // Fast math but recognition disabled must refuse.
            Module m;
            auto *fn = build_module(m);
            expect(verify_module(m));
            auto info = vector_combine_pass_run_on_function(
                fn, VectorCombineOptions{.enable_fast_math = true,
                                         .enable_dot_recognition = false});
            expect(verify_module(m));
            expect(!info.changed());
            expect(count_arith(fn, ArithmeticOp::DOT) == 0u);
        }
    };

    "dot_recognition_vec4_balanced_tree"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float>());
        auto *body = fn->create_body_block();
        auto *a = fn->create_value_argument(Type::of<float4>());
        auto *b = fn->create_value_argument(Type::of<float4>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        luisa::vector<ArithmeticInst *> products;
        for (uint32_t i = 0u; i < 4u; ++i) {
            auto *ai = extract_lane(builder, m, Type::of<float>(), a, i);
            auto *bi = extract_lane(builder, m, Type::of<float>(), b, i);
            products.emplace_back(builder.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {ai, bi}));
        }
        auto *s01 = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {products[0], products[1]});
        auto *s23 = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {products[2], products[3]});
        auto *sum = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {s01, s23});
        auto *ret = builder.return_(sum);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(
            fn, VectorCombineOptions{.enable_fast_math = true});
        expect(verify_module(m));
        expect(info.dot_recognized_count == 1u);
        auto *dot = find_arith(fn, ArithmeticOp::DOT, Type::of<float>());
        expect(dot != nullptr);
        expect(dot->operand(0) == a && dot->operand(1) == b);
        expect(ret->return_value() == dot);
        expect(count_arith(fn, ArithmeticOp::EXTRACT) == 0u);
        expect(count_arith(fn, ArithmeticOp::BINARY_MUL) == 0u);
        expect(count_arith(fn, ArithmeticOp::BINARY_ADD) == 0u);

        auto again = vector_combine_pass_run_on_function(
            fn, VectorCombineOptions{.enable_fast_math = true});
        expect(verify_module(m));
        expect(!again.changed());
    };

    "dot_recognition_vec4_fma_chain"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float>());
        auto *body = fn->create_body_block();
        auto *a = fn->create_value_argument(Type::of<float4>());
        auto *b = fn->create_value_argument(Type::of<float4>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        luisa::vector<ArithmeticInst *> as;
        luisa::vector<ArithmeticInst *> bs;
        for (uint32_t i = 0u; i < 4u; ++i) {
            as.emplace_back(extract_lane(builder, m, Type::of<float>(), a, i));
            bs.emplace_back(extract_lane(builder, m, Type::of<float>(), b, i));
        }
        auto *base = builder.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {as[0], bs[0]});
        auto *f1 = builder.call(Type::of<float>(), ArithmeticOp::FMA, {as[1], bs[1], base});
        auto *f2 = builder.call(Type::of<float>(), ArithmeticOp::FMA, {as[2], bs[2], f1});
        auto *f3 = builder.call(Type::of<float>(), ArithmeticOp::FMA, {as[3], bs[3], f2});
        auto *ret = builder.return_(f3);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(
            fn, VectorCombineOptions{.enable_fast_math = true});
        expect(verify_module(m));
        expect(info.dot_recognized_count == 1u);
        auto *dot = find_arith(fn, ArithmeticOp::DOT, Type::of<float>());
        expect(dot != nullptr);
        expect(dot->operand(0) == a && dot->operand(1) == b);
        expect(ret->return_value() == dot);
        expect(count_arith(fn, ArithmeticOp::FMA) == 0u);
        expect(count_arith(fn, ArithmeticOp::BINARY_MUL) == 0u);
        expect(count_arith(fn, ArithmeticOp::EXTRACT) == 0u);

        auto again = vector_combine_pass_run_on_function(
            fn, VectorCombineOptions{.enable_fast_math = true});
        expect(verify_module(m));
        expect(!again.changed());
    };

    "dot_recognition_preserves_root_metadata"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float>());
        auto *body = fn->create_body_block();
        auto *a = fn->create_value_argument(Type::of<float2>());
        auto *b = fn->create_value_argument(Type::of<float2>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *a0 = extract_lane(builder, m, Type::of<float>(), a, 0u);
        auto *b0 = extract_lane(builder, m, Type::of<float>(), b, 0u);
        auto *a1 = extract_lane(builder, m, Type::of<float>(), a, 1u);
        auto *b1 = extract_lane(builder, m, Type::of<float>(), b, 1u);
        auto *m0 = builder.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {a0, b0});
        auto *m1 = builder.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {a1, b1});
        auto *sum = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {m0, m1});
        sum->add_comment("dot root");
        builder.return_(sum);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(
            fn, VectorCombineOptions{.enable_fast_math = true});
        expect(verify_module(m));
        expect(info.dot_recognized_count == 1u);
        auto *dot = find_arith(fn, ArithmeticOp::DOT, Type::of<float>());
        expect(dot != nullptr);
        expect(dot->find_metadata<CommentMD>() != nullptr);
    };

    "dot_recognition_rejects_multi_use_intermediate"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float>());
        auto *body = fn->create_body_block();
        auto *a = fn->create_value_argument(Type::of<float3>());
        auto *b = fn->create_value_argument(Type::of<float3>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        luisa::vector<ArithmeticInst *> products;
        for (uint32_t i = 0u; i < 3u; ++i) {
            auto *ai = extract_lane(builder, m, Type::of<float>(), a, i);
            auto *bi = extract_lane(builder, m, Type::of<float>(), b, i);
            products.emplace_back(builder.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {ai, bi}));
        }
        auto *s01 = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {products[0], products[1]});
        auto *sum = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {s01, products[2]});
        auto *final_sum = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {sum, products[0]});
        builder.return_(final_sum);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(
            fn, VectorCombineOptions{.enable_fast_math = true});
        expect(verify_module(m));
        expect(!info.changed());
        expect(count_arith(fn, ArithmeticOp::DOT) == 0u);
    };
}

void reg_vector_combine_dot2add_recognition() {
    auto build_add_tree = [](Module &m, Value *&h0, Value *&h1, Value *&acc) {
        auto *fn = m.create_callable(Type::of<float>());
        auto *body = fn->create_body_block();
        h0 = fn->create_value_argument(Type::of<half2>());
        h1 = fn->create_value_argument(Type::of<half2>());
        acc = fn->create_value_argument(Type::of<float>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *h00 = extract_lane(builder, m, Type::of<half>(), h0, 0u);
        auto *h10 = extract_lane(builder, m, Type::of<half>(), h1, 0u);
        auto *h01 = extract_lane(builder, m, Type::of<half>(), h0, 1u);
        auto *h11 = extract_lane(builder, m, Type::of<half>(), h1, 1u);
        auto *c00 = builder.cast_(Type::of<float>(), CastOp::STATIC_CAST, h00);
        auto *c10 = builder.cast_(Type::of<float>(), CastOp::STATIC_CAST, h10);
        auto *c01 = builder.cast_(Type::of<float>(), CastOp::STATIC_CAST, h01);
        auto *c11 = builder.cast_(Type::of<float>(), CastOp::STATIC_CAST, h11);
        auto *m0 = builder.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {c00, c10});
        auto *m1 = builder.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {c01, c11});
        auto *s0 = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {m0, m1});
        auto *sum = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {s0, acc});
        builder.return_(sum);
        return fn;
    };

    "dot2add_recognition_add_tree"_test = [&] {
        Module m;
        Value *h0 = nullptr;
        Value *h1 = nullptr;
        Value *acc = nullptr;
        auto *fn = build_add_tree(m, h0, h1, acc);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(
            fn, VectorCombineOptions{.enable_fast_math = true,
                                     .enable_dot2add_recognition = true});
        expect(verify_module(m));
        expect(info.dot_recognized_count == 1u);
        expect(count_arith(fn, ArithmeticOp::DOT2ADD) == 1u);
        expect(count_arith(fn, ArithmeticOp::BINARY_MUL) == 0u);
        expect(count_arith(fn, ArithmeticOp::BINARY_ADD) == 0u);
        expect(count_cast(fn, CastOp::STATIC_CAST) == 0u);
        expect(count_arith(fn, ArithmeticOp::EXTRACT) == 0u);
        auto *dot2add = find_arith(fn, ArithmeticOp::DOT2ADD, Type::of<float>());
        expect(dot2add != nullptr);
        expect(dot2add->operand(0) == h0);
        expect(dot2add->operand(1) == h1);
        expect(dot2add->operand(2) == acc);

        auto again = vector_combine_pass_run_on_function(
            fn, VectorCombineOptions{.enable_fast_math = true,
                                     .enable_dot2add_recognition = true});
        expect(verify_module(m));
        expect(!again.changed());
    };

    "dot2add_recognition_fma_chain"_test = [&] {
        Module m;
        auto *fn = m.create_callable(Type::of<float>());
        auto *body = fn->create_body_block();
        auto *h0 = fn->create_value_argument(Type::of<half2>());
        auto *h1 = fn->create_value_argument(Type::of<half2>());
        auto *acc = fn->create_value_argument(Type::of<float>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *h00 = extract_lane(builder, m, Type::of<half>(), h0, 0u);
        auto *h10 = extract_lane(builder, m, Type::of<half>(), h1, 0u);
        auto *h01 = extract_lane(builder, m, Type::of<half>(), h0, 1u);
        auto *h11 = extract_lane(builder, m, Type::of<half>(), h1, 1u);
        auto *c00 = builder.cast_(Type::of<float>(), CastOp::STATIC_CAST, h00);
        auto *c10 = builder.cast_(Type::of<float>(), CastOp::STATIC_CAST, h10);
        auto *c01 = builder.cast_(Type::of<float>(), CastOp::STATIC_CAST, h01);
        auto *c11 = builder.cast_(Type::of<float>(), CastOp::STATIC_CAST, h11);
        auto *f0 = builder.call(Type::of<float>(), ArithmeticOp::FMA, {c00, c10, acc});
        auto *f1 = builder.call(Type::of<float>(), ArithmeticOp::FMA, {c01, c11, f0});
        auto *ret = builder.return_(f1);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(
            fn, VectorCombineOptions{.enable_fast_math = true,
                                     .enable_dot2add_recognition = true});
        expect(verify_module(m));
        expect(info.dot_recognized_count == 1u);
        auto *dot2add = find_arith(fn, ArithmeticOp::DOT2ADD, Type::of<float>());
        expect(dot2add != nullptr);
        expect(dot2add->operand(0) == h0);
        expect(dot2add->operand(1) == h1);
        expect(dot2add->operand(2) == acc);
        expect(ret->return_value() == dot2add);
        expect(count_cast(fn, CastOp::STATIC_CAST) == 0u);
        expect(count_arith(fn, ArithmeticOp::FMA) == 0u);
        expect(count_arith(fn, ArithmeticOp::EXTRACT) == 0u);

        auto again = vector_combine_pass_run_on_function(
            fn, VectorCombineOptions{.enable_fast_math = true,
                                     .enable_dot2add_recognition = true});
        expect(verify_module(m));
        expect(!again.changed());
    };

    "dot2add_recognition_gated_by_flag_and_fast_math"_test = [&] {
        {
            // Opt-in flag disabled: no DOT2ADD even under fast math.
            Module m;
            Value *h0 = nullptr;
            Value *h1 = nullptr;
            Value *acc = nullptr;
            auto *fn = build_add_tree(m, h0, h1, acc);
            expect(verify_module(m));
            auto info = vector_combine_pass_run_on_function(
                fn, VectorCombineOptions{.enable_fast_math = true});
            expect(verify_module(m));
            expect(!info.changed());
            expect(count_arith(fn, ArithmeticOp::DOT2ADD) == 0u);
        }
        {
            // Fast math disabled: no DOT2ADD even with the target flag on.
            Module m;
            Value *h0 = nullptr;
            Value *h1 = nullptr;
            Value *acc = nullptr;
            auto *fn = build_add_tree(m, h0, h1, acc);
            expect(verify_module(m));
            auto info = vector_combine_pass_run_on_function(
                fn, VectorCombineOptions{.enable_dot2add_recognition = true});
            expect(verify_module(m));
            expect(!info.changed());
            expect(count_arith(fn, ArithmeticOp::DOT2ADD) == 0u);
        }
    };
}

void reg_vector_combine_control_and_report() {
    "structured_cfg_preserves_invariants"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float>());
        auto *entry = fn->create_body_block();
        auto *cond = fn->create_value_argument(Type::of<bool>());
        auto *a = fn->create_value_argument(Type::of<float4>());
        auto *b = fn->create_value_argument(Type::of<float4>());
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *if_inst = builder.if_(cond);
        auto *true_block = if_inst->create_true_block();
        auto *false_block = if_inst->create_false_block();
        auto *merge = if_inst->create_merge_block();
        builder.set_insertion_point(true_block);
        auto *vec_add = builder.call(Type::of<float4>(), ArithmeticOp::BINARY_ADD, {a, b});
        auto *true_value = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                        {vec_add, make_u32(m, 3u)});
        builder.br(merge);
        builder.set_insertion_point(false_block);
        auto *false_value = make_f32(m, 0.0f);
        builder.br(merge);
        builder.set_insertion_point(merge);
        auto *phi = builder.phi(Type::of<float>(), {{true_value, true_block}, {false_value, false_block}});
        builder.return_(phi);
        expect(verify_module(m));

        auto info = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(info.dead_lane_scalarized_count == 1u);
        expect(if_inst->is_linked());
        expect(if_inst->true_block() == true_block);
        expect(phi->is_linked());
        auto *incoming = phi->incoming(0u).value;
        expect(incoming->isa<ArithmeticInst>());
        auto *scalar_add = static_cast<ArithmeticInst *>(incoming);
        expect(scalar_add->op() == ArithmeticOp::BINARY_ADD);
        expect(scalar_add->type() == Type::of<float>());
        expect(count_arith(fn, ArithmeticOp::EXTRACT) == 2u);

        auto again = vector_combine_pass_run_on_function(fn);
        expect(verify_module(m));
        expect(!again.changed());
    };

    "module_report_matches_counters"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float>());
        auto *body = fn->create_body_block();
        auto *a = fn->create_value_argument(Type::of<float4>());
        auto *b = fn->create_value_argument(Type::of<float4>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *v = builder.call(Type::of<float4>(), ArithmeticOp::BINARY_ADD, {a, b});
        auto *ex = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                {v, make_u32(m, 0u)});
        builder.return_(ex);
        expect(verify_module(m));

        PassReport report;
        auto info = vector_combine_pass_run_on_module(&m, {}, &report);
        expect(verify_module(m));
        expect(info.dead_lane_scalarized_count == 1u);
        expect(report.entries().size() == 6u);
        expect(report_has(report, "dead_lane_scalarized", info.dead_lane_scalarized_count));
        expect(report_has(report, "recombined_vector_op", info.recombined_vector_op_count));
        expect(report_has(report, "simplified_shuffle", info.simplified_shuffle_count));
        expect(report_has(report, "narrowed_bitcast", info.narrowed_bitcast_count));
        expect(report_has(report, "narrowed_local_load", info.narrowed_local_load_count));
        expect(report_has(report, "dot_recognized", info.dot_recognized_count));
    };

    "null_inputs_are_noops"_test = [] {
        auto info = vector_combine_pass_run_on_function(nullptr);
        expect(!info.changed());
        auto module_info = vector_combine_pass_run_on_module(nullptr);
        expect(!module_info.changed());
    };
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    reg_transform_cost_estimator();
    reg_vector_combine_dead_lane_scalarization();
    reg_vector_combine_recombination();
    reg_vector_combine_shuffle();
    reg_vector_combine_bitcast_and_load_narrowing();
    reg_vector_combine_dot_recognition();
    reg_vector_combine_dot2add_recognition();
    reg_vector_combine_control_and_report();
    return 0;
}
