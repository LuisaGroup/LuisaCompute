// Test for the XIR InstCombine pass.
// This test covers:
// - strict-math vs fast-math FMA/compare/select/div/minmax guards
// - canonicalization, compare/select, divide/modulo strength reduction
// - cast chains, aggressive narrowing (i64->i32 and target-gated 16/8-bit)
// - bitfield/shift/rotate recognition
// - vector/aggregate/matrix/GEP folding
// - metadata preservation, structured and plain CFG, idempotence, worklist cap
// - cost-model defect counter reductions

#include "ut/ut.hpp"

#include <luisa/ast/type_registry.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/metadata/comment.h>
#include <luisa/xir/metadata/location.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/const_fold.h>
#include <luisa/xir/passes/cost_model.h>
#include <luisa/xir/passes/inst_combine.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/verifier.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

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
            LUISA_WARNING("inst_combine test verify error: {}", error.message);
        }
    }
    return result.succeeded();
}

[[nodiscard]] size_t count_arith(Function *function, ArithmeticOp op) noexcept {
    size_t count = 0u;
    if (auto *definition = function->definition()) {
        definition->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->isa<ArithmeticInst>() &&
                static_cast<ArithmeticInst *>(inst)->op() == op) {
                ++count;
            }
        });
    }
    return count;
}

[[nodiscard]] size_t count_cast(Function *function, CastOp op) noexcept {
    size_t count = 0u;
    if (auto *definition = function->definition()) {
        definition->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->isa<CastInst>() &&
                static_cast<CastInst *>(inst)->op() == op) {
                ++count;
            }
        });
    }
    return count;
}

[[nodiscard]] size_t count_tag(Function *function, DerivedInstructionTag tag) noexcept {
    size_t count = 0u;
    if (auto *definition = function->definition()) {
        definition->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->derived_instruction_tag() == tag) { ++count; }
        });
    }
    return count;
}

[[nodiscard]] bool has_int64_type(Function *function) noexcept {
    bool found = false;
    if (auto *definition = function->definition()) {
        definition->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->type() != nullptr &&
                (inst->type()->is_int64() || inst->type()->is_uint64())) {
                found = true;
            }
            for (auto *use : inst->operand_uses()) {
                auto *value = use->value();
                if (value != nullptr && value->type() != nullptr &&
                    (value->type()->is_int64() || value->type()->is_uint64())) {
                    found = true;
                }
            }
        });
    }
    return found;
}

[[nodiscard]] Constant *make_i32(Module &m, int32_t v) {
    return m.create_constant(Type::of<int32_t>(), &v);
}
[[nodiscard]] Constant *make_u32(Module &m, uint32_t v) {
    return m.create_constant(Type::of<uint32_t>(), &v);
}
[[nodiscard]] Constant *make_i64(Module &m, int64_t v) {
    return m.create_constant(Type::of<int64_t>(), &v);
}
[[nodiscard]] Constant *make_u64(Module &m, uint64_t v) {
    return m.create_constant(Type::of<uint64_t>(), &v);
}
[[nodiscard]] Constant *make_f32(Module &m, float v) {
    return m.create_constant(Type::of<float>(), &v);
}
[[nodiscard]] Constant *make_f64(Module &m, double v) {
    return m.create_constant(Type::of<double>(), &v);
}
[[nodiscard]] Constant *make_u32x4(Module &m, uint32_t v) {
    uint32_t values[4] = {v, v, v, v};
    return m.create_constant(Type::vector(Type::of<uint32_t>(), 4u), values);
}
[[nodiscard]] Constant *make_f32x4(Module &m, float v) {
    float values[4] = {v, v, v, v};
    return m.create_constant(Type::vector(Type::of<float>(), 4u), values);
}
[[nodiscard]] Constant *make_bool(Module &m, bool v) {
    bool value = v;
    return m.create_constant(Type::of<bool>(), &value);
}
[[nodiscard]] Constant *make_boolx4(Module &m, bool v) {
    bool values[4] = {v, v, v, v};
    return m.create_constant(Type::vector(Type::of<bool>(), 4u), values);
}

struct FmaRun {
    bool verified{false};
    bool changed{false};
    size_t fma_count{0u};
    size_t add_count{0u};
    size_t mul_count{0u};
};

[[nodiscard]] FmaRun run_fma_case(
    bool fast_math, bool contract_fma, bool multi_use) {
    Module m;
    auto *k = m.create_callable(Type::of<float>());
    auto *body = k->create_body_block();
    auto *a = k->create_value_argument(Type::of<float>());
    auto *b_arg = k->create_value_argument(Type::of<float>());
    auto *c = k->create_value_argument(Type::of<float>());
    XIRBuilder b;
    b.set_insertion_point(body);
    auto *mul = b.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {a, b_arg});
    auto *add = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {mul, c});
    if (multi_use) {
        auto *second = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {mul, a});
        auto *sum = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {add, second});
        b.return_(sum);
    } else {
        b.return_(add);
    }
    auto info = inst_combine_pass_run_on_function(
        k, {.enable_fast_math = fast_math, .contract_fma = contract_fma});
    return FmaRun{
        .verified = verify_module(m),
        .changed = info.changed(),
        .fma_count = count_arith(k, ArithmeticOp::FMA),
        .add_count = count_arith(k, ArithmeticOp::BINARY_ADD),
        .mul_count = count_arith(k, ArithmeticOp::BINARY_MUL),
    };
}

}// namespace

void reg_inst_combine_strict_vs_fast_math() {
    "fma_contraction_fast_math_guard"_test = [] {
        auto strict = run_fma_case(false, true, false);
        expect(strict.verified);
        expect(strict.fma_count == 0u) << "strict math must not contract to FMA";
        expect(strict.mul_count == 1u);
        expect(strict.add_count == 1u);

        auto no_opt_in = run_fma_case(true, false, false);
        expect(no_opt_in.verified);
        expect(no_opt_in.fma_count == 0u) << "contract_fma=false must not contract";

        auto fast = run_fma_case(true, true, false);
        expect(fast.verified);
        expect(fast.fma_count == 1u);
        expect(fast.mul_count == 0u);
        expect(fast.add_count == 0u);

        auto multi = run_fma_case(true, true, true);
        expect(multi.verified);
        expect(multi.fma_count == 0u)
            << "multi-use multiply must not be contracted into a duplicated FMA";
    };

    "fma_sub_and_add_patterns"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<float>());
        auto *body = k->create_body_block();
        auto *a = k->create_value_argument(Type::of<float>());
        auto *b_arg = k->create_value_argument(Type::of<float>());
        auto *c = k->create_value_argument(Type::of<float>());
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *mul1 = b.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {a, b_arg});
        auto *add1 = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {mul1, c});
        auto *mul2 = b.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {a, b_arg});
        auto *add2 = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {c, mul2});
        auto *mul3 = b.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {a, b_arg});
        auto *sub1 = b.call(Type::of<float>(), ArithmeticOp::BINARY_SUB, {mul3, c});
        auto *mul4 = b.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {a, b_arg});
        auto *sub2 = b.call(Type::of<float>(), ArithmeticOp::BINARY_SUB, {c, mul4});
        auto *partial1 = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {add1, add2});
        auto *partial2 = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {sub1, sub2});
        auto *result = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {partial1, partial2});
        b.return_(result);
        auto info = inst_combine_pass_run_on_function(
            k, {.enable_fast_math = true, .contract_fma = true});
        expect(verify_module(m));
        expect(info.fma_contracted_count == 4u);
        expect(count_arith(k, ArithmeticOp::FMA) == 4u);
        expect(count_arith(k, ArithmeticOp::BINARY_SUB) == 0u);
        expect(count_arith(k, ArithmeticOp::BINARY_MUL) == 0u);
    };

    "fma_fma_plus_constant_fold"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<float>());
        auto *body = k->create_body_block();
        auto *a = k->create_value_argument(Type::of<float>());
        auto *b_arg = k->create_value_argument(Type::of<float>());
        auto *one = make_f32(m, 1.0f);
        auto *two = make_f32(m, 2.0f);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *fma = b.call(Type::of<float>(), ArithmeticOp::FMA, {a, b_arg, one});
        auto *add = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {fma, two});
        b.return_(add);
        auto info = inst_combine_pass_run_on_function(
            k, {.enable_fast_math = true, .contract_fma = true});
        expect(verify_module(m));
        expect(info.fma_contracted_count == 1u);
        expect(count_arith(k, ArithmeticOp::FMA) == 1u);
        expect(count_arith(k, ArithmeticOp::BINARY_ADD) == 0u);
    };

    "float_compare_inversion_strict_vs_fast"_test = [] {
        auto run = [](bool fast, const Type *operand_type) {
            Module m;
            auto *k = m.create_callable(Type::of<bool>());
            auto *body = k->create_body_block();
            auto *a = k->create_value_argument(operand_type);
            auto *b_arg = k->create_value_argument(operand_type);
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {a, b_arg});
            auto *not_inst = b.call(Type::of<bool>(), ArithmeticOp::UNARY_BIT_NOT, {cmp});
            b.return_(not_inst);
            auto info = inst_combine_pass_run_on_function(
                k, {.enable_fast_math = fast});
            expect(verify_module(m));
            return std::tuple{info.changed(),
                              count_arith(k, ArithmeticOp::UNARY_BIT_NOT),
                              count_arith(k, ArithmeticOp::BINARY_GREATER_EQUAL)};
        };
        auto strict_f = run(false, Type::of<float>());
        expect(!std::get<0>(strict_f));
        expect(std::get<1>(strict_f) == 1u);
        expect(std::get<2>(strict_f) == 0u);

        auto fast_f = run(true, Type::of<float>());
        expect(std::get<0>(fast_f));
        expect(std::get<1>(fast_f) == 0u);
        expect(std::get<2>(fast_f) == 1u);

        auto strict_i = run(false, Type::of<int32_t>());
        expect(std::get<0>(strict_i));
        expect(std::get<1>(strict_i) == 0u);
        expect(std::get<2>(strict_i) == 1u);
    };

    "select_to_minmax_strict_vs_fast"_test = [] {
        auto run = [](bool fast, const Type *type) {
            Module m;
            auto *k = m.create_callable(type);
            auto *body = k->create_body_block();
            auto *a = k->create_value_argument(type);
            auto *b_arg = k->create_value_argument(type);
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {a, b_arg});
            // SELECT(false_val, true_val, cond): a < b ? a : b -> min(a, b)
            auto *sel = b.call(type, ArithmeticOp::SELECT, {b_arg, a, cmp});
            b.return_(sel);
            auto info = inst_combine_pass_run_on_function(
                k, {.enable_fast_math = fast});
            expect(verify_module(m));
            return std::tuple{info.changed(),
                              count_arith(k, ArithmeticOp::SELECT),
                              count_arith(k, ArithmeticOp::MIN)};
        };
        auto strict_f = run(false, Type::of<float>());
        expect(!std::get<0>(strict_f));
        expect(std::get<1>(strict_f) == 1u);
        expect(std::get<2>(strict_f) == 0u);

        auto fast_f = run(true, Type::of<float>());
        expect(std::get<0>(fast_f));
        expect(std::get<1>(fast_f) == 0u);
        expect(std::get<2>(fast_f) == 1u);

        auto int_case = run(false, Type::of<int32_t>());
        expect(std::get<0>(int_case));
        expect(std::get<1>(int_case) == 0u);
        expect(std::get<2>(int_case) == 1u);
    };

    "select_operand_order_and_bool_identities"_test = [] {
        // Exact XIR SELECT order: (false_val, true_val, cond)
        auto run_const_cond = [](bool cond_value, bool &picked_true, bool &picked_false) {
            Module m;
            auto *k = m.create_callable(Type::of<int>());
            auto *body = k->create_body_block();
            auto *a = k->create_value_argument(Type::of<int>());
            auto *b_arg = k->create_value_argument(Type::of<int>());
            auto *cond = make_bool(m, cond_value);
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *sel = b.call(Type::of<int>(), ArithmeticOp::SELECT, {b_arg, a, cond});
            auto *ret = b.return_(sel);
            auto info = inst_combine_pass_run_on_function(k, {});
            expect(verify_module(m));
            expect(info.changed());
            expect(count_arith(k, ArithmeticOp::SELECT) == 0u);
            picked_true = ret->return_value() == a;
            picked_false = ret->return_value() == b_arg;
        };
        bool picked_true = false, picked_false = false;
        run_const_cond(true, picked_true, picked_false);
        expect(picked_true) << "select(b, a, true) must pick true_val (a)";
        run_const_cond(false, picked_true, picked_false);
        expect(picked_false) << "select(b, a, false) must pick false_val (b)";
        // Also check exact order directly through concrete argument pointers.
        Module m;
        auto *k = m.create_callable(Type::of<int>());
        auto *body = k->create_body_block();
        auto *a = k->create_value_argument(Type::of<int>());
        auto *b_arg = k->create_value_argument(Type::of<int>());
        auto *t_const = make_bool(m, true);
        auto *f_const = make_bool(m, false);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *select_true = b.call(Type::of<int>(), ArithmeticOp::SELECT, {b_arg, a, t_const});
        auto *ret = b.return_(select_true);
        static_cast<void>(f_const);
        auto info = inst_combine_pass_run_on_function(k, {});
        expect(verify_module(m));
        expect(info.changed());
        expect(ret->return_value() == a)
            << "select(true, a, b) must return true_val (operand 1) in XIR order";
    };

    "select_bool_identities_and_not_swap"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<bool>());
        auto *body = k->create_body_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *b_val = k->create_value_argument(Type::of<bool>());
        auto *t_const = make_bool(m, true);
        auto *f_const = make_bool(m, false);
        XIRBuilder b;
        b.set_insertion_point(body);
        // select(cond, true, b) -> cond | b
        auto *sel_or = b.call(Type::of<bool>(), ArithmeticOp::SELECT, {b_val, t_const, cond});
        // select(cond, a?, false) -> cond & b_val
        auto *sel_and = b.call(Type::of<bool>(), ArithmeticOp::SELECT, {f_const, b_val, cond});
        // select(!cond, a, b) -> select(cond, b, a)
        auto *not_cond = b.call(Type::of<bool>(), ArithmeticOp::UNARY_BIT_NOT, {cond});
        auto *sel_swap = b.call(Type::of<bool>(), ArithmeticOp::SELECT, {t_const, f_const, not_cond});
        auto *combine = b.call(Type::of<bool>(), ArithmeticOp::BINARY_BIT_OR, {sel_or, sel_and});
        auto *result = b.call(Type::of<bool>(), ArithmeticOp::BINARY_BIT_AND, {combine, sel_swap});
        b.return_(result);
        auto info = inst_combine_pass_run_on_function(k, {});
        expect(verify_module(m));
        expect(info.cmp_select_folded_count > 0u);
        expect(count_arith(k, ArithmeticOp::SELECT) == 0u);
    };

    "select_chain_redundancy"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<int32_t>());
        auto *body = k->create_body_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *a = k->create_value_argument(Type::of<int>());
        auto *b_val = k->create_value_argument(Type::of<int>());
        auto *d = k->create_value_argument(Type::of<int>());
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *inner = b.call(Type::of<int>(), ArithmeticOp::SELECT, {b_val, a, cond});
        auto *outer = b.call(Type::of<int>(), ArithmeticOp::SELECT, {d, inner, cond});
        auto *ret = b.return_(outer);
        auto info = inst_combine_pass_run_on_function(k, {});
        expect(verify_module(m));
        expect(info.cmp_select_folded_count >= 1u);
        // outer becomes select(d, a, cond)
        expect(ret->return_value() == outer);
        expect(outer->isa<ArithmeticInst>());
        auto *out_arith = static_cast<ArithmeticInst *>(outer);
        expect(out_arith->op() == ArithmeticOp::SELECT);
        expect(out_arith->operand(0) == d);
        expect(out_arith->operand(1) == a);
    };

    "minmax_clamp_and_saturate_guards"_test = [] {
        auto run_clamp = [](bool fast, const Type *type) {
            Module m;
            auto *k = m.create_callable(type);
            auto *body = k->create_body_block();
            auto *x = k->create_value_argument(type);
            Constant *lo = nullptr;
            Constant *hi = nullptr;
            if (type->is_float32()) {
                lo = make_f32(m, 0.0f);
                hi = make_f32(m, 1.0f);
            } else {
                lo = make_i32(m, 0);
                hi = make_i32(m, 10);
            }
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *mx = b.call(type, ArithmeticOp::MAX, {x, lo});
            auto *mn = b.call(type, ArithmeticOp::MIN, {mx, hi});
            b.return_(mn);
            auto info = inst_combine_pass_run_on_function(
                k, {.enable_fast_math = fast});
            expect(verify_module(m));
            return std::tuple{info.changed(),
                              count_arith(k, ArithmeticOp::CLAMP),
                              count_arith(k, ArithmeticOp::SATURATE)};
        };
        auto strict_int = run_clamp(false, Type::of<int32_t>());
        expect(std::get<0>(strict_int));
        expect(std::get<1>(strict_int) == 1u);
        expect(std::get<2>(strict_int) == 0u);

        auto strict_float = run_clamp(false, Type::of<float>());
        expect(!std::get<0>(strict_float));
        expect(std::get<1>(strict_float) == 0u);

        auto fast_float = run_clamp(true, Type::of<float>());
        expect(std::get<0>(fast_float));
        expect(std::get<1>(fast_float) == 0u)
            << "CLAMP(x, 0, 1) should be folded directly to SATURATE";
        expect(std::get<2>(fast_float) == 1u) << "clamp(x, 0, 1) -> SATURATE under fast math";
    };

    "unsigned_bound_compare_and_cast_compare"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<bool>());
        auto *body = k->create_body_block();
        auto *u = k->create_value_argument(Type::of<uint32_t>());
        auto *zero = make_u32(m, 0u);
        auto *i_a = k->create_value_argument(Type::of<int32_t>());
        auto *i_b = k->create_value_argument(Type::of<int32_t>());
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *ge = b.call(Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL, {u, zero});
        auto *lt = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {u, zero});
        auto *le = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS_EQUAL, {u, zero});
        auto *ca = b.static_cast_(Type::of<int64_t>(), i_a);
        auto *cb = b.static_cast_(Type::of<int64_t>(), i_b);
        auto *cmp64 = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {ca, cb});
        auto *combine = b.call(Type::of<bool>(), ArithmeticOp::BINARY_BIT_OR, {ge, lt});
        auto *combine2 = b.call(Type::of<bool>(), ArithmeticOp::BINARY_BIT_OR, {le, cmp64});
        auto *result = b.call(Type::of<bool>(), ArithmeticOp::BINARY_BIT_AND, {combine, combine2});
        b.return_(result);
        auto info = inst_combine_pass_run_on_function(k, {});
        expect(verify_module(m));
        expect(info.cmp_select_folded_count >= 3u);
        // The int64 compare must have been replaced by a 32-bit compare.
        expect(cmp64->operand(0) == i_a);
        expect(cmp64->operand(1) == i_b);
        expect(cmp64->type() == Type::of<bool>());
        static_cast<void>(ge);
        static_cast<void>(lt);
        static_cast<void>(le);
    };

    "compare_bool_cast_zero"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<bool>());
        auto *body = k->create_body_block();
        auto *b_val = k->create_value_argument(Type::of<bool>());
        auto *zero = make_u32(m, 0u);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *cast = b.static_cast_(Type::of<uint32_t>(), b_val);
        auto *eq = b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {cast, zero});
        auto *ret = b.return_(eq);
        auto info = inst_combine_pass_run_on_function(k, {});
        expect(verify_module(m));
        expect(info.cmp_select_folded_count >= 1u);
        auto *ret_val = ret->return_value();
        expect(ret_val->isa<ArithmeticInst>());
        auto *arith = static_cast<ArithmeticInst *>(ret_val);
        expect(arith->op() == ArithmeticOp::UNARY_BIT_NOT);
        expect(arith->operand(0) == b_val);
    };

    "float_div_by_constant_strict_vs_fast"_test = [] {
        auto run = [](bool fast, float divisor, size_t &div_count, size_t &mul_count, bool &verified) {
            Module m;
            auto *k = m.create_callable(Type::of<float>());
            auto *body = k->create_body_block();
            auto *x = k->create_value_argument(Type::of<float>());
            auto *c = make_f32(m, divisor);
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *div = b.call(Type::of<float>(), ArithmeticOp::BINARY_DIV, {x, c});
            b.return_(div);
            auto info = inst_combine_pass_run_on_function(
                k, {.enable_fast_math = fast});
            verified = verify_module(m);
            div_count = count_arith(k, ArithmeticOp::BINARY_DIV);
            mul_count = count_arith(k, ArithmeticOp::BINARY_MUL);
            return info;
        };
        bool verified = false;
        size_t divs = 0u, muls = 0u;

        // Exact power of two is safe even under strict math.
        auto pow2_strict = run(false, 2.0f, divs, muls, verified);
        expect(verified);
        expect(pow2_strict.changed());
        expect(divs == 0u);
        expect(muls == 1u);

        // Non-power-of-two divisor stays a division under strict math.
        auto nonpow2_strict = run(false, 3.0f, divs, muls, verified);
        expect(verified);
        expect(!nonpow2_strict.changed());
        expect(divs == 1u);
        expect(muls == 0u);

        // General finite constant folds under fast math.
        auto nonpow2_fast = run(true, 3.0f, divs, muls, verified);
        expect(verified);
        expect(nonpow2_fast.changed());
        expect(divs == 0u);
        expect(muls == 1u);

        // Reciprocal overflow to subnormal (2^127) must not fold under strict math.
        auto subnormal_recip_strict = run(false, 1.7014118e38f, divs, muls, verified);
        expect(verified);
        expect(divs == 1u) << "2^127 reciprocal is subnormal and must not fold strictly";
    };

    "int_div_mod_strength_reduction_and_no_i64_synthesis"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        auto *u = k->create_value_argument(Type::of<uint32_t>());
        auto *s_signed = k->create_value_argument(Type::of<int32_t>());
        auto *u16 = k->create_value_argument(Type::of<uint16_t>());
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *div_pow2 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_DIV, {u, make_u32(m, 8u)});
        auto *mod_pow2 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_MOD, {u, make_u32(m, 8u)});
        auto *div_one = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_DIV, {u, make_u32(m, 1u)});
        auto *mod_one = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_MOD, {u, make_u32(m, 1u)});
        auto *div_nonpow2 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_DIV, {u, make_u32(m, 7u)});
        auto *mod_nonpow2 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_MOD, {u, make_u32(m, 7u)});
        auto *signed_div = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_DIV, {s_signed, make_i32(m, 8)});
        auto *signed_cast = b.static_cast_(Type::of<int32_t>(), u16);
        auto *signed_flip = b.static_cast_(Type::of<int32_t>(), u16);
        static_cast<void>(signed_flip);
        auto *nonneg_masked = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_BIT_AND, {s_signed, make_i32(m, 0x7fffffff)});
        auto *nonneg_div = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_DIV, {signed_cast, make_i32(m, 4)});
        auto *nonneg_mod = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_MOD, {nonneg_masked, make_i32(m, 4)});
        auto *combine = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {div_pow2, mod_pow2});
        auto *combine2 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {div_one, mod_one});
        auto *combine3 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {div_nonpow2, mod_nonpow2});
        auto *combine4 = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {signed_div, nonneg_div});
        auto *combine5 = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {combine4, nonneg_mod});
        auto *ret = b.return_(combine);
        static_cast<void>(combine2);
        static_cast<void>(combine3);
        static_cast<void>(combine5);
        auto info = inst_combine_pass_run_on_function(k, {});
        expect(verify_module(m));
        expect(info.div_mod_reduced_count >= 4u);
        expect(!has_int64_type(k)) << "no 64-bit arithmetic may be synthesized";
        // uint32 / 8 -> shift right, % 8 -> bit and
        expect(div_pow2->op() == ArithmeticOp::BINARY_SHIFT_RIGHT);
        expect(mod_pow2->op() == ArithmeticOp::BINARY_BIT_AND);
        expect(!div_one->is_linked());
        // signed_div remains a signed division (argument may be negative)
        expect(signed_div->is_linked());
        expect(signed_div->op() == ArithmeticOp::BINARY_DIV);
        // nonneg_div/nonneg_mod were narrowed to shifts/masks
        expect(nonneg_div->op() == ArithmeticOp::BINARY_SHIFT_RIGHT);
        expect(nonneg_mod->op() == ArithmeticOp::BINARY_BIT_AND);
        // nonpower-of-two divisions stay division/modulo
        expect(div_nonpow2->op() == ArithmeticOp::BINARY_DIV);
        expect(mod_nonpow2->op() == ArithmeticOp::BINARY_MOD);
        expect(ret->return_value() != nullptr);
    };
}

void reg_inst_combine_casts_and_narrowing() {
    "cast_chains_and_roundtrips"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<float>());
        auto *body = k->create_body_block();
        auto *f = k->create_value_argument(Type::of<float>());
        auto *f_round = k->create_value_argument(Type::of<float>());
        auto *i8 = k->create_value_argument(Type::of<int8_t>());
        auto *i16 = k->create_value_argument(Type::of<int16_t>());
        auto *i64 = k->create_value_argument(Type::of<int64_t>());
        auto *i16_src = k->create_value_argument(Type::of<int16_t>());
        auto *u16_src = k->create_value_argument(Type::of<uint16_t>());
        auto *i32_src = k->create_value_argument(Type::of<int32_t>());
        XIRBuilder b;
        b.set_insertion_point(body);
        // same-type static cast
        auto *same = b.static_cast_(Type::of<float>(), f);
        // bitcast roundtrip float -> uint -> float
        auto *bc_uint = b.bit_cast_(Type::of<uint32_t>(), f);
        auto *bc_back = b.bit_cast_(Type::of<float>(), bc_uint);
        // float32 -> float64 -> float32
        auto *f64 = b.static_cast_(Type::of<double>(), f_round);
        auto *f32_back = b.static_cast_(Type::of<float>(), f64);
        // int8 -> int16 -> int32 widening chain
        auto *i16_cast = b.static_cast_(Type::of<int16_t>(), i8);
        auto *i32_cast = b.static_cast_(Type::of<int32_t>(), i16_cast);
        // int64 -> int32 -> int16 narrowing chain
        auto *i32_narrow = b.static_cast_(Type::of<int32_t>(), i64);
        auto *i16_narrow = b.static_cast_(Type::of<int16_t>(), i32_narrow);
        // int16 -> float32 -> int16 exact integer-through-float roundtrip
        auto *i16_f32 = b.static_cast_(Type::of<float>(), i16_src);
        auto *i16_back = b.static_cast_(Type::of<int16_t>(), i16_f32);
        // uint16 -> float32 -> uint16 exact roundtrip
        auto *u16_f32 = b.static_cast_(Type::of<float>(), u16_src);
        auto *u16_back = b.static_cast_(Type::of<uint16_t>(), u16_f32);
        // int32 -> float32 -> int32 is NOT exact (24-bit mantissa)
        auto *i32_f32 = b.static_cast_(Type::of<float>(), i32_src);
        auto *i32_back = b.static_cast_(Type::of<int32_t>(), i32_f32);
        auto *ret1 = b.return_(same);
        static_cast<void>(bc_back);
        static_cast<void>(f32_back);
        static_cast<void>(i32_cast);
        static_cast<void>(i16_narrow);
        static_cast<void>(i16_back);
        static_cast<void>(u16_back);
        static_cast<void>(i32_back);
        auto info = inst_combine_pass_run_on_function(k, {});
        expect(verify_module(m));
        expect(info.cast_eliminated_count >= 6u);
        expect(ret1->return_value() == f) << "same-type cast should collapse to operand";
        expect(count_cast(k, CastOp::BITWISE_CAST) == 0u);
        // f32->f64->f32 roundtrip collapses to f_round
        expect(!f32_back->is_linked()) << "redundant float roundtrip should be erased";
        // widening chain becomes one cast i8 -> i32
        expect(!i16_cast->is_linked() || i16_cast->use_list().empty());
        expect(i32_cast->is_linked() && i32_cast->operand(0) == i8);
        // narrowing chain becomes one cast i64 -> i16
        expect(i16_narrow->is_linked() && i16_narrow->operand(0) == i64);
        expect(!i16_back->is_linked());
        expect(!u16_back->is_linked());
        expect(i32_back->is_linked());
        expect(i32_back->operand(0) == i32_f32)
            << "i32 -> f32 -> i32 must not be folded (not exact)";
    };

    "cast_chain_integer_type_matrix_soundness"_test = [] {
        const Type *types[8] = {
            Type::of<int8_t>(), Type::of<uint8_t>(),
            Type::of<int16_t>(), Type::of<uint16_t>(),
            Type::of<int32_t>(), Type::of<uint32_t>(),
            Type::of<int64_t>(), Type::of<uint64_t>()};
        const uint32_t widths[8] = {8u, 8u, 16u, 16u, 32u, 32u, 64u, 64u};
        const bool signs[8] = {true, false, true, false, true, false, true, false};
        struct Entry {
            Function *function;
            Value *argument;
            ReturnInst *ret;
            uint32_t si, mi, ti;
        };
        auto width_mask = [](uint32_t width) noexcept -> uint64_t {
            return width >= 64u ? ~0ull : ((1ull << width) - 1ull);
        };
        auto cast_bits = [&width_mask](uint64_t raw, uint32_t sw, bool ss, uint32_t tw) noexcept -> uint64_t {
            raw &= width_mask(sw);
            if (tw < sw) { return raw & width_mask(tw); }
            if (ss && (raw & (1ull << (sw - 1u)))) {
                raw |= ~width_mask(sw);
            }
            return raw & width_mask(tw);
        };
        Module m;
        luisa::vector<Entry> entries;
        entries.reserve(512u);
        XIRBuilder b;
        for (uint32_t si = 0u; si < 8u; ++si) {
            for (uint32_t mi = 0u; mi < 8u; ++mi) {
                for (uint32_t ti = 0u; ti < 8u; ++ti) {
                    auto *fn = m.create_callable(types[ti]);
                    auto *body = fn->create_body_block();
                    auto *arg = fn->create_value_argument(types[si]);
                    b.set_insertion_point(body);
                    auto *mid = b.static_cast_(types[mi], arg);
                    auto *outer = b.static_cast_(types[ti], mid);
                    auto *ret = b.return_(outer);
                    entries.emplace_back(Entry{fn, arg, ret, si, mi, ti});
                }
            }
        }
        static_cast<void>(inst_combine_pass_run_on_module(&m, {}));
        expect(verify_module(m));
        size_t reduced = 0u;
        size_t rejected = 0u;
        bool sound = true;
        for (auto &&entry : entries) {
            auto *rv = entry.ret->return_value();
            bool identity = rv == entry.argument;
            bool single_cast = false;
            if (!identity && rv != nullptr && rv->isa<CastInst>()) {
                auto *cast = static_cast<CastInst *>(rv);
                single_cast = cast->op() == CastOp::STATIC_CAST &&
                              cast->type() == types[entry.ti] &&
                              cast->value() == entry.argument;
            }
            if (!identity && !single_cast) {
                ++rejected;
                continue;
            }
            ++reduced;
            auto sw = widths[entry.si];
            auto mw = widths[entry.mi];
            auto tw = widths[entry.ti];
            auto ss = signs[entry.si];
            auto ms = signs[entry.mi];
            auto mask = width_mask(sw);
            luisa::vector<uint64_t> samples;
            samples.emplace_back(0ull);
            samples.emplace_back(1ull);
            samples.emplace_back(mask);
            samples.emplace_back(1ull << (sw - 1u));
            samples.emplace_back((1ull << (sw - 1u)) - 1ull);
            samples.emplace_back(0x5555555555555555ull & mask);
            samples.emplace_back(0xAAAAAAAAAAAAAAAAull & mask);
            uint64_t rng = 0x9E3779B97F4A7C15ull ^
                           ((static_cast<uint64_t>(entry.si) << 8u) |
                            (static_cast<uint64_t>(entry.mi) << 4u) | entry.ti);
            for (int i = 0; i < 24; ++i) {
                rng ^= rng >> 12u;
                rng ^= rng << 25u;
                rng ^= rng >> 27u;
                samples.emplace_back((rng * 0x2545F4914F6CDD1Dull) & mask);
            }
            for (auto raw : samples) {
                auto direct = cast_bits(raw, sw, ss, tw);
                auto via_middle = cast_bits(cast_bits(raw, sw, ss, mw), mw, ms, tw);
                if (direct != via_middle) {
                    sound = false;
                    LUISA_WARNING(
                        "unsound int cast reduction: si={} mi={} ti={} raw={:#x} direct={:#x} via={:#x}",
                        entry.si, entry.mi, entry.ti, raw, direct, via_middle);
                    break;
                }
            }
        }
        expect(sound) << "every reduced integer cast chain must preserve bit-exact semantics";
        expect(reduced > 0u);
        expect(rejected > 0u);
    };

    "cast_metadata_preserved"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<float>());
        auto *body = k->create_body_block();
        auto *f = k->create_value_argument(Type::of<float>());
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *cast = b.static_cast_(Type::of<float>(), f);
        cast->add_comment("keep me");
        b.return_(cast);
        auto info = inst_combine_pass_run_on_function(k, {});
        expect(verify_module(m));
        expect(!info.changed()) << "annotated identity cast must be retained";
        expect(cast->is_linked());
        expect(cast->find_metadata<CommentMD>() != nullptr);
    };

    "aggressive_narrowing_i64_to_i32_and_target_gates"_test = [] {
        auto run_narrow = [](int wide_bits, int narrow_bits, bool allow16, bool allow8, bool all_uses_trunc, size_t &narrow_ops) {
            Module m;
            const Type *wide = wide_bits == 64 ? Type::of<uint64_t>() :
                               wide_bits == 32 ? Type::of<uint32_t>() : Type::of<uint16_t>();
            const Type *narrow = narrow_bits == 32 ? Type::of<uint32_t>() :
                                 narrow_bits == 16 ? Type::of<uint16_t>() : Type::of<uint8_t>();
            auto *k = m.create_callable(narrow);
            auto *body = k->create_body_block();
            auto *a = k->create_value_argument(narrow);
            auto *b_arg = k->create_value_argument(narrow);
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *wa = b.static_cast_(wide, a);
            auto *wb = b.static_cast_(wide, b_arg);
            auto *wide_add = b.call(wide, ArithmeticOp::BINARY_ADD, {wa, wb});
            auto *trunc = b.static_cast_(narrow, wide_add);
            if (all_uses_trunc) {
                b.return_(trunc);
            } else {
                auto *ret_wide = b.call(wide, ArithmeticOp::BINARY_ADD, {wide_add, wa});
                auto *ret_cast = b.static_cast_(narrow, ret_wide);
                b.return_(ret_cast);
            }
            auto opts = InstCombineOptions{
                .aggressive_narrowing = true,
                .allow_narrow_16bit_int = allow16,
                .allow_narrow_8bit_int = allow8};
            auto info = inst_combine_pass_run_on_function(k, opts);
            expect(verify_module(m));
            narrow_ops = 0u;
            if (auto *def = k->definition()) {
                def->traverse_instructions([&](Instruction *inst) noexcept {
                    if (inst->isa<ArithmeticInst>() &&
                        static_cast<ArithmeticInst *>(inst)->op() == ArithmeticOp::BINARY_ADD &&
                        inst->type() == narrow) {
                        ++narrow_ops;
                    }
                });
            }
            return info;
        };
        size_t narrow_ops = 0u;
        auto i64_i32 = run_narrow(64, 32, false, false, true, narrow_ops);
        expect(i64_i32.narrowed_inst_count == 1u);
        expect(narrow_ops == 1u);

        // i32 -> i16 requires explicit opt-in.
        auto i32_i16_disabled = run_narrow(32, 16, false, false, true, narrow_ops);
        expect(i32_i16_disabled.narrowed_inst_count == 0u);
        expect(narrow_ops == 0u);
        auto i32_i16_enabled = run_narrow(32, 16, true, false, true, narrow_ops);
        expect(i32_i16_enabled.narrowed_inst_count == 1u);
        expect(narrow_ops == 1u);

        // i32 -> i8 requires explicit opt-in.
        auto i32_i8_disabled = run_narrow(32, 8, true, false, true, narrow_ops);
        expect(i32_i8_disabled.narrowed_inst_count == 0u);
        auto i32_i8_enabled = run_narrow(32, 8, true, true, true, narrow_ops);
        expect(i32_i8_enabled.narrowed_inst_count == 1u);

        // Non-truncating use blocks narrowing.
        auto mixed_use = run_narrow(64, 32, false, false, false, narrow_ops);
        expect(mixed_use.narrowed_inst_count == 0u);
    };
}

void reg_inst_combine_bitfield_and_rotate() {
    "shift_chains_and_masks"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        auto *u = k->create_value_argument(Type::of<uint32_t>());
        auto *s = k->create_value_argument(Type::of<int32_t>());
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *shl1 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_LEFT, {u, make_u32(m, 3u)});
        auto *shl2 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_LEFT, {shl1, make_u32(m, 4u)});
        auto *shr1 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT, {u, make_u32(m, 3u)});
        auto *shr2 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT, {shr1, make_u32(m, 4u)});
        auto *lshl = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_LEFT, {u, make_u32(m, 5u)});
        auto *lshr = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT, {lshl, make_u32(m, 5u)});
        auto *s_inner = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT, {s, make_i32(m, 20)});
        auto *s_outer = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT, {s_inner, make_i32(m, 20)});
        auto *ret = b.return_(shl2);
        static_cast<void>(shr2);
        static_cast<void>(lshr);
        static_cast<void>(s_outer);
        auto info = inst_combine_pass_run_on_function(k, {});
        expect(verify_module(m));
        expect(info.bitfield_rotate_folded_count >= 3u);
        expect(shl2->operand(0) == u);
        expect(shr2->operand(0) == u);
        // unsigned (x << 5) >> 5 -> x & 0x07FFFFFF
        expect(lshr->op() == ArithmeticOp::BINARY_BIT_AND);
        expect(lshr->operand(0) == u);
        auto *mask = static_cast<Constant *>(lshr->operand(1));
        expect(mask->as<uint32_t>() == 0x07FFFFFFu);
        // signed (x >> 20) >> 20 -> x >> 31
        expect(s_outer->op() == ArithmeticOp::BINARY_SHIFT_RIGHT);
        expect(s_outer->operand(0) == s);
        expect(static_cast<Constant *>(s_outer->operand(1))->as<int32_t>() == 31);
        static_cast<void>(ret);
    };

    "shift_mask_folding_and_redundant_masks"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        auto *u = k->create_value_argument(Type::of<uint32_t>());
        XIRBuilder b;
        b.set_insertion_point(body);
        // ((x & 0xFF) >> 4) & 0x3 -> (x >> 4) & 0x3
        auto *inner_and = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND, {u, make_u32(m, 0xFFu)});
        auto *shift = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT, {inner_and, make_u32(m, 4u)});
        auto *outer_and = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND, {shift, make_u32(m, 0x3u)});
        // (x >> 16) & 0xFFFF -> x >> 16
        auto *rshift = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT, {u, make_u32(m, 16u)});
        auto *redundant = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND, {rshift, make_u32(m, 0xFFFFu)});
        // (x << 8) & 0xFFFFFF00 -> x << 8
        auto *lshift = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_LEFT, {u, make_u32(m, 8u)});
        auto *redundant_l = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND, {lshift, make_u32(m, 0xFFFFFF00u)});
        auto *combine = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {outer_and, redundant});
        auto *combine2 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {combine, redundant_l});
        b.return_(combine2);
        auto info = inst_combine_pass_run_on_function(k, {});
        expect(verify_module(m));
        expect(info.bitfield_rotate_folded_count >= 2u);
        expect(outer_and->op() == ArithmeticOp::BINARY_BIT_AND);
        expect(outer_and->operand(0) == shift);
        expect(shift->operand(0) == u);
        expect(static_cast<Constant *>(outer_and->operand(1))->as<uint32_t>() == 0x3u);
        // redundant masks collapse to their shl/shr values (or folded further into add)
        expect(!redundant->is_linked() || redundant->use_list().empty());
        expect(!redundant_l->is_linked() || redundant_l->use_list().empty());
    };

    "rotate_recognition_constant_and_masked"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        auto *x = k->create_value_argument(Type::of<uint32_t>());
        auto *r = k->create_value_argument(Type::of<uint32_t>());
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *shl = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_LEFT, {x, make_u32(m, 5u)});
        auto *shr = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT, {x, make_u32(m, 27u)});
        auto *rotl = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_OR, {shl, shr});
        auto *rshl = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT, {x, make_u32(m, 5u)});
        auto *rshr = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_LEFT, {x, make_u32(m, 27u)});
        auto *rotr = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_OR, {rshl, rshr});
        // dynamic masked rotate: (x << (r & 31)) | (x >> ((-r) & 31))
        auto *mask1 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND, {r, make_u32(m, 31u)});
        auto *neg_r = b.call(Type::of<uint32_t>(), ArithmeticOp::UNARY_MINUS, {r});
        auto *mask2 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND, {neg_r, make_u32(m, 31u)});
        auto *dshl = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_LEFT, {x, mask1});
        auto *dshr = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT, {x, mask2});
        auto *drot = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_OR, {dshl, dshr});
        auto *sum = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {rotl, rotr});
        auto *result = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {sum, drot});
        b.return_(result);
        auto info = inst_combine_pass_run_on_function(k, {});
        expect(verify_module(m));
        expect(info.bitfield_rotate_folded_count >= 3u);
        expect(count_arith(k, ArithmeticOp::BINARY_ROTATE_LEFT) == 2u);
        expect(count_arith(k, ArithmeticOp::BINARY_ROTATE_RIGHT) == 1u);
        expect(count_arith(k, ArithmeticOp::BINARY_BIT_OR) == 0u);
        bool found_dynamic_rotate = false;
        bool all_rotates_use_x = true;
        if (auto *def = k->definition()) {
            def->traverse_instructions([&](Instruction *inst) noexcept {
                if (inst->isa<ArithmeticInst>()) {
                    auto *arith = static_cast<ArithmeticInst *>(inst);
                    if (arith->op() == ArithmeticOp::BINARY_ROTATE_LEFT ||
                        arith->op() == ArithmeticOp::BINARY_ROTATE_RIGHT) {
                        if (arith->operand(0) != x) { all_rotates_use_x = false; }
                        if (arith->op() == ArithmeticOp::BINARY_ROTATE_LEFT &&
                            arith->operand(1) == mask1) {
                            found_dynamic_rotate = true;
                        }
                    }
                }
            });
        }
        expect(found_dynamic_rotate);
        expect(all_rotates_use_x);
    };

    "bitcount_and_not_identities"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        auto *u = k->create_value_argument(Type::of<uint32_t>());
        auto *zero = make_u32(m, 0u);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *pop0 = b.call(Type::of<uint32_t>(), ArithmeticOp::POPCOUNT, {zero});
        auto *rev1 = b.call(Type::of<uint32_t>(), ArithmeticOp::REVERSE, {u});
        auto *rev2 = b.call(Type::of<uint32_t>(), ArithmeticOp::REVERSE, {rev1});
        auto *not1 = b.call(Type::of<uint32_t>(), ArithmeticOp::UNARY_BIT_NOT, {u});
        auto *not2 = b.call(Type::of<uint32_t>(), ArithmeticOp::UNARY_BIT_NOT, {not1});
        auto *xor_self = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_XOR, {u, u});
        auto *result = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {rev2, not2});
        auto *result2 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {result, pop0});
        auto *result3 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {result2, xor_self});
        b.return_(result3);
        auto info = inst_combine_pass_run_on_function(k, {});
        expect(verify_module(m));
        expect(info.bitfield_rotate_folded_count >= 1u);
        expect(!rev2->is_linked());
        expect(!not2->is_linked());
        expect(!xor_self->is_linked());
        expect(!pop0->is_linked() || pop0->use_list().empty());
    };
}

void reg_inst_combine_vector_aggregate_matrix_gep() {
    "vector_aggregate_extract_insert_shuffle"_test = [] {
        Module m;
        auto vec_type = Type::vector(Type::of<int32_t>(), 4u);
        auto *k = m.create_callable(vec_type);
        auto *body = k->create_body_block();
        auto *a = k->create_value_argument(Type::of<int32_t>());
        auto *b_val = k->create_value_argument(Type::of<int32_t>());
        auto *c = k->create_value_argument(Type::of<int32_t>());
        auto *d = k->create_value_argument(Type::of<int32_t>());
        auto *v = k->create_value_argument(vec_type);
        auto *idx0 = make_u32(m, 0u);
        auto *idx1 = make_u32(m, 1u);
        auto *idx2 = make_u32(m, 2u);
        auto *idx3 = make_u32(m, 3u);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *agg = b.call(vec_type, ArithmeticOp::AGGREGATE, {a, b_val, c, d});
        auto *ext = b.call(Type::of<int32_t>(), ArithmeticOp::EXTRACT, {agg, idx1});
        auto *ins = b.call(vec_type, ArithmeticOp::INSERT, {agg, a, idx1});
        auto *ext_ins_same = b.call(Type::of<int32_t>(), ArithmeticOp::EXTRACT, {ins, idx1});
        auto *ext_ins_diff = b.call(Type::of<int32_t>(), ArithmeticOp::EXTRACT, {ins, idx2});
        auto *ins2 = b.call(vec_type, ArithmeticOp::INSERT, {ins, b_val, idx1});
        auto *nested1 = b.call(vec_type, ArithmeticOp::INSERT, {v, a, idx1});
        auto *nested2 = b.call(vec_type, ArithmeticOp::INSERT, {nested1, b_val, idx1});
        auto *nested_use = b.call(vec_type, ArithmeticOp::BINARY_ADD, {ins2, nested2});
        // aggregate(extract(v,0..3)) -> v
        auto *e0 = b.call(Type::of<int32_t>(), ArithmeticOp::EXTRACT, {v, idx0});
        auto *e1 = b.call(Type::of<int32_t>(), ArithmeticOp::EXTRACT, {v, idx1});
        auto *e2 = b.call(Type::of<int32_t>(), ArithmeticOp::EXTRACT, {v, idx2});
        auto *e3 = b.call(Type::of<int32_t>(), ArithmeticOp::EXTRACT, {v, idx3});
        auto *reconstructed = b.call(vec_type, ArithmeticOp::AGGREGATE, {e0, e1, e2, e3});
        // shuffle identity and composition and extract(shuffle)
        auto *shuf_id = b.call(vec_type, ArithmeticOp::SHUFFLE, {v, idx0, idx1, idx2, idx3});
        auto *shuf1 = b.call(vec_type, ArithmeticOp::SHUFFLE, {v, idx3, idx2, idx1, idx0});
        auto *shuf2 = b.call(vec_type, ArithmeticOp::SHUFFLE, {shuf1, idx0, idx1, idx2, idx3});
        auto *ext_shuf = b.call(Type::of<int32_t>(), ArithmeticOp::EXTRACT, {shuf1, idx0});
        // splat aggregate(s, s, s, s) extract -> s
        auto *splat = b.call(vec_type, ArithmeticOp::AGGREGATE, {a, a, a, a});
        auto *splat_ext = b.call(Type::of<int32_t>(), ArithmeticOp::EXTRACT, {splat, idx2});
        auto *sum1 = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {ext, ext_ins_same});
        auto *sum2 = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {ext_ins_diff, splat_ext});
        auto *sum3 = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {sum1, sum2});
        auto *sum4 = b.call(vec_type, ArithmeticOp::BINARY_ADD, {nested_use, reconstructed});
        auto *sum5 = b.call(vec_type, ArithmeticOp::BINARY_ADD, {shuf_id, shuf2});
        auto *sum6 = b.call(vec_type, ArithmeticOp::INSERT, {sum5, ext_shuf, idx0});
        auto *final = b.call(vec_type, ArithmeticOp::BINARY_ADD, {sum4, sum6});
        static_cast<void>(final);
        b.return_(final);
        auto info = inst_combine_pass_run_on_function(k, {});
        expect(verify_module(m));
        expect(info.vector_agg_folded_count >= 6u);
        expect(!ext->is_linked());
        expect(!ext_ins_same->is_linked());
        expect(!ext_ins_diff->is_linked());
        expect(!splat_ext->is_linked());
        expect(!reconstructed->is_linked());
        expect(!shuf_id->is_linked());
        expect(ext_shuf->is_linked());
        expect(ext_shuf->operand(0) == v);
        expect(static_cast<Constant *>(ext_shuf->operand(1))->as<uint32_t>() == 3u);
        expect(nested2->is_linked()) << "nested insert overwrite must remain a single insert";
        expect(nested2->operand(0) == v) << "insert(insert(v, ..., idx1), ..., idx1) overwrites inner";
    };

    "extract_single_use_binop_scalarization"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<float>());
        auto *body = k->create_body_block();
        auto vec_type = Type::vector(Type::of<float>(), 4u);
        auto *a = k->create_value_argument(vec_type);
        auto *b_arg = k->create_value_argument(vec_type);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *idx1 = make_u32(m, 1u);
        auto *add = b.call(vec_type, ArithmeticOp::BINARY_ADD, {a, b_arg});
        auto *ext = b.call(Type::of<float>(), ArithmeticOp::EXTRACT, {add, idx1});
        auto *ret = b.return_(ext);
        auto info = inst_combine_pass_run_on_function(k, {.fold_vector_and_aggregate = true});
        expect(verify_module(m));
        expect(info.vector_agg_folded_count >= 1u);
        expect(count_arith(k, ArithmeticOp::BINARY_ADD) == 1u);
        auto *ret_val = ret->return_value();
        expect(ret_val->isa<ArithmeticInst>());
        auto *scalar = static_cast<ArithmeticInst *>(ret_val);
        expect(scalar->op() == ArithmeticOp::BINARY_ADD);
        expect(scalar->type() == Type::of<float>());
    };

    "matrix_folds_and_strict_identity_guard"_test = [] {
        auto run_identity = [](bool fast) {
            Module m;
            auto *k = m.create_callable(Type::matrix(4));
            auto *body = k->create_body_block();
            auto *mat = k->create_value_argument(Type::matrix(4));
            float data[16] = {};
            for (int c = 0; c < 4; ++c) { data[c * 4 + c] = 1.0f; }
            auto *identity = m.create_constant(Type::matrix(4), data);
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *mul = b.call(Type::matrix(4), ArithmeticOp::MATRIX_LINALG_MUL, {mat, identity});
            b.return_(mul);
            auto info = inst_combine_pass_run_on_function(
                k, {.enable_fast_math = fast});
            expect(verify_module(m));
            return std::tuple{info.changed(),
                              count_arith(k, ArithmeticOp::MATRIX_LINALG_MUL),
                              count_arith(k, ArithmeticOp::MATRIX_TRANSPOSE)};
        };
        auto strict_id = run_identity(false);
        expect(!std::get<0>(strict_id));
        expect(std::get<1>(strict_id) == 1u);
        auto fast_id = run_identity(true);
        expect(std::get<0>(fast_id));
        expect(std::get<1>(fast_id) == 0u);

        Module m;
        auto *k = m.create_callable(Type::matrix(4));
        auto *body = k->create_body_block();
        auto *mat = k->create_value_argument(Type::matrix(4));
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *t1 = b.call(Type::matrix(4), ArithmeticOp::MATRIX_TRANSPOSE, {mat});
        auto *t2 = b.call(Type::matrix(4), ArithmeticOp::MATRIX_TRANSPOSE, {t1});
        auto *neg1 = b.call(Type::matrix(4), ArithmeticOp::MATRIX_COMP_NEG, {mat});
        auto *neg2 = b.call(Type::matrix(4), ArithmeticOp::MATRIX_COMP_NEG, {neg1});
        // extract(transpose(mat), col=1, row=2) -> extract(mat, row=2, col=1)
        auto *tr = b.call(Type::matrix(4), ArithmeticOp::MATRIX_TRANSPOSE, {mat});
        auto *col = make_u32(m, 1u);
        auto *row = make_u32(m, 2u);
        auto *ext = b.call(Type::of<float>(), ArithmeticOp::EXTRACT, {tr, col, row});
        auto *ret = b.return_(t2);
        static_cast<void>(neg2);
        static_cast<void>(ext);
        auto info = inst_combine_pass_run_on_function(k, {});
        expect(verify_module(m));
        expect(info.vector_agg_folded_count >= 3u);
        expect(ret->return_value() == mat);
        expect(!neg2->is_linked());
        expect(ext->operand(0) == mat);
        expect(ext->operand(1) == row);
        expect(ext->operand(2) == col);
    };

    "gep_flatten_and_zero_index_cleanup"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *body = k->create_body_block();
        auto inner_array = Type::array(Type::of<int32_t>(), 2u);
        auto outer_array = Type::array(inner_array, 2u);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *base = b.alloca_local(outer_array);
        auto *zero = make_u32(m, 0u);
        auto *one = make_u32(m, 1u);
        auto *inner_gep = b.gep(inner_array, base, {zero});
        auto *outer_gep = b.gep(Type::of<int32_t>(), inner_gep, {one});
        // zero-add GEP index
        auto *flat_array = Type::array(Type::of<int32_t>(), 4u);
        auto *base2 = b.alloca_local(flat_array);
        auto *idx = k->create_value_argument(Type::of<int32_t>());
        auto *zero_i = make_i32(m, 0);
        auto *zero_add = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {idx, zero_i});
        zero_add->add_comment("preserve index annotation");
        auto *gep2 = b.gep(Type::of<int32_t>(), base2, {zero_add});
        auto *ret = b.return_void();
        static_cast<void>(ret);
        auto info = inst_combine_pass_run_on_function(k, {});
        expect(verify_module(m));
        expect(info.gep_folded_count >= 2u);
        expect(outer_gep->index_count() == 2u);
        expect(outer_gep->base() == base);
        expect(outer_gep->index(0) == zero);
        expect(outer_gep->index(1) == one);
        expect(gep2->index(0) == idx);
        expect(zero_add->is_linked());
        expect(zero_add->find_metadata<CommentMD>() != nullptr);
    };
}

void reg_inst_combine_control_metadata_and_cost_model() {
    "metadata_transfer_on_new_inst_and_skip_on_shared"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<float>());
        auto *body = k->create_body_block();
        auto *a = k->create_value_argument(Type::of<float>());
        auto *b_arg = k->create_value_argument(Type::of<float>());
        auto *c = k->create_value_argument(Type::of<float>());
        auto *zero = make_i32(m, 0);
        auto *i = k->create_value_argument(Type::of<int32_t>());
        XIRBuilder b;
        b.set_insertion_point(body);
        // Annotated mul+add should become FMA carrying the annotation.
        auto *mul = b.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {a, b_arg});
        auto *add = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {mul, c});
        add->set_location("inst_combine_metadata.cpp", 7);
        // Annotated integer add with zero must be retained.
        auto *annotated_add = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {i, zero});
        annotated_add->add_comment("keep annotated add");
        auto *final = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {add, a});
        auto *ret = b.return_(final);
        static_cast<void>(ret);
        auto info = inst_combine_pass_run_on_function(
            k, {.enable_fast_math = true, .contract_fma = true});
        expect(verify_module(m));
        expect(info.fma_contracted_count == 1u);
        expect(annotated_add->is_linked());
        expect(annotated_add->find_metadata<CommentMD>() != nullptr);
        // The FMA replacing `add` must carry the LocationMD.
        bool found_annotated_fma = false;
        if (auto *def = k->definition()) {
            def->traverse_instructions([&](Instruction *inst) noexcept {
                if (inst->isa<ArithmeticInst>() &&
                    static_cast<ArithmeticInst *>(inst)->op() == ArithmeticOp::FMA &&
                    inst->find_metadata<LocationMD>() != nullptr) {
                    found_annotated_fma = true;
                }
            });
        }
        expect(found_annotated_fma);
        static_cast<void>(b_arg);
    };

    "structured_and_plain_cfg_preserve_verifier_invariants"_test = [] {
        // Structured CFG with a loop.
        Module ms;
        auto *ks = ms.create_kernel();
        auto *outer_body = ks->create_body_block();
        auto *x = ks->create_value_argument(Type::of<int32_t>());
        auto *zero = make_i32(ms, 0);
        XIRBuilder b;
        b.set_insertion_point(outer_body);
        auto *loop = b.loop();
        auto *prepare = loop->create_prepare_block();
        auto *loop_body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *merge = loop->create_merge_block();
        auto *true_const = make_bool(ms, true);
        b.set_insertion_point(prepare);
        b.cond_br(true_const, loop_body, merge);
        b.set_insertion_point(loop_body);
        auto *identity = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {x, zero});
        auto *unused = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_MUL, {identity, zero});
        static_cast<void>(unused);
        b.br(update);
        b.set_insertion_point(update);
        b.cond_br(true_const, prepare, merge);
        b.set_insertion_point(merge);
        b.return_void();
        auto info_s = inst_combine_pass_run_on_function(ks, {});
        expect(verify_module(ms));
        expect(info_s.changed());
        expect(!identity->is_linked());

        // Plain CFG with diamond and PHI.
        Module mp;
        auto *kp = mp.create_callable(Type::of<int32_t>());
        auto *entry = kp->create_body_block();
        auto *cond = kp->create_value_argument(Type::of<bool>());
        auto *a = kp->create_value_argument(Type::of<int32_t>());
        auto *z = make_i32(mp, 0);
        auto *true_block = kp->create_basic_block();
        auto *false_block = kp->create_basic_block();
        auto *merge_block = kp->create_basic_block();
        b.set_insertion_point(entry);
        b.cond_br(cond, true_block, false_block);
        b.set_insertion_point(true_block);
        auto *t_val = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {a, z});
        b.br(merge_block);
        b.set_insertion_point(false_block);
        auto *f_val = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_SUB, {a, a});
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        auto *phi = b.phi(Type::of<int32_t>());
        phi->add_incoming(t_val, true_block);
        phi->add_incoming(f_val, false_block);
        b.return_(phi);
        auto info_p = inst_combine_pass_run_on_function(kp, {});
        expect(verify_module(mp));
        expect(info_p.changed());
        expect(phi->is_linked());
        expect(phi->incoming(0).value == a);
    };

    "idempotence_and_worklist_cap_termination"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        auto *x = k->create_value_argument(Type::of<uint32_t>());
        auto *f = k->create_value_argument(Type::of<float>());
        auto *u16 = k->create_value_argument(Type::of<uint16_t>());
        XIRBuilder b;
        b.set_insertion_point(body);
        // Several canonicalizable/foldable instructions in one module.
        auto *add1 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {x, make_u32(m, 1u)});
        auto *add2 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {add1, make_u32(m, 2u)});
        auto *mul = b.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {f, f});
        auto *fma_like = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {mul, f});
        auto *div = b.call(Type::of<float>(), ArithmeticOp::BINARY_DIV, {fma_like, make_f32(m, 3.0f)});
        auto *rev1 = b.call(Type::of<uint32_t>(), ArithmeticOp::REVERSE, {add2});
        auto *rev2 = b.call(Type::of<uint32_t>(), ArithmeticOp::REVERSE, {rev1});
        auto *ret = b.return_(rev2);
        static_cast<void>(div);
        static_cast<void>(ret);
        InstCombineOptions opts{
            .enable_fast_math = true,
            .contract_fma = true,
            .aggressive_narrowing = true};
        auto first = inst_combine_pass_run_on_function(k, opts);
        expect(verify_module(m));
        expect(first.changed());
        auto second = inst_combine_pass_run_on_function(k, opts);
        expect(verify_module(m));
        expect(!second.changed()) << "inst_combine must be idempotent";

        // Bounded worklist terminates cleanly on truncation.
        Module m2;
        auto *k2 = m2.create_callable(Type::of<uint32_t>());
        auto *body2 = k2->create_body_block();
        auto *x2 = k2->create_value_argument(Type::of<uint32_t>());
        XIRBuilder b2;
        b2.set_insertion_point(body2);
        auto *current = b2.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {x2, make_u32(m2, 1u)});
        for (uint32_t i = 0u; i < 16u; ++i) {
            current = b2.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {current, make_u32(m2, 1u)});
        }
        b2.return_(current);
        InstCombineOptions capped = opts;
        capped.max_worklist_steps = 2u;
        auto info = inst_combine_pass_run_on_function(k2, capped);
        expect(verify_module(m2));
        expect(info.changed());
        InstCombineOptions zero_steps = opts;
        zero_steps.max_worklist_steps = 0u;
        auto zero_info = inst_combine_pass_run_on_function(k2, zero_steps);
        expect(!zero_info.changed());
    };

    "null_totality_and_report_schema"_test = [] {
        expect(!inst_combine_pass_run_on_function(nullptr).changed());
        PassReport report;
        auto info = inst_combine_pass_run_on_module(nullptr, {}, &report);
        expect(!info.changed());
        expect(report.entries().size() == 9u);
        for (auto &&entry : report.entries()) {
            expect(entry.value == 0u);
        }
    };

    "populated_report_entries"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<float>());
        auto *body = k->create_body_block();
        auto *a = k->create_value_argument(Type::of<float>());
        auto *b_arg = k->create_value_argument(Type::of<float>());
        auto *c = k->create_value_argument(Type::of<float>());
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *mul = b.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {a, b_arg});
        auto *add = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {mul, c});
        auto *f64 = b.static_cast_(Type::of<double>(), c);
        auto *cast_back = b.static_cast_(Type::of<float>(), f64);
        auto *sum = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {add, cast_back});
        b.return_(sum);
        PassReport report;
        auto info = inst_combine_pass_run_on_module(
            &m, {.enable_fast_math = true, .contract_fma = true}, &report);
        expect(verify_module(m));
        expect(info.fma_contracted_count == 1u);
        expect(info.cast_eliminated_count >= 1u);
        expect(report.entries().size() == 9u);
        bool has_fma = false;
        bool has_cast = false;
        bool has_combined = false;
        for (auto &&entry : report.entries()) {
            has_fma |= entry.key == "fma_contracted" && entry.value == 1u;
            has_cast |= entry.key == "cast_eliminated" && entry.value >= 1u;
            has_combined |= entry.key == "combined_inst" && entry.value >= 2u;
        }
        expect(has_fma);
        expect(has_cast);
        expect(has_combined);
    };

    "cost_model_defect_counters_drop"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<float>());
        auto *body = k->create_body_block();
        auto *x = k->create_value_argument(Type::of<float>());
        auto *a = k->create_value_argument(Type::of<float>());
        auto *b_arg = k->create_value_argument(Type::of<float>());
        auto *u = k->create_value_argument(Type::of<uint32_t>());
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *mul = b.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {a, b_arg});
        auto *fma_add = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {mul, x});
        auto *f64 = b.static_cast_(Type::of<double>(), x);
        auto *f32_back = b.static_cast_(Type::of<float>(), f64);
        auto *div = b.call(Type::of<float>(), ArithmeticOp::BINARY_DIV, {f32_back, make_f32(m, 3.0f)});
        auto *int_div = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_DIV, {u, make_u32(m, 8u)});
        auto *shl = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_LEFT, {u, make_u32(m, 4u)});
        auto *shr = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT, {shl, make_u32(m, 4u)});
        auto *half_const = make_u32(m, 0x80000000u); // -half in two's complement
        auto *xor_const = make_u32(m, 0x80000000u);
        auto *and_mask = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND, {u, make_u32(m, 0xFFu)});
        auto *shifted = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT, {and_mask, make_u32(m, 4u)});
        auto *xored = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_XOR, {shifted, xor_const});
        auto *signed_decode = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SUB, {xored, half_const});
        auto *const_add = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {make_u32(m, 1u), make_u32(m, 2u)});
        auto *combine = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {fma_add, div});
        auto *combine_int = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {int_div, shr});
        auto *combine_int2 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {combine_int, signed_decode});
        auto *combine_int3 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {combine_int2, const_add});
        auto *ret = b.return_(combine);
        static_cast<void>(combine_int3);
        static_cast<void>(ret);

        auto before = analyze_xir_module_cost(&m, {.enable_fast_math = true});
        expect(before.uncontracted_fma_candidates > 0u);
        expect(before.redundant_cast_roundtrips > 0u);
        expect(before.fp_div_by_constant > 0u);
        expect(before.int_div_mod_by_constant > 0u);
        expect(before.unfolded_bitfield_decodes > 0u);
        expect(before.constant_foldable_ops > 0u);

        static_cast<void>(const_fold_pass_run_on_module(&m));
        auto info = inst_combine_pass_run_on_module(
            &m, {.enable_fast_math = true, .contract_fma = true});
        expect(verify_module(m));
        expect(info.changed());
        auto after = analyze_xir_module_cost(&m, {.enable_fast_math = true});
        expect(after.uncontracted_fma_candidates == 0u);
        expect(after.redundant_cast_roundtrips == 0u);
        expect(after.fp_div_by_constant == 0u);
        expect(after.int_div_mod_by_constant == 0u);
        expect(after.unfolded_bitfield_decodes == 0u);
        expect(after.constant_foldable_ops == 0u);
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    reg_inst_combine_strict_vs_fast_math();
    reg_inst_combine_casts_and_narrowing();
    reg_inst_combine_bitfield_and_rotate();
    reg_inst_combine_vector_aggregate_matrix_gep();
    reg_inst_combine_control_metadata_and_cost_model();
    return 0;
}
