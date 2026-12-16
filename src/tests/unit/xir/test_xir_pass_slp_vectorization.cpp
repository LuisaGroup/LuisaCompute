#include "ut/ut.hpp"

#include <luisa/xir/builder.h>
#include <luisa/xir/module.h>
#include <luisa/xir/verifier.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/passes/slp_vectorization.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;

namespace {

[[nodiscard]] Value *gep_array_element(XIRBuilder &b, Module &m, Value *array_alloca,
                                       int32_t index, const Type *elem_type) noexcept {
    auto *c = m.create_constant(Type::of<int>(), &index);
    return b.gep(elem_type, array_alloca, {c});
}

[[nodiscard]] Value *gep_array_element_u8(XIRBuilder &b, Module &m, Value *array_alloca,
                                          uint8_t index, const Type *elem_type) noexcept {
    auto *c = m.create_constant(Type::of<uint8_t>(), &index);
    return b.gep(elem_type, array_alloca, {c});
}

[[nodiscard]] Constant *float_const(Module &m, float v) noexcept {
    return m.create_constant(Type::of<float>(), &v);
}

[[nodiscard]] Constant *int_const(Module &m, int32_t v) noexcept {
    return m.create_constant(Type::of<int32_t>(), &v);
}

[[nodiscard]] bool is_lane_extract(Value *value, Value *vector, uint32_t lane) noexcept {
    if (value == nullptr || !value->isa<ArithmeticInst>()) { return false; }
    auto *extract = static_cast<ArithmeticInst *>(value);
    if (extract->op() != ArithmeticOp::EXTRACT ||
        extract->operand_count() != 2u || extract->operand(0) != vector) {
        return false;
    }
    auto *index = extract->operand(1);
    return index->isa<Constant>() && index->type()->is_uint32() &&
           static_cast<Constant *>(index)->as<uint32_t>() == lane;
}

[[nodiscard]] bool verify(Module &module) noexcept {
    return xir_verify_module(&module).succeeded();
}

[[nodiscard]] Constant *u32_const(Module &m, uint32_t v) noexcept {
    return m.create_constant(Type::of<uint32_t>(), &v);
}

[[nodiscard]] ArithmeticInst *find_arith(FunctionDefinition *def,
                                         ArithmeticOp op,
                                         const Type *type) noexcept {
    ArithmeticInst *found = nullptr;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->isa<ArithmeticInst>()) {
            auto *arith = static_cast<ArithmeticInst *>(inst);
            if (arith->op() == op && (type == nullptr || arith->type() == type)) {
                found = arith;
            }
        }
    });
    return found;
}

[[nodiscard]] size_t count_arith(FunctionDefinition *def,
                                 ArithmeticOp op,
                                 const Type *type = nullptr) noexcept {
    size_t count = 0u;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->isa<ArithmeticInst>()) {
            auto *arith = static_cast<ArithmeticInst *>(inst);
            if (arith->op() == op &&
                (type == nullptr || arith->type() == type)) {
                count++;
            }
        }
    });
    return count;
}

[[nodiscard]] ExternalFunction *make_sink(
    Module &m, luisa::span<const Type *const> arg_types) noexcept {
    auto *sink = m.create_external_function(Type::of<void>());
    for (auto *type : arg_types) {
        static_cast<void>(sink->create_value_argument(type));
    }
    return sink;
}

}// namespace

void reg_slp_vectorization() {

    "slp_vectorization_vectorizes_arithmetic_and_preserves_scalar_memory"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);

        auto *arr = b.alloca_local(Type::array(Type::of<float>(), 4));
        auto *x = b.alloca_local(Type::of<float>());
        b.store(x, m.create_constant_zero(Type::of<float>()));
        auto *xv = b.load(Type::of<float>(), x);
        auto *c0 = float_const(m, 1.0f);
        auto *c1 = float_const(m, 2.0f);
        auto *c2 = float_const(m, 3.0f);
        auto *c3 = float_const(m, 4.0f);
        auto *v0 = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {xv, c0});
        auto *v1 = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {xv, c1});
        auto *v2 = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {xv, c2});
        auto *v3 = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {xv, c3});
        v0->set_name("lane0");
        v1->set_name("lane1");
        v2->set_name("lane2");
        v3->set_name("lane3");
        auto *p0 = gep_array_element(b, m, arr, 0, Type::of<float>());
        auto *p1 = gep_array_element(b, m, arr, 1, Type::of<float>());
        auto *p2 = gep_array_element(b, m, arr, 2, Type::of<float>());
        auto *p3 = gep_array_element(b, m, arr, 3, Type::of<float>());
        auto *s0 = b.store(p0, v0);
        auto *s1 = b.store(p1, v1);
        auto *s2 = b.store(p2, v2);
        auto *s3 = b.store(p3, v3);
        b.return_void();

        expect(verify(m));
        auto info = slp_vectorization_pass_run_on_function(k);
        expect(info.vectorized_tree_count == 1u);
        expect(info.vectorized_inst_count == 4u);
        expect(info.rejected_candidate_count == 0u);
        expect(verify(m));

        ArithmeticInst *vector_add = nullptr;
        size_t scalar_add_count = 0u;
        size_t vector_store_count = 0u;
        size_t vector_gep_count = 0u;
        k->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->isa<ArithmeticInst>()) {
                auto *arithmetic = static_cast<ArithmeticInst *>(inst);
                if (arithmetic->op() == ArithmeticOp::BINARY_ADD &&
                    arithmetic->type() == Type::of<float>()) {
                    scalar_add_count++;
                }
                if (arithmetic->op() == ArithmeticOp::BINARY_ADD &&
                    arithmetic->type() == Type::of<float4>()) {
                    vector_add = arithmetic;
                }
            } else if (inst->isa<StoreInst>() &&
                       static_cast<StoreInst *>(inst)->value()->type() == Type::of<float4>()) {
                vector_store_count++;
            } else if (inst->isa<GEPInst>() && inst->type() == Type::of<float4>()) {
                vector_gep_count++;
            }
        });
        expect(vector_add != nullptr);
        expect(scalar_add_count == 0u);
        expect(vector_store_count == 0u);
        expect(vector_gep_count == 0u);
        expect(vector_add->operand_count() == 2u);
        expect(vector_add->operand(0)->isa<ArithmeticInst>());
        expect(vector_add->operand(1)->isa<ArithmeticInst>());
        auto *lhs = static_cast<ArithmeticInst *>(vector_add->operand(0));
        auto *rhs = static_cast<ArithmeticInst *>(vector_add->operand(1));
        expect(lhs->op() == ArithmeticOp::AGGREGATE);
        expect(rhs->op() == ArithmeticOp::AGGREGATE);
        expect(lhs->type() == Type::of<float4>());
        expect(rhs->type() == Type::of<float4>());
        expect(lhs->operand_count() == 4u);
        expect(rhs->operand_count() == 4u);
        expect(lhs->operand(0) == xv);
        expect(lhs->operand(1) == xv);
        expect(lhs->operand(2) == xv);
        expect(lhs->operand(3) == xv);
        expect(rhs->operand(0) == c0);
        expect(rhs->operand(1) == c1);
        expect(rhs->operand(2) == c2);
        expect(rhs->operand(3) == c3);
        expect(is_lane_extract(s0->value(), vector_add, 0u));
        expect(is_lane_extract(s1->value(), vector_add, 1u));
        expect(is_lane_extract(s2->value(), vector_add, 2u));
        expect(is_lane_extract(s3->value(), vector_add, 3u));
        expect(s0->variable() == p0);
        expect(s1->variable() == p1);
        expect(s2->variable() == p2);
        expect(s3->variable() == p3);
        auto expect_name = [](Value *value, luisa::string_view expected) noexcept {
            auto name = value->name();
            expect(name.has_value());
            if (name.has_value()) { expect(*name == expected); }
        };
        expect_name(s0->value(), "lane0");
        expect_name(s1->value(), "lane1");
        expect_name(s2->value(), "lane2");
        expect_name(s3->value(), "lane3");
    };

    "slp_vectorization_vectorizes_casts_with_lane_order"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);

        auto *arr = b.alloca_local(Type::array(Type::of<float>(), 4));
        auto *c0 = int_const(m, 5);
        auto *c1 = int_const(m, 6);
        auto *c2 = int_const(m, 7);
        auto *c3 = int_const(m, 8);
        auto *v0 = b.static_cast_(Type::of<float>(), c0);
        auto *v1 = b.static_cast_(Type::of<float>(), c1);
        auto *v2 = b.static_cast_(Type::of<float>(), c2);
        auto *v3 = b.static_cast_(Type::of<float>(), c3);
        auto *p0 = gep_array_element(b, m, arr, 0, Type::of<float>());
        auto *p1 = gep_array_element(b, m, arr, 1, Type::of<float>());
        auto *p2 = gep_array_element(b, m, arr, 2, Type::of<float>());
        auto *p3 = gep_array_element(b, m, arr, 3, Type::of<float>());
        auto *s0 = b.store(p0, v0);
        auto *s1 = b.store(p1, v1);
        auto *s2 = b.store(p2, v2);
        auto *s3 = b.store(p3, v3);
        b.return_void();

        expect(verify(m));
        auto info = slp_vectorization_pass_run_on_function(k);
        expect(info.vectorized_tree_count == 1u);
        expect(info.vectorized_inst_count == 4u);
        expect(info.rejected_candidate_count == 0u);
        expect(verify(m));

        CastInst *vector_cast = nullptr;
        size_t scalar_cast_count = 0u;
        size_t vector_store_count = 0u;
        k->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->isa<CastInst>()) {
                if (inst->type() == Type::of<float>()) { scalar_cast_count++; }
                if (inst->type() == Type::of<float4>()) {
                    vector_cast = static_cast<CastInst *>(inst);
                }
            } else if (inst->isa<StoreInst>() &&
                       static_cast<StoreInst *>(inst)->value()->type() == Type::of<float4>()) {
                vector_store_count++;
            }
        });
        expect(vector_cast != nullptr);
        expect(vector_cast->op() == CastOp::STATIC_CAST);
        expect(scalar_cast_count == 0u);
        expect(vector_store_count == 0u);
        expect(vector_cast->value()->isa<ArithmeticInst>());
        auto *gather = static_cast<ArithmeticInst *>(vector_cast->value());
        expect(gather->op() == ArithmeticOp::AGGREGATE);
        expect(gather->type() == Type::of<int4>());
        expect(gather->operand_count() == 4u);
        expect(gather->operand(0) == c0);
        expect(gather->operand(1) == c1);
        expect(gather->operand(2) == c2);
        expect(gather->operand(3) == c3);
        expect(is_lane_extract(s0->value(), vector_cast, 0u));
        expect(is_lane_extract(s1->value(), vector_cast, 1u));
        expect(is_lane_extract(s2->value(), vector_cast, 2u));
        expect(is_lane_extract(s3->value(), vector_cast, 3u));
    };

    "slp_vectorization_accepts_narrow_unsigned_gep_indices"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);

        auto *arr = b.alloca_local(Type::array(Type::of<int32_t>(), 4));
        auto *v0 = b.call(Type::of<int32_t>(), ArithmeticOp::UNARY_MINUS, {int_const(m, 1)});
        auto *v1 = b.call(Type::of<int32_t>(), ArithmeticOp::UNARY_MINUS, {int_const(m, 2)});
        auto *v2 = b.call(Type::of<int32_t>(), ArithmeticOp::UNARY_MINUS, {int_const(m, 3)});
        auto *v3 = b.call(Type::of<int32_t>(), ArithmeticOp::UNARY_MINUS, {int_const(m, 4)});
        auto *p0 = gep_array_element_u8(b, m, arr, 0u, Type::of<int32_t>());
        auto *p1 = gep_array_element_u8(b, m, arr, 1u, Type::of<int32_t>());
        auto *p2 = gep_array_element_u8(b, m, arr, 2u, Type::of<int32_t>());
        auto *p3 = gep_array_element_u8(b, m, arr, 3u, Type::of<int32_t>());
        auto *s0 = b.store(p0, v0);
        auto *s1 = b.store(p1, v1);
        auto *s2 = b.store(p2, v2);
        auto *s3 = b.store(p3, v3);
        b.return_void();

        expect(verify(m));
        auto info = slp_vectorization_pass_run_on_function(k);
        expect(info.vectorized_tree_count == 1u);
        expect(info.vectorized_inst_count == 4u);
        expect(info.rejected_candidate_count == 0u);
        expect(verify(m));

        ArithmeticInst *vector_negate = nullptr;
        k->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->isa<ArithmeticInst>()) {
                auto *arithmetic = static_cast<ArithmeticInst *>(inst);
                if (arithmetic->op() == ArithmeticOp::UNARY_MINUS &&
                    arithmetic->type() == Type::of<int4>()) {
                    vector_negate = arithmetic;
                }
            }
        });
        expect(vector_negate != nullptr);
        expect(is_lane_extract(s0->value(), vector_negate, 0u));
        expect(is_lane_extract(s1->value(), vector_negate, 1u));
        expect(is_lane_extract(s2->value(), vector_negate, 2u));
        expect(is_lane_extract(s3->value(), vector_negate, 3u));
    };

    "slp_vectorization_rejects_nested_gep_offsets_without_mutation"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);

        auto *row_type = Type::array(Type::of<int32_t>(), 4u);
        auto *matrix_type = Type::array(row_type, 2u);
        auto *matrix = b.alloca_local(matrix_type);
        auto *row0 = gep_array_element(b, m, matrix, 0, row_type);
        auto *row1 = gep_array_element(b, m, matrix, 1, row_type);
        auto *p00 = gep_array_element(b, m, row0, 0, Type::of<int32_t>());
        auto *p11 = gep_array_element(b, m, row1, 1, Type::of<int32_t>());
        auto *v0 = b.call(
            Type::of<int32_t>(), ArithmeticOp::UNARY_MINUS, {int_const(m, 1)});
        auto *v1 = b.call(
            Type::of<int32_t>(), ArithmeticOp::UNARY_MINUS, {int_const(m, 2)});
        auto *s0 = b.store(p00, v0);
        auto *s1 = b.store(p11, v1);
        b.return_void();

        expect(verify(m));
        auto info = slp_vectorization_pass_run_on_function(k);
        expect(info.vectorized_tree_count == 0u);
        expect(info.vectorized_inst_count == 0u);
        expect(info.rejected_candidate_count == 0u);
        expect(s0->variable() == p00);
        expect(s0->value() == v0);
        expect(s1->variable() == p11);
        expect(s1->value() == v1);
        expect(v0->is_linked());
        expect(v1->is_linked());
        expect(verify(m));

        size_t vector_instruction_count = 0u;
        k->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->type() != nullptr && inst->type()->is_vector()) {
                vector_instruction_count++;
            }
        });
        expect(vector_instruction_count == 0u);
    };

    "slp_vectorization_rejects_mixed_producers_without_mutation"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);

        auto *arr = b.alloca_local(Type::array(Type::of<float>(), 4));
        auto *x = b.alloca_local(Type::of<float>());
        b.store(x, m.create_constant_zero(Type::of<float>()));
        auto *xv = b.load(Type::of<float>(), x);
        auto *v0 = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {xv, float_const(m, 1.0f)});
        auto *v1 = b.call(Type::of<float>(), ArithmeticOp::BINARY_SUB, {xv, float_const(m, 2.0f)});
        auto *v2 = b.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {xv, float_const(m, 3.0f)});
        auto *v3 = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {xv, float_const(m, 4.0f)});
        auto *p0 = gep_array_element(b, m, arr, 0, Type::of<float>());
        auto *p1 = gep_array_element(b, m, arr, 1, Type::of<float>());
        auto *p2 = gep_array_element(b, m, arr, 2, Type::of<float>());
        auto *p3 = gep_array_element(b, m, arr, 3, Type::of<float>());
        auto *s0 = b.store(p0, v0);
        auto *s1 = b.store(p1, v1);
        auto *s2 = b.store(p2, v2);
        auto *s3 = b.store(p3, v3);
        b.return_void();

        auto info = slp_vectorization_pass_run_on_function(k);
        expect(info.vectorized_tree_count == 0u);
        expect(info.vectorized_inst_count == 0u);
        expect(info.rejected_candidate_count == 1u);
        expect(verify(m));
        expect(s0->value() == v0);
        expect(s1->value() == v1);
        expect(s2->value() == v2);
        expect(s3->value() == v3);
        size_t vector_instruction_count = 0u;
        k->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->type() != nullptr && inst->type()->is_vector()) {
                vector_instruction_count++;
            }
        });
        expect(vector_instruction_count == 0u);
    };

    "slp_vectorization_rejects_multi_use_producers"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *arr = b.alloca_local(Type::array(Type::of<float>(), 4));
        auto *zero = float_const(m, 0.0f);
        auto *v0 = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {zero, float_const(m, 1.0f)});
        auto *v1 = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {zero, float_const(m, 2.0f)});
        auto *v2 = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {zero, float_const(m, 3.0f)});
        auto *v3 = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {zero, float_const(m, 4.0f)});
        auto *p0 = gep_array_element(b, m, arr, 0, Type::of<float>());
        auto *p1 = gep_array_element(b, m, arr, 1, Type::of<float>());
        auto *p2 = gep_array_element(b, m, arr, 2, Type::of<float>());
        auto *p3 = gep_array_element(b, m, arr, 3, Type::of<float>());
        auto *s0 = b.store(p0, v0);
        b.store(p1, v1);
        b.store(p2, v2);
        b.store(p3, v3);
        auto *extra_use = b.call(Type::of<float>(), ArithmeticOp::UNARY_MINUS, {v0});
        b.return_void();

        auto info = slp_vectorization_pass_run_on_function(k);
        expect(info.vectorized_tree_count == 0u);
        expect(info.vectorized_inst_count == 0u);
        expect(info.rejected_candidate_count == 1u);
        expect(s0->value() == v0);
        expect(extra_use->operand(0) == v0);
        expect(verify(m));
    };

    "slp_vectorization_side_effect_barriers_break_store_runs"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *arr = b.alloca_local(Type::array(Type::of<float>(), 4));
        auto *x = b.alloca_local(Type::of<float>());
        b.store(x, m.create_constant_zero(Type::of<float>()));
        auto *xv = b.load(Type::of<float>(), x);
        luisa::vector<Value *> values;
        for (int32_t i = 0; i < 4; ++i) {
            values.emplace_back(b.call(
                Type::of<float>(), ArithmeticOp::BINARY_ADD,
                {xv, float_const(m, static_cast<float>(i + 1))}));
        }
        for (int32_t i = 0; i < 4; ++i) {
            b.store(gep_array_element(b, m, arr, i, Type::of<float>()),
                    values[static_cast<size_t>(i)]);
            b.print("barrier", {});
        }
        b.return_void();

        auto info = slp_vectorization_pass_run_on_function(k);
        expect(info.vectorized_tree_count == 0u);
        expect(info.vectorized_inst_count == 0u);
        expect(info.rejected_candidate_count == 0u);
        expect(verify(m));

        Module control;
        auto *control_kernel = control.create_kernel();
        auto *control_body = control_kernel->create_body_block();
        XIRBuilder control_builder;
        control_builder.set_insertion_point(control_body);
        auto *control_arr = control_builder.alloca_local(
            Type::array(Type::of<float>(), 4));
        auto *control_x = control_builder.alloca_local(Type::of<float>());
        control_builder.store(
            control_x, control.create_constant_zero(Type::of<float>()));
        auto *control_xv = control_builder.load(Type::of<float>(), control_x);
        luisa::vector<Value *> control_values;
        luisa::vector<Value *> control_pointers;
        for (int32_t i = 0; i < 4; ++i) {
            control_values.emplace_back(control_builder.call(
                Type::of<float>(), ArithmeticOp::BINARY_ADD,
                {control_xv,
                 float_const(control, static_cast<float>(i + 1))}));
            control_pointers.emplace_back(
                gep_array_element(control_builder, control, control_arr, i,
                                  Type::of<float>()));
        }
        for (int32_t i = 0; i < 4; ++i) {
            control_builder.store(
                control_pointers[static_cast<size_t>(i)],
                control_values[static_cast<size_t>(i)]);
        }
        control_builder.return_void();
        auto control_info = slp_vectorization_pass_run_on_function(
            control_kernel);
        expect(control_info.vectorized_tree_count == 1u);
        expect(control_info.vectorized_inst_count == 4u);
        expect(control_info.rejected_candidate_count == 0u);
        expect(verify(control));
    };

    "slp_vectorization_empty_and_no_store_inputs"_test = [] {
        Module empty;
        auto empty_info = slp_vectorization_pass_run_on_module(&empty);
        expect(empty_info.vectorized_tree_count == 0u);
        expect(empty_info.vectorized_inst_count == 0u);
        expect(empty_info.rejected_candidate_count == 0u);

        Module m;
        auto *k = m.create_kernel();
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        b.return_void();
        auto info = slp_vectorization_pass_run_on_function(k);
        expect(info.vectorized_tree_count == 0u);
        expect(info.vectorized_inst_count == 0u);
        expect(info.rejected_candidate_count == 0u);
        expect(verify(m));
    };
}


void reg_slp_vectorization_upgraded() {

    "slp_aggregate_seed_make_float4_add"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float4>());
        auto *a = fn->create_value_argument(Type::of<float4>());
        auto *b = fn->create_value_argument(Type::of<float4>());
        auto *body = fn->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        luisa::vector<Value *> lanes;
        for (uint32_t i = 0u; i < 4u; ++i) {
            auto *ai = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                    {a, u32_const(m, i)});
            auto *bi = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                    {b, u32_const(m, i)});
            lanes.emplace_back(builder.call(
                Type::of<float>(), ArithmeticOp::BINARY_ADD, {ai, bi}));
        }
        auto *aggregate = builder.call(
            Type::of<float4>(), ArithmeticOp::AGGREGATE, lanes);
        aggregate->add_comment("vector aggregate root");
        auto *ret = builder.return_(aggregate);

        expect(verify(m));
        auto options = SLPVectorizationOptions{};
        auto info = slp_vectorization_pass_run_on_function(fn, options);
        expect(info.vectorized_tree_count == 1u);
        expect(info.vectorized_inst_count > 0u);
        expect(info.rejected_candidate_count == 0u);
        expect(verify(m));
        expect(count_arith(fn, ArithmeticOp::BINARY_ADD, Type::of<float>()) == 0u);
        expect(count_arith(fn, ArithmeticOp::EXTRACT) == 0u);
        expect(count_arith(fn, ArithmeticOp::AGGREGATE) == 0u);
        auto *vec_add = find_arith(fn, ArithmeticOp::BINARY_ADD, Type::of<float4>());
        expect(vec_add != nullptr);
        expect(vec_add->operand(0) == a);
        expect(vec_add->operand(1) == b);
        expect(ret->return_value() == vec_add);
        expect(!vec_add->metadata_list().empty());
    };

    "slp_insert_chain_half2_reuses_vector"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<half2>());
        auto *h = fn->create_value_argument(Type::of<half2>());
        auto *body = fn->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *e0 = builder.call(Type::of<half>(), ArithmeticOp::EXTRACT,
                                {h, u32_const(m, 0u)});
        auto *e1 = builder.call(Type::of<half>(), ArithmeticOp::EXTRACT,
                                {h, u32_const(m, 1u)});
        auto *undef = m.create_undefined(Type::of<half2>());
        auto *ins0 = builder.call(Type::of<half2>(), ArithmeticOp::INSERT,
                                  {undef, e0, u32_const(m, 0u)});
        auto *ins1 = builder.call(Type::of<half2>(), ArithmeticOp::INSERT,
                                  {ins0, e1, u32_const(m, 1u)});
        auto *ret = builder.return_(ins1);

        expect(verify(m));
        auto info = slp_vectorization_pass_run_on_function(
            fn, SLPVectorizationOptions{});
        expect(info.vectorized_tree_count == 1u);
        expect(info.rejected_candidate_count == 0u);
        expect(verify(m));
        expect(count_arith(fn, ArithmeticOp::INSERT) == 0u);
        expect(count_arith(fn, ArithmeticOp::EXTRACT) == 0u);
        expect(ret->return_value() == h);
    };

    "slp_horizontal_reduction_integer_exact"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<int32_t>());
        auto *v = fn->create_value_argument(
            Type::vector(Type::of<int32_t>(), 4u));
        auto *body = fn->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        luisa::vector<Value *> e;
        for (uint32_t i = 0u; i < 4u; ++i) {
            e.emplace_back(builder.call(
                Type::of<int32_t>(), ArithmeticOp::EXTRACT,
                {v, u32_const(m, i)}));
        }
        auto *l0 = builder.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                                {e[0], e[1]});
        auto *l1 = builder.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                                {e[2], e[3]});
        auto *root = builder.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                                  {l0, l1});
        auto *ret = builder.return_(root);

        expect(verify(m));
        auto info = slp_vectorization_pass_run_on_function(
            fn, SLPVectorizationOptions{});
        expect(info.vectorized_tree_count == 1u);
        expect(info.rejected_candidate_count == 0u);
        expect(verify(m));
        expect(count_arith(fn, ArithmeticOp::BINARY_ADD) == 0u);
        expect(count_arith(fn, ArithmeticOp::EXTRACT) == 0u);
        auto *reduce = find_arith(fn, ArithmeticOp::REDUCE_SUM, Type::of<int32_t>());
        expect(reduce != nullptr);
        if (reduce != nullptr) {
            expect(reduce->operand(0) == v);
        }
        expect(ret->return_value() == reduce);
    };

    "slp_horizontal_reduction_float_requires_fast_math"_test = [] {
        auto build = [](Module &m) {
            auto *fn = m.create_callable(Type::of<float>());
            auto *v = fn->create_value_argument(
                Type::vector(Type::of<float>(), 4u));
            auto *body = fn->create_body_block();
            XIRBuilder builder;
            builder.set_insertion_point(body);
            luisa::vector<Value *> e;
            for (uint32_t i = 0u; i < 4u; ++i) {
                e.emplace_back(builder.call(
                    Type::of<float>(), ArithmeticOp::EXTRACT,
                    {v, u32_const(m, i)}));
            }
            auto *l0 = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD,
                                    {e[0], e[1]});
            auto *l1 = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD,
                                    {e[2], e[3]});
            auto *root = builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD,
                                      {l0, l1});
            builder.return_(root);
            return fn;
        };
        {
            Module m;
            auto *fn = build(m);
            expect(verify(m));
            auto strict_info = slp_vectorization_pass_run_on_function(
                fn, SLPVectorizationOptions{.enable_fast_math = false});
            expect(strict_info.vectorized_tree_count == 0u);
            expect(strict_info.rejected_candidate_count == 1u);
            expect(count_arith(fn, ArithmeticOp::REDUCE_SUM) == 0u);
            expect(count_arith(fn, ArithmeticOp::BINARY_ADD, Type::of<float>()) == 3u);
            expect(verify(m));
        }
        {
            Module m;
            auto *fn = build(m);
            expect(verify(m));
            auto fast_info = slp_vectorization_pass_run_on_function(
                fn, SLPVectorizationOptions{.enable_fast_math = true});
            expect(fast_info.vectorized_tree_count == 1u);
            expect(verify(m));
            auto *reduce = find_arith(fn, ArithmeticOp::REDUCE_SUM, Type::of<float>());
            expect(reduce != nullptr);
            expect(count_arith(fn, ArithmeticOp::BINARY_ADD, Type::of<float>()) == 0u);
        }
    };

    "slp_packed_half2_alu_seed_accepted_under_gpu_default"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *h = k->create_value_argument(Type::of<half2>());
        const Type *sink_types[2] = {Type::of<half>(), Type::of<half>()};
        auto *sink = make_sink(m, {sink_types, 2u});
        auto *body = k->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *e0 = builder.call(Type::of<half>(), ArithmeticOp::EXTRACT,
                                {h, u32_const(m, 0u)});
        auto *e1 = builder.call(Type::of<half>(), ArithmeticOp::EXTRACT,
                                {h, u32_const(m, 1u)});
        auto *r0 = builder.call(Type::of<half>(), ArithmeticOp::BINARY_MUL,
                                {e0, e0});
        auto *r1 = builder.call(Type::of<half>(), ArithmeticOp::BINARY_MUL,
                                {e1, e1});
        builder.call(nullptr, sink, {r0, r1});
        builder.return_void();

        expect(verify(m));
        auto info = slp_vectorization_pass_run_on_function(
            k, SLPVectorizationOptions{});
        expect(info.vectorized_tree_count == 1u);
        expect(info.rejected_candidate_count == 0u);
        expect(verify(m));
        expect(find_arith(k->definition(), ArithmeticOp::BINARY_MUL,
                          Type::of<half2>()) != nullptr);
        expect(count_arith(k->definition(), ArithmeticOp::BINARY_MUL,
                           Type::of<half>()) == 0u);
    };

    "slp_standalone_float_pair_gpu_vs_cpu"_test = [] {
        auto build = [](Module &m) {
            auto *k = m.create_kernel();
            auto *v = k->create_value_argument(Type::of<float2>());
            const Type *sink_types[2] = {Type::of<float>(), Type::of<float>()};
            auto *sink = make_sink(m, {sink_types, 2u});
            auto *body = k->create_body_block();
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *e0 = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                    {v, u32_const(m, 0u)});
            auto *e1 = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                    {v, u32_const(m, 1u)});
            auto *r0 = builder.call(
                Type::of<float>(), ArithmeticOp::BINARY_ADD,
                {e0, float_const(m, 1.0f)});
            auto *r1 = builder.call(
                Type::of<float>(), ArithmeticOp::BINARY_ADD,
                {e1, float_const(m, 2.0f)});
            builder.call(nullptr, sink, {r0, r1});
            builder.return_void();
            return k;
        };
        {
            Module m;
            auto *k = build(m);
            expect(verify(m));
            auto gpu_info = slp_vectorization_pass_run_on_function(
                k, SLPVectorizationOptions{});
            expect(gpu_info.vectorized_tree_count == 0u);
            expect(gpu_info.rejected_candidate_count == 1u);
            expect(find_arith(k->definition(), ArithmeticOp::BINARY_ADD,
                              Type::of<float2>()) == nullptr);
            expect(verify(m));
        }
        {
            Module m;
            auto *k = build(m);
            expect(verify(m));
            auto cpu_info = slp_vectorization_pass_run_on_function(
                k, SLPVectorizationOptions{
                       .target_policy = TargetTransformPolicy::cpu_simd()});
            expect(cpu_info.vectorized_tree_count == 1u);
            expect(verify(m));
            expect(find_arith(k->definition(), ArithmeticOp::BINARY_ADD,
                              Type::of<float2>()) != nullptr);
            expect(count_arith(k->definition(), ArithmeticOp::BINARY_ADD,
                               Type::of<float>()) == 0u);
        }
    };


    "slp_aggregate_mixed_add_sub_uses_select_mask"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float4>());
        auto *a = fn->create_value_argument(Type::of<float4>());
        auto *b = fn->create_value_argument(Type::of<float4>());
        auto *body = fn->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        luisa::vector<Value *> lanes;
        for (uint32_t i = 0u; i < 4u; ++i) {
            auto *ai = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                    {a, u32_const(m, i)});
            auto *bi = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                    {b, u32_const(m, i)});
            auto op = (i & 1u) == 0u ? ArithmeticOp::BINARY_ADD :
                                       ArithmeticOp::BINARY_SUB;
            lanes.emplace_back(builder.call(Type::of<float>(), op, {ai, bi}));
        }
        auto *aggregate = builder.call(
            Type::of<float4>(), ArithmeticOp::AGGREGATE, lanes);
        auto *ret = builder.return_(aggregate);

        expect(verify(m));
        auto info = slp_vectorization_pass_run_on_function(
            fn, SLPVectorizationOptions{
                    .target_policy = TargetTransformPolicy::cpu_simd()});
        expect(info.vectorized_tree_count == 1u);
        expect(verify(m));
        auto *vec_add = find_arith(fn, ArithmeticOp::BINARY_ADD, Type::of<float4>());
        auto *vec_sub = find_arith(fn, ArithmeticOp::BINARY_SUB, Type::of<float4>());
        auto *vec_sel = find_arith(fn, ArithmeticOp::SELECT, Type::of<float4>());
        expect(vec_add != nullptr);
        expect(vec_sub != nullptr);
        expect(vec_sel != nullptr);
        expect(ret->return_value() == vec_sel);
        expect(count_arith(fn, ArithmeticOp::BINARY_ADD, Type::of<float>()) == 0u);
        expect(count_arith(fn, ArithmeticOp::EXTRACT) == 0u);
    };
    "slp_register_pressure_cap_rejects_excessive_tree"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<float4>());
        auto *a = fn->create_value_argument(Type::of<float4>());
        auto *b = fn->create_value_argument(Type::of<float4>());
        auto *body = fn->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        luisa::vector<Value *> lanes;
        for (uint32_t i = 0u; i < 4u; ++i) {
            auto *ai = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                    {a, u32_const(m, i)});
            auto *bi = builder.call(Type::of<float>(), ArithmeticOp::EXTRACT,
                                    {b, u32_const(m, i)});
            lanes.emplace_back(builder.call(
                Type::of<float>(), ArithmeticOp::BINARY_ADD, {ai, bi}));
        }
        auto *aggregate = builder.call(
            Type::of<float4>(), ArithmeticOp::AGGREGATE, lanes);
        builder.return_(aggregate);

        expect(verify(m));
        auto options = SLPVectorizationOptions{};
        options.target_policy.max_live_reg_increase_32b = 0u;
        auto info = slp_vectorization_pass_run_on_function(fn, options);
        expect(info.vectorized_tree_count == 0u);
        expect(info.rejected_candidate_count == 1u);
        expect(find_arith(fn, ArithmeticOp::BINARY_ADD, Type::of<float4>()) == nullptr);
        expect(count_arith(fn, ArithmeticOp::BINARY_ADD, Type::of<float>()) == 4u);
        expect(verify(m));
    };

    "slp_byte_buffer_write_store_seed_vectorizes"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(nullptr));
        auto *arg = k->create_value_argument(Type::of<uint32_t>());
        auto *vec = k->create_value_argument(Type::of<float4>());
        auto *body = k->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *base = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_LEFT,
            {arg, u32_const(m, 4u)});
        luisa::vector<Value *> offsets;
        luisa::vector<Value *> values;
        for (uint32_t lane = 0u; lane < 4u; ++lane) {
            offsets.emplace_back(builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                {base, u32_const(m, lane * 4u)}));
            auto *lane_value = builder.call(
                Type::of<float>(), ArithmeticOp::EXTRACT,
                {vec, u32_const(m, lane)});
            values.emplace_back(builder.call(
                Type::of<float>(), ArithmeticOp::BINARY_ADD,
                {lane_value, float_const(m, static_cast<float>(lane + 1u))}));
        }
        for (uint32_t lane = 0u; lane < 4u; ++lane) {
            builder.call(ResourceWriteOp::BYTE_BUFFER_WRITE,
                         {buffer, offsets[lane], values[lane]});
        }
        builder.return_void();

        expect(verify(m));
        auto info = slp_vectorization_pass_run_on_function(
            k, SLPVectorizationOptions{});
        expect(info.vectorized_tree_count == 1u);
        expect(verify(m));
        size_t scalar_write_count = 0u;
        size_t vector_write_count = 0u;
        k->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->isa<ResourceWriteInst>()) {
                auto *write = static_cast<ResourceWriteInst *>(inst);
                expect(write->op() == ResourceWriteOp::BYTE_BUFFER_WRITE);
                if (write->operand(2u)->type() == Type::of<float4>()) {
                    vector_write_count++;
                } else if (write->operand(2u)->type() == Type::of<float>()) {
                    scalar_write_count++;
                }
            }
        });
        expect(vector_write_count == 1u);
        expect(scalar_write_count == 0u);
        expect(find_arith(k->definition(), ArithmeticOp::BINARY_ADD,
                          Type::of<float4>()) != nullptr);
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    reg_slp_vectorization();
    reg_slp_vectorization_upgraded();
    return 0;
}
