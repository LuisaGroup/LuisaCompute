// Test for Plan 09 address arithmetic strength reduction passes.
// This test covers:
// - separate_const_offset_from_gep: 2D index splitting, disjoint OR -> ADD,
//   non-disjoint OR rejection, cast barriers, GEP struct/array indices,
//   byte-buffer and device-address offsets, idempotency
// - slsr: multiply chains, base+scaled chains, constant-scaled progression,
//   negative/power-of-two bumps, modulo-2^32 wraparound, CORO_SUSPEND safety,
//   outer-loop register-pressure guard, cast barriers, structured fail-closed,
//   idempotency
// - nary_reassociate: dominating reassociation for ADD/MUL, 2-level
//   add-of-mul distribution, fast-math gating for FP, CORO_SUSPEND safety,
//   idempotency
// - combined stencil pipeline: separate-const-offset -> early-cse -> slsr ->
//   nary-reassociate -> gvn

#include "ut/ut.hpp"

#include <array>
#include <cstdint>
#include <cstring>

#include <luisa/ast/type.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/early_cse.h>
#include <luisa/xir/passes/gvn.h>
#include <luisa/xir/passes/nary_reassociate.h>
#include <luisa/xir/passes/separate_const_offset_from_gep.h>
#include <luisa/xir/passes/slsr.h>
#include <luisa/xir/verifier.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

[[nodiscard]] Constant *make_u32(Module &m, uint32_t value) noexcept {
    return m.create_constant(Type::of<uint32_t>(), &value);
}

[[nodiscard]] Constant *make_i32(Module &m, int32_t value) noexcept {
    return m.create_constant(Type::of<int32_t>(), &value);
}

[[nodiscard]] Constant *make_u64(Module &m, uint64_t value) noexcept {
    return m.create_constant(Type::of<uint64_t>(), &value);
}

void expect_valid(Module &m) noexcept {
    auto verification = xir_verify_module(&m);
    expect(verification.succeeded())
        << (verification.errors.empty() ? "unknown XIR verification error" :
                                          verification.errors.front().message.c_str());
}

[[nodiscard]] uint32_t read_const_u32(const Value *v, bool &ok) noexcept {
    ok = false;
    if (v == nullptr || !v->isa<Constant>() ||
        v->type() != Type::of<uint32_t>()) {
        return 0u;
    }
    auto *c = static_cast<const Constant *>(v);
    uint32_t bits = 0u;
    std::memcpy(&bits, c->data(), sizeof(bits));
    ok = true;
    return bits;
}

[[nodiscard]] uint64_t read_const_u64(const Value *v, bool &ok) noexcept {
    ok = false;
    if (v == nullptr || !v->isa<Constant>() ||
        v->type() != Type::of<uint64_t>()) {
        return 0u;
    }
    auto *c = static_cast<const Constant *>(v);
    uint64_t bits = 0u;
    std::memcpy(&bits, c->data(), sizeof(bits));
    ok = true;
    return bits;
}

[[nodiscard]] bool is_u32_const(const Value *v, uint32_t expected) noexcept {
    bool ok = false;
    auto bits = read_const_u32(v, ok);
    return ok && bits == expected;
}

[[nodiscard]] bool is_u64_const(const Value *v, uint64_t expected) noexcept {
    bool ok = false;
    auto bits = read_const_u64(v, ok);
    return ok && bits == expected;
}

// Strips a top-level `base + constant` (either operand order) and reports the
// constant bits. Returns the original value when not in canonical form.
[[nodiscard]] Value *strip_u32_const_add(Value *v, uint32_t &offset) noexcept {
    offset = 0u;
    if (v == nullptr || !v->isa<ArithmeticInst>()) { return v; }
    auto *a = static_cast<ArithmeticInst *>(v);
    if (a->op() != ArithmeticOp::BINARY_ADD || a->operand_count() != 2u) {
        return v;
    }
    bool ok = false;
    if (auto bits = read_const_u32(a->operand(1), ok); ok) {
        offset = bits;
        return a->operand(0);
    }
    if (auto bits = read_const_u32(a->operand(0), ok); ok) {
        offset = bits;
        return a->operand(1);
    }
    return v;
}

[[nodiscard]] Value *strip_u64_const_add(Value *v, uint64_t &offset) noexcept {
    offset = 0u;
    if (v == nullptr || !v->isa<ArithmeticInst>()) { return v; }
    auto *a = static_cast<ArithmeticInst *>(v);
    if (a->op() != ArithmeticOp::BINARY_ADD || a->operand_count() != 2u) {
        return v;
    }
    bool ok = false;
    if (auto bits = read_const_u64(a->operand(1), ok); ok) {
        offset = bits;
        return a->operand(0);
    }
    if (auto bits = read_const_u64(a->operand(0), ok); ok) {
        offset = bits;
        return a->operand(1);
    }
    return v;
}

[[nodiscard]] bool is_add_of_mul_and_value(Value *v, uint32_t scale,
                                           Value *variable,
                                           Value *addend) noexcept {
    if (v == nullptr || !v->isa<ArithmeticInst>()) { return false; }
    auto *add = static_cast<ArithmeticInst *>(v);
    if (add->op() != ArithmeticOp::BINARY_ADD ||
        add->operand_count() != 2u) {
        return false;
    }
    auto matches_mul = [&](Value *candidate) noexcept {
        if (candidate == nullptr || !candidate->isa<ArithmeticInst>()) {
            return false;
        }
        auto *mul = static_cast<ArithmeticInst *>(candidate);
        if (mul->op() != ArithmeticOp::BINARY_MUL ||
            mul->operand_count() != 2u) {
            return false;
        }
        return (is_u32_const(mul->operand(0), scale) &&
                mul->operand(1) == variable) ||
               (is_u32_const(mul->operand(1), scale) &&
                mul->operand(0) == variable);
    };
    return (matches_mul(add->operand(0)) && add->operand(1) == addend) ||
           (matches_mul(add->operand(1)) && add->operand(0) == addend);
}

[[nodiscard]] uint32_t count_arith_op(FunctionDefinition *def,
                                      ArithmeticOp op) noexcept {
    auto count = 0u;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->isa<ArithmeticInst>() &&
            static_cast<ArithmeticInst *>(inst)->op() == op) {
            ++count;
        }
    });
    return count;
}

[[nodiscard]] uint32_t count_arith_op_in_block(BasicBlock *block,
                                               ArithmeticOp op) noexcept {
    auto count = 0u;
    for (auto *inst : block->instructions()) {
        if (inst->isa<ArithmeticInst>() &&
            static_cast<ArithmeticInst *>(inst)->op() == op) {
            ++count;
        }
    }
    return count;
}

[[nodiscard]] uint32_t count_instructions(FunctionDefinition *def) noexcept {
    auto count = 0u;
    def->traverse_instructions([&](Instruction *) noexcept { ++count; });
    return count;
}

[[nodiscard]] uint32_t eval_u32(Value *v, Value *y_arg, uint32_t y,
                                Value *s_arg, uint32_t s) noexcept {
    if (v == y_arg) { return y; }
    if (v == s_arg) { return s; }
    if (v != nullptr && v->isa<Constant>()) {
        bool ok = false;
        auto bits = read_const_u32(v, ok);
        expect(ok);
        return bits;
    }
    if (v != nullptr && v->isa<ArithmeticInst>()) {
        auto *a = static_cast<ArithmeticInst *>(v);
        auto lhs = eval_u32(a->operand(0u), y_arg, y, s_arg, s);
        auto rhs = eval_u32(a->operand(1u), y_arg, y, s_arg, s);
        switch (a->op()) {
            case ArithmeticOp::BINARY_ADD: return lhs + rhs;
            case ArithmeticOp::BINARY_SUB: return lhs - rhs;
            case ArithmeticOp::BINARY_MUL: return lhs * rhs;
            case ArithmeticOp::BINARY_SHIFT_LEFT:
                return rhs >= 32u ? 0u : (lhs << rhs);
            default: break;
        }
    }
    expect(false) << "unexpected value in evaluator";
    return 0u;
}

[[nodiscard]] ArithmeticInst *make_add(XIRBuilder &b, Value *lhs, Value *rhs,
                                       const Type *type) noexcept {
    return b.call(type, ArithmeticOp::BINARY_ADD, {lhs, rhs});
}

[[nodiscard]] ArithmeticInst *make_mul(XIRBuilder &b, Value *lhs, Value *rhs,
                                       const Type *type) noexcept {
    return b.call(type, ArithmeticOp::BINARY_MUL, {lhs, rhs});
}

}// namespace

void reg_separate_const_offset() {

    "separate_const_offset_2d_index_and_shared_base"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *y = kernel->create_value_argument(Type::of<uint32_t>());
        auto *x = kernel->create_value_argument(Type::of<uint32_t>());
        auto *buffer =
            kernel->create_resource_argument(Type::buffer(Type::of<float>()));
        auto *one = make_u32(m, 1u);
        auto *two = make_u32(m, 2u);
        auto *three = make_u32(m, 3u);
        auto *sixteen = make_u32(m, 16u);
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *y1 = make_add(b, y, one, Type::of<uint32_t>());
        auto *mul0 = make_mul(b, y1, sixteen, Type::of<uint32_t>());
        auto *x2 = make_add(b, x, two, Type::of<uint32_t>());
        auto *idx0 = make_add(b, mul0, x2, Type::of<uint32_t>());
        auto *read0 = b.call(Type::of<float>(), ResourceReadOp::BUFFER_READ,
                             {buffer, idx0});
        auto *y1b = make_add(b, y, one, Type::of<uint32_t>());
        auto *mul1 = make_mul(b, y1b, sixteen, Type::of<uint32_t>());
        auto *x3 = make_add(b, x, three, Type::of<uint32_t>());
        auto *idx1 = make_add(b, mul1, x3, Type::of<uint32_t>());
        auto *read1 = b.call(Type::of<float>(), ResourceReadOp::BUFFER_READ,
                             {buffer, idx1});
        b.return_void();
        static_cast<void>(read0);
        static_cast<void>(read1);
        expect_valid(m);

        auto info = separate_const_offset_from_gep_pass_run_on_function(kernel);
        expect(info.changed());
        expect(info.separated_index_count == 2u);
        expect(info.separated_gep_count == 0u);
        expect_valid(m);

        // Locate the two reads in program order.
        luisa::vector<ResourceReadInst *> reads;
        for (auto *inst : body->instructions()) {
            if (inst->isa<ResourceReadInst>()) {
                reads.emplace_back(static_cast<ResourceReadInst *>(inst));
            }
        }
        expect(reads.size() == 2u);
        if (reads.size() == 2u) {
            uint32_t off_a = 0u;
            auto *base_a = strip_u32_const_add(reads[0]->operand(1u), off_a);
            expect(off_a == 18u);
            expect(is_add_of_mul_and_value(base_a, 16u, y, x));
            uint32_t off_b = 0u;
            auto *base_b = strip_u32_const_add(reads[1]->operand(1u), off_b);
            expect(off_b == 19u);
            expect(is_add_of_mul_and_value(base_b, 16u, y, x));
        }

        auto second = separate_const_offset_from_gep_pass_run_on_function(kernel);
        expect(!second.changed());
        expect(second.separated_index_count == 0u);
        expect(second.separated_gep_count == 0u);
        expect_valid(m);
    };

    "separate_const_offset_disjoint_or_converts_to_add"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *y = kernel->create_value_argument(Type::of<uint32_t>());
        auto *buffer =
            kernel->create_resource_argument(Type::buffer(nullptr));
        auto *four = make_u32(m, 4u);
        auto *three = make_u32(m, 3u);
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *shl = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_LEFT,
                           {y, four});
        auto *index = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_OR,
                             {shl, three});
        static_cast<void>(b.call(Type::of<float>(),
                                 ResourceReadOp::BYTE_BUFFER_READ,
                                 {buffer, index}));
        b.return_void();
        expect_valid(m);

        auto info = separate_const_offset_from_gep_pass_run_on_function(kernel);
        expect(info.changed());
        expect(info.separated_index_count == 1u);
        expect_valid(m);
        expect(count_arith_op(kernel->definition(),
                              ArithmeticOp::BINARY_BIT_OR) == 0u);
        expect(count_arith_op(kernel->definition(),
                              ArithmeticOp::BINARY_ADD) == 1u);
        ResourceReadInst *read = nullptr;
        for (auto *inst : body->instructions()) {
            if (inst->isa<ResourceReadInst>()) {
                read = static_cast<ResourceReadInst *>(inst);
                break;
            }
        }
        expect(read != nullptr);
        if (read != nullptr) {
            uint32_t offset = 0u;
            auto *base = strip_u32_const_add(read->operand(1u), offset);
            expect(offset == 3u);
            expect(base == shl);
        }
        auto second = separate_const_offset_from_gep_pass_run_on_function(kernel);
        expect(!second.changed());
        expect_valid(m);
    };

    "separate_const_offset_peels_sub_and_shift_constants"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *y = kernel->create_value_argument(Type::of<uint32_t>());
        auto *buffer =
            kernel->create_resource_argument(Type::buffer(nullptr));
        auto *one = make_u32(m, 1u);
        auto *four = make_u32(m, 4u);
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *y1 = make_add(b, y, one, Type::of<uint32_t>());
        auto *shifted = b.call(Type::of<uint32_t>(),
                               ArithmeticOp::BINARY_SHIFT_LEFT, {y1, four});
        auto *index = b.call(Type::of<uint32_t>(),
                             ArithmeticOp::BINARY_SUB, {shifted, four});
        auto *read = b.call(Type::of<float>(),
                            ResourceReadOp::BYTE_BUFFER_READ,
                            {buffer, index});
        b.return_void();
        expect_valid(m);

        auto info = separate_const_offset_from_gep_pass_run_on_function(kernel);
        expect(info.changed());
        expect(info.separated_index_count == 1u);
        expect_valid(m);
        expect(count_arith_op(kernel->definition(),
                              ArithmeticOp::BINARY_SUB) == 0u);
        uint32_t offset = 0u;
        auto *base = strip_u32_const_add(read->operand(1u), offset);
        expect(offset == 12u);
        expect(base != nullptr && base->isa<ArithmeticInst>());
        if (base != nullptr && base->isa<ArithmeticInst>()) {
            auto *shl = static_cast<ArithmeticInst *>(base);
            expect(shl->op() == ArithmeticOp::BINARY_SHIFT_LEFT);
            expect(shl->operand(0u) == y);
            expect(is_u32_const(shl->operand(1u), 4u));
        }
        auto second = separate_const_offset_from_gep_pass_run_on_function(kernel);
        expect(!second.changed());
        expect_valid(m);
    };

    "separate_const_offset_non_disjoint_or_rejected"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *y = kernel->create_value_argument(Type::of<uint32_t>());
        auto *buffer =
            kernel->create_resource_argument(Type::buffer(nullptr));
        auto *four = make_u32(m, 4u);
        auto *sixteen = make_u32(m, 16u);
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *shl = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_LEFT,
                           {y, four});
        auto *index = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_OR,
                             {shl, sixteen});
        auto *read = b.call(Type::of<float>(),
                            ResourceReadOp::BYTE_BUFFER_READ,
                            {buffer, index});
        b.return_void();
        expect_valid(m);

        auto info = separate_const_offset_from_gep_pass_run_on_function(kernel);
        expect(!info.changed());
        expect(info.separated_index_count == 0u);
        expect(read->operand(1u) == index);
        expect(count_arith_op(kernel->definition(),
                              ArithmeticOp::BINARY_BIT_OR) == 1u);
        expect_valid(m);
    };

    "separate_const_offset_does_not_distribute_across_cast"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *x = kernel->create_value_argument(Type::of<uint32_t>());
        auto *base = kernel->create_value_argument(Type::of<uint64_t>());
        auto *one = make_u32(m, 1u);
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *x1 = make_add(b, x, one, Type::of<uint32_t>());
        auto *cast = b.static_cast_(Type::of<uint64_t>(), x1);
        auto *addr = make_add(b, base, cast, Type::of<uint64_t>());
        auto *read = b.call(Type::of<float>(),
                            ResourceReadOp::DEVICE_ADDRESS_READ, {addr});
        b.return_void();
        expect_valid(m);

        auto info = separate_const_offset_from_gep_pass_run_on_function(kernel);
        expect(!info.changed());
        expect(info.separated_index_count == 0u);
        expect(read->operand(0u) == addr);
        expect(cast->isa<CastInst>());
        expect(static_cast<CastInst *>(cast)->value() == x1);
        expect_valid(m);
    };

    "separate_const_offset_gep_struct_and_array_indices"_test = [] {
        // Array GEP index extraction: gep(arr_ptr, (i + 1) + 2) -> i + 3.
        {
            Module m;
            auto *kernel = m.create_kernel();
            auto *i = kernel->create_value_argument(Type::of<uint32_t>());
            auto *one = make_u32(m, 1u);
            auto *two = make_u32(m, 2u);
            auto *body = kernel->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *array_type =
                Type::array(Type::of<uint32_t>(), 8u);
            auto *alloca = b.alloca_local(array_type);
            auto *i1 = make_add(b, i, one, Type::of<uint32_t>());
            auto *index = make_add(b, i1, two, Type::of<uint32_t>());
            auto *gep = b.gep(Type::of<uint32_t>(), alloca, {index});
            b.return_void();
            expect_valid(m);

            auto info = separate_const_offset_from_gep_pass_run_on_function(kernel);
            expect(info.changed());
            expect(info.separated_gep_count == 1u);
            expect(info.separated_index_count == 1u);
            uint32_t offset = 0u;
            auto *base = strip_u32_const_add(gep->index(0u), offset);
            expect(offset == 3u);
            expect(base == i);
            expect(count_arith_op(kernel->definition(),
                                  ArithmeticOp::BINARY_ADD) == 1u);
            expect_valid(m);
            auto second =
                separate_const_offset_from_gep_pass_run_on_function(kernel);
            expect(!second.changed());
            expect_valid(m);
        }
        // Struct field index stays untouched; trailing array index split.
        {
            Module m;
            auto *kernel = m.create_kernel();
            auto *i = kernel->create_value_argument(Type::of<uint32_t>());
            auto *one = make_u32(m, 1u);
            auto *two = make_u32(m, 2u);
            auto *zero = make_u32(m, 0u);
            auto *body = kernel->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *struct_type = Type::structure(
                {Type::array(Type::of<uint32_t>(), 4u)});
            auto *alloca = b.alloca_local(struct_type);
            auto *i1 = make_add(b, i, one, Type::of<uint32_t>());
            auto *index = make_add(b, i1, two, Type::of<uint32_t>());
            auto *gep =
                b.gep(Type::of<uint32_t>(), alloca, {zero, index});
            b.return_void();
            expect_valid(m);

            auto info = separate_const_offset_from_gep_pass_run_on_function(kernel);
            expect(info.changed());
            expect(info.separated_gep_count == 1u);
            expect(info.separated_index_count == 1u);
            expect(gep->index(0u) == zero);
            uint32_t offset = 0u;
            auto *base = strip_u32_const_add(gep->index(1u), offset);
            expect(offset == 3u);
            expect(base == i);
            expect_valid(m);
        }
    };

    "separate_const_offset_byte_buffer_and_device_address"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *x = kernel->create_value_argument(Type::of<uint32_t>());
        auto *y = kernel->create_value_argument(Type::of<uint32_t>());
        auto *x64 = kernel->create_value_argument(Type::of<uint64_t>());
        auto *y64 = kernel->create_value_argument(Type::of<uint64_t>());
        auto *base64 = kernel->create_value_argument(Type::of<uint64_t>());
        auto *buffer =
            kernel->create_resource_argument(Type::buffer(nullptr));
        auto *one = make_u32(m, 1u);
        auto *two = make_u32(m, 2u);
        auto *sixteen = make_u32(m, 16u);
        auto *one64 = make_u64(m, 1u);
        auto *two64 = make_u64(m, 2u);
        auto *sixteen64 = make_u64(m, 16u);
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *byte_y1 = make_add(b, y, one, Type::of<uint32_t>());
        auto *byte_mul = make_mul(b, byte_y1, sixteen, Type::of<uint32_t>());
        auto *byte_x2 = make_add(b, x, two, Type::of<uint32_t>());
        auto *byte_index = make_add(b, byte_mul, byte_x2, Type::of<uint32_t>());
        auto *byte_read = b.call(Type::of<float>(),
                                 ResourceReadOp::BYTE_BUFFER_READ,
                                 {buffer, byte_index});
        auto *addr_y1 = make_add(b, y64, one64, Type::of<uint64_t>());
        auto *addr_mul = make_mul(b, addr_y1, sixteen64, Type::of<uint64_t>());
        auto *addr_x2 = make_add(b, x64, two64, Type::of<uint64_t>());
        auto *addr_inner = make_add(b, addr_mul, addr_x2, Type::of<uint64_t>());
        auto *addr = make_add(b, base64, addr_inner, Type::of<uint64_t>());
        auto *addr_read = b.call(Type::of<float>(),
                                 ResourceReadOp::DEVICE_ADDRESS_READ, {addr});
        b.return_void();
        static_cast<void>(byte_read);
        static_cast<void>(addr_read);
        expect_valid(m);

        auto info = separate_const_offset_from_gep_pass_run_on_function(kernel);
        expect(info.changed());
        expect(info.separated_index_count == 2u);
        expect(info.separated_gep_count == 0u);
        expect_valid(m);

        luisa::vector<ResourceReadInst *> reads;
        for (auto *inst : body->instructions()) {
            if (inst->isa<ResourceReadInst>()) {
                reads.emplace_back(static_cast<ResourceReadInst *>(inst));
            }
        }
        expect(reads.size() == 2u);
        if (reads.size() == 2u) {
            uint32_t u32_offset = 0u;
            auto *u32_base =
                strip_u32_const_add(reads[0]->operand(1u), u32_offset);
            expect(u32_offset == 18u);
            expect(is_add_of_mul_and_value(u32_base, 16u, y, x));
            uint64_t u64_offset = 0u;
            auto *u64_base =
                strip_u64_const_add(reads[1]->operand(0u), u64_offset);
            expect(u64_offset == 18u);
            expect(u64_base != nullptr);
            if (u64_base != nullptr && u64_base->isa<ArithmeticInst>()) {
                auto *u64_add = static_cast<ArithmeticInst *>(u64_base);
                expect(u64_add->op() == ArithmeticOp::BINARY_ADD);
                // base64 + (y64 * 16 + x64)
                auto matches_inner = [&](Value *candidate) noexcept {
                    if (candidate == nullptr || !candidate->isa<ArithmeticInst>()) {
                        return false;
                    }
                    auto *inner = static_cast<ArithmeticInst *>(candidate);
                    if (inner->op() != ArithmeticOp::BINARY_ADD ||
                        inner->operand_count() != 2u) {
                        return false;
                    }
                    auto matches_mul = [&](Value *mv) noexcept {
                        if (mv == nullptr || !mv->isa<ArithmeticInst>()) {
                            return false;
                        }
                        auto *mul = static_cast<ArithmeticInst *>(mv);
                        return mul->op() == ArithmeticOp::BINARY_MUL &&
                               mul->operand_count() == 2u &&
                               ((is_u64_const(mul->operand(0u), 16u) &&
                                 mul->operand(1u) == y64) ||
                                (is_u64_const(mul->operand(1u), 16u) &&
                                 mul->operand(0u) == y64));
                    };
                    return (matches_mul(inner->operand(0u)) &&
                            inner->operand(1u) == x64) ||
                           (matches_mul(inner->operand(1u)) &&
                            inner->operand(0u) == x64);
                };
                expect((u64_add->operand(0u) == base64 &&
                        matches_inner(u64_add->operand(1u))) ||
                       (u64_add->operand(1u) == base64 &&
                        matches_inner(u64_add->operand(0u))));
            }
        }

        auto second = separate_const_offset_from_gep_pass_run_on_function(kernel);
        expect(!second.changed());
        expect_valid(m);
    };

    "separate_const_offset_atomic_index_splitting"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *y = kernel->create_value_argument(Type::of<uint32_t>());
        auto *one = make_u32(m, 1u);
        auto *two = make_u32(m, 2u);
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *shared = b.alloca_shared(
            Type::array(Type::of<int32_t>(), 16u));
        auto *y1 = make_add(b, y, one, Type::of<uint32_t>());
        auto *index = make_add(b, y1, two, Type::of<uint32_t>());
        auto *val = make_i32(m, 5);
        std::array<Value *, 1u> indices{index};
        auto *atomic = b.atomic_fetch_add(
            Type::of<int32_t>(), shared,
            luisa::span<Value *const>{indices}, val);
        b.return_void();
        static_cast<void>(atomic);
        expect_valid(m);

        auto info = separate_const_offset_from_gep_pass_run_on_function(kernel);
        expect(info.changed());
        expect(info.separated_index_count == 1u);
        uint32_t offset = 0u;
        auto *base = strip_u32_const_add(atomic->operand(1u), offset);
        expect(offset == 3u);
        expect(base == y);
        expect_valid(m);
        auto second = separate_const_offset_from_gep_pass_run_on_function(kernel);
        expect(!second.changed());
    };
}

void reg_slsr() {

    "slsr_multiply_chain_reduces_multiplies"_test = [] {
        Module m;
        auto *function = m.create_callable(Type::of<uint32_t>());
        auto *y = function->create_value_argument(Type::of<uint32_t>());
        auto *stride = function->create_value_argument(Type::of<uint32_t>());
        auto *one = make_u32(m, 1u);
        auto *two = make_u32(m, 2u);
        auto *three = make_u32(m, 3u);
        auto *body = function->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *r0 = make_mul(b, y, stride, Type::of<uint32_t>());
        auto *y1 = make_add(b, y, one, Type::of<uint32_t>());
        auto *r1 = make_mul(b, y1, stride, Type::of<uint32_t>());
        auto *y2 = make_add(b, y, two, Type::of<uint32_t>());
        auto *r2 = make_mul(b, y2, stride, Type::of<uint32_t>());
        auto *y3 = make_add(b, y, three, Type::of<uint32_t>());
        auto *r3 = make_mul(b, y3, stride, Type::of<uint32_t>());
        auto *sum = make_add(b, make_add(b, r0, r1, Type::of<uint32_t>()),
                             make_add(b, r2, r3, Type::of<uint32_t>()),
                             Type::of<uint32_t>());
        b.return_(sum);
        expect_valid(m);
        expect(count_arith_op(function, ArithmeticOp::BINARY_MUL) == 4u);

        auto info = slsr_pass_run_on_function(function);
        expect(info.changed());
        expect(info.reduced_inst_count == 3u);
        expect(count_arith_op(function, ArithmeticOp::BINARY_MUL) == 1u);
        expect_valid(m);

        auto second = slsr_pass_run_on_function(function);
        expect(!second.changed());
        expect(count_arith_op(function, ArithmeticOp::BINARY_MUL) == 1u);
        expect_valid(m);
    };

    "slsr_additive_scaled_chain_reduces_multiplies"_test = [] {
        Module m;
        auto *function = m.create_callable(Type::of<uint32_t>());
        auto *base = function->create_value_argument(Type::of<uint32_t>());
        auto *y = function->create_value_argument(Type::of<uint32_t>());
        auto *stride = function->create_value_argument(Type::of<uint32_t>());
        auto *one = make_u32(m, 1u);
        auto *two = make_u32(m, 2u);
        auto *three = make_u32(m, 3u);
        auto *body = function->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *r0 = make_add(b, base, make_mul(b, y, stride, Type::of<uint32_t>()),
                            Type::of<uint32_t>());
        auto *y1 = make_add(b, y, one, Type::of<uint32_t>());
        auto *r1 = make_add(b, base,
                            make_mul(b, y1, stride, Type::of<uint32_t>()),
                            Type::of<uint32_t>());
        auto *y2 = make_add(b, y, two, Type::of<uint32_t>());
        auto *r2 = make_add(b, base,
                            make_mul(b, y2, stride, Type::of<uint32_t>()),
                            Type::of<uint32_t>());
        auto *y3 = make_add(b, y, three, Type::of<uint32_t>());
        auto *r3 = make_add(b, base,
                            make_mul(b, y3, stride, Type::of<uint32_t>()),
                            Type::of<uint32_t>());
        auto *sum = make_add(b, make_add(b, r0, r1, Type::of<uint32_t>()),
                             make_add(b, r2, r3, Type::of<uint32_t>()),
                             Type::of<uint32_t>());
        b.return_(sum);
        expect_valid(m);
        expect(count_arith_op(function, ArithmeticOp::BINARY_MUL) == 4u);

        auto info = slsr_pass_run_on_function(function);
        expect(info.changed());
        expect(info.reduced_inst_count == 3u);
        expect(count_arith_op(function, ArithmeticOp::BINARY_MUL) == 1u);
        expect_valid(m);
        auto second = slsr_pass_run_on_function(function);
        expect(!second.changed());
        expect_valid(m);
    };

    "slsr_constant_scaled_progression"_test = [] {
        Module m;
        auto *function = m.create_callable(Type::of<uint32_t>());
        auto *stride = function->create_value_argument(Type::of<uint32_t>());
        auto *one = make_u32(m, 1u);
        auto *two = make_u32(m, 2u);
        auto *three = make_u32(m, 3u);
        auto *four = make_u32(m, 4u);
        auto *body = function->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *m1 = make_mul(b, one, stride, Type::of<uint32_t>());
        auto *m2 = make_mul(b, two, stride, Type::of<uint32_t>());
        auto *m3 = make_mul(b, three, stride, Type::of<uint32_t>());
        auto *m4 = make_mul(b, four, stride, Type::of<uint32_t>());
        auto *sum = make_add(b, make_add(b, m1, m2, Type::of<uint32_t>()),
                             make_add(b, m3, m4, Type::of<uint32_t>()),
                             Type::of<uint32_t>());
        b.return_(sum);
        expect_valid(m);
        expect(count_arith_op(function, ArithmeticOp::BINARY_MUL) == 4u);

        auto info = slsr_pass_run_on_function(function);
        expect(info.changed());
        expect(info.reduced_inst_count == 4u);
        expect(count_arith_op(function, ArithmeticOp::BINARY_MUL) == 0u);
        expect_valid(m);
        auto second = slsr_pass_run_on_function(function);
        expect(!second.changed());
        expect_valid(m);
    };

    "slsr_negative_and_power_of_two_bumps"_test = [] {
        // Negative bump: (y - 1) * S -> D - S.
        {
            Module m;
            auto *function = m.create_callable(Type::of<uint32_t>());
            auto *y = function->create_value_argument(Type::of<uint32_t>());
            auto *stride = function->create_value_argument(Type::of<uint32_t>());
            auto *one = make_u32(m, 1u);
            auto *body = function->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *r0 = make_mul(b, y, stride, Type::of<uint32_t>());
            auto *ym1 = b.call(Type::of<uint32_t>(),
                               ArithmeticOp::BINARY_SUB, {y, one});
            auto *r1 = make_mul(b, ym1, stride, Type::of<uint32_t>());
            b.return_(make_add(b, r0, r1, Type::of<uint32_t>()));
            expect_valid(m);
            auto info = slsr_pass_run_on_function(function);
            expect(info.changed());
            expect(info.reduced_inst_count == 1u);
            expect(count_arith_op(function, ArithmeticOp::BINARY_MUL) == 1u);
            expect(r1->op() == ArithmeticOp::BINARY_SUB);
            expect(r1->operand(0u) == r0);
            expect(r1->operand(1u) == stride);
            expect_valid(m);
            auto second = slsr_pass_run_on_function(function);
            expect(!second.changed());
            expect_valid(m);
        }
        // Power-of-two bump: (y + 2) * S -> D + (S << 1).
        {
            Module m;
            auto *function = m.create_callable(Type::of<uint32_t>());
            auto *y = function->create_value_argument(Type::of<uint32_t>());
            auto *stride = function->create_value_argument(Type::of<uint32_t>());
            auto *two = make_u32(m, 2u);
            auto *body = function->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *r0 = make_mul(b, y, stride, Type::of<uint32_t>());
            auto *y2 = make_add(b, y, two, Type::of<uint32_t>());
            auto *r2 = make_mul(b, y2, stride, Type::of<uint32_t>());
            b.return_(make_add(b, r0, r2, Type::of<uint32_t>()));
            expect_valid(m);
            auto info = slsr_pass_run_on_function(function);
            expect(info.changed());
            expect(info.reduced_inst_count == 1u);
            expect(count_arith_op(function, ArithmeticOp::BINARY_MUL) == 1u);
            expect(r2->op() == ArithmeticOp::BINARY_ADD);
            expect(r2->operand(0u) == r0);
            auto *shift = r2->operand(1u);
            expect(shift->isa<ArithmeticInst>());
            if (shift->isa<ArithmeticInst>()) {
                auto *shl = static_cast<ArithmeticInst *>(shift);
                expect(shl->op() == ArithmeticOp::BINARY_SHIFT_LEFT);
                expect(shl->operand(0u) == stride);
                expect(is_u32_const(shl->operand(1u), 1u));
            }
            expect(count_arith_op(function,
                                  ArithmeticOp::BINARY_SHIFT_LEFT) == 1u);
            expect_valid(m);
            auto second = slsr_pass_run_on_function(function);
            expect(!second.changed());
            expect_valid(m);
        }
    };

    "slsr_wraparound_modulo_2_32_is_bit_exact"_test = [] {
        auto build = [](Module &m) -> CallableFunction * {
            auto *function = m.create_callable(Type::of<uint32_t>());
            auto *y = function->create_value_argument(Type::of<uint32_t>());
            auto *s = function->create_value_argument(Type::of<uint32_t>());
            auto *one = make_u32(m, 1u);
            auto *two = make_u32(m, 2u);
            auto *three = make_u32(m, 3u);
            auto *body = function->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *t0 = make_mul(b, y, s, Type::of<uint32_t>());
            auto *t1 = make_mul(b, make_add(b, y, one, Type::of<uint32_t>()),
                                s, Type::of<uint32_t>());
            auto *t2 = make_mul(b, make_add(b, y, two, Type::of<uint32_t>()),
                                s, Type::of<uint32_t>());
            auto *t3 = make_mul(b, make_add(b, y, three, Type::of<uint32_t>()),
                                s, Type::of<uint32_t>());
            auto *sum = make_add(b, make_add(b, t0, t1, Type::of<uint32_t>()),
                                 make_add(b, t2, t3, Type::of<uint32_t>()),
                                 Type::of<uint32_t>());
            b.return_(sum);
            return function;
        };
        Module before_module;
        auto *before_fn = build(before_module);
        expect_valid(before_module);
        Module after_module;
        auto *after_fn = build(after_module);
        expect_valid(after_module);
        auto info = slsr_pass_run_on_function(after_fn);
        expect(info.changed());
        expect(count_arith_op(after_fn, ArithmeticOp::BINARY_MUL) == 1u);
        expect_valid(after_module);

        auto *before_def = before_fn->definition();
        auto *after_def = after_fn->definition();
        luisa::vector<Value *> before_args;
        for (auto *arg : before_fn->arguments()) {
            before_args.emplace_back(arg);
        }
        luisa::vector<Value *> after_args;
        for (auto *arg : after_fn->arguments()) {
            after_args.emplace_back(arg);
        }
        expect(before_args.size() == 2u && after_args.size() == 2u);
        constexpr auto y_value = uint32_t{0xFFFFFFFFu};
        constexpr auto s_value = uint32_t{7u};
        uint32_t expected = 0u;
        for (uint32_t k = 0u; k < 4u; ++k) {
            expected += (y_value + k) * s_value;
        }
        expect_valid(before_module);
        auto *before_ret = static_cast<ReturnInst *>(
            before_def->body_block()->terminator());
        auto *after_ret = static_cast<ReturnInst *>(
            after_def->body_block()->terminator());
        auto before_value = eval_u32(before_ret->return_value(),
                                     before_args[0], y_value,
                                     before_args[1], s_value);
        auto after_value = eval_u32(after_ret->return_value(),
                                    after_args[0], y_value,
                                    after_args[1], s_value);
        expect(before_value == expected);
        expect(after_value == expected);
        expect(after_value == before_value);
    };

    "slsr_does_not_chain_across_coro_suspend"_test = [] {
        Module m;
        auto *callable = m.create_callable(nullptr);
        auto *y = callable->create_value_argument(Type::of<uint32_t>());
        auto *stride = callable->create_value_argument(Type::of<uint32_t>());
        auto *one = make_u32(m, 1u);
        auto *cond = m.create_constant_one(Type::of<bool>());
        auto *entry = callable->create_body_block();
        auto *suspend_block = callable->create_basic_block();
        auto *resume_block = callable->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *r0 = make_mul(b, y, stride, Type::of<uint32_t>());
        b.cond_br(cond, suspend_block, resume_block);
        b.set_insertion_point(suspend_block);
        b.coro_suspend(9u, "edge", nullptr);
        b.set_insertion_point(resume_block);
        b.coro_resume(9u, nullptr);
        auto *y1 = make_add(b, y, one, Type::of<uint32_t>());
        auto *r1 = make_mul(b, y1, stride, Type::of<uint32_t>());
        b.coro_terminate();
        static_cast<void>(r0);
        static_cast<void>(r1);
        expect_valid(m);

        auto info = slsr_pass_run_on_function(callable);
        expect(!info.changed());
        expect(info.reduced_inst_count == 0u);
        expect(count_arith_op(callable->definition(),
                              ArithmeticOp::BINARY_MUL) == 2u);
        expect_valid(m);
    };

    "slsr_does_not_chain_across_outer_loop_boundary"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *y = kernel->create_value_argument(Type::of<uint32_t>());
        auto *stride = kernel->create_value_argument(Type::of<uint32_t>());
        auto *cond = kernel->create_value_argument(Type::of<bool>());
        auto *one = make_u32(m, 1u);
        auto *entry = kernel->create_body_block();
        auto *header = kernel->create_basic_block();
        auto *loop_body = kernel->create_basic_block();
        auto *exit = kernel->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(header);
        b.set_insertion_point(header);
        auto *r0 = make_mul(b, y, stride, Type::of<uint32_t>());
        b.cond_br(cond, loop_body, exit);
        b.set_insertion_point(loop_body);
        b.br(header);
        b.set_insertion_point(exit);
        auto *y1 = make_add(b, y, one, Type::of<uint32_t>());
        auto *r1 = make_mul(b, y1, stride, Type::of<uint32_t>());
        b.return_void();
        static_cast<void>(r0);
        static_cast<void>(r1);
        expect_valid(m);

        auto info = slsr_pass_run_on_function(kernel);
        expect(!info.changed());
        expect(info.reduced_inst_count == 0u);
        expect(count_arith_op(kernel->definition(),
                              ArithmeticOp::BINARY_MUL) == 2u);
        expect_valid(m);
    };

    "slsr_cross_block_option_and_same_loop_chain"_test = [] {
        auto build = [](Module &m) -> CallableFunction * {
            auto *function = m.create_callable(Type::of<uint32_t>());
            auto *y = function->create_value_argument(Type::of<uint32_t>());
            auto *stride = function->create_value_argument(Type::of<uint32_t>());
            auto *one = make_u32(m, 1u);
            auto *entry = function->create_body_block();
            auto *second = function->create_basic_block();
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *r0 = make_mul(b, y, stride, Type::of<uint32_t>());
            b.br(second);
            b.set_insertion_point(second);
            auto *y1 = make_add(b, y, one, Type::of<uint32_t>());
            auto *r1 = make_mul(b, y1, stride, Type::of<uint32_t>());
            b.return_(make_add(b, r0, r1, Type::of<uint32_t>()));
            return function;
        };
        {
            Module m;
            auto *function = build(m);
            expect_valid(m);
            auto info = slsr_pass_run_on_function(function);
            expect(info.changed());
            expect(count_arith_op(function, ArithmeticOp::BINARY_MUL) == 1u);
            expect_valid(m);
        }
        {
            Module m;
            auto *function = build(m);
            expect_valid(m);
            auto info = slsr_pass_run_on_function(
                function, SLSROptions{.allow_cross_block_same_loop = false});
            expect(!info.changed());
            expect(count_arith_op(function, ArithmeticOp::BINARY_MUL) == 2u);
            expect_valid(m);
        }
    };

    "slsr_does_not_cross_static_cast"_test = [] {
        Module m;
        auto *function = m.create_callable(Type::of<uint64_t>());
        auto *y = function->create_value_argument(Type::of<uint32_t>());
        auto *stride = function->create_value_argument(Type::of<uint64_t>());
        auto *one = make_u32(m, 1u);
        auto *body = function->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *u0 = b.static_cast_(Type::of<uint64_t>(), y);
        auto *r0 = make_mul(b, u0, stride, Type::of<uint64_t>());
        auto *y1 = make_add(b, y, one, Type::of<uint32_t>());
        auto *u1 = b.static_cast_(Type::of<uint64_t>(), y1);
        auto *r1 = make_mul(b, u1, stride, Type::of<uint64_t>());
        b.return_(make_add(b, r0, r1, Type::of<uint64_t>()));
        expect_valid(m);

        auto info = slsr_pass_run_on_function(function);
        expect(!info.changed());
        expect(info.reduced_inst_count == 0u);
        expect(count_arith_op(function, ArithmeticOp::BINARY_MUL) == 2u);
        expect(static_cast<CastInst *>(u1)->value() == y1);
        expect_valid(m);
    };

    "slsr_structured_cfg_fails_closed"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *y = kernel->create_value_argument(Type::of<uint32_t>());
        auto *stride = kernel->create_value_argument(Type::of<uint32_t>());
        auto *one = make_u32(m, 1u);
        auto *cond = m.create_constant_one(Type::of<bool>());
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *loop = b.loop();
        auto *prepare = loop->create_prepare_block();
        auto *loop_body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *merge = loop->create_merge_block();
        b.set_insertion_point(prepare);
        b.cond_br(cond, loop_body, merge);
        b.set_insertion_point(loop_body);
        auto *r0 = make_mul(b, y, stride, Type::of<uint32_t>());
        auto *y1 = make_add(b, y, one, Type::of<uint32_t>());
        auto *r1 = make_mul(b, y1, stride, Type::of<uint32_t>());
        b.br(update);
        b.set_insertion_point(update);
        b.cond_br(cond, prepare, merge);
        b.set_insertion_point(merge);
        b.return_void();
        static_cast<void>(r0);
        static_cast<void>(r1);
        expect_valid(m);
        auto before = count_instructions(kernel->definition());

        auto info = slsr_pass_run_on_function(kernel);
        expect(!info.changed());
        expect(info.reduced_inst_count == 0u);
        expect(count_arith_op(kernel->definition(),
                              ArithmeticOp::BINARY_MUL) == 2u);
        expect(count_instructions(kernel->definition()) == before);
        expect_valid(m);
    };

    "slsr_options_gate_shift_and_multi_use_terms"_test = [] {
        // Single-use ADD_STRIDE remains enabled.
        {
            Module m;
            auto *function = m.create_callable(Type::of<uint32_t>());
            auto *base = function->create_value_argument(Type::of<uint32_t>());
            auto *y = function->create_value_argument(Type::of<uint32_t>());
            auto *stride = function->create_value_argument(Type::of<uint32_t>());
            auto *one = make_u32(m, 1u);
            auto *body = function->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *m0 = make_mul(b, y, stride, Type::of<uint32_t>());
            auto *r0 = make_add(b, base, m0, Type::of<uint32_t>());
            auto *y1 = make_add(b, y, one, Type::of<uint32_t>());
            auto *term1 = make_mul(b, y1, stride, Type::of<uint32_t>());
            auto *r1 = make_add(b, base, term1, Type::of<uint32_t>());
            b.return_(make_add(b, r0, r1, Type::of<uint32_t>()));
            expect_valid(m);

            auto info = slsr_pass_run_on_function(
                function, SLSROptions{.allow_shift_rewrite = false,
                                      .require_single_use_term = true});
            expect(info.changed());
            expect(info.reduced_inst_count == 1u);
            // The single-use multiply term is rewritten to `m0 + stride`.
            expect(term1->op() == ArithmeticOp::BINARY_ADD);
            expect(term1->operand(0u) == m0);
            expect(term1->operand(1u) == stride);
            expect(count_arith_op(function->definition(),
                                  ArithmeticOp::BINARY_MUL) == 1u);
            expect_valid(m);
        }
        // Power-of-two bump (ADD_SHIFT) is skipped when shift rewrites are off.
        {
            Module m;
            auto *function = m.create_callable(Type::of<uint32_t>());
            auto *y = function->create_value_argument(Type::of<uint32_t>());
            auto *stride = function->create_value_argument(Type::of<uint32_t>());
            auto *two = make_u32(m, 2u);
            auto *body = function->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *r0 = make_mul(b, y, stride, Type::of<uint32_t>());
            auto *y2 = make_add(b, y, two, Type::of<uint32_t>());
            auto *r2 = make_mul(b, y2, stride, Type::of<uint32_t>());
            b.return_(make_add(b, r0, r2, Type::of<uint32_t>()));
            expect_valid(m);

            auto info = slsr_pass_run_on_function(
                function, SLSROptions{.allow_shift_rewrite = false,
                                      .require_single_use_term = true});
            expect(!info.changed());
            expect(info.reduced_inst_count == 0u);
            expect(r2->op() == ArithmeticOp::BINARY_MUL);
            expect(count_arith_op(function->definition(),
                                  ArithmeticOp::BINARY_MUL) == 2u);
            expect(count_arith_op(function->definition(),
                                  ArithmeticOp::BINARY_SHIFT_LEFT) == 0u);
            expect_valid(m);
        }
        // Multi-use term is not rewritten when single-use is required, while
        // the single-use variant still rewrites (via ADD_STRIDE).
        {
            auto build = [](Module &m, bool multi_use) -> CallableFunction * {
                auto *function = m.create_callable(Type::of<uint32_t>());
                auto *base = function->create_value_argument(Type::of<uint32_t>());
                auto *y = function->create_value_argument(Type::of<uint32_t>());
                auto *zero = make_u32(m, 0u);
                auto *body = function->create_body_block();
                XIRBuilder b;
                b.set_insertion_point(body);
                auto *shl = b.call(Type::of<uint32_t>(),
                                   ArithmeticOp::BINARY_SHIFT_LEFT,
                                   {y, zero});
                auto *add = make_add(b, base, shl, Type::of<uint32_t>());
                if (multi_use) {
                    auto *extra = make_add(b, shl, base, Type::of<uint32_t>());
                    auto *inner = make_add(b, add, extra, Type::of<uint32_t>());
                    b.return_(inner);
                } else {
                    b.return_(add);
                }
                return function;
            };
            Module multi_m;
            auto *multi_fn = build(multi_m, true);
            expect_valid(multi_m);
            auto multi_info = slsr_pass_run_on_function(
                multi_fn, SLSROptions{.allow_shift_rewrite = false,
                                      .require_single_use_term = true});
            expect(!multi_info.changed());
            expect(multi_info.reduced_inst_count == 0u);
            expect(count_arith_op(multi_fn->definition(),
                                  ArithmeticOp::BINARY_SHIFT_LEFT) == 1u);
            expect_valid(multi_m);

            Module single_m;
            auto *single_fn = build(single_m, false);
            expect_valid(single_m);
            auto single_info = slsr_pass_run_on_function(
                single_fn, SLSROptions{.allow_shift_rewrite = false,
                                       .require_single_use_term = true});
            expect(single_info.changed());
            expect(single_info.reduced_inst_count == 1u);
            expect(count_arith_op(single_fn->definition(),
                                  ArithmeticOp::BINARY_SHIFT_LEFT) == 0u);
            expect_valid(single_m);
        }
        // Single-use constant bump (ADD_CONST) remains enabled.
        {
            Module m;
            auto *function = m.create_callable(Type::of<uint32_t>());
            auto *y = function->create_value_argument(Type::of<uint32_t>());
            auto *two = make_u32(m, 2u);
            auto *four = make_u32(m, 4u);
            auto *body = function->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *m0 = make_mul(b, y, four, Type::of<uint32_t>());
            auto *y2 = make_add(b, y, two, Type::of<uint32_t>());
            auto *m2 = make_mul(b, y2, four, Type::of<uint32_t>());
            b.return_(make_add(b, m0, m2, Type::of<uint32_t>()));
            expect_valid(m);

            auto info = slsr_pass_run_on_function(
                function, SLSROptions{.allow_shift_rewrite = false,
                                      .require_single_use_term = true});
            expect(info.changed());
            expect(info.reduced_inst_count == 1u);
            expect(m2->op() == ArithmeticOp::BINARY_ADD);
            expect(m2->operand(0u) == m0);
            expect(is_u32_const(m2->operand(1u), 8u));
            expect_valid(m);
        }
        // COLLAPSE remains enabled even with single-use-term filtering.
        {
            Module m;
            auto *function = m.create_callable(Type::of<uint32_t>());
            auto *stride = function->create_value_argument(Type::of<uint32_t>());
            auto *one = make_u32(m, 1u);
            auto *body = function->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *mul = make_mul(b, one, stride, Type::of<uint32_t>());
            auto *ret = b.return_(mul);
            expect_valid(m);

            auto info = slsr_pass_run_on_function(
                function, SLSROptions{.allow_shift_rewrite = false,
                                      .require_single_use_term = true});
            expect(info.changed());
            expect(info.reduced_inst_count == 1u);
            expect(ret->return_value() == stride);
            expect(count_arith_op(function->definition(),
                                  ArithmeticOp::BINARY_MUL) == 0u);
            expect_valid(m);
        }
    };
}

void reg_nary_reassociate() {

    "nary_reassociate_dominating_add_and_mul"_test = [] {
        // ADD: ((a + b) + c) with dominating (a + c) -> (a + c) + b.
        {
            Module m;
            auto *function = m.create_callable(Type::of<uint32_t>());
            auto *a = function->create_value_argument(Type::of<uint32_t>());
            auto *b = function->create_value_argument(Type::of<uint32_t>());
            auto *c = function->create_value_argument(Type::of<uint32_t>());
            auto *body = function->create_body_block();
            XIRBuilder xb;
            xb.set_insertion_point(body);
            auto *dominant = make_add(xb, a, c, Type::of<uint32_t>());
            auto *inner = make_add(xb, a, b, Type::of<uint32_t>());
            auto *target = make_add(xb, inner, c, Type::of<uint32_t>());
            xb.return_(target);
            expect_valid(m);
            expect(count_arith_op(function, ArithmeticOp::BINARY_ADD) == 3u);

            auto info = nary_reassociate_pass_run_on_function(function);
            expect(info.changed());
            expect(info.reassociated_inst_count == 1u);
            expect(target->operand(0u) == dominant);
            expect(target->operand(1u) == b);
            expect(count_arith_op(function, ArithmeticOp::BINARY_ADD) == 2u);
            expect_valid(m);
            auto second = nary_reassociate_pass_run_on_function(function);
            expect(!second.changed());
            expect_valid(m);
        }
        // MUL: ((a * b) * c) with dominating (a * c) -> (a * c) * b.
        {
            Module m;
            auto *function = m.create_callable(Type::of<uint32_t>());
            auto *a = function->create_value_argument(Type::of<uint32_t>());
            auto *b = function->create_value_argument(Type::of<uint32_t>());
            auto *c = function->create_value_argument(Type::of<uint32_t>());
            auto *body = function->create_body_block();
            XIRBuilder xb;
            xb.set_insertion_point(body);
            auto *dominant = make_mul(xb, a, c, Type::of<uint32_t>());
            auto *inner = make_mul(xb, a, b, Type::of<uint32_t>());
            auto *target = make_mul(xb, inner, c, Type::of<uint32_t>());
            xb.return_(target);
            expect_valid(m);
            expect(count_arith_op(function, ArithmeticOp::BINARY_MUL) == 3u);

            auto info = nary_reassociate_pass_run_on_function(function);
            expect(info.changed());
            expect(info.reassociated_inst_count == 1u);
            expect(target->operand(0u) == dominant);
            expect(target->operand(1u) == b);
            expect(count_arith_op(function, ArithmeticOp::BINARY_MUL) == 2u);
            expect_valid(m);
            auto second = nary_reassociate_pass_run_on_function(function);
            expect(!second.changed());
            expect_valid(m);
        }
    };

    "nary_reassociate_two_level_add_of_mul_distribution"_test = [] {
        // (a + 1) * c with dominating a * c -> (a * c) + c.
        {
            Module m;
            auto *function = m.create_callable(Type::of<uint32_t>());
            auto *a = function->create_value_argument(Type::of<uint32_t>());
            auto *c = function->create_value_argument(Type::of<uint32_t>());
            auto *one = make_u32(m, 1u);
            auto *body = function->create_body_block();
            XIRBuilder xb;
            xb.set_insertion_point(body);
            auto *ac = make_mul(xb, a, c, Type::of<uint32_t>());
            auto *a1 = make_add(xb, a, one, Type::of<uint32_t>());
            auto *target = make_mul(xb, a1, c, Type::of<uint32_t>());
            xb.return_(target);
            expect_valid(m);
            expect(count_arith_op(function, ArithmeticOp::BINARY_MUL) == 2u);

            auto info = nary_reassociate_pass_run_on_function(function);
            expect(info.changed());
            expect(info.reassociated_inst_count == 1u);
            expect(target->op() == ArithmeticOp::BINARY_ADD);
            expect((target->operand(0u) == ac && target->operand(1u) == c) ||
                   (target->operand(0u) == c && target->operand(1u) == ac));
            expect(count_arith_op(function, ArithmeticOp::BINARY_MUL) == 1u);
            expect_valid(m);
            auto second = nary_reassociate_pass_run_on_function(function);
            expect(!second.changed());
            expect_valid(m);
        }
        // (a + b) * c with dominating a*c and b*c -> (a*c) + (b*c).
        {
            Module m;
            auto *function = m.create_callable(Type::of<uint32_t>());
            auto *a = function->create_value_argument(Type::of<uint32_t>());
            auto *b = function->create_value_argument(Type::of<uint32_t>());
            auto *c = function->create_value_argument(Type::of<uint32_t>());
            auto *body = function->create_body_block();
            XIRBuilder xb;
            xb.set_insertion_point(body);
            auto *ac = make_mul(xb, a, c, Type::of<uint32_t>());
            auto *bc = make_mul(xb, b, c, Type::of<uint32_t>());
            auto *ab = make_add(xb, a, b, Type::of<uint32_t>());
            auto *target = make_mul(xb, ab, c, Type::of<uint32_t>());
            xb.return_(target);
            expect_valid(m);
            expect(count_arith_op(function, ArithmeticOp::BINARY_MUL) == 3u);

            auto info = nary_reassociate_pass_run_on_function(function);
            expect(info.changed());
            expect(info.reassociated_inst_count == 1u);
            expect(target->op() == ArithmeticOp::BINARY_ADD);
            expect((target->operand(0u) == ac && target->operand(1u) == bc) ||
                   (target->operand(0u) == bc && target->operand(1u) == ac));
            expect(count_arith_op(function, ArithmeticOp::BINARY_MUL) == 2u);
            expect(count_arith_op(function, ArithmeticOp::BINARY_ADD) == 1u);
            expect_valid(m);
            auto second = nary_reassociate_pass_run_on_function(function);
            expect(!second.changed());
            expect_valid(m);
        }
    };

    "nary_reassociate_fp_requires_fast_math"_test = [] {
        auto build = [](Module &m) -> CallableFunction * {
            auto *function = m.create_callable(Type::of<float>());
            auto *a = function->create_value_argument(Type::of<float>());
            auto *b = function->create_value_argument(Type::of<float>());
            auto *c = function->create_value_argument(Type::of<float>());
            auto *body = function->create_body_block();
            XIRBuilder xb;
            xb.set_insertion_point(body);
            auto *dominant = make_add(xb, a, c, Type::of<float>());
            auto *inner = make_add(xb, a, b, Type::of<float>());
            auto *target = make_add(xb, inner, c, Type::of<float>());
            xb.return_(target);
            static_cast<void>(dominant);
            return function;
        };
        {
            Module m;
            auto *function = build(m);
            expect_valid(m);
            auto info = nary_reassociate_pass_run_on_function(
                function, NaryReassociateOptions{.enable_fast_math = false});
            expect(!info.changed());
            expect(count_arith_op(function, ArithmeticOp::BINARY_ADD) == 3u);
            expect_valid(m);
        }
        {
            Module m;
            auto *function = build(m);
            expect_valid(m);
            auto info = nary_reassociate_pass_run_on_function(
                function, NaryReassociateOptions{.enable_fast_math = true});
            expect(info.changed());
            expect(info.reassociated_inst_count == 1u);
            expect(count_arith_op(function, ArithmeticOp::BINARY_ADD) == 2u);
            expect_valid(m);
            auto second = nary_reassociate_pass_run_on_function(
                function, NaryReassociateOptions{.enable_fast_math = true});
            expect(!second.changed());
            expect_valid(m);
        }
    };

    "nary_reassociate_does_not_reuse_across_coro_suspend"_test = [] {
        Module m;
        auto *callable = m.create_callable(nullptr);
        auto *a = callable->create_value_argument(Type::of<uint32_t>());
        auto *b = callable->create_value_argument(Type::of<uint32_t>());
        auto *c = callable->create_value_argument(Type::of<uint32_t>());
        auto *cond = m.create_constant_one(Type::of<bool>());
        auto *entry = callable->create_body_block();
        auto *suspend_block = callable->create_basic_block();
        auto *resume_block = callable->create_basic_block();
        XIRBuilder xb;
        xb.set_insertion_point(entry);
        auto *dominant = make_add(xb, a, c, Type::of<uint32_t>());
        xb.cond_br(cond, suspend_block, resume_block);
        xb.set_insertion_point(suspend_block);
        xb.coro_suspend(9u, "edge", nullptr);
        xb.set_insertion_point(resume_block);
        xb.coro_resume(9u, nullptr);
        auto *inner = make_add(xb, a, b, Type::of<uint32_t>());
        auto *target = make_add(xb, inner, c, Type::of<uint32_t>());
        xb.coro_terminate();
        static_cast<void>(dominant);
        static_cast<void>(target);
        expect_valid(m);
        expect(count_arith_op(callable->definition(),
                              ArithmeticOp::BINARY_ADD) == 3u);

        auto info = nary_reassociate_pass_run_on_function(callable);
        expect(!info.changed());
        expect(info.reassociated_inst_count == 0u);
        expect(target->operand(0u) == inner);
        expect(target->operand(1u) == c);
        expect(count_arith_op(callable->definition(),
                              ArithmeticOp::BINARY_ADD) == 3u);
        expect_valid(m);
    };
}

void reg_combined_address_strength_reduction() {

    "combined_stencil_taps_share_base_and_reduce_multiplies"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *y = kernel->create_value_argument(Type::of<uint32_t>());
        auto *x = kernel->create_value_argument(Type::of<uint32_t>());
        auto *buffer =
            kernel->create_resource_argument(Type::buffer(Type::of<float>()));
        auto *zero = make_u32(m, 0u);
        auto *one = make_u32(m, 1u);
        auto *sixteen = make_u32(m, 16u);
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);

        auto emit_tap = [&](uint32_t cy, uint32_t cx) noexcept {
            auto *cy_const = cy == 0u ? zero : one;
            auto *cx_const = cx == 0u ? zero : one;
            auto *yy = make_add(b, y, cy_const, Type::of<uint32_t>());
            auto *row = make_mul(b, yy, sixteen, Type::of<uint32_t>());
            auto *xx = make_add(b, x, cx_const, Type::of<uint32_t>());
            auto *index = make_add(b, row, xx, Type::of<uint32_t>());
            return b.call(Type::of<float>(), ResourceReadOp::BUFFER_READ,
                          {buffer, index});
        };
        auto *read00 = emit_tap(0u, 0u);
        auto *read01 = emit_tap(0u, 1u);
        auto *read10 = emit_tap(1u, 0u);
        auto *read11 = emit_tap(1u, 1u);
        auto *sum0 = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD,
                            {read00, read01});
        auto *sum1 = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD,
                            {read10, read11});
        auto *total = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD,
                             {sum0, sum1});
        auto *sink = b.alloca_local(Type::of<float>());
        b.store(sink, total);
        b.return_void();
        expect_valid(m);
        expect(count_arith_op(kernel->definition(),
                              ArithmeticOp::BINARY_MUL) == 4u);

        auto separate_info =
            separate_const_offset_from_gep_pass_run_on_function(kernel);
        expect(separate_info.changed());
        expect(separate_info.separated_index_count == 4u);
        expect_valid(m);
        auto cse_info = early_cse_pass_run_on_function(kernel);
        expect(cse_info.eliminated_inst_count > 0u);
        auto slsr_info = slsr_pass_run_on_function(kernel);
        expect(slsr_info.changed());
        auto nary_info = nary_reassociate_pass_run_on_function(kernel);
        expect(nary_info.reassociated_inst_count == 0u ||
               nary_info.changed());
        static_cast<void>(gvn_pass_run_on_module(&m));
        expect_valid(m);

        // All four taps share one identical variadic base after CSE and SLSR,
        // and the repeated y * 16 multiplies have been reduced away (either
        // shared to one multiply or strength-reduced to a shift by SLSR).
        expect(count_arith_op_in_block(body, ArithmeticOp::BINARY_MUL) <= 1u);
        luisa::vector<ResourceReadInst *> reads;
        for (auto *inst : body->instructions()) {
            if (inst->isa<ResourceReadInst>()) {
                reads.emplace_back(static_cast<ResourceReadInst *>(inst));
            }
        }
        expect(reads.size() == 4u);
        if (reads.size() == 4u) {
            Value *shared_base = nullptr;
            uint32_t expected_offsets[4] = {0u, 1u, 16u, 17u};
            auto matches_shared_base = [&](Value *base) noexcept {
                if (is_add_of_mul_and_value(base, 16u, y, x)) { return true; }
                if (base == nullptr || !base->isa<ArithmeticInst>()) {
                    return false;
                }
                auto *add = static_cast<ArithmeticInst *>(base);
                if (add->op() != ArithmeticOp::BINARY_ADD ||
                    add->operand_count() != 2u) {
                    return false;
                }
                auto matches_shift = [&](Value *candidate) noexcept {
                    if (candidate == nullptr ||
                        !candidate->isa<ArithmeticInst>()) {
                        return false;
                    }
                    auto *shl = static_cast<ArithmeticInst *>(candidate);
                    return shl->op() == ArithmeticOp::BINARY_SHIFT_LEFT &&
                           shl->operand_count() == 2u &&
                           shl->operand(0u) == y &&
                           is_u32_const(shl->operand(1u), 4u);
                };
                return (matches_shift(add->operand(0u)) &&
                        add->operand(1u) == x) ||
                       (matches_shift(add->operand(1u)) &&
                        add->operand(0u) == x);
            };
            for (size_t i = 0u; i < reads.size(); ++i) {
                uint32_t offset = 0u;
                auto *base = strip_u32_const_add(reads[i]->operand(1u), offset);
                expect(offset == expected_offsets[i]);
                expect(matches_shared_base(base));
                if (shared_base == nullptr) {
                    shared_base = base;
                } else {
                    expect(base == shared_base);
                }
            }
        }
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    reg_separate_const_offset();
    reg_slsr();
    reg_nary_reassociate();
    reg_combined_address_strength_reduction();
    return 0;
}
