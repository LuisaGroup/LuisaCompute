#include "ut/ut.hpp"

#include <luisa/ast/type.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/alias_analysis.h>
#include <luisa/xir/passes/cost_model.h>
#include <luisa/xir/passes/load_store_vectorizer.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/verifier.h>

#include <array>
#include <cmath>
#include <limits>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

template<typename T>
[[nodiscard]] Constant *make_constant(Module &m, T value) noexcept {
    return m.create_constant(Type::of<T>(), &value);
}

[[nodiscard]] Constant *make_u32(Module &m, uint32_t value) noexcept {
    return make_constant<uint32_t>(m, value);
}

[[nodiscard]] Constant *make_u64(Module &m, uint64_t value) noexcept {
    return make_constant<uint64_t>(m, value);
}

[[nodiscard]] Value *shift_left(
    XIRBuilder &b, Module &m, Value *value, uint32_t shift,
    const Type *type = nullptr) noexcept {
    auto *t = type == nullptr ? value->type() : type;
    auto *amount = t == Type::of<uint64_t>() ?
                       make_constant<uint64_t>(m, shift) :
                       make_u32(m, shift);
    return b.call(t, ArithmeticOp::BINARY_SHIFT_LEFT, {value, amount});
}

[[nodiscard]] Value *add_offset(
    XIRBuilder &b, Module &m, Value *base, uint32_t offset,
    const Type *type = nullptr) noexcept {
    if (offset == 0u) { return base; }
    auto *t = type == nullptr ? base->type() : type;
    auto *constant = t == Type::of<uint64_t>() ?
                         make_constant<uint64_t>(m, offset) :
                         make_u32(m, offset);
    return b.call(t, ArithmeticOp::BINARY_ADD, {base, constant});
}

[[nodiscard]] ResourceReadInst *byte_read(
    XIRBuilder &b, Value *buffer, Value *offset,
    const Type *type) noexcept {
    return b.call(type, ResourceReadOp::BYTE_BUFFER_READ,
                  {buffer, offset});
}

[[nodiscard]] ResourceWriteInst *byte_write(
    XIRBuilder &b, Value *buffer, Value *offset, Value *value) noexcept {
    return b.call(ResourceWriteOp::BYTE_BUFFER_WRITE,
                  {buffer, offset, value});
}

[[nodiscard]] luisa::vector<Instruction *> snapshot_instructions(
    BasicBlock *block) noexcept {
    luisa::vector<Instruction *> result;
    for (auto *inst : block->instructions()) { result.emplace_back(inst); }
    return result;
}

void expect_valid(Module &m) noexcept {
    auto verification = xir_verify_module(&m);
    expect(verification.succeeded())
        << (verification.errors.empty() ? "unknown XIR verification error" :
                                          verification.errors.front().message.c_str());
}

[[nodiscard]] uint32_t count_vector_reads(
    BasicBlock *block, const Type *vector_type) noexcept {
    auto count = 0u;
    for (auto *inst : block->instructions()) {
        if (inst->isa<ResourceReadInst>()) {
            auto *read = static_cast<ResourceReadInst *>(inst);
            if (read->type() == vector_type) { ++count; }
        }
    }
    return count;
}

[[nodiscard]] uint32_t count_scalar_reads(
    BasicBlock *block, const Type *element_type) noexcept {
    auto count = 0u;
    for (auto *inst : block->instructions()) {
        if (inst->isa<ResourceReadInst>()) {
            auto *read = static_cast<ResourceReadInst *>(inst);
            if (read->type() == element_type) { ++count; }
        }
    }
    return count;
}

[[nodiscard]] uint32_t count_arithmetic_op(
    BasicBlock *block, ArithmeticOp op) noexcept {
    auto count = 0u;
    for (auto *inst : block->instructions()) {
        if (inst->isa<ArithmeticInst>() &&
            static_cast<ArithmeticInst *>(inst)->op() == op) {
            ++count;
        }
    }
    return count;
}

[[nodiscard]] uint32_t count_bitwise_casts(BasicBlock *block) noexcept {
    auto count = 0u;
    for (auto *inst : block->instructions()) {
        if (inst->isa<CastInst>() &&
            static_cast<CastInst *>(inst)->op() == CastOp::BITWISE_CAST) {
            ++count;
        }
    }
    return count;
}

[[nodiscard]] uint32_t count_loads_with_type(
    BasicBlock *block, const Type *type) noexcept {
    auto count = 0u;
    for (auto *inst : block->instructions()) {
        if (inst->isa<LoadInst>() &&
            static_cast<LoadInst *>(inst)->type() == type) {
            ++count;
        }
    }
    return count;
}

[[nodiscard]] uint32_t count_stores_with_value_type(
    BasicBlock *block, const Type *type) noexcept {
    auto count = 0u;
    for (auto *inst : block->instructions()) {
        if (inst->isa<StoreInst>()) {
            if (static_cast<StoreInst *>(inst)->value()->type() == type) {
                ++count;
            }
        } else if (inst->isa<ResourceWriteInst>()) {
            auto *write = static_cast<ResourceWriteInst *>(inst);
            switch (write->op()) {
                case ResourceWriteOp::BYTE_BUFFER_WRITE:
                case ResourceWriteOp::BYTE_BUFFER_VOLATILE_WRITE:
                case ResourceWriteOp::BINDLESS_BYTE_BUFFER_WRITE:
                case ResourceWriteOp::DEVICE_ADDRESS_WRITE:
                    if (write->operand(write->operand_count() - 1u)
                            ->type() == type) {
                        ++count;
                    }
                    break;
                default: break;
            }
        }
    }
    return count;
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    "dynamic_aligned_base_loads_coalesce_to_float4"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(nullptr));
        auto *arg = k->create_value_argument(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *base = shift_left(b, m, arg, 4u);
        luisa::vector<ResourceReadInst *> reads;
        for (uint32_t offset = 0u; offset < 16u; offset += 4u) {
            reads.emplace_back(byte_read(
                b, buffer, add_offset(b, m, base, offset),
                Type::of<float>()));
        }
        Value *sum = reads[0];
        for (auto i = 1u; i < reads.size(); ++i) {
            sum = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD,
                         {sum, reads[i]});
        }
        b.return_void();
        expect_valid(m);

        auto info = load_store_vectorizer_pass_run_on_function(k);
        expect(info.changed());
        expect(info.vectorized_load_group_count == 1u);
        expect(info.merged_load_count == 4u);
        expect(info.vectorized_store_group_count == 0u);
        expect(info.merged_store_count == 0u);
        expect(count_vector_reads(body, Type::of<float4>()) == 1u);
        expect(count_scalar_reads(body, Type::of<float>()) == 0u);
        expect(count_arithmetic_op(body, ArithmeticOp::EXTRACT) == 4u);
        expect_valid(m);

        auto second = load_store_vectorizer_pass_run_on_function(k);
        expect(!second.changed()) << "the vectorizer must be idempotent";
        expect_valid(m);
    };

    "dynamic_aligned_base_writes_coalesce_to_float4"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(nullptr));
        auto *arg = k->create_value_argument(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *base = shift_left(b, m, arg, 4u);
        for (uint32_t lane = 0u; lane < 4u; ++lane) {
            auto *value = make_constant<float>(
                m, static_cast<float>(lane + 1u));
            byte_write(b, buffer,
                       add_offset(b, m, base, lane * 4u), value);
        }
        b.return_void();
        expect_valid(m);

        auto info = load_store_vectorizer_pass_run_on_function(k);
        expect(info.changed());
        expect(info.vectorized_store_group_count == 1u);
        expect(info.merged_store_count == 4u);
        expect(info.vectorized_load_group_count == 0u);
        auto vector_write_count = 0u;
        for (auto *inst : body->instructions()) {
            if (inst->isa<ResourceWriteInst>()) {
                auto *write = static_cast<ResourceWriteInst *>(inst);
                expect(write->op() == ResourceWriteOp::BYTE_BUFFER_WRITE);
                expect(write->operand(2u)->type() == Type::of<float4>());
                expect(write->operand(0u) == buffer);
                ++vector_write_count;
            }
        }
        expect(vector_write_count == 1u);
        expect(count_arithmetic_op(body, ArithmeticOp::AGGREGATE) == 1u);
        expect_valid(m);
    };

    "bit_or_disjoint_offsets_coalesce"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(nullptr));
        auto *arg = k->create_value_argument(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *base = shift_left(b, m, arg, 4u);
        luisa::vector<ResourceReadInst *> reads;
        for (uint32_t offset : {0u, 4u, 8u, 12u}) {
            auto *index = offset == 0u ?
                              base :
                              b.call(Type::of<uint32_t>(),
                                     ArithmeticOp::BINARY_BIT_OR,
                                     {base, make_u32(m, offset)});
            reads.emplace_back(byte_read(b, buffer, index, Type::of<float>()));
        }
        static_cast<void>(reads);
        b.return_void();
        expect_valid(m);

        auto info = load_store_vectorizer_pass_run_on_function(k);
        expect(info.vectorized_load_group_count == 1u);
        expect(info.merged_load_count == 4u);
        expect(count_vector_reads(body, Type::of<float4>()) == 1u);
        expect_valid(m);
    };

    "unaligned_dynamic_base_does_not_coalesce"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(nullptr));
        auto *arg = k->create_value_argument(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *base = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_MUL,
                            {arg, make_u32(m, 4u)});
        for (uint32_t offset = 0u; offset < 16u; offset += 4u) {
            static_cast<void>(byte_read(
                b, buffer, add_offset(b, m, base, offset),
                Type::of<float>()));
        }
        b.return_void();
        auto before = snapshot_instructions(body);
        expect_valid(m);

        auto info = load_store_vectorizer_pass_run_on_function(k);
        expect(!info.changed());
        expect(snapshot_instructions(body) == before);
        expect(count_scalar_reads(body, Type::of<float>()) == 4u);
        expect_valid(m);
    };

    "assume_unlocks_16b_coalescing_and_order_matters"_test = [] {
        {
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(Type::buffer(nullptr));
            auto *base = k->create_value_argument(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *masked = b.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
                {base, make_u32(m, 15u)});
            auto *condition = b.call(
                Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                {masked, make_u32(m, 0u)});
            b.assume_(condition);
            for (uint32_t offset = 0u; offset < 16u; offset += 4u) {
                static_cast<void>(byte_read(
                    b, buffer, add_offset(b, m, base, offset),
                    Type::of<float>()));
            }
            b.return_void();
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(k);
            expect(info.vectorized_load_group_count == 1u);
            expect(info.merged_load_count == 4u);
            expect(count_vector_reads(body, Type::of<float4>()) == 1u);
            expect_valid(m);
        }
        {
            // The assume comes after the loads: it must not apply retroactively.
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(Type::buffer(nullptr));
            auto *base = k->create_value_argument(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            for (uint32_t offset = 0u; offset < 16u; offset += 4u) {
                static_cast<void>(byte_read(
                    b, buffer, add_offset(b, m, base, offset),
                    Type::of<float>()));
            }
            auto *masked = b.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
                {base, make_u32(m, 15u)});
            auto *condition = b.call(
                Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                {masked, make_u32(m, 0u)});
            b.assume_(condition);
            b.return_void();
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(k);
            expect(!info.changed());
            expect(count_scalar_reads(body, Type::of<float>()) == 4u);
            expect_valid(m);
        }
        {
            // A branch-local assume does not dominate sibling loads.
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(Type::buffer(nullptr));
            auto *base = k->create_value_argument(Type::of<uint32_t>());
            auto *condition = k->create_value_argument(Type::of<bool>());
            auto *entry = k->create_body_block();
            auto *true_block = k->create_basic_block();
            auto *false_block = k->create_basic_block();
            auto *merge = k->create_basic_block();
            XIRBuilder b;
            b.set_insertion_point(entry);
            b.cond_br(condition, true_block, false_block);
            b.set_insertion_point(true_block);
            auto *masked = b.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
                {base, make_u32(m, 15u)});
            auto *assume_condition = b.call(
                Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                {masked, make_u32(m, 0u)});
            b.assume_(assume_condition);
            b.br(merge);
            b.set_insertion_point(false_block);
            for (uint32_t offset = 0u; offset < 16u; offset += 4u) {
                static_cast<void>(byte_read(
                    b, buffer, add_offset(b, m, base, offset),
                    Type::of<float>()));
            }
            b.br(merge);
            b.set_insertion_point(merge);
            b.return_void();
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(k);
            expect(!info.changed());
            expect(count_scalar_reads(false_block, Type::of<float>()) == 4u);
            expect_valid(m);
        }
    };

    "loop_phi_induction_unlocks_16b_coalescing"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(nullptr));
        auto *entry = k->create_body_block();
        auto *loop = k->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(loop);
        b.set_insertion_point(loop);
        auto *phi = b.phi(
            Type::of<uint32_t>(), {{make_u32(m, 0u), entry}});
        for (uint32_t offset = 0u; offset < 16u; offset += 4u) {
            static_cast<void>(byte_read(
                b, buffer, add_offset(b, m, phi, offset),
                Type::of<float>()));
        }
        auto *next = b.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
            {phi, make_u32(m, 16u)});
        phi->add_incoming(next, loop);
        b.br(loop);
        expect_valid(m);

        auto info = load_store_vectorizer_pass_run_on_function(k);
        expect(info.vectorized_load_group_count == 1u);
        expect(info.merged_load_count == 4u);
        expect(count_vector_reads(loop, Type::of<float4>()) == 1u);
        expect_valid(m);
    };

    "intervening_hazards_block_coalescing"_test = [] {
        auto expect_blocked = [](auto &&insert_intervening) {
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(Type::buffer(nullptr));
            auto *arg = k->create_value_argument(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *base = shift_left(b, m, arg, 4u);
            static_cast<void>(byte_read(b, buffer, base, Type::of<float>()));
            insert_intervening(b, m, k, buffer, base);
            static_cast<void>(byte_read(
                b, buffer, add_offset(b, m, base, 4u), Type::of<float>()));
            b.return_void();
            auto before = snapshot_instructions(body);
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(k);
            expect(!info.changed());
            expect(snapshot_instructions(body) == before);
            expect_valid(m);
        };

        expect_blocked([](XIRBuilder &b, Module &m, KernelFunction *,
                          Value *buffer, Value *base) {
            auto *one = make_constant<float>(m, 1.0f);
            static_cast<void>(byte_write(b, buffer, base, one));
        });
        expect_blocked([](XIRBuilder &b, Module &, KernelFunction *,
                          Value *, Value *) {
            static_cast<void>(b.synchronize_block());
        });
        expect_blocked([](XIRBuilder &b, Module &m, KernelFunction *,
                          Value *, Value *) {
            auto *alloc = b.alloca_shared(
                Type::array(Type::of<int32_t>(), 1u));
            auto *one = make_constant<int32_t>(m, 1);
            std::array<Value *, 1u> indices{make_u32(m, 0u)};
            static_cast<void>(b.atomic_fetch_add(
                Type::of<int32_t>(), alloc,
                luisa::span<Value *const>{indices}, one));
        });
        expect_blocked([](XIRBuilder &b, Module &, KernelFunction *,
                          Value *buffer, Value *base) {
            static_cast<void>(b.call(
                Type::of<float>(),
                ResourceReadOp::BYTE_BUFFER_VOLATILE_READ,
                {buffer, base}));
        });
    };

    "non_aliasing_intervening_local_store_allows_coalescing"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(nullptr));
        auto *arg = k->create_value_argument(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *base = shift_left(b, m, arg, 4u);
        static_cast<void>(byte_read(b, buffer, base, Type::of<float>()));
        auto *local = b.alloca_local(Type::of<uint32_t>());
        b.store(local, make_u32(m, 1u));
        static_cast<void>(byte_read(
            b, buffer, add_offset(b, m, base, 4u), Type::of<float>()));
        b.return_void();
        expect_valid(m);

        auto info = load_store_vectorizer_pass_run_on_function(k);
        expect(info.vectorized_load_group_count == 1u);
        expect(info.merged_load_count == 2u);
        expect(count_vector_reads(body, Type::of<float2>()) == 1u);
        expect_valid(m);
    };

    "three_lane_span_uses_float2_not_padded_float3"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(nullptr));
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        for (uint32_t offset : {0u, 4u, 8u}) {
            static_cast<void>(byte_read(
                b, buffer, make_u32(m, offset), Type::of<float>()));
        }
        b.return_void();
        expect_valid(m);

        auto info = load_store_vectorizer_pass_run_on_function(k);
        expect(info.vectorized_load_group_count == 1u);
        expect(info.merged_load_count == 2u);
        expect(count_vector_reads(body, Type::of<float2>()) == 1u);
        expect(count_scalar_reads(body, Type::of<float>()) == 1u);
        expect(count_vector_reads(body, Type::of<float3>()) == 0u);
        for (auto *inst : body->instructions()) {
            if (inst->isa<ResourceReadInst>()) {
                expect(static_cast<ResourceReadInst *>(inst)->type() !=
                       Type::of<float3>());
            }
        }
        expect_valid(m);
    };

    "bindless_byte_buffer_reads_and_writes_coalesce"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *bindless = k->create_resource_argument(
            Type::from("bindless_array"));
        auto *slot = k->create_value_argument(Type::of<uint32_t>());
        auto *address_base = k->create_value_argument(Type::of<uint64_t>());
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *base = shift_left(
            b, m, address_base, 4u, Type::of<uint64_t>());
        for (uint32_t offset = 0u; offset < 16u; offset += 4u) {
            static_cast<void>(b.call(
                Type::of<float>(),
                ResourceReadOp::BINDLESS_BYTE_BUFFER_READ,
                {bindless, slot,
                 add_offset(b, m, base, offset, Type::of<uint64_t>())}));
        }
        for (uint32_t lane = 0u; lane < 4u; ++lane) {
            b.call(ResourceWriteOp::BINDLESS_BYTE_BUFFER_WRITE,
                   {bindless, slot,
                    add_offset(b, m, base, 16u + lane * 4u,
                               Type::of<uint64_t>()),
                    make_constant<float>(m, static_cast<float>(lane))});
        }
        b.return_void();
        expect_valid(m);

        auto info = load_store_vectorizer_pass_run_on_function(k);
        expect(info.vectorized_load_group_count == 1u);
        expect(info.merged_load_count == 4u);
        expect(info.vectorized_store_group_count == 1u);
        expect(info.merged_store_count == 4u);
        auto found_vector_read = false;
        auto found_vector_write = false;
        for (auto *inst : body->instructions()) {
            if (inst->isa<ResourceReadInst>()) {
                auto *read = static_cast<ResourceReadInst *>(inst);
                expect(read->op() ==
                       ResourceReadOp::BINDLESS_BYTE_BUFFER_READ);
                expect(read->operand(0u) == bindless);
                expect(read->operand(1u) == slot);
                if (read->type() == Type::of<float4>()) {
                    found_vector_read = true;
                }
            } else if (inst->isa<ResourceWriteInst>()) {
                auto *write = static_cast<ResourceWriteInst *>(inst);
                expect(write->op() ==
                       ResourceWriteOp::BINDLESS_BYTE_BUFFER_WRITE);
                expect(write->operand(0u) == bindless);
                expect(write->operand(1u) == slot);
                if (write->operand(3u)->type() == Type::of<float4>()) {
                    found_vector_write = true;
                }
            }
        }
        expect(found_vector_read);
        expect(found_vector_write);
        expect_valid(m);
    };

    "device_address_reads_and_writes_coalesce"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *address = k->create_value_argument(Type::of<uint64_t>());
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *base = shift_left(
            b, m, address, 4u, Type::of<uint64_t>());
        for (uint32_t offset = 0u; offset < 16u; offset += 4u) {
            static_cast<void>(b.call(
                Type::of<float>(), ResourceReadOp::DEVICE_ADDRESS_READ,
                {add_offset(b, m, base, offset, Type::of<uint64_t>())}));
        }
        for (uint32_t lane = 0u; lane < 4u; ++lane) {
            b.call(
                ResourceWriteOp::DEVICE_ADDRESS_WRITE,
                {add_offset(b, m, base, 16u + lane * 4u,
                            Type::of<uint64_t>()),
                 make_constant<float>(m, static_cast<float>(lane))});
        }
        b.return_void();
        expect_valid(m);

        auto info = load_store_vectorizer_pass_run_on_function(k);
        expect(info.vectorized_load_group_count == 1u);
        expect(info.merged_load_count == 4u);
        expect(info.vectorized_store_group_count == 1u);
        expect(info.merged_store_count == 4u);
        auto vector_read = 0u;
        auto vector_write = 0u;
        for (auto *inst : body->instructions()) {
            if (inst->isa<ResourceReadInst>()) {
                auto *read = static_cast<ResourceReadInst *>(inst);
                if (read->type() == Type::of<float4>()) {
                    expect(read->op() ==
                           ResourceReadOp::DEVICE_ADDRESS_READ);
                    ++vector_read;
                }
            } else if (inst->isa<ResourceWriteInst>()) {
                auto *write = static_cast<ResourceWriteInst *>(inst);
                if (write->operand(1u)->type() == Type::of<float4>()) {
                    expect(write->op() ==
                           ResourceWriteOp::DEVICE_ADDRESS_WRITE);
                    ++vector_write;
                }
            }
        }
        expect(vector_read == 1u);
        expect(vector_write == 1u);
        expect_valid(m);
    };

    "heterogeneous_four_byte_byte_buffer_coalescing"_test = [] {
        {
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(
                Type::buffer(nullptr));
            auto *arg = k->create_value_argument(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *base = shift_left(b, m, arg, 4u);
            static_cast<void>(byte_read(
                b, buffer, base, Type::of<float>()));
            static_cast<void>(byte_read(
                b, buffer, add_offset(b, m, base, 4u),
                Type::of<uint32_t>()));
            static_cast<void>(byte_read(
                b, buffer, add_offset(b, m, base, 8u),
                Type::of<float>()));
            static_cast<void>(byte_read(
                b, buffer, add_offset(b, m, base, 12u),
                Type::of<int32_t>()));
            b.return_void();
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(k);
            expect(info.vectorized_load_group_count == 1u);
            expect(info.merged_load_count == 4u);
            expect(count_vector_reads(body, Type::of<uint4>()) == 1u);
            expect(count_scalar_reads(body, Type::of<float>()) == 0u);
            expect(count_arithmetic_op(body, ArithmeticOp::EXTRACT) == 4u);
            expect(count_bitwise_casts(body) == 3u);
            expect_valid(m);
        }
        {
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(
                Type::buffer(nullptr));
            auto *arg = k->create_value_argument(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *base = shift_left(b, m, arg, 4u);
            static_cast<void>(byte_read(
                b, buffer, base, Type::of<float>()));
            static_cast<void>(byte_read(
                b, buffer, add_offset(b, m, base, 4u),
                Type::of<uint32_t>()));
            static_cast<void>(byte_read(
                b, buffer, add_offset(b, m, base, 8u),
                Type::of<float>()));
            static_cast<void>(byte_read(
                b, buffer, add_offset(b, m, base, 12u),
                Type::of<int32_t>()));
            b.return_void();
            auto before = snapshot_instructions(body);
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(
                k, {.allow_heterogeneous_byte_buffers = false});
            expect(!info.changed());
            expect(snapshot_instructions(body) == before);
            expect(count_scalar_reads(body, Type::of<float>()) == 2u);
            expect(count_vector_reads(body, Type::of<uint4>()) == 0u);
            expect_valid(m);
        }
        {
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(
                Type::buffer(nullptr));
            auto *arg = k->create_value_argument(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *base = shift_left(b, m, arg, 4u);
            byte_write(b, buffer, base, make_constant<float>(m, 1.0f));
            byte_write(b, buffer, add_offset(b, m, base, 4u),
                       make_u32(m, 2u));
            byte_write(b, buffer, add_offset(b, m, base, 8u),
                       make_constant<int32_t>(m, 3));
            byte_write(b, buffer, add_offset(b, m, base, 12u),
                       make_constant<float>(m, 4.0f));
            b.return_void();
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(k);
            expect(info.vectorized_store_group_count == 1u);
            expect(info.merged_store_count == 4u);
            expect(count_stores_with_value_type(body, Type::of<uint4>()) == 1u);
            expect(count_bitwise_casts(body) == 3u);
            expect_valid(m);
        }
    };

    "shared_and_local_array_promotion"_test = [] {
        {
            Module m;
            auto *k = m.create_kernel();
            auto *arg = k->create_value_argument(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *alloca = b.alloca_shared(
                Type::array(Type::of<float>(), 64u));
            alloca->set_name("tile");
            auto *base = shift_left(b, m, arg, 2u);
            luisa::vector<LoadInst *> loads;
            for (uint32_t lane = 0u; lane < 4u; ++lane) {
                auto *index = add_offset(b, m, base, lane);
                auto *gep = b.gep(Type::of<float>(), alloca, {index});
                auto *load = b.load(Type::of<float>(), gep);
                load->set_name("lane");
                loads.emplace_back(load);
            }
            Value *sum = loads[0];
            for (auto i = 1u; i < loads.size(); ++i) {
                sum = b.call(Type::of<float>(),
                             ArithmeticOp::BINARY_ADD,
                             {sum, loads[i]});
            }
            b.return_void();
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(k);
            expect(info.promoted_alloca_count == 1u);
            expect(info.vectorized_load_group_count == 0u);
            AllocaInst *promoted = nullptr;
            auto alloca_count = 0u;
            for (auto *inst : body->instructions()) {
                if (inst->isa<AllocaInst>()) {
                    promoted = static_cast<AllocaInst *>(inst);
                    ++alloca_count;
                }
            }
            expect(alloca_count == 1u);
            expect(promoted != nullptr);
            if (promoted != nullptr) {
                expect(promoted->op() == AllocaOp::SHARED);
                expect(promoted->type() ==
                       Type::array(Type::of<float4>(), 16u));
            }
            expect(count_loads_with_type(body, Type::of<float4>()) == 1u);
            expect(count_loads_with_type(body, Type::of<float>()) == 0u);
            expect(count_arithmetic_op(body, ArithmeticOp::EXTRACT) == 4u);
            expect_valid(m);

            auto second = load_store_vectorizer_pass_run_on_function(k);
            expect(!second.changed());
            expect_valid(m);
        }
        {
            Module m;
            auto *k = m.create_kernel();
            auto *arg = k->create_value_argument(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *alloca = b.alloca_local(
                Type::array(Type::of<float>(), 64u));
            auto *base = shift_left(b, m, arg, 2u);
            for (uint32_t lane = 0u; lane < 4u; ++lane) {
                auto *index = add_offset(b, m, base, lane);
                auto *gep = b.gep(Type::of<float>(), alloca, {index});
                b.store(gep,
                        make_constant<float>(m,
                                             static_cast<float>(lane)));
            }
            b.return_void();
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(k);
            expect(info.promoted_alloca_count == 1u);
            AllocaInst *promoted = nullptr;
            for (auto *inst : body->instructions()) {
                if (inst->isa<AllocaInst>()) {
                    promoted = static_cast<AllocaInst *>(inst);
                }
            }
            expect(promoted != nullptr);
            if (promoted != nullptr) {
                expect(promoted->op() == AllocaOp::LOCAL);
                expect(promoted->type() ==
                       Type::array(Type::of<float4>(), 16u));
            }
            expect(count_stores_with_value_type(body, Type::of<float4>()) == 1u);
            expect(count_stores_with_value_type(body, Type::of<float>()) == 0u);
            expect(count_arithmetic_op(body, ArithmeticOp::AGGREGATE) == 1u);
            expect_valid(m);
        }
    };

    "alloca_promotion_rejects_unaligned_mixed_escaping_and_atomic"_test = [] {
        {
            Module m;
            auto *k = m.create_kernel();
            auto *arg = k->create_value_argument(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *alloca = b.alloca_shared(
                Type::array(Type::of<float>(), 64u));
            for (uint32_t lane = 0u; lane < 4u; ++lane) {
                auto *index = add_offset(b, m, arg, lane);
                auto *gep = b.gep(Type::of<float>(), alloca, {index});
                static_cast<void>(b.load(Type::of<float>(), gep));
            }
            b.return_void();
            auto before = snapshot_instructions(body);
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(k);
            expect(!info.changed());
            expect(info.promoted_alloca_count == 0u);
            expect(alloca->type() == Type::array(Type::of<float>(), 64u));
            expect(snapshot_instructions(body) == before);
            expect_valid(m);
        }
        {
            Module m;
            auto *k = m.create_kernel();
            auto *arg = k->create_value_argument(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *alloca = b.alloca_shared(
                Type::array(Type::of<float>(), 64u));
            auto *base = shift_left(b, m, arg, 2u);
            for (uint32_t lane = 0u; lane < 4u; ++lane) {
                auto *index = add_offset(b, m, base, lane);
                auto *gep = b.gep(Type::of<float>(), alloca, {index});
                static_cast<void>(b.load(Type::of<float>(), gep));
            }
            auto *extra_index = add_offset(b, m, base, 5u);
            auto *extra_gep = b.gep(
                Type::of<float>(), alloca, {extra_index});
            static_cast<void>(b.load(Type::of<float>(), extra_gep));
            b.return_void();
            auto before = snapshot_instructions(body);
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(k);
            expect(!info.changed());
            expect(info.promoted_alloca_count == 0u);
            expect(alloca->type() == Type::array(Type::of<float>(), 64u));
            expect(snapshot_instructions(body) == before);
            expect_valid(m);
        }
        {
            Module m;
            auto *k = m.create_kernel();
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *alloca = b.alloca_shared(
                Type::array(Type::of<float>(), 64u));
            auto *external = m.create_external_function(Type::of<void>());
            static_cast<void>(
                external->create_reference_argument(Type::of<float>()));
            auto *gep = b.gep(Type::of<float>(), alloca,
                              {make_u32(m, 0u)});
            b.call(nullptr, external, {gep});
            b.return_void();
            auto before = snapshot_instructions(body);
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(k);
            expect(!info.changed());
            expect(info.promoted_alloca_count == 0u);
            expect(alloca->type() == Type::array(Type::of<float>(), 64u));
            expect(snapshot_instructions(body) == before);
            expect_valid(m);
        }
        {
            Module m;
            auto *k = m.create_kernel();
            auto *arg = k->create_value_argument(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *alloca = b.alloca_shared(
                Type::array(Type::of<int32_t>(), 64u));
            auto *base = shift_left(b, m, arg, 2u);
            auto *one = make_constant<int32_t>(m, 1);
            std::array<Value *, 1u> indices{base};
            static_cast<void>(b.atomic_fetch_add(
                Type::of<int32_t>(), alloca,
                luisa::span<Value *const>{indices}, one));
            b.return_void();
            auto before = snapshot_instructions(body);
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(k);
            expect(!info.changed());
            expect(info.promoted_alloca_count == 0u);
            expect(alloca->type() == Type::array(Type::of<int32_t>(), 64u));
            expect(snapshot_instructions(body) == before);
            expect_valid(m);
        }
        {
            Module m;
            auto *k = m.create_kernel();
            auto *arg = k->create_value_argument(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *alloca = b.alloca_shared(
                Type::array(Type::of<float>(), 64u));
            auto *base = shift_left(b, m, arg, 2u);
            for (uint32_t lane = 0u; lane < 4u; ++lane) {
                auto *index = add_offset(b, m, base, lane);
                auto *gep = b.gep(Type::of<float>(), alloca, {index});
                static_cast<void>(b.load(Type::of<float>(), gep));
            }
            b.return_void();
            auto before = snapshot_instructions(body);
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(
                k, {.vectorize_shared_memory = false});
            expect(!info.changed());
            expect(info.promoted_alloca_count == 0u);
            expect(snapshot_instructions(body) == before);
            expect_valid(m);
        }
    };

    "typed_buffer_accesses_are_left_untouched"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(
            Type::buffer(Type::of<float>()));
        auto *arg = k->create_value_argument(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *base = shift_left(b, m, arg, 2u);
        for (uint32_t lane = 0u; lane < 4u; ++lane) {
            auto *index = add_offset(b, m, base, lane);
            auto *value = b.call(
                Type::of<float>(), ResourceReadOp::BUFFER_READ,
                {buffer, index});
            b.call(ResourceWriteOp::BUFFER_WRITE,
                   {buffer, index, value});
        }
        b.return_void();
        auto before = snapshot_instructions(body);
        expect_valid(m);

        auto info = load_store_vectorizer_pass_run_on_function(k);
        expect(!info.changed());
        expect(snapshot_instructions(body) == before);
        expect_valid(m);
    };

    "load_metadata_is_cloned_and_annotated_writes_are_rejected"_test = [] {
        {
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(
                Type::buffer(nullptr));
            auto *arg = k->create_value_argument(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *base = shift_left(b, m, arg, 4u);
            auto *first = byte_read(b, buffer, base, Type::of<float>());
            auto *second = byte_read(
                b, buffer, add_offset(b, m, base, 4u),
                Type::of<float>());
            first->set_name("lane0");
            second->set_name("lane1");
            auto *sum = b.call(
                Type::of<float>(), ArithmeticOp::BINARY_ADD,
                {first, second});
            b.return_void();
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(k);
            expect(info.vectorized_load_group_count == 1u);
            expect(info.merged_load_count == 2u);
            auto lane0 = sum->operand(0u)->name();
            auto lane1 = sum->operand(1u)->name();
            expect(lane0.has_value());
            expect(lane1.has_value());
            if (lane0.has_value()) { expect(*lane0 == "lane0"); }
            if (lane1.has_value()) { expect(*lane1 == "lane1"); }
            expect_valid(m);
        }
        {
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(
                Type::buffer(nullptr));
            auto *arg = k->create_value_argument(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *base = shift_left(b, m, arg, 4u);
            auto *one = make_constant<float>(m, 1.0f);
            auto *first = byte_write(b, buffer, base, one);
            first->set_name("first_write");
            static_cast<void>(byte_write(
                b, buffer, add_offset(b, m, base, 4u), one));
            b.return_void();
            auto before = snapshot_instructions(body);
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(k);
            expect(!info.changed());
            expect(info.vectorized_store_group_count == 0u);
            expect(snapshot_instructions(body) == before);
            expect(first->is_linked());
            expect(first->name().has_value());
            expect_valid(m);
        }
    };

    "store_chain_circular_dependence_is_rejected"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(
            Type::buffer(nullptr));
        auto *arg = k->create_value_argument(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *base = shift_left(b, m, arg, 4u);
        auto *one = make_constant<float>(m, 1.0f);
        static_cast<void>(byte_write(b, buffer, base, one));
        auto *loaded = byte_read(b, buffer, arg, Type::of<float>());
        static_cast<void>(byte_write(
            b, buffer, add_offset(b, m, base, 4u), loaded));
        b.return_void();
        auto before = snapshot_instructions(body);
        expect_valid(m);

        auto info = load_store_vectorizer_pass_run_on_function(k);
        expect(!info.changed());
        expect(info.vectorized_store_group_count == 0u);
        expect(snapshot_instructions(body) == before);
        expect_valid(m);
    };

    "store_chain_with_non_aliasing_local_load_coalesces"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(
            Type::buffer(nullptr));
        auto *arg = k->create_value_argument(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *base = shift_left(b, m, arg, 4u);
        auto *local = b.alloca_local(Type::of<float>());
        static_cast<void>(byte_write(
            b, buffer, base, make_constant<float>(m, 1.0f)));
        auto *loaded = b.load(Type::of<float>(), local);
        static_cast<void>(byte_write(
            b, buffer, add_offset(b, m, base, 4u), loaded));
        b.return_void();
        expect_valid(m);

        auto info = load_store_vectorizer_pass_run_on_function(k);
        expect(info.vectorized_store_group_count == 1u);
        expect(info.merged_store_count == 2u);
        expect(count_stores_with_value_type(body, Type::of<float2>()) == 1u);
        expect_valid(m);
    };

    "load_chain_dominance_and_use_ordering"_test = [] {
        {
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(
                Type::buffer(nullptr));
            auto *arg = k->create_value_argument(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *base = shift_left(b, m, arg, 4u);
            auto *offset4 = add_offset(b, m, base, 4u);
            auto *high = byte_read(
                b, buffer, offset4, Type::of<float>());
            auto *low = byte_read(
                b, buffer, base, Type::of<float>());
            auto *sum = b.call(
                Type::of<float>(), ArithmeticOp::BINARY_ADD,
                {high, low});
            b.return_void();
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(k);
            expect(info.vectorized_load_group_count == 1u);
            expect(info.merged_load_count == 2u);
            expect(sum->type() == Type::of<float>());
            expect_valid(m);
        }
        {
            // The lowest-offset load's index expression is defined after the
            // earliest load, so the vector load is inserted before the
            // lowest-offset load instead of before the earliest one.
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(
                Type::buffer(nullptr));
            auto *arg = k->create_value_argument(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *base_early = shift_left(b, m, arg, 4u);
            auto *offset4 = add_offset(b, m, base_early, 4u);
            auto *high = byte_read(
                b, buffer, offset4, Type::of<float>());
            auto *base_late = shift_left(b, m, arg, 4u);
            auto *low = byte_read(
                b, buffer, base_late, Type::of<float>());
            auto *sum = b.call(
                Type::of<float>(), ArithmeticOp::BINARY_ADD,
                {high, low});
            b.return_void();
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(k);
            expect(info.vectorized_load_group_count == 1u);
            expect(info.merged_load_count == 2u);
            expect(sum->type() == Type::of<float>());
            expect_valid(m);
        }
        {
            // A user of the earlier load sits before the lowest-offset load,
            // so moving the vector load down would violate its SSA use order.
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(
                Type::buffer(nullptr));
            auto *arg = k->create_value_argument(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *base_early = shift_left(b, m, arg, 4u);
            auto *offset4 = add_offset(b, m, base_early, 4u);
            auto *high = byte_read(
                b, buffer, offset4, Type::of<float>());
            auto *early_use = b.call(
                Type::of<float>(), ArithmeticOp::BINARY_ADD,
                {high, make_constant<float>(m, 1.0f)});
            auto *base_late = shift_left(b, m, arg, 4u);
            auto *low = byte_read(
                b, buffer, base_late, Type::of<float>());
            auto *sum = b.call(
                Type::of<float>(), ArithmeticOp::BINARY_ADD,
                {early_use, low});
            b.return_void();
            auto before = snapshot_instructions(body);
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(k);
            expect(!info.changed());
            expect(snapshot_instructions(body) == before);
            expect(sum->type() == Type::of<float>());
            expect_valid(m);
        }
    };

    "cost_model_reports_vectorization_delta"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(
            Type::buffer(nullptr));
        auto *arg = k->create_value_argument(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *base = shift_left(b, m, arg, 4u);
        luisa::vector<ResourceReadInst *> reads;
        for (uint32_t offset = 0u; offset < 16u; offset += 4u) {
            reads.emplace_back(byte_read(
                b, buffer, add_offset(b, m, base, offset),
                Type::of<float>()));
        }
        Value *sum = reads[0];
        for (auto i = 1u; i < reads.size(); ++i) {
            sum = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD,
                         {sum, reads[i]});
        }
        for (uint32_t offset = 32u; offset < 48u; offset += 4u) {
            byte_write(b, buffer, add_offset(b, m, base, offset),
                       make_constant<float>(m, 1.0f));
        }
        b.return_void();
        expect_valid(m);

        auto before = analyze_xir_module_cost(&m);
        expect(before.global_loads == 4u);
        expect(before.global_stores == 4u);
        expect(before.global_load_bytes == 16u);
        expect(before.global_store_bytes == 16u);
        expect(before.aligned_16_mem_ops == 0u);

        auto info = load_store_vectorizer_pass_run_on_function(k);
        expect(info.changed());
        auto after = analyze_xir_module_cost(&m);
        expect(after.global_loads == 1u);
        expect(after.global_stores == 1u);
        expect(after.global_load_bytes == 16u);
        expect(after.global_store_bytes == 16u);
        expect(after.aligned_16_mem_ops == 2u);
        expect_valid(m);
    };

    "vectorizer_options_and_constant_offsets"_test = [] {
        {
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(
                Type::buffer(nullptr));
            auto *arg = k->create_value_argument(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *base = shift_left(b, m, arg, 4u);
            for (uint32_t offset = 0u; offset < 16u; offset += 4u) {
                static_cast<void>(byte_read(
                    b, buffer, add_offset(b, m, base, offset),
                    Type::of<float>()));
            }
            b.return_void();
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(
                k, {.max_vector_bytes = 8u});
            expect(info.vectorized_load_group_count == 2u);
            expect(info.merged_load_count == 4u);
            expect(count_vector_reads(body, Type::of<float2>()) == 2u);
            expect(count_vector_reads(body, Type::of<float4>()) == 0u);
            expect_valid(m);
        }
        {
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(
                Type::buffer(nullptr));
            auto *arg = k->create_value_argument(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *base = shift_left(b, m, arg, 4u);
            for (uint32_t offset = 0u; offset < 16u; offset += 4u) {
                static_cast<void>(byte_read(
                    b, buffer, add_offset(b, m, base, offset),
                    Type::of<float>()));
            }
            b.return_void();
            auto before = snapshot_instructions(body);
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(
                k, {.vectorize_byte_buffers = false});
            expect(!info.changed());
            expect(snapshot_instructions(body) == before);
            expect_valid(m);
        }
        {
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(
                Type::buffer(nullptr));
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            for (uint32_t offset : {4u, 8u, 12u, 16u}) {
                static_cast<void>(byte_read(
                    b, buffer, make_u32(m, offset),
                    Type::of<float>()));
            }
            b.return_void();
            expect_valid(m);

            auto default_info =
                load_store_vectorizer_pass_run_on_function(k);
            expect(count_vector_reads(body, Type::of<float4>()) == 0u);
            static_cast<void>(default_info);
            expect_valid(m);
        }
        {
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(
                Type::buffer(nullptr));
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            for (uint32_t offset : {4u, 8u, 12u, 16u}) {
                static_cast<void>(byte_read(
                    b, buffer, make_u32(m, offset),
                    Type::of<float>()));
            }
            b.return_void();
            expect_valid(m);

            auto info = load_store_vectorizer_pass_run_on_function(
                k, {.allow_unaligned_vector_access = true});
            expect(info.changed());
            expect(count_vector_reads(body, Type::of<float4>()) == 1u);
            expect_valid(m);
        }
    };

    "pass_api_null_handling_and_report_keys"_test = [] {
        expect(!LoadStoreVectorizerInfo{}.changed());
        expect(!load_store_vectorizer_pass_run_on_function(nullptr).changed());
        PassReport empty_report;
        auto null_info = load_store_vectorizer_pass_run_on_module(
            nullptr, {}, &empty_report);
        expect(!null_info.changed());
        expect(empty_report.entries().size() == 5u);
        for (auto &&entry : empty_report.entries()) {
            expect(entry.value == 0u);
        }

        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(nullptr));
        auto *arg = k->create_value_argument(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *base = shift_left(b, m, arg, 4u);
        for (uint32_t offset = 0u; offset < 16u; offset += 4u) {
            static_cast<void>(byte_read(
                b, buffer, add_offset(b, m, base, offset),
                Type::of<float>()));
        }
        b.return_void();
        expect_valid(m);

        PassReport report;
        auto info = load_store_vectorizer_pass_run_on_module(
            &m, {}, &report);
        expect(info.vectorized_load_group_count == 1u);
        expect(info.merged_load_count == 4u);
        expect(report.entries().size() == 5u);
        auto found_merged = false;
        auto found_groups = false;
        for (auto &&entry : report.entries()) {
            if (entry.key == "merged_load_count") {
                expect(entry.value == 4u);
                found_merged = true;
            } else if (entry.key == "vectorized_load_group_count") {
                expect(entry.value == 1u);
                found_groups = true;
            }
        }
        expect(found_merged);
        expect(found_groups);
        expect_valid(m);
    };

    return 0;
}
