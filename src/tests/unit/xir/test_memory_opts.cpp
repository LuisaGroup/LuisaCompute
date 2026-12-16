// Test for Plan 04 Part B memory optimizations:
// memcpy_opt, merged_load_store_motion, and sink / gvn_hoist / gvn_sink.
// This test covers:
// - memcpy_opt: redundant local aggregate copy elimination, store-load-store
//   slot forwarding, aggregate fill collapsing, mutation/escape refusal
// - merged_load_store_motion: diamond BUFFER_READ / LOAD hoisting, diamond
//   BUFFER_WRITE / STORE sinking into PhiInst, multi-predecessor merge
//   refusal, aliasing/barrier refusal, enabling if_conversion
// - sink: sinking pure instructions into a dominated single successor,
//   PHI incoming dominance check, refusal to sink into a deeper natural
//   loop, refusal across CORO_SUSPEND, structured-CFG fail-closed
// - gvn_hoist: hoisting identical pure and MemorySSA-verified reads across
//   diamond arms, clobbered-read refusal, per-branch budget cap
// - gvn_sink: sinking equivalent merge-predecessor ops into PHIs, operand
//   difference cap, refusal of non-merge-PHI uses
// Every test verifies the module with xir_verify_module and checks
// idempotence where the transform reaches a fixed point.

#include "ut/ut.hpp"

#include <luisa/ast/type.h>
#include <luisa/core/logging.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/passes/gvn_hoist_sink.h>
#include <luisa/xir/passes/if_conversion.h>
#include <luisa/xir/passes/memcpy_opt.h>
#include <luisa/xir/passes/merged_load_store_motion.h>
#include <luisa/xir/verifier.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

[[nodiscard]] Constant *uint_const(Module &m, uint32_t value) noexcept {
    return m.create_constant(Type::of<uint>(), &value);
}

[[nodiscard]] Constant *int_const(Module &m, int32_t value) noexcept {
    return m.create_constant(Type::of<int>(), &value);
}

void expect_verify(Module &m) noexcept {
    auto result = xir_verify_module(&m);
    expect(result.succeeded())
        << (result.errors.empty() ?
                "unknown XIR verification error" :
                result.errors.front().message.c_str());
}

[[nodiscard]] size_t count_tag_in_block(BasicBlock *block,
                                        DerivedInstructionTag tag) noexcept {
    size_t count = 0u;
    for (auto *inst : block->instructions()) {
        if (inst->derived_instruction_tag() == tag) { ++count; }
    }
    return count;
}

[[nodiscard]] size_t count_phi_in_block(BasicBlock *block) noexcept {
    return count_tag_in_block(block, DerivedInstructionTag::PHI);
}

[[nodiscard]] bool appears_before(BasicBlock *block, Instruction *first,
                                  Instruction *second) noexcept {
    auto saw_first = false;
    for (auto *inst : block->instructions()) {
        if (inst == first) { saw_first = true; }
        if (inst == second) { return saw_first; }
    }
    return false;
}

[[nodiscard]] size_t count_load_users(AllocaInst *alloca) noexcept {
    size_t count = 0u;
    for (auto &&use : alloca->use_list()) {
        auto *user = use == nullptr ? nullptr : use->user();
        if (user != nullptr && user->isa<LoadInst>()) { ++count; }
    }
    return count;
}

[[nodiscard]] BasicBlock *make_structured_loop_kernel(Module &m) noexcept {
    auto *k = m.create_kernel();
    auto *body = k->create_body_block();
    XIRBuilder b;
    b.set_insertion_point(body);
    auto *loop = b.loop();
    auto *prep = loop->create_prepare_block();
    auto *loop_body = loop->create_body_block();
    auto *update = loop->create_update_block();
    auto *merge = loop->create_merge_block();
    b.set_insertion_point(prep);
    b.br(loop_body);
    b.set_insertion_point(loop_body);
    b.br(update);
    b.set_insertion_point(update);
    b.br(prep);
    b.set_insertion_point(merge);
    b.return_void();
    return body;
}

}// namespace

// ---------------------------------------------------------------------------
// memcpy_opt
// ---------------------------------------------------------------------------

void reg_memcpy_opt() {

    "memcpy_opt_redundant_local_copy"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int2>()));
        auto *body = k->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *value = m.create_constant_zero(Type::of<int2>());
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *src = b.alloca_local(Type::of<int2>());
        auto *dst = b.alloca_local(Type::of<int2>());
        b.store(src, value);
        auto *copy_load = b.load(Type::of<int2>(), src);
        b.store(dst, copy_load);
        auto *dst_load = b.load(Type::of<int2>(), dst);
        auto *write = b.call(ResourceWriteOp::BUFFER_WRITE,
                             {buffer, zero, dst_load});
        b.return_void();

        expect_verify(m);
        auto info = memcpy_opt_pass_run_on_module(&m);
        expect(info.eliminated_copy_count == 1u);
        expect(info.eliminated_store_count == 1u);
        expect(info.eliminated_load_count == 2u);
        expect(info.changed());
        expect(dst->use_list().empty());
        expect(count_load_users(src) == 1u);
        expect(count_tag_in_block(body, DerivedInstructionTag::LOAD) == 1u);
        expect(count_tag_in_block(body, DerivedInstructionTag::STORE) == 1u);
        expect(write->operand(2) != nullptr &&
               write->operand(2)->isa<LoadInst>());
        expect(static_cast<LoadInst *>(write->operand(2))->variable() == src);
        expect_verify(m);
        expect(!memcpy_opt_pass_run_on_module(&m).changed());
    };

    "memcpy_opt_redundant_copy_refuses_src_mutation"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int2>()));
        auto *body = k->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *v0 = m.create_constant_zero(Type::of<int2>());
        auto *v1 = m.create_constant_one(Type::of<int2>());
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *src = b.alloca_local(Type::of<int2>());
        auto *dst = b.alloca_local(Type::of<int2>());
        b.store(src, v0);
        auto *copy_load = b.load(Type::of<int2>(), src);
        b.store(dst, copy_load);
        b.store(src, v1);// mutation after the copy
        auto *dst_load = b.load(Type::of<int2>(), dst);
        // A second use of the copied value keeps slot forwarding from firing.
        auto *sum = b.call(Type::of<int2>(), ArithmeticOp::BINARY_ADD,
                           {copy_load, dst_load});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, sum});
        b.return_void();

        expect_verify(m);
        auto info = memcpy_opt_pass_run_on_module(&m);
        expect(info.eliminated_copy_count == 0u);
        expect(info.forwarded_slot_count == 0u);
        expect(info.collapsed_fill_count == 0u);
        expect(!info.changed());
        expect(count_load_users(dst) == 1u);
        expect(count_load_users(src) == 1u);
        expect_verify(m);
        expect(!memcpy_opt_pass_run_on_module(&m).changed());
    };

    "memcpy_opt_redundant_copy_refuses_escaping_alloca"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *body = k->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *array_type = Type::array(Type::of<int>(), 2u);
        auto *value = m.create_constant_zero(array_type);
        auto *seven = int_const(m, 7);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *one_u = uint_const(m, 1u);
        auto *src = b.alloca_local(array_type);
        auto *dst = b.alloca_local(array_type);
        b.store(src, value);
        auto *copy_load = b.load(array_type, src);
        b.store(dst, copy_load);
        // A partial GEP store to dst makes it non-whole-value / mutated.
        auto *gep = b.gep(Type::of<int>(), dst, {zero});
        b.store(gep, seven);
        auto *dst_load = b.load(array_type, dst);
        auto *elem = b.call(Type::of<int>(), ArithmeticOp::EXTRACT,
                            {dst_load, zero});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, elem});
        // A second use of the copied value keeps slot forwarding out of this
        // single-block case so the redundant-copy refusal is what is tested.
        auto *copied_elem = b.call(Type::of<int>(), ArithmeticOp::EXTRACT,
                                   {copy_load, zero});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, one_u, copied_elem});
        b.return_void();

        expect_verify(m);
        auto info = memcpy_opt_pass_run_on_module(&m);
        expect(info.eliminated_copy_count == 0u);
        expect(info.forwarded_slot_count == 0u);
        expect(info.collapsed_fill_count == 0u);
        expect(!info.changed());
        expect_verify(m);
        expect(!memcpy_opt_pass_run_on_module(&m).changed());
    };

    "memcpy_opt_slot_forwarding_and_dead_store_removal"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *body = k->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *seven = int_const(m, 7);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *slot_a = b.alloca_local(Type::of<int>());
        // A shared destination keeps the copy-elimination transform out of
        // this single-block slot-forwarding case.
        auto *slot_b = b.alloca_shared(Type::of<int>());
        auto *store_a = b.store(slot_a, seven);
        auto *loaded = b.load(Type::of<int>(), slot_a);
        auto *store_b = b.store(slot_b, loaded);
        auto *result = b.load(Type::of<int>(), slot_b);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, result});
        b.return_void();

        expect_verify(m);
        auto info = memcpy_opt_pass_run_on_module(&m);
        expect(info.forwarded_slot_count == 1u);
        expect(info.eliminated_load_count == 1u);
        expect(info.eliminated_store_count == 1u);
        expect(info.changed());
        expect(store_b->value() == seven);
        expect(slot_a->use_list().empty());
        expect(count_tag_in_block(body, DerivedInstructionTag::LOAD) == 1u);
        expect(count_tag_in_block(body, DerivedInstructionTag::STORE) == 1u);
        expect_verify(m);
        expect(!memcpy_opt_pass_run_on_module(&m).changed());
    };

    "memcpy_opt_slot_forwarding_keeps_store_for_other_reads"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *body = k->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *one_u = uint_const(m, 1u);
        auto *seven = int_const(m, 7);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *slot_a = b.alloca_local(Type::of<int>());
        auto *slot_b = b.alloca_shared(Type::of<int>());
        auto *store_a = b.store(slot_a, seven);
        auto *loaded = b.load(Type::of<int>(), slot_a);
        auto *store_b = b.store(slot_b, loaded);
        auto *other = b.load(Type::of<int>(), slot_a);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, other});
        auto *result = b.load(Type::of<int>(), slot_b);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, one_u, result});
        b.return_void();

        expect_verify(m);
        auto info = memcpy_opt_pass_run_on_module(&m);
        expect(info.forwarded_slot_count == 1u);
        expect(info.eliminated_load_count == 1u);
        expect(info.eliminated_store_count == 0u);
        expect(store_b->value() == seven);
        expect(count_load_users(slot_a) == 1u);
        expect(count_load_users(slot_b) == 1u);
        expect(store_a != nullptr);
        expect_verify(m);
        expect(!memcpy_opt_pass_run_on_module(&m).changed());
    };

    "memcpy_opt_aggregate_fill_collapsing"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *array_type = Type::array(Type::of<int>(), 2u);
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *body = k->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *one_u = uint_const(m, 1u);
        auto *three = int_const(m, 3);
        auto *four = int_const(m, 4);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *arr = b.alloca_local(array_type);
        auto *field0 = b.gep(Type::of<int>(), arr, {zero});
        auto *field1 = b.gep(Type::of<int>(), arr, {one_u});
        b.store(field0, three);
        b.store(field1, four);
        auto *agg_load = b.load(array_type, arr);
        auto *elem = b.call(Type::of<int>(), ArithmeticOp::EXTRACT,
                            {agg_load, zero});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, elem});
        b.return_void();

        expect_verify(m);
        auto info = memcpy_opt_pass_run_on_module(&m);
        expect(info.collapsed_fill_count == 1u);
        expect(info.eliminated_load_count == 1u);
        expect(info.eliminated_store_count == 2u);
        expect(arr->use_list().empty());
        ArithmeticInst *aggregate = nullptr;
        for (auto *inst : body->instructions()) {
            if (inst->isa<ArithmeticInst>() &&
                static_cast<ArithmeticInst *>(inst)->op() ==
                    ArithmeticOp::AGGREGATE) {
                aggregate = static_cast<ArithmeticInst *>(inst);
            }
        }
        expect(aggregate != nullptr);
        if (aggregate != nullptr) {
            expect(aggregate->type() == array_type);
            expect(aggregate->operand_count() == 2u);
            expect(aggregate->operand(0) == three);
            expect(aggregate->operand(1) == four);
        }
        expect(count_tag_in_block(body, DerivedInstructionTag::LOAD) == 0u);
        expect(count_tag_in_block(body, DerivedInstructionTag::STORE) == 0u);
        expect(count_tag_in_block(body, DerivedInstructionTag::GEP) == 0u);
        expect_verify(m);
        expect(!memcpy_opt_pass_run_on_module(&m).changed());
    };

    "memcpy_opt_aggregate_fill_refuses_missing_field"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *array_type = Type::array(Type::of<int>(), 2u);
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *body = k->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *three = int_const(m, 3);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *arr = b.alloca_local(array_type);
        auto *field0 = b.gep(Type::of<int>(), arr, {zero});
        b.store(field0, three);
        auto *agg_load = b.load(array_type, arr);
        auto *elem = b.call(Type::of<int>(), ArithmeticOp::EXTRACT,
                            {agg_load, zero});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, elem});
        b.return_void();

        expect_verify(m);
        auto info = memcpy_opt_pass_run_on_module(&m);
        expect(info.collapsed_fill_count == 0u);
        expect(!info.changed());
        expect(count_tag_in_block(body, DerivedInstructionTag::LOAD) == 1u);
        expect_verify(m);
        expect(!memcpy_opt_pass_run_on_module(&m).changed());
    };

    "memcpy_opt_structured_cfg_fails_closed"_test = [] {
        Module m;
        auto *body = make_structured_loop_kernel(m);
        expect_verify(m);
        auto info = memcpy_opt_pass_run_on_module(&m);
        expect(!info.changed());
        expect(count_tag_in_block(body, DerivedInstructionTag::LOOP) == 1u);
        expect_verify(m);
        expect(!memcpy_opt_pass_run_on_module(&m).changed());
    };
}

// ---------------------------------------------------------------------------
// merged_load_store_motion
// ---------------------------------------------------------------------------

void reg_merged_load_store_motion() {

    "mlsm_hoist_diamond_buffer_read"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *out_buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *entry = k->create_body_block();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *merge_block = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one_u = uint_const(m, 1u);
        auto *one_i = int_const(m, 1);
        auto *two_i = int_const(m, 2);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(cond, true_block, false_block);
        b.set_insertion_point(true_block);
        auto *read_t = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ,
                              {buffer, zero});
        auto *used_t = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD,
                              {read_t, one_i});
        b.call(ResourceWriteOp::BUFFER_WRITE, {out_buffer, zero, used_t});
        b.br(merge_block);
        b.set_insertion_point(false_block);
        auto *read_f = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ,
                              {buffer, zero});
        auto *used_f = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD,
                              {read_f, two_i});
        b.call(ResourceWriteOp::BUFFER_WRITE, {out_buffer, one_u, used_f});
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        b.return_void();

        expect_verify(m);
        auto info = merged_load_store_motion_pass_run_on_module(&m);
        expect(info.hoisted_load_count == 1u);
        expect(info.sunk_store_count == 0u);
        expect(info.changed());
        expect(count_tag_in_block(true_block, DerivedInstructionTag::RESOURCE_READ) == 0u);
        expect(count_tag_in_block(false_block, DerivedInstructionTag::RESOURCE_READ) == 0u);
        expect(count_tag_in_block(entry, DerivedInstructionTag::RESOURCE_READ) == 1u);
        ResourceReadInst *hoisted = nullptr;
        for (auto *inst : entry->instructions()) {
            if (inst->isa<ResourceReadInst>()) {
                hoisted = static_cast<ResourceReadInst *>(inst);
            }
        }
        expect(hoisted != nullptr);
        if (hoisted != nullptr) {
            expect(hoisted->op() == ResourceReadOp::BUFFER_READ);
            expect(hoisted->operand(0) == buffer);
            expect(hoisted->operand(1) == zero);
            expect(used_t->operand(0) == hoisted);
            expect(used_f->operand(0) == hoisted);
        }
        expect_verify(m);
        expect(!merged_load_store_motion_pass_run_on_module(&m).changed());
    };

    "mlsm_hoist_diamond_local_load"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *out_buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *entry = k->create_body_block();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *merge_block = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one_u = uint_const(m, 1u);
        auto *one_i = int_const(m, 1);
        auto *two_i = int_const(m, 2);
        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *slot = b.alloca_local(Type::of<int>());
        b.store(slot, one_i);
        b.cond_br(cond, true_block, false_block);
        b.set_insertion_point(true_block);
        auto *load_t = b.load(Type::of<int>(), slot);
        auto *used_t = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD,
                              {load_t, one_i});
        b.call(ResourceWriteOp::BUFFER_WRITE, {out_buffer, zero, used_t});
        b.br(merge_block);
        b.set_insertion_point(false_block);
        auto *load_f = b.load(Type::of<int>(), slot);
        auto *used_f = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD,
                              {load_f, two_i});
        b.call(ResourceWriteOp::BUFFER_WRITE, {out_buffer, one_u, used_f});
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        b.return_void();

        expect_verify(m);
        auto info = merged_load_store_motion_pass_run_on_module(&m);
        expect(info.hoisted_load_count == 1u);
        expect(info.sunk_store_count == 0u);
        expect(count_tag_in_block(true_block, DerivedInstructionTag::LOAD) == 0u);
        expect(count_tag_in_block(false_block, DerivedInstructionTag::LOAD) == 0u);
        expect(count_tag_in_block(entry, DerivedInstructionTag::LOAD) == 1u);
        LoadInst *hoisted = nullptr;
        for (auto *inst : entry->instructions()) {
            if (inst->isa<LoadInst>()) {
                hoisted = static_cast<LoadInst *>(inst);
            }
        }
        expect(hoisted != nullptr);
        if (hoisted != nullptr) {
            expect(hoisted->variable() == slot);
            expect(used_t->operand(0) == hoisted);
            expect(used_f->operand(0) == hoisted);
        }
        expect_verify(m);
        expect(!merged_load_store_motion_pass_run_on_module(&m).changed());
    };

    "mlsm_sink_diamond_buffer_write_with_phi"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *entry = k->create_body_block();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *merge_block = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one_u = uint_const(m, 1u);
        auto *one_i = int_const(m, 1);
        auto *two_i = int_const(m, 2);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(cond, true_block, false_block);
        b.set_insertion_point(true_block);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, one_i});
        b.br(merge_block);
        b.set_insertion_point(false_block);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, two_i});
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        auto *read = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ,
                            {buffer, zero});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, one_u, read});
        b.return_void();

        expect_verify(m);
        auto info = merged_load_store_motion_pass_run_on_module(&m);
        expect(info.sunk_store_count == 1u);
        expect(info.hoisted_load_count == 0u);
        expect(count_tag_in_block(true_block, DerivedInstructionTag::RESOURCE_WRITE) == 0u);
        expect(count_tag_in_block(false_block, DerivedInstructionTag::RESOURCE_WRITE) == 0u);
        expect(count_phi_in_block(merge_block) == 1u);
        ResourceWriteInst *sunk = nullptr;
        for (auto *inst : merge_block->instructions()) {
            if (!inst->isa<ResourceWriteInst>()) { continue; }
            auto *write = static_cast<ResourceWriteInst *>(inst);
            if (write->operand_count() == 3u && write->operand(1) == zero &&
                write->operand(0) == buffer) {
                sunk = write;
                break;
            }
        }
        expect(sunk != nullptr);
        if (sunk != nullptr) {
            expect(sunk->op() == ResourceWriteOp::BUFFER_WRITE);
            auto *value = sunk->operand(2);
            expect(value != nullptr && value->isa<PhiInst>());
            if (value != nullptr && value->isa<PhiInst>()) {
                auto *phi = static_cast<PhiInst *>(value);
                expect(phi->incoming_count() == 2u);
                Value *from_t = nullptr;
                Value *from_f = nullptr;
                for (size_t i = 0u; i < phi->incoming_count(); ++i) {
                    auto incoming = phi->incoming(i);
                    if (incoming.block == true_block) { from_t = incoming.value; }
                    if (incoming.block == false_block) { from_f = incoming.value; }
                }
                expect(from_t == one_i);
                expect(from_f == two_i);
            }
        }
        expect_verify(m);
        expect(!merged_load_store_motion_pass_run_on_module(&m).changed());
    };

    "mlsm_sink_local_store_reuses_common_value"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *entry = k->create_body_block();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *merge_block = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one_i = int_const(m, 1);
        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *slot = b.alloca_local(Type::of<int>());
        b.cond_br(cond, true_block, false_block);
        b.set_insertion_point(true_block);
        b.store(slot, one_i);
        b.br(merge_block);
        b.set_insertion_point(false_block);
        b.store(slot, one_i);
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        auto *read = b.load(Type::of<int>(), slot);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, read});
        b.return_void();

        expect_verify(m);
        auto info = merged_load_store_motion_pass_run_on_module(&m);
        expect(info.sunk_store_count == 1u);
        expect(count_tag_in_block(true_block, DerivedInstructionTag::STORE) == 0u);
        expect(count_tag_in_block(false_block, DerivedInstructionTag::STORE) == 0u);
        expect(count_phi_in_block(merge_block) == 0u);
        expect(count_tag_in_block(merge_block, DerivedInstructionTag::STORE) == 1u);
        // The sunk store executes after the phis and before the read.
        Instruction *sunk_store = nullptr;
        Instruction *merge_read = nullptr;
        for (auto *inst : merge_block->instructions()) {
            if (inst->isa<StoreInst>()) { sunk_store = inst; }
            if (inst->isa<LoadInst>()) { merge_read = inst; }
        }
        expect(sunk_store != nullptr && merge_read != nullptr);
        if (sunk_store != nullptr && merge_read != nullptr) {
            expect(appears_before(merge_block, sunk_store, merge_read));
            expect(static_cast<StoreInst *>(sunk_store)->value() == one_i);
        }
        expect_verify(m);
        expect(!merged_load_store_motion_pass_run_on_module(&m).changed());
    };

    "mlsm_refuses_merge_with_extra_predecessor"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *cond2 = k->create_value_argument(Type::of<bool>());
        auto *entry = k->create_body_block();
        auto *header = def->create_basic_block();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *other_pred = def->create_basic_block();
        auto *merge_block = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one_i = int_const(m, 1);
        auto *two_i = int_const(m, 2);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(cond, header, other_pred);
        b.set_insertion_point(header);
        b.cond_br(cond2, true_block, false_block);
        b.set_insertion_point(true_block);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, one_i});
        b.br(merge_block);
        b.set_insertion_point(false_block);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, two_i});
        b.br(merge_block);
        b.set_insertion_point(other_pred);
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        b.return_void();

        expect_verify(m);
        auto info = merged_load_store_motion_pass_run_on_module(&m);
        expect(info.sunk_store_count == 0u);
        expect(info.hoisted_load_count == 0u);
        expect(!info.changed());
        expect(count_tag_in_block(true_block, DerivedInstructionTag::RESOURCE_WRITE) == 1u);
        expect(count_tag_in_block(false_block, DerivedInstructionTag::RESOURCE_WRITE) == 1u);
        expect_verify(m);
        expect(!merged_load_store_motion_pass_run_on_module(&m).changed());
    };

    "mlsm_refuses_aliasing_write_before_load"_test = [] {
        for (auto with_barrier : {false, true}) {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
            auto *out_buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *entry = k->create_body_block();
            auto *true_block = def->create_basic_block();
            auto *false_block = def->create_basic_block();
            auto *merge_block = def->create_basic_block();
            auto *zero = uint_const(m, 0u);
            auto *one_u = uint_const(m, 1u);
            auto *one_i = int_const(m, 1);
            auto *two_i = int_const(m, 2);
            XIRBuilder b;
            b.set_insertion_point(entry);
            b.cond_br(cond, true_block, false_block);
            b.set_insertion_point(true_block);
            b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, one_i});
            if (with_barrier) { b.synchronize_block(); }
            auto *read_t = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ,
                                  {buffer, zero});
            auto *used_t = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD,
                                  {read_t, one_i});
            b.call(ResourceWriteOp::BUFFER_WRITE, {out_buffer, zero, used_t});
            b.br(merge_block);
            b.set_insertion_point(false_block);
            b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, two_i});
            if (with_barrier) { b.synchronize_block(); }
            auto *read_f = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ,
                                  {buffer, zero});
            auto *used_f = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD,
                                  {read_f, two_i});
            b.call(ResourceWriteOp::BUFFER_WRITE, {out_buffer, one_u, used_f});
            b.br(merge_block);
            b.set_insertion_point(merge_block);
            b.return_void();

            expect_verify(m);
            auto info = merged_load_store_motion_pass_run_on_module(&m);
            expect(info.hoisted_load_count == 0u);
            expect(info.sunk_store_count == 0u);
            expect(count_tag_in_block(true_block, DerivedInstructionTag::RESOURCE_READ) == 1u);
            expect(count_tag_in_block(false_block, DerivedInstructionTag::RESOURCE_READ) == 1u);
            expect_verify(m);
            expect(!merged_load_store_motion_pass_run_on_module(&m).changed());
        }
    };

    "mlsm_refuses_barrier_after_store"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *entry = k->create_body_block();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *merge_block = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one_i = int_const(m, 1);
        auto *two_i = int_const(m, 2);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(cond, true_block, false_block);
        b.set_insertion_point(true_block);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, one_i});
        b.synchronize_block();
        b.br(merge_block);
        b.set_insertion_point(false_block);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, two_i});
        b.synchronize_block();
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        b.return_void();

        expect_verify(m);
        auto info = merged_load_store_motion_pass_run_on_module(&m);
        expect(info.sunk_store_count == 0u);
        expect(count_tag_in_block(true_block, DerivedInstructionTag::RESOURCE_WRITE) == 1u);
        expect(count_tag_in_block(false_block, DerivedInstructionTag::RESOURCE_WRITE) == 1u);
        expect_verify(m);
        expect(!merged_load_store_motion_pass_run_on_module(&m).changed());
    };

    "mlsm_refuses_aliasing_read_after_store"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *out_buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *entry = k->create_body_block();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *merge_block = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one_u = uint_const(m, 1u);
        auto *one_i = int_const(m, 1);
        auto *two_i = int_const(m, 2);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(cond, true_block, false_block);
        b.set_insertion_point(true_block);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, one_i});
        auto *read_t = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ,
                              {buffer, zero});
        b.call(ResourceWriteOp::BUFFER_WRITE, {out_buffer, zero, read_t});
        b.br(merge_block);
        b.set_insertion_point(false_block);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, two_i});
        auto *read_f = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ,
                              {buffer, zero});
        b.call(ResourceWriteOp::BUFFER_WRITE, {out_buffer, one_u, read_f});
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        b.return_void();

        expect_verify(m);
        auto info = merged_load_store_motion_pass_run_on_module(&m);
        expect(info.sunk_store_count == 0u);
        expect(count_tag_in_block(true_block, DerivedInstructionTag::RESOURCE_WRITE) == 2u);
        expect(count_tag_in_block(false_block, DerivedInstructionTag::RESOURCE_WRITE) == 2u);
        expect_verify(m);
        expect(!merged_load_store_motion_pass_run_on_module(&m).changed());
    };

    "mlsm_structured_cfg_fails_closed"_test = [] {
        Module m;
        auto *body = make_structured_loop_kernel(m);
        expect_verify(m);
        auto info = merged_load_store_motion_pass_run_on_module(&m);
        expect(!info.changed());
        expect(info.skipped_function_count == 1u);
        expect(count_tag_in_block(body, DerivedInstructionTag::LOOP) == 1u);
        expect_verify(m);
        expect(!merged_load_store_motion_pass_run_on_module(&m).changed());
    };

    "mlsm_enables_if_conversion"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *entry = k->create_body_block();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *merge_block = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one_i = int_const(m, 1);
        auto *two_i = int_const(m, 2);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(cond, true_block, false_block);
        b.set_insertion_point(true_block);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, one_i});
        b.br(merge_block);
        b.set_insertion_point(false_block);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, two_i});
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        b.return_void();

        expect_verify(m);
        auto mlsm = merged_load_store_motion_pass_run_on_module(&m);
        expect(mlsm.sunk_store_count == 1u);
        expect_verify(m);
        auto conversion = if_conversion_pass_run_on_module(&m);
        expect(conversion.converted_diamond_count == 1u);
        expect(conversion.changed());
        expect_verify(m);
        expect(!merged_load_store_motion_pass_run_on_module(&m).changed());
    };
}

// ---------------------------------------------------------------------------
// sink
// ---------------------------------------------------------------------------

void reg_sink() {

    "sink_pure_ops_into_dominated_successor"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *a = k->create_value_argument(Type::of<int>());
        auto *b_arg = k->create_value_argument(Type::of<int>());
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *entry = k->create_body_block();
        auto *next = def->create_basic_block();
        auto *left = def->create_basic_block();
        auto *right = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one_u = uint_const(m, 1u);
        auto *one_i = int_const(m, 1);
        auto *two_i = int_const(m, 2);
        auto *three_i = int_const(m, 3);
        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *x = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {a, b_arg});
        auto *y = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {x, one_i});
        b.br(next);
        b.set_insertion_point(next);
        b.cond_br(cond, left, right);
        b.set_insertion_point(left);
        auto *z = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {y, two_i});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, z});
        b.br(exit);
        b.set_insertion_point(right);
        auto *w = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {y, three_i});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, one_u, w});
        b.br(exit);
        b.set_insertion_point(exit);
        b.return_void();

        expect_verify(m);
        auto info = sink_pass_run_on_module(&m);
        expect(info.sunk_inst_count == 2u);
        expect(info.changed());
        expect(x->parent_block() == next);
        expect(y->parent_block() == next);
        expect(appears_before(next, x, y));
        expect(count_tag_in_block(entry, DerivedInstructionTag::ARITHMETIC) == 0u);
        expect_verify(m);
        expect(!sink_pass_run_on_module(&m).changed());
    };

    "sink_respects_phi_incoming_dominance"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *a = k->create_value_argument(Type::of<int>());
        auto *c = k->create_value_argument(Type::of<int>());
        auto *zero = uint_const(m, 0u);
        auto *entry = k->create_body_block();
        auto *next = def->create_basic_block();
        auto *exit = def->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *x = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {a, c});
        b.br(next);
        b.set_insertion_point(next);
        auto *phi = b.phi(Type::of<int>());
        phi->add_incoming(x, entry);
        auto *y = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {phi, a});
        b.br(exit);
        b.set_insertion_point(exit);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, y});
        b.return_void();

        expect_verify(m);
        auto info = sink_pass_run_on_module(&m);
        expect(info.sunk_inst_count == 0u);
        expect(!info.changed());
        expect(x->parent_block() == entry);
        expect_verify(m);
        expect(!sink_pass_run_on_module(&m).changed());
    };

    "sink_refuses_deeper_natural_loop"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *a = k->create_value_argument(Type::of<int>());
        auto *b_arg = k->create_value_argument(Type::of<int>());
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *zero = uint_const(m, 0u);
        auto *one_i = int_const(m, 1);
        auto *entry = k->create_body_block();
        auto *header = def->create_basic_block();
        auto *loop_body = def->create_basic_block();
        auto *exit = def->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *x = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {a, b_arg});
        b.br(header);
        b.set_insertion_point(header);
        b.cond_br(cond, loop_body, exit);
        b.set_insertion_point(loop_body);
        b.br(header);
        b.set_insertion_point(exit);
        auto *z = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {x, one_i});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, z});
        b.return_void();

        expect_verify(m);
        auto info = sink_pass_run_on_module(&m);
        expect(info.sunk_inst_count == 0u);
        expect(info.rejected_deeper_loop_count == 1u);
        expect(!info.changed());
        expect(x->parent_block() == entry);
        expect_verify(m);
        expect(!sink_pass_run_on_module(&m).changed());
    };

    "sink_fails_closed_on_coro_boundary"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *a = k->create_value_argument(Type::of<int>());
        auto *b_arg = k->create_value_argument(Type::of<int>());
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *one_i = int_const(m, 1);
        auto *entry = k->create_body_block();
        auto *next = def->create_basic_block();
        auto *left = def->create_basic_block();
        auto *suspend = def->create_basic_block();
        auto *exit = def->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *x = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {a, b_arg});
        b.br(next);
        b.set_insertion_point(next);
        b.cond_br(cond, left, suspend);
        b.set_insertion_point(left);
        auto *z = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {x, one_i});
        b.br(next);
        b.set_insertion_point(suspend);
        b.coro_suspend(7u, "suspend", nullptr);
        b.set_insertion_point(exit);
        b.return_void();
        static_cast<void>(z);

        expect_verify(m);
        auto sink_info = sink_pass_run_on_module(&m);
        expect(sink_info.sunk_inst_count == 0u);
        expect(sink_info.skipped_function_count == 1u);
        expect(x->parent_block() == entry);
        auto hoist_info = gvn_hoist_pass_run_on_module(&m);
        expect(hoist_info.hoisted_inst_count == 0u);
        expect(hoist_info.skipped_function_count == 1u);
        auto gvn_sink_info = gvn_sink_pass_run_on_module(&m);
        expect(gvn_sink_info.sunk_inst_count == 0u);
        expect(gvn_sink_info.skipped_function_count == 1u);
        expect_verify(m);
        expect(!sink_pass_run_on_module(&m).changed());
        expect(!gvn_hoist_pass_run_on_module(&m).changed());
        expect(!gvn_sink_pass_run_on_module(&m).changed());
    };

    "sink_structured_cfg_fails_closed"_test = [] {
        Module m;
        auto *body = make_structured_loop_kernel(m);
        expect_verify(m);
        auto info = sink_pass_run_on_module(&m);
        expect(!info.changed());
        expect(info.skipped_function_count == 1u);
        expect(count_tag_in_block(body, DerivedInstructionTag::LOOP) == 1u);
        expect_verify(m);
        expect(!sink_pass_run_on_module(&m).changed());
    };
}

// ---------------------------------------------------------------------------
// gvn_hoist
// ---------------------------------------------------------------------------

void reg_gvn_hoist() {

    "gvn_hoist_pure_across_diamond"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *a = k->create_value_argument(Type::of<int>());
        auto *b_arg = k->create_value_argument(Type::of<int>());
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *entry = k->create_body_block();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *merge_block = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one_u = uint_const(m, 1u);
        auto *one_i = int_const(m, 1);
        auto *two_i = int_const(m, 2);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(cond, true_block, false_block);
        b.set_insertion_point(true_block);
        auto *xt = b.call(Type::of<int>(), ArithmeticOp::BINARY_MUL, {a, b_arg});
        auto *yt = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {xt, one_i});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, yt});
        b.br(merge_block);
        b.set_insertion_point(false_block);
        auto *xf = b.call(Type::of<int>(), ArithmeticOp::BINARY_MUL, {a, b_arg});
        auto *yf = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {xf, two_i});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, one_u, yf});
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        b.return_void();

        expect_verify(m);
        auto info = gvn_hoist_pass_run_on_module(&m);
        expect(info.hoisted_inst_count == 1u);
        expect(info.changed());
        expect(count_tag_in_block(entry, DerivedInstructionTag::ARITHMETIC) == 1u);
        expect(count_tag_in_block(true_block, DerivedInstructionTag::ARITHMETIC) == 1u);
        expect(count_tag_in_block(false_block, DerivedInstructionTag::ARITHMETIC) == 1u);
        // The surviving per-arm arithmetic is the consumer add.
        Instruction *hoisted = nullptr;
        for (auto *inst : entry->instructions()) {
            if (inst->isa<ArithmeticInst>()) {
                hoisted = inst;
            }
        }
        expect(hoisted != nullptr);
        if (hoisted != nullptr) {
            expect(static_cast<ArithmeticInst *>(hoisted)->op() ==
                   ArithmeticOp::BINARY_MUL);
            expect(yt->operand(0) == hoisted);
            expect(yf->operand(0) == hoisted);
        }
        expect_verify(m);
        expect(!gvn_hoist_pass_run_on_module(&m).changed());
    };

    "gvn_hoist_memory_ssa_read_across_diamond"_test = [] {
        for (auto with_header_clobber : {false, true}) {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
            auto *out_buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *entry = k->create_body_block();
            auto *true_block = def->create_basic_block();
            auto *false_block = def->create_basic_block();
            auto *merge_block = def->create_basic_block();
            auto *zero = uint_const(m, 0u);
            auto *one_u = uint_const(m, 1u);
            auto *one_i = int_const(m, 1);
            auto *two_i = int_const(m, 2);
            XIRBuilder b;
            b.set_insertion_point(entry);
            if (with_header_clobber) {
                b.call(ResourceWriteOp::BUFFER_WRITE,
                       {out_buffer, uint_const(m, 5u), one_i});
            }
            b.cond_br(cond, true_block, false_block);
            b.set_insertion_point(true_block);
            auto *read_t = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ,
                                  {buffer, zero});
            auto *used_t = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD,
                                  {read_t, one_i});
            b.call(ResourceWriteOp::BUFFER_WRITE, {out_buffer, zero, used_t});
            b.br(merge_block);
            b.set_insertion_point(false_block);
            auto *read_f = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ,
                                  {buffer, zero});
            auto *used_f = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD,
                                  {read_f, two_i});
            b.call(ResourceWriteOp::BUFFER_WRITE, {out_buffer, one_u, used_f});
            b.br(merge_block);
            b.set_insertion_point(merge_block);
            b.return_void();

            expect_verify(m);
            auto info = gvn_hoist_pass_run_on_module(&m);
            expect(info.hoisted_inst_count == 1u);
            expect(count_tag_in_block(entry, DerivedInstructionTag::RESOURCE_READ) == 1u);
            expect(count_tag_in_block(true_block, DerivedInstructionTag::RESOURCE_READ) == 0u);
            expect(count_tag_in_block(false_block, DerivedInstructionTag::RESOURCE_READ) == 0u);
            ResourceReadInst *hoisted = nullptr;
            for (auto *inst : entry->instructions()) {
                if (inst->isa<ResourceReadInst>()) {
                    hoisted = static_cast<ResourceReadInst *>(inst);
                }
            }
            expect(hoisted != nullptr);
            if (hoisted != nullptr) {
                expect(hoisted->operand(0) == buffer);
                expect(used_t->operand(0) == hoisted);
                expect(used_f->operand(0) == hoisted);
            }
            expect_verify(m);
            expect(!gvn_hoist_pass_run_on_module(&m).changed());
        }
    };

    "gvn_hoist_refuses_clobbered_read"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *out_buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *entry = k->create_body_block();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *merge_block = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one_u = uint_const(m, 1u);
        auto *one_i = int_const(m, 1);
        auto *two_i = int_const(m, 2);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(cond, true_block, false_block);
        b.set_insertion_point(true_block);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, one_i});
        auto *read_t = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ,
                              {buffer, zero});
        auto *used_t = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD,
                              {read_t, one_i});
        b.call(ResourceWriteOp::BUFFER_WRITE, {out_buffer, zero, used_t});
        b.br(merge_block);
        b.set_insertion_point(false_block);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, two_i});
        auto *read_f = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ,
                              {buffer, zero});
        auto *used_f = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD,
                              {read_f, one_i});
        b.call(ResourceWriteOp::BUFFER_WRITE, {out_buffer, one_u, used_f});
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        b.return_void();

        expect_verify(m);
        auto info = gvn_hoist_pass_run_on_module(&m);
        expect(info.hoisted_inst_count == 0u);
        expect(!info.changed());
        expect(count_tag_in_block(true_block, DerivedInstructionTag::RESOURCE_READ) == 1u);
        expect(count_tag_in_block(false_block, DerivedInstructionTag::RESOURCE_READ) == 1u);
        expect_verify(m);
        expect(!gvn_hoist_pass_run_on_module(&m).changed());
    };

    "gvn_hoist_per_branch_budget_cap"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *a = k->create_value_argument(Type::of<int>());
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *entry = k->create_body_block();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *merge_block = def->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(cond, true_block, false_block);
        luisa::vector<Instruction *> arm_values_t;
        luisa::vector<Instruction *> arm_values_f;
        b.set_insertion_point(true_block);
        for (int i = 0; i < 9; ++i) {
            auto *constant = int_const(m, i + 1);
            arm_values_t.emplace_back(
                b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {a, constant}));
            b.set_insertion_point(false_block);
            arm_values_f.emplace_back(
                b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {a, constant}));
            b.set_insertion_point(true_block);
        }
        for (int i = 0; i < 9; ++i) {
            b.set_insertion_point(true_block);
            b.call(ResourceWriteOp::BUFFER_WRITE,
                   {buffer, uint_const(m, static_cast<uint32_t>(i)),
                    arm_values_t[static_cast<size_t>(i)]});
            b.set_insertion_point(false_block);
            b.call(ResourceWriteOp::BUFFER_WRITE,
                   {buffer, uint_const(m, static_cast<uint32_t>(i)),
                    arm_values_f[static_cast<size_t>(i)]});
        }
        b.set_insertion_point(true_block);
        b.br(merge_block);
        b.set_insertion_point(false_block);
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        b.return_void();

        expect_verify(m);
        auto first = gvn_hoist_pass_run_on_function(k);
        expect(first.hoisted_inst_count == 8u);
        expect(first.budget_rejected_count == 1u);
        expect(count_tag_in_block(entry, DerivedInstructionTag::ARITHMETIC) == 8u);
        expect_verify(m);
        // The per-branch budget is a per-invocation guard; a second call with a
        // larger budget hoists the single remaining candidate to a fixed point.
        auto second = gvn_hoist_pass_run_on_function(
            k, GVNHoistOptions{.max_hoisted_per_branch = 16u});
        expect(second.hoisted_inst_count == 1u);
        expect(second.budget_rejected_count == 0u);
        expect(count_tag_in_block(entry, DerivedInstructionTag::ARITHMETIC) == 9u);
        expect_verify(m);
        auto third = gvn_hoist_pass_run_on_function(
            k, GVNHoistOptions{.max_hoisted_per_branch = 16u});
        expect(!third.changed());
        expect_verify(m);
    };

    "gvn_hoist_structured_cfg_fails_closed"_test = [] {
        Module m;
        auto *body = make_structured_loop_kernel(m);
        expect_verify(m);
        auto info = gvn_hoist_pass_run_on_module(&m);
        expect(!info.changed());
        expect(info.skipped_function_count == 1u);
        expect(count_tag_in_block(body, DerivedInstructionTag::LOOP) == 1u);
        expect_verify(m);
        expect(!gvn_hoist_pass_run_on_module(&m).changed());
    };
}

// ---------------------------------------------------------------------------
// gvn_sink
// ---------------------------------------------------------------------------

void reg_gvn_sink() {

    "gvn_sink_equivalent_merge_ops_with_phi"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *a = k->create_value_argument(Type::of<int>());
        auto *b_arg = k->create_value_argument(Type::of<int>());
        auto *c = k->create_value_argument(Type::of<int>());
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *entry = k->create_body_block();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *merge_block = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one_i = int_const(m, 1);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(cond, true_block, false_block);
        b.set_insertion_point(true_block);
        auto *xt = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {a, b_arg});
        b.br(merge_block);
        b.set_insertion_point(false_block);
        auto *xf = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {a, c});
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        auto *phi = b.phi(Type::of<int>());
        phi->add_incoming(xt, true_block);
        phi->add_incoming(xf, false_block);
        auto *r = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {phi, one_i});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, r});
        b.return_void();

        expect_verify(m);
        auto info = gvn_sink_pass_run_on_module(&m);
        expect(info.sunk_inst_count == 1u);
        expect(info.created_phi_count == 1u);
        expect(info.rejected_operand_diff_count == 0u);
        expect(info.changed());
        expect(count_tag_in_block(true_block, DerivedInstructionTag::ARITHMETIC) == 0u);
        expect(count_tag_in_block(false_block, DerivedInstructionTag::ARITHMETIC) == 0u);
        // The old merge phi collapses into the sunk value; one operand phi
        // (b vs c) is created, followed by the sunk add and the consumer add.
        expect(count_phi_in_block(merge_block) == 1u);
        expect(count_tag_in_block(merge_block, DerivedInstructionTag::ARITHMETIC) == 2u);
        ArithmeticInst *sunk = nullptr;
        PhiInst *operand_phi = nullptr;
        for (auto *inst : merge_block->instructions()) {
            if (inst->isa<ArithmeticInst>() && inst != r) {
                sunk = static_cast<ArithmeticInst *>(inst);
            }
            if (inst->isa<PhiInst>()) {
                operand_phi = static_cast<PhiInst *>(inst);
            }
        }
        expect(sunk != nullptr && operand_phi != nullptr);
        if (sunk != nullptr && operand_phi != nullptr) {
            expect(sunk->op() == ArithmeticOp::BINARY_ADD);
            expect(sunk->operand(0) == a);
            expect(sunk->operand(1) == operand_phi);
            expect(r->operand(0) == sunk);
            expect(operand_phi->incoming_count() == 2u);
            Value *from_t = nullptr;
            Value *from_f = nullptr;
            for (size_t i = 0u; i < operand_phi->incoming_count(); ++i) {
                auto incoming = operand_phi->incoming(i);
                if (incoming.block == true_block) { from_t = incoming.value; }
                if (incoming.block == false_block) { from_f = incoming.value; }
            }
            expect(from_t == b_arg);
            expect(from_f == c);
        }
        expect_verify(m);
        expect(!gvn_sink_pass_run_on_module(&m).changed());
    };

    "gvn_sink_rejects_operand_diff_cap"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *a1 = k->create_value_argument(Type::of<int>());
        auto *b1 = k->create_value_argument(Type::of<int>());
        auto *c1 = k->create_value_argument(Type::of<int>());
        auto *a2 = k->create_value_argument(Type::of<int>());
        auto *b2 = k->create_value_argument(Type::of<int>());
        auto *c2 = k->create_value_argument(Type::of<int>());
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *entry = k->create_body_block();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *merge_block = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one_i = int_const(m, 1);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(cond, true_block, false_block);
        b.set_insertion_point(true_block);
        auto *xt = b.call(Type::of<int>(), ArithmeticOp::CLAMP, {a1, b1, c1});
        b.br(merge_block);
        b.set_insertion_point(false_block);
        auto *xf = b.call(Type::of<int>(), ArithmeticOp::CLAMP, {a2, b2, c2});
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        auto *phi = b.phi(Type::of<int>());
        phi->add_incoming(xt, true_block);
        phi->add_incoming(xf, false_block);
        auto *r = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {phi, one_i});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, r});
        b.return_void();

        expect_verify(m);
        auto rejected = gvn_sink_pass_run_on_module(&m);
        expect(rejected.sunk_inst_count == 0u);
        expect(rejected.rejected_operand_diff_count == 1u);
        expect(!rejected.changed());
        expect(count_tag_in_block(true_block, DerivedInstructionTag::ARITHMETIC) == 1u);
        expect(count_tag_in_block(false_block, DerivedInstructionTag::ARITHMETIC) == 1u);
        expect_verify(m);

        // Raising the operand-difference cap allows the sink.
        auto accepted = gvn_sink_pass_run_on_function(
            k, GVNSinkOptions{.max_differing_operands = 3u});
        expect(accepted.sunk_inst_count == 1u);
        expect(accepted.created_phi_count == 3u);
        expect(accepted.rejected_operand_diff_count == 0u);
        expect(count_phi_in_block(merge_block) == 3u);
        expect(count_tag_in_block(merge_block, DerivedInstructionTag::ARITHMETIC) == 2u);
        expect_verify(m);
        expect(!gvn_sink_pass_run_on_module(&m).changed());
    };

    "gvn_sink_refuses_non_merge_phi_uses"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *a = k->create_value_argument(Type::of<int>());
        auto *b_arg = k->create_value_argument(Type::of<int>());
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *entry = k->create_body_block();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *merge_block = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one_u = uint_const(m, 1u);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(cond, true_block, false_block);
        b.set_insertion_point(true_block);
        auto *xt = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {a, b_arg});
        // The op result is consumed inside its own arm, so it cannot move.
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, xt});
        b.br(merge_block);
        b.set_insertion_point(false_block);
        auto *xf = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {a, b_arg});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, one_u, xf});
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        b.return_void();

        expect_verify(m);
        auto info = gvn_sink_pass_run_on_module(&m);
        expect(info.sunk_inst_count == 0u);
        expect(!info.changed());
        expect(xt->parent_block() == true_block);
        expect(xf->parent_block() == false_block);
        expect_verify(m);
        expect(!gvn_sink_pass_run_on_module(&m).changed());
    };

    "gvn_sink_structured_cfg_fails_closed"_test = [] {
        Module m;
        auto *body = make_structured_loop_kernel(m);
        expect_verify(m);
        auto info = gvn_sink_pass_run_on_module(&m);
        expect(!info.changed());
        expect(info.skipped_function_count == 1u);
        expect(count_tag_in_block(body, DerivedInstructionTag::LOOP) == 1u);
        expect_verify(m);
        expect(!gvn_sink_pass_run_on_module(&m).changed());
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    reg_memcpy_opt();
    reg_merged_load_store_motion();
    reg_sink();
    reg_gvn_hoist();
    reg_gvn_sink();
    return 0;
}
