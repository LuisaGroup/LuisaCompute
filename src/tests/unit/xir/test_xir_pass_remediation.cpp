// Targeted regression tests for the XIR pass remediation plan (C01-C18).
#include "ut/ut.hpp"

#include <luisa/ast/type.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/assume.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/passes/adce.h>
#include <luisa/xir/passes/alias_analysis.h>
#include <luisa/xir/passes/cvp.h>
#include <luisa/xir/passes/dead_store_elimination.h>
#include <luisa/xir/passes/demanded_bits.h>
#include <luisa/xir/passes/early_cse.h>
#include <luisa/xir/passes/gvn_hoist_sink.h>
#include <luisa/xir/passes/inst_combine.h>
#include <luisa/xir/passes/lcssa.h>
#include <luisa/xir/passes/licm.h>
#include <luisa/xir/passes/loop_idiom.h>
#include <luisa/xir/passes/memory_ssa.h>
#include <luisa/xir/passes/memcpy_opt.h>
#include <luisa/xir/passes/slp_vectorization.h>
#include <luisa/xir/verifier.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

[[nodiscard]] Constant *uint_const(Module &m, uint32_t value) noexcept {
    return m.create_constant(Type::of<uint32_t>(), &value);
}

[[nodiscard]] Constant *int_const(Module &m, int32_t value) noexcept {
    return m.create_constant(Type::of<int32_t>(), &value);
}

[[nodiscard]] Constant *float_const(Module &m, float value) noexcept {
    return m.create_constant(Type::of<float>(), &value);
}

void expect_verify(Module &m) noexcept {
    auto result = xir_verify_module(&m);
    expect(result.succeeded())
        << (result.errors.empty() ?
                "unknown XIR verification error" :
                result.errors.front().message.c_str());
}

[[nodiscard]] size_t count_tag(BasicBlock *block,
                               DerivedInstructionTag tag) noexcept {
    auto count = size_t{0u};
    for (auto *inst : block->instructions()) {
        if (inst->derived_instruction_tag() == tag) { ++count; }
    }
    return count;
}

[[nodiscard]] size_t count_tag_exact(FunctionDefinition *def,
                                     DerivedInstructionTag tag) noexcept {
    auto count = size_t{0u};
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->derived_instruction_tag() == tag) { ++count; }
    });
    return count;
}

}// namespace

// C01: chained slot forwarding must not leave a dangling load reference.
static void reg_c01_memcpy_opt() {
    "memcpy_opt_chained_slot_forwarding_no_uaf"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer =
            k->create_resource_argument(Type::buffer(Type::of<int32_t>()));
        auto *body = k->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *seven = int_const(m, 7);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *slot_a = b.alloca_local(Type::of<int32_t>());
        auto *slot_b = b.alloca_local(Type::of<int32_t>());
        auto *slot_c = b.alloca_local(Type::of<int32_t>());
        b.store(slot_a, seven);
        auto *load_a = b.load(Type::of<int32_t>(), slot_a);
        // Pre-store loads keep redundant-local-copy elimination from
        // rewriting the chain before slot forwarding sees it.
        static_cast<void>(b.load(Type::of<int32_t>(), slot_b));
        b.store(slot_b, load_a);
        auto *load_b = b.load(Type::of<int32_t>(), slot_b);
        static_cast<void>(b.load(Type::of<int32_t>(), slot_c));
        b.store(slot_c, load_b);
        auto *result = b.load(Type::of<int32_t>(), slot_c);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, result});
        b.return_void();
        expect_verify(m);
        auto info = memcpy_opt_pass_run_on_module(&m);
        auto *stored = static_cast<Value *>(nullptr);
        auto store_count = size_t{0u};
        for (auto *inst : body->instructions()) {
            if (!inst->isa<StoreInst>()) { continue; }
            ++store_count;
            auto *store = static_cast<StoreInst *>(inst);
            if (store->variable() == slot_c) { stored = store->value(); }
        }
        expect(info.forwarded_slot_count == 2u);
        expect(info.eliminated_load_count == 2u);
        expect(info.changed());
        expect(store_count >= 1u);
        expect(stored == seven);
        expect_verify(m);
    };
}

// C02: ctz collapse must preserve a live-out odd part x.
static void reg_c02_loop_idiom() {
    "loop_idiom_ctz_live_out_x_odd_part"_test = [] {
        Module m;
        auto *fn = m.create_callable(Type::of<uint32_t>());
        auto *x_arg = fn->create_value_argument(Type::of<uint32_t>());
        auto *preheader = fn->create_body_block();
        auto *header = fn->create_basic_block();
        auto *body = fn->create_basic_block();
        auto *latch = fn->create_basic_block();
        auto *exit = fn->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one = uint_const(m, 1u);
        XIRBuilder b;
        b.set_insertion_point(preheader);
        b.br(header);
        b.set_insertion_point(header);
        auto *x_phi = b.phi(Type::of<uint32_t>());
        auto *c_phi = b.phi(Type::of<uint32_t>());
        auto *and_one = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
                               {x_phi, one});
        auto *even = b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                            {and_one, zero});
        auto *nonzero = b.call(Type::of<bool>(), ArithmeticOp::BINARY_NOT_EQUAL,
                               {x_phi, zero});
        auto *cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_BIT_AND,
                            {even, nonzero});
        b.cond_br(cond, body, exit);
        b.set_insertion_point(body);
        auto *next_x = b.call(Type::of<uint32_t>(),
                              ArithmeticOp::BINARY_SHIFT_RIGHT,
                              {x_phi, one});
        auto *next_c = b.call(Type::of<uint32_t>(),
                              ArithmeticOp::BINARY_ADD,
                              {c_phi, one});
        b.br(latch);
        b.set_insertion_point(latch);
        b.br(header);
        x_phi->add_incoming(x_arg, preheader);
        x_phi->add_incoming(next_x, latch);
        c_phi->add_incoming(zero, preheader);
        c_phi->add_incoming(next_c, latch);
        b.set_insertion_point(exit);
        auto *combined = b.call(Type::of<uint32_t>(),
                                ArithmeticOp::BINARY_ADD,
                                {c_phi, x_phi});
        b.return_(combined);
        expect_verify(m);
        auto info = loop_idiom_pass_run_on_function(fn);
        expect(info.ctz_idiom_count == 1u);
        expect(info.changed());
        expect_verify(m);
    };
}

// C03: scalar promotion must insert the exit store after existing PHIs.
static void reg_c03_licm_exit_phi() {
    "licm_scalar_promotion_exit_has_phi"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *entry = k->create_body_block();
        auto *header = def->create_basic_block();
        auto *body = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one = uint_const(m, 1u);
        auto *bound = uint_const(m, 4u);
        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *acc = b.alloca_local(Type::of<uint32_t>());
        b.store(acc, zero);
        b.br(header);
        b.set_insertion_point(header);
        auto *iv = b.phi(Type::of<uint32_t>());
        auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                           {iv, bound});
        b.cond_br(cmp, body, exit);
        b.set_insertion_point(body);
        auto *loaded = b.load(Type::of<uint32_t>(), acc);
        auto *sum = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                           {loaded, one});
        b.store(acc, sum);
        auto *next = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                            {iv, one});
        b.br(header);
        b.set_insertion_point(exit);
        auto *exit_phi = b.phi(Type::of<uint32_t>());
        b.return_void();
        iv->add_incoming(zero, entry);
        iv->add_incoming(next, body);
        exit_phi->add_incoming(zero, header);
        expect_verify(m);

        auto info = licm_pass_run_on_function(k);
        expect(info.promoted_scalar_count == 1u);
        auto saw_phi = false;
        auto store_after_phi = false;
        for (auto *inst : exit->instructions()) {
            if (inst->isa<PhiInst>()) {
                saw_phi = true;
                continue;
            }
            if (inst->isa<StoreInst>() && saw_phi) {
                store_after_phi = true;
            }
        }
        expect(store_after_phi);
        expect_verify(m);
    };
}

// C04: gvn_sink must not synthesize lvalue or resource PHIs.
static void reg_c04_gvn_sink_phi_legality() {
    "gvn_sink_rejects_lvalue_and_resource_phis"_test = [] {
        // Differing GEP base pointers.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *zero = uint_const(m, 0u);
            auto *entry = k->create_body_block();
            auto *true_block = def->create_basic_block();
            auto *false_block = def->create_basic_block();
            auto *merge = def->create_basic_block();
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *array_type = Type::array(Type::of<uint32_t>(), 4u);
            auto *a = b.alloca_local(array_type);
            auto *c = b.alloca_local(array_type);
            b.cond_br(cond, true_block, false_block);
            b.set_insertion_point(true_block);
            static_cast<void>(
                b.gep(Type::of<uint32_t>(), a, {zero}));
            b.br(merge);
            b.set_insertion_point(false_block);
            static_cast<void>(
                b.gep(Type::of<uint32_t>(), c, {zero}));
            b.br(merge);
            b.set_insertion_point(merge);
            b.return_void();
            expect_verify(m);
            auto info = gvn_sink_pass_run_on_module(&m);
            expect(info.sunk_inst_count == 0u);
            expect(info.created_phi_count == 0u);
            expect(info.rejected_operand_diff_count == 1u);
            expect_verify(m);
        }
        // Differing resource arguments for BUFFER_SIZE queries.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *buffer_a =
                k->create_resource_argument(Type::buffer(Type::of<int32_t>()));
            auto *buffer_b =
                k->create_resource_argument(Type::buffer(Type::of<int32_t>()));
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *entry = k->create_body_block();
            auto *true_block = def->create_basic_block();
            auto *false_block = def->create_basic_block();
            auto *merge = def->create_basic_block();
            XIRBuilder b;
            b.set_insertion_point(entry);
            b.cond_br(cond, true_block, false_block);
            b.set_insertion_point(true_block);
            static_cast<void>(b.call(Type::of<uint32_t>(),
                                     ResourceQueryOp::BUFFER_SIZE,
                                     {buffer_a}));
            b.br(merge);
            b.set_insertion_point(false_block);
            static_cast<void>(b.call(Type::of<uint32_t>(),
                                     ResourceQueryOp::BUFFER_SIZE,
                                     {buffer_b}));
            b.br(merge);
            b.set_insertion_point(merge);
            b.return_void();
            expect_verify(m);
            auto info = gvn_sink_pass_run_on_module(&m);
            expect(info.sunk_inst_count == 0u);
            expect(info.created_phi_count == 0u);
            expect(info.rejected_operand_diff_count == 1u);
            expect_verify(m);
        }
        // Differing EXTRACT lane indices.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *vec = k->create_value_argument(Type::of<float4>());
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *entry = k->create_body_block();
            auto *true_block = def->create_basic_block();
            auto *false_block = def->create_basic_block();
            auto *merge = def->create_basic_block();
            XIRBuilder b;
            b.set_insertion_point(entry);
            b.cond_br(cond, true_block, false_block);
            b.set_insertion_point(true_block);
            static_cast<void>(b.call(Type::of<float>(),
                                     ArithmeticOp::EXTRACT,
                                     {vec, uint_const(m, 0u)}));
            b.br(merge);
            b.set_insertion_point(false_block);
            static_cast<void>(b.call(Type::of<float>(),
                                     ArithmeticOp::EXTRACT,
                                     {vec, uint_const(m, 1u)}));
            b.br(merge);
            b.set_insertion_point(merge);
            b.return_void();
            expect_verify(m);
            auto info = gvn_sink_pass_run_on_module(&m);
            expect(info.sunk_inst_count == 0u);
            expect(info.created_phi_count == 0u);
            expect(info.rejected_operand_diff_count == 1u);
            expect_verify(m);
        }
    };
}

// C09: texture sample NoAlias fast path must not cross barriers or opaque calls.
static void reg_c09_alias_analysis() {
    "alias_analysis_texture_sample_vs_barrier_call"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *texture =
            k->create_resource_argument(Type::texture(Type::of<float>(), 2u));
        auto *callee = m.create_callable(nullptr);
        auto *callee_body = callee->create_body_block();
        XIRBuilder cb;
        cb.set_insertion_point(callee_body);
        cb.return_void();
        auto *body = k->create_body_block();
        auto *uv = m.create_constant_zero(Type::of<float2>());
        auto *zero = uint_const(m, 0u);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *sample = b.call(Type::of<float4>(),
                              ResourceQueryOp::TEXTURE2D_SAMPLE,
                              {texture, uv, zero, zero});
        auto *barrier = b.synchronize_block();
        auto *call = b.call(nullptr, callee, {});
        auto *local = b.alloca_local(Type::of<int32_t>());
        auto *store = b.store(local, int_const(m, 1));
        b.return_void();
        expect_verify(m);
        expect(alias_analysis_query(sample, barrier) == AliasResult::MayAlias);
        expect(alias_analysis_query(sample, call) == AliasResult::MayAlias);
        expect(alias_analysis_query(sample, store) == AliasResult::NoAlias);
    };
}

// C16: LCSSA and CVP must skip coroutine functions.
static void reg_c16_coro_guards() {
    "lcssa_and_cvp_skip_coroutine_functions"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *entry = k->create_body_block();
        auto *header = def->create_basic_block();
        auto *body = def->create_basic_block();
        auto *suspend = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *a = k->create_value_argument(Type::of<int32_t>());
        auto *b_arg = k->create_value_argument(Type::of<int32_t>());
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(header);
        b.set_insertion_point(header);
        auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                           {a, b_arg});
        b.cond_br(cmp, body, exit);
        b.set_insertion_point(body);
        b.cond_br(cond, header, suspend);
        b.set_insertion_point(suspend);
        b.coro_suspend(7u, "suspend", nullptr);
        b.set_insertion_point(exit);
        b.return_void();
        expect_verify(m);

        auto lcssa_info = lcssa_pass_run_on_function(k);
        expect(lcssa_info.inserted_phi_count == 0u);
        expect(lcssa_info.rewritten_use_count == 0u);
        auto cvp_info = cvp_pass_run_on_function(def);
        expect(!cvp_info.changed());
        expect_verify(m);
    };
}

// C18a: a local store overwritten on both arms of a diamond is dead.
static void reg_c18a_dse() {
    "dse_local_store_dead_across_diamond"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *one = int_const(m, 1);
        auto *two = int_const(m, 2);
        auto *entry = k->create_body_block();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *merge = def->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *slot = b.alloca_local(Type::of<int32_t>());
        b.store(slot, one);
        b.cond_br(cond, true_block, false_block);
        b.set_insertion_point(true_block);
        b.store(slot, two);
        b.br(merge);
        b.set_insertion_point(false_block);
        b.store(slot, two);
        b.br(merge);
        b.set_insertion_point(merge);
        b.return_void();
        expect_verify(m);
        auto info = dead_store_elimination_pass_run_on_function(k);
        expect(info.eliminated_store_count >= 1u);
        expect(count_tag(entry, DerivedInstructionTag::STORE) == 0u);
        expect_verify(m);
    };
}

// C18b: analyzed-but-undemanded dead instructions report zero demanded bits.
static void reg_c18b_demanded_bits() {
    "demanded_bits_dead_inst_returns_zero"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *a = k->create_value_argument(Type::of<uint32_t>());
        auto *b_arg = k->create_value_argument(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *dead = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_XOR,
                            {a, b_arg});
        b.return_void();
        expect_verify(m);
        DemandedBitsAnalysis analysis;
        analysis.analyze(k->definition());
        expect(analysis.is_analyzed());
        expect(analysis.is_instruction_dead(dead));
        expect(analysis.get_demanded_bits(dead) == 0u);
    };
}

// C18c: FMA addend contraction must stay within the defining block.
static void reg_c18c_inst_combine() {
    "inst_combine_fma_does_not_sink_across_blocks"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *a = k->create_value_argument(Type::of<float>());
        auto *b_arg = k->create_value_argument(Type::of<float>());
        auto *c1 = float_const(m, 1.0f);
        auto *c2 = float_const(m, 2.0f);
        auto *entry = k->create_body_block();
        auto *body = def->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *fma = b.call(Type::of<float>(), ArithmeticOp::FMA,
                           {a, b_arg, c1});
        b.br(body);
        b.set_insertion_point(body);
        auto *add = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD,
                           {fma, c2});
        // Keep the result observable without another pure rewrite.
        auto *out = k->create_resource_argument(
            Type::buffer(Type::of<float>()));
        b.call(ResourceWriteOp::BUFFER_WRITE,
               {out, uint_const(m, 0u), add});
        b.return_void();
        expect_verify(m);
        auto info = inst_combine_pass_run_on_module(
            &m, {.enable_fast_math = true, .contract_fma = true});
        expect(info.fma_contracted_count == 0u);
        expect(fma->is_linked());
        expect(fma->parent_block() == entry);
        expect(add->is_linked());
        expect(add->parent_block() == body);
        expect_verify(m);
    };
}

// C18g: AssumeInst does not clobber same-block loads, but blocks LICM
// hoisting a read above the assume that guards it.
static void reg_c18g_assume() {
    "memory_ssa_assume_allows_cse_blocks_hoist"_test = [] {
        // (1) CSE a second load across an AssumeInst.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *buffer =
                k->create_resource_argument(Type::buffer(Type::of<int32_t>()));
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *body = k->create_body_block();
            auto *zero = uint_const(m, 0u);
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *read0 = b.call(Type::of<int32_t>(),
                                 ResourceReadOp::BUFFER_READ,
                                 {buffer, zero});
            b.assume_(cond);
            auto *read1 = b.call(Type::of<int32_t>(),
                                 ResourceReadOp::BUFFER_READ,
                                 {buffer, zero});
            auto *sum = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                               {read0, read1});
            b.call(ResourceWriteOp::BUFFER_WRITE,
                   {buffer, uint_const(m, 1u), sum});
            b.return_void();
            expect_verify(m);
            auto info = early_cse_pass_run_on_module(&m);
            expect(info.eliminated_inst_count >= 1u);
            expect(count_tag(body, DerivedInstructionTag::RESOURCE_READ) == 1u);
            expect_verify(m);
        }
        // (2) Do not hoist a guarded load above an AssumeInst.
        for (auto with_assume : {false, true}) {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *cond2 = k->create_value_argument(Type::of<bool>());
            auto *entry = k->create_body_block();
            auto *header = def->create_basic_block();
            auto *body = def->create_basic_block();
            auto *exit = def->create_basic_block();
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *slot = b.alloca_shared(Type::of<uint32_t>());
            b.store(slot, uint_const(m, 7u));
            b.br(header);
            b.set_insertion_point(header);
            b.br(body);
            b.set_insertion_point(body);
            if (with_assume) { b.assume_(cond); }
            auto *load = b.load(Type::of<uint32_t>(), slot);
            auto *use = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                               {load, uint_const(m, 1u)});
            static_cast<void>(use);
            b.cond_br(cond2, header, exit);
            b.set_insertion_point(exit);
            b.return_void();
            expect_verify(m);
            auto info = licm_pass_run_on_function(k);
            if (with_assume) {
                expect(info.hoisted_count == 0u);
                expect(load->parent_block() == body);
            } else {
                expect(info.hoisted_count >= 1u);
                expect(load->parent_block() == entry);
            }
            expect_verify(m);
        }
    };
}

// C12: ADCE must neutralize sequential dead finite loops with dead exit PHIs.
static void reg_c12_adce_two_dead_loops() {
    "adce_two_dead_loops_with_dead_exit_phis"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *zero = uint_const(m, 0u);
        auto *one = uint_const(m, 1u);
        auto *limit = uint_const(m, 4u);
        auto *entry = k->create_body_block();
        auto *header1 = def->create_basic_block();
        auto *latch1 = def->create_basic_block();
        auto *exit1 = def->create_basic_block();
        auto *header2 = def->create_basic_block();
        auto *latch2 = def->create_basic_block();
        auto *exit2 = def->create_basic_block();
        auto *merge = def->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(cond, header1, merge);
        b.set_insertion_point(header1);
        auto *i1 = b.phi(Type::of<uint32_t>());
        auto *less1 = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                             {i1, limit});
        b.cond_br(less1, latch1, exit1);
        b.set_insertion_point(latch1);
        auto *next1 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                             {i1, one});
        b.br(header1);
        b.set_insertion_point(exit1);
        auto *dead_phi1 = b.phi(Type::of<uint32_t>());
        b.br(header2);
        b.set_insertion_point(header2);
        auto *i2 = b.phi(Type::of<uint32_t>());
        auto *less2 = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                             {i2, limit});
        b.cond_br(less2, latch2, exit2);
        b.set_insertion_point(latch2);
        auto *next2 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                             {i2, one});
        b.br(header2);
        b.set_insertion_point(exit2);
        auto *dead_phi2 = b.phi(Type::of<uint32_t>());
        b.br(merge);
        b.set_insertion_point(merge);
        b.return_void();
        i1->add_incoming(zero, entry);
        i1->add_incoming(next1, latch1);
        dead_phi1->add_incoming(zero, header1);
        i2->add_incoming(zero, exit1);
        i2->add_incoming(next2, latch2);
        dead_phi2->add_incoming(zero, header2);
        expect_verify(m);
        auto info = adce_pass_run_on_function(k);
        expect(info.changed());
        expect(info.simplified_branch_count >= 1u);
        expect(count_tag_exact(def, DerivedInstructionTag::PHI) == 0u);
        expect(count_tag_exact(def, DerivedInstructionTag::CONDITIONAL_BRANCH) == 0u);
        expect_verify(m);
        auto second = adce_pass_run_on_function(k);
        expect(!second.changed());
    };
}

// C13: DEVICE_ADDRESS_WRITE runs must vectorize with their 2-operand shape.
static void reg_c13_slp_device_address_writes() {
    "slp_vectorizes_device_address_writes"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *address = k->create_value_argument(Type::of<uint64_t>());
        auto *vec = k->create_value_argument(Type::of<float4>());
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto shift_value = uint64_t{4u};
        auto *shift_const = m.create_constant(Type::of<uint64_t>(), &shift_value);
        auto *base = b.call(Type::of<uint64_t>(),
                            ArithmeticOp::BINARY_SHIFT_LEFT,
                            {address, shift_const});
        luisa::vector<Value *> offsets;
        luisa::vector<Value *> values;
        for (uint32_t lane = 0u; lane < 4u; ++lane) {
            auto offset_value = static_cast<uint64_t>(lane * 4u);
            auto *offset_const =
                m.create_constant(Type::of<uint64_t>(), &offset_value);
            offsets.emplace_back(b.call(Type::of<uint64_t>(),
                                        ArithmeticOp::BINARY_ADD,
                                        {base, offset_const}));
            auto *lane_value = b.call(Type::of<float>(),
                                      ArithmeticOp::EXTRACT,
                                      {vec, uint_const(m, lane)});
            values.emplace_back(b.call(
                Type::of<float>(), ArithmeticOp::BINARY_ADD,
                {lane_value, float_const(m, static_cast<float>(lane + 1u))}));
        }
        for (uint32_t lane = 0u; lane < 4u; ++lane) {
            b.call(ResourceWriteOp::DEVICE_ADDRESS_WRITE,
                   {offsets[lane], values[lane]});
        }
        b.return_void();
        expect_verify(m);
        auto info = slp_vectorization_pass_run_on_function(k);
        expect(info.changed());
        expect(info.vectorized_tree_count >= 1u);
        auto vector_write_count = size_t{0u};
        auto scalar_write_count = size_t{0u};
        for (auto *inst : body->instructions()) {
            if (!inst->isa<ResourceWriteInst>()) { continue; }
            auto *write = static_cast<ResourceWriteInst *>(inst);
            expect(write->op() == ResourceWriteOp::DEVICE_ADDRESS_WRITE);
            expect(write->operand_count() == 2u);
            if (write->operand(1u)->type() == Type::of<float4>()) {
                ++vector_write_count;
            } else if (write->operand(1u)->type() == Type::of<float>()) {
                ++scalar_write_count;
            }
        }
        expect(vector_write_count == 1u);
        expect(scalar_write_count == 0u);
        expect_verify(m);
    };
}

// C17: code sink must not move an instruction from a loop exit into a
// sibling loop header.
static void reg_c17_code_sink_sibling_loops() {
    "code_sink_rejects_sinking_between_same_depth_sibling_loops"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *cond_a = k->create_value_argument(Type::of<bool>());
        auto *cond_b = k->create_value_argument(Type::of<bool>());
        auto *a = k->create_value_argument(Type::of<uint32_t>());
        auto *b_arg = k->create_value_argument(Type::of<uint32_t>());
        auto *c = k->create_value_argument(Type::of<uint32_t>());
        auto *entry = k->create_body_block();
        auto *header_a = def->create_basic_block();
        auto *body_a = def->create_basic_block();
        auto *exit_a = def->create_basic_block();
        auto *header_b = def->create_basic_block();
        auto *body_b = def->create_basic_block();
        auto *exit_b = def->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(header_a);
        b.set_insertion_point(header_a);
        b.cond_br(cond_a, body_a, exit_a);
        b.set_insertion_point(body_a);
        b.br(header_a);
        b.set_insertion_point(exit_a);
        auto *pure = b.call(Type::of<uint32_t>(),
                            ArithmeticOp::BINARY_ADD, {a, b_arg});
        b.br(header_b);
        b.set_insertion_point(header_b);
        b.cond_br(cond_b, body_b, exit_b);
        b.set_insertion_point(body_b);
        static_cast<void>(b.call(Type::of<uint32_t>(),
                                 ArithmeticOp::BINARY_ADD, {pure, c}));
        b.br(header_b);
        b.set_insertion_point(exit_b);
        b.return_void();
        expect_verify(m);
        auto info = sink_pass_run_on_function(k);
        expect(!info.changed());
        expect(info.sunk_inst_count == 0u);
        expect(info.rejected_deeper_loop_count >= 1u);
        expect(pure->parent_block() == exit_a);
        expect_verify(m);
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    reg_c01_memcpy_opt();
    reg_c02_loop_idiom();
    reg_c03_licm_exit_phi();
    reg_c04_gvn_sink_phi_legality();
    reg_c09_alias_analysis();
    reg_c12_adce_two_dead_loops();
    reg_c13_slp_device_address_writes();
    reg_c16_coro_guards();
    reg_c17_code_sink_sibling_loops();
    reg_c18a_dse();
    reg_c18b_demanded_bits();
    reg_c18c_inst_combine();
    reg_c18g_assume();
    return 0;
}
