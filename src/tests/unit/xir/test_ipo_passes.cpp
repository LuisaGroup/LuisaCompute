// Test for interprocedural call-effect inference and IPO passes (Plan 12 Parts A and B).
// This test covers:
// - Part A: FunctionAttrsAnalysis bottom-up SCC inference: pure math callables,
//   private local allocas, argmemonly resource/reference effects, convergence
//   (warp/barrier/implicit-LOD sampling), recursion (direct, mutual, CFG
//   backedge), external fail-closed summaries, special registers, and
//   transitive 2-level call-chain propagation.
// - Part A consumer wiring: DCE, GVN, EarlyCSE, MemorySSA, LICM, and DSE using
//   FunctionAttrsAnalysis summaries through get_memory_info / MemorySSA.
// - Part B: ipsccp interprocedural constant propagation (2-level callable
//   chains, conflicting call-site constants, ABI root preservation for kernel /
//   raster vertex+fragment / external, uncalled callables, constant-returning
//   impure calls, constant branch folding with PHI cleanup).
// - Part B: func_specialization bool-flag specialization with branch collapse,
//   specialization count / module growth / function size caps, ABI roots,
//   recursive callables, coroutine callables, and control-flow profitability.
// - Part B: arg_promotion read-only struct field promotion at all call sites,
//   mutation rejection, aggregate size and promoted field caps, custom type
//   rejection, cross-argument alias checks, local-storage requirement, and
//   kernel / raster stage preservation.

#include "ut/ut.hpp"

#include <luisa/ast/type.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/optional.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/passes/arg_promotion.h>
#include <luisa/xir/passes/dce.h>
#include <luisa/xir/passes/dead_store_elimination.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/early_cse.h>
#include <luisa/xir/passes/function_attrs.h>
#include <luisa/xir/passes/func_specialization.h>
#include <luisa/xir/passes/gvn.h>
#include <luisa/xir/passes/ipsccp.h>
#include <luisa/xir/passes/licm.h>
#include <luisa/xir/passes/memory_ssa.h>
#include <luisa/xir/verifier.h>

#include "../../../../src/xir/passes/helpers.h"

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

[[nodiscard]] CallableFunction *make_pure_math_callable(Module &m) noexcept {
    auto *callee = m.create_callable(Type::of<int32_t>());
    auto *arg = callee->create_value_argument(Type::of<int32_t>());
    auto *body = callee->create_body_block();
    XIRBuilder b;
    b.set_insertion_point(body);
    auto *one = int_const(m, 1);
    auto *sum = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {arg, one});
    b.return_(sum);
    return callee;
}

[[nodiscard]] CallableFunction *make_void_callable(Module &m) noexcept {
    auto *callee = m.create_callable(nullptr);
    auto *body = callee->create_body_block();
    XIRBuilder b;
    b.set_insertion_point(body);
    b.return_void();
    return callee;
}

[[nodiscard]] Constant *bool_const(Module &m, bool value) noexcept {
    return m.create_constant(Type::of<bool>(), &value);
}

[[nodiscard]] size_t count_function_insts(const FunctionDefinition *def) noexcept {
    size_t count = 0u;
    if (def != nullptr) {
        for (auto *block : def->basic_blocks()) {
            for (auto *inst : block->instructions()) {
                static_cast<void>(inst);
                ++count;
            }
        }
    }
    return count;
}

[[nodiscard]] luisa::optional<int32_t> single_return_int_constant(Function *function) noexcept {
    if (function == nullptr) { return luisa::nullopt; }
    auto *def = function->definition();
    if (def == nullptr) { return luisa::nullopt; }
    luisa::optional<int32_t> result;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (!inst->isa<ReturnInst>()) { return; }
        auto *ret = static_cast<ReturnInst *>(inst);
        auto *value = ret->return_value();
        if (value != nullptr && value->isa<Constant>()) {
            auto *constant = static_cast<Constant *>(value);
            if (constant->type() == Type::of<int32_t>()) {
                result = constant->as<int32_t>();
            }
        }
    });
    return result;
}

void expect_verify(Module &m) noexcept {
    auto result = xir_verify_module(&m);
    expect(result.succeeded())
        << (result.errors.empty() ?
                "unknown XIR verification error" :
                result.errors.front().message.c_str());
}

}// namespace

static void reg_function_attrs() {

    "function_attrs_pure_math_callable"_test = [] {
        Module m;
        auto *callee = make_pure_math_callable(m);
        FunctionAttrsAnalysis attrs;
        attrs.analyze(&m);
        expect(!attrs.empty());
        auto *fx = attrs.get(callee);
        expect(fx != nullptr);
        if (fx != nullptr) {
            expect(fx->is_pure());
            expect(fx->is_readonly());
            expect(fx->reads_only_args);
            expect(!fx->uses_special_register);
            expect(!fx->is_convergent);
            expect(!fx->is_volatile_or_sync);
            expect(!fx->may_not_return);
            expect(fx->memory_scope == MemoryScope::NONE);
            expect(fx->memory_effects == MemoryEffects::NONE);
            expect(fx->arg_effects.size() == 1u);
            expect(fx->arg_effects[0] == MemoryEffects::NONE);
        }
    };

    "function_attrs_private_local_alloca_stays_pure"_test = [] {
        Module m;
        auto *callee = m.create_callable(Type::of<int32_t>());
        auto *arg = callee->create_value_argument(Type::of<int32_t>());
        auto *body = callee->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *slot = b.alloca_local(Type::of<int32_t>());
        b.store(slot, arg);
        auto *loaded = b.load(Type::of<int32_t>(), slot);
        b.return_(loaded);
        expect_verify(m);
        FunctionAttrsAnalysis attrs;
        attrs.analyze(&m);
        auto *fx = attrs.get(callee);
        expect(fx != nullptr);
        if (fx != nullptr) {
            expect(fx->is_pure());
            expect(fx->reads_only_args);
            expect(fx->memory_scope == MemoryScope::NONE);
            expect(fx->memory_effects == MemoryEffects::NONE);
        }
    };

    "function_attrs_readonly_resource_argument"_test = [] {
        Module m;
        auto *callee = m.create_callable(Type::of<int32_t>());
        auto *buffer = callee->create_resource_argument(Type::buffer(Type::of<int32_t>()));
        auto *body = callee->create_body_block();
        auto *zero = uint_const(m, 0u);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *read = b.call(Type::of<int32_t>(), ResourceReadOp::BUFFER_READ,
                            {buffer, zero});
        b.return_(read);
        FunctionAttrsAnalysis attrs;
        attrs.analyze(&m);
        auto *fx = attrs.get(callee);
        expect(fx != nullptr);
        if (fx != nullptr) {
            expect(!fx->is_pure());
            expect(fx->is_readonly());
            expect(fx->reads_only_args);
            expect(fx->memory_scope == MemoryScope::GLOBAL);
            expect(has_read(fx->memory_effects));
            expect(!has_write(fx->memory_effects));
            expect(fx->arg_effects.size() == 1u);
            expect(fx->arg_effects[0] == MemoryEffects::READ);
        }
    };

    "function_attrs_writes_only_resource_argument_one"_test = [] {
        Module m;
        auto *callee = m.create_callable(nullptr);
        callee->create_resource_argument(Type::buffer(Type::of<int32_t>()));
        auto *buffer_one = callee->create_resource_argument(Type::buffer(Type::of<int32_t>()));
        auto *body = callee->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *one = int_const(m, 1);
        XIRBuilder b;
        b.set_insertion_point(body);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer_one, zero, one});
        b.return_void();
        FunctionAttrsAnalysis attrs;
        attrs.analyze(&m);
        auto *fx = attrs.get(callee);
        expect(fx != nullptr);
        if (fx != nullptr) {
            expect(!fx->is_pure());
            expect(!fx->is_readonly());
            expect(fx->reads_only_args);
            expect(fx->memory_scope == MemoryScope::GLOBAL);
            expect(has_write(fx->memory_effects));
            expect(fx->arg_effects.size() == 2u);
            expect(fx->arg_effects[0] == MemoryEffects::NONE);
            expect(fx->arg_effects[1] == MemoryEffects::WRITE);
        }
    };

    "function_attrs_convergent_ops_are_not_pure_or_readonly"_test = [] {
        // Warp reduction.
        {
            Module m;
            auto *callee = m.create_callable(Type::of<uint32_t>());
            auto *arg = callee->create_value_argument(Type::of<uint32_t>());
            auto *body = callee->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *sum = b.call(Type::of<uint32_t>(), ThreadGroupOp::WARP_ACTIVE_SUM, {arg});
            b.return_(sum);
            FunctionAttrsAnalysis attrs;
            attrs.analyze(&m);
            auto *fx = attrs.get(callee);
            expect(fx != nullptr);
            if (fx != nullptr) {
                expect(fx->is_convergent);
                expect(!fx->is_pure());
                expect(!fx->is_readonly());
            }
        }
        // Workgroup barrier.
        {
            Module m;
            auto *callee = make_void_callable(m);
            auto *body = callee->body_block();
            XIRBuilder b;
            b.set_insertion_point(body->terminator()->prev());
            b.synchronize_block();
            FunctionAttrsAnalysis attrs;
            attrs.analyze(&m);
            auto *fx = attrs.get(callee);
            expect(fx != nullptr);
            if (fx != nullptr) {
                expect(fx->is_convergent);
                expect(fx->is_volatile_or_sync);
                expect(!fx->is_pure());
                expect(!fx->is_readonly());
                expect(!fx->reads_only_args);
            }
        }
        // Implicit-LOD texture sampling.
        {
            Module m;
            auto *callee = m.create_callable(Type::of<float4>());
            auto *texture = callee->create_resource_argument(
                Type::texture(Type::of<float>(), 2u));
            auto *body = callee->create_body_block();
            auto *uv = m.create_constant_zero(Type::of<float2>());
            auto *selector = m.create_constant_zero(Type::of<uint32_t>());
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *sample = b.call(Type::of<float4>(), ResourceQueryOp::TEXTURE2D_SAMPLE,
                                  {texture, uv, selector, selector});
            b.return_(sample);
            FunctionAttrsAnalysis attrs;
            attrs.analyze(&m);
            auto *fx = attrs.get(callee);
            expect(fx != nullptr);
            if (fx != nullptr) {
                expect(fx->is_convergent);
                expect(!fx->is_pure());
                expect(!fx->is_readonly());
                expect(fx->reads_only_args);
                expect(fx->arg_effects.size() == 1u);
                expect(fx->arg_effects[0] == MemoryEffects::READ);
            }
        }
    };

    "function_attrs_recursive_sccs_may_not_return"_test = [] {
        // Direct self recursion.
        {
            Module m;
            auto *callee = m.create_callable(Type::of<int32_t>());
            auto *arg = callee->create_value_argument(Type::of<int32_t>());
            auto *body = callee->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *recurse = b.call(Type::of<int32_t>(), callee, {arg});
            b.return_(recurse);
            FunctionAttrsAnalysis attrs;
            attrs.analyze(&m);
            auto *fx = attrs.get(callee);
            expect(fx != nullptr);
            if (fx != nullptr) {
                expect(fx->may_not_return);
                expect(!fx->is_pure());
                expect(!fx->is_readonly());
            }
        }
        // 2-function mutual recursion.
        {
            Module m;
            auto *a = m.create_callable(Type::of<int32_t>());
            auto *b_fn = m.create_callable(Type::of<int32_t>());
            auto *a_arg = a->create_value_argument(Type::of<int32_t>());
            auto *b_arg = b_fn->create_value_argument(Type::of<int32_t>());
            auto *a_body = a->create_body_block();
            auto *b_body = b_fn->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(a_body);
            auto *call_b = b.call(Type::of<int32_t>(), b_fn, {a_arg});
            b.return_(call_b);
            b.set_insertion_point(b_body);
            auto *call_a = b.call(Type::of<int32_t>(), a, {b_arg});
            b.return_(call_a);
            FunctionAttrsAnalysis attrs;
            attrs.analyze(&m);
            auto *fx_a = attrs.get(a);
            auto *fx_b = attrs.get(b_fn);
            expect(fx_a != nullptr && fx_b != nullptr);
            if (fx_a != nullptr && fx_b != nullptr) {
                expect(fx_a->may_not_return);
                expect(fx_b->may_not_return);
                expect(!fx_a->is_pure());
                expect(!fx_b->is_pure());
            }
        }
        // Plain-CFG back edge.
        {
            Module m;
            auto *callee = m.create_callable(nullptr);
            auto *cond = callee->create_value_argument(Type::of<bool>());
            auto *entry = callee->create_body_block();
            auto *loop_block = callee->create_basic_block();
            auto *exit_block = callee->create_basic_block();
            XIRBuilder b;
            b.set_insertion_point(entry);
            b.br(loop_block);
            b.set_insertion_point(loop_block);
            b.cond_br(cond, loop_block, exit_block);
            b.set_insertion_point(exit_block);
            b.return_void();
            FunctionAttrsAnalysis attrs;
            attrs.analyze(&m);
            auto *fx = attrs.get(callee);
            expect(fx != nullptr);
            if (fx != nullptr) {
                expect(fx->may_not_return);
                expect(!fx->is_pure());
            }
        }
    };

    "function_attrs_external_callable_fails_closed"_test = [] {
        Module m;
        auto *ext = m.create_external_function(Type::of<int32_t>());
        ext->create_reference_argument(Type::of<int32_t>());
        FunctionAttrsAnalysis attrs;
        attrs.analyze(&m);
        auto *fx = attrs.get(ext);
        expect(fx != nullptr);
        if (fx != nullptr) {
            expect(fx->memory_scope == MemoryScope::GLOBAL);
            expect(fx->memory_effects == MemoryEffects::READ_WRITE);
            expect(fx->is_volatile_or_sync);
            expect(fx->is_convergent);
            expect(fx->may_not_return);
            expect(!fx->reads_only_args);
            expect(fx->uses_special_register);
            expect(fx->arg_effects.size() == 1u);
            expect(fx->arg_effects[0] == MemoryEffects::READ_WRITE);
            expect(!fx->is_pure());
            expect(!fx->is_readonly());
        }
    };

    "function_attrs_special_register_usage"_test = [] {
        Module m;
        auto *callee = m.create_callable(Type::of<uint3>());
        auto *body = callee->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *tid = m.create_thread_id();
        b.return_(tid);
        FunctionAttrsAnalysis attrs;
        attrs.analyze(&m);
        auto *fx = attrs.get(callee);
        expect(fx != nullptr);
        if (fx != nullptr) {
            expect(fx->uses_special_register);
            // Special-register reads do not add memory effects.
            expect(fx->is_pure());
            expect(fx->reads_only_args);
        }
    };

    "function_attrs_transitive_call_chain_remaps_arg_effects"_test = [] {
        // B(ref int x) reads x and returns it.
        Module m;
        auto *b_fn = m.create_callable(Type::of<int32_t>());
        auto *b_ref = b_fn->create_reference_argument(Type::of<int32_t>());
        auto *b_body = b_fn->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(b_body);
        auto *loaded = b.load(Type::of<int32_t>(), b_ref);
        b.return_(loaded);

        // A_pure() calls B(private local alloca): must stay pure.
        auto *a_pure = m.create_callable(Type::of<int32_t>());
        auto *a_pure_body = a_pure->create_body_block();
        b.set_insertion_point(a_pure_body);
        auto *slot = b.alloca_local(Type::of<int32_t>());
        b.store(slot, int_const(m, 7));
        auto *call_local = b.call(Type::of<int32_t>(), b_fn, {slot});
        b.return_(call_local);

        // A_ref(ref int x) calls B(x): argmemonly read through arg 0.
        auto *a_ref = m.create_callable(Type::of<int32_t>());
        auto *a_ref_formal = a_ref->create_reference_argument(Type::of<int32_t>());
        auto *a_ref_body = a_ref->create_body_block();
        b.set_insertion_point(a_ref_body);
        auto *call_ref = b.call(Type::of<int32_t>(), b_fn, {a_ref_formal});
        b.return_(call_ref);

        FunctionAttrsAnalysis attrs;
        attrs.analyze(&m);

        auto *fx_b = attrs.get(b_fn);
        expect(fx_b != nullptr);
        if (fx_b != nullptr) {
            expect(fx_b->is_readonly());
            expect(fx_b->reads_only_args);
            expect(fx_b->arg_effects.size() == 1u);
            expect(fx_b->arg_effects[0] == MemoryEffects::READ);
        }

        auto *fx_pure = attrs.get(a_pure);
        expect(fx_pure != nullptr);
        if (fx_pure != nullptr) {
            expect(fx_pure->is_pure());
            expect(fx_pure->reads_only_args);
            expect(fx_pure->memory_scope == MemoryScope::NONE);
            expect(fx_pure->memory_effects == MemoryEffects::NONE);
        }

        auto *fx_ref = attrs.get(a_ref);
        expect(fx_ref != nullptr);
        if (fx_ref != nullptr) {
            expect(!fx_ref->is_pure());
            expect(fx_ref->is_readonly());
            expect(fx_ref->reads_only_args);
            expect(fx_ref->arg_effects.size() == 1u);
            expect(fx_ref->arg_effects[0] == MemoryEffects::READ);
            expect(fx_ref->memory_scope == MemoryScope::GLOBAL);
        }
    };

    "function_attrs_get_memory_info_call_overload"_test = [] {
        Module m;
        auto *pure = make_pure_math_callable(m);
        auto *readonly = m.create_callable(Type::of<int32_t>());
        auto *buffer = readonly->create_resource_argument(Type::buffer(Type::of<int32_t>()));
        auto *readonly_body = readonly->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(readonly_body);
        auto *zero = uint_const(m, 0u);
        auto *read = b.call(Type::of<int32_t>(), ResourceReadOp::BUFFER_READ,
                            {buffer, zero});
        b.return_(read);

        auto *kernel = m.create_kernel();
        auto *kernel_buffer = kernel->create_resource_argument(Type::buffer(Type::of<int32_t>()));
        auto *body = kernel->create_body_block();
        b.set_insertion_point(body);
        auto *one = int_const(m, 1);
        auto *pure_call = b.call(Type::of<int32_t>(), pure, {one});
        auto *readonly_call = b.call(Type::of<int32_t>(), readonly, {kernel_buffer});
        auto *sink = b.alloca_local(Type::of<int32_t>());
        b.store(sink, b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                             {pure_call, readonly_call}));
        b.return_void();

        FunctionAttrsAnalysis attrs;
        attrs.analyze(&m);
        auto pure_info = get_memory_info(pure_call, &attrs);
        expect(pure_info.is_pure());
        expect(!pure_info.is_volatile);
        auto readonly_info = get_memory_info(readonly_call, &attrs);
        expect(!readonly_info.is_pure());
        expect(readonly_info.reads_memory());
        expect(!readonly_info.writes_memory());
        expect(!readonly_info.is_volatile);
          // Without a FunctionAttrsAnalysis the call remains fail-closed.
          auto conservative = get_memory_info(pure_call);
          expect(conservative.scope == MemoryScope::GLOBAL);
          expect(conservative.effects == MemoryEffects::READ_WRITE);
          expect(conservative.is_volatile);
      };

      "function_attrs_escaped_local_argmemonly_call"_test = [] {
          Module m;
          auto *callee = m.create_callable(nullptr);
          auto *ref = callee->create_reference_argument(Type::of<int32_t>());
          auto *callee_body = callee->create_body_block();
          XIRBuilder b;
          b.set_insertion_point(callee_body);
          b.store(ref, int_const(m, 3));
          b.return_void();
          auto *kernel = m.create_kernel();
          auto *body = kernel->create_body_block();
          b.set_insertion_point(body);
          auto *local = b.alloca_local(Type::of<int32_t>());
          // Taking the local address makes the alloca escape, so passing it
          // to an argmemonly writing callee must affect the caller summary.
          static_cast<void>(b.call(
              Type::of<uint64_t>(), ResourceQueryOp::LOCAL_DEVICE_ADDRESS,
              {local}));
          b.call(nullptr, callee, {local});
          b.return_void();
          expect_verify(m);
          FunctionAttrsAnalysis attrs;
          attrs.analyze(&m);
          auto *callee_fx = attrs.get(callee);
          expect(callee_fx != nullptr);
          if (callee_fx != nullptr) {
              expect(callee_fx->reads_only_args);
              expect(callee_fx->arg_effects.size() == 1u);
              if (!callee_fx->arg_effects.empty()) {
                  expect(callee_fx->arg_effects[0] == MemoryEffects::WRITE);
              }
          }
          auto *kernel_fx = attrs.get(kernel);
          expect(kernel_fx != nullptr);
          if (kernel_fx != nullptr) {
              expect(!kernel_fx->is_pure());
              expect(!kernel_fx->is_readonly());
              expect(has_write(kernel_fx->memory_effects));
              expect(!kernel_fx->reads_only_args);
              expect(kernel_fx->memory_scope == MemoryScope::GLOBAL);
          }
      };
  }

static void reg_consumers() {

    "ipo_dce_removes_dead_pure_and_readonly_calls_only"_test = [] {
        Module m;
        auto *pure = make_pure_math_callable(m);
        auto *readonly = m.create_callable(Type::of<int32_t>());
        auto *ro_buffer = readonly->create_resource_argument(Type::buffer(Type::of<int32_t>()));
        auto *ro_body = readonly->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(ro_body);
        auto *zero = uint_const(m, 0u);
        auto *loaded = b.call(Type::of<int32_t>(), ResourceReadOp::BUFFER_READ,
                              {ro_buffer, zero});
        b.return_(loaded);

        auto *writer = m.create_callable(nullptr);
        auto *w_buffer = writer->create_resource_argument(Type::buffer(Type::of<int32_t>()));
        auto *w_body = writer->create_body_block();
        b.set_insertion_point(w_body);
        b.call(ResourceWriteOp::BUFFER_WRITE, {w_buffer, zero, int_const(m, 1)});
        b.return_void();

        auto *convergent = m.create_callable(Type::of<uint32_t>());
        auto *c_arg = convergent->create_value_argument(Type::of<uint32_t>());
        auto *c_body = convergent->create_body_block();
        b.set_insertion_point(c_body);
        auto *warp = b.call(Type::of<uint32_t>(), ThreadGroupOp::WARP_ACTIVE_SUM, {c_arg});
        b.return_(warp);

        auto *recursive = m.create_callable(Type::of<int32_t>());
        auto *r_arg = recursive->create_value_argument(Type::of<int32_t>());
        auto *r_body = recursive->create_body_block();
        b.set_insertion_point(r_body);
        auto *rec = b.call(Type::of<int32_t>(), recursive, {r_arg});
        b.return_(rec);

        auto *special = m.create_callable(Type::of<uint3>());
        auto *special_body = special->create_body_block();
        b.set_insertion_point(special_body);
        b.return_(m.create_thread_id());

        auto *kernel = m.create_kernel();
        auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<int32_t>()));
        auto *body = kernel->create_body_block();
        b.set_insertion_point(body);
        auto *one = int_const(m, 1);
        auto *pure_call = b.call(Type::of<int32_t>(), pure, {one});
        auto *readonly_call = b.call(Type::of<int32_t>(), readonly, {buffer});
        auto *writer_call = b.call(nullptr, writer, {buffer});
        auto *convergent_call = b.call(Type::of<uint32_t>(), convergent, {uint_const(m, 2)});
        auto *recursive_call = b.call(Type::of<int32_t>(), recursive, {one});
        auto *special_call = b.call(Type::of<uint3>(), special, std::initializer_list<Value *>{});
        b.return_void();
        static_cast<void>(writer_call);
        static_cast<void>(convergent_call);
        static_cast<void>(recursive_call);

        expect_verify(m);
        auto info = dce_pass_run_on_function(kernel);
        expect(info.removed_inst_count >= 3u);
        expect(!pure_call->is_linked());
        expect(!readonly_call->is_linked());
        expect(!special_call->is_linked());
        expect(writer_call->is_linked());
        expect(convergent_call->is_linked());
        expect(recursive_call->is_linked());
    };

    "ipo_gvn_and_early_cse_only_cse_pure_calls_without_special_regs"_test = [] {
        Module m;
        auto *pure = make_pure_math_callable(m);
        auto *special = m.create_callable(Type::of<uint3>());
        auto *special_body = special->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(special_body);
        b.return_(m.create_thread_id());
        auto *convergent = m.create_callable(Type::of<uint32_t>());
        auto *c_arg = convergent->create_value_argument(Type::of<uint32_t>());
        auto *c_body = convergent->create_body_block();
        b.set_insertion_point(c_body);
        auto *warp = b.call(Type::of<uint32_t>(), ThreadGroupOp::WARP_ACTIVE_SUM, {c_arg});
        b.return_(warp);

        // GVN case.
        {
            auto *kernel = m.create_kernel();
            auto *body = kernel->create_body_block();
            b.set_insertion_point(body);
            auto *one = int_const(m, 1);
            auto *c0 = b.call(Type::of<int32_t>(), pure, {one});
            auto *c1 = b.call(Type::of<int32_t>(), pure, {one});
            auto *pair = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {c0, c1});
            auto *sink = b.alloca_local(Type::of<int32_t>());
            b.store(sink, pair);
            b.return_void();
            expect_verify(m);
            auto info = gvn_pass_run_on_function(kernel);
            expect(info.replaced_inst_count >= 1u);
            expect(pair->operand(0u) == pair->operand(1u));
        }
        // GVN negative cases: special register and convergent calls.
        {
            auto *kernel = m.create_kernel();
            auto *body = kernel->create_body_block();
            b.set_insertion_point(body);
            auto *one = int_const(m, 1);
            auto *s0 = b.call(Type::of<uint3>(), special, std::initializer_list<Value *>{});
            auto *s1 = b.call(Type::of<uint3>(), special, std::initializer_list<Value *>{});
            auto *uv0 = b.call(Type::of<uint32_t>(), convergent, {uint_const(m, 1)});
            auto *uv1 = b.call(Type::of<uint32_t>(), convergent, {uint_const(m, 1)});
            auto *sink0 = b.alloca_local(Type::of<uint3>());
            auto *sink1 = b.alloca_local(Type::of<uint32_t>());
            b.store(sink0, b.call(Type::of<uint3>(), ArithmeticOp::BINARY_ADD, {s0, s1}));
            b.store(sink1, b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {uv0, uv1}));
            static_cast<void>(one);
            b.return_void();
            auto info = gvn_pass_run_on_function(kernel);
            expect(info.replaced_inst_count == 0u);
            expect(s1->is_linked());
            expect(uv0->is_linked() && uv1->is_linked());
        }
        // Writing calls (side-effecting through a reference argument) are
        // never value-numbered or CSE'd by GVN or EarlyCSE.
        {
            auto *writer_ret = m.create_callable(Type::of<int32_t>());
            auto *w_ref = writer_ret->create_reference_argument(Type::of<int32_t>());
            auto *w_body = writer_ret->create_body_block();
            b.set_insertion_point(w_body);
            b.store(w_ref, int_const(m, 0));
            b.return_(int_const(m, 0));
            auto *kernel = m.create_kernel();
            auto *body = kernel->create_body_block();
            b.set_insertion_point(body);
            auto *slot = b.alloca_local(Type::of<int32_t>());
            auto *w0 = b.call(Type::of<int32_t>(), writer_ret, {slot});
            auto *w1 = b.call(Type::of<int32_t>(), writer_ret, {slot});
            auto *sink = b.alloca_local(Type::of<int32_t>());
            b.store(sink, b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {w0, w1}));
            b.return_void();
            auto gvn_info = gvn_pass_run_on_function(kernel);
            expect(gvn_info.replaced_inst_count == 0u);
            expect(w0->is_linked() && w1->is_linked());
            auto cse_info = early_cse_pass_run_on_function(kernel);
            expect(cse_info.eliminated_inst_count == 0u);
            expect(w0->is_linked() && w1->is_linked());
        }
        // EarlyCSE positive and negative cases.
        {
            auto *kernel = m.create_kernel();
            auto *body = kernel->create_body_block();
            b.set_insertion_point(body);
            auto *one = int_const(m, 1);
            auto *c0 = b.call(Type::of<int32_t>(), pure, {one});
            auto *c1 = b.call(Type::of<int32_t>(), pure, {one});
            auto *sink = b.alloca_local(Type::of<int32_t>());
            b.store(sink, b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {c0, c1}));
            b.return_void();
            auto info = early_cse_pass_run_on_function(kernel);
            expect(info.eliminated_inst_count >= 1u);
        }
        {
            auto *kernel = m.create_kernel();
            auto *body = kernel->create_body_block();
            b.set_insertion_point(body);
            auto *s0 = b.call(Type::of<uint3>(), special, std::initializer_list<Value *>{});
            auto *s1 = b.call(Type::of<uint3>(), special, std::initializer_list<Value *>{});
            auto *sink = b.alloca_local(Type::of<uint3>());
            b.store(sink, b.call(Type::of<uint3>(), ArithmeticOp::BINARY_ADD, {s0, s1}));
            b.return_void();
            auto info = early_cse_pass_run_on_function(kernel);
            expect(info.eliminated_inst_count == 0u);
            expect(s1->is_linked());
        }
        {
            auto *kernel = m.create_kernel();
            auto *body = kernel->create_body_block();
            b.set_insertion_point(body);
            auto *u0 = b.call(Type::of<uint32_t>(), convergent, {uint_const(m, 1)});
            auto *u1 = b.call(Type::of<uint32_t>(), convergent, {uint_const(m, 1)});
            auto *sink = b.alloca_local(Type::of<uint32_t>());
            b.store(sink, b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {u0, u1}));
            b.return_void();
            auto info = early_cse_pass_run_on_function(kernel);
            expect(info.eliminated_inst_count == 0u);
            expect(u1->is_linked());
        }
    };

    "ipo_memory_ssa_call_summaries"_test = [] {
        Module m;
        auto *pure = make_pure_math_callable(m);
        auto *readonly = m.create_callable(Type::of<int32_t>());
        auto *ro_buffer = readonly->create_resource_argument(Type::buffer(Type::of<int32_t>()));
        auto *ro_body = readonly->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(ro_body);
        auto *zero = uint_const(m, 0u);
        auto *ro_read = b.call(Type::of<int32_t>(), ResourceReadOp::BUFFER_READ,
                               {ro_buffer, zero});
        b.return_(ro_read);

        auto *argmemonly = m.create_callable(nullptr);
        argmemonly->create_reference_argument(Type::of<int32_t>());
        auto *arg_one = argmemonly->create_reference_argument(Type::of<int32_t>());
        auto *arg_body = argmemonly->create_body_block();
        b.set_insertion_point(arg_body);
        b.store(arg_one, int_const(m, 3));
        b.return_void();

        auto *kernel = m.create_kernel();
        auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<int32_t>()));
        auto *body = kernel->create_body_block();
        b.set_insertion_point(body);
        auto *one = int_const(m, 1);
        auto *local_a = b.alloca_local(Type::of<int32_t>());
        auto *local_b = b.alloca_local(Type::of<int32_t>());
        auto *sink = b.alloca_local(Type::of<int32_t>());
        auto *store_a = b.store(local_a, one);
        auto *load_a_before = b.load(Type::of<int32_t>(), local_a);
        auto *pure_call = b.call(Type::of<int32_t>(), pure, {one});
        auto *readonly_call = b.call(Type::of<int32_t>(), readonly, {buffer});
        auto *arg_call = b.call(nullptr, argmemonly, {local_a, local_b});
        auto *load_a = b.load(Type::of<int32_t>(), local_a);
        auto *load_b = b.load(Type::of<int32_t>(), local_b);
        auto *read_after = b.call(Type::of<int32_t>(), ResourceReadOp::BUFFER_READ,
                                  {buffer, zero});
        b.store(sink, b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                             {load_a_before, load_a}));
        b.store(sink, b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                             {load_b, b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                                             {pure_call, readonly_call})}));
        b.store(sink, read_after);
        b.return_void();

        expect_verify(m);
        auto dom_tree = compute_dom_tree(kernel);
        MemorySSA mssa;
        mssa.build(kernel, dom_tree);
        expect(mssa.is_valid());

        // Pure call emits no memory access in any partition.
        expect(mssa.get_access(pure_call) == nullptr);
        for (auto partition : {MemoryPartition::LOCAL,
                               MemoryPartition::SHARED,
                               MemoryPartition::GLOBAL}) {
            expect(mssa.get_access(pure_call, partition) == nullptr);
        }
        // Readonly call emits USE only on GLOBAL (never a DEF).
        auto *readonly_global = mssa.get_access(readonly_call, MemoryPartition::GLOBAL);
        expect(readonly_global != nullptr);
        if (readonly_global != nullptr) {
            expect(readonly_global->kind() == MemoryAccessKind::USE);
            expect(!mssa.is_clobber_all(readonly_global));
        }
        expect(mssa.get_access(readonly_call, MemoryPartition::LOCAL) == nullptr);
        expect(mssa.get_access(readonly_call, MemoryPartition::SHARED) == nullptr);
        // A global read after a readonly call is not clobbered by that call.
        auto *read_after_access = mssa.get_access(read_after, MemoryPartition::GLOBAL);
        expect(read_after_access != nullptr &&
               read_after_access->kind() == MemoryAccessKind::USE);
        if (read_after_access != nullptr) {
            expect(mssa.get_clobbering_access(read_after_access) ==
                   mssa.get_live_on_entry(MemoryPartition::GLOBAL));
        }

        // Argmemonly call writing only `local_b` must not clobber a load from
        // `local_a`, while it does clobber a load from `local_b`.
        auto *arg_local = mssa.get_access(arg_call, MemoryPartition::LOCAL);
        expect(arg_local != nullptr);
        if (arg_local != nullptr) {
            expect(arg_local->kind() == MemoryAccessKind::DEF);
            expect(!arg_local->is_clobber_all());
        }
        auto *load_a_access = mssa.get_access(load_a, MemoryPartition::LOCAL);
        auto *load_b_access = mssa.get_access(load_b, MemoryPartition::LOCAL);
        expect(load_a_access != nullptr && load_b_access != nullptr);
        if (load_a_access != nullptr) {
            expect(mssa.get_clobbering_access(load_a_access) ==
                   mssa.get_access(store_a, MemoryPartition::LOCAL));
        }
        if (load_b_access != nullptr) {
            expect(mssa.get_clobbering_access(load_b_access) == arg_local);
        }
    };

    "ipo_licm_hoists_pure_call_and_preserves_convergent_or_writing"_test = [] {
        Module m;
        auto *pure = make_pure_math_callable(m);
        auto *convergent = m.create_callable(Type::of<uint32_t>());
        auto *c_arg = convergent->create_value_argument(Type::of<uint32_t>());
        auto *c_body = convergent->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(c_body);
        auto *warp = b.call(Type::of<uint32_t>(), ThreadGroupOp::WARP_ACTIVE_SUM, {c_arg});
        b.return_(warp);
        auto *writer = m.create_callable(nullptr);
        auto *w_buffer = writer->create_resource_argument(Type::buffer(Type::of<int32_t>()));
        auto *w_body = writer->create_body_block();
        b.set_insertion_point(w_body);
        b.call(ResourceWriteOp::BUFFER_WRITE, {w_buffer, uint_const(m, 0u), int_const(m, 1)});
        b.return_void();

        // Pure call hoisting.
        {
            auto *kernel = m.create_kernel();
            auto *entry = kernel->create_body_block();
            b.set_insertion_point(entry);
            auto *true_const = m.create_constant_one(Type::of<bool>());
            auto *one = int_const(m, 1);
            auto *loop = b.loop();
            auto *prep = loop->create_prepare_block();
            auto *lbody = loop->create_body_block();
            auto *upd = loop->create_update_block();
            auto *merge = loop->create_merge_block();
            b.set_insertion_point(prep);
            b.cond_br(true_const, lbody, merge);
            b.set_insertion_point(lbody);
            auto *inv_call = b.call(Type::of<int32_t>(), pure, {one});
            b.br(upd);
            b.set_insertion_point(upd);
            b.cond_br(true_const, prep, merge);
            b.set_insertion_point(merge);
            b.return_void();
            expect_verify(m);
            auto info = licm_pass_run_on_function(kernel);
            expect(info.hoisted_count >= 1u);
            expect(inv_call->parent_block() == prep);
        }
        // Convergent/writing calls are not hoisted.
        {
            auto *kernel = m.create_kernel();
            auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<int32_t>()));
            auto *entry = kernel->create_body_block();
            b.set_insertion_point(entry);
            auto *true_const = m.create_constant_one(Type::of<bool>());
            auto *two = uint_const(m, 2);
            auto *loop = b.loop();
            auto *prep = loop->create_prepare_block();
            auto *lbody = loop->create_body_block();
            auto *upd = loop->create_update_block();
            auto *merge = loop->create_merge_block();
            b.set_insertion_point(prep);
            b.cond_br(true_const, lbody, merge);
            b.set_insertion_point(lbody);
            auto *conv_call = b.call(Type::of<uint32_t>(), convergent, {two});
            auto *write_call = b.call(nullptr, writer, {buffer});
            b.br(upd);
            b.set_insertion_point(upd);
            b.cond_br(true_const, prep, merge);
            b.set_insertion_point(merge);
            b.return_void();
            static_cast<void>(conv_call);
            auto info = licm_pass_run_on_function(kernel);
            expect(info.hoisted_count == 0u);
            expect(conv_call->parent_block() == lbody);
            expect(write_call->parent_block() == lbody);
        }
    };

    "ipo_dse_eliminates_overwritten_store_after_pure_or_disjoint_call"_test = [] {
        // Pure call between two cross-block matching stores.
        {
            Module m;
            auto *pure = make_pure_math_callable(m);
            auto *kernel = m.create_kernel();
            auto *def = kernel->definition();
            auto *entry = kernel->create_body_block();
            auto *next = def->create_basic_block();
            auto *exit_block = def->create_basic_block();
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *local = b.alloca_local(Type::of<int32_t>());
            auto *first = b.store(local, int_const(m, 1));
            b.br(next);
            b.set_insertion_point(next);
            b.call(Type::of<int32_t>(), pure, {int_const(m, 2)});
            b.br(exit_block);
            b.set_insertion_point(exit_block);
            auto *second = b.store(local, int_const(m, 3));
            b.return_void();
            static_cast<void>(second);
            expect_verify(m);
            auto info = dead_store_elimination_pass_run_on_function(kernel);
            expect(info.eliminated_store_count >= 1u);
            expect(!first->is_linked());
        }
        // Argmemonly call writing a disjoint local alloca.
        {
            Module m;
            auto *callee = m.create_callable(nullptr);
            callee->create_reference_argument(Type::of<int32_t>());
            auto *arg_one = callee->create_reference_argument(Type::of<int32_t>());
            auto *callee_body = callee->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(callee_body);
            b.store(arg_one, int_const(m, 5));
            b.return_void();

            auto *kernel = m.create_kernel();
            auto *def = kernel->definition();
            auto *entry = kernel->create_body_block();
            auto *next = def->create_basic_block();
            auto *exit_block = def->create_basic_block();
            b.set_insertion_point(entry);
            auto *local = b.alloca_local(Type::of<int32_t>());
            auto *other = b.alloca_local(Type::of<int32_t>());
            auto *first = b.store(local, int_const(m, 1));
            b.br(next);
            b.set_insertion_point(next);
            b.call(nullptr, callee, {local, other});
            b.br(exit_block);
            b.set_insertion_point(exit_block);
            auto *second = b.store(local, int_const(m, 3));
            b.return_void();
            static_cast<void>(second);
            expect_verify(m);
            auto info = dead_store_elimination_pass_run_on_function(kernel);
            expect(info.eliminated_store_count >= 1u);
            expect(!first->is_linked());
        }
    };
}

static void reg_ipsccp() {

    "ipsccp_propagates_constants_across_two_level_callable_chain"_test = [] {
        Module m;
        XIRBuilder b;
        // f2(x) { return x + 1; }
        auto *f2 = m.create_callable(Type::of<int32_t>());
        auto *f2_arg = f2->create_value_argument(Type::of<int32_t>());
        auto *f2_body = f2->create_body_block();
        b.set_insertion_point(f2_body);
        auto *f2_sum = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                              {f2_arg, int_const(m, 1)});
        b.return_(f2_sum);
        // f1(x) { return f2(x); }
        auto *f1 = m.create_callable(Type::of<int32_t>());
        auto *f1_arg = f1->create_value_argument(Type::of<int32_t>());
        auto *f1_body = f1->create_body_block();
        b.set_insertion_point(f1_body);
        auto *f1_call = b.call(Type::of<int32_t>(), f2, {f1_arg});
        b.return_(f1_call);
        // kernel() { store(sink, f1(5)); f1(5); }
        auto *kernel = m.create_kernel();
        auto *kernel_body = kernel->create_body_block();
        b.set_insertion_point(kernel_body);
        auto *sink = b.alloca_local(Type::of<int32_t>());
        auto *call_used = b.call(Type::of<int32_t>(), f1, {int_const(m, 5)});
        auto *call_dead = b.call(Type::of<int32_t>(), f1, {int_const(m, 5)});
        auto *store = b.store(sink, call_used);
        b.return_void();
        static_cast<void>(call_dead);
        expect_verify(m);

        auto info = ipsccp_pass_run_on_module(&m);
        expect(info.changed());
        expect(info.replaced_arg_count >= 2u);
        expect(info.replaced_value_count >= 1u);
        expect(info.replaced_call_result_count >= 2u);
        expect(info.removed_pure_call_count >= 2u);
        auto *stored = store->value();
        expect(stored->isa<Constant>());
        if (stored->isa<Constant>()) {
            expect(static_cast<Constant *>(stored)->as<int32_t>() == 6);
        }
        expect(!call_used->is_linked());
        expect(!call_dead->is_linked());
        expect(f1_arg->use_list().empty());
        expect(f2_arg->use_list().empty());
        expect_verify(m);
        // A second run has nothing left to fold or remove.
        auto again = ipsccp_pass_run_on_module(&m);
        expect(!again.changed());
    };

    "ipsccp_conflicting_call_constants_stay_overdefined"_test = [] {
        Module m;
        XIRBuilder b;
        auto *f = m.create_callable(Type::of<int32_t>());
        auto *arg = f->create_value_argument(Type::of<int32_t>());
        auto *body = f->create_body_block();
        b.set_insertion_point(body);
        auto *sum = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                           {arg, int_const(m, 1)});
        b.return_(sum);

        auto *kernel = m.create_kernel();
        auto *kb = kernel->create_body_block();
        b.set_insertion_point(kb);
        auto *c1 = b.call(Type::of<int32_t>(), f, {int_const(m, 1)});
        auto *c2 = b.call(Type::of<int32_t>(), f, {int_const(m, 2)});
        auto *merged = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {c1, c2});
        auto *sink = b.alloca_local(Type::of<int32_t>());
        b.store(sink, merged);
        b.return_void();
        expect_verify(m);

        auto info = ipsccp_pass_run_on_module(&m);
        expect(!info.changed());
        expect(info.replaced_arg_count == 0u);
        expect(info.replaced_value_count == 0u);
        expect(info.replaced_call_result_count == 0u);
        expect(c1->is_linked() && c2->is_linked());
        expect(!arg->use_list().empty());
        expect(sum->is_linked() && sum->operand(0) == arg);
        expect_verify(m);
    };

    "ipsccp_preserves_abi_root_arguments"_test = [] {
        Module m;
        XIRBuilder b;
        // External function declared with one value argument.
        auto *ext = m.create_external_function(Type::of<int32_t>());
        ext->create_value_argument(Type::of<int32_t>());

        // Kernel value argument and a call to the external function.
        auto *kernel = m.create_kernel();
        auto *k_arg = kernel->create_value_argument(Type::of<int32_t>());
        auto *k_body = kernel->create_body_block();
        b.set_insertion_point(k_body);
        auto *k_sum = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                             {k_arg, int_const(m, 1)});
        auto *ext_call = b.call(Type::of<int32_t>(), ext, {int_const(m, 5)});
        auto *combined = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                                {k_sum, ext_call});
        auto *k_sink = b.alloca_local(Type::of<int32_t>());
        b.store(k_sink, combined);
        b.return_void();

        // Vertex raster stage.
        auto *vs = m.create_raster_stage(Type::of<int32_t>(), RasterStage::VERTEX);
        auto *vs_arg = vs->create_value_argument(Type::of<int32_t>());
        auto *vs_body = vs->create_body_block();
        b.set_insertion_point(vs_body);
        auto *vs_sum = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                              {vs_arg, int_const(m, 1)});
        b.return_(vs_sum);

        // Fragment raster stage.
        auto *fs = m.create_raster_stage(Type::of<int32_t>(), RasterStage::FRAGMENT);
        auto *fs_arg = fs->create_value_argument(Type::of<int32_t>());
        auto *fs_body = fs->create_body_block();
        b.set_insertion_point(fs_body);
        auto *fs_sum = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                              {fs_arg, int_const(m, 1)});
        b.return_(fs_sum);

        expect_verify(m);
        auto info = ipsccp_pass_run_on_module(&m);
        expect(!info.changed());
        expect(!k_arg->use_list().empty());
        expect(k_sum->is_linked() && k_sum->operand(0) == k_arg);
        // External call results stay overdefined and the call stays linked.
        expect(ext_call->is_linked());
        expect(combined->is_linked() && combined->operand(1) == ext_call);
        expect(!vs_arg->use_list().empty());
        expect(vs_sum->is_linked() && vs_sum->operand(0) == vs_arg);
        expect(!fs_arg->use_list().empty());
        expect(fs_sum->is_linked() && fs_sum->operand(0) == fs_arg);
        expect_verify(m);
    };

    "ipsccp_standalone_uncalled_callable_stays_overdefined"_test = [] {
        Module m;
        XIRBuilder b;
        auto *f = m.create_callable(Type::of<int32_t>());
        auto *arg = f->create_value_argument(Type::of<int32_t>());
        auto *body = f->create_body_block();
        b.set_insertion_point(body);
        auto *sum = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                           {arg, int_const(m, 1)});
        b.return_(sum);
        expect_verify(m);

        auto info = ipsccp_pass_run_on_module(&m);
        expect(!info.changed());
        expect(!arg->use_list().empty());
        expect(sum->is_linked() && sum->operand(0) == arg);
        expect_verify(m);
    };

    "ipsccp_replaces_impure_call_result_but_keeps_call"_test = [] {
        Module m;
        XIRBuilder b;
        auto *f = m.create_callable(Type::of<int32_t>());
        auto *buffer = f->create_resource_argument(Type::buffer(Type::of<int32_t>()));
        auto *body = f->create_body_block();
        b.set_insertion_point(body);
        auto *zero = uint_const(m, 0u);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, int_const(m, 1)});
        b.return_(int_const(m, 42));

        auto *kernel = m.create_kernel();
        auto *kernel_buffer = kernel->create_resource_argument(Type::buffer(Type::of<int32_t>()));
        auto *kb = kernel->create_body_block();
        b.set_insertion_point(kb);
        auto *call = b.call(Type::of<int32_t>(), f, {kernel_buffer});
        auto *sink = b.alloca_local(Type::of<int32_t>());
        auto *store = b.store(sink, call);
        b.return_void();
        expect_verify(m);

        auto info = ipsccp_pass_run_on_module(&m);
        expect(info.changed());
        expect(info.replaced_call_result_count == 1u);
        expect(info.removed_pure_call_count == 0u);
        expect(call->is_linked());
        auto *stored = store->value();
        expect(stored->isa<Constant>());
        if (stored->isa<Constant>()) {
            expect(static_cast<Constant *>(stored)->as<int32_t>() == 42);
        }
        expect_verify(m);
    };

    "ipsccp_folds_constant_branch_inside_callable"_test = [] {
        Module m;
        XIRBuilder b;
        // f(flag, x): entry -> cond_br(flag, then, merge); merge has a phi fed
        // by x (from then) and 20 (from entry).
        auto *f = m.create_callable(Type::of<int32_t>());
        auto *flag = f->create_value_argument(Type::of<bool>());
        auto *x = f->create_value_argument(Type::of<int32_t>());
        auto *entry = f->create_body_block();
        auto *then_block = f->create_basic_block();
        auto *merge = f->create_basic_block();
        b.set_insertion_point(entry);
        b.cond_br(flag, then_block, merge);
        b.set_insertion_point(then_block);
        b.br(merge);
        b.set_insertion_point(merge);
        auto *phi = b.phi(Type::of<int32_t>());
        auto *ret = b.return_(phi);
        phi->add_incoming(x, then_block);
        phi->add_incoming(int_const(m, 20), entry);
        static_cast<void>(ret);

        auto *kernel = m.create_kernel();
        auto *k_arg = kernel->create_value_argument(Type::of<int32_t>());
        auto *kb = kernel->create_body_block();
        b.set_insertion_point(kb);
        auto *call = b.call(Type::of<int32_t>(), f, {bool_const(m, true), k_arg});
        auto *sink = b.alloca_local(Type::of<int32_t>());
        b.store(sink, call);
        b.return_void();
        expect_verify(m);

        auto info = ipsccp_pass_run_on_module(&m);
        expect(info.changed());
        expect(info.replaced_arg_count >= 1u);
        expect(info.folded_branch_count == 1u);
        expect(entry->is_terminated());
        auto *entry_term = entry->terminator();
        expect(entry_term->isa<BranchInst>());
        if (entry_term->isa<BranchInst>()) {
            expect(static_cast<BranchInst *>(entry_term)->target_block() == then_block);
        }
        expect(phi->incoming_count() == 1u);
        if (phi->incoming_count() == 1u) {
            expect(phi->incoming(0).block == then_block);
        }
        // Result still depends on the runtime kernel argument.
        expect(call->is_linked());
        expect(info.replaced_call_result_count == 0u);
        expect_verify(m);
    };
}

static void reg_func_specialization() {

    "func_specialization_specializes_bool_flag_branches"_test = [] {
        Module m;
        XIRBuilder b;
        auto *f = m.create_callable(Type::of<int32_t>());
        auto *flag = f->create_value_argument(Type::of<bool>());
        auto *entry = f->create_body_block();
        auto *true_bb = f->create_basic_block();
        auto *false_bb = f->create_basic_block();
        auto *merge = f->create_basic_block();
        b.set_insertion_point(entry);
        b.cond_br(flag, true_bb, false_bb);
        b.set_insertion_point(true_bb);
        b.br(merge);
        b.set_insertion_point(false_bb);
        b.br(merge);
        b.set_insertion_point(merge);
        auto *phi = b.phi(Type::of<int32_t>());
        b.return_(phi);
        phi->add_incoming(int_const(m, 10), true_bb);
        phi->add_incoming(int_const(m, 20), false_bb);

        auto *kernel = m.create_kernel();
        auto *kb = kernel->create_body_block();
        b.set_insertion_point(kb);
        auto *call_true = b.call(Type::of<int32_t>(), f, {bool_const(m, true)});
        auto *call_false = b.call(Type::of<int32_t>(), f, {bool_const(m, false)});
        auto *sink = b.alloca_local(Type::of<int32_t>());
        b.store(sink, b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                             {call_true, call_false}));
        b.return_void();
        expect_verify(m);

        FuncSpecializationOptions options;
        options.max_total_module_growth_ratio = 8.0f;
        auto info = func_specialization_pass_run_on_module(&m, options);
        expect(info.changed());
        expect(info.specialized_function_count == 2u);
        expect(info.redirected_call_count == 2u);
        expect(call_true->callee() != f);
        expect(call_false->callee() != f);
        expect(call_true->callee() != call_false->callee());
        auto *true_clone = call_true->callee()->definition();
        auto *false_clone = call_false->callee()->definition();
        expect(true_clone != nullptr && false_clone != nullptr);
        if (true_clone != nullptr && false_clone != nullptr) {
            expect(true_clone->isa<CallableFunction>());
            expect(false_clone->isa<CallableFunction>());
            // The signature slots are preserved for downstream dead_arg_elim.
            expect(true_clone->arguments().count_size() == 1u);
            expect(false_clone->arguments().count_size() == 1u);
            auto true_ret = single_return_int_constant(true_clone);
            auto false_ret = single_return_int_constant(false_clone);
            expect(true_ret.has_value() && *true_ret == 10);
            expect(false_ret.has_value() && *false_ret == 20);
            // The specialized flag argument has no remaining uses in the clone.
            for (auto *arg : true_clone->arguments()) {
                expect(arg->use_list().empty());
            }
        }
        expect_verify(m);
    };

    "func_specialization_respects_caps"_test = [] {
        auto make_module = [] {
            auto m = luisa::make_unique<Module>();
            XIRBuilder b;
            auto *f = m->create_callable(Type::of<int32_t>());
            auto *flag = f->create_value_argument(Type::of<bool>());
            auto *entry = f->create_body_block();
            auto *true_bb = f->create_basic_block();
            auto *false_bb = f->create_basic_block();
            b.set_insertion_point(entry);
            b.cond_br(flag, true_bb, false_bb);
            b.set_insertion_point(true_bb);
            b.return_(int_const(*m, 10));
            b.set_insertion_point(false_bb);
            b.return_(int_const(*m, 20));
            auto *kernel = m->create_kernel();
            auto *kb = kernel->create_body_block();
            b.set_insertion_point(kb);
            auto *sink = b.alloca_local(Type::of<int32_t>());
            auto *call_true = b.call(Type::of<int32_t>(), f, {bool_const(*m, true)});
            auto *call_false = b.call(Type::of<int32_t>(), f, {bool_const(*m, false)});
            b.store(sink, call_true);
            b.store(sink, call_false);
            b.return_void();
            return m;
        };
        // max_specializations_per_function cap.
        {
            auto m = make_module();
            expect_verify(*m);
            FuncSpecializationOptions options;
            options.max_total_module_growth_ratio = 8.0f;
            options.max_specializations_per_function = 1u;
            auto info = func_specialization_pass_run_on_module(m.get(), options);
            expect(info.specialized_function_count == 1u);
            expect(info.redirected_call_count == 1u);
            expect_verify(*m);
        }
        // max_total_module_growth_ratio cap.
        {
            auto m = make_module();
            expect_verify(*m);
            FuncSpecializationOptions options;
            options.max_total_module_growth_ratio = 1.0f;
            auto info = func_specialization_pass_run_on_module(m.get(), options);
            expect(info.specialized_function_count == 0u);
            expect(info.redirected_call_count == 0u);
            expect_verify(*m);
        }
        // max_specialized_function_insts cap.
        {
            auto m = make_module();
            expect_verify(*m);
            FuncSpecializationOptions options;
            options.max_total_module_growth_ratio = 8.0f;
            options.max_specialized_function_insts = 2u;
            auto info = func_specialization_pass_run_on_module(m.get(), options);
            expect(info.specialized_function_count == 0u);
            expect(info.redirected_call_count == 0u);
            expect_verify(*m);
        }
    };

    "func_specialization_leaves_abi_roots_untouched"_test = [] {
        Module m;
        XIRBuilder b;
        // Kernel with a profitable flag branch.
        auto *kernel = m.create_kernel();
        auto *k_flag = kernel->create_value_argument(Type::of<bool>());
        auto *k_entry = kernel->create_body_block();
        auto *k_then = kernel->create_basic_block();
        auto *k_else = kernel->create_basic_block();
        b.set_insertion_point(k_entry);
        b.cond_br(k_flag, k_then, k_else);
        b.set_insertion_point(k_then);
        b.return_void();
        b.set_insertion_point(k_else);
        b.return_void();
        // Vertex raster stage.
        auto *vs = m.create_raster_stage(Type::of<int32_t>(), RasterStage::VERTEX);
        auto *v_flag = vs->create_value_argument(Type::of<bool>());
        auto *v_entry = vs->create_body_block();
        auto *v_then = vs->create_basic_block();
        auto *v_else = vs->create_basic_block();
        b.set_insertion_point(v_entry);
        b.cond_br(v_flag, v_then, v_else);
        b.set_insertion_point(v_then);
        b.return_(int_const(m, 1));
        b.set_insertion_point(v_else);
        b.return_(int_const(m, 2));
        // Fragment raster stage.
        auto *fs = m.create_raster_stage(Type::of<int32_t>(), RasterStage::FRAGMENT);
        auto *f_flag = fs->create_value_argument(Type::of<bool>());
        auto *f_entry = fs->create_body_block();
        auto *f_then = fs->create_basic_block();
        auto *f_else = fs->create_basic_block();
        b.set_insertion_point(f_entry);
        b.cond_br(f_flag, f_then, f_else);
        b.set_insertion_point(f_then);
        b.return_(int_const(m, 1));
        b.set_insertion_point(f_else);
        b.return_(int_const(m, 2));
        expect_verify(m);

        FuncSpecializationOptions options;
        options.max_total_module_growth_ratio = 8.0f;
        auto info = func_specialization_pass_run_on_module(&m, options);
        expect(info.specialized_function_count == 0u);
        expect(info.redirected_call_count == 0u);
        expect(k_entry->terminator()->isa<ConditionalBranchInst>());
        expect(v_entry->terminator()->isa<ConditionalBranchInst>());
        expect(f_entry->terminator()->isa<ConditionalBranchInst>());
        expect_verify(m);
    };

    "func_specialization_leaves_recursive_callable_untouched"_test = [] {
        Module m;
        XIRBuilder b;
        auto *rec = m.create_callable(Type::of<int32_t>());
        auto *x = rec->create_value_argument(Type::of<int32_t>());
        auto *entry = rec->create_body_block();
        auto *base = rec->create_basic_block();
        auto *step = rec->create_basic_block();
        b.set_insertion_point(entry);
        auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                           {x, int_const(m, 0)});
        b.cond_br(cmp, base, step);
        b.set_insertion_point(base);
        b.return_(int_const(m, 0));
        b.set_insertion_point(step);
        auto *dec = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_SUB,
                           {x, int_const(m, 1)});
        auto *recurse = b.call(Type::of<int32_t>(), rec, {dec});
        b.return_(recurse);

        auto *kernel = m.create_kernel();
        auto *kb = kernel->create_body_block();
        b.set_insertion_point(kb);
        auto *call_a = b.call(Type::of<int32_t>(), rec, {int_const(m, 0)});
        auto *call_b = b.call(Type::of<int32_t>(), rec, {int_const(m, 1)});
        auto *sink = b.alloca_local(Type::of<int32_t>());
        b.store(sink, b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                             {call_a, call_b}));
        b.return_void();
        expect_verify(m);

        FuncSpecializationOptions options;
        options.max_total_module_growth_ratio = 8.0f;
        auto info = func_specialization_pass_run_on_module(&m, options);
        expect(info.specialized_function_count == 0u);
        expect(info.redirected_call_count == 0u);
        expect(call_a->callee() == rec);
        expect(call_b->callee() == rec);
        expect_verify(m);
    };

    "func_specialization_leaves_coroutine_callable_untouched"_test = [] {
        Module m;
        XIRBuilder b;
        auto *co = m.create_callable(nullptr);
        auto *flag = co->create_value_argument(Type::of<bool>());
        auto *entry = co->create_body_block();
        auto *suspend_bb = co->create_basic_block();
        auto *resume_bb = co->create_basic_block();
        b.set_insertion_point(entry);
        b.cond_br(flag, suspend_bb, resume_bb);
        b.set_insertion_point(suspend_bb);
        b.coro_suspend(1u, "co", nullptr);
        b.set_insertion_point(resume_bb);
        b.coro_resume(1u, nullptr);
        b.return_void();

        auto *kernel = m.create_kernel();
        auto *kb = kernel->create_body_block();
        b.set_insertion_point(kb);
        auto *call_a = b.call(nullptr, co, {bool_const(m, true)});
        auto *call_b = b.call(nullptr, co, {bool_const(m, false)});
        b.return_void();
        static_cast<void>(call_a);
        static_cast<void>(call_b);
        expect_verify(m);

        FuncSpecializationOptions options;
        options.max_total_module_growth_ratio = 8.0f;
        auto info = func_specialization_pass_run_on_module(&m, options);
        expect(info.specialized_function_count == 0u);
        expect(info.redirected_call_count == 0u);
        expect(call_a->callee() == co);
        expect(call_b->callee() == co);
        expect_verify(m);
    };

    "func_specialization_requires_control_flow_profitability"_test = [] {
        // A constant argument that only flows to a return value is not
        // profitable: no clone is created.
        {
            Module m;
            XIRBuilder b;
            auto *f = m.create_callable(Type::of<int32_t>());
            auto *x = f->create_value_argument(Type::of<int32_t>());
            auto *body = f->create_body_block();
            b.set_insertion_point(body);
            b.return_(x);
            auto *kernel = m.create_kernel();
            auto *kb = kernel->create_body_block();
            b.set_insertion_point(kb);
            auto *c1 = b.call(Type::of<int32_t>(), f, {int_const(m, 1)});
            auto *c2 = b.call(Type::of<int32_t>(), f, {int_const(m, 2)});
            auto *sink = b.alloca_local(Type::of<int32_t>());
            b.store(sink, b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {c1, c2}));
            b.return_void();
            expect_verify(m);
            FuncSpecializationOptions options;
            options.max_total_module_growth_ratio = 8.0f;
            auto info = func_specialization_pass_run_on_module(&m, options);
            expect(info.specialized_function_count == 0u);
            expect(info.redirected_call_count == 0u);
            expect(c1->callee() == f && c2->callee() == f);
            expect_verify(m);
        }
        // A bool argument that feeds SELECT's condition operand (operand 2) is
        // profitable and produces one clone per distinct constant.
        {
            Module m;
            XIRBuilder b;
            auto *g = m.create_callable(Type::of<int32_t>());
            auto *flag = g->create_value_argument(Type::of<bool>());
            auto *body = g->create_body_block();
            b.set_insertion_point(body);
            // XIR SELECT operand order: (false_val, true_val, condition).
            auto *select = b.call(Type::of<int32_t>(), ArithmeticOp::SELECT,
                                  {int_const(m, 1), int_const(m, 2), flag});
            b.return_(select);
            auto *kernel = m.create_kernel();
            auto *kb = kernel->create_body_block();
            b.set_insertion_point(kb);
            auto *c_true = b.call(Type::of<int32_t>(), g, {bool_const(m, true)});
            auto *c_false = b.call(Type::of<int32_t>(), g, {bool_const(m, false)});
            auto *sink = b.alloca_local(Type::of<int32_t>());
            b.store(sink, b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                                 {c_true, c_false}));
            b.return_void();
            expect_verify(m);
            FuncSpecializationOptions options;
            options.max_total_module_growth_ratio = 8.0f;
            auto info = func_specialization_pass_run_on_module(&m, options);
            expect(info.specialized_function_count == 2u);
            expect(info.redirected_call_count == 2u);
            expect(c_true->callee() != g);
            expect(c_false->callee() != g);
            expect(c_true->callee() != c_false->callee());
            expect_verify(m);
        }
    };
}

static void reg_arg_promotion() {

    "arg_promotion_promotes_readonly_struct_fields"_test = [] {
        Module m;
        XIRBuilder b;
        auto *S = Type::structure({Type::of<int32_t>(), Type::of<int32_t>(), Type::of<int32_t>()});
        expect(S->size() == 12u);
        // int f(ref S s) { return s.field0 + s.field1; } (field2 unused)
        auto *f = m.create_callable(Type::of<int32_t>());
        auto *ref = f->create_reference_argument(S);
        auto *f_body = f->create_body_block();
        b.set_insertion_point(f_body);
        auto *gep0 = b.gep(Type::of<int32_t>(), ref, {int_const(m, 0)});
        auto *load0 = b.load(Type::of<int32_t>(), gep0);
        auto *gep1 = b.gep(Type::of<int32_t>(), ref, {int_const(m, 1)});
        auto *load1 = b.load(Type::of<int32_t>(), gep1);
        auto *sum = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {load0, load1});
        b.return_(sum);

        auto *kernel = m.create_kernel();
        auto *kb = kernel->create_body_block();
        b.set_insertion_point(kb);
        auto *slot = b.alloca_local(S);
        for (int32_t i = 0; i < 3; ++i) {
            auto *field = b.gep(Type::of<int32_t>(), slot, {int_const(m, i)});
            b.store(field, int_const(m, i + 1));
        }
        auto *call1 = b.call(Type::of<int32_t>(), f, {slot});
        auto *call2 = b.call(Type::of<int32_t>(), f, {slot});
        auto *sink = b.alloca_local(Type::of<int32_t>());
        b.store(sink, b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                             {call1, call2}));
        b.return_void();
        expect_verify(m);

        auto info = arg_promotion_pass_run_on_module(&m);
        expect(info.changed());
        expect(info.promoted_arg_count == 1u);
        expect(info.promoted_field_count == 2u);
        expect(f->arguments().count_size() == 2u);
        for (auto *arg : f->arguments()) {
            expect(arg->is_value());
            expect(arg->type() == Type::of<int32_t>());
        }
        size_t remaining_geps = 0u;
        size_t remaining_loads = 0u;
        for (auto *block : f->basic_blocks()) {
            for (auto *inst : block->instructions()) {
                if (inst->isa<GEPInst>()) { ++remaining_geps; }
                if (inst->isa<LoadInst>()) { ++remaining_loads; }
            }
        }
        expect(remaining_geps == 0u);
        expect(remaining_loads == 0u);
        for (auto *call : {call1, call2}) {
            expect(call->argument_count() == 2u);
            auto *arg0 = call->argument(0);
            auto *arg1 = call->argument(1);
            expect(arg0->isa<LoadInst>());
            expect(arg1->isa<LoadInst>());
            if (arg0->isa<Instruction>() && arg1->isa<Instruction>()) {
                expect(static_cast<Instruction *>(arg0)->parent_block() == call->parent_block());
                expect(static_cast<Instruction *>(arg1)->parent_block() == call->parent_block());
            }
        }
        expect_verify(m);
        auto again = arg_promotion_pass_run_on_module(&m);
        expect(!again.changed());
    };

    "arg_promotion_rejects_mutated_struct"_test = [] {
        Module m;
        XIRBuilder b;
        auto *S = Type::structure({Type::of<int32_t>(), Type::of<int32_t>(), Type::of<int32_t>()});
        auto *f = m.create_callable(Type::of<int32_t>());
        auto *ref = f->create_reference_argument(S);
        auto *f_body = f->create_body_block();
        b.set_insertion_point(f_body);
        auto *gep0 = b.gep(Type::of<int32_t>(), ref, {int_const(m, 0)});
        auto *load0 = b.load(Type::of<int32_t>(), gep0);
        auto *gep1 = b.gep(Type::of<int32_t>(), ref, {int_const(m, 1)});
        b.store(gep1, int_const(m, 7));
        b.return_(load0);

        auto *kernel = m.create_kernel();
        auto *kb = kernel->create_body_block();
        b.set_insertion_point(kb);
        auto *slot = b.alloca_local(S);
        auto *call = b.call(Type::of<int32_t>(), f, {slot});
        auto *sink = b.alloca_local(Type::of<int32_t>());
        b.store(sink, call);
        b.return_void();
        expect_verify(m);

        auto info = arg_promotion_pass_run_on_module(&m);
        expect(!info.changed());
        expect(info.promoted_arg_count == 0u);
        expect(f->arguments().count_size() == 1u);
        expect(f->arguments().front()->is_reference());
        expect(call->argument_count() == 1u);
        expect(call->argument(0) == slot);
        expect_verify(m);
    };

    "arg_promotion_respects_size_and_field_caps"_test = [] {
        auto make_module = [](size_t accessed_fields, size_t total_fields) {
            auto m = luisa::make_unique<Module>();
            XIRBuilder b;
            luisa::vector<const Type *> members(total_fields, Type::of<int32_t>());
            auto *S = Type::structure(members);
            auto *f = m->create_callable(Type::of<int32_t>());
            auto *ref = f->create_reference_argument(S);
            auto *f_body = f->create_body_block();
            b.set_insertion_point(f_body);
            Value *acc = b.load(Type::of<int32_t>(),
                                b.gep(Type::of<int32_t>(), ref, {int_const(*m, 0)}));
            for (size_t i = 1u; i < accessed_fields; ++i) {
                auto *ld = b.load(
                    Type::of<int32_t>(),
                    b.gep(Type::of<int32_t>(), ref,
                          {int_const(*m, static_cast<int32_t>(i))}));
                acc = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {acc, ld});
            }
            b.return_(acc);
            auto *kernel = m->create_kernel();
            auto *kb = kernel->create_body_block();
            b.set_insertion_point(kb);
            auto *slot = b.alloca_local(S);
            auto *call = b.call(Type::of<int32_t>(), f, {slot});
            auto *sink = b.alloca_local(Type::of<int32_t>());
            b.store(sink, call);
            b.return_void();
            return m;
        };
        // Aggregate size over the default 32-byte limit (10 x int = 40 bytes).
        {
            auto m = make_module(1u, 10u);
            expect_verify(*m);
            auto info = arg_promotion_pass_run_on_module(m.get());
            expect(info.promoted_arg_count == 0u);
            expect_verify(*m);
        }
        // Aggregate size over an explicit 8-byte limit (3 x int = 12 bytes).
        {
            auto m = make_module(1u, 3u);
            expect_verify(*m);
            ArgPromotionOptions options;
            options.max_aggregate_size_bytes = 8u;
            auto info = arg_promotion_pass_run_on_module(m.get(), options);
            expect(info.promoted_arg_count == 0u);
            expect_verify(*m);
        }
        // Three accessed fields exceed an explicit two-field cap.
        {
            auto m = make_module(3u, 3u);
            expect_verify(*m);
            ArgPromotionOptions options;
            options.max_promoted_fields = 2u;
            auto info = arg_promotion_pass_run_on_module(m.get(), options);
            expect(info.promoted_arg_count == 0u);
            expect_verify(*m);
            // With the default four-field cap the same module is promoted.
            auto default_info = arg_promotion_pass_run_on_module(m.get());
            expect(default_info.promoted_arg_count == 1u);
            expect(default_info.promoted_field_count == 3u);
            expect_verify(*m);
        }
    };

    "arg_promotion_alias_and_local_storage_safety"_test = [] {
        XIRBuilder b;
        auto *S = Type::structure({Type::of<int32_t>(), Type::of<int32_t>(), Type::of<int32_t>()});
        auto make_callee = [&](Module &m) {
            // int f(ref S s, ref int32 w) { w = 7; return s.field0; }
            auto *f = m.create_callable(Type::of<int32_t>());
            auto *s = f->create_reference_argument(S);
            auto *w = f->create_reference_argument(Type::of<int32_t>());
            auto *body = f->create_body_block();
            b.set_insertion_point(body);
            auto *gep0 = b.gep(Type::of<int32_t>(), s, {int_const(m, 0)});
            auto *load0 = b.load(Type::of<int32_t>(), gep0);
            b.store(w, int_const(m, 7));
            b.return_(load0);
            return f;
        };
        // Distinct local-alloca roots: promotion succeeds.
        {
            Module m;
            auto *f = make_callee(m);
            auto *kernel = m.create_kernel();
            auto *kb = kernel->create_body_block();
            b.set_insertion_point(kb);
            auto *slot_s = b.alloca_local(S);
            auto *slot_w = b.alloca_local(Type::of<int32_t>());
            auto *call = b.call(Type::of<int32_t>(), f, {slot_s, slot_w});
            auto *sink = b.alloca_local(Type::of<int32_t>());
            b.store(sink, call);
            b.return_void();
            expect_verify(m);
            auto info = arg_promotion_pass_run_on_module(&m);
            expect(info.changed());
            expect(info.promoted_arg_count == 1u);
            expect(info.promoted_field_count == 1u);
            // Signature: [ref int32 w, value int32 s.field0].
            expect(f->arguments().count_size() == 2u);
            {
                size_t idx = 0u;
                for (auto *arg : f->arguments()) {
                    if (idx == 0u) {
                        expect(arg->is_reference());
                        expect(arg->type() == Type::of<int32_t>());
                    } else {
                        expect(arg->is_value());
                        expect(arg->type() == Type::of<int32_t>());
                    }
                    ++idx;
                }
            }
            expect(call->argument_count() == 2u);
            expect(call->argument(0) == slot_w);
            expect(call->argument(1)->isa<LoadInst>());
            expect_verify(m);
        }
        // Same local-alloca root (GEPs into one outer alloca): rejected.
        {
            auto *Outer = Type::structure({S, Type::of<int32_t>()});
            Module m;
            auto *f = make_callee(m);
            auto *kernel = m.create_kernel();
            auto *kb = kernel->create_body_block();
            b.set_insertion_point(kb);
            auto *outer = b.alloca_local(Outer);
            auto *s_ptr = b.gep(S, outer, {int_const(m, 0)});
            auto *w_ptr = b.gep(Type::of<int32_t>(), outer, {int_const(m, 1)});
            auto *call = b.call(Type::of<int32_t>(), f, {s_ptr, w_ptr});
            auto *sink = b.alloca_local(Type::of<int32_t>());
            b.store(sink, call);
            b.return_void();
            expect_verify(m);
            auto info = arg_promotion_pass_run_on_module(&m);
            expect(info.promoted_arg_count == 0u);
            expect(f->arguments().count_size() == 2u);
            expect(call->argument_count() == 2u);
            expect_verify(m);
        }
        // Non-local actual (kernel reference argument): rejected when the
        // callee may write.
        {
            Module m;
            auto *f = make_callee(m);
            auto *kernel = m.create_kernel();
            auto *k_s = kernel->create_reference_argument(S);
            auto *kb = kernel->create_body_block();
            b.set_insertion_point(kb);
            auto *slot_w = b.alloca_local(Type::of<int32_t>());
            auto *call = b.call(Type::of<int32_t>(), f, {k_s, slot_w});
            auto *sink = b.alloca_local(Type::of<int32_t>());
            b.store(sink, call);
            b.return_void();
            expect_verify(m);
            auto info = arg_promotion_pass_run_on_module(&m);
            expect(info.promoted_arg_count == 0u);
            expect(f->arguments().count_size() == 2u);
            expect(call->argument_count() == 2u);
            expect_verify(m);
        }
    };

    "arg_promotion_rejects_custom_and_keeps_abi_roots"_test = [] {
        // Custom reference argument is never promoted.
        {
            Module m;
            XIRBuilder b;
            auto *f = m.create_callable(Type::of<int32_t>());
            auto *ref = f->create_reference_argument(Type::custom("OpaqueHandle"));
            auto *body = f->create_body_block();
            b.set_insertion_point(body);
            b.return_(int_const(m, 0));
            static_cast<void>(ref);
            expect_verify(m);
            auto info = arg_promotion_pass_run_on_module(&m);
            expect(info.promoted_arg_count == 0u);
            expect(f->arguments().count_size() == 1u);
            expect(f->arguments().front()->is_reference());
            expect_verify(m);
        }
        // Kernel and raster-stage functions are ABI roots and stay untouched
        // even when their body matches the read-only struct pattern.
        {
            Module m;
            XIRBuilder b;
            auto *S = Type::structure({Type::of<int32_t>(), Type::of<int32_t>()});
            auto *kernel = m.create_kernel();
            kernel->create_reference_argument(S);
            auto *kb = kernel->create_body_block();
            b.set_insertion_point(kb);
            auto *k_ref = kernel->arguments().front();
            auto *k_load = b.load(Type::of<int32_t>(),
                                  b.gep(Type::of<int32_t>(), k_ref, {int_const(m, 0)}));
            auto *k_sink = b.alloca_local(Type::of<int32_t>());
            b.store(k_sink, k_load);
            b.return_void();

            auto *vs = m.create_raster_stage(Type::of<int32_t>(), RasterStage::VERTEX);
            vs->create_reference_argument(S);
            auto *v_body = vs->create_body_block();
            b.set_insertion_point(v_body);
            auto *v_ref = vs->arguments().front();
            auto *v_load = b.load(Type::of<int32_t>(),
                                  b.gep(Type::of<int32_t>(), v_ref, {int_const(m, 0)}));
            b.return_(v_load);

            auto *fs = m.create_raster_stage(Type::of<int32_t>(), RasterStage::FRAGMENT);
            fs->create_reference_argument(S);
            auto *f_body = fs->create_body_block();
            b.set_insertion_point(f_body);
            auto *f_ref = fs->arguments().front();
            auto *f_load = b.load(Type::of<int32_t>(),
                                  b.gep(Type::of<int32_t>(), f_ref, {int_const(m, 0)}));
            b.return_(f_load);

            expect_verify(m);
            auto info = arg_promotion_pass_run_on_module(&m);
            expect(info.promoted_arg_count == 0u);
            expect(kernel->arguments().count_size() == 1u);
            expect(kernel->arguments().front()->is_reference());
            expect(vs->arguments().count_size() == 1u);
            expect(vs->arguments().front()->is_reference());
            expect(fs->arguments().count_size() == 1u);
            expect(fs->arguments().front()->is_reference());
            expect_verify(m);
        }
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    reg_function_attrs();
    reg_consumers();
    reg_ipsccp();
    reg_func_specialization();
    reg_arg_promotion();
    return 0;
}
