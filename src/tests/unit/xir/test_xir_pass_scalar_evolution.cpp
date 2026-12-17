// Test for XIR scalar-evolution analysis.
// This test covers:
// - owned result lifetime and mutation invalidation
// - malformed loop/backedge and null-module rejection
// - compatibility-cache lifetime invalidation

#include "ut/ut.hpp"

#include <luisa/ast/type.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/scalar_evolution.h>
#include <luisa/xir/verifier.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/cast.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

struct LoopFixture {
    PhiInst *phi;
    ArithmeticInst *increment;
    Constant *one;
};

[[nodiscard]] LoopFixture build_loop(Module &module, KernelFunction *function) noexcept {
    auto *body = function->create_body_block();
    XIRBuilder builder;
    builder.set_insertion_point(body);
    auto *loop = builder.loop();
    auto *prepare = loop->create_prepare_block();
    auto *loop_body = loop->create_body_block();
    auto *update = loop->create_update_block();
    auto *merge = loop->create_merge_block();
    auto *zero = module.create_constant_zero(Type::of<int32_t>());
    auto *one = module.create_constant_one(Type::of<int32_t>());
    int32_t bound_value = 8;
    auto *bound = module.create_constant(Type::of<int32_t>(), &bound_value);
    builder.set_insertion_point(prepare);
    auto *phi = builder.phi(Type::of<int32_t>(), {{zero, body}});
    auto *condition = builder.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {phi, bound});
    builder.cond_br(condition, loop_body, merge);
    builder.set_insertion_point(loop_body);
    builder.br(update);
    builder.set_insertion_point(update);
    auto *increment = builder.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {phi, one});
    phi->add_incoming(increment, update);
    builder.br(prepare);
    builder.set_insertion_point(merge);
    builder.return_void();
    return {.phi = phi, .increment = increment, .one = one};
}

[[nodiscard]] Constant *make_integer_constant(Module &m, const Type *type, uint64_t bits) noexcept {
    if (type->is_uint32()) {
        auto value = static_cast<uint32_t>(bits);
        return m.create_constant(type, &value);
    }
    if (type->is_int32()) {
        auto value = static_cast<int32_t>(bits);
        return m.create_constant(type, &value);
    }
    if (type->is_uint64()) {
        auto value = bits;
        return m.create_constant(type, &value);
    }
    if (type->is_int64()) {
        auto value = static_cast<int64_t>(bits);
        return m.create_constant(type, &value);
    }
      if (type->is_uint8()) {
          auto value = static_cast<uint8_t>(bits);
          return m.create_constant(type, &value);
      }
      if (type->is_int8()) {
          auto value = static_cast<int8_t>(bits);
          return m.create_constant(type, &value);
      }
      if (type->is_uint16()) {
          auto value = static_cast<uint16_t>(bits);
          return m.create_constant(type, &value);
    }
    if (type->is_int16()) {
        auto value = static_cast<int16_t>(bits);
        return m.create_constant(type, &value);
    }
    return nullptr;
}

struct PlainCountedLoop {
    KernelFunction *kernel{nullptr};
    BasicBlock *entry{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *latch{nullptr};
    BasicBlock *exit{nullptr};
    PhiInst *phi{nullptr};
    ArithmeticInst *increment{nullptr};
    ArithmeticInst *comparison{nullptr};
};

[[nodiscard]] PlainCountedLoop make_plain_header_loop(
    Module &m, KernelFunction *kernel, const Type *type,
    uint64_t start_bits, uint64_t stride_bits,
    Value *bound, ArithmeticOp cmp_op, bool iv_on_lhs = true,
    bool continue_on_true = true, bool stride_via_sub = false) noexcept {
    PlainCountedLoop loop;
    loop.kernel = kernel;
    auto *def = loop.kernel->definition();
    loop.entry = loop.kernel->create_body_block();
    loop.header = def->create_basic_block();
    loop.latch = def->create_basic_block();
    loop.exit = def->create_basic_block();
    auto *start = make_integer_constant(m, type, start_bits);
    auto *stride = make_integer_constant(m, type, stride_bits);
    XIRBuilder b;
    b.set_insertion_point(loop.entry);
    b.br(loop.header);
    b.set_insertion_point(loop.header);
    loop.phi = b.phi(type);
    Value *lhs = iv_on_lhs ? static_cast<Value *>(loop.phi) : bound;
    Value *rhs = iv_on_lhs ? bound : static_cast<Value *>(loop.phi);
    loop.comparison = b.call(Type::of<bool>(), cmp_op, {lhs, rhs});
    if (continue_on_true) {
        b.cond_br(loop.comparison, loop.latch, loop.exit);
    } else {
        b.cond_br(loop.comparison, loop.exit, loop.latch);
    }
    b.set_insertion_point(loop.latch);
    loop.increment = b.call(
        type, stride_via_sub ? ArithmeticOp::BINARY_SUB : ArithmeticOp::BINARY_ADD,
        {loop.phi, stride});
    b.br(loop.header);
    b.set_insertion_point(loop.exit);
    b.return_void();
    loop.phi->add_incoming(start, loop.entry);
    loop.phi->add_incoming(loop.increment, loop.latch);
    return loop;
}

[[nodiscard]] PlainCountedLoop make_plain_latch_loop(
    Module &m, KernelFunction *kernel, const Type *type,
    uint64_t start_bits, uint64_t stride_bits,
    Value *bound, ArithmeticOp cmp_op, bool test_next_value,
    bool continue_on_true = true, bool stride_via_sub = false) noexcept {
    PlainCountedLoop loop;
    loop.kernel = kernel;
    auto *def = loop.kernel->definition();
    loop.entry = loop.kernel->create_body_block();
    loop.header = def->create_basic_block();
    loop.latch = def->create_basic_block();
    loop.exit = def->create_basic_block();
    auto *start = make_integer_constant(m, type, start_bits);
    auto *stride = make_integer_constant(m, type, stride_bits);
    XIRBuilder b;
    b.set_insertion_point(loop.entry);
    b.br(loop.header);
    b.set_insertion_point(loop.header);
    loop.phi = b.phi(type);
    b.br(loop.latch);
    b.set_insertion_point(loop.latch);
    loop.increment = b.call(
        type, stride_via_sub ? ArithmeticOp::BINARY_SUB : ArithmeticOp::BINARY_ADD,
        {loop.phi, stride});
    Value *test_value = test_next_value ? static_cast<Value *>(loop.increment) :
                                          static_cast<Value *>(loop.phi);
    loop.comparison = b.call(Type::of<bool>(), cmp_op, {test_value, bound});
    if (continue_on_true) {
        b.cond_br(loop.comparison, loop.header, loop.exit);
    } else {
        b.cond_br(loop.comparison, loop.exit, loop.header);
    }
    b.set_insertion_point(loop.exit);
    b.return_void();
    loop.phi->add_incoming(start, loop.entry);
    loop.phi->add_incoming(loop.increment, loop.latch);
    return loop;
}

}// namespace

int main() {

    "scev_owned_handle_is_current_until_ir_mutation"_test = [] {
        Module module;
        auto *function = module.create_kernel();
        auto fixture = build_loop(module, function);
        SCEVAnalysis analysis;
        auto info = analysis.analyze(function);
        expect(info.succeeded());
        expect(info.analyzed_loop_count == 1u);
        expect(analysis.is_current());
        auto *owned = analysis.get(fixture.phi);
        expect(owned != nullptr);
        expect(owned->kind() == SCEV::Kind::ADD_REC);

        auto legacy_info = scev_pass_run_on_function(function);
        expect(legacy_info.succeeded());
        expect(analysis.get(fixture.phi) == owned);

        fixture.increment->set_operand(1u, module.create_constant_zero(Type::of<int32_t>()));
        expect(!analysis.is_current());
        expect(analysis.get(fixture.phi) == nullptr);
        expect(scev_get_for_value(fixture.phi) == nullptr);

        auto refreshed = analysis.analyze(function);
        expect(refreshed.succeeded());
        expect(analysis.is_current());
        auto *simplified = analysis.get(fixture.phi);
        expect(simplified != nullptr);
        expect(simplified->kind() == SCEV::Kind::CONSTANT);
    };

    "scev_rejects_malformed_loop_and_null_inputs"_test = [] {
        Module module;
        auto *function = module.create_kernel();
        auto *body = function->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        builder.loop();

        SCEVAnalysis analysis;
        auto malformed = analysis.analyze(function);
        expect(!malformed.succeeded());
        expect(malformed.analyzed_loop_count == 0u);
        expect(malformed.rejected_loop_count == 1u);

        auto *empty_function = module.create_kernel();
        auto empty = analysis.analyze(empty_function);
        expect(!empty.succeeded());
        expect(empty.invalid_function_count == 1u);
        expect(!analysis.is_current());
        expect(analysis.function() == nullptr);
        auto null_module = scev_pass_run_on_module(nullptr);
        expect(!null_module.succeeded());
        expect(null_module.invalid_function_count == 1u);
    };

    "scev_nested_loops_use_deterministic_owning_loop"_test = [] {
        Module module;
        auto *function = module.create_kernel();
        auto *entry = function->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *outer = builder.loop();
        auto *outer_prepare = outer->create_prepare_block();
        auto *outer_body = outer->create_body_block();
        auto *outer_update = outer->create_update_block();
        auto *outer_merge = outer->create_merge_block();
        auto *zero = module.create_constant_zero(Type::of<int32_t>());
        auto *one = module.create_constant_one(Type::of<int32_t>());
        int32_t bound_value = 4;
        auto *bound = module.create_constant(Type::of<int32_t>(), &bound_value);

        builder.set_insertion_point(outer_prepare);
        auto *outer_phi = builder.phi(Type::of<int32_t>(), {{zero, entry}});
        auto *outer_condition = builder.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {outer_phi, bound});
        builder.cond_br(outer_condition, outer_body, outer_merge);

        builder.set_insertion_point(outer_body);
        auto *inner = builder.loop();
        auto *inner_prepare = inner->create_prepare_block();
        auto *inner_body = inner->create_body_block();
        auto *inner_update = inner->create_update_block();
        auto *inner_merge = inner->create_merge_block();

        builder.set_insertion_point(inner_prepare);
        auto *inner_phi = builder.phi(Type::of<int32_t>(), {{zero, outer_body}});
        auto *inner_condition = builder.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {inner_phi, bound});
        builder.cond_br(inner_condition, inner_body, inner_merge);
        builder.set_insertion_point(inner_body);
        auto *mixed = builder.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
            {inner_phi, outer_phi});
        builder.br(inner_update);
        builder.set_insertion_point(inner_update);
        auto *inner_increment = builder.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {inner_phi, one});
        inner_phi->add_incoming(inner_increment, inner_update);
        builder.br(inner_prepare);
        builder.set_insertion_point(inner_merge);
        builder.br(outer_update);

        builder.set_insertion_point(outer_update);
        auto *outer_increment = builder.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {outer_phi, one});
        outer_phi->add_incoming(outer_increment, outer_update);
        builder.br(outer_prepare);
        builder.set_insertion_point(outer_merge);
        builder.return_void();

        SCEVAnalysis analysis;
        // Establish the normal storage order first, then deliberately move the
        // block containing the inner LoopInst before the entry block. Nested
        // SCEV ownership is a CFG property and must not depend on this
        // intrusive-list implementation detail.
        auto initial_info = analysis.analyze(function);
        expect(initial_info.succeeded());
        expect(initial_info.analyzed_loop_count == 2u);
        expect(analysis.get(outer_phi)->kind() == SCEV::Kind::ADD_REC);
        expect(analysis.get(inner_phi)->kind() == SCEV::Kind::ADD_REC);
        auto outer_body_owner = outer_body->remove_self();
        expect(outer_body_owner != nullptr);
        function->basic_blocks().push_front(std::move(outer_body_owner));
        expect(!analysis.is_current());
        for (auto iteration = 0u; iteration < 4u; ++iteration) {
            auto info = analysis.analyze(function);
            expect(info.succeeded());
            expect(info.analyzed_loop_count == 2u);
            auto *outer_scev = analysis.get(outer_phi);
            auto *inner_scev = analysis.get(inner_phi);
            auto *mixed_scev = analysis.get(mixed);
            expect(outer_scev != nullptr);
            expect(inner_scev != nullptr);
            expect(mixed_scev != nullptr);
            expect(outer_scev->kind() == SCEV::Kind::ADD_REC);
            expect(inner_scev->kind() == SCEV::Kind::ADD_REC);
            expect(mixed_scev->kind() == SCEV::Kind::ADD);
            expect(static_cast<const SCEVAddRec *>(outer_scev)->loop() == outer);
            expect(static_cast<const SCEVAddRec *>(inner_scev)->loop() == inner);
        }
        expect(xir_verify_module(&module).succeeded());
    };

    "scev_legacy_cache_is_cleared_with_function_lifetime"_test = [] {
        Instruction *expired = nullptr;
        {
            Module module;
            auto *function = module.create_kernel();
            auto fixture = build_loop(module, function);
            expired = fixture.phi;
            auto info = scev_pass_run_on_function(function);
            expect(info.succeeded());
            expect(scev_get_for_value(expired) != nullptr);
        }
        expect(scev_get_for_value(expired) == nullptr);
    };

    "scev_owned_handle_expires_with_function_lifetime"_test = [] {
        SCEVAnalysis analysis;
        Instruction *expired = nullptr;
        {
            Module module;
            auto *function = module.create_kernel();
            auto fixture = build_loop(module, function);
            expired = fixture.phi;
            auto info = analysis.analyze(function);
            expect(info.succeeded());
            expect(analysis.is_current());
            expect(analysis.get(expired) != nullptr);
        }
        expect(!analysis.is_current());
        expect(analysis.function() == nullptr);
        expect(analysis.get(expired) == nullptr);
    };

    "scev_rejects_loop_without_update_backedge"_test = [] {
        Module module;
        auto *function = module.create_kernel();
        auto *entry = function->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *loop = builder.loop();
        auto *prepare = loop->create_prepare_block();
        auto *body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *merge = loop->create_merge_block();
        auto *zero = module.create_constant_zero(Type::of<int32_t>());
        auto *one = module.create_constant_one(Type::of<int32_t>());
        builder.set_insertion_point(prepare);
        auto *phi = builder.phi(Type::of<int32_t>(), {{zero, entry}});
        builder.cond_br(module.create_constant_one(Type::of<bool>()), body, update);
        builder.set_insertion_point(body);
        builder.br(merge);
        builder.set_insertion_point(update);
        auto *increment = builder.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {phi, one});
        phi->add_incoming(increment, update);
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.return_void();

        SCEVAnalysis analysis;
        auto info = analysis.analyze(function);
        expect(!info.succeeded());
        expect(info.rejected_loop_count == 1u);
        expect(analysis.get(phi) == nullptr);
    };

    "scev_keeps_strict_float_recurrences_unknown"_test = [] {
        Module module;
        auto *function = module.create_kernel();
        auto *entry = function->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *loop = builder.loop();
        auto *prepare = loop->create_prepare_block();
        auto *body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *merge = loop->create_merge_block();
        float zero_value = 0.0f;
        float one_value = 1.0f;
        float bound_value = 4.0f;
        auto *zero = module.create_constant(Type::of<float>(), &zero_value);
        auto *one = module.create_constant(Type::of<float>(), &one_value);
        auto *bound = module.create_constant(Type::of<float>(), &bound_value);

        builder.set_insertion_point(prepare);
        auto *phi = builder.phi(Type::of<float>(), {{zero, entry}});
        auto *condition = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {phi, bound});
        builder.cond_br(condition, body, merge);
        builder.set_insertion_point(body);
        builder.br(update);
        builder.set_insertion_point(update);
        auto *increment = builder.call(
            Type::of<float>(), ArithmeticOp::BINARY_ADD, {phi, one});
        phi->add_incoming(increment, update);
        builder.br(prepare);
        builder.set_insertion_point(merge);
        builder.return_void();

        expect(xir_verify_module(&module).succeeded());
        SCEVAnalysis analysis;
        auto info = analysis.analyze(function);
        expect(info.succeeded());
        expect(info.analyzed_loop_count == 1u);
        auto *phi_scev = analysis.get(phi);
        auto *increment_scev = analysis.get(increment);
        expect(phi_scev != nullptr);
        expect(increment_scev != nullptr);
        expect(phi_scev->kind() == SCEV::Kind::UNKNOWN);
        expect(increment_scev->kind() == SCEV::Kind::UNKNOWN);
        expect(xir_verify_module(&module).succeeded());
    };

    "scev_plain_cfg_addrec_and_expression_nodes"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *u = kernel->create_value_argument(Type::of<uint32_t>());
        auto *u2 = kernel->create_value_argument(Type::of<uint32_t>());
        auto loop = make_plain_header_loop(
            m, kernel, Type::of<uint32_t>(), 0u, 1u,
            make_integer_constant(m, Type::of<uint32_t>(), 8u),
            ArithmeticOp::BINARY_LESS);
        XIRBuilder b;
        b.set_insertion_point(loop.increment);
        auto *scaled = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_MUL,
                              {loop.phi, make_integer_constant(m, Type::of<uint32_t>(), 3u)});
        auto *shl = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_LEFT,
                           {loop.phi, make_integer_constant(m, Type::of<uint32_t>(), 2u)});
        auto *plus_arg = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                                {loop.phi, u});
        auto *sub_args = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SUB,
                                {u, u2});
        auto *umin = b.call(Type::of<uint32_t>(), ArithmeticOp::MIN, {loop.phi, u2});
        auto *umax = b.call(Type::of<uint32_t>(), ArithmeticOp::MAX, {loop.phi, u2});
        auto *udiv = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_DIV,
                            {loop.phi, make_integer_constant(m, Type::of<uint32_t>(), 2u)});
        auto *shr = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT,
                           {loop.phi, make_integer_constant(m, Type::of<uint32_t>(), 2u)});
        auto *zext = b.static_cast_(Type::of<uint64_t>(), loop.phi);
        auto *trunc = b.static_cast_(Type::of<uint16_t>(), loop.phi);
        auto *zext_const = b.static_cast_(
            Type::of<uint64_t>(), make_integer_constant(m, Type::of<uint32_t>(), 0xFFFFFFFFu));
        auto *sext_const = b.static_cast_(
            Type::of<int64_t>(), make_integer_constant(m, Type::of<int32_t>(), 0xFFFFFFFFu));
        auto verification = xir_verify_module(&m);
        expect(verification.succeeded())
            << (verification.errors.empty() ? "unknown XIR verification error" :
                                              verification.errors.front().message.c_str());

        SCEVAnalysis analysis;
        auto info = analysis.analyze(kernel->definition());
        expect(info.succeeded());
        expect(info.analyzed_loop_count == 1u);
        expect(info.rejected_loop_count == 0u);
        auto *phi_scev = analysis.get(loop.phi);
        expect(phi_scev != nullptr);
        expect(phi_scev->kind() == SCEV::Kind::ADD_REC);
        if (phi_scev != nullptr && phi_scev->kind() == SCEV::Kind::ADD_REC) {
            auto *ar = static_cast<const SCEVAddRec *>(phi_scev);
            expect(ar->loop_header() == loop.header);
            expect(ar->loop() == nullptr);
            expect(ar->has_nuw());
            expect(!ar->has_nsw());
            expect(ar->no_wrap_flags() == SCEVNoWrapFlags::NUW);
            expect(ar->start() != nullptr && ar->start()->kind() == SCEV::Kind::CONSTANT);
            expect(ar->stride() != nullptr && ar->stride()->kind() == SCEV::Kind::CONSTANT);
        }
        auto *inc_scev = analysis.get(loop.increment);
        expect(inc_scev != nullptr && inc_scev->kind() == SCEV::Kind::ADD_REC);
        if (inc_scev != nullptr && inc_scev->kind() == SCEV::Kind::ADD_REC) {
            auto *inc_ar = static_cast<const SCEVAddRec *>(inc_scev);
            auto *inc_start = static_cast<const SCEVConstant *>(inc_ar->start());
            auto *inc_stride = static_cast<const SCEVConstant *>(inc_ar->stride());
            expect(inc_start->constant()->as<uint32_t>() == 1u);
            expect(inc_stride->constant()->as<uint32_t>() == 1u);
        }
        auto *scaled_scev = analysis.get(scaled);
        expect(scaled_scev != nullptr && scaled_scev->kind() == SCEV::Kind::ADD_REC);
        if (scaled_scev != nullptr && scaled_scev->kind() == SCEV::Kind::ADD_REC) {
            auto *ar = static_cast<const SCEVAddRec *>(scaled_scev);
            expect(static_cast<const SCEVConstant *>(ar->start())->constant()->as<uint32_t>() == 0u);
            expect(static_cast<const SCEVConstant *>(ar->stride())->constant()->as<uint32_t>() == 3u);
        }
        auto *shl_scev = analysis.get(shl);
        expect(shl_scev != nullptr && shl_scev->kind() == SCEV::Kind::ADD_REC);
        if (shl_scev != nullptr && shl_scev->kind() == SCEV::Kind::ADD_REC) {
            auto *ar = static_cast<const SCEVAddRec *>(shl_scev);
            expect(static_cast<const SCEVConstant *>(ar->stride())->constant()->as<uint32_t>() == 4u);
        }
        auto *plus_arg_scev = analysis.get(plus_arg);
        expect(plus_arg_scev != nullptr && plus_arg_scev->kind() == SCEV::Kind::ADD_REC);
        if (plus_arg_scev != nullptr && plus_arg_scev->kind() == SCEV::Kind::ADD_REC) {
            auto *ar = static_cast<const SCEVAddRec *>(plus_arg_scev);
            expect(ar->start() != nullptr && ar->start()->kind() == SCEV::Kind::UNKNOWN);
            expect(static_cast<const SCEVUnknown *>(ar->start())->value() == u);
        }
        auto *sub_args_scev = analysis.get(sub_args);
        expect(sub_args_scev != nullptr && sub_args_scev->kind() == SCEV::Kind::ADD);
        if (sub_args_scev != nullptr && sub_args_scev->kind() == SCEV::Kind::ADD) {
            auto ops = static_cast<const SCEVAddExpr *>(sub_args_scev)->operands();
            auto saw_mul = false;
            for (auto *op : ops) {
                if (op->kind() == SCEV::Kind::MUL) {
                    saw_mul = true;
                    auto mul_ops = static_cast<const SCEVMulExpr *>(op)->operands();
                    auto saw_neg_one = false;
                    auto saw_u2 = false;
                    for (auto *mul_op : mul_ops) {
                        if (mul_op->kind() == SCEV::Kind::CONSTANT) {
                            auto *c = static_cast<const SCEVConstant *>(mul_op)->constant();
                            if (c->type()->is_uint32() && c->as<uint32_t>() == 0xFFFFFFFFu) {
                                saw_neg_one = true;
                            }
                        }
                        if (mul_op->kind() == SCEV::Kind::UNKNOWN &&
                            static_cast<const SCEVUnknown *>(mul_op)->value() == u2) {
                            saw_u2 = true;
                        }
                    }
                    expect(saw_neg_one && saw_u2);
                }
            }
            expect(saw_mul);
        }
        auto *umin_scev = analysis.get(umin);
        expect(umin_scev != nullptr && umin_scev->kind() == SCEV::Kind::UMIN);
        auto *umax_scev = analysis.get(umax);
        expect(umax_scev != nullptr && umax_scev->kind() == SCEV::Kind::UMAX);
        auto *udiv_scev = analysis.get(udiv);
        expect(udiv_scev != nullptr && udiv_scev->kind() == SCEV::Kind::UDIV);
        if (udiv_scev != nullptr && udiv_scev->kind() == SCEV::Kind::UDIV) {
            auto *div = static_cast<const SCEVUDivExpr *>(udiv_scev);
            expect(div->lhs() != nullptr && div->lhs()->kind() == SCEV::Kind::ADD_REC);
            expect(div->rhs() != nullptr && div->rhs()->kind() == SCEV::Kind::CONSTANT);
        }
        auto *shr_scev = analysis.get(shr);
        expect(shr_scev != nullptr && shr_scev->kind() == SCEV::Kind::UDIV);
        auto *zext_scev = analysis.get(zext);
        expect(zext_scev != nullptr && zext_scev->kind() == SCEV::Kind::ZERO_EXTEND);
        expect(zext_scev->type() == Type::of<uint64_t>());
        if (zext_scev != nullptr && zext_scev->kind() == SCEV::Kind::ZERO_EXTEND) {
            auto *cast = static_cast<const SCEVCastExpr *>(zext_scev);
            expect(cast->operand() != nullptr && cast->operand()->kind() == SCEV::Kind::ADD_REC);
        }
        auto *trunc_scev = analysis.get(trunc);
        expect(trunc_scev != nullptr && trunc_scev->kind() == SCEV::Kind::TRUNCATE);
        expect(trunc_scev != nullptr && trunc_scev->type() == Type::of<uint16_t>());
        auto *zext_const_scev = analysis.get(zext_const);
        expect(zext_const_scev != nullptr && zext_const_scev->kind() == SCEV::Kind::CONSTANT);
        if (zext_const_scev != nullptr && zext_const_scev->kind() == SCEV::Kind::CONSTANT) {
            auto *c = static_cast<const SCEVConstant *>(zext_const_scev)->constant();
            expect(c->type() == Type::of<uint64_t>());
            expect(c->as<uint64_t>() == 0xFFFFFFFFull);
        }
        auto *sext_const_scev = analysis.get(sext_const);
        expect(sext_const_scev != nullptr && sext_const_scev->kind() == SCEV::Kind::CONSTANT);
        if (sext_const_scev != nullptr && sext_const_scev->kind() == SCEV::Kind::CONSTANT) {
            auto *c = static_cast<const SCEVConstant *>(sext_const_scev)->constant();
            expect(c->type() == Type::of<int64_t>());
            expect(c->as<int64_t>() == -1);
        }
        // get(const Value *) supports arguments as well.
        auto *arg_scev = analysis.get(u);
        expect(arg_scev != nullptr && arg_scev->kind() == SCEV::Kind::UNKNOWN);
        expect(static_cast<const SCEVUnknown *>(arg_scev)->value() == u);

        // Signed expression nodes.
        Module signed_module;
        auto *signed_kernel = signed_module.create_kernel();
        auto *s = signed_kernel->create_value_argument(Type::of<int32_t>());
        auto signed_loop = make_plain_header_loop(
            signed_module, signed_kernel, Type::of<int32_t>(), 0u, 1u,
            make_integer_constant(signed_module, Type::of<int32_t>(), 4u),
            ArithmeticOp::BINARY_LESS);
        XIRBuilder sb;
        sb.set_insertion_point(signed_loop.increment);
        auto *sext = sb.static_cast_(Type::of<int64_t>(), signed_loop.phi);
        auto *smin = sb.call(Type::of<int32_t>(), ArithmeticOp::MIN, {signed_loop.phi, s});
        auto *smax = sb.call(Type::of<int32_t>(), ArithmeticOp::MAX, {signed_loop.phi, s});
        auto *minus_one = sb.call(Type::of<int32_t>(), ArithmeticOp::BINARY_SUB,
                                  {signed_loop.phi, make_integer_constant(signed_module, Type::of<int32_t>(), 1u)});
        auto signed_verification = xir_verify_module(&signed_module);
        expect(signed_verification.succeeded())
            << (signed_verification.errors.empty() ? "unknown XIR verification error" :
                                                     signed_verification.errors.front().message.c_str());
        SCEVAnalysis signed_analysis;
        expect(signed_analysis.analyze(signed_kernel->definition()).succeeded());
        auto *sphi_scev = signed_analysis.get(signed_loop.phi);
        expect(sphi_scev != nullptr && sphi_scev->kind() == SCEV::Kind::ADD_REC);
        if (sphi_scev != nullptr && sphi_scev->kind() == SCEV::Kind::ADD_REC) {
            auto *ar = static_cast<const SCEVAddRec *>(sphi_scev);
            expect(ar->has_nsw());
            expect(!ar->has_nuw());
            expect(ar->no_wrap_flags() == SCEVNoWrapFlags::NSW);
        }
        auto *sext_scev = signed_analysis.get(sext);
        expect(sext_scev != nullptr && sext_scev->kind() == SCEV::Kind::SIGN_EXTEND);
        auto *smin_scev = signed_analysis.get(smin);
        expect(smin_scev != nullptr && smin_scev->kind() == SCEV::Kind::SMIN);
        auto *smax_scev = signed_analysis.get(smax);
        expect(smax_scev != nullptr && smax_scev->kind() == SCEV::Kind::SMAX);
        auto *minus_one_scev = signed_analysis.get(minus_one);
        expect(minus_one_scev != nullptr && minus_one_scev->kind() == SCEV::Kind::ADD_REC);
        if (minus_one_scev != nullptr && minus_one_scev->kind() == SCEV::Kind::ADD_REC) {
            auto *ar = static_cast<const SCEVAddRec *>(minus_one_scev);
            expect(ar->start() != nullptr && ar->start()->kind() == SCEV::Kind::CONSTANT);
            expect(static_cast<const SCEVConstant *>(ar->start())->constant()->as<int32_t>() == -1);
        }
    };

    "scev_plain_cfg_constant_trip_counts"_test = [] {
        auto check_header = [](const Type *type, uint64_t start, uint64_t bound,
                               uint64_t stride, ArithmeticOp op, bool iv_lhs,
                               bool continue_on_true, bool via_sub,
                               uint64_t expected_trip,
                               uint64_t expected_backedge) {
            Module m;
            auto *kernel = m.create_kernel();
            auto loop = make_plain_header_loop(
                m, kernel, type, start, stride, make_integer_constant(m, type, bound),
                op, iv_lhs, continue_on_true, via_sub);
            expect(xir_verify_module(&m).succeeded());
            SCEVAnalysis analysis;
            auto info = analysis.analyze(loop.kernel->definition());
            expect(info.succeeded());
            expect(info.analyzed_loop_count == 1u);
            auto trip = analysis.get_trip_count(loop.header);
            auto backedge = analysis.get_backedge_taken_count(loop.header);
            expect(trip.is_known) << "trip count must be known";
            expect(backedge.is_known) << "backedge count must be known";
            expect(trip.is_constant);
            expect(backedge.is_constant);
            expect(trip.constant_count == expected_trip);
            expect(backedge.constant_count == expected_backedge);
            expect(trip.symbolic_count == nullptr);
            expect(backedge.symbolic_count == nullptr);
            expect(trip.induction_phi == loop.phi);
            expect(backedge.induction_phi == loop.phi);
            expect(trip.exit_comparison == loop.comparison);
            expect(backedge.exit_comparison == loop.comparison);
        };
        auto check_latch = [](const Type *type, uint64_t start, uint64_t bound,
                              uint64_t stride, ArithmeticOp op, bool test_next,
                              bool continue_on_true, bool via_sub,
                              uint64_t expected_trip,
                              uint64_t expected_backedge) {
            Module m;
            auto *kernel = m.create_kernel();
            auto loop = make_plain_latch_loop(
                m, kernel, type, start, stride, make_integer_constant(m, type, bound),
                op, test_next, continue_on_true, via_sub);
            expect(xir_verify_module(&m).succeeded());
            SCEVAnalysis analysis;
            auto info = analysis.analyze(loop.kernel->definition());
            expect(info.succeeded());
            expect(info.analyzed_loop_count == 1u);
            auto trip = analysis.get_trip_count(loop.header);
            auto backedge = analysis.get_backedge_taken_count(loop.header);
            expect(trip.is_known) << "latch trip count must be known";
            expect(backedge.is_known) << "latch backedge count must be known";
            expect(trip.is_constant);
            expect(backedge.is_constant);
            expect(trip.constant_count == expected_trip);
            expect(backedge.constant_count == expected_backedge);
            expect(trip.induction_phi == loop.phi);
            expect(backedge.induction_phi == loop.phi);
            expect(trip.exit_comparison == loop.comparison);
        };
        const auto *u32 = Type::of<uint32_t>();
        const auto *i32 = Type::of<int32_t>();
        // Header-tested loops across predicates and steps.
        check_header(u32, 0, 4, 1, ArithmeticOp::BINARY_LESS, true, true, false, 4, 4);
        check_header(u32, 0, 4, 1, ArithmeticOp::BINARY_LESS_EQUAL, true, true, false, 5, 5);
        check_header(u32, 0, 5, 1, ArithmeticOp::BINARY_NOT_EQUAL, true, true, false, 5, 5);
        check_header(u32, 5, 0, 1, ArithmeticOp::BINARY_GREATER, true, true, true, 5, 5);
        check_header(u32, 5, 2, 1, ArithmeticOp::BINARY_GREATER_EQUAL, true, true, true, 4, 4);
        check_header(u32, 5, 0, 0xFFFFFFFFull, ArithmeticOp::BINARY_GREATER, true, true, false, 5, 5);
        check_header(u32, 0, 9, 2, ArithmeticOp::BINARY_LESS, true, true, false, 5, 5);
        check_header(u32, 10, 2, 2, ArithmeticOp::BINARY_GREATER_EQUAL, true, true, true, 5, 5);
        check_header(u32, 1, 7, 2, ArithmeticOp::BINARY_NOT_EQUAL, true, true, false, 3, 3);
        check_header(u32, 5, 4, 1, ArithmeticOp::BINARY_LESS, true, true, false, 0, 0);
        check_header(i32, 5, 4, 1, ArithmeticOp::BINARY_LESS, true, true, false, 0, 0);
        check_header(i32, 5, 0, 1, ArithmeticOp::BINARY_GREATER_EQUAL, true, true, true, 6, 6);
        check_header(i32, 0xFFFFFFFEull, 2, 1, ArithmeticOp::BINARY_LESS_EQUAL, true, true, false, 5, 5);
        check_header(u32, 2, 2, 1, ArithmeticOp::BINARY_EQUAL, true, true, false, 1, 1);
        check_header(u32, 2, 3, 1, ArithmeticOp::BINARY_EQUAL, true, true, false, 0, 0);
        // Induction on the RHS of the comparison.
        check_header(u32, 0, 4, 1, ArithmeticOp::BINARY_GREATER, false, true, false, 4, 4);
        // Loop continues on the false arm of the comparison.
        check_header(u32, 0, 4, 1, ArithmeticOp::BINARY_GREATER_EQUAL, true, false, false, 4, 4);
        // Latch-tested (rotated) loops.
        check_latch(u32, 0, 4, 1, ArithmeticOp::BINARY_LESS, true, true, false, 4, 3);
        check_latch(u32, 0, 4, 1, ArithmeticOp::BINARY_LESS, false, true, false, 5, 4);
        check_latch(u32, 0, 3, 1, ArithmeticOp::BINARY_LESS_EQUAL, true, true, false, 4, 3);
        check_latch(u32, 0, 4, 1, ArithmeticOp::BINARY_NOT_EQUAL, true, true, false, 4, 3);
        check_latch(i32, 4, 0, 1, ArithmeticOp::BINARY_GREATER_EQUAL, true, true, true, 5, 4);
        check_latch(u32, 0, 4, 1, ArithmeticOp::BINARY_GREATER_EQUAL, true, false, false, 4, 3);
        check_latch(u32, 5, 4, 1, ArithmeticOp::BINARY_LESS, true, true, false, 1, 0);
    };

    "scev_plain_cfg_symbolic_trip_counts"_test = [] {
        {
            Module m;
            auto *kernel = m.create_kernel();
            auto *n = kernel->create_value_argument(Type::of<uint32_t>());
            auto loop = make_plain_header_loop(
                m, kernel, Type::of<uint32_t>(), 0u, 1u, n, ArithmeticOp::BINARY_LESS);
            expect(xir_verify_module(&m).succeeded());
            SCEVAnalysis analysis;
            auto info = analysis.analyze(kernel->definition());
            expect(info.succeeded());
            expect(info.analyzed_loop_count == 1u);
            auto trip = analysis.get_trip_count(loop.header);
            auto backedge = analysis.get_backedge_taken_count(loop.header);
            expect(trip.is_known);
            expect(!trip.is_constant);
            expect(backedge.is_known);
            expect(!backedge.is_constant);
            expect(trip.symbolic_count != nullptr);
            expect(backedge.symbolic_count == trip.symbolic_count);
            expect(trip.symbolic_count->kind() == SCEV::Kind::UNKNOWN);
            if (trip.symbolic_count != nullptr && trip.symbolic_count->kind() == SCEV::Kind::UNKNOWN) {
                expect(static_cast<const SCEVUnknown *>(trip.symbolic_count)->value() == n);
            }
            auto *phi_scev = analysis.get(loop.phi);
            expect(phi_scev != nullptr && phi_scev->kind() == SCEV::Kind::ADD_REC);
            if (phi_scev != nullptr && phi_scev->kind() == SCEV::Kind::ADD_REC) {
                auto *ar = static_cast<const SCEVAddRec *>(phi_scev);
                expect(ar->loop_header() == loop.header);
                expect(ar->loop() == nullptr);
                expect(ar->has_nuw());
                expect(!ar->has_nsw());
                expect(ar->no_wrap_flags() == SCEVNoWrapFlags::NUW);
            }
            auto *n_scev = analysis.get(n);
            expect(n_scev != nullptr && n_scev->kind() == SCEV::Kind::UNKNOWN);
        }
        {
            Module m;
            auto *kernel = m.create_kernel();
            auto *n = kernel->create_value_argument(Type::of<int32_t>());
            auto loop = make_plain_header_loop(
                m, kernel, Type::of<int32_t>(), 0u, 1u, n, ArithmeticOp::BINARY_LESS);
            expect(xir_verify_module(&m).succeeded());
            SCEVAnalysis analysis;
            auto info = analysis.analyze(kernel->definition());
            expect(info.succeeded());
            auto trip = analysis.get_trip_count(loop.header);
            auto backedge = analysis.get_backedge_taken_count(loop.header);
            expect(trip.is_known && !trip.is_constant);
            expect(backedge.is_known && !backedge.is_constant);
            expect(trip.symbolic_count != nullptr);
            expect(trip.symbolic_count->kind() == SCEV::Kind::SMAX);
            if (trip.symbolic_count != nullptr && trip.symbolic_count->kind() == SCEV::Kind::SMAX) {
                auto operands = static_cast<const SCEVMinMaxExpr *>(trip.symbolic_count)->operands();
                expect(operands.size() == 2u);
                auto saw_zero = false;
                auto saw_n = false;
                for (auto *operand : operands) {
                    if (operand->kind() == SCEV::Kind::CONSTANT) {
                        auto *c = static_cast<const SCEVConstant *>(operand)->constant();
                        if (c->type()->is_int32() && c->as<int32_t>() == 0) {
                            saw_zero = true;
                        }
                    }
                    if (operand->kind() == SCEV::Kind::UNKNOWN &&
                        static_cast<const SCEVUnknown *>(operand)->value() == n) {
                        saw_n = true;
                    }
                }
                expect(saw_zero && saw_n);
            }
            auto *phi_scev = analysis.get(loop.phi);
            expect(phi_scev != nullptr && phi_scev->kind() == SCEV::Kind::ADD_REC);
            if (phi_scev != nullptr && phi_scev->kind() == SCEV::Kind::ADD_REC) {
                auto *ar = static_cast<const SCEVAddRec *>(phi_scev);
                expect(ar->has_nsw());
                expect(!ar->has_nuw());
                expect(ar->no_wrap_flags() == SCEVNoWrapFlags::NSW);
            }
        }
    };

    "scev_plain_cfg_peels_boolean_not"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *def = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *header = def->create_basic_block();
        auto *latch = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *zero = make_integer_constant(m, Type::of<uint32_t>(), 0u);
        auto *one = make_integer_constant(m, Type::of<uint32_t>(), 1u);
        auto *bound = make_integer_constant(m, Type::of<uint32_t>(), 4u);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(header);
        b.set_insertion_point(header);
        auto *phi = b.phi(Type::of<uint32_t>());
        auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {phi, bound});
        auto *not_cmp = b.call(Type::of<bool>(), ArithmeticOp::UNARY_BIT_NOT, {cmp});
        b.cond_br(not_cmp, exit, latch);
        b.set_insertion_point(latch);
        auto *next = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {phi, one});
        b.br(header);
        b.set_insertion_point(exit);
        b.return_void();
        phi->add_incoming(zero, entry);
        phi->add_incoming(next, latch);
        expect(xir_verify_module(&m).succeeded());
        SCEVAnalysis analysis;
        expect(analysis.analyze(kernel->definition()).succeeded());
        auto trip = analysis.get_trip_count(header);
        auto backedge = analysis.get_backedge_taken_count(header);
        expect(trip.is_known && trip.is_constant);
        expect(backedge.is_known && backedge.is_constant);
        expect(trip.constant_count == 4u);
        expect(backedge.constant_count == 4u);
        expect(trip.exit_comparison == cmp);
    };

    "scev_plain_cfg_rejects_wrap_around_trip_counts"_test = [] {
        auto check_unknown_header = [](const Type *type, uint64_t start,
                                       uint64_t bound, uint64_t stride,
                                       ArithmeticOp op, bool via_sub) {
            Module m;
            auto *kernel = m.create_kernel();
            auto loop = make_plain_header_loop(
                m, kernel, type, start, stride, make_integer_constant(m, type, bound),
                op, true, true, via_sub);
            expect(xir_verify_module(&m).succeeded());
            SCEVAnalysis analysis;
            expect(analysis.analyze(loop.kernel->definition()).succeeded());
            auto trip = analysis.get_trip_count(loop.header);
            auto backedge = analysis.get_backedge_taken_count(loop.header);
            expect(!trip.is_known);
            expect(!backedge.is_known);
            expect(!trip.is_constant);
            expect(!backedge.is_constant);
            expect(trip.induction_phi == loop.phi);
            expect(trip.exit_comparison == loop.comparison);
        };
        const auto *u32 = Type::of<uint32_t>();
        const auto *i32 = Type::of<int32_t>();
        // `u32 i = 0; i <= UINT_MAX; ++i` never terminates before wrapping.
        check_unknown_header(u32, 0, 0xFFFFFFFFu, 1, ArithmeticOp::BINARY_LESS_EQUAL, false);
        // `i32 i = 0; i <= INT_MAX; ++i` signed wrap.
        check_unknown_header(i32, 0, 0x7FFFFFFFu, 1, ArithmeticOp::BINARY_LESS_EQUAL, false);
        // `u32 i = 10; i >= 0; --i` unsigned predicate always true and underflows.
        check_unknown_header(u32, 10, 0, 1, ArithmeticOp::BINARY_GREATER_EQUAL, true);
        // `u32 i = 0; i != 5; i += 2` never hits 5 and wraps.
        check_unknown_header(u32, 0, 5, 2, ArithmeticOp::BINARY_NOT_EQUAL, false);
        // `u32 i = 0; i < 0xFFFFFFFEu; i += 4` wraps before exiting.
        check_unknown_header(u32, 0, 0xFFFFFFFEu, 4, ArithmeticOp::BINARY_LESS, false);
        check_unknown_header(u32, 0, 0xFFFFFFFFu, 2, ArithmeticOp::BINARY_LESS, false);
        // Latch-exit underflow/wrap rejection.
        {
            Module m;
            auto *kernel = m.create_kernel();
            auto loop = make_plain_latch_loop(
                m, kernel, u32, 0u, 1u,
                make_integer_constant(m, u32, 0xFFFFFFFFu),
                ArithmeticOp::BINARY_LESS_EQUAL, true, true, false);
            expect(xir_verify_module(&m).succeeded());
            SCEVAnalysis analysis;
            expect(analysis.analyze(loop.kernel->definition()).succeeded());
            auto trip = analysis.get_trip_count(loop.header);
            auto backedge = analysis.get_backedge_taken_count(loop.header);
            expect(!trip.is_known);
            expect(!backedge.is_known);
        }
    };

    "scev_ir_revision_invalidates_on_direct_field_mutations"_test = [] {
        const auto *i32 = Type::of<int32_t>();
        // 1. ArithmeticInst::set_op must invalidate SCEV.
        {
            Module m;
            auto *kernel = m.create_kernel();
            auto loop = make_plain_header_loop(
                m, kernel, i32, 0u, 1u,
                make_integer_constant(m, i32, 8u),
                ArithmeticOp::BINARY_LESS, true, true, false);
            expect(xir_verify_module(&m).succeeded());
            SCEVAnalysis analysis;
            expect(analysis.analyze(loop.kernel->definition()).succeeded());
            expect(analysis.is_current());
            auto rev_before = loop.kernel->definition()->ir_revision();
            loop.comparison->set_op(ArithmeticOp::BINARY_LESS_EQUAL);
            expect(loop.kernel->definition()->ir_revision() != rev_before);
            expect(!analysis.is_current());
        }
        // 2. Argument::remove_self must invalidate SCEV.
        {
            Module m;
            auto *kernel = m.create_kernel();
            auto *unused_arg = kernel->create_value_argument(i32);
            auto *body = kernel->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            b.return_void();
            expect(xir_verify_module(&m).succeeded());
            SCEVAnalysis analysis;
            expect(analysis.analyze(kernel->definition()).succeeded());
            expect(analysis.is_current());
            auto rev_before = kernel->definition()->ir_revision();
            static_cast<void>(unused_arg->remove_self());
            expect(kernel->definition()->ir_revision() != rev_before);
            expect(!analysis.is_current());
        }
        // 3. LoopInst::set_body_block / set_update_block must invalidate SCEV.
        {
            Module m;
            auto *kernel = m.create_kernel();
            auto *cond = kernel->create_value_argument(Type::of<bool>());
            auto *entry = kernel->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *loop = b.loop();
            auto *prep = loop->create_prepare_block();
            auto *body_bb = loop->create_body_block();
            auto *upd = loop->create_update_block();
            auto *merge = loop->create_merge_block();
            b.set_insertion_point(prep);
            b.cond_br(cond, body_bb, merge);
            b.set_insertion_point(body_bb);
            b.br(upd);
            b.set_insertion_point(upd);
            b.br(prep);
            b.set_insertion_point(merge);
            b.return_void();
            expect(xir_verify_module(&m).succeeded());
            SCEVAnalysis analysis;
            expect(analysis.analyze(kernel->definition()).succeeded());
            expect(analysis.is_current());
            auto rev_before = kernel->definition()->ir_revision();
            loop->set_body_block(upd);
            expect(kernel->definition()->ir_revision() != rev_before);
            expect(!analysis.is_current());
        }
    };

    return 0;
}
