// Test for Plan 13 Parts A and B: generalized loop_unswitch, loop_sink,
// loop_predication (break-guard folding, IRCE, guard widening), loop_idiom
// (popcount/CTZ/affine reduction), loop_versioning_licm, and loop_nest_opts
// (flatten/interchange/unroll-and-jam/distribute), plus fail-closed behavior
// on structured and coroutine control flow.
// This test covers:
// - loop_unswitch trivial preheader exit hoisting and exit PHI updates
// - loop_unswitch non-trivial clone with writes/symbolic trips and barrier
//   uniformity guards
// - loop_sink cold-path sinking, chain cascading, nested-loop refusal,
//   LOAD/DIV refusal, and pressure-triggered rematerialization
// - loop_predication break-guard folding to min(N, M)
// - loop_predication IRCE splitting with accumulators and all edge cases
// - loop_predication guard widening
// - loop_idiom POPCOUNT, CTZ, affine reduction collapse, side-effect refusal
// - loop_versioning_licm same-buffer versioning with guarded hoisted loads
//   and barrier divergence refusal
// - loop_nest_opts flatten, interchange, unroll-and-jam, distribute
// - fail-closed structured CFG and coroutine handling for all Part A and
//   Part B passes

#include "ut/ut.hpp"

#include <luisa/ast/type.h>
#include <luisa/core/logging.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/module.h>
#include <luisa/xir/metadata/location.h>
#include <luisa/xir/passes/const_fold.h>
#include <luisa/xir/passes/loop_idiom.h>
#include <luisa/xir/passes/loop_nest_opts.h>
#include <luisa/xir/passes/loop_versioning_licm.h>
#include <luisa/xir/passes/loop_predication.h>
#include <luisa/xir/passes/loop_sink.h>
#include <luisa/xir/passes/loop_unswitch.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/reg2mem.h>
#include <luisa/xir/passes/restructure_cfg.h>
#include <luisa/xir/verifier.h>

#include <cstdint>
#include <utility>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

void expect_module_valid(Module &module, const char *context) {
    auto result = xir_verify_module(&module);
    expect(result.succeeded())
        << (result.errors.empty() ?
                context :
                result.errors.front().message.c_str());
}

bool expect_module_restructures(Module &module, Function *function,
                                const char *context) {
    expect_module_valid(module, context);
    static_cast<void>(reg2mem_pass_run_on_function(function));
    expect_module_valid(module, context);
    auto restructured = restructure_cfg_pass_run_on_function(function);
    expect(restructured.succeeded())
        << restructured.unstructured_branch_count
        << " unstructured, " << restructured.irreducible_region_count
        << " irreducible, " << restructured.invalid_construct_count
        << " invalid, " << restructured.iteration_limit_count
        << " iteration-limit";
    return restructured.succeeded();
}

size_t count_conditional_branches(FunctionDefinition *definition) noexcept {
    size_t count = 0u;
    definition->traverse_instructions(
        [&](Instruction *inst) noexcept {
            if (inst->isa<ConditionalBranchInst>()) { count++; }
        });
    return count;
}

size_t count_arithmetic_op(FunctionDefinition *definition,
                           ArithmeticOp op) noexcept {
    size_t count = 0u;
    definition->traverse_instructions(
        [&](Instruction *inst) noexcept {
            if (inst->isa<ArithmeticInst>() &&
                static_cast<ArithmeticInst *>(inst)->op() == op) {
                count++;
            }
        });
    return count;
}

Constant *make_int_constant(Module &module, const Type *type,
                            int64_t value) {
    if (type == Type::of<int32_t>()) {
        auto v = static_cast<int32_t>(value);
        return module.create_constant(type, &v);
    }
    if (type == Type::of<uint32_t>()) {
        auto v = static_cast<uint32_t>(value);
        return module.create_constant(type, &v);
    }
    if (type == Type::of<int64_t>()) {
        auto v = static_cast<int64_t>(value);
        return module.create_constant(type, &v);
    }
    if (type == Type::of<uint64_t>()) {
        auto v = static_cast<uint64_t>(value);
        return module.create_constant(type, &v);
    }
    LUISA_ERROR("Unsupported test integer type.");
    return nullptr;
}

[[nodiscard]] bool has_report_key(const PassReport &report,
                                  luisa::string_view key,
                                  uint64_t expected) noexcept {
    for (auto &&entry : report.entries()) {
        if (entry.key == key) { return entry.value == expected; }
    }
    return false;
}

// Builds a plain function with a guard loop shape useful to detect unwanted
// mutation (loop_unswitch trivial/break fold target) plus a structured
// function and a coroutine function.
void populate_plain_guard_loop(Module &module, CallableFunction *fn,
                               BasicBlock *&preheader_out,
                               BasicBlock *&header_out,
                               BasicBlock *&guard_out,
                               BasicBlock *&body_out,
                               BasicBlock *&latch_out,
                               BasicBlock *&exit_out,
                               ConditionalBranchInst *&guard_branch_out) {
    auto *cond = fn->create_value_argument(Type::of<bool>());
    auto *input = fn->create_value_argument(Type::of<uint32_t>());
    auto *preheader = fn->create_body_block();
    auto *header = fn->create_basic_block();
    auto *guard = fn->create_basic_block();
    auto *body = fn->create_basic_block();
    auto *latch = fn->create_basic_block();
    auto *exit = fn->create_basic_block();
    preheader_out = preheader;
    guard_out = guard;
    body_out = body;
    latch_out = latch;
    exit_out = exit;
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    XIRBuilder b;
    b.set_insertion_point(preheader);
    b.br(header);
    b.set_insertion_point(header);
    auto *i = b.phi(Type::of<uint32_t>());
    auto *acc = b.phi(Type::of<uint32_t>());
    b.br(guard);
    b.set_insertion_point(guard);
    guard_branch_out = b.cond_br(cond, exit, body);
    b.set_insertion_point(body);
    auto *add = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                       {acc, input});
    b.br(latch);
    b.set_insertion_point(latch);
    auto *next_i = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                          {i, one});
    b.br(header);
    i->add_incoming(zero, preheader);
    i->add_incoming(next_i, latch);
    acc->add_incoming(zero, preheader);
    acc->add_incoming(add, latch);
    b.set_insertion_point(exit);
    b.return_(acc);
    header_out = header;
}

struct TrivialUnswitchFixture {
    CallableFunction *function{nullptr};
    ValueArgument *exit_cond{nullptr};
    ValueArgument *input{nullptr};
    BasicBlock *preheader{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *guard{nullptr};
    BasicBlock *body{nullptr};
    BasicBlock *latch{nullptr};
    BasicBlock *exit{nullptr};
    ConditionalBranchInst *guard_branch{nullptr};
    PhiInst *acc_phi{nullptr};
    ReturnInst *return_inst{nullptr};
    PhiInst *exit_phi{nullptr};
};

TrivialUnswitchFixture make_trivial_unswitch_fixture(
    Module &module, bool use_exit_phi) {
    TrivialUnswitchFixture fx;
    fx.function = module.create_callable(Type::of<uint32_t>());
    fx.exit_cond = fx.function->create_value_argument(Type::of<bool>());
    fx.input = fx.function->create_value_argument(Type::of<uint32_t>());
    auto *preheader = fx.function->create_body_block();
    auto *header = fx.function->create_basic_block();
    auto *guard = fx.function->create_basic_block();
    auto *body = fx.function->create_basic_block();
    auto *latch = fx.function->create_basic_block();
    auto *exit = fx.function->create_basic_block();
    fx.preheader = preheader;
    fx.header = header;
    fx.guard = guard;
    fx.body = body;
    fx.latch = latch;
    fx.exit = exit;
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    XIRBuilder b;
    b.set_insertion_point(preheader);
    b.br(header);
    b.set_insertion_point(header);
    auto *index = b.phi(Type::of<uint32_t>());
    auto *acc = b.phi(Type::of<uint32_t>());
    fx.acc_phi = acc;
    b.br(guard);
    b.set_insertion_point(guard);
    fx.guard_branch = b.cond_br(fx.exit_cond, exit, body);
    b.set_insertion_point(body);
    auto *add = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                       {acc, fx.input});
    b.br(latch);
    b.set_insertion_point(latch);
    auto *next_index = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                              {index, one});
    b.br(header);
    index->add_incoming(zero, preheader);
    index->add_incoming(next_index, latch);
    acc->add_incoming(zero, preheader);
    acc->add_incoming(add, latch);
    b.set_insertion_point(exit);
    if (use_exit_phi) {
        fx.exit_phi = b.phi(Type::of<uint32_t>(), {{acc, guard}});
        fx.return_inst = b.return_(fx.exit_phi);
    } else {
        fx.return_inst = b.return_(acc);
    }
    return fx;
}

struct NonTrivialUnswitchFixture {
    CallableFunction *function{nullptr};
    BasicBlock *preheader{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *body{nullptr};
    BasicBlock *true_block{nullptr};
    BasicBlock *false_block{nullptr};
    BasicBlock *latch{nullptr};
    BasicBlock *exit{nullptr};
    ConditionalBranchInst *candidate{nullptr};
    Value *selector{nullptr};
};

NonTrivialUnswitchFixture make_non_trivial_unswitch_fixture(
    Module &module, bool write_in_loop, bool dynamic_trip,
    bool uniform_selector) {
    NonTrivialUnswitchFixture fx;
    fx.function = module.create_callable(Type::of<uint32_t>());
    auto *input = fx.function->create_value_argument(Type::of<uint32_t>());
    auto *preheader = fx.function->create_body_block();
    auto *header = fx.function->create_basic_block();
    auto *body = fx.function->create_basic_block();
    auto *true_block = fx.function->create_basic_block();
    auto *false_block = fx.function->create_basic_block();
    auto *latch = fx.function->create_basic_block();
    auto *exit = fx.function->create_basic_block();
    fx.preheader = preheader;
    fx.header = header;
    fx.body = body;
    fx.true_block = true_block;
    fx.false_block = false_block;
    fx.latch = latch;
    fx.exit = exit;
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    auto *two = make_int_constant(module, Type::of<uint32_t>(), 2);
    auto *four = make_int_constant(module, Type::of<uint32_t>(), 4);
    auto *bound = dynamic_trip ?
                      static_cast<Value *>(input) :
                      static_cast<Value *>(four);
    XIRBuilder b;
    b.set_insertion_point(preheader);
    AllocaInst *local = nullptr;
    if (write_in_loop) {
        local = b.alloca_local(Type::of<uint32_t>());
    }
    if (uniform_selector) {
        auto *kernel_id = module.create_kernel_id();
        fx.selector = b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                             {kernel_id, zero});
    } else {
        fx.selector = fx.function->create_value_argument(Type::of<bool>());
    }
    b.br(header);
    b.set_insertion_point(header);
    auto *index = b.phi(Type::of<uint32_t>());
    auto *acc = b.phi(Type::of<uint32_t>());
    auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                       {index, bound});
    b.cond_br(cmp, body, exit);
    b.set_insertion_point(body);
    fx.candidate = b.cond_br(fx.selector, true_block, false_block);
    b.set_insertion_point(true_block);
    auto *true_value = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                              {acc, input});
    if (local != nullptr) {
        b.store(local, true_value);
    }
    b.br(latch);
    b.set_insertion_point(false_block);
    auto *false_value = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                               {acc, two});
    b.br(latch);
    b.set_insertion_point(latch);
    auto *next_acc = b.phi(Type::of<uint32_t>(),
                           {{true_value, true_block},
                            {false_value, false_block}});
    auto *next_index = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                              {index, one});
    b.br(header);
    index->add_incoming(zero, preheader);
    index->add_incoming(next_index, latch);
    acc->add_incoming(zero, preheader);
    acc->add_incoming(next_acc, latch);
    b.set_insertion_point(exit);
    b.return_(acc);
    return fx;
}

struct BarrierUnswitchFixture {
    CallableFunction *function{nullptr};
    BasicBlock *preheader{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *body{nullptr};
    BasicBlock *true_block{nullptr};
    BasicBlock *false_block{nullptr};
    BasicBlock *latch{nullptr};
    BasicBlock *exit{nullptr};
    ConditionalBranchInst *candidate{nullptr};
    Value *selector{nullptr};
};

BarrierUnswitchFixture make_barrier_unswitch_fixture(
    Module &module, bool divergent_condition, bool use_warp_op) {
    BarrierUnswitchFixture fx;
    fx.function = module.create_callable(Type::of<uint32_t>());
    auto *input = fx.function->create_value_argument(Type::of<uint32_t>());
    auto *preheader = fx.function->create_body_block();
    auto *header = fx.function->create_basic_block();
    auto *body = fx.function->create_basic_block();
    auto *true_block = fx.function->create_basic_block();
    auto *false_block = fx.function->create_basic_block();
    auto *latch = fx.function->create_basic_block();
    auto *exit = fx.function->create_basic_block();
    fx.preheader = preheader;
    fx.header = header;
    fx.body = body;
    fx.true_block = true_block;
    fx.false_block = false_block;
    fx.latch = latch;
    fx.exit = exit;
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    auto *two = make_int_constant(module, Type::of<uint32_t>(), 2);
    auto *four = make_int_constant(module, Type::of<uint32_t>(), 4);
    XIRBuilder b;
    b.set_insertion_point(preheader);
    if (divergent_condition) {
        auto *lane_id = module.create_warp_lane_id();
        fx.selector = b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                             {lane_id, zero});
    } else {
        auto *kernel_id = module.create_kernel_id();
        fx.selector = b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                             {kernel_id, zero});
    }
    b.br(header);
    b.set_insertion_point(header);
    auto *index = b.phi(Type::of<uint32_t>());
    auto *acc = b.phi(Type::of<uint32_t>());
    auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                       {index, four});
    b.cond_br(cmp, body, exit);
    b.set_insertion_point(body);
    fx.candidate = b.cond_br(fx.selector, true_block, false_block);
    b.set_insertion_point(true_block);
    if (use_warp_op) {
        static_cast<void>(b.call(Type::of<uint32_t>(),
                                 ThreadGroupOp::WARP_ACTIVE_SUM, {input}));
    } else {
        static_cast<void>(b.synchronize_block());
    }
    auto *true_value = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                              {acc, input});
    b.br(latch);
    b.set_insertion_point(false_block);
    auto *false_value = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                               {acc, two});
    b.br(latch);
    b.set_insertion_point(latch);
    auto *next_acc = b.phi(Type::of<uint32_t>(),
                           {{true_value, true_block},
                            {false_value, false_block}});
    auto *next_index = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                              {index, one});
    b.br(header);
    index->add_incoming(zero, preheader);
    index->add_incoming(next_index, latch);
    acc->add_incoming(zero, preheader);
    acc->add_incoming(next_acc, latch);
    b.set_insertion_point(exit);
    b.return_(acc);
    return fx;
}

struct LoopSinkColdFixture {
    CallableFunction *function{nullptr};
    BasicBlock *preheader{nullptr};
    BasicBlock *cold{nullptr};
    Instruction *a{nullptr};
    Instruction *b{nullptr};
};

LoopSinkColdFixture make_loop_sink_cold_fixture(Module &module,
                                                bool chain) {
    LoopSinkColdFixture fx;
    fx.function = module.create_callable(nullptr);
    auto *input = fx.function->create_value_argument(Type::of<uint32_t>());
    auto *preheader = fx.function->create_body_block();
    auto *header = fx.function->create_basic_block();
    auto *body = fx.function->create_basic_block();
    auto *cold = fx.function->create_basic_block();
    auto *hot = fx.function->create_basic_block();
    auto *merge = fx.function->create_basic_block();
    auto *exit = fx.function->create_basic_block();
    fx.preheader = preheader;
    fx.cold = cold;
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    auto *two = make_int_constant(module, Type::of<uint32_t>(), 2);
    auto *four = make_int_constant(module, Type::of<uint32_t>(), 4);
    XIRBuilder b;
    b.set_insertion_point(preheader);
    auto *a = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                     {input, one});
    fx.a = a;
    Instruction *b_val = a;
    if (chain) {
        b_val = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                       {a, one});
    }
    fx.b = b_val;
    b.br(header);
    b.set_insertion_point(header);
    auto *i = b.phi(Type::of<uint32_t>());
    auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {i, four});
    b.cond_br(cmp, body, exit);
    b.set_insertion_point(body);
    auto *cold_cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                             {i, two});
    b.cond_br(cold_cond, cold, hot);
    b.set_insertion_point(cold);
    Value *cold_use = nullptr;
    if (chain) {
        cold_use = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                          {b_val, i});
    } else {
        cold_use = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                          {a, i});
    }
    static_cast<void>(cold_use);
    b.br(merge);
    b.set_insertion_point(hot);
    static_cast<void>(b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                             {i, one}));
    b.br(merge);
    b.set_insertion_point(merge);
    auto *next_i = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                          {i, one});
    b.br(header);
    i->add_incoming(zero, preheader);
    i->add_incoming(next_i, merge);
    b.set_insertion_point(exit);
    b.return_void();
    return fx;
}

struct LoopSinkPressureFixture {
    CallableFunction *function{nullptr};
    BasicBlock *preheader{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *body{nullptr};
    Instruction *candidate{nullptr};
};

LoopSinkPressureFixture make_loop_sink_pressure_fixture(Module &module) {
    LoopSinkPressureFixture fx;
    fx.function = module.create_callable(nullptr);
    auto *input = fx.function->create_value_argument(Type::of<uint32_t>());
    auto *preheader = fx.function->create_body_block();
    auto *header = fx.function->create_basic_block();
    auto *body = fx.function->create_basic_block();
    auto *exit = fx.function->create_basic_block();
    fx.preheader = preheader;
    fx.header = header;
    fx.body = body;
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    auto *four = make_int_constant(module, Type::of<uint32_t>(), 4);
    XIRBuilder b;
    b.set_insertion_point(preheader);
    auto *candidate = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                             {input, one});
    fx.candidate = candidate;
    b.br(header);
    b.set_insertion_point(header);
    auto *i = b.phi(Type::of<uint32_t>());
    auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {i, four});
    b.cond_br(cmp, body, exit);
    b.set_insertion_point(body);
    auto *sum = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                       {input, i});
    auto *use = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                       {sum, candidate});
    static_cast<void>(use);
    auto *next_i = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                          {i, one});
    b.br(header);
    i->add_incoming(zero, preheader);
    i->add_incoming(next_i, body);
    b.set_insertion_point(exit);
    b.return_void();
    return fx;
}

struct LoopSinkPressureOptionsFixture {
    CallableFunction *function{nullptr};
    BasicBlock *preheader{nullptr};
    BasicBlock *body{nullptr};
    Instruction *candidate{nullptr};
};

LoopSinkPressureOptionsFixture make_loop_sink_pressure_options_fixture(
    Module &module, bool multi_use, bool const_offset) {
    LoopSinkPressureOptionsFixture fx;
    fx.function = module.create_callable(nullptr);
    auto *input = fx.function->create_value_argument(Type::of<uint32_t>());
    auto *extra = fx.function->create_value_argument(Type::of<uint32_t>());
    auto *preheader = fx.function->create_body_block();
    auto *header = fx.function->create_basic_block();
    auto *body = fx.function->create_basic_block();
    auto *exit = fx.function->create_basic_block();
    fx.preheader = preheader;
    fx.body = body;
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    auto *four = make_int_constant(module, Type::of<uint32_t>(), 4);
    XIRBuilder b;
    b.set_insertion_point(preheader);
    Instruction *candidate = nullptr;
    if (const_offset) {
        candidate = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                           {input, one});
    } else {
        candidate = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                           {input, extra});
    }
    fx.candidate = candidate;
    b.br(header);
    b.set_insertion_point(header);
    auto *i = b.phi(Type::of<uint32_t>());
    auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {i, four});
    b.cond_br(cmp, body, exit);
    b.set_insertion_point(body);
    auto *sum = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                       {input, i});
    auto *drain = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                         {extra, i});
    static_cast<void>(b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                             {sum, candidate}));
    if (multi_use) {
        static_cast<void>(b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                                 {drain, candidate}));
    }
    static_cast<void>(drain);
    auto *next_i = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                          {i, one});
    b.br(header);
    i->add_incoming(zero, preheader);
    i->add_incoming(next_i, body);
    b.set_insertion_point(exit);
    b.return_void();
    return fx;
}

struct LoopSinkNestedFixture {
    CallableFunction *function{nullptr};
    BasicBlock *preheader{nullptr};
    Instruction *candidate{nullptr};
};

LoopSinkNestedFixture make_loop_sink_nested_fixture(Module &module) {
    LoopSinkNestedFixture fx;
    fx.function = module.create_callable(nullptr);
    auto *input = fx.function->create_value_argument(Type::of<uint32_t>());
    auto *preheader = fx.function->create_body_block();
    auto *outer_header = fx.function->create_basic_block();
    auto *outer_body = fx.function->create_basic_block();
    auto *inner_header = fx.function->create_basic_block();
    auto *inner_body = fx.function->create_basic_block();
    auto *inner_exit = fx.function->create_basic_block();
    auto *exit = fx.function->create_basic_block();
    fx.preheader = preheader;
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    auto *two = make_int_constant(module, Type::of<uint32_t>(), 2);
    XIRBuilder b;
    b.set_insertion_point(preheader);
    auto *candidate = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                             {input, one});
    fx.candidate = candidate;
    b.br(outer_header);
    b.set_insertion_point(outer_header);
    auto *oi = b.phi(Type::of<uint32_t>());
    auto *ocmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                        {oi, two});
    b.cond_br(ocmp, outer_body, exit);
    b.set_insertion_point(outer_body);
    b.br(inner_header);
    b.set_insertion_point(inner_header);
    auto *ii = b.phi(Type::of<uint32_t>());
    auto *icmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                        {ii, two});
    b.cond_br(icmp, inner_body, inner_exit);
    b.set_insertion_point(inner_body);
    auto *use = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                       {candidate, ii});
    static_cast<void>(use);
    auto *next_ii = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                           {ii, one});
    b.br(inner_header);
    b.set_insertion_point(inner_exit);
    auto *next_oi = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                           {oi, one});
    b.br(outer_header);
    b.set_insertion_point(exit);
    b.return_void();
    oi->add_incoming(zero, preheader);
    oi->add_incoming(next_oi, inner_exit);
    ii->add_incoming(zero, outer_body);
    ii->add_incoming(next_ii, inner_body);
    return fx;
}

struct LoopSinkUnsafeOpsFixture {
    CallableFunction *function{nullptr};
    BasicBlock *preheader{nullptr};
    BasicBlock *cold{nullptr};
    Instruction *load_inst{nullptr};
    Instruction *div_inst{nullptr};
};

LoopSinkUnsafeOpsFixture make_loop_sink_unsafe_ops_fixture(Module &module) {
    LoopSinkUnsafeOpsFixture fx;
    fx.function = module.create_callable(nullptr);
    auto *input = fx.function->create_value_argument(Type::of<uint32_t>());
    auto *divisor = fx.function->create_value_argument(Type::of<uint32_t>());
    auto *preheader = fx.function->create_body_block();
    auto *header = fx.function->create_basic_block();
    auto *body = fx.function->create_basic_block();
    auto *cold = fx.function->create_basic_block();
    auto *hot = fx.function->create_basic_block();
    auto *merge = fx.function->create_basic_block();
    auto *exit = fx.function->create_basic_block();
    fx.preheader = preheader;
    fx.cold = cold;
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    auto *two = make_int_constant(module, Type::of<uint32_t>(), 2);
    auto *four = make_int_constant(module, Type::of<uint32_t>(), 4);
    XIRBuilder b;
    b.set_insertion_point(preheader);
    auto *local = b.alloca_local(Type::of<uint32_t>());
    auto *load = b.load(Type::of<uint32_t>(), local);
    auto *div = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_DIV,
                       {input, divisor});
    fx.load_inst = load;
    fx.div_inst = div;
    b.br(header);
    b.set_insertion_point(header);
    auto *i = b.phi(Type::of<uint32_t>());
    auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {i, four});
    b.cond_br(cmp, body, exit);
    b.set_insertion_point(body);
    auto *cold_cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                             {i, two});
    b.cond_br(cold_cond, cold, hot);
    b.set_insertion_point(cold);
    auto *sum = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                       {load, div});
    auto *use = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                       {sum, i});
    static_cast<void>(use);
    b.br(merge);
    b.set_insertion_point(hot);
    b.br(merge);
    b.set_insertion_point(merge);
    auto *next_i = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                          {i, one});
    b.br(header);
    i->add_incoming(zero, preheader);
    i->add_incoming(next_i, merge);
    b.set_insertion_point(exit);
    b.return_void();
    return fx;
}

struct BreakGuardFixture {
    CallableFunction *function{nullptr};
    BasicBlock *preheader{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *body{nullptr};
    BasicBlock *cont{nullptr};
    BasicBlock *latch{nullptr};
    BasicBlock *exit{nullptr};
    ConditionalBranchInst *guard_branch{nullptr};
    ArithmeticInst *header_comparison{nullptr};
};

BreakGuardFixture make_break_guard_fixture(Module &module,
                                           bool constant_limit) {
    BreakGuardFixture fx;
    fx.function = module.create_callable(Type::of<uint32_t>());
    auto *input = fx.function->create_value_argument(Type::of<uint32_t>());
    auto *bound = fx.function->create_value_argument(Type::of<uint32_t>());
    auto *limit = constant_limit ?
                      static_cast<Value *>(make_int_constant(
                          module, Type::of<uint32_t>(), 2)) :
                      static_cast<Value *>(
                          fx.function->create_value_argument(Type::of<uint32_t>()));
    auto *preheader = fx.function->create_body_block();
    auto *header = fx.function->create_basic_block();
    auto *body = fx.function->create_basic_block();
    auto *cont = fx.function->create_basic_block();
    auto *latch = fx.function->create_basic_block();
    auto *exit = fx.function->create_basic_block();
    fx.preheader = preheader;
    fx.header = header;
    fx.body = body;
    fx.cont = cont;
    fx.latch = latch;
    fx.exit = exit;
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    XIRBuilder b;
    b.set_insertion_point(preheader);
    b.br(header);
    b.set_insertion_point(header);
    auto *i = b.phi(Type::of<uint32_t>());
    auto *acc = b.phi(Type::of<uint32_t>());
    auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                       {i, bound});
    fx.header_comparison = cmp;
    b.cond_br(cmp, body, exit);
    b.set_insertion_point(body);
    auto *gcmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL,
                        {i, limit});
    fx.guard_branch = b.cond_br(gcmp, exit, cont);
    b.set_insertion_point(cont);
    auto *add = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                       {acc, input});
    b.br(latch);
    b.set_insertion_point(latch);
    auto *next_i = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                          {i, one});
    b.br(header);
    i->add_incoming(zero, preheader);
    i->add_incoming(next_i, latch);
    acc->add_incoming(zero, preheader);
    acc->add_incoming(add, latch);
    b.set_insertion_point(exit);
    b.return_(acc);
    return fx;
}

struct IrceFixture {
    CallableFunction *function{nullptr};
    BasicBlock *preheader{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *body{nullptr};
    BasicBlock *then_arm{nullptr};
    BasicBlock *else_arm{nullptr};
    BasicBlock *merge{nullptr};
    BasicBlock *exit{nullptr};
    ConditionalBranchInst *body_guard{nullptr};
    ArithmeticInst *header_comparison{nullptr};
    ReturnInst *return_inst{nullptr};
};

IrceFixture make_irce_fixture(Module &module, const Type *int_type,
                              bool constant_bound, int64_t bound_value,
                              bool constant_hi, int64_t hi_value) {
    IrceFixture fx;
    fx.function = module.create_callable(int_type);
    auto *a = fx.function->create_value_argument(int_type);
    auto *b_val = fx.function->create_value_argument(int_type);
    Value *bound = constant_bound ?
                       static_cast<Value *>(make_int_constant(
                           module, int_type, bound_value)) :
                       static_cast<Value *>(
                           fx.function->create_value_argument(int_type));
    Value *hi = constant_hi ?
                    static_cast<Value *>(make_int_constant(
                        module, int_type, hi_value)) :
                    static_cast<Value *>(
                        fx.function->create_value_argument(int_type));
    auto *zero = module.create_constant_zero(int_type);
    auto *one = module.create_constant_one(int_type);
    auto *preheader = fx.function->create_body_block();
    auto *header = fx.function->create_basic_block();
    auto *body = fx.function->create_basic_block();
    auto *then_arm = fx.function->create_basic_block();
    auto *else_arm = fx.function->create_basic_block();
    auto *merge = fx.function->create_basic_block();
    auto *exit = fx.function->create_basic_block();
    fx.preheader = preheader;
    fx.header = header;
    fx.body = body;
    fx.then_arm = then_arm;
    fx.else_arm = else_arm;
    fx.merge = merge;
    fx.exit = exit;
    XIRBuilder b;
    b.set_insertion_point(preheader);
    b.br(header);
    b.set_insertion_point(header);
    auto *i = b.phi(int_type);
    auto *acc = b.phi(int_type);
    auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {i, bound});
    fx.header_comparison = cmp;
    b.cond_br(cmp, body, exit);
    b.set_insertion_point(body);
    auto *gcmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {i, hi});
    fx.body_guard = b.cond_br(gcmp, then_arm, else_arm);
    b.set_insertion_point(then_arm);
    auto *then_val = b.call(int_type, ArithmeticOp::BINARY_ADD, {acc, a});
    b.br(merge);
    b.set_insertion_point(else_arm);
    auto *else_val = b.call(int_type, ArithmeticOp::BINARY_ADD, {acc, b_val});
    b.br(merge);
    b.set_insertion_point(merge);
    auto *next_acc = b.phi(int_type,
                           {{then_val, then_arm}, {else_val, else_arm}});
    auto *next_i = b.call(int_type, ArithmeticOp::BINARY_ADD, {i, one});
    b.br(header);
    i->add_incoming(zero, preheader);
    i->add_incoming(next_i, merge);
    acc->add_incoming(zero, preheader);
    acc->add_incoming(next_acc, merge);
    b.set_insertion_point(exit);
    fx.return_inst = b.return_(acc);
    return fx;
}

struct GuardWideningFixture {
    CallableFunction *function{nullptr};
    BasicBlock *preheader{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *body{nullptr};
    BasicBlock *next{nullptr};
    BasicBlock *cont{nullptr};
    BasicBlock *fail{nullptr};
    BasicBlock *latch{nullptr};
    BasicBlock *exit{nullptr};
    ConditionalBranchInst *first_guard{nullptr};
    ConditionalBranchInst *second_guard{nullptr};
};

GuardWideningFixture make_guard_widening_fixture(Module &module) {
    GuardWideningFixture fx;
    fx.function = module.create_callable(nullptr);
    auto *preheader = fx.function->create_body_block();
    auto *header = fx.function->create_basic_block();
    auto *body = fx.function->create_basic_block();
    auto *next = fx.function->create_basic_block();
    auto *cont = fx.function->create_basic_block();
    auto *fail = fx.function->create_basic_block();
    auto *latch = fx.function->create_basic_block();
    auto *exit = fx.function->create_basic_block();
    fx.preheader = preheader;
    fx.header = header;
    fx.body = body;
    fx.next = next;
    fx.cont = cont;
    fx.fail = fail;
    fx.latch = latch;
    fx.exit = exit;
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    auto *sixteen = make_int_constant(module, Type::of<uint32_t>(), 16);
    auto *bound = make_int_constant(module, Type::of<uint32_t>(), 32);
    XIRBuilder b;
    b.set_insertion_point(preheader);
    b.br(header);
    b.set_insertion_point(header);
    auto *i = b.phi(Type::of<uint32_t>());
    auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                       {i, bound});
    b.cond_br(cmp, body, exit);
    b.set_insertion_point(body);
    auto *g1 = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                      {i, sixteen});
    fx.first_guard = b.cond_br(g1, next, fail);
    b.set_insertion_point(next);
    auto *add = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                       {i, one});
    auto *g2 = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                      {add, sixteen});
    fx.second_guard = b.cond_br(g2, cont, fail);
    b.set_insertion_point(cont);
    static_cast<void>(b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                             {i, one}));
    b.br(latch);
    b.set_insertion_point(fail);
    static_cast<void>(b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                             {i, zero}));
    b.br(latch);
    b.set_insertion_point(latch);
    auto *next_i = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                          {i, one});
    b.br(header);
    i->add_incoming(zero, preheader);
    i->add_incoming(next_i, latch);
    b.set_insertion_point(exit);
    b.return_void();
    return fx;
}

void reg_loop_unswitch_advanced() {

    "loop_unswitch_trivial_preheader_exit_hoist"_test = [] {
        for (auto use_exit_phi : {false, true}) {
            Module module;
            auto fx = make_trivial_unswitch_fixture(module, use_exit_phi);
            expect_module_valid(module, "trivial unswitch fixture");
            auto info = loop_unswitch_pass_run_on_function(fx.function);
            expect(info.succeeded());
            expect(info.changed());
            expect(info.trivial_unswitched_loop_count == 1u);
            expect(info.unswitched_loop_count == 0u);
            expect(info.cloned_block_count == 0u);
            expect(info.cloned_instruction_count == 0u);
            expect(fx.preheader->terminator()->isa<ConditionalBranchInst>());
            auto *hoisted = static_cast<ConditionalBranchInst *>(
                fx.preheader->terminator());
            expect(hoisted->condition() == fx.exit_cond);
            expect(hoisted->true_block() == fx.exit);
            expect(hoisted->false_block() == fx.header);
            expect(fx.guard->terminator()->isa<BranchInst>());
            expect(static_cast<BranchInst *>(fx.guard->terminator())
                       ->target_block() == fx.body);
            if (use_exit_phi) {
                expect(fx.exit_phi->incoming_count() == 1u);
                auto incoming = fx.exit_phi->incoming(0u);
                expect(incoming.block == fx.preheader);
                expect(incoming.value != nullptr &&
                       incoming.value->isa<Constant>());
                expect(incoming.value != nullptr &&
                       incoming.value->isa<Constant>() &&
                       static_cast<Constant *>(incoming.value)->as<uint32_t>() == 0u);
            } else {
                expect(fx.return_inst->return_value() != nullptr &&
                       fx.return_inst->return_value()->isa<Constant>());
                expect(fx.return_inst->return_value() != nullptr &&
                       fx.return_inst->return_value()->isa<Constant>() &&
                       static_cast<Constant *>(
                           fx.return_inst->return_value())
                               ->as<uint32_t>() == 0u);
            }
            expect_module_valid(module, "trivial unswitch result");
            auto second = loop_unswitch_pass_run_on_function(fx.function);
            expect(!second.changed());
              expect_module_restructures(module, fx.function,
                                         "trivial unswitch restructure");
          }
      };

      "loop_unswitch_trivial_both_branches_have_location_md"_test = [] {
          Module module;
          auto fx = make_trivial_unswitch_fixture(module, false);
          auto *old_term = fx.preheader->terminator();
          expect(old_term != nullptr && old_term->isa<BranchInst>());
          old_term->metadata_list().push_front(
              luisa::make_managed<LocationMD>(
                  luisa::filesystem::path{"preheader.cpp"}, 10));
          fx.guard_branch->metadata_list().push_front(
              luisa::make_managed<LocationMD>(
                  luisa::filesystem::path{"guard.cpp"}, 20));
          expect_module_valid(module, "location metadata unswitch fixture");
          auto info = loop_unswitch_pass_run_on_function(fx.function);
          expect(info.succeeded());
          expect(info.changed());
          expect(info.trivial_unswitched_loop_count == 1u);
          expect(fx.preheader->terminator()->isa<ConditionalBranchInst>());
          auto *hoisted = static_cast<ConditionalBranchInst *>(
              fx.preheader->terminator());
          auto location_count = size_t{0u};
          for (auto *metadata : hoisted->metadata_list()) {
              if (metadata != nullptr && metadata->isa<LocationMD>()) {
                  ++location_count;
              }
          }
          expect(location_count == 1u)
              << "hoisted branch must carry exactly one LocationMD";
          expect_module_valid(module, "location metadata unswitch result");
      };

      "loop_unswitch_nontrivial_writes_and_symbolic_trip"_test = [] {
        {
            Module module;
            auto fx = make_non_trivial_unswitch_fixture(
                module, true, false, true);
            expect_module_valid(module, "write unswitch fixture");
            auto strict = loop_unswitch_pass_run_on_function(fx.function);
            expect(!strict.changed());
            expect(fx.preheader->terminator()->isa<BranchInst>());
            expect_module_valid(module, "strict write unswitch unchanged");

            auto info = loop_unswitch_pass_run_on_function(
                fx.function, {.allow_writes_in_loop = true});
            expect(info.succeeded());
            expect(info.unswitched_loop_count == 1u);
            expect(info.trivial_unswitched_loop_count == 0u);
            expect(info.cloned_block_count == 5u);
            expect(info.merged_live_out_count == 1u);
            expect(fx.preheader->terminator()->isa<ConditionalBranchInst>());
            expect(fx.preheader->terminator() != nullptr &&
                   static_cast<ConditionalBranchInst *>(
                       fx.preheader->terminator())
                           ->condition() == fx.selector);
            expect_module_valid(module, "write unswitch result");
            expect_module_restructures(module, fx.function,
                                       "write unswitch restructure");
        }
        {
            Module module;
            auto fx = make_non_trivial_unswitch_fixture(
                module, false, true, true);
            expect_module_valid(module, "symbolic trip fixture");
            auto strict = loop_unswitch_pass_run_on_function(fx.function);
            expect(!strict.changed());
            auto info = loop_unswitch_pass_run_on_function(
                fx.function, {.allow_symbolic_trip_count = true});
            expect(info.succeeded());
            expect(info.unswitched_loop_count == 1u);
            expect(info.guarded_dynamic_loop_count == 0u);
            expect(fx.preheader->terminator()->isa<ConditionalBranchInst>());
            expect_module_valid(module, "symbolic trip unswitch result");
            expect_module_restructures(module, fx.function,
                                       "symbolic trip restructure");
        }
    };

    "loop_unswitch_refuses_divergent_barrier_and_warp_clone"_test = [] {
        {
            Module module;
            auto fx = make_barrier_unswitch_fixture(module, true, false);
            expect_module_valid(module, "barrier divergent fixture");
            auto info = loop_unswitch_pass_run_on_function(
                fx.function, {.allow_writes_in_loop = true});
            expect(info.succeeded());
            expect(!info.changed());
            expect(info.unswitched_loop_count == 0u);
            expect(fx.preheader->terminator()->isa<BranchInst>());
            expect(fx.candidate->parent_block() == fx.body);
            expect_module_valid(module, "barrier divergent unchanged");
        }
        {
            Module module;
            auto fx = make_barrier_unswitch_fixture(module, true, true);
            expect_module_valid(module, "warp divergent fixture");
            auto info = loop_unswitch_pass_run_on_function(
                fx.function, {.allow_side_effects_in_loop = true});
            expect(info.succeeded());
            expect(!info.changed());
            expect(info.unswitched_loop_count == 0u);
            expect(fx.preheader->terminator()->isa<BranchInst>());
            expect_module_valid(module, "warp divergent unchanged");
        }
        {
            Module module;
            auto fx = make_barrier_unswitch_fixture(module, false, false);
            expect_module_valid(module, "barrier uniform fixture");
            auto info = loop_unswitch_pass_run_on_function(
                fx.function, {.allow_side_effects_in_loop = true});
            expect(info.succeeded());
            expect(info.unswitched_loop_count == 1u);
            expect(fx.preheader->terminator()->isa<ConditionalBranchInst>());
            expect_module_valid(module, "barrier uniform unswitched");
            expect_module_restructures(module, fx.function,
                                       "barrier uniform restructure");
        }
    };

    "loop_unswitch_report_keeps_legacy_keys"_test = [] {
        Module module;
        auto fx = make_trivial_unswitch_fixture(module, false);
        PassReport report;
        auto info = loop_unswitch_pass_run_on_module(
            &module, {}, &report);
        expect(info.changed());
        expect(info.trivial_unswitched_loop_count == 1u);
        expect(report.entries().size() == 8u);
        expect(has_report_key(report, "trivial-unswitched-loop", 1u));
        expect(has_report_key(report, "unswitched-loop", 0u));
        expect_module_restructures(module, fx.function,
                                   "trivial unswitch report restructure");
    };
}

void reg_loop_sink() {

    "loop_sink_sinks_cold_path_and_cascades"_test = [] {
        for (auto chain : {false, true}) {
            Module module;
            auto fx = make_loop_sink_cold_fixture(module, chain);
            expect_module_valid(module, "loop sink cold fixture");
            PassReport report;
            auto info = loop_sink_pass_run_on_function(
                fx.function, {}, &report);
            expect(info.changed());
            expect(info.sunk_cold_inst_count == (chain ? 2u : 1u));
            expect(info.sunk_pressure_inst_count == 0u);
            expect(fx.a->parent_block() == fx.cold);
            if (chain) {
                expect(fx.b->parent_block() == fx.cold);
                // The cascade must preserve dependency order at the start of
                // the cold block.
                size_t a_index = SIZE_MAX;
                size_t b_index = SIZE_MAX;
                size_t index = 0u;
                for (auto *inst : fx.cold->instructions()) {
                    if (inst == fx.a) { a_index = index; }
                    if (inst == fx.b) { b_index = index; }
                    index++;
                }
                expect(a_index < b_index);
            }
            expect(has_report_key(report, "sunk_cold_inst",
                                  chain ? 2u : 1u));
            expect(has_report_key(report, "sunk_pressure_inst", 0u));
            expect_module_restructures(module, fx.function,
                                       "loop sink cold restructure");
        }
    };

    "loop_sink_refuses_nested_loop_and_unsafe_ops"_test = [] {
        {
            Module module;
            auto fx = make_loop_sink_nested_fixture(module);
            expect_module_valid(module, "loop sink nested fixture");
            auto info = loop_sink_pass_run_on_function(fx.function);
            expect(!info.changed());
            expect(fx.candidate->parent_block() == fx.preheader);
            expect_module_valid(module, "loop sink nested unchanged");
        }
        {
            Module module;
            auto fx = make_loop_sink_unsafe_ops_fixture(module);
            expect_module_valid(module, "loop sink unsafe ops fixture");
            auto info = loop_sink_pass_run_on_function(fx.function);
            expect(!info.changed());
            expect(fx.load_inst->parent_block() == fx.preheader);
            expect(fx.div_inst->parent_block() == fx.preheader);
            expect_module_valid(module, "loop sink unsafe ops unchanged");
        }
    };

    "loop_sink_pressure_threshold_rematerialization"_test = [] {
        {
            Module module;
            auto fx = make_loop_sink_pressure_fixture(module);
            expect_module_valid(module, "loop sink pressure fixture");
            auto disabled = loop_sink_pass_run_on_function(
                fx.function, {.reg_pressure_threshold_32b = 0u});
            expect(!disabled.changed());
            auto high = loop_sink_pass_run_on_function(
                fx.function, {.reg_pressure_threshold_32b = 32u});
            expect(!high.changed());
            expect(fx.candidate->parent_block() == fx.preheader);

            PassReport report;
            auto info = loop_sink_pass_run_on_function(
                fx.function, {.reg_pressure_threshold_32b = 1u},
                &report);
            expect(info.changed());
            expect(info.sunk_pressure_inst_count == 1u);
            expect(info.sunk_cold_inst_count == 0u);
            expect(fx.candidate->parent_block() == fx.body);
            expect(has_report_key(report, "sunk_pressure_inst", 1u));
            expect(has_report_key(report, "sunk_cold_inst", 0u));
            expect_module_restructures(module, fx.function,
                                       "loop sink pressure restructure");
        }
    };
    "loop_sink_respects_cold_path_and_single_use_options"_test = [] {
        // Disabling cold-path sinking leaves both cold-chain values in the
        // preheader.
        {
            Module module;
            auto fx = make_loop_sink_cold_fixture(module, true);
            expect_module_valid(module, "loop sink cold options fixture");
            auto info = loop_sink_pass_run_on_function(
                fx.function, {.enable_cold_path_sinking = false});
            expect(!info.changed());
            expect(info.sunk_cold_inst_count == 0u);
            expect(fx.a->parent_block() == fx.preheader);
            expect(fx.b->parent_block() == fx.preheader);
            expect_module_valid(module, "loop sink cold disabled");
        }
        // Single-use constant-offset arithmetic sinks under high pressure.
        {
            Module module;
            auto fx = make_loop_sink_pressure_options_fixture(
                module, false, true);
            expect_module_valid(module, "loop sink single-use const fixture");
            PassReport report;
            auto info = loop_sink_pass_run_on_function(
                fx.function,
                {.reg_pressure_threshold_32b = 1u,
                 .enable_cold_path_sinking = true,
                 .pressure_sink_single_use_only = true},
                &report);
            expect(info.changed());
            expect(info.sunk_pressure_inst_count == 1u);
            expect(fx.candidate->parent_block() == fx.body);
            expect(has_report_key(report, "sunk_pressure_inst", 1u));
            expect_module_valid(module, "loop sink single-use const sunk");
        }
        // Multi-use arithmetic is skipped when single-use-only is enabled, but
        // still sinks when the option is off.
        {
            Module module;
            auto fx = make_loop_sink_pressure_options_fixture(
                module, true, true);
            expect_module_valid(module, "loop sink multi-use fixture");
            auto gated = loop_sink_pass_run_on_function(
                fx.function,
                {.reg_pressure_threshold_32b = 1u,
                 .pressure_sink_single_use_only = true});
            expect(!gated.changed());
            expect(fx.candidate->parent_block() == fx.preheader);
            auto ungated = loop_sink_pass_run_on_function(
                fx.function,
                {.reg_pressure_threshold_32b = 1u,
                 .pressure_sink_single_use_only = false});
            expect(ungated.changed());
            expect(ungated.sunk_pressure_inst_count == 1u);
            expect(fx.candidate->parent_block() == fx.body);
            expect_module_valid(module, "loop sink multi-use ungated");
        }
        // Non-constant arithmetic is skipped when single-use-only is enabled,
        // even with a single use and live-in operands.
        {
            Module module;
            auto fx = make_loop_sink_pressure_options_fixture(
                module, false, false);
            expect_module_valid(module, "loop sink non-const fixture");
            auto gated = loop_sink_pass_run_on_function(
                fx.function,
                {.reg_pressure_threshold_32b = 1u,
                 .pressure_sink_single_use_only = true});
            expect(!gated.changed());
            expect(fx.candidate->parent_block() == fx.preheader);
            auto ungated = loop_sink_pass_run_on_function(
                fx.function,
                {.reg_pressure_threshold_32b = 1u,
                 .pressure_sink_single_use_only = false});
            expect(ungated.changed());
            expect(ungated.sunk_pressure_inst_count == 1u);
            expect(fx.candidate->parent_block() == fx.body);
            expect_module_valid(module, "loop sink non-const ungated");
        }
    };
}

void reg_loop_predication() {

    "loop_predication_folds_break_guard_to_min"_test = [] {
        for (auto constant_limit : {false, true}) {
            Module module;
            auto fx = make_break_guard_fixture(module, constant_limit);
            expect_module_valid(module, "break guard fixture");
            auto initial_cond_br = count_conditional_branches(fx.function);
            auto initial_select = count_arithmetic_op(
                fx.function, ArithmeticOp::SELECT);
            PassReport report;
            auto info = loop_predication_pass_run_on_function(
                fx.function, {}, &report);
            expect(info.changed());
            expect(info.folded_break_guard_count == 1u);
            expect(info.irce_split_loop_count == 0u);
            expect(info.widened_guard_count == 0u);
            expect(fx.body->terminator()->isa<BranchInst>());
            expect(static_cast<BranchInst *>(fx.body->terminator())
                       ->target_block() == fx.cont);
            expect(fx.header_comparison->operand(0u) != nullptr &&
                   fx.header_comparison->operand(1u) != nullptr);
            expect(fx.header_comparison->operand(1u)->isa<ArithmeticInst>());
            expect(count_arithmetic_op(fx.function, ArithmeticOp::SELECT) ==
                   initial_select + 1u);
            expect(count_conditional_branches(fx.function) ==
                   initial_cond_br - 1u);
            expect(has_report_key(report, "folded_break_guard", 1u));
            expect(has_report_key(report, "irce_split_loop", 0u));
            expect(has_report_key(report, "widened_guard", 0u));
            expect_module_valid(module, "break guard folded");
            expect_module_restructures(module, fx.function,
                                       "break guard restructure");
        }
    };

    "loop_predication_irce_splits_and_removes_main_guard"_test = [] {
        Module module;
        auto fx = make_irce_fixture(
            module, Type::of<uint32_t>(), false, 0, false, 0);
        expect_module_valid(module, "irce fixture");
        auto initial_cond_br = count_conditional_branches(fx.function);
        auto initial_select = count_arithmetic_op(
            fx.function, ArithmeticOp::SELECT);
        auto info = loop_predication_pass_run_on_function(
            fx.function, {.enable_guard_widening = false,
                          .enable_break_guard_folding = false});
        expect(info.changed());
        expect(info.irce_split_loop_count == 1u);
        expect(info.folded_break_guard_count == 0u);
        expect(info.widened_guard_count == 0u);
        expect(fx.body->terminator()->isa<BranchInst>());
        // main + post loop headers remain conditional; the internal guard is
        // folded to unconditional branches in both copies (one original
        // guard removed, one post header condition added).
        expect(count_conditional_branches(fx.function) ==
               initial_cond_br);
        expect(count_arithmetic_op(fx.function, ArithmeticOp::SELECT) >=
               initial_select + 1u);
          expect(fx.return_inst->return_value() != nullptr);
          expect_module_valid(module, "irce result");
          expect_module_restructures(module, fx.function,
                                     "irce restructure");
      };

      "loop_predication_irce_shared_header_comparison"_test = [] {
          Module module;
          auto *int_type = Type::of<uint32_t>();
          auto fx = make_irce_fixture(module, int_type, false, 0, false, 0);
          // Add a second user of the header comparison inside the body. IRCE
          // must not mutate that comparison in place when deriving the main
          // loop condition.
          XIRBuilder b;
          b.set_insertion_point(fx.body->instructions().head_sentinel());
          auto *zero = module.create_constant_zero(int_type);
          auto *one = module.create_constant_one(int_type);
          auto *keep = b.call(int_type, ArithmeticOp::SELECT,
                              {one, zero, fx.header_comparison});
          expect_module_valid(module, "irce shared comparison fixture");
          auto info = loop_predication_pass_run_on_function(
              fx.function, {.enable_guard_widening = false,
                            .enable_break_guard_folding = false});
          expect(info.changed());
          expect(info.irce_split_loop_count == 1u);
          expect(fx.header_comparison != nullptr &&
                 fx.header_comparison->is_linked());
          auto shared_use_alive = false;
          for (auto *use : fx.header_comparison->use_list()) {
              if (use != nullptr && use->user() == keep) {
                  shared_use_alive = true;
              }
          }
          expect(shared_use_alive);
          expect_module_valid(module, "irce shared comparison result");
          expect_module_restructures(module, fx.function,
                                     "irce shared comparison restructure");
      };

      "loop_predication_irce_edge_cases"_test = [] {
        struct Case {
            const char *name;
            const Type *type;
            bool const_bound;
            int64_t bound;
            bool const_hi;
            int64_t hi;
        };
        Case cases[] = {
            {"hi_zero_u32", Type::of<uint32_t>(), false, 0, true, 0},
            {"hi_gt_n_u32", Type::of<uint32_t>(), true, 4, true, 10},
            {"n_zero_u32", Type::of<uint32_t>(), true, 0, true, 3},
            {"hi_negative_i32", Type::of<int32_t>(), false, 0, true, -1},
        };
        for (auto &&test_case : cases) {
            Module module;
            auto fx = make_irce_fixture(
                module, test_case.type, test_case.const_bound,
                test_case.bound, test_case.const_hi, test_case.hi);
            expect_module_valid(module, test_case.name);
            auto info = loop_predication_pass_run_on_function(
          fx.function, {.enable_guard_widening = false,
                        .enable_break_guard_folding = false});
            expect(info.irce_split_loop_count == 1u) << test_case.name;
            expect_module_valid(module, test_case.name);
            // Constant folding must succeed on the clamped bound expression.
            static_cast<void>(const_fold_pass_run_on_function(fx.function));
            expect_module_valid(module, test_case.name);
            expect_module_restructures(module, fx.function, test_case.name);
        }
    };

    "loop_predication_widens_adjacent_pure_guards"_test = [] {
        Module module;
        auto fx = make_guard_widening_fixture(module);
        expect_module_valid(module, "guard widening fixture");
        auto initial_cond_br = count_conditional_branches(fx.function);
        PassReport report;
        auto info = loop_predication_pass_run_on_function(
            fx.function, {}, &report);
        expect(info.changed());
        expect(info.widened_guard_count == 1u);
        expect(info.folded_break_guard_count == 0u);
        expect(info.irce_split_loop_count == 0u);
        expect(fx.body->terminator()->isa<ConditionalBranchInst>());
        expect(fx.next->terminator()->isa<BranchInst>());
        expect(static_cast<BranchInst *>(fx.next->terminator())
                   ->target_block() == fx.cont);
        expect(count_conditional_branches(fx.function) ==
               initial_cond_br - 1u);
        // The widened first guard compares against M - C == 15.
        auto *widened = static_cast<ConditionalBranchInst *>(
            fx.body->terminator());
        expect(widened->condition() != nullptr &&
               widened->condition()->isa<ArithmeticInst>());
        auto *widened_cmp = static_cast<ArithmeticInst *>(
            widened->condition());
        expect(widened_cmp->op() == ArithmeticOp::BINARY_LESS);
        expect(widened_cmp->operand(1u) != nullptr &&
               widened_cmp->operand(1u)->isa<Constant>());
        expect(widened_cmp->operand(1u) != nullptr &&
               widened_cmp->operand(1u)->isa<Constant>() &&
               static_cast<Constant *>(widened_cmp->operand(1u))
                       ->as<uint32_t>() == 15u);
        expect(has_report_key(report, "widened_guard", 1u));
        expect(has_report_key(report, "folded_break_guard", 0u));
        expect(has_report_key(report, "irce_split_loop", 0u));
        expect_module_valid(module, "guard widened");
        expect_module_restructures(module, fx.function,
                                   "guard widening restructure");
    };
}

void reg_advanced_loop_fail_closed() {

    "advanced_loops_reject_structured_cfg"_test = [] {
        {
            Module module;
            auto *plain = module.create_callable(Type::of<uint32_t>());
            BasicBlock *preheader = nullptr;
            BasicBlock *header = nullptr;
            BasicBlock *guard = nullptr;
            BasicBlock *body = nullptr;
            BasicBlock *latch = nullptr;
            BasicBlock *exit = nullptr;
            ConditionalBranchInst *guard_branch = nullptr;
            populate_plain_guard_loop(
                module, plain, preheader, header, guard, body, latch,
                exit, guard_branch);
            auto *structured = module.create_callable(nullptr);
            auto *structured_body = structured->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(structured_body);
            auto *if_inst = b.if_(
                module.create_constant_one(Type::of<bool>()));
            auto *true_block = if_inst->create_true_block();
            auto *false_block = if_inst->create_false_block();
            auto *merge = if_inst->create_merge_block();
            b.set_insertion_point(true_block);
            b.br(merge);
            b.set_insertion_point(false_block);
            b.br(merge);
            b.set_insertion_point(merge);
            b.return_void();
            auto initial_branch = preheader->terminator();

            auto unswitch_info = loop_unswitch_pass_run_on_module(&module);
            expect(!unswitch_info.succeeded());
            expect(!unswitch_info.changed());
            expect(unswitch_info.structured_cfg_error_count == 1u);
            expect(preheader->terminator() == initial_branch);

            auto sink_info = loop_sink_pass_run_on_module(&module);
            expect(!sink_info.changed());
            expect(preheader->terminator() == initial_branch);

            auto predication_info =
                loop_predication_pass_run_on_module(&module);
            expect(!predication_info.changed());
            expect(preheader->terminator() == initial_branch);
            expect(guard->terminator() == guard_branch);
            expect(structured_body->terminator() == if_inst);
        }
    };

    "advanced_loops_reject_coroutine_functions"_test = [] {
        Module module;
        auto *plain = module.create_callable(Type::of<uint32_t>());
        BasicBlock *preheader = nullptr;
        BasicBlock *header = nullptr;
        BasicBlock *guard = nullptr;
        BasicBlock *body = nullptr;
        BasicBlock *latch = nullptr;
        BasicBlock *exit = nullptr;
        ConditionalBranchInst *guard_branch = nullptr;
        populate_plain_guard_loop(
            module, plain, preheader, header, guard, body, latch,
            exit, guard_branch);
        auto *coro = module.create_callable(nullptr);
        auto *coro_body = coro->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(coro_body);
        auto *frame = module.create_undefined(Type::of<uint64_t>());
        auto *suspend = b.coro_suspend(0u, "suspend", frame);
        expect(coro_body->terminator() == suspend);

        auto unswitch_info =
            loop_unswitch_pass_run_on_function(coro);
        expect(!unswitch_info.succeeded());
        expect(!unswitch_info.changed());
        expect(unswitch_info.coroutine_cfg_error_count == 1u);
        expect(coro_body->terminator() == suspend);

        auto sink_info = loop_sink_pass_run_on_function(coro);
        expect(!sink_info.changed());
        expect(coro_body->terminator() == suspend);

        auto predication_info =
            loop_predication_pass_run_on_function(coro);
        expect(!predication_info.changed());
        expect(coro_body->terminator() == suspend);

        // Module-level passes must reject atomically and leave the plain loop
        // function untouched as well.
        auto preheader_term = preheader->terminator();
        expect(loop_unswitch_pass_run_on_module(&module).changed() == false);
        expect(preheader->terminator() == preheader_term);
        expect(loop_sink_pass_run_on_module(&module).changed() == false);
        expect(preheader->terminator() == preheader_term);
        expect(loop_predication_pass_run_on_module(&module).changed() ==
               false);
        expect(preheader->terminator() == preheader_term);
    };

    "advanced_loops_null_entries_are_total"_test = [] {
        expect(!loop_unswitch_pass_run_on_function(nullptr).changed());
        expect(!loop_sink_pass_run_on_function(nullptr).changed());
        expect(!loop_predication_pass_run_on_function(nullptr).changed());
        PassReport sink_report;
        auto sink_info = loop_sink_pass_run_on_module(
            nullptr, {}, &sink_report);
        expect(!sink_info.changed());
        expect(sink_report.entries().size() == 2u);
        expect(has_report_key(sink_report, "sunk_cold_inst", 0u));
        expect(has_report_key(sink_report, "sunk_pressure_inst", 0u));
        PassReport predication_report;
        auto predication_info = loop_predication_pass_run_on_module(
            nullptr, {}, &predication_report);
        expect(!predication_info.changed());
        expect(predication_report.entries().size() == 3u);
        expect(has_report_key(predication_report, "widened_guard", 0u));
        expect(has_report_key(predication_report,
                              "folded_break_guard", 0u));
        expect(has_report_key(predication_report, "irce_split_loop", 0u));
        PassReport unswitch_report;
        auto unswitch_info = loop_unswitch_pass_run_on_module(
            nullptr, {}, &unswitch_report);
        expect(!unswitch_info.changed());
        expect(unswitch_report.entries().size() == 7u);
    };
}

// ---------------------------------------------------------------------------
// Plan 13 Part B helpers
// ---------------------------------------------------------------------------

size_t count_instructions_with_tag(FunctionDefinition *definition,
                                   DerivedInstructionTag tag) noexcept {
    size_t count = 0u;
    definition->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->derived_instruction_tag() == tag) { count++; }
    });
    return count;
}

size_t count_phi_instructions(FunctionDefinition *definition) noexcept {
    return count_instructions_with_tag(definition, DerivedInstructionTag::PHI);
}

ArithmeticInst *find_arithmetic_with_op(FunctionDefinition *definition,
                                        ArithmeticOp op) noexcept {
    ArithmeticInst *found = nullptr;
    definition->traverse_instructions([&](Instruction *inst) noexcept {
        if (found == nullptr && inst->isa<ArithmeticInst>() &&
            static_cast<ArithmeticInst *>(inst)->op() == op) {
            found = static_cast<ArithmeticInst *>(inst);
        }
    });
    return found;
}

struct NestedLoopFixture {
    CallableFunction *function{nullptr};
    BasicBlock *outer_preheader{nullptr};
    BasicBlock *outer_header{nullptr};
    BasicBlock *inner_preheader{nullptr};
    BasicBlock *inner_header{nullptr};
    BasicBlock *inner_body{nullptr};
    BasicBlock *inner_latch{nullptr};
    BasicBlock *outer_latch{nullptr};
    BasicBlock *outer_exit{nullptr};
    PhiInst *outer_phi{nullptr};
    PhiInst *inner_phi{nullptr};
    ArithmeticInst *outer_cmp{nullptr};
    ArithmeticInst *inner_cmp{nullptr};
    ArithmeticInst *outer_inc{nullptr};
    ArithmeticInst *inner_inc{nullptr};
};

NestedLoopFixture make_nested_loop_fixture(
    Module &module, CallableFunction *fn,
    uint32_t outer_bound, uint32_t inner_bound) {
    auto *itype = Type::of<uint32_t>();
    auto *zero = module.create_constant_zero(itype);
    auto *one = module.create_constant_one(itype);
    auto *outer_bound_const = make_int_constant(module, itype, outer_bound);
    auto *inner_bound_const = make_int_constant(module, itype, inner_bound);
    NestedLoopFixture fx;
    fx.function = fn;
    fx.outer_preheader = fn->create_body_block();
    fx.outer_header = fn->create_basic_block();
    fx.inner_preheader = fn->create_basic_block();
    fx.inner_header = fn->create_basic_block();
    fx.inner_body = fn->create_basic_block();
    fx.inner_latch = fn->create_basic_block();
    fx.outer_latch = fn->create_basic_block();
    fx.outer_exit = fn->create_basic_block();
    XIRBuilder b;
    b.set_insertion_point(fx.outer_preheader);
    b.br(fx.outer_header);
    b.set_insertion_point(fx.outer_header);
    fx.outer_phi = b.phi(itype);
    fx.outer_cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                          {fx.outer_phi, outer_bound_const});
    b.cond_br(fx.outer_cmp, fx.inner_preheader, fx.outer_exit);
    b.set_insertion_point(fx.inner_preheader);
    b.br(fx.inner_header);
    b.set_insertion_point(fx.inner_header);
    fx.inner_phi = b.phi(itype);
    fx.inner_cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                          {fx.inner_phi, inner_bound_const});
    b.cond_br(fx.inner_cmp, fx.inner_body, fx.outer_latch);
    b.set_insertion_point(fx.inner_body);
    b.br(fx.inner_latch);
    b.set_insertion_point(fx.inner_latch);
    fx.inner_inc = b.call(itype, ArithmeticOp::BINARY_ADD,
                          {fx.inner_phi, one});
    b.br(fx.inner_header);
    b.set_insertion_point(fx.outer_latch);
    fx.outer_inc = b.call(itype, ArithmeticOp::BINARY_ADD,
                          {fx.outer_phi, one});
    b.br(fx.outer_header);
    b.set_insertion_point(fx.outer_exit);
    b.return_void();
    fx.outer_phi->add_incoming(zero, fx.outer_preheader);
    fx.outer_phi->add_incoming(fx.outer_inc, fx.outer_latch);
    fx.inner_phi->add_incoming(zero, fx.inner_preheader);
    fx.inner_phi->add_incoming(fx.inner_inc, fx.inner_latch);
    return fx;
}

// ---------------------------------------------------------------------------
// loop_idiom
// ---------------------------------------------------------------------------

void reg_loop_idiom() {
    "loop_idiom_popcount_kernighan"_test = [] {
        Module module;
        auto *fn = module.create_callable(Type::of<uint32_t>());
        auto *x_arg = fn->create_value_argument(Type::of<uint32_t>());
        auto *preheader = fn->create_body_block();
        auto *header = fn->create_basic_block();
        auto *body = fn->create_basic_block();
        auto *latch = fn->create_basic_block();
        auto *exit = fn->create_basic_block();
        auto *zero = module.create_constant_zero(Type::of<uint32_t>());
        auto *one = module.create_constant_one(Type::of<uint32_t>());
        XIRBuilder b;
        b.set_insertion_point(preheader);
        b.br(header);
        b.set_insertion_point(header);
        auto *x_phi = b.phi(Type::of<uint32_t>());
        auto *c_phi = b.phi(Type::of<uint32_t>());
        auto *cond = b.call(Type::of<bool>(),
                            ArithmeticOp::BINARY_NOT_EQUAL,
                            {x_phi, zero});
        b.cond_br(cond, body, exit);
        b.set_insertion_point(body);
        auto *decrement = b.call(Type::of<uint32_t>(),
                                 ArithmeticOp::BINARY_SUB,
                                 {x_phi, one});
        auto *next_x = b.call(Type::of<uint32_t>(),
                              ArithmeticOp::BINARY_BIT_AND,
                              {x_phi, decrement});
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
        auto *exit_c = b.phi(Type::of<uint32_t>(), {{c_phi, header}});
        auto *exit_x = b.phi(Type::of<uint32_t>(), {{x_phi, header}});
        b.return_(exit_c);
        static_cast<void>(exit_x);
        expect_module_valid(module, "popcount input");
        PassReport report;
        auto info = loop_idiom_pass_run_on_function(fn, {}, &report);
        expect(info.popcount_idiom_count == 1u) << "popcount idiom";
        expect(info.ctz_idiom_count == 0u);
        expect(info.collapsed_reduction_count == 0u);
        expect(has_report_key(report, "popcount_idiom", 1u));
        expect(has_report_key(report, "ctz_idiom", 0u));
        expect(has_report_key(report, "collapsed_reduction", 0u));
        expect(count_arithmetic_op(fn->definition(),
                                   ArithmeticOp::POPCOUNT) == 1u);
        expect(count_conditional_branches(fn->definition()) == 0u);
        expect(count_phi_instructions(fn->definition()) == 2u);
        expect(exit_c->incoming(0u).block == preheader);
        expect(exit_c->incoming(0u).value->isa<ArithmeticInst>());
        expect(static_cast<ArithmeticInst *>(exit_c->incoming(0u).value)->op() ==
               ArithmeticOp::POPCOUNT);
        expect(exit_x->incoming(0u).block == preheader);
        expect(exit_x->incoming(0u).value->isa<Constant>());
        expect_module_restructures(module, fn, "popcount collapse restructure");
    };

    "loop_idiom_ctz_unsigned_scan"_test = [] {
        Module module;
        auto *fn = module.create_callable(Type::of<uint32_t>());
        auto *x_arg = fn->create_value_argument(Type::of<uint32_t>());
        auto *preheader = fn->create_body_block();
        auto *header = fn->create_basic_block();
        auto *body = fn->create_basic_block();
        auto *latch = fn->create_basic_block();
        auto *exit = fn->create_basic_block();
        auto *zero = module.create_constant_zero(Type::of<uint32_t>());
        auto *one = module.create_constant_one(Type::of<uint32_t>());
        XIRBuilder b;
        b.set_insertion_point(preheader);
        b.br(header);
        b.set_insertion_point(header);
        auto *x_phi = b.phi(Type::of<uint32_t>());
        auto *c_phi = b.phi(Type::of<uint32_t>());
        auto *and_one = b.call(Type::of<uint32_t>(),
                               ArithmeticOp::BINARY_BIT_AND,
                               {x_phi, one});
        auto *even = b.call(Type::of<bool>(),
                            ArithmeticOp::BINARY_EQUAL,
                            {and_one, zero});
        auto *nonzero = b.call(Type::of<bool>(),
                               ArithmeticOp::BINARY_NOT_EQUAL,
                               {x_phi, zero});
        auto *cond = b.call(Type::of<bool>(),
                            ArithmeticOp::BINARY_BIT_AND,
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
        auto *ret = b.return_(c_phi);
        static_cast<void>(ret);
        expect_module_valid(module, "ctz input");
        PassReport report;
        auto info = loop_idiom_pass_run_on_function(fn, {}, &report);
        expect(info.ctz_idiom_count == 1u) << "ctz idiom";
        expect(info.popcount_idiom_count == 0u);
        expect(info.collapsed_reduction_count == 0u);
        expect(has_report_key(report, "popcount_idiom", 0u));
        expect(has_report_key(report, "ctz_idiom", 1u));
        expect(has_report_key(report, "collapsed_reduction", 0u));
        expect(count_arithmetic_op(fn->definition(),
                                   ArithmeticOp::CTZ) == 1u);
        expect(count_arithmetic_op(fn->definition(),
                                   ArithmeticOp::SELECT) >= 1u);
        expect(count_conditional_branches(fn->definition()) == 0u);
        expect(ret->return_value()->isa<ArithmeticInst>());
        expect_module_restructures(module, fn, "ctz collapse restructure");
    };

    "loop_idiom_affine_reduction_integer"_test = [] {
        Module module;
        auto *fn = module.create_callable(Type::of<uint32_t>());
        auto *n_arg = fn->create_value_argument(Type::of<uint32_t>());
        auto *init_arg = fn->create_value_argument(Type::of<uint32_t>());
        auto *step_arg = fn->create_value_argument(Type::of<uint32_t>());
        auto *preheader = fn->create_body_block();
        auto *header = fn->create_basic_block();
        auto *body = fn->create_basic_block();
        auto *latch = fn->create_basic_block();
        auto *exit = fn->create_basic_block();
        auto *zero = module.create_constant_zero(Type::of<uint32_t>());
        auto *one = module.create_constant_one(Type::of<uint32_t>());
        XIRBuilder b;
        b.set_insertion_point(preheader);
        b.br(header);
        b.set_insertion_point(header);
        auto *i_phi = b.phi(Type::of<uint32_t>());
        auto *sum_phi = b.phi(Type::of<uint32_t>());
        auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                           {i_phi, n_arg});
        b.cond_br(cmp, body, exit);
        b.set_insertion_point(body);
        auto *sum_next = b.call(Type::of<uint32_t>(),
                                ArithmeticOp::BINARY_ADD,
                                {sum_phi, step_arg});
        b.br(latch);
        b.set_insertion_point(latch);
        auto *i_next = b.call(Type::of<uint32_t>(),
                              ArithmeticOp::BINARY_ADD,
                              {i_phi, one});
        b.br(header);
        i_phi->add_incoming(zero, preheader);
        i_phi->add_incoming(i_next, latch);
        sum_phi->add_incoming(init_arg, preheader);
        sum_phi->add_incoming(sum_next, latch);
        b.set_insertion_point(exit);
        auto *ret = b.return_(sum_phi);
        expect_module_valid(module, "affine reduction input");
        PassReport report;
        auto info = loop_idiom_pass_run_on_function(fn, {}, &report);
        expect(info.collapsed_reduction_count == 1u);
        expect(info.popcount_idiom_count == 0u);
        expect(info.ctz_idiom_count == 0u);
        expect(has_report_key(report, "collapsed_reduction", 1u));
        expect(has_report_key(report, "popcount_idiom", 0u));
        expect(count_conditional_branches(fn->definition()) == 0u);
        expect(count_phi_instructions(fn->definition()) == 0u);
        expect(ret->return_value()->isa<ArithmeticInst>());
        expect(static_cast<ArithmeticInst *>(ret->return_value())->op() ==
               ArithmeticOp::BINARY_ADD);
        auto *product = find_arithmetic_with_op(fn->definition(),
                                                ArithmeticOp::BINARY_MUL);
        expect(product != nullptr);
        expect_module_restructures(module, fn, "affine reduction restructure");
    };

    "loop_idiom_affine_reduction_float_fast_math"_test = [] {
        Module module;
        auto *fn = module.create_callable(Type::of<float>());
        auto *n_arg = fn->create_value_argument(Type::of<uint32_t>());
        auto *init_arg = fn->create_value_argument(Type::of<float>());
        auto *step_arg = fn->create_value_argument(Type::of<float>());
        auto *preheader = fn->create_body_block();
        auto *header = fn->create_basic_block();
        auto *body = fn->create_basic_block();
        auto *latch = fn->create_basic_block();
        auto *exit = fn->create_basic_block();
        auto *zero = module.create_constant_zero(Type::of<uint32_t>());
        auto *one = module.create_constant_one(Type::of<uint32_t>());
        XIRBuilder b;
        b.set_insertion_point(preheader);
        b.br(header);
        b.set_insertion_point(header);
        auto *i_phi = b.phi(Type::of<uint32_t>());
        auto *sum_phi = b.phi(Type::of<float>());
        auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                           {i_phi, n_arg});
        b.cond_br(cmp, body, exit);
        b.set_insertion_point(body);
        auto *sum_next = b.call(Type::of<float>(),
                                ArithmeticOp::BINARY_ADD,
                                {sum_phi, step_arg});
        b.br(latch);
        b.set_insertion_point(latch);
        auto *i_next = b.call(Type::of<uint32_t>(),
                              ArithmeticOp::BINARY_ADD,
                              {i_phi, one});
        b.br(header);
        i_phi->add_incoming(zero, preheader);
        i_phi->add_incoming(i_next, latch);
        sum_phi->add_incoming(init_arg, preheader);
        sum_phi->add_incoming(sum_next, latch);
        b.set_insertion_point(exit);
        auto *ret = b.return_(sum_phi);
        expect_module_valid(module, "float affine reduction input");
        // Strict math must refuse to reassociate the reduction.
        auto strict_info = loop_idiom_pass_run_on_function(fn);
        expect(strict_info.collapsed_reduction_count == 0u);
        expect(!strict_info.changed());
        expect(count_conditional_branches(fn->definition()) == 1u);
        expect_module_valid(module, "float strict math unchanged");
        // Fast math collapses to init + float(N) * step.
        auto fast_info = loop_idiom_pass_run_on_function(
            fn, {.enable_fast_math = true});
        expect(fast_info.collapsed_reduction_count == 1u);
        expect(count_conditional_branches(fn->definition()) == 0u);
        expect(ret->return_value()->isa<ArithmeticInst>());
        expect(static_cast<ArithmeticInst *>(ret->return_value())->op() ==
               ArithmeticOp::BINARY_ADD);
        auto *product = find_arithmetic_with_op(fn->definition(),
                                                ArithmeticOp::BINARY_MUL);
        expect(product != nullptr);
        if (product != nullptr) {
            expect(product->type() == Type::of<float>());
        }
        expect_module_restructures(module, fn, "float reduction restructure");
    };

    "loop_idiom_refuses_side_effects"_test = [] {
        Module module;
        auto *fn = module.create_callable(Type::of<uint32_t>());
        auto *n_arg = fn->create_value_argument(Type::of<uint32_t>());
        auto *init_arg = fn->create_value_argument(Type::of<uint32_t>());
        auto *step_arg = fn->create_value_argument(Type::of<uint32_t>());
        auto *preheader = fn->create_body_block();
        auto *header = fn->create_basic_block();
        auto *body = fn->create_basic_block();
        auto *latch = fn->create_basic_block();
        auto *exit = fn->create_basic_block();
        auto *zero = module.create_constant_zero(Type::of<uint32_t>());
        auto *one = module.create_constant_one(Type::of<uint32_t>());
        XIRBuilder b;
        b.set_insertion_point(preheader);
        auto *slot = b.alloca_local(Type::of<uint32_t>());
        b.br(header);
        b.set_insertion_point(header);
        auto *i_phi = b.phi(Type::of<uint32_t>());
        auto *sum_phi = b.phi(Type::of<uint32_t>());
        auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                           {i_phi, n_arg});
        b.cond_br(cmp, body, exit);
        b.set_insertion_point(body);
        auto *sum_next = b.call(Type::of<uint32_t>(),
                                ArithmeticOp::BINARY_ADD,
                                {sum_phi, step_arg});
        auto *store = b.store(slot, sum_next);
        static_cast<void>(store);
        b.br(latch);
        b.set_insertion_point(latch);
        auto *i_next = b.call(Type::of<uint32_t>(),
                              ArithmeticOp::BINARY_ADD,
                              {i_phi, one});
        b.br(header);
        i_phi->add_incoming(zero, preheader);
        i_phi->add_incoming(i_next, latch);
        sum_phi->add_incoming(init_arg, preheader);
        sum_phi->add_incoming(sum_next, latch);
        b.set_insertion_point(exit);
        b.return_(sum_phi);
        expect_module_valid(module, "side-effect loop input");
        auto info = loop_idiom_pass_run_on_function(fn);
        expect(!info.changed());
        expect(info.popcount_idiom_count == 0u);
        expect(info.ctz_idiom_count == 0u);
        expect(info.collapsed_reduction_count == 0u);
        expect(count_conditional_branches(fn->definition()) == 1u);
        expect_module_valid(module, "side-effect loop unchanged");
    };
}

// ---------------------------------------------------------------------------
// loop_versioning_licm
// ---------------------------------------------------------------------------

void reg_loop_versioning_licm() {
    "loop_versioning_licm_same_buffer_index_disjoint"_test = [] {
        Module module;
        auto *fn = module.create_callable(Type::of<uint32_t>());
        auto *buffer =
            fn->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        auto *k_arg = fn->create_value_argument(Type::of<uint32_t>());
        auto *n_arg = fn->create_value_argument(Type::of<uint32_t>());
        auto *init_arg = fn->create_value_argument(Type::of<uint32_t>());
        auto *preheader = fn->create_body_block();
        auto *header = fn->create_basic_block();
        auto *body = fn->create_basic_block();
        auto *latch = fn->create_basic_block();
        auto *exit = fn->create_basic_block();
        auto *zero = module.create_constant_zero(Type::of<uint32_t>());
        auto *one = module.create_constant_one(Type::of<uint32_t>());
        XIRBuilder b;
        b.set_insertion_point(preheader);
        b.br(header);
        b.set_insertion_point(header);
        auto *i_phi = b.phi(Type::of<uint32_t>());
        auto *sum_phi = b.phi(Type::of<uint32_t>());
        auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                           {i_phi, n_arg});
        b.cond_br(cmp, body, exit);
        b.set_insertion_point(body);
        auto *read = b.call(Type::of<uint32_t>(),
                            ResourceReadOp::BUFFER_READ,
                            {buffer, k_arg});
        auto *sum_next = b.call(Type::of<uint32_t>(),
                                ArithmeticOp::BINARY_ADD,
                                {sum_phi, read});
        auto *write = b.call(ResourceWriteOp::BUFFER_WRITE,
                             {buffer, i_phi, sum_next});
        static_cast<void>(write);
        b.br(latch);
        b.set_insertion_point(latch);
        auto *i_next = b.call(Type::of<uint32_t>(),
                              ArithmeticOp::BINARY_ADD,
                              {i_phi, one});
        b.br(header);
        i_phi->add_incoming(zero, preheader);
        i_phi->add_incoming(i_next, latch);
        sum_phi->add_incoming(init_arg, preheader);
        sum_phi->add_incoming(sum_next, latch);
        b.set_insertion_point(exit);
        auto *ret = b.return_(sum_phi);
        expect_module_valid(module, "versioning input");
        PassReport report;
        auto info = loop_versioning_licm_pass_run_on_function(
            fn, {}, &report);
        expect(info.versioned_loop_count == 1u);
        expect(info.hoisted_load_count == 1u);
        expect(has_report_key(report, "versioned_loop", 1u));
        expect(has_report_key(report, "hoisted_load", 1u));
        expect(count_conditional_branches(fn->definition()) == 3u);
        expect(count_instructions_with_tag(
                   fn->definition(),
                   DerivedInstructionTag::RESOURCE_READ) == 2u);
        expect(count_instructions_with_tag(
                   fn->definition(),
                   DerivedInstructionTag::RESOURCE_WRITE) == 2u);
        expect(count_arithmetic_op(fn->definition(),
                                   ArithmeticOp::BINARY_GREATER_EQUAL) == 1u);
        // The original read stays inside the fallback body; the hoisted read
        // sits in a different (versioned preheader) block.
        auto original_read_in_body = false;
        auto hoisted_read_elsewhere = false;
        fn->definition()->traverse_instructions([&](Instruction *inst) noexcept {
            if (!inst->isa<ResourceReadInst>()) { return; }
            auto *load = static_cast<ResourceReadInst *>(inst);
            if (load->parent_block() == body) {
                original_read_in_body = true;
            } else if (load->parent_block() != nullptr) {
                hoisted_read_elsewhere = true;
            }
        });
        expect(original_read_in_body);
        expect(hoisted_read_elsewhere);
        // The direct live-out use is merged through an exit-block PHI.
        expect(ret->return_value()->isa<PhiInst>());
        if (ret->return_value()->isa<PhiInst>()) {
            expect(static_cast<PhiInst *>(ret->return_value())->parent_block() ==
                   exit);
        }
          expect_module_restructures(module, fn, "versioning restructure");
      };

      "loop_versioning_licm_multiple_hoisted_loads"_test = [] {
          Module module;
          auto *fn = module.create_callable(Type::of<uint32_t>());
          auto *buffer =
              fn->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
          auto *k_arg = fn->create_value_argument(Type::of<uint32_t>());
          auto *k2_arg = fn->create_value_argument(Type::of<uint32_t>());
          auto *n_arg = fn->create_value_argument(Type::of<uint32_t>());
          auto *init_arg = fn->create_value_argument(Type::of<uint32_t>());
          auto *preheader = fn->create_body_block();
          auto *header = fn->create_basic_block();
          auto *body = fn->create_basic_block();
          auto *latch = fn->create_basic_block();
          auto *exit = fn->create_basic_block();
          auto *zero = module.create_constant_zero(Type::of<uint32_t>());
          auto *one = module.create_constant_one(Type::of<uint32_t>());
          XIRBuilder b;
          b.set_insertion_point(preheader);
          b.br(header);
          b.set_insertion_point(header);
          auto *i_phi = b.phi(Type::of<uint32_t>());
          auto *sum_phi = b.phi(Type::of<uint32_t>());
          auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                             {i_phi, n_arg});
          b.cond_br(cmp, body, exit);
          b.set_insertion_point(body);
          auto *read0 = b.call(Type::of<uint32_t>(),
                               ResourceReadOp::BUFFER_READ,
                               {buffer, k_arg});
          auto *read1 = b.call(Type::of<uint32_t>(),
                               ResourceReadOp::BUFFER_READ,
                               {buffer, k2_arg});
          auto *sum0 = b.call(Type::of<uint32_t>(),
                              ArithmeticOp::BINARY_ADD,
                              {sum_phi, read0});
          auto *sum1 = b.call(Type::of<uint32_t>(),
                              ArithmeticOp::BINARY_ADD,
                              {sum0, read1});
          auto *write = b.call(ResourceWriteOp::BUFFER_WRITE,
                               {buffer, i_phi, sum1});
          static_cast<void>(write);
          b.br(latch);
          b.set_insertion_point(latch);
          auto *i_next = b.call(Type::of<uint32_t>(),
                                ArithmeticOp::BINARY_ADD,
                                {i_phi, one});
          b.br(header);
          i_phi->add_incoming(zero, preheader);
          i_phi->add_incoming(i_next, latch);
          sum_phi->add_incoming(init_arg, preheader);
          sum_phi->add_incoming(sum1, latch);
          b.set_insertion_point(exit);
          static_cast<void>(b.return_(sum_phi));
          expect_module_valid(module, "multiple hoisted loads input");
          PassReport report;
          auto info = loop_versioning_licm_pass_run_on_function(
              fn, {}, &report);
          expect(info.versioned_loop_count == 1u);
          expect(info.hoisted_load_count == 2u);
          expect(has_report_key(report, "hoisted_load", 2u));
          expect(count_instructions_with_tag(
                     fn->definition(),
                     DerivedInstructionTag::RESOURCE_READ) == 4u);
          expect(count_instructions_with_tag(
                     fn->definition(),
                     DerivedInstructionTag::RESOURCE_WRITE) == 2u);
          expect_module_restructures(module, fn,
                                     "multiple hoisted loads restructure");
      };

    "loop_versioning_licm_preserves_conditional_read"_test = [] {
        for (auto with_unconditional_read : {false, true}) {
            Module module;
            auto *u32 = Type::of<uint32_t>();
            auto *fn = module.create_callable(nullptr);
            auto *buffer = fn->create_resource_argument(Type::buffer(u32));
            auto *n = fn->create_value_argument(u32);
            auto *k = fn->create_value_argument(u32);
            auto *m = fn->create_value_argument(u32);
            auto *zero = module.create_constant_zero(u32);
            auto *one = module.create_constant_one(u32);
            auto *preheader = fn->create_body_block();
            auto *header = fn->create_basic_block();
            auto *body = fn->create_basic_block();
            auto *guard = fn->create_basic_block();
            auto *read_block = fn->create_basic_block();
            auto *latch = fn->create_basic_block();
            auto *exit = fn->create_basic_block();
            XIRBuilder b;
            b.set_insertion_point(preheader);
            b.br(header);
            b.set_insertion_point(header);
            auto *i = b.phi(u32);
            auto *in_loop = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {i, n});
            b.cond_br(in_loop, body, exit);
            b.set_insertion_point(body);
            b.br(guard);
            b.set_insertion_point(guard);
            Value *otherwise = zero;
            if (with_unconditional_read) {
                otherwise = b.call(u32, ResourceReadOp::BUFFER_READ, {buffer, m});
            }
            // The buffer may have only n elements. The disjointness check
            // must not bypass this guard when k is out of bounds.
            auto *in_bounds = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {k, n});
            b.cond_br(in_bounds, read_block, latch);
            b.set_insertion_point(read_block);
            auto *read = b.call(u32, ResourceReadOp::BUFFER_READ, {buffer, k});
            b.br(latch);
            b.set_insertion_point(latch);
            auto *value = b.phi(u32, {{otherwise, guard}, {read, read_block}});
            b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, i, value});
            auto *next = b.call(u32, ArithmeticOp::BINARY_ADD, {i, one});
            b.br(header);
            i->add_incoming(zero, preheader);
            i->add_incoming(next, latch);
            b.set_insertion_point(exit);
            b.return_void();
            expect_module_valid(module, "guarded read versioning input");

            auto info = loop_versioning_licm_pass_run_on_function(fn);
            auto expected_hoists = with_unconditional_read ? 1u : 0u;
            expect(info.versioned_loop_count == expected_hoists);
            expect(info.hoisted_load_count == expected_hoists);
            auto guarded_read_count = 0u;
            fn->definition()->traverse_instructions([&](Instruction *inst) noexcept {
                if (inst->isa<ResourceReadInst>() && inst->operand(1u) == k) {
                    guarded_read_count++;
                    // Both the original and any clone must keep the bounds
                    // check, not merely a conditional predecessor.
                    auto *block = inst->parent_block();
                    auto guarded = false;
                    block->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
                        auto *term = pred->terminator();
                        if (term->isa<ConditionalBranchInst>()) {
                            auto *branch = static_cast<ConditionalBranchInst *>(term);
                            auto *cond = branch->condition();
                            if (branch->true_block() == block && cond->isa<ArithmeticInst>()) {
                                auto *cmp = static_cast<ArithmeticInst *>(cond);
                                guarded |= cmp->op() == ArithmeticOp::BINARY_LESS &&
                                           cmp->operand(0u) == k && cmp->operand(1u) == n;
                            }
                        }
                    });
                    expect(guarded);
                }
            });
            expect(guarded_read_count == 1u + expected_hoists);
            expect_module_valid(module, "guarded read versioning output");
        }
    };

      "loop_versioning_licm_refuses_barrier_divergent_index"_test = [] {
        Module module;
        auto *fn = module.create_callable(nullptr);
        auto *buffer =
            fn->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        auto *n_arg = fn->create_value_argument(Type::of<uint32_t>());
        auto *preheader = fn->create_body_block();
        auto *header = fn->create_basic_block();
        auto *body = fn->create_basic_block();
        auto *latch = fn->create_basic_block();
        auto *exit = fn->create_basic_block();
        auto *zero = module.create_constant_zero(Type::of<uint32_t>());
        auto *one = module.create_constant_one(Type::of<uint32_t>());
        XIRBuilder b;
        b.set_insertion_point(preheader);
        auto *lane_id = module.create_warp_lane_id();
        auto *k = b.call(Type::of<uint32_t>(),
                         ArithmeticOp::BINARY_ADD,
                         {lane_id, zero});
        b.br(header);
        b.set_insertion_point(header);
        auto *i_phi = b.phi(Type::of<uint32_t>());
        auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                           {i_phi, n_arg});
        b.cond_br(cmp, body, exit);
        b.set_insertion_point(body);
        auto *read = b.call(Type::of<uint32_t>(),
                            ResourceReadOp::BUFFER_READ,
                            {buffer, k});
        auto *write = b.call(ResourceWriteOp::BUFFER_WRITE,
                             {buffer, i_phi, read});
        static_cast<void>(write);
        auto *barrier = b.synchronize_block();
        static_cast<void>(barrier);
        b.br(latch);
        b.set_insertion_point(latch);
        auto *i_next = b.call(Type::of<uint32_t>(),
                              ArithmeticOp::BINARY_ADD,
                              {i_phi, one});
        b.br(header);
        i_phi->add_incoming(zero, preheader);
        i_phi->add_incoming(i_next, latch);
        b.set_insertion_point(exit);
        b.return_void();
        expect_module_valid(module, "barrier versioning input");
        auto *preheader_term = preheader->terminator();
        PassReport report;
        auto info = loop_versioning_licm_pass_run_on_function(
            fn, {}, &report);
        expect(!info.changed());
        expect(info.versioned_loop_count == 0u);
        expect(info.hoisted_load_count == 0u);
        expect(has_report_key(report, "versioned_loop", 0u));
        expect(has_report_key(report, "hoisted_load", 0u));
        expect(preheader->terminator() == preheader_term);
        expect_module_valid(module, "barrier divergence unchanged");
    };
}

// ---------------------------------------------------------------------------
// loop_nest_opts
// ---------------------------------------------------------------------------

void reg_loop_nest_opts() {
    "loop_nest_opts_flatten_constant_2d_loop"_test = [] {
        Module module;
        auto *fn = module.create_callable(nullptr);
        auto *buffer =
            fn->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        auto fx = make_nested_loop_fixture(module, fn, 4u, 8u);
        auto *itype = Type::of<uint32_t>();
        auto *eight = make_int_constant(module, itype, 8);
        auto *zero = module.create_constant_zero(itype);
        XIRBuilder b;
        b.set_insertion_point(fx.inner_body->terminator()->prev());
        auto *mul = b.call(itype, ArithmeticOp::BINARY_MUL,
                           {fx.outer_phi, eight});
        auto *idx = b.call(itype, ArithmeticOp::BINARY_ADD,
                           {mul, fx.inner_phi});
        auto *write = b.call(ResourceWriteOp::BUFFER_WRITE,
                             {buffer, idx, zero});
        static_cast<void>(write);
        expect_module_valid(module, "flatten input");
        LoopNestOptsOptions options;
        options.enable_flatten = true;
        PassReport report;
        auto info = loop_nest_opts_pass_run_on_function(fn, options, &report);
        expect(info.flattened_loop_nest_count == 1u);
        expect(info.interchanged_loop_nest_count == 0u);
        expect(info.unroll_and_jammed_loop_count == 0u);
        expect(info.distributed_loop_count == 0u);
        expect(has_report_key(report, "flattened_loop_nest", 1u));
        expect(has_report_key(report, "interchanged_loop_nest", 0u));
        expect(has_report_key(report, "unroll_and_jammed_loop", 0u));
        expect(has_report_key(report, "distributed_loop", 0u));
        expect(count_conditional_branches(fn->definition()) == 1u);
        expect(count_phi_instructions(fn->definition()) == 1u);
        auto *bound = fx.outer_cmp->operand(1u);
        expect(bound->isa<Constant>());
        if (bound->isa<Constant>()) {
            expect(static_cast<Constant *>(bound)->as<uint32_t>() == 32u);
        }
        ResourceWriteInst *remaining_write = nullptr;
        fn->definition()->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->isa<ResourceWriteInst>()) {
                remaining_write = static_cast<ResourceWriteInst *>(inst);
            }
        });
        expect(remaining_write != nullptr);
        if (remaining_write != nullptr) {
            expect(remaining_write->operand(1u) == fx.outer_phi);
        }
        expect_module_restructures(module, fn, "flatten restructure");
    };

    "loop_nest_opts_flatten_rejects_independent_iv_use"_test = [] {
        Module module;
        auto *fn = module.create_callable(nullptr);
        auto *buffer =
            fn->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        auto fx = make_nested_loop_fixture(module, fn, 4u, 8u);
        auto *itype = Type::of<uint32_t>();
        auto *eight = make_int_constant(module, itype, 8);
        auto *zero = module.create_constant_zero(itype);
        XIRBuilder b;
        b.set_insertion_point(fx.inner_body->terminator()->prev());
        auto *mul = b.call(itype, ArithmeticOp::BINARY_MUL,
                           {fx.outer_phi, eight});
        auto *idx = b.call(itype, ArithmeticOp::BINARY_ADD,
                           {mul, fx.inner_phi});
        auto *write = b.call(ResourceWriteOp::BUFFER_WRITE,
                             {buffer, idx, zero});
        auto *independent = b.call(ResourceWriteOp::BUFFER_WRITE,
                                   {buffer, fx.outer_phi, zero});
        static_cast<void>(write);
        static_cast<void>(independent);
        expect_module_valid(module, "flatten reject input");
        LoopNestOptsOptions options;
        options.enable_flatten = true;
        PassReport report;
        auto info = loop_nest_opts_pass_run_on_function(fn, options, &report);
        expect(!info.changed());
        expect(info.flattened_loop_nest_count == 0u);
        expect(has_report_key(report, "flattened_loop_nest", 0u));
        expect(count_conditional_branches(fn->definition()) == 2u);
        expect_module_valid(module, "flatten reject unchanged");
    };

    "loop_nest_opts_interchange_coalescing"_test = [] {
        Module module;
        auto *fn = module.create_callable(nullptr);
        auto *buffer =
            fn->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        auto fx = make_nested_loop_fixture(module, fn, 4u, 8u);
        auto *itype = Type::of<uint32_t>();
        auto *sixteen = make_int_constant(module, itype, 16);
        auto *zero = module.create_constant_zero(itype);
        XIRBuilder b;
        b.set_insertion_point(fx.inner_body->terminator()->prev());
        auto *mul = b.call(itype, ArithmeticOp::BINARY_MUL,
                           {fx.inner_phi, sixteen});
        auto *idx = b.call(itype, ArithmeticOp::BINARY_ADD,
                           {mul, fx.outer_phi});
        auto *write = b.call(ResourceWriteOp::BUFFER_WRITE,
                             {buffer, idx, zero});
        static_cast<void>(write);
        expect_module_valid(module, "interchange input");
        LoopNestOptsOptions options;
        options.enable_flatten = false;
        options.enable_interchange = true;
        PassReport report;
        auto info = loop_nest_opts_pass_run_on_function(fn, options, &report);
        expect(info.interchanged_loop_nest_count == 1u);
        expect(info.flattened_loop_nest_count == 0u);
        expect(has_report_key(report, "interchanged_loop_nest", 1u));
        expect(has_report_key(report, "flattened_loop_nest", 0u));
        auto *outer_bound = fx.outer_cmp->operand(1u);
        auto *inner_bound = fx.inner_cmp->operand(1u);
        expect(outer_bound->isa<Constant>());
        expect(inner_bound->isa<Constant>());
        if (outer_bound->isa<Constant>() && inner_bound->isa<Constant>()) {
            expect(static_cast<Constant *>(outer_bound)->as<uint32_t>() == 8u);
            expect(static_cast<Constant *>(inner_bound)->as<uint32_t>() == 4u);
        }
        // The original `j * 16 + i` index becomes `i * 16 + j`.
        auto mul_uses_outer = mul->operand(0u) == fx.outer_phi ||
                              mul->operand(1u) == fx.outer_phi;
        expect(mul_uses_outer);
        auto add_uses_inner = idx->operand(0u) == fx.inner_phi ||
                              idx->operand(1u) == fx.inner_phi;
        expect(add_uses_inner);
        expect_module_restructures(module, fn, "interchange restructure");
    };

    "loop_nest_opts_unroll_and_jam_outer"_test = [] {
        Module module;
        auto *fn = module.create_callable(nullptr);
        auto *buffer =
            fn->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        auto fx = make_nested_loop_fixture(module, fn, 4u, 8u);
        auto *itype = Type::of<uint32_t>();
        auto *eight = make_int_constant(module, itype, 8);
        XIRBuilder b;
        b.set_insertion_point(fx.inner_body->terminator()->prev());
        auto *mul = b.call(itype, ArithmeticOp::BINARY_MUL,
                           {fx.outer_phi, eight});
        auto *idx = b.call(itype, ArithmeticOp::BINARY_ADD,
                           {mul, fx.inner_phi});
        auto *read = b.call(Type::of<uint32_t>(),
                            ResourceReadOp::BUFFER_READ,
                            {buffer, idx});
        auto *write = b.call(ResourceWriteOp::BUFFER_WRITE,
                             {buffer, idx, read});
        static_cast<void>(write);
        expect_module_valid(module, "unroll-and-jam input");
        LoopNestOptsOptions options;
        options.enable_flatten = false;
        options.enable_interchange = false;
        options.enable_unroll_and_jam = true;
        options.unroll_and_jam_factor = 2u;
        PassReport report;
        auto info = loop_nest_opts_pass_run_on_function(fn, options, &report);
        expect(info.unroll_and_jammed_loop_count == 1u);
        expect(info.flattened_loop_nest_count == 0u);
        expect(has_report_key(report, "unroll_and_jammed_loop", 1u));
        expect(has_report_key(report, "flattened_loop_nest", 0u));
        expect(count_instructions_with_tag(
                   fn->definition(),
                   DerivedInstructionTag::RESOURCE_READ) == 2u);
        expect(count_instructions_with_tag(
                   fn->definition(),
                   DerivedInstructionTag::RESOURCE_WRITE) == 2u);
        expect(count_arithmetic_op(fn->definition(),
                                   ArithmeticOp::BINARY_MUL) == 2u);
        auto *stride = fx.outer_inc->operand(0u) == fx.outer_phi ?
                           fx.outer_inc->operand(1u) :
                           fx.outer_inc->operand(0u);
        expect(stride->isa<Constant>());
        if (stride->isa<Constant>()) {
            expect(static_cast<Constant *>(stride)->as<uint32_t>() == 2u);
        }
        auto has_offset_add = false;
        for (auto *inst : fx.inner_body->instructions()) {
            if (!inst->isa<ArithmeticInst>()) { continue; }
            auto *arith = static_cast<ArithmeticInst *>(inst);
            if (arith->op() != ArithmeticOp::BINARY_ADD) { continue; }
            auto *lhs = arith->operand(0u);
            auto *rhs = arith->operand(1u);
            if ((lhs == fx.outer_phi && rhs->isa<Constant>() &&
                 static_cast<Constant *>(rhs)->as<uint32_t>() == 1u) ||
                (rhs == fx.outer_phi && lhs->isa<Constant>() &&
                 static_cast<Constant *>(lhs)->as<uint32_t>() == 1u)) {
                has_offset_add = true;
            }
        }
        expect(has_offset_add);
        expect_module_restructures(module, fn, "unroll-and-jam restructure");
    };

    "loop_nest_opts_distribute_independent_noalias_streams"_test = [] {
        auto run_case = [](bool alias_streams) {
            Module module;
            auto *fn = module.create_callable(nullptr);
            auto *n_arg = fn->create_value_argument(Type::of<uint32_t>());
            auto *inc_a = fn->create_value_argument(Type::of<uint32_t>());
            auto *inc_b = fn->create_value_argument(Type::of<uint32_t>());
            auto *preheader = fn->create_body_block();
            auto *header = fn->create_basic_block();
            auto *body = fn->create_basic_block();
            auto *latch = fn->create_basic_block();
            auto *exit = fn->create_basic_block();
            auto *itype = Type::of<uint32_t>();
            auto *zero = module.create_constant_zero(itype);
            auto *one = module.create_constant_one(itype);
            auto *array_type = Type::array(itype, 16u);
            XIRBuilder b;
            b.set_insertion_point(preheader);
            auto *alloca_a = b.alloca_local(array_type);
            auto *alloca_b = b.alloca_local(array_type);
            b.br(header);
            b.set_insertion_point(header);
            auto *i_phi = b.phi(itype);
            auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                               {i_phi, n_arg});
            b.cond_br(cmp, body, exit);
            b.set_insertion_point(body);
            auto *gep_a = b.gep(itype, alloca_a, {i_phi});
            auto *load_a = b.load(itype, gep_a);
            auto *add_a = b.call(itype, ArithmeticOp::BINARY_ADD,
                                 {load_a, inc_a});
            auto *store_a = b.store(gep_a, add_a);
            static_cast<void>(store_a);
            auto *gep_b = b.gep(itype,
                                alias_streams ? alloca_a : alloca_b,
                                {i_phi});
            auto *load_b = b.load(itype, gep_b);
            auto *add_b = b.call(itype, ArithmeticOp::BINARY_ADD,
                                 {load_b, inc_b});
            auto *store_b = b.store(gep_b, add_b);
            static_cast<void>(store_b);
            b.br(latch);
            b.set_insertion_point(latch);
            auto *i_next = b.call(itype, ArithmeticOp::BINARY_ADD,
                                  {i_phi, one});
            b.br(header);
            i_phi->add_incoming(zero, preheader);
            i_phi->add_incoming(i_next, latch);
            b.set_insertion_point(exit);
            b.return_void();
            expect_module_valid(module, "distribute input");
            LoopNestOptsOptions options;
            options.enable_flatten = false;
            options.enable_interchange = false;
            options.enable_unroll_and_jam = false;
            options.enable_distribute = true;
            options.distribute_reg_pressure_threshold_32b = 4u;
            PassReport report;
            auto info = loop_nest_opts_pass_run_on_function(fn, options, &report);
            if (alias_streams) {
                expect(!info.changed());
                expect(info.distributed_loop_count == 0u);
                expect(has_report_key(report, "distributed_loop", 0u));
                expect(count_conditional_branches(fn->definition()) == 1u);
                expect_module_valid(module, "distribute alias unchanged");
                return;
            }
            expect(info.distributed_loop_count == 1u);
            expect(has_report_key(report, "distributed_loop", 1u));
            expect(count_conditional_branches(fn->definition()) == 2u);
            expect(count_phi_instructions(fn->definition()) == 2u);
            expect_module_restructures(module, fn, "distribute restructure");
        };
          run_case(false);
          run_case(true);
      };

      "loop_nest_opts_interchange_rejects_32bit_wrap"_test = [] {
          Module module;
          auto *fn = module.create_callable(nullptr);
          auto *buffer =
              fn->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
          auto fx = make_nested_loop_fixture(module, fn, 65537u, 65536u);
          auto *itype = Type::of<uint32_t>();
          auto *stride = make_int_constant(module, itype, 65536);
          auto *zero = module.create_constant_zero(itype);
          XIRBuilder b;
          b.set_insertion_point(fx.inner_body->terminator()->prev());
          auto *mul = b.call(itype, ArithmeticOp::BINARY_MUL,
                             {fx.inner_phi, stride});
          auto *idx = b.call(itype, ArithmeticOp::BINARY_ADD,
                             {mul, fx.outer_phi});
          auto *write = b.call(ResourceWriteOp::BUFFER_WRITE,
                               {buffer, idx, zero});
          static_cast<void>(write);
          expect_module_valid(module, "interchange wrap input");
          LoopNestOptsOptions options;
          options.enable_flatten = false;
          options.enable_interchange = true;
          options.enable_unroll_and_jam = false;
          options.enable_distribute = false;
          PassReport report;
          auto info = loop_nest_opts_pass_run_on_function(
              fn, options, &report);
          expect(!info.changed());
          expect(info.interchanged_loop_nest_count == 0u);
          expect(has_report_key(report, "interchanged_loop_nest", 0u));
          expect_module_valid(module, "interchange wrap unchanged");
      };

      "loop_nest_opts_distribute_volatile_rejected"_test = [] {
          Module module;
          auto *fn = module.create_callable(nullptr);
          auto *buffer_a =
              fn->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
          auto *buffer_b =
              fn->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
          auto *n_arg = fn->create_value_argument(Type::of<uint32_t>());
          auto *inc_a = fn->create_value_argument(Type::of<uint32_t>());
          auto *inc_b = fn->create_value_argument(Type::of<uint32_t>());
          auto *preheader = fn->create_body_block();
          auto *header = fn->create_basic_block();
          auto *body = fn->create_basic_block();
          auto *latch = fn->create_basic_block();
          auto *exit = fn->create_basic_block();
          auto *itype = Type::of<uint32_t>();
          auto *zero = module.create_constant_zero(itype);
          auto *one = module.create_constant_one(itype);
          XIRBuilder b;
          b.set_insertion_point(preheader);
          b.br(header);
          b.set_insertion_point(header);
          auto *i_phi = b.phi(itype);
          auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                             {i_phi, n_arg});
          b.cond_br(cmp, body, exit);
          b.set_insertion_point(body);
          auto *read_a = b.call(itype, ResourceReadOp::BUFFER_READ,
                                {buffer_a, i_phi});
          auto *add_a = b.call(itype, ArithmeticOp::BINARY_ADD,
                               {read_a, inc_a});
          static_cast<void>(b.call(ResourceWriteOp::BUFFER_WRITE,
                                   {buffer_a, i_phi, add_a}));
          auto *read_b = b.call(itype, ResourceReadOp::BUFFER_VOLATILE_READ,
                                {buffer_b, i_phi});
          auto *add_b = b.call(itype, ArithmeticOp::BINARY_ADD,
                               {read_b, inc_b});
          static_cast<void>(b.call(ResourceWriteOp::BUFFER_VOLATILE_WRITE,
                                   {buffer_b, i_phi, add_b}));
          b.br(latch);
          b.set_insertion_point(latch);
          auto *i_next = b.call(itype, ArithmeticOp::BINARY_ADD,
                                {i_phi, one});
          b.br(header);
          i_phi->add_incoming(zero, preheader);
          i_phi->add_incoming(i_next, latch);
          b.set_insertion_point(exit);
          b.return_void();
          expect_module_valid(module, "distribute volatile");
          LoopNestOptsOptions options;
          options.enable_flatten = false;
          options.enable_interchange = false;
          options.enable_unroll_and_jam = false;
          options.enable_distribute = true;
          options.distribute_reg_pressure_threshold_32b = 1u;
          PassReport report;
          auto info = loop_nest_opts_pass_run_on_function(
              fn, options, &report);
          expect(!info.changed());
          expect(info.distributed_loop_count == 0u);
          expect(has_report_key(report, "distributed_loop", 0u));
          expect(count_conditional_branches(fn->definition()) == 1u);
          expect_module_valid(module, "distribute volatile unchanged");
      };

      "loop_nest_opts_flatten_shared_cmp_safe"_test = [] {
          Module module;
          auto *fn = module.create_callable(nullptr);
          auto *buffer =
              fn->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
          auto fx = make_nested_loop_fixture(module, fn, 4u, 8u);
          auto *itype = Type::of<uint32_t>();
          auto *zero = module.create_constant_zero(itype);
          XIRBuilder b;
          b.set_insertion_point(fx.outer_cmp);
          auto *shared_sel = b.call(itype, ArithmeticOp::SELECT,
                                    {fx.outer_phi, zero, fx.outer_cmp});
          b.set_insertion_point(fx.inner_body->terminator()->prev());
          static_cast<void>(b.call(ResourceWriteOp::BUFFER_WRITE,
                                   {buffer, fx.inner_phi, shared_sel}));
          expect_module_valid(module, "flatten shared cmp input");
          LoopNestOptsOptions options;
          options.enable_flatten = true;
          options.enable_interchange = false;
          options.enable_unroll_and_jam = false;
          options.enable_distribute = false;
          PassReport report;
          auto info = loop_nest_opts_pass_run_on_function(
              fn, options, &report);
          expect(!info.changed());
          expect(info.flattened_loop_nest_count == 0u);
          expect(has_report_key(report, "flattened_loop_nest", 0u));
          expect_module_valid(module, "flatten shared cmp unchanged");
      };
  }

  // ---------------------------------------------------------------------------
  // Part B fail-closed behavior
// ---------------------------------------------------------------------------

void reg_advanced_loops_part_b_fail_closed() {
    "advanced_loops_part_b_reject_structured_and_coroutine"_test = [] {
        Module module;
        auto *plain = module.create_callable(Type::of<uint32_t>());
        BasicBlock *preheader = nullptr;
        BasicBlock *header = nullptr;
        BasicBlock *guard = nullptr;
        BasicBlock *body = nullptr;
        BasicBlock *latch = nullptr;
        BasicBlock *exit = nullptr;
        ConditionalBranchInst *guard_branch = nullptr;
        populate_plain_guard_loop(module, plain, preheader, header,
                                  guard, body, latch, exit, guard_branch);
        auto *structured = module.create_callable(nullptr);
        auto *structured_body = structured->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(structured_body);
        auto *if_inst = b.if_(module.create_constant_one(Type::of<bool>()));
        auto *true_block = if_inst->create_true_block();
        auto *false_block = if_inst->create_false_block();
        auto *merge = if_inst->create_merge_block();
        b.set_insertion_point(true_block);
        b.br(merge);
        b.set_insertion_point(false_block);
        b.br(merge);
        b.set_insertion_point(merge);
        b.return_void();
        auto *coro = module.create_callable(nullptr);
        auto *coro_body = coro->create_body_block();
        b.set_insertion_point(coro_body);
        auto *frame = module.create_undefined(Type::of<uint64_t>());
        auto *suspend = b.coro_suspend(0u, "suspend", frame);
        static_cast<void>(suspend);
        auto initial_branch = preheader->terminator();
        expect(!loop_idiom_pass_run_on_module(&module).changed());
        expect(preheader->terminator() == initial_branch);
        expect(!loop_versioning_licm_pass_run_on_module(&module).changed());
        expect(preheader->terminator() == initial_branch);
        LoopNestOptsOptions nest_options;
        nest_options.enable_flatten = true;
        nest_options.enable_interchange = true;
        nest_options.enable_unroll_and_jam = true;
        nest_options.enable_distribute = true;
        expect(!loop_nest_opts_pass_run_on_module(&module, nest_options)
                    .changed());
        expect(preheader->terminator() == initial_branch);
        // Function-level coroutine rejection is fail-closed as well.
        expect(!loop_idiom_pass_run_on_function(coro).changed());
        expect(!loop_versioning_licm_pass_run_on_function(coro).changed());
        expect(!loop_nest_opts_pass_run_on_function(coro, nest_options)
                    .changed());
        expect(coro_body->terminator() == suspend);
        expect(structured_body->terminator() == if_inst);
        // Null entries are total and still populate the report keys.
        PassReport idiom_report;
        expect(!loop_idiom_pass_run_on_module(
                    nullptr, {}, &idiom_report)
                    .changed());
        expect(idiom_report.entries().size() == 3u);
        expect(has_report_key(idiom_report, "popcount_idiom", 0u));
        expect(has_report_key(idiom_report, "ctz_idiom", 0u));
        expect(has_report_key(idiom_report, "collapsed_reduction", 0u));
        PassReport licm_report;
        expect(!loop_versioning_licm_pass_run_on_module(
                    nullptr, {}, &licm_report)
                    .changed());
        expect(licm_report.entries().size() == 2u);
        expect(has_report_key(licm_report, "versioned_loop", 0u));
        expect(has_report_key(licm_report, "hoisted_load", 0u));
        PassReport nest_report;
        expect(!loop_nest_opts_pass_run_on_module(
                    nullptr, {}, &nest_report)
                    .changed());
        expect(nest_report.entries().size() == 4u);
        expect(has_report_key(nest_report, "flattened_loop_nest", 0u));
        expect(has_report_key(nest_report, "interchanged_loop_nest", 0u));
        expect(has_report_key(nest_report, "unroll_and_jammed_loop", 0u));
        expect(has_report_key(nest_report, "distributed_loop", 0u));
    };
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    reg_loop_unswitch_advanced();
    reg_loop_sink();
    reg_loop_predication();
    reg_advanced_loop_fail_closed();
    reg_loop_idiom();
    reg_loop_versioning_licm();
    reg_loop_nest_opts();
    reg_advanced_loops_part_b_fail_closed();
    return 0;
}
