// Test for XIR plain-CFG loop canonicalization (loop_simplify + lcssa).
// This test covers:
// - multi-preheader splitting with differing and identical PHI values
// - conditional outside predecessor preheader split
// - multi-latch merging with a latch PHI
// - non-dedicated exit block splitting with exit PHI creation
// - nested loops canonicalized outer-to-inner
// - raw multi-way branch (IndexedBranchInst) duplicate-target edge retargeting
// - structured CFG fail-closed behavior
// - strict idempotence and SPIR-V restructure_cfg round-trip
// - LCSSA single-exit, PHI reuse, multi-exit merge PHI, nested inner-to-outer

#include "ut/ut.hpp"

#include <luisa/xir/builder.h>
#include <luisa/xir/module.h>
#include <luisa/xir/verifier.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/lcssa.h>
#include <luisa/xir/passes/loop_simplify.h>
#include <luisa/xir/passes/reg2mem.h>
#include <luisa/xir/passes/restructure_cfg.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

void expect_valid(Module &m) noexcept {
    auto verification = xir_verify_module(&m);
    expect(verification.succeeded())
        << (verification.errors.empty() ? "unknown XIR verification error" :
                                          verification.errors.front().message.c_str());
}

[[nodiscard]] bool has_predecessor(BasicBlock *block, BasicBlock *pred) noexcept {
    auto found = false;
    block->traverse_predecessors(false, [&](BasicBlock *p) noexcept {
        if (p == pred) { found = true; }
    });
    return found;
}

[[nodiscard]] size_t predecessor_count(BasicBlock *block) noexcept {
    auto count = size_t{0u};
    block->traverse_predecessors(false, [&](BasicBlock *) noexcept { ++count; });
    return count;
}

// Finds the unique out-of-loop predecessor of `header` that is outside
// `loop_blocks` and branches only to `header` (the canonical preheader).
[[nodiscard]] BasicBlock *find_preheader(BasicBlock *header,
                                         const luisa::vector<BasicBlock *> &loop_blocks) noexcept {
    auto contains_in_loop = [&](BasicBlock *b) noexcept {
        if (b == header) { return true; }
        for (auto *block : loop_blocks) {
            if (block == b) { return true; }
        }
        return false;
    };
    BasicBlock *candidate = nullptr;
    auto outside_count = 0u;
    header->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
        if (contains_in_loop(pred)) { return; }
        candidate = pred;
        ++outside_count;
    });
    if (outside_count != 1u || candidate == nullptr || !candidate->is_terminated()) {
        return nullptr;
    }
    auto *term = candidate->terminator();
    if (!term->isa<BranchInst>()) { return nullptr; }
    return static_cast<BranchInst *>(term)->target_block() == header ? candidate : nullptr;
}

struct SimpleLoop {
    KernelFunction *kernel;
    BasicBlock *entry;
    BasicBlock *header;
    BasicBlock *latch;
    BasicBlock *exit;
    PhiInst *phi;
    ArithmeticInst *increment;
    ArithmeticInst *condition;
};

[[nodiscard]] SimpleLoop make_simple_plain_loop(Module &m) noexcept {
    SimpleLoop loop{};
    loop.kernel = m.create_kernel();
    auto *def = loop.kernel->definition();
    loop.entry = loop.kernel->create_body_block();
    loop.header = def->create_basic_block();
    loop.latch = def->create_basic_block();
    loop.exit = def->create_basic_block();
    auto *zero = m.create_constant_zero(Type::of<uint32_t>());
    auto *one = m.create_constant_one(Type::of<uint32_t>());
    uint32_t bound_value = 4u;
    auto *bound = m.create_constant(Type::of<uint32_t>(), &bound_value);
    XIRBuilder b;
    b.set_insertion_point(loop.entry);
    b.br(loop.header);
    b.set_insertion_point(loop.header);
    loop.phi = b.phi(Type::of<uint32_t>());
    loop.condition = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                            {loop.phi, bound});
    b.cond_br(loop.condition, loop.latch, loop.exit);
    b.set_insertion_point(loop.latch);
    loop.increment = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                            {loop.phi, one});
    b.br(loop.header);
    b.set_insertion_point(loop.exit);
    b.return_void();
    loop.phi->add_incoming(zero, loop.entry);
    loop.phi->add_incoming(loop.increment, loop.latch);
    return loop;
}

}// namespace

int main() {

    "loop_simplify_multi_preheader_splitting"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *def = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *left = def->create_basic_block();
        auto *right = def->create_basic_block();
        auto *header = def->create_basic_block();
        auto *latch = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *zero = m.create_constant_zero(Type::of<uint32_t>());
        auto *one = m.create_constant_one(Type::of<uint32_t>());
        uint32_t bound_value = 8u;
        auto *bound = m.create_constant(Type::of<uint32_t>(), &bound_value);
        auto *flag = kernel->create_value_argument(Type::of<bool>());
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(left);
        b.set_insertion_point(left);
        b.cond_br(flag, right, header);
        b.set_insertion_point(right);
        b.br(header);
        b.set_insertion_point(header);
        auto *phi = b.phi(Type::of<uint32_t>());
        auto *cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {phi, bound});
        b.cond_br(cond, latch, exit);
        b.set_insertion_point(latch);
        auto *next = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {phi, one});
        b.br(header);
        b.set_insertion_point(exit);
        b.return_void();
        phi->add_incoming(zero, left);
        phi->add_incoming(one, right);
        phi->add_incoming(next, latch);
        expect_valid(m);

        auto info = loop_simplify_pass_run_on_function(kernel);
        expect(info.changed());
        expect(info.preheader_inserted_count == 1u);
        expect(info.latch_inserted_count == 0u);
        expect(info.dedicated_exit_inserted_count == 0u);
        auto *preheader = find_preheader(header, {latch});
        expect(preheader != nullptr);
        if (preheader != nullptr) {
            expect(predecessor_count(preheader) == 2u);
            expect(has_predecessor(preheader, left));
            expect(has_predecessor(preheader, right));
            // left still retains its other edge to `right`.
            auto *left_term = static_cast<ConditionalBranchInst *>(left->terminator());
            expect(left_term->true_block() == right);
            expect(left_term->false_block() == preheader);
            // Header PHI now has one outside entry from the preheader and the
            // latch entry.
            expect(phi->incoming_count() == 2u);
            auto saw_preheader = false;
            auto saw_latch = false;
            for (auto i = 0u; i < phi->incoming_count(); ++i) {
                auto incoming = phi->incoming(i);
                if (incoming.block == preheader) { saw_preheader = true; }
                if (incoming.block == latch) { saw_latch = true; }
            }
            expect(saw_preheader && saw_latch);
            // The differing outside values are merged by a preheader PHI.
            auto *preheader_phi = static_cast<PhiInst *>(preheader->instructions().front());
            expect(preheader_phi->isa<PhiInst>());
            expect(preheader_phi->incoming_count() == 2u);
            Value *header_phi_value = nullptr;
            for (auto i = 0u; i < phi->incoming_count(); ++i) {
                if (phi->incoming(i).block == preheader) {
                    header_phi_value = phi->incoming(i).value;
                }
            }
            expect(header_phi_value == preheader_phi);
        }
        expect_valid(m);
        auto second = loop_simplify_pass_run_on_function(kernel);
        expect(!second.changed());
    };

    "loop_simplify_preheader_identical_values_skip_phi"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *def = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *left = def->create_basic_block();
        auto *right = def->create_basic_block();
        auto *header = def->create_basic_block();
        auto *latch = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *zero = m.create_constant_zero(Type::of<uint32_t>());
        auto *one = m.create_constant_one(Type::of<uint32_t>());
        auto *flag = kernel->create_value_argument(Type::of<bool>());
        auto *bound = m.create_constant_one(Type::of<uint32_t>());
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(left);
        b.set_insertion_point(left);
        b.cond_br(flag, right, header);
        b.set_insertion_point(right);
        b.br(header);
        b.set_insertion_point(header);
        auto *phi = b.phi(Type::of<uint32_t>());
        auto *cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {phi, bound});
        b.cond_br(cond, latch, exit);
        b.set_insertion_point(latch);
        auto *next = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {phi, one});
        b.br(header);
        b.set_insertion_point(exit);
        b.return_void();
        phi->add_incoming(zero, left);
        phi->add_incoming(zero, right);
        phi->add_incoming(next, latch);
        expect_valid(m);

        auto info = loop_simplify_pass_run_on_function(kernel);
        expect(info.preheader_inserted_count == 1u);
        auto *preheader = find_preheader(header, {latch});
        expect(preheader != nullptr);
        if (preheader != nullptr) {
            // Identical outside values do not need a new preheader PHI.
            auto has_phi = false;
            for (auto *inst : preheader->instructions()) {
                has_phi = has_phi || inst->isa<PhiInst>();
            }
            expect(!has_phi);
            expect(phi->incoming_count() == 2u);
            Value *outside_value = nullptr;
            for (auto i = 0u; i < phi->incoming_count(); ++i) {
                if (phi->incoming(i).block == preheader) {
                    outside_value = phi->incoming(i).value;
                }
            }
            expect(outside_value == zero);
        }
        expect_valid(m);
        expect(!loop_simplify_pass_run_on_function(kernel).changed());
    };

    "loop_simplify_conditional_predecessor_preheader"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *def = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *header = def->create_basic_block();
        auto *latch = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *zero = m.create_constant_zero(Type::of<uint32_t>());
        auto *one = m.create_constant_one(Type::of<uint32_t>());
        auto *bound = m.create_constant_one(Type::of<uint32_t>());
        auto *flag = kernel->create_value_argument(Type::of<bool>());
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(flag, header, exit);
        b.set_insertion_point(header);
        auto *phi = b.phi(Type::of<uint32_t>());
        auto *cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {phi, bound});
        b.cond_br(cond, latch, exit);
        b.set_insertion_point(latch);
        auto *next = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {phi, one});
        b.br(header);
        b.set_insertion_point(exit);
        b.return_void();
        phi->add_incoming(zero, entry);
        phi->add_incoming(next, latch);
        expect_valid(m);

        auto info = loop_simplify_pass_run_on_function(kernel);
        expect(info.preheader_inserted_count == 1u);
        auto *preheader = find_preheader(header, {latch});
        expect(preheader != nullptr);
        if (preheader != nullptr) {
            auto *entry_term = static_cast<ConditionalBranchInst *>(entry->terminator());
            expect(entry_term->true_block() == preheader);
            expect(entry_term->false_block() == exit);
        }
        expect_valid(m);
        expect(!loop_simplify_pass_run_on_function(kernel).changed());
    };

    "loop_simplify_multi_latch_merging"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *def = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *header = def->create_basic_block();
        auto *split = def->create_basic_block();
        auto *latch1 = def->create_basic_block();
        auto *latch2 = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *zero = m.create_constant_zero(Type::of<uint32_t>());
        auto *one = m.create_constant_one(Type::of<uint32_t>());
        uint32_t two_value = 2u;
        auto *two = m.create_constant(Type::of<uint32_t>(), &two_value);
        uint32_t bound_value = 16u;
        auto *bound = m.create_constant(Type::of<uint32_t>(), &bound_value);
        auto *choose = kernel->create_value_argument(Type::of<bool>());
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(header);
        b.set_insertion_point(header);
        auto *phi = b.phi(Type::of<uint32_t>());
        auto *cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {phi, bound});
        b.cond_br(cond, split, exit);
        b.set_insertion_point(split);
        b.cond_br(choose, latch1, latch2);
        b.set_insertion_point(latch1);
        auto *next1 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {phi, one});
        b.br(header);
        b.set_insertion_point(latch2);
        auto *next2 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {phi, two});
        b.br(header);
        b.set_insertion_point(exit);
        b.return_void();
        phi->add_incoming(zero, entry);
        phi->add_incoming(next1, latch1);
        phi->add_incoming(next2, latch2);
        expect_valid(m);

        auto info = loop_simplify_pass_run_on_function(kernel);
        expect(info.latch_inserted_count == 1u);
        expect(info.preheader_inserted_count == 0u);
        // Header now has exactly two predecessor blocks: entry and the latch.
        expect(predecessor_count(header) == 2u);
        expect(has_predecessor(header, entry));
        BasicBlock *latch_block = nullptr;
        for (auto i = 0u; i < phi->incoming_count(); ++i) {
            if (phi->incoming(i).block != entry) {
                latch_block = phi->incoming(i).block;
            }
        }
        expect(latch_block != nullptr);
        if (latch_block != nullptr) {
            expect(latch_block != header);
            expect(latch_block != latch1);
            expect(latch_block != latch2);
            expect(has_predecessor(latch_block, latch1));
            expect(has_predecessor(latch_block, latch2));
            expect(predecessor_count(latch_block) == 2u);
            auto *latch_phi = static_cast<PhiInst *>(latch_block->instructions().front());
            expect(latch_phi->isa<PhiInst>());
            expect(latch_phi->incoming_count() == 2u);
            expect(phi->incoming_count() == 2u);
            auto *latch_term = static_cast<BranchInst *>(latch_block->terminator());
            expect(latch_term->target_block() == header);
        }
        expect_valid(m);
        expect(!loop_simplify_pass_run_on_function(kernel).changed());
    };

    "loop_simplify_non_dedicated_exit_splitting"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *def = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *pre = def->create_basic_block();
        auto *outside = def->create_basic_block();
        auto *header = def->create_basic_block();
        auto *body = def->create_basic_block();
        auto *join = def->create_basic_block();
        auto *zero = m.create_constant_zero(Type::of<uint32_t>());
        auto *one = m.create_constant_one(Type::of<uint32_t>());
        uint32_t other_value = 99u;
        auto *other = m.create_constant(Type::of<uint32_t>(), &other_value);
        uint32_t bound_value = 4u;
        auto *bound = m.create_constant(Type::of<uint32_t>(), &bound_value);
        auto *seed = kernel->create_value_argument(Type::of<bool>());
        auto *body_choice = kernel->create_value_argument(Type::of<bool>());
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(seed, pre, outside);
        b.set_insertion_point(pre);
        b.br(header);
        b.set_insertion_point(outside);
        b.br(join);
        b.set_insertion_point(header);
        auto *phi = b.phi(Type::of<uint32_t>());
        auto *val_from_header = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {phi, one});
        auto *cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {phi, bound});
        b.cond_br(cond, body, join);
        b.set_insertion_point(body);
        auto *next = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {phi, one});
        b.cond_br(body_choice, header, join);
        b.set_insertion_point(join);
        auto *join_phi = b.phi(Type::of<uint32_t>());
        b.return_void();
        phi->add_incoming(zero, pre);
        phi->add_incoming(next, body);
        join_phi->add_incoming(val_from_header, header);
        join_phi->add_incoming(other, outside);
        join_phi->add_incoming(next, body);
        expect_valid(m);

        auto info = loop_simplify_pass_run_on_function(kernel);
        expect(info.dedicated_exit_inserted_count == 1u);
        expect(info.preheader_inserted_count == 0u);
        expect(info.latch_inserted_count == 0u);
        // join now has the outside predecessor plus one dedicated exit block;
        // both in-loop predecessors were retargeted to the dedicated block.
        expect(predecessor_count(join) == 2u);
        expect(has_predecessor(join, outside));
        expect(!has_predecessor(join, header));
        expect(!has_predecessor(join, body));
        BasicBlock *dedicated = nullptr;
        join->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
            if (pred != outside) { dedicated = pred; }
        });
        expect(dedicated != nullptr);
        if (dedicated != nullptr) {
            expect(predecessor_count(dedicated) == 2u);
            expect(has_predecessor(dedicated, header));
            expect(has_predecessor(dedicated, body));
            auto *exit_phi = static_cast<PhiInst *>(dedicated->instructions().front());
            expect(exit_phi->isa<PhiInst>());
            expect(exit_phi->incoming_count() == 2u);
            // join PHI has one entry from the dedicated exit and one from outside.
            expect(join_phi->incoming_count() == 2u);
            auto saw_dedicated = false;
            auto saw_outside = false;
            for (auto i = 0u; i < join_phi->incoming_count(); ++i) {
                auto incoming = join_phi->incoming(i);
                if (incoming.block == dedicated) {
                    saw_dedicated = true;
                    expect(incoming.value == exit_phi);
                }
                if (incoming.block == outside) { saw_outside = true; }
            }
            expect(saw_dedicated && saw_outside);
        }
        expect_valid(m);
        expect(!loop_simplify_pass_run_on_function(kernel).changed());
    };

    "loop_simplify_nested_loops_outer_to_inner"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *def = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *outer_pre1 = def->create_basic_block();
        auto *outer_pre2 = def->create_basic_block();
        auto *outer_header = def->create_basic_block();
        auto *split = def->create_basic_block();
        auto *inner_pre1 = def->create_basic_block();
        auto *inner_pre2 = def->create_basic_block();
        auto *inner_header = def->create_basic_block();
        auto *inner_latch = def->create_basic_block();
        auto *outer_latch = def->create_basic_block();
        auto *outer_exit = def->create_basic_block();
        auto *zero = m.create_constant_zero(Type::of<uint32_t>());
        auto *one = m.create_constant_one(Type::of<uint32_t>());
        uint32_t two_value = 2u;
        auto *two = m.create_constant(Type::of<uint32_t>(), &two_value);
        uint32_t bound_value = 4u;
        auto *bound = m.create_constant(Type::of<uint32_t>(), &bound_value);
        auto *flag = kernel->create_value_argument(Type::of<bool>());
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(outer_pre1);
        b.set_insertion_point(outer_pre1);
        b.cond_br(flag, outer_header, outer_pre2);
        b.set_insertion_point(outer_pre2);
        b.br(outer_header);
        b.set_insertion_point(outer_header);
        auto *outer_phi = b.phi(Type::of<uint32_t>());
        auto *outer_cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {outer_phi, two});
        b.cond_br(outer_cond, split, outer_exit);
        b.set_insertion_point(split);
        b.cond_br(flag, inner_pre1, inner_pre2);
        b.set_insertion_point(inner_pre1);
        b.br(inner_header);
        b.set_insertion_point(inner_pre2);
        b.br(inner_header);
        b.set_insertion_point(inner_header);
        auto *inner_phi = b.phi(Type::of<uint32_t>());
        auto *inner_cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {inner_phi, bound});
        b.cond_br(inner_cond, inner_latch, outer_latch);
        b.set_insertion_point(inner_latch);
        auto *inner_next = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {inner_phi, one});
        b.br(inner_header);
        b.set_insertion_point(outer_latch);
        auto *outer_next = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {outer_phi, one});
        b.br(outer_header);
        b.set_insertion_point(outer_exit);
        b.return_void();
        outer_phi->add_incoming(zero, outer_pre1);
        outer_phi->add_incoming(zero, outer_pre2);
        outer_phi->add_incoming(outer_next, outer_latch);
        inner_phi->add_incoming(zero, inner_pre1);
        inner_phi->add_incoming(zero, inner_pre2);
        inner_phi->add_incoming(inner_next, inner_latch);
        expect_valid(m);

        auto info = loop_simplify_pass_run_on_function(kernel);
        expect(info.preheader_inserted_count == 2u);
        expect(info.changed());
        auto *outer_pre = find_preheader(outer_header, {split, inner_pre1, inner_pre2, inner_header, inner_latch, outer_latch});
        auto *inner_pre = find_preheader(inner_header, {inner_latch});
        expect(outer_pre != nullptr);
        expect(inner_pre != nullptr);
        if (outer_pre != nullptr) {
            expect(predecessor_count(outer_header) == 2u);
            expect(has_predecessor(outer_header, outer_latch));
        }
        if (inner_pre != nullptr) {
            expect(predecessor_count(inner_header) == 2u);
            expect(has_predecessor(inner_header, inner_latch));
        }
        expect_valid(m);
        expect(!loop_simplify_pass_run_on_function(kernel).changed());
    };

    "loop_simplify_indexed_branch_duplicate_edges_and_exit_split"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *def = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *dispatch = def->create_basic_block();
        auto *header = def->create_basic_block();
        auto *latch = def->create_basic_block();
        auto *join = def->create_basic_block();
        auto *outside = def->create_basic_block();
        auto *selector = kernel->create_value_argument(Type::of<uint32_t>());
        auto *selector2 = kernel->create_value_argument(Type::of<uint32_t>());
        auto *seed = kernel->create_value_argument(Type::of<bool>());
        auto *zero = m.create_constant_zero(Type::of<uint32_t>());
        auto *one = m.create_constant_one(Type::of<uint32_t>());
        uint32_t bound_value = 4u;
        auto *bound = m.create_constant(Type::of<uint32_t>(), &bound_value);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(seed, dispatch, outside);
        b.set_insertion_point(outside);
        b.br(join);
        // dispatch has default + two cases all targeting the loop header.
        b.set_insertion_point(dispatch);
        auto *dispatch_branch = b.indexed_branch(selector);
        dispatch_branch->set_default_block(header);
        dispatch_branch->add_case(0u, header);
        dispatch_branch->add_case(1u, header);
        dispatch_branch->add_case(2u, outside);
        b.set_insertion_point(header);
        auto *phi = b.phi(Type::of<uint32_t>());
        auto *cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {phi, bound});
        b.cond_br(cond, latch, join);
        b.set_insertion_point(latch);
        auto *next = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {phi, one});
        // latch uses an indexed branch with three parallel edges targeting join
        // and one case back to the header.
        auto *latch_branch = b.indexed_branch(selector2);
        latch_branch->set_default_block(join);
        latch_branch->add_case(0u, join);
        latch_branch->add_case(1u, join);
        latch_branch->add_case(2u, header);
        b.set_insertion_point(join);
        auto *join_phi = b.phi(Type::of<uint32_t>());
        b.return_void();
        phi->add_incoming(zero, dispatch);
        phi->add_incoming(next, latch);
        join_phi->add_incoming(next, latch);
        join_phi->add_incoming(zero, header);
        join_phi->add_incoming(one, outside);
        expect_valid(m);

        auto info = loop_simplify_pass_run_on_function(kernel);
        expect(info.preheader_inserted_count == 1u);
        expect(info.dedicated_exit_inserted_count == 1u);
        auto *preheader = find_preheader(header, {latch});
        expect(preheader != nullptr);
        if (preheader != nullptr) {
            expect(dispatch_branch->default_block() == preheader);
            expect(dispatch_branch->case_block(0u) == preheader);
            expect(dispatch_branch->case_block(1u) == preheader);
            expect(dispatch_branch->case_block(2u) == outside);
            expect(phi->incoming_count() == 2u);
        }
        BasicBlock *dedicated = nullptr;
        join->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
            if (pred != outside) { dedicated = pred; }
        });
        expect(dedicated != nullptr);
        if (dedicated != nullptr) {
            // All three edges from latch to join were retargeted together; the
            // case backedge still targets the header.
            expect(latch_branch->default_block() == dedicated);
            expect(latch_branch->case_block(0u) == dedicated);
            expect(latch_branch->case_block(1u) == dedicated);
            expect(latch_branch->case_block(2u) == header);
            expect(latch_branch->case_count() == 3u);
            expect(predecessor_count(dedicated) == 2u);
            expect(join_phi->incoming_count() == 2u);
        }
        expect_valid(m);
        expect(!loop_simplify_pass_run_on_function(kernel).changed());
    };

    "loop_simplify_structured_cfg_fails_closed"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *loop = b.loop();
        auto *prepare = loop->create_prepare_block();
        auto *loop_body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *merge = loop->create_merge_block();
        b.set_insertion_point(prepare);
        auto *cond = m.create_constant_one(Type::of<bool>());
        b.cond_br(cond, loop_body, merge);
        b.set_insertion_point(loop_body);
        b.br(update);
        b.set_insertion_point(update);
        b.br(prepare);
        b.set_insertion_point(merge);
        b.return_void();
        auto info = loop_simplify_pass_run_on_function(kernel);
        expect(!info.changed());
        auto lcssa_info = lcssa_pass_run_on_function(kernel);
        expect(!lcssa_info.changed());
        expect(!is_function_in_lcssa_form(kernel->definition()));
        expect_valid(m);
    };

    "loop_simplify_roundtrips_through_restructure_cfg"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *def = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *pre1 = def->create_basic_block();
        auto *pre2 = def->create_basic_block();
        auto *header = def->create_basic_block();
        auto *split = def->create_basic_block();
        auto *latch1 = def->create_basic_block();
        auto *latch2 = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *zero = m.create_constant_zero(Type::of<uint32_t>());
        auto *one = m.create_constant_one(Type::of<uint32_t>());
        uint32_t bound_value = 8u;
        auto *bound = m.create_constant(Type::of<uint32_t>(), &bound_value);
        auto *flag = kernel->create_value_argument(Type::of<bool>());
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(flag, pre1, pre2);
        b.set_insertion_point(pre1);
        b.br(header);
        b.set_insertion_point(pre2);
        b.br(header);
        b.set_insertion_point(header);
        auto *phi = b.phi(Type::of<uint32_t>());
        auto *cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {phi, bound});
        b.cond_br(cond, split, exit);
        b.set_insertion_point(split);
        b.cond_br(flag, latch1, latch2);
        b.set_insertion_point(latch1);
        auto *next1 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {phi, one});
        b.br(header);
        b.set_insertion_point(latch2);
        auto *next2 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {phi, one});
        b.br(header);
        b.set_insertion_point(exit);
        b.return_void();
        phi->add_incoming(zero, pre1);
        phi->add_incoming(zero, pre2);
        phi->add_incoming(next1, latch1);
        phi->add_incoming(next2, latch2);
        expect_valid(m);

        auto canonical = loop_simplify_pass_run_on_function(kernel);
        expect(canonical.preheader_inserted_count == 1u);
        expect(canonical.latch_inserted_count == 1u);
        expect_valid(m);
        // restructure_cfg is PHI-free; lower the canonical SSA PHIs to local
        // variables before exercising the SPIR-V restructure round trip.
        static_cast<void>(reg2mem_pass_run_on_function(kernel));
        expect_valid(m);
        // SPIR-V reducibility guarantee: canonicalized loops must restructure.
        auto restructured = restructure_cfg_pass_run_on_function(kernel);
        expect(restructured.succeeded())
            << "unstructured=" << restructured.unstructured_branch_count
            << " irreducible=" << restructured.irreducible_region_count
            << " invalid=" << restructured.invalid_construct_count
            << " iter_limit=" << restructured.iteration_limit_count
            << " loops=" << restructured.restructured_loop_count
            << " ifs=" << restructured.restructured_if_count
            << " switches=" << restructured.restructured_switch_count;
        expect(restructured.restructured_loop_count >= 1u);
        // The loop was rewritten into a structured LoopInst; the prepare
        // block legitimately ends in a conditional branch.
        auto loop_count = size_t{0u};
        def->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->isa<LoopInst>()) { ++loop_count; }
        });
        expect(loop_count >= 1u);
        expect(xir_verify_module(&m, {.require_unique_merge_blocks = true})
                   .succeeded());
    };

    "lcssa_single_exit_phi_and_idempotence"_test = [] {
        Module m;
        auto loop = make_simple_plain_loop(m);
        auto *one = m.create_constant_one(Type::of<uint32_t>());
        XIRBuilder b;
        // Insert the header-local value right after the header PHI.
        b.set_insertion_point(loop.phi);
        auto *hval = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {loop.phi, one});
        // Use it after the loop exits.
        b.set_insertion_point(loop.exit->instructions().head_sentinel());
        auto *out = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {hval, one});
        expect_valid(m);
        expect(!is_function_in_lcssa_form(loop.kernel->definition()));
        auto info = lcssa_pass_run_on_function(loop.kernel);
        expect(info.inserted_phi_count == 1u);
        expect(info.rewritten_use_count == 1u);
        expect(is_function_in_lcssa_form(loop.kernel->definition()));
        expect_valid(m);
        auto *exit_phi = static_cast<PhiInst *>(loop.exit->instructions().front());
        expect(exit_phi->isa<PhiInst>());
        expect(exit_phi->incoming_count() == 1u);
        expect(exit_phi->incoming(0u).block == loop.header);
        expect(exit_phi->incoming(0u).value == hval);
        expect(out->operand(0u) == exit_phi);
        auto second = lcssa_pass_run_on_function(loop.kernel);
        expect(!second.changed());
        expect(is_function_in_lcssa_form(loop.kernel->definition()));
    };

    "lcssa_reuses_existing_exit_phi"_test = [] {
        Module m;
        auto loop = make_simple_plain_loop(m);
        auto *one = m.create_constant_one(Type::of<uint32_t>());
        XIRBuilder b;
        b.set_insertion_point(loop.phi);
        auto *hval = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {loop.phi, one});
        // Pre-existing LCSSA PHI in the exit block receiving hval from header.
        b.set_insertion_point(loop.exit->instructions().head_sentinel());
        auto *existing_phi = b.phi(Type::of<uint32_t>(), {{hval, loop.header}});
        auto *out = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {hval, one});
        expect_valid(m);
        expect(!is_function_in_lcssa_form(loop.kernel->definition()));
        auto info = lcssa_pass_run_on_function(loop.kernel);
        expect(info.inserted_phi_count == 0u);
        expect(info.rewritten_use_count == 1u);
        expect(out->operand(0u) == existing_phi);
        expect(existing_phi->incoming_count() == 1u);
        expect(is_function_in_lcssa_form(loop.kernel->definition()));
        expect_valid(m);
        auto second = lcssa_pass_run_on_function(loop.kernel);
        expect(!second.changed());
    };

    "lcssa_multi_exit_merge_phi"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *def = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *header = def->create_basic_block();
        auto *body = def->create_basic_block();
        auto *latch = def->create_basic_block();
        auto *exit1 = def->create_basic_block();
        auto *exit2 = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *zero = m.create_constant_zero(Type::of<uint32_t>());
        auto *one = m.create_constant_one(Type::of<uint32_t>());
        uint32_t two_value = 2u;
        auto *two = m.create_constant(Type::of<uint32_t>(), &two_value);
        uint32_t bound_value = 4u;
        auto *bound = m.create_constant(Type::of<uint32_t>(), &bound_value);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(header);
        b.set_insertion_point(header);
        auto *phi = b.phi(Type::of<uint32_t>());
        auto *x = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {phi, one});
        auto *cond1 = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {phi, bound});
        b.cond_br(cond1, body, exit1);
        b.set_insertion_point(body);
        auto *cond2 = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {phi, two});
        b.cond_br(cond2, latch, exit2);
        b.set_insertion_point(latch);
        auto *next = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {phi, one});
        b.br(header);
        b.set_insertion_point(exit1);
        b.br(merge);
        b.set_insertion_point(exit2);
        b.br(merge);
        b.set_insertion_point(merge);
        auto *out = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {x, one});
        b.return_void();
        phi->add_incoming(zero, entry);
        phi->add_incoming(next, latch);
        expect_valid(m);
        expect(!is_function_in_lcssa_form(kernel->definition()));

        auto info = lcssa_pass_run_on_function(kernel);
        // Two exit PHIs (exit1, exit2) plus one merge PHI at `merge`.
        expect(info.inserted_phi_count == 3u);
        expect(info.rewritten_use_count == 1u);
        expect(is_function_in_lcssa_form(kernel->definition()));
        expect_valid(m);
        auto *merge_phi = static_cast<PhiInst *>(merge->instructions().front());
        expect(merge_phi->isa<PhiInst>());
        expect(merge_phi->incoming_count() == 2u);
        expect(has_predecessor(merge, exit1) && has_predecessor(merge, exit2));
        expect(out->operand(0u) == merge_phi);
        // Each exit block received its own LCSSA PHI receiving x from its
        // in-loop predecessor.
        auto *exit1_phi = static_cast<PhiInst *>(exit1->instructions().front());
        expect(exit1_phi->isa<PhiInst>());
        expect(exit1_phi->incoming_count() == 1u);
        expect(exit1_phi->incoming(0u).value == x);
        expect(exit1_phi->incoming(0u).block == header);
        auto *exit2_phi = static_cast<PhiInst *>(exit2->instructions().front());
        expect(exit2_phi->isa<PhiInst>());
        expect(exit2_phi->incoming_count() == 1u);
        expect(exit2_phi->incoming(0u).value == x);
        expect(exit2_phi->incoming(0u).block == body);
        auto second = lcssa_pass_run_on_function(kernel);
        expect(!second.changed());
    };

    "lcssa_nested_loops_inner_to_outer"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *def = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *outer_header = def->create_basic_block();
        auto *inner_header = def->create_basic_block();
        auto *inner_latch = def->create_basic_block();
        auto *outer_body = def->create_basic_block();
        auto *outer_exit = def->create_basic_block();
        auto *zero = m.create_constant_zero(Type::of<uint32_t>());
        auto *one = m.create_constant_one(Type::of<uint32_t>());
        uint32_t two_value = 2u;
        auto *two = m.create_constant(Type::of<uint32_t>(), &two_value);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(outer_header);
        b.set_insertion_point(outer_header);
        auto *outer_phi = b.phi(Type::of<uint32_t>());
        b.br(inner_header);
        b.set_insertion_point(inner_header);
        auto *inner_phi = b.phi(Type::of<uint32_t>());
        auto *inner_val = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {inner_phi, one});
        auto *inner_cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {inner_phi, two});
        b.cond_br(inner_cond, inner_latch, outer_body);
        b.set_insertion_point(inner_latch);
        auto *inner_next = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {inner_phi, one});
        b.br(inner_header);
        b.set_insertion_point(outer_body);
        auto *outer_next = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {outer_phi, one});
        auto *outer_cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {outer_next, two});
        b.cond_br(outer_cond, outer_header, outer_exit);
        b.set_insertion_point(outer_exit);
        auto *out = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {inner_val, one});
        b.return_void();
        outer_phi->add_incoming(zero, entry);
        outer_phi->add_incoming(outer_next, outer_body);
        inner_phi->add_incoming(zero, outer_header);
        inner_phi->add_incoming(inner_next, inner_latch);
        expect_valid(m);
        expect(!is_function_in_lcssa_form(kernel->definition()));

        auto info = lcssa_pass_run_on_function(kernel);
        expect(info.inserted_phi_count == 2u);
        expect(info.rewritten_use_count == 2u);
        expect(is_function_in_lcssa_form(kernel->definition()));
        expect_valid(m);
        // Inner exit block (outer_body) got the inner LCSSA PHI.
        auto *inner_exit_phi = static_cast<PhiInst *>(outer_body->instructions().front());
        expect(inner_exit_phi->isa<PhiInst>());
        expect(inner_exit_phi->incoming_count() == 1u);
        expect(inner_exit_phi->incoming(0u).value == inner_val);
        expect(inner_exit_phi->incoming(0u).block == inner_header);
        // Outer exit block got the outer LCSSA PHI consuming inner_exit_phi.
        auto *outer_exit_phi = static_cast<PhiInst *>(outer_exit->instructions().front());
        expect(outer_exit_phi->isa<PhiInst>());
        expect(outer_exit_phi->incoming_count() == 1u);
        expect(outer_exit_phi->incoming(0u).value == inner_exit_phi);
        expect(outer_exit_phi->incoming(0u).block == outer_body);
        expect(out->operand(0u) == outer_exit_phi);
        auto second = lcssa_pass_run_on_function(kernel);
        expect(!second.changed());
    };

    return 0;
}
