// A selection merge must be inferred in a graph whose loop scopes are known.
// Reduced from the native SPIR-V coroutine continuation of a surface shader.
#include "ut/ut.hpp"
#include "xir_cfg_test_utils.h"

#include <luisa/ast/type_registry.h>
#include <luisa/core/logging.h>

#include <luisa/xir/builder.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/restructure_cfg.h>
#include <luisa/xir/translators/xir_interchange.h>
#include <luisa/xir/verifier.h>
#include <luisa/core/stl/filesystem.h>

#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;

namespace {

// The loop region of the single recovered loop construct: its entry block
// (prepare block for LoopInst, body block for SimpleLoopInst) and its merge.
struct RecoveredLoop {
    BasicBlock *entry{nullptr};
    BasicBlock *merge{nullptr};
};

[[nodiscard]] RecoveredLoop find_recovered_loop(Function *function) noexcept {
    RecoveredLoop loop;
    size_t count = 0u;
    for (auto *block : function->basic_blocks()) {
        if (!block->is_terminated()) { continue; }
        auto *term = block->terminator();
        if (term->isa<LoopInst>()) {
            auto *li = static_cast<LoopInst *>(term);
            loop = {li->prepare_block(), li->merge_block()};
            ++count;
        } else if (term->isa<SimpleLoopInst>()) {
            auto *sl = static_cast<SimpleLoopInst *>(term);
            loop = {sl->body_block(), sl->merge_block()};
            ++count;
        }
    }
    return count == 1u ? loop : RecoveredLoop{};
}

// Blocks reachable from `entry` without crossing `boundary`: exactly the set the
// loop construct owns when `boundary` is its merge block.
[[nodiscard]] luisa::unordered_set<BasicBlock *> collect_owned_region(
    BasicBlock *entry, BasicBlock *boundary) noexcept {
    luisa::unordered_set<BasicBlock *> visited;
    if (entry == nullptr) { return visited; }
    visited.emplace(entry);
    luisa::vector<BasicBlock *> work{entry};
    while (!work.empty()) {
        auto *block = work.back();
        work.pop_back();
        if (!block->is_terminated()) { continue; }
        block->traverse_successors(false, [&](BasicBlock *successor) noexcept {
            if (successor == nullptr || successor == boundary) { return; }
            if (visited.emplace(successor).second) { work.emplace_back(successor); }
        });
    }
    return visited;
}

[[nodiscard]] bool reaches(BasicBlock *from, BasicBlock *target) noexcept {
    return collect_owned_region(from, nullptr).contains(target);
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    "indexed_selection_merge_cannot_cross_a_nested_loop"_test = [] {
        for (auto mutation : {RestructureCFGMutationMode::TRANSACTIONAL,
                              RestructureCFGMutationMode::IN_PLACE_DISCARDABLE}) {
            for (auto case_count : {1u, 8u}) {
                for (auto rotation : {0u, 3u, 7u}) {
                    Module module;
                    auto *kernel = module.create_kernel();
                    std::array<BasicBlock *, 11u> blocks;
                    blocks[0] = kernel->create_body_block();
                    for (auto i = 1u; i < blocks.size(); ++i) {
                        // Equivalent CFGs with different owned-block/allocation
                        // orders must all converge, including shadow replay.
                        blocks[1u + (i - 1u + rotation) % (blocks.size() - 1u)] =
                            kernel->create_basic_block();
                    }
                    auto *output = kernel->create_reference_argument(Type::of<uint32_t>());
                    auto *stop = kernel->create_value_argument(Type::of<bool>());
                    auto *take_switch = kernel->create_value_argument(Type::of<bool>());
                    auto *inner_index = kernel->create_value_argument(Type::of<uint32_t>());
                    auto *outer_index = kernel->create_value_argument(Type::of<uint32_t>());
                    auto *enter = kernel->create_value_argument(Type::of<bool>());
                    auto *one = module.create_constant_one(Type::of<uint32_t>());
                    XIRBuilder b;
                    b.set_insertion_point(blocks[0]);
                    b.br(blocks[7]);
                    b.set_insertion_point(blocks[1]);
                    auto *after_inner = b.store(output, one);
                    b.br(blocks[6]);
                    b.set_insertion_point(blocks[2]);
                    b.cond_br(stop, blocks[1], blocks[3]);
                    b.set_insertion_point(blocks[3]);
                    b.cond_br(take_switch, blocks[4], blocks[2]);
                    b.set_insertion_point(blocks[4]);
                    auto *inner = b.indexed_branch(inner_index);
                    inner->set_default_block(blocks[5]);
                    for (auto i = 0u; i < case_count; ++i) {
                        inner->add_case(i, blocks[5]);
                    }
                    b.set_insertion_point(blocks[5]);
                    auto *inner_payload = b.store(output, one);
                    b.br(blocks[2]);
                    b.set_insertion_point(blocks[6]);
                    auto *returned = b.return_void();
                    b.set_insertion_point(blocks[7]);
                    auto *outer = b.indexed_branch(outer_index);
                    outer->set_default_block(blocks[9]);
                    outer->add_case(0u, blocks[10]);
                    outer->add_case(1u, blocks[8]);
                    b.set_insertion_point(blocks[8]);
                    auto *outer_payload = b.store(output, one);
                    b.br(blocks[7]);
                    b.set_insertion_point(blocks[9]);
                    b.unreachable_();
                    b.set_insertion_point(blocks[10]);
                    b.cond_br(enter, blocks[2], blocks[6]);

                    expect(xir_verify_module(&module).succeeded());
                    auto info = restructure_cfg_pass_run_on_function(
                        kernel, {.mutation_mode = mutation,
                                 .verify_remaining_divergent_index = true});
                    expect(info.succeeded());
                    expect(info.iteration_limit_count == 0u);
                    expect(info.unstructured_branch_count == 0u);
                    expect(info.invalid_construct_count == 0u);
                    expect(after_inner->is_linked());
                    expect(inner_payload->is_linked());
                    expect(outer_payload->is_linked());
                    expect(returned->is_linked());
                    auto verification = xir_verify_module(
                        &module, {.require_no_phi = true,
                                  .require_unique_merge_blocks = true,
                                  .require_canonical_break_continue_targets = true});
                    expect(verification.succeeded())
                        << (verification.errors.empty() ? "" :
                                                          verification.errors.front().message.c_str());
                    // Raw conditionals are legal loop prepares or direct
                    // exits through an enclosing construct's boundary. Check
                    // that ownership explicitly instead of requiring an extra
                    // If/selector around an already structured transfer.
                    auto dominance = compute_dom_tree(kernel);
                    for (auto *block : kernel->basic_blocks()) {
                        auto *term = block->terminator();
                        expect(!term->isa<IndexedBranchInst>());
                        if (!term->isa<ConditionalBranchInst>()) { continue; }
                        expect(luisa::test::raw_conditional_has_structured_owner(
                            kernel, static_cast<ConditionalBranchInst *>(term), dominance));
                    }
                    if (info.succeeded()) {
                        auto again = restructure_cfg_pass_run_on_function(
                            kernel, {.mutation_mode = mutation});
                        expect(again.succeeded());
                        expect(!again.changed());
                    }
                }
            }
        }
    };

    "crossing_declared_loop_epochs_restructure_without_unbounded_exit_growth"_test = [] {
        for (auto mutation : {RestructureCFGMutationMode::TRANSACTIONAL,
                              RestructureCFGMutationMode::IN_PLACE_DISCARDABLE}) {
            Module module;
            auto *kernel = module.create_kernel();
            std::array<BasicBlock *, 21u> blocks;
            blocks[0] = kernel->create_body_block();
            for (auto i = 1u; i < blocks.size(); ++i) {
                blocks[i] = kernel->create_basic_block();
            }
            auto *condition = kernel->create_value_argument(Type::of<bool>());
            auto *index = kernel->create_value_argument(Type::of<uint32_t>());
            auto *output = kernel->create_reference_argument(Type::of<uint32_t>());
            auto *one = module.create_constant_one(Type::of<uint32_t>());
            XIRBuilder b;
            b.set_insertion_point(blocks[0]);
            auto *outer_loop = b.simple_loop();
            outer_loop->set_body_block(blocks[7]);
            outer_loop->set_merge_block(blocks[14]);
            b.set_insertion_point(blocks[7]);
            auto *outer = b.switch_(index);
            outer->set_default_block(blocks[9]);
            outer->add_case(0u, blocks[10]);
            outer->add_case(1u, blocks[8]);
            // Deliberately crosses the inner loop's epoch. The ordinary XIR
            // verifier checks ownership/typing, not this SPIR-V hierarchy.
            outer->set_merge_block(blocks[17]);
            b.set_insertion_point(blocks[10]);
            auto *enter = b.if_(condition);
            enter->set_true_target(blocks[12]);
            enter->set_false_target(blocks[18]);
            enter->set_merge_block(blocks[18]);
            b.set_insertion_point(blocks[12]);
            auto *inner_loop = b.loop();
            inner_loop->set_prepare_block(blocks[2]);
            inner_loop->set_body_block(blocks[3]);
            inner_loop->set_update_block(blocks[11]);
            inner_loop->set_merge_block(blocks[13]);
            b.set_insertion_point(blocks[2]);
            b.cond_br(condition, blocks[3], blocks[13]);
            b.set_insertion_point(blocks[3]);
            auto *take_switch = b.if_(condition);
            take_switch->set_true_target(blocks[19]);
            take_switch->set_false_target(blocks[11]);
            take_switch->set_merge_block(blocks[19]);
            b.set_insertion_point(blocks[4]);
            auto *inner = b.indexed_branch(index);
            inner->set_default_block(blocks[20]);
            inner->add_case(0u, blocks[15]);
            for (auto [source, target] : {
                     std::pair{1u, 18u}, {5u, 11u}, {8u, 7u}}) {
                b.set_insertion_point(blocks[source]);
                b.store(output, one);
                b.br(blocks[target]);
            }
            for (auto [source, target] : {
                     std::pair{11u, 2u}, {13u, 1u}, {15u, 20u}, {17u, 4u}, {18u, 6u}, {19u, 17u}, {20u, 5u}}) {
                b.set_insertion_point(blocks[source]);
                b.br(blocks[target]);
            }
            b.set_insertion_point(blocks[6]);
            b.return_void();
            for (auto i : {9u, 14u, 16u}) {
                b.set_insertion_point(blocks[i]);
                b.unreachable_();
            }
            expect(xir_verify_module(&module).succeeded());
            auto info = restructure_cfg_pass_run_on_function(
                kernel, {.mutation_mode = mutation});
            // This input is valid XIR with inconsistent region annotations.
            // Its former rejection was the repeated-obligation guard firing,
            // not a required pass outcome. The finite counterpart in
            // crossing_loop_epochs_preserve_bounded_execution checks complete
            // store sequences for this same crossing declaration. Keep this
            // original infinite-loop shape as a convergence/structure check.
            expect(info.succeeded());
            expect(info.invalid_construct_count == 0u);
            expect(info.unstructured_branch_count == 0u);
            expect(info.iteration_limit_count == 0u);
            auto verification = xir_verify_module(
                &module, {.require_no_phi = true,
                          .require_unique_merge_blocks = true,
                          .require_canonical_break_continue_targets = true});
            expect(verification.succeeded())
                << (verification.errors.empty() ? "" :
                                                  verification.errors.front().message.c_str());
            if (info.succeeded()) {
                auto record_graph = [&](uint32_t invocation, const RestructureCFGInfo &stats) {
                    auto graph = xir_to_interchange_text(&module);
                    expect(graph.succeeded());
                    if (auto *directory = std::getenv("LUISA_XIR_CFG_TEST_DUMP_DIR")) {
                        luisa::filesystem::create_directories(directory);
                        auto mode_name = mutation == RestructureCFGMutationMode::TRANSACTIONAL ? "transactional" : "in-place";
                        auto filename = std::string{"crossing-epochs-"} + mode_name + "-pass-" + std::to_string(invocation) + ".xir";
                        std::ofstream file{luisa::filesystem::path{directory} / filename};
                        file << graph.text;
                        expect(file.good());
                        LUISA_INFO(
                            "crossing epochs {} invocation {}: loops={}, ifs={}, switches={}, canonicalized={}.",
                            mode_name, invocation, stats.restructured_loop_count,
                            stats.restructured_if_count, stats.restructured_switch_count,
                            stats.canonicalized_cfg_count);
                    }
                    return graph;
                };
                auto previous = record_graph(1u, info);
                for (auto invocation = 2u; invocation <= 4u; ++invocation) {
                    auto again = restructure_cfg_pass_run_on_function(
                        kernel, {.mutation_mode = mutation});
                    expect(again.succeeded());
                    expect(!again.changed()) << "invocation=" << invocation;
                    expect(again.iteration_limit_count == 0u);
                    auto current = record_graph(invocation, again);
                    auto identical = current.text == previous.text;
                    expect(identical) << "public-pass fixed point invocation=" << invocation;
                    previous = std::move(current);
                }
            }
        }
    };
    "conditional_latch_preserves_both_exit_payloads"_test = [] {
        for (auto mutation : {RestructureCFGMutationMode::TRANSACTIONAL,
                              RestructureCFGMutationMode::IN_PLACE_DISCARDABLE}) {
            Module module;
            auto *kernel = module.create_kernel();
            auto *output = kernel->create_reference_argument(Type::of<uint>());
            auto *first = kernel->create_value_argument(Type::of<bool>());
            auto *second = kernel->create_value_argument(Type::of<bool>());
            auto *entry = kernel->create_body_block();
            auto *header = kernel->create_basic_block();
            auto *latch = kernel->create_basic_block();
            auto *left = kernel->create_basic_block();
            auto *right = kernel->create_basic_block();
            auto *exit = kernel->create_basic_block();
            XIRBuilder b;
            b.set_insertion_point(entry);
            b.br(header);
            b.set_insertion_point(header);
            b.cond_br(first, left, latch);
            b.set_insertion_point(latch);
            b.cond_br(second, right, header);
            b.set_insertion_point(left);
            auto *left_store = b.store(output, module.create_constant_zero(Type::of<uint>()));
            b.br(exit);
            b.set_insertion_point(right);
            auto *right_store = b.store(output, module.create_constant_one(Type::of<uint>()));
            b.br(exit);
            b.set_insertion_point(exit);
            b.return_void();
            auto info = restructure_cfg_pass_run_on_function(kernel, {.mutation_mode = mutation});
            expect(info.succeeded());
            bool left_reachable = false, right_reachable = false;
            kernel->traverse_basic_blocks([&](BasicBlock *block) {
                for (auto *inst : block->instructions()) {
                    left_reachable |= inst == left_store;
                    right_reachable |= inst == right_store;
                }
            });
            expect(left_reachable && right_reachable) << "loop recovery must preserve both exit stores";
            expect(xir_verify_module(&module, {.require_unique_merge_blocks = true,
                                               .require_canonical_break_continue_targets = true})
                       .succeeded());
        }
    };

    // `pdom.immediate_postdom(header)` is loop-internal here (`check_exit`), so
    // the former forward dominance collection never stopped at a scope boundary
    // and swallowed the whole post-loop dominator subtree into the loop
    // construct. Post-loop subgroup collectives / barriers then execute before
    // the exiting lanes reconverge at the loop merge.
    "loop_with_internal_immediate_postdom_does_not_swallow_post_loop_blocks"_test = [] {
        for (auto mutation : {RestructureCFGMutationMode::TRANSACTIONAL,
                              RestructureCFGMutationMode::IN_PLACE_DISCARDABLE}) {
            Module module;
            auto *kernel = module.create_kernel();
            auto *output = kernel->create_reference_argument(Type::of<uint>());
            auto *first = kernel->create_value_argument(Type::of<bool>());
            auto *second = kernel->create_value_argument(Type::of<bool>());
            auto *entry = kernel->create_body_block();
            auto *header = kernel->create_basic_block();
            auto *check_exit = kernel->create_basic_block();
            auto *body = kernel->create_basic_block();
            auto *post_loop = kernel->create_basic_block();
            auto *exit = kernel->create_basic_block();
            XIRBuilder b;
            b.set_insertion_point(entry);
            b.br(header);
            b.set_insertion_point(header);
            b.cond_br(first, check_exit, body);
            b.set_insertion_point(check_exit);
            b.cond_br(second, post_loop, body);
            b.set_insertion_point(body);
            auto *body_store = b.store(output, module.create_constant_zero(Type::of<uint>()));
            b.br(header);
            b.set_insertion_point(post_loop);
            auto *post_store = b.store(output, module.create_constant_one(Type::of<uint>()));
            b.br(exit);
            b.set_insertion_point(exit);
            b.return_void();
            expect(xir_verify_module(&module).succeeded());
            auto info = restructure_cfg_pass_run_on_function(kernel, {.mutation_mode = mutation});
            expect(info.succeeded());
            expect(info.restructured_loop_count == 1u);
            expect(info.restructured_switch_count == 0u);
            auto verification = xir_verify_module(
                &module, {.require_no_phi = true,
                          .require_unique_merge_blocks = true,
                          .require_canonical_break_continue_targets = true});
            expect(verification.succeeded())
                << (verification.errors.empty() ? "" :
                                                  verification.errors.front().message.c_str());
            auto loop = find_recovered_loop(kernel);
            expect(loop.entry != nullptr);
            expect(loop.merge != nullptr);
            auto region = collect_owned_region(loop.entry, loop.merge);
            expect(region.contains(header));
            expect(region.contains(body));
            expect(!region.contains(post_loop))
                << "the post-loop block must not be owned by the loop construct";
            expect(!region.contains(post_store->parent_block()));
            expect(body_store->is_linked());
            expect(post_store->is_linked());
            expect(reaches(loop.merge, post_loop))
                << "the loop merge must reach the post-loop block";
            expect(reaches(loop.merge, post_store->parent_block()));
            auto again = restructure_cfg_pass_run_on_function(kernel, {.mutation_mode = mutation});
            expect(again.succeeded());
            expect(!again.changed());
        }
    };

    // A loop with an early `return` (or outer-loop break) has no post-dominator
    // of `header` at all: `post_loop` does not post-dominate the header, so
    // forward dominance collection also swallowed `post_loop`. Only the natural
    // loop may be owned by the loop construct.
    "loop_with_early_return_does_not_swallow_post_loop_blocks"_test = [] {
        for (auto mutation : {RestructureCFGMutationMode::TRANSACTIONAL,
                              RestructureCFGMutationMode::IN_PLACE_DISCARDABLE}) {
            Module module;
            auto *kernel = module.create_kernel();
            auto *output = kernel->create_reference_argument(Type::of<uint>());
            auto *early_ret_cond = kernel->create_value_argument(Type::of<bool>());
            auto *break_cond = kernel->create_value_argument(Type::of<bool>());
            auto *entry = kernel->create_body_block();
            auto *header = kernel->create_basic_block();
            auto *check_break = kernel->create_basic_block();
            auto *latch = kernel->create_basic_block();
            auto *post_loop = kernel->create_basic_block();
            auto *ret = kernel->create_basic_block();
            XIRBuilder b;
            b.set_insertion_point(entry);
            b.br(header);
            b.set_insertion_point(header);
            b.cond_br(early_ret_cond, ret, check_break);
            b.set_insertion_point(check_break);
            b.cond_br(break_cond, post_loop, latch);
            b.set_insertion_point(latch);
            auto *latch_store = b.store(output, module.create_constant_zero(Type::of<uint>()));
            b.br(header);
            b.set_insertion_point(post_loop);
            auto *post_store = b.store(output, module.create_constant_one(Type::of<uint>()));
            b.br(ret);
            b.set_insertion_point(ret);
            b.return_void();
            expect(xir_verify_module(&module).succeeded());
            auto info = restructure_cfg_pass_run_on_function(kernel, {.mutation_mode = mutation});
            expect(info.succeeded());
            expect(info.restructured_loop_count == 1u);
            auto verification = xir_verify_module(
                &module, {.require_no_phi = true,
                          .require_unique_merge_blocks = true,
                          .require_canonical_break_continue_targets = true});
            expect(verification.succeeded())
                << (verification.errors.empty() ? "" :
                                                  verification.errors.front().message.c_str());
            auto loop = find_recovered_loop(kernel);
            expect(loop.entry != nullptr);
            expect(loop.merge != nullptr);
            auto region = collect_owned_region(loop.entry, loop.merge);
            expect(region.contains(header));
            expect(region.contains(check_break));
            expect(!region.contains(post_loop))
                << "the post-loop block must not be owned by the loop construct";
            expect(!region.contains(post_store->parent_block()));
            expect(latch_store->is_linked());
            expect(post_store->is_linked());
            expect(reaches(loop.merge, post_loop))
                << "the loop merge must reach the post-loop block";
            expect(reaches(loop.merge, post_store->parent_block()));
            auto again = restructure_cfg_pass_run_on_function(kernel, {.mutation_mode = mutation});
            expect(again.succeeded());
            expect(!again.changed());
        }
    };

    // A phi-free natural loop with two exits is finalized through the
    // target-state dispatch (`exit_sel` + switch). The dispatch introduces
    // cross-block value flow that must be SSA-repaired, which requires the CFG
    // to be completely wired up again; the loop body's cross-block value must
    // still dominate its use in the exit block.
    "multi_exit_natural_loop_repairs_cross_block_ssa_dominance"_test = [] {
        for (auto mutation : {RestructureCFGMutationMode::TRANSACTIONAL,
                              RestructureCFGMutationMode::IN_PLACE_DISCARDABLE}) {
            Module module;
            auto *kernel = module.create_kernel();
            auto *output = kernel->create_reference_argument(Type::of<uint>());
            auto *pick_a = kernel->create_value_argument(Type::of<bool>());
            auto *exit_a_cond = kernel->create_value_argument(Type::of<bool>());
            auto *exit_b_cond = kernel->create_value_argument(Type::of<bool>());
            auto *arg_x = kernel->create_value_argument(Type::of<uint>());
            auto *entry = kernel->create_body_block();
            auto *header = kernel->create_basic_block();
            auto *arm_a = kernel->create_basic_block();
            auto *arm_b = kernel->create_basic_block();
            auto *latch = kernel->create_basic_block();
            auto *exit_a = kernel->create_basic_block();
            auto *exit_b = kernel->create_basic_block();
            auto *done = kernel->create_basic_block();
            XIRBuilder b;
            b.set_insertion_point(entry);
            b.br(header);
            b.set_insertion_point(header);
            b.cond_br(pick_a, arm_a, arm_b);
            b.set_insertion_point(arm_a);
            auto *value = b.call(Type::of<uint>(), ArithmeticOp::BINARY_ADD,
                                 {arg_x, module.create_constant_one(Type::of<uint>())});
            b.cond_br(exit_a_cond, exit_a, latch);
            b.set_insertion_point(arm_b);
            b.cond_br(exit_b_cond, exit_b, latch);
            b.set_insertion_point(latch);
            b.br(header);
            b.set_insertion_point(exit_a);
            auto *store_a = b.store(output, value);
            b.br(done);
            b.set_insertion_point(exit_b);
            auto *store_b = b.store(output, module.create_constant_zero(Type::of<uint>()));
            b.br(done);
            b.set_insertion_point(done);
            b.return_void();
            expect(xir_verify_module(&module).succeeded());
            auto info = restructure_cfg_pass_run_on_function(kernel, {.mutation_mode = mutation});
            expect(info.succeeded());
            expect(info.restructured_loop_count == 1u);
            auto verification = xir_verify_module(
                &module, {.require_no_phi = true,
                          .require_unique_merge_blocks = true,
                          .require_canonical_break_continue_targets = true});
            expect(verification.succeeded())
                << (verification.errors.empty() ? "" :
                                                  verification.errors.front().message.c_str());
            expect(store_a->is_linked());
            expect(store_b->is_linked());
            auto loop = find_recovered_loop(kernel);
            expect(loop.entry != nullptr);
            expect(loop.merge != nullptr);
            auto region = collect_owned_region(loop.entry, loop.merge);
            expect(!region.contains(exit_a));
            expect(!region.contains(exit_b));
            expect(reaches(loop.merge, exit_a));
            expect(reaches(loop.merge, exit_b));
            auto again = restructure_cfg_pass_run_on_function(kernel, {.mutation_mode = mutation});
            expect(again.succeeded());
            expect(!again.changed());
        }
    };
    // A multi-exit loop nested inside an already-structured If must not reuse
    // the If's merge block as the selection merge of its exit dispatch: the
    // dispatch arms would reconverge outside that selection's own merge, and an
    // outer not-yet-restructured construct could later cross it. The dispatch
    // therefore always owns a unique merge block that every arm physically
    // reaches before control returns to the enclosing merge.
    "multi_exit_loop_inside_if_reconverges_at_unique_dispatch_merge"_test = [] {
        for (auto mutation : {RestructureCFGMutationMode::TRANSACTIONAL,
                              RestructureCFGMutationMode::IN_PLACE_DISCARDABLE}) {
            Module module;
            auto *kernel = module.create_kernel();
            auto *output = kernel->create_reference_argument(Type::of<uint>());
            auto *take_if = kernel->create_value_argument(Type::of<bool>());
            auto *next_a = kernel->create_value_argument(Type::of<bool>());
            auto *next_b = kernel->create_value_argument(Type::of<bool>());
            auto *entry = kernel->create_body_block();
            auto *header = kernel->create_basic_block();
            auto *body = kernel->create_basic_block();
            auto *exit_a = kernel->create_basic_block();
            auto *exit_b = kernel->create_basic_block();
            auto *after_if = kernel->create_basic_block();
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *if_inst = b.if_(take_if);
            if_inst->set_true_target(header);
            if_inst->set_false_target(after_if);
            if_inst->set_merge_block(after_if);
            b.set_insertion_point(header);
            b.cond_br(next_a, body, exit_a);
            b.set_insertion_point(body);
            b.cond_br(next_b, exit_b, header);
            b.set_insertion_point(exit_a);
            auto *store_a = b.store(output, module.create_constant_zero(Type::of<uint>()));
            b.br(after_if);
            b.set_insertion_point(exit_b);
            auto *store_b = b.store(output, module.create_constant_one(Type::of<uint>()));
            b.br(after_if);
            b.set_insertion_point(after_if);
            b.return_void();
            expect(xir_verify_module(&module).succeeded());
            auto info = restructure_cfg_pass_run_on_function(kernel, {.mutation_mode = mutation});
            expect(info.succeeded());
            expect(info.restructured_loop_count == 1u);
            auto verification = xir_verify_module(
                &module, {.require_no_phi = true,
                          .require_unique_merge_blocks = true,
                          .require_canonical_break_continue_targets = true});
            expect(verification.succeeded())
                << (verification.errors.empty() ? "" :
                                                  verification.errors.front().message.c_str());
            expect(store_a->is_linked());
            expect(store_b->is_linked());
            SwitchInst *dispatch = nullptr;
            size_t switch_count = 0u;
            for (auto *block : kernel->basic_blocks()) {
                if (!block->is_terminated()) { continue; }
                if (!block->terminator()->isa<SwitchInst>()) { continue; }
                dispatch = static_cast<SwitchInst *>(block->terminator());
                ++switch_count;
            }
            expect(switch_count == 1u)
                << "the multi-exit loop must be finalized by exactly one exit dispatch";
            expect(dispatch != nullptr);
            if (dispatch != nullptr) {
                auto *dispatch_merge = dispatch->merge_block();
                expect(dispatch_merge != nullptr);
                expect(dispatch_merge != after_if)
                    << "the exit dispatch must own a merge block unique to it";
                expect(reaches(exit_a, dispatch_merge))
                    << "every dispatch arm must physically reach the dispatch merge";
                expect(reaches(exit_b, dispatch_merge));
                expect(reaches(dispatch_merge, after_if))
                    << "the dispatch merge must hand control back to the If merge";
                auto dispatch_region = collect_owned_region(
                    dispatch->parent_block(), dispatch_merge);
                expect(!dispatch_region.contains(after_if))
                    << "the exit selection must not own the enclosing If merge";
            }
            auto again = restructure_cfg_pass_run_on_function(kernel, {.mutation_mode = mutation});
            expect(again.succeeded());
            expect(!again.changed());
        }
    };

    // Empty `br`-only exit stubs (empty break arms, empty switch cases) are not
    // owned by the natural loop, so the raw immediate exit targets differ even
    // though the loop really has a single exit. Without canonicalization the
    // multi-exit finalization emits a spurious target-state dispatch switch and
    // moves the loop merge in front of the forwarding stubs.
    "loop_with_trivial_empty_exit_stubs_collapses_to_single_exit"_test = [] {
        for (auto mutation : {RestructureCFGMutationMode::TRANSACTIONAL,
                              RestructureCFGMutationMode::IN_PLACE_DISCARDABLE}) {
            Module module;
            auto *kernel = module.create_kernel();
            auto *output = kernel->create_reference_argument(Type::of<uint>());
            auto *stub_a_cond = kernel->create_value_argument(Type::of<bool>());
            auto *stub_b_cond = kernel->create_value_argument(Type::of<bool>());
            auto *back_cond = kernel->create_value_argument(Type::of<bool>());
            auto *entry = kernel->create_body_block();
            auto *header = kernel->create_basic_block();
            auto *middle = kernel->create_basic_block();
            auto *latch = kernel->create_basic_block();
            auto *stub_a = kernel->create_basic_block();
            auto *stub_b = kernel->create_basic_block();
            auto *mid_stub = kernel->create_basic_block();
            auto *stub_c = kernel->create_basic_block();
            auto *post_loop = kernel->create_basic_block();
            XIRBuilder b;
            b.set_insertion_point(entry);
            b.br(header);
            b.set_insertion_point(header);
            b.cond_br(stub_a_cond, middle, stub_a);
            b.set_insertion_point(middle);
            b.cond_br(stub_b_cond, latch, stub_b);
            b.set_insertion_point(latch);
            b.cond_br(back_cond, header, stub_c);
            b.set_insertion_point(stub_a);
            b.br(post_loop);
            b.set_insertion_point(stub_b);
            b.br(mid_stub);
            b.set_insertion_point(mid_stub);
            b.br(post_loop);
            b.set_insertion_point(stub_c);
            b.br(post_loop);
            b.set_insertion_point(post_loop);
            auto *post_store = b.store(output, module.create_constant_one(Type::of<uint>()));
            b.return_void();
            expect(xir_verify_module(&module).succeeded());
            auto info = restructure_cfg_pass_run_on_function(kernel, {.mutation_mode = mutation});
            expect(info.succeeded());
            expect(info.restructured_loop_count == 1u);
            size_t switch_count = 0u;
            for (auto *block : kernel->basic_blocks()) {
                if (!block->is_terminated()) { continue; }
                if (block->terminator()->isa<SwitchInst>()) { ++switch_count; }
            }
            expect(switch_count == 0u)
                << "trivial empty exit stubs must not introduce a target-state dispatch";
            auto verification = xir_verify_module(
                &module, {.require_no_phi = true,
                          .require_unique_merge_blocks = true,
                          .require_canonical_break_continue_targets = true});
            expect(verification.succeeded())
                << (verification.errors.empty() ? "" :
                                                  verification.errors.front().message.c_str());
            auto loop = find_recovered_loop(kernel);
            expect(loop.entry != nullptr);
            expect(loop.merge != nullptr);
            auto region = collect_owned_region(loop.entry, loop.merge);
            expect(!region.contains(post_loop))
                << "the post-loop block must not be owned by the loop construct";
            expect(post_store->is_linked());
            expect(reaches(loop.merge, post_loop))
                << "the loop merge must reach the post-loop block";
            auto again = restructure_cfg_pass_run_on_function(kernel, {.mutation_mode = mutation});
            expect(again.succeeded());
            expect(!again.changed());
        }
    };

    // A multi-exit natural loop whose exit paths execute only strictly
    // thread-local instructions (local-alloca loads/stores plus pure ALU) on an
    // acyclic, header-dominated DAG before converging on one post-loop block
    // must have that epilogue absorbed into the loop region so the loop stays
    // single-exit. Otherwise `destructure_cfg`'s erased loop boundary leaves
    // those blocks without a latch, the loop appears to have several exits, and
    // the multi-exit finalization emits a spurious `exit_sel` dispatch switch.
    // Any non-local effect (buffer/atomic store, barrier, subgroup collective,
    // call) still keeps the dispatch so convergence is never delayed.
    "multi_exit_loop_with_pure_local_epilogue_collapses_before_side_effect_merge"_test = [] {
        for (auto mutation : {RestructureCFGMutationMode::TRANSACTIONAL,
                              RestructureCFGMutationMode::IN_PLACE_DISCARDABLE}) {
            Module module;
            auto *kernel = module.create_kernel();
            auto *output = kernel->create_reference_argument(Type::of<uint>());
            auto *cond_a = kernel->create_value_argument(Type::of<bool>());
            auto *cond_b = kernel->create_value_argument(Type::of<bool>());
            auto *entry = kernel->create_body_block();
            auto *header = kernel->create_basic_block();
            auto *body = kernel->create_basic_block();
            auto *exit_a = kernel->create_basic_block();
            auto *exit_b = kernel->create_basic_block();
            auto *post_loop = kernel->create_basic_block();
            auto *zero = module.create_constant_zero(Type::of<uint>());
            auto *one = module.create_constant_one(Type::of<uint>());
            uint32_t two_raw = 2u;
            auto *two = module.create_constant(Type::of<uint>(), &two_raw);
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *acc = b.alloca_local(Type::of<uint>());
            b.store(acc, zero);
            b.br(header);
            b.set_insertion_point(header);
            b.cond_br(cond_a, body, exit_a);
            b.set_insertion_point(body);
            b.cond_br(cond_b, exit_b, header);
            b.set_insertion_point(exit_a);
            auto *load_a = b.load(Type::of<uint>(), acc);
            auto *bump_a = b.call(Type::of<uint>(), ArithmeticOp::BINARY_ADD, {load_a, one});
            b.store(acc, bump_a);
            b.br(post_loop);
            b.set_insertion_point(exit_b);
            auto *load_b = b.load(Type::of<uint>(), acc);
            auto *bump_b = b.call(Type::of<uint>(), ArithmeticOp::BINARY_ADD, {load_b, two});
            auto *local_store = b.store(acc, bump_b);
            b.br(post_loop);
            b.set_insertion_point(post_loop);
            auto *final_load = b.load(Type::of<uint>(), acc);
            auto *post_store = b.store(output, final_load);
            b.return_void();
            expect(xir_verify_module(&module).succeeded());
            auto info = restructure_cfg_pass_run_on_function(kernel, {.mutation_mode = mutation});
            expect(info.succeeded());
            expect(info.restructured_loop_count == 1u);
            size_t switch_count = 0u;
            for (auto *block : kernel->basic_blocks()) {
                if (!block->is_terminated()) { continue; }
                if (block->terminator()->isa<SwitchInst>()) { ++switch_count; }
            }
            expect(switch_count == 0u)
                << "a strictly thread-local loop epilogue must not introduce a target-state dispatch";
            auto verification = xir_verify_module(
                &module, {.require_no_phi = true,
                          .require_unique_merge_blocks = true,
                          .require_canonical_break_continue_targets = true});
            expect(verification.succeeded())
                << (verification.errors.empty() ? "" :
                                                  verification.errors.front().message.c_str());
            auto loop = find_recovered_loop(kernel);
            expect(loop.entry != nullptr);
            expect(loop.merge != nullptr);
            auto region = collect_owned_region(loop.entry, loop.merge);
            expect(!region.contains(post_loop))
                << "the side-effecting post-loop block must stay outside the loop";
            expect(reaches(loop.merge, post_loop))
                << "the loop merge must reach the post-loop block";
            expect(local_store->is_linked());
            expect(post_store->is_linked());
            auto again = restructure_cfg_pass_run_on_function(kernel, {.mutation_mode = mutation});
            expect(again.succeeded());
            expect(!again.changed());
        }
    };

}
