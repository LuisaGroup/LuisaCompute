#include "coro_scope_reachability.h"

#include <algorithm>
#include <cstdlib>
#include <deque>
#include <limits>
#include <utility>

#include <luisa/ast/type_registry.h>
#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/algorithm.h>
#include <luisa/core/stl/hash.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/store.h>

#include "coro_guarded_scalar_relation.h"
#include "coro_scalar_relation_liveness.h"
#include "coro_semantic_graph.h"

namespace luisa::compute::xir::detail {
namespace {
using Set = CoroBooleanSetManager::Set;

constexpr size_t kMaxSelectorReachabilityStates = 65536u;

[[nodiscard]] bool is_boolean(Value *value) noexcept {
    return value != nullptr && value->type() == Type::of<bool>();
}

[[nodiscard]] luisa::unordered_map<Value *, uint32_t> collect_return_selectors(
    const CoroSemanticGraph &graph) noexcept {
    luisa::unordered_map<Value *, uint32_t> selectors;
    for (size_t block_id = 0u; block_id < graph.block_count(); ++block_id) {
        for (auto *instruction : graph.block(block_id)->instructions()) {
            if (!instruction->isa<AllocaInst>()) { continue; }
            auto *slot = static_cast<AllocaInst *>(instruction);
            if (slot->op() != AllocaOp::LOCAL ||
                slot->coro_return_selector() == 0u ||
                slot->type() != Type::of<uint32_t>()) {
                continue;
            }
            bool valid_slot = true;
            bool has_indexed_branch_use = false;
            for (auto *use : slot->use_list()) {
                auto *user = use == nullptr ? nullptr : use->user();
                if (user == nullptr) {
                    valid_slot = false;
                    break;
                }
                if (user->isa<StoreInst>()) {
                    auto *store = static_cast<StoreInst *>(user);
                    uint64_t site = 0u;
                    if (store->variable() != slot ||
                        !try_decode_constant_nonnegative_integer(store->value(), site) ||
                        site > std::numeric_limits<uint32_t>::max()) {
                        valid_slot = false;
                        break;
                    }
                } else if (user->isa<LoadInst>()) {
                    auto *load = static_cast<LoadInst *>(user);
                    if (load->variable() != slot) {
                        valid_slot = false;
                        break;
                    }
                    for (auto *lu : load->use_list()) {
                        auto *luser = lu == nullptr ? nullptr : lu->user();
                        if (luser == nullptr ||
                            !luser->isa<IndexedBranchInst>() ||
                            static_cast<IndexedBranchInst *>(luser)->value() != load ||
                            static_cast<IndexedBranchInst *>(luser)->parent_block() != load->parent_block()) {
                            valid_slot = false;
                            break;
                        }
                        has_indexed_branch_use = true;
                    }
                    if (!valid_slot) { break; }
                } else {
                    valid_slot = false;
                    break;
                }
            }
            if (valid_slot && has_indexed_branch_use) {
                auto next_id = static_cast<uint32_t>(selectors.size());
                selectors.emplace(slot, next_id);
            }
        }
    }
    return selectors;
}

// The first precision tier tracks exact scalar slots, not address guesses.
// An escaped address, GEP/cast or ordinary reference call disqualifies that
// slot completely. Loads through it are then unknown producers. In particular
// a callee's failure to MUST-write never means it cannot MAY-write.
[[nodiscard]] bool is_private_boolean_slot(AllocaInst *slot) noexcept {
    if (!is_boolean(slot) || slot->op() != AllocaOp::LOCAL) { return false; }
    for (auto *use : slot->use_list()) {
        auto *user = use->user();
        if (user->isa<LoadInst>()) {
            if (static_cast<LoadInst *>(user)->variable() != slot) { return false; }
        } else if (user->isa<StoreInst>()) {
            if (static_cast<StoreInst *>(user)->variable() != slot) { return false; }
        } else if (user->isa<CoroSuspendInst>()) {
            // Verified Extension pointer operands have explicit write effects
            // at the semantic suspension boundary, handled below.
            auto *suspend = static_cast<CoroSuspendInst *>(user);
            if (suspend->frame() == slot) { return false; }
            auto found = false;
            for (size_t i = 0u; i < suspend->extension_binding_value_count(); ++i) {
                found |= suspend->extension_binding_value(i) == slot;
            }
            for (size_t i = 0u; i < suspend->bridge_slot_count(); ++i) {
                found |= suspend->bridge_slot_value(i) == slot;
            }
            if (!found) { return false; }
        } else { return false; }
    }
    return true;
}

struct BooleanTransfer {
    CoroBooleanSetManager &sets;
    const luisa::unordered_set<Value *> &slots;

    // A load's SSA result is a snapshot: never reinterpret that old result as
    // the memory slot after a later store. Every SSA definition below replaces
    // facts from its previous dynamic execution before adding its new value.
    [[nodiscard]] Set truth(Value *value, bool positive) noexcept {
        if (!is_boolean(value) || value->is_lvalue()) { return sets.universe(); }
        if (value->isa<Constant>()) {
            return static_cast<Constant *>(value)->as<bool>() == positive ?
                       sets.universe() : sets.empty_set();
        }
        switch (value->derived_value_tag()) {
            case DerivedValueTag::ARGUMENT:
            case DerivedValueTag::INSTRUCTION:
                return sets.literal(value, positive);
            default: return sets.universe();
        }
    }

    [[nodiscard]] Set assign_formula(Set state, Value *destination,
                                     Set yes, Set no) noexcept {
        // Formulas never mention their destination's old dynamic instance:
        // raw CFG has no Phi; store operands are SSA snapshots, not lvalues.
        auto old = sets.forget(state, destination);
        auto relation = sets.unite(
            sets.intersect(sets.literal(destination, true), yes),
            sets.intersect(sets.literal(destination, false), no));
        return sets.intersect(old, relation);
    }

    [[nodiscard]] Set apply(Set state, Instruction *instruction) noexcept {
        if (instruction->isa<AllocaInst>()) {
            return slots.contains(instruction) ? sets.forget(state, instruction) : state;
        }
        if (instruction->isa<StoreInst>()) {
            auto *store = static_cast<StoreInst *>(instruction);
            if (slots.contains(store->variable())) {
                return assign_formula(state, store->variable(),
                                      truth(store->value(), true), truth(store->value(), false));
            }
            return state;
        }
        if (instruction->isa<CoroSuspendInst>()) {
            auto *suspend = static_cast<CoroSuspendInst *>(instruction);
            for (auto &&extension : suspend->extensions()) {
                for (auto binding : extension->bindings()) {
                    // Boundary-only bindings may also be written by an
                    // immediate lowering handler. Storage lifetime is not a
                    // no-write contract for executable reachability.
                    if (binding.access == CoroSuspendBindingAccess::read) { continue; }
                    auto *value = suspend->extension_binding_value(binding.index);
                    if (slots.contains(value)) { state = sets.forget(state, value); }
                }
            }
            for (size_t bi = 0u; bi < suspend->bridge_slot_count(); ++bi) {
                if (suspend->bridge_slot_access(bi) == CoroSuspendBridgeAccess::READ) { continue; }
                auto *value = suspend->bridge_slot_value(bi);
                if (slots.contains(value)) { state = sets.forget(state, value); }
            }
            return state;
        }
        if (!is_boolean(instruction) || instruction->is_lvalue()) { return state; }
        if (instruction->isa<LoadInst>()) {
            auto *load = static_cast<LoadInst *>(instruction);
            if (slots.contains(load->variable())) {
                return sets.assign(state, instruction, load->variable(), true, luisa::nullopt);
            }
        } else if (instruction->isa<ArithmeticInst>()) {
            auto *arithmetic = static_cast<ArithmeticInst *>(instruction);
            auto count = arithmetic->operand_count();
            if (count == 1u && is_boolean(arithmetic->operand(0u)) &&
                arithmetic->op() == ArithmeticOp::UNARY_BIT_NOT) {
                return assign_formula(state, instruction, truth(arithmetic->operand(0u), false),
                                      truth(arithmetic->operand(0u), true));
            }
            if (count == 2u && is_boolean(arithmetic->operand(0u)) &&
                is_boolean(arithmetic->operand(1u))) {
                auto a = truth(arithmetic->operand(0u), true);
                auto na = truth(arithmetic->operand(0u), false);
                auto b = truth(arithmetic->operand(1u), true);
                auto nb = truth(arithmetic->operand(1u), false);
                switch (arithmetic->op()) {
                    case ArithmeticOp::BINARY_BIT_AND:
                        return assign_formula(state, instruction, sets.intersect(a, b), sets.unite(na, nb));
                    case ArithmeticOp::BINARY_BIT_OR:
                        return assign_formula(state, instruction, sets.unite(a, b), sets.intersect(na, nb));
                    case ArithmeticOp::BINARY_BIT_XOR:
                    case ArithmeticOp::BINARY_EQUAL:
                    case ArithmeticOp::BINARY_NOT_EQUAL: {
                        auto same = sets.unite(sets.intersect(a, b), sets.intersect(na, nb));
                        auto different = sets.unite(sets.intersect(a, nb), sets.intersect(na, b));
                        auto equal = arithmetic->op() == ArithmeticOp::BINARY_EQUAL;
                        return assign_formula(state, instruction, equal ? same : different,
                                              equal ? different : same);
                    }
                    default: break;
                }
            }
        }
        // A fresh unknown value includes both outcomes. This includes resource
        // reads, calls, comparisons outside the Boolean domain and special ops.
        return sets.forget(state, instruction);
    }
};

[[nodiscard]] bool analyze_coro_scope_reachability_impl(
    FunctionDefinition *definition,
    bool track_return_selectors,
    CoroScopeReachability &result) noexcept {
    Clock phase_clock;
    auto *profile = std::getenv("LUISA_CORO_PROFILE_COMPILATION");
    auto checkpoint = [&](luisa::string_view phase) {
        if (profile != nullptr && luisa::string_view{profile} == "1") {
            LUISA_INFO("Coroutine reachability phase '{}': {:.3f} ms.", phase, phase_clock.toc());
            phase_clock.tic();
        }
    };
    result = {};
    CoroSemanticGraph graph{definition};
    if (!graph.valid()) { return true; }

    auto selectors = track_return_selectors ?
                         collect_return_selectors(graph) :
                         luisa::unordered_map<Value *, uint32_t>{};

    luisa::unordered_set<Value *> slots;
    luisa::vector<Value *> predicates;
    luisa::unordered_map<size_t, uint32_t> resume_tokens;
    for (size_t block_id = 0u; block_id < graph.block_count(); ++block_id) {
        for (auto *instruction : graph.block(block_id)->instructions()) {
            if (instruction->isa<CoroResumeInst>()) {
                resume_tokens.emplace(block_id, static_cast<CoroResumeInst *>(instruction)->token());
            }
            if (instruction->isa<AllocaInst>()) {
                if (is_private_boolean_slot(static_cast<AllocaInst *>(instruction))) {
                    slots.emplace(instruction);
                    predicates.emplace_back(instruction);
                }
            } else if (is_boolean(instruction) && !instruction->is_lvalue()) {
                predicates.emplace_back(instruction);
            }
        }
    }
    for (auto *argument : definition->arguments()) {
        if (is_boolean(argument) && !argument->is_lvalue()) { predicates.emplace_back(argument); }
    }

    CoroBooleanSemanticValues uses, definitions;
    for (size_t block_id = 0u; block_id < graph.block_count(); ++block_id) {
        for (auto *instruction : graph.block(block_id)->instructions()) {
            if (is_boolean(instruction) && !instruction->is_lvalue()) {
                definitions[instruction].emplace_back(instruction);
            }
            for (auto *use : instruction->operand_uses()) {
                auto *operand = use->value();
                if (is_boolean(operand) && !operand->is_lvalue() && !operand->isa<Constant>()) {
                    uses[instruction].emplace_back(operand);
                }
            }
            if (instruction->isa<AllocaInst>() && slots.contains(instruction)) {
                definitions[instruction].emplace_back(instruction);
            } else if (instruction->isa<LoadInst>()) {
                auto *pointer = static_cast<LoadInst *>(instruction)->variable();
                if (slots.contains(pointer)) { uses[instruction].emplace_back(pointer); }
            } else if (instruction->isa<StoreInst>()) {
                auto *pointer = static_cast<StoreInst *>(instruction)->variable();
                if (slots.contains(pointer)) { definitions[instruction].emplace_back(pointer); }
            } else if (instruction->isa<CoroSuspendInst>()) {
                auto *suspend = static_cast<CoroSuspendInst *>(instruction);
                for (auto &&extension : suspend->extensions()) {
                    for (auto binding : extension->bindings()) {
                        if (binding.access != CoroSuspendBindingAccess::read) {
                            auto *value = suspend->extension_binding_value(binding.index);
                            if (slots.contains(value)) { definitions[instruction].emplace_back(value); }
                        }
                    }
                }
                for (size_t bi = 0u; bi < suspend->bridge_slot_count(); ++bi) {
                    if (suspend->bridge_slot_access(bi) != CoroSuspendBridgeAccess::READ) {
                        auto *value = suspend->bridge_slot_value(bi);
                        if (slots.contains(value)) { definitions[instruction].emplace_back(value); }
                    }
                }
            }
        }
    }
    luisa::vector<uint8_t> active(graph.block_count(), 1u);
    checkpoint("semantic values");
    CoroBooleanPredicateLiveness liveness{
        graph, active, graph.block_count(), predicates, uses, definitions};
    checkpoint("predicate liveness");
    CoroBooleanSetManager sets;
    BooleanTransfer transfer{sets, slots};

    using SparseCtx = luisa::vector<std::pair<uint32_t, uint32_t>>;
    struct SparseCtxHash {
        [[nodiscard]] size_t operator()(const SparseCtx &ctx) const noexcept {
            auto h = luisa::hash64_default_seed;
            auto sz = ctx.size();
            h = luisa::hash64(&sz, sizeof(sz), h);
            if (!ctx.empty()) {
                h = luisa::hash64(ctx.data(), ctx.size() * sizeof(ctx[0]), h);
            }
            return static_cast<size_t>(h);
        }
    };
    luisa::vector<SparseCtx> contexts;
    luisa::unordered_map<SparseCtx, uint32_t, SparseCtxHash> context_ids;
    auto intern_context = [&](SparseCtx ctx) noexcept -> uint32_t {
        if (auto it = context_ids.find(ctx); it != context_ids.end()) {
            return it->second;
        }
        auto id = static_cast<uint32_t>(contexts.size());
        context_ids.emplace(ctx, id);
        contexts.emplace_back(std::move(ctx));
        return id;
    };
    auto update_context = [&](uint32_t ctx_id, uint32_t sel_idx, uint32_t val) noexcept -> uint32_t {
        const auto &cur = contexts[ctx_id];
        auto it = std::lower_bound(
            cur.begin(), cur.end(), sel_idx,
            [](const auto &entry, uint32_t key) noexcept { return entry.first < key; });
        if (it != cur.end() && it->first == sel_idx) {
            if (it->second == val) { return ctx_id; }
        } else if (val == 0u) {
            return ctx_id;
        }
        SparseCtx next;
        next.reserve(cur.size() + 1u);
        for (auto pos = cur.begin(); pos != it; ++pos) { next.emplace_back(*pos); }
        if (val != 0u) { next.emplace_back(sel_idx, val); }
        for (auto pos = (it != cur.end() && it->first == sel_idx) ? std::next(it) : it;
             pos != cur.end(); ++pos) {
            next.emplace_back(*pos);
        }
        return intern_context(std::move(next));
    };
    auto lookup_context = [&](uint32_t ctx_id, uint32_t sel_idx) noexcept -> uint32_t {
        const auto &cur = contexts[ctx_id];
        auto it = std::lower_bound(
            cur.begin(), cur.end(), sel_idx,
            [](const auto &entry, uint32_t key) noexcept { return entry.first < key; });
        return (it != cur.end() && it->first == sel_idx) ? it->second : 0u;
    };

    struct State {
        uint32_t owner;
        size_t block;
        uint32_t selector_ctx;
        Set incoming{CoroBooleanSetManager::empty_set()};
        bool queued{false};
    };
    struct StateKey {
        uint32_t owner;
        uint32_t selector_ctx;
        size_t block;
        [[nodiscard]] bool operator==(const StateKey &) const noexcept = default;
    };
    struct StateKeyHash {
        [[nodiscard]] size_t operator()(const StateKey &k) const noexcept {
            return static_cast<size_t>(luisa::hash64(&k, sizeof(k), luisa::hash64_default_seed));
        }
    };
    struct OwnerBlockKey {
        uint32_t owner;
        uint32_t pad{0u};
        size_t block;
        [[nodiscard]] bool operator==(const OwnerBlockKey &) const noexcept = default;
    };
    struct OwnerBlockKeyHash {
        [[nodiscard]] size_t operator()(const OwnerBlockKey &k) const noexcept {
            return static_cast<size_t>(luisa::hash64(&k, sizeof(k), luisa::hash64_default_seed));
        }
    };
    struct IndexedArmSummary {
        luisa::vector<uint64_t> case_values;
        bool allow_default{false};
        bool unconstrained{false};
    };

    luisa::unordered_map<StateKey, size_t, StateKeyHash> state_ids;
    luisa::vector<State> states;
    std::deque<size_t> worklist;
    luisa::unordered_map<OwnerBlockKey, uint8_t, OwnerBlockKeyHash> branch_arms;
    luisa::unordered_map<OwnerBlockKey, IndexedArmSummary, OwnerBlockKeyHash> indexed_summaries;
    bool budget_exceeded = false;

    auto enqueue = [&](uint32_t owner, size_t block, uint32_t selector_ctx, Set incoming) noexcept {
        if (budget_exceeded || CoroBooleanSetManager::is_empty(incoming)) { return; }
        if (auto resume = resume_tokens.find(block); resume != resume_tokens.end()) {
            owner = resume->second;
        }
        // Remove branch history only after its outgoing states were refined.
        // This also projects values that die on only this incoming edge.
        incoming = sets.project(incoming, liveness.live_in(block));
        auto [iter, inserted] = state_ids.try_emplace(
            StateKey{owner, selector_ctx, block}, states.size());
        if (inserted) {
            if (!selectors.empty() && states.size() >= kMaxSelectorReachabilityStates) {
                budget_exceeded = true;
                return;
            }
            states.push_back({owner, block, selector_ctx});
        }
        auto id = iter->second;
        auto joined = sets.unite(states[id].incoming, incoming);
        if (joined != states[id].incoming) {
            states[id].incoming = joined;
            if (!states[id].queued) {
                states[id].queued = true;
                worklist.emplace_back(id);
            }
        }
    };
    const auto initial_ctx = intern_context({});
    enqueue(0u, graph.block_id(definition->body_block()), initial_ctx, sets.universe());
    while (!worklist.empty() && !budget_exceeded) {
        auto id = worklist.front();
        worklist.pop_front();
        states[id].queued = false;
        auto owner = states[id].owner;
        auto block_id = states[id].block;
        auto cur_ctx = states[id].selector_ctx;
        auto *block = graph.block(block_id);
        auto *term = block->terminator();
        auto *indexed_term = term != nullptr && term->isa<IndexedBranchInst>() ?
                                 static_cast<IndexedBranchInst *>(term) :
                                 nullptr;
        luisa::optional<uint32_t> dispatch_site;
        auto outgoing = states[id].incoming;
        for (auto *instruction : block->instructions()) {
            // Snapshot return-selector loads before a trailing store resets
            // the selector in the same exit block (as emitted by coro_call).
            if (!selectors.empty()) {
                if (instruction->isa<LoadInst>()) {
                    auto *load = static_cast<LoadInst *>(instruction);
                    if (auto it = selectors.find(load->variable()); it != selectors.end()) {
                        if (indexed_term != nullptr && indexed_term->value() == load) {
                            dispatch_site = lookup_context(cur_ctx, it->second);
                        }
                    }
                } else if (instruction->isa<StoreInst>()) {
                    auto *store = static_cast<StoreInst *>(instruction);
                    if (auto it = selectors.find(store->variable()); it != selectors.end()) {
                        uint64_t site = 0u;
                        if (try_decode_constant_nonnegative_integer(store->value(), site) &&
                            site <= std::numeric_limits<uint32_t>::max()) {
                            cur_ctx = update_context(
                                cur_ctx, it->second, static_cast<uint32_t>(site));
                        }
                    }
                }
            }
            outgoing = transfer.apply(outgoing, instruction);
            // Existential projection after the final use preserves every
            // concrete valuation without retaining unrelated long-block
            // history. Keep terminator conditions through branch refinement.
            if (!instruction->is_terminator()) {
                for (auto *predicate : liveness.dead_after(instruction)) {
                    outgoing = sets.forget(outgoing, predicate);
                }
            }
        }
        if (term->isa<ConditionalBranchInst>()) {
            auto *branch = static_cast<ConditionalBranchInst *>(term);
            for (auto positive : {true, false}) {
                auto next = sets.intersect(outgoing, transfer.truth(branch->condition(), positive));
                if (!sets.is_empty(next)) {
                    branch_arms[OwnerBlockKey{owner, 0u, block_id}] |= positive ? 1u : 2u;
                    auto *successor = positive ? branch->true_block() : branch->false_block();
                    enqueue(owner, graph.block_id(successor), cur_ctx, next);
                }
            }
        } else if (indexed_term != nullptr) {
            if (!sets.is_empty(outgoing)) {
                auto &summary = indexed_summaries[OwnerBlockKey{owner, 0u, block_id}];
                if (dispatch_site.has_value()) {
                    const auto target_val = IndexedBranchInst::canonicalize_case_value(
                        indexed_term->value()->type(), *dispatch_site);
                    bool matched_case = false;
                    for (size_t i = 0u; i < indexed_term->case_count(); ++i) {
                        if (indexed_term->case_value(i) == target_val) {
                            matched_case = true;
                            summary.case_values.emplace_back(target_val);
                            if (auto *succ = indexed_term->case_block(i)) {
                                enqueue(owner, graph.block_id(succ), cur_ctx, outgoing);
                            }
                        }
                    }
                    if (!matched_case) {
                        summary.allow_default = true;
                        if (auto *def_succ = indexed_term->default_block()) {
                            enqueue(owner, graph.block_id(def_succ), cur_ctx, outgoing);
                        }
                    }
                } else {
                    summary.unconstrained = true;
                    for (auto successor : graph.successors(block_id)) {
                        enqueue(owner, successor, cur_ctx, outgoing);
                    }
                }
            }
        } else {
            for (auto successor : graph.successors(block_id)) {
                enqueue(owner, successor, cur_ctx, outgoing);
            }
        }
    }
    if (budget_exceeded) { return false; }
    checkpoint("Boolean propagation");
    for (const auto &state : states) {
        auto *block = graph.block(state.block);
        auto &scope = result.scopes[state.owner];
        scope.blocks.emplace(block);
    }
    for (const auto &[key, arms] : branch_arms) {
        if (arms == 1u || arms == 2u) {
            auto *block = graph.block(key.block);
            auto *branch = static_cast<ConditionalBranchInst *>(block->terminator());
            result.scopes[key.owner].selected_successors.emplace(
                block, arms == 1u ? branch->true_block() : branch->false_block());
        }
    }
    luisa::vector<uint64_t> unique_ib_cases;
    for (auto &[key, summary] : indexed_summaries) {
        if (summary.unconstrained) { continue; }
        auto *block = graph.block(key.block);
        auto *ib = static_cast<IndexedBranchInst *>(block->terminator());
        luisa::sort(summary.case_values.begin(), summary.case_values.end());
        summary.case_values.erase(
            std::unique(summary.case_values.begin(), summary.case_values.end()),
            summary.case_values.end());
        unique_ib_cases.clear();
        unique_ib_cases.reserve(ib->case_count());
        for (size_t i = 0u; i < ib->case_count(); ++i) {
            unique_ib_cases.emplace_back(ib->case_value(i));
        }
        luisa::sort(unique_ib_cases.begin(), unique_ib_cases.end());
        unique_ib_cases.erase(
            std::unique(unique_ib_cases.begin(), unique_ib_cases.end()),
            unique_ib_cases.end());
        if (!summary.allow_default || summary.case_values.size() < unique_ib_cases.size()) {
            luisa::vector<BasicBlock *> successors;
            auto append_unique_succ = [&](BasicBlock *s) noexcept {
                if (s != nullptr &&
                    std::find(successors.begin(), successors.end(), s) == successors.end()) {
                    successors.emplace_back(s);
                }
            };
            for (size_t i = 0u; i < ib->case_count(); ++i) {
                if (std::binary_search(summary.case_values.begin(),
                                       summary.case_values.end(),
                                       ib->case_value(i))) {
                    append_unique_succ(ib->case_block(i));
                }
            }
            if (summary.allow_default) {
                append_unique_succ(ib->default_block());
            }
            if (!successors.empty()) {
                auto &dst = result.scopes[key.owner].allowed_indexed_branches[block];
                dst.case_values = std::move(summary.case_values);
                dst.successors = std::move(successors);
                dst.allow_default = summary.allow_default;
            }
        }
    }
    result.valid = true;
    result.widened = sets.widened();
    result.state_count = states.size();
    return true;
}
}// namespace

CoroScopeReachability analyze_coro_scope_reachability(
    FunctionDefinition *definition) noexcept {
    CoroScopeReachability result;
    if (!analyze_coro_scope_reachability_impl(definition, true, result)) {
        static_cast<void>(analyze_coro_scope_reachability_impl(definition, false, result));
        result.widened = true;
    }
    return result;
}
}// namespace luisa::compute::xir::detail
