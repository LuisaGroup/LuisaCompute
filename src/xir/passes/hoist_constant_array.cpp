// Hoist a fully constant-initialized local array into an aggregate constant.
//
// `alloca T[N]` whose `N` elements are each written by a constant store in the
// function entry block, and whose pointer never escapes, is exactly equal to a
// `Constant` of type `array<T, N>`: the array is dead storage that only forwards
// those bytes. Replacing element loads with `EXTRACT(constant, i)` keeps the
// value identical while removing the local memory traffic entirely, which is
// what by-value aggregate arguments (`float4 v[4]`-shaped kernel params) lower
// to.
//
// Every rejection path is fail-closed: a partially initialized array, a
// non-constant store, a dynamic store index, a store outside the entry block, a
// store after the first load, an escaping pointer, or an annotated memory
// instruction all leave the function untouched.

#include <luisa/xir/passes/hoist_constant_array.h>

#include <luisa/ast/type.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/pass_pipeline.h>

#include <cstring>
#include <algorithm>
#include <limits>

namespace luisa::compute::xir {

namespace detail {

namespace hoist_constant_array_detail {

// One `EXTRACT` step of the address path from the array value to the loaded
// sub-object.
struct ExtractStep {
    Value *index{nullptr};
    const Type *result_type{nullptr};
};

struct Candidate {
    AllocaInst *alloca{nullptr};
    const Type *array_type{nullptr};
    const Type *element_type{nullptr};
    size_t dimension{0u};
    size_t element_size{0u};
    luisa::vector<GEPInst *> derived_geps;
    luisa::vector<LoadInst *> loads;
    luisa::vector<StoreInst *> stores;
};

[[nodiscard]] static bool decode_index(Value *value, uint64_t &result) noexcept {
    return try_decode_constant_nonnegative_integer(value, result);
}

// Walks the index path from `base_type` down through nested array elements,
// appending one `EXTRACT` step per index. Returns the reached type, or null when
// the path does not stay inside arrays. A dynamic index is accepted: the
// `EXTRACT` on the hoisted aggregate reproduces exactly the same (possibly
// undefined) access as the original local memory read.
[[nodiscard]] static const Type *append_extract_steps(
    const Type *base_type, luisa::span<Value *const> indices,
    luisa::vector<ExtractStep> &steps) noexcept {
    auto *current = base_type;
    for (auto *index : indices) {
        if (current == nullptr || !current->is_array()) { return nullptr; }
        // Constant indices are bound checked; a dynamic index keeps the
        // original (already checked or already undefined) semantics, which is
        // exactly what the `EXTRACT` on the hoisted aggregate reproduces.
        uint64_t decoded = 0u;
        if (decode_index(index, decoded) && decoded >= current->dimension()) {
            return nullptr;
        }
        current = current->element();
        if (current == nullptr) { return nullptr; }
        steps.push_back(ExtractStep{index, current});
    }
    return current;
}

// Collects the `EXTRACT` path and the final type of a pointer that is either the
// allocation itself or a (possibly nested) `GEP` chain rooted at it.
[[nodiscard]] static const Type *collect_extract_path(
    Value *pointer, Value *root, const Type *array_type,
    luisa::vector<ExtractStep> &steps) noexcept {
    luisa::vector<GEPInst *> chain;
    auto *cursor = pointer;
    while (cursor != nullptr && cursor->isa<Instruction>()) {
        auto *inst = static_cast<Instruction *>(cursor);
        if (!inst->isa<GEPInst>()) { break; }
        auto *gep = static_cast<GEPInst *>(inst);
        chain.push_back(gep);
        cursor = gep->base();
    }
    if (cursor == nullptr || cursor != root) { return nullptr; }
    auto *current = array_type;
    for (auto iter = chain.rbegin(); iter != chain.rend(); ++iter) {
        auto *gep = *iter;
        luisa::vector<Value *> indices;
        indices.reserve(gep->index_count());
        for (auto i = 0u; i < gep->index_count(); ++i) {
            indices.push_back(gep->index(i));
        }
        current = append_extract_steps(current, indices, steps);
        if (current == nullptr) { return nullptr; }
    }
    return current;
}

// True when the allocation can be a hoisting candidate at all.
[[nodiscard]] static bool is_candidate_alloca(
    AllocaInst *alloca, const Type *&array_type, const Type *&element_type,
    size_t &dimension, size_t &element_size) noexcept {
    if (alloca == nullptr || alloca->op() != AllocaOp::LOCAL) { return false; }
    if (!alloca->metadata_list().empty()) { return false; }
    auto *type = alloca->type();
    if (type == nullptr || !type->is_array()) { return false; }
    auto dim = type->dimension();
    if (dim == 0u) { return false; }
    auto *elem = type->element();
    if (elem == nullptr || elem->size() == 0u) { return false; }
    auto total = type->size();
    if (total == 0u || total > 64u * 1024u) { return false; }
    if (total != static_cast<size_t>(dim) * elem->size()) { return false; }
    array_type = type;
    element_type = elem;
    dimension = dim;
    element_size = elem->size();
    return true;
}

// Traces every use of the allocation and of the `GEP`s derived from it. Any use
// that is not a derived `GEP` (with the pointer as its base), a store into the
// pointer, or a load from the pointer rejects the candidate.
[[nodiscard]] static bool collect_uses(AllocaInst *alloca, Candidate &candidate) noexcept {
    luisa::vector<Value *> frontier;
    frontier.push_back(alloca);
    luisa::unordered_map<Value *, bool> visited;
    visited.insert_or_assign(alloca, true);
    while (!frontier.empty()) {
        auto *pointer = frontier.back();
        frontier.pop_back();
        for (auto &&use : pointer->use_list()) {
            if (use == nullptr) { continue; }
            auto *user = use->user();
            if (user == nullptr || !user->isa<Instruction>()) { return false; }
            auto *inst = static_cast<Instruction *>(user);
            if (inst->isa<GEPInst>()) {
                auto *gep = static_cast<GEPInst *>(inst);
                if (gep->base() != pointer) { return false; }
                if (gep->index_count() == 0u) { return false; }
                if (visited.erase(gep) == 0u) {
                    visited.insert_or_assign(gep, true);
                    candidate.derived_geps.push_back(gep);
                    frontier.push_back(gep);
                }
                continue;
            }
            if (inst->isa<StoreInst>()) {
                auto *store = static_cast<StoreInst *>(inst);
                if (store->variable() != pointer) { return false; }
                if (!store->metadata_list().empty()) { return false; }
                candidate.stores.push_back(store);
                continue;
            }
            if (inst->isa<LoadInst>()) {
                auto *load = static_cast<LoadInst *>(inst);
                if (load->variable() != pointer) { return false; }
                if (!load->metadata_list().empty()) { return false; }
                candidate.loads.push_back(load);
                continue;
            }
            // Call/atomic/phi/cast/resource/... uses escape the allocation.
            return false;
        }
    }
    return true;
}

// Rebuilds the exact byte image of the array from the entry-block stores.
// Returns false when any store is not a plain constant initialization.
[[nodiscard]] static bool materialize_image(
    Module *module, Candidate &candidate, AllocaInst *alloca,
    BasicBlock *entry, luisa::vector<std::byte> &buffer,
    luisa::vector<uint8_t> &initialized) noexcept {
    if (module == nullptr || entry == nullptr) { return false; }
    // Program order inside the entry block, used to prove that every store
    // happens before the first load of the array.
    luisa::unordered_map<Instruction *, size_t> order;
    size_t position = 0u;
    for (auto *inst : entry->instructions()) {
        order.insert_or_assign(inst, position++);
    }
    auto first_load_position = std::numeric_limits<size_t>::max();
    for (auto *load : candidate.loads) {
        if (load->parent_block() != entry) { continue; }
        auto iter = order.find(load);
        if (iter == order.end()) { return false; }
        first_load_position = std::min(first_load_position, iter->second);
    }
    buffer.assign(candidate.array_type->size(), std::byte{0});
    initialized.assign(candidate.dimension, 0u);
    // Stores must be replayed in *program* order so that a later constant store
    // to the same element wins, exactly as the local memory semantics require.
    luisa::unordered_map<StoreInst *, bool> pending;
    for (auto *store : candidate.stores) {
        if (store->parent_block() != entry) { return false; }
        auto store_iter = order.find(store);
        if (store_iter == order.end() || store_iter->second >= first_load_position) {
            return false;
        }
        pending.insert_or_assign(store, true);
    }
    auto applied = 0u;
    for (auto *inst : entry->instructions()) {
        if (inst == nullptr || !inst->isa<StoreInst>()) { continue; }
        auto *store = static_cast<StoreInst *>(inst);
        if (!pending.contains(store)) { continue; }
        applied++;
        auto *value = store->value();
        if (value == nullptr || !value->isa<Constant>()) { return false; }
        auto *constant = static_cast<Constant *>(value);
        if (store->variable() == alloca) {
            // Whole-array overwrite.
            if (constant->type() != candidate.array_type) { return false; }
            std::memcpy(buffer.data(), constant->data(), buffer.size());
            std::fill(initialized.begin(), initialized.end(), uint8_t{1u});
            continue;
        }
        auto *variable = store->variable();
        if (variable == nullptr || !variable->isa<Instruction>()) { return false; }
        auto *gep = static_cast<Instruction *>(variable);
        if (!gep->isa<GEPInst>()) { return false; }
        auto *element_gep = static_cast<GEPInst *>(gep);
        // Only a single constant index into the outermost dimension is a
        // materializable element image; deeper sub-object stores would need the
        // surrounding bytes to be known as well.
        if (element_gep->base() != alloca || element_gep->index_count() != 1u) {
            return false;
        }
        uint64_t index = 0u;
        if (!decode_index(element_gep->index(0u), index) ||
            index >= candidate.dimension) {
            return false;
        }
        if (constant->type() != candidate.element_type) { return false; }
        std::memcpy(buffer.data() + index * candidate.element_size,
                    constant->data(), candidate.element_size);
        initialized[static_cast<size_t>(index)] = 1u;
    }
    if (applied != pending.size()) { return false; }
    for (auto flag : initialized) {
        if (flag == 0u) { return false; }
    }
    return true;
}

// Phase 1 of the load rewrite: prove that every load address is a pure constant
// array projection whose reached type matches the load type, *before* any
// instruction is emitted.
[[nodiscard]] static bool validate_loads(Candidate &candidate) noexcept {
    for (auto *load : candidate.loads) {
        auto *variable = load->variable();
        if (variable == nullptr) { return false; }
        if (variable == candidate.alloca) { continue; }
        luisa::vector<ExtractStep> steps;
        auto *final_type = collect_extract_path(
            variable, candidate.alloca, candidate.array_type, steps);
        if (final_type == nullptr || final_type != load->type() || steps.empty()) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] static bool rewrite_loads(
    Module *module, Candidate &candidate, Constant *const_array,
    XIRBuilder &builder, size_t &rewritten) noexcept {
    for (auto *load : candidate.loads) {
        auto *variable = load->variable();
        if (variable == nullptr) { return false; }
        if (variable == candidate.alloca) {
            load->replace_all_uses_with(const_array);
            load->remove_self();
            rewritten++;
            continue;
        }
        luisa::vector<ExtractStep> steps;
        auto *final_type = collect_extract_path(
            variable, candidate.alloca, candidate.array_type, steps);
        if (final_type == nullptr || final_type != load->type()) { return false; }
        if (steps.empty()) { return false; }
        builder.set_insertion_point(load->prev());
        Value *current = const_array;
        for (auto &&step : steps) {
            current = builder.call(step.result_type, ArithmeticOp::EXTRACT,
                                   {current, step.index});
            if (current == nullptr) { return false; }
        }
        load->replace_all_uses_with(current);
        load->remove_self();
        rewritten++;
    }
    return true;
}

static void hoist_candidate(
    Module *module, Candidate &candidate, HoistConstantArrayInfo &info) noexcept {
    auto *alloca = candidate.alloca;
    auto *entry = alloca->parent_block();
    luisa::vector<std::byte> buffer;
    luisa::vector<uint8_t> initialized;
    if (!materialize_image(module, candidate, alloca, entry, buffer, initialized)) {
        return;
    }
    if (candidate.loads.empty()) { return; }
    auto *const_array = module->create_constant(candidate.array_type, buffer.data());
    if (const_array == nullptr) { return; }
    if (!validate_loads(candidate)) { return; }
    XIRBuilder builder;
    size_t rewritten = 0u;
    if (!rewrite_loads(module, candidate, const_array, builder, rewritten)) { return; }
    for (auto *store : candidate.stores) {
        store->remove_self();
    }
    // Peel dead address computations from the outside in; a `GEP` used only by
    // another dead `GEP` becomes removable on the next sweep.
    luisa::unordered_map<GEPInst *, bool> removed;
    auto progress = true;
    while (progress) {
        progress = false;
        for (auto iter = candidate.derived_geps.rbegin();
             iter != candidate.derived_geps.rend(); ++iter) {
            auto *gep = *iter;
            if (gep == nullptr || removed.contains(gep)) { continue; }
            if (gep->use_list().empty()) {
                removed.insert_or_assign(gep, true);
                gep->remove_self();
                progress = true;
            }
        }
    }
    if (alloca->is_linked() && alloca->use_list().empty()) {
        alloca->remove_self();
    }
    info.hoisted_array_count++;
    info.rewritten_load_count += rewritten;
}

static void hoist_constant_array_on_function(
    FunctionDefinition *def, HoistConstantArrayInfo &info) noexcept {
    if (def == nullptr || def->body_block() == nullptr) { return; }
    auto *module = def->parent_module();
    if (module == nullptr) { return; }
    auto *entry = def->body_block();
    luisa::vector<AllocaInst *> allocas;
    for (auto *inst : entry->instructions()) {
        if (inst != nullptr && inst->isa<AllocaInst>()) {
            allocas.push_back(static_cast<AllocaInst *>(inst));
        }
    }
    for (auto *alloca : allocas) {
        if (alloca == nullptr || !alloca->is_linked()) { continue; }
        if (alloca->parent_block() != entry) { continue; }
        Candidate candidate;
        candidate.alloca = alloca;
        if (!is_candidate_alloca(alloca, candidate.array_type,
                                 candidate.element_type, candidate.dimension,
                                 candidate.element_size)) {
            continue;
        }
        if (!collect_uses(alloca, candidate)) { continue; }
        hoist_candidate(module, candidate, info);
    }
}

}// namespace hoist_constant_array_detail

}// namespace detail

HoistConstantArrayInfo hoist_constant_array_pass_run_on_function(FunctionDefinition *def) noexcept {
    HoistConstantArrayInfo info;
    detail::hoist_constant_array_detail::hoist_constant_array_on_function(def, info);
    return info;
}

HoistConstantArrayInfo hoist_constant_array_pass_run_on_module(Module *module, PassReport *report) noexcept {
    HoistConstantArrayInfo info;
    if (module != nullptr) {
        for (auto f : module->function_list()) {
            if (auto def = f->definition()) {
                detail::hoist_constant_array_detail::hoist_constant_array_on_function(def, info);
            }
        }
    }
    if (report != nullptr) {
        report->set("hoisted_array", info.hoisted_array_count);
        report->set("rewritten_load", info.rewritten_load_count);
    }
    return info;
}

}// namespace luisa::compute::xir
