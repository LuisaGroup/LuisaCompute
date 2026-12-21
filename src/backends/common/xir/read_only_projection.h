#pragma once

#include <algorithm>
#include <luisa/xir/builder.h>
#include <luisa/xir/module.h>

namespace lc::xir_codegen {

namespace xir = luisa::compute::xir;

// The result of a projection can stay an address iff every consumer
// extracts another component. A phi, return, value call or insert needs SSA.
[[nodiscard]] inline bool extraction_only(const xir::Value *value) noexcept {
    auto type = value->type();
    if (!type || (!type->is_array() && !type->is_structure())) { return false; }
    for (auto use : value->use_list()) {
        auto user = use->user();
        if (!user || !user->isa<xir::ArithmeticInst>()) { return false; }
        auto extract = static_cast<const xir::ArithmeticInst *>(user);
        if (extract->op() != xir::ArithmeticOp::EXTRACT || extract->operand(0u) != value) { return false; }
    }
    return true;
}

// Scratch planning runs before instruction emission. Walk through all
// deferred intermediate extracts, even if they have no address assigned yet.
template<typename IsRoot>
[[nodiscard]] inline bool projected_from(const xir::Value *value, IsRoot &&is_root) noexcept {
    while (value && !is_root(value)) {
        if (!value->isa<xir::ArithmeticInst>() || !extraction_only(value)) { return false; }
        auto extract = static_cast<const xir::ArithmeticInst *>(value);
        if (extract->op() != xir::ArithmeticOp::EXTRACT) { return false; }
        value = extract->operand(0u);
    }
    return value != nullptr;
}

// AST2XIR copies every value argument to a writable local. For large uniform
// arrays that copy is particularly expensive, even at O0. Prove the entire
// address tree read-only before turning its loads into SSA projections. Both
// native emitters can then address the immutable root at the selected offset.
// A store through any alias, an escaped address or an annotated GEP keeps the
// original local and its full value semantics.
inline void promote_read_only_arguments(xir::FunctionDefinition &entry) noexcept {
    for (auto arg : entry.arguments()) {
        auto type = arg->type();
        if (!arg->is_value() || (!type->is_array() && !type->is_structure() && !type->is_vector()) ||
            arg->use_list().count_size() != 1u) { continue; }
        auto init = arg->use_list().front()->user();
        if (!init->isa<xir::StoreInst>()) { continue; }
        auto store = static_cast<xir::StoreInst *>(init);
        if (store->parent_block() != entry.body_block() || !store->variable()->isa<xir::AllocaInst>()) { continue; }
        auto local = static_cast<xir::AllocaInst *>(store->variable());
        if (!local->is_local() || local->parent_block() != entry.body_block()) { continue; }
        luisa::fixed_vector<xir::Instruction *, 8u> pointers{local};
        luisa::fixed_vector<xir::LoadInst *, 8u> loads;
        auto immutable = true;
        for (size_t i = 0u; immutable && i < pointers.size(); ++i) {
            for (auto use : pointers[i]->use_list()) {
                auto user = use->user();
                if (user == store) { continue; }
                if (user->isa<xir::GEPInst>()) {
                    auto alias = static_cast<xir::GEPInst *>(user);
                    if (alias->base() != pointers[i] || !alias->metadata_list().empty()) {
                        immutable = false;
                        break;
                    }
                    pointers.emplace_back(alias);
                } else if (user->isa<xir::LoadInst>()) {
                    loads.emplace_back(static_cast<xir::LoadInst *>(user));
                } else {
                    immutable = false;
                    break;
                }
            }
        }
        if (!immutable) { continue; }
        // The initialization must dominate every load. The store lives
        // in the entry, so only a preceding load in that block can escape it.
        if (local->next() != store) {
            for (auto inst = local->next(); inst != store; inst = inst->next()) {
                if (inst->isa<xir::LoadInst>() &&
                    std::find(loads.begin(), loads.end(), inst) != loads.end()) {
                    immutable = false;
                    break;
                }
            }
            if (!immutable) { continue; }
        }
        xir::XIRBuilder builder;
        for (auto load : loads) {
            luisa::fixed_vector<xir::Value *, 8u> path;
            for (auto p = load->variable(); p != local;) {
                auto gep = static_cast<xir::GEPInst *>(p);
                for (auto i = gep->index_count(); i > 0u; --i) { path.emplace_back(gep->index(i - 1u)); }
                p = gep->base();
            }
            if (path.empty()) {
                load->replace_all_uses_with(arg);
            } else {
                path.emplace_back(arg);
                std::reverse(path.begin(), path.end());
                builder.set_insertion_point(load);
                auto value = builder.call(load->type(), xir::ArithmeticOp::EXTRACT, path);
                for (auto md : load->metadata_list()) { value->metadata_list().push_front(md->clone()); }
                load->replace_all_uses_with(value);
            }
            load->remove_self();
        }
        store->remove_self();
        for (auto i = pointers.size(); i > 0u; --i) { pointers[i - 1u]->remove_self(); }
    }
}

}// namespace lc::xir_codegen
