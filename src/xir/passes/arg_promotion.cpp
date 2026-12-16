#include <luisa/xir/passes/arg_promotion.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/function_attrs.h>

#include <luisa/ast/type.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/metadata/signature_constraint.h>

#include <utility>

#include "helpers.h"

namespace luisa::compute::xir {

namespace arg_promotion_detail {

[[nodiscard]] static bool has_coroutine_ops(const FunctionDefinition *def) noexcept {
    if (def == nullptr) { return false; }
    auto found = false;
    def->traverse_instructions([&](const Instruction *inst) noexcept {
        switch (inst->derived_instruction_tag()) {
            case DerivedInstructionTag::CORO_SUSPEND:
            case DerivedInstructionTag::CORO_RESUME:
            case DerivedInstructionTag::CORO_TERMINATE:
                found = true;
                break;
            default:
                break;
        }
    });
    return found;
}

struct FieldPath {
    luisa::vector<uint64_t> decoded_indices;
    // The original module constants of the access chain, concatenated.
    luisa::vector<Value *> index_values;
    const Type *field_type{nullptr};
    luisa::vector<LoadInst *> loads;
};

struct PromotionCandidate {
    ReferenceArgument *arg{nullptr};
    size_t index{0u};
    luisa::vector<FieldPath> paths;
    // GEP chain nodes in pre-order; erased in reverse after load removal.
    luisa::vector<GEPInst *> geps;
};

[[nodiscard]] static bool is_gep_base_use(Value *pointer, Use *use) noexcept {
    if (pointer == nullptr || use == nullptr) { return false; }
    auto *user = use->user();
    if (user == nullptr || !user->isa<GEPInst>()) { return false; }
    auto *gep = static_cast<GEPInst *>(user);
    return gep->base() == pointer &&
           use == gep->operand_use(GEPInst::operand_index_base);
}

[[nodiscard]] static const Type *step_aggregate_type(const Type *type, uint64_t index) noexcept {
    if (type == nullptr) { return nullptr; }
    switch (type->tag()) {
        case Type::Tag::STRUCTURE: {
            auto members = type->members();
            if (index >= members.size()) { return nullptr; }
            return members[index];
        }
        case Type::Tag::ARRAY:
        case Type::Tag::VECTOR: {
            if (index >= type->dimension()) { return nullptr; }
            return type->element();
        }
        case Type::Tag::MATRIX: {
            if (index >= type->dimension()) { return nullptr; }
            auto *element = type->element();
            if (element == nullptr) { return nullptr; }
            return Type::vector(element, type->dimension());
        }
        default:
            return nullptr;
    }
}

// Validates one reference argument and collects its deduplicated constant field
// paths and terminal loads. Returns false for any escaping, mutating, dynamic,
// out-of-bounds, or over-cap access pattern so the candidate is left unchanged.
[[nodiscard]] static bool analyze_ref_arg(
    ReferenceArgument *ref_arg,
    const Type *aggregate_type,
    ArgPromotionOptions options,
    PromotionCandidate &out) noexcept {
    if (ref_arg == nullptr || aggregate_type == nullptr) { return false; }
    if (!aggregate_type->is_structure() && !aggregate_type->is_array()) {
        return false;
    }
    if (aggregate_type->is_custom() || aggregate_type->is_resource()) {
        return false;
    }
    if (aggregate_type->size() > options.max_aggregate_size_bytes) {
        return false;
    }
    if (options.max_promoted_fields == 0u) { return false; }
    if (ref_arg->use_list().empty()) { return false; }
    // Removing/replacing a formal argument cannot preserve argument-local
    // metadata; annotated arguments and signature constraints are ABI.
    if (!ref_arg->metadata_list().empty()) { return false; }

    struct GepWork {
        GEPInst *gep;
        const Type *base_type;
        luisa::vector<uint64_t> decoded_prefix;
        luisa::vector<Value *> value_prefix;
    };
    luisa::vector<GepWork> work;
    for (auto *use : ref_arg->use_list()) {
        if (!is_gep_base_use(ref_arg, use)) { return false; }
        auto *gep = static_cast<GEPInst *>(use->user());
        work.emplace_back(GepWork{gep, aggregate_type, {}, {}});
    }
    luisa::unordered_set<const GEPInst *> visited_geps;
    luisa::unordered_set<const LoadInst *> visited_loads;
    while (!work.empty()) {
        auto item = std::move(work.back());
        work.pop_back();
        auto *gep = item.gep;
        if (gep == nullptr) { return false; }
        if (!visited_geps.emplace(gep).second) { return false; }
        if (gep->index_count() == 0u) { return false; }
        auto decoded = std::move(item.decoded_prefix);
        auto index_values = std::move(item.value_prefix);
        const Type *type = item.base_type;
        for (size_t i = 0u; i < gep->index_count(); ++i) {
            auto *index_value = gep->index(i);
            uint64_t raw_index = 0u;
            if (!try_decode_constant_nonnegative_integer(index_value, raw_index)) {
                return false;
            }
            auto *next_type = step_aggregate_type(type, raw_index);
            if (next_type == nullptr) { return false; }
            type = next_type;
            decoded.emplace_back(raw_index);
            index_values.emplace_back(index_value);
        }
        if (type == nullptr || type != gep->type()) { return false; }
        for (auto *use : gep->use_list()) {
            auto *user = use->user();
            if (user == nullptr) { return false; }
            if (user->isa<GEPInst>()) {
                auto *child = static_cast<GEPInst *>(user);
                if (child->base() != gep ||
                    use != child->operand_use(GEPInst::operand_index_base)) {
                    return false;
                }
                work.emplace_back(GepWork{child, type, decoded, index_values});
                continue;
            }
            if (user->isa<LoadInst>()) {
                auto *load = static_cast<LoadInst *>(user);
                if (load->variable() != gep ||
                    use != load->operand_use(0u)) {
                    return false;
                }
                if (!load->metadata_list().empty()) { return false; }
                auto *field_type = load->type();
                if (field_type == nullptr || field_type != type) { return false; }
                if (field_type->is_custom() || field_type->is_resource()) {
                    return false;
                }
                if (!field_type->is_scalar() && !field_type->is_vector()) {
                    return false;
                }
                if (!visited_loads.emplace(load).second) { return false; }
                FieldPath *path = nullptr;
                for (auto &existing : out.paths) {
                    if (existing.field_type == field_type &&
                        existing.decoded_indices == decoded) {
                        path = &existing;
                        break;
                    }
                }
                if (path == nullptr) {
                    if (out.paths.size() >= options.max_promoted_fields) {
                        return false;
                    }
                    out.paths.emplace_back(FieldPath{decoded, index_values, field_type, {}});
                    path = &out.paths.back();
                }
                path->loads.emplace_back(load);
                continue;
            }
            // Stores, atomics, calls, or any other escaping use reject promotion.
            return false;
        }
        out.geps.emplace_back(gep);
    }
    if (out.paths.empty() || out.paths.size() > options.max_promoted_fields) {
        return false;
    }
    return true;
}

static void collect_writable_indices(
    Function *function,
    const FunctionEffects *fx,
    size_t candidate_index,
    luisa::vector<size_t> &writable) noexcept {
    if (fx == nullptr || !fx->reads_only_args) {
        // Unknown or non-argmemonly effects: every other reference/resource
        // argument is conservatively assumed writable.
        size_t index = 0u;
        for (auto *arg : function->arguments()) {
            if (index != candidate_index &&
                (arg->is_reference() || arg->is_resource())) {
                writable.emplace_back(index);
            }
            ++index;
        }
        return;
    }
    for (size_t i = 0u; i < fx->arg_effects.size(); ++i) {
        if (i == candidate_index) { continue; }
        if (has_write(fx->arg_effects[i])) {
            writable.emplace_back(i);
        }
    }
}

[[nodiscard]] static bool call_sites_allow_promotion(
    ReferenceArgument *ref_arg,
    size_t ref_index,
    const FunctionEffects *fx,
    luisa::span<const size_t> writable_indices,
    luisa::span<CallInst *const> call_sites) noexcept {
    auto readonly_callee = fx != nullptr && fx->is_readonly();
    for (auto *call : call_sites) {
        if (call == nullptr || ref_index >= call->argument_count()) {
            return false;
        }
        auto *actual = call->argument(ref_index);
        if (actual == nullptr || actual->type() != ref_arg->type()) {
            return false;
        }
        if (readonly_callee) {
            // A read-only callee performs no writes and has no barriers,
            // convergence, or non-returning control flow, so snapshots taken
            // immediately before the call are observationally equivalent.
            continue;
        }
        auto *candidate_root = trace_pointer_base_local_alloca_inst(actual);
        if (candidate_root == nullptr) { return false; }
        for (auto writable_index : writable_indices) {
            if (writable_index == ref_index ||
                writable_index >= call->argument_count()) {
                return false;
            }
            auto *writable_root = trace_pointer_base_local_alloca_inst(
                call->argument(writable_index));
            if (writable_root == nullptr || writable_root == candidate_root) {
                return false;
            }
        }
    }
    return true;
}

static void apply_promotion(
    CallableFunction *function,
    PromotionCandidate &candidate,
    luisa::span<CallInst *const> call_sites,
    ArgPromotionInfo &info) noexcept {
    // 1. Append one value argument per distinct field path.
    luisa::vector<ValueArgument *> new_args;
    new_args.reserve(candidate.paths.size());
    for (auto &path : candidate.paths) {
        auto *arg = function->create_value_argument(path.field_type);
        arg->add_comment("promoted aggregate field argument");
        new_args.emplace_back(arg);
    }
    // 2. Replace every terminal load with its new by-value argument.
    for (size_t i = 0u; i < candidate.paths.size(); ++i) {
        auto *new_arg = new_args[i];
        for (auto *load : candidate.paths[i].loads) {
            load->replace_all_uses_with(new_arg);
            static_cast<void>(load->remove_self());
        }
    }
    // 3. Erase the dead GEP chain children-first.
    for (size_t i = candidate.geps.size(); i-- > 0u;) {
        auto *gep = candidate.geps[i];
        if (gep != nullptr && gep->is_linked() && gep->use_list().empty()) {
            static_cast<void>(gep->remove_self());
        }
    }
    // 4. Materialize GEP + load snapshots immediately before every call site,
    // drop the reference argument operand, and append the loaded values in the
    // same order as the new formal arguments.
    const auto ref_index = candidate.index;
    for (auto *call : call_sites) {
        auto *actual = call->argument(ref_index);
        XIRBuilder builder;
        builder.set_insertion_point(call->prev());
        luisa::vector<Value *> loaded;
        loaded.reserve(candidate.paths.size());
        for (auto &path : candidate.paths) {
            auto *gep = builder.gep(path.field_type, actual, path.index_values);
            auto *load = builder.load(path.field_type, gep);
            loaded.emplace_back(load);
        }
        call->remove_argument(ref_index);
        for (auto *value : loaded) {
            call->add_argument(value);
        }
    }
    // 5. Remove the original reference argument from the signature.
    static_cast<void>(candidate.arg->remove_self());
    info.promoted_arg_count++;
    info.promoted_field_count += candidate.paths.size();
}

static void promote_in_function(
    CallableFunction *function,
    ArgPromotionOptions options,
    const FunctionAttrsAnalysis &attrs,
    ArgPromotionInfo &info) noexcept {
    if (function == nullptr || function->body_block() == nullptr) { return; }
    if (has_coroutine_ops(function)) { return; }
    if (function->find_metadata<SignatureConstraintMD>() != nullptr) { return; }
    // Every use must be a direct call site with matching arity; no indirect or
    // unknown uses and at least one call site.
    luisa::vector<CallInst *> call_sites;
    for (auto &&use : function->use_list()) {
        auto *user = use->user();
        if (user == nullptr || !user->isa<CallInst>()) { return; }
        auto *call = static_cast<CallInst *>(user);
        if (call->callee() != function ||
            use != call->operand_use(CallInst::operand_index_callee) ||
            call->argument_count() != function->arguments().count_size()) {
            return;
        }
        // Self-recursive calls cannot have their signature changed safely.
        if (call->parent_block() != nullptr &&
            call->parent_block()->parent_function() == function) {
            return;
        }
        call_sites.emplace_back(call);
    }
    if (call_sites.empty()) { return; }
    const FunctionEffects *fx = attrs.get(function);
    // Validate every candidate before mutating anything so a partial rejection
    // never leaves the module half-transformed.
    luisa::vector<PromotionCandidate> candidates;
    {
        size_t index = 0u;
        for (auto *arg : function->arguments()) {
            if (arg->is_reference()) {
                auto *ref_arg = static_cast<ReferenceArgument *>(arg);
                PromotionCandidate candidate;
                candidate.arg = ref_arg;
                candidate.index = index;
                if (analyze_ref_arg(ref_arg, ref_arg->type(), options, candidate)) {
                    luisa::vector<size_t> writable;
                    collect_writable_indices(function, fx, index, writable);
                    if (call_sites_allow_promotion(
                            ref_arg, index, fx,
                            luisa::span<const size_t>{writable.data(), writable.size()},
                            luisa::span<CallInst *const>{call_sites.data(), call_sites.size()})) {
                        candidates.emplace_back(std::move(candidate));
                    }
                }
            }
            ++index;
        }
    }
    if (candidates.empty()) { return; }
    // Process in descending original index order: removing an argument at a
    // higher index (and appending at the tail) never invalidates the original
    // index of a lower candidate, and each call-site rewrite stays aligned with
    // the signature's final argument order.
    for (auto it = candidates.rbegin(); it != candidates.rend(); ++it) {
        apply_promotion(function, *it,
                        luisa::span<CallInst *const>{call_sites.data(), call_sites.size()},
                        info);
    }
}

}// namespace arg_promotion_detail

ArgPromotionInfo arg_promotion_pass_run_on_module(
    Module *module,
    ArgPromotionOptions options,
    PassReport *report) noexcept {
    using namespace arg_promotion_detail;
    ArgPromotionInfo info;
    if (module != nullptr) {
        FunctionAttrsAnalysis attrs;
        attrs.analyze(module);
        for (auto *fn : module->function_list()) {
            auto *def = fn->definition();
            if (def == nullptr || def->body_block() == nullptr) { continue; }
            // Never touch ABI roots: kernel, raster stage, or external functions.
            if (def->derived_function_tag() != DerivedFunctionTag::CALLABLE) {
                continue;
            }
            if (!def->isa<CallableFunction>()) { continue; }
            promote_in_function(static_cast<CallableFunction *>(def), options, attrs, info);
        }
    }
    if (report != nullptr) {
        report->set("promoted_arg", info.promoted_arg_count);
        report->set("promoted_field", info.promoted_field_count);
    }
    return info;
}

}// namespace luisa::compute::xir
