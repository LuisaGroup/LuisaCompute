#include <algorithm>

#include <luisa/core/logging.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/ast/type.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/function.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/alias_analysis.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/memory_ssa.h>

#include "../pointer_containers.h"
#include "helpers.h"
#include "memory_ssa_internal.h"

namespace luisa::compute::xir {

namespace {

[[nodiscard]] constexpr size_t partition_index(MemoryPartition partition) noexcept {
    return static_cast<size_t>(partition);
}

[[nodiscard]] bool is_precise_resource_read_op(ResourceReadOp op) noexcept {
    switch (op) {
        case ResourceReadOp::BUFFER_READ:
        case ResourceReadOp::BYTE_BUFFER_READ:
        case ResourceReadOp::TEXTURE2D_READ:
        case ResourceReadOp::TEXTURE3D_READ:
        case ResourceReadOp::BINDLESS_BUFFER_READ:
        case ResourceReadOp::BINDLESS_BYTE_BUFFER_READ:
        case ResourceReadOp::BINDLESS_TEXTURE2D_READ:
        case ResourceReadOp::BINDLESS_TEXTURE3D_READ:
        case ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL:
        case ResourceReadOp::BINDLESS_TEXTURE3D_READ_LEVEL:
        case ResourceReadOp::DEVICE_ADDRESS_READ:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] bool is_precise_resource_write_op(ResourceWriteOp op) noexcept {
    switch (op) {
        case ResourceWriteOp::BUFFER_WRITE:
        case ResourceWriteOp::BYTE_BUFFER_WRITE:
        case ResourceWriteOp::TEXTURE2D_WRITE:
        case ResourceWriteOp::TEXTURE3D_WRITE:
        case ResourceWriteOp::BINDLESS_BUFFER_WRITE:
        case ResourceWriteOp::BINDLESS_BYTE_BUFFER_WRITE:
        case ResourceWriteOp::DEVICE_ADDRESS_WRITE:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] bool is_sized_data_type(const Type *type) noexcept {
    if (type == nullptr) { return false; }
    if (type->is_resource() || type->is_custom() ||
        type->is_cooperative_vector_ref() || type->is_cooperative_matrix_ref()) {
        return false;
    }
    return type->is_scalar() || type->is_vector() || type->is_matrix() ||
           type->is_array() || type->is_structure();
}

[[nodiscard]] const Type *access_value_type(Instruction *inst) noexcept {
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::LOAD:
            return inst->type();
        case DerivedInstructionTag::STORE: {
            auto *value = static_cast<StoreInst *>(inst)->value();
            return value == nullptr ? nullptr : value->type();
        }
        case DerivedInstructionTag::RESOURCE_READ:
            if (!is_precise_resource_read_op(
                    static_cast<ResourceReadInst *>(inst)->op())) {
                return nullptr;
            }
            return inst->type();
        case DerivedInstructionTag::RESOURCE_WRITE: {
            auto *write = static_cast<ResourceWriteInst *>(inst);
            if (!is_precise_resource_write_op(write->op()) ||
                write->operand_count() == 0u) {
                return nullptr;
            }
            auto *value = write->operand(write->operand_count() - 1u);
            return value == nullptr ? nullptr : value->type();
        }
        default:
            return nullptr;
    }
}

}// namespace

namespace memory_ssa_call_detail {

[[nodiscard]] constexpr size_t partition_slot(MemoryPartition partition) noexcept {
    return static_cast<size_t>(partition);
}

struct CallPartitionSummary {
    MemoryAccessRole role{MemoryAccessRole::NONE};
    bool clobber_all{false};
    bool clobber_all_read{false};
    luisa::vector<Value *> read_args;
    luisa::vector<Value *> written_args;
};

struct CallMemorySummary {
    CallPartitionSummary parts[memory_partition_count];
};

[[nodiscard]] static MemoryEffects union_arg_effects(const FunctionEffects &fx) noexcept {
    auto effect = MemoryEffects::NONE;
    for (auto arg_effect : fx.arg_effects) {
        effect = effect | arg_effect;
    }
    return effect;
}

[[nodiscard]] static bool has_any_call_access(const CallMemorySummary &summary) noexcept {
    for (auto &&part : summary.parts) {
        if (part.role != MemoryAccessRole::NONE) { return true; }
    }
    return false;
}

static void add_concrete_effect(CallPartitionSummary &part,
                                MemoryEffects effect,
                                Value *actual) noexcept {
    if (has_read(effect)) {
        if (part.role == MemoryAccessRole::NONE) {
            part.role = MemoryAccessRole::USE;
        }
        if (actual != nullptr && part.read_args.size() < 64u) {
            part.read_args.emplace_back(actual);
        }
    }
    if (has_write(effect)) {
        if (part.role != MemoryAccessRole::CLOBBER_ALL_DEF) {
            part.role = MemoryAccessRole::DEF;
        }
        if (actual != nullptr && part.written_args.size() < 64u) {
            part.written_args.emplace_back(actual);
        }
    }
}

static void add_clobber_all_effect(CallPartitionSummary &part,
                                   MemoryEffects effect) noexcept {
    if (has_read(effect)) {
        if (part.role == MemoryAccessRole::NONE) {
            part.role = MemoryAccessRole::USE;
        }
        part.clobber_all_read = true;
    }
    if (has_write(effect)) {
        part.role = MemoryAccessRole::CLOBBER_ALL_DEF;
        part.clobber_all = true;
        part.clobber_all_read = true;
    }
}

[[nodiscard]] static bool call_has_local_or_ref_arg(CallInst *call) noexcept {
    if (call == nullptr) { return false; }
    auto *caller = call->parent_function();
    for (size_t i = 1u; i < call->operand_count(); ++i) {
        auto *argument = call->operand(i);
        if (argument == nullptr) { continue; }
        auto *base = trace_pointer_base_value(argument);
        if (base != nullptr && base->isa<AllocaInst>()) {
            auto *alloca = static_cast<AllocaInst *>(base);
            if (alloca->is_local() && alloca->parent_function() == caller) {
                return true;
            }
        } else if (base != nullptr && base->isa<Argument>()) {
            auto *formal = static_cast<const Argument *>(base);
            if (formal->is_reference() && formal->parent_function() == caller) {
                return true;
            }
        }
    }
    return false;
}

static void add_actual_arg_effect(CallMemorySummary &summary,
                                  Value *actual, MemoryEffects effect,
                                  const Function *caller,
                                  bool force_clobber_all) noexcept {
    if (effect == MemoryEffects::NONE) { return; }
    auto *base = trace_pointer_base_value(actual);
    if (base != nullptr && base->isa<AllocaInst>()) {
        auto *alloca = static_cast<AllocaInst *>(base);
        auto partition = alloca->is_shared() ?
                             MemoryPartition::SHARED :
                             MemoryPartition::LOCAL;
        auto &part = summary.parts[partition_slot(partition)];
        if (force_clobber_all) {
            add_clobber_all_effect(part, effect);
        } else {
            add_concrete_effect(part, effect, actual);
        }
        return;
    }
    if (base != nullptr && base->isa<Argument>() &&
        static_cast<Argument *>(base)->parent_function() == caller && base->is_lvalue()) {
        // A ReferenceArgument has no intrinsic address space: it may bind local
        // or shared storage, and the location cannot be disambiguated.
        add_clobber_all_effect(summary.parts[partition_slot(MemoryPartition::LOCAL)], effect);
        add_clobber_all_effect(summary.parts[partition_slot(MemoryPartition::SHARED)], effect);
        return;
    }
    if (base != nullptr && base->isa<Argument>() &&
        static_cast<Argument *>(base)->parent_function() == caller && static_cast<Argument *>(base)->is_resource()) {
        auto &part = summary.parts[partition_slot(MemoryPartition::GLOBAL)];
        if (force_clobber_all) {
            add_clobber_all_effect(part, effect);
        } else {
            add_concrete_effect(part, effect, actual);
        }
        return;
    }
    if (actual != nullptr && actual->type() != nullptr &&
        actual->type()->is_resource()) {
        add_clobber_all_effect(summary.parts[partition_slot(MemoryPartition::GLOBAL)], effect);
        return;
    }
    if (actual == nullptr) {
        add_clobber_all_effect(summary.parts[partition_slot(MemoryPartition::LOCAL)], effect);
        add_clobber_all_effect(summary.parts[partition_slot(MemoryPartition::SHARED)], effect);
        if (has_write(effect)) {
            add_clobber_all_effect(summary.parts[partition_slot(MemoryPartition::GLOBAL)], effect);
        }
        return;
    }
    // Unknown pointer-like actual: conservative local/shared clobber, matching
    // the MemoryScope::NONE contract for reference arguments.
    add_clobber_all_effect(summary.parts[partition_slot(MemoryPartition::LOCAL)], effect);
    add_clobber_all_effect(summary.parts[partition_slot(MemoryPartition::SHARED)], effect);
}

static void add_scope_effects(CallMemorySummary &summary,
                              MemoryScope scope,
                              bool has_read_effect,
                              bool has_write_effect) noexcept {
    if (!has_read_effect && !has_write_effect) { return; }
    auto effect = (has_read_effect ? MemoryEffects::READ : MemoryEffects::NONE) |
                  (has_write_effect ? MemoryEffects::WRITE : MemoryEffects::NONE);
    auto add_partition = [&](MemoryPartition partition) noexcept {
        auto &part = summary.parts[partition_slot(partition)];
        if (has_write_effect) {
            add_clobber_all_effect(part, effect);
        } else if (part.role == MemoryAccessRole::NONE) {
            part.role = MemoryAccessRole::USE;
            part.clobber_all_read = true;
        } else {
            part.clobber_all_read = true;
        }
    };
    switch (scope) {
        case MemoryScope::LOCAL:
            add_partition(MemoryPartition::LOCAL);
            break;
        case MemoryScope::SHARED:
            add_partition(MemoryPartition::SHARED);
            break;
        case MemoryScope::GLOBAL:
            add_partition(MemoryPartition::GLOBAL);
            break;
        case MemoryScope::NONE:
            add_partition(MemoryPartition::LOCAL);
            add_partition(MemoryPartition::SHARED);
            if (has_write_effect) {
                add_partition(MemoryPartition::GLOBAL);
            }
            break;
    }
}

static void build_call_summary(CallInst *call,
                               const FunctionEffects *fx,
                               CallMemorySummary &summary) noexcept {
    summary = CallMemorySummary{};
    if (call == nullptr || fx == nullptr) {
        // Unknown/external call: keep the legacy fail-closed behavior of
        // clobbering every partition.
        for (auto &&part : summary.parts) {
            part.role = MemoryAccessRole::CLOBBER_ALL_DEF;
            part.clobber_all = true;
            part.clobber_all_read = true;
        }
        return;
    }
    if (fx->is_volatile_or_sync || fx->is_convergent) {
        for (auto partition : {MemoryPartition::SHARED, MemoryPartition::GLOBAL}) {
            auto &part = summary.parts[partition_slot(partition)];
            part.role = MemoryAccessRole::CLOBBER_ALL_DEF;
            part.clobber_all = true;
            part.clobber_all_read = true;
        }
        if (call_has_local_or_ref_arg(call)) {
            auto &part = summary.parts[partition_slot(MemoryPartition::LOCAL)];
            part.role = MemoryAccessRole::CLOBBER_ALL_DEF;
            part.clobber_all = true;
            part.clobber_all_read = true;
        }
        return;
    }
    auto arg_effect_union = union_arg_effects(*fx);
    auto extra_read = has_read(fx->memory_effects) && !has_read(arg_effect_union);
    auto extra_write = has_write(fx->memory_effects) && !has_write(arg_effect_union);
    if (fx->reads_only_args) {
        auto arg_count = call->argument_count();
        for (size_t j = 0u; j < fx->arg_effects.size(); ++j) {
            auto effect = fx->arg_effects[j];
            if (effect == MemoryEffects::NONE) { continue; }
            auto *actual = j < arg_count ? call->argument(j) : nullptr;
            add_actual_arg_effect(summary, actual, effect,
                                  call->parent_function(), false);
        }
        add_scope_effects(summary, fx->memory_scope, extra_read, extra_write);
        return;
    }
    // Not argmemonly: the scope summary clobbers as a whole, while recorded
    // arg effects still identify the partitions/args the callee touches.
    add_scope_effects(summary, fx->memory_scope,
                      has_read(fx->memory_effects),
                      has_write(fx->memory_effects));
    auto arg_count = call->argument_count();
    for (size_t j = 0u; j < fx->arg_effects.size(); ++j) {
        auto effect = fx->arg_effects[j];
        if (effect == MemoryEffects::NONE) { continue; }
        auto *actual = j < arg_count ? call->argument(j) : nullptr;
        add_actual_arg_effect(summary, actual, effect,
                              call->parent_function(), true);
    }
}

[[nodiscard]] static bool scope_covers_partition(
    MemoryScope scope, MemoryPartition partition) noexcept {
    switch (scope) {
        case MemoryScope::LOCAL: return partition == MemoryPartition::LOCAL;
        case MemoryScope::SHARED: return partition == MemoryPartition::SHARED;
        case MemoryScope::GLOBAL: return partition == MemoryPartition::GLOBAL;
        case MemoryScope::NONE:
            return partition == MemoryPartition::LOCAL ||
                   partition == MemoryPartition::SHARED;
    }
    return true;
}

[[nodiscard]] static bool flatten_local_pointer(
    Value *pointer, Value *&base, luisa::vector<Value *> &indices) noexcept {
    indices.clear();
    base = pointer;
    if (pointer == nullptr) { return false; }
    luisa::vector<GEPInst *> chain;
    auto *current = pointer;
    while (current != nullptr && current->isa<GEPInst>()) {
        if (chain.size() >= 64u) { return false; }
        auto *gep = static_cast<GEPInst *>(current);
        chain.emplace_back(gep);
        current = gep->base();
    }
    base = current;
    for (auto iter = chain.rbegin(); iter != chain.rend(); ++iter) {
        auto *gep = *iter;
        for (size_t i = 0u; i < gep->index_count(); ++i) {
            if (indices.size() >= 64u) { return false; }
            indices.emplace_back(gep->index(i));
        }
    }
    return true;
}

[[nodiscard]] static bool local_pointers_may_alias(Value *a, Value *b) noexcept {
    if (a == b) { return true; }
    if (a == nullptr || b == nullptr) { return true; }
    Value *base_a = nullptr;
    Value *base_b = nullptr;
    luisa::vector<Value *> path_a;
    luisa::vector<Value *> path_b;
    if (!flatten_local_pointer(a, base_a, path_a) ||
        !flatten_local_pointer(b, base_b, path_b)) {
        return true;
    }
    if (base_a != base_b) { return false; }
    if (path_a.empty() || path_b.empty()) { return true; }
    auto common = std::min(path_a.size(), path_b.size());
    for (size_t i = 0u; i < common; ++i) {
        auto *index_a = path_a[i];
        auto *index_b = path_b[i];
        if (index_a == index_b) { continue; }
        uint64_t value_a = 0u;
        uint64_t value_b = 0u;
        if (try_decode_constant_nonnegative_integer(index_a, value_a) &&
            try_decode_constant_nonnegative_integer(index_b, value_b)) {
            if (value_a != value_b) { return false; }
        } else {
            return true;
        }
    }
    return true;
}

[[nodiscard]] static bool pointer_locations_may_alias(
    MemoryPartition partition, Value *written, Value *query_pointer) noexcept {
    if (partition == MemoryPartition::GLOBAL) { return true; }
    auto *base_written = trace_pointer_base_value(written);
    auto *base_query = trace_pointer_base_value(query_pointer);
    if (base_written == nullptr || base_query == nullptr) { return true; }
    auto *written_alloca = base_written->isa<AllocaInst>() ?
                               static_cast<AllocaInst *>(base_written) :
                               nullptr;
    auto *query_alloca = base_query->isa<AllocaInst>() ?
                             static_cast<AllocaInst *>(base_query) :
                             nullptr;
    if (written_alloca != nullptr && query_alloca != nullptr) {
        if (written_alloca != query_alloca) { return false; }
        return local_pointers_may_alias(written, query_pointer);
    }
    if (written_alloca != nullptr || query_alloca != nullptr) {
        // A concrete stack alloca owned by the caller cannot alias incoming
        // reference-argument storage; unknown pointer bases stay conservative.
        auto *other = written_alloca != nullptr ? base_query : base_written;
        return !other->isa<Argument>();
    }
    // Distinct reference arguments may be bound to the same storage.
    return true;
}

enum class ResourceTypeKind : uint8_t {
    UNKNOWN,
    BUFFER,
    TEXTURE,
    ACCEL,
};

[[nodiscard]] static ResourceTypeKind resource_type_kind(const Type *type) noexcept {
    if (type == nullptr) { return ResourceTypeKind::UNKNOWN; }
    if (type->is_buffer()) { return ResourceTypeKind::BUFFER; }
    if (type->is_texture()) { return ResourceTypeKind::TEXTURE; }
    if (type->is_accel()) { return ResourceTypeKind::ACCEL; }
    return ResourceTypeKind::UNKNOWN;
}

[[nodiscard]] static bool resource_handles_may_alias(
    Value *written, Value *query_handle) noexcept {
    if (written == nullptr || query_handle == nullptr) { return true; }
    if (written == query_handle) { return true; }
    if (written->isa<Undefined>() || query_handle->isa<Undefined>()) {
        return true;
    }
    auto kind_written = resource_type_kind(written->type());
    auto kind_query = resource_type_kind(query_handle->type());
    if (kind_written != ResourceTypeKind::UNKNOWN &&
        kind_query != ResourceTypeKind::UNKNOWN &&
        kind_written != kind_query) {
        return false;
    }
    // Distinct handles of the same resource kind may be bound to the same
    // buffer/resource or overlapping views.
    return true;
}

[[nodiscard]] static bool query_scope_supports_partition(
    Instruction *query, MemoryPartition partition) noexcept {
    switch (query->derived_instruction_tag()) {
        case DerivedInstructionTag::LOAD:
        case DerivedInstructionTag::STORE:
        case DerivedInstructionTag::ATOMIC: {
            auto mem = get_memory_info(query);
            return scope_covers_partition(mem.scope, partition);
        }
        case DerivedInstructionTag::RESOURCE_READ:
        case DerivedInstructionTag::RESOURCE_WRITE:
        case DerivedInstructionTag::RESOURCE_QUERY:
            return partition == MemoryPartition::GLOBAL;
        default: return true;
    }
}

[[nodiscard]] static bool query_may_alias_value(
    Instruction *query, MemoryPartition partition, Value *value) noexcept {
    if (query == nullptr || value == nullptr) { return true; }
    if (value->isa<Undefined>()) { return true; }
    auto mem = get_memory_info(query);
    if (mem.is_pure()) { return false; }
    if (!query_scope_supports_partition(query, partition)) { return false; }
    switch (query->derived_instruction_tag()) {
        case DerivedInstructionTag::LOAD: {
            auto *load = static_cast<LoadInst *>(query);
            return pointer_locations_may_alias(partition, value, load->variable());
        }
        case DerivedInstructionTag::STORE: {
            auto *store = static_cast<StoreInst *>(query);
            return pointer_locations_may_alias(partition, value, store->variable());
        }
        case DerivedInstructionTag::ATOMIC: {
            auto *atomic = static_cast<AtomicInst *>(query);
            if (partition == MemoryPartition::GLOBAL) {
                return resource_handles_may_alias(value, atomic->base());
            }
            return pointer_locations_may_alias(partition, value, atomic->base());
        }
        case DerivedInstructionTag::RESOURCE_READ:
        case DerivedInstructionTag::RESOURCE_WRITE:
        case DerivedInstructionTag::RESOURCE_QUERY: {
            if (partition != MemoryPartition::GLOBAL ||
                query->operand_count() == 0u) {
                return true;
            }
            return resource_handles_may_alias(value, query->operand(0u));
        }
        case DerivedInstructionTag::THREAD_GROUP:
            return partition != MemoryPartition::LOCAL;
        default:
            return true;
    }
}

[[nodiscard]] static bool summary_part_may_access(
    const CallPartitionSummary &part,
    MemoryPartition partition,
    Instruction *query,
    bool want_read,
    bool want_write) noexcept {
    if (want_write) {
        if (part.role == MemoryAccessRole::CLOBBER_ALL_DEF) {
            return true;
        }
        if (part.role == MemoryAccessRole::DEF) {
            if (part.written_args.empty()) { return true; }
            for (auto *argument : part.written_args) {
                if (query_may_alias_value(query, partition, argument)) {
                    return true;
                }
            }
        }
    }
    if (want_read) {
        if (part.role == MemoryAccessRole::CLOBBER_ALL_DEF) {
            return true;
        }
        if (part.role == MemoryAccessRole::DEF ||
            part.role == MemoryAccessRole::USE) {
            if (part.clobber_all_read) { return true; }
            if (part.role == MemoryAccessRole::USE && part.read_args.empty()) {
                return true;
            }
            for (auto *argument : part.read_args) {
                if (query_may_alias_value(query, partition, argument)) {
                    return true;
                }
            }
        }
    }
    return false;
}

[[nodiscard]] static bool summary_def_clobbers_query(
    const CallMemorySummary &summary,
    MemoryPartition partition,
    Instruction *query) noexcept {
    if (query == nullptr) { return true; }
    auto &&part = summary.parts[partition_slot(partition)];
    if (part.role != MemoryAccessRole::DEF &&
        part.role != MemoryAccessRole::CLOBBER_ALL_DEF) {
        return false;
    }
    return summary_part_may_access(part, partition, query, false, true);
}

}// namespace memory_ssa_call_detail

MemoryAccess::MemoryAccess(MemoryAccessKind kind, MemoryPartition partition,
                           BasicBlock *block, Instruction *instruction,
                           uint32_t id, bool clobber_all) noexcept
    : _kind{kind},
      _partition{partition},
      _block{block},
      _instruction{instruction},
      _id{id},
      _clobber_all{clobber_all} {}

MemoryAccess *MemoryAccess::incoming_for(const BasicBlock *block) const noexcept {
    for (auto incoming : _incoming) {
        if (incoming.block == block) { return incoming.access; }
    }
    return nullptr;
}
void MemoryAccess::add_incoming(BasicBlock *block, MemoryAccess *access) noexcept {
    for (auto &existing : _incoming) {
        if (existing.block == block) {
            if (access != nullptr) { existing.access = access; }
            return;
        }
    }
    _incoming.emplace_back(MemoryPhiIncoming{block, access});
}

void MemoryAccess::set_incoming_access(const BasicBlock *block, MemoryAccess *access) noexcept {
    for (auto &incoming : _incoming) {
        if (incoming.block == block) {
            incoming.access = access;
            return;
        }
    }
    add_incoming(const_cast<BasicBlock *>(block), access);
}

namespace {

[[nodiscard]] MemoryAccessRole classify_scope_role(MemoryScope scope, bool is_volatile,
                                                   MemoryPartition partition) noexcept {
    auto matches = [&](MemoryPartition candidate) noexcept {
        return partition == candidate;
    };
    switch (scope) {
        case MemoryScope::LOCAL:
            return matches(MemoryPartition::LOCAL) ?
                       (is_volatile ? MemoryAccessRole::CLOBBER_ALL_DEF : MemoryAccessRole::DEF) :
                       MemoryAccessRole::NONE;
        case MemoryScope::SHARED:
            return matches(MemoryPartition::SHARED) ?
                       (is_volatile ? MemoryAccessRole::CLOBBER_ALL_DEF : MemoryAccessRole::DEF) :
                       MemoryAccessRole::NONE;
        case MemoryScope::GLOBAL:
            return matches(MemoryPartition::GLOBAL) ?
                       (is_volatile ? MemoryAccessRole::CLOBBER_ALL_DEF : MemoryAccessRole::DEF) :
                       MemoryAccessRole::NONE;
        case MemoryScope::NONE:
            // Unknown-scope reference arguments may point at either local or
            // shared storage, and writes through them cannot be disambiguated.
            return matches(MemoryPartition::LOCAL) || matches(MemoryPartition::SHARED) ?
                       MemoryAccessRole::CLOBBER_ALL_DEF :
                       MemoryAccessRole::NONE;
    }
    return MemoryAccessRole::NONE;
}

[[nodiscard]] MemoryAccessRole classify_scope_use_or_def(MemoryScope scope, bool is_write,
                                                         bool is_volatile,
                                                         MemoryPartition partition) noexcept {
    if (is_write) {
        return classify_scope_role(scope, is_volatile, partition);
    }
    auto maps_to = [&](MemoryPartition candidate) noexcept {
        switch (scope) {
            case MemoryScope::LOCAL: return candidate == MemoryPartition::LOCAL;
            case MemoryScope::SHARED: return candidate == MemoryPartition::SHARED;
            case MemoryScope::GLOBAL: return candidate == MemoryPartition::GLOBAL;
            case MemoryScope::NONE:
                return candidate == MemoryPartition::LOCAL ||
                       candidate == MemoryPartition::SHARED;
        }
        return false;
    };
    return maps_to(partition) ? MemoryAccessRole::USE : MemoryAccessRole::NONE;
}

}// namespace

MemoryAccessRole memory_ssa_classify_access(Instruction *inst,
                                            MemoryPartition partition,
                                            const FunctionAttrsAnalysis *attrs) noexcept {
    if (inst == nullptr) { return MemoryAccessRole::NONE; }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::ARITHMETIC:
        case DerivedInstructionTag::CAST:
        case DerivedInstructionTag::GEP:
        case DerivedInstructionTag::PHI:
        case DerivedInstructionTag::ALLOCA:
            return MemoryAccessRole::NONE;
        case DerivedInstructionTag::CLOCK:
            return partition == MemoryPartition::GLOBAL ?
                       MemoryAccessRole::USE :
                       MemoryAccessRole::NONE;
        case DerivedInstructionTag::RESOURCE_QUERY: {
            // Only the non-pure query family (implicit-LOD sampling, mutable
            // ray-tracing queries, and future unknown queries) observes global
            // memory state. Pure, contractually stable queries have no access.
            auto mem = get_memory_info(inst);
            if (mem.is_pure()) { return MemoryAccessRole::NONE; }
            return partition == MemoryPartition::GLOBAL ?
                       MemoryAccessRole::USE :
                       MemoryAccessRole::NONE;
        }
        case DerivedInstructionTag::RAY_QUERY_OBJECT_READ:
            return partition == MemoryPartition::LOCAL ?
                       MemoryAccessRole::USE :
                       MemoryAccessRole::NONE;
        case DerivedInstructionTag::RAY_QUERY_OBJECT_WRITE:
            return partition == MemoryPartition::LOCAL ?
                       MemoryAccessRole::DEF :
                       MemoryAccessRole::NONE;
        case DerivedInstructionTag::LOAD: {
            auto mem = get_memory_info(inst);
            return classify_scope_use_or_def(mem.scope, false, mem.is_volatile, partition);
        }
        case DerivedInstructionTag::STORE: {
            auto mem = get_memory_info(inst);
            return classify_scope_use_or_def(mem.scope, true, mem.is_volatile, partition);
        }
        case DerivedInstructionTag::ATOMIC: {
            auto mem = get_memory_info(inst);
            // Atomics are read-modify-write operations and always stop a
            // clobber walk in their partition.
            return classify_scope_role(mem.scope, true, partition);
        }
        case DerivedInstructionTag::RESOURCE_READ: {
            if (partition != MemoryPartition::GLOBAL) { return MemoryAccessRole::NONE; }
            auto mem = get_memory_info(inst);
            return mem.is_volatile ?
                       MemoryAccessRole::CLOBBER_ALL_DEF :
                       MemoryAccessRole::USE;
        }
        case DerivedInstructionTag::RESOURCE_WRITE: {
            if (partition != MemoryPartition::GLOBAL) { return MemoryAccessRole::NONE; }
            auto mem = get_memory_info(inst);
            return mem.is_volatile ?
                       MemoryAccessRole::CLOBBER_ALL_DEF :
                       MemoryAccessRole::DEF;
        }
        case DerivedInstructionTag::THREAD_GROUP:
            // Workgroup synchronization and execution reordering publish
            // shared writes and make them visible across threads, so they
            // clobber SHARED and GLOBAL but never thread-private LOCAL.
            return partition == MemoryPartition::LOCAL ?
                       MemoryAccessRole::NONE :
                       MemoryAccessRole::CLOBBER_ALL_DEF;
        case DerivedInstructionTag::CALL: {
            auto *call = static_cast<CallInst *>(inst);
            const FunctionEffects *fx = attrs != nullptr ?
                                            attrs->get(call->callee()) :
                                            nullptr;
            memory_ssa_call_detail::CallMemorySummary summary;
            memory_ssa_call_detail::build_call_summary(call, fx, summary);
            auto &&part = summary.parts[memory_ssa_call_detail::partition_slot(partition)];
            return part.role;
        }
        case DerivedInstructionTag::AUTODIFF_SCOPE:
        case DerivedInstructionTag::AUTODIFF_INTRINSIC:
        case DerivedInstructionTag::RAY_QUERY_PIPELINE:
        case DerivedInstructionTag::OUTLINE:
        case DerivedInstructionTag::PRINT:
        case DerivedInstructionTag::DEBUG_BREAK:
        case DerivedInstructionTag::ASSERT:
        case DerivedInstructionTag::RASTER_DISCARD:
        case DerivedInstructionTag::CORO_SUSPEND:
        case DerivedInstructionTag::CORO_RESUME:
        case DerivedInstructionTag::CORO_TERMINATE:
            return MemoryAccessRole::CLOBBER_ALL_DEF;
        case DerivedInstructionTag::ASSUME:
            // Assumes are pure control-flow facts, not memory modifications.
            // Passes that hoist memory reads must keep explicit AssumeInst
            // speculation barriers (LICM / GVN hoist / MLSM).
            return MemoryAccessRole::NONE;
        case DerivedInstructionTag::BRANCH:
        case DerivedInstructionTag::CONDITIONAL_BRANCH:
        case DerivedInstructionTag::INDEXED_BRANCH:
        case DerivedInstructionTag::RETURN:
        case DerivedInstructionTag::UNREACHABLE:
            // Control flow carries no memory effect by itself.
            return MemoryAccessRole::NONE;
        default: {
            if (inst->is_terminator()) { return MemoryAccessRole::NONE; }
            // Fail closed: any non-pure instruction whose memory contract is
            // not modeled above is an unknown clobber across every partition.
            auto mem = get_memory_info(inst);
            return mem.is_pure() ? MemoryAccessRole::NONE :
                                   MemoryAccessRole::CLOBBER_ALL_DEF;
        }
    }
}

bool memory_ssa_is_partition_clobber_all(Instruction *inst,
                                         MemoryPartition partition,
                                         const FunctionAttrsAnalysis *attrs) noexcept {
    return memory_ssa_classify_access(inst, partition, attrs) == MemoryAccessRole::CLOBBER_ALL_DEF;
}

bool memory_ssa_call_may_write_aliasing(Instruction *query, CallInst *call,
                                        const FunctionAttrsAnalysis *attrs) noexcept {
    if (call == nullptr) { return false; }
    if (query == nullptr) { return true; }
    if (get_memory_info(query).is_pure()) { return false; }
    const FunctionEffects *fx = attrs != nullptr ?
                                    attrs->get(call->callee()) :
                                    nullptr;
    memory_ssa_call_detail::CallMemorySummary summary;
    memory_ssa_call_detail::build_call_summary(call, fx, summary);
    for (auto partition : {MemoryPartition::LOCAL,
                           MemoryPartition::SHARED,
                           MemoryPartition::GLOBAL}) {
        auto &&part = summary.parts[memory_ssa_call_detail::partition_slot(partition)];
        if (memory_ssa_call_detail::summary_part_may_access(
                part, partition, query, false, true)) {
            return true;
        }
    }
    return false;
}

bool memory_ssa_call_may_read_aliasing(Instruction *query, CallInst *call,
                                       const FunctionAttrsAnalysis *attrs) noexcept {
    if (call == nullptr) { return false; }
    if (query == nullptr) { return true; }
    if (get_memory_info(query).is_pure()) { return false; }
    const FunctionEffects *fx = attrs != nullptr ?
                                    attrs->get(call->callee()) :
                                    nullptr;
    memory_ssa_call_detail::CallMemorySummary summary;
    memory_ssa_call_detail::build_call_summary(call, fx, summary);
    for (auto partition : {MemoryPartition::LOCAL,
                           MemoryPartition::SHARED,
                           MemoryPartition::GLOBAL}) {
        auto &&part = summary.parts[memory_ssa_call_detail::partition_slot(partition)];
        if (memory_ssa_call_detail::summary_part_may_access(
                part, partition, query, true, false)) {
            return true;
        }
    }
    return false;
}

bool memory_ssa_is_stateful_ray_query_constructor(Instruction *inst) noexcept {
    if (inst == nullptr || !inst->isa<ResourceQueryInst>()) { return false; }
    switch (static_cast<ResourceQueryInst *>(inst)->op()) {
        case ResourceQueryOp::RAY_TRACING_QUERY_ALL:
        case ResourceQueryOp::RAY_TRACING_QUERY_ANY:
        case ResourceQueryOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR:
        case ResourceQueryOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR:
            return true;
        default:
            return false;
    }
}

bool memory_ssa_is_implicit_lod_texture_sample(Instruction *inst) noexcept {
    if (inst == nullptr || !inst->isa<ResourceQueryInst>()) { return false; }
    switch (static_cast<ResourceQueryInst *>(inst)->op()) {
        case ResourceQueryOp::TEXTURE2D_SAMPLE:
        case ResourceQueryOp::TEXTURE3D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER:
            return true;
        default:
            return false;
    }
}

bool memory_ssa_function_has_coro_ops(FunctionDefinition *def) noexcept {
    if (def == nullptr) { return false; }
    for (auto *block : def->basic_blocks()) {
        for (auto *inst : block->instructions()) {
            switch (inst->derived_instruction_tag()) {
                case DerivedInstructionTag::CORO_SUSPEND:
                case DerivedInstructionTag::CORO_RESUME:
                case DerivedInstructionTag::CORO_TERMINATE:
                    return true;
                default:
                    break;
            }
        }
    }
    return false;
}

bool memory_ssa_is_dedup_candidate_read(Instruction *inst,
                                        MemoryPartition &partition) noexcept {
    if (inst == nullptr) { return false; }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::LOAD: {
            auto mem = get_memory_info(inst);
            if (mem.is_volatile || !mem.reads_memory() || mem.writes_memory()) {
                return false;
            }
            switch (mem.scope) {
                case MemoryScope::LOCAL:
                    partition = MemoryPartition::LOCAL;
                    return true;
                case MemoryScope::SHARED:
                    partition = MemoryPartition::SHARED;
                    return true;
                default:
                    // GLOBAL is not produced for LOAD, and NONE
                    // (reference arguments) stays fail-closed.
                    return false;
            }
        }
        case DerivedInstructionTag::RESOURCE_READ: {
            auto *read = static_cast<ResourceReadInst *>(inst);
            auto mem = get_memory_info(inst);
            if (mem.is_volatile || !is_precise_resource_read_op(read->op())) {
                return false;
            }
            partition = MemoryPartition::GLOBAL;
            return true;
        }
        case DerivedInstructionTag::RESOURCE_QUERY:
            // Contractually pure queries are value-numbered by the existing
            // pure path; non-pure queries (implicit-LOD sampling, mutable ray
            // queries) must never be deduplicated or hoisted through MemorySSA.
            return false;
        default:
            return false;
    }
}

bool memory_ssa_is_forwardable_write(Instruction *inst,
                                     MemoryPartition &partition) noexcept {
    if (inst == nullptr) { return false; }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::STORE: {
            auto mem = get_memory_info(inst);
            if (mem.is_volatile || !mem.writes_memory()) { return false; }
            switch (mem.scope) {
                case MemoryScope::LOCAL:
                    partition = MemoryPartition::LOCAL;
                    return true;
                case MemoryScope::SHARED:
                    partition = MemoryPartition::SHARED;
                    return true;
                default:
                    return false;
            }
        }
        case DerivedInstructionTag::RESOURCE_WRITE: {
            auto *write = static_cast<ResourceWriteInst *>(inst);
            auto mem = get_memory_info(inst);
            if (mem.is_volatile || !is_precise_resource_write_op(write->op())) {
                return false;
            }
            partition = MemoryPartition::GLOBAL;
            return true;
        }
        default:
            return false;
    }
}

Value *memory_ssa_written_value(Instruction *inst) noexcept {
    if (inst == nullptr) { return nullptr; }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::STORE:
            return static_cast<StoreInst *>(inst)->value();
        case DerivedInstructionTag::RESOURCE_WRITE: {
            auto *write = static_cast<ResourceWriteInst *>(inst);
            if (!is_precise_resource_write_op(write->op()) ||
                write->operand_count() == 0u) {
                return nullptr;
            }
            return write->operand(write->operand_count() - 1u);
        }
        default:
            return nullptr;
    }
}

bool memory_ssa_pointer_is_static_in_bounds(Value *pointer,
                                            AllocaInst *&base_alloca) noexcept {
    base_alloca = nullptr;
    if (pointer == nullptr) { return false; }
    luisa::vector<GEPInst *> chain;
    auto *current = pointer;
    while (current != nullptr && current->isa<GEPInst>()) {
        if (chain.size() >= 64u) { return false; }
        auto *gep = static_cast<GEPInst *>(current);
        chain.emplace_back(gep);
        current = gep->base();
    }
    if (current == nullptr || !current->isa<AllocaInst>()) { return false; }
    auto *alloca = static_cast<AllocaInst *>(current);
    auto *current_type = alloca->type();
    if (current_type == nullptr) { return false; }
    // The GEP chain is stored innermost-to-outermost; apply indices starting
    // from the alloca's own type so each aggregate level is validated.
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        auto *gep = *it;
        for (size_t i = 0u; i < gep->index_count(); ++i) {
            uint64_t index = 0u;
            if (!try_decode_constant_nonnegative_integer(gep->index(i), index)) {
                return false;
            }
            if (current_type == nullptr) { return false; }
            if (current_type->is_array()) {
                if (index >= current_type->dimension()) { return false; }
                current_type = current_type->element();
            } else if (current_type->is_structure()) {
                auto members = current_type->members();
                if (index >= members.size()) { return false; }
                current_type = members[index];
            } else if (current_type->is_vector()) {
                if (index >= current_type->dimension()) { return false; }
                current_type = current_type->element();
            } else if (current_type->is_matrix()) {
                if (index >= current_type->dimension()) { return false; }
                current_type = current_type->element();
            } else {
                return false;
            }
            if (current_type == nullptr) { return false; }
        }
        if (gep->type() != current_type) { return false; }
    }
    base_alloca = alloca;
    return true;
}

uint64_t memory_ssa_access_byte_size(Instruction *inst) noexcept {
    if (inst == nullptr) { return 0u; }
    auto *type = access_value_type(inst);
    if (!is_sized_data_type(type)) { return 0u; }
    auto size = static_cast<uint64_t>(type->size());
    return size == 0u ? 1u : size;
}

bool memory_ssa_write_covers(Instruction *overwriter,
                             Instruction *overwritten) noexcept {
    if (overwriter == nullptr || overwritten == nullptr) { return false; }
    MemoryPartition p1{};
    MemoryPartition p2{};
    if (!memory_ssa_is_forwardable_write(overwriter, p1) ||
        !memory_ssa_is_forwardable_write(overwritten, p2) ||
        p1 != p2) {
        return false;
    }
    auto *overwriter_type = access_value_type(overwriter);
    auto *overwritten_type = access_value_type(overwritten);
    if (overwriter_type == nullptr || overwritten_type == nullptr ||
        overwriter_type != overwritten_type) {
        return false;
    }
    return is_sized_data_type(overwriter_type);
}

struct MemorySSA::Impl {
    detail::DensePointerMap<const Instruction *,
                            memory_ssa_call_detail::CallMemorySummary>
        call_summaries;
};

MemorySSA::MemorySSA() noexcept = default;

MemorySSA::~MemorySSA() noexcept = default;

MemoryAccess *MemorySSA::_create_access(MemoryAccessKind kind,
                                        MemoryPartition partition,
                                        BasicBlock *block,
                                        Instruction *instruction,
                                        bool clobber_all) noexcept {
    auto access = luisa::make_unique<MemoryAccess>(
        kind, partition, block, instruction, _next_id++, clobber_all);
    auto *raw = access.get();
    _storage.emplace_back(std::move(access));
    return raw;
}

void MemorySSA::build(FunctionDefinition *def, const DomTree &dom_tree,
                      const FunctionAttrsAnalysis *function_attrs) noexcept {
    _function = nullptr;
    _valid = false;
    _next_id = 0u;
    _storage.clear();
    _blocks.clear();
    _inst_accesses.clear();
    _clobber_cache.clear();
    if (_impl != nullptr) { _impl->call_summaries.clear(); }
    for (auto &slot : _live_on_entry) { slot = nullptr; }
    if (def == nullptr || def->body_block() == nullptr) { return; }
    // Structured control flow is rejected: MemorySSA is defined over the raw
    // CFG only and callers must fall back to their structured-safe paths.
    if (contains_structured_control_flow(def)) { return; }
    auto *root_node = dom_tree.root();
    if (root_node == nullptr || root_node->block() != def->body_block() ||
        !dom_tree.contains(def->body_block())) {
        return;
    }

    // Resolve interprocedural call effects. When the caller did not provide an
    // analysis, build a local one and copy what MemorySSA needs into owned
    // per-call summaries so no dangling pointer is ever kept.
    FunctionAttrsAnalysis local_attrs;
    const FunctionAttrsAnalysis *effective_attrs = function_attrs;
    if (effective_attrs == nullptr && def->parent_module() != nullptr) {
        auto has_call = false;
        for (auto *block : def->basic_blocks()) {
            for (auto *inst : block->instructions()) {
                if (inst->isa<CallInst>()) {
                    has_call = true;
                    break;
                }
            }
            if (has_call) { break; }
        }
        if (has_call) {
            local_attrs.analyze(def->parent_module());
            effective_attrs = &local_attrs;
        }
    }

    luisa::vector<BasicBlock *> blocks;
    def->traverse_basic_blocks(
        BasicBlockTraversalOrder::REVERSE_POST_ORDER,
        [&](BasicBlock *block) noexcept { blocks.emplace_back(block); });
    if (blocks.empty()) { return; }
    for (auto *block : blocks) {
        if (!dom_tree.contains(block)) { return; }
    }
    detail::DensePointerMap<BasicBlock *, size_t> block_order;
    block_order.reserve(blocks.size());
    for (size_t i = 0u; i < blocks.size(); ++i) {
        block_order.emplace(blocks[i], i);
    }

    _function = def;
    _valid = true;
    for (auto partition : {MemoryPartition::LOCAL,
                           MemoryPartition::SHARED,
                           MemoryPartition::GLOBAL}) {
        _live_on_entry[partition_index(partition)] =
            _create_access(MemoryAccessKind::LIVE_ON_ENTRY, partition,
                           nullptr, nullptr, false);
    }

    detail::DensePointerSet<BasicBlock *> defining_blocks[memory_partition_count];
    for (auto *block : blocks) {
        for (auto *inst : block->instructions()) {
            InstAccessEntry entry;
            auto has_any = false;
            memory_ssa_call_detail::CallMemorySummary call_summary;
            const memory_ssa_call_detail::CallMemorySummary *call_summary_ptr = nullptr;
            if (inst->isa<CallInst>()) {
                auto *call = static_cast<CallInst *>(inst);
                const FunctionEffects *fx = effective_attrs != nullptr ?
                                                effective_attrs->get(call->callee()) :
                                                nullptr;
                memory_ssa_call_detail::build_call_summary(call, fx, call_summary);
                call_summary_ptr = &call_summary;
                if (memory_ssa_call_detail::has_any_call_access(call_summary)) {
                    if (_impl == nullptr) {
                        _impl = luisa::make_unique<Impl>();
                    }
                    _impl->call_summaries.emplace(inst, call_summary);
                }
            }
            for (auto partition : {MemoryPartition::LOCAL,
                                   MemoryPartition::SHARED,
                                   MemoryPartition::GLOBAL}) {
                auto role = call_summary_ptr != nullptr ?
                                call_summary_ptr->parts[partition_index(partition)].role :
                                memory_ssa_classify_access(inst, partition, effective_attrs);
                if (role == MemoryAccessRole::NONE) { continue; }
                auto kind = role == MemoryAccessRole::USE ?
                                MemoryAccessKind::USE :
                                MemoryAccessKind::DEF;
                auto clobber_all =
                    role == MemoryAccessRole::CLOBBER_ALL_DEF;
                auto *access = _create_access(kind, partition, block, inst, clobber_all);
                entry.access[partition_index(partition)] = access;
                _blocks[block].accesses.emplace_back(access);
                if (kind == MemoryAccessKind::DEF) {
                    defining_blocks[partition_index(partition)].emplace(block);
                }
                has_any = true;
            }
            if (has_any) {
                _inst_accesses.emplace(inst, entry);
            }
        }
    }

    for (auto partition : {MemoryPartition::LOCAL,
                           MemoryPartition::SHARED,
                           MemoryPartition::GLOBAL}) {
        auto index = partition_index(partition);
        auto &defs = defining_blocks[index];
        if (!defs.empty()) {
            // Cytron dominance-frontier phi placement.
            luisa::vector<BasicBlock *> worklist;
            worklist.reserve(defs.size());
            for (auto *block : blocks) {
                if (defs.contains(block)) { worklist.emplace_back(block); }
            }
            detail::DensePointerSet<BasicBlock *> has_phi;
            while (!worklist.empty()) {
                auto *block = worklist.back();
                worklist.pop_back();
                auto *node = dom_tree.node_or_null(block);
                if (node == nullptr) { continue; }
                for (auto *frontier_node : node->frontiers()) {
                    auto *frontier = const_cast<BasicBlock *>(frontier_node->block());
                    if (frontier == nullptr || !dom_tree.contains(frontier)) { continue; }
                    if (!has_phi.emplace(frontier).second) { continue; }
                    auto *phi = _create_access(MemoryAccessKind::PHI, partition,
                                               frontier, nullptr, false);
                    auto &entry = _blocks[frontier];
                    entry.phi[index] = phi;
                    frontier->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
                        if (dom_tree.contains(pred)) {
                            phi->add_incoming(pred, nullptr);
                        }
                    });
                    if (!defs.contains(frontier)) {
                        worklist.emplace_back(frontier);
                    }
                }
            }
        }
        // DFS renaming over the dominator tree. This runs even when no def
        // exists so every USE receives its live-on-entry defining state.
        struct RenameItem {
            BasicBlock *block;
            MemoryAccess *incoming;
        };
        luisa::vector<RenameItem> stack;
        stack.emplace_back(RenameItem{root_node->block(),
                                      _live_on_entry[index]});
        while (!stack.empty()) {
            auto item = stack.back();
            stack.pop_back();
            auto *current = item.incoming;
            if (auto it = _blocks.find(item.block); it != _blocks.end()) {
                if (it->second.phi[index] != nullptr) {
                    current = it->second.phi[index];
                }
                for (auto *access : it->second.accesses) {
                    if (access->partition() != partition) { continue; }
                    access->set_defining_access(current);
                    if (access->kind() == MemoryAccessKind::DEF) {
                        current = access;
                    }
                }
            }
            if (item.block->is_terminated()) {
                item.block->traverse_successors(false, [&](BasicBlock *succ) noexcept {
                    auto sit = _blocks.find(succ);
                    if (sit != _blocks.end() && sit->second.phi[index] != nullptr) {
                        sit->second.phi[index]->set_incoming_access(item.block, current);
                    }
                });
            }
            if (auto *node = dom_tree.node_or_null(item.block)) {
                for (auto *child : node->children()) {
                    stack.emplace_back(RenameItem{
                        const_cast<BasicBlock *>(child->block()), current});
                }
            }
        }
    }
}

MemoryAccess *MemorySSA::get_live_on_entry(MemoryPartition partition) const noexcept {
    if (!_valid) { return nullptr; }
    return _live_on_entry[partition_index(partition)];
}

MemoryAccess *MemorySSA::get_access(const Instruction *instruction,
                                    MemoryPartition partition) const noexcept {
    if (!_valid || instruction == nullptr) { return nullptr; }
    auto it = _inst_accesses.find(instruction);
    if (it == _inst_accesses.end()) { return nullptr; }
    return it->second.access[partition_index(partition)];
}

MemoryAccess *MemorySSA::get_access(const Instruction *instruction) const noexcept {
    if (!_valid || instruction == nullptr) { return nullptr; }
    auto it = _inst_accesses.find(instruction);
    if (it == _inst_accesses.end()) { return nullptr; }
    auto &entry = it->second;
    if (entry.access[partition_index(MemoryPartition::GLOBAL)] != nullptr) {
        return entry.access[partition_index(MemoryPartition::GLOBAL)];
    }
    if (entry.access[partition_index(MemoryPartition::LOCAL)] != nullptr) {
        return entry.access[partition_index(MemoryPartition::LOCAL)];
    }
    return entry.access[partition_index(MemoryPartition::SHARED)];
}

MemoryAccess *MemorySSA::get_block_phi(const BasicBlock *block,
                                       MemoryPartition partition) const noexcept {
    if (!_valid || block == nullptr) { return nullptr; }
    auto it = _blocks.find(block);
    if (it == _blocks.end()) { return nullptr; }
    return it->second.phi[partition_index(partition)];
}

bool MemorySSA::is_clobber_all(const MemoryAccess *access) const noexcept {
    return _valid && access != nullptr &&
           access->kind() == MemoryAccessKind::DEF &&
           access->is_clobber_all();
}

MemoryAccess *MemorySSA::_resolve_clobber(
    const MemoryAccess *state,
    const Instruction *query_instruction,
    uint32_t &remaining_steps,
    luisa::vector<const MemoryAccess *> &active_phis,
    ClobberWalkMemo &memo) const noexcept {
    if (state == nullptr) { return nullptr; }
    if (state->kind() == MemoryAccessKind::LIVE_ON_ENTRY) {
        return const_cast<MemoryAccess *>(state);
    }
    for (auto *active : active_phis) {
        if (active == state) {
            // Re-entered a phi through a loop back-edge; the merged phi is
            // the most precise summary available. Mark the walk so
            // context-dependent cycle results are not memoized.
            ++memo.cycle_hits;
            return const_cast<MemoryAccess *>(state);
        }
    }
    if (auto iter = memo.memo.find(state); iter != memo.memo.end()) {
        return const_cast<MemoryAccess *>(iter->second);
    }
    if (remaining_steps == 0u) {
        memo.memo.emplace(state, nullptr);
        return nullptr;
    }
    --remaining_steps;
    auto cycle_before = memo.cycle_hits;
    auto store = [&](MemoryAccess *result) noexcept -> MemoryAccess * {
        if (memo.cycle_hits == cycle_before) {
            auto [iter, inserted] = memo.memo.emplace(state, result);
            if (!inserted) { iter->second = result; }
        }
        return result;
    };
    switch (state->kind()) {
        case MemoryAccessKind::DEF: {
            if (state->is_clobber_all()) {
                return store(const_cast<MemoryAccess *>(state));
            }
            auto *def_inst = state->instruction();
            if (query_instruction == nullptr || def_inst == nullptr) {
                return store(const_cast<MemoryAccess *>(state));
            }
            auto clobbers = true;
            if (def_inst->isa<CallInst>()) {
                if (_impl != nullptr) {
                    auto iter = _impl->call_summaries.find(def_inst);
                    if (iter != _impl->call_summaries.end()) {
                        clobbers = memory_ssa_call_detail::summary_def_clobbers_query(
                            iter->second, state->partition(),
                            const_cast<Instruction *>(query_instruction));
                    }
                }
            } else {
                clobbers = alias_analysis_query(
                               const_cast<Instruction *>(query_instruction),
                               const_cast<Instruction *>(def_inst)) != AliasResult::NoAlias;
            }
            if (clobbers) {
                return store(const_cast<MemoryAccess *>(state));
            }
            return store(_resolve_clobber(state->defining_access(),
                                          query_instruction,
                                          remaining_steps, active_phis, memo));
        }
        case MemoryAccessKind::USE:
            return store(_resolve_clobber(state->defining_access(),
                                          query_instruction,
                                          remaining_steps, active_phis, memo));
        case MemoryAccessKind::PHI: {
            active_phis.emplace_back(state);
            auto *merged = static_cast<MemoryAccess *>(nullptr);
            auto saw_non_cycle = false;
            auto failed = false;
            for (size_t i = 0u; i < state->incoming_count(); ++i) {
                auto incoming = state->incoming(i);
                auto *resolved = _resolve_clobber(incoming.access,
                                                  query_instruction,
                                                  remaining_steps, active_phis, memo);
                if (resolved == nullptr) {
                    failed = true;
                    break;
                }
                // A back-edge path that only passes NoAlias defs resolves back
                // to this same phi. It contributes no clobber, so it must not
                // prevent collapsing the preheader path's unique clobber.
                if (resolved == state) { continue; }
                if (!saw_non_cycle) {
                    merged = resolved;
                    saw_non_cycle = true;
                } else if (merged != resolved) {
                    merged = const_cast<MemoryAccess *>(state);
                    saw_non_cycle = true;
                    break;
                }
            }
            active_phis.pop_back();
            if (failed) { return store(nullptr); }
            if (!saw_non_cycle) { return store(const_cast<MemoryAccess *>(state)); }
            return store(merged);
        }
        case MemoryAccessKind::LIVE_ON_ENTRY:
        default:
            return store(const_cast<MemoryAccess *>(state));
    }
}

MemoryAccess *MemorySSA::get_clobbering_access(
    const MemoryAccess *access, uint32_t max_steps) const noexcept {
    if (!_valid || access == nullptr) { return nullptr; }
    if (access->kind() == MemoryAccessKind::LIVE_ON_ENTRY ||
        access->kind() == MemoryAccessKind::PHI) {
        return const_cast<MemoryAccess *>(access);
    }
    auto it = _clobber_cache.find(access);
    if (it != _clobber_cache.end()) { return it->second; }
    uint32_t remaining_steps = max_steps;
    luisa::vector<const MemoryAccess *> active_phis;
    ClobberWalkMemo memo;
    auto *result = _resolve_clobber(access->defining_access(),
                                    access->instruction(),
                                    remaining_steps, active_phis, memo);
    // Cache conservative budget-exhaustion outcomes (nullptr) as well, so
    // repeated queries do not re-run the full bounded walk.
    _clobber_cache.emplace(access, result);
    return result;
}

MemoryAccess *MemorySSA::resolve_clobbering_access_from(
    const MemoryAccess *state, const Instruction *query_instruction,
    uint32_t max_steps) const noexcept {
    if (!_valid || state == nullptr) { return nullptr; }
    uint32_t remaining_steps = max_steps;
    luisa::vector<const MemoryAccess *> active_phis;
    ClobberWalkMemo memo;
    return _resolve_clobber(state, query_instruction,
                            remaining_steps, active_phis, memo);
}

}// namespace luisa::compute::xir
