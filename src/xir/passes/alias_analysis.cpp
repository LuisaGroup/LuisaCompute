#include <luisa/core/stl/algorithm.h>
#include <luisa/core/stl/optional.h>
#include <luisa/ast/type.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/passes/alias_analysis.h>
#include <luisa/xir/passes/pass_pipeline.h>

#include "helpers.h"

namespace luisa::compute::xir {

namespace detail {

static luisa::optional<uint64_t> try_get_constant_int_value(Value *v) noexcept {
    uint64_t result = 0u;
    return try_decode_constant_nonnegative_integer(v, result) ?
               luisa::optional<uint64_t>{result} :
               luisa::nullopt;
}

static AllocaInst *get_base_alloca(Instruction *inst) noexcept {
    Value *ptr = nullptr;
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::LOAD:
            ptr = static_cast<LoadInst *>(inst)->variable();
            break;
        case DerivedInstructionTag::STORE:
            ptr = static_cast<StoreInst *>(inst)->variable();
            break;
        case DerivedInstructionTag::ATOMIC:
            ptr = static_cast<AtomicInst *>(inst)->base();
            break;
        default:
            return nullptr;
    }
    // Derive this from the current operand graph on every query. XIR passes can
    // retarget GEPs after alias analysis has run, and a process-global cache
    // keyed only by Instruction * otherwise returns stale (or recycled) data.
    auto base = trace_pointer_base_value(ptr);
    return base != nullptr && base->isa<AllocaInst>() ?
               static_cast<AllocaInst *>(base) :
               nullptr;
}

static Value *get_local_pointer(Instruction *inst) noexcept {
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::LOAD:
            return static_cast<LoadInst *>(inst)->variable();
        case DerivedInstructionTag::STORE:
            return static_cast<StoreInst *>(inst)->variable();
        case DerivedInstructionTag::ATOMIC:
            return static_cast<AtomicInst *>(inst)->base();
        default:
            return nullptr;
    }
}

static AtomicInst *get_indexed_atomic(Instruction *inst) noexcept {
    if (inst->isa<AtomicInst>()) {
        auto atomic = static_cast<AtomicInst *>(inst);
        if (atomic->index_count() != 0u) { return atomic; }
    }
    return nullptr;
}

static AliasResult alias_atomic_indices(AtomicInst *a, AtomicInst *b) noexcept {
    if (a->base() != b->base() || a->index_count() != b->index_count()) {
        return AliasResult::MayAlias;
    }
    auto all_equal = true;
    for (auto i = 0u; i < a->index_count(); i++) {
        auto index_a = a->index_uses()[i]->value();
        auto index_b = b->index_uses()[i]->value();
        if (index_a == nullptr || index_b == nullptr) {
            all_equal = false;
            continue;
        }
        if (index_a == index_b) { continue; }
        auto constant_a = try_get_constant_int_value(index_a);
        auto constant_b = try_get_constant_int_value(index_b);
        if (constant_a.has_value() && constant_b.has_value()) {
            if (*constant_a != *constant_b) { return AliasResult::NoAlias; }
        } else {
            all_equal = false;
        }
    }
    return all_equal ? AliasResult::MustAlias : AliasResult::MayAlias;
}

// Flattens a pointer's nested GEP chain into the base value plus the list of
// indices in aggregate traversal order (outermost first). Returns false only
// for pathologically deep chains.
static bool flatten_pointer_path(Value *pointer,
                                 Value *&base,
                                 luisa::vector<Value *> &indices) noexcept {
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
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        auto *gep = *it;
        for (size_t i = 0u; i < gep->index_count(); ++i) {
            if (indices.size() >= 64u) { return false; }
            indices.emplace_back(gep->index(i));
        }
    }
    return true;
}

// Compares two pointers traced to the same base allocation. A prefix match or
// identical constant path only proves overlap (MayAlias); a differing constant
// index at any common aggregate level proves disjointness.
static AliasResult alias_local_pointers(Value *ptr_a, Value *ptr_b) noexcept {
    if (ptr_a == ptr_b) { return AliasResult::MustAlias; }
    if (ptr_a == nullptr || ptr_b == nullptr) { return AliasResult::MayAlias; }
    Value *base_a = nullptr;
    Value *base_b = nullptr;
    luisa::vector<Value *> path_a;
    luisa::vector<Value *> path_b;
    if (!flatten_pointer_path(ptr_a, base_a, path_a) ||
        !flatten_pointer_path(ptr_b, base_b, path_b)) {
        return AliasResult::MayAlias;
    }
    if (base_a == nullptr || base_a != base_b) { return AliasResult::MayAlias; }
    if (path_a.empty() || path_b.empty()) { return AliasResult::MayAlias; }
    auto common = std::min(path_a.size(), path_b.size());
    for (size_t i = 0u; i < common; ++i) {
        auto *index_a = path_a[i];
        auto *index_b = path_b[i];
        if (index_a == index_b) { continue; }
        auto constant_a = try_get_constant_int_value(index_a);
        auto constant_b = try_get_constant_int_value(index_b);
        if (constant_a.has_value() && constant_b.has_value()) {
            if (*constant_a != *constant_b) { return AliasResult::NoAlias; }
        } else {
            return AliasResult::MayAlias;
        }
    }
    // Same prefix (one path may extend the other): conservatively overlapping.
    return AliasResult::MayAlias;
}

static bool is_bindless_access(Instruction *inst) noexcept {
    if (inst->isa<ResourceReadInst>()) {
        switch (static_cast<ResourceReadInst *>(inst)->op()) {
            case ResourceReadOp::BINDLESS_BUFFER_READ:
            case ResourceReadOp::BINDLESS_BYTE_BUFFER_READ:
            case ResourceReadOp::BINDLESS_TEXTURE2D_READ:
            case ResourceReadOp::BINDLESS_TEXTURE3D_READ:
            case ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL:
            case ResourceReadOp::BINDLESS_TEXTURE3D_READ_LEVEL:
                return true;
            default: break;
        }
    } else if (inst->isa<ResourceWriteInst>()) {
        switch (static_cast<ResourceWriteInst *>(inst)->op()) {
            case ResourceWriteOp::BINDLESS_BUFFER_WRITE:
            case ResourceWriteOp::BINDLESS_BYTE_BUFFER_WRITE:
                return true;
            default: break;
        }
    }
    return false;
}

static bool is_texture_sample_query(Instruction *inst) noexcept {
    if (inst == nullptr || !inst->isa<ResourceQueryInst>()) { return false; }
    switch (static_cast<ResourceQueryInst *>(inst)->op()) {
        case ResourceQueryOp::TEXTURE2D_SAMPLE:
        case ResourceQueryOp::TEXTURE2D_SAMPLE_LEVEL:
        case ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD:
        case ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD_LEVEL:
        case ResourceQueryOp::TEXTURE3D_SAMPLE:
        case ResourceQueryOp::TEXTURE3D_SAMPLE_LEVEL:
        case ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD:
        case ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD_LEVEL:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER:
            return true;
        default:
            return false;
    }
}

enum class ResourceKind : uint8_t {
    UNKNOWN,
    BUFFER,
    TEXTURE2D,
    TEXTURE3D,
    ACCEL,
    INDIRECT_DISPATCH,
};

// Bindless heaps may contain views of any directly bound resource, so they are
// deliberately reported as UNKNOWN and never used to prove disjointness.
static ResourceKind resource_kind(Instruction *inst) noexcept {
    if (inst == nullptr) { return ResourceKind::UNKNOWN; }
    if (inst->isa<ResourceReadInst>()) {
        switch (static_cast<ResourceReadInst *>(inst)->op()) {
            case ResourceReadOp::BUFFER_READ:
            case ResourceReadOp::BUFFER_VOLATILE_READ:
            case ResourceReadOp::BYTE_BUFFER_READ:
            case ResourceReadOp::BYTE_BUFFER_VOLATILE_READ:
                return ResourceKind::BUFFER;
            case ResourceReadOp::TEXTURE2D_READ:
                return ResourceKind::TEXTURE2D;
            case ResourceReadOp::TEXTURE3D_READ:
                return ResourceKind::TEXTURE3D;
            default:
                return ResourceKind::UNKNOWN;
        }
    }
    if (inst->isa<ResourceWriteInst>()) {
        switch (static_cast<ResourceWriteInst *>(inst)->op()) {
            case ResourceWriteOp::BUFFER_WRITE:
            case ResourceWriteOp::BUFFER_VOLATILE_WRITE:
            case ResourceWriteOp::BYTE_BUFFER_WRITE:
            case ResourceWriteOp::BYTE_BUFFER_VOLATILE_WRITE:
                return ResourceKind::BUFFER;
            case ResourceWriteOp::TEXTURE2D_WRITE:
                return ResourceKind::TEXTURE2D;
            case ResourceWriteOp::TEXTURE3D_WRITE:
                return ResourceKind::TEXTURE3D;
            case ResourceWriteOp::RAY_TRACING_SET_INSTANCE_TRANSFORM:
            case ResourceWriteOp::RAY_TRACING_SET_INSTANCE_VISIBILITY_MASK:
            case ResourceWriteOp::RAY_TRACING_SET_INSTANCE_OPACITY:
            case ResourceWriteOp::RAY_TRACING_SET_INSTANCE_USER_ID:
            case ResourceWriteOp::RAY_TRACING_SET_INSTANCE_MOTION_MATRIX:
            case ResourceWriteOp::RAY_TRACING_SET_INSTANCE_MOTION_SRT:
                return ResourceKind::ACCEL;
            case ResourceWriteOp::INDIRECT_DISPATCH_SET_KERNEL:
            case ResourceWriteOp::INDIRECT_DISPATCH_SET_COUNT:
                return ResourceKind::INDIRECT_DISPATCH;
            default:
                return ResourceKind::UNKNOWN;
        }
    }
    if (inst->isa<AtomicInst>()) {
        auto *base = static_cast<AtomicInst *>(inst)->base();
        if (base != nullptr && base->type() != nullptr && base->type()->is_buffer()) {
            return ResourceKind::BUFFER;
        }
    }
    return ResourceKind::UNKNOWN;
}

static Value *get_resource_handle(Instruction *inst) noexcept {
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::RESOURCE_READ:
        case DerivedInstructionTag::RESOURCE_WRITE:
            return inst->operand(0);
        case DerivedInstructionTag::ATOMIC:
            return static_cast<AtomicInst *>(inst)->base();
        default:
            return nullptr;
    }
}

static size_t get_global_index_count(Instruction *inst) noexcept {
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::ATOMIC:
            return static_cast<AtomicInst *>(inst)->index_count();
        case DerivedInstructionTag::RESOURCE_READ: {
            switch (static_cast<ResourceReadInst *>(inst)->op()) {
                case ResourceReadOp::BUFFER_READ:
                case ResourceReadOp::BUFFER_VOLATILE_READ:
                case ResourceReadOp::BYTE_BUFFER_READ:
                case ResourceReadOp::BYTE_BUFFER_VOLATILE_READ:
                case ResourceReadOp::TEXTURE2D_READ:
                case ResourceReadOp::TEXTURE3D_READ:
                case ResourceReadOp::DEVICE_ADDRESS_READ: return 1u;
                case ResourceReadOp::BINDLESS_BUFFER_READ:
                case ResourceReadOp::BINDLESS_BYTE_BUFFER_READ:
                case ResourceReadOp::BINDLESS_TEXTURE2D_READ:
                case ResourceReadOp::BINDLESS_TEXTURE3D_READ: return 2u;
                case ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL:
                case ResourceReadOp::BINDLESS_TEXTURE3D_READ_LEVEL: return 3u;
                // conservative: cooperative ops may alias anything in the resource
                case ResourceReadOp::COOPERATIVE_MUL_ADD:
                case ResourceReadOp::BINDLESS_COOPERATIVE_MUL_ADD:
                case ResourceReadOp::COOPERATIVE_MUL:
                case ResourceReadOp::BINDLESS_COOPERATIVE_MUL:
                case ResourceReadOp::COOPERATIVE_VECTOR_LOAD:
                case ResourceReadOp::BINDLESS_COOPERATIVE_VECTOR_LOAD:
                case ResourceReadOp::COOPERATIVE_VECTOR_SPLAT:
                case ResourceReadOp::COOPERATIVE_VECTOR_CAST:
                case ResourceReadOp::COOPERATIVE_VECTOR_WORKGROUP_LOAD:
                // future cooperative-vector element-wise ops are pure value
                // operations and therefore do not alias any resource.
                case ResourceReadOp::COOPERATIVE_VECTOR_DOT:
                case ResourceReadOp::COOPERATIVE_VECTOR_ABS:
                case ResourceReadOp::COOPERATIVE_VECTOR_SIGN:
                case ResourceReadOp::COOPERATIVE_VECTOR_FLOOR:
                case ResourceReadOp::COOPERATIVE_VECTOR_CEIL:
                case ResourceReadOp::COOPERATIVE_VECTOR_FRACT:
                case ResourceReadOp::COOPERATIVE_VECTOR_TRUNC:
                case ResourceReadOp::COOPERATIVE_VECTOR_ROUND:
                case ResourceReadOp::COOPERATIVE_VECTOR_RINT:
                case ResourceReadOp::COOPERATIVE_VECTOR_SQRT:
                case ResourceReadOp::COOPERATIVE_VECTOR_RSQRT:
                case ResourceReadOp::COOPERATIVE_VECTOR_EXP2:
                case ResourceReadOp::COOPERATIVE_VECTOR_EXP10:
                case ResourceReadOp::COOPERATIVE_VECTOR_LOG2:
                case ResourceReadOp::COOPERATIVE_VECTOR_LOG10:
                case ResourceReadOp::COOPERATIVE_VECTOR_SATURATE:
                case ResourceReadOp::COOPERATIVE_VECTOR_ISINF:
                case ResourceReadOp::COOPERATIVE_VECTOR_ISNAN:
                case ResourceReadOp::COOPERATIVE_VECTOR_SIN:
                case ResourceReadOp::COOPERATIVE_VECTOR_COS:
                case ResourceReadOp::COOPERATIVE_VECTOR_TAN:
                case ResourceReadOp::COOPERATIVE_VECTOR_ASIN:
                case ResourceReadOp::COOPERATIVE_VECTOR_ACOS:
                case ResourceReadOp::COOPERATIVE_VECTOR_SINH:
                case ResourceReadOp::COOPERATIVE_VECTOR_COSH:
                case ResourceReadOp::COOPERATIVE_VECTOR_ASINH:
                case ResourceReadOp::COOPERATIVE_VECTOR_ACOSH:
                case ResourceReadOp::COOPERATIVE_VECTOR_ATANH:
                case ResourceReadOp::COOPERATIVE_VECTOR_MIX:
                case ResourceReadOp::COOPERATIVE_VECTOR_LERP:
                case ResourceReadOp::COOPERATIVE_VECTOR_POW:
                case ResourceReadOp::COOPERATIVE_VECTOR_STEP:
                case ResourceReadOp::COOPERATIVE_VECTOR_SMOOTHSTEP:
                case ResourceReadOp::COOPERATIVE_VECTOR_ADD:
                case ResourceReadOp::COOPERATIVE_VECTOR_SUB:
                case ResourceReadOp::COOPERATIVE_VECTOR_MUL:
                case ResourceReadOp::COOPERATIVE_VECTOR_DIV:
                case ResourceReadOp::COOPERATIVE_VECTOR_LESS:
                case ResourceReadOp::COOPERATIVE_VECTOR_LESS_EQUAL:
                case ResourceReadOp::COOPERATIVE_VECTOR_GREATER:
                case ResourceReadOp::COOPERATIVE_VECTOR_GREATER_EQUAL:
                case ResourceReadOp::COOPERATIVE_VECTOR_EQUAL:
                case ResourceReadOp::COOPERATIVE_VECTOR_NOT_EQUAL: return 0u;
            }
            break;
        }
        case DerivedInstructionTag::RESOURCE_WRITE: {
            switch (static_cast<ResourceWriteInst *>(inst)->op()) {
                case ResourceWriteOp::BUFFER_WRITE:
                case ResourceWriteOp::BUFFER_VOLATILE_WRITE:
                case ResourceWriteOp::BYTE_BUFFER_WRITE:
                case ResourceWriteOp::BYTE_BUFFER_VOLATILE_WRITE:
                case ResourceWriteOp::TEXTURE2D_WRITE:
                case ResourceWriteOp::TEXTURE3D_WRITE:
                case ResourceWriteOp::RAY_TRACING_SET_INSTANCE_TRANSFORM:
                case ResourceWriteOp::RAY_TRACING_SET_INSTANCE_VISIBILITY_MASK:
                case ResourceWriteOp::RAY_TRACING_SET_INSTANCE_OPACITY:
                case ResourceWriteOp::RAY_TRACING_SET_INSTANCE_USER_ID:
                case ResourceWriteOp::INDIRECT_DISPATCH_SET_KERNEL:
                    return 1u;
                case ResourceWriteOp::BINDLESS_BUFFER_WRITE:
                case ResourceWriteOp::BINDLESS_BYTE_BUFFER_WRITE:
                case ResourceWriteOp::RAY_TRACING_SET_INSTANCE_MOTION_MATRIX:
                case ResourceWriteOp::RAY_TRACING_SET_INSTANCE_MOTION_SRT:
                    return 2u;
                case ResourceWriteOp::DEVICE_ADDRESS_WRITE:
                    return 1u;
                case ResourceWriteOp::INDIRECT_DISPATCH_SET_COUNT:
                    return 0u;
                // conservative: cooperative ops may alias anything in the resource
                case ResourceWriteOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE:
                case ResourceWriteOp::COOPERATIVE_VECTOR_ACCUMULATE:
                case ResourceWriteOp::COOPERATIVE_VECTOR_STORE:
                case ResourceWriteOp::BINDLESS_COOPERATIVE_VECTOR_STORE:
                case ResourceWriteOp::COOPERATIVE_VECTOR_WORKGROUP_STORE:
                    return 0u;
            }
            break;
        }
        default:
            break;
    }
    return 0u;
}

static Value *get_global_index(Instruction *inst, size_t i) noexcept {
    if (inst->isa<AtomicInst>()) {
        return static_cast<AtomicInst *>(inst)->index_uses()[i]->value();
    }
    if (inst->isa<ResourceReadInst>() || inst->isa<ResourceWriteInst>()) {
        return inst->operand(1u + i);
    }
    return nullptr;
}

static bool is_volatile_resource_inst(Instruction *inst) noexcept {
    return get_memory_info(inst).is_volatile;
}

static const Type *indexed_write_value_type(Instruction *inst) noexcept {
    if (inst->isa<ResourceWriteInst>() && inst->operand_count() != 0u) {
        auto *value = inst->operand(inst->operand_count() - 1u);
        return value == nullptr ? nullptr : value->type();
    }
    return nullptr;
}

static const Type *indexed_access_value_type(Instruction *inst) noexcept {
    if (inst->isa<ResourceReadInst>()) {
        return inst->type();
    }
    return indexed_write_value_type(inst);
}

enum class IndexedFamily : uint8_t {
    OTHER,
    BUFFER,
    TEXTURE2D,
    TEXTURE3D,
};

static IndexedFamily indexed_family(Instruction *inst) noexcept {
    if (inst->isa<ResourceReadInst>()) {
        switch (static_cast<ResourceReadInst *>(inst)->op()) {
            case ResourceReadOp::BUFFER_READ: return IndexedFamily::BUFFER;
            case ResourceReadOp::TEXTURE2D_READ: return IndexedFamily::TEXTURE2D;
            case ResourceReadOp::TEXTURE3D_READ: return IndexedFamily::TEXTURE3D;
            default: return IndexedFamily::OTHER;
        }
    }
    if (inst->isa<ResourceWriteInst>()) {
        switch (static_cast<ResourceWriteInst *>(inst)->op()) {
            case ResourceWriteOp::BUFFER_WRITE: return IndexedFamily::BUFFER;
            case ResourceWriteOp::TEXTURE2D_WRITE: return IndexedFamily::TEXTURE2D;
            case ResourceWriteOp::TEXTURE3D_WRITE: return IndexedFamily::TEXTURE3D;
            default: return IndexedFamily::OTHER;
        }
    }
    return IndexedFamily::OTHER;
}

static uint8_t bindless_access_encoding(Instruction *inst) noexcept {
    if (inst->isa<ResourceReadInst>()) {
        return static_cast<ResourceReadInst *>(inst)->bindless_access().encoded();
    }
    if (inst->isa<ResourceWriteInst>()) {
        return static_cast<ResourceWriteInst *>(inst)->bindless_access().encoded();
    }
    return 0u;
}

// True when two same-handle indexed accesses denote the exact same location
// with the same value type (read/write compatible pairs included). Volatile,
// bindless (slot ambiguity handled by caller), atomic, and payload-bearing
// indirect/ray-tracing writes stay MayAlias.
static bool must_alias_indexed(Instruction *a, Instruction *b) noexcept {
    auto family = indexed_family(a);
    if (family == IndexedFamily::OTHER || family != indexed_family(b)) {
        return false;
    }
    if (is_volatile_resource_inst(a) || is_volatile_resource_inst(b)) {
        return false;
    }
    if (is_bindless_access(a) || is_bindless_access(b)) {
        if (!is_bindless_access(a) || !is_bindless_access(b) ||
            bindless_access_encoding(a) != bindless_access_encoding(b)) {
            return false;
        }
    }
    auto *type_a = indexed_access_value_type(a);
    auto *type_b = indexed_access_value_type(b);
    return type_a != nullptr && type_a == type_b;
}

static bool is_sized_data_type(const Type *type) noexcept {
    if (type == nullptr) { return false; }
    if (type->is_resource() || type->is_custom() ||
        type->is_cooperative_vector_ref() || type->is_cooperative_matrix_ref()) {
        return false;
    }
    return type->is_scalar() || type->is_vector() || type->is_matrix() ||
           type->is_array() || type->is_structure();
}

enum class ByteAddressFamily : uint8_t {
    INVALID,
    DIRECT_BYTE_BUFFER,
    BINDLESS_BYTE_BUFFER,
    DEVICE_ADDRESS,
};

struct ByteAddressInfo {
    ByteAddressFamily family{ByteAddressFamily::INVALID};
    bool valid{false};
    bool is_write{false};
    // DIRECT: base[0] = buffer handle.
    // BINDLESS: base[0] = bindless handle, base[1] = slot.
    // DEVICE_ADDRESS: base[0] = decomposed address base (null = absolute).
    Value *base[2]{nullptr, nullptr};
    bool slot_const_known{false};
    uint64_t slot_const{0u};
    bool offset_known{false};
    uint64_t offset{0u};
    Value *offset_value{nullptr};
    const Type *value_type{nullptr};
    uint64_t size{0u};
    uint8_t bindless_encoding{0u};
};

static void decompose_device_address(Value *address,
                                     Value *&base,
                                     bool &offset_known,
                                     uint64_t &offset,
                                     Value *&offset_value) noexcept {
    base = address;
    offset_known = true;
    offset = 0u;
    offset_value = address;
    if (address == nullptr) {
        offset_known = false;
        return;
    }
    uint64_t accumulated = 0u;
    auto *current = address;
    for (uint32_t depth = 0u; depth < 16u; ++depth) {
        if (current == nullptr || !current->isa<ArithmeticInst>()) { break; }
        auto *arith = static_cast<ArithmeticInst *>(current);
        if (arith->op() != ArithmeticOp::BINARY_ADD) { break; }
        auto *lhs = arith->operand(0u);
        auto *rhs = arith->operand(1u);
        uint64_t constant = 0u;
        if (try_decode_constant_nonnegative_integer(rhs, constant)) {
            if (accumulated > UINT64_MAX - constant) {
                offset_known = false;
                break;
            }
            accumulated += constant;
            current = lhs;
            continue;
        }
        if (try_decode_constant_nonnegative_integer(lhs, constant)) {
            if (accumulated > UINT64_MAX - constant) {
                offset_known = false;
                break;
            }
            accumulated += constant;
            current = rhs;
            continue;
        }
        break;
    }
    if (current != nullptr && current->isa<Constant>()) {
        uint64_t constant = 0u;
        if (try_decode_constant_nonnegative_integer(current, constant) &&
            accumulated <= UINT64_MAX - constant) {
            accumulated += constant;
            base = nullptr;
        } else {
            offset_known = false;
        }
    } else {
        base = current;
    }
    offset = accumulated;
}

static bool extract_byte_address_info(Instruction *inst, ByteAddressInfo &info) noexcept {
    info = ByteAddressInfo{};
    if (inst == nullptr) { return false; }
    if (inst->isa<ResourceReadInst>()) {
        auto *read = static_cast<ResourceReadInst *>(inst);
        auto *type = read->type();
        if (!is_sized_data_type(type)) { return false; }
        auto size = static_cast<uint64_t>(type->size());
        if (size == 0u) { return false; }
        info.is_write = false;
        info.value_type = type;
        info.size = size;
        switch (read->op()) {
            case ResourceReadOp::BYTE_BUFFER_READ:
            case ResourceReadOp::BYTE_BUFFER_VOLATILE_READ: {
                if (read->operand_count() < 2u) { return false; }
                info.family = ByteAddressFamily::DIRECT_BYTE_BUFFER;
                info.base[0] = read->operand(0u);
                info.offset_value = read->operand(1u);
                if (auto constant = try_get_constant_int_value(info.offset_value)) {
                    info.offset_known = true;
                    info.offset = *constant;
                }
                info.valid = info.base[0] != nullptr;
                return info.valid;
            }
            case ResourceReadOp::BINDLESS_BYTE_BUFFER_READ: {
                if (read->operand_count() < 3u) { return false; }
                info.family = ByteAddressFamily::BINDLESS_BYTE_BUFFER;
                info.base[0] = read->operand(0u);
                info.base[1] = read->operand(1u);
                info.offset_value = read->operand(2u);
                if (auto constant = try_get_constant_int_value(info.base[1])) {
                    info.slot_const_known = true;
                    info.slot_const = *constant;
                }
                if (auto constant = try_get_constant_int_value(info.offset_value)) {
                    info.offset_known = true;
                    info.offset = *constant;
                }
                info.bindless_encoding = read->bindless_access().encoded();
                info.valid = info.base[0] != nullptr && info.base[1] != nullptr;
                return info.valid;
            }
            case ResourceReadOp::DEVICE_ADDRESS_READ: {
                if (read->operand_count() < 1u) { return false; }
                info.family = ByteAddressFamily::DEVICE_ADDRESS;
                info.offset_value = nullptr;
                decompose_device_address(read->operand(0u), info.base[0],
                                         info.offset_known, info.offset,
                                         info.offset_value);
                info.valid = true;
                return true;
            }
            default:
                return false;
        }
    }
    if (inst->isa<ResourceWriteInst>()) {
        auto *write = static_cast<ResourceWriteInst *>(inst);
        if (write->operand_count() < 2u) { return false; }
        auto *value = write->operand(write->operand_count() - 1u);
        auto *type = value == nullptr ? nullptr : value->type();
        if (!is_sized_data_type(type)) { return false; }
        auto size = static_cast<uint64_t>(type->size());
        if (size == 0u) { return false; }
        info.is_write = true;
        info.value_type = type;
        info.size = size;
        switch (write->op()) {
            case ResourceWriteOp::BYTE_BUFFER_WRITE:
            case ResourceWriteOp::BYTE_BUFFER_VOLATILE_WRITE: {
                if (write->operand_count() < 3u) { return false; }
                info.family = ByteAddressFamily::DIRECT_BYTE_BUFFER;
                info.base[0] = write->operand(0u);
                info.offset_value = write->operand(1u);
                if (auto constant = try_get_constant_int_value(info.offset_value)) {
                    info.offset_known = true;
                    info.offset = *constant;
                }
                info.valid = info.base[0] != nullptr;
                return info.valid;
            }
            case ResourceWriteOp::BINDLESS_BYTE_BUFFER_WRITE: {
                if (write->operand_count() < 4u) { return false; }
                info.family = ByteAddressFamily::BINDLESS_BYTE_BUFFER;
                info.base[0] = write->operand(0u);
                info.base[1] = write->operand(1u);
                info.offset_value = write->operand(2u);
                if (auto constant = try_get_constant_int_value(info.base[1])) {
                    info.slot_const_known = true;
                    info.slot_const = *constant;
                }
                if (auto constant = try_get_constant_int_value(info.offset_value)) {
                    info.offset_known = true;
                    info.offset = *constant;
                }
                info.bindless_encoding = write->bindless_access().encoded();
                info.valid = info.base[0] != nullptr && info.base[1] != nullptr;
                return info.valid;
            }
            case ResourceWriteOp::DEVICE_ADDRESS_WRITE: {
                if (write->operand_count() < 2u) { return false; }
                info.family = ByteAddressFamily::DEVICE_ADDRESS;
                info.offset_value = nullptr;
                decompose_device_address(write->operand(0u), info.base[0],
                                         info.offset_known, info.offset,
                                         info.offset_value);
                info.valid = true;
                return true;
            }
            default:
                return false;
        }
    }
    return false;
}

static bool byte_address_base_equal(const ByteAddressInfo &a,
                                    const ByteAddressInfo &b) noexcept {
    if (a.family != b.family) { return false; }
    switch (a.family) {
        case ByteAddressFamily::DIRECT_BYTE_BUFFER:
            return a.base[0] != nullptr && a.base[0] == b.base[0];
        case ByteAddressFamily::BINDLESS_BYTE_BUFFER: {
            if (a.base[0] == nullptr || a.base[0] != b.base[0]) { return false; }
            if (a.bindless_encoding != b.bindless_encoding) { return false; }
            if (a.base[1] == b.base[1]) { return true; }
            return a.slot_const_known && b.slot_const_known &&
                   a.slot_const == b.slot_const;
        }
        case ByteAddressFamily::DEVICE_ADDRESS:
            return a.base[0] == b.base[0];
        case ByteAddressFamily::INVALID:
        default:
            return false;
    }
}

static bool byte_address_offsets_equal(const ByteAddressInfo &a,
                                       const ByteAddressInfo &b) noexcept {
    if (a.offset_known && b.offset_known) {
        return a.offset == b.offset;
    }
    return a.offset_value != nullptr && a.offset_value == b.offset_value;
}

static AliasResult alias_byte_addresses(const ByteAddressInfo &a,
                                        const ByteAddressInfo &b) noexcept {
    if (!a.valid || !b.valid || a.family != b.family) {
        return AliasResult::MayAlias;
    }
    if (!byte_address_base_equal(a, b)) {
        // Different buffer arguments may still alias (overlapping views);
        // different bindless slots may reference the same underlying resource.
        return AliasResult::MayAlias;
    }
    if (a.offset_known && b.offset_known) {
        if (a.offset > UINT64_MAX - a.size || b.offset > UINT64_MAX - b.size) {
            return AliasResult::MayAlias;
        }
        auto end_a = a.offset + a.size;
        auto end_b = b.offset + b.size;
        if (end_a <= b.offset || end_b <= a.offset) {
            return AliasResult::NoAlias;
        }
        if (a.offset == b.offset && a.size == b.size &&
            a.value_type == b.value_type) {
            return AliasResult::MustAlias;
        }
        return AliasResult::MayAlias;
    }
    if (byte_address_offsets_equal(a, b) &&
        a.value_type != nullptr && a.value_type == b.value_type &&
        a.size == b.size) {
        return AliasResult::MustAlias;
    }
    return AliasResult::MayAlias;
}

}// namespace detail

AliasAnalysisInfo alias_analysis_pass_run_on_function(FunctionDefinition *def) noexcept {
    AliasAnalysisInfo info;
    static_cast<void>(def);
    return info;
}

AliasAnalysisInfo alias_analysis_pass_run_on_module(Module *module, PassReport *report) noexcept {
    AliasAnalysisInfo info;
    if (module != nullptr) {
        for (auto f : module->function_list()) {
            if (auto def = f->definition()) {
                auto func_info =
                    alias_analysis_pass_run_on_function(def);
                info.queried_count += func_info.queried_count;
            }
        }
    }
    if (report != nullptr) {
        report->set("alias_analysis_queried", info.queried_count);
    }
    return info;
}

AliasResult alias_analysis_query(Instruction *a, Instruction *b) noexcept {
    if (a == nullptr || b == nullptr) { return AliasResult::MayAlias; }
    if (a == b) return AliasResult::MustAlias;

    auto mem_a = get_memory_info(a);
    auto mem_b = get_memory_info(b);

    if (mem_a.is_pure() || mem_b.is_pure()) {
        return AliasResult::NoAlias;
    }

    // A call or autodiff operation can access storage through reference
    // operands. Its single summary scope is therefore not an exclusion proof
    // against LOCAL or SHARED memory. Likewise, an effectful instruction whose
    // scope is not classified must remain conservative. These checks must run
    // before the texture-sample fast path.
    auto has_unknown_scope = [](Instruction *inst,
                                InstructionMemoryInfo info) noexcept {
        switch (inst->derived_instruction_tag()) {
            case DerivedInstructionTag::CALL:
            case DerivedInstructionTag::AUTODIFF_SCOPE:
            case DerivedInstructionTag::AUTODIFF_INTRINSIC:
                return true;
            default:
                return info.scope == MemoryScope::NONE &&
                       !info.is_pure();
        }
    };
    if (has_unknown_scope(a, mem_a) ||
        has_unknown_scope(b, mem_b)) {
        return AliasResult::MayAlias;
    }

    // Thread-group barriers and synchronization synchronize both SHARED and
    // GLOBAL memory across threads, while never aliasing thread-private LOCAL.
    if (a->derived_instruction_tag() == DerivedInstructionTag::THREAD_GROUP ||
        b->derived_instruction_tag() == DerivedInstructionTag::THREAD_GROUP) {
        auto other_scope =
            a->derived_instruction_tag() == DerivedInstructionTag::THREAD_GROUP ?
                mem_b.scope :
                mem_a.scope;
        return other_scope == MemoryScope::LOCAL ? AliasResult::NoAlias : AliasResult::MayAlias;
    }

    // Per op.h, texture sampling is contractually not affected by concrete
    // same-shader resource writes. Restrict this asymmetric fast path to
    // non-volatile concrete local/shared stores and non-volatile buffer
    // resource writes; calls, barriers, atomics, texture writes and unknown
    // memory writers already fell through conservatively above.
    auto is_texture_sample_disjoint_write =
        [](Instruction *inst, InstructionMemoryInfo info) noexcept {
            if (inst == nullptr || info.is_volatile) { return false; }
            if (inst->isa<StoreInst>()) {
                return info.scope == MemoryScope::LOCAL ||
                       info.scope == MemoryScope::SHARED;
            }
            if (inst->isa<ResourceWriteInst>()) {
                auto kind = detail::resource_kind(inst);
                return kind == detail::ResourceKind::BUFFER ||
                       kind == detail::ResourceKind::ACCEL ||
                       kind == detail::ResourceKind::INDIRECT_DISPATCH;
            }
            return false;
        };
    if (!mem_a.is_volatile && !mem_b.is_volatile) {
        if (detail::is_texture_sample_query(a)) {
            if (is_texture_sample_disjoint_write(b, mem_b)) {
                return AliasResult::NoAlias;
            }
        } else if (detail::is_texture_sample_query(b)) {
            if (is_texture_sample_disjoint_write(a, mem_a)) {
                return AliasResult::NoAlias;
            }
        }
    }

    if (mem_a.scope != mem_b.scope) {
        return AliasResult::NoAlias;
    }

    if (mem_a.scope == MemoryScope::LOCAL || mem_a.scope == MemoryScope::SHARED) {
        auto base_a = detail::get_base_alloca(a);
        auto base_b = detail::get_base_alloca(b);
        if (base_a == nullptr || base_b == nullptr) {
            return AliasResult::MayAlias;
        }
        if (base_a != base_b) {
            return AliasResult::NoAlias;
        }
        auto atomic_a = detail::get_indexed_atomic(a);
        auto atomic_b = detail::get_indexed_atomic(b);
        if (atomic_a != nullptr || atomic_b != nullptr) {
            return atomic_a != nullptr && atomic_b != nullptr ?
                       detail::alias_atomic_indices(atomic_a, atomic_b) :
                       AliasResult::MayAlias;
        }
        auto ptr_a = detail::get_local_pointer(a);
        auto ptr_b = detail::get_local_pointer(b);
        return detail::alias_local_pointers(ptr_a, ptr_b);
    }

    if (mem_a.scope == MemoryScope::GLOBAL) {
        // Byte-addressed accesses (BYTE_BUFFER_*, DEVICE_ADDRESS_*,
        // BINDLESS_BYTE_BUFFER_*) compare [base+c, base+c+size) intervals.
        detail::ByteAddressInfo info_a;
        detail::ByteAddressInfo info_b;
        auto byte_a = detail::extract_byte_address_info(a, info_a);
        auto byte_b = detail::extract_byte_address_info(b, info_b);
        if (byte_a && byte_b) {
            return detail::alias_byte_addresses(info_a, info_b);
        }
        auto handle_a = detail::get_resource_handle(a);
        auto handle_b = detail::get_resource_handle(b);
        if (handle_a == nullptr || handle_b == nullptr) {
            return AliasResult::MayAlias;
        }
        // Distinct SSA handles are not a no-alias guarantee for same-kind
        // resources: two kernel buffer arguments may be bound to the same
        // buffer or overlapping views. Different resource kinds (texture vs
        // buffer vs accel vs indirect-dispatch) cannot alias.
        if (handle_a != handle_b) {
            auto kind_a = detail::resource_kind(a);
            auto kind_b = detail::resource_kind(b);
            if (kind_a != detail::ResourceKind::UNKNOWN &&
                kind_b != detail::ResourceKind::UNKNOWN &&
                kind_a != kind_b) {
                return AliasResult::NoAlias;
            }
            return AliasResult::MayAlias;
        }
        auto count_a = detail::get_global_index_count(a);
        auto count_b = detail::get_global_index_count(b);
        if (count_a != count_b) { return AliasResult::MayAlias; }
        auto all_equal = true;
        for (size_t i = 0u; i < count_a; ++i) {
            auto idx_a = detail::get_global_index(a, i);
            auto idx_b = detail::get_global_index(b, i);
            if (idx_a == nullptr || idx_b == nullptr) {
                return AliasResult::MayAlias;
            }
            if (idx_a == idx_b) { continue; }
            auto const_a = detail::try_get_constant_int_value(idx_a);
            auto const_b = detail::try_get_constant_int_value(idx_b);
            if (const_a.has_value() && const_b.has_value()) {
                if (*const_a != *const_b) {
                    // Distinct bindless slots may reference the same resource:
                    // an index difference is not a disjointness proof there.
                    if (detail::is_bindless_access(a) ||
                        detail::is_bindless_access(b)) {
                        return AliasResult::MayAlias;
                    }
                    return AliasResult::NoAlias;
                }
            } else {
                all_equal = false;
            }
        }
        if (all_equal && detail::must_alias_indexed(a, b)) {
            return AliasResult::MustAlias;
        }
        return AliasResult::MayAlias;
    }

    return AliasResult::MayAlias;
}

}// namespace luisa::compute::xir
