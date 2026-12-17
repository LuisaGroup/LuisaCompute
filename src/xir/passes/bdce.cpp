#include <luisa/xir/passes/bdce.h>

#include <luisa/ast/type.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/passes/demanded_bits.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/special_register.h>
#include <luisa/xir/undefined.h>
#include <luisa/xir/use.h>
#include <luisa/xir/user.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <utility>

#include "../pointer_containers.h"
#include "helpers.h"

namespace luisa::compute::xir {
namespace bdce_detail {

struct IntTypeInfo {
    uint32_t width{0u};
    uint32_t lanes{1u};
    const Type *element{nullptr};
    bool is_signed{false};
    bool is_bool{false};
    bool is_vector{false};
};

[[nodiscard]] bool get_int_type_info(const Type *type, IntTypeInfo &info) noexcept {
    info = {};
    if (type == nullptr) { return false; }
    const Type *element = type;
    bool is_vector = false;
    if (type->is_vector()) {
        is_vector = true;
        element = type->element();
        if (element == nullptr) { return false; }
    } else if (!type->is_scalar()) {
        return false;
    }
    if (element == nullptr || !element->is_scalar()) { return false; }
    uint32_t width = 0u;
    bool is_signed = false;
    bool is_bool = false;
    switch (element->tag()) {
        case Type::Tag::BOOL:
            width = 1u;
            is_bool = true;
            break;
        case Type::Tag::INT8:
            width = 8u;
            is_signed = true;
            break;
        case Type::Tag::UINT8: width = 8u; break;
        case Type::Tag::INT16:
            width = 16u;
            is_signed = true;
            break;
        case Type::Tag::UINT16: width = 16u; break;
        case Type::Tag::INT32:
            width = 32u;
            is_signed = true;
            break;
        case Type::Tag::UINT32: width = 32u; break;
        case Type::Tag::INT64:
            width = 64u;
            is_signed = true;
            break;
        case Type::Tag::UINT64: width = 64u; break;
        default: return false;
    }
    info.width = width;
    info.is_signed = is_signed;
    info.is_bool = is_bool;
    info.is_vector = is_vector;
    info.lanes = is_vector ? static_cast<uint32_t>(type->dimension()) : 1u;
    if (info.lanes == 0u) { return false; }
    info.element = element;
    return true;
}

[[nodiscard]] uint64_t low_bits_set(uint32_t width, uint32_t count) noexcept {
    if (width == 0u || count == 0u) { return 0u; }
    if (count >= width) { return KnownBits::mask_for_width(width); }
    return (uint64_t{1u} << count) - 1u;
}

[[nodiscard]] bool decode_uniform_nonnegative_integer(
    const Value *value, uint64_t &result) noexcept {
    if (value == nullptr || !value->isa<Constant>() || value->type() == nullptr) {
        return false;
    }
    IntTypeInfo info;
    if (!get_int_type_info(value->type(), info)) { return false; }
    auto *constant = static_cast<const Constant *>(value);
    auto *bytes = static_cast<const std::byte *>(constant->data());
    if (bytes == nullptr || info.element == nullptr) { return false; }
    auto mask = KnownBits::mask_for_width(info.width);
    auto load_lane = [&](uint32_t lane, bool &valid) noexcept -> uint64_t {
        valid = true;
        auto *ptr = bytes + static_cast<size_t>(lane) * info.element->size();
        if (info.is_bool) {
            uint8_t v = 0u;
            std::memcpy(&v, ptr, sizeof(v));
            if (v > 1u) {
                valid = false;
                return 0u;
            }
            return v;
        }
        switch (info.width) {
            case 8u: {
                uint8_t v = 0u;
                std::memcpy(&v, ptr, sizeof(v));
                return v;
            }
            case 16u: {
                uint16_t v = 0u;
                std::memcpy(&v, ptr, sizeof(v));
                return v;
            }
            case 32u: {
                uint32_t v = 0u;
                std::memcpy(&v, ptr, sizeof(v));
                return v;
            }
            case 64u: {
                uint64_t v = 0u;
                std::memcpy(&v, ptr, sizeof(v));
                return v;
            }
            default:
                valid = false;
                return 0u;
        }
    };
    bool valid = true;
    auto first = load_lane(0u, valid) & mask;
    if (!valid) { return false; }
    for (uint32_t i = 1u; i < info.lanes; ++i) {
        auto lane = load_lane(i, valid) & mask;
        if (!valid || lane != first) { return false; }
    }
    if (info.is_signed) {
        auto sign_bit = uint64_t{1u} << (info.width - 1u);
        if ((first & sign_bit) != 0u) { return false; }
    }
    result = first;
    return true;
}

[[nodiscard]] Constant *create_uniform_integer_constant(
    Module *module, const Type *type, uint64_t bits) noexcept {
    if (module == nullptr || type == nullptr) { return nullptr; }
    IntTypeInfo info;
    if (!get_int_type_info(type, info)) { return nullptr; }
    auto mask = KnownBits::mask_for_width(info.width);
    bits &= mask;
    luisa::vector<std::byte> data(type->size(), std::byte{0});
    auto stride = info.element->size();
    for (uint32_t i = 0u; i < info.lanes; ++i) {
        auto *lane = data.data() + static_cast<size_t>(i) * stride;
        if (info.is_bool) {
            auto value = static_cast<uint8_t>((bits & 1u) != 0u ? 1u : 0u);
            std::memcpy(lane, &value, sizeof(value));
        } else {
            switch (info.width) {
                case 8u: {
                    auto value = static_cast<uint8_t>(bits);
                    std::memcpy(lane, &value, sizeof(value));
                    break;
                }
                case 16u: {
                    auto value = static_cast<uint16_t>(bits);
                    std::memcpy(lane, &value, sizeof(value));
                    break;
                }
                case 32u: {
                    auto value = static_cast<uint32_t>(bits);
                    std::memcpy(lane, &value, sizeof(value));
                    break;
                }
                case 64u: {
                    auto value = static_cast<uint64_t>(bits);
                    std::memcpy(lane, &value, sizeof(value));
                    break;
                }
                default: return nullptr;
            }
        }
    }
    return module->create_constant(type, data.data());
}

[[nodiscard]] uint64_t high_bits_set(uint32_t width, uint32_t count) noexcept {
    if (width == 0u || count == 0u) { return 0u; }
    if (count >= width) { return KnownBits::mask_for_width(width); }
    return KnownBits::mask_for_width(width) & ~low_bits_set(width, width - count);
}

[[nodiscard]] bool binary_operand_known_bits(
    const ArithmeticInst *inst, const IntTypeInfo &info,
    KnownBits &lhs, KnownBits &rhs) noexcept {
    if (inst->operand_count() < 2u) { return false; }
    auto *a = inst->operand(0u);
    auto *b = inst->operand(1u);
    if (a == nullptr || b == nullptr) { return false; }
    IntTypeInfo a_info;
    IntTypeInfo b_info;
    if (!get_int_type_info(a->type(), a_info) ||
        !get_int_type_info(b->type(), b_info)) {
        return false;
    }
    if (a_info.width != info.width || b_info.width != info.width ||
        a_info.lanes != info.lanes || b_info.lanes != info.lanes) {
        return false;
    }
    lhs = compute_known_bits(a, 6u);
    rhs = compute_known_bits(b, 6u);
    if (lhs.bit_width != info.width || rhs.bit_width != info.width) {
        return false;
    }
    auto mask = KnownBits::mask_for_width(info.width);
    lhs.zero &= mask;
    lhs.one &= mask;
    rhs.zero &= mask;
    rhs.one &= mask;
    return true;
}

// Phase 0: all-bits-exact KnownBits trivialization.
// Every replacement returned here is semantically identical to `inst` on ALL
// `info.width` bits (never relying on un-demanded bits being discarded), so
// applying these replacements simultaneously preserves KnownBits of every
// value in the function.
[[nodiscard]] Value *compute_exact_known_bits_trivialization(
    Module *module, Instruction *inst, const IntTypeInfo &info) noexcept {
    auto width = info.width;
    auto mask = KnownBits::mask_for_width(width);
    auto *type = inst->type();
    auto covers_all = [&](uint64_t known_bits) noexcept {
        return (known_bits & mask) == mask;
    };
    if (inst->isa<ArithmeticInst>()) {
        auto *arith = static_cast<ArithmeticInst *>(inst);
        auto op = arith->op();
        if (op == ArithmeticOp::BINARY_BIT_AND ||
            op == ArithmeticOp::BINARY_BIT_OR ||
            op == ArithmeticOp::BINARY_BIT_XOR ||
            op == ArithmeticOp::BINARY_ADD ||
            op == ArithmeticOp::BINARY_SUB ||
            op == ArithmeticOp::BINARY_MUL) {
            KnownBits lhs;
            KnownBits rhs;
            if (binary_operand_known_bits(arith, info, lhs, rhs)) {
                auto *a = arith->operand(0u);
                auto *b = arith->operand(1u);
                if (op == ArithmeticOp::BINARY_BIT_AND) {
                    if (covers_all(lhs.zero | rhs.zero)) {
                        return module->create_constant_zero(type);
                    }
                    if (covers_all(rhs.one | lhs.zero)) { return a; }
                    if (covers_all(lhs.one | rhs.zero)) { return b; }
                } else if (op == ArithmeticOp::BINARY_BIT_OR) {
                    if (covers_all(lhs.one | rhs.one)) {
                        return create_uniform_integer_constant(module, type, mask);
                    }
                    if (covers_all(rhs.zero | lhs.one)) { return a; }
                    if (covers_all(lhs.zero | rhs.one)) { return b; }
                } else if (op == ArithmeticOp::BINARY_BIT_XOR) {
                    if (covers_all(rhs.zero)) { return a; }
                    if (covers_all(lhs.zero)) { return b; }
                    if (covers_all(lhs.one) && covers_all(rhs.one)) {
                        return module->create_constant_zero(type);
                    }
                } else if (op == ArithmeticOp::BINARY_ADD) {
                    if (covers_all(rhs.zero)) { return a; }
                    if (covers_all(lhs.zero)) { return b; }
                } else if (op == ArithmeticOp::BINARY_SUB) {
                    if (covers_all(rhs.zero)) { return a; }
                } else if (op == ArithmeticOp::BINARY_MUL) {
                    if (covers_all(lhs.zero) || covers_all(rhs.zero)) {
                        return module->create_constant_zero(type);
                    }
                }
            }
        }
    }
    // General exact constant fallback: all `width` bits are known.
    auto result_known = compute_known_bits(inst, 6u);
    if (result_known.bit_width == width && result_known.is_constant()) {
        auto bits = result_known.one & mask;
        if (bits == 0u) { return module->create_constant_zero(type); }
        return create_uniform_integer_constant(module, type, bits);
    }
    return nullptr;
}

// Phase 1: demanded-bits trivialization using ONLY `demanded` and immutable
// Constant operands (or constant shift amounts). Because no rewrite here
// depends on non-demanded KnownBits of another mutable instruction, all
// planned rewrites are simultaneously sound against one DemandedBits snapshot.
[[nodiscard]] Value *compute_demanded_trivialization(
    Module *module, Instruction *inst,
    const IntTypeInfo &info, uint64_t demanded) noexcept {
    auto width = info.width;
    auto mask = KnownBits::mask_for_width(width);
    demanded &= mask;
    if (demanded == 0u || !inst->isa<ArithmeticInst>()) { return nullptr; }
    auto *arith = static_cast<ArithmeticInst *>(inst);
    if (arith->operand_count() != 2u) { return nullptr; }
    auto *type = inst->type();
    auto covers = [&](uint64_t known_bits) noexcept {
        return (demanded & ~known_bits & mask) == 0u;
    };
    auto op = arith->op();
    auto *a = arith->operand(0u);
    auto *b = arith->operand(1u);
    if (a == nullptr || b == nullptr) { return nullptr; }

    auto const_kb = [&](const Value *v, KnownBits &out) noexcept -> bool {
        if (!v->isa<Constant>()) { return false; }
        IntTypeInfo v_info;
        if (!get_int_type_info(v->type(), v_info) ||
            v_info.width != width || v_info.lanes != info.lanes) {
            return false;
        }
        out = compute_known_bits(v, 1u);
        return out.bit_width == width;
    };

    if (op == ArithmeticOp::BINARY_BIT_AND) {
        KnownBits c_kb;
        if (const_kb(b, c_kb)) {
            if (covers(c_kb.zero)) { return module->create_constant_zero(type); }
            if (covers(c_kb.one)) { return a; }
        }
        if (const_kb(a, c_kb)) {
            if (covers(c_kb.zero)) { return module->create_constant_zero(type); }
            if (covers(c_kb.one)) { return b; }
        }
    } else if (op == ArithmeticOp::BINARY_BIT_OR) {
        KnownBits c_kb;
        if (const_kb(b, c_kb)) {
            if (covers(c_kb.one)) {
                return create_uniform_integer_constant(module, type, mask);
            }
            if (covers(c_kb.zero)) { return a; }
        }
        if (const_kb(a, c_kb)) {
            if (covers(c_kb.one)) {
                return create_uniform_integer_constant(module, type, mask);
            }
            if (covers(c_kb.zero)) { return b; }
        }
    } else if (op == ArithmeticOp::BINARY_BIT_XOR) {
        KnownBits c_kb;
        if (const_kb(b, c_kb) && covers(c_kb.zero)) { return a; }
        if (const_kb(a, c_kb) && covers(c_kb.zero)) { return b; }
    } else if (op == ArithmeticOp::BINARY_ADD && !info.is_bool) {
        KnownBits c_kb;
        if (const_kb(b, c_kb) &&
            covers(low_bits_set(width, c_kb.count_min_trailing_zeros()))) {
            return a;
        }
        if (const_kb(a, c_kb) &&
            covers(low_bits_set(width, c_kb.count_min_trailing_zeros()))) {
            return b;
        }
    } else if (op == ArithmeticOp::BINARY_SUB && !info.is_bool) {
        KnownBits c_kb;
        if (const_kb(b, c_kb) &&
            covers(low_bits_set(width, c_kb.count_min_trailing_zeros()))) {
            return a;
        }
    } else if (op == ArithmeticOp::BINARY_MUL && !info.is_bool) {
        KnownBits c_kb;
        if (const_kb(b, c_kb) &&
            covers(low_bits_set(width, c_kb.count_min_trailing_zeros()))) {
            return module->create_constant_zero(type);
        }
        if (const_kb(a, c_kb) &&
            covers(low_bits_set(width, c_kb.count_min_trailing_zeros()))) {
            return module->create_constant_zero(type);
        }
    } else if (op == ArithmeticOp::BINARY_SHIFT_LEFT) {
        uint64_t amount = 0u;
        if (decode_uniform_nonnegative_integer(b, amount) &&
            amount > 0u && amount < width &&
            covers(low_bits_set(width, static_cast<uint32_t>(amount)))) {
            return module->create_constant_zero(type);
        }
    } else if (op == ArithmeticOp::BINARY_SHIFT_RIGHT && !info.is_signed) {
        uint64_t amount = 0u;
        if (decode_uniform_nonnegative_integer(b, amount) &&
            amount > 0u && amount < width &&
            covers(high_bits_set(width, static_cast<uint32_t>(amount)))) {
            return module->create_constant_zero(type);
        }
    }
    return nullptr;
}

// Post-BDCE all-bits-exact constant-zero identity fold (e.g., `x + 0 -> x`
// after a dead high-bit shift operand was trivialized to 0).
[[nodiscard]] Value *try_exact_zero_operand_fold(
    Module *module, Instruction *inst, const IntTypeInfo &info) noexcept {
    if (!inst->isa<ArithmeticInst>()) { return nullptr; }
    auto *arith = static_cast<ArithmeticInst *>(inst);
    if (arith->operand_count() != 2u) { return nullptr; }
    auto *a = arith->operand(0u);
    auto *b = arith->operand(1u);
    if (a == nullptr || b == nullptr) { return nullptr; }
    auto is_zero_const = [&](const Value *v) noexcept -> bool {
        if (!v->isa<Constant>()) { return false; }
        IntTypeInfo v_info;
        if (!get_int_type_info(v->type(), v_info) ||
            v_info.width != info.width || v_info.lanes != info.lanes) {
            return false;
        }
        return compute_known_bits(v, 1u).is_zero();
    };
    auto a_zero = is_zero_const(a);
    auto b_zero = is_zero_const(b);
    if (!a_zero && !b_zero) { return nullptr; }
    auto *type = inst->type();
    switch (arith->op()) {
        case ArithmeticOp::BINARY_ADD:
        case ArithmeticOp::BINARY_BIT_OR:
        case ArithmeticOp::BINARY_BIT_XOR:
            return b_zero ? a : b;
        case ArithmeticOp::BINARY_SUB:
            return b_zero ? a : nullptr;
        case ArithmeticOp::BINARY_MUL:
        case ArithmeticOp::BINARY_BIT_AND:
            return module->create_constant_zero(type);
        default: return nullptr;
    }
}

enum class ActionKind : uint8_t {
    DEAD_ZERO,
    TRIVIALIZE,
};

struct PlannedAction {
    Instruction *inst{nullptr};
    Value *replacement{nullptr};
    ActionKind kind{ActionKind::TRIVIALIZE};
};

struct PlannedApplication {
    Instruction *inst{nullptr};
    Value *resolved{nullptr};
    ActionKind kind{ActionKind::TRIVIALIZE};
};

struct PlannedUseEdit {
    Instruction *user{nullptr};
    size_t operand_index{0u};
    const Value *expected{nullptr};
    Constant *zero{nullptr};
};

static void apply_planned_actions(
    luisa::vector<PlannedAction> &action_order,
    luisa::vector<ManagedPtr<Instruction>> &retired,
    BDCEInfo &info) noexcept {
    if (action_order.empty()) { return; }
    luisa::unordered_map<const Instruction *, PlannedAction> actions;
    actions.reserve(action_order.size());
    for (auto &action : action_order) {
        actions.emplace(action.inst, action);
    }
    auto resolve_value = [&](Value *value) noexcept -> Value * {
        for (uint32_t guard = 0u; guard < 64u; ++guard) {
            if (value == nullptr || !value->isa<Instruction>()) { return value; }
            auto iter = actions.find(static_cast<const Instruction *>(value));
            if (iter == actions.end()) { return value; }
            auto *next = iter->second.replacement;
            if (next == nullptr || next == value) { return value; }
            value = next;
        }
        return nullptr;
    };
    luisa::vector<PlannedApplication> applications;
    applications.reserve(action_order.size());
    for (auto &action : action_order) {
        auto *resolved = resolve_value(action.replacement);
        if (resolved == nullptr || resolved == action.inst) { continue; }
        if (resolved->type() != action.inst->type()) { continue; }
        applications.emplace_back(
            PlannedApplication{action.inst, resolved, action.kind});
    }
    for (auto &application : applications) {
        auto *inst = application.inst;
        if (inst == nullptr || !inst->is_linked()) { continue; }
        if (!inst->metadata_list().empty()) { continue; }
        if (!get_memory_info(inst).is_removable_if_unused()) { continue; }
        if (application.resolved == nullptr ||
            application.resolved == inst ||
            application.resolved->type() != inst->type()) {
            continue;
        }
        inst->replace_all_uses_with(application.resolved);
        auto removed = inst->remove_self();
        if (removed != nullptr) { retired.emplace_back(std::move(removed)); }
        if (application.kind == ActionKind::DEAD_ZERO) {
            ++info.dead_inst_count;
        } else {
            ++info.simplified_op_count;
        }
    }
}

static void run_bdce_on_function(
    Function *function, BDCEInfo &info) noexcept {
    if (function == nullptr) { return; }
    auto *definition = function->definition();
    if (definition == nullptr || definition->body_block() == nullptr) { return; }
    auto *module = function->parent_module();
    if (module == nullptr) { return; }

    luisa::vector<ManagedPtr<Instruction>> retired;

    // Phase 0: all-bits-exact KnownBits trivialization before backward
    // demanded-bits analysis. Because every replacement preserves all W bits,
    // KnownBits of every remaining instruction stays valid.
    {
        luisa::vector<Instruction *> initial_insts;
        definition->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst != nullptr) { initial_insts.emplace_back(inst); }
        });
        luisa::vector<PlannedAction> exact_actions;
        for (auto *inst : initial_insts) {
            if (inst == nullptr || !inst->is_linked()) { continue; }
            if (inst->is_terminator()) { continue; }
            if (!inst->metadata_list().empty()) { continue; }
            if (!get_memory_info(inst).is_removable_if_unused()) { continue; }
            IntTypeInfo type_info;
            if (!get_int_type_info(inst->type(), type_info)) { continue; }
            auto *replacement = compute_exact_known_bits_trivialization(
                module, inst, type_info);
            if (replacement != nullptr &&
                replacement->type() == inst->type() &&
                replacement != inst) {
                exact_actions.emplace_back(
                    PlannedAction{inst, replacement, ActionKind::TRIVIALIZE});
            }
        }
        apply_planned_actions(exact_actions, retired, info);
    }

    // Phase 1: backward DemandedBitsAnalysis and demanded-bit-sound BDCE.
    DemandedBitsAnalysis analysis;
    analysis.analyze(definition);

    luisa::vector<Instruction *> instructions;
    definition->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst != nullptr) { instructions.emplace_back(inst); }
    });

    luisa::unordered_set<const Instruction *> planned_insts;
    luisa::vector<PlannedAction> action_order;

    for (auto *inst : instructions) {
        if (inst == nullptr || !inst->is_linked()) { continue; }
        if (inst->is_terminator()) { continue; }
        if (!inst->metadata_list().empty()) { continue; }
        if (!get_memory_info(inst).is_removable_if_unused()) { continue; }
        IntTypeInfo type_info;
        auto is_int = get_int_type_info(inst->type(), type_info);
        if (analysis.is_instruction_dead(inst)) {
            if (!is_int) { continue; }
            auto *zero = module->create_constant_zero(inst->type());
            if (zero == nullptr) { continue; }
            action_order.emplace_back(PlannedAction{inst, zero, ActionKind::DEAD_ZERO});
            planned_insts.emplace(inst);
            continue;
        }
        if (!is_int) { continue; }
        auto mask = KnownBits::mask_for_width(type_info.width);
        auto demanded = analysis.get_demanded_bits(inst) & mask;
        if (demanded == 0u) {
            auto *zero = module->create_constant_zero(inst->type());
            if (zero == nullptr) { continue; }
            action_order.emplace_back(PlannedAction{inst, zero, ActionKind::DEAD_ZERO});
            planned_insts.emplace(inst);
            continue;
        }
        auto *replacement = compute_demanded_trivialization(
            module, inst, type_info, demanded);
        if (replacement != nullptr &&
            replacement->type() == inst->type() &&
            replacement != inst) {
            action_order.emplace_back(PlannedAction{inst, replacement, ActionKind::TRIVIALIZE});
            planned_insts.emplace(inst);
        }
    }

    // Use-level dead operand replacement on instructions that are not being
    // removed or trivialized. PHI incoming values are handled only at
    // instruction granularity.
    luisa::vector<PlannedUseEdit> use_edits;
    for (auto *user : instructions) {
        if (user == nullptr || !user->is_linked()) { continue; }
        if (user->isa<PhiInst>()) { continue; }
        if (user->is_terminator()) { continue; }
        if (!get_memory_info(user).is_removable_if_unused()) { continue; }
        if (planned_insts.contains(user)) { continue; }
        auto operand_count = user->operand_count();
        for (size_t i = 0u; i < operand_count; ++i) {
            auto *use = user->operand_use(i);
            if (use == nullptr) { continue; }
            auto *value = use->value();
            if (value == nullptr) { continue; }
            if (value->isa<Constant>() || value->isa<Undefined>()) { continue; }
            if (!value->isa<Instruction>() &&
                !value->isa<Argument>() &&
                !value->isa<SpecialRegister>()) {
                continue;
            }
            IntTypeInfo value_info;
            if (!get_int_type_info(value->type(), value_info)) { continue; }
            if (!analysis.is_use_dead(use)) { continue; }
            auto *zero = module->create_constant_zero(value->type());
            if (zero == nullptr) { continue; }
            use_edits.emplace_back(
                PlannedUseEdit{user, i, value, zero});
        }
    }

    // Apply use-level edits first; all user instructions are still linked.
    for (auto &edit : use_edits) {
        auto *user = edit.user;
        if (user == nullptr || !user->is_linked()) { continue; }
        if (edit.operand_index >= user->operand_count()) { continue; }
        if (user->operand(edit.operand_index) != edit.expected) { continue; }
        user->set_operand(edit.operand_index, edit.zero);
        ++info.simplified_use_count;
    }

    // Apply Phase 1 instruction-level rewrites.
    apply_planned_actions(action_order, retired, info);

    // Phase 2: fold exact constant-zero identities exposed by Phase 1
    // (for example `x + 0 -> x` after `(y << 8)` trivialized to 0).
    if (!use_edits.empty() || !action_order.empty()) {
        luisa::vector<Instruction *> fold_worklist;
        detail::DensePointerSet<Instruction *> fold_queued;
        auto enqueue_fold = [&](Instruction *inst) noexcept {
            if (inst == nullptr || !inst->is_linked() ||
                inst->is_terminator() || !inst->metadata_list().empty() ||
                !get_memory_info(inst).is_removable_if_unused()) {
                return;
            }
            IntTypeInfo type_info;
            if (!get_int_type_info(inst->type(), type_info)) { return; }
            if (fold_queued.emplace(inst).second) {
                fold_worklist.emplace_back(inst);
            }
        };
        for (auto *inst : instructions) { enqueue_fold(inst); }
        while (!fold_worklist.empty()) {
            auto *inst = fold_worklist.back();
            fold_worklist.pop_back();
            fold_queued.erase(inst);
            if (inst == nullptr || !inst->is_linked() ||
                inst->is_terminator() || !inst->metadata_list().empty() ||
                !get_memory_info(inst).is_removable_if_unused()) {
                continue;
            }
            IntTypeInfo type_info;
            if (!get_int_type_info(inst->type(), type_info)) { continue; }
            auto *replacement = try_exact_zero_operand_fold(module, inst, type_info);
            if (replacement == nullptr ||
                replacement->type() != inst->type() ||
                replacement == inst) {
                continue;
            }
            luisa::vector<Instruction *> former_users;
            for (auto *use : inst->use_list()) {
                auto *user = use == nullptr ? nullptr : use->user();
                if (user != nullptr && user->isa<Instruction>()) {
                    former_users.emplace_back(
                        static_cast<Instruction *>(user));
                }
            }
            inst->replace_all_uses_with(replacement);
            auto removed = inst->remove_self();
            if (removed != nullptr) { retired.emplace_back(std::move(removed)); }
            ++info.simplified_op_count;
            for (auto *user : former_users) { enqueue_fold(user); }
        }
    }

    // Phase 3: erase integer instructions that became unused as a result of
    // the rewrites above. Only integer types are considered, and annotated or
    // side-effecting instructions are preserved.
    {
        auto phase3_static_candidate =
            [](Instruction *inst) noexcept -> bool {
                if (inst == nullptr || !inst->is_linked() ||
                    !inst->metadata_list().empty() ||
                    inst->is_terminator()) {
                    return false;
                }
                IntTypeInfo type_info;
                if (!get_int_type_info(inst->type(), type_info)) { return false; }
                return get_memory_info(inst).is_removable_if_unused();
            };
        luisa::vector<Instruction *> cleanup_worklist;
        detail::DensePointerSet<Instruction *> cleanup_queued;
        auto enqueue_cleanup = [&](Instruction *inst) noexcept {
            if (!phase3_static_candidate(inst)) { return; }
            if (cleanup_queued.emplace(inst).second) {
                cleanup_worklist.emplace_back(inst);
            }
        };
        for (auto *inst : instructions) { enqueue_cleanup(inst); }
        while (!cleanup_worklist.empty()) {
            auto *inst = cleanup_worklist.back();
            cleanup_worklist.pop_back();
            cleanup_queued.erase(inst);
            if (!phase3_static_candidate(inst) ||
                !inst->use_list().empty()) {
                continue;
            }
            luisa::vector<Instruction *> operands;
            for (size_t i = 0u; i < inst->operand_count(); ++i) {
                auto *operand = inst->operand(i);
                if (operand != nullptr && operand->isa<Instruction>()) {
                    operands.emplace_back(
                        static_cast<Instruction *>(operand));
                }
            }
            auto removed = inst->remove_self();
            if (removed != nullptr) {
                retired.emplace_back(std::move(removed));
                ++info.dead_inst_count;
            }
            for (auto *operand : operands) { enqueue_cleanup(operand); }
        }
    }
}

}// namespace bdce_detail

BDCEInfo bdce_pass_run_on_function(Function *function) noexcept {
    BDCEInfo info;
    bdce_detail::run_bdce_on_function(function, info);
    return info;
}

BDCEInfo bdce_pass_run_on_module(Module *module, PassReport *report) noexcept {
    BDCEInfo info;
    if (module != nullptr) {
        for (auto function : module->function_list()) {
            bdce_detail::run_bdce_on_function(function, info);
        }
    }
    if (report != nullptr) {
        report->set("dead_inst", static_cast<uint64_t>(info.dead_inst_count));
        report->set("simplified_use", static_cast<uint64_t>(info.simplified_use_count));
        report->set("simplified_op", static_cast<uint64_t>(info.simplified_op_count));
    }
    return info;
}

}// namespace luisa::compute::xir
