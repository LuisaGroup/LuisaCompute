#include <luisa/xir/passes/slsr.h>

#include <bit>
#include <cstdint>
#include <cstring>

#include <luisa/core/stl/hash.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/pass_pipeline.h>

#include "helpers.h"
#include "natural_loop.h"

namespace luisa::compute::xir {
namespace slsr_detail {

struct IntTypeInfo {
    const Type *type{nullptr};
    uint32_t width{0u};
    bool is_signed{false};
};

[[nodiscard]] constexpr uint64_t mask_for_width(uint32_t width) noexcept {
    if (width == 0u) { return 0u; }
    if (width >= 64u) { return ~uint64_t{0u}; }
    return (uint64_t{1u} << width) - 1u;
}

[[nodiscard]] bool get_scalar_int_info(const Type *type, IntTypeInfo &info) noexcept {
    info = {};
    if (type == nullptr || !type->is_scalar()) { return false; }
    uint32_t width = 0u;
    bool is_signed = false;
    switch (type->tag()) {
        case Type::Tag::INT8:
            width = 8u;
            is_signed = true;
            break;
        case Type::Tag::UINT8:
            width = 8u;
            break;
        case Type::Tag::INT16:
            width = 16u;
            is_signed = true;
            break;
        case Type::Tag::UINT16:
            width = 16u;
            break;
        case Type::Tag::INT32:
            width = 32u;
            is_signed = true;
            break;
        case Type::Tag::UINT32:
            width = 32u;
            break;
        case Type::Tag::INT64:
            width = 64u;
            is_signed = true;
            break;
        case Type::Tag::UINT64:
            width = 64u;
            break;
        default: return false;
    }
    info.type = type;
    info.width = width;
    info.is_signed = is_signed;
    return true;
}

[[nodiscard]] bool decode_constant_bits(const Value *value,
                                        const IntTypeInfo &info,
                                        uint64_t &bits) noexcept {
    if (value == nullptr || !value->isa<Constant>() ||
        info.type == nullptr || value->type() != info.type) {
        return false;
    }
    auto *constant = static_cast<const Constant *>(value);
    auto *data = constant->data();
    if (data == nullptr) { return false; }
    uint64_t raw = 0u;
    switch (info.width) {
        case 8u: {
            uint8_t v = 0u;
            std::memcpy(&v, data, sizeof(v));
            raw = v;
            break;
        }
        case 16u: {
            uint16_t v = 0u;
            std::memcpy(&v, data, sizeof(v));
            raw = v;
            break;
        }
        case 32u: {
            uint32_t v = 0u;
            std::memcpy(&v, data, sizeof(v));
            raw = v;
            break;
        }
        case 64u: {
            uint64_t v = 0u;
            std::memcpy(&v, data, sizeof(v));
            raw = v;
            break;
        }
        default: return false;
    }
    bits = raw & mask_for_width(info.width);
    return true;
}

[[nodiscard]] bool decode_any_scalar_int_constant(const Value *value,
                                                  uint32_t &width,
                                                  uint64_t &bits) noexcept {
    if (value == nullptr || !value->isa<Constant>() ||
        value->type() == nullptr || !value->type()->is_scalar()) {
        return false;
    }
    IntTypeInfo info{};
    if (!get_scalar_int_info(value->type(), info)) { return false; }
    width = info.width;
    return decode_constant_bits(value, info, bits);
}

[[nodiscard]] Constant *create_int_constant(Module *module,
                                            const IntTypeInfo &info,
                                            uint64_t bits) noexcept {
    if (module == nullptr || info.type == nullptr) { return nullptr; }
    bits &= mask_for_width(info.width);
    switch (info.width) {
        case 8u: {
            uint8_t v = static_cast<uint8_t>(bits);
            return module->create_constant(info.type, &v);
        }
        case 16u: {
            uint16_t v = static_cast<uint16_t>(bits);
            return module->create_constant(info.type, &v);
        }
        case 32u: {
            uint32_t v = static_cast<uint32_t>(bits);
            return module->create_constant(info.type, &v);
        }
        case 64u: {
            uint64_t v = bits;
            return module->create_constant(info.type, &v);
        }
        default: return nullptr;
    }
}

[[nodiscard]] bool is_coro_boundary_tag(DerivedInstructionTag tag) noexcept {
    switch (tag) {
        case DerivedInstructionTag::CORO_SUSPEND:
        case DerivedInstructionTag::CORO_RESUME:
        case DerivedInstructionTag::CORO_TERMINATE: return true;
        default: return false;
    }
}

struct CandidateKey {
    const Type *type{nullptr};
    Value *base{nullptr};
    Value *index_base{nullptr};
    Value *stride{nullptr};

    [[nodiscard]] bool operator==(const CandidateKey &other) const noexcept {
        return type == other.type && base == other.base &&
               index_base == other.index_base && stride == other.stride;
    }
};

struct CandidateKeyHash {
    [[nodiscard]] size_t operator()(const CandidateKey &key) const noexcept {
        uint64_t h = reinterpret_cast<uint64_t>(key.type);
        h = luisa::hash_combine({h, reinterpret_cast<uint64_t>(key.base)});
        h = luisa::hash_combine({h, reinterpret_cast<uint64_t>(key.index_base)});
        h = luisa::hash_combine({h, reinterpret_cast<uint64_t>(key.stride)});
        return static_cast<size_t>(h);
    }
};

struct CandidateMatch {
    CandidateKey key;
    uint64_t offset{0u};
    bool has_mul{false};
    bool simplest{false};
    Instruction *term_inst{nullptr};
};

struct BasisEntry {
    Value *value{nullptr};
    uint64_t offset{0u};
    Instruction *owner_inst{nullptr};
    const BasicBlock *block{nullptr};
    uint32_t epoch{0u};
    bool implicit{false};
};

struct RewriteChoice {
    bool valid{false};
    int score{0x7fffffff};
    enum class Kind : uint8_t {
        COLLAPSE,
        ADD_STRIDE,
        SUB_STRIDE,
        ADD_SHIFT,
        SUB_SHIFT,
        ADD_CONST,
    };
    Kind kind{Kind::ADD_STRIDE};
    Value *basis_value{nullptr};
    uint32_t shift{0u};
    uint64_t const_bump{0u};
};

struct SLSRState {
    Module *module{nullptr};
    const DomTree *dom{nullptr};
    const luisa::unordered_map<BasicBlock *, uint32_t> *loop_depth{nullptr};
    const luisa::unordered_set<const BasicBlock *> *coro_blocks{nullptr};
    SLSROptions options{};
    SLSRInfo *info{nullptr};
    XIRBuilder builder;
    luisa::unordered_map<CandidateKey, luisa::vector<BasisEntry>, CandidateKeyHash> table;
    luisa::vector<CandidateKey> pushed_keys;
    luisa::vector<Instruction *> dead;
    uint32_t current_epoch{0u};
    uint32_t next_epoch{1u};
};

[[nodiscard]] bool is_live_value(const Value *value) noexcept {
    if (value == nullptr) { return false; }
    if (value->isa<Instruction>()) {
        return static_cast<const Instruction *>(value)->is_linked();
    }
    return true;
}

void register_basis(SLSRState &state, const CandidateKey &key,
                    uint64_t offset, Value *value, Instruction *owner_inst,
                    const BasicBlock *block, bool implicit) noexcept {
    if (value == nullptr || !is_live_value(value)) { return; }
    if (owner_inst != nullptr && !owner_inst->is_linked()) { return; }
    auto &entries = state.table[key];
    for (auto &entry : entries) {
        if (entry.epoch == state.current_epoch &&
            entry.value == value && entry.offset == offset &&
            entry.implicit == implicit) {
            return;
        }
    }
    entries.emplace_back(BasisEntry{.value = value,
                                    .offset = offset,
                                    .owner_inst = owner_inst,
                                    .block = block,
                                    .epoch = state.current_epoch,
                                    .implicit = implicit});
    state.pushed_keys.emplace_back(key);
}

[[nodiscard]] bool is_power_of_two(uint64_t value) noexcept {
    return value != 0u && (value & (value - 1u)) == 0u;
}

[[nodiscard]] bool basis_usable(const SLSRState &state, const BasisEntry &entry,
                                const Instruction *inst,
                                const BasicBlock *inst_block) noexcept {
    if (entry.epoch != state.current_epoch) { return false; }
    if (!is_live_value(entry.value)) { return false; }
    if (entry.owner_inst != nullptr && !entry.owner_inst->is_linked()) {
        return false;
    }
    if (entry.value == inst) { return false; }
    if (entry.implicit) { return true; }
    if (entry.block == inst_block) { return true; }
    if (!state.options.allow_cross_block_same_loop) { return false; }
    if (entry.block == nullptr || inst_block == nullptr) { return false; }
    if (state.coro_blocks->contains(entry.block) ||
        state.coro_blocks->contains(inst_block)) {
        return false;
    }
    if (state.dom->immediate_dominator(
            const_cast<BasicBlock *>(inst_block)) != entry.block) {
        return false;
    }
    auto depth_of = [&](const BasicBlock *bb) noexcept -> uint32_t {
        auto iter = state.loop_depth->find(const_cast<BasicBlock *>(bb));
        return iter == state.loop_depth->end() ? 0u : iter->second;
    };
    if (depth_of(entry.block) != depth_of(inst_block)) { return false; }
    return state.dom->dominates(const_cast<BasicBlock *>(entry.block),
                                const_cast<BasicBlock *>(inst_block));
}

[[nodiscard]] RewriteChoice find_best_basis_for_instruction(
    const SLSRState &state, const CandidateMatch &candidate,
    const Instruction *inst, const BasicBlock *inst_block,
    const IntTypeInfo &info, uint64_t mask) noexcept {
    RewriteChoice best{};
    auto key_iter = state.table.find(candidate.key);
    if (key_iter == state.table.end()) { return best; }
    auto &entries = key_iter->second;
    uint64_t stride_bits = 0u;
    auto stride_is_const = decode_constant_bits(candidate.key.stride, info, stride_bits);
    if (stride_is_const && stride_bits == 0u) { return best; }
    for (auto i = entries.size(); i > 0u; --i) {
        auto &entry = entries[i - 1u];
        if (!basis_usable(state, entry, inst, inst_block)) { continue; }
        auto delta = (candidate.offset - entry.offset) & mask;
        RewriteChoice choice{};
        choice.kind = RewriteChoice::Kind::ADD_STRIDE;
        if (delta == 0u) {
            if (!entry.implicit) { continue; }
            choice.kind = RewriteChoice::Kind::COLLAPSE;
            choice.score = 0;
        } else if (delta == 1u) {
            choice.kind = RewriteChoice::Kind::ADD_STRIDE;
            choice.score = 1;
        } else if (delta == mask) {
            choice.kind = RewriteChoice::Kind::SUB_STRIDE;
            choice.score = 2;
        } else {
            auto neg_delta = (uint64_t{0u} - delta) & mask;
            auto pos_pow = is_power_of_two(delta);
            auto neg_pow = is_power_of_two(neg_delta);
            if (stride_is_const) {
                if (!candidate.has_mul) { continue; }
                auto bump = (delta * stride_bits) & mask;
                if (bump == 0u) { continue; }
                choice.kind = RewriteChoice::Kind::ADD_CONST;
                choice.const_bump = bump;
                if (pos_pow) {
                    auto m = static_cast<uint32_t>(std::countr_zero(delta));
                    choice.score = m <= 16u ? 2 + static_cast<int>(m) : 40;
                } else if (neg_pow) {
                    auto m = static_cast<uint32_t>(std::countr_zero(neg_delta));
                    choice.score = m <= 16u ? 2 + static_cast<int>(m) : 40;
                } else {
                    choice.score = 40;
                }
            } else {
                if (!candidate.has_mul) { continue; }
                if (pos_pow) {
                    if (!state.options.allow_shift_rewrite) { continue; }
                    auto m = static_cast<uint32_t>(std::countr_zero(delta));
                    if (m == 0u || m > 16u || m >= info.width ||
                        delta != (uint64_t{1u} << m)) {
                        continue;
                    }
                    choice.kind = RewriteChoice::Kind::ADD_SHIFT;
                    choice.shift = m;
                    choice.score = 2 + static_cast<int>(m);
                } else if (neg_pow) {
                    if (!state.options.allow_shift_rewrite) { continue; }
                    auto m = static_cast<uint32_t>(std::countr_zero(neg_delta));
                    if (m == 0u || m > 16u || m >= info.width ||
                        neg_delta != (uint64_t{1u} << m)) {
                        continue;
                    }
                    choice.kind = RewriteChoice::Kind::SUB_SHIFT;
                    choice.shift = m;
                    choice.score = 2 + static_cast<int>(m);
                } else {
                    continue;
                }
            }
        }
        if (choice.score < best.score) {
            choice.valid = true;
            choice.basis_value = entry.value;
            best = choice;
        }
    }
    return best;
}

[[nodiscard]] bool is_linked_add_or_sub_with_constant(
    Value *value, const Type *type, bool is_add,
    Value *&base, uint64_t &constant_bits, const IntTypeInfo &info) noexcept {
    if (value == nullptr || !value->isa<ArithmeticInst>()) { return false; }
    auto *inst = static_cast<ArithmeticInst *>(value);
    if (!inst->is_linked() || inst->type() != type ||
        inst->operand_count() != 2u || !inst->metadata_list().empty()) {
        return false;
    }
    if (is_add && inst->op() != ArithmeticOp::BINARY_ADD) { return false; }
    if (!is_add && inst->op() != ArithmeticOp::BINARY_SUB) { return false; }
    auto *lhs = inst->operand(0u);
    auto *rhs = inst->operand(1u);
    if (lhs == nullptr || rhs == nullptr ||
        lhs->type() != type || rhs->type() != type) {
        return false;
    }
    uint64_t rhs_bits = 0u;
    uint64_t lhs_bits = 0u;
    auto rhs_is_const = decode_constant_bits(rhs, info, rhs_bits);
    auto lhs_is_const = decode_constant_bits(lhs, info, lhs_bits);
    if (is_add) {
        if (rhs_is_const && !lhs_is_const) {
            base = lhs;
            constant_bits = rhs_bits;
            return true;
        }
        if (lhs_is_const && !rhs_is_const) {
            base = rhs;
            constant_bits = lhs_bits;
            return true;
        }
    } else {
        if (rhs_is_const && !lhs_is_const) {
            base = lhs;
            constant_bits = rhs_bits;
            return true;
        }
    }
    return false;
}

void add_candidate(luisa::vector<CandidateMatch> &out,
                   const CandidateKey &key, uint64_t offset,
                   bool has_mul, bool simplest,
                   Instruction *term_inst = nullptr) noexcept {
    for (auto &existing : out) {
        if (existing.key == key && existing.offset == offset) {
            existing.has_mul = existing.has_mul || has_mul;
            existing.simplest = existing.simplest && simplest;
            if (existing.term_inst == nullptr) {
                existing.term_inst = term_inst;
            }
            return;
        }
    }
    out.emplace_back(CandidateMatch{.key = key,
                                    .offset = offset,
                                    .has_mul = has_mul,
                                    .simplest = simplest,
                                    .term_inst = term_inst});
}

void collect_mul_factor_candidates(
    luisa::vector<CandidateMatch> &out, Value *factor, Value *stride,
    Value *base, const IntTypeInfo &info, uint64_t mask,
    Instruction *term_inst = nullptr) noexcept {
    if (factor == nullptr || stride == nullptr) { return; }
    if (factor->type() != info.type || stride->type() != info.type) { return; }
    uint64_t stride_bits = 0u;
    if (decode_constant_bits(stride, info, stride_bits) && stride_bits == 0u) {
        return;
    }
    uint64_t factor_bits = 0u;
    if (decode_constant_bits(factor, info, factor_bits)) {
        if (factor_bits == 0u) { return; }
        uint64_t s_bits = 0u;
        if (decode_constant_bits(stride, info, s_bits)) { return; }
        add_candidate(out,
                      CandidateKey{.type = info.type,
                                   .base = base,
                                   .index_base = nullptr,
                                   .stride = stride},
                      factor_bits, true, false, term_inst);
        return;
    }
    Value *split_base = nullptr;
    uint64_t constant_bits = 0u;
    if (is_linked_add_or_sub_with_constant(factor, info.type, true,
                                           split_base, constant_bits, info)) {
        add_candidate(out,
                      CandidateKey{.type = info.type,
                                   .base = base,
                                   .index_base = split_base,
                                   .stride = stride},
                      constant_bits, true, false, term_inst);
        return;
    }
    if (is_linked_add_or_sub_with_constant(factor, info.type, false,
                                           split_base, constant_bits, info)) {
        add_candidate(out,
                      CandidateKey{.type = info.type,
                                   .base = base,
                                   .index_base = split_base,
                                   .stride = stride},
                      (uint64_t{0u} - constant_bits) & mask, true, false, term_inst);
        return;
    }
    add_candidate(out,
                  CandidateKey{.type = info.type,
                               .base = base,
                               .index_base = factor,
                               .stride = stride},
                  0u, true, base == nullptr, term_inst);
}

void collect_candidates(ArithmeticInst *inst, const IntTypeInfo &info,
                        uint64_t mask,
                        luisa::vector<CandidateMatch> &out) noexcept {
    out.clear();
    if (inst == nullptr || !inst->is_linked() || inst->operand_count() != 2u) {
        return;
    }
    auto *type = info.type;
    auto *op0 = inst->operand(0u);
    auto *op1 = inst->operand(1u);
    if (op0 == nullptr || op1 == nullptr ||
        op0->type() != type || op1->type() != type) {
        return;
    }
    switch (inst->op()) {
        case ArithmeticOp::BINARY_MUL: {
            collect_mul_factor_candidates(out, op0, op1, nullptr, info, mask);
            if (op0 != op1) {
                collect_mul_factor_candidates(out, op1, op0, nullptr, info, mask);
            }
            break;
        }
        case ArithmeticOp::BINARY_ADD: {
            for (int orientation = 0; orientation < 2; ++orientation) {
                auto *base = orientation == 0 ? op0 : op1;
                auto *term = orientation == 0 ? op1 : op0;
                if (term == nullptr) { continue; }
                if (term->isa<ArithmeticInst>()) {
                    auto *term_inst = static_cast<ArithmeticInst *>(term);
                    if (term_inst->is_linked() && term_inst->type() == type &&
                        term_inst->operand_count() == 2u &&
                        term_inst->metadata_list().empty()) {
                        auto *top0 = term_inst->operand(0u);
                        auto *top1 = term_inst->operand(1u);
                        if (top0 != nullptr && top1 != nullptr &&
                            top0->type() == type && top1->type() == type) {
                            if (term_inst->op() == ArithmeticOp::BINARY_MUL) {
                                collect_mul_factor_candidates(out, top0, top1, base, info, mask, term_inst);
                                if (top0 != top1) {
                                    collect_mul_factor_candidates(out, top1, top0, base, info, mask, term_inst);
                                }
                                continue;
                            }
                            if (term_inst->op() == ArithmeticOp::BINARY_SHIFT_LEFT) {
                                uint32_t shift_width = 0u;
                                uint64_t shift_bits = 0u;
                                uint64_t top0_bits = 0u;
                                if (decode_any_scalar_int_constant(top1, shift_width, shift_bits) &&
                                    shift_bits < info.width && shift_bits < 64u &&
                                    !decode_constant_bits(top0, info, top0_bits)) {
                                    auto offset = (uint64_t{1u} << shift_bits) & mask;
                                    add_candidate(out,
                                                  CandidateKey{.type = type,
                                                               .base = base,
                                                               .index_base = nullptr,
                                                               .stride = top0},
                                                  offset, false, false, term_inst);
                                    continue;
                                }
                            }
                        }
                    }
                }
                add_candidate(out,
                              CandidateKey{.type = type,
                                           .base = base,
                                           .index_base = nullptr,
                                           .stride = term},
                              1u, false, true);
            }
            break;
        }
        case ArithmeticOp::BINARY_SUB: {
            auto *base = op0;
            auto *term = op1;
            auto handled = false;
            if (term->isa<ArithmeticInst>()) {
                auto *term_inst = static_cast<ArithmeticInst *>(term);
                if (term_inst->is_linked() && term_inst->type() == type &&
                    term_inst->operand_count() == 2u &&
                    term_inst->metadata_list().empty()) {
                    auto *top0 = term_inst->operand(0u);
                    auto *top1 = term_inst->operand(1u);
                    if (top0 != nullptr && top1 != nullptr &&
                        top0->type() == type && top1->type() == type) {
                        if (term_inst->op() == ArithmeticOp::BINARY_MUL) {
                            for (int fidx = 0; fidx < 2; ++fidx) {
                                auto *factor = fidx == 0 ? top0 : top1;
                                auto *stride = fidx == 0 ? top1 : top0;
                                uint64_t k_bits = 0u;
                                if (!decode_constant_bits(factor, info, k_bits) ||
                                    k_bits == 0u) {
                                    continue;
                                }
                                uint64_t stride_bits = 0u;
                                if (decode_constant_bits(stride, info, stride_bits) &&
                                    stride_bits == 0u) {
                                    continue;
                                }
                                add_candidate(out,
                                              CandidateKey{.type = type,
                                                           .base = base,
                                                           .index_base = nullptr,
                                                           .stride = stride},
                                              (uint64_t{0u} - k_bits) & mask,
                                              true, false, term_inst);
                                handled = true;
                            }
                        } else if (term_inst->op() == ArithmeticOp::BINARY_SHIFT_LEFT) {
                            uint32_t shift_width = 0u;
                            uint64_t shift_bits = 0u;
                            if (decode_any_scalar_int_constant(top1, shift_width, shift_bits) &&
                                shift_bits < info.width && shift_bits < 64u) {
                                auto offset = (uint64_t{0u} - (uint64_t{1u} << shift_bits)) & mask;
                                add_candidate(out,
                                              CandidateKey{.type = type,
                                                           .base = base,
                                                           .index_base = nullptr,
                                                           .stride = top0},
                                              offset, false, false, term_inst);
                                handled = true;
                            }
                        }
                    }
                }
            }
            if (!handled) {
                add_candidate(out,
                              CandidateKey{.type = type,
                                           .base = base,
                                           .index_base = nullptr,
                                           .stride = term},
                              mask, false, true);
            }
            break;
        }
        default: break;
    }
}

void enqueue_dead_operands(Instruction *inst,
                           luisa::vector<Instruction *> &dead) noexcept {
    if (inst == nullptr) { return; }
    for (size_t i = 0u; i < inst->operand_count(); ++i) {
        if (auto *operand = inst->operand(i); operand != nullptr &&
            operand->isa<Instruction>()) {
            dead.emplace_back(static_cast<Instruction *>(operand));
        }
    }
}

void cleanup_dead_arithmetic(luisa::vector<Instruction *> &worklist) noexcept {
    while (!worklist.empty()) {
        auto *inst = worklist.back();
        worklist.pop_back();
        if (inst == nullptr || !inst->is_linked() ||
            !inst->isa<ArithmeticInst>() || !inst->metadata_list().empty() ||
            !inst->use_list().empty() ||
            !get_memory_info(inst).is_removable_if_unused()) {
            continue;
        }
        luisa::vector<Value *> operands;
        operands.reserve(inst->operand_count());
        for (size_t i = 0u; i < inst->operand_count(); ++i) {
            if (auto *operand = inst->operand(i); operand != nullptr) {
                operands.emplace_back(operand);
            }
        }
        static_cast<void>(inst->remove_self());
        for (auto *operand : operands) {
            if (operand != nullptr && operand->isa<Instruction>()) {
                worklist.emplace_back(static_cast<Instruction *>(operand));
            }
        }
    }
}

[[nodiscard]] bool same_binary(ArithmeticInst *inst, ArithmeticOp op,
                               Value *lhs, Value *rhs) noexcept {
    if (inst->op() != op || inst->operand_count() != 2u) { return false; }
    auto *o0 = inst->operand(0u);
    auto *o1 = inst->operand(1u);
    if (op == ArithmeticOp::BINARY_ADD || op == ArithmeticOp::BINARY_MUL) {
        return (o0 == lhs && o1 == rhs) || (o0 == rhs && o1 == lhs);
    }
    return o0 == lhs && o1 == rhs;
}

[[nodiscard]] bool matches_shift_operand(Value *value, Value *stride,
                                         uint32_t shift) noexcept {
    if (value == nullptr || !value->isa<ArithmeticInst>()) { return false; }
    auto *inst = static_cast<ArithmeticInst *>(value);
    if (!inst->is_linked() || inst->op() != ArithmeticOp::BINARY_SHIFT_LEFT ||
        inst->operand_count() != 2u || !inst->metadata_list().empty()) {
        return false;
    }
    if (inst->operand(0u) != stride) { return false; }
    uint32_t width = 0u;
    uint64_t bits = 0u;
    return decode_any_scalar_int_constant(inst->operand(1u), width, bits) &&
           bits == shift;
}

[[nodiscard]] bool already_matches_shift(ArithmeticInst *inst,
                                         ArithmeticOp op, Value *basis,
                                         Value *stride, uint32_t shift) noexcept {
    if (inst->op() != op || inst->operand_count() != 2u) { return false; }
    auto *o0 = inst->operand(0u);
    auto *o1 = inst->operand(1u);
    if (o0 == basis && matches_shift_operand(o1, stride, shift)) {
        return true;
    }
    return op == ArithmeticOp::BINARY_ADD &&
           o1 == basis && matches_shift_operand(o0, stride, shift);
}

[[nodiscard]] bool apply_rewrite(SLSRState &state, ArithmeticInst *inst,
                                 const CandidateMatch &candidate,
                                 const RewriteChoice &choice,
                                 const IntTypeInfo &info,
                                 uint64_t mask) noexcept {
    if (inst == nullptr || !inst->is_linked() || choice.basis_value == nullptr ||
        !is_live_value(choice.basis_value)) {
        return false;
    }
    auto *type = info.type;
    auto *stride = candidate.key.stride;
    switch (choice.kind) {
        case RewriteChoice::Kind::COLLAPSE: {
            if (!inst->metadata_list().empty()) { return false; }
            if (choice.basis_value == inst) { return false; }
            enqueue_dead_operands(inst, state.dead);
            inst->replace_all_uses_with(choice.basis_value);
            static_cast<void>(inst->remove_self());
            return true;
        }
        case RewriteChoice::Kind::ADD_STRIDE:
        case RewriteChoice::Kind::SUB_STRIDE: {
            auto desired_op = choice.kind == RewriteChoice::Kind::ADD_STRIDE ?
                                  ArithmeticOp::BINARY_ADD :
                                  ArithmeticOp::BINARY_SUB;
            if (choice.basis_value == inst || stride == inst) { return false; }
            if (same_binary(inst, desired_op, choice.basis_value, stride)) {
                return false;
            }
            enqueue_dead_operands(inst, state.dead);
            inst->set_op(desired_op);
            inst->set_operand(0u, choice.basis_value);
            inst->set_operand(1u, stride);
            return true;
        }
        case RewriteChoice::Kind::ADD_SHIFT:
        case RewriteChoice::Kind::SUB_SHIFT: {
            auto desired_op = choice.kind == RewriteChoice::Kind::ADD_SHIFT ?
                                  ArithmeticOp::BINARY_ADD :
                                  ArithmeticOp::BINARY_SUB;
            if (state.module == nullptr || stride == nullptr) { return false; }
            if (choice.basis_value == inst || stride == inst) { return false; }
            if (already_matches_shift(inst, desired_op, choice.basis_value,
                                      stride, choice.shift)) {
                return false;
            }
            auto anchor = inst->prev();
            if (anchor == nullptr) { return false; }
            state.builder.set_insertion_point(anchor);
            auto *amount = create_int_constant(state.module, info, choice.shift);
            if (amount == nullptr) { return false; }
            auto *shifted = state.builder.call(
                type, ArithmeticOp::BINARY_SHIFT_LEFT, {stride, amount});
            if (shifted == nullptr) { return false; }
            enqueue_dead_operands(inst, state.dead);
            inst->set_op(desired_op);
            inst->set_operand(0u, choice.basis_value);
            inst->set_operand(1u, shifted);
            return true;
        }
        case RewriteChoice::Kind::ADD_CONST: {
            if (state.module == nullptr) { return false; }
            if (choice.basis_value == inst) { return false; }
            auto *bump = create_int_constant(state.module, info, choice.const_bump);
            if (bump == nullptr) { return false; }
            if (same_binary(inst, ArithmeticOp::BINARY_ADD,
                            choice.basis_value, bump)) {
                return false;
            }
            enqueue_dead_operands(inst, state.dead);
            inst->set_op(ArithmeticOp::BINARY_ADD);
            inst->set_operand(0u, choice.basis_value);
            inst->set_operand(1u, bump);
            return true;
        }
    }
    (void)mask;
    return false;
}

void process_instruction(Instruction *inst, const BasicBlock *block,
                         SLSRState &state) noexcept {
    if (inst == nullptr || !inst->is_linked() ||
        !inst->isa<ArithmeticInst>()) {
        return;
    }
    auto *arith = static_cast<ArithmeticInst *>(inst);
    auto op = arith->op();
    if (op != ArithmeticOp::BINARY_ADD &&
        op != ArithmeticOp::BINARY_SUB &&
        op != ArithmeticOp::BINARY_MUL) {
        return;
    }
    IntTypeInfo info{};
    if (!get_scalar_int_info(arith->type(), info)) { return; }
    if (arith->operand_count() != 2u) { return; }
    auto *op0 = arith->operand(0u);
    auto *op1 = arith->operand(1u);
    if (op0 == nullptr || op1 == nullptr ||
        op0->type() != info.type || op1->type() != info.type) {
        return;
    }
    auto mask = mask_for_width(info.width);

    luisa::vector<CandidateMatch> candidates;
    collect_candidates(arith, info, mask, candidates);
    if (candidates.empty()) { return; }

    // Register implicit bases before searching: `1 * S == S` for pure
    // multiply candidates and `Base + 0 * S == Base` for additive ones.
    for (auto &candidate : candidates) {
        if (candidate.key.index_base == nullptr) {
            if (candidate.key.base == nullptr) {
                register_basis(state, candidate.key, 1u & mask,
                               candidate.key.stride, nullptr, block, true);
            } else {
                register_basis(state, candidate.key, 0u,
                               candidate.key.base, nullptr, block, true);
            }
        }
    }

    RewriteChoice best{};
    const CandidateMatch *best_candidate = nullptr;
    for (auto &candidate : candidates) {
        if (candidate.simplest) { continue; }
        auto choice = find_best_basis_for_instruction(
            state, candidate, arith, block, info, mask);
        if (!choice.valid) { continue; }
        if (state.options.require_single_use_term &&
            op != ArithmeticOp::BINARY_MUL &&
            choice.kind != RewriteChoice::Kind::COLLAPSE) {
            auto *term_inst = candidate.term_inst;
            if (term_inst == nullptr ||
                count_non_assume_uses(term_inst) != 1u) {
                continue;
            }
        }
        if (!best.valid || choice.score < best.score) {
            best = choice;
            best_candidate = &candidate;
        }
    }

    auto collapsed = false;
    if (best.valid && best_candidate != nullptr) {
        if (apply_rewrite(state, arith, *best_candidate, best, info, mask)) {
            ++state.info->reduced_inst_count;
            collapsed = best.kind == RewriteChoice::Kind::COLLAPSE;
        }
    }
    if (collapsed || !arith->is_linked()) { return; }

    // Register the (possibly rewritten) instruction as an explicit basis for
    // all candidate interpretations it satisfies so later instructions chain.
    for (auto &candidate : candidates) {
        register_basis(state, candidate.key, candidate.offset,
                       arith, arith, block, false);
    }
}

void process_block(const DomTreeNode *node, SLSRState &state) noexcept {
    if (node == nullptr || node->block() == nullptr) { return; }
    auto *block = node->block();
    auto saved_epoch = state.current_epoch;
    auto pushed_start = state.pushed_keys.size();
    luisa::vector<Instruction *> instructions;
    for (auto *inst : block->instructions()) {
        instructions.emplace_back(inst);
    }
    for (auto *inst : instructions) {
        if (inst == nullptr || !inst->is_linked()) { continue; }
        if (is_coro_boundary_tag(inst->derived_instruction_tag())) {
            state.current_epoch = state.next_epoch++;
            continue;
        }
        process_instruction(inst, block, state);
    }
    for (auto *child : node->children()) {
        process_block(child, state);
    }
    while (state.pushed_keys.size() > pushed_start) {
        auto key = state.pushed_keys.back();
        state.pushed_keys.pop_back();
        auto iter = state.table.find(key);
        if (iter != state.table.end()) {
            auto &entries = iter->second;
            if (!entries.empty()) { entries.pop_back(); }
            if (entries.empty()) { state.table.erase(iter); }
        }
    }
    state.current_epoch = saved_epoch;
}

void slsr_on_function(Function *function, SLSROptions options,
                      SLSRInfo &info) noexcept {
    if (function == nullptr || !function->is_definition()) { return; }
    auto *definition = function->definition();
    if (definition == nullptr || definition->body_block() == nullptr) { return; }
    if (contains_structured_control_flow(definition)) { return; }
    auto *module = definition->parent_module();
    if (module == nullptr) { return; }
    auto dom = compute_dom_tree(function);
    if (dom.root() == nullptr) { return; }

    luisa::unordered_map<BasicBlock *, uint32_t> loop_depth;
    auto loops = discover_natural_loops(definition, dom);
    for (auto &loop : loops) {
        if (loop.header != nullptr) {
            loop_depth[loop.header] += 1u;
        }
        for (auto *block : loop.body_blocks) {
            loop_depth[block] += 1u;
        }
    }

    luisa::unordered_set<const BasicBlock *> coro_blocks;
    for (auto *block : definition->basic_blocks()) {
        for (auto *inst : block->instructions()) {
            if (is_coro_boundary_tag(inst->derived_instruction_tag())) {
                coro_blocks.insert(block);
                break;
            }
        }
    }

    SLSRState state{};
    state.module = module;
    state.dom = &dom;
    state.loop_depth = &loop_depth;
    state.coro_blocks = &coro_blocks;
    state.options = options;
    state.info = &info;
    process_block(dom.root(), state);
    cleanup_dead_arithmetic(state.dead);
}

}// namespace slsr_detail

SLSRInfo slsr_pass_run_on_function(Function *function, SLSROptions options) noexcept {
    SLSRInfo info;
    slsr_detail::slsr_on_function(function, options, info);
    return info;
}

SLSRInfo slsr_pass_run_on_module(Module *module, PassReport *report) noexcept {
    return slsr_pass_run_on_module(module, SLSROptions{}, report);
}

SLSRInfo slsr_pass_run_on_module(Module *module, SLSROptions options,
                                 PassReport *report) noexcept {
    SLSRInfo total;
    if (module != nullptr) {
        for (auto *function : module->function_list()) {
            auto info = slsr_pass_run_on_function(function, options);
            total.reduced_inst_count += info.reduced_inst_count;
        }
    }
    if (report != nullptr) {
        report->set("slsr_reduced_inst", total.reduced_inst_count);
    }
    return total;
}

}// namespace luisa::compute::xir
