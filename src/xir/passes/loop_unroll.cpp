#include <luisa/xir/passes/loop_unroll.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/scalar_evolution.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/uniformity_analysis.h>

#include <algorithm>
#include <cstdint>
#include <utility>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/core/logging.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/module.h>
#include <luisa/xir/special_register.h>
#include <luisa/xir/undefined.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/clock.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/outline.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/ray_query.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/switch.h>
#include <luisa/xir/instructions/thread_group.h>

#include "helpers.h"
#include "natural_loop.h"

namespace luisa::compute::xir {

namespace loop_unroll_detail {

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

[[nodiscard]] bool contains_coro_control_flow(FunctionDefinition *def) noexcept {
    for (auto *block : def->basic_blocks()) {
        if (block == nullptr) { continue; }
        for (auto *inst : block->instructions()) {
            switch (inst->derived_instruction_tag()) {
                case DerivedInstructionTag::CORO_SUSPEND:
                case DerivedInstructionTag::CORO_RESUME:
                case DerivedInstructionTag::CORO_TERMINATE: return true;
                default: break;
            }
        }
    }
    return false;
}

[[nodiscard]] bool is_implicit_lod_sample_op(ResourceQueryOp op) noexcept {
    switch (op) {
        case ResourceQueryOp::TEXTURE2D_SAMPLE:
        case ResourceQueryOp::TEXTURE3D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER:
            return true;
        default: return false;
    }
}

[[nodiscard]] bool is_forbidden_instruction_tag(DerivedInstructionTag tag) noexcept {
    switch (tag) {
        case DerivedInstructionTag::CALL:
        case DerivedInstructionTag::SWITCH:
        case DerivedInstructionTag::INDEXED_BRANCH:
        case DerivedInstructionTag::AUTODIFF_SCOPE:
        case DerivedInstructionTag::AUTODIFF_INTRINSIC:
        case DerivedInstructionTag::OUTLINE:
        case DerivedInstructionTag::RAY_QUERY_LOOP:
        case DerivedInstructionTag::RAY_QUERY_DISPATCH:
        case DerivedInstructionTag::RAY_QUERY_PIPELINE:
        case DerivedInstructionTag::RAY_QUERY_OBJECT_READ:
        case DerivedInstructionTag::RAY_QUERY_OBJECT_WRITE:
        case DerivedInstructionTag::ALLOCA:
        case DerivedInstructionTag::CORO_SUSPEND:
        case DerivedInstructionTag::CORO_RESUME:
        case DerivedInstructionTag::CORO_TERMINATE: return true;
        default: return false;
    }
}

[[nodiscard]] bool is_expensive_arithmetic_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_DIV:
        case ArithmeticOp::BINARY_MOD:
        case ArithmeticOp::SIN:
        case ArithmeticOp::COS:
        case ArithmeticOp::TAN:
        case ArithmeticOp::ASIN:
        case ArithmeticOp::ACOS:
        case ArithmeticOp::ATAN:
        case ArithmeticOp::ATAN2:
        case ArithmeticOp::SINH:
        case ArithmeticOp::COSH:
        case ArithmeticOp::TANH:
        case ArithmeticOp::ASINH:
        case ArithmeticOp::ACOSH:
        case ArithmeticOp::ATANH:
        case ArithmeticOp::EXP:
        case ArithmeticOp::EXP2:
        case ArithmeticOp::EXP10:
        case ArithmeticOp::LOG:
        case ArithmeticOp::LOG2:
        case ArithmeticOp::LOG10:
        case ArithmeticOp::POW:
        case ArithmeticOp::POW_INT:
        case ArithmeticOp::SQRT:
        case ArithmeticOp::RSQRT:
        case ArithmeticOp::ERF:
        case ArithmeticOp::ERFC:
        case ArithmeticOp::EXPM1:
        case ArithmeticOp::SIN_2PI:
        case ArithmeticOp::COS_2PI:
        case ArithmeticOp::SINCOS_2PI:
        case ArithmeticOp::LDEXP: return true;
        default: return false;
    }
}

[[nodiscard]] uint32_t register_slot_count(const Type *type) noexcept {
    if (type == nullptr) { return 1u; }
    if (type->is_resource() || type->is_custom() ||
        type->is_cooperative_vector_ref() ||
        type->is_cooperative_matrix_ref()) {
        return 1u;
    }
    if (type->is_bool()) { return 1u; }
    auto bytes = type->size();
    if (bytes == 0u) { return 1u; }
    return static_cast<uint32_t>((bytes + 3u) / 4u);
}

[[nodiscard]] Constant *make_integer_constant(Module *module, const Type *type,
                                              uint64_t bits) noexcept {
    if (module == nullptr || type == nullptr) { return nullptr; }
    switch (type->tag()) {
        case Type::Tag::INT8: {
            auto v = static_cast<int8_t>(bits);
            return module->create_constant(type, &v);
        }
        case Type::Tag::UINT8: {
            auto v = static_cast<uint8_t>(bits);
            return module->create_constant(type, &v);
        }
        case Type::Tag::INT16: {
            auto v = static_cast<int16_t>(bits);
            return module->create_constant(type, &v);
        }
        case Type::Tag::UINT16: {
            auto v = static_cast<uint16_t>(bits);
            return module->create_constant(type, &v);
        }
        case Type::Tag::INT32: {
            auto v = static_cast<int32_t>(bits);
            return module->create_constant(type, &v);
        }
        case Type::Tag::UINT32: {
            auto v = static_cast<uint32_t>(bits);
            return module->create_constant(type, &v);
        }
        case Type::Tag::INT64: {
            auto v = static_cast<int64_t>(bits);
            return module->create_constant(type, &v);
        }
        case Type::Tag::UINT64: {
            auto v = bits;
            return module->create_constant(type, &v);
        }
        default: return nullptr;
    }
}

[[nodiscard]] bool decode_constant_bits(const Value *value, uint64_t &bits) noexcept {
    if (value == nullptr || !value->isa<Constant>()) { return false; }
    auto *constant = static_cast<const Constant *>(value);
    auto *type = constant->type();
    if (type == nullptr) { return false; }
    if (type->is_int8()) {
        bits = static_cast<uint8_t>(constant->as<int8_t>());
    } else if (type->is_uint8()) {
        bits = constant->as<uint8_t>();
    } else if (type->is_int16()) {
        bits = static_cast<uint16_t>(constant->as<int16_t>());
    } else if (type->is_uint16()) {
        bits = constant->as<uint16_t>();
    } else if (type->is_int32()) {
        bits = static_cast<uint32_t>(constant->as<int32_t>());
    } else if (type->is_uint32()) {
        bits = constant->as<uint32_t>();
    } else if (type->is_int64()) {
        bits = static_cast<uint64_t>(constant->as<int64_t>());
    } else if (type->is_uint64()) {
        bits = constant->as<uint64_t>();
    } else {
        return false;
    }
    return true;
}

template<typename T>
void clone_metadata(const T &source, T &destination) noexcept {
    for (auto *metadata : source.metadata_list()) {
        destination.metadata_list().push_front(metadata->clone());
    }
}

// ---------------------------------------------------------------------------
// Loop plan
// ---------------------------------------------------------------------------

enum class LoopShapeKind {
    INVALID,
    HEADER_TESTED,// header cond_br -> body | exit, latch br -> header
    LATCH_TESTED, // latch cond_br -> header | exit, header internal branch
    SINGLE_BLOCK_HEADER_TESTED, // header == latch, cond_br -> header | exit
};

struct HeaderPhiInfo {
    PhiInst *phi{nullptr};
    Value *pre_value{nullptr};
    Value *latch_value{nullptr};
};

struct ConstantInductionInfo {
    bool valid{false};
    uint64_t start_bits{0u};
    uint64_t stride_bits{0u};
    uint32_t width{0u};
    Instruction *latch_inst{nullptr};
};

struct LoopPlan {
    NaturalLoop loop;
    BasicBlock *preheader{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *latch{nullptr};
    BasicBlock *exit_block{nullptr};
    BasicBlock *exit_source{nullptr};
    BasicBlock *body_entry{nullptr};
    LoopShapeKind kind{LoopShapeKind::INVALID};
    luisa::vector<BasicBlock *> ordered_blocks;
    luisa::vector<HeaderPhiInfo> header_phis;
    luisa::vector<ConstantInductionInfo> constant_inductions;
    size_t body_inst_count{0u};
    uint32_t live_in_32b_regs{0u};
    bool has_convergent_ops{false};
    // True when an in-loop GEP roots at a LOCAL alloca and its dynamic index
    // transitively depends on a constant induction PHI. Fully unrolling such a
    // loop turns dynamic local-array indexing into constant indexing, letting
    // SROA + mem2reg scalarize the array completely.
    bool has_iv_indexed_local_alloca{false};
    // True when the loop contains a memory/resource operation, a convergent
    // operation, or an expensive arithmetic op (div/mod/SFU/transcendental).
    bool has_mem_or_heavy_ops{false};
    // True when the matched SCEV induction stride is the unit constant (or
    // unknown). Partial unrolling multiplies the stride by the unroll factor,
    // so refusing non-unit strides keeps partial unrolling a one-shot
    // transform across repeated pipeline runs.
    bool induction_stride_is_unit{true};
    SCEVTripCount trip;
};

[[nodiscard]] luisa::vector<BasicBlock *> ordered_loop_blocks(
    const NaturalLoop &loop) noexcept {
    luisa::vector<BasicBlock *> post;
    luisa::unordered_set<BasicBlock *> visited;
    auto visit = [&](auto &&self, BasicBlock *block) noexcept -> void {
        if (block == nullptr || !loop.contains(block)) { return; }
        if (!visited.emplace(block).second) { return; }
        block->traverse_successors(false, [&](BasicBlock *successor) noexcept {
            if (successor != nullptr && loop.contains(successor)) {
                self(self, successor);
            }
        });
        post.emplace_back(block);
    };
    visit(visit, loop.header);
    std::reverse(post.begin(), post.end());
    return post;
}

[[nodiscard]] uint64_t width_mask_for_bits(uint32_t width) noexcept {
    return width >= 64u ? ~uint64_t{0u} : ((uint64_t{1u} << width) - 1u);
}

[[nodiscard]] bool analyze_constant_induction(
    const HeaderPhiInfo &hpi, ConstantInductionInfo &out) noexcept {
    out = {};
    auto *phi = hpi.phi;
    if (phi == nullptr || phi->type() == nullptr) { return false; }
    auto *type = phi->type();
    if (!(type->is_int() || type->is_uint())) { return false; }
    auto width = static_cast<uint32_t>(type->size() * 8u);
    if (width == 0u || width > 64u) { return false; }
    auto mask = width_mask_for_bits(width);
    uint64_t start_bits = 0u;
    if (!decode_constant_bits(hpi.pre_value, start_bits)) { return false; }
    auto *latch = hpi.latch_value;
    if (latch == nullptr || !latch->isa<Instruction>()) { return false; }
    auto *latch_inst = static_cast<Instruction *>(latch);
    if (!latch_inst->isa<ArithmeticInst>()) { return false; }
    auto *arith = static_cast<ArithmeticInst *>(latch_inst);
    if (arith->operand_count() != 2u || arith->type() != type) {
        return false;
    }
    Value *stride_value = nullptr;
    auto negate = false;
    if (arith->op() == ArithmeticOp::BINARY_ADD) {
        if (arith->operand(0u) == phi) {
            stride_value = arith->operand(1u);
        } else if (arith->operand(1u) == phi) {
            stride_value = arith->operand(0u);
        } else {
            return false;
        }
    } else if (arith->op() == ArithmeticOp::BINARY_SUB &&
               arith->operand(0u) == phi) {
        stride_value = arith->operand(1u);
        negate = true;
    } else {
        return false;
    }
    uint64_t stride_bits = 0u;
    if (!decode_constant_bits(stride_value, stride_bits) ||
        stride_value->type() != type) {
        return false;
    }
    if (negate) { stride_bits = (uint64_t{0u} - stride_bits) & mask; }
    out.valid = true;
    out.start_bits = start_bits & mask;
    out.stride_bits = stride_bits & mask;
    out.width = width;
    out.latch_inst = latch_inst;
    return true;
}

[[nodiscard]] uint64_t constant_induction_bits(
    const ConstantInductionInfo &info, uint64_t iteration) noexcept {
    auto mask = width_mask_for_bits(info.width);
    return (info.start_bits + iteration * info.stride_bits) & mask;
}

[[nodiscard]] Value *make_constant_induction_value(
    Module *module, const LoopPlan &plan, size_t phi_index,
    uint64_t iteration) noexcept {
    if (module == nullptr || phi_index >= plan.constant_inductions.size() ||
        !plan.constant_inductions[phi_index].valid) {
        return nullptr;
    }
    auto bits = constant_induction_bits(
        plan.constant_inductions[phi_index], iteration);
    return make_integer_constant(
        module, plan.header_phis[phi_index].phi->type(), bits);
}

void build_constant_overrides(
    Module *module, const LoopPlan &plan, uint64_t iteration,
    luisa::vector<Value *> &phi_overrides,
    luisa::unordered_map<const Instruction *, Value *> &inst_overrides) noexcept {
    phi_overrides.assign(plan.header_phis.size(), nullptr);
    inst_overrides.clear();
    for (size_t i = 0u; i < plan.header_phis.size(); ++i) {
        auto &info = plan.constant_inductions[i];
        if (!info.valid) { continue; }
        auto *phi_constant = make_constant_induction_value(
            module, plan, i, iteration);
        if (phi_constant == nullptr) { continue; }
        phi_overrides[i] = phi_constant;
        if (info.latch_inst != nullptr) {
            auto *next_constant = make_constant_induction_value(
                module, plan, i, iteration + 1u);
            if (next_constant != nullptr &&
                !inst_overrides.contains(info.latch_inst)) {
                inst_overrides.emplace(info.latch_inst, next_constant);
            }
        }
    }
}

[[nodiscard]] bool parse_loop_shape(const NaturalLoop &loop,
                                    BasicBlock *exit_block,
                                    BasicBlock *exit_source,
                                    LoopPlan &plan) noexcept {
    auto *header = loop.header;
    auto *latch = loop.latches.front();
    if (header == nullptr || latch == nullptr || exit_block == nullptr ||
        exit_source == nullptr) {
        return false;
    }
    if (!loop.contains(latch) || loop.contains(exit_block)) { return false; }
    auto *header_term = header->is_terminated() ? header->terminator() : nullptr;
    auto *latch_term = latch->is_terminated() ? latch->terminator() : nullptr;
    if (header_term == nullptr || latch_term == nullptr) { return false; }

    if (header == latch) {
        // Single-block loop: one conditional branch back to itself or out.
        if (!header_term->isa<ConditionalBranchInst>() ||
            exit_source != header) {
            return false;
        }
        auto *branch = static_cast<ConditionalBranchInst *>(header_term);
        auto *true_target = branch->true_block();
        auto *false_target = branch->false_block();
        auto self_on_true = true_target == header;
        auto self_on_false = false_target == header;
        if (self_on_true == self_on_false) { return false; }
        auto *other = self_on_true ? false_target : true_target;
        if (other != exit_block) { return false; }
        plan.kind = LoopShapeKind::SINGLE_BLOCK_HEADER_TESTED;
        return true;
    }

    if (exit_source == header) {
        // Header-tested two-or-more block loop.
        if (!latch_term->isa<BranchInst>() ||
            static_cast<BranchInst *>(latch_term)->target_block() != header) {
            return false;
        }
        if (!header_term->isa<ConditionalBranchInst>()) { return false; }
        auto *branch = static_cast<ConditionalBranchInst *>(header_term);
        auto *true_target = branch->true_block();
        auto *false_target = branch->false_block();
        auto true_is_exit = true_target == exit_block;
        auto false_is_exit = false_target == exit_block;
        if (true_is_exit == false_is_exit) { return false; }
        auto *body_target = true_is_exit ? false_target : true_target;
        if (body_target == nullptr || body_target == exit_block ||
            body_target == header || !loop.contains(body_target)) {
            return false;
        }
        plan.kind = LoopShapeKind::HEADER_TESTED;
        plan.body_entry = body_target;
        return true;
    }

    if (exit_source == latch) {
        // Rotated (latch-tested) loop.
        if (!latch_term->isa<ConditionalBranchInst>()) { return false; }
        auto *latch_branch = static_cast<ConditionalBranchInst *>(latch_term);
        auto *true_target = latch_branch->true_block();
        auto *false_target = latch_branch->false_block();
        auto true_is_header = true_target == header;
        auto false_is_header = false_target == header;
        if (true_is_header == false_is_header) { return false; }
        auto *other = true_is_header ? false_target : true_target;
        if (other != exit_block) { return false; }
        // The header must not directly exit from another edge.
        if (header_term->isa<BranchInst>()) {
            auto *target = static_cast<BranchInst *>(header_term)->target_block();
            if (target == nullptr || !loop.contains(target)) { return false; }
        } else if (header_term->isa<ConditionalBranchInst>()) {
            auto *branch = static_cast<ConditionalBranchInst *>(header_term);
            if (branch->true_block() == nullptr ||
                branch->false_block() == nullptr ||
                !loop.contains(branch->true_block()) ||
                !loop.contains(branch->false_block())) {
                return false;
            }
        } else {
            return false;
        }
        plan.kind = LoopShapeKind::LATCH_TESTED;
        return true;
    }
    return false;
}

[[nodiscard]] bool operand_depends_on_constant_induction(
    const Value *start, const LoopPlan &plan,
    const NaturalLoop &loop) noexcept {
    if (start == nullptr || start->isa<Constant>()) { return false; }
    luisa::vector<std::pair<const Value *, uint32_t>> queue;
    luisa::unordered_set<const Value *> visited;
    queue.emplace_back(start, 1u);
    for (size_t head = 0u; head < queue.size(); ++head) {
        auto [value, depth] = queue[head];
        if (value == nullptr || depth > 6u) { continue; }
        if (!visited.emplace(value).second) { continue; }
        for (size_t i = 0u; i < plan.header_phis.size(); ++i) {
            if (plan.constant_inductions[i].valid &&
                value == plan.header_phis[i].phi) {
                return true;
            }
        }
        if (!value->isa<Instruction>()) { continue; }
        auto *inst = const_cast<Instruction *>(
            static_cast<const Instruction *>(value));
        auto *block = inst->parent_block();
        if (block == nullptr || !loop.contains(block)) { continue; }
        for (size_t i = 0u; i < inst->operand_count(); ++i) {
            auto *operand = inst->operand(i);
            if (operand != nullptr && !operand->isa<Constant>()) {
                queue.emplace_back(operand, depth + 1u);
            }
        }
    }
    return false;
}

[[nodiscard]] bool build_loop_plan(FunctionDefinition *def, const NaturalLoop &loop,
                                   const DomTree &dom, SCEVAnalysis &scev,
                                   LoopPlan &plan) noexcept {
    static_cast<void>(dom);
    if (def == nullptr || loop.header == nullptr ||
        loop.preheader == nullptr || loop.latches.size() != 1u ||
        loop.exit_blocks.size() != 1u || loop.exit_edges.size() != 1u) {
        return false;
    }
    auto *header = loop.header;
    auto *latch = loop.latches.front();
    auto *preheader = loop.preheader;
    auto *exit_block = loop.exit_blocks.front();
    auto *exit_source = loop.exit_edges.front().first;
    if (exit_block == nullptr || exit_source == nullptr ||
        loop.exit_edges.front().second != exit_block ||
        preheader == nullptr || preheader->parent_function() != def ||
        exit_block->parent_function() != def) {
        return false;
    }
    if (header == def->body_block()) { return false; }
    if (!preheader->is_terminated()) { return false; }
    auto *preheader_term = preheader->terminator();
    if (preheader_term == nullptr || !preheader_term->isa<BranchInst>() ||
        static_cast<BranchInst *>(preheader_term)->target_block() != header) {
        return false;
    }
    if (!latch->is_terminated() || !header->is_terminated()) { return false; }

    LoopPlan candidate;
    candidate.loop = loop;
    candidate.preheader = preheader;
    candidate.header = header;
    candidate.latch = latch;
    candidate.exit_block = exit_block;
    candidate.exit_source = exit_source;
    if (!parse_loop_shape(loop, exit_block, exit_source, candidate)) {
        return false;
    }

    // Header predecessors must be exactly the dedicated preheader and the
    // single latch (or the header itself for single-block loops).
    luisa::unordered_set<BasicBlock *> header_preds;
    header->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
        if (pred != nullptr) { header_preds.emplace(pred); }
    });
    if (header_preds.size() != 2u || !header_preds.contains(preheader) ||
        !header_preds.contains(latch)) {
        return false;
    }

    // Only the header may have outside-loop predecessors, and only from the
    // preheader.
    auto check_body_preds = [&](BasicBlock *block) noexcept {
        auto ok = true;
        block->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
            if (pred != nullptr && !loop.contains(pred)) { ok = false; }
        });
        return ok;
    };
    for (auto *block : loop.body_blocks) {
        if (block == nullptr || !check_body_preds(block)) { return false; }
    }

    // Validate all terminators and outgoing edges inside the loop.
    auto blocks_for_check = luisa::vector<BasicBlock *>{};
    blocks_for_check.emplace_back(header);
    for (auto *block : loop.body_blocks) { blocks_for_check.emplace_back(block); }
    for (auto *block : blocks_for_check) {
        if (block == nullptr || !block->is_terminated()) { return false; }
        auto *term = block->terminator();
        if (!term->isa<BranchInst>() && !term->isa<ConditionalBranchInst>()) {
            return false;
        }
        if (term->isa<ConditionalBranchInst>()) {
            auto *branch = static_cast<ConditionalBranchInst *>(term);
            if (branch->condition() == nullptr ||
                branch->true_block() == nullptr ||
                branch->false_block() == nullptr) {
                return false;
            }
        }
        auto edges_ok = true;
        block->traverse_successors(false, [&](BasicBlock *successor) noexcept {
            if (successor == nullptr) {
                edges_ok = false;
                return;
            }
            if (loop.contains(successor)) { return; }
            if (block == exit_source && successor == exit_block) { return; }
            edges_ok = false;
        });
        if (!edges_ok) { return false; }
        // A non-exit-source block must not target the exit block, and the
        // exit source must have an edge to the exit block.
        if (block != exit_source) {
            block->traverse_successors(false, [&](BasicBlock *successor) noexcept {
                if (successor == exit_block) { edges_ok = false; }
            });
            if (!edges_ok) { return false; }
        }
    }
    // Verify the exit source really has an edge to the exit block.
    auto exit_edge_found = false;
    exit_source->traverse_successors(false, [&](BasicBlock *successor) noexcept {
        if (successor == exit_block) { exit_edge_found = true; }
    });
    if (!exit_edge_found) { return false; }

    // Collect header PHIs and their preheader/latch incoming values.
    for (auto *inst : header->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        if (phi->incoming_count() != 2u) { return false; }
        Value *pre_value = nullptr;
        Value *latch_value = nullptr;
        for (auto i = 0u; i < phi->incoming_count(); ++i) {
            auto incoming = phi->incoming(i);
            if (incoming.block == preheader) {
                pre_value = incoming.value;
            } else if (incoming.block == latch) {
                latch_value = incoming.value;
            } else {
                return false;
            }
        }
        if (pre_value == nullptr || latch_value == nullptr) { return false; }
        candidate.header_phis.emplace_back(HeaderPhiInfo{
            .phi = phi,
            .pre_value = pre_value,
            .latch_value = latch_value});
    }
    candidate.constant_inductions.resize(candidate.header_phis.size());
    for (size_t i = 0u; i < candidate.header_phis.size(); ++i) {
        static_cast<void>(analyze_constant_induction(
            candidate.header_phis[i], candidate.constant_inductions[i]));
    }

    // Forbidden instructions, convergent ops, code size, and register pressure.
    luisa::unordered_set<const Value *> counted_values;
    auto add_reg_pressure = [&](const Type *type) noexcept {
        auto slots = register_slot_count(type);
        auto next = static_cast<uint64_t>(candidate.live_in_32b_regs) + slots;
        candidate.live_in_32b_regs = static_cast<uint32_t>(
            std::min<uint64_t>(next, UINT32_MAX));
    };
    for (auto &phi_info : candidate.header_phis) {
        add_reg_pressure(phi_info.phi->type());
    }
    for (auto *block : blocks_for_check) {
        for (auto *inst : block->instructions()) {
            auto tag = inst->derived_instruction_tag();
            if (is_forbidden_instruction_tag(tag)) { return false; }
            if (inst->is_terminator()) {
                if (!inst->isa<BranchInst>() &&
                    !inst->isa<ConditionalBranchInst>()) {
                    return false;
                }
            }
            // Assumes and the pure values feeding only assumes are optimization
            // hints: they must not inflate the loop body size or live-in
            // register-pressure estimates.
            if (tag == DerivedInstructionTag::ASSUME ||
                is_ephemeral_value(inst)) {
                continue;
            }
            if (tag == DerivedInstructionTag::THREAD_GROUP) {
                candidate.has_convergent_ops = true;
            } else if (tag == DerivedInstructionTag::RESOURCE_QUERY) {
                auto *query = static_cast<ResourceQueryInst *>(inst);
                if (is_implicit_lod_sample_op(query->op())) {
                    candidate.has_convergent_ops = true;
                }
            }
            // Track memory/resource ops, convergent ops, and expensive
            // arithmetic for the unroll profitability heuristic. Terminators
            // are validated branches above and carry no memory effect.
            if (!candidate.has_mem_or_heavy_ops && !inst->is_terminator()) {
                if (inst->isa<LoadInst>() || inst->isa<StoreInst>() ||
                    inst->isa<ResourceReadInst>() ||
                    inst->isa<ResourceWriteInst>() ||
                    inst->isa<AtomicInst>() ||
                    inst->isa<ResourceQueryInst>() ||
                    inst->isa<ClockInst>() ||
                    !get_memory_info(inst).is_pure()) {
                    candidate.has_mem_or_heavy_ops = true;
                } else if (inst->isa<ArithmeticInst>() &&
                           is_expensive_arithmetic_op(
                               static_cast<ArithmeticInst *>(inst)->op())) {
                    candidate.has_mem_or_heavy_ops = true;
                }
            }
            // Detect local-array GEPs indexed by a constant induction PHI:
            // full unrolling lets SROA + mem2reg scalarize the local array.
            if (!candidate.has_iv_indexed_local_alloca &&
                inst->isa<GEPInst>()) {
                auto *gep = static_cast<GEPInst *>(inst);
                auto *base = trace_pointer_base_value(gep->base());
                auto *alloca = base != nullptr && base->isa<AllocaInst>() ?
                                   static_cast<AllocaInst *>(base) :
                                   nullptr;
                if (alloca != nullptr && alloca->is_local()) {
                    for (size_t i = 0u; i < gep->index_count(); ++i) {
                        auto *index = gep->index(i);
                        if (index == nullptr || index->isa<Constant>()) {
                            continue;
                        }
                        if (operand_depends_on_constant_induction(
                                index, candidate, loop)) {
                            candidate.has_iv_indexed_local_alloca = true;
                            break;
                        }
                    }
                }
            }
            if (!inst->isa<PhiInst>() && !inst->isa<BranchInst>()) {
                ++candidate.body_inst_count;
            }
            // Live-in values (skip PHI operands: header PHIs already account
            // for the loop-carried state and preheader initial values are not
            // simultaneously live inside the body).
            if (inst->isa<PhiInst>()) { continue; }
            for (auto i = 0u; i < inst->operand_count(); ++i) {
                auto *value = inst->operand(i);
                if (value == nullptr) { continue; }
                if (value->isa<Constant>() || value->isa<ResourceArgument>() ||
                    value->isa<AllocaInst>() || value->isa<SpecialRegister>() ||
                    value->isa<Undefined>() || value->isa<BasicBlock>() ||
                    value->isa<Function>()) {
                    continue;
                }
                if (value->isa<Instruction>()) {
                    auto *value_inst = static_cast<Instruction *>(value);
                    auto *value_block = value_inst->parent_block();
                    if (value_block != nullptr && loop.contains(value_block)) {
                        continue;
                    }
                    if (counted_values.emplace(value).second) {
                        add_reg_pressure(value->type());
                    }
                } else if (value->isa<Argument>()) {
                    if (counted_values.emplace(value).second) {
                        if (value->isa<ReferenceArgument>()) {
                            auto next = static_cast<uint64_t>(
                                            candidate.live_in_32b_regs) +
                                        1u;
                            candidate.live_in_32b_regs = static_cast<uint32_t>(
                                std::min<uint64_t>(next, UINT32_MAX));
                        } else {
                            add_reg_pressure(value->type());
                        }
                    }
                }
            }
        }
    }
    candidate.has_mem_or_heavy_ops =
        candidate.has_mem_or_heavy_ops || candidate.has_convergent_ops;

    // LCSSA precondition: every loop-defined value used outside the loop may
    // only be consumed by a PHI in the dedicated exit block as the incoming
    // value of the unique exiting edge.
    for (auto *block : blocks_for_check) {
        for (auto *inst : block->instructions()) {
            for (auto *use : inst->use_list()) {
                auto *user = use->user();
                if (user == nullptr) { continue; }
                if (!user->isa<Instruction>()) { return false; }
                auto *user_inst = static_cast<Instruction *>(user);
                auto *user_block = user_inst->parent_block();
                if (user_block != nullptr && loop.contains(user_block)) {
                    continue;
                }
                if (!user_inst->isa<PhiInst>() || user_block != exit_block) {
                    return false;
                }
                auto *phi = static_cast<PhiInst *>(user_inst);
                auto matched = false;
                for (auto i = 0u; i < phi->incoming_count(); ++i) {
                    auto incoming_use = phi->incoming_use(i);
                    auto incoming = phi->incoming(i);
                    if (incoming_use.value == use &&
                        incoming.block == exit_source) {
                        matched = true;
                        break;
                    }
                }
                if (!matched) { return false; }
            }
        }
    }

    candidate.ordered_blocks = ordered_loop_blocks(loop);
    if (candidate.ordered_blocks.size() != loop.body_blocks.size() + 1u) {
        return false;
    }
    candidate.trip = scev.get_trip_count(header);
    if (candidate.trip.induction_phi != nullptr) {
        if (auto *induction = scev.get(candidate.trip.induction_phi);
            induction != nullptr &&
            induction->kind() == SCEV::Kind::ADD_REC) {
            auto *stride = static_cast<const SCEVAddRec *>(induction)->stride();
            if (stride != nullptr &&
                stride->kind() == SCEV::Kind::CONSTANT) {
                auto *constant =
                    static_cast<const SCEVConstant *>(stride)->constant();
                uint64_t stride_bits = 0u;
                if (decode_constant_bits(constant, stride_bits)) {
                    candidate.induction_stride_is_unit = stride_bits == 1u;
                }
            }
        }
    }
    plan = std::move(candidate);
    return true;
}

// ---------------------------------------------------------------------------
// Convergence / uniformity proof for symbolic peeling and runtime unrolling
// ---------------------------------------------------------------------------

[[nodiscard]] bool loop_exit_condition_is_uniform(
    FunctionDefinition *def, const LoopPlan &plan) noexcept {
    Value *condition = nullptr;
    if (plan.kind == LoopShapeKind::HEADER_TESTED ||
        plan.kind == LoopShapeKind::SINGLE_BLOCK_HEADER_TESTED) {
        auto *term = plan.header->terminator();
        if (term != nullptr && term->isa<ConditionalBranchInst>()) {
            condition = static_cast<ConditionalBranchInst *>(term)->condition();
        }
    } else if (plan.kind == LoopShapeKind::LATCH_TESTED) {
        auto *term = plan.latch->terminator();
        if (term != nullptr && term->isa<ConditionalBranchInst>()) {
            condition = static_cast<ConditionalBranchInst *>(term)->condition();
        }
    }
    if (condition == nullptr) { return false; }

    UniformityAnalysis analysis;
    analysis.analyze(def);

    luisa::unordered_map<const Value *, bool> uniform;
    luisa::vector<Instruction *> variables;
    for (auto *block : plan.ordered_blocks) {
        for (auto *inst : block->instructions()) {
            if (inst->type() == nullptr || inst->is_terminator()) { continue; }
            auto tag = inst->derived_instruction_tag();
            if (tag != DerivedInstructionTag::PHI &&
                tag != DerivedInstructionTag::ARITHMETIC &&
                tag != DerivedInstructionTag::CAST &&
                tag != DerivedInstructionTag::GEP) {
                continue;
            }
            uniform.emplace(inst, true);
            variables.emplace_back(inst);
        }
    }
    auto value_uniform = [&](const Value *value) noexcept -> bool {
        if (value == nullptr) { return false; }
        if (auto iter = uniform.find(value); iter != uniform.end()) {
            return iter->second;
        }
        return analysis.is_uniform(value);
    };
    auto changed = true;
    while (changed) {
        changed = false;
        for (auto *inst : variables) {
            auto &state = uniform[inst];
            if (!state) { continue; }
            auto all_uniform = true;
            if (inst->isa<PhiInst>()) {
                auto *phi = static_cast<PhiInst *>(inst);
                for (auto i = 0u; i < phi->incoming_count(); ++i) {
                    if (!value_uniform(phi->incoming(i).value)) {
                        all_uniform = false;
                        break;
                    }
                }
            } else {
                for (auto i = 0u; i < inst->operand_count(); ++i) {
                    if (!value_uniform(inst->operand(i))) {
                        all_uniform = false;
                        break;
                    }
                }
            }
            if (!all_uniform) {
                state = false;
                changed = true;
            }
        }
    }
    return value_uniform(condition);
}

// ---------------------------------------------------------------------------
// Symbolic trip-count materialization
// ---------------------------------------------------------------------------

struct TripMaterializeContext {
    Module *module{nullptr};
    BasicBlock *preheader{nullptr};
    const DomTree *dom{nullptr};
    const NaturalLoop *loop{nullptr};
    const Type *type{nullptr};
    XIRBuilder *builder{nullptr};
};

[[nodiscard]] bool scev_constant_is_zero(const SCEV *scev, bool &valid) noexcept {
    valid = false;
    if (scev == nullptr || scev->kind() != SCEV::Kind::CONSTANT) {
        return false;
    }
    auto *constant = static_cast<const SCEVConstant *>(scev)->constant();
    uint64_t bits = 0u;
    if (!decode_constant_bits(constant, bits)) { return false; }
    valid = true;
    return bits == 0u;
}

[[nodiscard]] bool trip_scev_value_dominates_preheader(
    Value *value, const TripMaterializeContext &ctx) noexcept {
    if (value == nullptr) { return false; }
    if (value->isa<Constant>() || value->isa<Argument>() ||
        value->isa<SpecialRegister>()) {
        return true;
    }
    if (!value->isa<Instruction>()) { return false; }
    auto *inst = static_cast<Instruction *>(value);
    auto *block = inst->parent_block();
    if (block == nullptr || ctx.loop == nullptr || ctx.loop->contains(block)) {
        return false;
    }
    if (block == ctx.preheader) { return true; }
    return ctx.dom != nullptr && ctx.dom->dominates(block, ctx.preheader);
}

[[nodiscard]] bool can_materialize_trip_scev(
    const SCEV *scev, const TripMaterializeContext &ctx,
    uint32_t depth = 0u) noexcept {
    if (scev == nullptr || depth > 24u || ctx.type == nullptr) { return false; }
    if (scev->type() != ctx.type) { return false; }
    switch (scev->kind()) {
        case SCEV::Kind::CONSTANT: {
            auto *constant = static_cast<const SCEVConstant *>(scev)->constant();
            uint64_t bits = 0u;
            return constant != nullptr && constant->type() == ctx.type &&
                   decode_constant_bits(constant, bits);
        }
        case SCEV::Kind::UNKNOWN: {
            auto *value = static_cast<const SCEVUnknown *>(scev)->value();
            return trip_scev_value_dominates_preheader(value, ctx) &&
                   value->type() == ctx.type;
        }
        case SCEV::Kind::ADD: {
            for (auto *op : static_cast<const SCEVAddExpr *>(scev)->operands()) {
                if (!can_materialize_trip_scev(op, ctx, depth + 1u)) {
                    return false;
                }
            }
            return true;
        }
        case SCEV::Kind::MUL: {
            for (auto *op : static_cast<const SCEVMulExpr *>(scev)->operands()) {
                if (!can_materialize_trip_scev(op, ctx, depth + 1u)) {
                    return false;
                }
            }
            return true;
        }
        case SCEV::Kind::SMAX: {
            if (ctx.type == nullptr || !ctx.type->is_int()) { return false; }
            auto ops = static_cast<const SCEVMinMaxExpr *>(scev)->operands();
            if (ops.size() != 2u) { return false; }
            auto zero_valid = false;
            if (scev_constant_is_zero(ops[0], zero_valid) && zero_valid) {
                return can_materialize_trip_scev(ops[1], ctx, depth + 1u);
            }
            if (scev_constant_is_zero(ops[1], zero_valid) && zero_valid) {
                return can_materialize_trip_scev(ops[0], ctx, depth + 1u);
            }
            return false;
        }
        default: return false;
    }
}

[[nodiscard]] Value *materialize_trip_scev(
    const SCEV *scev, const TripMaterializeContext &ctx,
    uint32_t depth = 0u) noexcept {
    if (scev == nullptr || ctx.builder == nullptr || depth > 24u) {
        return nullptr;
    }
    if (scev->type() != ctx.type) { return nullptr; }
    switch (scev->kind()) {
        case SCEV::Kind::CONSTANT: {
            // Re-intern the constant through the module: SCEV synthesis may
            // hold analysis-owned detached constants that die with the
            // SCEVAnalysis and must never be leaked into the IR as operands.
            auto *constant = static_cast<const SCEVConstant *>(scev)->constant();
            uint64_t bits = 0u;
            if (constant == nullptr || constant->type() != ctx.type ||
                !decode_constant_bits(constant, bits)) {
                return nullptr;
            }
            auto *materialized = make_integer_constant(ctx.module, ctx.type, bits);
            if (materialized == nullptr || materialized->type() != ctx.type) {
                return nullptr;
            }
            return materialized;
        }
        case SCEV::Kind::UNKNOWN: {
            auto *value = static_cast<const SCEVUnknown *>(scev)->value();
            if (!trip_scev_value_dominates_preheader(value, ctx) ||
                value->type() != ctx.type) {
                return nullptr;
            }
            return value;
        }
        case SCEV::Kind::ADD: {
            auto ops = static_cast<const SCEVAddExpr *>(scev)->operands();
            if (ops.empty()) { return nullptr; }
            Value *acc = nullptr;
            for (auto *op : ops) {
                auto *value = materialize_trip_scev(op, ctx, depth + 1u);
                if (value == nullptr) { return nullptr; }
                acc = acc == nullptr ?
                          value :
                          ctx.builder->call(ctx.type, ArithmeticOp::BINARY_ADD,
                                            {acc, value});
            }
            return acc;
        }
        case SCEV::Kind::MUL: {
            auto ops = static_cast<const SCEVMulExpr *>(scev)->operands();
            if (ops.empty()) { return nullptr; }
            Value *acc = nullptr;
            for (auto *op : ops) {
                auto *value = materialize_trip_scev(op, ctx, depth + 1u);
                if (value == nullptr) { return nullptr; }
                acc = acc == nullptr ?
                          value :
                          ctx.builder->call(ctx.type, ArithmeticOp::BINARY_MUL,
                                            {acc, value});
            }
            return acc;
        }
        case SCEV::Kind::SMAX: {
            if (!ctx.type->is_int()) { return nullptr; }
            auto ops = static_cast<const SCEVMinMaxExpr *>(scev)->operands();
            if (ops.size() != 2u) { return nullptr; }
            const SCEV *inner = nullptr;
            auto zero_valid = false;
            if (scev_constant_is_zero(ops[0], zero_valid) && zero_valid) {
                inner = ops[1];
            } else if (scev_constant_is_zero(ops[1], zero_valid) && zero_valid) {
                inner = ops[0];
            } else {
                return nullptr;
            }
            auto *value = materialize_trip_scev(inner, ctx, depth + 1u);
            if (value == nullptr) { return nullptr; }
            auto *zero = make_integer_constant(ctx.module, ctx.type, 0u);
            if (zero == nullptr) { return nullptr; }
            auto *positive = ctx.builder->call(
                Type::of<bool>(), ArithmeticOp::BINARY_GREATER, {value, zero});
            // SELECT: operand(0) = false value, operand(1) = true value,
            // operand(2) = condition.
            return ctx.builder->call(ctx.type, ArithmeticOp::SELECT,
                                     {zero, value, positive});
        }
        default: return nullptr;
    }
}

// ---------------------------------------------------------------------------
// Cloning
// ---------------------------------------------------------------------------

class MapValueResolver final : public InstructionCloneValueResolver {

private:
    const luisa::unordered_map<const Value *, Value *> *_map;

public:
    explicit MapValueResolver(
        const luisa::unordered_map<const Value *, Value *> &map) noexcept
        : _map{&map} {}

    [[nodiscard]] Value *resolve(const Value *value) noexcept override {
        if (value == nullptr) { return nullptr; }
        if (auto iter = _map->find(value); iter != _map->end()) {
            return iter->second;
        }
        return const_cast<Value *>(value);
    }
};

enum class HeaderTerminatorMode {
    SKIP,
    CLONE,
};

struct IterationClone {
    luisa::unordered_map<const Value *, Value *> map;
    BasicBlock *header{nullptr};
    BasicBlock *latch{nullptr};
    // Parallel to LoopPlan::header_phis: value used by this iteration (either
    // the cloned header PHI or a constant induction override) and the cloned
    // PHI itself (null when the induction PHI was overridden by a constant).
    luisa::vector<Value *> header_values;
    luisa::vector<PhiInst *> header_phi_clones;
    luisa::vector<std::pair<PhiInst *, PhiInst *>> non_header_phis;

    [[nodiscard]] Value *resolve(const Value *value) const noexcept {
        if (value == nullptr) { return nullptr; }
        if (auto iter = map.find(value); iter != map.end()) {
            return iter->second;
        }
        return const_cast<Value *>(value);
    }

    [[nodiscard]] BasicBlock *resolve_block(BasicBlock *block) const noexcept {
        auto *value = resolve(block);
        return value == nullptr ? nullptr :
                                  static_cast<BasicBlock *>(value);
    }
};

[[nodiscard]] IterationClone clone_loop_iteration(
    FunctionDefinition *def, const LoopPlan &plan,
    HeaderTerminatorMode header_mode,
    const luisa::vector<Value *> *header_phi_overrides = nullptr,
    const luisa::unordered_map<const Instruction *, Value *> *instruction_overrides = nullptr) noexcept {
    IterationClone clone;
    clone.header_values.resize(plan.header_phis.size(), nullptr);
    clone.header_phi_clones.resize(plan.header_phis.size(), nullptr);
    for (auto *src_block : plan.ordered_blocks) {
        auto *dst_block = def->create_basic_block();
        clone_metadata(*src_block, *dst_block);
        clone.map.emplace(src_block, dst_block);
        if (src_block == plan.header) { clone.header = dst_block; }
        if (src_block == plan.latch) { clone.latch = dst_block; }
    }
    // Pre-create PHIs first so cyclic and forward references resolve.
    for (auto *src_block : plan.ordered_blocks) {
        auto *dst_block = clone.resolve_block(src_block);
        XIRBuilder builder;
        builder.set_insertion_point(dst_block);
        size_t header_phi_index = 0u;
        for (auto *inst : src_block->instructions()) {
            if (!inst->isa<PhiInst>()) { break; }
            auto *src_phi = static_cast<PhiInst *>(inst);
            if (src_block == plan.header) {
                auto index = header_phi_index++;
                Value *override = nullptr;
                if (header_phi_overrides != nullptr &&
                    index < header_phi_overrides->size()) {
                    override = (*header_phi_overrides)[index];
                }
                if (override != nullptr) {
                    LUISA_ASSERT(override->type() == src_phi->type(),
                                 "loop unroll override type mismatch.");
                    clone.map.emplace(src_phi, override);
                    clone.header_values[index] = override;
                    continue;
                }
                auto *dst_phi = builder.phi(src_phi->type());
                clone_metadata(*src_phi, *dst_phi);
                clone.map.emplace(src_phi, dst_phi);
                clone.header_values[index] = dst_phi;
                clone.header_phi_clones[index] = dst_phi;
            } else {
                auto *dst_phi = builder.phi(src_phi->type());
                clone_metadata(*src_phi, *dst_phi);
                clone.map.emplace(src_phi, dst_phi);
                clone.non_header_phis.emplace_back(src_phi, dst_phi);
            }
        }
    }
    for (auto *src_block : plan.ordered_blocks) {
        auto *dst_block = clone.resolve_block(src_block);
        XIRBuilder builder;
        builder.set_insertion_point(dst_block);
        auto is_header = src_block == plan.header;
        auto is_latch = src_block == plan.latch;
        for (auto *inst : src_block->instructions()) {
            if (inst->isa<PhiInst>()) { continue; }
            if (instruction_overrides != nullptr) {
                if (auto iter = instruction_overrides->find(inst);
                    iter != instruction_overrides->end()) {
                    clone.map.emplace(inst, iter->second);
                    continue;
                }
            }
            auto skip = false;
            if (inst->is_terminator()) {
                if (is_latch) {
                    skip = true;
                } else if (is_header &&
                           header_mode == HeaderTerminatorMode::SKIP) {
                    skip = true;
                }
            }
            if (skip) { continue; }
            MapValueResolver resolver{clone.map};
            auto *cloned = inst->clone_with_metadata(builder, resolver);
            LUISA_ASSERT(cloned != nullptr,
                         "loop unroll failed to clone an instruction.");
            clone.map.emplace(inst, cloned);
        }
    }
    // Populate non-header PHIs (intra-iteration SSA edges).
    for (auto &[src_phi, dst_phi] : clone.non_header_phis) {
        for (auto i = 0u; i < src_phi->incoming_count(); ++i) {
            auto incoming = src_phi->incoming(i);
            auto *resolved_value = clone.resolve(incoming.value);
            auto *resolved_block = clone.resolve(incoming.block);
            LUISA_ASSERT(resolved_block == nullptr ||
                             resolved_block->isa<BasicBlock>(),
                         "loop unroll failed to resolve a PHI block.");
            dst_phi->add_incoming(
                resolved_value,
                static_cast<BasicBlock *>(resolved_block));
        }
    }
    return clone;
}

struct FinalHeaderClone {
    BasicBlock *block{nullptr};
    luisa::unordered_map<const Value *, Value *> map;
};

[[nodiscard]] FinalHeaderClone clone_final_header(
    FunctionDefinition *def, const LoopPlan &plan,
    const luisa::vector<Value *> &phi_values) noexcept {
    FinalHeaderClone result;
    result.block = def->create_basic_block();
    clone_metadata(*plan.header, *result.block);
    for (size_t i = 0u; i < plan.header_phis.size(); ++i) {
        result.map.emplace(plan.header_phis[i].phi, phi_values[i]);
    }
    XIRBuilder builder;
    builder.set_insertion_point(result.block);
    for (auto *inst : plan.header->instructions()) {
        if (inst->isa<PhiInst>() || inst->is_terminator()) { continue; }
        MapValueResolver resolver{result.map};
        auto *cloned = inst->clone_with_metadata(builder, resolver);
        LUISA_ASSERT(cloned != nullptr,
                     "loop unroll failed to clone the final header.");
        result.map.emplace(inst, cloned);
    }
    builder.br(plan.exit_block);
    return result;
}

void wire_unconditional_branch(BasicBlock *block, BasicBlock *target) noexcept {
    LUISA_ASSERT(block != nullptr && target != nullptr &&
                     !block->is_terminated(),
                 "Expected an unterminated block for loop unroll wiring.");
    XIRBuilder builder;
    builder.set_insertion_point(block);
    builder.br(target);
}

[[nodiscard]] ConditionalBranchInst *wire_conditional_branch_like(
    BasicBlock *block, ConditionalBranchInst *source,
    Value *condition, BasicBlock *true_target,
    BasicBlock *false_target) noexcept {
    XIRBuilder builder;
    builder.set_insertion_point(block);
    auto *branch = builder.cond_br(condition, true_target, false_target);
    if (source != nullptr) { clone_metadata(*source, *branch); }
    return branch;
}

void erase_loop_blocks(FunctionDefinition *def,
                       const luisa::vector<BasicBlock *> &blocks) noexcept {
    luisa::unordered_set<BasicBlock *> removed;
    removed.reserve(blocks.size());
    for (auto *block : blocks) {
        if (block != nullptr) { removed.emplace(block); }
    }
    for (auto *block : def->basic_blocks()) {
        if (block == nullptr || removed.contains(block) ||
            !block->is_terminated()) {
            continue;
        }
        for (auto *inst : block->instructions()) {
            if (!inst->isa<PhiInst>()) { break; }
            auto *phi = static_cast<PhiInst *>(inst);
            for (auto i = phi->incoming_count(); i-- > 0u;) {
                if (removed.contains(phi->incoming(i).block)) {
                    phi->remove_incoming(i);
                }
            }
        }
    }
    luisa::vector<ManagedPtr<Instruction>> removed_instructions;
    removed_instructions.reserve(blocks.size() * 4u);
    for (auto *block : blocks) {
        if (block == nullptr) { continue; }
        while (!block->instructions().empty()) {
            removed_instructions.emplace_back(
                block->instructions().back()->remove_self());
        }
    }
    luisa::vector<ManagedPtr<BasicBlock>> removed_handles;
    removed_handles.reserve(blocks.size());
    for (auto *block : blocks) {
        if (block != nullptr) {
            removed_handles.emplace_back(block->remove_self());
        }
    }
}

void update_exit_phis_for_new_edge(
    const LoopPlan &plan, BasicBlock *new_source,
    MapValueResolver &resolver) noexcept {
    for (auto *inst : plan.exit_block->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        for (auto i = 0u; i < phi->incoming_count(); ++i) {
            auto incoming = phi->incoming(i);
            if (incoming.block == plan.exit_source) {
                auto *new_value = resolver.resolve(incoming.value);
                phi->set_incoming(i, new_value, new_source);
                break;
            }
        }
    }
}

void update_exit_phis_for_new_edge(
    const LoopPlan &plan, BasicBlock *new_source,
    const IterationClone &iteration) noexcept {
    for (auto *inst : plan.exit_block->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        for (auto i = 0u; i < phi->incoming_count(); ++i) {
            auto incoming = phi->incoming(i);
            if (incoming.block == plan.exit_source) {
                auto *new_value = iteration.resolve(incoming.value);
                phi->set_incoming(i, new_value, new_source);
                break;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Full unroll
// ---------------------------------------------------------------------------

void unroll_header_tested_full(FunctionDefinition *def, const LoopPlan &plan,
                               uint64_t trip_count,
                               LoopUnrollInfo &info) noexcept {
    auto *module = def->parent_module();
    auto T = static_cast<size_t>(trip_count);
    luisa::vector<IterationClone> iterations;
    iterations.reserve(T);
    for (size_t k = 0u; k < T; ++k) {
        luisa::vector<Value *> phi_overrides;
        luisa::unordered_map<const Instruction *, Value *> inst_overrides;
        build_constant_overrides(
            module, plan, k, phi_overrides, inst_overrides);
        auto iteration = clone_loop_iteration(
            def, plan, HeaderTerminatorMode::SKIP,
            &phi_overrides, &inst_overrides);
        for (size_t i = 0u; i < plan.header_phis.size(); ++i) {
            auto &hpi = plan.header_phis[i];
            auto *dst_phi = iteration.header_phi_clones[i];
            if (dst_phi == nullptr) { continue; }
            Value *incoming_value = nullptr;
            BasicBlock *incoming_block = nullptr;
            if (k == 0u) {
                incoming_value = hpi.pre_value;
                incoming_block = plan.preheader;
            } else {
                incoming_value = iterations[k - 1u].resolve(hpi.latch_value);
                incoming_block = iterations[k - 1u].latch;
            }
            dst_phi->add_incoming(incoming_value, incoming_block);
        }
        auto *body_clone = iteration.resolve_block(plan.body_entry);
        if (body_clone == nullptr) {
            LUISA_ERROR_WITH_LOCATION("loop unroll lost the body entry clone.");
        }
        wire_unconditional_branch(iteration.header, body_clone);
        iterations.emplace_back(std::move(iteration));
    }
    luisa::vector<Value *> final_phi_values;
    final_phi_values.reserve(plan.header_phis.size());
    for (size_t i = 0u; i < plan.header_phis.size(); ++i) {
        auto &hpi = plan.header_phis[i];
        Value *value = nullptr;
        if (auto *constant = make_constant_induction_value(
                module, plan, i, T)) {
            value = constant;
        } else if (T == 0u) {
            value = hpi.pre_value;
        } else {
            value = iterations[T - 1u].resolve(hpi.latch_value);
        }
        final_phi_values.emplace_back(value);
    }
    auto final_header = clone_final_header(def, plan, final_phi_values);
    for (size_t k = 0u; k < T; ++k) {
        BasicBlock *target = (k + 1u < T) ?
                                 iterations[k + 1u].header :
                                 final_header.block;
        wire_unconditional_branch(iterations[k].latch, target);
    }
    MapValueResolver final_resolver{final_header.map};
    update_exit_phis_for_new_edge(plan, final_header.block, final_resolver);
    auto *preheader_term = plan.preheader->terminator();
    static_cast<BranchInst *>(preheader_term)->set_target_block(
        T == 0u ? final_header.block : iterations.front().header);
    erase_loop_blocks(def, plan.ordered_blocks);
    ++info.fully_unrolled_loop_count;
}

void unroll_latch_tested_full(FunctionDefinition *def, const LoopPlan &plan,
                              uint64_t trip_count,
                              LoopUnrollInfo &info) noexcept {
    auto *module = def->parent_module();
    auto T = static_cast<size_t>(trip_count);
    LUISA_ASSERT(T >= 1u, "latch-tested loops execute at least once.");
    luisa::vector<IterationClone> iterations;
    iterations.reserve(T);
    for (size_t k = 0u; k < T; ++k) {
        luisa::vector<Value *> phi_overrides;
        luisa::unordered_map<const Instruction *, Value *> inst_overrides;
        build_constant_overrides(
            module, plan, k, phi_overrides, inst_overrides);
        auto iteration = clone_loop_iteration(
            def, plan, HeaderTerminatorMode::CLONE,
            &phi_overrides, &inst_overrides);
        for (size_t i = 0u; i < plan.header_phis.size(); ++i) {
            auto &hpi = plan.header_phis[i];
            auto *dst_phi = iteration.header_phi_clones[i];
            if (dst_phi == nullptr) { continue; }
            Value *incoming_value = nullptr;
            BasicBlock *incoming_block = nullptr;
            if (k == 0u) {
                incoming_value = hpi.pre_value;
                incoming_block = plan.preheader;
            } else {
                incoming_value = iterations[k - 1u].resolve(hpi.latch_value);
                incoming_block = iterations[k - 1u].latch;
            }
            dst_phi->add_incoming(incoming_value, incoming_block);
        }
        iterations.emplace_back(std::move(iteration));
    }
    for (size_t k = 0u; k < T; ++k) {
        BasicBlock *target = (k + 1u < T) ?
                                 iterations[k + 1u].header :
                                 plan.exit_block;
        wire_unconditional_branch(iterations[k].latch, target);
    }
    update_exit_phis_for_new_edge(
        plan, iterations.back().latch, iterations.back());
    auto *preheader_term = plan.preheader->terminator();
    static_cast<BranchInst *>(preheader_term)->set_target_block(
        iterations.front().header);
    erase_loop_blocks(def, plan.ordered_blocks);
    ++info.fully_unrolled_loop_count;
}

void unroll_single_block_full(FunctionDefinition *def, const LoopPlan &plan,
                              uint64_t trip_count,
                              LoopUnrollInfo &info) noexcept {
    // The block executes trip_count + 1 times; the last execution exits.
    auto *module = def->parent_module();
    auto total = static_cast<size_t>(trip_count + 1u);
    luisa::vector<IterationClone> iterations;
    iterations.reserve(total);
    for (size_t k = 0u; k < total; ++k) {
        luisa::vector<Value *> phi_overrides;
        luisa::unordered_map<const Instruction *, Value *> inst_overrides;
        build_constant_overrides(
            module, plan, k, phi_overrides, inst_overrides);
        auto iteration = clone_loop_iteration(
            def, plan, HeaderTerminatorMode::SKIP,
            &phi_overrides, &inst_overrides);
        for (size_t i = 0u; i < plan.header_phis.size(); ++i) {
            auto &hpi = plan.header_phis[i];
            auto *dst_phi = iteration.header_phi_clones[i];
            if (dst_phi == nullptr) { continue; }
            Value *incoming_value = nullptr;
            BasicBlock *incoming_block = nullptr;
            if (k == 0u) {
                incoming_value = hpi.pre_value;
                incoming_block = plan.preheader;
            } else {
                incoming_value = iterations[k - 1u].resolve(hpi.latch_value);
                incoming_block = iterations[k - 1u].latch;
            }
            dst_phi->add_incoming(incoming_value, incoming_block);
        }
        iterations.emplace_back(std::move(iteration));
    }
    for (size_t k = 0u; k < total; ++k) {
        BasicBlock *target = (k + 1u < total) ?
                                 iterations[k + 1u].header :
                                 plan.exit_block;
        wire_unconditional_branch(iterations[k].header, target);
    }
    update_exit_phis_for_new_edge(
        plan, iterations.back().header, iterations.back());
    auto *preheader_term = plan.preheader->terminator();
    static_cast<BranchInst *>(preheader_term)->set_target_block(
        iterations.front().header);
    erase_loop_blocks(def, plan.ordered_blocks);
    ++info.fully_unrolled_loop_count;
}

void unroll_full(FunctionDefinition *def, const LoopPlan &plan,
                 uint64_t trip_count, LoopUnrollInfo &info) noexcept {
    switch (plan.kind) {
        case LoopShapeKind::HEADER_TESTED:
            unroll_header_tested_full(def, plan, trip_count, info);
            break;
        case LoopShapeKind::LATCH_TESTED:
            unroll_latch_tested_full(def, plan, trip_count, info);
            break;
        case LoopShapeKind::SINGLE_BLOCK_HEADER_TESTED:
            unroll_single_block_full(def, plan, trip_count, info);
            break;
        default: break;
    }
}

// ---------------------------------------------------------------------------
// Partial unroll
// ---------------------------------------------------------------------------

[[nodiscard]] bool partial_unroll_impl(FunctionDefinition *def, const LoopPlan &plan,
                                       uint64_t trip_count, uint32_t factor,
                                       LoopUnrollInfo &info,
                                       BasicBlock *&new_header_out) noexcept {
    if (factor < 2u || trip_count < factor) { return false; }
    auto U = static_cast<size_t>(factor);
    auto R = static_cast<size_t>(trip_count % factor);

    // Peeled iterations before the main loop execute unconditionally because
    // the exact constant trip count guarantees their continuation predicate.
    auto *module = def->parent_module();
    luisa::vector<IterationClone> peeled;
    peeled.reserve(R);
    for (size_t j = 0u; j < R; ++j) {
        auto header_mode = plan.kind == LoopShapeKind::LATCH_TESTED ?
                               HeaderTerminatorMode::CLONE :
                               HeaderTerminatorMode::SKIP;
        luisa::vector<Value *> phi_overrides;
        luisa::unordered_map<const Instruction *, Value *> inst_overrides;
        build_constant_overrides(
            module, plan, j, phi_overrides, inst_overrides);
        auto iteration = clone_loop_iteration(
            def, plan, header_mode,
            &phi_overrides, &inst_overrides);
        for (size_t i = 0u; i < plan.header_phis.size(); ++i) {
            auto &hpi = plan.header_phis[i];
            auto *dst_phi = iteration.header_phi_clones[i];
            if (dst_phi == nullptr) { continue; }
            Value *incoming_value = nullptr;
            BasicBlock *incoming_block = nullptr;
            if (j == 0u) {
                incoming_value = hpi.pre_value;
                incoming_block = plan.preheader;
            } else {
                incoming_value = peeled[j - 1u].resolve(hpi.latch_value);
                incoming_block = peeled[j - 1u].latch;
            }
            dst_phi->add_incoming(incoming_value, incoming_block);
        }
        peeled.emplace_back(std::move(iteration));
    }

    luisa::vector<IterationClone> main_iters;
    main_iters.reserve(U);
    for (size_t k = 0u; k < U; ++k) {
        HeaderTerminatorMode header_mode = HeaderTerminatorMode::SKIP;
        if (plan.kind == LoopShapeKind::LATCH_TESTED) {
            header_mode = HeaderTerminatorMode::CLONE;
        } else if (plan.kind == LoopShapeKind::HEADER_TESTED && k == 0u) {
            header_mode = HeaderTerminatorMode::CLONE;
        }
        auto iteration = clone_loop_iteration(def, plan, header_mode);
        for (size_t i = 0u; i < plan.header_phis.size(); ++i) {
            auto &hpi = plan.header_phis[i];
            auto *dst_phi = iteration.header_phi_clones[i];
            if (dst_phi == nullptr) { continue; }
            if (k == 0u) {
                BasicBlock *entry_block = nullptr;
                Value *entry_value = nullptr;
                if (R == 0u) {
                    entry_block = plan.preheader;
                    entry_value = hpi.pre_value;
                } else {
                    entry_block = peeled.back().latch;
                    entry_value = peeled.back().resolve(hpi.latch_value);
                }
                dst_phi->add_incoming(entry_value, entry_block);
            } else {
                dst_phi->add_incoming(
                    main_iters[k - 1u].resolve(hpi.latch_value),
                    main_iters[k - 1u].latch);
            }
        }
        main_iters.emplace_back(std::move(iteration));
    }
    // Complete main header PHIs with the loop backedge from the last main
    // iteration once every iteration clone exists.
    for (size_t i = 0u; i < plan.header_phis.size(); ++i) {
        auto &hpi = plan.header_phis[i];
        auto *dst_phi = main_iters.front().header_phi_clones[i];
        if (dst_phi == nullptr) { continue; }
        dst_phi->add_incoming(
            main_iters.back().resolve(hpi.latch_value),
            main_iters.back().latch);
    }

    auto next_after_peeled = [&](size_t j) noexcept -> BasicBlock * {
        return (j + 1u < R) ? peeled[j + 1u].header :
                              main_iters.front().header;
    };

    if (plan.kind == LoopShapeKind::HEADER_TESTED) {
        for (size_t j = 0u; j < R; ++j) {
            auto *body_clone = peeled[j].resolve_block(plan.body_entry);
            LUISA_ASSERT(body_clone != nullptr,
                         "loop unroll lost the peeled body entry clone.");
            wire_unconditional_branch(peeled[j].header, body_clone);
            wire_unconditional_branch(peeled[j].latch,
                                      next_after_peeled(j));
        }
        for (size_t k = 1u; k < U; ++k) {
            auto *body_clone = main_iters[k].resolve_block(plan.body_entry);
            LUISA_ASSERT(body_clone != nullptr,
                         "loop unroll lost the main body entry clone.");
            wire_unconditional_branch(main_iters[k].header, body_clone);
        }
        for (size_t k = 0u; k < U; ++k) {
            BasicBlock *target = (k + 1u < U) ?
                                     main_iters[k + 1u].header :
                                     main_iters.front().header;
            wire_unconditional_branch(main_iters[k].latch, target);
        }
        // main_iters[0].header keeps its cloned conditional branch whose exit
        // arm is the original exit block.
    } else if (plan.kind == LoopShapeKind::LATCH_TESTED) {
        for (size_t j = 0u; j < R; ++j) {
            wire_unconditional_branch(peeled[j].latch,
                                      next_after_peeled(j));
        }
        for (size_t k = 0u; k + 1u < U; ++k) {
            wire_unconditional_branch(main_iters[k].latch,
                                      main_iters[k + 1u].header);
        }
        auto *orig_term = static_cast<ConditionalBranchInst *>(
            plan.latch->terminator());
        auto *new_cond = main_iters.back().resolve(orig_term->condition());
        auto header_on_true = orig_term->true_block() == plan.header;
        wire_conditional_branch_like(
            main_iters.back().latch, orig_term, new_cond,
            header_on_true ? main_iters.front().header : plan.exit_block,
            header_on_true ? plan.exit_block : main_iters.front().header);
    } else {
        // Single-block loop: block 0 keeps the guard, the exit execution is
        // guaranteed to land on block 0 because trip_count % U is peeled.
        for (size_t j = 0u; j < R; ++j) {
            wire_unconditional_branch(peeled[j].header,
                                      next_after_peeled(j));
        }
        auto *orig_term = static_cast<ConditionalBranchInst *>(
            plan.header->terminator());
        auto *new_cond = main_iters.front().resolve(orig_term->condition());
        auto continue_on_true = orig_term->true_block() == plan.header;
        wire_conditional_branch_like(
            main_iters.front().header, orig_term, new_cond,
            continue_on_true ? main_iters[1u].header : plan.exit_block,
            continue_on_true ? plan.exit_block : main_iters[1u].header);
        for (size_t k = 1u; k < U; ++k) {
            BasicBlock *target = (k + 1u < U) ?
                                     main_iters[k + 1u].header :
                                     main_iters.front().header;
            wire_unconditional_branch(main_iters[k].header, target);
        }
    }

    if (plan.kind == LoopShapeKind::LATCH_TESTED) {
        update_exit_phis_for_new_edge(
            plan, main_iters.back().latch, main_iters.back());
    } else {
        update_exit_phis_for_new_edge(
            plan, main_iters.front().header, main_iters.front());
    }
    auto *preheader_term = plan.preheader->terminator();
    static_cast<BranchInst *>(preheader_term)->set_target_block(
        R == 0u ? main_iters.front().header : peeled.front().header);
    erase_loop_blocks(def, plan.ordered_blocks);
    new_header_out = main_iters.front().header;
    ++info.partially_unrolled_loop_count;
    return true;
}

// ---------------------------------------------------------------------------
// Peel
// ---------------------------------------------------------------------------

[[nodiscard]] bool value_feeds_control_predicate(
    Value *value, const LoopPlan &plan, uint32_t depth) noexcept {
    if (value == nullptr || depth == 0u) { return false; }
    for (auto *use : value->use_list()) {
        auto *user = use->user();
        if (user == nullptr || !user->isa<Instruction>()) { continue; }
        auto *user_inst = static_cast<Instruction *>(user);
        auto *block = user_inst->parent_block();
        if (block == nullptr || !plan.loop.contains(block)) { continue; }
        if (user_inst->isa<ConditionalBranchInst>()) {
            if (user_inst == plan.header->terminator() ||
                user_inst == plan.latch->terminator()) {
                continue;
            }
            if (user_inst->operand_count() > 0u &&
                user_inst->operand_use(0u) == use) {
                return true;
            }
            continue;
        }
        if (user_inst->isa<ArithmeticInst>()) {
            auto *arith = static_cast<ArithmeticInst *>(user_inst);
            if (arith->op() == ArithmeticOp::SELECT &&
                arith->operand_count() == 3u &&
                arith->operand_use(2u) == use) {
                return true;
            }
            if (value_feeds_control_predicate(user_inst, plan, depth - 1u)) {
                return true;
            }
            continue;
        }
        if (user_inst->isa<CastInst>()) {
            if (value_feeds_control_predicate(user_inst, plan, depth - 1u)) {
                return true;
            }
        }
    }
    return false;
}

[[nodiscard]] bool is_loop_invariant_for_peel(
    Value *value, const NaturalLoop &loop) noexcept {
    if (value == nullptr) { return false; }
    if (value->isa<Constant>() || value->isa<Argument>() ||
        value->isa<SpecialRegister>()) {
        return true;
    }
    if (!value->isa<Instruction>()) { return false; }
    auto *inst = static_cast<Instruction *>(value);
    auto *block = inst->parent_block();
    return block != nullptr && !loop.contains(block);
}

[[nodiscard]] bool peeling_is_profitable(const LoopPlan &plan) noexcept {
    for (auto &hpi : plan.header_phis) {
        if (hpi.pre_value != nullptr && hpi.pre_value->isa<Constant>() &&
            value_feeds_control_predicate(hpi.phi, plan, 4u)) {
            return true;
        }
        if (hpi.pre_value != nullptr && hpi.latch_value != nullptr &&
            hpi.pre_value != hpi.latch_value &&
            is_loop_invariant_for_peel(hpi.latch_value, plan.loop)) {
            return true;
        }
    }
    return false;
}

void peel_first_iteration(FunctionDefinition *def, const LoopPlan &plan,
                          LoopUnrollInfo &info) noexcept {
    HeaderTerminatorMode header_mode =
        plan.kind == LoopShapeKind::HEADER_TESTED ?
            HeaderTerminatorMode::CLONE :
        plan.kind == LoopShapeKind::LATCH_TESTED ?
            HeaderTerminatorMode::CLONE :
            HeaderTerminatorMode::SKIP;
    luisa::vector<Value *> phi_overrides;
    luisa::unordered_map<const Instruction *, Value *> inst_overrides;
    build_constant_overrides(
        def->parent_module(), plan, 0u, phi_overrides, inst_overrides);
    auto peeled = clone_loop_iteration(
        def, plan, header_mode, &phi_overrides, &inst_overrides);
    for (size_t i = 0u; i < plan.header_phis.size(); ++i) {
        auto &hpi = plan.header_phis[i];
        auto *dst_phi = peeled.header_phi_clones[i];
        if (dst_phi == nullptr) { continue; }
        dst_phi->add_incoming(hpi.pre_value, plan.preheader);
    }
    BasicBlock *closing_block = peeled.latch;
    BasicBlock *exit_organ = nullptr;
    if (plan.kind == LoopShapeKind::HEADER_TESTED) {
        // Header clone already carries cond_br(body_clone, exit).
        wire_unconditional_branch(peeled.latch, plan.header);
        exit_organ = peeled.header;
    } else if (plan.kind == LoopShapeKind::LATCH_TESTED) {
        auto *orig_term = static_cast<ConditionalBranchInst *>(
            plan.latch->terminator());
        auto *new_cond = peeled.resolve(orig_term->condition());
        auto header_on_true = orig_term->true_block() == plan.header;
        wire_conditional_branch_like(
            peeled.latch, orig_term, new_cond,
            header_on_true ? plan.header : plan.exit_block,
            header_on_true ? plan.exit_block : plan.header);
        exit_organ = peeled.latch;
    } else {
        auto *orig_term = static_cast<ConditionalBranchInst *>(
            plan.header->terminator());
        auto *new_cond = peeled.resolve(orig_term->condition());
        auto continue_on_true = orig_term->true_block() == plan.header;
        wire_conditional_branch_like(
            peeled.header, orig_term, new_cond,
            continue_on_true ? plan.header : plan.exit_block,
            continue_on_true ? plan.exit_block : plan.header);
        exit_organ = peeled.header;
    }
    // Main loop header PHIs receive the peeled iteration's post-first values.
    for (size_t i = 0u; i < plan.header_phis.size(); ++i) {
        auto &hpi = plan.header_phis[i];
        auto *phi = hpi.phi;
        auto updated = false;
        for (auto idx = 0u; idx < phi->incoming_count(); ++idx) {
            auto incoming = phi->incoming(idx);
            if (incoming.block == plan.preheader) {
                auto *new_value = peeled.resolve(hpi.latch_value);
                phi->set_incoming(idx, new_value, closing_block);
                updated = true;
                break;
            }
        }
        LUISA_ASSERT(updated, "loop peel could not update a header PHI.");
    }
    // Exit block PHIs receive the peeled iteration's exiting values.
    for (auto *inst : plan.exit_block->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        Value *exit_value = nullptr;
        for (auto i = 0u; i < phi->incoming_count(); ++i) {
            auto incoming = phi->incoming(i);
            if (incoming.block == plan.exit_source) {
                exit_value = incoming.value;
                break;
            }
        }
        if (exit_value != nullptr) {
            phi->add_incoming(peeled.resolve(exit_value), exit_organ);
        }
    }
    auto *preheader_term = plan.preheader->terminator();
    static_cast<BranchInst *>(preheader_term)->set_target_block(peeled.header);
    ++info.peeled_loop_count;
}

// ---------------------------------------------------------------------------
// Runtime unroll
// ---------------------------------------------------------------------------

[[nodiscard]] bool try_runtime_unroll_impl(
    FunctionDefinition *def, const LoopPlan &plan,
    const DomTree &dom, LoopUnrollOptions options,
    LoopUnrollInfo &info,
    luisa::unordered_set<BasicBlock *> &skip_headers) noexcept {
    if (!options.enable_runtime_unroll ||
        plan.kind != LoopShapeKind::HEADER_TESTED) {
        return false;
    }
    if (!plan.trip.is_known || plan.trip.is_constant ||
        plan.trip.symbolic_count == nullptr ||
        plan.trip.induction_phi == nullptr ||
        plan.trip.exit_comparison == nullptr ||
        plan.trip.induction_phi->parent_block() != plan.header) {
        return false;
    }
    if (plan.body_inst_count > options.partial_unroll_max_body_insts) {
        return false;
    }
    auto *induction_phi = plan.trip.induction_phi;
    auto *type = induction_phi->type();
    if (type == nullptr || (!type->is_int() && !type->is_uint())) {
        return false;
    }
    if (plan.trip.symbolic_count->type() != type) { return false; }
    auto *module = def->parent_module();
    if (module == nullptr) { return false; }
    // Defensive preconditions for the runtime-unroll prologue/main rewrite:
    // the prologue header is compared directly against `remainder`, which is
    // only valid for a zero-based, unit-stride `<` induction loop.
    if (plan.body_entry == nullptr) { return false; }
    {
        auto body_ok = false;
        for (auto *block : plan.ordered_blocks) {
            if (block == plan.body_entry) {
                body_ok = true;
                break;
            }
        }
        if (!body_ok) { return false; }
    }
    const HeaderPhiInfo *induction_info = nullptr;
    for (auto &hpi : plan.header_phis) {
        if (hpi.phi == induction_phi) {
            induction_info = &hpi;
            break;
        }
    }
    if (induction_info == nullptr) { return false; }
    ConstantInductionInfo induction_check;
    if (!analyze_constant_induction(*induction_info, induction_check) ||
        induction_check.start_bits != 0u ||
        induction_check.stride_bits != 1u) {
        return false;
    }
    auto *exit_comparison = plan.trip.exit_comparison;
    if (exit_comparison == nullptr ||
        exit_comparison->parent_block() != plan.header ||
        exit_comparison->operand_count() != 2u) {
        return false;
    }
    Value *comparison_bound = nullptr;
    if (exit_comparison->op() == ArithmeticOp::BINARY_LESS &&
        exit_comparison->operand(0u) == induction_phi) {
        comparison_bound = exit_comparison->operand(1u);
    } else if (exit_comparison->op() == ArithmeticOp::BINARY_GREATER &&
               exit_comparison->operand(1u) == induction_phi) {
        comparison_bound = exit_comparison->operand(0u);
    } else {
        return false;
    }
    if (comparison_bound == nullptr || comparison_bound->type() != type) {
        return false;
    }
    auto bound_is_invariant = false;
    if (comparison_bound->isa<Constant>() ||
        comparison_bound->isa<Argument>() ||
        comparison_bound->isa<SpecialRegister>()) {
        bound_is_invariant = true;
    } else if (comparison_bound->isa<Instruction>()) {
        auto *bound_block =
            static_cast<Instruction *>(comparison_bound)->parent_block();
        bound_is_invariant =
            bound_block != nullptr && !plan.loop.contains(bound_block) &&
            (bound_block == plan.preheader ||
             (dom.contains(bound_block) && dom.contains(plan.preheader) &&
              dom.dominates(bound_block, plan.preheader)));
    }
    if (!bound_is_invariant) { return false; }

    // Choose a power-of-two unroll factor (2 or 4 by default) under the
    // code-size budget including the scalar prologue copy.
    uint32_t factor = 0u;
    auto try_factor = [&](uint32_t candidate) noexcept {
        if (factor != 0u || candidate < 2u ||
            (candidate & (candidate - 1u)) != 0u) {
            return;
        }
        auto copies = static_cast<uint64_t>(candidate) + 1u;
        auto body = std::max<size_t>(plan.body_inst_count, 1u);
        auto needed = static_cast<uint64_t>(body) * copies;
        if (needed <= options.full_unroll_max_insts) {
            factor = candidate;
        }
    };
    try_factor(options.partial_unroll_factor);
    try_factor(2u);
    if (factor == 0u) { return false; }

    if (plan.has_convergent_ops &&
        !loop_exit_condition_is_uniform(def, plan)) {
        return false;
    }

    TripMaterializeContext dry_run{
        .module = module,
        .preheader = plan.preheader,
        .dom = &dom,
        .loop = &plan.loop,
        .type = type,
        .builder = nullptr};
    if (!can_materialize_trip_scev(plan.trip.symbolic_count, dry_run)) {
        return false;
    }
    auto *mask = make_integer_constant(module, type, factor - 1u);
    if (mask == nullptr) { return false; }

    // Mutate: materialize the trip count and remainder in the preheader.
    auto *preheader_term = plan.preheader->terminator();
    auto *preheader_anchor = preheader_term->prev();
    XIRBuilder preheader_builder;
    preheader_builder.set_insertion_point(preheader_anchor);
    TripMaterializeContext materialize_ctx{
        .module = module,
        .preheader = plan.preheader,
        .dom = &dom,
        .loop = &plan.loop,
        .type = type,
        .builder = &preheader_builder};
    auto collect_preheader_inserted = [&]() noexcept {
        luisa::vector<Instruction *> inserted;
        for (auto *inst = preheader_term->prev();
             inst != nullptr && inst != preheader_anchor;
             inst = inst->prev()) {
            if (inst->is_sentinel()) { break; }
            inserted.emplace_back(inst);
        }
        return inserted;
    };
    auto rollback_preheader = [&]() noexcept {
        auto inserted = collect_preheader_inserted();
        for (auto *inst : inserted) {
            if (inst->is_linked()) { static_cast<void>(inst->remove_self()); }
        }
    };
    auto *trip_value = materialize_trip_scev(
        plan.trip.symbolic_count, materialize_ctx);
    if (trip_value == nullptr || trip_value->type() != type) {
        rollback_preheader();
        return false;
    }
    auto *remainder = preheader_builder.call(
        type, ArithmeticOp::BINARY_BIT_AND, {trip_value, mask});

    // Scalar prologue loop executing `remainder` iterations.
    auto prologue = clone_loop_iteration(
        def, plan, HeaderTerminatorMode::SKIP);
    for (size_t i = 0u; i < plan.header_phis.size(); ++i) {
        auto &hpi = plan.header_phis[i];
        auto *dst_phi = prologue.header_phi_clones[i];
        if (dst_phi == nullptr) { continue; }
        dst_phi->add_incoming(hpi.pre_value, plan.preheader);
        dst_phi->add_incoming(
            prologue.resolve(hpi.latch_value), prologue.latch);
    }

    // Main unrolled loop iterations.
    auto U = static_cast<size_t>(factor);
    luisa::vector<IterationClone> main_iters;
    main_iters.reserve(U);
    for (size_t k = 0u; k < U; ++k) {
        auto header_mode = k == 0u ?
                               HeaderTerminatorMode::CLONE :
                               HeaderTerminatorMode::SKIP;
        auto iteration = clone_loop_iteration(def, plan, header_mode);
        for (size_t i = 0u; i < plan.header_phis.size(); ++i) {
            auto &hpi = plan.header_phis[i];
            auto *dst_phi = iteration.header_phi_clones[i];
            if (dst_phi == nullptr) { continue; }
            if (k == 0u) {
                dst_phi->add_incoming(
                    prologue.header_values[i], prologue.header);
            } else {
                dst_phi->add_incoming(
                    main_iters[k - 1u].resolve(hpi.latch_value),
                    main_iters[k - 1u].latch);
            }
        }
        main_iters.emplace_back(std::move(iteration));
    }
    for (size_t i = 0u; i < plan.header_phis.size(); ++i) {
        auto &hpi = plan.header_phis[i];
        auto *dst_phi = main_iters.front().header_phi_clones[i];
        if (dst_phi == nullptr) { continue; }
        dst_phi->add_incoming(
            main_iters.back().resolve(hpi.latch_value),
            main_iters.back().latch);
    }

    // Prologue loop: `while (i < remainder) { one iteration }`, then fall into
    // the unrolled main loop.
    auto *prologue_induction = prologue.resolve(
        plan.trip.induction_phi);
    auto *prologue_body = prologue.resolve_block(plan.body_entry);
    if (prologue_induction == nullptr || prologue_body == nullptr) {
        auto rollback_blocks = [&](auto &clone, luisa::vector<BasicBlock *> &blocks) noexcept {
            for (auto *src : plan.ordered_blocks) {
                if (auto *block = clone.resolve_block(src)) {
                    blocks.emplace_back(block);
                }
            }
        };
        luisa::vector<BasicBlock *> cloned_blocks;
        cloned_blocks.reserve(plan.ordered_blocks.size() *
                              (main_iters.size() + 1u));
        rollback_blocks(prologue, cloned_blocks);
        for (auto &iteration : main_iters) {
            rollback_blocks(iteration, cloned_blocks);
        }
        erase_loop_blocks(def, cloned_blocks);
        rollback_preheader();
        return false;
    }
    XIRBuilder prologue_header_builder;
    prologue_header_builder.set_insertion_point(prologue.header);
    auto *remainder_cmp = prologue_header_builder.call(
        Type::of<bool>(), ArithmeticOp::BINARY_LESS,
        {prologue_induction, remainder});
    prologue_header_builder.cond_br(
        remainder_cmp, prologue_body, main_iters.front().header);
    wire_unconditional_branch(prologue.latch, prologue.header);

    for (size_t k = 1u; k < U; ++k) {
        auto *body_clone = main_iters[k].resolve_block(plan.body_entry);
        LUISA_ASSERT(body_clone != nullptr,
                     "loop unroll lost the runtime body entry clone.");
        wire_unconditional_branch(main_iters[k].header, body_clone);
    }
    for (size_t k = 0u; k < U; ++k) {
        BasicBlock *target = (k + 1u < U) ?
                                 main_iters[k + 1u].header :
                                 main_iters.front().header;
        wire_unconditional_branch(main_iters[k].latch, target);
    }

    update_exit_phis_for_new_edge(
        plan, main_iters.front().header, main_iters.front());
    static_cast<BranchInst *>(preheader_term)->set_target_block(
        prologue.header);
    erase_loop_blocks(def, plan.ordered_blocks);
    ++info.runtime_unrolled_loop_count;
    // Neither the scalar prologue loop nor the unrolled main loop may be
    // re-unrolled within this pass run.
    skip_headers.emplace(prologue.header);
    skip_headers.emplace(main_iters.front().header);
    return true;
}

// ---------------------------------------------------------------------------
// Decision
// ---------------------------------------------------------------------------

[[nodiscard]] bool try_unroll_plan(
    FunctionDefinition *def, const LoopPlan &plan,
    const DomTree &dom, LoopUnrollOptions options,
    LoopUnrollInfo &info,
    luisa::unordered_set<BasicBlock *> &skip_headers) noexcept {
    // GPU register-pressure guard: never unroll when live-in plus loop-carried
    // 32-bit registers exceed the cap.
    if (plan.live_in_32b_regs > options.max_live_in_32b_regs) {
        return false;
    }
    if (skip_headers.contains(plan.header)) { return false; }

    auto is_constant_trip = plan.trip.is_known && plan.trip.is_constant;
    if (is_constant_trip) {
        uint64_t T = plan.trip.constant_count;
        auto full_fits = false;
        if (plan.kind == LoopShapeKind::SINGLE_BLOCK_HEADER_TESTED) {
            auto copies = T + 1u;
            if (T <= options.full_unroll_max_trip_count) {
                if (plan.body_inst_count == 0u) {
                    full_fits = copies <= options.full_unroll_max_insts;
                } else {
                    full_fits = copies <=
                                options.full_unroll_max_insts /
                                    plan.body_inst_count;
                }
            }
        } else if (T == 0u) {
            // Zero-trip header-tested loops collapse to a straight-line clone
            // of the header guard, which never grows code.
            full_fits = true;
        } else if (T <= options.full_unroll_max_trip_count) {
            if (plan.body_inst_count == 0u) {
                full_fits = T <= options.full_unroll_max_insts;
            } else {
                full_fits = T <= options.full_unroll_max_insts /
                                    plan.body_inst_count;
            }
        }
        if (options.enable_full_unroll && full_fits) {
            auto allow_full = true;
            if (options.enable_profitability_heuristic) {
                allow_full =
                    T <= 1u ||
                    plan.has_iv_indexed_local_alloca ||
                    (T <= 4u &&
                     T * static_cast<uint64_t>(plan.body_inst_count) <= 24u &&
                     plan.ordered_blocks.size() <= 2u &&
                     !plan.has_mem_or_heavy_ops);
            }
            if (allow_full) {
                unroll_full(def, plan, T, info);
                return true;
            }
        }

        // Partial unroll with a constant remainder peeled before the loop.
        if (options.enable_partial_unroll &&
            plan.induction_stride_is_unit &&
            plan.body_inst_count <= options.partial_unroll_max_body_insts &&
            options.partial_unroll_factor >= 2u) {
            auto allow_partial = true;
            if (options.enable_profitability_heuristic) {
                allow_partial =
                    T >= 32u &&
                    plan.body_inst_count <= 8u &&
                    plan.ordered_blocks.size() <= 2u &&
                    plan.live_in_32b_regs <= 12u &&
                    !plan.has_mem_or_heavy_ops &&
                    !plan.has_iv_indexed_local_alloca;
            }
            uint32_t factor = 0u;
            auto try_factor = [&](uint32_t candidate_factor) noexcept {
                if (!allow_partial || factor != 0u ||
                    candidate_factor < 2u || candidate_factor > T) {
                    return;
                }
                auto needed = static_cast<uint64_t>(plan.body_inst_count) *
                              static_cast<uint64_t>(candidate_factor);
                if (needed <= options.full_unroll_max_insts) {
                    factor = candidate_factor;
                }
            };
            try_factor(options.partial_unroll_factor);
            try_factor(2u);
            if (factor != 0u) {
                BasicBlock *new_header = nullptr;
                if (partial_unroll_impl(def, plan, T, factor, info,
                                        new_header)) {
                    if (new_header != nullptr) {
                        skip_headers.emplace(new_header);
                    }
                    return true;
                }
            }
        }
    } else if (options.enable_runtime_unroll &&
               plan.trip.is_known &&
               !plan.trip.is_constant &&
               plan.trip.symbolic_count != nullptr) {
        if (try_runtime_unroll_impl(def, plan, dom, options, info,
                                    skip_headers)) {
            return true;
        }
    }

    // Peeling.
    if (options.enable_peeling &&
        plan.body_inst_count <= options.partial_unroll_max_body_insts &&
        peeling_is_profitable(plan)) {
        if (plan.has_convergent_ops && !is_constant_trip &&
            !loop_exit_condition_is_uniform(def, plan)) {
            return false;
        }
        peel_first_iteration(def, plan, info);
        skip_headers.emplace(plan.header);
        return true;
    }
    return false;
}

[[nodiscard]] LoopUnrollInfo run_on_definition(
    FunctionDefinition *def, LoopUnrollOptions options) noexcept {
    LoopUnrollInfo info;
    if (def == nullptr || def->body_block() == nullptr) { return info; }
    if (contains_structured_control_flow(def) ||
        contains_coro_control_flow(def)) {
        return info;
    }
    if (!function_may_have_loops(def)) { return info; }
    luisa::unordered_set<BasicBlock *> skip_headers;
    auto max_steps = size_t{64u} + 16u * def->basic_blocks().count_size();
    for (size_t step = 0u; step < max_steps; ++step) {
        auto dom = compute_dom_tree(def);
        if (dom.root() == nullptr) { break; }
        auto loops = discover_natural_loops(def, dom);
        if (loops.empty()) { break; }
        SCEVAnalysis scev;
        auto analysis_info = scev.analyze(def);
        if (analysis_info.invalid_function_count != 0u) { break; }
        auto eligible_loop_count = size_t{0u};
        for (auto &loop : loops) {
            if (loop.header == nullptr ||
                skip_headers.contains(loop.header)) {
                continue;
            }
            auto has_nested = false;
            for (auto &other : loops) {
                if (&other == &loop) { continue; }
                if (other.header != loop.header &&
                    loop.contains(other.header)) {
                    has_nested = true;
                    break;
                }
            }
            if (!has_nested) { ++eligible_loop_count; }
        }
        auto mutated = false;
        for (auto &loop : loops) {
            if (loop.header == nullptr ||
                skip_headers.contains(loop.header)) {
                continue;
            }
            auto has_nested = false;
            for (auto &other : loops) {
                if (&other == &loop) { continue; }
                if (other.header != loop.header &&
                    loop.contains(other.header)) {
                    has_nested = true;
                    break;
                }
            }
            if (has_nested) { continue; }
            LoopPlan plan;
            if (!build_loop_plan(def, loop, dom, scev, plan)) { continue; }
            if (try_unroll_plan(def, plan, dom, options, info,
                                skip_headers)) {
                mutated = true;
                break;
            }
        }
        if (!mutated) { break; }
        // Any loop synthesized by partial/runtime unrolling is recorded in
        // skip_headers. If there was no other eligible loop in this epoch,
        // no candidate remains, so avoid a redundant full rebuild.
        if (eligible_loop_count <= 1u) { break; }
    }
    return info;
}

}// namespace loop_unroll_detail

LoopUnrollInfo loop_unroll_pass_run_on_function(
    Function *function, LoopUnrollOptions options) noexcept {
    if (function == nullptr) { return {}; }
    return loop_unroll_detail::run_on_definition(function->definition(), options);
}

LoopUnrollInfo loop_unroll_pass_run_on_module(
    Module *module, LoopUnrollOptions options, PassReport *report) noexcept {
    LoopUnrollInfo info;
    if (module != nullptr) {
        for (auto *function : module->function_list()) {
            if (function == nullptr) { continue; }
            auto function_info = loop_unroll_pass_run_on_function(
                function, options);
            info.fully_unrolled_loop_count +=
                function_info.fully_unrolled_loop_count;
            info.partially_unrolled_loop_count +=
                function_info.partially_unrolled_loop_count;
            info.peeled_loop_count += function_info.peeled_loop_count;
            info.runtime_unrolled_loop_count +=
                function_info.runtime_unrolled_loop_count;
        }
    }
    if (report != nullptr) {
        report->set("fully_unrolled_loop_count",
                    info.fully_unrolled_loop_count);
        report->set("partially_unrolled_loop_count",
                    info.partially_unrolled_loop_count);
        report->set("peeled_loop_count", info.peeled_loop_count);
        report->set("runtime_unrolled_loop_count",
                    info.runtime_unrolled_loop_count);
    }
    return info;
}

}// namespace luisa::compute::xir
