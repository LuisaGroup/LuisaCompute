#include "cost_model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// glslang's SPIRV/SpvBuilder.h includes its bundled
// NonSemanticShaderDebugInfo.h *inside namespace spv*, which sets the shared
// header guard without declaring the global enum that SPIRV-Tools' internal
// headers expect.  Re-open the real spirv-headers copy in the global namespace.
#ifdef SPIRV_UNIFIED1_NonSemanticShaderDebugInfo_H_
#undef SPIRV_UNIFIED1_NonSemanticShaderDebugInfo_H_
#endif
#include <spirv/unified1/NonSemanticShaderDebugInfo.h>
#include <source/opt/build_module.h>
#include <source/opt/decoration_manager.h>
#include <source/opt/def_use_manager.h>
#include <source/opt/instruction.h>
#include <source/opt/ir_context.h>
#include <source/opt/loop_descriptor.h>
#include <source/opt/register_pressure.h>
#include <source/opt/type_manager.h>
#include <source/opt/types.h>
#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/spirv.hpp11>

namespace lc::spirv::cost_detail {

using namespace spvtools::opt;

static bool is_float_type(const analysis::Type *t) noexcept {
    return t != nullptr && t->AsFloat() != nullptr;
}
static bool is_half_type(const analysis::Type *t) noexcept {
    auto *f = t ? t->AsFloat() : nullptr;
    return f != nullptr && f->width() == 16u;
}
static bool is_double_type(const analysis::Type *t) noexcept {
    auto *f = t ? t->AsFloat() : nullptr;
    return f != nullptr && f->width() == 64u;
}
static bool is_int_type(const analysis::Type *t) noexcept {
    return t != nullptr && t->AsInteger() != nullptr;
}
static bool is_bool_type(const analysis::Type *t) noexcept {
    return t != nullptr && t->AsBool() != nullptr;
}
static const analysis::Type *unwrap_type(const analysis::Type *t) noexcept {
    if (auto *v = t ? t->AsVector() : nullptr) { return v->element_type(); }
    if (auto *m = t ? t->AsMatrix() : nullptr) {
        auto *col = m->element_type();
        if (auto *v = col ? col->AsVector() : nullptr) { return v->element_type(); }
        return col;
    }
    return t;
}
static double type_lanes(const analysis::Type *t) noexcept {
    if (t == nullptr) { return 1.0; }
    if (auto *v = t->AsVector()) { return static_cast<double>(v->element_count()); }
    if (auto *m = t->AsMatrix()) {
        auto *col = m->element_type();
        auto rows = col != nullptr && col->AsVector() != nullptr ?
                        col->AsVector()->element_count() :
                        1u;
        return static_cast<double>(m->element_count()) * static_cast<double>(rows);
    }
    return 1.0;
}
static uint64_t type_size_bytes(const analysis::Type *t) noexcept {
    if (t == nullptr) { return 0u; }
    if (auto *f = t->AsFloat()) { return (f->width() + 7u) / 8u; }
    if (auto *i = t->AsInteger()) { return (i->width() + 7u) / 8u; }
    if (t->AsBool() != nullptr) { return 1u; }
    if (auto *v = t->AsVector()) { return type_size_bytes(v->element_type()) * v->element_count(); }
    if (auto *m = t->AsMatrix()) { return type_size_bytes(m->element_type()) * m->element_count(); }
    if (auto *a = t->AsArray()) {
        uint64_t length = 1u;
        const auto &words = a->length_info().words;
        if (words.size() > 1u) { length = words[1]; }
        else if (words.size() == 1u) { length = words[0]; }
        return type_size_bytes(a->element_type()) * length;
    }
    if (t->AsPointer() != nullptr) { return 8u; }
    if (auto *s = t->AsStruct()) {
        uint64_t total = 0u;
        for (auto *m : s->element_types()) { total += type_size_bytes(m); }
        return total;
    }
    return 1u;
}
static uint32_t type_slots(const analysis::Type *t) noexcept {
    auto bytes = type_size_bytes(t);
    auto slots = static_cast<uint32_t>((bytes + 3u) / 4u);
    return slots == 0u ? 1u : slots;
}

static const analysis::Type *id_type(IRContext *context, uint32_t id) noexcept {
    if (id == 0u) { return nullptr; }
    auto *def = context->get_def_use_mgr()->GetDef(id);
    if (def == nullptr || !def->HasResultId() || def->type_id() == 0u) { return nullptr; }
    return context->get_type_mgr()->GetType(def->type_id());
}
static const analysis::Type *operand_type(IRContext *context, const Instruction &inst, uint32_t operand_index = 0u) noexcept {
    if (operand_index >= inst.NumInOperands()) { return nullptr; }
    const auto &op = inst.GetInOperand(operand_index);
    if (op.type == SPV_OPERAND_TYPE_ID) {
        return id_type(context, op.words.empty() ? 0u : op.words[0]);
    }
    return nullptr;
}
static bool is_const_inst(const Instruction *inst) noexcept {
    if (inst == nullptr) { return false; }
    auto op = inst->opcode();
    return op == spv::Op::OpConstant || op == spv::Op::OpSpecConstant ||
           op == spv::Op::OpConstantTrue || op == spv::Op::OpConstantFalse ||
           op == spv::Op::OpConstantComposite || op == spv::Op::OpConstantNull;
}
static bool is_const_id(IRContext *context, uint32_t id) noexcept {
    return is_const_inst(context->get_def_use_mgr()->GetDef(id));
}
static bool get_int_const(IRContext *context, uint32_t id, int64_t &out) noexcept {
    auto *def = context->get_def_use_mgr()->GetDef(id);
    if (def == nullptr || (def->opcode() != spv::Op::OpConstant && def->opcode() != spv::Op::OpSpecConstant)) {
        return false;
    }
    if (def->NumInOperands() < 1u) { return false; }
    const auto &op = def->GetInOperand(0);
    if (op.words.empty()) { return false; }
    auto *type = id_type(context, id);
    auto *itype = type ? type->AsInteger() : nullptr;
    uint64_t value = op.words[0];
    if (op.words.size() > 1u) { value |= static_cast<uint64_t>(op.words[1]) << 32u; }
    if (itype != nullptr && itype->IsSigned() && itype->width() <= 32u) {
        out = static_cast<int32_t>(static_cast<uint32_t>(value));
    } else if (itype != nullptr && itype->IsSigned() && itype->width() == 64u) {
        out = static_cast<int64_t>(value);
    } else {
        out = static_cast<int64_t>(value);
    }
    return true;
}

static bool is_pure_op(spv::Op op) noexcept {
    switch (op) {
        case spv::Op::OpFAdd:
        case spv::Op::OpFSub:
        case spv::Op::OpFMul:
        case spv::Op::OpFDiv:
        case spv::Op::OpFRem:
        case spv::Op::OpFMod:
        case spv::Op::OpFNegate:
        case spv::Op::OpFmaKHR:
        case spv::Op::OpFOrdEqual:
        case spv::Op::OpFUnordEqual:
        case spv::Op::OpFOrdNotEqual:
        case spv::Op::OpFUnordNotEqual:
        case spv::Op::OpFOrdLessThan:
        case spv::Op::OpFUnordLessThan:
        case spv::Op::OpFOrdGreaterThan:
        case spv::Op::OpFUnordGreaterThan:
        case spv::Op::OpFOrdLessThanEqual:
        case spv::Op::OpFUnordLessThanEqual:
        case spv::Op::OpFOrdGreaterThanEqual:
        case spv::Op::OpFUnordGreaterThanEqual:
        case spv::Op::OpIAdd:
        case spv::Op::OpISub:
        case spv::Op::OpIMul:
        case spv::Op::OpUDiv:
        case spv::Op::OpSDiv:
        case spv::Op::OpUMod:
        case spv::Op::OpSRem:
        case spv::Op::OpSMod:
        case spv::Op::OpSMulExtended:
        case spv::Op::OpUMulExtended:
        case spv::Op::OpBitwiseAnd:
        case spv::Op::OpBitwiseOr:
        case spv::Op::OpBitwiseXor:
        case spv::Op::OpNot:
        case spv::Op::OpShiftLeftLogical:
        case spv::Op::OpShiftRightLogical:
        case spv::Op::OpShiftRightArithmetic:
        case spv::Op::OpBitFieldSExtract:
        case spv::Op::OpBitFieldUExtract:
        case spv::Op::OpBitFieldInsert:
        case spv::Op::OpBitReverse:
        case spv::Op::OpBitCount:
        case spv::Op::OpIEqual:
        case spv::Op::OpINotEqual:
        case spv::Op::OpULessThan:
        case spv::Op::OpSLessThan:
        case spv::Op::OpUGreaterThan:
        case spv::Op::OpSGreaterThan:
        case spv::Op::OpULessThanEqual:
        case spv::Op::OpSLessThanEqual:
        case spv::Op::OpUGreaterThanEqual:
        case spv::Op::OpSGreaterThanEqual:
        case spv::Op::OpLogicalEqual:
        case spv::Op::OpLogicalNotEqual:
        case spv::Op::OpLogicalOr:
        case spv::Op::OpLogicalAnd:
        case spv::Op::OpLogicalNot:
        case spv::Op::OpSelect:
        case spv::Op::OpDot:
        case spv::Op::OpMatrixTimesScalar:
        case spv::Op::OpMatrixTimesVector:
        case spv::Op::OpVectorTimesMatrix:
        case spv::Op::OpMatrixTimesMatrix:
        case spv::Op::OpOuterProduct:
        case spv::Op::OpTranspose:
        case spv::Op::OpSDot:
        case spv::Op::OpUDot:
        case spv::Op::OpSUDot:
        case spv::Op::OpSDotAccSat:
        case spv::Op::OpUDotAccSat:
        case spv::Op::OpSUDotAccSat:
        case spv::Op::OpVectorShuffle:
        case spv::Op::OpCompositeExtract:
        case spv::Op::OpCompositeInsert:
        case spv::Op::OpCompositeConstruct:
        case spv::Op::OpVectorExtractDynamic:
        case spv::Op::OpVectorInsertDynamic:
        case spv::Op::OpCopyObject:
        case spv::Op::OpConvertFToU:
        case spv::Op::OpConvertFToS:
        case spv::Op::OpConvertSToF:
        case spv::Op::OpConvertUToF:
        case spv::Op::OpUConvert:
        case spv::Op::OpSConvert:
        case spv::Op::OpFConvert:
        case spv::Op::OpQuantizeToF16:
        case spv::Op::OpBitcast:
        case spv::Op::OpExtInst:
            return true;
        default:
            return false;
    }
}

static bool is_fp_cmp(spv::Op op) noexcept {
    switch (op) {
        case spv::Op::OpFOrdEqual:
        case spv::Op::OpFUnordEqual:
        case spv::Op::OpFOrdNotEqual:
        case spv::Op::OpFUnordNotEqual:
        case spv::Op::OpFOrdLessThan:
        case spv::Op::OpFUnordLessThan:
        case spv::Op::OpFOrdGreaterThan:
        case spv::Op::OpFUnordGreaterThan:
        case spv::Op::OpFOrdLessThanEqual:
        case spv::Op::OpFUnordLessThanEqual:
        case spv::Op::OpFOrdGreaterThanEqual:
        case spv::Op::OpFUnordGreaterThanEqual:
            return true;
        default:
            return false;
    }
}
static bool is_int_cmp(spv::Op op) noexcept {
    switch (op) {
        case spv::Op::OpIEqual:
        case spv::Op::OpINotEqual:
        case spv::Op::OpULessThan:
        case spv::Op::OpSLessThan:
        case spv::Op::OpUGreaterThan:
        case spv::Op::OpSGreaterThan:
        case spv::Op::OpULessThanEqual:
        case spv::Op::OpSLessThanEqual:
        case spv::Op::OpUGreaterThanEqual:
        case spv::Op::OpSGreaterThanEqual:
        case spv::Op::OpLogicalEqual:
        case spv::Op::OpLogicalNotEqual:
        case spv::Op::OpLogicalOr:
        case spv::Op::OpLogicalAnd:
        case spv::Op::OpLogicalNot:
            return true;
        default:
            return false;
    }
}

[[maybe_unused]] static double baseline_weight(uint32_t cls) noexcept {
    switch (cls) {
        case 0: return 1.0;
        case 1: return 1.0;
        case 2: return 4.0;
        case 3: return 10.0;
        case 4: return 0.5;
        case 5: return 0.5;
        case 6: return 2.0;
        case 7: return 2.0;
        case 8: return 16.0;
        case 9: return 16.0;
        case 10: return 32.0;
        case 11: return 32.0;
        case 12: return 0.5;
        case 13: return 1.0;
        case 14: return 8.0;
        case 15: return 1.0;
        case 16: return 1.5;
        case 17: return 14.0;
        case 18: return 2.0;
        case 19: return 4.0;
        case 20: return 32.0;
        case 21: return 4.0;
        case 22: return 6.0;
        case 23: return 12.0;
        case 24: return 64.0;
        case 25: return 1.0;
        case 26: return 0.5;
        case 27: return 1.0;
        case 28: return 4.0;
        case 29: return 0.5;
        case 30: return 1.0;
        case 31: return 0.0;
        case 32: return 0.125;
    }
    return 0.0;
}

enum : uint32_t {
    kFp32Simple = 0, kFp32Fma = 1, kFp32DivFast = 2, kFp32DivStrict = 3,
    kFp16Simple = 4, kFp16Fma = 5, kFp16Div = 6, kFp16Sfu = 7,
    kFp64Simple = 8, kFp64Fma = 9, kFp64Div = 10, kFp64Sfu = 11,
    kInt16Simple = 12, kInt16Mul = 13, kInt16DivRem = 14,
    kInt32Simple = 15, kInt32Mul = 16, kInt32DivRem = 17,
    kInt64Simple = 18, kInt64Mul = 19, kInt64DivRem = 20,
    kSfuFp32 = 21, kCompoundFp16 = 22, kCompoundFp32 = 23, kCompoundFp64 = 24,
    kPackedDot = 25, kConvFp16 = 26, kConvFp32 = 27, kConvFp64 = 28,
    kConvInt32 = 29, kConvInt64 = 30, kBitcastNoop = 31, kShuffleExtract = 32,
};

struct FunctionCtx {
    IRContext *context;
    const SpirvCostAnalyzeOptions &options;
    lc::cost::StageCostReport &report;
    std::unordered_map<uint32_t, bool> uniform;
    std::unordered_map<uint32_t, uint32_t> block_of_id;
    std::unordered_map<uint32_t, BasicBlock *> id_to_block;
    std::unordered_map<uint32_t, uint32_t> loop_depth;
    std::unordered_map<uint32_t, double> block_weight;
    std::unordered_map<uint32_t, double> block_static;
    std::unordered_map<uint32_t, uint32_t> block_peak;
    std::unordered_map<uint32_t, uint32_t> block_invariant;
    std::unordered_set<uint32_t> dynamic_local_vars;
    std::vector<std::pair<uint32_t, uint64_t>> small_local_vars;
    uint32_t next_loop_id;
    lc::cost::CostTableWeights weights;
};

static double record_op(FunctionCtx &ctx, uint32_t block_id, uint32_t cls, double lanes,
                        bool uniform, double weight) noexcept {
    if (!(lanes > 0.0)) { return 0.0; }
    auto &alu = ctx.report.alu;
    switch (cls) {
        case kFp32Simple: alu.fp32_simple_ops += lanes; break;
        case kFp32Fma: alu.fp32_fma_ops += lanes; break;
        case kFp32DivFast:
        case kFp32DivStrict: alu.fp32_div_ops += lanes; break;
        case kFp16Simple:
        case kFp16Fma:
        case kFp16Div:
        case kFp16Sfu: alu.fp16_ops += lanes; break;
        case kFp64Simple:
        case kFp64Fma:
        case kFp64Div:
        case kFp64Sfu: alu.fp64_ops += lanes; break;
        case kInt16Simple:
        case kInt32Simple: alu.int32_simple_ops += lanes; break;
        case kInt16Mul:
        case kInt32Mul: alu.int32_mul_ops += lanes; break;
        case kInt16DivRem:
        case kInt32DivRem: alu.int32_div_rem_ops += lanes; break;
        case kInt64Simple:
        case kInt64Mul:
        case kInt64DivRem: alu.int64_ops += lanes; break;
        case kSfuFp32: alu.sfu_ops += lanes; break;
        case kCompoundFp16:
        case kCompoundFp32:
        case kCompoundFp64: alu.compound_math_ops += lanes; break;
        case kPackedDot: alu.packed_dot_ops += lanes; break;
        case kConvFp16:
        case kConvFp32:
        case kConvFp64:
        case kConvInt32:
        case kConvInt64: alu.conv_ops += lanes; break;
        case kShuffleExtract: alu.shuffle_extract_ops += lanes; break;
        case kBitcastNoop: break;
        default: break;
    }
    auto weight_value = lc::cost::op_class_weight(ctx.weights, static_cast<lc::cost::AluOpClass>(cls));
    auto static_cost = weight_value * lanes;
    auto dynamic_cost = static_cost * weight;
    alu.static_alu_cycles += static_cost;
    alu.dynamic_alu_cycles += dynamic_cost;
    if (uniform) { alu.uniform_alu_cycles += dynamic_cost * ctx.weights.uniform_discount; }
    else { alu.divergent_alu_cycles += dynamic_cost; }
    ctx.block_static[block_id] += static_cost;
    return static_cost;
}

static uint32_t class_for_simple(const analysis::Type *t) noexcept {
    if (is_half_type(t)) { return kFp16Simple; }
    if (is_double_type(t)) { return kFp64Simple; }
    if (is_int_type(t)) {
        auto w = t->AsInteger()->width();
        if (w > 32u) { return kInt64Simple; }
        if (w <= 16u) { return kInt16Simple; }
        return kInt32Simple;
    }
    return kFp32Simple;
}
static uint32_t class_for_mul(const analysis::Type *t) noexcept {
    if (is_half_type(t)) { return kFp16Simple; }
    if (is_double_type(t)) { return kFp64Simple; }
    if (is_int_type(t)) {
        auto w = t->AsInteger()->width();
        if (w > 32u) { return kInt64Mul; }
        if (w <= 16u) { return kInt16Mul; }
        return kInt32Mul;
    }
    return kFp32Simple;
}
static uint32_t class_for_div(const analysis::Type *t, bool fast_math) noexcept {
    if (is_half_type(t)) { return kFp16Div; }
    if (is_double_type(t)) { return kFp64Div; }
    if (is_int_type(t)) {
        auto w = t->AsInteger()->width();
        if (w > 32u) { return kInt64DivRem; }
        if (w <= 16u) { return kInt16DivRem; }
        return kInt32DivRem;
    }
    return fast_math ? kFp32DivFast : kFp32DivStrict;
}
static uint32_t class_for_fma(const analysis::Type *t) noexcept {
    if (is_half_type(t)) { return kFp16Fma; }
    if (is_double_type(t)) { return kFp64Fma; }
    return kFp32Fma;
}
static uint32_t class_for_sfu(const analysis::Type *t) noexcept {
    if (is_half_type(t)) { return kFp16Sfu; }
    if (is_double_type(t)) { return kFp64Sfu; }
    return kSfuFp32;
}
static uint32_t class_for_compound(const analysis::Type *t) noexcept {
    if (is_half_type(t)) { return kCompoundFp16; }
    if (is_double_type(t)) { return kCompoundFp64; }
    return kCompoundFp32;
}
static uint32_t class_for_conv(const analysis::Type *t) noexcept {
    auto *s = unwrap_type(t);
    if (s != nullptr && is_float_type(s)) {
        if (is_half_type(s)) { return kConvFp16; }
        if (is_double_type(s)) { return kConvFp64; }
        return kConvFp32;
    }
    if (s != nullptr && is_int_type(s) && s->AsInteger()->width() > 32u) { return kConvInt64; }
    return kConvInt32;
}

// True only when `src -> mid -> src` is an exact, information-preserving
// roundtrip: same value category (float or int) and a strictly wider
// intermediate width. f32->s32->f32 rounds and f64->f32->f64 loses precision;
// neither is a redundant cast roundtrip.
static bool is_lossless_cast_widening(const analysis::Type *src,
                                      const analysis::Type *mid) noexcept {
    auto *s = unwrap_type(src);
    auto *m = unwrap_type(mid);
    if (s == nullptr || m == nullptr) { return false; }
    uint32_t s_bits = 0u;
    uint32_t m_bits = 0u;
    bool s_float = false;
    bool m_float = false;
    if (auto *f = s->AsFloat()) {
        s_float = true;
        s_bits = f->width();
    } else if (auto *i = s->AsInteger()) {
        s_bits = i->width();
    }
    if (auto *f = m->AsFloat()) {
        m_float = true;
        m_bits = f->width();
    } else if (auto *i = m->AsInteger()) {
        m_bits = i->width();
    }
    if (s_bits == 0u || m_bits == 0u) { return false; }
    return s_float == m_float && m_bits > s_bits;
}

static spv::StorageClass pointer_storage_class(IRContext *context, uint32_t pointer_id) noexcept {
    auto *type = id_type(context, pointer_id);
    if (type != nullptr) {
        if (auto *p = type->AsPointer()) { return p->storage_class(); }
    }
    auto *def = context->get_def_use_mgr()->GetDef(pointer_id);
    if (def != nullptr && (def->opcode() == spv::Op::OpAccessChain ||
                           def->opcode() == spv::Op::OpInBoundsAccessChain ||
                           def->opcode() == spv::Op::OpPtrAccessChain)) {
        if (def->NumInOperands() > 0u) {
            return pointer_storage_class(context, def->GetSingleWordInOperand(0));
        }
    }
    if (def != nullptr && def->opcode() == spv::Op::OpVariable && def->NumInOperands() > 0u) {
        return static_cast<spv::StorageClass>(def->GetSingleWordInOperand(0));
    }
    return spv::StorageClass::Max;
}

// Traces an access chain / copy chain back to its root OpVariable result id.
static uint32_t pointer_root_variable(IRContext *context, uint32_t pointer_id) noexcept {
    auto *def_use = context->get_def_use_mgr();
    uint32_t id = pointer_id;
    for (uint32_t guard = 0u; guard < 64u; ++guard) {
        auto *def = def_use->GetDef(id);
        if (def == nullptr) { return 0u; }
        switch (def->opcode()) {
            case spv::Op::OpVariable:
                return def->result_id();
            case spv::Op::OpAccessChain:
            case spv::Op::OpInBoundsAccessChain:
            case spv::Op::OpPtrAccessChain:
            case spv::Op::OpCopyObject:
            case spv::Op::OpBitcast:
                if (def->NumInOperands() > 0u) {
                    id = def->GetSingleWordInOperand(0);
                    continue;
                }
                return 0u;
            default:
                return 0u;
        }
    }
    return 0u;
}

// Module-level facts collected from the raw SPIR-V words: debug names (OpName)
// and entry-point function ids. OpName survives the backend optimizer (the
// `compute` preset keeps debug names), so backend-owned variables such as
// `_Global` and `_indirect_dispatch_source` remain identifiable after
// optimization without changing the emitted binary.
struct SpirvModuleInfo {
    std::unordered_map<uint32_t, std::string> debug_names;
    std::unordered_set<uint32_t> entry_functions;
};

static SpirvModuleInfo scan_spirv_module_info(luisa::span<const uint32_t> words) noexcept {
    SpirvModuleInfo info;
    if (words.size() < 5u) { return info; }
    size_t i = 5u;
    while (i + 1u < words.size()) {
        uint32_t first = words[i];
        uint32_t wc = first >> 16u;
        uint32_t op = first & 0xffffu;
        if (wc == 0u || i + wc > words.size()) { break; }
        if (op == static_cast<uint32_t>(spv::Op::OpName) && wc >= 3u) {
            uint32_t id = words[i + 1u];
            std::string name;
            bool done = false;
            for (uint32_t w = 2u; w < wc && !done; ++w) {
                uint32_t word = words[i + w];
                for (int b = 0; b < 4; ++b) {
                    char c = static_cast<char>((word >> (b * 8)) & 0xffu);
                    if (c == '\0') {
                        done = true;
                        break;
                    }
                    name.push_back(c);
                }
            }
            info.debug_names[id] = std::move(name);
        } else if (op == static_cast<uint32_t>(spv::Op::OpEntryPoint) && wc >= 3u) {
            info.entry_functions.insert(words[i + 2u]);
        }
        i += wc;
    }
    return info;
}

static spv::Op swap_spv_cmp(spv::Op op) noexcept {
    switch (op) {
        case spv::Op::OpSLessThan: return spv::Op::OpSGreaterThan;
        case spv::Op::OpSGreaterThan: return spv::Op::OpSLessThan;
        case spv::Op::OpSLessThanEqual: return spv::Op::OpSGreaterThanEqual;
        case spv::Op::OpSGreaterThanEqual: return spv::Op::OpSLessThanEqual;
        case spv::Op::OpULessThan: return spv::Op::OpUGreaterThan;
        case spv::Op::OpUGreaterThan: return spv::Op::OpULessThan;
        case spv::Op::OpULessThanEqual: return spv::Op::OpUGreaterThanEqual;
        case spv::Op::OpUGreaterThanEqual: return spv::Op::OpULessThanEqual;
        default: return op;
    }
}

static spv::Op invert_spv_cmp(spv::Op op) noexcept {
    switch (op) {
        case spv::Op::OpSLessThan: return spv::Op::OpSGreaterThanEqual;
        case spv::Op::OpSGreaterThan: return spv::Op::OpSLessThanEqual;
        case spv::Op::OpSLessThanEqual: return spv::Op::OpSGreaterThan;
        case spv::Op::OpSGreaterThanEqual: return spv::Op::OpSLessThan;
        case spv::Op::OpULessThan: return spv::Op::OpUGreaterThanEqual;
        case spv::Op::OpUGreaterThan: return spv::Op::OpULessThanEqual;
        case spv::Op::OpULessThanEqual: return spv::Op::OpUGreaterThan;
        case spv::Op::OpUGreaterThanEqual: return spv::Op::OpULessThan;
        case spv::Op::OpIEqual: return spv::Op::OpINotEqual;
        case spv::Op::OpINotEqual: return spv::Op::OpIEqual;
        default: return op;
    }
}

static bool compute_spv_counted_trip(spv::Op cmp_op,
                                     int64_t start,
                                     int64_t step,
                                     int64_t bound,
                                     bool post_test,
                                     bool compared_is_next,
                                     uint64_t &trip_out) noexcept {
    if (step == 0) { return false; }
    auto ceil_div = [](int64_t a, int64_t b) noexcept -> int64_t {
        return a <= 0 ? 0 : (a + b - 1) / b;
    };
    auto count_pre = [&](int64_t s, int64_t &out) noexcept -> bool {
        switch (cmp_op) {
            case spv::Op::OpSLessThan:
            case spv::Op::OpULessThan:
                if (step > 0) {
                    out = s < bound ? ceil_div(bound - s, step) : 0;
                    return true;
                }
                return false;
            case spv::Op::OpSLessThanEqual:
            case spv::Op::OpULessThanEqual:
                if (step > 0) {
                    out = s <= bound ? (bound - s) / step + 1 : 0;
                    return true;
                }
                return false;
            case spv::Op::OpSGreaterThan:
            case spv::Op::OpUGreaterThan:
                if (step < 0) {
                    out = s > bound ? ceil_div(s - bound, -step) : 0;
                    return true;
                }
                return false;
            case spv::Op::OpSGreaterThanEqual:
            case spv::Op::OpUGreaterThanEqual:
                if (step < 0) {
                    out = s >= bound ? (s - bound) / (-step) + 1 : 0;
                    return true;
                }
                return false;
            case spv::Op::OpINotEqual:
                if (step > 0 && bound >= s && ((bound - s) % step) == 0) {
                    out = (bound - s) / step;
                    return true;
                }
                if (step < 0 && s >= bound && ((s - bound) % (-step)) == 0) {
                    out = (s - bound) / (-step);
                    return true;
                }
                return false;
            case spv::Op::OpIEqual:
                out = (s == bound) ? 1 : 0;
                return true;
            default:
                return false;
        }
    };
    int64_t count = 0;
    if (compared_is_next) {
        int64_t rem = 0;
        if (!count_pre(start + step, rem)) { return false; }
        count = 1 + rem;
    } else if (post_test) {
        int64_t rem = 0;
        if (!count_pre(start, rem)) { return false; }
        count = 1 + rem;
    } else {
        if (!count_pre(start, count)) { return false; }
    }
    trip_out = static_cast<uint64_t>(std::max<int64_t>(0, count));
    return true;
}

static bool detect_loop_trip(IRContext *context, const Loop &loop, uint64_t &trip_out) noexcept {
    trip_out = 0u;
    auto *header = loop.GetHeaderBlock();
    if (header == nullptr) { return false; }
    auto *def_use = context->get_def_use_mgr();

    // Collect candidate exiting blocks: header first, then continue block, then
    // any loop block with a conditional branch exiting the loop.
    std::vector<const BasicBlock *> exiting_blocks;
    auto push_unique = [&](const BasicBlock *bb) {
        if (bb == nullptr) { return; }
        for (auto *existing : exiting_blocks) {
            if (existing == bb) { return; }
        }
        exiting_blocks.push_back(bb);
    };
    push_unique(header);
    if (auto *merge = header->GetLoopMergeInst(); merge != nullptr && merge->NumInOperands() >= 2u) {
        auto continue_id = merge->GetSingleWordInOperand(1);
        push_unique(context->get_instr_block(continue_id));
    }
    for (auto bb_id : loop.GetBlocks()) {
        auto *bb = context->get_instr_block(bb_id);
        if (bb == nullptr) { continue; }
        auto *term = bb->terminator();
        if (term != nullptr && term->opcode() == spv::Op::OpBranchConditional && term->NumInOperands() >= 3u) {
            auto t_id = term->GetSingleWordInOperand(1);
            auto f_id = term->GetSingleWordInOperand(2);
            if (loop.IsInsideLoop(t_id) != loop.IsInsideLoop(f_id)) {
                push_unique(bb);
            }
        }
    }

    // Collect induction PHI candidates in the header: (phi_id, iv_next_id, start, step).
    struct IvCandidate {
        uint32_t phi_id{0u};
        uint32_t iv_next_id{0u};
        int64_t start{0};
        int64_t step{0};
    };
    std::vector<IvCandidate> ivs;
    for (auto &inst : *header) {
        if (inst.opcode() != spv::Op::OpPhi) { continue; }
        auto phi_id = inst.result_id();
        auto *ty = id_type(context, phi_id);
        if (ty == nullptr || ty->AsInteger() == nullptr) { continue; }
        bool have_start = false;
        int64_t start = 0;
        bool bad_outside = false;
        bool have_step = false;
        int64_t step = 0;
        uint32_t iv_next_id = 0u;
        for (auto i = 0u; i + 1u < inst.NumInOperands(); i += 2u) {
            auto val_id = inst.GetSingleWordInOperand(i);
            auto pred_id = inst.GetSingleWordInOperand(i + 1u);
            if (!loop.IsInsideLoop(pred_id)) {
                int64_t v = 0;
                if (get_int_const(context, val_id, v)) {
                    if (!have_start) {
                        start = v;
                        have_start = true;
                    } else if (start != v) {
                        bad_outside = true;
                    }
                } else {
                    bad_outside = true;
                }
            } else if (!have_step) {
                auto *upd = def_use->GetDef(val_id);
                if (upd != nullptr && upd->NumInOperands() >= 2u) {
                    auto x = upd->GetSingleWordInOperand(0);
                    auto y = upd->GetSingleWordInOperand(1);
                    if (upd->opcode() == spv::Op::OpIAdd) {
                        if (x == phi_id && get_int_const(context, y, step)) {
                            have_step = true;
                            iv_next_id = val_id;
                        } else if (y == phi_id && get_int_const(context, x, step)) {
                            have_step = true;
                            iv_next_id = val_id;
                        }
                    } else if (upd->opcode() == spv::Op::OpISub) {
                        int64_t sub_c = 0;
                        if (x == phi_id && get_int_const(context, y, sub_c)) {
                            step = -sub_c;
                            have_step = true;
                            iv_next_id = val_id;
                        }
                    }
                }
            }
        }
        if (have_start && !bad_outside && have_step && step != 0) {
            ivs.push_back(IvCandidate{phi_id, iv_next_id, start, step});
        }
    }
    if (ivs.empty()) { return false; }

    for (auto *exiting : exiting_blocks) {
        auto *term = exiting->terminator();
        if (term == nullptr || term->opcode() != spv::Op::OpBranchConditional || term->NumInOperands() < 3u) {
            continue;
        }
        auto t_id = term->GetSingleWordInOperand(1);
        auto f_id = term->GetSingleWordInOperand(2);
        bool t_in = loop.IsInsideLoop(t_id);
        bool f_in = loop.IsInsideLoop(f_id);
        if (t_in == f_in) { continue; }
        bool invert = !t_in;

        auto cond_id = term->GetSingleWordInOperand(0);
        auto *cond = def_use->GetDef(cond_id);
        while (cond != nullptr && cond->opcode() == spv::Op::OpLogicalNot && cond->NumInOperands() >= 1u) {
            invert = !invert;
            cond = def_use->GetDef(cond->GetSingleWordInOperand(0));
        }
        if (cond == nullptr || cond->NumInOperands() < 2u) { continue; }
        auto cmp_op = cond->opcode();
        if (cmp_op != spv::Op::OpSLessThan && cmp_op != spv::Op::OpSLessThanEqual &&
            cmp_op != spv::Op::OpSGreaterThan && cmp_op != spv::Op::OpSGreaterThanEqual &&
            cmp_op != spv::Op::OpULessThan && cmp_op != spv::Op::OpULessThanEqual &&
            cmp_op != spv::Op::OpUGreaterThan && cmp_op != spv::Op::OpUGreaterThanEqual &&
            cmp_op != spv::Op::OpIEqual && cmp_op != spv::Op::OpINotEqual) {
            continue;
        }
        auto a = cond->GetSingleWordInOperand(0);
        auto b = cond->GetSingleWordInOperand(1);
        for (const auto &iv : ivs) {
            bool lhs_is_tested = false;
            bool compared_is_next = false;
            int64_t bound = 0;
            if (a == iv.phi_id && get_int_const(context, b, bound)) {
                lhs_is_tested = true;
                compared_is_next = false;
            } else if (b == iv.phi_id && get_int_const(context, a, bound)) {
                lhs_is_tested = false;
                compared_is_next = false;
            } else if (a == iv.iv_next_id && get_int_const(context, b, bound)) {
                lhs_is_tested = true;
                compared_is_next = true;
            } else if (b == iv.iv_next_id && get_int_const(context, a, bound)) {
                lhs_is_tested = false;
                compared_is_next = true;
            } else {
                continue;
            }
            auto norm_cmp = cmp_op;
            if (!lhs_is_tested) { norm_cmp = swap_spv_cmp(norm_cmp); }
            if (invert) { norm_cmp = invert_spv_cmp(norm_cmp); }
            bool post_test = (exiting != header);
            if (compute_spv_counted_trip(norm_cmp, iv.start, iv.step, bound,
                                         post_test, compared_is_next, trip_out)) {
                return true;
            }
        }
    }
    return false;
}

static void analyze_function(IRContext *context, spvtools::opt::Function &fn, FunctionCtx &ctx,
                             const SpirvModuleInfo &module_info, bool is_entry_function) noexcept {
    auto *type_mgr = context->get_type_mgr();
    auto *def_use = context->get_def_use_mgr();
    auto *dec_mgr = context->get_decoration_mgr();
    auto &report = ctx.report;
    auto &options = ctx.options;
    const auto &dw = options.dynamic_weights;

    // Backend-owned metadata/descriptor buffers (argument buffer _Global,
    // indirect dispatch record source, bindless metadata) are identified by
    // their preserved debug name and, even when names are stripped, by the
    // absence of the Aliased decoration (every user-visible resource buffer
    // carries Aliased; backend-owned immutable buffers do not).
    auto metadata_storage_variable = [&](uint32_t var_id, spv::StorageClass sc) noexcept -> bool {
        if (var_id == 0u) { return false; }
        if (sc != spv::StorageClass::StorageBuffer &&
            sc != spv::StorageClass::PhysicalStorageBuffer) {
            return false;
        }
        auto name_it = module_info.debug_names.find(var_id);
        if (name_it != module_info.debug_names.end()) {
            const auto &name = name_it->second;
            if (name == "_Global" || name == "_indirect_dispatch_source") { return true; }
            if (name.compare(0u, 8u, "_bdmeta_") == 0) { return true; }
        }
        return !dec_mgr->HasDecoration(var_id, spv::Decoration::Aliased);
    };
    // Cheap uniform/constant/descriptor-side load classification:
    // PushConstant/Input/Uniform/UniformConstant and backend metadata buffers
    // are not user global memory traffic (priced via mem_ctrl.uniform_loads,
    // which defaults to zero cycles).
    auto classify_uniform_load = [&](uint32_t ptr_id, spv::StorageClass sc,
                                     bool &metadata_out) noexcept -> bool {
        metadata_out = false;
        switch (sc) {
            case spv::StorageClass::PushConstant:
            case spv::StorageClass::Input:
                metadata_out = true;
                return true;
            case spv::StorageClass::Uniform:
            case spv::StorageClass::UniformConstant:
                return true;
            case spv::StorageClass::StorageBuffer:
            case spv::StorageClass::PhysicalStorageBuffer:
                if (metadata_storage_variable(pointer_root_variable(context, ptr_id), sc)) {
                    metadata_out = true;
                    return true;
                }
                return false;
            default:
                return false;
        }
    };

    // Build block map and uniform variable info.
    std::vector<BasicBlock *> blocks;
    std::unordered_map<uint32_t, BasicBlock *> id_to_block;
    for (auto &bb : fn) {
        blocks.push_back(&bb);
        id_to_block[bb.id()] = &bb;
        ctx.id_to_block[bb.id()] = &bb;
    }
    if (blocks.empty()) { return; }
    // Constants and parameters are uniform; variables depend on builtins.
    auto &uniform = ctx.uniform;
    auto is_builtin_divergent = [&](uint32_t var_id) noexcept {
        auto *var = def_use->GetDef(var_id);
        if (var == nullptr) { return false; }
        if (dec_mgr->HasDecoration(var_id, spv::Decoration::NonUniform)) { return true; }
        if (!dec_mgr->HasDecoration(var_id, spv::Decoration::BuiltIn)) { return false; }
        bool divergent = false;
        std::vector<Instruction *> decs = dec_mgr->GetDecorationsFor(var_id, false);
        for (auto *d : decs) {
            if (d != nullptr && d->opcode() == spv::Op::OpDecorate &&
                d->NumInOperands() >= 2u &&
                static_cast<spv::Decoration>(d->GetSingleWordInOperand(1)) == spv::Decoration::BuiltIn &&
                d->NumInOperands() >= 3u) {
                auto builtin = static_cast<spv::BuiltIn>(d->GetSingleWordInOperand(2));
                switch (builtin) {
                    case spv::BuiltIn::WorkgroupId:
                    case spv::BuiltIn::NumWorkgroups:
                    case spv::BuiltIn::WorkgroupSize:
                    case spv::BuiltIn::GlobalOffset:
                        divergent = false;
                        break;
                    default:
                        divergent = true;
                        break;
                }
            }
        }
        return divergent;
    };
    // Initialize uniform map for module-level ids and function variables.
    for (auto &tv : context->types_values()) {
        auto id = tv.result_id();
        if (id == 0u) { continue; }
        if (is_const_inst(&tv) || tv.opcode() == spv::Op::OpExtInstImport) {
            uniform[id] = true;
        } else if (tv.opcode() == spv::Op::OpVariable) {
            uniform[id] = !is_builtin_divergent(id);
        }
    }
    fn.ForEachParam([&](const Instruction *p) noexcept {
        if (p != nullptr && p->HasResultId()) { uniform[p->result_id()] = true; }
    });
    // Propagate uniformity in instruction order.
    for (auto *bb : blocks) {
        for (auto &inst : *bb) {
            auto id = inst.result_id();
            if (id == 0u) { continue; }
            bool u = true;
            if (inst.opcode() == spv::Op::OpFunctionCall) {
                u = false;
            } else {
                bool skip_set = inst.opcode() == spv::Op::OpExtInst;
                uint32_t first_id = 0u;
                if (skip_set && inst.NumInOperands() > 0u) {
                    first_id = inst.GetSingleWordInOperand(0);
                }
                inst.ForEachInId([&](const uint32_t *pid) noexcept {
                    auto opid = *pid;
                    if (skip_set && opid == first_id) { return; }
                    if (!uniform[opid]) { u = false; }
                });
            }
            uniform[id] = u;
            ctx.block_of_id[id] = bb->id();
        }
    }

    // Loops.
    auto *loop_desc = context->GetLoopDescriptor(&fn);
    struct LoopRec {
        const Loop *loop;
        uint32_t id;
        bool trip_known;
        uint64_t trip;
        double weight;
        uint32_t invariant_ops{0u};
    };
    std::vector<LoopRec> loops;
    if (loop_desc != nullptr) {
        for (auto i = 0u; i < loop_desc->NumLoops(); ++i) {
            auto &loop = loop_desc->GetLoopByIndex(i);
            LoopRec rec;
            rec.loop = &loop;
            rec.id = ctx.next_loop_id++;
            rec.trip_known = detect_loop_trip(context, loop, rec.trip);
            if (rec.trip_known && rec.trip > 0u) {
                rec.weight = std::min(static_cast<double>(rec.trip), dw.max_loop_trip_count);
            } else if (rec.trip_known) {
                rec.weight = 1.0;
            } else {
                rec.weight = dw.unknown_loop_trip_count;
            }
            loops.push_back(rec);
        }
    }
    std::unordered_set<uint32_t> loop_control_blocks;
    for (auto &rec : loops) {
        if (auto *header = rec.loop->GetHeaderBlock()) { loop_control_blocks.insert(header->id()); }
        for (auto bb_id : rec.loop->GetBlocks()) {
            auto *bb = context->get_instr_block(bb_id);
            if (bb == nullptr) { continue; }
            auto *term = bb->terminator();
            if (term != nullptr && term->opcode() == spv::Op::OpBranchConditional && term->NumInOperands() >= 3u) {
                auto t_id = term->GetSingleWordInOperand(1);
                auto f_id = term->GetSingleWordInOperand(2);
                if (rec.loop->IsInsideLoop(t_id) != rec.loop->IsInsideLoop(f_id)) {
                    loop_control_blocks.insert(bb_id);
                }
            }
        }
    }
    // Loop depth and weight product per block.
    std::unordered_map<uint32_t, uint32_t> block_depth;
    std::unordered_map<uint32_t, double> block_loop_weight;
    for (auto *bb : blocks) {
        uint32_t depth = 0u;
        if (loop_desc != nullptr) {
            if (auto *l = (*loop_desc)[bb]) { depth = static_cast<uint32_t>(l->GetDepth()); }
        }
        block_depth[bb->id()] = depth;
        double w = 1.0;
        for (auto &rec : loops) {
            if (rec.loop->IsInsideLoop(bb)) { w *= rec.weight; }
        }
        block_loop_weight[bb->id()] = w;
    }

    // CFG successors from terminators.
    auto block_id_of_label = [&](uint32_t id) noexcept -> uint32_t {
        auto it = id_to_block.find(id);
        return it == id_to_block.end() ? 0u : it->second->id();
    };
    std::unordered_map<uint32_t, std::vector<uint32_t>> succs;
    std::unordered_map<uint32_t, std::pair<std::vector<uint32_t>, double>> cond_edges;
    for (auto *bb : blocks) {
        auto *term = bb->terminator();
        auto &out = succs[bb->id()];
        if (term == nullptr) { continue; }
        switch (term->opcode()) {
            case spv::Op::OpBranch: {
                if (term->NumInOperands() > 0u) {
                    auto target = block_id_of_label(term->GetSingleWordInOperand(0));
                    if (target != 0u) { out.push_back(target); }
                }
                break;
            }
            case spv::Op::OpBranchConditional: {
                if (term->NumInOperands() >= 3u) {
                    auto cond = term->GetSingleWordInOperand(0);
                    auto t = block_id_of_label(term->GetSingleWordInOperand(1));
                    auto f = block_id_of_label(term->GetSingleWordInOperand(1 + 1u));
                    bool is_uniform = uniform[cond];
                    double factor = is_uniform ? dw.uniform_branch_arm_factor : dw.divergent_branch_arm_factor;
                    if (t != 0u) { out.push_back(t); cond_edges[bb->id()].first.push_back(t); }
                    if (f != 0u) { out.push_back(f); cond_edges[bb->id()].first.push_back(f); }
                    cond_edges[bb->id()].second = factor;
                }
                break;
            }
            case spv::Op::OpSwitch: {
                if (term->NumInOperands() >= 2u) {
                    auto def = block_id_of_label(term->GetSingleWordInOperand(1));
                    if (def != 0u) { out.push_back(def); }
                    for (auto i = 2u; i + 1u < term->NumInOperands(); i += 2u) {
                        // Literal, label pairs. 32-bit literals are the common case.
                        auto target = block_id_of_label(term->GetSingleWordInOperand(i + 1u));
                        if (target != 0u) { out.push_back(target); }
                    }
                }
                break;
            }
            case spv::Op::OpLoopMerge:
                break;
            default:
                break;
        }
    }
    // RPO frequency.
    std::vector<uint32_t> post;
    std::unordered_set<uint32_t> visited;
    struct Frame {
        uint32_t id;
        uint32_t next{0u};
    };
    uint32_t entry_id = blocks.front()->id();
    {
        std::vector<Frame> stack;
        visited.insert(entry_id);
        stack.push_back(Frame{entry_id, 0u});
        while (!stack.empty()) {
            auto &f = stack.back();
            auto &s = succs[f.id];
            if (f.next < s.size()) {
                auto to = s[f.next++];
                if (visited.insert(to).second) { stack.push_back(Frame{to, 0u}); }
            } else {
                post.push_back(f.id);
                stack.pop_back();
            }
        }
    }
    std::vector<uint32_t> rpo(post.rbegin(), post.rend());
    std::unordered_map<uint32_t, uint32_t> rpo_pos;
    for (auto i = 0u; i < rpo.size(); ++i) { rpo_pos[rpo[i]] = i; }
    std::unordered_map<uint32_t, double> freq;
    freq[entry_id] = 1.0;
    for (auto b : rpo) {
        auto f = freq[b];
        auto &s = succs[b];
        double factor = 1.0;
        auto ce = cond_edges.find(b);
        if (ce != cond_edges.end() && !loop_control_blocks.count(b)) { factor = ce->second.second; }
        for (auto to : s) {
            auto it_pos = rpo_pos.find(to);
            if (it_pos == rpo_pos.end() || it_pos->second <= rpo_pos[b]) { continue; }
            freq[to] += f * factor;
        }
    }
    for (auto *bb : blocks) {
        auto f = freq[bb->id()];
        // Preserve genuine branch-arm frequencies in (0, 1]. Only blocks with
        // propagated frequency receive a tiny floor; divergent joins that over-count
        // (e.g. 0.75 + 0.75) are capped at 1.0.
        if (!(f > 0.0)) { f = 1.0e-3; }
        if (f > 1.0) { f = 1.0; }
        ctx.block_weight[bb->id()] = f * block_loop_weight[bb->id()];
    }

    // Liveness / peaks via RegisterLiveness.
    auto *reg_liveness = new RegisterLiveness(context, &fn);
    auto instr_slots = [&](const Instruction *inst) noexcept -> uint32_t {
        if (inst == nullptr || !inst->HasResultId()) { return 0u; }
        auto *t = type_mgr->GetType(inst->type_id());
        return type_slots(t);
    };
    for (auto *bb : blocks) {
        auto *region = reg_liveness->Get(bb);
        std::unordered_set<Instruction *> live;
        if (region != nullptr) {
            for (auto *inst : region->live_out_) { live.insert(inst); }
        }
        auto slots_of = [&]() noexcept -> uint32_t {
            uint32_t total = 0u;
            for (auto *inst : live) { total += instr_slots(inst); }
            return total;
        };
        uint32_t peak = slots_of();
        std::vector<Instruction *> insts;
        for (auto &inst : *bb) { insts.push_back(&inst); }
        for (size_t idx = insts.size(); idx > 0u; --idx) {
            auto *inst = insts[idx - 1u];
            if (inst->opcode() == spv::Op::OpPhi || inst->opcode() == spv::Op::OpLabel) { continue; }
            if (inst->HasResultId()) { live.erase(inst); }
            inst->ForEachInId([&](const uint32_t *pid) noexcept {
                auto *def = def_use->GetDef(*pid);
                if (def != nullptr && def->HasResultId() && !is_const_inst(def) &&
                    def->opcode() != spv::Op::OpUndef && def->opcode() != spv::Op::OpLabel) {
                    live.insert(def);
                }
            });
            peak = std::max(peak, slots_of());
        }
        ctx.block_peak[bb->id()] = peak;
        report.pressure.peak_live_regs_32b = std::max(report.pressure.peak_live_regs_32b, peak);
        if (block_depth[bb->id()] > 0u) {
            report.pressure.peak_loop_live_regs_32b = std::max(report.pressure.peak_loop_live_regs_32b, peak);
        }
    }
    delete reg_liveness;

    // Loop-carried PHIs.
    for (auto &rec : loops) {
        auto *header = rec.loop->GetHeaderBlock();
        if (header == nullptr) { continue; }
        uint32_t phi_slots = 0u;
        for (auto &inst : *header) {
            if (inst.opcode() == spv::Op::OpPhi) { phi_slots += instr_slots(&inst); }
        }
        report.pressure.max_loop_carried_phis_32b =
            std::max(report.pressure.max_loop_carried_phis_32b, phi_slots);
    }

    // Main instruction scan.
    std::unordered_map<uint32_t, double> inst_static_cost;
    for (auto *bb : blocks) {
        report.total_basic_blocks += 1u;
        double weight = ctx.block_weight[bb->id()];
        std::unordered_map<uint64_t, std::vector<const Instruction *>> seen_pure;
        for (auto &inst : *bb) {
            report.total_instructions += 1u;
            auto id = inst.result_id();
            bool is_uniform = id != 0u ? uniform[id] : true;
            auto *res_type = inst.type_id() != 0u ? type_mgr->GetType(inst.type_id()) : nullptr;
            auto *op0_type = operand_type(context, inst, 0u);
            bool no_contraction = id != 0u && dec_mgr->HasDecoration(id, spv::Decoration::NoContraction);
            auto emit = [&](uint32_t cls, double lanes) noexcept {
                auto sc = record_op(ctx, bb->id(), cls, lanes, is_uniform, weight);
                if (id != 0u && sc > 0.0) {
                    inst_static_cost[id] += sc;
                }
            };
            auto emit_simple = [&](const analysis::Type *t, double lanes) noexcept {
                emit(class_for_simple(t), lanes);
            };

            auto op = inst.opcode();
            bool handled_alu = false;
            switch (op) {
                case spv::Op::OpFAdd:
                case spv::Op::OpFSub:
                case spv::Op::OpFMul:
                case spv::Op::OpFNegate:
                case spv::Op::OpFOrdEqual:
                case spv::Op::OpFUnordEqual:
                case spv::Op::OpFOrdNotEqual:
                case spv::Op::OpFUnordNotEqual:
                case spv::Op::OpFOrdLessThan:
                case spv::Op::OpFUnordLessThan:
                case spv::Op::OpFOrdGreaterThan:
                case spv::Op::OpFUnordGreaterThan:
                case spv::Op::OpFOrdLessThanEqual:
                case spv::Op::OpFUnordLessThanEqual:
                case spv::Op::OpFOrdGreaterThanEqual:
                case spv::Op::OpFUnordGreaterThanEqual:
                case spv::Op::OpIAdd:
                case spv::Op::OpISub:
                case spv::Op::OpBitwiseAnd:
                case spv::Op::OpBitwiseOr:
                case spv::Op::OpBitwiseXor:
                case spv::Op::OpNot:
                case spv::Op::OpShiftLeftLogical:
                case spv::Op::OpShiftRightLogical:
                case spv::Op::OpShiftRightArithmetic:
                case spv::Op::OpBitFieldSExtract:
                case spv::Op::OpBitFieldUExtract:
                case spv::Op::OpBitFieldInsert:
                case spv::Op::OpBitReverse:
                case spv::Op::OpBitCount:
                case spv::Op::OpIEqual:
                case spv::Op::OpINotEqual:
                case spv::Op::OpULessThan:
                case spv::Op::OpSLessThan:
                case spv::Op::OpUGreaterThan:
                case spv::Op::OpSGreaterThan:
                case spv::Op::OpULessThanEqual:
                case spv::Op::OpSLessThanEqual:
                case spv::Op::OpUGreaterThanEqual:
                case spv::Op::OpSGreaterThanEqual:
                case spv::Op::OpLogicalEqual:
                case spv::Op::OpLogicalNotEqual:
                case spv::Op::OpLogicalOr:
                case spv::Op::OpLogicalAnd:
                case spv::Op::OpLogicalNot: {
                    auto *t = is_fp_cmp(op) || op == spv::Op::OpFAdd || op == spv::Op::OpFSub || op == spv::Op::OpFMul || op == spv::Op::OpFNegate ?
                                  res_type :
                                  (op0_type != nullptr && !is_bool_type(op0_type) ? op0_type : res_type);
                    if ((is_fp_cmp(op) || is_int_cmp(op)) && op0_type != nullptr) { t = op0_type; }
                    double lanes = type_lanes(t);
                    if (op == spv::Op::OpLogicalEqual || op == spv::Op::OpLogicalNotEqual ||
                        op == spv::Op::OpLogicalOr || op == spv::Op::OpLogicalAnd ||
                        op == spv::Op::OpLogicalNot) {
                        if (id_type(context, inst.GetSingleWordInOperand(0)) != nullptr &&
                            type_lanes(id_type(context, inst.GetSingleWordInOperand(0))) > 1.0) {
                            lanes = type_lanes(id_type(context, inst.GetSingleWordInOperand(0)));
                        }
                        emit(kInt32Simple, lanes);
                    } else {
                        emit_simple(t, lanes);
                    }
                    handled_alu = true;
                    break;
                }
                case spv::Op::OpSelect: {
                    auto *t = op0_type != nullptr ? op0_type : res_type;
                    emit_simple(t, type_lanes(t));
                    handled_alu = true;
                    break;
                }
                case spv::Op::OpFmaKHR: {
                    auto *t = res_type;
                    emit(class_for_fma(t), type_lanes(t));
                    handled_alu = true;
                    break;
                }
                case spv::Op::OpFDiv:
                case spv::Op::OpFRem:
                case spv::Op::OpFMod: {
                    auto *t = res_type;
                    bool fast = options.enable_fast_math && !no_contraction;
                    emit(class_for_div(t, fast), type_lanes(t));
                    handled_alu = true;
                    break;
                }
                case spv::Op::OpIMul:
                case spv::Op::OpSMulExtended:
                case spv::Op::OpUMulExtended: {
                    auto *t = res_type != nullptr && is_int_type(res_type) ? res_type :
                              (op0_type != nullptr ? op0_type : res_type);
                    emit(class_for_mul(t), type_lanes(t));
                    handled_alu = true;
                    break;
                }
                case spv::Op::OpUDiv:
                case spv::Op::OpSDiv:
                case spv::Op::OpUMod:
                case spv::Op::OpSRem:
                case spv::Op::OpSMod: {
                    auto *t = res_type != nullptr && is_int_type(res_type) ? res_type :
                              (op0_type != nullptr ? op0_type : res_type);
                    emit(class_for_div(t, false), type_lanes(t));
                    handled_alu = true;
                    break;
                }
                case spv::Op::OpDot: {
                    auto *t = op0_type != nullptr ? op0_type : res_type;
                    double w = type_lanes(t);
                    if (w < 1.0) { w = 4.0; }
                    auto *scalar_t = unwrap_type(t);
                    if (is_half_type(scalar_t)) { emit(kFp16Simple, 1.0); emit(kFp16Fma, w - 1.0); }
                    else if (is_double_type(scalar_t)) { emit(kFp64Simple, 1.0); emit(kFp64Fma, w - 1.0); }
                    else { emit(kFp32Simple, 1.0); emit(kFp32Fma, w - 1.0); }
                    handled_alu = true;
                    break;
                }
                case spv::Op::OpMatrixTimesScalar: {
                    auto *t = res_type;
                    auto *mat = t ? t->AsMatrix() : nullptr;
                    double lanes = mat ? static_cast<double>(mat->element_count()) *
                                             static_cast<double>(mat->element_type()->AsVector()->element_count()) :
                                         type_lanes(t);
                    auto *scalar_t = unwrap_type(t);
                    emit(class_for_simple(is_half_type(scalar_t) ? scalar_t : scalar_t), lanes);
                    handled_alu = true;
                    break;
                }
                case spv::Op::OpMatrixTimesVector:
                case spv::Op::OpVectorTimesMatrix: {
                    auto *mat_t = op == spv::Op::OpMatrixTimesVector ? op0_type : operand_type(context, inst, 1u);
                    auto *m = mat_t ? mat_t->AsMatrix() : nullptr;
                    double lanes = 4.0;
                    if (m != nullptr) {
                        auto cols = static_cast<double>(m->element_count());
                        auto rows = m->element_type() && m->element_type()->AsVector() ?
                                        static_cast<double>(m->element_type()->AsVector()->element_count()) :
                                        4.0;
                        lanes = cols * rows;
                    }
                    auto *scalar_t = unwrap_type(mat_t != nullptr ? mat_t : res_type);
                    emit(class_for_fma(scalar_t), lanes);
                    handled_alu = true;
                    break;
                }
                case spv::Op::OpMatrixTimesMatrix: {
                    auto *a = op0_type ? op0_type->AsMatrix() : nullptr;
                    auto *b = operand_type(context, inst, 1u) ? operand_type(context, inst, 1u)->AsMatrix() : nullptr;
                    double lanes = 16.0;
                    if (a != nullptr && b != nullptr) {
                        auto rows = a->element_type()->AsVector()->element_count();
                        auto cols = b->element_count();
                        auto inner = a->element_count();
                        lanes = static_cast<double>(rows) * cols * inner;
                    }
                    auto *scalar_t = unwrap_type(a != nullptr ? a : res_type);
                    emit(class_for_fma(scalar_t), lanes);
                    handled_alu = true;
                    break;
                }
                case spv::Op::OpOuterProduct: {
                    auto *t = res_type;
                    auto *mat = t ? t->AsMatrix() : nullptr;
                    double lanes = mat ? static_cast<double>(mat->element_count()) *
                                             static_cast<double>(mat->element_type()->AsVector()->element_count()) :
                                         4.0;
                    emit(class_for_simple(unwrap_type(t)), lanes);
                    handled_alu = true;
                    break;
                }
                case spv::Op::OpTranspose:
                    emit(kShuffleExtract, type_lanes(res_type));
                    handled_alu = true;
                    break;
                case spv::Op::OpSDot:
                case spv::Op::OpUDot:
                case spv::Op::OpSUDot:
                case spv::Op::OpSDotAccSat:
                case spv::Op::OpUDotAccSat:
                case spv::Op::OpSUDotAccSat:
                    emit(kPackedDot, 1.0);
                    handled_alu = true;
                    break;
                case spv::Op::OpExtInst: {
                    if (inst.NumInOperands() >= 2u) {
                        auto ext_op = inst.GetSingleWordInOperand(1);
                        auto *t = res_type != nullptr ? res_type : op0_type;
                        double lanes = type_lanes(t);
                        switch (ext_op) {
                            case GLSLstd450Fma:
                                emit(class_for_fma(t), lanes);
                                break;
                            case GLSLstd450Sin:
                            case GLSLstd450Cos:
                            case GLSLstd450Exp2:
                            case GLSLstd450Log2:
                            case GLSLstd450Sqrt:
                            case GLSLstd450InverseSqrt:
                                emit(class_for_sfu(t), lanes);
                                break;
                            case GLSLstd450Pow:
                            case GLSLstd450Atan2:
                            case GLSLstd450Tan:
                            case GLSLstd450Asin:
                            case GLSLstd450Acos:
                            case GLSLstd450Sinh:
                            case GLSLstd450Cosh:
                            case GLSLstd450Tanh:
                            case GLSLstd450Exp:
                            case GLSLstd450Log:
                            case GLSLstd450Asinh:
                            case GLSLstd450Acosh:
                            case GLSLstd450Atanh:
                                emit(class_for_compound(t), lanes);
                                break;
                            case GLSLstd450FMix:
                            case GLSLstd450IMix:
                                emit(class_for_simple(t), lanes * 2.0);
                                break;
                            case GLSLstd450SmoothStep:
                                emit(class_for_simple(t), lanes * 3.0);
                                break;
                            case GLSLstd450FAbs:
                            case GLSLstd450SAbs:
                            case GLSLstd450FMin:
                            case GLSLstd450FMax:
                            case GLSLstd450FClamp:
                            case GLSLstd450NMin:
                            case GLSLstd450NMax:
                            case GLSLstd450NClamp:
                            case GLSLstd450SMin:
                            case GLSLstd450SMax:
                            case GLSLstd450SClamp:
                            case GLSLstd450UMin:
                            case GLSLstd450UMax:
                            case GLSLstd450UClamp:
                            case GLSLstd450Step:
                            case GLSLstd450Floor:
                            case GLSLstd450Ceil:
                            case GLSLstd450Trunc:
                            case GLSLstd450Round:
                            case GLSLstd450RoundEven:
                            case GLSLstd450Fract:
                            case GLSLstd450FSign:
                            case GLSLstd450SSign:
                            case GLSLstd450Radians:
                            case GLSLstd450Degrees:
                            case GLSLstd450Length:
                            case GLSLstd450Distance:
                            case GLSLstd450Cross:
                            case GLSLstd450Normalize:
                            case GLSLstd450FaceForward:
                            case GLSLstd450Reflect:
                            case GLSLstd450Refract:
                            case GLSLstd450Ldexp:
                                emit(class_for_simple(t), lanes);
                                break;
                            default:
                                break;
                        }
                    }
                    handled_alu = true;
                    break;
                }
                default:
                    break;
            }
            if (!handled_alu) {
                switch (op) {
                    case spv::Op::OpBitcast:
                        break;
                    case spv::Op::OpConvertFToU:
                    case spv::Op::OpConvertFToS:
                    case spv::Op::OpConvertSToF:
                    case spv::Op::OpConvertUToF:
                    case spv::Op::OpUConvert:
                    case spv::Op::OpSConvert:
                    case spv::Op::OpFConvert:
                    case spv::Op::OpQuantizeToF16:
                        emit(class_for_conv(res_type), type_lanes(res_type));
                        break;
                    case spv::Op::OpVectorShuffle:
                    case spv::Op::OpCompositeExtract:
                    case spv::Op::OpCompositeInsert:
                    case spv::Op::OpCompositeConstruct:
                    case spv::Op::OpVectorExtractDynamic:
                    case spv::Op::OpVectorInsertDynamic:
                        emit(kShuffleExtract, 1.0);
                        break;
                    case spv::Op::OpLoad: {
                        if (inst.NumInOperands() > 0u) {
                            auto ptr_id = inst.GetSingleWordInOperand(0);
                            auto sc = pointer_storage_class(context, ptr_id);
                            auto bytes = type_size_bytes(res_type);
                            auto bd = static_cast<double>(bytes);
                            bool metadata = false;
                            if (classify_uniform_load(ptr_id, sc, metadata)) {
                                report.mem_ctrl.uniform_loads += 1u;
                                report.mem_ctrl.dynamic_uniform_loads += weight;
                                if (metadata) { report.metadata_load_count += 1u; }
                            } else if (sc == spv::StorageClass::Workgroup) {
                                report.mem_ctrl.shared_loads += 1u;
                                report.mem_ctrl.dynamic_shared_loads += weight;
                                report.mem_ctrl.shared_load_bytes += bytes;
                                report.mem_ctrl.dynamic_shared_load_bytes += weight * bd;
                            } else if (sc == spv::StorageClass::Function || sc == spv::StorageClass::Private) {
                                report.mem_ctrl.local_alloca_loads += 1u;
                                report.mem_ctrl.dynamic_local_alloca_loads += weight;
                                report.mem_ctrl.local_alloca_load_bytes += bytes;
                                report.mem_ctrl.dynamic_local_alloca_load_bytes += weight * bd;
                            } else {
                                report.mem_ctrl.global_loads += 1u;
                                report.mem_ctrl.dynamic_global_loads += weight;
                                report.mem_ctrl.global_load_bytes += bytes;
                                report.mem_ctrl.dynamic_global_load_bytes += weight * bd;
                            }
                            if (bytes >= 16u && sc != spv::StorageClass::PushConstant &&
                                sc != spv::StorageClass::Input &&
                                sc != spv::StorageClass::Uniform &&
                                sc != spv::StorageClass::UniformConstant) {
                                if (!metadata) { report.mem_ctrl.aligned_16_mem_ops += 1u; }
                            }
                        }
                        break;
                    }
                    case spv::Op::OpStore: {
                        if (inst.NumInOperands() >= 2u) {
                            auto ptr_id = inst.GetSingleWordInOperand(0);
                            auto obj_id = inst.GetSingleWordInOperand(1);
                            auto sc = pointer_storage_class(context, ptr_id);
                            auto bytes = type_size_bytes(id_type(context, obj_id));
                            auto bd = static_cast<double>(bytes);
                            bool metadata = false;
                            if (classify_uniform_load(ptr_id, sc, metadata)) {
                                // A backend metadata/uniform store is not user
                                // global memory traffic; nothing to charge.
                                break;
                            }
                            if (sc == spv::StorageClass::Workgroup) {
                                report.mem_ctrl.shared_stores += 1u;
                                report.mem_ctrl.dynamic_shared_stores += weight;
                                report.mem_ctrl.shared_store_bytes += bytes;
                                report.mem_ctrl.dynamic_shared_store_bytes += weight * bd;
                            } else if (sc == spv::StorageClass::Function || sc == spv::StorageClass::Private) {
                                report.mem_ctrl.local_alloca_stores += 1u;
                                report.mem_ctrl.dynamic_local_alloca_stores += weight;
                                report.mem_ctrl.local_alloca_store_bytes += bytes;
                                report.mem_ctrl.dynamic_local_alloca_store_bytes += weight * bd;
                            } else {
                                report.mem_ctrl.global_stores += 1u;
                                report.mem_ctrl.dynamic_global_stores += weight;
                                report.mem_ctrl.global_store_bytes += bytes;
                                report.mem_ctrl.dynamic_global_store_bytes += weight * bd;
                            }
                            if (bytes >= 16u) { report.mem_ctrl.aligned_16_mem_ops += 1u; }
                        }
                        break;
                    }
                    case spv::Op::OpVariable: {
                        if (inst.NumInOperands() > 0u) {
                            auto sc = static_cast<spv::StorageClass>(inst.GetSingleWordInOperand(0));
                            if (sc == spv::StorageClass::Function || sc == spv::StorageClass::Private) {
                                auto bytes = type_size_bytes(res_type);
                                // res_type is pointer type; use pointee size.
                                if (auto *p = res_type ? res_type->AsPointer() : nullptr) {
                                    bytes = type_size_bytes(p->pointee_type());
                                }
                                report.pressure.local_alloca_bytes += bytes;
                                if (bytes <= 16u && id != 0u) {
                                    ctx.small_local_vars.emplace_back(id, bytes);
                                }
                            }
                        }
                        break;
                    }
                    case spv::Op::OpAccessChain:
                    case spv::Op::OpInBoundsAccessChain:
                    case spv::Op::OpPtrAccessChain: {
                        if (inst.NumInOperands() >= 2u) {
                            auto base_id = inst.GetSingleWordInOperand(0);
                            auto sc = pointer_storage_class(context, base_id);
                            if (sc == spv::StorageClass::Function || sc == spv::StorageClass::Private) {
                                bool dynamic = false;
                                for (auto i = 1u; i < inst.NumInOperands(); ++i) {
                                    const auto &o = inst.GetInOperand(i);
                                    if (o.type == SPV_OPERAND_TYPE_ID) {
                                        if (!is_const_id(context, o.words[0])) { dynamic = true; }
                                    }
                                }
                                if (dynamic) {
                                    report.pressure.dynamic_local_array_accesses += 1u;
                                    // Trace to variable root.
                                    uint32_t root = base_id;
                                    for (auto guard = 0u; guard < 64u; ++guard) {
                                        auto *d = def_use->GetDef(root);
                                        if (d != nullptr && (d->opcode() == spv::Op::OpAccessChain ||
                                                             d->opcode() == spv::Op::OpInBoundsAccessChain ||
                                                             d->opcode() == spv::Op::OpPtrAccessChain) &&
                                            d->NumInOperands() > 0u) {
                                            root = d->GetSingleWordInOperand(0);
                                        } else {
                                            break;
                                        }
                                    }
                                    ctx.dynamic_local_vars.insert(root);
                                }
                            }
                        }
                        break;
                    }
                    case spv::Op::OpFunctionCall:
                        report.mem_ctrl.non_inlined_calls += 1u;
                        break;
                    case spv::Op::OpControlBarrier:
                    case spv::Op::OpMemoryBarrier:
                        report.mem_ctrl.barriers += 1u;
                        report.mem_ctrl.dynamic_barriers += weight;
                        break;
                    case spv::Op::OpBranchConditional:
                    case spv::Op::OpSwitch:
                        report.mem_ctrl.conditional_branches += 1u;
                        report.mem_ctrl.dynamic_conditional_branches += weight;
                        break;
                    default: {
                        auto *name = spvOpcodeString(op);
                        if (name != nullptr) {
                            std::string n{name};
                            if (n.find("Atomic") != std::string::npos) {
                                report.mem_ctrl.atomic_ops += 1u;
                                report.mem_ctrl.dynamic_atomic_ops += weight;
                            } else if (n.find("RayQuery") != std::string::npos) {
                                report.mem_ctrl.ray_query_ops += 1u;
                                report.mem_ctrl.dynamic_ray_query_ops += weight;
                            } else if (n.find("Image") != std::string::npos || n.find("SampledImage") != std::string::npos) {
                                report.mem_ctrl.texture_ops += 1u;
                                report.mem_ctrl.dynamic_texture_ops += weight;
                            } else if (n.find("GroupNonUniform") != std::string::npos ||
                                       n.find("Subgroup") != std::string::npos) {
                                report.mem_ctrl.wave_ops += 1u;
                                report.mem_ctrl.dynamic_wave_ops += weight;
                            }
                        }
                        break;
                    }
                }
            }

            // Defects.
            bool pure = is_pure_op(op);
            if (pure && id != 0u && def_use->NumUses(id) == 0u &&
                op != spv::Op::OpPhi && op != spv::Op::OpCopyObject) {
                report.defects.dead_pure_instructions += 1u;
            }
            if (pure && id != 0u && op != spv::Op::OpPhi) {
                bool has_operand = false;
                bool all_const = true;
                bool skip_first = (op == spv::Op::OpExtInst);
                uint32_t first_id = skip_first && inst.NumInOperands() > 0u ?
                                        inst.GetSingleWordInOperand(0) :
                                        0u;
                inst.ForEachInId([&](const uint32_t *pid) noexcept {
                    if (skip_first && *pid == first_id) { return; }
                    has_operand = true;
                    if (!is_const_id(context, *pid)) { all_const = false; }
                });
                if (has_operand && all_const) { report.defects.constant_foldable_ops += 1u; }
            }
            if (op == spv::Op::OpFMul && options.enable_fast_math && id != 0u &&
                def_use->NumUses(id) == 1u && !no_contraction) {
                def_use->ForEachUser(id, [&](Instruction *user) noexcept {
                    if (user != nullptr && (user->opcode() == spv::Op::OpFAdd || user->opcode() == spv::Op::OpFSub) &&
                        !dec_mgr->HasDecoration(user->result_id(), spv::Decoration::NoContraction)) {
                        report.defects.uncontracted_fma_candidates += 1u;
                    }
                });
            }
            if (op == spv::Op::OpFDiv && options.enable_fast_math && inst.NumInOperands() >= 2u) {
                auto divisor = inst.GetSingleWordInOperand(1);
                auto *d = def_use->GetDef(divisor);
                if (d != nullptr && (d->opcode() == spv::Op::OpConstant || d->opcode() == spv::Op::OpSpecConstant)) {
                    report.defects.fp_div_by_constant += 1u;
                }
            }
            if ((op == spv::Op::OpUDiv || op == spv::Op::OpSDiv || op == spv::Op::OpUMod ||
                 op == spv::Op::OpSRem || op == spv::Op::OpSMod) &&
                inst.NumInOperands() >= 2u) {
                auto divisor = inst.GetSingleWordInOperand(1);
                if (is_const_id(context, divisor)) { report.defects.int_div_mod_by_constant += 1u; }
            }
            if ((op == spv::Op::OpFConvert || op == spv::Op::OpConvertFToS ||
                 op == spv::Op::OpConvertFToU || op == spv::Op::OpConvertSToF ||
                 op == spv::Op::OpConvertUToF || op == spv::Op::OpUConvert ||
                 op == spv::Op::OpSConvert) &&
                inst.NumInOperands() >= 1u) {
                auto src_id = inst.GetSingleWordInOperand(0);
                auto *src_def = def_use->GetDef(src_id);
                if (src_def != nullptr && src_def->HasResultId() && src_def->type_id() != 0u) {
                    auto *src_out_type = type_mgr->GetType(src_def->type_id());
                    if (src_out_type != nullptr && res_type != nullptr &&
                        src_out_type != res_type) {
                        auto *src_in_type = operand_type(context, *src_def, 0u);
                        if (src_in_type == res_type &&
                            is_lossless_cast_widening(res_type, src_out_type)) {
                            report.defects.redundant_cast_roundtrips += 1u;
                        }
                    }
                }
            }
            if (op == spv::Op::OpShiftRightArithmetic && inst.NumInOperands() >= 2u) {
                auto *lhs_def = def_use->GetDef(inst.GetSingleWordInOperand(0));
                if (lhs_def != nullptr && lhs_def->opcode() == spv::Op::OpShiftLeftLogical &&
                    lhs_def->NumInOperands() >= 2u) {
                    int64_t a = 0, b = 0;
                    if (get_int_const(context, inst.GetSingleWordInOperand(1), a) &&
                        get_int_const(context, lhs_def->GetSingleWordInOperand(1), b) && a == b && a > 0) {
                        report.defects.unfolded_bitfield_decodes += 1u;
                    }
                }
            }
            if (op == spv::Op::OpBitwiseAnd && inst.NumInOperands() >= 2u &&
                is_const_id(context, inst.GetSingleWordInOperand(1))) {
                auto *lhs = def_use->GetDef(inst.GetSingleWordInOperand(0));
                if (lhs != nullptr && (lhs->opcode() == spv::Op::OpShiftRightLogical ||
                                       lhs->opcode() == spv::Op::OpShiftRightArithmetic)) {
                    report.defects.unfolded_bitfield_decodes += 1u;
                }
            }
            if (pure && id != 0u && op != spv::Op::OpPhi &&
                op != spv::Op::OpCopyObject) {
                uint64_t h = 1469598103934665603ull;
                auto mix = [&](uint64_t v) noexcept { h ^= v; h *= 1099511628211ull; };
                mix(static_cast<uint64_t>(op));
                mix(inst.type_id());
                mix(inst.NumInOperands());
                inst.ForEachInId([&](const uint32_t *pid) noexcept { mix(*pid); });
                auto &bucket = seen_pure[h];
                bool duplicate = false;
                for (auto *prev : bucket) {
                    if (prev->opcode() != op || prev->type_id() != inst.type_id() ||
                        prev->NumInOperands() != inst.NumInOperands()) {
                        continue;
                    }
                    bool same = true;
                    for (auto i = 0u; i < inst.NumInOperands(); ++i) {
                        const auto &a = prev->GetInOperand(i);
                        const auto &b = inst.GetInOperand(i);
                        if (a.words.size() != b.words.size() ||
                            (a.words.size() > 0u && std::memcmp(a.words.data(), b.words.data(), a.words.size() * sizeof(uint32_t)) != 0)) {
                            same = false;
                            break;
                        }
                    }
                    if (same) { duplicate = true; break; }
                }
                if (duplicate) { report.defects.same_block_cse_duplicates += 1u; }
                else { bucket.push_back(&inst); }
            }
            if (pure && op != spv::Op::OpPhi && loop_desc != nullptr) {
                if (auto *loop = (*loop_desc)[const_cast<BasicBlock *>(bb)]) {
                    bool invariant = false;
                    bool has_operand = false;
                    bool skip_first = (op == spv::Op::OpExtInst);
                    uint32_t first_id = skip_first && inst.NumInOperands() > 0u ?
                                            inst.GetSingleWordInOperand(0) :
                                            0u;
                    bool all_inv = true;
                    inst.ForEachInId([&](const uint32_t *pid) noexcept {
                        if (skip_first && *pid == first_id) { return; }
                        has_operand = true;
                        auto opid = *pid;
                        if (is_const_id(context, opid)) { return; }
                        auto *def = def_use->GetDef(opid);
                        if (def == nullptr) { all_inv = false; return; }
                        if (!def->HasResultId()) { all_inv = false; return; }
                        auto it = ctx.block_of_id.find(opid);
                        if (it == ctx.block_of_id.end()) { all_inv = false; return; }
                        if (loop->IsInsideLoop(it->second)) { all_inv = false; }
                    });
                    invariant = has_operand && all_inv;
                    if (invariant) {
                        report.defects.loop_invariant_pure_ops += 1u;
                        ctx.block_invariant[bb->id()] += 1u;
                        for (auto &rec : loops) {
                            if (rec.loop == loop) { rec.invariant_ops += 1u; break; }
                        }
                    }
                }
            }
        }
    }

    // Critical path: longest pure ALU dependency chain per basic block.
    for (auto *bb : blocks) {
        std::unordered_map<uint32_t, double> chain;
        double block_chain = 0.0;
        for (auto &inst : *bb) {
            auto id = inst.result_id();
            if (id == 0u) { continue; }
            auto it_cost = inst_static_cost.find(id);
            double self_cost = it_cost == inst_static_cost.end() ? 0.0 : it_cost->second;
            if (self_cost <= 0.0) { continue; }
            double dep = 0.0;
            bool skip_set = inst.opcode() == spv::Op::OpExtInst;
            uint32_t first_id = skip_set && inst.NumInOperands() > 0u ?
                                    inst.GetSingleWordInOperand(0) :
                                    0u;
            inst.ForEachInId([&](const uint32_t *pid) noexcept {
                if (skip_set && *pid == first_id) { return; }
                auto it = chain.find(*pid);
                if (it != chain.end()) { dep = std::max(dep, it->second); }
            });
            double at = dep + self_cost;
            chain[id] = at;
            block_chain = std::max(block_chain, at);
        }
        report.alu.critical_path_cycles =
            std::max(report.alu.critical_path_cycles, block_chain);
    }

    for (auto &sv : ctx.small_local_vars) {
        if (!ctx.dynamic_local_vars.count(sv.first)) {
            report.defects.unpromoted_scalar_allocas += 1u;
        }
    }

    // Observational ABI prologue estimate for the entry-point function:
    // leading instructions in RPO order (dispatch-metadata selection, input/
    // metadata loads, bounds check, argument-buffer bias loads and their index
    // math) up to the first user-visible memory/atomic/texture/wave op or the
    // first loop block. Purely observational; does not change any cost.
    if (is_entry_function) {
        auto is_user_memory_inst = [&](const Instruction &inst) noexcept -> bool {
            auto op = inst.opcode();
            if (op == spv::Op::OpLoad || op == spv::Op::OpStore) {
                if (inst.NumInOperands() == 0u) { return false; }
                auto ptr_id = inst.GetSingleWordInOperand(0);
                auto sc = pointer_storage_class(context, ptr_id);
                bool metadata = false;
                if (classify_uniform_load(ptr_id, sc, metadata)) { return false; }
                return true;
            }
            if (op == spv::Op::OpControlBarrier || op == spv::Op::OpMemoryBarrier) { return true; }
            auto *name = spvOpcodeString(op);
            if (name != nullptr) {
                std::string_view n{name};
                if (n.find("Atomic") != std::string_view::npos ||
                    n.find("Image") != std::string_view::npos ||
                    n.find("SampledImage") != std::string_view::npos ||
                    n.find("GroupNonUniform") != std::string_view::npos ||
                    n.find("Subgroup") != std::string_view::npos) {
                    return true;
                }
            }
            return false;
        };
        uint64_t prologue_instructions = 0u;
        double prologue_cycles = 0.0;
        bool active = true;
        for (auto bb_id : rpo) {
            if (!active) { break; }
            if (loop_desc != nullptr) {
                auto *bb = id_to_block.count(bb_id) != 0u ? id_to_block[bb_id] : nullptr;
                if (bb != nullptr) {
                    if (auto *l = (*loop_desc)[bb]) {
                        if (l->GetDepth() > 0u) { break; }
                    }
                }
            }
            auto it = id_to_block.find(bb_id);
            if (it == id_to_block.end() || it->second == nullptr) { continue; }
            for (auto &inst : *it->second) {
                auto op = inst.opcode();
                if (op == spv::Op::OpLabel || op == spv::Op::OpPhi) { continue; }
                if (is_user_memory_inst(inst)) {
                    active = false;
                    break;
                }
                ++prologue_instructions;
                auto id = inst.result_id();
                if (id != 0u) {
                    auto cost_it = inst_static_cost.find(id);
                    if (cost_it != inst_static_cost.end()) {
                        prologue_cycles += cost_it->second;
                    }
                }
            }
        }
        report.abi_prologue_instructions += prologue_instructions;
        report.abi_prologue_cycles += prologue_cycles;
    }

    for (auto &rec : loops) {
        lc::cost::LoopCostSummary summary;
        summary.loop_id = rec.id;
        summary.depth = static_cast<uint32_t>(rec.loop->GetDepth());
        summary.static_trip_count = rec.trip_known ? rec.trip : 0u;
        summary.assumed_weight = rec.weight;
        double body = 0.0;
        uint32_t peak = 0u;
        uint32_t inv = 0u;
        for (auto block_id : rec.loop->GetBlocks()) {
            body += ctx.block_static[block_id];
            peak = std::max(peak, ctx.block_peak[block_id]);
            inv += ctx.block_invariant[block_id];
        }
        summary.body_alu_cycles = body;
        summary.peak_live_regs_32b = peak;
        summary.invariant_op_count = inv;
        report.hot_loops.push_back(std::move(summary));
    }
}

}// namespace lc::spirv::cost_detail

namespace lc::spirv {

lc::cost::StageCostReport analyze_spirv_cost(luisa::span<const uint32_t> spv_words,
                                             const SpirvCostAnalyzeOptions &options) noexcept {
    using namespace lc::spirv::cost_detail;
    lc::cost::StageCostReport report;
    report.stage = luisa::string{options.stage_name};
    if (spv_words.empty()) { return report; }
    auto consumer = [](spv_message_level_t, const char *, const spv_position_t &, const char *) noexcept {};
    auto context = spvtools::BuildModule(SPV_ENV_VULKAN_1_2, consumer,
                                         spv_words.data(), spv_words.size());
    if (context == nullptr) {
        report.binary_bytes = spv_words.size() * sizeof(uint32_t);
        return report;
    }
    FunctionCtx ctx{context.get(), options, report, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, 1u,
                    lc::cost::cost_table_for_profile(options.profile)};
    auto *module = context->module();
    auto module_info = scan_spirv_module_info(spv_words);
    for (auto &fn : *module) {
        if (fn.IsDeclaration()) { continue; }
        bool is_entry_function = module_info.entry_functions.count(fn.result_id()) != 0u;
        analyze_function(context.get(), fn, ctx, module_info, is_entry_function);
    }
    report.binary_bytes = spv_words.size() * sizeof(uint32_t);
    lc::cost::finalize_stage_cost_model(report, ctx.weights);
    return report;
}

}// namespace lc::spirv
