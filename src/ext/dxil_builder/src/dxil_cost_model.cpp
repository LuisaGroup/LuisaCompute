// Read-only static ALU cost analysis for DXIL LLVM 3.7 modules.
//
// This file lives inside the private lc-dxil-builder core: every LLVM / DXC
// header stays here, and the public surface only returns POD DxilCostMetrics.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "dxil_internal.h"

#include "dxc/Support/FileIOHelper.h"
#include "dxc/Support/Global.h"
#include "dxc/Support/WinIncludes.h"
#include "dxc/DXIL/DxilConstants.h"
#include "dxc/DXIL/DxilModule.h"
#include "dxc/DXIL/DxilOperations.h"
#include "dxc/DXIL/DxilUtil.h"
#include "dxc/DxilContainer/DxilContainer.h"

#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/LoopInfoImpl.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace hlsl;

namespace luisa::dxil::detail {

namespace {

constexpr uint32_t kFp32Simple = 0u;
constexpr uint32_t kFp32Fma = 1u;
constexpr uint32_t kFp32DivFast = 2u;
constexpr uint32_t kFp32DivStrict = 3u;
constexpr uint32_t kFp16Simple = 4u;
constexpr uint32_t kFp16Fma = 5u;
constexpr uint32_t kFp16Div = 6u;
constexpr uint32_t kFp16Sfu = 7u;
constexpr uint32_t kFp64Simple = 8u;
constexpr uint32_t kFp64Fma = 9u;
constexpr uint32_t kFp64Div = 10u;
constexpr uint32_t kFp64Sfu = 11u;
constexpr uint32_t kInt16Simple = 12u;
constexpr uint32_t kInt16Mul = 13u;
constexpr uint32_t kInt16DivRem = 14u;
constexpr uint32_t kInt32Simple = 15u;
constexpr uint32_t kInt32Mul = 16u;
constexpr uint32_t kInt32DivRem = 17u;
constexpr uint32_t kInt64Simple = 18u;
constexpr uint32_t kInt64Mul = 19u;
constexpr uint32_t kInt64DivRem = 20u;
constexpr uint32_t kSfuFp32 = 21u;
constexpr uint32_t kCompoundFp16 = 22u;
constexpr uint32_t kCompoundFp32 = 23u;
constexpr uint32_t kCompoundFp64 = 24u;
constexpr uint32_t kPackedDot = 25u;
constexpr uint32_t kConvFp16 = 26u;
constexpr uint32_t kConvFp32 = 27u;
constexpr uint32_t kConvFp64 = 28u;
constexpr uint32_t kConvInt32 = 29u;
constexpr uint32_t kConvInt64 = 30u;
constexpr uint32_t kBitcastNoop = 31u;
constexpr uint32_t kShuffleExtract = 32u;

double baseline_weight(uint32_t cls) noexcept {
    switch (cls) {
        case kFp32Simple: return 1.0;
        case kFp32Fma: return 1.0;
        case kFp32DivFast: return 4.0;
        case kFp32DivStrict: return 10.0;
        case kFp16Simple: return 0.5;
        case kFp16Fma: return 0.5;
        case kFp16Div: return 2.0;
        case kFp16Sfu: return 2.0;
        case kFp64Simple: return 16.0;
        case kFp64Fma: return 16.0;
        case kFp64Div: return 32.0;
        case kFp64Sfu: return 32.0;
        case kInt16Simple: return 0.5;
        case kInt16Mul: return 1.0;
        case kInt16DivRem: return 8.0;
        case kInt32Simple: return 1.0;
        case kInt32Mul: return 1.5;
        case kInt32DivRem: return 14.0;
        case kInt64Simple: return 2.0;
        case kInt64Mul: return 4.0;
        case kInt64DivRem: return 32.0;
        case kSfuFp32: return 4.0;
        case kCompoundFp16: return 6.0;
        case kCompoundFp32: return 12.0;
        case kCompoundFp64: return 64.0;
        case kPackedDot: return 1.0;
        case kConvFp16: return 0.5;
        case kConvFp32: return 1.0;
        case kConvFp64: return 4.0;
        case kConvInt32: return 0.5;
        case kConvInt64: return 1.0;
        case kBitcastNoop: return 0.0;
        case kShuffleExtract: return 0.125;
    }
    return 0.0;
}

double type_lanes(const Type *t) noexcept {
    if (t == nullptr) { return 1.0; }
    if (t->isVectorTy()) { return static_cast<double>(t->getVectorNumElements()); }
    return 1.0;
}

bool is_half_type(const Type *t) noexcept {
    return t != nullptr && t->getScalarType()->isHalfTy();
}
bool is_float_type(const Type *t) noexcept {
    return t != nullptr && t->getScalarType()->isFloatTy();
}
bool is_double_type(const Type *t) noexcept {
    return t != nullptr && t->getScalarType()->isDoubleTy();
}
bool is_fp_type(const Type *t) noexcept {
    return is_half_type(t) || is_float_type(t) || is_double_type(t);
}
uint32_t int_bits(const Type *t) noexcept {
    if (t == nullptr) { return 32u; }
    auto *s = t->getScalarType();
    if (s->isIntegerTy()) { return s->getIntegerBitWidth(); }
    return 32u;
}
uint32_t scalar_bits(const Type *t) noexcept {
    if (t == nullptr) { return 0u; }
    auto *s = t->getScalarType();
    if (s->isHalfTy()) { return 16u; }
    if (s->isFloatTy()) { return 32u; }
    if (s->isDoubleTy()) { return 64u; }
    if (s->isIntegerTy()) { return s->getIntegerBitWidth(); }
    return 0u;
}
bool is_int_type(const Type *t) noexcept {
    return t != nullptr && t->getScalarType()->isIntegerTy();
}
uint64_t type_bytes(const Module &M, const Type *t) noexcept {
    if (t == nullptr) { return 0u; }
    if (t->isVoidTy() || t->isFunctionTy() || t->isLabelTy() || t->isMetadataTy()) { return 0u; }
    return M.getDataLayout().getTypeAllocSize(const_cast<Type *>(t));
}
uint32_t value_slots(const Value *v) noexcept {
    if (v == nullptr || v->getType() == nullptr) { return 0u; }
    auto *t = v->getType();
    if (t->isVoidTy() || t->isFunctionTy() || t->isLabelTy() || t->isMetadataTy()) { return 0u; }
    if (t->isVectorTy()) {
        auto *s = t->getScalarType();
        auto scalar_slots = s->isDoubleTy() || (s->isIntegerTy() && s->getIntegerBitWidth() > 32u) ? 2u : 1u;
        return static_cast<uint32_t>(t->getVectorNumElements()) * scalar_slots;
    }
    if (t->isDoubleTy()) { return 2u; }
    if (t->isHalfTy()) { return 1u; }
    if (t->isIntegerTy()) { return t->getIntegerBitWidth() > 32u ? 2u : 1u; }
    if (t->isPointerTy()) { return 1u; }
    if (t->isStructTy() || t->isArrayTy()) {
        auto bits = t->getPrimitiveSizeInBits();
        auto slots = static_cast<uint32_t>((bits + 31u) / 32u);
        return slots == 0u ? 1u : slots;
    }
    return 1u;
}

bool is_tracked_value(const Value *v) noexcept {
    if (v == nullptr) { return false; }
    if (auto *inst = dyn_cast<Instruction>(v)) {
        auto *t = inst->getType();
        return t != nullptr && !t->isVoidTy() && !t->isFunctionTy() && !t->isLabelTy() && !t->isMetadataTy();
    }
    if (auto *arg = dyn_cast<Argument>(v)) {
        auto *t = arg->getType();
        return t != nullptr && !t->isVoidTy();
    }
    return false;
}

bool is_dxil_op_call(const Instruction *I, hlsl::OP::OpCode &op) noexcept {
    auto *CI = dyn_cast<CallInst>(I);
    if (CI == nullptr) { return false; }
    if (!hlsl::OP::IsDxilOpFuncCallInst(I)) { return false; }
    op = hlsl::OP::GetDxilOpFuncCallInst(I);
    return true;
}

bool is_pure_inst(const Instruction *I) noexcept {
    if (I->isTerminator()) { return false; }
    if (isa<LoadInst>(I) || isa<StoreInst>(I) || isa<AllocaInst>(I)) { return false; }
    if (auto *CI = dyn_cast<CallInst>(I)) {
        auto *F = CI->getCalledFunction();
        if (F == nullptr) { return false; }
        if (hlsl::OP::IsDxilOpFuncCallInst(I)) {
            // DXIL pure intrinsics: fma/unary/binary/bit ops. Treat only a few
            // read-none classes as pure; reject memory/texture/atomics.
            hlsl::OP::OpCode op = hlsl::OP::GetDxilOpFuncCallInst(I);
            switch (op) {
                case hlsl::OP::OpCode::Fma:
                case hlsl::OP::OpCode::FMad:
                case hlsl::OP::OpCode::FAbs:
                case hlsl::OP::OpCode::Sin:
                case hlsl::OP::OpCode::Cos:
                case hlsl::OP::OpCode::Tan:
                case hlsl::OP::OpCode::Exp:
                case hlsl::OP::OpCode::Log:
                case hlsl::OP::OpCode::Sqrt:
                case hlsl::OP::OpCode::Rsqrt:
                case hlsl::OP::OpCode::Acos:
                case hlsl::OP::OpCode::Asin:
                case hlsl::OP::OpCode::Atan:
                case hlsl::OP::OpCode::Hcos:
                case hlsl::OP::OpCode::Hsin:
                case hlsl::OP::OpCode::Htan:
                case hlsl::OP::OpCode::Round_ne:
                case hlsl::OP::OpCode::Round_ni:
                case hlsl::OP::OpCode::Round_pi:
                case hlsl::OP::OpCode::Round_z:
                case hlsl::OP::OpCode::Frc:
                case hlsl::OP::OpCode::Saturate:
                case hlsl::OP::OpCode::IsNaN:
                case hlsl::OP::OpCode::IsInf:
                case hlsl::OP::OpCode::IsFinite:
                case hlsl::OP::OpCode::IsNormal:
                case hlsl::OP::OpCode::FMin:
                case hlsl::OP::OpCode::FMax:
                case hlsl::OP::OpCode::IMin:
                case hlsl::OP::OpCode::IMax:
                case hlsl::OP::OpCode::UMin:
                case hlsl::OP::OpCode::UMax:
                case hlsl::OP::OpCode::IMad:
                case hlsl::OP::OpCode::UMad:
                case hlsl::OP::OpCode::IMul:
                case hlsl::OP::OpCode::UMul:
                case hlsl::OP::OpCode::Ibfe:
                case hlsl::OP::OpCode::Ubfe:
                case hlsl::OP::OpCode::Bfi:
                case hlsl::OP::OpCode::Bfrev:
                case hlsl::OP::OpCode::Countbits:
                case hlsl::OP::OpCode::FirstbitLo:
                case hlsl::OP::OpCode::FirstbitHi:
                case hlsl::OP::OpCode::FirstbitSHi:
                case hlsl::OP::OpCode::Dot2AddHalf:
                case hlsl::OP::OpCode::Dot4AddI8Packed:
                case hlsl::OP::OpCode::Dot4AddU8Packed:
                    return true;
                default:
                    return false;
            }
        }
        return F->isIntrinsic();
    }
    switch (I->getOpcode()) {
        case Instruction::Add:
        case Instruction::FAdd:
        case Instruction::Sub:
        case Instruction::FSub:
        case Instruction::Mul:
        case Instruction::FMul:
        case Instruction::UDiv:
        case Instruction::SDiv:
        case Instruction::FDiv:
        case Instruction::URem:
        case Instruction::SRem:
        case Instruction::FRem:
        case Instruction::Shl:
        case Instruction::LShr:
        case Instruction::AShr:
        case Instruction::And:
        case Instruction::Or:
        case Instruction::Xor:
        case Instruction::Trunc:
        case Instruction::ZExt:
        case Instruction::SExt:
        case Instruction::FPToUI:
        case Instruction::FPToSI:
        case Instruction::UIToFP:
        case Instruction::SIToFP:
        case Instruction::FPTrunc:
        case Instruction::FPExt:
        case Instruction::BitCast:
        case Instruction::AddrSpaceCast:
        case Instruction::ICmp:
        case Instruction::FCmp:
        case Instruction::Select:
        case Instruction::PHI:
        case Instruction::GetElementPtr:
        case Instruction::ExtractValue:
        case Instruction::InsertValue:
        case Instruction::ExtractElement:
        case Instruction::InsertElement:
        case Instruction::ShuffleVector:
            return true;
        default:
            return false;
    }
}

bool is_small_alloca(const Module &M, const AllocaInst *A, uint64_t &bytes_out) noexcept {
    bytes_out = 0u;
    if (A == nullptr) { return false; }
    auto *ty = A->getAllocatedType();
    if (ty == nullptr) { return false; }
    bytes_out = type_bytes(M, ty);
    return true;
}

const Value *pointer_root(const Value *v) noexcept {
    unsigned guard = 0u;
    while (v != nullptr && guard++ < 64u) {
        if (auto *gep = dyn_cast<GetElementPtrInst>(v)) {
            v = gep->getPointerOperand();
        } else if (auto *cast = dyn_cast<CastInst>(v)) {
            v = cast->getOperand(0);
        } else {
            break;
        }
    }
    return v;
}

struct FunctionCostContext {
    const Module &M;
    const DxilCostOptions &options;
    DxilCostMetrics &metrics;
    uint32_t &next_loop_id;
    std::unordered_map<const Value *, bool> uniform;
    std::unordered_map<const Instruction *, const BasicBlock *> def_block;
    std::unordered_set<const Value *> dynamic_local_bases;
    std::vector<const AllocaInst *> small_allocas;
    std::vector<std::pair<const AllocaInst *, uint64_t>> small_alloca_info;
    std::unordered_map<const BasicBlock *, double> block_static;
    std::unordered_map<const BasicBlock *, uint32_t> block_peak;
    std::unordered_map<const BasicBlock *, uint32_t> block_invariant;
    const Function *entry_function{nullptr};
};

// Identifies the DXIL kernel entry function from the module-level
// `dx.entryPoints` metadata (falling back to the first defined function).
const Function *find_dxil_entry_function(const Module &M) noexcept {
    if (auto *ep = M.getNamedMetadata("dx.entryPoints")) {
        for (unsigned i = 0u; i < ep->getNumOperands(); ++i) {
            auto *tuple = dyn_cast_or_null<MDNode>(ep->getOperand(i));
            if (tuple == nullptr || tuple->getNumOperands() == 0u) { continue; }
            if (auto *vm = dyn_cast_or_null<ValueAsMetadata>(tuple->getOperand(0))) {
                if (auto *F = dyn_cast<Function>(vm->getValue())) { return F; }
            }
        }
    }
    for (auto &F : M) {
        if (F.isDeclaration() || F.empty()) { continue; }
        if (F.getName().startswith("dx.types.")) { continue; }
        return &F;
    }
    return nullptr;
}

// User-visible memory/atomic/texture/wave operations. CBuffer/root-constant
// loads are descriptor metadata, not user memory traffic.
bool is_user_memory_inst(const Instruction *I) noexcept {
    if (I == nullptr) { return false; }
    if (isa<LoadInst>(I) || isa<StoreInst>(I) ||
        isa<AtomicRMWInst>(I) || isa<AtomicCmpXchgInst>(I)) {
        return true;
    }
    hlsl::OP::OpCode op{};
    if (!is_dxil_op_call(I, op)) { return false; }
    switch (op) {
        case hlsl::OP::OpCode::CBufferLoad:
        case hlsl::OP::OpCode::CBufferLoadLegacy:
            return false;
        case hlsl::OP::OpCode::BufferLoad:
        case hlsl::OP::OpCode::RawBufferLoad:
        case hlsl::OP::OpCode::BufferStore:
        case hlsl::OP::OpCode::RawBufferStore:
        case hlsl::OP::OpCode::AtomicBinOp:
        case hlsl::OP::OpCode::AtomicCompareExchange:
        case hlsl::OP::OpCode::Barrier:
        case hlsl::OP::OpCode::BarrierByMemoryHandle:
        case hlsl::OP::OpCode::BarrierByMemoryType:
        case hlsl::OP::OpCode::BarrierByNodeRecordHandle:
            return true;
        default:
            break;
    }
    auto *name = hlsl::OP::GetOpCodeName(op);
    if (name == nullptr) { return false; }
    std::string n{name};
    return n.find("Texture") != std::string::npos ||
           n.find("Sample") != std::string::npos ||
           n.find("Wave") != std::string::npos ||
           n.find("Atomic") != std::string::npos;
}

bool value_is_uniform(const FunctionCostContext &ctx, const Value *v) noexcept {
    if (v == nullptr) { return true; }
    if (isa<Constant>(v) || isa<Argument>(v)) { return true; }
    auto it = ctx.uniform.find(v);
    if (it != ctx.uniform.end()) { return it->second; }
    return false;
}

void record_op(FunctionCostContext &ctx, const BasicBlock *block, uint32_t cls, double lanes,
               bool uniform, double weight) noexcept {
    if (!(lanes > 0.0)) { return; }
    auto &c = ctx.metrics.alu_ops[cls];
    c.static_ops += lanes;
    c.dynamic_ops += lanes * weight;
    if (uniform) { c.uniform_ops += lanes * weight; }
    else { c.divergent_ops += lanes * weight; }
    ctx.block_static[block] += baseline_weight(cls) * lanes;
}

bool compute_counted_loop_trip(CmpInst::Predicate cmp,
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
        switch (cmp) {
            case CmpInst::ICMP_SLT:
            case CmpInst::ICMP_ULT:
                if (step > 0) {
                    out = s < bound ? ceil_div(bound - s, step) : 0;
                    return true;
                }
                return false;
            case CmpInst::ICMP_SLE:
            case CmpInst::ICMP_ULE:
                if (step > 0) {
                    out = s <= bound ? (bound - s) / step + 1 : 0;
                    return true;
                }
                return false;
            case CmpInst::ICMP_SGT:
            case CmpInst::ICMP_UGT:
                if (step < 0) {
                    out = s > bound ? ceil_div(s - bound, -step) : 0;
                    return true;
                }
                return false;
            case CmpInst::ICMP_SGE:
            case CmpInst::ICMP_UGE:
                if (step < 0) {
                    out = s >= bound ? (s - bound) / (-step) + 1 : 0;
                    return true;
                }
                return false;
            case CmpInst::ICMP_NE:
                if (step > 0 && bound >= s && ((bound - s) % step) == 0) {
                    out = (bound - s) / step;
                    return true;
                }
                if (step < 0 && s >= bound && ((s - bound) % (-step)) == 0) {
                    out = (s - bound) / (-step);
                    return true;
                }
                return false;
            case CmpInst::ICMP_EQ:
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

bool detect_llvm_loop_trip(const Loop *L, uint64_t &trip_out) noexcept {
    trip_out = 0u;
    if (L == nullptr) { return false; }
    auto *header = L->getHeader();
    if (header == nullptr) { return false; }

    auto get_const = [](const Value *v, int64_t &out) noexcept -> bool {
        if (auto *ci = dyn_cast<ConstantInt>(v)) {
            if (ci->getBitWidth() <= 64u) {
                out = ci->getSExtValue();
                return true;
            }
        }
        return false;
    };

    // Collect candidate exiting blocks: header first, then latch, then any other
    // loop block with a conditional branch exiting the loop.
    std::vector<const BasicBlock *> exiting_blocks;
    auto push_unique = [&](const BasicBlock *bb) {
        if (bb == nullptr) { return; }
        for (auto *existing : exiting_blocks) {
            if (existing == bb) { return; }
        }
        exiting_blocks.push_back(bb);
    };
    push_unique(header);
    push_unique(L->getLoopLatch());
    push_unique(L->getExitingBlock());
    for (auto *bb : L->getBlocks()) {
        auto *bi = dyn_cast_or_null<BranchInst>(bb->getTerminator());
        if (bi != nullptr && bi->isConditional()) {
            bool s0 = L->contains(bi->getSuccessor(0));
            bool s1 = L->contains(bi->getSuccessor(1));
            if (s0 != s1) { push_unique(bb); }
        }
    }

    // Extract candidate integer induction PHIs in the header: (phi, start, step, iv_next).
    struct IvCandidate {
        const PHINode *phi{nullptr};
        const Value *iv_next{nullptr};
        int64_t start{0};
        int64_t step{0};
    };
    std::vector<IvCandidate> ivs;
    for (auto &I : *header) {
        auto *phi = dyn_cast<PHINode>(&I);
        if (phi == nullptr || !isa<IntegerType>(phi->getType())) { continue; }
        bool have_start = false;
        int64_t start = 0;
        bool multiple_outside = false;
        bool have_step = false;
        int64_t step = 0;
        const Value *iv_next = nullptr;
        for (auto i = 0u; i < phi->getNumIncomingValues(); ++i) {
            auto *in_block = phi->getIncomingBlock(i);
            auto *in_val = phi->getIncomingValue(i);
            if (!L->contains(in_block)) {
                int64_t s = 0;
                if (get_const(in_val, s)) {
                    if (!have_start) {
                        start = s;
                        have_start = true;
                    } else if (start != s) {
                        multiple_outside = true;
                    }
                } else {
                    multiple_outside = true;
                }
            } else if (!have_step) {
                if (auto *bin = dyn_cast<BinaryOperator>(in_val)) {
                    auto opc = bin->getOpcode();
                    auto *a = bin->getOperand(0);
                    auto *b = bin->getOperand(1);
                    if (opc == Instruction::Add) {
                        if (a == phi && get_const(b, step)) {
                            have_step = true;
                            iv_next = bin;
                        } else if (b == phi && get_const(a, step)) {
                            have_step = true;
                            iv_next = bin;
                        }
                    } else if (opc == Instruction::Sub) {
                        int64_t sub_c = 0;
                        if (a == phi && get_const(b, sub_c)) {
                            step = -sub_c;
                            have_step = true;
                            iv_next = bin;
                        }
                    }
                }
            }
        }
        if (have_start && !multiple_outside && have_step && step != 0) {
            ivs.push_back(IvCandidate{phi, iv_next, start, step});
        }
    }
    if (ivs.empty()) { return false; }

    for (auto *exiting : exiting_blocks) {
        auto *BI = dyn_cast_or_null<BranchInst>(exiting->getTerminator());
        if (BI == nullptr || !BI->isConditional()) { continue; }
        bool succ0_in_loop = L->contains(BI->getSuccessor(0));
        bool succ1_in_loop = L->contains(BI->getSuccessor(1));
        if (succ0_in_loop == succ1_in_loop) { continue; }
        bool invert = !succ0_in_loop;

        const Value *cond_val = BI->getCondition();
        while (auto *bo = dyn_cast<BinaryOperator>(cond_val)) {
            if (bo->getOpcode() == Instruction::Xor) {
                auto *c0 = dyn_cast<ConstantInt>(bo->getOperand(0));
                auto *c1 = dyn_cast<ConstantInt>(bo->getOperand(1));
                if (c1 != nullptr && c1->isOne()) {
                    cond_val = bo->getOperand(0);
                    invert = !invert;
                    continue;
                }
                if (c0 != nullptr && c0->isOne()) {
                    cond_val = bo->getOperand(1);
                    invert = !invert;
                    continue;
                }
            }
            break;
        }
        auto *cond = dyn_cast<ICmpInst>(cond_val);
        if (cond == nullptr) { continue; }
        auto *lhs = cond->getOperand(0);
        auto *rhs = cond->getOperand(1);

        for (const auto &iv : ivs) {
            bool lhs_is_tested = false;
            bool compared_is_next = false;
            int64_t bound = 0;
            if (lhs == iv.phi && get_const(rhs, bound)) {
                lhs_is_tested = true;
                compared_is_next = false;
            } else if (rhs == iv.phi && get_const(lhs, bound)) {
                lhs_is_tested = false;
                compared_is_next = false;
            } else if (lhs == iv.iv_next && get_const(rhs, bound)) {
                lhs_is_tested = true;
                compared_is_next = true;
            } else if (rhs == iv.iv_next && get_const(lhs, bound)) {
                lhs_is_tested = false;
                compared_is_next = true;
            } else {
                continue;
            }
            auto cmp = cond->getPredicate();
            if (!lhs_is_tested) { cmp = CmpInst::getSwappedPredicate(cmp); }
            if (invert) { cmp = CmpInst::getInversePredicate(cmp); }
            bool post_test = (exiting != header);
            if (compute_counted_loop_trip(cmp, iv.start, iv.step, bound,
                                          post_test, compared_is_next, trip_out)) {
                return true;
            }
        }
    }
    return false;
}

void collect_loops_rec(const Loop *L, std::vector<const Loop *> &out) {
    if (L == nullptr) { return; }
    out.push_back(L);
    for (auto *sub : *L) { collect_loops_rec(sub, out); }
}

void collect_loops(LoopInfo &LI, std::vector<const Loop *> &out) {
    for (auto *L : LI) { collect_loops_rec(L, out); }
}

void analyze_llvm_function(Function &F, FunctionCostContext &ctx) noexcept {
    if (F.isDeclaration() || F.empty()) { return; }
    const auto &M = ctx.M;
    const auto &options = ctx.options;
    auto &metrics = ctx.metrics;

    // Uniformity (forward, conservative).
    for (auto AI = F.arg_begin(), AE = F.arg_end(); AI != AE; ++AI) {
        ctx.uniform[AI] = true;
    }
    for (auto &BB : F) {
        for (auto &I : BB) {
            bool uniform = false;
            if (auto *phi = dyn_cast<PHINode>(&I)) {
                uniform = true;
                for (auto i = 0u; i < phi->getNumIncomingValues(); ++i) {
                    if (!value_is_uniform(ctx, phi->getIncomingValue(i))) {
                        uniform = false;
                        break;
                    }
                }
            } else if (auto *CI = dyn_cast<CallInst>(&I)) {
                if (hlsl::OP::IsDxilOpFuncCallInst(&I)) {
                    auto op = hlsl::OP::GetDxilOpFuncCallInst(&I);
                    switch (op) {
                        case hlsl::OP::OpCode::ThreadId:
                        case hlsl::OP::OpCode::ThreadIdInGroup:
                        case hlsl::OP::OpCode::FlattenedThreadIdInGroup:
                            uniform = false;
                            break;
                        default:
                            uniform = true;
                            for (auto i = 0u; i < CI->getNumArgOperands(); ++i) {
                                if (!value_is_uniform(ctx, CI->getArgOperand(i))) { uniform = false; break; }
                            }
                            break;
                    }
                } else {
                    uniform = true;
                    for (auto i = 0u; i < CI->getNumArgOperands(); ++i) {
                        if (!value_is_uniform(ctx, CI->getArgOperand(i))) { uniform = false; break; }
                    }
                }
            } else if (isa<LoadInst>(&I)) {
                uniform = value_is_uniform(ctx, I.getOperand(0));
            } else {
                uniform = true;
                for (auto i = 0u; i < I.getNumOperands(); ++i) {
                    auto *opnd = I.getOperand(i);
                    if (isa<BasicBlock>(opnd)) { continue; }
                    if (!value_is_uniform(ctx, opnd)) { uniform = false; break; }
                }
            }
            ctx.uniform[&I] = uniform;
        }
    }

    // Loop analysis.
    DominatorTree DT;
    DT.recalculate(F);
    LoopInfo LI;
    LI.Analyze(DT);
    std::vector<const Loop *> loops;
    collect_loops(LI, loops);

    // Per-block loop weight product and depth.
    std::unordered_map<const BasicBlock *, uint32_t> block_loop_depth;
    std::unordered_map<const BasicBlock *, double> block_loop_weight;
    struct LoopRecord {
        const Loop *loop;
        uint32_t id;
        bool known;
        uint64_t trip;
        double weight;
        uint32_t invariant_ops{0u};
    };
    std::vector<LoopRecord> loop_records;
    for (auto *L : loops) {
        LoopRecord rec;
        rec.loop = L;
        rec.id = ctx.next_loop_id++;
        rec.known = detect_llvm_loop_trip(L, rec.trip);
        if (rec.known && rec.trip > 0u) {
            auto v = static_cast<double>(rec.trip);
            rec.weight = std::min(v, options.max_loop_trip_count);
        } else if (rec.known) {
            rec.weight = 1.0;
        } else {
            rec.weight = options.unknown_loop_trip_count;
        }
        for (auto *BB : L->getBlocks()) {
            block_loop_depth[BB] = std::max(block_loop_depth[BB], L->getLoopDepth());
            auto it = block_loop_weight.find(BB);
            if (it == block_loop_weight.end()) {
                block_loop_weight.emplace(BB, rec.weight);
            } else {
                it->second *= rec.weight;
            }
        }
        loop_records.emplace_back(rec);
    }
    std::unordered_set<const BasicBlock *> loop_control_blocks;
    for (auto &rec : loop_records) {
        if (auto *header = rec.loop->getHeader()) { loop_control_blocks.insert(header); }
        for (auto *bb : rec.loop->getBlocks()) {
            auto *bi = dyn_cast_or_null<BranchInst>(bb->getTerminator());
            if (bi != nullptr && bi->isConditional()) {
                bool s0 = rec.loop->contains(bi->getSuccessor(0));
                bool s1 = rec.loop->contains(bi->getSuccessor(1));
                if (s0 != s1) { loop_control_blocks.insert(bb); }
            }
        }
    }
    auto block_loop_depth_of = [&](const BasicBlock *BB) noexcept -> uint32_t {
        auto it = block_loop_depth.find(BB);
        return it == block_loop_depth.end() ? 0u : it->second;
    };
    auto block_loop_weight_of = [&](const BasicBlock *BB) noexcept -> double {
        auto it = block_loop_weight.find(BB);
        return it == block_loop_weight.end() ? 1.0 : it->second;
    };

    // Build block list and RPO frequency.
    std::vector<const BasicBlock *> blocks;
    std::unordered_map<const BasicBlock *, uint32_t> block_index;
    for (auto &BB : F) {
        block_index[&BB] = static_cast<uint32_t>(blocks.size());
        blocks.push_back(&BB);
    }
    std::vector<std::vector<uint32_t>> succ(blocks.size());
    for (auto i = 0u; i < blocks.size(); ++i) {
        auto *term = blocks[i]->getTerminator();
        if (term == nullptr) { continue; }
        for (auto s = 0u; s < term->getNumSuccessors(); ++s) {
            auto *SB = term->getSuccessor(s);
            auto it = block_index.find(SB);
            if (it != block_index.end()) { succ[i].push_back(it->second); }
        }
    }
    // RPO using DFS.
    std::vector<uint32_t> post;
    std::unordered_set<uint32_t> visited;
    struct Frame {
        uint32_t b;
        uint32_t next{0u};
    };
    if (!blocks.empty()) {
        std::vector<Frame> stack;
        visited.insert(0u);
        stack.push_back(Frame{0u, 0u});
        while (!stack.empty()) {
            auto &f = stack.back();
            if (f.next < succ[f.b].size()) {
                auto to = succ[f.b][f.next++];
                if (visited.insert(to).second) { stack.push_back(Frame{to, 0u}); }
            } else {
                post.push_back(f.b);
                stack.pop_back();
            }
        }
    }
    std::vector<uint32_t> rpo(post.rbegin(), post.rend());
    std::vector<double> freq(blocks.size(), 0.0);
    if (!rpo.empty()) { freq[rpo.front()] = 1.0; }
    std::vector<uint32_t> rpo_pos(blocks.size(), 0xffffffffu);
    for (auto i = 0u; i < rpo.size(); ++i) { rpo_pos[rpo[i]] = i; }
    for (auto bi : rpo) {
        auto f = freq[bi];
        auto *term = blocks[bi]->getTerminator();
        if (term == nullptr) { continue; }
        double factor = 1.0;
        if (auto *BI = dyn_cast<BranchInst>(term)) {
            if (BI->isConditional() && !loop_control_blocks.count(blocks[bi])) {
                bool uniform = value_is_uniform(ctx, BI->getCondition());
                factor = uniform ? options.uniform_branch_arm_factor : options.divergent_branch_arm_factor;
            }
        }
        for (auto s : succ[bi]) {
            if (rpo_pos[s] <= rpo_pos[bi]) { continue; }// back edge
            freq[s] += f * factor;
        }
    }
    std::vector<double> block_weight(blocks.size(), 1.0);
    for (auto i = 0u; i < blocks.size(); ++i) {
        auto f = freq[i];
        // Preserve genuine branch-arm frequencies in (0, 1]. Only blocks with
        // propagated frequency receive a tiny floor; divergent joins that over-count
        // (e.g. 0.75 + 0.75) are capped at 1.0.
        if (!(f > 0.0)) { f = 1.0e-3; }
        if (f > 1.0) { f = 1.0; }
        block_weight[i] = f * block_loop_weight_of(blocks[i]);
    }

    // Def block map + liveness sets. PHI operands are edge-specific: attribute
    // each incoming value to the predecessor block edge instead of the PHI's
    // own block/use set.
    std::vector<std::unordered_set<const Value *>> use_sets(blocks.size()), def_sets(blocks.size());
    std::vector<std::unordered_set<const Value *>> phi_edge_uses(blocks.size());
    for (auto bi = 0u; bi < blocks.size(); ++bi) {
        auto *BB = blocks[bi];
        for (auto &I : *BB) {
            if (auto *phi = dyn_cast<PHINode>(&I)) {
                for (auto i = 0u; i < phi->getNumIncomingValues(); ++i) {
                    auto *op = phi->getIncomingValue(i);
                    if (!is_tracked_value(op)) { continue; }
                    auto *pred = phi->getIncomingBlock(i);
                    auto it = block_index.find(pred);
                    if (it != block_index.end()) {
                        phi_edge_uses[it->second].insert(op);
                    }
                }
            } else {
                for (auto oi = 0u; oi < I.getNumOperands(); ++oi) {
                    auto *op = I.getOperand(oi);
                    if (!is_tracked_value(op)) { continue; }
                    if (!def_sets[bi].count(op)) { use_sets[bi].insert(op); }
                }
            }
            if (is_tracked_value(&I)) {
                def_sets[bi].insert(&I);
                ctx.def_block[&I] = BB;
            }
        }
    }
    auto same_set = [](const std::unordered_set<const Value *> &a,
                       const std::unordered_set<const Value *> &b) noexcept -> bool {
        if (a.size() != b.size()) { return false; }
        for (auto *v : a) {
            if (!b.count(v)) { return false; }
        }
        return true;
    };
    std::vector<std::unordered_set<const Value *>> live_in(blocks.size()), live_out(blocks.size());
    auto slots_sum = [](const std::unordered_set<const Value *> &s) noexcept -> uint32_t {
        uint32_t total = 0u;
        for (auto *v : s) { total += value_slots(v); }
        return total;
    };
    std::vector<uint32_t> live_order = rpo;
    for (uint32_t b = 0u; b < blocks.size(); ++b) {
        if (rpo_pos[b] == 0xffffffffu) { live_order.push_back(b); }
    }
    for (;;) {
        bool any_changed = false;
        // Backward dataflow in reverse RPO for fast convergence.
        for (size_t ri = live_order.size(); ri > 0u; --ri) {
            auto bi = live_order[ri - 1u];
            std::unordered_set<const Value *> new_out = phi_edge_uses[bi];
            for (auto s : succ[bi]) {
                for (auto *v : live_in[s]) { new_out.insert(v); }
            }
            std::unordered_set<const Value *> new_in = use_sets[bi];
            for (auto *v : new_out) {
                if (!def_sets[bi].count(v)) { new_in.insert(v); }
            }
            if (!same_set(new_out, live_out[bi]) || !same_set(new_in, live_in[bi])) {
                live_out[bi] = std::move(new_out);
                live_in[bi] = std::move(new_in);
                any_changed = true;
            }
        }
        if (!any_changed) { break; }
    }
    for (auto bi = 0u; bi < blocks.size(); ++bi) {
        auto *BB = blocks[bi];
        std::unordered_set<const Value *> live = live_out[bi];
        uint32_t peak = slots_sum(live);
        for (auto it = BB->rbegin(), end = BB->rend(); it != end; ++it) {
            auto &I = *it;
            if (is_tracked_value(&I)) { live.erase(&I); }
            if (!isa<PHINode>(&I)) {
                for (auto oi = 0u; oi < I.getNumOperands(); ++oi) {
                    auto *op = I.getOperand(oi);
                    if (is_tracked_value(op)) { live.insert(op); }
                }
            }
            peak = std::max(peak, slots_sum(live));
        }
        ctx.block_peak[BB] = peak;
        metrics.peak_live_regs_32b = std::max(metrics.peak_live_regs_32b, peak);
        if (block_loop_depth_of(BB) > 0u) {
            metrics.peak_loop_live_regs_32b = std::max(metrics.peak_loop_live_regs_32b, peak);
        }
    }
    // Loop-carried PHIs.
    for (auto &rec : loop_records) {
        auto *header = rec.loop->getHeader();
        if (header == nullptr) { continue; }
        uint32_t phi_slots = 0u;
        for (auto &I : *header) {
            if (isa<PHINode>(&I)) { phi_slots += value_slots(&I); }
        }
        metrics.max_loop_carried_phis_32b = std::max(metrics.max_loop_carried_phis_32b, phi_slots);
    }

    // Main instruction scan.
    std::unordered_map<const Value *, double> chain_costs;
    std::unordered_map<const Instruction *, double> inst_static_cost;
    for (auto bi = 0u; bi < blocks.size(); ++bi) {
        auto *BB = blocks[bi];
        metrics.total_basic_blocks += 1u;
        double weight = block_weight[bi];
        auto mem_load = [&](uint64_t bytes) noexcept {
            metrics.global_loads += 1u;
            metrics.dynamic_global_loads += weight;
            metrics.global_load_bytes += bytes;
            metrics.dynamic_global_load_bytes += weight * static_cast<double>(bytes);
        };
        auto mem_store = [&](uint64_t bytes) noexcept {
            metrics.global_stores += 1u;
            metrics.dynamic_global_stores += weight;
            metrics.global_store_bytes += bytes;
            metrics.dynamic_global_store_bytes += weight * static_cast<double>(bytes);
        };
        auto shared_load = [&](uint64_t bytes) noexcept {
            metrics.shared_loads += 1u;
            metrics.dynamic_shared_loads += weight;
            metrics.shared_load_bytes += bytes;
            metrics.dynamic_shared_load_bytes += weight * static_cast<double>(bytes);
        };
        auto shared_store = [&](uint64_t bytes) noexcept {
            metrics.shared_stores += 1u;
            metrics.dynamic_shared_stores += weight;
            metrics.shared_store_bytes += bytes;
            metrics.dynamic_shared_store_bytes += weight * static_cast<double>(bytes);
        };
        auto local_load = [&](uint64_t bytes) noexcept {
            metrics.local_alloca_loads += 1u;
            metrics.dynamic_local_alloca_loads += weight;
            metrics.local_alloca_load_bytes += bytes;
            metrics.dynamic_local_alloca_load_bytes += weight * static_cast<double>(bytes);
        };
        auto local_store = [&](uint64_t bytes) noexcept {
            metrics.local_alloca_stores += 1u;
            metrics.dynamic_local_alloca_stores += weight;
            metrics.local_alloca_store_bytes += bytes;
            metrics.dynamic_local_alloca_store_bytes += weight * static_cast<double>(bytes);
        };
        std::unordered_map<uint64_t, std::vector<const Instruction *>> seen_pure;
        for (auto &I : *BB) {
            metrics.total_instructions += 1u;
            auto *type = I.getType();
            auto lanes = type_lanes(type);
            bool uniform = value_is_uniform(ctx, &I);
            bool pure = is_pure_inst(&I);

            auto emit_alu = [&](uint32_t cls, double l) noexcept {
                record_op(ctx, BB, cls, l, uniform, weight);
                double dep = 0.0;
                for (auto oi = 0u; oi < I.getNumOperands(); ++oi) {
                    auto it = chain_costs.find(I.getOperand(oi));
                    if (it != chain_costs.end()) { dep = std::max(dep, it->second); }
                }
                double self_cost = baseline_weight(cls) * l;
                inst_static_cost[&I] = self_cost;
                auto prev_it = chain_costs.find(&I);
                double at = prev_it != chain_costs.end() ? (prev_it->second + self_cost) : (dep + self_cost);
                chain_costs[&I] = at;
                metrics.critical_path_static_ops = std::max(metrics.critical_path_static_ops, at);
            };
            auto emit_simple = [&](const Type *t, double l) noexcept {
                if (is_half_type(t)) { emit_alu(kFp16Simple, l); }
                else if (is_double_type(t)) { emit_alu(kFp64Simple, l); }
                else if (is_int_type(t)) {
                    auto bits = int_bits(t);
                    if (bits > 32u) { emit_alu(kInt64Simple, l); }
                    else if (bits <= 16u) { emit_alu(kInt16Simple, l); }
                    else { emit_alu(kInt32Simple, l); }
                } else { emit_alu(kFp32Simple, l); }
            };
            auto emit_mul = [&](const Type *t, double l) noexcept {
                if (is_half_type(t)) { emit_alu(kFp16Simple, l); }
                else if (is_double_type(t)) { emit_alu(kFp64Simple, l); }
                else if (is_int_type(t)) {
                    auto bits = int_bits(t);
                    if (bits > 32u) { emit_alu(kInt64Mul, l); }
                    else if (bits <= 16u) { emit_alu(kInt16Mul, l); }
                    else { emit_alu(kInt32Mul, l); }
                } else { emit_alu(kFp32Simple, l); }
            };
            auto emit_div = [&](const Type *t, double l) noexcept {
                if (is_half_type(t)) { emit_alu(kFp16Div, l); }
                else if (is_double_type(t)) { emit_alu(kFp64Div, l); }
                else if (is_int_type(t)) {
                    auto bits = int_bits(t);
                    if (bits > 32u) { emit_alu(kInt64DivRem, l); }
                    else if (bits <= 16u) { emit_alu(kInt16DivRem, l); }
                    else { emit_alu(kInt32DivRem, l); }
                } else {
                    emit_alu(options.enable_fast_math ? kFp32DivFast : kFp32DivStrict, l);
                }
            };

            hlsl::OP::OpCode dxil_op{};
            bool is_dxil_op = is_dxil_op_call(&I, dxil_op);
            if (is_dxil_op) {
                auto *CI = dyn_cast<CallInst>(&I);
                auto ret_type = type;
                auto overload_type = CI != nullptr && CI->getNumArgOperands() > 0u ?
                                         CI->getArgOperand(0)->getType() :
                                         ret_type;
                auto op_lanes = 1.0;
                switch (dxil_op) {
                    case hlsl::OP::OpCode::Fma:
                    case hlsl::OP::OpCode::FMad:
                        if (is_half_type(overload_type)) { emit_alu(kFp16Fma, op_lanes); }
                        else if (is_double_type(overload_type)) { emit_alu(kFp64Fma, op_lanes); }
                        else { emit_alu(kFp32Fma, op_lanes); }
                        break;
                    case hlsl::OP::OpCode::Sin:
                    case hlsl::OP::OpCode::Cos:
                    case hlsl::OP::OpCode::Tan:
                    case hlsl::OP::OpCode::Exp:
                    case hlsl::OP::OpCode::Log:
                    case hlsl::OP::OpCode::Sqrt:
                    case hlsl::OP::OpCode::Rsqrt:
                    case hlsl::OP::OpCode::Acos:
                    case hlsl::OP::OpCode::Asin:
                    case hlsl::OP::OpCode::Atan:
                    case hlsl::OP::OpCode::Hcos:
                    case hlsl::OP::OpCode::Hsin:
                    case hlsl::OP::OpCode::Htan:
                        emit_alu(kSfuFp32, op_lanes);
                        break;
                    case hlsl::OP::OpCode::FAbs:
                    case hlsl::OP::OpCode::Round_ne:
                    case hlsl::OP::OpCode::Round_ni:
                    case hlsl::OP::OpCode::Round_pi:
                    case hlsl::OP::OpCode::Round_z:
                    case hlsl::OP::OpCode::Frc:
                    case hlsl::OP::OpCode::Saturate:
                    case hlsl::OP::OpCode::IsNaN:
                    case hlsl::OP::OpCode::IsInf:
                    case hlsl::OP::OpCode::IsFinite:
                    case hlsl::OP::OpCode::IsNormal:
                    case hlsl::OP::OpCode::FMin:
                    case hlsl::OP::OpCode::FMax:
                    case hlsl::OP::OpCode::IMin:
                    case hlsl::OP::OpCode::IMax:
                    case hlsl::OP::OpCode::UMin:
                    case hlsl::OP::OpCode::UMax:
                        emit_simple(ret_type, op_lanes);
                        break;
                    case hlsl::OP::OpCode::IMad:
                    case hlsl::OP::OpCode::UMad:
                    case hlsl::OP::OpCode::IMul:
                    case hlsl::OP::OpCode::UMul:
                        emit_mul(ret_type, op_lanes);
                        break;
                    case hlsl::OP::OpCode::Dot2AddHalf:
                    case hlsl::OP::OpCode::Dot4AddI8Packed:
                    case hlsl::OP::OpCode::Dot4AddU8Packed:
                        emit_alu(kPackedDot, 1.0);
                        break;
                    case hlsl::OP::OpCode::Ibfe:
                    case hlsl::OP::OpCode::Ubfe:
                    case hlsl::OP::OpCode::Bfi:
                    case hlsl::OP::OpCode::Bfrev:
                    case hlsl::OP::OpCode::Countbits:
                    case hlsl::OP::OpCode::FirstbitLo:
                    case hlsl::OP::OpCode::FirstbitHi:
                    case hlsl::OP::OpCode::FirstbitSHi:
                        emit_alu(kInt32Simple, 1.0);
                        break;
                    case hlsl::OP::OpCode::BitcastF16toI16:
                    case hlsl::OP::OpCode::BitcastI16toF16:
                    case hlsl::OP::OpCode::BitcastF32toI32:
                    case hlsl::OP::OpCode::BitcastI32toF32:
                    case hlsl::OP::OpCode::BitcastF64toI64:
                    case hlsl::OP::OpCode::BitcastI64toF64:
                        break;
                    case hlsl::OP::OpCode::LegacyF16ToF32:
                        emit_alu(kConvFp32, 1.0);
                        break;
                    case hlsl::OP::OpCode::LegacyF32ToF16:
                        emit_alu(kConvFp16, 1.0);
                        break;
                    case hlsl::OP::OpCode::CBufferLoad:
                    case hlsl::OP::OpCode::CBufferLoadLegacy: {
                        // Constant/uniform descriptor reads (root constants and
                        // cbuffers) match PTX ld.param / SPIR-V PushConstant:
                        // tracked separately, never priced as global memory.
                        auto bytes = type_bytes(M, ret_type);
                        metrics.uniform_loads += 1u;
                        metrics.metadata_load_count += 1u;
                        metrics.dynamic_uniform_loads += weight;
                        if (bytes >= 16u) { metrics.aligned_16_mem_ops += 1u; }
                        break;
                    }
                    case hlsl::OP::OpCode::BufferLoad:
                    case hlsl::OP::OpCode::RawBufferLoad: {
                        auto bytes = type_bytes(M, ret_type);
                        mem_load(bytes);
                        if (bytes >= 16u) { metrics.aligned_16_mem_ops += 1u; }
                        break;
                    }
                    case hlsl::OP::OpCode::BufferStore:
                    case hlsl::OP::OpCode::RawBufferStore: {
                        uint64_t bytes = 0u;
                        if (CI != nullptr) {
                            for (auto ai = 1u; ai < CI->getNumArgOperands(); ++ai) {
                                bytes = std::max<uint64_t>(bytes, type_bytes(M, CI->getArgOperand(ai)->getType()));
                            }
                        }
                        mem_store(bytes);
                        break;
                    }
                    case hlsl::OP::OpCode::TextureLoad:
                    case hlsl::OP::OpCode::TextureStore:
                    case hlsl::OP::OpCode::Sample:
                    case hlsl::OP::OpCode::SampleBias:
                    case hlsl::OP::OpCode::SampleCmp:
                    case hlsl::OP::OpCode::SampleCmpLevel:
                    case hlsl::OP::OpCode::SampleCmpLevelZero:
                    case hlsl::OP::OpCode::SampleGrad:
                    case hlsl::OP::OpCode::SampleLevel:
                    case hlsl::OP::OpCode::TextureGather:
                    case hlsl::OP::OpCode::TextureGatherCmp:
                    case hlsl::OP::OpCode::TextureGatherRaw:
                    case hlsl::OP::OpCode::CalculateLOD:
                    case hlsl::OP::OpCode::GetDimensions:
                    case hlsl::OP::OpCode::RenderTargetGetSampleCount:
                    case hlsl::OP::OpCode::RenderTargetGetSamplePosition:
                    case hlsl::OP::OpCode::Texture2DMSGetSamplePosition:
                        metrics.texture_ops += 1u;
                        metrics.dynamic_texture_ops += weight;
                        break;
                    case hlsl::OP::OpCode::AtomicBinOp:
                    case hlsl::OP::OpCode::AtomicCompareExchange:
                        metrics.atomic_ops += 1u;
                        metrics.dynamic_atomic_ops += weight;
                        break;
                    case hlsl::OP::OpCode::TraceRay:
                    case hlsl::OP::OpCode::AllocateRayQuery:
                    case hlsl::OP::OpCode::AllocateRayQuery2:
                    case hlsl::OP::OpCode::ReportHit:
                    case hlsl::OP::OpCode::CallShader:
                        metrics.ray_query_ops += 1u;
                        metrics.dynamic_ray_query_ops += weight;
                        break;
                    case hlsl::OP::OpCode::BufferUpdateCounter:
                        metrics.atomic_ops += 1u;
                        metrics.dynamic_atomic_ops += weight;
                        break;
                    case hlsl::OP::OpCode::Barrier:
                    case hlsl::OP::OpCode::BarrierByMemoryHandle:
                    case hlsl::OP::OpCode::BarrierByMemoryType:
                    case hlsl::OP::OpCode::BarrierByNodeRecordHandle:
                        metrics.barriers += 1u;
                        metrics.dynamic_barriers += weight;
                        break;
                    case hlsl::OP::OpCode::QuadOp:
                    case hlsl::OP::OpCode::QuadReadLaneAt:
                    case hlsl::OP::OpCode::QuadVote:
                    case hlsl::OP::OpCode::WaveIsFirstLane:
                    case hlsl::OP::OpCode::WaveGetLaneIndex:
                    case hlsl::OP::OpCode::WaveGetLaneCount:
                    case hlsl::OP::OpCode::WaveAnyTrue:
                    case hlsl::OP::OpCode::WaveAllTrue:
                    case hlsl::OP::OpCode::WaveActiveAllEqual:
                    case hlsl::OP::OpCode::WaveActiveBallot:
                    case hlsl::OP::OpCode::WaveReadLaneAt:
                    case hlsl::OP::OpCode::WaveReadLaneFirst:
                    case hlsl::OP::OpCode::WaveActiveOp:
                    case hlsl::OP::OpCode::WaveActiveBit:
                    case hlsl::OP::OpCode::WavePrefixOp:
                    case hlsl::OP::OpCode::WaveAllBitCount:
                    case hlsl::OP::OpCode::WavePrefixBitCount:
                    case hlsl::OP::OpCode::WaveMatch:
                    case hlsl::OP::OpCode::WaveMultiPrefixOp:
                    case hlsl::OP::OpCode::WaveMultiPrefixBitCount:
                    case hlsl::OP::OpCode::GetGroupWaveIndex:
                    case hlsl::OP::OpCode::GetGroupWaveCount:
                        metrics.wave_ops += 1u;
                        metrics.dynamic_wave_ops += weight;
                        break;
                    default: {
                        auto *op_name = hlsl::OP::GetOpCodeName(dxil_op);
                        if (op_name != nullptr) {
                            std::string name{op_name};
                            if (name.find("RayQuery_") != std::string::npos ||
                                name.find("TraceRay") != std::string::npos) {
                                metrics.ray_query_ops += 1u;
                                metrics.dynamic_ray_query_ops += weight;
                            }
                        }
                        break;
                    }
                }
            } else if (auto *CI = dyn_cast<CallInst>(&I)) {
                auto *callee = CI->getCalledFunction();
                bool is_intrinsic = callee != nullptr && callee->isIntrinsic();
                if (is_intrinsic) {
                    auto name = callee->getName();
                    if (name.startswith("llvm.fma.") || name.startswith("llvm.fmuladd.")) {
                        if (is_half_type(type)) { emit_alu(kFp16Fma, lanes); }
                        else if (is_double_type(type)) { emit_alu(kFp64Fma, lanes); }
                        else { emit_alu(kFp32Fma, lanes); }
                    } else if (name.startswith("llvm.sqrt.") || name.startswith("llvm.sin.") ||
                               name.startswith("llvm.cos.") || name.startswith("llvm.exp2.") ||
                               name.startswith("llvm.log2.")) {
                        emit_alu(kSfuFp32, lanes);
                    } else if (name.startswith("llvm.fabs.") || name.startswith("llvm.minnum.") ||
                               name.startswith("llvm.maxnum.")) {
                        emit_simple(type, lanes);
                    } else if (name.startswith("llvm.bitreverse.") || name.startswith("llvm.ctpop.")) {
                        emit_alu(kInt32Simple, lanes);
                    }
                } else {
                    metrics.non_inlined_calls += 1u;
                }
            } else {
                switch (I.getOpcode()) {
                    case Instruction::FAdd:
                    case Instruction::FSub:
                    case Instruction::FMul:
                    case Instruction::FRem:
                    case Instruction::FCmp:
                        emit_simple(type, lanes);
                        break;
                    case Instruction::FDiv:
                        emit_div(type, lanes);
                        break;
                    case Instruction::Add:
                    case Instruction::Sub:
                    case Instruction::Shl:
                    case Instruction::LShr:
                    case Instruction::AShr:
                    case Instruction::And:
                    case Instruction::Or:
                    case Instruction::Xor:
                    case Instruction::ICmp:
                        emit_simple(type, lanes);
                        break;
                    case Instruction::Mul:
                        emit_mul(type, lanes);
                        break;
                    case Instruction::UDiv:
                    case Instruction::SDiv:
                    case Instruction::URem:
                    case Instruction::SRem:
                        emit_div(type, lanes);
                        break;
                    case Instruction::Select:
                        emit_simple(type, lanes);
                        break;
                    case Instruction::Trunc:
                    case Instruction::ZExt:
                    case Instruction::SExt:
                    case Instruction::FPToUI:
                    case Instruction::FPToSI:
                    case Instruction::UIToFP:
                    case Instruction::SIToFP:
                    case Instruction::FPTrunc:
                    case Instruction::FPExt:
                    case Instruction::AddrSpaceCast: {
                        if (is_half_type(type)) { emit_alu(kConvFp16, lanes); }
                        else if (is_double_type(type)) { emit_alu(kConvFp64, lanes); }
                        else if (is_float_type(type)) { emit_alu(kConvFp32, lanes); }
                        else if (is_int_type(type) && int_bits(type) > 32u) { emit_alu(kConvInt64, lanes); }
                        else { emit_alu(kConvInt32, lanes); }
                        break;
                    }
                    case Instruction::BitCast:
                        break;
                    case Instruction::ExtractElement:
                    case Instruction::InsertElement:
                    case Instruction::ShuffleVector:
                    case Instruction::ExtractValue:
                    case Instruction::InsertValue:
                        emit_alu(kShuffleExtract, 1.0);
                        break;
                    case Instruction::Load: {
                        auto *LI = dyn_cast<LoadInst>(&I);
                        auto addr_space = LI->getPointerAddressSpace();
                        auto *root = pointer_root(LI->getPointerOperand());
                        auto bytes = type_bytes(M, type);
                        if (addr_space == 3u) { shared_load(bytes); }
                        else if (isa<AllocaInst>(root)) { local_load(bytes); }
                        else { mem_load(bytes); }
                        if (bytes >= 16u) { metrics.aligned_16_mem_ops += 1u; }
                        break;
                    }
                    case Instruction::Store: {
                        auto *SI = dyn_cast<StoreInst>(&I);
                        auto addr_space = SI->getPointerAddressSpace();
                        auto *root = pointer_root(SI->getPointerOperand());
                        auto bytes = type_bytes(M, SI->getValueOperand()->getType());
                        if (addr_space == 3u) { shared_store(bytes); }
                        else if (isa<AllocaInst>(root)) { local_store(bytes); }
                        else { mem_store(bytes); }
                        if (bytes >= 16u) { metrics.aligned_16_mem_ops += 1u; }
                        break;
                    }
                    case Instruction::Alloca: {
                        auto *A = dyn_cast<AllocaInst>(&I);
                        uint64_t bytes = 0u;
                        if (is_small_alloca(M, A, bytes)) {
                            metrics.local_alloca_bytes += bytes;
                            ctx.small_allocas.push_back(A);
                            ctx.small_alloca_info.emplace_back(A, bytes);
                        }
                        break;
                    }
                    case Instruction::GetElementPtr: {
                        auto *GEP = dyn_cast<GetElementPtrInst>(&I);
                        auto *root = pointer_root(GEP->getPointerOperand());
                        bool dynamic = false;
                        for (auto it = GEP->idx_begin(), end = GEP->idx_end(); it != end; ++it) {
                            if (!isa<Constant>(*it)) { dynamic = true; break; }
                        }
                        if (dynamic) {
                            metrics.dynamic_local_array_accesses += 1u;
                            if (root != nullptr) { ctx.dynamic_local_bases.insert(root); }
                        }
                        break;
                    }
                    case Instruction::AtomicRMW:
                    case Instruction::AtomicCmpXchg:
                        metrics.atomic_ops += 1u;
                        metrics.dynamic_atomic_ops += weight;
                        break;
                    case Instruction::Br:
                    case Instruction::Switch: {
                        auto *BI = dyn_cast<BranchInst>(&I);
                        if (BI == nullptr || BI->isConditional()) {
                            metrics.conditional_branches += 1u;
                            metrics.dynamic_conditional_branches += weight;
                        }
                        break;
                    }
                    case Instruction::Ret:
                    case Instruction::Unreachable:
                    default:
                        break;
                }
            }

            // Defects.
            if (pure) {
                if (I.use_empty() && !isa<PHINode>(&I)) {
                    metrics.dead_pure_instructions += 1u;
                }
                bool all_const = I.getNumOperands() > 0u;
                for (auto oi = 0u; oi < I.getNumOperands(); ++oi) {
                    if (!isa<Constant>(I.getOperand(oi))) { all_const = false; break; }
                }
                if (all_const) { metrics.constant_foldable_ops += 1u; }
            }
            if (auto *cast = dyn_cast<CastInst>(&I)) {
                if (auto *inner = dyn_cast<CastInst>(cast->getOperand(0))) {
                    if (inner->getType() != cast->getType() &&
                        inner->getOperand(0)->getType() == cast->getType()) {
                        // Only exact, information-preserving roundtrips are
                        // redundant: same value category (float or int) with
                        // a strictly wider intermediate. fptosi/sitofp and
                        // fpext/fptrunc roundtrips are lossy, not redundant.
                        auto *outer_t = cast->getType();
                        auto *mid_t = inner->getType();
                        bool same_category =
                            (outer_t->isFPOrFPVectorTy() && mid_t->isFPOrFPVectorTy()) ||
                            (outer_t->isIntOrIntVectorTy() && mid_t->isIntOrIntVectorTy());
                        bool pointer_roundtrip =
                            outer_t->isPointerTy() || mid_t->isPointerTy();
                        if (pointer_roundtrip ||
                            (same_category && scalar_bits(mid_t) > scalar_bits(outer_t))) {
                            metrics.redundant_cast_roundtrips += 1u;
                        }
                    }
                }
            }
            if (auto *bin = dyn_cast<BinaryOperator>(&I)) {
                auto op = bin->getOpcode();
                if (options.enable_fast_math && (op == Instruction::FAdd || op == Instruction::FSub) &&
                    is_fp_type(type)) {
                    for (auto oi = 0u; oi < 2u; ++oi) {
                        auto *operand = bin->getOperand(oi);
                        if (auto *mul = dyn_cast<BinaryOperator>(operand)) {
                            if (mul->getOpcode() == Instruction::FMul &&
                                mul->getParent() == bin->getParent() && mul->getNumUses() == 1u) {
                                metrics.uncontracted_fma_candidates += 1u;
                                break;
                            }
                        }
                    }
                }
                if (op == Instruction::FDiv && bin->getOperand(1)->getType()->isFPOrFPVectorTy() &&
                    isa<ConstantFP>(bin->getOperand(1))) {
                    if (options.enable_fast_math) { metrics.fp_div_by_constant += 1u; }
                }
                if ((op == Instruction::UDiv || op == Instruction::SDiv ||
                     op == Instruction::URem || op == Instruction::SRem) &&
                    bin->getOperand(1)->getType()->isIntOrIntVectorTy() &&
                    isa<ConstantInt>(bin->getOperand(1))) {
                    metrics.int_div_mod_by_constant += 1u;
                }
                if (op == Instruction::AShr) {
                    if (auto *shl = dyn_cast<BinaryOperator>(bin->getOperand(0))) {
                        if (shl->getOpcode() == Instruction::Shl &&
                            isa<ConstantInt>(bin->getOperand(1)) &&
                            isa<ConstantInt>(shl->getOperand(1))) {
                            auto *a = cast<ConstantInt>(bin->getOperand(1));
                            auto *b = cast<ConstantInt>(shl->getOperand(1));
                            if (a->getZExtValue() == b->getZExtValue() && a->getZExtValue() > 0u) {
                                metrics.unfolded_bitfield_decodes += 1u;
                            }
                        }
                    }
                }
                if (op == Instruction::Sub && isa<ConstantInt>(bin->getOperand(1))) {
                    if (auto *xr = dyn_cast<BinaryOperator>(bin->getOperand(0))) {
                        if (xr->getOpcode() == Instruction::Xor) {
                            for (auto oi = 0u; oi < 2u; ++oi) {
                                if (auto *andop = dyn_cast<BinaryOperator>(xr->getOperand(oi))) {
                                    if (andop->getOpcode() == Instruction::And) {
                                        for (auto j = 0u; j < 2u; ++j) {
                                            if (auto *shr = dyn_cast<BinaryOperator>(andop->getOperand(j))) {
                                                if (shr->getOpcode() == Instruction::LShr ||
                                                    shr->getOpcode() == Instruction::AShr) {
                                                    metrics.unfolded_bitfield_decodes += 1u;
                                                    goto done_xor_half;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                done_xor_half:;
                }
            }
            if (pure && (isa<BinaryOperator>(&I) || isa<CastInst>(&I) ||
                         isa<ICmpInst>(&I) || isa<FCmpInst>(&I) ||
                         isa<SelectInst>(&I) || isa<GetElementPtrInst>(&I))) {
                uint64_t h = 1469598103934665603ull;
                auto mix = [&](uint64_t v) noexcept { h ^= v; h *= 1099511628211ull; };
                mix(I.getOpcode());
                mix(reinterpret_cast<uint64_t>(I.getType()));
                mix(I.getNumOperands());
                for (auto oi = 0u; oi < I.getNumOperands(); ++oi) {
                    mix(reinterpret_cast<uint64_t>(I.getOperand(oi)));
                }
                auto &bucket = seen_pure[h];
                bool duplicate = false;
                for (auto *prev : bucket) {
                    if (prev->getOpcode() != I.getOpcode() || prev->getType() != I.getType() ||
                        prev->getNumOperands() != I.getNumOperands()) {
                        continue;
                    }
                    bool same = true;
                    for (auto oi = 0u; oi < I.getNumOperands(); ++oi) {
                        if (prev->getOperand(oi) != I.getOperand(oi)) { same = false; break; }
                    }
                    if (same) { duplicate = true; break; }
                }
                if (duplicate) { metrics.same_block_cse_duplicates += 1u; }
                else { bucket.push_back(&I); }
            }
            if (pure && !isa<PHINode>(&I) && block_loop_depth_of(BB) > 0u) {
                auto *L = LI.getLoopFor(BB);
                if (L != nullptr) {
                    bool invariant = I.getNumOperands() > 0u;
                    for (auto oi = 0u; oi < I.getNumOperands(); ++oi) {
                        auto *op = I.getOperand(oi);
                        if (isa<Constant>(op) || isa<Argument>(op)) { continue; }
                        if (auto *inst = dyn_cast<Instruction>(op)) {
                            if (L->contains(inst->getParent())) { invariant = false; break; }
                            continue;
                        }
                        invariant = false;
                        break;
                    }
                    if (invariant) {
                        metrics.loop_invariant_pure_ops += 1u;
                        ctx.block_invariant[BB] += 1u;
                        for (auto &rec : loop_records) {
                            if (rec.loop == L) { rec.invariant_ops += 1u; break; }
                        }
                    }
                }
            }
        }
    }

    // Unpromoted small local allocas (not dynamically indexed).
    for (auto *A : ctx.small_allocas) {
        if (!ctx.dynamic_local_bases.count(A)) {
            metrics.unpromoted_scalar_allocas += 1u;
        }
    }

    // Observational ABI prologue estimate for the kernel entry function:
    // entry-block instructions (createHandle / cbufferLoad / threadId /
    // bounds-check) up to the first user memory operation or terminator.
    if (ctx.entry_function == &F) {
        const auto *entry = &F.getEntryBlock();
        uint64_t prologue_instructions = 0u;
        double prologue_cycles = 0.0;
        for (const auto &I : *entry) {
            if (is_user_memory_inst(&I)) { break; }
            ++prologue_instructions;
            auto it = inst_static_cost.find(&I);
            if (it != inst_static_cost.end()) { prologue_cycles += it->second; }
            if (I.isTerminator()) { break; }
        }
        metrics.abi_prologue_instructions += prologue_instructions;
        metrics.abi_prologue_cycles += prologue_cycles;
    }

    // Loop summaries.
    for (auto &rec : loop_records) {
        DxilLoopCostSummary summary;
        summary.loop_id = rec.id;
        summary.depth = rec.loop->getLoopDepth();
        summary.static_trip_count = rec.known ? rec.trip : 0u;
        summary.assumed_weight = rec.weight;
        double body = 0.0;
        uint32_t peak = 0u;
        for (auto *BB : rec.loop->getBlocks()) {
            body += ctx.block_static[BB];
            auto itp = ctx.block_peak.find(BB);
            if (itp != ctx.block_peak.end()) { peak = std::max(peak, itp->second); }
        }
        summary.body_alu_cycles = body;
        summary.peak_live_regs_32b = peak;
        summary.invariant_op_count = rec.invariant_ops;
        metrics.hot_loops.emplace_back(summary);
    }
}

}// namespace

DxilCostMetrics analyze_dxil_llvm_module_cost(llvm::Module &module,
                                              const DxilCostOptions &options) noexcept {
    DxilCostMetrics metrics;
    try {
        metrics.valid = true;
        uint32_t next_loop_id = 1u;
        FunctionCostContext ctx{module, options, metrics, next_loop_id,
                                {}, {}, {}, {}, {}, {}, {}, {},
                                find_dxil_entry_function(module)};
        for (auto &F : module) {
            analyze_llvm_function(F, ctx);
        }
    } catch (...) {
        metrics = DxilCostMetrics{};
    }
    return metrics;
}

DxilCostResult analyze_dxil_bytes_cost(luisa::span<const std::byte> container_or_bitcode_bytes,
                                       const DxilCostOptions &options) noexcept {
    DxilCostResult result;
    try {
        if (container_or_bitcode_bytes.empty()) {
            append_diag(result.diagnostics, DiagnosticSeverity::Error,
                        "Cannot analyze an empty DXIL buffer.");
            return result;
        }
        const char *pIL = reinterpret_cast<const char *>(container_or_bitcode_bytes.data());
        uint32_t pILLength = static_cast<uint32_t>(container_or_bitcode_bytes.size());
        if (const DxilContainerHeader *pContainer = IsDxilContainerLike(pIL, pILLength)) {
            if (!IsValidDxilContainer(pContainer, pILLength)) {
                append_diag(result.diagnostics, DiagnosticSeverity::Error,
                            "Invalid DXIL container: structural framing check failed.");
                return result;
            }
            DxilPartIterator program_it =
                std::find_if(begin(pContainer), end(pContainer),
                             DxilPartIsType(DFCC_DXIL));
            DxilPartIterator debug_it =
                std::find_if(begin(pContainer), end(pContainer),
                             DxilPartIsType(DFCC_ShaderDebugInfoDXIL));
            if (debug_it != end(pContainer)) { program_it = debug_it; }
            if (program_it == end(pContainer)) {
                append_diag(result.diagnostics, DiagnosticSeverity::Error,
                            "DXIL container holds neither a DXIL nor an ILDB program part.");
                return result;
            }
            const DxilProgramHeader *pProgramHeader =
                reinterpret_cast<const DxilProgramHeader *>(
                    GetDxilPartData(*program_it));
            if (!IsValidDxilProgramHeader(pProgramHeader, (*program_it)->PartSize)) {
                append_diag(result.diagnostics, DiagnosticSeverity::Error,
                            "Invalid DXIL program header in container.");
                return result;
            }
            GetDxilProgramBitcode(pProgramHeader, &pIL, &pILLength);
        } else {
            const DxilProgramHeader *pProgramHeader =
                reinterpret_cast<const DxilProgramHeader *>(pIL);
            if (IsValidDxilProgramHeader(pProgramHeader, pILLength)) {
                GetDxilProgramBitcode(pProgramHeader, &pIL, &pILLength);
            }
        }
        std::string diag_text;
        llvm::LLVMContext llvm_context;
        std::unique_ptr<llvm::Module> pModule{
            dxilutil::LoadModuleFromBitcode(llvm::StringRef{pIL, pILLength},
                                            llvm_context, diag_text)};
        if (pModule == nullptr) {
            if (!diag_text.empty()) {
                append_diag(result.diagnostics, DiagnosticSeverity::Error,
                            luisa::string_view{diag_text.data(), diag_text.size()});
            } else {
                append_diag(result.diagnostics, DiagnosticSeverity::Error,
                            "Failed to deserialize the DXIL bitcode module.");
            }
            return result;
        }
        result.metrics = analyze_dxil_llvm_module_cost(*pModule, options);
        result.metrics.binary_bytes = container_or_bitcode_bytes.size();
        result.succeeded = true;
    } catch (...) {
        append_diag(result.diagnostics, DiagnosticSeverity::Error,
                    "DXIL cost analysis failed with an internal exception.");
        result.metrics = DxilCostMetrics{};
        result.succeeded = false;
    }
    return result;
}

}// namespace luisa::dxil::detail
