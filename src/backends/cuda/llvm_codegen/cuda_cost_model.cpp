#include "cuda_cost_model.h"
#include "cuda_codegen_llvm_config.h"
#include "../../common/shader_cost/opcode_cost_table.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <tuple>
#include <vector>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/BlockFrequencyInfo.h>
#include <llvm/Analysis/LoopInfo.h>
#include <llvm/Analysis/CGSCCPassManager.h>
#include <llvm/Analysis/LoopAnalysisManager.h>
#include <llvm/Analysis/ScalarEvolution.h>
#include <llvm/Analysis/TargetTransformInfo.h>
#include <llvm/Analysis/UniformityAnalysis.h>
#include <llvm/Config/llvm-config.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>
#include <llvm/Passes/PassBuilder.h>

namespace luisa::compute::cuda {
namespace {

namespace ll = llvm;

bool is_debug_or_lifetime_intrinsic(llvm::StringRef name) noexcept {
    return name.starts_with("llvm.dbg.") ||
           name.starts_with("llvm.lifetime.") ||
           name.starts_with("llvm.assume") ||
           name.starts_with("llvm.expect") ||
           name.starts_with("llvm.prefetch") ||
           name == "llvm.trap" ||
           name == "llvm.debugtrap" ||
           name == "llvm.stackprotector" ||
           name == "llvm.var.annotation" ||
           name == "llvm.ptr.annotation";
}

std::string ascii_lower(llvm::StringRef text) noexcept {
    std::string result;
    result.reserve(text.size());
    for (auto c : text) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
        result.push_back(c);
    }
    return result;
}

double vector_lanes(const llvm::Type *type) noexcept {
    if (type == nullptr) { return 1.0; }
    if (auto *vector = llvm::dyn_cast<llvm::FixedVectorType>(type)) {
        return static_cast<double>(vector->getNumElements());
    }
    return 1.0;
}

uint32_t integer_bits(const llvm::Type *type) noexcept {
    if (type == nullptr) { return 32u; }
    auto *scalar = type->getScalarType();
    if (scalar->isIntegerTy()) {
        auto bits = scalar->getIntegerBitWidth();
        if (bits <= 16u) { return 16u; }
        if (bits <= 32u) { return 32u; }
        return 64u;
    }
    if (scalar->isPointerTy()) { return 64u; }
    return 32u;
}

bool is_fp16(const llvm::Type *type) noexcept {
    if (type == nullptr) { return false; }
    auto *scalar = type->getScalarType();
    return scalar->isHalfTy() || scalar->isBFloatTy();
}

bool is_fp32(const llvm::Type *type) noexcept {
    return type != nullptr && type->getScalarType()->isFloatTy();
}

bool is_fp64(const llvm::Type *type) noexcept {
    return type != nullptr && type->getScalarType()->isDoubleTy();
}

bool is_integer(const llvm::Type *type) noexcept {
    return type != nullptr && type->getScalarType()->isIntegerTy();
}

bool is_float(const llvm::Type *type) noexcept {
    return type != nullptr && type->getScalarType()->isFloatingPointTy();
}

lc::cost::AluOpClass fp_simple_class(const llvm::Type *type) noexcept {
    if (is_fp16(type)) { return lc::cost::AluOpClass::Fp16Simple; }
    if (is_fp64(type)) { return lc::cost::AluOpClass::Fp64Simple; }
    return lc::cost::AluOpClass::Fp32Simple;
}

lc::cost::AluOpClass fp_fma_class(const llvm::Type *type) noexcept {
    if (is_fp16(type)) { return lc::cost::AluOpClass::Fp16Fma; }
    if (is_fp64(type)) { return lc::cost::AluOpClass::Fp64Fma; }
    return lc::cost::AluOpClass::Fp32Fma;
}

lc::cost::AluOpClass fp_div_class(const llvm::Type *type,
                                  bool fast_math) noexcept {
    if (is_fp16(type)) { return lc::cost::AluOpClass::Fp16Div; }
    if (is_fp64(type)) { return lc::cost::AluOpClass::Fp64Div; }
    return fast_math ? lc::cost::AluOpClass::Fp32DivFast :
                       lc::cost::AluOpClass::Fp32DivStrict;
}

lc::cost::AluOpClass fp_sfu_class(const llvm::Type *type) noexcept {
    if (is_fp16(type)) { return lc::cost::AluOpClass::Fp16Sfu; }
    if (is_fp64(type)) { return lc::cost::AluOpClass::Fp64Sfu; }
    return lc::cost::AluOpClass::SfuFp32;
}

lc::cost::AluOpClass compound_math_class(const llvm::Type *type) noexcept {
    if (is_fp16(type)) { return lc::cost::AluOpClass::CompoundMathFp16; }
    if (is_fp64(type)) { return lc::cost::AluOpClass::CompoundMathFp64; }
    return lc::cost::AluOpClass::CompoundMathFp32;
}

lc::cost::AluOpClass int_simple_class(const llvm::Type *type) noexcept {
    auto bits = integer_bits(type);
    if (bits <= 16u) { return lc::cost::AluOpClass::Int16Simple; }
    if (bits <= 32u) { return lc::cost::AluOpClass::Int32Simple; }
    return lc::cost::AluOpClass::Int64Simple;
}

lc::cost::AluOpClass int_mul_class(const llvm::Type *type) noexcept {
    auto bits = integer_bits(type);
    if (bits <= 16u) { return lc::cost::AluOpClass::Int16Mul; }
    if (bits <= 32u) { return lc::cost::AluOpClass::Int32Mul; }
    return lc::cost::AluOpClass::Int64Mul;
}

lc::cost::AluOpClass int_divrem_class(const llvm::Type *type) noexcept {
    auto bits = integer_bits(type);
    if (bits <= 16u) { return lc::cost::AluOpClass::Int16DivRem; }
    if (bits <= 32u) { return lc::cost::AluOpClass::Int32DivRem; }
    return lc::cost::AluOpClass::Int64DivRem;
}

bool is_pure_alu_inst(const llvm::Instruction &inst) noexcept {
    if (inst.isTerminator() || llvm::isa<llvm::PHINode>(inst) ||
        llvm::isa<llvm::AllocaInst>(inst) || llvm::isa<llvm::LoadInst>(inst) ||
        llvm::isa<llvm::StoreInst>(inst) || llvm::isa<llvm::CallBase>(inst) ||
        llvm::isa<llvm::GetElementPtrInst>(inst) ||
        llvm::isa<llvm::FenceInst>(inst) ||
        llvm::isa<llvm::AtomicRMWInst>(inst) ||
        llvm::isa<llvm::AtomicCmpXchgInst>(inst) ||
        llvm::isa<llvm::LandingPadInst>(inst) ||
        llvm::isa<llvm::CatchPadInst>(inst) ||
        llvm::isa<llvm::CleanupPadInst>(inst) ||
        llvm::isa<llvm::VAArgInst>(inst) ||
        llvm::isa<llvm::FreezeInst>(inst)) {
        return false;
    }
    return !inst.mayHaveSideEffects() && !inst.mayReadOrWriteMemory();
}

bool is_all_constants(const llvm::Instruction &inst) noexcept {
    if (inst.getNumOperands() == 0u) { return false; }
    for (auto &op : inst.operands()) {
        if (!llvm::isa<llvm::Constant>(op.get())) { return false; }
    }
    return true;
}

bool is_constant_splat_value(const llvm::Value *value) noexcept {
    return value != nullptr && llvm::isa<llvm::Constant>(value);
}

uint32_t value_register_slots(const llvm::Value *value,
                              const llvm::DataLayout &dl) noexcept {
    if (value == nullptr || value->getType()->isVoidTy()) { return 0u; }
    auto size = dl.getTypeStoreSize(value->getType());
    uint64_t bytes = size.isScalable() ? 4u : size.getFixedValue();
    if (bytes == 0u) { bytes = 1u; }
    return static_cast<uint32_t>((bytes + 3u) / 4u);
}

uint32_t memory_operations_for_intrinsic(const std::string &lower_name) noexcept {
    if (lower_name.find("barrier") != std::string::npos ||
        lower_name.find("membar") != std::string::npos ||
        lower_name.find("bar.") != std::string::npos ||
        lower_name.find("bar0") != std::string::npos) {
        return 1u;
    }
    return 0u;
}

void collect_reachable_functions(
    llvm::Module &module,
    llvm::SmallPtrSetImpl<const llvm::Function *> &reachable) noexcept {
    llvm::SmallVector<const llvm::Function *, 32> worklist;
    auto enqueue = [&](const llvm::Function *fn) noexcept {
        if (fn != nullptr && !fn->isDeclaration() &&
            reachable.insert(fn).second) {
            worklist.emplace_back(fn);
        }
    };
    for (auto &fn : module) {
        if (!fn.isDeclaration() && !fn.getName().starts_with("__nv_")) {
            enqueue(&fn);
        }
    }
    if (reachable.empty()) {
        for (auto &fn : module) { enqueue(&fn); }
    }
    while (!worklist.empty()) {
        auto *fn = worklist.back();
        worklist.pop_back();
        for (auto &block : *const_cast<llvm::Function *>(fn)) {
            for (auto &inst : block) {
                if (auto *call = llvm::dyn_cast<llvm::CallBase>(&inst)) {
                    if (auto *callee = call->getCalledFunction()) {
                        enqueue(callee);
                    }
                }
            }
        }
    }
}

struct FunctionAnalysisResults {
    llvm::LoopInfo *loop_info{nullptr};
    llvm::DominatorTree *dom_tree{nullptr};
    llvm::ScalarEvolution *scalar_evolution{nullptr};
    llvm::BlockFrequencyInfo *block_frequency{nullptr};
    llvm::UniformityInfo *uniformity{nullptr};
    llvm::TargetTransformInfo *target_ir{nullptr};
};

FunctionAnalysisResults query_function_analyses(
    llvm::Function &fn, llvm::FunctionAnalysisManager &fam) noexcept {
    FunctionAnalysisResults r;
    r.loop_info = &fam.getResult<llvm::LoopAnalysis>(fn);
    r.dom_tree = &fam.getResult<llvm::DominatorTreeAnalysis>(fn);
    r.scalar_evolution = &fam.getResult<llvm::ScalarEvolutionAnalysis>(fn);
    r.block_frequency = &fam.getResult<llvm::BlockFrequencyAnalysis>(fn);
    r.uniformity = &fam.getResult<llvm::UniformityInfoAnalysis>(fn);
    r.target_ir = &fam.getResult<llvm::TargetIRAnalysis>(fn);
    return r;
}

void analyze_function(
    llvm::Function &fn,
    const CUDACodegenLLVMConfig &config,
    const lc::cost::CostTableWeights &weights,
    lc::cost::TargetArchProfile profile,
    uint32_t &next_loop_id,
    lc::cost::StageCostReport &stage,
    llvm::FunctionAnalysisManager &fam) noexcept {
    if (fn.isDeclaration() || fn.empty()) { return; }
    auto analyses = query_function_analyses(fn, fam);
    auto &li = *analyses.loop_info;
    auto &se = *analyses.scalar_evolution;
    auto &bfi = *analyses.block_frequency;
    auto &ui = *analyses.uniformity;
    auto &tti = *analyses.target_ir;
    static_cast<void>(tti);
    const auto &dl = fn.getParent()->getDataLayout();

    llvm::DenseMap<const llvm::BasicBlock *, double> block_weight;
    block_weight.reserve(fn.size() * 2u + 1u);
    llvm::DenseMap<const llvm::BasicBlock *, uint32_t> block_peak_live;
    llvm::DenseMap<const llvm::Instruction *, double> inst_static_cost;
    llvm::DenseMap<const llvm::Loop *, uint32_t> loop_invariant_count;
    for (auto *loop : li.getLoopsInPreorder()) {
        loop_invariant_count.try_emplace(loop, 0u);
    }

    auto entry_freq = bfi.getEntryFreq().getFrequency();
    for (auto &block : fn) {
        ++stage.total_basic_blocks;
        double weight = 1.0;
        if (entry_freq != 0u) {
            auto freq = bfi.getBlockFreq(&block).getFrequency();
            if (freq > entry_freq) {
                weight = static_cast<double>(freq) /
                         static_cast<double>(entry_freq);
            }
        }
        weight = std::clamp(weight, 1.0, 1.0e6);
        block_weight[&block] = weight;
    }

    // CSE duplicate detection is local to each basic block.
    for (auto &block : fn) {
        std::map<std::array<uintptr_t, 5>, unsigned> seen;
        for (auto &inst : block) {
            ++stage.total_instructions;
            bool pure = is_pure_alu_inst(inst);
            auto *loop = li.getLoopFor(&block);
            if (pure && !llvm::isa<llvm::FreezeInst>(inst)) {
                // Defect: loop-invariant pure operations.
                if (loop != nullptr) {
                    bool all_invariant = true;
                    for (auto &op : inst.operands()) {
                        auto *value = op.get();
                        if (!loop->isLoopInvariant(value)) {
                            all_invariant = false;
                            break;
                        }
                    }
                    if (all_invariant) {
                        ++stage.defects.loop_invariant_pure_ops;
                        ++loop_invariant_count[loop];
                    }
                }
                // Defect: constant-foldable pure operations.
                if (is_all_constants(inst)) {
                    ++stage.defects.constant_foldable_ops;
                }
                // Defect: dead pure instructions.
                if (inst.use_empty() && !inst.getType()->isVoidTy() &&
                    !llvm::isa<llvm::BitCastInst>(inst)) {
                    ++stage.defects.dead_pure_instructions;
                }
                // Defect: same-block common subexpressions.
                if (inst.getNumOperands() >= 1u &&
                    inst.getNumOperands() <= 3u) {
                    std::array<uintptr_t, 5> key{
                        static_cast<uintptr_t>(inst.getOpcode()),
                        reinterpret_cast<uintptr_t>(inst.getType()),
                        static_cast<uintptr_t>(0u),
                        static_cast<uintptr_t>(0u),
                        static_cast<uintptr_t>(0u)};
                    unsigned index = 2u;
                    for (auto &op : inst.operands()) {
                        key[index++] = reinterpret_cast<uintptr_t>(op.get());
                    }
                    auto [it, inserted] = seen.emplace(key, 1u);
                    if (!inserted) {
                        ++it->second;
                        ++stage.defects.same_block_cse_duplicates;
                    }
                }
            }

            // Defect: redundant cast round-trips.
            if (llvm::isa<llvm::FPTruncInst>(inst) ||
                llvm::isa<llvm::FPExtInst>(inst) ||
                llvm::isa<llvm::TruncInst>(inst) ||
                llvm::isa<llvm::ZExtInst>(inst) ||
                llvm::isa<llvm::SExtInst>(inst) ||
                llvm::isa<llvm::PtrToIntInst>(inst) ||
                llvm::isa<llvm::IntToPtrInst>(inst)) {
                if (auto *inner = llvm::dyn_cast<llvm::Instruction>(
                        inst.getOperand(0u))) {
                    bool roundtrip = false;
                    // Only exact widening roundtrips are redundant:
                    // widen-then-narrow (FPTrunc after FPExt, Trunc after
                    // ZExt/SExt) preserves the value; narrow-then-widen
                    // (FPExt after FPTrunc, ZExt/SExt after Trunc) is lossy.
                    if (llvm::isa<llvm::FPTruncInst>(inst) &&
                        llvm::isa<llvm::FPExtInst>(inner)) {
                        roundtrip = inner->getOperand(0u)->getType() ==
                                    inst.getType();
                    } else if (llvm::isa<llvm::TruncInst>(inst) &&
                               (llvm::isa<llvm::ZExtInst>(inner) ||
                                llvm::isa<llvm::SExtInst>(inner))) {
                        roundtrip = inner->getOperand(0u)->getType() ==
                                    inst.getType();
                    } else if (llvm::isa<llvm::IntToPtrInst>(inst) &&
                               llvm::isa<llvm::PtrToIntInst>(inner)) {
                        roundtrip = inner->getOperand(0u)->getType() ==
                                    inst.getType();
                    } else if (llvm::isa<llvm::PtrToIntInst>(inst) &&
                               llvm::isa<llvm::IntToPtrInst>(inner)) {
                        roundtrip = inner->getOperand(0u)->getType() ==
                                    inst.getType();
                    }
                    if (roundtrip) {
                        ++stage.defects.redundant_cast_roundtrips;
                    }
                }
            }

            // Defects: bitfield decode patterns.
            if (auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(&inst)) {
                auto opcode = bin->getOpcode();
                if (opcode == llvm::Instruction::And) {
                    llvm::Value *other = nullptr;
                    if (llvm::isa<llvm::ConstantInt>(bin->getOperand(1u))) {
                        other = bin->getOperand(0u);
                    } else if (llvm::isa<llvm::ConstantInt>(
                                   bin->getOperand(0u))) {
                        other = bin->getOperand(1u);
                    }
                    if (other != nullptr) {
                        if (auto *shift = llvm::dyn_cast<llvm::BinaryOperator>(
                                other)) {
                            if ((shift->getOpcode() ==
                                     llvm::Instruction::LShr ||
                                 shift->getOpcode() ==
                                     llvm::Instruction::AShr) &&
                                llvm::isa<llvm::ConstantInt>(
                                    shift->getOperand(1u))) {
                                ++stage.defects.unfolded_bitfield_decodes;
                            }
                        }
                    }
                } else if ((opcode == llvm::Instruction::LShr ||
                            opcode == llvm::Instruction::AShr) &&
                           llvm::isa<llvm::ConstantInt>(
                               bin->getOperand(1u))) {
                    if (auto *inner =
                            llvm::dyn_cast<llvm::BinaryOperator>(
                                bin->getOperand(0u))) {
                        if (inner->getOpcode() == llvm::Instruction::And &&
                            (llvm::isa<llvm::ConstantInt>(
                                 inner->getOperand(1u)) ||
                             llvm::isa<llvm::ConstantInt>(
                                 inner->getOperand(0u)))) {
                            auto *inner_other =
                                llvm::isa<llvm::ConstantInt>(
                                    inner->getOperand(1u)) ?
                                    inner->getOperand(0u) :
                                    inner->getOperand(1u);
                            if (!llvm::isa<llvm::BinaryOperator>(
                                    inner_other)) {
                                ++stage.defects.unfolded_bitfield_decodes;
                            }
                        }
                    }
                }
                // Defects: uncontracted FMA candidates.
                if (opcode == llvm::Instruction::FAdd ||
                    opcode == llvm::Instruction::FSub) {
                    bool has_fmul = false;
                    for (unsigned i = 0u; i < bin->getNumOperands(); ++i) {
                        auto *operand = bin->getOperand(i);
                        if (llvm::isa<llvm::BinaryOperator>(operand)) {
                            auto *op_bin =
                                llvm::cast<llvm::BinaryOperator>(operand);
                            if (op_bin->getOpcode() ==
                                llvm::Instruction::FMul) {
                                has_fmul = true;
                            }
                        }
                        if (auto *unary =
                                llvm::dyn_cast<llvm::UnaryOperator>(operand)) {
                            if (unary->getOpcode() ==
                                llvm::Instruction::FNeg) {
                                if (auto *inner =
                                        llvm::dyn_cast<llvm::BinaryOperator>(
                                            unary->getOperand(0u))) {
                                    if (inner->getOpcode() ==
                                        llvm::Instruction::FMul) {
                                        has_fmul = true;
                                    }
                                }
                            }
                        }
                    }
                    if (config.enable_fast_math && has_fmul) {
                        ++stage.defects.uncontracted_fma_candidates;
                    }
                }
                // Defects: division by a constant.
                if (opcode == llvm::Instruction::FDiv) {
                    if (is_constant_splat_value(bin->getOperand(1u))) {
                        ++stage.defects.fp_div_by_constant;
                    }
                }
                if (opcode == llvm::Instruction::UDiv ||
                    opcode == llvm::Instruction::SDiv ||
                    opcode == llvm::Instruction::URem ||
                    opcode == llvm::Instruction::SRem) {
                    if (is_constant_splat_value(bin->getOperand(1u))) {
                        ++stage.defects.int_div_mod_by_constant;
                    }
                }
            }

            auto record_op = [&](lc::cost::AluOpClass op_class,
                                 double lanes) noexcept {
                auto *inst_loop = loop;
                bool uniform = true;
                if (analyses.uniformity != nullptr) {
                    // LLVM renamed isUniform() to isUniformAtDef() together with the
                    // divergent-at-use queries; isUniformAtDef(I) is the same def-point
                    // query isUniform(I) performed, so the cost model answer is unchanged.
                    #if LLVM_VERSION_MAJOR >= 22
                    uniform = ui.isUniformAtDef(&inst);
                    #else
                    uniform = ui.isUniform(&inst);
                    #endif
                }
                auto weight = block_weight.lookup(&block);
                if (weight <= 0.0) { weight = 1.0; }
                auto cost = lc::cost::record_alu_op(
                    stage.alu, weights, op_class, lanes, weight, uniform);
                if (cost > 0.0) {
                    inst_static_cost[&inst] = cost;
                }
                static_cast<void>(inst_loop);
            };

            auto *result_type = inst.getType();
            double lanes = vector_lanes(result_type);

            if (auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(&inst)) {
                auto opcode = binary->getOpcode();
                auto operand_type = binary->getOperand(0u)->getType();
                switch (opcode) {
                    case llvm::Instruction::FAdd:
                    case llvm::Instruction::FSub:
                    case llvm::Instruction::FMul: {
                        if (is_float(result_type)) {
                            record_op(fp_simple_class(result_type), lanes);
                        } else if (is_integer(result_type)) {
                            record_op(opcode == llvm::Instruction::FMul ?
                                          int_mul_class(result_type) :
                                          int_simple_class(result_type),
                                      lanes);
                        }
                        break;
                    }
                    case llvm::Instruction::FDiv:
                        record_op(fp_div_class(result_type,
                                               config.enable_fast_math),
                                  lanes);
                        break;
                    case llvm::Instruction::FRem:
                        record_op(compound_math_class(result_type), lanes);
                        break;
                    case llvm::Instruction::Add:
                    case llvm::Instruction::Sub:
                    case llvm::Instruction::And:
                    case llvm::Instruction::Or:
                    case llvm::Instruction::Xor:
                    case llvm::Instruction::Shl:
                    case llvm::Instruction::LShr:
                    case llvm::Instruction::AShr:
                        record_op(int_simple_class(result_type), lanes);
                        break;
                    case llvm::Instruction::Mul:
                        record_op(int_mul_class(result_type), lanes);
                        break;
                    case llvm::Instruction::UDiv:
                    case llvm::Instruction::SDiv:
                    case llvm::Instruction::URem:
                    case llvm::Instruction::SRem:
                        record_op(int_divrem_class(result_type), lanes);
                        break;
                    default:
                        static_cast<void>(operand_type);
                        break;
                }
            } else if (auto *unary =
                           llvm::dyn_cast<llvm::UnaryOperator>(&inst)) {
                if (unary->getOpcode() == llvm::Instruction::FNeg &&
                    is_float(result_type)) {
                    record_op(fp_simple_class(result_type), lanes);
                }
            } else if (llvm::isa<llvm::SelectInst>(inst)) {
                if (is_float(result_type)) {
                    record_op(fp_simple_class(result_type), lanes);
                } else if (is_integer(result_type)) {
                    record_op(int_simple_class(result_type), lanes);
                }
            } else if (llvm::isa<llvm::ICmpInst>(inst)) {
                record_op(int_simple_class(inst.getOperand(0u)->getType()),
                          lanes);
            } else if (llvm::isa<llvm::FCmpInst>(inst)) {
                record_op(fp_simple_class(inst.getOperand(0u)->getType()),
                          lanes);
            } else if (llvm::isa<llvm::FPExtInst>(inst) ||
                       llvm::isa<llvm::FPTruncInst>(inst)) {
                if (is_fp16(result_type)) {
                    record_op(lc::cost::AluOpClass::ConvFp16, lanes);
                } else if (is_fp64(result_type)) {
                    record_op(lc::cost::AluOpClass::ConvFp64, lanes);
                } else {
                    record_op(lc::cost::AluOpClass::ConvFp32, lanes);
                }
            } else if (llvm::isa<llvm::SIToFPInst>(inst) ||
                       llvm::isa<llvm::UIToFPInst>(inst)) {
                if (is_fp16(result_type)) {
                    record_op(lc::cost::AluOpClass::ConvFp16, lanes);
                } else if (is_fp64(result_type)) {
                    record_op(lc::cost::AluOpClass::ConvFp64, lanes);
                } else {
                    record_op(lc::cost::AluOpClass::ConvFp32, lanes);
                }
            } else if (llvm::isa<llvm::FPToSIInst>(inst) ||
                       llvm::isa<llvm::FPToUIInst>(inst) ||
                       llvm::isa<llvm::ZExtInst>(inst) ||
                       llvm::isa<llvm::SExtInst>(inst) ||
                       llvm::isa<llvm::TruncInst>(inst)) {
                record_op(integer_bits(result_type) <= 32u ?
                              lc::cost::AluOpClass::ConvInt32 :
                              lc::cost::AluOpClass::ConvInt64,
                          lanes);
            } else if (llvm::isa<llvm::BitCastInst>(inst)) {
                record_op(lc::cost::AluOpClass::BitcastNoop, lanes);
            } else if (llvm::isa<llvm::PtrToIntInst>(inst) ||
                       llvm::isa<llvm::IntToPtrInst>(inst)) {
                record_op(lc::cost::AluOpClass::ConvInt64, 1.0);
            } else if (llvm::isa<llvm::ExtractElementInst>(inst) ||
                       llvm::isa<llvm::InsertElementInst>(inst) ||
                       llvm::isa<llvm::ExtractValueInst>(inst) ||
                       llvm::isa<llvm::InsertValueInst>(inst)) {
                record_op(lc::cost::AluOpClass::ShuffleExtractConst, 1.0);
            } else if (llvm::isa<llvm::ShuffleVectorInst>(inst)) {
                record_op(lc::cost::AluOpClass::ShuffleExtractConst, lanes);
            } else if (auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
                auto as = load->getPointerAddressSpace();
                if (as == 3u) {
                    ++stage.mem_ctrl.shared_loads;
                } else if (as == 5u ||
                           (as == 0u &&
                            llvm::isa<llvm::AllocaInst>(
                                load->getPointerOperand()
                                    ->stripPointerCasts()))) {
                    ++stage.mem_ctrl.local_alloca_loads;
                } else {
                    ++stage.mem_ctrl.global_loads;
                }
                auto bytes = dl.getTypeStoreSize(load->getType());
                auto byte_count = bytes.isScalable() ?
                                      0u :
                                      bytes.getFixedValue();
                if (byte_count >= 16u ||
                    load->getAlign().value() >= 16u) {
                    ++stage.mem_ctrl.aligned_16_mem_ops;
                }
            } else if (auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
                auto as = store->getPointerAddressSpace();
                if (as == 3u) {
                    ++stage.mem_ctrl.shared_stores;
                } else if (as == 5u ||
                           (as == 0u &&
                            llvm::isa<llvm::AllocaInst>(
                                store->getPointerOperand()
                                    ->stripPointerCasts()))) {
                    ++stage.mem_ctrl.local_alloca_stores;
                } else {
                    ++stage.mem_ctrl.global_stores;
                }
                auto bytes = dl.getTypeStoreSize(
                    store->getValueOperand()->getType());
                auto byte_count = bytes.isScalable() ?
                                      0u :
                                      bytes.getFixedValue();
                if (byte_count >= 16u ||
                    store->getAlign().value() >= 16u) {
                    ++stage.mem_ctrl.aligned_16_mem_ops;
                }
            } else if (auto *alloca = llvm::dyn_cast<llvm::AllocaInst>(&inst)) {
                auto bytes = dl.getTypeAllocSize(alloca->getAllocatedType());
                if (!bytes.isScalable()) {
                    stage.pressure.local_alloca_bytes += bytes.getFixedValue();
                }
                auto *allocated = alloca->getAllocatedType();
                if (!allocated->isAggregateType() &&
                    !allocated->isArrayTy()) {
                    ++stage.defects.unpromoted_scalar_allocas;
                }
            } else if (auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&inst)) {
                if (llvm::isa<llvm::AllocaInst>(
                        gep->getPointerOperand()->stripPointerCasts())) {
                    bool dynamic = false;
                    for (auto it = gep->idx_begin(); it != gep->idx_end(); ++it) {
                        if (!llvm::isa<llvm::Constant>(it->get())) {
                            dynamic = true;
                            break;
                        }
                    }
                    if (dynamic) {
                        ++stage.pressure.dynamic_local_array_accesses;
                    }
                }
            } else if (llvm::isa<llvm::BranchInst>(inst)) {
                if (llvm::cast<llvm::BranchInst>(&inst)->isConditional()) {
                    ++stage.mem_ctrl.conditional_branches;
                }
            } else if (llvm::isa<llvm::SwitchInst>(inst)) {
                ++stage.mem_ctrl.conditional_branches;
            } else if (llvm::isa<llvm::AtomicRMWInst>(inst) ||
                       llvm::isa<llvm::AtomicCmpXchgInst>(inst)) {
                ++stage.mem_ctrl.atomic_ops;
            } else if (auto *call = llvm::dyn_cast<llvm::CallBase>(&inst)) {
                if (auto *callee = call->getCalledFunction()) {
                    auto name = callee->getName();
                    if (is_debug_or_lifetime_intrinsic(name)) {
                        continue;
                    }
                    auto lower = ascii_lower(name);
                    if (name.starts_with("llvm.fma.") ||
                        name.starts_with("llvm.fmuladd.")) {
                        record_op(fp_fma_class(result_type), lanes);
                    } else if (name.starts_with("llvm.sqrt.") ||
                               name.starts_with("llvm.sin.") ||
                               name.starts_with("llvm.cos.") ||
                               name.starts_with("llvm.exp2.") ||
                               name.starts_with("llvm.log2.")) {
                        record_op(fp_sfu_class(result_type), lanes);
                    } else if (name.starts_with("llvm.fabs.") ||
                               name.starts_with("llvm.minnum.") ||
                               name.starts_with("llvm.maxnum.") ||
                               name.starts_with("llvm.copysign.")) {
                        record_op(fp_simple_class(result_type), lanes);
                    } else if (name.starts_with("llvm.bitreverse.") ||
                               name.starts_with("llvm.ctpop.") ||
                               name.starts_with("llvm.bswap.") ||
                               name.starts_with("llvm.fshl.") ||
                               name.starts_with("llvm.fshr.") ||
                               name.starts_with("llvm.ctlz.") ||
                               name.starts_with("llvm.cttz.") ||
                               name.starts_with("llvm.smax.") ||
                               name.starts_with("llvm.smin.") ||
                               name.starts_with("llvm.umax.") ||
                               name.starts_with("llvm.umin.") ||
                               name.starts_with("llvm.abs.")) {
                        record_op(int_simple_class(result_type), lanes);
                    } else if (name.starts_with("llvm.nvvm.")) {
                        if (lower.find("rayquery") != std::string::npos) {
                            ++stage.mem_ctrl.ray_query_ops;
                        } else if (lower.find("tex") != std::string::npos ||
                                   lower.find("tld") != std::string::npos ||
                                   lower.find("txq") != std::string::npos) {
                            ++stage.mem_ctrl.texture_ops;
                        } else if (lower.find("atom") != std::string::npos) {
                            ++stage.mem_ctrl.atomic_ops;
                        } else if (lower.find("shfl") != std::string::npos ||
                                   lower.find("vote") != std::string::npos ||
                                   lower.find("match") != std::string::npos ||
                                   lower.find("redux") != std::string::npos) {
                            ++stage.mem_ctrl.wave_ops;
                        } else if (memory_operations_for_intrinsic(lower) != 0u) {
                            ++stage.mem_ctrl.barriers;
                        } else if (lower.find("st.") != std::string::npos ||
                                   lower.find("st_") != std::string::npos ||
                                   lower.find("store") != std::string::npos) {
                            if (lower.find("shared") != std::string::npos) {
                                ++stage.mem_ctrl.shared_stores;
                            } else {
                                ++stage.mem_ctrl.global_stores;
                            }
                        } else if (lower.find("ld.") != std::string::npos ||
                                   lower.find("ldu") != std::string::npos ||
                                   lower.find("load") != std::string::npos) {
                            if (lower.find("shared") != std::string::npos) {
                                ++stage.mem_ctrl.shared_loads;
                            } else {
                                ++stage.mem_ctrl.global_loads;
                            }
                        } else if (lower.find("sqrt") != std::string::npos ||
                                   lower.find("rsqrt") != std::string::npos ||
                                   lower.find("rcp") != std::string::npos ||
                                   lower.find("sin") != std::string::npos ||
                                   lower.find("cos") != std::string::npos ||
                                   lower.find("ex2") != std::string::npos ||
                                   lower.find("lg2") != std::string::npos ||
                                   lower.find("tanh") != std::string::npos) {
                            record_op(fp_sfu_class(result_type), lanes);
                        } else if (lower.find("idp") != std::string::npos ||
                                   lower.find("dot") != std::string::npos) {
                            record_op(lc::cost::AluOpClass::PackedDot, 1.0);
                        } else if (lower.find("fma") != std::string::npos ||
                                   lower.find("mad") != std::string::npos) {
                            record_op(fp_fma_class(result_type), lanes);
                        } else if (lower.find("abs") != std::string::npos ||
                                   lower.find("min") != std::string::npos ||
                                   lower.find("max") != std::string::npos ||
                                   lower.find("clamp") != std::string::npos) {
                            if (is_float(result_type)) {
                                record_op(fp_simple_class(result_type), lanes);
                            } else if (is_integer(result_type)) {
                                record_op(int_simple_class(result_type), lanes);
                            }
                        } else if (lower.find("bfe") != std::string::npos ||
                                   lower.find("bfi") != std::string::npos ||
                                   lower.find("brev") != std::string::npos ||
                                   lower.find("popc") != std::string::npos ||
                                   lower.find("clz") != std::string::npos ||
                                   lower.find("ffs") != std::string::npos ||
                                   lower.find("shl") != std::string::npos ||
                                   lower.find("shr") != std::string::npos) {
                            record_op(int_simple_class(result_type), lanes);
                        } else if (!result_type->isVoidTy()) {
                            if (is_float(result_type)) {
                                record_op(fp_simple_class(result_type), lanes);
                            } else if (is_integer(result_type)) {
                                record_op(int_simple_class(result_type), lanes);
                            }
                        }
                    } else if (name.starts_with("__nv_")) {
                        ++stage.mem_ctrl.non_inlined_calls;
                        if (config.enable_fast_math) {
                            ++stage.defects.unintended_libdevice_calls;
                        }
                        if (!result_type->isVoidTy()) {
                            record_op(
                                is_float(result_type) ?
                                    compound_math_class(result_type) :
                                    (is_integer(result_type) ?
                                         int_simple_class(result_type) :
                                         lc::cost::AluOpClass::Fp32Simple),
                                lanes);
                        }
                    } else if (!name.starts_with("llvm.")) {
                        ++stage.mem_ctrl.non_inlined_calls;
                    }
                } else if (llvm::isa<llvm::InlineAsm>(
                               call->getCalledOperand())) {
                    auto *asm_value = llvm::cast<llvm::InlineAsm>(
                        call->getCalledOperand());
                    auto lower = ascii_lower(asm_value->getAsmString());
                    if (lower.find("bar.") != std::string::npos ||
                        lower.find("barrier") != std::string::npos ||
                        lower.find("membar") != std::string::npos) {
                        ++stage.mem_ctrl.barriers;
                    }
                    if (lower.find("atom") != std::string::npos) {
                        ++stage.mem_ctrl.atomic_ops;
                    }
                    if (lower.find("shfl") != std::string::npos ||
                        lower.find("vote") != std::string::npos) {
                        ++stage.mem_ctrl.wave_ops;
                    }
                }
            }
        }
    }

    // Backward CFG liveness for register pressure.
    const auto block_count = fn.size();
    std::vector<const llvm::BasicBlock *> blocks;
    blocks.reserve(block_count);
    llvm::DenseMap<const llvm::BasicBlock *, uint32_t> block_indices;
    block_indices.reserve(block_count * 2u + 1u);
    for (auto &block : fn) {
        block_indices[&block] = static_cast<uint32_t>(blocks.size());
        blocks.emplace_back(&block);
    }
    std::vector<llvm::DenseSet<const llvm::Value *>> uses(block_count);
    std::vector<llvm::DenseSet<const llvm::Value *>> defs(block_count);
    for (uint32_t bi = 0u; bi < blocks.size(); ++bi) {
        llvm::DenseSet<const llvm::Value *> local_defs;
        for (auto &inst : *blocks[bi]) {
            for (auto &op : inst.operands()) {
                auto *value = op.get();
                if (llvm::isa<llvm::Constant>(value) ||
                    llvm::isa<llvm::BasicBlock>(value) ||
                    llvm::isa<llvm::MetadataAsValue>(value)) {
                    continue;
                }
                if (!llvm::isa<llvm::Instruction>(value) &&
                    !llvm::isa<llvm::Argument>(value)) {
                    continue;
                }
                if (!local_defs.contains(value)) {
                    uses[bi].insert(value);
                }
            }
            if (!inst.getType()->isVoidTy()) {
                local_defs.insert(&inst);
                defs[bi].insert(&inst);
            }
        }
    }
    std::vector<llvm::DenseSet<const llvm::Value *>> live_in(block_count);
    std::vector<llvm::DenseSet<const llvm::Value *>> live_out(block_count);
    bool changed = true;
    auto iterations = 0u;
    const auto max_iterations = std::max(64u, static_cast<uint32_t>(block_count) * 4u);
    while (changed && iterations < max_iterations) {
        changed = false;
        ++iterations;
        for (auto i = static_cast<int>(block_count) - 1; i >= 0; --i) {
            auto bi = static_cast<uint32_t>(i);
            llvm::DenseSet<const llvm::Value *> new_out;
            for (auto *succ : llvm::successors(blocks[bi])) {
                auto it = block_indices.find(succ);
                if (it == block_indices.end()) { continue; }
                for (auto *value : live_in[it->second]) {
                    new_out.insert(value);
                }
            }
            llvm::DenseSet<const llvm::Value *> new_in = uses[bi];
            for (auto *value : new_out) {
                if (!defs[bi].contains(value)) {
                    new_in.insert(value);
                }
            }
            if (new_out.size() != live_out[bi].size() ||
                new_in.size() != live_in[bi].size()) {
                changed = true;
            } else {
                for (auto *value : new_out) {
                    if (!live_out[bi].contains(value)) {
                        changed = true;
                        break;
                    }
                }
                if (!changed) {
                    for (auto *value : new_in) {
                        if (!live_in[bi].contains(value)) {
                            changed = true;
                            break;
                        }
                    }
                }
            }
            live_out[bi] = std::move(new_out);
            live_in[bi] = std::move(new_in);
        }
    }
    for (uint32_t bi = 0u; bi < blocks.size(); ++bi) {
        llvm::DenseSet<const llvm::Value *> live = live_out[bi];
        uint32_t live_slots = 0u;
        for (auto *value : live) {
            live_slots += value_register_slots(value, dl);
        }
        uint32_t peak = live_slots;
        auto &block = *blocks[bi];
        for (auto it = block.rbegin(); it != block.rend(); ++it) {
            auto &inst = *it;
            if (!inst.getType()->isVoidTy()) {
                if (live.erase(&inst) != 0u) {
                    live_slots -= std::min(
                        live_slots,
                        value_register_slots(&inst, dl));
                }
            }
            for (auto &op : inst.operands()) {
                auto *value = op.get();
                if (llvm::isa<llvm::Constant>(value) ||
                    llvm::isa<llvm::BasicBlock>(value) ||
                    llvm::isa<llvm::MetadataAsValue>(value)) {
                    continue;
                }
                if (!llvm::isa<llvm::Instruction>(value) &&
                    !llvm::isa<llvm::Argument>(value)) {
                    continue;
                }
                if (live.insert(value).second) {
                    live_slots += value_register_slots(value, dl);
                }
            }
            peak = std::max(peak, live_slots);
        }
        block_peak_live[&block] = peak;
        stage.pressure.peak_live_regs_32b =
            std::max(stage.pressure.peak_live_regs_32b, peak);
        auto loop_depth = li.getLoopDepth(&block);
        if (loop_depth != 0u) {
            stage.pressure.peak_loop_live_regs_32b =
                std::max(stage.pressure.peak_loop_live_regs_32b, peak);
        }
        if (auto *loop = li.getLoopFor(&block)) {
            if (loop->getHeader() == &block) {
                uint32_t phi_slots = 0u;
                for (auto &inst : block) {
                    if (llvm::isa<llvm::PHINode>(inst)) {
                        phi_slots += value_register_slots(&inst, dl);
                    }
                }
                stage.pressure.max_loop_carried_phis_32b =
                    std::max(stage.pressure.max_loop_carried_phis_32b,
                             phi_slots);
            }
        }
    }

    // Critical path (acyclic SSA dependency relaxation, read-only).
    // PHINodes break loop-carried back-edges so cyclic dependencies cannot
    // amplify critical_path_cycles by the relaxation iteration count.
    llvm::DenseMap<const llvm::Instruction *, double> chain;
    chain.reserve(fn.getInstructionCount() * 2u + 1u);
    for (auto &block : fn) {
        for (auto &inst : block) {
            chain[&inst] = llvm::isa<llvm::PHINode>(&inst) ?
                              0.0 :
                              inst_static_cost.lookup(&inst);
        }
    }
    for (auto pass = 0u; pass < 32u; ++pass) {
        bool progress = false;
        for (auto &block : fn) {
            for (auto &inst : block) {
                if (llvm::isa<llvm::PHINode>(&inst)) { continue; }
                double best_operand = 0.0;
                for (auto &op : inst.operands()) {
                    if (auto *op_inst =
                            llvm::dyn_cast<llvm::Instruction>(op.get())) {
                        if (llvm::isa<llvm::PHINode>(op_inst)) { continue; }
                        best_operand = std::max(
                            best_operand, chain.lookup(op_inst));
                    }
                }
                auto candidate = inst_static_cost.lookup(&inst) +
                                 best_operand;
                auto &current = chain[&inst];
                if (candidate > current + 1.0e-9) {
                    current = candidate;
                    progress = true;
                }
            }
        }
        if (!progress) { break; }
    }
    for (auto &entry : chain) {
        stage.alu.critical_path_cycles =
            std::max(stage.alu.critical_path_cycles, entry.second);
    }

    // Hot loop summaries.
    for (auto *loop : li.getLoopsInPreorder()) {
        lc::cost::LoopCostSummary summary;
        summary.loop_id = next_loop_id++;
        summary.depth = loop->getLoopDepth();
        auto trip_count = se.getSmallConstantTripCount(loop);
        summary.static_trip_count = trip_count;
        summary.assumed_weight = trip_count != 0u ?
                                     lc::cost::clamp_trip_count(trip_count) :
                                     8.0;
        double body_cycles = 0.0;
        uint32_t loop_peak = 0u;
        for (auto *block : loop->getBlocks()) {
            loop_peak = std::max(loop_peak,
                                 block_peak_live.lookup(block));
            for (auto &inst : *block) {
                body_cycles += inst_static_cost.lookup(&inst);
            }
        }
        summary.body_alu_cycles = body_cycles;
        summary.peak_live_regs_32b = loop_peak;
        summary.invariant_op_count = loop_invariant_count.lookup(loop);
        stage.hot_loops.emplace_back(summary);
    }
    static_cast<void>(profile);
}

}// namespace

lc::cost::StageCostReport analyze_cuda_llvm_module_cost(
    llvm::Module &module,
    const CUDACodegenLLVMConfig &config,
    luisa::string_view stage_name) noexcept {
    auto profile = lc::cost::profile_from_cuda_arch(config.cuda_arch);
    auto weights = lc::cost::cost_table_for_profile(profile);
    lc::cost::StageCostReport stage;
    stage.stage = luisa::string{stage_name};

    llvm::SmallPtrSet<const llvm::Function *, 32> reachable;
    collect_reachable_functions(module, reachable);

    llvm::LoopAnalysisManager lam;
    llvm::FunctionAnalysisManager fam;
    llvm::CGSCCAnalysisManager cgam;
    llvm::ModuleAnalysisManager mam;
    llvm::PassBuilder pass_builder;
    pass_builder.registerModuleAnalyses(mam);
    pass_builder.registerCGSCCAnalyses(cgam);
    pass_builder.registerFunctionAnalyses(fam);
    pass_builder.registerLoopAnalyses(lam);
    pass_builder.crossRegisterProxies(lam, fam, cgam, mam);

    uint32_t next_loop_id = 1u;
    for (auto &fn : module) {
        if (!reachable.contains(&fn)) { continue; }
        fam.clear();
        analyze_function(fn, config, weights, profile, next_loop_id,
                         stage, fam);
    }

    if (stage.hot_loops.size() > 32u) {
        std::sort(stage.hot_loops.begin(), stage.hot_loops.end(),
                  [](const lc::cost::LoopCostSummary &a,
                     const lc::cost::LoopCostSummary &b) noexcept {
                      return a.body_alu_cycles * a.assumed_weight >
                             b.body_alu_cycles * b.assumed_weight;
                  });
        stage.hot_loops.resize(32u);
    }
    lc::cost::finalize_stage_cost_model(stage, weights);
    return stage;
}

}// namespace luisa::compute::cuda
