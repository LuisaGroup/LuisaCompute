// dxil_pipeline.cpp - low-level DXIL pass pipeline, diagnostics plumbing and
// one-time DXC/LLVM runtime initialization for luisa::dxil.
//
// Every pass-ordering decision below mirrors the vendored DXC revision of
// lib/Transforms/IPO/PassManagerBuilder.cpp (addHLSLPasses L295-L332,
// populateModulePassManager L340-L759) and lib/HLSL/DxilAggressiveOptimize.cpp,
// as summarised by plans/03_low_level_pipeline_and_passes.md sections 3.1-3.5.
//
// Hard-failure contract: all entry points are noexcept. DXC and LLVM 3.7 report
// unrecoverable failures by raising hlsl::Exception (or std::exception), which is
// converted into luisa::dxil::Diagnostics at this boundary; nothing escapes.

#include <atomic>
#include <cstdio>
#include <mutex>

#include <luisa/core/logging.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>// also provides luisa::string_view
#include <luisa/core/stl/vector.h>

#include "dxil_internal.h"

// DXC support layer must precede the DXIL/LLVM headers (see upstream
// tools/clang/tools/dxcompiler/dxcdisassembler.cpp include order).
#include "dxc/Support/Global.h"
#include "dxc/Support/WinIncludes.h"

#include "dxc/DXIL/DxilModule.h"
#include "dxc/DXIL/DxilOperations.h"
#include "dxc/DXIL/DxilShaderModel.h"
#include "dxc/HLSL/ComputeViewIdState.h"
#include "dxc/HLSL/DxilAggressiveOptimize.h"
#include "dxc/HLSL/DxilGenerationPass.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/Triple.h"
#include "llvm/Analysis/InstructionSimplify.h"
#include "llvm/Analysis/Passes.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/DiagnosticPrinter.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/InitializePasses.h"
#include "llvm/PassRegistry.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/IPO.h"
#include "llvm/Transforms/Scalar.h"

namespace luisa::dxil {

namespace {

// DxcInitThreadMalloc() must run exactly once per process before any
// AbstractMemoryStream / DXC helper allocates through the thread allocator.
std::once_flag g_runtime_init_once;
// Whether DxcInitThreadMalloc() succeeded; read by ScopedThreadMalloc so that it
// never touches the TLS slot of a half-initialized runtime.
std::atomic_bool g_thread_malloc_ready{false};

[[nodiscard]] luisa::string_view view_of(const char *text) noexcept {
    return text == nullptr ? luisa::string_view{} : luisa::string_view{text};
}

// DXIL forbids `insertvalue` and non-builtin-struct `extractvalue` in final
// bitcode, so no `extractvalue` may survive on an SSA aggregate that is not a
// builtin DXIL struct. At O0 no simplifier runs at all; at O1-O3 `InstCombine`
// folds most chains, but it never pushes `ExtractValueInst` through a
// `SelectInst` (which is exactly what `dxil_codegen` emits for a dynamic
// `EXTRACT` of an aggregate constant: a chain of selects), and a dynamic index
// into a 64-element constant array produces 63 chained selects, i.e. more
// pushes than a small fixed budget covers. Therefore this runs at every opt
// level, folding `extractvalue`/`insertvalue` and pushing `extractvalue`
// through aggregate `select`/`phi` without touching arithmetic or control flow.
void legalize_ssa_aggregates(llvm::Module &module) {
    const llvm::DataLayout &dl = module.getDataLayout();
    struct Projection {
        llvm::WeakVH aggregate;
        luisa::vector<unsigned> indices;
        llvm::WeakTrackingVH value;
    };
    llvm::DenseMap<llvm::Value *, luisa::vector<Projection>> projections;
    // Each iteration pushes an `extractvalue` at most one aggregate level down,
    // so the bound must exceed the deepest select/phi chain we may generate.
    for (unsigned iteration = 0u; iteration < 1024u; ++iteration) {
        bool changed = false;
        for (llvm::Function &fn : module) {
            if (fn.isDeclaration()) { continue; }
            for (llvm::BasicBlock &bb : fn) {
                for (auto it = bb.begin(), end = bb.end(); it != end;) {
                    llvm::Instruction *inst = &*(it++);
                    auto *ev = llvm::dyn_cast<llvm::ExtractValueInst>(inst);
                    if (ev == nullptr) { continue; }
                    llvm::Value *agg = ev->getAggregateOperand();
                    if (llvm::Value *folded = llvm::SimplifyExtractValueInst(
                            agg, ev->getIndices(), dl)) {
                        ev->replaceAllUsesWith(folded);
                        ev->eraseFromParent();
                        changed = true;
                        continue;
                    }
                    auto indices = ev->getIndices();
                    auto memo = projections.find(agg);
                    llvm::Value *cached = nullptr;
                    if (memo != projections.end()) {
                        for (auto &entry : memo->second) {
                            if (entry.aggregate == agg && entry.value &&
                                llvm::ArrayRef<unsigned>{entry.indices.data(), entry.indices.size()} == indices) {
                                cached = entry.value;
                                break;
                            }
                        }
                    }
                    if (cached) {
                        ev->replaceAllUsesWith(cached);
                        ev->eraseFromParent();
                        changed = true;
                        continue;
                    }
                    if (auto *sel = llvm::dyn_cast<llvm::SelectInst>(agg)) {
                        auto *t_ev = llvm::ExtractValueInst::Create(
                            sel->getTrueValue(), indices, "", sel);
                        auto *f_ev = llvm::ExtractValueInst::Create(
                            sel->getFalseValue(), indices, "", sel);
                        auto *new_sel = llvm::SelectInst::Create(
                            sel->getCondition(), t_ev, f_ev, "", sel);
                        projections[agg].push_back({agg, {indices.begin(), indices.end()}, new_sel});
                        ev->replaceAllUsesWith(new_sel);
                        ev->eraseFromParent();
                        changed = true;
                        continue;
                    }
                    if (auto *phi = llvm::dyn_cast<llvm::PHINode>(agg)) {
                        auto *new_phi = llvm::PHINode::Create(
                            ev->getType(), phi->getNumIncomingValues(), "", phi);
                        // Reuse the same projection when another PHI in a
                        // loop feeds back into this aggregate's component.
                        projections[agg].push_back({agg, {indices.begin(), indices.end()}, new_phi});
                        for (unsigned i = 0u, n = phi->getNumIncomingValues(); i < n; ++i) {
                            auto *pred = phi->getIncomingBlock(i);
                            auto *val = phi->getIncomingValue(i);
                            llvm::Value *inc = (val == phi) ?
                                static_cast<llvm::Value *>(new_phi) :
                                static_cast<llvm::Value *>(llvm::ExtractValueInst::Create(
                                    val, ev->getIndices(), "", pred->getTerminator()));
                            new_phi->addIncoming(inc, pred);
                        }
                        ev->replaceAllUsesWith(new_phi);
                        ev->eraseFromParent();
                        changed = true;
                        continue;
                    }
                }
            }
            // Sweep now-dead aggregate SSA producers in reverse order so chains
            // of `insertvalue` collapse within the same iteration.
            for (llvm::BasicBlock &bb : fn) {
                for (auto it = bb.end(); it != bb.begin();) {
                    llvm::Instruction *inst = &*(--it);
                    if (!inst->use_empty()) { continue; }
                    if (llvm::isa<llvm::InsertValueInst>(inst) ||
                        llvm::isa<llvm::ExtractValueInst>(inst) ||
                        ((llvm::isa<llvm::SelectInst>(inst) ||
                          llvm::isa<llvm::PHINode>(inst)) &&
                         inst->getType()->isAggregateType())) {
                        it = inst->eraseFromParent();
                        changed = true;
                    }
                }
            }
        }
        if (!changed) { break; }
    }
}

// Allocation-free HRESULT formatting so that error reporting inside a handler
// never needs a second allocation.
void append_hr_diag(Diagnostics &diags, DiagnosticSeverity severity,
                    const char *prefix, long hr) noexcept {
    char buffer[256];
    auto written = std::snprintf(buffer, sizeof(buffer), "%s (HRESULT=0x%08lX)",
                                prefix == nullptr ? "DXIL failure" : prefix,
                                static_cast<unsigned long>(hr));
    if (written < 0) {
        detail::append_diag(diags, severity, view_of(prefix));
        return;
    }
    auto length = static_cast<size_t>(written) < sizeof(buffer)
                      ? static_cast<size_t>(written)
                      : sizeof(buffer) - 1u;
    detail::append_diag(diags, severity, luisa::string_view{buffer, length});
}

// Translates an LLVM/DXIL DiagnosticInfo into our DiagnosticMessage list.
void dxil_llvm_diagnostic_handler(const llvm::DiagnosticInfo *info,
                                  void *context) noexcept {
    if (info == nullptr || context == nullptr) { return; }
    auto &diags = *static_cast<Diagnostics *>(context);
    auto severity = DiagnosticSeverity::Error;
    switch (info->getSeverity()) {
        case llvm::DS_Error: severity = DiagnosticSeverity::Error; break;
        case llvm::DS_Warning: severity = DiagnosticSeverity::Warning; break;
        case llvm::DS_Remark:
        case llvm::DS_Note:
        default: severity = DiagnosticSeverity::Info; break;
    }
    try {
        std::string text;
        {
            llvm::raw_string_ostream stream{text};
            llvm::DiagnosticPrinterRawOStream printer{stream};
            info->print(printer);
            stream.flush();
        }
        if (!text.empty()) {
            detail::append_diag(diags, severity,
                                luisa::string_view{text.data(), text.size()});
        }
    } catch (...) {
        // Diagnostics must never propagate out of an LLVM callback.
        detail::append_diag(diags, severity, "LLVM diagnostic (message unavailable)");
    }
}

// Installs dxil_llvm_diagnostic_handler on a context and restores the previous
// handler (plus its context) on destruction.
class ScopedLlvmDiagnosticHandler {

private:
    llvm::LLVMContext &_context;
    llvm::LLVMContext::DiagnosticHandlerTy _previous_handler{nullptr};
    void *_previous_context{nullptr};

public:
    ScopedLlvmDiagnosticHandler(llvm::LLVMContext &context, Diagnostics &diags) noexcept
        : _context{context},
          _previous_handler{context.getDiagnosticHandler()},
          _previous_context{context.getDiagnosticContext()} {
        _context.setDiagnosticHandler(&dxil_llvm_diagnostic_handler, &diags);
    }

    ~ScopedLlvmDiagnosticHandler() noexcept {
        _context.setDiagnosticHandler(_previous_handler, _previous_context);
    }

    ScopedLlvmDiagnosticHandler(const ScopedLlvmDiagnosticHandler &) = delete;
    ScopedLlvmDiagnosticHandler &operator=(const ScopedLlvmDiagnosticHandler &) = delete;
};

// One-time registration of every LLVM 3.7 and lib/HLSL pass used by the
// pipeline. LLVM 3.7 pass constructors call initialize<Name>Pass() themselves,
// so this is idempotent, but registering eagerly keeps the very first pipeline
// run deterministic and avoids lazy registration races on worker threads.
void initialize_pass_registry() noexcept {
    llvm::PassRegistry &registry = *llvm::PassRegistry::getPassRegistry();
    // Core LLVM pass groups.
    // NOTE: llvm::initializeCore() lives in lib/IR/Core.cpp, which is not part of
    // the vendored translation-unit list (sources.cmake) and therefore has no
    // definition in this library. The five registrations it performs are inlined
    // here instead so that behaviour matches upstream PassRegistry setup without
    // introducing an undefined symbol.
    llvm::initializeDominatorTreeWrapperPassPass(registry);
    llvm::initializePrintModulePassWrapperPass(registry);
    llvm::initializePrintFunctionPassWrapperPass(registry);
    llvm::initializePrintBasicBlockPassPass(registry);
    llvm::initializeVerifierLegacyPassPass(registry);
    llvm::initializeScalarOpts(registry);
    llvm::initializeIPO(registry);
    llvm::initializeAnalysis(registry);
    llvm::initializeIPA(registry);
    llvm::initializeTransformUtils(registry);
    llvm::initializeInstCombine(registry);
    // lib/HLSL (DXIL) passes kept by this extension.
    llvm::initializeDxilPrecisePropagatePassPass(registry);
    llvm::initializeSimplifyInstPass(registry);
    llvm::initializeDxilConvergentClearPass(registry);
    llvm::initializeDxilSimpleGVNEliminateRegionPass(registry);
    llvm::initializeDxilSimpleGVNHoistPass(registry);
    llvm::initializeDxilMutateResourceToHandlePass(registry);
    llvm::initializeDxilCleanupDynamicResourceHandlePass(registry);
    llvm::initializeDxilLowerCreateHandleForLibPass(registry);
    llvm::initializeDxilTranslateRawBufferPass(registry);
    llvm::initializeDxilLegalizeSampleOffsetPassPass(registry);
    llvm::initializeDxilNoOptLegalizePass(registry);
    llvm::initializeDxilNoOptSimplifyInstructionsPass(registry);
    llvm::initializeDxilFinalizeModulePass(registry);
    llvm::initializeComputeViewIdStatePass(registry);
    llvm::initializeDxilDeadFunctionEliminationPass(registry);
    llvm::initializeDxilDeleteRedundantDebugValuesPass(registry);
    llvm::initializeNoPausePassesPass(registry);
    llvm::initializeDxilValidateWaveSensitivityPass(registry);
    llvm::initializeDxilEmitMetadataPass(registry);
    llvm::initializeDxilAggressiveOptimizePass(registry);
    llvm::initializeDxilLoopDeletionPass(registry);
    llvm::initializeDxilExpandTrigIntrinsicsPass(registry);
    llvm::initializeDxilEliminateOutputDynamicIndexingPass(registry);
    llvm::initializeDxilFinalizePreservesPass(registry);
    llvm::initializeDxilPreserveToSelectPass(registry);
    llvm::initializeMultiDimArrayToOneDimArrayPass(registry);
    llvm::initializeDxilEraseDeadRegionPass(registry);
    llvm::initializeDxilRemoveDeadBlocksPass(registry);
    llvm::initializeDxilEliminateVectorPass(registry);
    llvm::initializeDxilFixConstArrayInitializerPass(registry);
    llvm::initializeDxilLoopUnrollPass(registry);
    llvm::initializeDxilConditionalMem2RegPass(registry);
    llvm::initializeDynamicIndexingVectorToArrayPass(registry);
    llvm::initializeHoistConstantArrayPass(registry);
    llvm::initializeScalarizerPass(registry);
    llvm::initializeLoopRotatePass(registry);
    llvm::initializeLoopUnrollPass(registry);
    llvm::initializeBarrierNoopPass(registry);
    llvm::initializeCFGSimplifyPassPass(registry);
    llvm::initializeSROAPass(registry);
    llvm::initializeGVNPass(registry);
    llvm::initializeSCCPPass(registry);
    llvm::initializeIPSCCPPass(registry);
}

}// namespace

// ---------------------------------------------------------------------------
// Diagnostics
// ---------------------------------------------------------------------------

bool Diagnostics::has_errors() const noexcept {
    for (auto &message : messages) {
        if (message.severity == DiagnosticSeverity::Error) { return true; }
    }
    return false;
}

luisa::string Diagnostics::format_all() const noexcept {
    try {
        luisa::string result;
        for (auto &message : messages) {
            const char *prefix = "note";
            switch (message.severity) {
                case DiagnosticSeverity::Error: prefix = "error"; break;
                case DiagnosticSeverity::Warning: prefix = "warning"; break;
                case DiagnosticSeverity::Info:
                default: prefix = "info"; break;
            }
            result.append(prefix);
            result.append(": ");
            result.append(message.message.data(), message.message.size());
            result.append("\n");
        }
        return result;
    } catch (...) {
        return {};
    }
}

namespace detail {

void append_diag(Diagnostics &diags, DiagnosticSeverity severity,
                 luisa::string_view msg) noexcept {
    try {
        diags.messages.emplace_back(
            DiagnosticMessage{severity, luisa::string{msg.data(), msg.size()}});
    } catch (...) {
        // Recording a diagnostic must never fault the caller.
    }
    try {
        if (severity == DiagnosticSeverity::Error) {
            LUISA_WARNING("dxil: {}", msg);
        } else {
            LUISA_VERBOSE("dxil: {}", msg);
        }
    } catch (...) {
    }
}

// ---------------------------------------------------------------------------
// Thread allocator and one-time runtime initialization
// ---------------------------------------------------------------------------

void ensure_dxil_runtime_initialized() noexcept {
    std::call_once(g_runtime_init_once, []() noexcept {
        // Step 1: default IMalloc used by hlsl::CreateMemoryStream and by every
        // DXC helper that allocates through DxcGetThreadMallocNoRef().
        HRESULT hr = ::DxcInitThreadMalloc();
        if (FAILED(hr)) {
            LUISA_WARNING("dxil: DxcInitThreadMalloc() failed with HRESULT 0x{:08X}.",
                          static_cast<unsigned>(hr));
            return;
        }
        g_thread_malloc_ready.store(true, std::memory_order_release);
        // Step 2: global LLVM 3.7 pass registry (ManagedStatic backed).
        try {
            initialize_pass_registry();
        } catch (const hlsl::Exception &e) {
            LUISA_WARNING("dxil: pass registry initialization failed (HRESULT 0x{:08X}): {}",
                          static_cast<unsigned>(e.hr), view_of(e.what()));
        } catch (const std::exception &e) {
            LUISA_WARNING("dxil: pass registry initialization failed: {}", view_of(e.what()));
        } catch (...) {
            LUISA_WARNING("dxil: pass registry initialization failed with an unknown native exception.");
        }
    });
}

ScopedThreadMalloc::ScopedThreadMalloc() noexcept {
    ensure_dxil_runtime_initialized();
    if (!g_thread_malloc_ready.load(std::memory_order_acquire)) { return; }
    auto *current = ::DxcGetThreadMallocNoRef();
    if (current != nullptr) {
        // Somebody (another build() invocation or a caller-provided scope) already
        // installed an allocator for this thread; leave it untouched.
        _prev_malloc = current;
        return;
    }
    // DxcSetThreadMallocToDefault() AddRef()s the process-wide default allocator
    // and stores it in the thread-local slot; the destructor balances it through
    // DxcClearThreadMalloc(). _prev_malloc stays null to mark "installed here".
    ::DxcSetThreadMallocToDefault();
}

ScopedThreadMalloc::~ScopedThreadMalloc() noexcept {
    if (!g_thread_malloc_ready.load(std::memory_order_acquire)) { return; }
    if (_prev_malloc == nullptr) { ::DxcClearThreadMalloc(); }
}

// ---------------------------------------------------------------------------
// Low-level pipeline
// ---------------------------------------------------------------------------

bool run_dxil_low_level_pipeline(llvm::Module &module, const BuildOptions &options,
                                 Diagnostics &diags) noexcept {
    ensure_dxil_runtime_initialized();
    try {
        if (!module.HasDxilModule()) {
            append_diag(diags, DiagnosticSeverity::Error,
                        "DXIL pipeline requires a module carrying DxilModule metadata "
                        "(run DxilGenerationPass first).");
            return false;
        }
        hlsl::DxilModule &dxil_module = module.GetOrCreateDxilModule();
        auto opt_level = options.skip_optimization
                             ? 0u
                             : static_cast<unsigned>(options.opt_level);
        // Mirrors DxilGenerationPass / DxilModule bookkeeping: O0 modules carry the
        // "disable optimization" shader flag, which the validator cross-checks.
        dxil_module.SetDisableOptimization(opt_level == 0u);

        LUISA_VERBOSE("dxil: running low-level pipeline (opt_level={}, mem2reg_pre_canon={}).",
                      opt_level, options.run_mem2reg_before_canon);

        // Capture LLVM/DXIL diagnostics (verifier complaints, emitted warnings,
        // poisoned values) while the legacy pass managers run.
        ScopedLlvmDiagnosticHandler diagnostic_handler{module.getContext(), diags};

        // The DXIL target has no library functions: disable all of them so that
        // passes such as InstCombine/SimplifyLibCalls never introduce libcalls.
        llvm::TargetLibraryInfoImpl tli_impl{llvm::Triple{module.getTargetTriple()}};
        tli_impl.disableAllFunctions();

        // ------------------------------------------------------------------
        // Optional pre-canonicalization helper (plan 3.1, trailing note).
        // Mirrors the head of PassManagerBuilder::addHLSLPasses so that callers
        // may freely emit alloca-based mutable locals and let SROA/mem2reg
        // promote them, exactly like OpVariable(Function) users of SpvBuilder.
        // ------------------------------------------------------------------
        if (options.run_mem2reg_before_canon) {
            llvm::legacy::PassManager pm;
            pm.add(llvm::createDynamicIndexingVectorToArrayPass(/*ReplaceAllVector=*/false));
            // Rotate loops before mem2reg; promotion otherwise loses dbg.value flow.
            pm.add(llvm::createLoopRotatePass());
            pm.add(llvm::createDxilConditionalMem2RegPass(opt_level == 0u));
            pm.run(module);
            if (diags.has_errors()) { return false; }
        }

        // Fold SSA aggregate select/phi chains before Phase A at *every* opt
        // level so that Scalarizer and DxilEliminateVector can see through
        // aggregate selects/PHIs (e.g. float4x4) and eliminate vector values.
        legalize_ssa_aggregates(module);
        if (diags.has_errors()) { return false; }

        // ------------------------------------------------------------------
        // Phase A: immediate post-generation canonicalization (all opt levels).
        // PassManagerBuilder::addHLSLPasses L295-L332.
        // ------------------------------------------------------------------
        {
            llvm::legacy::PassManager pm;
            // NOTE: plans/03 lists a "createDXILTargetTransformInfoWrapperPass"
            // here, but that factory does not exist in this DXC revision: DxilTTIImpl
            // (vendor/lib/HLSL/DxilTargetTransformInfo.h) is never wrapped into a
            // TargetTransformInfoWrapperPass by upstream PassManagerBuilder either,
            // so the DXIL TTI cost model is not registered. Adding a plain
            // TargetLibraryInfoWrapperPass keeps the library-function queries
            // well-defined for the LLVM passes below without inventing a cost model.
            pm.add(new llvm::TargetLibraryInfoWrapperPass(tli_impl));
            pm.add(llvm::createDxilPrecisePropagatePass());
            if (opt_level > 0u) { pm.add(llvm::createSimplifyInstPass()); }
            // AllowFolding tracks !NoOpt in upstream (createScalarizerPass(!NoOpt)).
            pm.add(llvm::createScalarizerPass(opt_level > 0u));
            pm.add(llvm::createDxilEliminateVectorPass());
            // (1024, OnlyWarnOnUnrollFail, StructurizeLoopExits, UnrollCountIsHint):
            // upstream defaults the two middle flags to false/false here.
            pm.add(llvm::createDxilLoopUnrollPass(1024u,
                                                 /*OnlyWarnOnFail=*/false,
                                                 options.structurize_loop_exits,
                                                 /*UnrollCountIsHint=*/false));
            if (opt_level > 2u && options.enable_generic_loop_unroll) {
                // Early aggressive unrolling for O3, identical to upstream. The
                // generic pass is policy-gated (megakernels disable it) while the
                // DXIL-aware `DxilLoopUnroll` above always runs.
                pm.add(llvm::createLoopUnrollPass(-1, -1, -1, -1,
                                                 options.structurize_loop_exits));
            }
            if (opt_level > 0u) { pm.add(llvm::createSimplifyInstPass()); }
            if (opt_level > 0u) { pm.add(llvm::createCFGSimplificationPass()); }
            // Upstream runs DCE unconditionally at this point (L328).
            pm.add(llvm::createDeadCodeEliminationPass());
            if (opt_level > 0u) { pm.add(llvm::createDxilFixConstArrayInitializerPass()); }
            pm.run(module);
            if (diags.has_errors()) { return false; }
        }

        if (opt_level == 0u) {
            // --------------------------------------------------------------
            // Phase B-0: O0 tail. PassManagerBuilder L375-L392.
            // --------------------------------------------------------------
            llvm::legacy::PassManager pm;
            // Only alwaysinline callees (helpers emitted by the builder) are inlined.
            pm.add(llvm::createAlwaysInlinerPass());
            // Resets the implicit CGSCC pass manager created by the inliner.
            pm.add(llvm::createBarrierNoopPass());
            pm.add(llvm::createDxilConvergentClearPass());
            pm.add(llvm::createDxilSimpleGVNEliminateRegionPass());
            pm.add(llvm::createDeadCodeEliminationPass());
            pm.add(llvm::createDxilRemoveDeadBlocksPass());
            pm.add(llvm::createDxilEraseDeadRegionPass());
            pm.add(llvm::createDxilNoOptSimplifyInstructionsPass());
            pm.add(llvm::createGlobalOptimizerPass());
            pm.add(llvm::createMultiDimArrayToOneDimArrayPass());
            pm.add(llvm::createDeadCodeEliminationPass());
            pm.add(llvm::createGlobalDCEPass());
            pm.add(llvm::createDxilMutateResourceToHandlePass());
            pm.add(llvm::createDxilCleanupDynamicResourceHandlePass());
            pm.add(llvm::createDxilLowerCreateHandleForLibPass());
            pm.add(llvm::createDxilTranslateRawBuffer());
            pm.add(llvm::createDxilLegalizeSampleOffsetPass());
            pm.add(llvm::createDxilNoOptLegalizePass());
            pm.add(llvm::createDxilFinalizePreservesPass());
            pm.run(module);
            if (diags.has_errors()) { return false; }
        } else {
            // --------------------------------------------------------------
            // Phase B-Opt: generic LLVM + DXIL-aware optimization.
            // PassManagerBuilder::populateModulePassManager L420-L729.
            // --------------------------------------------------------------
            llvm::legacy::PassManager pm;
            // Stage 0: TargetLibraryInfo + initial alias analyses
            // (addInitialAliasAnalysisPasses, L173-L183).
            pm.add(new llvm::TargetLibraryInfoWrapperPass(tli_impl));
            pm.add(llvm::createTypeBasedAliasAnalysisPass());
            pm.add(llvm::createScopedNoAliasAAPass());
            pm.add(llvm::createBasicAliasAnalysisPass());
            // Stage 1: interprocedural (L426-L437).
            pm.add(llvm::createIPSCCPPass());
            pm.add(llvm::createGlobalOptimizerPass());
            pm.add(llvm::createDeadArgEliminationPass());
            pm.add(llvm::createInstructionCombiningPass(options.no_sink));
            pm.add(llvm::createCFGSimplificationPass());
            // Stage 2: call-graph SCC (L439-L447). ArgumentPromotion is not
            // scheduled here, matching DXC.
            pm.add(llvm::createPruneEHPass());
            pm.add(llvm::createFunctionInliningPass(opt_level, /*SizeOptLevel=*/0u));
            pm.add(llvm::createFunctionAttrsPass());
            // Stage 3: scalar and CFG (L454-L475). EarlyCSE/JumpThreading/
            // TailCallElim are intentionally absent (DXC rationale in comments).
            pm.add(llvm::createSROAPass(/*RequiresDomTree=*/false));
            pm.add(llvm::createCorrelatedValuePropagationPass());
            pm.add(llvm::createCFGSimplificationPass());
            pm.add(llvm::createInstructionCombiningPass(options.no_sink));
            pm.add(llvm::createCFGSimplificationPass());
            pm.add(llvm::createReassociatePass(options.enable_aggressive_reassociation));
            // Stage 4: loops (L475-L492). LICM/LoopUnswitch/LoopIdiom stay out:
            // register pressure, barrier safety and no memcpy/memset insertion.
            pm.add(llvm::createLoopRotatePass());
            pm.add(llvm::createInstructionCombiningPass(options.no_sink));
            pm.add(llvm::createIndVarSimplifyPass());
            pm.add(llvm::createLoopDeletionPass());
            // The generic unroller is policy-gated; `DxilLoopUnroll` in Phase A
            // already ran unconditionally and owns explicit unroll hints.
            if (options.enable_generic_loop_unroll) { pm.add(llvm::createSimpleLoopUnrollPass()); }
            // Stage 5: O2+ redundancy elimination and resource passes (L494-L523).
            if (opt_level > 1u) {
                pm.add(llvm::createMergedLoadStoreMotionPass());
                pm.add(llvm::createGVNPass(options.disable_gvn_load_pre));
                // Respect DxilModule's ResMayAlias flag (mirrors PassManagerBuilder L501).
                if (!dxil_module.GetResMayAlias()) {
                    pm.add(llvm::createDxilSimpleGVNHoistPass());
                    pm.add(llvm::createGVNHoistPass());
                }
                pm.add(llvm::createInferAlignmentPass());
                pm.add(llvm::createInferAddressSpacesPass());
                pm.add(llvm::createLowerConstantIntrinsicsPass());
            }
            // A second reassociation round: GVN exposes new factoring chances (L518).
            if (options.enable_aggressive_reassociation) {
                pm.add(llvm::createReassociatePass(/*HLSLEnableAggressiveReassociation=*/true));
                pm.add(llvm::createGVNPass(options.disable_gvn_load_pre));
            }
            pm.add(llvm::createDxilSimpleGVNEliminateRegionPass());
            pm.add(llvm::createCalledValuePropagationPass());
            // Stage 6: scalar cleanup (L532-L545). MemCpyOpt is never scheduled.
            pm.add(llvm::createSCCPPass());
            pm.add(llvm::createBitTrackingDCEPass());
            pm.add(llvm::createInstructionCombiningPass(options.no_sink));
            pm.add(llvm::createCorrelatedValuePropagationPass());
            pm.add(llvm::createDeadStoreEliminationPass(/*ScanLimit=*/0u));
            // Stage 7: late canonicalization (L577-L582). Vectorizers are compiled
            // out of this build (HLSL_VECTORIZATION_ENABLED == 0).
            pm.add(llvm::createHoistConstantArrayPass());
            pm.add(llvm::createAggressiveDCEPass());
            pm.add(llvm::createCFGSimplificationPass());
            pm.add(llvm::createInstructionCombiningPass(options.no_sink));
            // Stage 8: O3 interprocedural passes (L586-L591).
            if (opt_level > 2u) {
                pm.add(llvm::createFunctionSpecializationPass());
                pm.add(llvm::createAttributorPass());
            }
            // Stage 9: late loops and globals (L597-L707).
            pm.add(llvm::createBarrierNoopPass());
            pm.add(llvm::createFloat2IntPass());
            pm.add(llvm::createLoopRotatePass());
            pm.add(llvm::createInstructionCombiningPass(options.no_sink));
            pm.add(llvm::createCFGSimplificationPass());
            pm.add(llvm::createDxilLoopDeletionPass(options.no_sink));
            // Stage 9's generic unroller is policy-gated like Stage 4's.
            if (options.enable_generic_loop_unroll) {
                pm.add(llvm::createLoopUnrollPass(-1, -1, -1, -1,
                                                 options.structurize_loop_exits));
            }
            pm.add(llvm::createInstructionCombiningPass(options.no_sink));
            pm.add(llvm::createAlignmentFromAssumptionsPass());
            pm.add(llvm::createStripDeadPrototypesPass());
            if (opt_level > 1u) {
                pm.add(llvm::createEliminateAvailableExternallyPass());
                pm.add(llvm::createGlobalDCEPass());
                pm.add(llvm::createConstantMergePass());
            }
            // Stage 10: O3 fixed-point optimization (L712-L729).
            if (opt_level > 2u) {
                hlsl::DxilAggressiveOptimizeOpts aggressive_opts;
                aggressive_opts.MaxIterations = options.aggressive_opt_max_iterations;
                aggressive_opts.PrintEach = false;
                aggressive_opts.ValidateEach = false;
                aggressive_opts.EnableAggressiveReassociation =
                    options.enable_aggressive_reassociation;
                aggressive_opts.NoSink = options.no_sink;
                pm.add(llvm::createDxilAggressiveOptimizePass(aggressive_opts));
            }
            pm.run(module);
            if (diags.has_errors()) { return false; }
        }

        if (opt_level > 0u) {
            // --------------------------------------------------------------
            // Phase C: resource, binding and handle legalization tail.
            // PassManagerBuilder L732-L749 (eleven passes, exact order).
            // --------------------------------------------------------------
            // InstCombine never folds `extractvalue` through `select`, so fold
            // any residual SSA aggregate chain before handle legalization and
            // DXIL finalization (the validator rejects `extractvalue` on
            // non-dxil-struct aggregates).
            legalize_ssa_aggregates(module);
            if (diags.has_errors()) { return false; }
            llvm::legacy::PassManager pm;
            // Any aggregate select/phi folded above may expose vector values
            // created during Phase B-Opt; scalarize them before finalization.
            pm.add(llvm::createScalarizerPass(true));
            pm.add(llvm::createDxilEliminateVectorPass());
            pm.add(llvm::createDxilEraseDeadRegionPass());
            pm.add(llvm::createDxilConvergentClearPass());
            // DCE must precede CreateHandleForLib so dead resources are dropped and
            // cannot be re-added to the DxilModule during lowering.
            pm.add(llvm::createDeadCodeEliminationPass());
            pm.add(llvm::createMultiDimArrayToOneDimArrayPass());
            pm.add(llvm::createDxilRemoveDeadBlocksPass());
            pm.add(llvm::createDeadCodeEliminationPass());
            pm.add(llvm::createGlobalDCEPass());
            pm.add(llvm::createDxilMutateResourceToHandlePass());
            pm.add(llvm::createDxilCleanupDynamicResourceHandlePass());
            pm.add(llvm::createDxilLowerCreateHandleForLibPass());
            pm.add(llvm::createDxilTranslateRawBuffer());
            pm.add(llvm::createDxilLegalizeSampleOffsetPass());
            pm.run(module);
            if (diags.has_errors()) { return false; }
        }

        // ------------------------------------------------------------------
        // Phase D: finalization, ViewID state and metadata emission (all levels).
        // PassManagerBuilder L393-L398 (O0) and L750-L756 (O1+).
        // ------------------------------------------------------------------
        // NVIDIA D3D12/Vulkan shader compilers fail PSO creation (E_OUTOFMEMORY
        // on D3D12, access violation on Vulkan) when a RayQuery handle reads
        // both CandidateObjectRayOrigin and CandidateObjectRayDirection while
        // TraceRayInline receives a compile-time constant 0.0f origin component
        // along an axis whose direction component is not literal 0.0f.
        // Materializing an opaque runtime +0.0f (select(tid == ~0u, 1.0f, 0.0f)
        // in compute shaders, or -0.0f fallback otherwise) preserves exact
        // +0.0f semantics while avoiding the driver's buggy constant-folding
        // path across all three axes (X, Y, Z) at O0-O3.
        {
            hlsl::DxilModule *dm =
                module.HasDxilModule() ? &module.GetDxilModule() : nullptr;
            bool is_cs = dm != nullptr && dm->GetShaderModel() != nullptr &&
                         dm->GetShaderModel()->IsCS();
            for (llvm::Function &fn : module) {
                if (fn.isDeclaration()) { continue; }
                llvm::SmallPtrSet<llvm::Value *, 4> has_obj_origin;
                llvm::SmallPtrSet<llvm::Value *, 4> has_obj_dir;
                llvm::SmallVector<llvm::CallInst *, 4> trace_calls;
                llvm::CallInst *existing_tid = nullptr;
                for (llvm::BasicBlock &bb : fn) {
                    for (llvm::Instruction &inst : bb) {
                        auto *ci = llvm::dyn_cast<llvm::CallInst>(&inst);
                        if (ci == nullptr || ci->getNumArgOperands() < 2u) { continue; }
                        auto *callee = ci->getCalledFunction();
                        if (callee == nullptr || !hlsl::OP::IsDxilOpFunc(callee)) { continue; }
                        auto *op_const = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(0u));
                        if (op_const == nullptr) { continue; }
                        auto op = static_cast<hlsl::OP::OpCode>(op_const->getZExtValue());
                        if (op == hlsl::OP::OpCode::RayQuery_CandidateObjectRayOrigin) {
                            has_obj_origin.insert(ci->getArgOperand(1u));
                        } else if (op == hlsl::OP::OpCode::RayQuery_CandidateObjectRayDirection) {
                            has_obj_dir.insert(ci->getArgOperand(1u));
                        } else if (op == hlsl::OP::OpCode::RayQuery_TraceRayInline &&
                                   ci->getNumArgOperands() >= 12u) {
                            trace_calls.push_back(ci);
                        } else if (op == hlsl::OP::OpCode::ThreadId &&
                                   existing_tid == nullptr &&
                                   &bb == &fn.getEntryBlock()) {
                            existing_tid = ci;
                        }
                    }
                }
                llvm::Value *opaque_zero_f32 = nullptr;
                auto get_opaque_zero = [&](llvm::Type *fp_ty) -> llvm::Value * {
                    if (!is_cs || !fp_ty->isFloatTy()) {
                        return llvm::ConstantFP::getNegativeZero(fp_ty);
                    }
                    if (opaque_zero_f32 != nullptr) { return opaque_zero_f32; }
                    llvm::LLVMContext &ctx = module.getContext();
                    llvm::Type *i32_ty = llvm::Type::getInt32Ty(ctx);
                    llvm::Instruction *insert_pt = nullptr;
                    llvm::Value *tid_val = existing_tid;
                    if (tid_val == nullptr) {
                        llvm::BasicBlock &entry = fn.getEntryBlock();
                        insert_pt = entry.getFirstInsertionPt();
                        llvm::Function *tid_fn =
                            dm->GetOP()->GetOpFunc(hlsl::OP::OpCode::ThreadId, i32_ty);
                        llvm::Value *tid_args[2] = {
                            llvm::ConstantInt::get(
                                i32_ty,
                                static_cast<uint32_t>(hlsl::OP::OpCode::ThreadId)),
                            llvm::ConstantInt::get(i32_ty, 0u)};
                        tid_val = llvm::CallInst::Create(tid_fn, tid_args, "rq_tid", insert_pt);
                    } else {
                        insert_pt = existing_tid->getNextNode();
                    }
                    auto *cmp = new llvm::ICmpInst(
                        insert_pt, llvm::CmpInst::ICMP_EQ, tid_val,
                        llvm::ConstantInt::get(i32_ty, ~0u), "rq_zero_cond");
                    opaque_zero_f32 = llvm::SelectInst::Create(
                        cmp,
                        llvm::ConstantFP::get(fp_ty, 1.0),
                        llvm::ConstantFP::get(fp_ty, 0.0),
                        "rq_zero", insert_pt);
                    return opaque_zero_f32;
                };
                for (llvm::CallInst *ci : trace_calls) {
                    llvm::Value *handle = ci->getArgOperand(1u);
                    if (!has_obj_origin.count(handle) || !has_obj_dir.count(handle)) {
                        continue;
                    }
                    // Replace any compile-time constant 0.0f in origin (args 5..7)
                    // or direction (args 9..11) with an opaque runtime +0.0f.
                    for (unsigned idx : {5u, 6u, 7u, 9u, 10u, 11u}) {
                        auto *fp = llvm::dyn_cast<llvm::ConstantFP>(ci->getArgOperand(idx));
                        if (fp == nullptr || !fp->isZero()) { continue; }
                        ci->setArgOperand(idx, get_opaque_zero(fp->getType()));
                    }
                }
            }
        }
        {
            llvm::legacy::PassManager pm;
            pm.add(llvm::createDxilFinalizeModulePass());
            pm.add(llvm::createComputeViewIdStatePass());
            pm.add(llvm::createDxilDeadFunctionEliminationPass());
            pm.add(llvm::createDxilDeleteRedundantDebugValuesPass());
            pm.add(llvm::createNoPausePassesPass());
            if (opt_level > 0u) {
                pm.add(llvm::createDxilValidateWaveSensitivityPass());
            }
            pm.add(llvm::createDxilEmitMetadataPass());
            pm.run(module);
        }
        // Lowering and the final CFG passes may append blocks after their
        // dominated uses. This is valid LLVM IR, but some DXR drivers fail
        // PSO creation for forward references to ray-query handles. Restore
        // reverse postorder before serialization without touching edges,
        // PHI incoming values, instructions or query lifetimes.
        if (module.getFunction("dx.op.allocateRayQuery")) {
            for (auto &fn : module) {
                if (fn.empty()) { continue; }
                llvm::ReversePostOrderTraversal<llvm::Function *> order{&fn};
                auto *previous = &fn.getEntryBlock();
                for (auto *block : order) {
                    if (block == previous) { continue; }
                    if (previous->getNextNode() != block) { block->moveAfter(previous); }
                    previous = block;
                }
            }
        }
        return !diags.has_errors();
    } catch (const hlsl::Exception &e) {
        append_hr_diag(diags, DiagnosticSeverity::Error,
                       "DXIL low-level pipeline failed", e.hr);
        if (!e.msg.empty()) {
            append_diag(diags, DiagnosticSeverity::Error, view_of(e.msg.c_str()));
        }
        return false;
    } catch (const std::exception &e) {
        append_diag(diags, DiagnosticSeverity::Error,
                    "DXIL low-level pipeline failed: ");
        append_diag(diags, DiagnosticSeverity::Error, view_of(e.what()));
        return false;
    } catch (...) {
        append_diag(diags, DiagnosticSeverity::Error,
                    "DXIL low-level pipeline failed with an unknown native exception.");
        return false;
    }
}

}// namespace detail

}// namespace luisa::dxil