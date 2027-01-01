//
// Created by mike on 9/19/25.
//

#include <llvm/ADT/FloatingPointMode.h>
#include <llvm/IR/Attributes.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/DebugInfo.h>
#include <llvm/IR/PassInstrumentation.h>
#include <llvm/Analysis/TargetTransformInfo.h>
#include <llvm/Analysis/TargetLibraryInfo.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Target/TargetOptions.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Analysis/AliasAnalysis.h>
#include <llvm/ExecutionEngine/ExecutionEngine.h>
#include <llvm/Analysis/CGSCCPassManager.h>
#include <llvm/Analysis/LoopAnalysisManager.h>
#include <llvm/Transforms/IPO/AlwaysInliner.h>
#include <llvm/Transforms/IPO/GlobalDCE.h>
#include <llvm/Transforms/IPO/ModuleInliner.h>
#include <llvm/Transforms/InstCombine/InstCombine.h>
#include <llvm/Transforms/Scalar/InferAddressSpaces.h>
#include <llvm/Transforms/Scalar/SROA.h>
#include <llvm/Transforms/Scalar/SimplifyCFG.h>
#include "../../common/llvm_pass_builder.h"
#include "../../common/llvm_target_options.h"

#include <luisa/xir/passes/resource_origin.h>
#include <luisa/core/clock.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <chrono>

#include "cuda_codegen_llvm_device_bitcode.h"
#include "cuda_codegen_llvm_impl.h"
#include "cuda_cost_model.h"

#ifdef LUISA_COMPUTE_ENABLE_CUDA_OPTIX_IR
#include <llvm/IR/Metadata.h>
#include "../../../ext/llvm_downgrade.h"
#include "cuda_codegen_llvm_optix_ir.h"
#include "cuda_codegen_llvm_optix_ir_legalize.h"
#endif

#undef None

namespace luisa::compute::cuda {

namespace {
[[nodiscard]] bool cuda_llvm_profile_compilation_enabled() noexcept {
    static const auto enabled = [] {
        auto value = std::getenv("LUISA_CUDA_PROFILE_COMPILATION");
        return value != nullptr && luisa::string_view{value} == "1";
    }();
    return enabled;
}

[[nodiscard]] bool cuda_llvm_profile_passes_enabled() noexcept {
    static const auto enabled = [] {
        auto value = std::getenv("LUISA_CUDA_PROFILE_PASSES");
        return value != nullptr && luisa::string_view{value} == "1";
    }();
    return enabled;
}
}// namespace

CUDACodegenLLVMImpl::CUDACodegenLLVMImpl(CUDACodegenLLVMConfig config) noexcept
    : _config{std::move(config)} {
    LUISA_ASSERT(_config.block_size[0] > 0u && _config.block_size[1] > 0u && _config.block_size[2] > 0u,
                 "Block size must be constant and greater than zero for now.");
    Clock clk;
    _initialize();
    LUISA_VERBOSE_WITH_LOCATION("CUDA LLVM codegen initialized in {} ms.", clk.toc());
}

CUDACodegenLLVMImpl::FunctionContext::FunctionContext(llvm::Function *f) noexcept
    : llvm_func{f},
      llvm_alloca_block{llvm::BasicBlock::Create(f->getContext(), "alloca", f)},
      llvm_entry_block{llvm::BasicBlock::Create(f->getContext(), "entry", f)} {
    IB b{llvm_alloca_block};
    b.CreateBr(llvm_entry_block);
}

bool CUDACodegenLLVMImpl::_target_supports_fp32_redux() const noexcept {
    if (_config.output_format != CUDACodegenLLVMConfig::OutputFormat::PTX ||
        _target_machine == nullptr) {
        return false;
    }
    // LLVM's NVPTX instruction selector only accepts the f32 redux intrinsics
    // for the architecture-specific `sm_100a` target feature; generic
    // sm_100/sm_101/sm_120 targets abort with "Cannot select" instead of
    // falling back. Require an explicit target CPU/feature opt-in.
    auto cpu = _target_machine->getTargetCPU();
    auto features = _target_machine->getTargetFeatureString();
    return cpu == llvm::StringRef{"sm_100a"} ||
           (cpu == llvm::StringRef{"sm_100"} && features.contains("+sm_100a"));
}

const llvm::Target *CUDACodegenLLVMImpl::_get_nvptx_target() noexcept {
    // initialize NVPTX target
    static std::once_flag once_flag;
    std::call_once(once_flag, [] {
        LLVMInitializeNVPTXTargetInfo();
        LLVMInitializeNVPTXTarget();
        LLVMInitializeNVPTXTargetMC();
        LLVMInitializeNVPTXAsmPrinter();
    });
    // lookup target
    static auto target = [] {
        std::string error;
#if LLVM_VERSION_MAJOR >= 22
        if (auto target = llvm::TargetRegistry::lookupTarget(llvm::Triple(nvptx_target_triple), error)) {
#else
        if (auto target = llvm::TargetRegistry::lookupTarget(nvptx_target_triple, error)) {
#endif
            return target;
        }
        LUISA_ERROR_WITH_LOCATION("Failed to lookup target '{}': {}", nvptx_target_triple, error);
    }();
    return target;
}

inline void CUDACodegenLLVMImpl::_initialize() noexcept {

    // create target machine
    _target_machine = [this] {
        llvm::TargetOptions options;
        luisa::compute::detail::apply_llvm_fp_target_options(
            options, _config.enable_fast_math ? luisa::compute::detail::LLVMFPOpFusion::Fast :
                                         luisa::compute::detail::LLVMFPOpFusion::Strict);
        if (_config.enable_fast_math) {
#if LLVM_VERSION_MAJOR < 22
            options.UnsafeFPMath = true;
#endif
#if LLVM_VERSION_MAJOR < 22
            options.NoInfsFPMath = true;
            options.NoNaNsFPMath = true;
#endif
#if LLVM_VERSION_MAJOR < 23
            options.NoSignedZerosFPMath = true;
#endif
#if LLVM_VERSION_MAJOR < 22
            options.ApproxFuncFPMath = true;
#endif
        } else {
#if LLVM_VERSION_MAJOR < 22
            options.UnsafeFPMath = false;
#endif
#if LLVM_VERSION_MAJOR < 22
            options.NoInfsFPMath = false;
            options.NoNaNsFPMath = false;
#endif
#if LLVM_VERSION_MAJOR < 23
            options.NoSignedZerosFPMath = false;
#endif
#if LLVM_VERSION_MAJOR < 22
            options.ApproxFuncFPMath = false;
#endif
        }
        if (_config.enable_debug_info) {
            options.TrapUnreachable = true;
            options.NoTrapAfterNoreturn = false;
        } else {
            options.TrapUnreachable = false;
            options.NoTrapAfterNoreturn = true;
        }
        auto opt_level = llvm::CodeGenOptLevel::Default;
        switch (_config.opt_level) {
            case CUDACodegenLLVMConfig::OptLevel::LEVEL_NONE: opt_level = llvm::CodeGenOptLevel::None; break;
            case CUDACodegenLLVMConfig::OptLevel::LEVEL_LESS: opt_level = llvm::CodeGenOptLevel::Less; break;
            case CUDACodegenLLVMConfig::OptLevel::LEVEL_DEFAULT: opt_level = llvm::CodeGenOptLevel::Default; break;
            case CUDACodegenLLVMConfig::OptLevel::LEVEL_AGGRESSIVE: opt_level = llvm::CodeGenOptLevel::Aggressive; break;
        }
        auto cpu_name = fmt::format("sm_{}", _config.cuda_arch);
        luisa::string target_features_storage{_config.target_features};
        if (target_features_storage.find("+ptx") == luisa::string::npos) {
            auto sm_min_ptx = [](uint32_t arch) noexcept -> uint32_t {
                if (arch >= 120u) { return 87u; }
                if (arch >= 100u) { return 86u; }
                if (arch >= 89u) { return 78u; }
                if (arch >= 86u) { return 71u; }
                return 70u;
            };
            auto driver_max_ptx = [](uint32_t drv) noexcept -> uint32_t {
                if (drv >= 13000u) { return 90u; }
                if (drv >= 12090u) { return 88u; }
                if (drv >= 12080u) { return 87u; }
                if (drv >= 12060u) { return 86u; }
                if (drv >= 12050u) { return 85u; }
                if (drv >= 12040u) { return 84u; }
                if (drv >= 12030u) { return 83u; }
                if (drv >= 12020u) { return 82u; }
                if (drv >= 12010u) { return 81u; }
                if (drv >= 12000u) { return 80u; }
                if (drv >= 11080u) { return 78u; }
                if (drv >= 11070u) { return 77u; }
                if (drv >= 11060u) { return 76u; }
                if (drv >= 11050u) { return 75u; }
                if (drv >= 11040u) { return 74u; }
                if (drv >= 11030u) { return 73u; }
                if (drv >= 11020u) { return 72u; }
                if (drv >= 11010u) { return 71u; }
                if (drv >= 11000u) { return 70u; }
                return 0u;
            };
#if LLVM_VERSION_MAJOR >= 22
            constexpr uint32_t max_llvm_ptx = 90u;
#elif LLVM_VERSION_MAJOR >= 21
            constexpr uint32_t max_llvm_ptx = 87u;
#elif LLVM_VERSION_MAJOR >= 20
            constexpr uint32_t max_llvm_ptx = 85u;
#else
            constexpr uint32_t max_llvm_ptx = 83u;
#endif
            auto min_ptx = std::min(sm_min_ptx(_config.cuda_arch), max_llvm_ptx);
            auto selected_ptx = min_ptx;
            // Keep OptiX ray-tracing PTX conservative (PTX 7.0 floor / SM minimum)
            // for OptiX's PTX loader; compute shaders track the live CUDA driver.
            if (!_config.requires_ray_tracing && _config.cuda_driver_version != 0u) {
                auto drv_ptx = std::min(driver_max_ptx(_config.cuda_driver_version), max_llvm_ptx);
                selected_ptx = std::max(min_ptx, drv_ptx);
            }
            if (!target_features_storage.empty()) {
                target_features_storage.push_back(',');
            }
            target_features_storage.append(fmt::format("+ptx{}", selected_ptx));
        }
        auto target_features = llvm::StringRef{target_features_storage.data(), target_features_storage.size()};
        if (_config.cuda_arch == 100u && target_features.contains("+sm_100a")) {
            // The PTX printer writes the CPU name into `.target`; use the
            // architecture-specific spelling so ptxas accepts f32 redux.
            cpu_name = "sm_100a";
        }
        return _get_nvptx_target()->createTargetMachine(
            llvm::Triple{nvptx_target_triple}, llvm::StringRef{cpu_name}, target_features,
            options, llvm::Reloc::Static, llvm::CodeModel::Small, opt_level);
    }();

    _data_layout = std::make_unique<llvm::DataLayout>(_target_machine->createDataLayout());

    // parse libdevice bitcode
    _llvm_module = [&] {
        llvm::SMDiagnostic error;
        llvm::StringRef bc{reinterpret_cast<const char *>(luisa_compute_cuda_libdevice_10),
                           luisa_compute_cuda_libdevice_10_size};
        if (auto m = llvm::parseIR({bc, "libdevice.10.bc"}, error, _llvm_context)) {
            llvm::StripDebugInfo(*m);
            return m;
        }
        LUISA_ERROR_WITH_LOCATION("Failed to parse libdevice bitcode: {}", error.getMessage());
    }();

    // set the target triple
    _llvm_module->setTargetTriple(llvm::Triple{nvptx_target_triple});
    _llvm_module->setDataLayout(*_data_layout);

    // internalize all device functions
    for (auto &&f : *_llvm_module) {
        if (f.getName().starts_with("__nv_")) {
            f.setLinkage(llvm::Function::PrivateLinkage);
            f.removeFnAttr(llvm::Attribute::StackProtect);
        }
    }

    auto parse_llvm_constant_string = [](llvm::Value *c) noexcept -> llvm::StringRef {
        if (auto gv = llvm::dyn_cast<llvm::GlobalVariable>(c)) {
            if (auto init = gv->getInitializer()) {
                if (auto ca = llvm::dyn_cast<llvm::ConstantDataArray>(init)) {
                    if (ca->isCString()) {
                        return ca->getAsCString();
                    }
                }
            }
        }
        return {};
    };

    // handle __nvvm_reflect
    if (auto f = _llvm_module->getFunction("__nvvm_reflect")) {
        auto const_one = llvm::ConstantInt::get(llvm::Type::getInt32Ty(_llvm_context), 1);
        auto const_zero = llvm::ConstantInt::get(llvm::Type::getInt32Ty(_llvm_context), 0);
        auto const_arch = llvm::ConstantInt::get(llvm::Type::getInt32Ty(_llvm_context), _config.cuda_arch * 10);
        llvm::SmallVector<llvm::Instruction *> reflected;
        for (auto user : f->users()) {
            if (auto call = llvm::dyn_cast<llvm::CallInst>(user)) {
                // try to parse the argument string
                if (auto s = parse_llvm_constant_string(call->getArgOperand(0)); s == "__CUDA_FTZ") {
                    call->replaceAllUsesWith(_config.enable_fast_math ? const_one : const_zero);
                    reflected.emplace_back(call);
                } else if (s == "__CUDA_PREC_SQRT" || s == "__CUDA_PREC_DIV") {
                    call->replaceAllUsesWith(_config.enable_fast_math ? const_zero : const_one);
                    reflected.emplace_back(call);
                } else if (s == "__CUDA_ARCH") {
                    call->replaceAllUsesWith(const_arch);
                    reflected.emplace_back(call);
                }
            }
        }
        for (auto i : reflected) { i->eraseFromParent(); }
        if (f->user_empty()) { f->eraseFromParent(); }
    }
}

void CUDACodegenLLVMImpl::_dump_module(const luisa::filesystem::path &path) const noexcept {
    std::error_code ec;
    llvm::raw_fd_ostream out{path.string(), ec};
    if (ec) {
        LUISA_WARNING_WITH_LOCATION("Failed to open file for dumping LLVM module: {}.", ec.message());
    } else {
        _llvm_module->print(out, nullptr);
    }
}

void CUDACodegenLLVMImpl::_run_optimization_passes(LLVMModulePassManagerCallback callback) noexcept {

    for (auto &function : *_llvm_module) {
        luisa::compute::detail::apply_llvm_fp_function_options(function, luisa::compute::detail::LLVMFPOpFusion::Standard);
    }
    // add fast-math flags to FPMathOperators
    if (_config.enable_fast_math) {
        for (auto &f : *_llvm_module) {
            // Match NVRTC --use_fast_math's single-precision FTZ behavior.
            if (!f.isDeclaration()) {
#if LLVM_VERSION_MAJOR >= 23
                auto denormal_env = f.getDenormalFPEnv();
                denormal_env.F32Mode = llvm::DenormalMode::getPreserveSign();
                llvm::AttrBuilder attributes{_llvm_context};
                attributes.addDenormalFPEnvAttr(denormal_env);
                f.addFnAttrs(attributes);
#else
                f.addFnAttr("denormal-fp-math-f32", "preserve-sign,preserve-sign");
#endif
            }
            for (auto &bb : f) {
                for (auto &inst : bb) {
                    if (llvm::isa<llvm::FPMathOperator>(inst)) {
                        if (inst.getOpcode() == llvm::Instruction::FAdd) {
                            // for some mysterious reason, `fadd` with `no inf` causes bad precision in some cases
                            auto flags = llvm::FastMathFlags::getFast();
                            flags.setNoInfs(false);
                            inst.setFastMathFlags(flags);
                        } else {
                            inst.setFast(true);
                        }
                    }
                }
            }
        }
    }

    auto measure_huge_ir = [this]() noexcept {
        size_t largest_function_insts = 0u;
        size_t largest_block_insts = 0u;
        for (auto &f : *_llvm_module) {
            if (f.isDeclaration()) { continue; }
            size_t func_insts = 0u;
            for (auto &bb : f) {
                const size_t bb_insts = bb.size();
                func_insts += bb_insts;
                largest_block_insts = std::max(largest_block_insts, bb_insts);
            }
            largest_function_insts = std::max(largest_function_insts, func_insts);
        }
        return largest_function_insts > 100'000u || largest_block_insts > 16'384u;
    };

    auto do_optimize = [&](luisa::string_view phase) {
        Clock clock;
        // run optimization passes
        llvm::LoopAnalysisManager LAM;
        llvm::FunctionAnalysisManager FAM;
        llvm::CGSCCAnalysisManager CGAM;
        llvm::ModuleAnalysisManager MAM;

        // Per-compilation timers: unlike process-global LLVM timing flags,
        // these remain independent when continuation shaders compile together.
        llvm::PassInstrumentationCallbacks instrumentation;
        struct ActivePass {
            luisa::string name;
            std::chrono::steady_clock::time_point begin;
            double nested_ms = 0.;
            luisa::string function;
            size_t blocks = 0u;
            size_t instructions = 0u;
        };
        struct PassTime { double ms = 0.; size_t count = 0u; };
        luisa::vector<ActivePass> active_passes;
        luisa::unordered_map<luisa::string, PassTime> pass_times;
        if (cuda_llvm_profile_passes_enabled()) {
            instrumentation.registerBeforeNonSkippedPassCallback(
                [&](llvm::StringRef name, llvm::Any ir) {
                    active_passes.emplace_back(ActivePass{
                        luisa::string{name.data(), name.size()}, std::chrono::steady_clock::now()});
                    if (auto function_ptr = llvm::any_cast<const llvm::Function *>(&ir);
                        name == "SimplifyCFGPass" && function_ptr != nullptr) {
                        auto *function = *function_ptr;
                        auto &active = active_passes.back();
                        active.function = function->getName().str();
                        active.blocks = function->size();
                        active.instructions = function->getInstructionCount();
                    }
                });
            auto finish_pass = [&] {
                auto end = std::chrono::steady_clock::now();
                auto active = std::move(active_passes.back());
                active_passes.pop_back();
                auto elapsed = std::chrono::duration<double, std::milli>{end - active.begin}.count();
                auto &total = pass_times[active.name];
                total.ms += elapsed - active.nested_ms;
                ++total.count;
                if (active.name == "SimplifyCFGPass" && elapsed > 500.) {
                    LUISA_INFO("CUDA LLVM slow CFG: function='{}' blocks={} instructions={} ms={:.3f} phase='{}'.",
                               active.function, active.blocks, active.instructions, elapsed, phase);
                }
                if (!active_passes.empty()) { active_passes.back().nested_ms += elapsed; }
            };
            instrumentation.registerAfterPassCallback(
                [&, finish_pass](llvm::StringRef, llvm::Any, const llvm::PreservedAnalyses &) { finish_pass(); });
            instrumentation.registerAfterPassInvalidatedCallback(
                [&, finish_pass](llvm::StringRef, const llvm::PreservedAnalyses &) { finish_pass(); });
        }

        const bool is_huge_ir = measure_huge_ir();
        _huge_ir_throttled = is_huge_ir;
        llvm::PipelineTuningOptions PTO;
        PTO.LoopInterleaving = !is_huge_ir;
#if LLVM_VERSION_MAJOR >= 21
        PTO.LoopInterchange = !is_huge_ir;
#endif
        PTO.LoopVectorization = !is_huge_ir;
        PTO.SLPVectorization = !is_huge_ir;
        PTO.LoopUnrolling = !is_huge_ir;
        PTO.MergeFunctions = !is_huge_ir;
        auto PB = luisa::compute::detail::make_llvm_pass_builder(
            _llvm_module->getContext(), _target_machine, PTO, std::nullopt,
            &instrumentation);
        PB.registerModuleAnalyses(MAM);
        PB.registerCGSCCAnalyses(CGAM);
        PB.registerFunctionAnalyses(FAM);
        PB.registerLoopAnalyses(LAM);
        PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
#if LLVM_VERSION_MAJOR >= 19
        _target_machine->registerPassBuilderCallbacks(PB);
#else
        _target_machine->registerPassBuilderCallbacks(PB, true);
#endif

        auto opt_level = llvm::OptimizationLevel::O2;
        switch (_config.opt_level) {
            case CUDACodegenLLVMConfig::OptLevel::LEVEL_NONE: opt_level = llvm::OptimizationLevel::O0; break;
            case CUDACodegenLLVMConfig::OptLevel::LEVEL_LESS: opt_level = llvm::OptimizationLevel::O1; break;
            case CUDACodegenLLVMConfig::OptLevel::LEVEL_DEFAULT: opt_level = llvm::OptimizationLevel::O2; break;
            case CUDACodegenLLVMConfig::OptLevel::LEVEL_AGGRESSIVE: opt_level = llvm::OptimizationLevel::O3; break;
        }
        if (_rt_analysis.uses_ray_query && phase == "primary optimization") {
            llvm::ModulePassManager pre_rq;
            pre_rq.addPass(llvm::AlwaysInlinerPass());
            pre_rq.addPass(llvm::createModuleToFunctionPassAdaptor(llvm::InferAddressSpacesPass(0)));
            pre_rq.run(*_llvm_module, MAM);
        }
        llvm::ModulePassManager MPM = PB.buildPerModuleDefaultPipeline(opt_level);
        if (callback) { callback(MPM); }
        MPM.run(*_llvm_module, MAM);
        if (cuda_llvm_profile_passes_enabled()) {
            luisa::vector<std::pair<luisa::string, PassTime>> sorted{pass_times.begin(), pass_times.end()};
            std::sort(sorted.begin(), sorted.end(), [](auto &&a, auto &&b) { return a.second.ms > b.second.ms; });
            for (size_t i = 0u; i < std::min<size_t>(sorted.size(), 20u); ++i) {
                auto &&[name, timing] = sorted[i];
                LUISA_INFO("CUDA LLVM pass '{}': {:.3f} ms runs={} phase='{}'.",
                           name, timing.ms, timing.count, phase);
            }
        }
        if (cuda_llvm_profile_compilation_enabled()) {
            LUISA_INFO("CUDA LLVM phase '{}': {:.3f} ms ({}).",
                       phase, clock.toc(), _config.source_file);
        }
    };

    // Respect explicit NoInline on non-RT PTX_Device functions (e.g. shared
    // demand-texture helpers called from hundreds of material sites). Other
    // single-call-site internal callables inline immediately during pass 1 so
    // large struct/pointer arguments scalarize cleanly into registers, and any
    // remaining non-NoInline PTX_Device callables inline during pass 2.
    auto strip_noinline_and_inline_single_callsite = [this]() noexcept {
        for (auto &f : *_llvm_module) {
            if (f.isDeclaration() || f.getCallingConv() != llvm::CallingConv::PTX_Device ||
                !f.hasLocalLinkage() || f.hasFnAttribute(llvm::Attribute::NoInline)) {
                continue;
            }
            size_t call_sites = 0u;
            bool all_direct_nonrecursive = true;
            for (auto *user : f.users()) {
                auto *call = llvm::dyn_cast<llvm::CallBase>(user);
                if (call == nullptr || call->getCalledFunction() != &f || call->getFunction() == &f) {
                    all_direct_nonrecursive = false;
                    break;
                }
                ++call_sites;
            }
            if (all_direct_nonrecursive && call_sites == 1u) {
                f.addFnAttr(llvm::Attribute::AlwaysInline);
            }
        }
    };

    // primary optimization pass
    strip_noinline_and_inline_single_callsite();
    do_optimize("primary optimization");

    // run a second pass to inline every remaining non-NoInline PTX_Device callable
    {
        llvm::SmallVector<llvm::Function *, 16> dead_internal_device_funcs;
        for (auto &f : *_llvm_module) {
            if (!f.isDeclaration() && f.getCallingConv() == llvm::CallingConv::PTX_Device &&
                f.hasLocalLinkage() && f.use_empty()) {
                dead_internal_device_funcs.emplace_back(&f);
            }
        }
        for (auto *f : dead_internal_device_funcs) {
            f->eraseFromParent();
        }
        bool any_not_inlined = false;
        for (auto &f : *_llvm_module) {
            if (f.isDeclaration() || f.getCallingConv() != llvm::CallingConv::PTX_Device ||
                f.hasFnAttribute(llvm::Attribute::NoInline)) {
                continue;
            }
            size_t call_sites = 0u;
            bool can_inline = true;
            for (auto *user : f.users()) {
                auto *call = llvm::dyn_cast<llvm::CallBase>(user);
                if (call == nullptr || call->getCalledFunction() != &f || call->getFunction() == &f) {
                    can_inline = false;
                    break;
                }
                ++call_sites;
            }
            if (can_inline && call_sites > 0u) {
                f.addFnAttr(llvm::Attribute::AlwaysInline);
                any_not_inlined = true;
            }
        }
        if (any_not_inlined) {
            LUISA_VERBOSE("Running secondary optimization passes to inline all device functions...");
            do_optimize("secondary optimization");
        }
    }
    // Experimental VK/DXIL-inspired post-O2 NoInline handling:
    // - STRIP_BEFORE_PTX: remove NoInline right before NVPTX code emission (no extra IR inliner).
    // - POST_OPT_INLINE: remove NoInline after O2 and run a bounded LLVM ModuleInlinerPass
    //   + lightweight cleanup so LLVM decides which helpers to inline vs keep as PTX .func.
    if (_config.noinline_policy == CUDACodegenLLVMConfig::NoInlinePolicy::STRIP_BEFORE_PTX ||
        _config.noinline_policy == CUDACodegenLLVMConfig::NoInlinePolicy::POST_OPT_INLINE) {
        llvm::SmallVector<llvm::Function *, 16> deferred_noinline;
        for (auto &f : *_llvm_module) {
            if (!f.isDeclaration() && f.getCallingConv() == llvm::CallingConv::PTX_Device &&
                f.hasFnAttribute(llvm::Attribute::NoInline)) {
                deferred_noinline.emplace_back(&f);
            }
        }
        if (!deferred_noinline.empty()) {
            for (auto *f : deferred_noinline) {
                f->removeFnAttr(llvm::Attribute::NoInline);
            }
            if (_config.noinline_policy == CUDACodegenLLVMConfig::NoInlinePolicy::POST_OPT_INLINE) {
                Clock post_clk;
                llvm::LoopAnalysisManager LAM;
                llvm::FunctionAnalysisManager FAM;
                llvm::CGSCCAnalysisManager CGAM;
                llvm::ModuleAnalysisManager MAM;
                llvm::PipelineTuningOptions PTO;
                auto PB = luisa::compute::detail::make_llvm_pass_builder(
                    _llvm_module->getContext(), _target_machine, PTO);
                PB.registerModuleAnalyses(MAM);
                PB.registerCGSCCAnalyses(CGAM);
                PB.registerFunctionAnalyses(FAM);
                PB.registerLoopAnalyses(LAM);
                PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
#if LLVM_VERSION_MAJOR >= 19
                _target_machine->registerPassBuilderCallbacks(PB);
#else
                _target_machine->registerPassBuilderCallbacks(PB, true);
#endif
                auto params = _config.post_opt_inline_threshold > 0 ?
                                  llvm::getInlineParams(_config.post_opt_inline_threshold) :
                                  llvm::getInlineParams(2, 0);
                params.EnableDeferral = false;
                llvm::ModulePassManager post_mpm;
                post_mpm.addPass(llvm::ModuleInlinerPass{
                    params,
                    llvm::InliningAdvisorMode::Default,
                    llvm::ThinOrFullLTOPhase::None});
                llvm::FunctionPassManager fpm;
                fpm.addPass(llvm::SROAPass(llvm::SROAOptions::ModifyCFG));
                fpm.addPass(llvm::InstCombinePass());
                fpm.addPass(llvm::SimplifyCFGPass());
                post_mpm.addPass(llvm::createModuleToFunctionPassAdaptor(std::move(fpm)));
                post_mpm.addPass(llvm::GlobalDCEPass());
                post_mpm.run(*_llvm_module, MAM);
                size_t surviving_device_funcs = 0u;
                for (auto &f : *_llvm_module) {
                    if (!f.isDeclaration() && f.getCallingConv() == llvm::CallingConv::PTX_Device) {
                        ++surviving_device_funcs;
                    }
                }
                if (_config.log_ptx_stats) {
                    LUISA_INFO("CUDA LLVM post-O2 cost inliner (thresh={}, deferred={}, surviving_device_funcs={}): {:.3f} ms ({}).",
                               _config.post_opt_inline_threshold, deferred_noinline.size(),
                               surviving_device_funcs, post_clk.toc(), _config.source_file);
                }
            }
        }
    }
    // Legacy Strict was a codegen policy, not an IR optimization flag. Leave
    // old SDKs on that path, and lower remaining fmuladd only after the IR
    // pipeline when the installed SDK no longer has the target option.
    if constexpr (!luisa::compute::detail::llvm_has_fp_fusion_target_option<>) {
        if (!_config.enable_fast_math) {
            for (auto &function : *_llvm_module) {
                luisa::compute::detail::apply_llvm_fp_function_options(function, luisa::compute::detail::LLVMFPOpFusion::Strict);
            }
        }
    }
}

void CUDACodegenLLVMImpl::_unwrap_spill_barriers() noexcept {
    auto barrier = _llvm_module->getFunction(llvm_spill_barrier_name);
    if (barrier == nullptr) { return; }
    llvm::SmallVector<llvm::CallBase *, 16> calls;
    for (auto *user : barrier->users()) {
        auto *call = llvm::dyn_cast<llvm::CallBase>(user);
        LUISA_ASSERT(call != nullptr && call->arg_size() == 1u,
                     "Invalid use of CUDA LLVM spill barrier.");
        calls.emplace_back(call);
    }
    for (auto *call : calls) {
        call->replaceAllUsesWith(call->getArgOperand(0));
        call->eraseFromParent();
    }
    LUISA_ASSERT(barrier->use_empty(),
                 "Unexpected remaining uses of CUDA LLVM spill barrier.");
    barrier->eraseFromParent();
}

namespace detail {

// A stub PassManager to filter out the buggy "NVPTX Replace Image Handles" pass
class NVPTXPassManagerStub : public llvm::legacy::PassManager {
public:
    void add(llvm::Pass *pass) override {
        constexpr llvm::StringRef replace_image_handles_pass_name = "NVPTX Replace Image Handles";
        if (pass->getPassName() == replace_image_handles_pass_name) {
            LUISA_WARNING_WITH_LOCATION("Skipping buggy pass: {}", replace_image_handles_pass_name);
        } else {
            PassManager::add(pass);
        }
    }
};

}// namespace detail

luisa::string CUDACodegenLLVMImpl::_generate_ptx() const noexcept {
    llvm::SmallVector<char, 256> ptx;
    llvm::raw_svector_ostream os{ptx};
    detail::NVPTXPassManagerStub pass_manager;
    if (_target_machine->addPassesToEmitFile(pass_manager, os, nullptr, llvm::CodeGenFileType::AssemblyFile)) {
        LUISA_ERROR_WITH_LOCATION("TargetMachine can't emit PTX.");
    }
    pass_manager.run(*_llvm_module);
    return {ptx.begin(), ptx.end()};
}

luisa::string CUDACodegenLLVMImpl::_generate_optix_ir() noexcept {
#ifdef LUISA_COMPUTE_ENABLE_CUDA_OPTIX_IR
    LUISA_ASSERT(_rt_analysis.uses_ray_tracing, "OptiX IR requires a ray-tracing kernel.");
    _legalize_optix_ir_atomics();
    luisa_compute_cuda_llvm_legalize_optix_ir(*_llvm_module);
    // Interpret kernel annotations before setting NVIDIA's consumed marker.
    // PTX_Kernel already carries the entry ABI and must not be rewritten.
    llvm::DenseSet<llvm::Function *> annotated_kernels;
    if (auto annotations = _llvm_module->getNamedMetadata("nvvm.annotations")) {
        for (auto node : annotations->operands()) {
            LUISA_ASSERT(node != nullptr && node->getNumOperands() >= 3u,
                         "Malformed NVVM annotation in OptiX IR input.");
            auto annotation = llvm::dyn_cast_or_null<llvm::MDString>(node->getOperand(1));
            // The supplied pure-writer protocol only establishes the kernel
            // transplant. Do not mark other unhandled semantics as consumed.
            LUISA_ASSERT(annotation != nullptr && annotation->getString() == "kernel",
                         "Unsupported NVVM annotation in the experimental OptiX IR writer.");
            auto constant = llvm::dyn_cast_or_null<llvm::ConstantAsMetadata>(node->getOperand(2));
            auto enabled = constant == nullptr ? nullptr : llvm::dyn_cast<llvm::ConstantInt>(constant->getValue());
            LUISA_ASSERT(enabled != nullptr, "Invalid NVVM kernel annotation value.");
            if (enabled->isZero()) { continue; }
            auto value = llvm::dyn_cast_or_null<llvm::ValueAsMetadata>(node->getOperand(0));
            auto function = value == nullptr ? nullptr : llvm::dyn_cast<llvm::Function>(value->getValue());
            LUISA_ASSERT(function != nullptr, "Invalid NVVM kernel annotation target.");
            annotated_kernels.insert(function);
        }
    }
    constexpr std::array<std::string_view, 9u> entry_prefixes{
        "__raygen__", "__miss__", "__closesthit__", "__anyhit__", "__intersection__",
        "__direct_callable__", "__continuation_callable__", "__exception__", "__callable__"};
    for (auto &function : *_llvm_module) {
        if (function.isDeclaration()) { continue; }
        auto ptx_kernel = function.getCallingConv() == llvm::CallingConv::PTX_Kernel;
        auto optix_entry = false;
        for (auto prefix : entry_prefixes) {
            optix_entry |= function.getName().starts_with(prefix);
        }
        auto annotated_kernel = annotated_kernels.contains(&function);
        if (ptx_kernel || optix_entry || annotated_kernel) {
            function.removeFnAttr(llvm::Attribute::NoInline);
            function.removeFnAttr(llvm::Attribute::OptimizeNone);
            function.addFnAttr(llvm::Attribute::AlwaysInline);
        }
        if (!ptx_kernel && (optix_entry || annotated_kernel)) {
            function.addFnAttr("nvvm.kernel");
        }
        function.addFnAttr("nvvm.annotations_transplanted");
    }
    LUISA_ASSERT(!llvm::verifyModule(*_llvm_module, &llvm::errs()),
                 "Invalid LLVM module after OptiX IR annotation transplant.");
    // The downgrade consumes the module and writes immediately after typed
    // pointer reconstruction. Never run LLVM optimization on that result.
    auto bitcode = llvm_downgrade_to_7(std::move(_llvm_module));
    return luisa_compute_cuda_llvm_encode_optix_ir(
        {bitcode.data(), bitcode.size()}, _config.cuda_arch, _config.enable_fast_math);
#else
    LUISA_ERROR_WITH_LOCATION("CUDA OptiX IR output was requested without LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_OPTIX_IR.");
#endif
}

luisa::string CUDACodegenLLVMImpl::generate(const xir::Module &xir_module) noexcept {
    Clock phase_clock;
    auto checkpoint = [&](luisa::string_view phase) {
        if (cuda_llvm_profile_compilation_enabled()) {
            LUISA_INFO("CUDA LLVM phase '{}': {:.3f} ms ({}).",
                       phase, phase_clock.toc(), _config.source_file);
            phase_clock.tic();
        }
    };
    _analyze_ray_tracing_usage(xir_module);
    if (_rt_analysis.uses_ray_query) {
        _ray_query_resource_origins = xir::analyze_unique_resource_origins(&xir_module);
    }
    _llvm_module->setSourceFileName(luisa::string_view{_config.source_file});
    _llvm_module->setModuleIdentifier(xir_module.name().value_or(""));
    for (auto func : xir_module.function_list()) {
        if (auto def = func->definition()) {
            [[maybe_unused]] auto llvm_f = _translate_function(def);
        }
    }
    auto verify = [&] {
        if (llvm::verifyModule(*_llvm_module, &llvm::errs())) {
            std::error_code ec;
            if (llvm::raw_fd_ostream os{"debug.ll", ec}; ec) {
                LUISA_WARNING_WITH_LOCATION("Failed to create debug.ll: {}", ec.message());
            } else {
                _llvm_module->print(os, nullptr, true, true);
            }
            LUISA_ERROR_WITH_LOCATION("LLVM module verification failed. IR dumped to debug.ll");
        }
    };
    if (_rt_analysis.uses_ray_query) {
        _materialize_ray_query_pipelines();
        // Inline callbacks and helpers into their OptiX entry programs.
        for (auto &&f : *_llvm_module) {
            if (!f.isDeclaration() && f.getCallingConv() == llvm::CallingConv::PTX_Device) {
                const bool preserve_noinline =
                    _config.noinline_policy != CUDACodegenLLVMConfig::NoInlinePolicy::LEGACY &&
                    !_llvm_functions_requiring_inline.contains(&f) &&
                    f.hasFnAttribute(llvm::Attribute::NoInline);
                if (!preserve_noinline) {
                    f.removeFnAttr(llvm::Attribute::NoInline);
                    f.addFnAttr(llvm::Attribute::AlwaysInline);
                }
            }
        }
    }
      verify();
      checkpoint("translation and verification");
      if (_config.collect_cost_metrics) {
          _llvm_pre_opt_cost = analyze_cuda_llvm_module_cost(
              *_llvm_module, _config, "cuda_llvm_pre_opt");
      }
      _run_optimization_passes();
      _unwrap_spill_barriers();
      verify();
      checkpoint("optimization and verification");
      if (_config.collect_cost_metrics) {
          _llvm_post_opt_cost = analyze_cuda_llvm_module_cost(
              *_llvm_module, _config, "cuda_llvm_post_opt");
      }
      static auto dump_llvm_ir = [] {
        using namespace std::string_view_literals;
        auto env = getenv("LUISA_DUMP_LLVM_IR");
        return env != nullptr && env == "1"sv;
    }();
    if (dump_llvm_ir) {
        _llvm_module->print(llvm::errs(), nullptr, false, true);
    }
    auto code = [&] {
        switch (_config.output_format) {
            case CUDACodegenLLVMConfig::OutputFormat::PTX: return _generate_ptx();
            case CUDACodegenLLVMConfig::OutputFormat::OPTIX_IR: return _generate_optix_ir();
        }
        LUISA_ERROR_WITH_LOCATION("Invalid CUDA LLVM output format.");
    }();
    checkpoint("code emission");
    return code;
}

}// namespace luisa::compute::cuda
