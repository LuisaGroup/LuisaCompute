//
// Created by swfly on 2024/11/21.
//

#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <pthread.h>
#endif

#include <llvm/ADT/FloatingPointMode.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Config/llvm-config.h>
#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/RTDyldObjectLinkingLayer.h>
#include <llvm/ExecutionEngine/SectionMemoryManager.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/IR/Attributes.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/MathExtras.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Analysis/AliasAnalysis.h>
#include <llvm/ExecutionEngine/ExecutionEngine.h>
#include <llvm/Analysis/CGSCCPassManager.h>
#include <llvm/Analysis/LoopAnalysisManager.h>
#include "../common/llvm_pass_builder.h"
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/Operator.h>
#include <llvm/Transforms/IPO/AlwaysInliner.h>
#include <llvm/Transforms/Scalar/EarlyCSE.h>
#include <llvm/Transforms/Scalar/SROA.h>
#include <llvm/Transforms/Scalar/SimplifyCFG.h>
#include <llvm/Transforms/Utils/Mem2Reg.h>

#include <luisa/core/stl.h>
#include <luisa/core/logging.h>
#include <luisa/core/clock.h>

#include <luisa/runtime/dispatch_buffer.h>
#include <luisa/xir/translators/ast2xir.h>
#include <luisa/xir/translators/xir2text.h>
#include <luisa/xir/instructions/print.h>

#include <luisa/xir/passes/dce.h>
#include <luisa/xir/passes/local_store_forward.h>
#include <luisa/xir/passes/local_load_elimination.h>
#include <luisa/xir/passes/mem2reg.h>
#include <luisa/xir/passes/promote_ref_arg.h>
#include <luisa/xir/passes/lower_ray_query_to_pipeline.h>
#include <luisa/xir/passes/reconstruct_ray_query_loop.h>
#include <luisa/xir/passes/destructure_cfg.h>
#include <luisa/xir/passes/simplify_cfg.h>
#include <luisa/xir/passes/restructure_cfg.h>
#include <luisa/xir/passes/early_return_elimination.h>
#include <luisa/xir/passes/fast_math_simplify.h>
#include <luisa/xir/passes/autodiff.h>
#include <luisa/xir/passes/inline.h>
#include <luisa/xir/passes/sroa.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/verifier.h>

#include "../common/cpu_fp_control.h"
#include "../common/shader_print_formatter.h"

#include "fallback_device.h"
#include "fallback_coro_arena.h"
#include "fallback_codegen.h"
#include "fallback_texture.h"
#include "fallback_accel.h"
#include "fallback_bindless_array.h"
#include "fallback_shader.h"
#include "fallback_buffer.h"
#include "fallback_command_queue.h"
#include "fallback_device_api.h"
#include "fallback_device_api_ir_module.h"
#include "fallback_llvm_options.h"

static const bool LUISA_SHOULD_DUMP_XIR = [] {
    if (auto env = getenv("LUISA_DUMP_XIR")) {
        return luisa::string_view{env} == "1";
    }
    return false;
}();

static const bool LUISA_SHOULD_DUMP_LLVM_IR = [] {
    if (auto env = getenv("LUISA_DUMP_LLVM_IR")) {
        return luisa::string_view{env} == "1";
    }
    return false;
}();

static const bool LUISA_SHOULD_DUMP_ASM = [] {
    if (auto env = getenv("LUISA_DUMP_ASM")) {
        return luisa::string_view{env} == "1";
    }
    return false;
}();

static const bool LUISA_XIR_NORMALIZE_CFG = [] {
    if (auto env = getenv("LUISA_XIR_NORMALIZE_CFG")) {
        return luisa::string_view{env} == "1";
    }
    return false;
}();

static const bool LUISA_XIR_RESTRUCTURE_CFG = [] {
    if (auto env = getenv("LUISA_XIR_RESTRUCTURE_CFG")) {
        return luisa::string_view{env} == "1";
    }
    return false;
}();

static const std::size_t LUISA_FALLBACK_OPTIMIZATION_INSTRUCTION_LIMIT = [] {
    constexpr std::size_t default_limit = 800'000u;
    if (auto env = getenv("LUISA_FALLBACK_OPTIMIZATION_INSTRUCTION_LIMIT")) {
        auto text = luisa::string_view{env};
        std::size_t value{};
        auto [end, error] = std::from_chars(
            text.data(), text.data() + text.size(), value);
        if (error == std::errc{} && end == text.data() + text.size() &&
            value != 0u) {
            return value;
        }
        LUISA_WARNING_WITH_LOCATION(
            "Ignoring invalid LUISA_FALLBACK_OPTIMIZATION_INSTRUCTION_LIMIT='{}'.",
            text);
    }
    return default_limit;
}();

static const bool LUISA_XIR_ELIMINATE_EARLY_RETURN = [] {
    if (auto env = getenv("LUISA_XIR_ELIMINATE_EARLY_RETURN")) {
        return luisa::string_view{env} == "1";
    }
    return false;
}();

namespace luisa::compute::fallback {

namespace {

template<typename Fn>
void run_with_compiler_stack(Fn &&fn) noexcept {
    constexpr size_t compiler_stack_bytes = 16u * 1024u * 1024u;
    struct Context {
        std::remove_reference_t<Fn> *fn;
    } ctx{&fn};
#ifdef _WIN32
    auto proc = [](LPVOID param) noexcept -> DWORD {
        (*static_cast<Context *>(param)->fn)();
        return 0u;
    };
    HANDLE thread = ::CreateThread(
        nullptr, compiler_stack_bytes, proc, &ctx,
        STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
    if (thread != nullptr) {
        ::WaitForSingleObject(thread, INFINITE);
        ::CloseHandle(thread);
        return;
    }
    fn();
#else
    auto proc = [](void *param) noexcept -> void * {
        (*static_cast<Context *>(param)->fn)();
        return nullptr;
    };
    pthread_attr_t attr{};
    if (::pthread_attr_init(&attr) == 0) {
        ::pthread_attr_setstacksize(&attr, compiler_stack_bytes);
        pthread_t thread{};
        if (::pthread_create(&thread, &attr, proc, &ctx) == 0) {
            ::pthread_join(thread, nullptr);
            ::pthread_attr_destroy(&attr);
            return;
        }
        ::pthread_attr_destroy(&attr);
    }
    fn();
#endif
}

// Increment whenever the persisted object or its external symbol contract
// changes in a way that makes an older cache artifact unsafe to load.
static constexpr auto fallback_shader_cache_abi = 31u;

// LLVM's ArgumentPromotion pass can turn indirect pointer arguments (e.g. from
// [4 x float] or { float, float, float } allocas) into by-value <3 x T>
// arguments on internal helpers after fallback codegen's ABI normalization.
// Passing >8 SIMD args where a <3 x T> spills to stack crashes LLVM 23 AArch64
// SelectionDAG (WidenVectorResult). Re-widen non-power-of-two vectors on internal
// function boundaries back to power-of-two (<3 x T> -> <4 x T>) after O2/O3.
void normalize_internal_non_pow2_vector_abi(::llvm::Module &module) noexcept {
    auto widen_type = [](::llvm::Type *ty) noexcept -> ::llvm::Type * {
        auto *vt = ::llvm::dyn_cast<::llvm::FixedVectorType>(ty);
        if (vt == nullptr || vt->getNumElements() < 3u ||
            ::llvm::isPowerOf2_32(vt->getNumElements())) {
            return ty;
        }
        auto widened_lanes = static_cast<unsigned>(
            ::llvm::NextPowerOf2(vt->getNumElements() - 1u));
        return ::llvm::FixedVectorType::get(vt->getElementType(), widened_lanes);
    };
    auto widen_vec_value = [](::llvm::IRBuilder<> &builder,
                              ::llvm::Value *val,
                              ::llvm::FixedVectorType *dst_ty) noexcept -> ::llvm::Value * {
        auto *src_ty = ::llvm::cast<::llvm::FixedVectorType>(val->getType());
        auto src_n = src_ty->getNumElements();
        auto dst_n = dst_ty->getNumElements();
        ::llvm::SmallVector<int, 8u> mask;
        mask.reserve(dst_n);
        for (unsigned i = 0u; i < src_n; ++i) {
            mask.push_back(static_cast<int>(i));
        }
        for (unsigned i = src_n; i < dst_n; ++i) {
            mask.push_back(::llvm::PoisonMaskElem);
        }
        return builder.CreateShuffleVector(
            val, ::llvm::PoisonValue::get(src_ty), mask);
    };
    auto narrow_vec_value = [](::llvm::IRBuilder<> &builder,
                               ::llvm::Value *val,
                               ::llvm::FixedVectorType *dst_ty) noexcept -> ::llvm::Value * {
        auto *src_ty = ::llvm::cast<::llvm::FixedVectorType>(val->getType());
        auto dst_n = dst_ty->getNumElements();
        ::llvm::SmallVector<int, 8u> mask;
        mask.reserve(dst_n);
        for (unsigned i = 0u; i < dst_n; ++i) {
            mask.push_back(static_cast<int>(i));
        }
        return builder.CreateShuffleVector(
            val, ::llvm::PoisonValue::get(src_ty), mask);
    };

    ::llvm::SmallVector<::llvm::Function *, 8u> candidates;
    for (auto &fn : module) {
        if (fn.isDeclaration() || fn.empty() || !fn.hasLocalLinkage() ||
            fn.hasAddressTaken() || fn.isPresplitCoroutine() || fn.isVarArg()) {
            continue;
        }
        auto changed = widen_type(fn.getReturnType()) != fn.getReturnType();
        for (auto *param_ty : fn.getFunctionType()->params()) {
            changed = changed || (widen_type(param_ty) != param_ty);
        }
        if (!changed) { continue; }
        auto all_direct_calls = true;
        for (auto &use : fn.uses()) {
            auto *call = ::llvm::dyn_cast<::llvm::CallInst>(use.getUser());
            if (call == nullptr || !call->isCallee(&use)) {
                all_direct_calls = false;
                break;
            }
        }
        if (all_direct_calls) {
            candidates.push_back(&fn);
        }
    }

    for (auto *fn : candidates) {
        auto *old_ret_ty = fn->getReturnType();
        auto *new_ret_ty = widen_type(old_ret_ty);
        auto ret_widened = new_ret_ty != old_ret_ty;
        ::llvm::SmallVector<::llvm::Type *, 16u> new_param_types;
        ::llvm::SmallVector<bool, 16u> param_widened;
        new_param_types.reserve(fn->arg_size());
        param_widened.reserve(fn->arg_size());
        for (auto *param_ty : fn->getFunctionType()->params()) {
            auto *widened = widen_type(param_ty);
            param_widened.push_back(widened != param_ty);
            new_param_types.push_back(widened);
        }
        auto *new_fn_ty = ::llvm::FunctionType::get(
            new_ret_ty, new_param_types, false);
        auto *new_fn = ::llvm::Function::Create(
            new_fn_ty, fn->getLinkage(), fn->getAddressSpace(),
            "", &module);
        new_fn->setCallingConv(fn->getCallingConv());
        new_fn->setVisibility(fn->getVisibility());
        new_fn->setUnnamedAddr(fn->getUnnamedAddr());
        new_fn->setAlignment(fn->getAlign());
        if (fn->hasSection()) { new_fn->setSection(fn->getSection()); }
        if (fn->hasPersonalityFn()) { new_fn->setPersonalityFn(fn->getPersonalityFn()); }

        auto old_attrs = fn->getAttributes();
        for (auto attr : old_attrs.getFnAttrs()) {
            new_fn->addFnAttr(attr);
        }
        if (!ret_widened) {
            for (auto attr : old_attrs.getRetAttrs()) {
                new_fn->addRetAttr(attr);
            }
        }
        for (unsigned i = 0u; i < new_param_types.size(); ++i) {
            if (!param_widened[i]) {
                for (auto attr : old_attrs.getParamAttrs(i)) {
                    new_fn->addParamAttr(i, attr);
                }
            }
        }

        new_fn->splice(new_fn->begin(), fn);
        auto &entry = new_fn->getEntryBlock();
        auto insert_it = entry.getFirstInsertionPt();
        while (insert_it != entry.end() &&
               ::llvm::isa<::llvm::AllocaInst>(*insert_it)) {
            ++insert_it;
        }
        ::llvm::IRBuilder<> entry_builder{&entry, insert_it};
        for (unsigned i = 0u; i < new_param_types.size(); ++i) {
            auto *old_arg = fn->getArg(i);
            auto *new_arg = new_fn->getArg(i);
            new_arg->setName(old_arg->getName());
            if (param_widened[i]) {
                auto *narrowed = narrow_vec_value(
                    entry_builder, new_arg,
                    ::llvm::cast<::llvm::FixedVectorType>(old_arg->getType()));
                old_arg->replaceAllUsesWith(narrowed);
            } else {
                old_arg->replaceAllUsesWith(new_arg);
            }
        }
        if (ret_widened) {
            auto *dst_ret_vt = ::llvm::cast<::llvm::FixedVectorType>(new_ret_ty);
            for (auto &bb : *new_fn) {
                if (auto *ret = ::llvm::dyn_cast<::llvm::ReturnInst>(bb.getTerminator())) {
                    ::llvm::IRBuilder<> ret_builder{ret};
                    auto *widened_ret = widen_vec_value(
                        ret_builder, ret->getReturnValue(), dst_ret_vt);
                    ret->setOperand(0u, widened_ret);
                }
            }
        }

        ::llvm::SmallVector<::llvm::CallInst *, 8u> calls;
        for (auto *user : fn->users()) {
            calls.push_back(::llvm::cast<::llvm::CallInst>(user));
        }
        for (auto *call : calls) {
            ::llvm::IRBuilder<> call_builder{call};
            ::llvm::SmallVector<::llvm::Value *, 16u> new_args;
            new_args.reserve(new_param_types.size());
            for (unsigned i = 0u; i < new_param_types.size(); ++i) {
                auto *arg = call->getArgOperand(i);
                if (param_widened[i]) {
                    arg = widen_vec_value(
                        call_builder, arg,
                        ::llvm::cast<::llvm::FixedVectorType>(new_param_types[i]));
                }
                new_args.push_back(arg);
            }
            auto *new_call = call_builder.CreateCall(new_fn, new_args);
            new_call->setCallingConv(call->getCallingConv());
            new_call->setTailCallKind(call->getTailCallKind());
            new_call->setDebugLoc(call->getDebugLoc());
            new_call->copyMetadata(*call);
            if (call->getType()->isFPOrFPVectorTy() &&
                new_call->getType()->isFPOrFPVectorTy()) {
                new_call->setFastMathFlags(call->getFastMathFlags());
            }
            auto call_attrs = call->getAttributes();
            for (auto attr : call_attrs.getFnAttrs()) {
                new_call->addFnAttr(attr);
            }
            if (!ret_widened) {
                for (auto attr : call_attrs.getRetAttrs()) {
                    new_call->addRetAttr(attr);
                }
            }
            for (unsigned i = 0u; i < new_param_types.size(); ++i) {
                if (!param_widened[i]) {
                    for (auto attr : call_attrs.getParamAttrs(i)) {
                        new_call->addParamAttr(i, attr);
                    }
                }
            }
            if (ret_widened) {
                auto *narrowed_ret = narrow_vec_value(
                    call_builder, new_call,
                    ::llvm::cast<::llvm::FixedVectorType>(old_ret_ty));
                call->replaceAllUsesWith(narrowed_ret);
            } else {
                call->replaceAllUsesWith(new_call);
            }
            call->eraseFromParent();
        }
        auto orig_name = fn->getName().str();
        fn->eraseFromParent();
        new_fn->setName(orig_name);
    }
}

void verify_xir_or_error(const xir::Module *module,
                         luisa::string_view stage) noexcept {
    auto verification = xir::xir_verify_module(module);
    if (!verification.succeeded()) {
        LUISA_ERROR_WITH_LOCATION(
            "Invalid XIR at fallback {}: {} ({} error(s) total).",
            stage, verification.errors.front().message, verification.errors.size());
    }
}

[[nodiscard]] bool function_contains_debug_break(
    Function function,
    luisa::unordered_set<uint64_t> &visited) noexcept {
    if (!visited.emplace(function.hash()).second) { return false; }
    auto contains_debug_break = false;
    traverse_expressions<false>(
        function.body(),
        [](auto) noexcept {},
        [&](auto statement) noexcept {
            contains_debug_break |=
                statement->tag() == Statement::Tag::DEBUG_BREAK;
        },
        [](auto) noexcept {});
    if (contains_debug_break) { return true; }
    for (auto &&callable : function.custom_callables()) {
        if (function_contains_debug_break(
                callable->function(), visited)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool function_contains_debug_break(
    Function function) noexcept {
    luisa::unordered_set<uint64_t> visited;
    return function_contains_debug_break(function, visited);
}

static constexpr uint64_t fallback_aot_magic = 0x4c55414f544d4441ull;

struct FallbackAotHeader {
    uint64_t magic;
    uint32_t abi;
    uint32_t argument_count;
    uint32_t block_size[3];
    uint32_t enable_fast_math;
    uint32_t reserved;
    uint64_t checksum;
};

struct FallbackAotArgument {
    uint64_t type_hash;
    uint32_t tag;
    uint32_t usage;
    uint64_t type_size;
};

static_assert(sizeof(FallbackAotHeader) == 48u);
static_assert(sizeof(FallbackAotArgument) == 24u);

struct FallbackShaderCacheMetadata {
    uint64_t checksum;
    luisa::string object_name;
    luisa::string metadata_name;
    luisa::string serialized;
    luisa::vector<std::byte> aot;
};

[[nodiscard]] FallbackShaderCacheMetadata make_shader_cache_metadata(
    Function kernel, const ShaderOption &option,
    const llvm::TargetMachine &target_machine) noexcept {
    auto copy_string = [](llvm::StringRef value) noexcept {
        return luisa::string{value.data(), value.size()};
    };
    auto builtin_module = fallback_backend_device_builtin_module();
    auto builtin_hash = luisa::hash64(
        builtin_module.data(), builtin_module.size(),
        luisa::hash64_default_seed);
    auto native_include_hash = luisa::hash64(
        option.native_include.data(), option.native_include.size(),
        luisa::hash64_default_seed);
    auto argument_hash = luisa::hash64_default_seed;
    for (auto argument : kernel.arguments()) {
        argument_hash = luisa::hash_value(
            argument.type()->description(), argument_hash);
        argument_hash = luisa::hash_value(
            luisa::to_underlying(argument.tag()), argument_hash);
        argument_hash = luisa::hash_value(
            luisa::to_underlying(
                kernel.variable_usage(argument.uid())),
            argument_hash);
    }
    auto data_layout =
        target_machine.createDataLayout().getStringRepresentation();
    auto target_triple =
        copy_string(target_machine.getTargetTriple().str());
    auto target_cpu =
        copy_string(target_machine.getTargetCPU());
    auto target_features =
        copy_string(target_machine.getTargetFeatureString());
#ifdef NDEBUG
    static constexpr auto release_build = true;
#else
    static constexpr auto release_build = false;
#endif
    auto body = luisa::format(
        "FALLBACK_CACHE_ABI {}\n"
        "KERNEL_HASH {:016x}\n"
        "ARGUMENT_HASH {:016x}\n"
        "ARGUMENT_COUNT {}\n"
        "BLOCK_SIZE {} {} {}\n"
        "LLVM_VERSION {}.{}.{}\n"
        "TARGET_TRIPLE {}\n"
        "TARGET_CPU {}\n"
        "TARGET_FEATURES {}\n"
        "DATA_LAYOUT {}\n"
        "BUILTIN_HASH {:016x}\n"
        "NATIVE_INCLUDE_HASH {:016x}\n"
        "FAST_MATH {}\n"
        "DEBUG_INFO {}\n"
        "RELEASE_BUILD {}\n"
        "XIR_NORMALIZE_CFG {}\n"
        "XIR_RESTRUCTURE_CFG {}\n"
        "XIR_ELIMINATE_EARLY_RETURN {}\n",
        fallback_shader_cache_abi,
        kernel.hash(),
        argument_hash,
        kernel.arguments().size(),
        kernel.block_size().x,
        kernel.block_size().y,
        kernel.block_size().z,
        LLVM_VERSION_MAJOR,
        LLVM_VERSION_MINOR,
        LLVM_VERSION_PATCH,
        target_triple,
        target_cpu,
        target_features,
        data_layout,
        builtin_hash,
        native_include_hash,
        option.enable_fast_math,
        option.enable_debug_info,
        release_build,
        LUISA_XIR_NORMALIZE_CFG,
        LUISA_XIR_RESTRUCTURE_CFG,
        LUISA_XIR_ELIMINATE_EARLY_RETURN);
    auto checksum = luisa::hash64(
        body.data(), body.size(), luisa::hash64_default_seed);
    auto object_name = luisa::format(
        "kernel_{:016x}.fallback.obj", checksum);
    luisa::vector<std::byte> aot(
        sizeof(FallbackAotHeader) +
        kernel.arguments().size() * sizeof(FallbackAotArgument));
    FallbackAotHeader aot_header{
        .magic = fallback_aot_magic,
        .abi = fallback_shader_cache_abi,
        .argument_count = static_cast<uint32_t>(kernel.arguments().size()),
        .block_size = {kernel.block_size().x, kernel.block_size().y, kernel.block_size().z},
        .enable_fast_math = option.enable_fast_math ? 1u : 0u,
        .reserved = 0u,
        .checksum = checksum,
    };
    std::memcpy(aot.data(), &aot_header, sizeof(aot_header));
    auto argument_index = 0u;
    for (auto argument : kernel.arguments()) {
        FallbackAotArgument aot_argument{
            .type_hash = argument.type()->hash(),
            .tag = luisa::to_underlying(argument.tag()),
            .usage = luisa::to_underlying(kernel.variable_usage(argument.uid())),
            .type_size = argument.tag() == Variable::Tag::LOCAL ? argument.type()->size() : 0u,
        };
        std::memcpy(aot.data() + sizeof(FallbackAotHeader) +
                        argument_index * sizeof(FallbackAotArgument),
                    &aot_argument, sizeof(aot_argument));
        argument_index++;
    }
    return {
        .checksum = checksum,
        .object_name = object_name,
        .metadata_name = luisa::format("{}.metadata", object_name),
        .serialized = luisa::format(
            "CHECKSUM {:016x}\n{}", checksum, body),
        .aot = std::move(aot)};
}

}// namespace

[[nodiscard]] static luisa::half luisa_fallback_asin_f16(luisa::half x) noexcept { return ::half_float::asin(x); }
[[nodiscard]] static float luisa_fallback_asin_f32(float x) noexcept { return std::asin(x); }
[[nodiscard]] static double luisa_fallback_asin_f64(double x) noexcept { return std::asin(x); }

[[nodiscard]] static luisa::half luisa_fallback_acos_f16(luisa::half x) noexcept { return ::half_float::acos(x); }
[[nodiscard]] static float luisa_fallback_acos_f32(float x) noexcept { return std::acos(x); }
[[nodiscard]] static double luisa_fallback_acos_f64(double x) noexcept { return std::acos(x); }

[[nodiscard]] static luisa::half luisa_fallback_atan_f16(luisa::half x) noexcept { return ::half_float::atan(x); }
[[nodiscard]] static float luisa_fallback_atan_f32(float x) noexcept { return std::atan(x); }
[[nodiscard]] static double luisa_fallback_atan_f64(double x) noexcept { return std::atan(x); }

[[nodiscard]] static luisa::half luisa_fallback_atan2_f16(luisa::half a, luisa::half b) noexcept { return ::half_float::atan2(a, b); }
[[nodiscard]] static float luisa_fallback_atan2_f32(float a, float b) noexcept { return std::atan2(a, b); }
[[nodiscard]] static double luisa_fallback_atan2_f64(double a, double b) noexcept { return std::atan2(a, b); }


[[nodiscard]] static FallbackCoroutineArena &luisa_coro_arena() noexcept {
    static thread_local FallbackCoroutineArena arena;
    return arena;
}

static void luisa_coro_reset_counter() noexcept { luisa_coro_arena().reset(); }

[[nodiscard]] static void *luisa_coro_alloc(size_t size) noexcept {
    // No allocations are freed here: codegen marks this helper NoFree.
    // Cached overflow blocks remain pointer-stable until the worker exits.
    return luisa_coro_arena().allocate(size);
}

static void luisa_coro_free(void *ptr) noexcept { /* do nothing */ }

static void *luisa_shared_memory() noexcept {
    alignas(luisa_coro_allocation_alignment) static thread_local std::byte buffer[luisa::compute::fallback::max_shared_memory_size];
    return buffer;
}

static void luisa_fallback_assert(bool condition, const char *message) noexcept {
    if (!condition) { LUISA_ERROR_WITH_LOCATION("Assertion failed: {}.", message); }
}

static thread_local const FallbackShader *current_shader{nullptr};
static thread_local const DeviceInterface::StreamLogCallback *current_device_log_callback{nullptr};
static thread_local const cpu::CPUFloatingPointState *current_host_fp_state{nullptr};

class FallbackShaderEnvironment {
private:
    cpu::ScopedCPUFloatingPointEnvironment _floating_point;
    const FallbackShader *_previous_shader;
    const DeviceInterface::StreamLogCallback *_previous_log_callback;
    const cpu::CPUFloatingPointState *_previous_host_state;

public:
    FallbackShaderEnvironment(const FallbackShader *shader,
                              bool enable_fast_math,
                              const DeviceInterface::StreamLogCallback *log_callback) noexcept
        : _floating_point{enable_fast_math},
          _previous_shader{std::exchange(current_shader, shader)},
          _previous_log_callback{std::exchange(current_device_log_callback, log_callback)},
          _previous_host_state{std::exchange(current_host_fp_state, _floating_point.saved_state())} {}

    ~FallbackShaderEnvironment() noexcept {
        current_shader = _previous_shader;
        current_device_log_callback = _previous_log_callback;
        current_host_fp_state = _previous_host_state;
    }

    FallbackShaderEnvironment(const FallbackShaderEnvironment &) = delete;
    FallbackShaderEnvironment &operator=(const FallbackShaderEnvironment &) = delete;
};

static void luisa_fallback_cpu_custom(
    uint64_t callback, uint64_t user_data, void *arg) noexcept {
    cpu::ScopedCPUFloatingPointEnvironment host_environment{current_host_fp_state};
    using Callback = void (*)(void *, void *);
    reinterpret_cast<Callback>(static_cast<uintptr_t>(callback))(
        reinterpret_cast<void *>(static_cast<uintptr_t>(user_data)), arg);
}

static void luisa_fallback_debug_break(
    xir::DebugBreakInst::Callback callback, void *data,
    xir::DebugBreakInst::Evaluate evaluate) noexcept {
    cpu::ScopedCPUFloatingPointEnvironment host_environment{current_host_fp_state};
    callback(data, evaluate);
}

static void luisa_fallback_print(size_t fmt_id, const std::byte *args) noexcept {
    // Formatting and user callbacks are host work, not shader arithmetic.
    cpu::ScopedCPUFloatingPointEnvironment host_environment{current_host_fp_state};
    LUISA_ASSERT(current_shader != nullptr, "Missing active fallback shader in print callback.");
    static thread_local luisa::string scratch;
    scratch.clear();
    auto formatter = current_shader->print_formatter(fmt_id);
    (*formatter)(scratch, {args, formatter->size()});
    if (current_device_log_callback) {
        (*current_device_log_callback)(scratch);
    } else {
        LUISA_INFO("[DEVICE] {}", scratch);
    }
}

struct FallbackShaderLaunchConfig {
    uint3 block_id;
    uint3 dispatch_size;
    uint3 block_size;
    uint kernel_id;
};

static void fallback_define_common_symbols(::llvm::orc::LLJIT &jit) noexcept {
    llvm::orc::SymbolMap symbol_map{};
    auto map_symbol = [&symbol_map, &jit]<typename T>(const char *name, T *function) noexcept {
        auto address = llvm::orc::ExecutorAddr::fromPtr(function);
        auto symbol = llvm::orc::ExecutorSymbolDef{address, llvm::JITSymbolFlags::Callable};
        symbol_map.try_emplace(jit.mangleAndIntern(name), symbol);
    };

#include "fallback_device_api_map_symbols.generated.inl.h"

    map_symbol("exp10f", +[](float x) noexcept {
        return static_cast<float>(std::pow(10.0, static_cast<double>(x)));
    });
    map_symbol("exp10", +[](double x) noexcept { return std::pow(10.0, x); });
    map_symbol("luisa.asin.f16", &luisa_fallback_asin_f16);
    map_symbol("luisa.asin.f32", &luisa_fallback_asin_f32);
    map_symbol("luisa.asin.f64", &luisa_fallback_asin_f64);
    map_symbol("luisa.acos.f16", &luisa_fallback_acos_f16);
    map_symbol("luisa.acos.f32", &luisa_fallback_acos_f32);
    map_symbol("luisa.acos.f64", &luisa_fallback_acos_f64);
    map_symbol("luisa.atan.f16", &luisa_fallback_atan_f16);
    map_symbol("luisa.atan.f32", &luisa_fallback_atan_f32);
    map_symbol("luisa.atan.f64", &luisa_fallback_atan_f64);
    map_symbol("luisa.atan2.f16", &luisa_fallback_atan2_f16);
    map_symbol("luisa.atan2.f32", &luisa_fallback_atan2_f32);
    map_symbol("luisa.atan2.f64", &luisa_fallback_atan2_f64);
    map_symbol("luisa.coro.alloc", &luisa_coro_alloc);
    map_symbol("luisa.coro.free", &luisa_coro_free);
    map_symbol("luisa.shared.memory", &luisa_shared_memory);
    map_symbol("luisa.assert", &luisa_fallback_assert);
    map_symbol("luisa_cpu_custom", &luisa_fallback_cpu_custom);
    map_symbol("luisa.debug.break.invoke", &luisa_fallback_debug_break);
    if (auto error = jit.getMainJITDylib().define(
            llvm::orc::absoluteSymbols(std::move(symbol_map)))) {
        auto message = llvm::toString(std::move(error));
        LUISA_ERROR_WITH_LOCATION(
            "Failed to define fallback JIT symbols: {}.", message);
    }
}

[[nodiscard]] static FallbackShader::kernel_entry_t *fallback_lookup_kernel_entry(::llvm::orc::LLJIT &jit) noexcept {
    auto address = jit.lookup("kernel.main");
    if (!address) {
        auto message = llvm::toString(address.takeError());
        LUISA_WARNING_WITH_LOCATION(
            "Fallback JIT kernel lookup failed: {}.", message);
        return nullptr;
    }
    return address->toPtr<FallbackShader::kernel_entry_t>();
}

FallbackShader::FallbackShader(FallbackDevice *device, const ShaderOption &option, Function kernel) noexcept
    : _enable_fast_math{option.enable_fast_math} {

    _initialize_target_machine_jit(option);

    _block_size = kernel.block_size();
    _build_bound_arguments(kernel.bound_arguments());
    _argument_usages.reserve(kernel.arguments().size());
    _argument_types.reserve(kernel.arguments().size());
    for (auto arg : kernel.arguments()) {
        _argument_usages.emplace_back(kernel.variable_usage(arg.uid()));
        _argument_types.emplace_back(arg.type());
    }

    // Compute the dispatch argument layout before trying the cache. Bound
    // resource handles and uniform values are intentionally absent from the
    // cache key: they are encoded into this buffer for each dispatch.
    _argument_buffer_size = 0u;
    static constexpr auto argument_alignment = 16u;
    for (auto arg : kernel.arguments()) {
        switch (arg.tag()) {
            case Variable::Tag::LOCAL: {
                _argument_buffer_size += arg.type()->size();
                _argument_buffer_size = luisa::align(
                    _argument_buffer_size, argument_alignment);
                break;
            }
            case Variable::Tag::BUFFER: {
                _argument_buffer_size += sizeof(FallbackBufferView);
                _argument_buffer_size = luisa::align(
                    _argument_buffer_size, argument_alignment);
                break;
            }
            case Variable::Tag::TEXTURE: {
                _argument_buffer_size += sizeof(FallbackTextureView);
                _argument_buffer_size = luisa::align(
                    _argument_buffer_size, argument_alignment);
                break;
            }
            case Variable::Tag::BINDLESS_ARRAY: {
                _argument_buffer_size += sizeof(FallbackBindlessArray *);
                _argument_buffer_size = luisa::align(
                    _argument_buffer_size, argument_alignment);
                break;
            }
            case Variable::Tag::ACCEL: {
                _argument_buffer_size += sizeof(FallbackAccel *);
                _argument_buffer_size = luisa::align(
                    _argument_buffer_size, argument_alignment);
                break;
            }
            default: LUISA_ERROR_WITH_LOCATION("Unsupported argument type.");
        }
    }

    fallback_define_common_symbols(*_jit);

    auto define_codegen_symbols =
        [&](const FallbackCodeGenFeedback &feedback) noexcept {
            llvm::orc::SymbolMap symbol_map{};
            auto map_symbol = [
                                  jit = _jit.get(),
                                  &symbol_map]<typename T>(
                                  const char *name, T *function) noexcept {
                auto address =
                    llvm::orc::ExecutorAddr::fromPtr(function);
                auto symbol = llvm::orc::ExecutorSymbolDef{
                    address, llvm::JITSymbolFlags::Callable};
                symbol_map.try_emplace(
                    jit->mangleAndIntern(name), symbol);
            };

            if (!feedback.print_inst_map.empty()) {
                _print_formatters.reserve(
                    feedback.print_inst_map.size());
                for (auto format_id = 0u;
                     format_id < feedback.print_inst_map.size();
                     format_id++) {
                    auto &&[print_inst, llvm_symbol] =
                        feedback.print_inst_map[format_id];
                    map_symbol(
                        llvm_symbol.c_str(),
                        &luisa_fallback_print);
                    LUISA_INFO(
                        "Mapping print instruction #{}: \"{}\" -> {}",
                        format_id, print_inst->format(), llvm_symbol);
                    llvm::SmallVector<const Type *, 8u> argument_types;
                    for (auto operand : print_inst->operand_uses()) {
                        argument_types.emplace_back(
                            operand->value()->type());
                    }
                    auto argument_pack_type =
                        Type::structure(16u, argument_types);
                    _print_formatters.emplace_back(
                        luisa::make_unique<ShaderPrintFormatter>(
                            print_inst->format(),
                            argument_pack_type, false));
                }
            }
            for (auto &&[callback, llvm_symbol] :
                 feedback.debug_callback_map) {
                map_symbol(llvm_symbol.c_str(), callback);
                LUISA_INFO(
                    "Mapping debug callback: {} -> {}",
                    reinterpret_cast<void *>(callback), llvm_symbol);
            }
            if (!symbol_map.empty()) {
                if (auto error =
                        _jit->getMainJITDylib().define(
                            llvm::orc::absoluteSymbols(
                                std::move(symbol_map)))) {
                    auto message = llvm::toString(std::move(error));
                    LUISA_ERROR_WITH_LOCATION(
                        "Failed to define fallback shader-specific "
                        "JIT symbols: {}.",
                        message);
                }
            }
        };

    auto has_debug_break = function_contains_debug_break(kernel);
    auto has_cpu_custom = kernel.requires_cpu_custom_op();
    if (option.compile_only) {
        LUISA_ASSERT(!option.name.empty(),
                     "Fallback compile-only shader requires a non-empty output name.");
        LUISA_ASSERT(kernel.bound_arguments().empty() &&
                         !kernel.requires_printing() && !has_debug_break && !has_cpu_custom,
                     "Fallback AOT currently requires an unbound kernel without printing, debug callbacks, or process-local host closures.");
    }
    auto cache_enabled =
        option.enable_cache &&
        option.name.empty() &&
        !kernel.requires_printing() &&
        !has_debug_break &&
        !has_cpu_custom &&
        !LUISA_SHOULD_DUMP_XIR &&
        !LUISA_SHOULD_DUMP_LLVM_IR &&
        !LUISA_SHOULD_DUMP_ASM &&
        device->binary_io() != nullptr;
    auto cache_metadata = make_shader_cache_metadata(
        kernel, option, *_target_machine);
    auto object_enabled = cache_enabled || option.compile_only;

    if (cache_enabled) {
        Clock cache_clock;
        auto metadata_stream = device->binary_io()->read_shader_cache(
            cache_metadata.metadata_name);
        auto object_stream = device->binary_io()->read_shader_cache(
            cache_metadata.object_name);
        auto metadata_matches = false;
        if (metadata_stream != nullptr &&
            metadata_stream->length() ==
                cache_metadata.serialized.size()) {
            luisa::string serialized;
            serialized.resize(metadata_stream->length());
            metadata_stream->read(luisa::span{
                reinterpret_cast<std::byte *>(serialized.data()),
                serialized.size()});
            metadata_matches =
                serialized == cache_metadata.serialized;
        }
        if (metadata_matches &&
            object_stream != nullptr &&
            object_stream->length() != 0u) {
            auto object = object_stream->read(
                object_stream->length());
            auto object_buffer =
                llvm::MemoryBuffer::getMemBufferCopy(
                    llvm::StringRef{
                        reinterpret_cast<const char *>(object.data()),
                        object.size()},
                    cache_metadata.object_name.c_str());
            if (auto error =
                    _jit->addObjectFile(std::move(object_buffer))) {
                auto message = llvm::toString(std::move(error));
                LUISA_WARNING_WITH_LOCATION(
                    "Fallback shader cache object '{}' is invalid: {}. "
                    "The shader will be recompiled.",
                    cache_metadata.object_name, message);
            } else if ((_kernel_entry = fallback_lookup_kernel_entry(*_jit)) != nullptr) {
                LUISA_VERBOSE(
                    "Fallback shader cache hit '{}' in {} ms.",
                    cache_metadata.object_name,
                    cache_clock.toc());
                return;
            }
            _initialize_target_machine_jit(option);
            fallback_define_common_symbols(*_jit);
        } else {
            LUISA_VERBOSE(
                "Fallback shader cache miss '{}'.",
                cache_metadata.object_name);
        }
    } else if (option.enable_cache) {
            LUISA_VERBOSE(
            "Fallback shader cache disabled for kernel {:016x} "
            "(named={}, printing={}, debug_break={}, cpu_custom={}, dumping={}).",

                kernel.hash(), !option.name.empty(),
                kernel.requires_printing(), has_debug_break, has_cpu_custom,

            LUISA_SHOULD_DUMP_XIR ||
                LUISA_SHOULD_DUMP_LLVM_IR ||
                LUISA_SHOULD_DUMP_ASM);
    }

    LUISA_VERBOSE(
        "======= Fallback Backend JIT Shader Compilation =======");

    Clock translate_clk;
    xir::AST2XIRConfig xir_config{};
    xir_config.lower_cpu_custom_ops = true;
    auto xir_module = xir::ast_to_xir_translate(kernel, xir_config);
    xir_module->set_name(luisa::format("kernel_{:016x}", kernel.hash()));
    if (!option.name.empty()) { xir_module->set_location(option.name); }
    verify_xir_or_error(xir_module.get(), "AST translation");
    LUISA_VERBOSE("AST to XIR translation done in {} ms.", translate_clk.toc());

    auto inline_ray_query_info =
        xir::reconstruct_ray_query_loop_pass_run_on_module(
            xir_module.get());
    if (!inline_ray_query_info.succeeded()) {
        LUISA_ERROR_WITH_LOCATION(
            "Fallback XIR rejected {} malformed explicit ray-query loop(s).",
            inline_ray_query_info.error_count);
    }
    verify_xir_or_error(xir_module.get(), "explicit ray-query reconstruction");

    if (kernel.requires_autodiff()) {
        auto inline_info = xir::inline_all_pass_run_on_module(xir_module.get());
        auto autodiff_info = xir::autodiff_pass_run_on_module(xir_module.get());
        LUISA_VERBOSE(
            "Fallback XIR AutoDiff lowering: inlined {} call(s), transformed {} "
            "scope(s), removed {} instruction(s).",
            inline_info.inlined_call_count,
            autodiff_info.transformed_scope_count,
            autodiff_info.removed_instruction_count);
        verify_xir_or_error(xir_module.get(), "AutoDiff lowering");
    }

    // dump for debugging
    if (LUISA_SHOULD_DUMP_XIR) {
        auto filename = luisa::format("kernel.{:016x}.xir", kernel.hash());
        std::ofstream f{filename.c_str()};
        f << xir::xir_to_text_translate(xir_module.get(), true);
    }

    xir::PassPipeline pre_cfg;
    pre_cfg.add("dce", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    pre_cfg.add("local-store-forward", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::local_store_forward_pass_run_on_module(m, &r);
        return i.removed_load_count > 0u;
    });
    pre_cfg.add("local-load-elimination", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::local_load_elimination_pass_run_on_module(m, &r);
        return i.removed_load_count > 0u;
    });
    pre_cfg.add("dce", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    // pre_cfg.add("promote-ref-arg", [](xir::Module *m, xir::PassReport &r) {
    //     auto i = xir::promote_ref_arg_pass_run_on_module(m, &r);
    //     return i.promoted_ref_arg_count > 0u;
    // });
    if (LUISA_XIR_ELIMINATE_EARLY_RETURN) {
        pre_cfg.add("early-return-elimination", [](xir::Module *m, xir::PassReport &r) {
            auto i = xir::early_return_elimination_pass_run_on_module(m, &r);
            return i.removed_return_count > 0u;
        });
    }
    pre_cfg.add("mem2reg", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::mem2reg_pass_run_on_module(m, &r);
        return i.changed();
    });
    pre_cfg.add("dce", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    if (option.enable_fast_math) {
        pre_cfg.add("fast-math-simplify", [](xir::Module *m, xir::PassReport &r) {
            auto i = xir::fast_math_simplify_pass_run_on_module(
                m, {.enable_fast_math = true}, &r);
            return i.changed();
        });
        pre_cfg.add("fast-math-dce", [](xir::Module *m, xir::PassReport &r) {
            auto i = xir::dce_pass_run_on_module(m, &r);
            return i.changed();
        });
    }
    auto pre_cfg_stats = pre_cfg.run(xir_module.get());
    pre_cfg_stats.log("Fallback backend pre-CFG optimization");
    if (LUISA_SHOULD_DUMP_XIR) {
        auto filename = luisa::format("kernel.{:016x}.opt.xir", kernel.hash());
        std::ofstream f{filename.c_str()};
        f << xir::xir_to_text_translate(xir_module.get(), true);
    }
    xir::PassPipeline cfg;
    cfg.add("lower-ray-query-to-pipeline", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::lower_ray_query_to_pipeline_pass_run_on_module(
            m, &r);
        if (!i.succeeded()) {
            LUISA_ERROR_WITH_LOCATION(
                "Fallback XIR ray-query lowering rejected {} loop(s).",
                i.error_count);
        }
        return i.lowered_loop_count > 0u;
    });
    if (LUISA_XIR_NORMALIZE_CFG) {
        cfg.add("destructure-cfg", [](xir::Module *m, xir::PassReport &r) {
            auto i = xir::destructure_cfg_pass_run_on_module(m, &r);
            if (!i.succeeded()) {
                LUISA_ERROR_WITH_LOCATION(
                    "Fallback XIR destructuring failed (errors={}, leaked_blocks={}).",
                    i.error_count, i.leaked_block_count);
            }
            return i.changed();
        });
        cfg.add("simplify-cfg", [](xir::Module *m, xir::PassReport &r) {
            auto i = xir::simplify_cfg_pass_run_on_module(m, &r);
            return i.changed();
        });
        if (LUISA_XIR_RESTRUCTURE_CFG) {
            cfg.add("restructure-cfg", [](xir::Module *m, xir::PassReport &r) {
                auto i = xir::restructure_cfg_pass_run_on_module(m, &r);
                if (!i.succeeded()) {
                    LUISA_ERROR_WITH_LOCATION(
                        "Fallback XIR restructuring failed (irreducible={}, unstructured={}, invalid={}, iteration_limit={}).",
                        i.irreducible_region_count, i.unstructured_branch_count,
                        i.invalid_construct_count, i.iteration_limit_count);
                }
                return i.changed();
            });
        }
    }
    auto cfg_stats = cfg.run(xir_module.get());
    verify_xir_or_error(xir_module.get(), "codegen handoff");
    cfg_stats.log("Fallback backend CFG normalization");
    if (LUISA_XIR_NORMALIZE_CFG && LUISA_SHOULD_DUMP_XIR) {
        auto filename = luisa::format("kernel.{:016x}.norm.xir", kernel.hash());
        std::ofstream f{filename.c_str()};
        f << xir::xir_to_text_translate(xir_module.get(), true);
    }

    // dump for debugging
    if (LUISA_SHOULD_DUMP_XIR) {
        auto filename = luisa::format("kernel.{:016x}.opt.rq.xir", kernel.hash());
        std::ofstream f{filename.c_str()};
        f << xir::xir_to_text_translate(xir_module.get(), true);
    }

    auto llvm_ctx = std::make_unique<llvm::LLVMContext>();
    auto builtin_module = fallback_backend_device_builtin_module();
    llvm::SMDiagnostic parse_error;
    auto llvm_module = llvm::parseIR(llvm::MemoryBufferRef{builtin_module, ""}, parse_error, *llvm_ctx);
    if (!llvm_module) {
        LUISA_ERROR_WITH_LOCATION("Failed to generate LLVM IR: {}.",
                                  luisa::string_view{parse_error.getMessage()});
    }

    Clock codegen_clk;
    auto codegen_feedback = luisa_fallback_backend_codegen(
        *llvm_ctx, llvm_module.get(), xir_module.get(),
        option.enable_fast_math);
    LUISA_VERBOSE("XIR to LLVM IR code generation done in {} ms.", codegen_clk.toc());

    if (llvm::verifyModule(*llvm_module, &llvm::errs())) {
        auto filename = luisa::format("kernel.{:016x}.err.ll", kernel.hash());
        std::error_code ec;
        llvm::raw_fd_ostream ofs{llvm::StringRef{filename}, ec};
        if (ec) {
            LUISA_ERROR_WITH_LOCATION("LLVM module verification failed. Failed to open file for dumping LLVM IR: {}.", ec.message());
        }
        llvm_module->print(ofs, nullptr, false, true);
        LUISA_ERROR_WITH_LOCATION("LLVM module verification failed. IR dumped to '{}'.", filename);
    }

    define_codegen_symbols(codegen_feedback);

    llvm_module->setDataLayout(_target_machine->createDataLayout());
#if LLVM_VERSION_MAJOR >= 21
    llvm_module->setTargetTriple(_target_machine->getTargetTriple());
#else
    llvm_module->setTargetTriple(_target_machine->getTargetTriple().str());
#endif

    std::size_t largest_function_instruction_count = 0u;
    for (const auto &function : *llvm_module) {
        if (!function.isDeclaration()) {
            largest_function_instruction_count = std::max<std::size_t>(
                largest_function_instruction_count,
                function.getInstructionCount());
        }
    }
    for (auto &function : *llvm_module) {
        apply_fallback_math_function_options(function, option.enable_fast_math);
        if (!function.isDeclaration() &&
            function.hasLocalLinkage() &&
            !function.hasFnAttribute(::llvm::Attribute::NoInline) &&
            !function.hasFnAttribute(::llvm::Attribute::AlwaysInline) &&
            !function.hasFnAttribute("luisa.cpu.native_math")) {
            const bool is_generated_callable =
                function.hasFnAttribute("luisa.fallback.generated_callable");
            if (!is_generated_callable) {
                if (function.getInstructionCount() <= 96u) {
                    function.addFnAttr(::llvm::Attribute::InlineHint);
                }
            } else if (function.getInstructionCount() <= 240u) {
                // Only boost true leaf callables (e.g. cycles_signed_noise_3d)
                // that do not call other generated callables, avoiding exponential
                // transitive code bloat in multi-shader modules.
                bool calls_generated_callable = false;
                for (const auto &bb : function) {
                    for (const auto &inst : bb) {
                        if (const auto *cb = ::llvm::dyn_cast<::llvm::CallBase>(&inst)) {
                            if (const auto *callee = cb->getCalledFunction();
                                callee != nullptr &&
                                callee->hasFnAttribute("luisa.fallback.generated_callable")) {
                                calls_generated_callable = true;
                                break;
                            }
                        }
                    }
                    if (calls_generated_callable) { break; }
                }
                if (!calls_generated_callable) {
                    function.addFnAttr(::llvm::Attribute::InlineHint);
                }
            }
        }
    }

    if (LUISA_SHOULD_DUMP_LLVM_IR) {
        auto filename = luisa::format("kernel.{:016x}.ll", kernel.hash());
        std::error_code ec;
        llvm::raw_fd_ostream ofs{llvm::StringRef{filename}, ec};
        if (ec) {
            LUISA_WARNING_WITH_LOCATION("Failed to open file for dumping LLVM IR: {}.", ec.message());
        } else {
            llvm_module->print(ofs, nullptr, false, true);
        }
    }

    // optimize
    ::llvm::LoopAnalysisManager LAM;
    ::llvm::FunctionAnalysisManager FAM;
    ::llvm::CGSCCAnalysisManager CGAM;
    ::llvm::ModuleAnalysisManager MAM;
    ::llvm::PipelineTuningOptions PTO;
    // LLVM's O3 pipeline has superlinear compile-time behavior on very large
    // generated dispatch functions (notably in SROA and SLP vectorization).
    // Keep it for normal kernels, but use the minimal O0 pipeline once a
    // single function is large enough that optimization time and memory
    // dominate execution-time savings. Keep the IR pipeline at O0, but retain
    // the O1 machine-code pipeline: LLVM's x86 O0 code generator can fold
    // four-byte-aligned scalar spill slots into aligned vector loads in very
    // large functions. O1 uses SelectionDAG with the optimizing register
    // allocator while avoiding the superlinear IR transforms above.
    constexpr std::size_t full_o3_instruction_limit = 250'000u;
    const auto use_bounded_o2 =
        largest_function_instruction_count > full_o3_instruction_limit &&
        largest_function_instruction_count <=
            LUISA_FALLBACK_OPTIMIZATION_INSTRUCTION_LIMIT;
    const auto use_minimal_optimization =
        largest_function_instruction_count >
        LUISA_FALLBACK_OPTIMIZATION_INSTRUCTION_LIMIT;
    if (use_minimal_optimization) {
        LUISA_WARNING_WITH_LOCATION(
            "Fallback LLVM function has {} instructions; using the linear "
            "SSA IR pipeline and O1 machine-code generation above the "
            "{}-instruction scalability limit.",
            largest_function_instruction_count,
            LUISA_FALLBACK_OPTIMIZATION_INSTRUCTION_LIMIT);
        _target_machine->setOptLevel(::llvm::CodeGenOptLevel::Less);
    }
    PTO.LoopInterleaving = !use_minimal_optimization;
#if LLVM_VERSION_MAJOR >= 21
    PTO.LoopInterchange = !use_bounded_o2 && !use_minimal_optimization;
#endif
    PTO.LoopVectorization = !use_bounded_o2 && !use_minimal_optimization;
    PTO.SLPVectorization = !use_bounded_o2 && !use_minimal_optimization;
    PTO.LoopUnrolling = !use_bounded_o2 && !use_minimal_optimization;
#if LLVM_VERSION_MAJOR >= 23
    // LLVM 23 MergeFunctionsPass copies Function-only denormal_fpenv onto its
    // generated thunk CallInst, which fails LLVM module verification.
    PTO.MergeFunctions = false;
#else
    PTO.MergeFunctions = true;
#endif
    auto PB = luisa::compute::detail::make_llvm_pass_builder(
        llvm_module->getContext(), _target_machine.get(), PTO);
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
    Clock clk;
    clk.tic();
    ::llvm::ModulePassManager MPM;
    if (use_minimal_optimization) {
        MPM.addPass(::llvm::AlwaysInlinerPass{});
        ::llvm::FunctionPassManager FPM;
        FPM.addPass(::llvm::PromotePass{});
        FPM.addPass(::llvm::EarlyCSEPass{/*UseMemorySSA=*/false});
        FPM.addPass(::llvm::SimplifyCFGPass{});
        MPM.addPass(::llvm::createModuleToFunctionPassAdaptor(std::move(FPM)));
    } else if (use_bounded_o2) {
        MPM = PB.buildPerModuleDefaultPipeline(::llvm::OptimizationLevel::O2);
    } else {
        MPM = PB.buildPerModuleDefaultPipeline(::llvm::OptimizationLevel::O3);
    }
    run_with_compiler_stack([&]() noexcept {
        MPM.run(*llvm_module, MAM);
    });
    normalize_internal_non_pow2_vector_abi(*llvm_module);

    LUISA_VERBOSE("Optimized LLVM module in {} ms.", clk.toc());
    if (::llvm::verifyModule(*llvm_module, &::llvm::errs())) {
        LUISA_ERROR_WITH_LOCATION("Failed to verify module.");
    }

    if (LUISA_SHOULD_DUMP_LLVM_IR) {
        auto filename = luisa::format("kernel.{:016x}.opt.ll", kernel.hash());
        std::error_code ec;
        llvm::raw_fd_ostream ofs{llvm::StringRef{filename}, ec};
        if (ec) {
            LUISA_WARNING_WITH_LOCATION("Failed to open file for dumping optimized LLVM IR: {}.", ec.message());
        } else {
            llvm_module->print(ofs, nullptr, false, true);
        }
    }

    if (LUISA_SHOULD_DUMP_ASM) {
        auto asm_name = luisa::format("kernel.{:016x}.s", kernel.hash());
        std::error_code ec;
        llvm::raw_fd_ostream ofs{llvm::StringRef{asm_name}, ec};
        if (ec) {
            LUISA_WARNING_WITH_LOCATION("Failed to open file for dumping assembly: {}.", ec.message());
        } else {
            llvm::legacy::PassManager pass;
            if (_target_machine->addPassesToEmitFile(pass, ofs, nullptr, llvm::CodeGenFileType::AssemblyFile)) {
                LUISA_ERROR_WITH_LOCATION("TheTargetMachine can't emit a file of this type");
            }
            pass.run(*llvm_module);
        }
    }

    // Persist the fully optimized, host-specific relocatable object. This is
    // the first representation that skips all expensive work on a cache hit:
    // AST-to-XIR, XIR passes, LLVM IR generation, O3, and machine codegen.
    if (object_enabled) {
        Clock object_clock;
        llvm::SmallVector<char, 0u> object_code;
        llvm::raw_svector_ostream object_stream{object_code};
        llvm::legacy::PassManager object_pass;
        if (_target_machine->addPassesToEmitFile(
                object_pass, object_stream, nullptr,
                llvm::CodeGenFileType::ObjectFile)) {
            LUISA_ERROR_WITH_LOCATION(
                "Fallback target machine cannot emit object files.");
        }
        run_with_compiler_stack([&]() noexcept {
            object_pass.run(*llvm_module);
        });
        LUISA_VERBOSE(
            "Fallback machine object generated in {} ms ({} bytes).",
            object_clock.toc(), object_code.size());
        luisa::span<const std::byte> object_bytes{
            reinterpret_cast<const std::byte *>(object_code.data()),
            object_code.size()};
        if (cache_enabled) {
            static_cast<void>(
                device->binary_io()->write_shader_cache(
                    cache_metadata.object_name, object_bytes));
            luisa::span<const std::byte> metadata_bytes{
                reinterpret_cast<const std::byte *>(
                    cache_metadata.serialized.data()),
                cache_metadata.serialized.size()};
            // Metadata is written last. A partial object write therefore cannot
            // become a valid cache hit.
            static_cast<void>(
                device->binary_io()->write_shader_cache(
                    cache_metadata.metadata_name, metadata_bytes));
        } else {
            static_cast<void>(
                device->binary_io()->write_shader_bytecode(
                    option.name, object_bytes));
            // Publish the type/usage metadata after the complete object.
            static_cast<void>(
                device->binary_io()->write_shader_bytecode(
                    luisa::format("{}.metadata", option.name),
                    luisa::span<const std::byte>{cache_metadata.aot}));
        }
        auto object_buffer =
            llvm::MemoryBuffer::getMemBufferCopy(
                llvm::StringRef{
                    object_code.data(), object_code.size()},
                cache_metadata.object_name.c_str());
        if (auto error =
                _jit->addObjectFile(std::move(object_buffer))) {
            auto message = llvm::toString(std::move(error));
            LUISA_ERROR_WITH_LOCATION(
                "Failed to add fallback machine object '{}': {}.",
                cache_metadata.object_name, message);
        }
    } else {
        auto module = llvm::orc::ThreadSafeModule(
            std::move(llvm_module), std::move(llvm_ctx));
        if (auto error = _jit->addIRModule(std::move(module))) {
            auto message = llvm::toString(std::move(error));
            LUISA_ERROR_WITH_LOCATION(
                "Failed to add fallback LLVM IR module: {}.",
                message);
        }
    }
    bool entry_found = false;
    run_with_compiler_stack([&]() noexcept {
        _kernel_entry = fallback_lookup_kernel_entry(*_jit);
        entry_found = _kernel_entry != nullptr;
    });
    LUISA_ASSERT(
        entry_found, "Fallback JIT compilation failed.");
}

FallbackShader::FallbackShader(FallbackDevice *device, luisa::string_view name,
                               luisa::span<const Type *const> arg_types) noexcept
    : _name{name} {
    auto *io = device->binary_io();
    if (io == nullptr) {
        LUISA_WARNING_WITH_LOCATION("Fallback AOT loading requires a binary IO interface.");
        return;
    }
    auto metadata_name = luisa::format("{}.metadata", name);
    auto metadata_stream = io->read_shader_bytecode(metadata_name);
    if (metadata_stream == nullptr) {
        LUISA_WARNING_WITH_LOCATION("Fallback AOT metadata '{}' is unavailable.", metadata_name);
        return;
    }
    auto metadata = metadata_stream->read(metadata_stream->length());
    if (metadata.size() < sizeof(FallbackAotHeader)) {
        LUISA_WARNING_WITH_LOCATION("Fallback AOT metadata '{}' is truncated.", metadata_name);
        return;
    }
    FallbackAotHeader header{};
    std::memcpy(&header, metadata.data(), sizeof(header));
    auto expected_size = sizeof(FallbackAotHeader) +
                         static_cast<size_t>(header.argument_count) * sizeof(FallbackAotArgument);
    if (header.magic != fallback_aot_magic ||
        header.abi != fallback_shader_cache_abi ||
        header.argument_count != arg_types.size() ||
        metadata.size() != expected_size) {
        LUISA_WARNING_WITH_LOCATION(
            "Fallback AOT metadata '{}' has an incompatible ABI or argument signature.",
            metadata_name);
        return;
    }
    _enable_fast_math = header.enable_fast_math != 0u;
    ShaderOption target_option{.enable_fast_math = _enable_fast_math};
    _initialize_target_machine_jit(target_option);
    fallback_define_common_symbols(*_jit);
    _block_size = make_uint3(header.block_size[0], header.block_size[1], header.block_size[2]);
    static constexpr auto argument_alignment = 16u;
    _argument_usages.reserve(header.argument_count);
    _argument_types.reserve(header.argument_count);
    for (auto i = 0u; i < header.argument_count; i++) {
        FallbackAotArgument argument{};
        std::memcpy(&argument,
                    metadata.data() + sizeof(FallbackAotHeader) +
                        static_cast<size_t>(i) * sizeof(FallbackAotArgument),
                    sizeof(argument));
        if (arg_types[i] == nullptr || arg_types[i]->hash() != argument.type_hash) {
            LUISA_WARNING_WITH_LOCATION(
                "Fallback AOT argument {} in '{}' does not match the load signature.",
                i, metadata_name);
            _kernel_entry = nullptr;
            return;
        }
        _argument_usages.emplace_back(static_cast<Usage>(argument.usage));
        _argument_types.emplace_back(arg_types[i]);
        switch (static_cast<Variable::Tag>(argument.tag)) {
            case Variable::Tag::LOCAL: _argument_buffer_size += argument.type_size; break;
            case Variable::Tag::BUFFER: _argument_buffer_size += sizeof(FallbackBufferView); break;
            case Variable::Tag::TEXTURE: _argument_buffer_size += sizeof(FallbackTextureView); break;
            case Variable::Tag::BINDLESS_ARRAY: _argument_buffer_size += sizeof(FallbackBindlessArray *); break;
            case Variable::Tag::ACCEL: _argument_buffer_size += sizeof(FallbackAccel *); break;
            default:
                LUISA_WARNING_WITH_LOCATION(
                    "Fallback AOT argument {} in '{}' has an invalid tag.", i, metadata_name);
                return;
        }
        _argument_buffer_size = luisa::align(_argument_buffer_size, argument_alignment);
    }
    auto object_name = luisa::string{name};
    auto object_stream = io->read_shader_bytecode(object_name);
    if (object_stream == nullptr || object_stream->length() == 0u) {
        LUISA_WARNING_WITH_LOCATION("Fallback AOT object '{}' is unavailable or empty.", object_name);
        _kernel_entry = nullptr;
        return;
    }
    auto object = object_stream->read(object_stream->length());
    auto object_buffer = llvm::MemoryBuffer::getMemBufferCopy(
        llvm::StringRef{reinterpret_cast<const char *>(object.data()), object.size()},
        object_name.c_str());
    if (auto error = _jit->addObjectFile(std::move(object_buffer))) {
        auto message = llvm::toString(std::move(error));
        LUISA_WARNING_WITH_LOCATION(
            "Fallback AOT object '{}' could not be loaded: {}.", object_name, message);
        return;
    }
    _kernel_entry = fallback_lookup_kernel_entry(*_jit);
}

class FallbackShaderDispatchBuffer {

public:
    struct alignas(16) Config {
        FallbackShader::kernel_entry_t *kernel{};
        std::array<uint, 3> dispatch_size;
        std::array<uint, 3> block_size;
    };

private:
    static constexpr auto argument_buffer_offset = sizeof(Config);// grid size
    std::byte *_data;

public:
    explicit FallbackShaderDispatchBuffer(size_t size) noexcept
        : _data{luisa::allocate_with_allocator<std::byte>(argument_buffer_offset + size)} {}
    ~FallbackShaderDispatchBuffer() noexcept {
        if (_data != nullptr) {
            luisa::deallocate_with_allocator(_data);
        }
    }
    FallbackShaderDispatchBuffer(FallbackShaderDispatchBuffer &&other) noexcept
        : _data{std::exchange(other._data, nullptr)} {}
    FallbackShaderDispatchBuffer(const FallbackShaderDispatchBuffer &) = delete;
    FallbackShaderDispatchBuffer &operator=(FallbackShaderDispatchBuffer &&) noexcept = delete;
    FallbackShaderDispatchBuffer &operator=(const FallbackShaderDispatchBuffer &) = delete;
    [[nodiscard]] auto argument_buffer() noexcept { return _data + argument_buffer_offset; }
    [[nodiscard]] auto argument_buffer() const noexcept { return const_cast<FallbackShaderDispatchBuffer *>(this)->argument_buffer(); }
    [[nodiscard]] auto config() noexcept { return reinterpret_cast<Config *>(_data); }
    [[nodiscard]] auto config() const noexcept { return const_cast<FallbackShaderDispatchBuffer *>(this)->config(); }
};

void FallbackShader::dispatch(FallbackCommandQueue *queue, luisa::unique_ptr<ShaderDispatchCommand> command) noexcept {
    if (command->is_indirect()) {
        // The command stream is encoded on the host while earlier shader tasks
        // may still be running. Indirect records are host-memory too, so reading
        // them without a fence observes stale count/size fields. Drain the prior
        // queue before decoding; subsequently encoded commands then follow the
        // child dispatch tasks in FIFO order.
        queue->synchronize();
        auto indirect = command->indirect_dispatch();
        auto buffer = reinterpret_cast<FallbackBuffer *>(indirect.handle);
        auto capacity = (buffer->size_bytes() - sizeof(FallbackIndirectDispatchHeader)) /
                        sizeof(FallbackIndirectDispatch);
        LUISA_ASSERT(indirect.offset <= capacity, "Indirect dispatch offset exceeds capacity.");
        auto header = reinterpret_cast<const FallbackIndirectDispatchHeader *>(buffer->data());
        auto count = std::min<size_t>(
            std::min<size_t>(header->count, indirect.max_dispatch_size),
            capacity - indirect.offset);
        auto records = reinterpret_cast<const FallbackIndirectDispatch *>(
            buffer->data() + sizeof(FallbackIndirectDispatchHeader));

        for (auto i = 0u; i < count; i++) {
            auto &record = records[indirect.offset + i];
            uint3 size{record.dispatch_size_and_kernel_id[0],
                       record.dispatch_size_and_kernel_id[1],
                       record.dispatch_size_and_kernel_id[2]};
            if (any(size == 0u)) { continue; }
            uint3 block_size{record.block_size[0], record.block_size[1], record.block_size[2]};
            _dispatch_one(queue, command.get(), size,
                          record.dispatch_size_and_kernel_id[3], block_size);
        }
        return;
    }
    if (command->is_multiple_dispatch()) {
        auto sizes = command->dispatch_sizes();
        for (auto i = 0u; i < sizes.size(); i++) {
            auto size = sizes[i];
            if (any(size == 0u)) { continue; }
            _dispatch_one(queue, command.get(), size, i);
        }
        return;
    }
    _dispatch_one(queue, command.get(), command->dispatch_size(), 0u);
}

void FallbackShader::_dispatch_one(FallbackCommandQueue *queue, const ShaderDispatchCommand *command,
                                   uint3 dispatch_size, uint kernel_id,
                                   uint3 indirect_block_size) noexcept {
    auto block_size = any(indirect_block_size != 0u) ? indirect_block_size : _block_size;

    FallbackShaderDispatchBuffer dispatch_buffer{_argument_buffer_size};
    auto dispatch_config = dispatch_buffer.config();
    dispatch_config->kernel = _kernel_entry;
    dispatch_config->dispatch_size = {dispatch_size.x, dispatch_size.y, dispatch_size.z};
    dispatch_config->block_size = {block_size.x, block_size.y, block_size.z};

    auto argument_buffer = dispatch_buffer.argument_buffer();
    auto argument_buffer_offset = static_cast<size_t>(0u);
    auto allocate_argument = [&](size_t bytes) noexcept {
        static constexpr auto alignment = 16u;
        auto offset = (argument_buffer_offset + alignment - 1u) / alignment * alignment;
        LUISA_ASSERT(offset + bytes <= _argument_buffer_size,
                     "Too many arguments in ShaderDispatchCommand");
        argument_buffer_offset = offset + bytes;
        return argument_buffer + offset;
    };

    size_t arg_index = 0u;
    auto encode_argument = [this, &arg_index, &allocate_argument, &command](const auto &arg) noexcept {
        using Tag = ShaderDispatchCommand::Argument::Tag;
        auto current_arg_index = arg_index++;
        switch (arg.tag) {
            case Tag::BUFFER: {
                auto buffer = reinterpret_cast<FallbackBuffer *>(arg.buffer.handle);
                if (current_arg_index < _argument_types.size() &&
                    _argument_types[current_arg_index] == Type::of<IndirectDispatchBuffer>()) {
                    auto capacity = (buffer->size_bytes() - sizeof(FallbackIndirectDispatchHeader)) /
                                    sizeof(FallbackIndirectDispatch);
                    LUISA_ASSERT(arg.buffer.offset <= capacity &&
                                     arg.buffer.size <= capacity - arg.buffer.offset,
                                 "Indirect dispatch argument range exceeds capacity.");
                    LUISA_ASSERT(capacity <= std::numeric_limits<uint32_t>::max(),
                                 "Indirect dispatch capacity exceeds the fallback ABI limit.");
                    FallbackIndirectDispatchView view{
                        buffer->data(), static_cast<uint32_t>(arg.buffer.offset),
                        static_cast<uint32_t>(capacity)};

                    auto ptr = allocate_argument(sizeof(view));
                    std::memcpy(ptr, &view, sizeof(view));
                } else {
                    auto buffer_view = buffer->view(arg.buffer.offset, arg.buffer.size);
                    auto ptr = allocate_argument(sizeof(buffer_view));
                    std::memcpy(ptr, &buffer_view, sizeof(buffer_view));
                }
                break;
            }
            case Tag::TEXTURE: {
                auto texture = reinterpret_cast<const FallbackTexture *>(arg.texture.handle);
                auto view = texture->view(arg.texture.level);
                auto ptr = allocate_argument(sizeof(view));
                std::memcpy(ptr, &view, sizeof(view));
                break;
            }
            case Tag::UNIFORM: {
                auto uniform = command->uniform(arg.uniform);
                auto ptr = allocate_argument(uniform.size_bytes());
                std::memcpy(ptr, uniform.data(), uniform.size_bytes());
                break;
            }
            case Tag::BINDLESS_ARRAY: {
                auto bindless = reinterpret_cast<FallbackBindlessArray *>(arg.bindless_array.handle);
                auto view = bindless->view();
                auto ptr = allocate_argument(sizeof(view));
                std::memcpy(ptr, &view, sizeof(view));
                break;
            }
            case Tag::ACCEL: {
                auto accel = reinterpret_cast<FallbackAccel *>(arg.accel.handle);
                auto view = accel->view();
                auto ptr = allocate_argument(sizeof(view));
                std::memcpy(ptr, &view, sizeof(view));
                break;
            }
            default: LUISA_ERROR_WITH_LOCATION("Unsupported argument type.");
        }
    };
    for (auto &&arg : _bound_arguments) { encode_argument(arg); }
    for (auto &&arg : command->arguments()) { encode_argument(arg); }

    static constexpr auto roundup_div = [](auto a, auto b) noexcept {
        return (a + b - 1u) / b;
    };

    auto grid_size = roundup_div(dispatch_size, block_size);
    auto grid_count = grid_size.x * grid_size.y * grid_size.z;
    static const int tile_order_mode = []() noexcept {
        if (const auto *raw = std::getenv("LUISA_FALLBACK_TILE_ORDER")) {
            const luisa::string_view sv{raw};
            if (sv == "bottom_up") { return 1; }
            if (sv == "strided8") { return 2; }
            if (sv == "swizzle4x4") { return 3; }
        }
        return 0;
    }();
    static const bool orig_per_block_env = []() noexcept {
        if (const auto *s = std::getenv("LUISA_FALLBACK_BACKEND_SCHEDULER")) {
            if (luisa::string_view{s} == "akari_orig") { return true; }
        }
        if (const auto *q = std::getenv("LUISA_FALLBACK_QUEUE_MODE")) {
            if (luisa::string_view{q} == "orig") { return true; }
        }
        return false;
    }();

    auto decode_block_coords = [](uint block, uint grid_size_x, uint grid_size_y) noexcept -> uint3 {
        const auto plane_size = grid_size_x * grid_size_y;
        auto bz = block / plane_size;
        auto in_plane = block % plane_size;
        uint bx = 0u;
        uint by = 0u;
        if (tile_order_mode == 0) {
            bx = in_plane % grid_size_x;
            by = in_plane / grid_size_x;
        } else if (tile_order_mode == 1) {
            bx = in_plane % grid_size_x;
            by = (grid_size_y - 1u) - (in_plane / grid_size_x);
        } else if (tile_order_mode == 2) {
            bx = in_plane % grid_size_x;
            const uint row_idx = in_plane / grid_size_x;
            constexpr uint stride = 8u;
            uint acc = 0u;
            for (uint r = 0u; r < stride; ++r) {
                const uint count_r = (grid_size_y > r) ? ((grid_size_y - 1u - r) / stride + 1u) : 0u;
                if (row_idx < acc + count_r) {
                    by = r + (row_idx - acc) * stride;
                    break;
                }
                acc += count_r;
            }
        } else {
            constexpr uint T = 4u;
            const uint full_y = (grid_size_y / T) * T;
            const uint full_plane = grid_size_x * full_y;
            if (in_plane < full_plane) {
                const uint full_x = (grid_size_x / T) * T;
                const uint band_idx = in_plane / (grid_size_x * T);
                const uint rem = in_plane % (grid_size_x * T);
                if (rem < full_x * T) {
                    const uint macro_x = rem / (T * T);
                    const uint sub = rem % (T * T);
                    bx = macro_x * T + (sub % T);
                    by = band_idx * T + (sub / T);
                } else {
                    const uint tail = rem - full_x * T;
                    const uint tail_w = grid_size_x - full_x;
                    bx = full_x + (tail % tail_w);
                    by = band_idx * T + (tail / tail_w);
                }
            } else {
                const uint rem = in_plane - full_plane;
                bx = rem % grid_size_x;
                by = full_y + (rem / grid_size_x);
            }
        }
        return make_uint3(bx, by, bz);
    };

    if (orig_per_block_env) {
        queue->enqueue_parallel(grid_count, [this, queue, decode_block_coords, kernel_id, enable_fast_math = _enable_fast_math, dispatch_buffer = std::move(dispatch_buffer)](auto block) noexcept {
            auto config = dispatch_buffer.config();
            auto dispatch_size = config->dispatch_size;
            auto block_size = config->block_size;
            auto grid_size_x = roundup_div(dispatch_size[0], block_size[0]);
            auto grid_size_y = roundup_div(dispatch_size[1], block_size[1]);
            FallbackShaderLaunchConfig launch_config{
                .block_id = decode_block_coords(block, grid_size_x, grid_size_y),
                .dispatch_size = {dispatch_size[0], dispatch_size[1], dispatch_size[2]},
                .block_size = {block_size[0], block_size[1], block_size[2]},
                .kernel_id = kernel_id,
            };
            auto launch_params = dispatch_buffer.argument_buffer();
            luisa_coro_reset_counter();
            FallbackShaderEnvironment environment{
                this,
                enable_fast_math,
                queue->log_callback() ? &queue->log_callback() : nullptr};
            config->kernel(launch_params, &launch_config);
        });
    } else {
        queue->enqueue_parallel_workers(grid_count, [this, queue, decode_block_coords, kernel_id, enable_fast_math = _enable_fast_math, dispatch_buffer = std::move(dispatch_buffer)](FallbackCommandQueue::ParallelClaimFn next_range) noexcept {
            auto config = dispatch_buffer.config();
            auto dispatch_size = config->dispatch_size;
            auto block_size = config->block_size;
            auto grid_size_x = roundup_div(dispatch_size[0], block_size[0]);
            auto grid_size_y = roundup_div(dispatch_size[1], block_size[1]);
            auto launch_params = dispatch_buffer.argument_buffer();
            FallbackShaderEnvironment environment{
                this,
                enable_fast_math,
                queue->log_callback() ? &queue->log_callback() : nullptr};
            FallbackShaderLaunchConfig launch_config{
                .block_id = make_uint3(0u, 0u, 0u),
                .dispatch_size = {dispatch_size[0], dispatch_size[1], dispatch_size[2]},
                .block_size = {block_size[0], block_size[1], block_size[2]},
                .kernel_id = kernel_id,
            };
            uint begin_block = 0u;
            uint end_block = 0u;
            while (next_range(begin_block, end_block)) {
                for (uint block = begin_block; block < end_block; ++block) {
                    launch_config.block_id = decode_block_coords(block, grid_size_x, grid_size_y);
                    luisa_coro_reset_counter();
                    config->kernel(launch_params, &launch_config);
                }
            }
        });
    }
}

FallbackShader::~FallbackShader() noexcept = default;

void FallbackShader::_initialize_target_machine_jit(const ShaderOption &option) noexcept {

    // build JIT engine
    ::llvm::orc::LLJITBuilder jit_builder;
    if (auto host = ::llvm::orc::JITTargetMachineBuilder::detectHost()) {
        ::llvm::TargetOptions options;
        apply_fallback_math_target_options(
            options, option.enable_fast_math);
        options.EnableIPRA = false;// true causes crash
        options.StackSymbolOrdering = true;
#ifndef NDEBUG
        options.TrapUnreachable = true;
#else
        options.TrapUnreachable = false;
#endif
        const auto &triple = host->getTargetTriple();
        const bool is_coff = triple.isOSBinFormatCOFF();
        const bool is_coff_x86 = is_coff && triple.isX86();
        if (!is_coff) {
            luisa::compute::detail::enable_llvm_machine_function_splitting(options);
        }
        options.EnableMachineOutliner = false;
        options.NoTrapAfterNoreturn = true;
        host->setOptions(options);
        if (is_coff_x86) {
            host->setRelocationModel(::llvm::Reloc::PIC_);
            host->setCodeModel(::llvm::CodeModel::Small);
        }
        host->setCodeGenOptLevel(::llvm::CodeGenOptLevel::Aggressive);
        if (triple.isAArch64()) {
            host->addFeatures({"+neon"});
        }
        LUISA_VERBOSE("LLVM JIT target: triplet = {}, features = {}.",
                      triple.str(), host->getFeatures().getString());
        if (auto machine = host->createTargetMachine()) {
            _target_machine = std::move(machine.get());
        } else {
            ::llvm::handleAllErrors(machine.takeError(), [&](const ::llvm::ErrorInfoBase &e) {
                LUISA_WARNING_WITH_LOCATION("JITTargetMachineBuilder::createTargetMachine(): {}.", e.message());
            });
            LUISA_ERROR_WITH_LOCATION("Failed to create target machine.");
        }
        // LLVM < 22 has no SectionMemoryManager reservation mode; keep its default layer.
#if LLVM_VERSION_MAJOR >= 22
        if (is_coff_x86) {
            // RuntimeDyldCOFFX86_64 requires all sections referenced by 32-bit
            // image-base-relative relocations (IMAGE_REL_AMD64_ADDR32NB) to be
            // allocated in a single monotonically ordered address range.
            jit_builder.setObjectLinkingLayerCreator(
#if LLVM_VERSION_MAJOR >= 23
                [](::llvm::orc::ExecutionSession &es, ::llvm::jitlink::JITLinkMemoryManager &)
#else
                [](::llvm::orc::ExecutionSession &es)
#endif
                    -> ::llvm::Expected<std::unique_ptr<::llvm::orc::ObjectLayer>> {
                    auto layer = std::make_unique<::llvm::orc::RTDyldObjectLinkingLayer>(
                        es, [](const ::llvm::MemoryBuffer &) {
                            return std::make_unique<::llvm::SectionMemoryManager>(
                                nullptr, /*ReserveAlloc=*/true);
                        });
                    layer->setOverrideObjectFlagsWithResponsibilityFlags(true);
                    layer->setAutoClaimResponsibilityForObjectSymbols(true);
                    return layer;
                });
        }
#endif
        jit_builder.setJITTargetMachineBuilder(std::move(*host));
    } else {
        ::llvm::handleAllErrors(host.takeError(), [&](const ::llvm::ErrorInfoBase &e) {
            LUISA_WARNING_WITH_LOCATION("JITTargetMachineBuilder::detectHost(): {}.", e.message());
        });
        LUISA_ERROR_WITH_LOCATION("Failed to detect host.");
    }

    if (auto expected_jit = jit_builder.create()) {
        _jit = std::move(expected_jit.get());
    } else {
        ::llvm::handleAllErrors(expected_jit.takeError(), [](const ::llvm::ErrorInfoBase &err) {
            LUISA_WARNING_WITH_LOCATION("LLJITBuilder::create(): {}", err.message());
        });
        LUISA_ERROR_WITH_LOCATION("Failed to create LLJIT.");
    }
}

void FallbackShader::_build_bound_arguments(luisa::span<const Function::Binding> bindings) noexcept {
    _bound_arguments.reserve(bindings.size());
    for (auto &&arg : bindings) {
        luisa::visit(
            [&]<typename T>(T binding) noexcept {
                ShaderDispatchCommand::Argument argument{};
                if constexpr (std::is_same_v<T, Function::BufferBinding>) {
                    argument.tag = ShaderDispatchCommand::Argument::Tag::BUFFER;
                    argument.buffer.handle = binding.handle;
                    argument.buffer.offset = binding.offset;
                    argument.buffer.size = binding.size;
                } else if constexpr (std::is_same_v<T, Function::TextureBinding>) {
                    argument.tag = ShaderDispatchCommand::Argument::Tag::TEXTURE;
                    argument.texture.handle = binding.handle;
                    argument.texture.level = binding.level;
                } else if constexpr (std::is_same_v<T, Function::BindlessArrayBinding>) {
                    argument.tag = ShaderDispatchCommand::Argument::Tag::BINDLESS_ARRAY;
                    argument.bindless_array.handle = binding.handle;
                } else if constexpr (std::is_same_v<T, Function::AccelBinding>) {
                    argument.tag = ShaderDispatchCommand::Argument::Tag::ACCEL;
                    argument.accel.handle = binding.handle;
                } else {
                    LUISA_ERROR_WITH_LOCATION("Unsupported binding type.");
                }
                _bound_arguments.emplace_back(argument);
            },
            arg);
    }
}

}// namespace luisa::compute::fallback
