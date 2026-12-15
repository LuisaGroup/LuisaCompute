#pragma once

// Target-level floating-point options for the BC6H/BC7 ISPC bitcode JIT.
// (The retired scalar kernel code generator had a matching per-function
// variant; the packet code generator applies its own attributes.)

#include <llvm/ADT/FloatingPointMode.h>
#include <llvm/Config/llvm-config.h>
#include <llvm/IR/Attributes.h>
#include "../common/llvm_target_options.h"

namespace luisa::compute::fallback {

template<typename Options>
inline void apply_fallback_math_target_options(Options &options, bool enable_fast_math) noexcept {
    if (enable_fast_math) {
        if constexpr (requires { options.UnsafeFPMath = true; }) { options.UnsafeFPMath = true; }
        if constexpr (requires { options.ApproxFuncFPMath = true; }) { options.ApproxFuncFPMath = true; }
        if constexpr (requires { options.NoSignedZerosFPMath = true; }) { options.NoSignedZerosFPMath = true; }
    }
    luisa::compute::detail::apply_llvm_fp_target_options(
        options, enable_fast_math ? luisa::compute::detail::LLVMFPOpFusion::Fast :
                                    luisa::compute::detail::LLVMFPOpFusion::Standard);
}

}// namespace luisa::compute::fallback
