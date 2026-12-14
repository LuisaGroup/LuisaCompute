#pragma once

#include <cstddef>
#include <cstdint>
#include <luisa/core/stl/vector.h>

// Denormal-mode sanitizing of a SPIR-V module.
//
// This is pure SPIR-V word manipulation: it needs neither HLSL nor DXC, so it
// lives outside the compatibility matrix and stays available in a strict XIR
// build (`LC_NO_HLSL_BUILTIN`). Every route that publishes a module through
// `ComputeShader`/`RayTracingShader` runs it before `vkCreateShaderModule`.
namespace lc::vk {

// Removes the 32-bit denormal `OpCapability`/`OpExecutionMode` declarations the
// device does not advertise. DXC emits `DenormFlushToZero` for the fast-math
// profile and `DenormPreserve` for the strict one regardless of the device's
// float-controls properties, and VUID-VkShaderModuleCreateInfo-pCode-08740
// rejects a module that declares a behaviour the device does not support. The
// driver default then applies, exactly as if the compiler had emitted nothing.
// Returns the number of removed instructions (a no-op on non-SPIR-V input).
[[nodiscard]] size_t strip_unsupported_denorm_modes(
    luisa::vector<uint32_t> &words,
    bool keep_preserve, bool keep_flush) noexcept;

}// namespace lc::vk