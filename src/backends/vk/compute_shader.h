#pragma once
#include "shader.h"
#include "pipeline_ref.h"
#include <luisa/runtime/rhi/resource.h>
#include <luisa/vstl/md5.h>
#include <luisa/vstl/functional.h>
#include <luisa/ast/function.h>
#include "serde_type.h"

namespace luisa {
class BinaryIO;
}// namespace luisa
#ifndef LC_NO_HLSL_BUILTIN
// These are the return/parameter types of the compatibility HLSL-to-SPIR-V
// compile route only; a strict XIR build has neither the type nor the route.
namespace lc::hlsl {
struct CodegenResult;
struct SpirvShaderCapabilities;
}// namespace lc::hlsl
#endif
namespace lc::cost {
struct KernelStatsReport;
}
namespace lc::vk {
using namespace luisa;
using namespace luisa::compute;
class ComputeShader : public Shader {
    PipelineRef *_pipeline_ref{};
    // Optional indirect-dispatch-capable SPIR-V variant pipeline, created on the
    // same pipeline layout. Used only when the launch is an indirect dispatch.
    PipelineRef *_indirect_pipeline_ref{};
    uint3 _block_size;
    VkPipelineCreateFlags _pipeline_create_flags{};
    luisa::optional<uint8_t> _required_subgroup_size;
public:
    [[nodiscard]] static constexpr VkPipelineCreateFlags
    pipeline_create_flags(bool enable_driver_optimization) noexcept {
        return enable_driver_optimization ?
                   VkPipelineCreateFlags{0u} :
                   VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
    }
    [[nodiscard]] static uint64_t
    pipeline_cache_identity_for(
        bool enable_driver_optimization,
        luisa::optional<uint8_t> required_subgroup_size = luisa::nullopt) noexcept {
        return static_cast<uint64_t>(
                   pipeline_create_flags(enable_driver_optimization)) |
               (static_cast<uint64_t>(required_subgroup_size.value_or(0u)) << 32u);
    }
    auto pipeline() const { return _pipeline_ref ? _pipeline_ref->pipeline : VK_NULL_HANDLE; }
    auto pipeline(bool indirect) const noexcept {
        return indirect && _indirect_pipeline_ref != nullptr ?
                   _indirect_pipeline_ref->pipeline :
                   pipeline();
    }
    PipelineRef *pipeline_ref() const noexcept override { return _pipeline_ref; }
    PipelineRef *pipeline_ref(bool indirect) const noexcept {
        return indirect && _indirect_pipeline_ref != nullptr ?
                   _indirect_pipeline_ref :
                   _pipeline_ref;
    }
    bool has_indirect_pipeline() const noexcept { return _indirect_pipeline_ref != nullptr; }
    [[nodiscard]] uint64_t pipeline_cache_identity() const noexcept override {
        return static_cast<uint64_t>(_pipeline_create_flags) |
               (static_cast<uint64_t>(_required_subgroup_size.value_or(0u)) << 32u);
    }
    [[nodiscard]] luisa::optional<uint8_t> required_subgroup_size() const noexcept {
        return _required_subgroup_size;
    }
    auto block_size() const { return _block_size; }
    ComputeShader(
        Device *device,
        uint3 block_size,
        vstd::span<shader_abi::Property const> binds,
        vstd::vector<SavedArgument> &&saved_args,
        vstd::span<uint const> spv_code,
        vstd::vector<Argument> &&captured,
        bool use_tex2d_bindless,
        bool use_tex3d_bindless,
        bool use_buffer_bindless,
        vstd::vector<std::pair<luisa::string, luisa::compute::Type const *>> &&printers,
        luisa::span<const std::byte> constant_ubo_data = {},
        uint validation_count = 0,
        luisa::optional<uint8_t> required_subgroup_size = luisa::nullopt,
        uint32_t push_constant_size = 32u,
        detail::ShaderCodegenDialect codegen_dialect =
            detail::ShaderCodegenDialect::HLSL_SPIRV,
        bool enable_driver_optimization = true,
        // Plan P2.3: internal kernels keep the classic set-0 path (they
        // allocate and bind their own set outside the command encoder).
        bool allow_push_descriptors = true,
        // Cost-model Tier-2: request executable statistics capture for this
        // pipeline only (never part of cache identity).
        bool capture_pipeline_stats = false,
        vstd::string_view label = {},
        // Optional indirect-dispatch-capable module variant; when empty the
        // primary module serves both launches.
        vstd::span<uint const> indirect_spv_code = {});
    ~ComputeShader();
#ifndef LC_NO_HLSL_BUILTIN
    // Legacy HLSL-to-SPIR-V compile route (compatibility builds only).
    static ComputeShader *compile(
        BinaryIO const *bin_io,
        Device *device,
        vstd::vector<SavedArgument> &&saved_args,
        vstd::function<hlsl::CodegenResult()> const &codegen,
        vstd::optional<vstd::MD5> const &code_md5,
        luisa::optional<vstd::MD5> expected_type_md5,
        vstd::vector<Argument> &&bindings,
        uint3 block_size,
        vstd::string_view file_name,
        SerdeType serde_type,
        uint shader_model,
        bool unsafe_math,
        // The optional shader-capability extensions the device negotiated. The
        // `codegen` functor uses the same set to select its instructions, so the dxc
        // invocation that compiles the result has to enable exactly the same
        // extensions: an instruction whose OpCapability/OpExtension was not
        // permitted there is a compile error, not a silently different module.
        const hlsl::SpirvShaderCapabilities &spirv_capabilities,
        uint validation_count = 0,
        luisa::optional<uint8_t> required_subgroup_size = luisa::nullopt,
        bool requires_sampler_anisotropy = false,
        uint32_t push_constant_size = 32u,
        detail::ShaderCodegenDialect codegen_dialect =
            detail::ShaderCodegenDialect::HLSL_SPIRV,
        bool enable_driver_optimization = true,
        vstd::string_view dump_name_override = {},
        bool bypass_cache_read = false,
        lc::cost::KernelStatsReport *stats_out = nullptr,
        vstd::function<void(vstd::span<const uint32_t>, double)> spirv_observer = {});
#endif
};
}// namespace lc::vk
