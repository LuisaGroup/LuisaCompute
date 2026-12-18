#pragma once
#include "shader.h"
#include "pipeline_ref.h"
#include "raster_shader_abi.h"
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/variant.h>
#include <mutex>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/raster/raster_state.h>
namespace lc::vk {
class RasterShader : public Shader {
public:
    struct Pipeline {
        VkPipeline pipeline{};
        VkRenderPass render_pass{};
        PipelineRef *pipeline_ref{};
        PipelineRef *pass_ref{};
    };
private:
    RasterStageABI _abi;
    vstd::vector<uint> _vertex_spv_code;
    vstd::vector<uint> _pixel_spv_code;
    struct FixedKey {
        std::array<VkFormat, 8u> colors{};
        std::array<uint32_t, 4u> strides{};
        VkFormat depth{};
        RasterState state{};
        uint16_t general_mask{};
        [[nodiscard]] bool operator==(const FixedKey &other) const noexcept;
        [[nodiscard]] uint64_t hash() const noexcept;
    };
    // XIR fixes the vertex layout in its ABI. Other shaders supply a
    // complete layout at draw time, encoded by build_raster_pipeline_key.
    using PipelineKey = luisa::variant<FixedKey, luisa::vector<std::byte>>;
    struct PipelineHash {
        [[nodiscard]] size_t operator()(const PipelineKey &key) const noexcept;
    };
    struct RenderPassKey {
        std::array<VkFormat, 8u> colors;
        VkFormat depth;
        bool read_only;
        uint16_t general_mask;
        [[nodiscard]] bool operator==(const RenderPassKey &) const noexcept = default;
    };
    struct RenderPassHash {
        [[nodiscard]] size_t operator()(const RenderPassKey &key) const noexcept {
            auto seed = (static_cast<uint64_t>(key.general_mask) << 48u) |
                        (static_cast<uint64_t>(key.depth) << 9u) |
                        static_cast<uint64_t>(key.read_only);
            return luisa::hash64(key.colors.data(), sizeof(key.colors), seed);
        }
    };
    std::mutex _pipeline_mutex;
    luisa::unordered_map<RenderPassKey, PipelineRef *, RenderPassHash> _render_passes;
    luisa::unordered_map<PipelineKey, Pipeline, PipelineHash> _pipelines;
    VkShaderModule _vertex_module{};
    VkShaderModule _pixel_module{};
    [[nodiscard]] Pipeline _compile_pipeline(
        luisa::span<Argument::Texture const> rtv_textures,
        Argument::Texture dsv_textures, const RasterState &state,
        const VkPipelineVertexInputStateCreateInfo &vertex_input, uint16_t general_mask, const FixedKey *fixed = nullptr);
public:
    RasterShader(
        Device *device,
        vstd::vector<Argument> &&captured,
        vstd::vector<SavedArgument> &&saved_arguments,
        vstd::span<shader_abi::Property const> binds,
        vstd::vector<uint> &&vertex_spv_code,
        vstd::vector<uint> &&pixel_spv_code,
        bool use_tex2d_bindless,
        bool use_tex3d_bindless,
        bool use_buffer_bindless,
        uint validation_count = 0,
        detail::ShaderCodegenDialect codegen_dialect =
            detail::ShaderCodegenDialect::HLSL_SPIRV,
        RasterStageABI abi = {},
        vstd::vector<std::pair<luisa::string, const Type *>> &&printers = {},
        luisa::span<const std::byte> constant_ubo = {});
    [[nodiscard]] static spirv::SpirvRasterFeatureMask enabled_raster_features(const Device &device) noexcept;
    [[nodiscard]] static bool supported(const Device &device, const RasterStageABI &abi) noexcept;
    [[nodiscard]] const RasterStageABI &abi() const noexcept { return _abi; }
    [[nodiscard]] bool native_xir() const noexcept { return _abi.layout.mesh.stream_count != 0u; }
    Pipeline create_pipeline(
        luisa::span<Argument::Texture const> rtv_textures,
        Argument::Texture dsv_textures,
        luisa::compute::MeshFormat const &mesh_format,
        RasterState const &state,
        luisa::span<uint const> strides, uint16_t general_mask);
    static VkRenderPass create_render_pass(
        Device *device,
        RasterState const &state,
        luisa::span<Argument::Texture const> rtv_textures,
        Argument::Texture dsv_textures);
    ~RasterShader();
};
}// namespace lc::vk
