#include "raster_shader.h"
#include "submit_profile.h"
#include "device.h"
#include "log.h"
#include "raster_pipeline.h"
#include "../common/shader_abi/raster_draw.h"
#include "texture.h"
namespace lc::vk {
namespace {
[[nodiscard]] VkFormat vertex_format(PixelFormat format) noexcept {
    // R occupies the low ten bits in a packed R10G10B10A2 vertex.
    return format == PixelFormat::R10G10B10A2UInt ?
               VK_FORMAT_A2B10G10R10_UINT_PACK32 :
               Texture::to_vk_format(format);
}

[[nodiscard]] bool supports_vertex_input(const Device &device, const raster::MeshLayout &mesh,
                                         const raster::MeshLayout &signature) noexcept {
    auto &limits = device.properties().limits;
    if (!mesh.deferred() && mesh.stream_count > limits.maxVertexInputBindings) { return false; }
    for (auto attr : mesh.inputs()) {
        if (!signature.consumes(attr.semantic)) { continue; }
        if (attr.offset > limits.maxVertexInputAttributeOffset ||
            static_cast<uint32_t>(attr.semantic) >= limits.maxVertexInputAttributes) { return false; }
        auto format = vertex_format(attr.format());
        if (format == VK_FORMAT_UNDEFINED) { return false; }
        VkFormatProperties properties{};
        vkGetPhysicalDeviceFormatProperties(device.physical_device(), format, &properties);
        if (!(properties.bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT)) {
            LUISA_WARNING("Vulkan format {} does not support vertex fetch.", static_cast<uint32_t>(format));
            return false;
        }
    }
    return true;
}
}// namespace

RasterShader::RasterShader(
    Device *device,
    vstd::vector<Argument> &&captured,
    vstd::vector<SavedArgument> &&saved_arguments,
    vstd::span<shader_abi::Property const> binds,
    vstd::vector<uint> &&vertex_spv_code,
    vstd::vector<uint> &&pixel_spv_code,
    bool use_tex2d_bindless,
    bool use_tex3d_bindless,
    bool use_buffer_bindless,
    uint validation_count,
    detail::ShaderCodegenDialect codegen_dialect,
    RasterStageABI abi,
    vstd::vector<std::pair<luisa::string, const Type *>> &&printers,
    luisa::span<const std::byte> constant_ubo)
    : Shader(device, ShaderTag::kRasterShader, std::move(captured), std::move(saved_arguments), binds,
             use_tex2d_bindless, use_tex3d_bindless, use_buffer_bindless, std::move(printers), constant_ubo,
             validation_count, codegen_dialect == detail::ShaderCodegenDialect::XIR_SPIRV ? 16u : 32u, codegen_dialect),
      _abi{abi}, _vertex_spv_code(std::move(vertex_spv_code)), _pixel_spv_code(std::move(pixel_spv_code)) {}

spirv::SpirvRasterFeatureMask RasterShader::enabled_raster_features(const Device &device) noexcept {
    using namespace spirv::raster_feature;
    auto &f = device.enabled_features();
    return (device.raster_barycentrics_enabled() ? kFragmentShaderBarycentric : 0u) |
           (device.shader_demote_enabled() ? kShaderDemoteToHelperInvocation : 0u) |
           (f.geometryShader ? kGeometryShader : 0u) |
           (f.sampleRateShading ? kSampleRateShading : 0u) |
           (f.vertexPipelineStoresAndAtomics ? kVertexPipelineStoresAndAtomics : 0u) |
           (f.fragmentStoresAndAtomics ? kFragmentStoresAndAtomics : 0u);
}

bool RasterShader::supported(const Device &device, const RasterStageABI &abi) noexcept {
    if (!abi.layout.valid() || (abi.required_features & ~enabled_raster_features(device)) != 0u ||
        device.properties().limits.maxColorAttachments < abi.layout.color_count) { return false; }
    auto &limits = device.properties().limits;
    if (limits.maxVertexOutputComponents < 4u || !limits.maxViewports ||
        abi.layout.color_count > limits.maxFragmentOutputAttachments ||
        limits.maxPushConstantsSize < 16u) { return false; }
    auto components = std::min(limits.maxVertexOutputComponents - 4u, limits.maxFragmentInputComponents);
    if (abi.layout.varying_components > components || abi.layout.varying_locations > components / 4u ||
        uint64_t{abi.layout.fragment_storage_resources} + abi.layout.color_count > limits.maxFragmentCombinedOutputResources) { return false; }
    return supports_vertex_input(device, abi.layout.mesh, abi.layout.mesh);
}

RasterShader::~RasterShader() {
    for (auto &i : _pipelines) { i.second.pipeline_ref->release(); }
    for (auto &[key, pass] : _render_passes) { pass->release(); }
    if (_vertex_module) { vkDestroyShaderModule(device()->logic_device(), _vertex_module, Device::alloc_callbacks()); }
    if (_pixel_module) { vkDestroyShaderModule(device()->logic_device(), _pixel_module, Device::alloc_callbacks()); }
    // The pipeline cache is device-owned (plan P1.3): ~RasterShader never
    // destroys it.
}
size_t RasterShader::PipelineHash::operator()(const PipelineKey &key) const noexcept {
    if (auto fixed = luisa::get_if<FixedKey>(&key)) { return fixed->hash(); }
    auto &blob = luisa::get<luisa::vector<std::byte>>(key);
    return luisa::hash64(blob.data(), blob.size(), luisa::hash64_default_seed);
}

bool RasterShader::FixedKey::operator==(const FixedKey &other) const noexcept {
    return general_mask == other.general_mask && colors == other.colors && strides == other.strides &&
           mesh == other.mesh && depth == other.depth &&
           std::memcmp(&state, &other.state, sizeof(state)) == 0;
}

uint64_t RasterShader::FixedKey::hash() const noexcept {
    auto h = luisa::hash64(colors.data(), sizeof(colors), static_cast<uint64_t>(depth) | (static_cast<uint64_t>(general_mask) << 32u));
    h = luisa::hash64(strides.data(), sizeof(strides), h);
    h = luisa::hash64(&mesh, sizeof(mesh), h);
    return luisa::hash64(&state, sizeof(state), h);
}

auto RasterShader::create_pipeline(
    luisa::span<Argument::Texture const> rtv_textures,
    Argument::Texture dsv_textures,
    luisa::compute::MeshFormat const &mesh_format,
    RasterState const &state,
    luisa::span<uint const> strides, uint16_t general_mask, const raster::MeshLayout *native_mesh) -> Pipeline {
    if (native_xir()) {
        LUISA_ASSERT(native_mesh != nullptr, "Expected a validated Vulkan vertex layout.");
        FixedKey key{};
        key.mesh = *native_mesh;
        key.general_mask = general_mask;
        key.state = raster::pipeline_state(state, _abi.layout.color_count);
        auto format = [](Argument::Texture tex) noexcept {
            return Texture::to_vk_format(reinterpret_cast<const Texture *>(tex.handle)->format());
        };
        for (auto i = 0u; i < rtv_textures.size(); ++i) { key.colors[i] = format(rtv_textures[i]); }
        if (dsv_textures.handle != invalid_resource_handle) { key.depth = format(dsv_textures); }
        std::copy(strides.begin(), strides.end(), key.strides.begin());
        std::scoped_lock lock{_pipeline_mutex};
        auto [it, inserted] = _pipelines.try_emplace(PipelineKey{key});
        if (inserted) {
            auto &mesh = key.mesh;
            auto &signature = _abi.layout.mesh;
            LUISA_ASSERT(!signature.deferred() || supports_vertex_input(*device(), mesh, signature),
                         "Draw-time vertex inputs exceed Vulkan device limits.");
            luisa::fixed_vector<VkVertexInputAttributeDescription, 8> attrs;
            luisa::fixed_vector<VkVertexInputBindingDescription, 4> streams;
            for (auto attr : mesh.inputs()) {
                if (!signature.consumes(attr.semantic)) { continue; }
                attrs.emplace_back(VkVertexInputAttributeDescription{
                    static_cast<uint32_t>(attr.semantic), attr.stream,
                    vertex_format(attr.format()), attr.offset});
            }
            for (auto i = 0u; i < mesh.stream_count; ++i) {
                streams.emplace_back(VkVertexInputBindingDescription{
                    i, strides[i], VK_VERTEX_INPUT_RATE_VERTEX});
            }
            VkPipelineVertexInputStateCreateInfo vertex_input{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                .vertexBindingDescriptionCount = mesh.stream_count,
                .pVertexBindingDescriptions = streams.data(),
                .vertexAttributeDescriptionCount = static_cast<uint32_t>(attrs.size()),
                .pVertexAttributeDescriptions = attrs.data()};
            it->second = _compile_pipeline(rtv_textures, dsv_textures, key.state, vertex_input, general_mask, &key);
        }
        return it->second;
    }
    VkPipelineVertexInputStateCreateInfo vertex_input;
    auto blob = build_raster_pipeline_key(mesh_format, state, rtv_textures, dsv_textures, strides, vertex_input, general_mask);
    std::scoped_lock lock{_pipeline_mutex};
    auto [it, inserted] = _pipelines.try_emplace(PipelineKey{std::move(blob)});
    if (inserted) { it->second = _compile_pipeline(rtv_textures, dsv_textures, state, vertex_input, general_mask); }
    return it->second;
}

auto RasterShader::_compile_pipeline(
    luisa::span<Argument::Texture const> rtv_textures, Argument::Texture dsv_textures,
    const RasterState &state, const VkPipelineVertexInputStateCreateInfo &vertex_input,
    uint16_t general_mask, const FixedKey *fixed) -> Pipeline {
    Pipeline v{};
    VkPrimitiveTopology topo;
    VkCullModeFlags cull_mode;
    switch (state.cull_mode) {
        case CullMode::None:
            cull_mode = VK_CULL_MODE_NONE;
            break;
        case CullMode::Back:
            cull_mode = VK_CULL_MODE_BACK_BIT;
            break;
        case CullMode::Front:
            cull_mode = VK_CULL_MODE_FRONT_BIT;
            break;
    }
    switch (state.topology) {
        case TopologyType::Point:
            topo = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
            break;
        case TopologyType::Line:
            topo = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
            break;
        case TopologyType::Triangle:
            topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            break;
    }
    VkPipelineInputAssemblyStateCreateInfo input_asm_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = topo,
        .primitiveRestartEnable = VK_FALSE};

    // Depth clamping (VK_KHR_depth_clamp_zero_one) and the primitive restart
    // index (VK_EXT_primitive_restart_index) are decided by the shared planner,
    // so this path and the native raster path cannot disagree. With both
    // extensions disabled the plan reproduces the previous values exactly.
    auto extension_plan = plan_raster_pipeline_extensions(device(), state);
    if (native_xir() && state.stencil_state.enable_stencil) {
        extension_plan.dynamic_states.emplace_back(VK_DYNAMIC_STATE_STENCIL_REFERENCE);
    }
    LUISA_ASSERT(native_xir() || !state.conservative, "Conservative rasterization requires native XIR raster shaders.");
    VkPipelineRasterizationConservativeStateCreateInfoEXT conservative{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT,
        .conservativeRasterizationMode = VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT,
        .extraPrimitiveOverestimationSize = 0.f};
    VkPipelineRasterizationStateCreateInfo raster_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .pNext = state.conservative ? &conservative : nullptr,
        // RasterState::depth_clip follows the D3D12 DepthClipEnable
        // semantics: enabled clips primitives outside [0, 1], which is the
        // Vulkan default (depth clamp off); disabled requests clamping,
        // which is only available when the depthClamp feature is enabled.
        // When VK_KHR_depth_clamp_zero_one is enabled the device additionally
        // clamps the fragment depth itself to [0, 1] on every draw, which is
        // the range D3D12 uses (`uses_depth_clamp_zero_one`).
        .depthClampEnable = extension_plan.depth_clamp_enable,
        .rasterizerDiscardEnable = false,
        .polygonMode = state.fill_mode == FillMode::Solid || state.topology == TopologyType::Line ?
                           VK_POLYGON_MODE_FILL : VK_POLYGON_MODE_LINE,
        .cullMode = cull_mode,
        .frontFace = state.front_counter_clockwise ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE,
        .depthBiasEnable = VK_FALSE,
        .depthBiasConstantFactor = 0,
        .depthBiasClamp = 1.f,
        .depthBiasSlopeFactor = 1.f,
        .lineWidth = 1.f};
    uint32_t sample_mask = -1;
    VkPipelineMultisampleStateCreateInfo ms_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
        .sampleShadingEnable = VK_FALSE,
        .minSampleShading = 0,
        .pSampleMask = &sample_mask,
        .alphaToCoverageEnable = VK_FALSE,
        .alphaToOneEnable = VK_FALSE};
    auto get_blend_op = [](BlendOp op) {
        switch (op) {
            case BlendOp::Add:
                return VK_BLEND_OP_ADD;
            case BlendOp::Max:
                return VK_BLEND_OP_MAX;
            case BlendOp::Min:
                return VK_BLEND_OP_MIN;
            default:
                return VK_BLEND_OP_SUBTRACT;
        }
    };
    auto get_blend_factor = [](BlendWeight weight) {
        switch (weight) {
            case BlendWeight::Zero:
                return VK_BLEND_FACTOR_ZERO;
            case BlendWeight::One:
                return VK_BLEND_FACTOR_ONE;
            case BlendWeight::PrimColor:
                return VK_BLEND_FACTOR_SRC_COLOR;
            case BlendWeight::ImgColor:
                return VK_BLEND_FACTOR_DST_COLOR;
            case BlendWeight::PrimAlpha:
                return VK_BLEND_FACTOR_SRC_ALPHA;
            case BlendWeight::ImgAlpha:
                return VK_BLEND_FACTOR_DST_ALPHA;
            case BlendWeight::OneMinusPrimColor:
                return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
            case BlendWeight::OneMinusImgColor:
                return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
            case BlendWeight::OneMinusPrimAlpha:
                return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            default:
                return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
        }
    };

    // Vulkan does not allow the *_COLOR blend factors on the alpha channel;
    // map them to their alpha counterparts like D3D12 does implicitly.
    auto get_alpha_blend_factor = [&get_blend_factor](BlendWeight weight) {
        switch (weight) {
            case BlendWeight::PrimColor:
                return VK_BLEND_FACTOR_SRC_ALPHA;
            case BlendWeight::ImgColor:
                return VK_BLEND_FACTOR_DST_ALPHA;
            case BlendWeight::OneMinusPrimColor:
                return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            case BlendWeight::OneMinusImgColor:
                return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
            default:
                return get_blend_factor(weight);
        }
    };

    validate_raster_blend(device(), state, rtv_textures);
    VkPipelineColorBlendAttachmentState blend_attachment{
        .blendEnable = state.blend_state.enable_blend,
        .srcColorBlendFactor = get_blend_factor(state.blend_state.prim_op),
        .dstColorBlendFactor = get_blend_factor(state.blend_state.img_op),
        .colorBlendOp = get_blend_op(state.blend_state.op),
        .srcAlphaBlendFactor = get_alpha_blend_factor(state.blend_state.prim_op),
        .dstAlphaBlendFactor = get_alpha_blend_factor(state.blend_state.img_op),
        .alphaBlendOp = native_xir() ? get_blend_op(state.blend_state.op) : VK_BLEND_OP_ADD,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT};
    luisa::vector<VkPipelineColorBlendAttachmentState> blend_attachments(rtv_textures.size(), blend_attachment);
    VkPipelineColorBlendStateCreateInfo blend_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .logicOpEnable = VK_FALSE,
        .logicOp = VK_LOGIC_OP_CLEAR,
        .attachmentCount = static_cast<uint32_t>(blend_attachments.size()),
        .pAttachments = blend_attachments.data(),
        .blendConstants = {1.f, 1.f, 1.f, 1.f}};
    VkViewport view;
    VkRect2D scissors;
    VkPipelineViewportStateCreateInfo viewport_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .pViewports = &view,
        .scissorCount = 1,
        .pScissors = &scissors};
    VkPipelineTessellationStateCreateInfo tess_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
        .patchControlPoints = 1};
    auto get_compare_op = [](Comparison const &comp) {
        switch (comp) {
            case Comparison::Never:
                return VK_COMPARE_OP_NEVER;
            case Comparison::Less:
                return VK_COMPARE_OP_LESS;
            case Comparison::Equal:
                return VK_COMPARE_OP_EQUAL;
            case Comparison::LessEqual:
                return VK_COMPARE_OP_LESS_OR_EQUAL;
            case Comparison::Greater:
                return VK_COMPARE_OP_GREATER;
            case Comparison::NotEqual:
                return VK_COMPARE_OP_NOT_EQUAL;
            case Comparison::GreaterEqual:
                return VK_COMPARE_OP_GREATER_OR_EQUAL;
            default:
                return VK_COMPARE_OP_ALWAYS;
        }
    };
    auto get_stencil_state = [](StencilOp s) {
        switch (s) {
            case StencilOp::Keep:
                return VK_STENCIL_OP_KEEP;
            case StencilOp::Replace:
                return VK_STENCIL_OP_REPLACE;
            default:
                return VK_STENCIL_OP_ZERO;
        }
    };
    VkPipelineDepthStencilStateCreateInfo depth_stencil_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = state.depth_state.enable_depth,
        .depthWriteEnable = state.depth_state.write,
        .depthCompareOp = get_compare_op(state.depth_state.comparison),
        // No depth-bounds test is exposed through RasterState, and the
        // depthBounds feature is not enabled on the logical device.
        .depthBoundsTestEnable = VK_FALSE,
        .stencilTestEnable = state.stencil_state.enable_stencil,
        .front = VkStencilOpState{
            .failOp = get_stencil_state(state.stencil_state.front_face_op.stencil_fail_op),
            .passOp = get_stencil_state(state.stencil_state.front_face_op.pass_op),
            .depthFailOp = get_stencil_state(state.stencil_state.front_face_op.depth_fail_op),
            .compareOp = get_compare_op(state.stencil_state.front_face_op.comparison),
            .compareMask = state.stencil_state.read_mask,
            .writeMask = state.stencil_state.write_mask,
            .reference = state.stencil_state.reference,
        },
        .back = VkStencilOpState{
            .failOp = get_stencil_state(state.stencil_state.back_face_op.stencil_fail_op),
            .passOp = get_stencil_state(state.stencil_state.back_face_op.pass_op),
            .depthFailOp = get_stencil_state(state.stencil_state.back_face_op.depth_fail_op),
            .compareOp = get_compare_op(state.stencil_state.back_face_op.comparison),
            .compareMask = state.stencil_state.read_mask,
            .writeMask = state.stencil_state.write_mask,
            .reference = state.stencil_state.reference,
        },
        .minDepthBounds = 0.f,
        .maxDepthBounds = 1.f,
    };
    VkPipelineDynamicStateCreateInfo dynamic_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = static_cast<uint32_t>(
            extension_plan.dynamic_states.size()),
        .pDynamicStates = extension_plan.dynamic_states.data()};
    auto vertex_shader_module = _vertex_module;
    auto pixel_shader_module = _pixel_module;
    if (!vertex_shader_module) {
        VkShaderModuleCreateInfo module_create_info{
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = luisa::size_bytes(_vertex_spv_code),
            .pCode = _vertex_spv_code.data()};
        VK_CHECK_RESULT(vkCreateShaderModule(device()->logic_device(), &module_create_info, Device::alloc_callbacks(), &vertex_shader_module));
    }
    if (!pixel_shader_module) {
        VkShaderModuleCreateInfo module_create_info{
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = luisa::size_bytes(_pixel_spv_code),
            .pCode = _pixel_spv_code.data()};
        VK_CHECK_RESULT(vkCreateShaderModule(device()->logic_device(), &module_create_info, Device::alloc_callbacks(), &pixel_shader_module));
    }
    if (native_xir() && !_vertex_module) {
        _vertex_module = vertex_shader_module;
        _pixel_module = pixel_shader_module;
        _vertex_spv_code = {};
        _pixel_spv_code = {};
    }
    auto dispose_module = vstd::scope_exit([&] {
        if (native_xir()) { return; }
        vkDestroyShaderModule(device()->logic_device(), vertex_shader_module, Device::alloc_callbacks());
        vkDestroyShaderModule(device()->logic_device(), pixel_shader_module, Device::alloc_callbacks());
    });
    VkPipelineShaderStageCreateInfo shader_stages[] = {
        VkPipelineShaderStageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .flags = 0,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = vertex_shader_module,
            .pName = "main"},
        VkPipelineShaderStageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .flags = 0,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = pixel_shader_module,
            .pName = "main"}};
    // The shader fixes the color count. XIR always preserves attachment
    // contents. Bindless tracking can change layouts for the same formats.
    // The caller holds _pipeline_mutex across both cache insertions.
    if (fixed) {
        RenderPassKey key{fixed->colors, fixed->depth,
                          fixed->depth != VK_FORMAT_UNDEFINED && device()->store_op_none_enabled() && raster::read_only_depth(state),
                          general_mask};
        auto [it, inserted] = _render_passes.try_emplace(key);
        if (inserted) {
            it->second = PipelineRef::create(device()->logic_device(), VK_NULL_HANDLE, Device::alloc_callbacks());
            it->second->render_pass = create_raster_render_pass(device(), state, rtv_textures, dsv_textures, true, general_mask);
        }
        v.pass_ref = it->second;
        v.render_pass = it->second->render_pass;
    } else {
        // Non-XIR passes have state-dependent color load operations.
        v.render_pass = create_raster_render_pass(device(), state, rtv_textures, dsv_textures, false, general_mask);
    }
    VkGraphicsPipelineCreateInfo graphics_pipeline_create_info{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = vstd::array_count(shader_stages),
        .pStages = shader_stages,
        .pVertexInputState = &vertex_input,
        .pInputAssemblyState = &input_asm_info,
        .pTessellationState = &tess_info,
        .pViewportState = &viewport_info,
        .pRasterizationState = &raster_info,
        .pMultisampleState = &ms_info,
        .pDepthStencilState = &depth_stencil_info,
        .pColorBlendState = &blend_info,
        .pDynamicState = &dynamic_info,
        .layout = pipeline_layout(),
        .renderPass = v.render_pass,
        .subpass = 0,
        .basePipelineHandle = nullptr,
        .basePipelineIndex = ~0};

    {
        // One device-scoped cache for every DSL shader (plan P1.3).
        auto cache = device()->pipeline_cache().acquire();
        VK_CHECK_RESULT(vkCreateGraphicsPipelines(
            device()->logic_device(), cache.handle(), 1,
            &graphics_pipeline_create_info, Device::alloc_callbacks(),
            &v.pipeline));
    }
    v.pipeline_ref = PipelineRef::create(device()->logic_device(), v.pipeline, Device::alloc_callbacks());
    if (!fixed) { v.pipeline_ref->render_pass = v.render_pass; }
    submit_profile::record_pipeline_create();
    if (extension_plan.uses_depth_clamp_zero_one) {
        // VK_KHR_depth_clamp_zero_one is device-wide: every raster pipeline
        // created on a device that enabled its feature clamps the fragment depth
        // to [0, 1], so this draw really renders through it instead of the
        // viewport-range-only fallback.
        device()->mark_optional_extension_active(
            detail::OptionalExtension::DEPTH_CLAMP_ZERO_ONE);
    }
    return v;
}
VkRenderPass RasterShader::create_render_pass(
    Device *device,
    RasterState const &state,
    luisa::span<Argument::Texture const> rtv_textures,
    Argument::Texture dsv_textures) {
    // The body lives in raster_pipeline.cpp so that the native raster shader
    // gets the same render pass for the same attachment configuration. This
    // static member is kept because it is part of the class' public surface.
    return create_raster_render_pass(device, state, rtv_textures, dsv_textures);
}
}// namespace lc::vk
