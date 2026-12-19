#ifdef LUISA_ENABLE_XIR

#include <Shader/XIRRasterShader.h>
#include <Shader/NativeRasterArtifact.h>
#include <DXRuntime/Device.h>
#include <Resource/TextureBase.h>
#include <raster_draw.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/hash.h>

namespace lc::dx {
namespace {

[[nodiscard]] D3D12_BLEND blend_factor(BlendWeight weight, bool alpha) noexcept {
    switch (weight) {
        case BlendWeight::Zero: return D3D12_BLEND_ZERO;
        case BlendWeight::One: return D3D12_BLEND_ONE;
        case BlendWeight::PrimColor: return alpha ? D3D12_BLEND_SRC_ALPHA : D3D12_BLEND_SRC_COLOR;
        case BlendWeight::ImgColor: return alpha ? D3D12_BLEND_DEST_ALPHA : D3D12_BLEND_DEST_COLOR;
        case BlendWeight::PrimAlpha: return D3D12_BLEND_SRC_ALPHA;
        case BlendWeight::ImgAlpha: return D3D12_BLEND_DEST_ALPHA;
        case BlendWeight::OneMinusPrimColor: return alpha ? D3D12_BLEND_INV_SRC_ALPHA : D3D12_BLEND_INV_SRC_COLOR;
        case BlendWeight::OneMinusImgColor: return alpha ? D3D12_BLEND_INV_DEST_ALPHA : D3D12_BLEND_INV_DEST_COLOR;
        case BlendWeight::OneMinusPrimAlpha: return D3D12_BLEND_INV_SRC_ALPHA;
        case BlendWeight::OneMinusImgAlpha: return D3D12_BLEND_INV_DEST_ALPHA;
    }
    LUISA_ERROR("Invalid DX blend weight.");
}

[[nodiscard]] D3D12_BLEND_OP blend_op(BlendOp op) noexcept {
    switch (op) {
        case BlendOp::Add: return D3D12_BLEND_OP_ADD;
        case BlendOp::Subtract: return D3D12_BLEND_OP_SUBTRACT;
        case BlendOp::Min: return D3D12_BLEND_OP_MIN;
        case BlendOp::Max: return D3D12_BLEND_OP_MAX;
    }
    LUISA_ERROR("Invalid DX blend operation.");
}

[[nodiscard]] D3D12_COMPARISON_FUNC compare(Comparison op) noexcept {
    LUISA_ASSERT(op <= Comparison::Always, "Invalid DX raster comparison function.");
    return static_cast<D3D12_COMPARISON_FUNC>(D3D12_COMPARISON_FUNC_NEVER + luisa::to_underlying(op));
}

[[nodiscard]] D3D12_DEPTH_STENCILOP_DESC stencil_face(const StencilFaceOp &face) noexcept {
    auto op = [](StencilOp value) noexcept {
        switch (value) {
            case StencilOp::Keep: return D3D12_STENCIL_OP_KEEP;
            case StencilOp::Zero: return D3D12_STENCIL_OP_ZERO;
            case StencilOp::Replace: return D3D12_STENCIL_OP_REPLACE;
        }
        LUISA_ERROR("Invalid DX stencil operation.");
    };
    return {op(face.stencil_fail_op), op(face.depth_fail_op), op(face.pass_op), compare(face.comparison)};
}

}// namespace

XIRRasterShader::XIRRasterShader(Device *device, RasterArtifactDXIL &&a, ComPtr<ID3D12RootSignature> root,
                                 vstd::vector<Argument> &&bindings, bool cache) noexcept
    : Shader{std::move(a.properties), std::move(a.arguments), std::move(root),
             std::move(a.printers), a.header.validation},
      _device{device}, _layout{a.header.layout}, _key{a.header.key}, _cache{cache},
      _vertex{std::move(a.vertex)}, _fragment{std::move(a.fragment)}, _bindings{std::move(bindings)} {
    _bindless_count = a.header.bindless;
}

bool XIRRasterShader::PipelineKey::operator==(const PipelineKey &other) const noexcept {
    return colors == other.colors && depth == other.depth && mesh == other.mesh &&
           std::memcmp(&state, &other.state, sizeof(state)) == 0;
}

uint64_t XIRRasterShader::PipelineKey::hash() const noexcept {
    auto h = luisa::hash64(colors.data(), sizeof(colors), static_cast<uint64_t>(depth));
    h = luisa::hash64(&mesh, sizeof(mesh), h);
    return luisa::hash64(&state, sizeof(state), h);
}

ID3D12PipelineState *XIRRasterShader::pipeline(const PipelineKey &key) noexcept {
    // A null slot belongs to the first request for this key. Driver work
    // and disk I/O run outside the lock. A different key can make progress
    // (and rehash the map), so never keep an iterator across an unlock.
    std::unique_lock lock{_mutex};
    if (auto [it, inserted] = _pipelines.try_emplace(key); !inserted) {
        while (!it->second.Get()) {
            _pipeline_ready.wait(lock);
            it = _pipelines.find(key);
        }
        return it->second.Get();
    }
    lock.unlock();
    auto pso = _create_pipeline(key);
    auto result = pso.Get();
    lock.lock();
    _pipelines.find(key)->second = std::move(pso);
    lock.unlock();
    _pipeline_ready.notify_all();
    return result;
}

ComPtr<ID3D12PipelineState> XIRRasterShader::_create_pipeline(const PipelineKey &key) const noexcept {
    auto &state = key.state;
    std::array<D3D12_INPUT_ELEMENT_DESC, kVertexAttributeCount> inputs{};
    auto location = 0u;
    for (auto a : key.mesh.inputs()) {
        if (!_layout.mesh.consumes(a.semantic)) { continue; }
        auto format = static_cast<DXGI_FORMAT>(TextureBase::ToGFXFormat(a.format()));
        inputs[location++] = {"ATTR", static_cast<UINT>(a.semantic), format, a.stream,
                              a.offset, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0u};
    }
    D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = root_sig();
    desc.VS = {_vertex.data(), _vertex.size()};
    desc.PS = {_fragment.data(), _fragment.size()};
    desc.SampleMask = UINT_MAX;
    desc.SampleDesc.Count = 1u;
    desc.InputLayout = {inputs.data(), location};
    desc.NumRenderTargets = _layout.color_count;
    std::copy_n(key.colors.data(), _layout.color_count, desc.RTVFormats);
    desc.DSVFormat = key.depth;
    switch (state.topology) {
        case TopologyType::Point: desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT; break;
        case TopologyType::Line: desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE; break;
        case TopologyType::Triangle: desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE; break;
    }
    desc.RasterizerState = CD3DX12_RASTERIZER_DESC{D3D12_DEFAULT};
    auto &rasterizer = desc.RasterizerState;
    rasterizer.FillMode = state.fill_mode == FillMode::Solid ? D3D12_FILL_MODE_SOLID : D3D12_FILL_MODE_WIREFRAME;
    rasterizer.FrontCounterClockwise = state.front_counter_clockwise;
    rasterizer.DepthClipEnable = state.depth_clip;
    rasterizer.ConservativeRaster = state.conservative ? D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON :
                                                        D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF;
    switch (state.cull_mode) {
        case CullMode::Front: rasterizer.CullMode = D3D12_CULL_MODE_FRONT; break;
        case CullMode::Back: rasterizer.CullMode = D3D12_CULL_MODE_BACK; break;
        case CullMode::None: rasterizer.CullMode = D3D12_CULL_MODE_NONE; break;
    }
    desc.BlendState = CD3DX12_BLEND_DESC{D3D12_DEFAULT};
    if (auto &blend = state.blend_state; blend.enable_blend) {
        raster::Attachments::validate_blend(desc.NumRenderTargets, [&](uint32_t i) noexcept {
            D3D12_FEATURE_DATA_FORMAT_SUPPORT support{desc.RTVFormats[i]};
            return SUCCEEDED(_device->device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support))) &&
                   (support.Support1 & D3D12_FORMAT_SUPPORT1_BLENDABLE) != 0u;
        });
        auto &target = desc.BlendState.RenderTarget[0];
        target.BlendEnable = TRUE;
        target.BlendOp = target.BlendOpAlpha = blend_op(blend.op);
        target.SrcBlend = blend_factor(blend.prim_op, false);
        target.DestBlend = blend_factor(blend.img_op, false);
        target.SrcBlendAlpha = blend_factor(blend.prim_op, true);
        target.DestBlendAlpha = blend_factor(blend.img_op, true);
    }
    desc.DepthStencilState = CD3DX12_DEPTH_STENCIL_DESC{D3D12_DEFAULT};
    auto &ds = desc.DepthStencilState;
    ds.DepthEnable = state.depth_state.enable_depth;
    ds.DepthFunc = compare(state.depth_state.comparison);
    ds.DepthWriteMask = state.depth_state.enable_depth && state.depth_state.write ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
    if (auto &s = state.stencil_state; s.enable_stencil) {
        ds.StencilEnable = true;
        ds.StencilReadMask = s.read_mask;
        ds.StencilWriteMask = raster::read_only_depth(state) ? 0u : s.write_mask;
        ds.FrontFace = stencil_face(s.front_face_op);
        ds.BackFace = stencil_face(s.back_face_op);
    }
    ComPtr<ID3D12PipelineState> pso;
    auto create = [&] {
        return _device->device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(pso.ReleaseAndGetAddressOf()));
    };
    auto profiler = _device->profiler;
    vstd::string name;
    if (_cache || profiler) {
        name = pso_name(_device, luisa::format("raster_{:016x}_{:016x}", _key, key.hash()));
    }
    if (_cache) {
        if (profiler) [[unlikely]] { profiler->before_load_shader_cache(name, name); }
        auto stream = _device->file_io->read_shader_cache(name);
        auto loaded = false;
        if (stream && stream->length() != 0u) {
            auto binary = stream->read(~size_t{0u});
            desc.CachedPSO = {binary.data(), binary.size()};
            loaded = SUCCEEDED(create());
            desc.CachedPSO = {};
        }
        if (profiler) [[unlikely]] { profiler->after_load_shader_cache(name, name, loaded); }
        if (loaded) { return pso; }
    }
    if (profiler) [[unlikely]] { profiler->before_compile_shader_cache(name, name); }
    auto hr = create();
    if (profiler) [[unlikely]] { profiler->after_compile_shader_cache(name, name); }
    ThrowIfFailed(hr);
    if (_cache) {
        ComPtr<ID3DBlob> blob;
        if (SUCCEEDED(pso->GetCachedBlob(&blob))) {
            static_cast<void>(_device->file_io->write_shader_cache(
                name, {static_cast<const std::byte *>(blob->GetBufferPointer()), blob->GetBufferSize()}));
        }
    }
    return pso;
}

}// namespace lc::dx
#endif
